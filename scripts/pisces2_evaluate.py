import os
import pickle
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from tqdm import tqdm
from pisces2.constants import WAKE_CLASS_LABEL
import tensorflow as tf
from keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns

import pisces2.data_sets as pds
import pisces2.plotting as plotting

# from pisces2.constants import NUM_CLASSES, CLASS_NAMES, CLASS_INFO, SLEEP_CLASS_LABEL
from pisces2_scoring import (
    NUM_CLASSES,
    CLASS_NAMES,
    CLASS_INFO,
    SLEEP_CLASS_LABEL,
    get_base_freq,
    get_acc_g_factor,
    prepare_io,
    SleepClassifier,
)
from pisces2.learning import (
    MaskedMetrics,
    evaluate_model,
    evaluate_predictions,
    find_optimal_threshold,
)


class AggregateModelEvaluator:
    """Synthetic module that loads a set of `.keras` models from a cache directory and can apply them to new input data.

    The module supports several inference APIs:
    - `predict_dict`: returns a dictionary of model names (based on cache filename) to predictions.
    - `predict_channels`: returns a tensor of predictions with the separate models organized as channels.
        For example, if there are 20 models, and each has an output of shape (Batch, Time, Classes),
        the output will be of shape (Batch, Time, Classes, 20).
    - `predict_agg`: returns an aggregated prediction using a specified aggregation method (e.g., majority vote or average).
        This filters through `predict_channels` and aggregates the predictions across all models.
    - `evaluate`: evaluates all cached models on the provided data and returns a dictionary of results.
    """

    def __init__(self, model_cache_dir: str, output_dir: str):
        self.model_cache_dir = Path(model_cache_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self._models_cache = {}

    def load_cached_models(self) -> Dict[str, tf.keras.Model]:
        """Load all cached models from the specified directory."""
        if not self._models_cache:
            model_files = list(self.model_cache_dir.glob("*.keras"))
            for model_file in model_files:
                print(f"Loading model from {model_file}")
                model_id = model_file.stem
                model = load_model(model_file, compile=False)
                self._models_cache[model_id] = model
        return self._models_cache

    def predict_dict(self, X: np.ndarray) -> Dict[str, tf.Tensor]:
        """Predict using all cached models."""
        models = self.load_cached_models()
        predictions: Dict[str, tf.Tensor] = {}
        for model_name, model in tqdm(models.items(), desc="Predicting with models"):
            print(f"Predicting with model: {model_name}")
            y_pred = model.predict(X, verbose=0)
            predictions[model_name] = y_pred
        return predictions

    def predict_channels(self, X: np.ndarray, channels_axis: int = -1) -> tf.Tensor:
        """Predict using all cached models and return a tensor of predictions with the separate models organized as channels."""
        predictions = self.predict_dict(X)
        # Stack predictions along a new axis (channel dimension)
        stacked_predictions = tf.stack(list(predictions.values()), axis=channels_axis)
        return stacked_predictions

    def predict_agg(self, X: np.ndarray, agg_method: str = "majority") -> tf.Tensor:
        # stack in channels-last format
        pc = self.predict_channels(X, channels_axis=-1)
        agg_pred = tf.zeros(shape=pc.shape[:-1], dtype=tf.float32)
        if agg_method == "average":
            agg_pred = tf.reduce_mean(pc, axis=-1)
        if agg_method == "majority":
            # Can be thought of adding up one-hot encoded argmax predictions
            # and then taking the argmax of the sum
            one_hot = tf.one_hot(
                # each channel is a model's prediction,
                # so we take the argmax across the class probabilities channel,
                # -> which is the last axis PER channel
                # ---> aka axis -2 in (Batch, Time, Classes, Model Channels) format
                tf.argmax(pc, axis=-2),
                depth=NUM_CLASSES,
                axis=-1,
            )
            agg_pred = tf.reduce_mean(
                one_hot,
                axis=2,
            )
        return agg_pred

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Evaluate all cached models on the provided data."""
        pagg = self.predict_agg(X, agg_method="majority")
        evaluate_predictions(
            y_test=y,
            y_pred=pagg,
            threshold=None,  # will be determined later
            sleep_class_label=SLEEP_CLASS_LABEL,
            wake_class_label=WAKE_CLASS_LABEL,
            num_classes=NUM_CLASSES,
            class_names=CLASS_NAMES,
            from_logits=True,
        )


class SleepEvaluator:
    def __init__(
        self, dataset: pds.DataSetObject, model_cache_dir: str, output_dir: str
    ):
        self.dataset = dataset
        self.model_cache_dir = Path(model_cache_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.hypnogram_dir = self.output_dir / "hypnograms"
        self.hypnogram_dir.mkdir(exist_ok=True)

    def load_cached_models(self) -> List[tf.keras.Model]:
        """Load all cached models from the specified directory."""
        model_files = list(self.model_cache_dir.glob("*.keras"))
        models = []
        for model_file in model_files:
            print(f"Loading model from {model_file}")
            model = load_model(model_file, compile=False)
            models.append((model_file.stem, model))
        return models

    @property
    def cache_file(self) -> Path:
        cache_file = self.output_dir / f"{self.dataset.name}_all_features.npy"
        return cache_file

    def get_all_features(self) -> List[pds.MotionExtraction]:
        all_features = []
        if self.cache_file.exists():
            print(f"Loading cached features from {self.cache_file}")
            all_features = np.load(self.cache_file, allow_pickle=True).tolist()
        else:
            for subject_id in tqdm(self.dataset.ids, desc="Evaluating subjects"):
                print(f"Evaluating subject: {subject_id}")
                try:
                    raw_accelerometer_data, raw_psg_data = pds.get_subject_data(
                        self.dataset, subject_id
                    )

                    # Preprocess PSG data if necessary
                    if "dreamt" in self.dataset.name:
                        raw_psg_data = pds.map_psg_to_numeric_dreamt(raw_psg_data)
                    if "hf_disordered" in self.dataset.name:
                        raw_psg_data = pds.map_psg_to_numeric_hf_disordered(
                            raw_psg_data
                        )

                    # Extract features
                    features = pds.extract_motion(
                        raw_accelerometer_data=raw_accelerometer_data,
                        raw_psg_data=raw_psg_data,
                        resampling_frequency=get_base_freq(self.dataset.name),
                        mask_psg=True,
                        acc_g_factor=get_acc_g_factor(self.dataset.name),
                        sleep_class_label=SLEEP_CLASS_LABEL,
                        seconds_per_window=30,
                        num_classes=NUM_CLASSES,
                    )
                    all_features.append(features)
                except Exception as e:
                    print(f"Error processing subject {subject_id}: {e}")
                    continue
                # Save features to cache
                print(f"Caching features to {self.cache_file}")
                np.save(self.cache_file, all_features, allow_pickle=True)
        return all_features

    def evaluate(
        self,
        make_all_plots: bool = False,
        make_majority_plot: bool = True,
        group_method: str = "majority",
    ) -> None:
        """Evaluate the dataset using all cached models."""
        models = self.load_cached_models()
        results = []

        # Caching mechanism for preprocessed features
        all_features = self.get_all_features()

        len_X = None
        for model_name, model in models:
            input_shape = model.input.shape[1:]  # Get input shape from model
            model_len_X = input_shape[0]
            if len_X is None:
                len_X = model_len_X
            elif len_X != model_len_X:
                raise ValueError(
                    f"Model {model_name} has a different input length ({model_len_X}) than the first model ({len_X}). All models must have the same input length."
                )

        X, y, dt = prepare_io(
            [f.features for f in all_features],
            [f.labels for f in all_features],
            feature_dt=15,
            len_X=len_X,
        )

        # will add up one-hot encoded np.argmax(y_pred), one summand per trained model
        cross_split_accum = np.zeros((len(X), len_X, NUM_CLASSES), dtype=np.float32)

        for model_name, model in tqdm(models, desc="Evaluating models"):
            print(f"Evaluating model: {model_name}")

            # Evaluate each model
            metrics, y_pred = evaluate_model(
                model,
                X,
                y,
                CLASS_INFO,
            )

            # filter to only metrics we can easily convey
            metrics = {k: v for k, v in metrics.items() if isinstance(k, float)}

            # Save metrics
            results.append(
                {
                    "training_split_id": model_name,
                    **metrics,
                }
            )
            if group_method == "majority":
                model_one_hot = tf.one_hot(
                    np.argmax(y_pred, axis=-1), depth=NUM_CLASSES
                ).numpy()
                # accumulate max probability per time step
                cross_split_accum = cross_split_accum + model_one_hot
            elif group_method == "average":
                # accumulate average probabilities per time step
                cross_split_accum += y_pred
            # score per-subject as well
            for sub_id, features, x_in, y_true, y_out in zip(
                self.dataset.ids, all_features, X, y, y_pred
            ):
                # Save predictions for each subject
                _, sub_metrics = evaluate_predictions(
                    y_test=y_true,
                    y_pred=y_out,
                    threshold=None,
                    sleep_class_label=SLEEP_CLASS_LABEL,
                    wake_class_label=WAKE_CLASS_LABEL,
                    num_classes=NUM_CLASSES,
                    class_names=CLASS_NAMES,
                    from_logits=False,  # y_pred returned from evaluate_model is already probabilities
                )
                results[-1].update(
                    {f"{sub_id}_{key}": sub_metrics[key] for key in sub_metrics}
                )
                if make_all_plots:
                    plotting.plot_subject_results(
                        subject_id=sub_id,
                        accel_df=features.accel_df,
                        features=x_in,
                        feature_times=dt,
                        y_pred_prob=y_out,
                        true_psg=y_true,
                        optimal_threshold=None if NUM_CLASSES > 2 else 0.5,
                        num_classes=NUM_CLASSES,
                        class_names=CLASS_NAMES,
                        save_path=self.hypnogram_dir
                        / "total_combos"
                        / f"{sub_id}_{model_name}_results.png",
                        dataset_name=self.dataset.name,
                    )

        # Now compute a simplified, enhanced one by taking majority vote
        # an example of boosting
        majority_results = []
        for subject_id, majority, x_in, y_true in tqdm(
            zip(self.dataset.ids, cross_split_accum, X, y),
            desc="Processing subjects for results",
        ):
            y_pred_proba = majority / len(models)  # average probabilities
            _, majority_metrics = evaluate_predictions(
                y_test=y_true,
                y_pred=y_pred_proba,
                threshold=None,
                sleep_class_label=SLEEP_CLASS_LABEL,
                wake_class_label=WAKE_CLASS_LABEL,
                num_classes=NUM_CLASSES,
                class_names=CLASS_NAMES,
                from_logits=False,
            )  # y_pred is already probabilities
            # Save majority vote met
            fold_result = {
                "test_key": subject_id,
                "test_dataset": self.dataset.name,
                "test_subject": subject_id,
                "metrics": majority_metrics,
                "optimal_threshold": 0.5 if NUM_CLASSES == 2 else None,
            }
            majority_results.append(fold_result)
            if make_majority_plot:
                os.makedirs(self.hypnogram_dir / group_method, exist_ok=True)
                plotting.plot_subject_results(
                    subject_id=subject_id,
                    accel_df=features.accel_df,
                    features=x_in,
                    feature_times=dt,
                    y_pred_prob=y_pred_proba,
                    true_psg=y_true,
                    optimal_threshold=None if NUM_CLASSES > 2 else 0.5,
                    num_classes=NUM_CLASSES,
                    class_names=CLASS_NAMES,
                    save_path=self.hypnogram_dir
                    / group_method
                    / f"{subject_id}_results.png",
                    dataset_name=self.dataset.name,
                )

        majority_results_df = pd.DataFrame(
            [
                {
                    "test_key": result["test_key"],
                    "test_dataset": result["test_dataset"],
                    **{
                        k: v
                        for k, v in result["metrics"].items()
                        if isinstance(v, float)
                    },
                }
                for result in majority_results
            ]
        )
        majority_results_df.to_csv(group_results_csv_path, index=False)

        results_df = pd.DataFrame(results)
        return results_df, majority_results_df


def get_mosaic_layout(num_classes: int) -> List[List[str]]:
    """
    there's always one histogram for "overall_accuracy", and then one for each class
    when num classes is 2, there will be "wake_accuracy" and "sleep_accuracy"
    when 3 classes, do a 2x2 grid with overall, wake in top, n/rem sleep on bottom
    when 4 classes, one large plot for overall_acc that stretches 2 columns. below,
        do a 2x2 grid with [[wake, rem], [light, deep]]
    """
    if num_classes == 2:
        return ["overall_accuracy", "wake_accuracy", "sleep_accuracy"]
    elif num_classes == 3:
        return [
            ["overall_accuracy", "wake_accuracy"],
            ["nrem_accuracy", "rem_accuracy"],
        ]
    elif num_classes == 4:
        return [
            ["overall_accuracy", "overall_accuracy"],
            ["wake_accuracy", "rem_accuracy"],
            ["light_accuracy", "deep_accuracy"],
        ]
    else:
        raise ValueError(f"Unsupported number of classes: {num_classes}")


def group_histograms(
    group_results_df: pd.DataFrame,
    group_method: str,
    num_classes: int,
    dataset_name: str,
    output_dir: Path,
) -> None:
    # make a histogram of each column of the majority results df
    acc_cols = [col for col in group_results_df.columns if "accuracy" in col]

    fig, axes = plt.subplot_mosaic(
        get_mosaic_layout(num_classes),
        figsize=(12, 8),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    print(
        f"Plotting majority vote performance for {dataset_name} with layout: {get_mosaic_layout(num_classes)}"
    )
    print(f"Axes: {axes.keys()}")

    for col in acc_cols:
        col_vals = group_results_df[col].dropna()
        axes[col].axvline(col_vals.mean(), color="red", linestyle="--", label="Mean")
        # add gray shading for std
        axes[col].axvspan(
            col_vals.mean() - col_vals.std(),
            col_vals.mean() + col_vals.std(),
            color="gray",
            alpha=0.5,
            label="±1 Std Dev",
        )
        sns.histplot(
            col_vals,
            kde=True,
            stat="count",
            ax=axes[col],
            color="blue",
        )
        axes[col].set_title(
            col.replace("_", " ").title()
            + f" ({col_vals.mean():.2f} ± {col_vals.std():.2f})"
        )
        axes[col].set_xlabel("Accuracy")
        axes[col].set_ylabel("Density")
    axes["overall_accuracy"].set_xlim(0, 1)
    axes["overall_accuracy"].set_ylim(0, len(group_results_df) / 2)
    fig.suptitle(
        f"{group_method.replace("_", " ").title()} Performance for {dataset_name}",
        fontsize=16,
    )
    plt.savefig(
        output_dir / f"{dataset_name}_{group_method}_vote_performance.png",
        dpi=300,
        bbox_inches="tight",
    )


if __name__ == "__main__":
    # Example usage
    pisces_dir = Path(__file__).parent.parent if __file__ else Path.cwd()
    dataset_name = "hf_disordered"  # Change to your dataset name
    dataset_path = pisces_dir / "data" / dataset_name
    model_cache_dir = (
        pisces_dir
        / "results"
        / "sleep_stage_results_multi"
        / "walch_et_al"
        / "2025-07-23_14-39_605f8da8e8490228517d10722868990f5dab0b81"
        / "cache"
        / "final"
    )
    output_dir = (
        pisces_dir
        / "results"
        / "sleep_stage_results_multi"
        / "walch_et_al"
        / "2025-07-23_14-39_605f8da8e8490228517d10722868990f5dab0b81"
        / dataset_name
    )

    os.makedirs(output_dir, exist_ok=True)
    results_csv_path = output_dir / f"{dataset_name}_evaluation_results.csv"
    group_method = "majority"  # or 'average'
    # group_method = 'average'
    group_results_csv_path = (
        output_dir / f"{dataset_name}_{group_method}_vote_results.csv"
    )
    group_results_df: pd.DataFrame

    if os.path.exists(group_results_csv_path):
        group_results_df = pd.read_csv(group_results_csv_path)
    else:

        # Load dataset
        all_datasets = pds.DataSetObject.find_data_sets(root=dataset_path)
        dataset = all_datasets.get(dataset_name)
        dataset.parse_data()

        # Initialize evaluator
        evaluator = SleepEvaluator(dataset, model_cache_dir, output_dir)

        # Run evaluation
        results_df, group_results_df = evaluator.evaluate(group_method=group_method)
        results_df.to_csv(results_csv_path, index=False)
        group_results_df.to_csv(group_results_csv_path, index=False)
        print(f"Results saved to:\n{results_csv_path}\n{group_results_csv_path}")
    group_histograms(
        group_results_df=group_results_df,
        group_method=group_method,
        num_classes=NUM_CLASSES,
        dataset_name=dataset_name,
        output_dir=output_dir,
    )
