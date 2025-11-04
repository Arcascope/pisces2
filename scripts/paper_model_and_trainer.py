import os
import gc
import time
import csv
from collections import defaultdict
from dataclasses import dataclass
import random
from pathlib import Path
import pickle
from typing import Callable, Dict, List, Tuple

import scipy
import seaborn as sns
import tensorflow as tf

tf.data.experimental.enable_debug_mode()
tf.config.run_functions_eagerly(True)  # Disable ALL tf.function compilation
import keras
from keras import layers

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sklearn.metrics


import pisces2.data_sets as pds
import pisces2.learning as plearn
import pisces2.scoring as pscore
import pisces2.plotting as plotting
import pisces2.utils as putils
import pisces2.models as pmodels
from pisces2.constants import END_HZ, TIMESTAMP_COL

# Global configuration
WAKE_CLASS = 0
SLEEP_CLASS = 1 - WAKE_CLASS
# 1 for binary (sleep logits only),
# 2 for binary (wake+sleep probs),
# 3 for wake-NREM-REM,
# 4 for full stages
def get_class_names(num_classes: int) -> List[str]:
    return {
        4: ["Wake", "Light", "Deep", "REM"],
        3: ["Wake", "NREM", "REM"],
        2: ["Wake", "Sleep"],
        1: ["Wake", "Sleep"],  # Still binary, but only sleep output
    }[num_classes]

def get_class_name(index: int, num_classes: int) -> List[str]:
    return get_class_names(num_classes)[index]


def get_class_info(num_classes: int) -> Dict[int, str]:
    return {
        4: {
            0: "Wake",
            1: "Light",
            2: "Deep",
            3: "REM",
        },
        3: {
            0: "Wake",
            1: "NREM",
            2: "REM",
        },
        2: {
            0: "Wake",
            1: "Sleep",
        },
        1: {
            0: "Wake",
            1: "Sleep",
        },
    }[num_classes]

def get_class_weights(num_classes: int) -> List[float]:
    # [wake_weight, ...sleep_weight(s)]
    wake_bias_weights = [10.0] + [1.0] * max(num_classes - 1, 1)
    class_weights = {
        4: [10.0, 0.2, 1.0, 1.0],
        3: [10.0, 0.2, 1.0],
    }.get(num_classes, wake_bias_weights)

    return class_weights

# When N_CLASSES <= 2 and sleep class == 1, [0.95] equiv. to WASA95
SLEEP_CLASS_TARGET_ACCS = [0.95]

DATA_SET_PRETTY_NAMES = {
    "walch_et_al": "Healthy",
    "hf_raw": "Clinical",
    "hf_cleaned": "Clinical",
    "dreamt": "DREAMT",
    "hybrid_motion": "Hybrid",
    "chop": "CHOP",
}

MASK = {
    "walch": True,  # Mask PSG for Walch dataset
    "hf_disordered": True,  # Mask PSG for HF Disordered dataset
    "hf_raw": True,  # Mask PSG for HF Disordered dataset
    "hf_cleaned": True,  # Mask PSG for HF Cleaned dataset
    "dreamt": False,  # do not MASK PSG for Dreamt dataset
    "hybrid_motion": True,
    "chop": True,
}

ACC_G = {
    "walch": 1.0,  # g factor for Walch dataset
    "hybrid_motion": 1.0,
    "chop": 1.0,
    "hf_disordered": 1.0,  # g factor for HF Disordered dataset
    "hf_raw": 1.0,  # g factor for HF Raw dataset
    "hf_cleaned": 1.0,  # g factor for HF Cleaned dataset
    "dreamt": 1 / 64,  # g factor for Dreamt dataset
}

def should_mask_psg(data_set_name):
    for key in MASK:
        if key in data_set_name:
            return MASK[key]


def get_acc_g_factor(data_set_name):
    for key in ACC_G:
        if key in data_set_name:
            return ACC_G[key]


class SleepClassifier(plearn.LOOClassifier):

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Dict[str, List[str]] = None,
        sleep_class_label: int = None,
    ) -> Dict[str, pds.MotionExtraction]:
        """Extract features for all subjects from all datasets."""
        all_features = {}

        # Use the consistent features cache directory instead of the passed parameter
        effective_cache_dir = self.features_cache_dir
        if effective_cache_dir:
            os.makedirs(effective_cache_dir, exist_ok=True)

        for dataset in self.datasets:
            dataset_name = dataset.name
            print(f"\nExtracting features for dataset: {dataset_name}")

            # Get subject IDs for this dataset
            if dataset_ignore_ids and dataset_name in dataset_ignore_ids:
                subject_ids = [
                    idno
                    for idno in dataset.ids
                    if idno not in dataset_ignore_ids[dataset_name]
                ]
            else:
                subject_ids = dataset.ids

            # Extract features for each subject in this dataset
            for subject_id in tqdm(
                subject_ids, desc=f"Extracting features from {dataset_name}"
            ):
                # Create a unique key combining dataset and subject
                unique_key = f"{dataset_name}_{subject_id}"

                # Cache file name
                def cache_name(unique_key):
                    return f"{unique_key}_features.pkl"

                if effective_cache_dir:
                    cache_path = Path(effective_cache_dir) / cache_name(unique_key)
                    if cache_path.exists():
                        print(f"Loading cached features from {cache_path}")
                        with open(cache_path, "rb") as f:
                            extraction = pickle.load(f)
                        all_features[unique_key] = extraction
                        continue

                try:
                    raw_accelerometer_data, raw_psg_data = pds.get_subject_data(
                        dataset, subject_id
                    )
                    if (raw_accelerometer_data is None) or (raw_psg_data is None):
                        print("Missing data for subject:", subject_id, "skipping!")
                        continue

                    # Handle dataset-specific preprocessing
                    if "dreamt" in dataset_name:
                        raw_psg_data = pds.psg_map(
                            raw_psg_data, mapping_dict=pds.PSG_MAPPING_DREAMT
                        )
                    if "hf" in dataset_name:
                        raw_psg_data = pds.psg_map(
                            raw_psg_data, mapping_dict=pds.PSG_MAPPING_NO_N4
                        )

                    # Extract features
                    set_freq = END_HZ
                    nfft = 1024
                    extraction = pds.extract_motion(
                        raw_accelerometer_data=raw_accelerometer_data,
                        raw_psg_data=raw_psg_data,
                        resampling_frequency=set_freq,
                        mask_psg=should_mask_psg(dataset_name),
                        acc_g_factor=get_acc_g_factor(dataset_name),
                        sleep_class_label=sleep_class_label,
                        nfft=nfft,
                        # set up 15 second time step between FFT window
                        # to nicely align with 30 second PSG epochs
                        noverlap=(nfft - 15 * set_freq),
                        num_classes=self.config.num_classes,
                    )

                    # Add metadata to track dataset and subject
                    extraction.dataset_name = dataset_name
                    extraction.subject_id = subject_id

                    all_features[unique_key] = extraction

                    if effective_cache_dir:
                        # Save to cache
                        cache_path = Path(effective_cache_dir) / cache_name(unique_key)
                        with open(cache_path, "wb") as f:
                            pickle.dump(extraction, f)
                        print(f"Features for {unique_key} saved to {cache_path}")

                except Exception as e:
                    print(
                        f"Error processing subject {subject_id} from {dataset_name}: {e}"
                    )
                    raise e
                    continue

        return all_features

    def _regularizer(self):
        """Return a regularizer for Conv1D layers."""
        return self._l1reg()

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.config.l1reg)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.config.l1reg, l2=1e-4)

    def create_model(
        self,
        input_shape: tuple,
        name="sleep_conv1d",
    ) -> keras.Model:
        """Create a Conv1D-based neural network for sleep classification."""

        # Multi-class classification
        # Main branch - existing architecture
        main_input = layers.Input(shape=input_shape)
        two_path = pmodels.TwoPathSleepModel(
            num_classes=self.config.num_classes,
            base_filters=self.config.base_filters,
            filters_multiplier=self.config.filters_multiplier,
            kernel_width=self.config.kernel_width,
            base_dilation=self.config.base_dilation,
            dilation_multiplier=self.config.dilation_multiplier,
            regularizer=self._regularizer(),
            name=name,
        )

        output = two_path(main_input)

        # add Pool with input width 2, stride 2, to halve the output time (axis 1)
        output = layers.MaxPooling1D(pool_size=2, strides=2)(output)

        model = keras.Model(inputs=main_input, outputs=output, name=name)

        return model


    def perform_cross_validation(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        if self.config.k_new is not None:
            if self.config.leave_k_out is not None:
                return self.add_new_leave_k_out_fixed_mc(
                    all_features,
                )
            else:
                raise NotImplementedError("k_new requires leave_k_out to be set.")
        elif self.config.leave_k_out is not None:
            raise NotImplementedError("leave_k_out requires k_new to be set.")
        else:
            return self.leave_one_out_cv(
                all_features,
            )

    def print_memory_usage(self):
        import psutil

        process = psutil.Process()
        print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")

    def _run_single_iteration(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None,
        y_val: np.ndarray | None,
        X_test: np.ndarray,
        y_test: np.ndarray,
        sets_train: np.ndarray,
        ids_test: np.ndarray,
        ids_train: np.ndarray,
        roc_legend_key: str,
        training_sets: List[str],
        testing_sets: List[str],
        training_metrics: List[Callable],
        loss: Callable,
        test_key: str,
        epochs: int,
        batch: int,
        fit_verbose: int = 0,
        fit_seed: int | None = None,
    ):
        outer_start = time.time()
        # Create and compile model
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)

        model = self.create_model(input_shape=X_train[0].shape)

        # Compile
        optimizer = keras.optimizers.AdamW(
            learning_rate=self.config.lr,
            weight_decay=self.config.weight_decay,
            clipnorm=1.0,
        )
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=training_metrics,
        )
        # Setup callbacks
        checkpoint_path = self.training_artifacts / "fit" / f"best_model_{test_key}.keras"
        os.makedirs(checkpoint_path.parent, exist_ok=True)
        monitor_metric = "loss"
        metric_mode = "min"
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=30,
                restore_best_weights=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor=monitor_metric,
                save_best_only=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.8,
                patience=15,
                min_lr=1e-6,
                verbose=0,
                mode=metric_mode,
            ),
        ]

        # Train model
        print(f"\nTraining shape: {X_train.shape} -> {y_train.shape}")
        print(f"Testing shape: {X_test.shape} -> {y_test.shape}")
        # contextualize the results, compare stats of train and test sets
        print(
            f"X_train\n\tmean: {np.mean(X_train, axis=(0, 1))}\n\t std: {np.std(X_train, axis=(0, 1))}"
        )
        test_means = np.mean(X_test, axis=0)
        while test_means.ndim > 1:
            test_means = np.mean(test_means, axis=0)

        test_stds = np.std(X_test, axis=0)
        while test_stds.ndim > 1:
            test_stds = np.std(test_stds, axis=0)
        print(f"X_test\n\tmean: {test_means}\n\t std: {test_stds}")

        start = time.time()
        _ = model.fit(
            X_train,
            y_train,
            batch_size=batch,
            epochs=epochs,
            validation_split=0.0,
            callbacks=callbacks,
            verbose=fit_verbose,
        )
        end = time.time()
        print(f">>>>>>> Took {end - start:.2f} seconds to train 1 split")

        if testing_sets:
            set_select = np.full(shape=sets_train.shape, fill_value=False, dtype=bool)
            for ds in testing_sets:
                if ds in training_sets:
                    set_select = np.logical_or(set_select, sets_train == ds)
            if np.sum(set_select) > 0:
                X_train_from_test_set = X_train[set_select]
                y_train_from_test_set = y_train[set_select]
            else:
                print(
                    "Warning: No training data from testing sets, using all training data for thresholding."
                )
                X_train_from_test_set = X_train
                y_train_from_test_set = y_train
        else:
            X_train_from_test_set = X_train
            y_train_from_test_set = y_train
        print(f"Evaluating on {X_train_from_test_set.shape[0]} subjects")
        y_train_pred_logits = model(X_train_from_test_set, training=False)
        y_train_pred_proba = tf.nn.softmax(y_train_pred_logits, axis=-1).numpy()

        sleep_proba = 1 - y_train_pred_proba[..., WAKE_CLASS]
        not_masked = y_train_from_test_set >= 0
        not_wake = y_train_from_test_set != WAKE_CLASS

        # retain masked epochs; where is not masked, 1 if slee else 0 for wake
        y_binary = np.where(not_masked, 
                            np.where(not_wake, 1, 0), 
                            y_train_from_test_set)
        
        print("Evaluating model on training data to find optimal thresholds...")
        if SLEEP_CLASS_TARGET_ACCS is not None:
            thresholds = np.zeros(len(SLEEP_CLASS_TARGET_ACCS), dtype=np.float32)
            # Find optimal threshold for each sleep accuracy point
            for i in range(len(SLEEP_CLASS_TARGET_ACCS)):
                thresholds[i] = (
                    pscore.ThresholdFinder.find_optimal_threshold_binary_search(
                        y_true=y_binary,
                        y_pred=sleep_proba,
                        target_class=1,
                        target_accuracy=SLEEP_CLASS_TARGET_ACCS[i],
                        from_logits=False,
                        verbose=False
                    )
                )

            print(f"Optimal thresholds from {roc_legend_key}: {thresholds.tolist()}")
        else:
            thresholds = [None]  # hacky way to turn off threshold, just argmax
        # optimal_threshold.thresholds = tf.constant(thresholds, dtype=tf.float32)

        y_train_pred, y_train_proba, metrics_train = plearn.evaluate_predictions(
            y_test=y_train_from_test_set,
            y_pred=y_train_pred_proba,
            class_info=get_class_info(self.config.num_classes),
            sleep_threshold=thresholds[0],
            sleep_class_label=SLEEP_CLASS,
            wake_class_label=WAKE_CLASS,
            from_logits=False,
            num_classes=self.config.num_classes,
        )
        plearn.print_metrics(metrics_train)

        # Evaluate on test set
        print("Evaluating model on test data...")
        X_eval = X_test[None, ...] if X_test.ndim < X_train.ndim else X_test
        y_test_logits = model(X_eval, training=False)
        y_test_proba = tf.nn.softmax(y_test_logits, axis=-1).numpy()
        y_pred_class, y_pred_prob, metrics = plearn.evaluate_predictions(
            y_test=y_test,
            y_pred=y_test_proba,
            class_info=get_class_info(self.config.num_classes),
            sleep_threshold=thresholds[0],
            sleep_class_label=SLEEP_CLASS,
            wake_class_label=WAKE_CLASS,
            from_logits=False,
            num_classes=self.config.num_classes,
        )
        plearn.print_metrics(metrics)

        # MARK: Save the model
        model_save_path = self.training_artifacts / "final" / f"{test_key}.keras"
        os.makedirs(model_save_path.parent, exist_ok=True)
        model.save(model_save_path)
        print(f"Model saved to {model_save_path}")

        # Get original test features for plotting

        training_datasets_combined = "+".join([ds for ds in training_sets])
        testing_datasets_combined = "+".join([ds for ds in testing_sets])
        row_data = {
            "unique_key": test_key,
            "roc_legend_key": roc_legend_key,
            "test_ids": "+".join(ids_test.astype(str).tolist()),
            "test_dataset": testing_datasets_combined,
            "train_dataset": training_datasets_combined,
            "commit_hash": self.commit_hash,
            "run_start_time": self.start_time,
            "fit_seed": fit_seed,
            **metrics,
        }

        roc_data = self.compute_roc_data(
            y_test=y_test,
            y_test_proba=y_test_proba,
            legend_key=roc_legend_key,
            test_ids=ids_test,
        )

        self.print_memory_usage()
        outer_end = time.time()
        print(f">>>>>>> Single split took {outer_end - outer_start:.2f} seconds.")

        return row_data, roc_data, y_pred_prob, y_pred_class, model

    def load_csv_results(self, csv_path: Path):
        """Load results from a CSV file."""

        self.csv_path = csv_path
        if csv_path.exists():
            self.results = pd.read_csv(csv_path)
            return

        self.results = None

    def add_result_row(
        self, row_data: Dict[str, float | int | str], save_csv: bool = True
    ):
        if self.results is None:
            print(f"Setting up new results table. First row: {row_data}")
            self.results = pd.DataFrame([row_data])
        else:
            self.results.loc[len(self.results)] = row_data
        if save_csv:
            csv_path = self.csv_path
            # Ensure the directory exists
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            # Save to CSV
            self.results.to_csv(csv_path, index=False)
            print(f"Results saved to {csv_path}")

        return len(self.results)

    def get_csv_path(self) -> Path:
        """Get the path to the CSV file where results are saved."""
        return self.output_dir / f"cv_results_{self.config.num_classes}_stages.csv"

    def get_lko_add_n_path(self) -> Path:
        """Get the path to the leave-k-out cross-validation results file."""
        return self.output_dir / f"lko_add_n_results_{self.config.num_classes}_stages.csv"

    def get_roc_path(self) -> Path:
        """Get the path to the ROC curves file."""
        return self.get_roc_extn_path("npz")

    def get_roc_plot_path(self) -> Path:
        """Get the path to the ROC curves plot."""
        return self.get_roc_extn_path("png")

    def get_roc_extn_path(self, extn: str) -> Path:
        return self.output_dir / f"roc_curves.{extn}"

    def save_roc_data(
        self,
        roc_curves: Dict[str, np.ndarray | float],
        fpr_to_mark: float | Dict[str, float] = None,
        title: str | None = None,
        save_npz: bool = True,
        plot_curves: bool = True,
    ) -> Dict[str, np.ndarray | float]:
        """Add ROC data to the existing dictionary and optionally save it."""
        roc_path = self.get_roc_path()
        if roc_curves is None:
            # Load existing ROC curves if they exist
            roc_curves = {}
            if roc_path.exists():
                with np.load(roc_path, allow_pickle=True) as data:
                    roc_curves = data["arr_0"].item()

        if save_npz:
            np.savez(roc_path, roc_curves)
            print(f"ROC curves saved to {roc_path}")
        if plot_curves:
            fig, ax = plt.subplots(figsize=(20, 13))
            plotting.plot_roc_curves(
                roc_curves,
                axis=ax,
                mean_curves_only=True,
                add_ci_shading=False,
            )
            roc_plot_path = self.get_roc_plot_path()
            fig.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
            if not roc_plot_path.exists():
                raise Exception("Failed to save ROC curve plot")
            print(f"Saved ROC curve to: {roc_plot_path}")
            plt.close(fig)

        return roc_curves

    def compute_roc_data(
        self,
        y_test: np.ndarray,
        y_test_proba: np.ndarray,
        test_ids: np.ndarray,
        legend_key: str,
        plot_bottom_tpr: bool = False,
    ):
        # MARK: ROC Curves
        # Now use sklearn to compute ROC curves for wake vs sleep
        # with sleep as the positive class
        y_test_sleep_proba = 1 - y_test_proba[..., WAKE_CLASS]
        y_test_proba_flat_sleep = y_test_sleep_proba.reshape(
            -1,
        )
        y_test_flat = y_test.reshape(
            -1,
        )
        y_test_valid = y_test_flat >= 0  # discard -1 labels
        y_test_flat = y_test_flat[y_test_valid]
        y_test_proba_flat_sleep = y_test_proba_flat_sleep[y_test_valid]
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(
            y_true=(y_test_flat != WAKE_CLASS).astype(int),
            y_score=y_test_proba_flat_sleep,
            pos_label=1,
        )
        roc_data = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "legend_key": legend_key,
        }

        if plot_bottom_tpr:
            # There is a threshold giving 0.0 FPR and > 0.0 TPR.
            # This picks the largest threshold with FPR == 0.0,
            # applies the threshold, and plots the resulting hypnogram.
            bottom_idx = np.where(fpr == 0)[0][-1]
            bottom_threshold = thresholds[bottom_idx]
            bottom_tpr = tpr[bottom_idx]
            print(f"Bottom threshold: {bottom_threshold}, TPR: {bottom_tpr}")
            y_test_pred = (y_test_sleep_proba >= bottom_threshold).astype(int)
            # make 3d to uniformize when there's a batch of testers
            # if y_test_pred.ndim == 2:
            #     y_test_pred = y_test_pred[None, ...]
            for i in range(y_test_pred.shape[0]):
                subject_id = test_ids[i]
                print(
                    f"Plotting hypnogram for {subject_id} with bottom threshold {bottom_threshold}"
                )
                this_y_true = y_test[i]
                this_y_pred = y_test_pred[i]
                this_mask = this_y_true >= 0
                this_y_true_filt = this_y_true[this_mask]
                this_y_pred_filt = this_y_pred[this_mask]
                true_wakes = this_y_true_filt != WAKE_CLASS
                correct_pred_wakes = this_y_pred_filt[true_wakes] != WAKE_CLASS
                this_tpr = np.mean(correct_pred_wakes)
                plotting.plot_hypnogram(
                    y_true=np.where(this_y_true > 0, 1, this_y_true),
                    y_pred=y_test_pred[i],
                    y_proba=y_test_sleep_proba[i],
                    threshold=bottom_threshold,
                    title=f"ID: {subject_id} Thr: {bottom_threshold} TPR: {this_tpr:.3f}",
                    saveto=self.output_dir / f"{subject_id}_bottom_tpr_hypnogram.png",
                )

        return roc_data

    def make_violin_plot(self,
                         x_col="test_dataset",
                         y_col="wake_accuracy",
                         hue_col="train_dataset"):
                # Violin plots of training results so far
                cb_colors = plotting.set_colorblind_friendly_colors()
                fig, (wake, sleep, kappa) = plt.subplots(nrows=3, figsize=(25,20), sharey=True)
                loo = self.results

                order = sorted(loo[x_col].unique())
                sns.boxenplot(
                    data=loo,
                    x=x_col,
                    y=y_col,
                    hue=hue_col,
                    order=order,
                    ax=wake,
                    linewidth=1.5,
                )
                wake.set_xlabel("")
                # remove x-axis tick labels, but preserve the ticks
                wake.set_xticklabels([])
                wake.set_ylabel("Wake accuracy")


                sns.boxenplot(
                    data=loo,
                    x=x_col,
                    y="sleep_accuracy",
                    hue=hue_col,
                    order=order,
                    ax=sleep,
                    linewidth=1.5,
                )
                sleep.set_xlabel("")
                # remove x-axis tick labels, but preserve the ticks
                sleep.set_xticklabels([])
                sleep.set_ylabel("Sleep accuracy")

                sns.boxenplot(
                    data=loo,
                    x=x_col,
                    y="kappa",
                    hue=hue_col,
                    ax=kappa,
                    order=order,
                    linewidth=1.5,
                )
                kappa.set_xlabel("Test subject data set")
                x_groups = kappa.get_xticklabels()
                x_ticks = np.arange(len(x_groups))
                kappa.set_xticks(x_ticks)
                x_tick_labels = [
                    f"{group.get_text()[-15:]}"
                    for group in x_groups
                ]
                kappa.set_xticklabels(x_tick_labels)
                kappa.set_ylabel("Kappa agreement")
                kappa.set_ylim(0, 1)

                # turn off legend for all but top plot
                if (sleep_legend := sleep.get_legend()) is not None:
                    sleep_legend.remove()

                if (kappa_legend := kappa.get_legend()) is not None:
                    kappa_legend.remove()
                plotting.move_legend_to_side(wake, "top", stretch=True)


                # fig.suptitle("Clinical validation")
                fig.tight_layout()
                fig.savefig(self.output_dir / f"violin_plot.png", dpi=300)
                plt.close('all')

    def get_training_data_path(self) -> Path:
        return self.training_artifacts / f"cv_inputs_{self.config.tag}.npz"

    def leave_one_out_cv(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        """Perform leave-one-out cross-validation over union of all subjects."""
        unique_keys = list(all_features.keys())
        results = []

        subject_ids, big_X_inputs, big_y_inputs, big_time, dataset_array = (
            self.prepare_data_arrays(all_features, unique_keys)
        )

        # save these inputs
        np.savez_compressed(
            self.get_training_data_path(),
            X=big_X_inputs,
            y=big_y_inputs,
            time=big_time,
            datasets=dataset_array,
            subject_ids=subject_ids,
        )

        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        # Now perform leave-one-out CV
        roc_curves = {}
        self.load_csv_results(self.get_csv_path())
        roc_path = self.output_dir / "roc_curves.npz"
        if roc_path.exists():
            print(f"Loading existing ROC curves from {roc_path}")
            with np.load(roc_path, allow_pickle=True) as data:
                roc_curves = data["arr_0"].item()

        hypno_dir = self.output_dir / "hypnograms"
        bland_atlman_dir = self.output_dir / "bland_altman"
        os.makedirs(hypno_dir, exist_ok=True)
        os.makedirs(bland_atlman_dir, exist_ok=True)
        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if self.config.num_classes > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(self.config.num_classes):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=get_class_name(idx, self.config.num_classes)
                    )
                )

        cv_tqdm = tqdm(total=len(big_X_inputs), desc="LOO non-MC Cross-validation")
        # MARK: LOO Split for loop
        for mc_i in range(self.config.mc_iter):
            # Optimization: Cache models for test datasets not in training sets
            cached_models = {}  # key: (test_dataset, mc_i), value: trained_model
            
            for i in range(len(big_X_inputs)):
                test_subject = subject_ids[i]
                test_dataset = dataset_array[i]
                dataset_matches_test = dataset_array == test_dataset
                idx_data_set_matches = np.where(dataset_matches_test)[0]
                test_key = f"{test_dataset}_{test_subject}"
                pretty_test_set = DATA_SET_PRETTY_NAMES.get(test_dataset, test_dataset)
                roc_legend_key = f"{self.config.roc_legend} (Test: {pretty_test_set})"
                print(f">>>> Leaving out {test_subject} from {pretty_test_set}, Legend key: {roc_legend_key}.")
                cv_tqdm.set_postfix({"Leaving out": (pretty_test_set, test_subject)})
                final_model_id = f"model_{test_dataset}_{test_subject}_mc_{mc_i+1}_of_{self.config.mc_iter}.keras"
                test_key_i = f"{test_key}_LOO_mc_{mc_i+1}_of_{self.config.mc_iter}_{self.config.tag}"
                if (self.training_artifacts / "final" / final_model_id).exists():
                    print(
                        f"Skipping {test_dataset}_{test_subject} MC {mc_i+1} of {self.config.mc_iter} as it's already been computed."
                    )
                    model_row = self.results[
                        self.results["unique_key"] == test_key_i
                    ].to_dict()
                    continue
                # Prepare train/test split
                # Get test data
                X_test: np.ndarray = big_X_inputs[i]
                y_test: np.ndarray = big_y_inputs[i]
                if testing_sets and not any(
                    [ts in test_dataset for ts in testing_sets]
                ):
                    print(
                        f"Skipping subject {test_subject} from dataset {test_dataset} as it's not in testing sets."
                    )
                    continue

                # Check if test dataset is not in training sets (optimization case)
                test_dataset_not_in_training = training_sets and test_dataset not in np.unique(training_sets)
                cache_key = (test_dataset, mc_i)
                
                if test_dataset_not_in_training:
                    # Use cached model if available, otherwise train once for this dataset
                    if cache_key in cached_models:
                        print(f"Using cached model for dataset {test_dataset} (MC {mc_i+1})")
                        model = cached_models[cache_key]
                        # Get training data configuration (same for all subjects from this test dataset)
                        train_indices = np.isin(dataset_array, training_sets)
                        X_train: np.ndarray = big_X_inputs[train_indices]
                        y_train: np.ndarray = big_y_inputs[train_indices]
                        sets_train: np.ndarray = dataset_array[train_indices]
                        train_ids = subject_ids[train_indices]
                    else:
                        # Train model once for this test dataset
                        print(f"Training single model for test dataset {test_dataset} (not in training sets)")
                        train_indices = np.isin(dataset_array, training_sets)
                        X_train: np.ndarray = big_X_inputs[train_indices]
                        y_train: np.ndarray = big_y_inputs[train_indices]
                        sets_train: np.ndarray = dataset_array[train_indices]
                        train_ids = subject_ids[train_indices]
                        
                        X_val = None
                        y_val = None
                        split_seed = self.config.run_seed + mc_i \
                            if self.config.run_seed is not None else None
                        
                        # Train the model
                        row_data, roc_data, y_pred_prob, y_pred_class, model = (
                            self._run_single_iteration(
                                X_train=X_train,
                                y_train=y_train,
                                X_test=X_test,
                                y_test=y_test,
                                X_val=X_val,
                                y_val=y_val,
                                training_metrics=training_metrics,
                                loss=plearn.MaskedMetrics.masked_focal_loss,
                                ids_test=np.array([test_subject]),
                                ids_train=train_ids,
                                sets_train=sets_train,
                                test_key=test_key_i,
                                roc_legend_key=roc_legend_key,
                                training_sets=training_sets,
                                testing_sets=[test_dataset],
                                epochs=self.config.epochs,
                                batch=self.config.batch,
                                fit_seed=split_seed,
                            )
                        )
                        # Cache the trained model for reuse
                        cached_models[cache_key] = model
                else:
                    # Original LOO logic: train model excluding current test subject
                    train_indices = np.array(range(len(big_X_inputs))) != i
                    if training_sets:
                        # filter out those training sets that are not in the training_sets list
                        train_indices = train_indices & np.isin(
                            dataset_array, training_sets
                        )
                    X_train: np.ndarray = big_X_inputs[train_indices]
                    y_train: np.ndarray = big_y_inputs[train_indices]
                    sets_train: np.ndarray = dataset_array[train_indices]
                    train_ids = subject_ids[train_indices]
                    if test_subject in train_ids:
                        print(f"Dropping {test_subject} from training set as it's also in test set.")
                        subject_mask = train_ids != test_subject
                        X_train = X_train[subject_mask]
                        y_train = y_train[subject_mask]
                        sets_train = sets_train[subject_mask]
                        train_ids = train_ids[subject_mask]

                    X_val = None
                    y_val = None

                    # MARK: Random iteration for loop
                    if test_key_i in roc_curves:
                        print(f"Skipping {test_key_i} as it's already been computed.")
                        continue
                    split_seed = self.config.run_seed + mc_i \
                        if self.config.run_seed is not None else None
                    row_data, roc_data, y_pred_prob, y_pred_class, model = (
                        self._run_single_iteration(
                            X_train=X_train,
                            y_train=y_train,
                            X_test=X_test,
                            y_test=y_test,
                            X_val=X_val,
                            y_val=y_val,
                            training_metrics=training_metrics,
                            loss=plearn.MaskedMetrics.masked_focal_loss,
                            ids_test=np.array([test_subject]),
                            ids_train=train_ids,
                            sets_train=sets_train,
                            test_key=test_key_i,
                            roc_legend_key=roc_legend_key,
                            training_sets=training_sets,
                            testing_sets=[test_dataset],
                            epochs=self.config.epochs,
                            batch=self.config.batch,
                            fit_seed=split_seed,
                        )
                    )
                
                # For cached models, we need to run inference on the current test subject
                if test_dataset_not_in_training and cache_key in cached_models and cached_models[cache_key] == model:
                    # Run inference only (model was already trained and cached)
                    if test_key_i in roc_curves:
                        print(f"Skipping {test_key_i} as it's already been computed.")
                        continue
                    
                    # Use cached model to evaluate current test subject
                    print(f"Evaluating cached model on test subject {test_subject}")
                    
                    # Run model prediction 
                    X_eval = X_test[None, ...] if X_test.ndim < X_train.ndim else X_test
                    y_test_logits = model(X_eval, training=False)
                    y_test_proba = tf.nn.softmax(y_test_logits, axis=-1).numpy()
                    
                    # For binary classification, we need the threshold from training
                    # We'll use a default threshold of 0.5 since we don't have training data threshold for cached models
                    default_threshold = 0.5
                    
                    y_pred_class, y_pred_prob, metrics = plearn.evaluate_predictions(
                        y_test=y_test,
                        y_pred=y_test_proba,
                        class_info=get_class_info(self.config.num_classes),
                        sleep_threshold=default_threshold,
                        sleep_class_label=SLEEP_CLASS,
                        wake_class_label=WAKE_CLASS,
                        from_logits=False,
                        num_classes=self.config.num_classes,
                    )
                    
                    # Build row_data using the same structure as _run_single_iteration
                    training_datasets_combined = "+".join([ds for ds in training_sets])
                    testing_datasets_combined = "+".join([test_dataset])
                    row_data = {
                        "unique_key": test_key_i,
                        "roc_legend_key": roc_legend_key,
                        "test_ids": "+".join(np.array([test_subject]).astype(str).tolist()),
                        "test_dataset": testing_datasets_combined,
                        "train_dataset": training_datasets_combined,
                        "commit_hash": self.commit_hash,
                        "run_start_time": self.start_time,
                        "fit_seed": self.config.run_seed + mc_i if self.config.run_seed is not None else None,
                        **metrics,
                    }
                    
                    # Create ROC data
                    roc_data = self.compute_roc_data(
                        y_test=y_test,
                        y_test_proba=y_test_proba,
                        legend_key=roc_legend_key,
                        test_ids=np.array([test_subject]),
                    )
                    
                    # For cached models, save a copy of the model for this test subject as well
                    # (for consistency with the original behavior where each subject gets its own model file)
                    model_save_path = self.training_artifacts / "final" / f"{test_key_i}.keras"
                    os.makedirs(model_save_path.parent, exist_ok=True)
                    model.save(model_save_path)
                    print(f"Cached model saved to {model_save_path}")

                row_data = {
                    **row_data,
                    "mc_iter": mc_i + 1,
                    "subject_id": test_subject,
                }

                self.add_result_row(row_data)
                roc_curves[test_key_i] = roc_data
                self.save_roc_data(
                    roc_curves, fpr_to_mark=None, save_npz=True, plot_curves=True
                )

                self.make_violin_plot(
                    x_col="test_dataset", y_col="wake_accuracy", hue_col="train_dataset"
                )

                # Optional: print memory usage
                if i % 2 == 0:
                    import psutil

                    process = psutil.Process()
                    print(
                        f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB"
                    )

                # if mc_i == 0:
                if True:
                    plot_save_path = hypno_dir / f"{test_key}_hypno_{self.config.tag}_{mc_i}.png"
                    # Plot results
                    test_features = X_test
                    y_pred_prob = (
                        y_pred_prob[0] if y_pred_prob.shape[0] == 1 else y_pred_prob
                    )
                    # if self.config.num_classes<= 2:
                    #     y_pred_prob = y_pred_prob[
                    #         ..., -1
                    #     ]  # Get probabilities for the sleep class
                    y_test = y_test[0] if y_test.shape[0] == 1 else y_test
                    accel_df = all_features[test_key].accel_df
                    if accel_df[TIMESTAMP_COL].iloc[0] > 1e9:
                        accel_df[TIMESTAMP_COL] /= 1000  # Convert to seconds if needed
                    try:
                        sleep_threshold = row_data.get("threshold", None)
                        if sleep_threshold is not None:
                            wake_threshold = 1 - sleep_threshold
                        else:
                            wake_threshold = None
                        plotting.plot_subject_results(
                            subject_id=test_subject,
                            accel_df=accel_df,
                            features=test_features,
                            feature_times=big_time,
                            y_pred_prob=y_pred_prob,
                            true_psg=y_test,
                            y_pred_class=y_pred_class,
                            num_classes=self.config.num_classes,
                            class_names=get_class_names(self.config.num_classes),
                            optimal_threshold=wake_threshold,
                            wake_accuracy=row_data.get("wake_accuracy", None),
                            sleep_accuracy=row_data.get("sleep_accuracy", None),
                            save_path=plot_save_path,
                            dataset_name=test_dataset,
                        )
                    except Exception as e:
                        print(f"Error plotting results for {test_key}: {e}")
                        raise e

                    plt.close("all")

                self.print_memory_usage()
                print(
                    f"ROC data: {putils.get_memory_size(roc_curves, units="kb"):.1f} kb"
                )

        # Print summary of model architecture
        summary_model = self.create_model(input_shape=big_X_inputs[0].shape)
        summary_model.summary()

        return results


    def add_new_leave_k_out_fixed_mc(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        """Perform leave-k-out cross-validation over union of all subjects."""
        banner = "*" * 50
        print(banner)
        print(
            f"Running leave-k-out cross-validation with k={self.config.k_new} and {self.config.mc_iter} Monte Carlo iterations."
        )
        print(banner)
        unique_keys = list(all_features.keys())

        subject_ids, big_X_inputs, big_y_inputs, big_time, dataset_array = (
            self.prepare_data_arrays(all_features, unique_keys)
        )

        # save these inputs
        np.savez_compressed(
            self.get_training_data_path(),
            X=big_X_inputs,
            y=big_y_inputs,
            time=big_time,
            datasets=dataset_array,
            subject_ids=subject_ids,
        )

        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        training_sel = (
            np.isin(dataset_array, training_sets)
            if training_sets
            else np.ones(len(dataset_array), dtype=bool)
        )
        testing_sel = (
            np.isin(dataset_array, testing_sets)
            if testing_sets
            else np.ones(len(dataset_array), dtype=bool)
        )

        training_X = big_X_inputs[training_sel]
        training_y = big_y_inputs[training_sel]
        training_sets_array = dataset_array[training_sel]
        training_ids = subject_ids[training_sel]

        testing_X = big_X_inputs[testing_sel]
        testing_y = big_y_inputs[testing_sel]
        testing_sets_array = dataset_array[testing_sel]
        testing_ids = subject_ids[testing_sel]

        # Now perform leave-k-out CV
        roc_curves = {}
        self.load_csv_results(self.get_lko_add_n_path())
        roc_path = self.get_roc_path()
        if roc_path.exists():
            print(f"Loading existing ROC curves from {roc_path}")
            with np.load(roc_path, allow_pickle=True) as data:
                roc_curves = data["arr_0"].item()

        cv_tqdm = tqdm(total=len(big_X_inputs), desc="Cross-validation")

        def make_test_key(k: int, k_mc_i: int, add_mc_i: int, added: int) -> str:
            """Create a unique test key for the current iteration."""
            return f"{self.config.tag}_{k}_lo_{k_mc_i+1}_of_{self.config.leave_k_out_mc_iter}_add_{added}_mc_{add_mc_i+1}_of_{self.config.mc_iter}"

        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if self.config.num_classes > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(self.config.num_classes):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=get_class_name(idx, self.config.num_classes)
                    )
                )
        # MARK: MC loop
        testing_n = len(testing_X)
        if isinstance(self.config.leave_k_out, int):
            self.config.leave_k_out = [self.config.leave_k_out]
        for k_mc_i in range(self.config.leave_k_out_mc_iter):
            for k in self.config.leave_k_out:
                # Prepare train/test split
                # Choose k subjects to leave out
                test_idx = np.random.choice(range(testing_n), k, replace=False)
                test_subject = testing_ids[test_idx]
                test_set_names = testing_sets_array[test_idx]
                X_test: np.ndarray = testing_X[test_idx]
                y_test: np.ndarray = testing_y[test_idx]
                idx_to_add = [i for i in range(testing_n) if i not in test_idx]
                # Get test data
                for mc_i in range(self.config.mc_iter):
                    for add_n in self.config.k_new:
                        if add_n < 0:
                            # allow for specifying how many to leave out with negative numbers
                            add_n = len(idx_to_add) + add_n
                        cv_tqdm.set_postfix(
                            {"MC Iter": (mc_i + 1, self.config.mc_iter)}
                        )
                        test_added_to_train = np.random.choice(
                            idx_to_add, add_n, replace=False
                        )
                        print(
                            f"Leaving out k={k} from testing set  for scoring. {test_subject}"
                        )
                        print(
                            f"Adding N={len(test_added_to_train)} from remaining testing set to training."
                        )

                        n_training_X = len(training_X)

                        X_train: np.ndarray = np.concatenate(
                            [training_X, testing_X[test_added_to_train]], axis=0
                        )
                        y_train: np.ndarray = np.concatenate(
                            [training_y, testing_y[test_added_to_train]], axis=0
                        )
                        sets_train: np.ndarray = np.concatenate(
                            [
                                training_sets_array,
                                testing_sets_array[test_added_to_train],
                            ],
                            axis=0,
                        )
                        ids_train: np.ndarray = np.concatenate(
                            [
                                training_ids,
                                subject_ids[testing_sel][test_added_to_train],
                            ],
                            axis=0,
                        )
                        # test_dataset: np.ndarray = f"Clinical {k}LO, tr: H+C"

                        test_key_i = f"{make_test_key(k=k, k_mc_i=k_mc_i, add_mc_i=mc_i, added=add_n)}"

                        str_n = f"{"0" if add_n < 10 else ""}{add_n}"
                        roc_legend_key = f"Tr: Add {str_n} (Test: {'+'.join(map(lambda t: DATA_SET_PRETTY_NAMES.get(t, t), np.unique(test_set_names).tolist()))})"
                        row_data, roc_data, *_ = self._run_single_iteration(
                            X_train=X_train,
                            y_train=y_train,
                            X_test=X_test,
                            y_test=y_test,
                            X_val=None,
                            y_val=None,
                            training_metrics=training_metrics,
                            loss=plearn.MaskedMetrics.masked_focal_loss,
                            ids_test=test_subject,
                            ids_train=ids_train,
                            sets_train=sets_train,
                            test_key=test_key_i,
                            roc_legend_key=roc_legend_key,
                            training_sets=training_sets,
                            testing_sets=testing_sets,
                            epochs=self.config.epochs,
                            batch=self.config.batch,
                            fit_verbose=0)
                        # custom mod for this scenario
                        row_data['roc_legend_key'] = f"Add {str_n}"
                        self.add_result_row(row_data)
                        self.make_violin_plot(
                            x_col="roc_legend_key",
                            y_col="wake_accuracy",
                            hue_col="test_dataset",
                        )
                        print(
                            f"ROC data: {putils.get_memory_size(roc_curves, units="kb"):.1f} kb"
                        )
                        # print(f"Head of ROC curve:")
                        # print(f"fpr: {roc_data['fpr'][:7]}"
                        #         f"\ntpr: {roc_data['tpr'][:7]}"
                        #         f"\nthresholds: {roc_data['thresholds'][:7]}")
                        roc_curves[test_key_i] = roc_data
                        self.save_roc_data(
                            roc_curves=roc_curves,
                            title=f"{'+'.join(map(lambda t: DATA_SET_PRETTY_NAMES.get(t, t), np.unique(test_set_names).tolist()))} ROC Curves",
                            save_npz=True,
                            plot_curves=True,
                        )

        # return the CSV
        return self.results

    def prepare_data_arrays(self, all_features, unique_keys):
        plearn.MaskedMetrics.num_classes = self.config.num_classes
        # First, prepare all sequences and find max length
        all_sequences_with_source = []
        subject_ids = []

        print("Preparing sequences for all subjects from all datasets...")
        feature_dt = None
        for unique_key in unique_keys:
            features = all_features[unique_key].features
            labels = all_features[unique_key].labels
            dataset_name = all_features[unique_key].dataset_name
            times = all_features[unique_key].feature_time
            subject_id = all_features[unique_key].subject_id

            print(
                f"Processing {unique_key} (dataset: {dataset_name}, subject: {subject_id}) "
                f"with input shaped like: {features.shape} and labels: {labels.shape}"
            )
            print("Unique labels:", np.unique(labels))

            # Add data validation
            assert not np.any(
                np.isnan(features)
            ), f"{unique_key}: features contains NaN values"
            assert not np.any(
                np.isinf(features)
            ), f"{unique_key}: features contains Inf values"
            assert not np.any(
                np.isnan(labels)
            ), f"{unique_key}: labels contains NaN values"
            assert not np.any(
                np.isinf(labels)
            ), f"{unique_key}: labels contains Inf values"

            # Debugging data statistics
            print(
                f">>> {unique_key} features stats: min={np.min(features)}, max={np.max(features)}, mean={np.mean(features)}"
            )
            print(f">>> {unique_key} unique labels: {np.unique(labels)}")

            all_sequences_with_source.append(
                plearn.ModelXY(
                    X=features, y=labels, time=times, data_set_name=dataset_name
                )
            )
            subject_ids.append(subject_id)

        big_X_inputs, big_y_trues, big_time, dataset_array = plearn.prepare_io(
            all_sequences_with_source,
            num_classes=self.config.num_classes,
        )

        return (
            np.array(subject_ids),
            big_X_inputs,
            big_y_trues,
            big_time,
            dataset_array,
        )

    def summarize_results(self, cv_results: pd.DataFrame, hist_path=None, cm_path=None):
        """Summarize cross-validation results with dataset breakdown."""
        all_metrics = cv_results

        # Plot performance histograms
        hist_path = (
            self.output_dir / "performance_histograms.png"
            if hist_path is None
            else hist_path
        )
        plotting.plot_sleep_wake_performance(
            all_metrics, save_path=hist_path, dataset_pretty_names=DATA_SET_PRETTY_NAMES
        )

        # Print summary statistics
        print("\n" + "=" * 50)
        print("CROSS-VALIDATION SUMMARY")
        print("=" * 50)

        # Overall statistics
        try:
            print(
                all_metrics[
                    [c for c in all_metrics.columns if "accuracy" in c]
                ].describe()
            )
        except Exception as e:
            print(f"Error summarizing results: {e}")
            print("Metrics may not be available or improperly formatted.")

        return pd.DataFrame(all_metrics)
