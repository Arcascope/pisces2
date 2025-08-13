import sys

sys.path.append("scripts")
from typing import List
import gc
import time
from pathlib import Path
import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score
from scripts.pisces2_scoring import *
import pisces2
import pisces2.plotting as plotting
import pisces2.data_sets as pds
import pisces2.learning as plearn

from pisces2_scoring import SleepClassifier, CLASS_WEIGHTS

internal_healthy_name = "walch_et_al"
internal_clinical_name = "hf_disordered"
# relative to the root where the script/jupyter server is running... assumed running in pisces2/
results_dir = Path("32_hz_1024_nfft")

healthy_models_dir = results_dir / "train_healthy" / "final_models"
clinical_models_dir = results_dir / "train_healthy_clinical" / "final_models"

# new dir for our analysis
cross_impacts_output_dir = results_dir / "cross_impacts_analysis"
os.makedirs(cross_impacts_output_dir, exist_ok=True)

def load_keras_model(model_path: Path) -> keras.Model:
    model = keras.models.load_model(model_path, compile=False)
    return model


def load_saved_model(
    subject_id: str, data_set_name: str, trained_on_clinical: bool = False
) -> keras.Model:
    models_dir = clinical_models_dir if trained_on_clinical else healthy_models_dir
    model_path = models_dir / f"model_{data_set_name}_{subject_id}.keras"
    model = load_keras_model(model_path)
    return model


def raw_output_to_sleep_proba(y_pred: np.ndarray) -> np.ndarray:
    """
    Convert raw output of the model to sleep probability.
    """
    return 1 - tf.nn.softmax(y_pred, axis=-1).numpy()[..., 0]


import pisces2.scoring as pscore


def find_threshold(
    y_true: np.ndarray, sleep_proba: np.ndarray, target_accuracy: float = 0.93
):
    return pscore.ThresholdFinder.find_optimal_threshold_binary_search(
        y_true=y_true,
        y_pred=sleep_proba,
        target_class=1,
        target_accuracy=target_accuracy,
        from_logits=False,
    )

@dataclass
class CrossImpacts:
    before_training: np.ndarray
    after_training: np.ndarray

class CrossImpactCalculator:
    """Computes the cross impact matrix in the above markdown cell. Caches the re-trained models so as to not waste time repeatedly training the same pretrained weights on H + [c_i]"""

    def __init__(
        self,
        healthy_X: np.ndarray,
        healthy_y: np.ndarray,
        clinical_X: np.ndarray,
        clinical_y: np.ndarray,
        clinical_ids: np.ndarray | None = None,
        clinical_subject_model: str = "AWS012",
        metric: str = "auc"
    ):
        self.should_scramble = False
        self.healthy_X = healthy_X
        self.clinical_X = clinical_X
        # the labels can come as 4-class PSG, or maybe pre-binarized. Either way, -1s are masked timestamps.
        self.healthy_y = healthy_y
        self.clinical_y = clinical_y
        self.clinical_ids = clinical_ids
        # binary are used many many times, cache these values
        self.healthy_y_binary = CrossImpactCalculator._binarize_y_stages(healthy_y)
        self.clinical_y_binary = CrossImpactCalculator._binarize_y_stages(clinical_y)
        self.metric = metric
        self.cross_impacts = CrossImpacts(
            before_training=self.get_zeros_matrix(),
            after_training=self.get_zeros_matrix(),
        )
        self.base_model_id = clinical_subject_model
        self.model_cache = {
            None: self.healthy_model
        }

        # This is a dict of {int|None: float} where the key is:
        # - None: the WASA 95% threshold for healthy model on healthy data
        # - int: the WASA 95% threshold for the model re-trained with the healthy data.
        self.wasa_95_thresholds = {}
        self.wasa_95_thresholds[None] = self._compute_wasa_95_threshold(
            self.healthy_model, self.healthy_y_binary, self.healthy_X
        )

        # control TF/training. Defaults are probably fine, but nice to be updatable from top-level object.
        self.tf_verbose = 0
        self.training_epochs = 10
        self.training_batch = 8
        self.initial_lr = 1e-4
    
    def get_zeros_matrix(self) -> np.ndarray:
        return np.zeros((len(self.clinical_X), len(self.clinical_X)))

    @property
    def healthy_model(self) -> keras.Model:
        # This is the value for the key "None".
        # Try to get this value; if you can't then load it from the disk.
        return self.model_cache.get(
            key=None,
            default=load_saved_model(
                subject_id=self.base_model_id,
                data_set_name=internal_clinical_name,
                trained_on_clinical=False
            )
        )

    def model_for(self, c_idx: int | None) -> keras.Model:
        if c_idx is None:
            return self.healthy_model
        return self.model_cache.get(c_idx, load_keras_model(self.model_path_for(c_idx)))

    def _model_path(self) -> Path:
        return Path(f"{self.base_model_id}_cross_impact_models")

    def model_path_for(self, c_idx: int) -> Path:
        return self._model_path() / f"{c_idx}_trained.keras"

    @staticmethod
    def _binarize_y_stages(y: np.ndarray) -> np.ndarray:
        return np.where(y > 0, 1, y)

    def _compute_wasa_95_threshold(
        self, model: keras.Model, y_true: np.ndarray, input_X: np.ndarray
    ) -> float:

        y_pred = model(input_X, training=False)
        return find_threshold(
            y_true=y_true,
            sleep_proba=raw_output_to_sleep_proba(y_pred),
            target_accuracy=0.95,
        )

    def _train_model_with_clinical_subject(self, c_idx: int):
        # Combine healthy and clinical data for training
        
        combined_X = self.healthy_X_with(c_idx, scramble=self.should_scramble)
        combined_y = self.healthy_y_with(c_idx, scramble=self.should_scramble)

        # Train a new model on the combined data
        model = self._train_model(combined_X, combined_y)
        if not self._model_path().exists():
            self._model_path().mkdir(parents=True, exist_ok=True)
        model.save(self.model_path_for(c_idx))
        # Cache that we have trained the model-- we load weights from disk every time
        self.model_cache[c_idx] = True

    def _train_model(self, X: np.ndarray, y: np.ndarray) -> keras.Model:
        # make a copy of the healthy model
        model_copy = keras.models.clone_model(self.healthy_model)
        model_copy.set_weights(self.healthy_model.get_weights())
        # add masked focal loss to the model
        plearn.MaskedMetrics.num_classes = 4
        plearn.MaskedMetrics.focal_alpha = CLASS_WEIGHTS
        model_copy.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=self.initial_lr, gradient_accumulation_steps=20
            ),
            loss=plearn.MaskedMetrics.masked_focal_loss,
            metrics=(
                [
                    plearn.MaskedMetrics.get_class_accuracy(i, n)
                    for i, n in enumerate(["wake", "light", "deep", "rem"])
                ]
                if self.tf_verbose
                else []
            ),
        )
        model_copy.fit(
            X,
            y,
            epochs=self.training_epochs,
            batch_size=self.training_batch,
            validation_split=0.0,
            verbose=self.tf_verbose,
        )
        return model_copy

    def _get_trained_model(self, new_idx: int) -> keras.Model:
        # Check if the model is already trained
        if new_idx in self.model_cache:
            # load from disk, or cache
            return self.model_for(c_idx=new_idx)
        # If not, train the model
        start_time = time.time()
        self._train_model_with_clinical_subject(new_idx)
        end_time = time.time()
        return self.model_for(c_idx=new_idx)

    def compute_delta(self, add_to_training: int, eval_idx: int):
        # Compute the delta between the predictions of the models for subjects i and j

        wake_acc_base = self.compute_base_performance(
            eval_idx)
        wake_acc_i = self.compute_trained_performance(
            add_to_training, eval_idx)

        return wake_acc_i - wake_acc_base

    def compute_base_performance(self, eval_idx: int) -> float:
        """Compute the wake accuracy of the base model (healthy model) on a given clinical subject."""
        # return 0.0
        model_base = self.model_for(None)

        preds_base = model_base(self.clinical_X[eval_idx][None, ...], training=False)
        preds_base_proba = raw_output_to_sleep_proba(preds_base)[0]

        if self.metric.startswith("wasa"):
            return self._compute_wake_accuracy(
                y_proba=preds_base_proba,
                y_true=self.clinical_y_binary[eval_idx],
                threshold=self._get_wasa_threshold(eval_idx, model_base)
            )
        elif self.metric == "auc":
            return self._compute_auc(
                y_proba=preds_base_proba,
                y_true=self.clinical_y_binary[eval_idx]
            )
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def compute_trained_performance(self, added_idx: int, eval_idx: int) -> float:
        model = self._get_trained_model(added_idx)
        preds = model(self.clinical_X[eval_idx][None, ...], training=False)
        preds_proba = raw_output_to_sleep_proba(preds)[0]

        if self.metric.startswith("wasa"):
            return self._compute_wake_accuracy(
                y_proba=preds_proba,
                y_true=self.clinical_y_binary[eval_idx],
                threshold=self._get_wasa_threshold(eval_idx, model)
            )
        elif self.metric == "auc":
            return self._compute_auc(
                y_true=self.clinical_y_binary[eval_idx],
                y_proba=preds_proba
            )
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
        
    def _compute_auc(self, y_true, y_proba) -> float:
        y_true_no_mask = y_true >= 0
        y_true = y_true[y_true_no_mask]
        y_proba = y_proba[y_true_no_mask]
        return roc_auc_score(
            y_true=y_true,
            y_score=y_proba
        )

    def _compute_wake_accuracy(self, y_proba: np.ndarray, y_true: np.ndarray, threshold: float) -> float:
        binary_preds_base = self._binary_prediction(
            y_proba, threshold
        )

        return self._wake_accuracy(
            binary_preds_base, y_true
        )
    
    def _wake_accuracy(
        self, binary_predictions: np.ndarray, binary_true: np.ndarray
    ) -> float:
        """class 0 is wake, returns class 0 accuracy"""
        return (binary_predictions[binary_true == 0] == 0).mean()

    def _get_wasa_threshold(self, clinical_idx: int | None, model: keras.Model, force_recompute: bool = True) -> float:
        if force_recompute or (clinical_idx not in self.wasa_95_thresholds):
            self.wasa_95_thresholds[clinical_idx] = self._compute_wasa_95_threshold(
                model=model,
                y_true=self.healthy_y_with(clinical_idx, binarized=True, scramble=self.should_scramble),
                input_X=self.healthy_X_with(clinical_idx, scramble=self.should_scramble),
            )
        return self.wasa_95_thresholds[clinical_idx]
    

    def healthy_X_with(self,
                       clinical_idx: int | None,
                       scramble: bool = False) -> np.ndarray:
        if clinical_idx is None:
            return self.healthy_X
        this_clinical_X = self.clinical_X[clinical_idx : clinical_idx + 1]
        if scramble:
            # make overly sensitive to wake
            this_clinical_X /= 50.0
        hc_cat = np.concatenate(
            (self.healthy_X, this_clinical_X), axis=0
        )
        # return this_clinical_X
        return hc_cat

    def healthy_y_with(
        self,
        clinical_idx: int | None,
        binarized: bool = False,
        scramble=False
    ) -> np.ndarray:
        if binarized:
            healthy_y = self.healthy_y_binary
            clinical_y = self.clinical_y_binary
        else:
            healthy_y = self.healthy_y
            clinical_y = self.clinical_y
        if clinical_idx is None:
            return healthy_y
        this_clinical_y = clinical_y[clinical_idx : clinical_idx + 1]
        if scramble:
            this_clinical_y = np.where(this_clinical_y >= 0,
                np.where(this_clinical_y == 0, 1, 0),
                this_clinical_y)

        hc_cat = np.concatenate(
            (healthy_y, this_clinical_y), axis=0
        )
        # return hc_cat
        # return this_clinical_y
        return hc_cat

    def _binary_prediction(self, y_proba: np.ndarray, threshold: float) -> np.ndarray:
        return (y_proba >= threshold).astype(int)
    
    def compute_cross_impacts(self, monitor_png: str | None) -> CrossImpacts:
        """Computes the WASA before and after training, for each subject and the associated model. Returns a dict mapping clinical subject id to 
        {
            "before_training": np.ndarray,
            "after_training": np.ndarray
        }"""
        stdio = sys.stdout
        for ev_idx in tqdm(range(len(self.clinical_X)), desc="Computing Base Wake Acc", file=stdio):
            self.cross_impacts.before_training[:, ev_idx] = self.compute_base_performance(eval_idx=ev_idx)
        for added_idx in tqdm(range(len(self.clinical_X)), desc="Computing Cross Impacts", file=stdio):
            for ev_idx in range(len(self.clinical_X)):
                self.cross_impacts.after_training[added_idx, ev_idx] = self.compute_trained_performance(added_idx=added_idx, eval_idx=ev_idx)
            if monitor_png is not None:
                self._monitor_cross_impacts(monitor_png, before_training=self.cross_impacts.before_training, after_training=self.cross_impacts.after_training)
            idstr = self.clinical_ids[added_idx] if self.clinical_ids is not None else str(added_idx)

        return self.cross_impacts

    def _monitor_cross_impacts(self, 
                               monitor_png: str, 
                               before_training: np.ndarray,
                               after_training: np.ndarray):
        """Monitor the cross impacts by saving a heatmap of the cross impact matrix."""
        fig, ax = plt.subplots(nrows=2, figsize=(10, 8))
        from matplotlib.colors import TwoSlopeNorm
        delta_max = 0.4 if self.metric.startswith("wasa") else 0.15
        norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=delta_max)
        delta_plot = sns.heatmap(after_training - before_training,
                    annot=False,
                    cmap="coolwarm",
                    norm=norm,
                    ax=ax[0],
                    )
        colorbar = delta_plot.collections[0].colorbar
        colorbar.set_label(
            f"Delta {'Wake Accuracy' if self.metric.startswith('wasa') else 'AUC'}",
            fontsize=14)
        colorbar.set_ticks(
            np.concatenate(
                [np.arange(-1.0, 0.0, 0.2),
                np.linspace(0.0, delta_max, 5)]
            ))
        sns.heatmap(before_training, 
                    cmap="Grays",
                    ax=ax[1],
                    vmin=0.0,
                    vmax=1.0)
        titlestr = f"Cross Impact Matrix"
        # remove x mark labels from ax[0]
        ax[0].set_xticklabels([])
        ax[0].set_ylabel("Clinical Subject Added", fontsize=14)
        ax[1].set_xlabel("Evaluation Subject Index", fontsize=14)
        fig.tight_layout(pad=0.5)
        plt.savefig(monitor_png)
        plt.close()

    
    @property
    def cross_impact_matrix(self) -> np.ndarray | None:
        if self.cross_impacts is None:
            self.compute_cross_impacts()
        return self.cross_impacts.after_training - self.cross_impacts.before_training

def main():


    # copy from above, for sanity
    cv_npz = np.load(results_dir / "cv_inputs.npz", allow_pickle=True)
    X, y, times, datasets, subject_ids = (
        cv_npz["X"],
        cv_npz["y"],
        cv_npz["time"],
        cv_npz["datasets"],
        cv_npz["subject_ids"],
    )
    healthy_set = datasets == internal_healthy_name
    clinical_set = datasets == internal_clinical_name
    clinical_ids = subject_ids[clinical_set]
    calculators = {}
    for cid in clinical_ids:
        print(f"WORKING ON {cid}")
        before_training_path = cross_impacts_output_dir / f"{cid}_before_training.npy"
        after_training_path = cross_impacts_output_dir / f"{cid}_after_training.npy"
        ci_calculator = CrossImpactCalculator(
            healthy_X=X[healthy_set],
            healthy_y=y[healthy_set],
            clinical_X=X[clinical_set],
            clinical_y=y[clinical_set],
            clinical_subject_model=cid
        )
        if after_training_path.exists():
            ci_calculator.cross_impacts.before_training = np.load(before_training_path)
            ci_calculator.cross_impacts.after_training = np.load(after_training_path)
            continue

        ci_calculator.training_epochs = 30

        impacts = ci_calculator.compute_cross_impacts(monitor_png=cross_impacts_output_dir/ f"{cid}_cross_impact_monitor.png")
        # calculators[cid] = ci_calculator
        np.save(before_training_path, impacts.before_training)
        np.save(after_training_path, impacts.after_training)

        # aggressively clean up memory between runs
        del ci_calculator
        gc.collect()
        keras.backend.clear_session()


if __name__ == "__main__":
    main()