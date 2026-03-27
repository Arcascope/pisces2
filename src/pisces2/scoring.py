"""Sleep/wake scoring utilities: threshold optimisation, prediction evaluation, and CSV logging."""

import csv
import os
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import tensorflow as tf

from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from pisces2.utils import to_numpy


TST_ERROR_COL = "tst_error"
TRUE_SLEEP_COL = "true_sleep_minutes"
PRED_SLEEP_COL = "pred_sleep_minutes"
TRUE_WAKE_COL = "true_wake_minutes"
PRED_WAKE_COL = "pred_wake_minutes"

TST_ERROR_COL = "tst_error"
TRUE_SLEEP_COL = "true_sleep_minutes"


class ThresholdFinder:
    """Find a probability threshold for a target class that achieves a desired accuracy.

    Two strategies are provided: brute-force grid search and binary search.
    Both operate on binary classification (one class vs. rest).
    """
    @staticmethod
    def find_optimal_threshold_brute_force(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_class: int,
        target_accuracy: float = 0.95,
        n_thresholds: int = 2999,
        from_logits: bool = True,
        verbose: bool = False,
    ) -> float | None:
        """Find threshold that achieves target performance on specified metric (binary only).

        y_pred_logits: logits for the target class, not probabilities
        y_true: true labels, -1 for masked values
        target_class: class to optimize
        """

        # Convert logits to probabilities
        if from_logits:
            y_pred_prob = tf.sigmoid(y_pred).numpy().flatten()
        else:
            y_pred_prob = (
                y_pred.flatten()
                if isinstance(y_pred, np.ndarray)
                else y_pred.numpy().flatten()
            )

        # Filter out masked values
        mask = y_true != -1
        y_true_filtered = y_true[mask]
        target_mask = y_true_filtered == target_class
        if np.sum(target_mask) == 0:
            if verbose:
                print(
                    f"find_optimal_threshold_brute_force: No instances of target class found out of {len(y_true_filtered)}, returning threshold 1.0"
                )
                print("np.unique(y_true_filtered):", np.unique(y_true_filtered))
            return 1.0
        y_pred_filtered = y_pred_prob[mask]

        # Try different thresholds
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        best_threshold = 0.5
        best_diff = float("inf")

        for thresh in thresholds:
            y_pred_binary = (y_pred_filtered > thresh).astype(int)

            # Calculate accuracy for target class
            thresh_accuracy = np.mean(
                y_pred_binary[target_mask] == y_true_filtered[target_mask]
            )

            if verbose:
                print(f"Threshold: {thresh:.3f}, Accuracy: {thresh_accuracy:.3f}")
            diff = abs(thresh_accuracy - target_accuracy)
            if diff < best_diff:
                best_diff = diff
                best_threshold = thresh

        return best_threshold

    @staticmethod
    def find_optimal_threshold_binary_search(
        y_true: np.ndarray,
        y_pred: np.ndarray | tf.Tensor,
        target_class: int,
        target_accuracy: float = 0.95,
        from_logits: bool = False,
        verbose: bool = False,
    ) -> float | None:
        """Find threshold that achieves target performance on specified metric (binary only)."""

        # Convert logits to probabilities
        # elements here represent the probability of the target class
        y_pred_prob = to_numpy(
            tf.softmax(y_pred, axis=-1) if from_logits else y_pred
        ).flatten()

        # Filter out masked values
        y_true = to_numpy(y_true).flatten()
        mask = y_true >= 0  # unmasked values
        # apply the mask to both y_true and y_pred_prob, so target_mask and y_pred_filtered have the same length
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred_prob[mask]
        target_mask = y_true_filtered == target_class
        if np.sum(target_mask) == 0:
            return 1.0  # want no instances returned, ever

        # Binary search for optimal threshold
        eps = np.finfo(np.float32).eps
        low, high = eps, 1 - eps
        best_threshold = None
        best_accuracy = 0.0

        while low <= high:
            mid = (low + high) / 2
            # Convert probabilities to binary predictions
            y_pred_binary = (y_pred_filtered > mid).astype(int)
            y_pred_correct = y_pred_binary[target_mask]

            # Calculate accuracy for target class
            # This is just the sum of correct predictions divided by the number of target class instances
            # Since the length is the number of target class instances, this is the accuracy
            threshold_accuracy = np.mean(y_pred_correct)
            if verbose:
                print(f"Threshold: {mid:.3f}, Accuracy: {threshold_accuracy:.3f}")
            # Guessing too many positives
            # Need to raise the threshold
            if best_threshold is None or np.abs(
                threshold_accuracy - target_accuracy
            ) < np.abs(best_accuracy - target_accuracy):
                best_accuracy = threshold_accuracy
                best_threshold = mid
            if threshold_accuracy > target_accuracy:
                low = mid + eps
            else:
                high = mid - eps

            # Thinking through this:
            # If we guess all positives (e.g. threshold = 0.0), we will have 100% accuracy on the target class
            # As we exclude more positives (e.g. raise the threshold), the accuracy will drop.
            # At threshold 1.0, there are no positives predicted, so accuracy is 0.
            # So we move from too high accuracy (increasing threshold) to too low accuracy (decreasing threshold).

        return best_threshold


def stage_probabilities_to_sleep(
    y_pred_proba: np.ndarray, wake_class: int = 0
) -> np.ndarray:
    """Convert multi-class stage probabilities to a single sleep probability.

    Returns ``1 - P(wake)`` so that higher values indicate greater confidence
    that the epoch is some form of sleep.
    """
    sleep_proba = 1 - y_pred_proba[..., wake_class]
    return sleep_proba


def argmax_with_wake_preference(
    y_pred_proba,
    threshold_for_sleep: float,
    wake_class: int = 0,
):
    """Argmax prediction with a tunable bias toward wake.

    If ``P(sleep) <= threshold_for_sleep`` the epoch is classified as wake;
    otherwise the most probable non-wake class is chosen.
    """
    sleep_proba = 1 - y_pred_proba[..., wake_class]
    wake_pred = sleep_proba <= threshold_for_sleep
    # most likely prediction from the sleep classes
    y_pred_classes = 1 + np.argmax(y_pred_proba[..., 1:], axis=-1)

    # now replace the wake predictions with the wake class, based on bias towards wake
    y_pred_classes = np.where(wake_pred, wake_class, y_pred_classes)
    return y_pred_classes


def evaluate_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    sleep_threshold: float | None,
    sleep_class_label: int,
    wake_class_label: int,
    num_classes: int,
    class_info: dict,
    from_logits: bool = True,
    psg_dt_minutes: float = 0.5,
):
    """Evaluate model predictions against ground-truth PSG labels.

    Args:
        y_test: Ground-truth labels (values < 0 are treated as masked).
        y_pred: Model output, shape ``(time, num_classes)`` or ``(1, time, num_classes)``.
        sleep_threshold: Probability threshold for the wake-vs-sleep decision, or None to use argmax.
        sleep_class_label: Integer label for the "sleep" superclass.
        wake_class_label: Integer label for wake (usually 0).
        num_classes: Number of classes.
        class_info: ``{int: str}`` mapping class indices to human-readable names.
        from_logits: If True, apply softmax to ``y_pred`` before evaluation.
        psg_dt_minutes: Duration of each epoch in minutes (default 0.5 = 30 s).

    Returns:
        Tuple of ``(y_pred_class, y_pred_prob, metrics)`` where *metrics* is a
        dict containing balanced accuracy, per-class accuracy/F1/counts, TST
        error, WASO, Cohen's kappa, and a binary confusion matrix.
    """
    class_names = list(class_info.values())
    y_pred = y_pred[0] if y_pred.shape[0] == 1 else y_pred

    # Multi-class classification
    y_pred_prob = tf.nn.softmax(y_pred, axis=-1).numpy() if from_logits else y_pred
    sleep_prob = stage_probabilities_to_sleep(y_pred_prob, wake_class=wake_class_label)
    if sleep_threshold is None:
        print("WARNING: No sleep threshold provided, defaulting to argmax")
    # Use a threshold to pick out the wake, then go with most likely
    y_pred_class = (
        np.argmax(y_pred_prob, axis=-1)
        if sleep_threshold is None
        else argmax_with_wake_preference(
            y_pred_prob,
            threshold_for_sleep=sleep_threshold,
            wake_class=wake_class_label,
        )
    )

    y_test_flat = y_test.flatten() if y_test.ndim > 1 else y_test
    y_pred_class_flat = y_pred_class.flatten()

    # Filter out masked values
    mask = y_test_flat >= 0
    y_true_filtered = y_test_flat[mask].astype(int)
    y_pred_filtered = y_pred_class_flat[mask]

    metrics: Dict[str, float | np.ndarray] = {
        "overall_accuracy": (
            balanced_accuracy_score(y_true_filtered, y_pred_filtered)
            if len(y_true_filtered) > 0
            else 0
        )
    }

    # Per-class accuracies
    for i, class_name in enumerate(class_names):
        class_mask = y_true_filtered == i
        metrics[f"{class_name.lower()}_count"] = int(np.sum(class_mask))
        if np.sum(class_mask) > 0:
            class_acc = np.mean(y_pred_filtered[class_mask] == i)
            metrics[f"{class_name.lower()}_accuracy"] = class_acc
        else:
            metrics[f"{class_name.lower()}_accuracy"] = 0.0
        class_pred_count = int(np.sum(y_pred_filtered == i))
        metrics[f"{class_name.lower()}_pred_count"] = class_pred_count

    # compute a sleep accuracy by bundling all non-wake together
    # note we have already removed masked timestamps,
    # so != wake_class_label is equivalent to "> 0" when wake is 0.
    sleep_mask = y_true_filtered != wake_class_label
    sleep_pred_filtered = y_pred_filtered != wake_class_label
    metrics["threshold"] = float(sleep_threshold) if sleep_threshold is not None else float("nan")
    metrics["sleep_accuracy"] = np.mean(sleep_pred_filtered[sleep_mask])
    true_sleep_time = np.sum(sleep_mask) * psg_dt_minutes
    pred_sleep_time = np.sum(sleep_pred_filtered) * psg_dt_minutes
    tst_error = true_sleep_time - pred_sleep_time

    metrics[TST_ERROR_COL] = float(tst_error)

    metrics[PRED_SLEEP_COL] = float(pred_sleep_time)
    metrics[TRUE_SLEEP_COL] = float(true_sleep_time)

    # now repeat for wake
    wake_mask = (y_true_filtered == wake_class_label).astype(int)
    wake_pred_filtered = y_pred_filtered == wake_class_label
    true_wake_time = np.sum(wake_mask) * psg_dt_minutes
    pred_wake_time = np.sum(wake_pred_filtered) * psg_dt_minutes
    metrics[PRED_WAKE_COL] = float(pred_wake_time)
    metrics[TRUE_WAKE_COL] = float(true_wake_time)

    # wake after sleep onset (WASO)
    # count the number of wake epochs between the first and last sleep epoch

    if np.sum(sleep_mask) > 0:
        sleep_indices = np.where(sleep_mask)[0]
        first_sleep_idx = sleep_indices[0]
        last_sleep_idx = sleep_indices[-1]
        waso_count = np.sum(wake_mask[first_sleep_idx : last_sleep_idx + 1])
        waso = waso_count * psg_dt_minutes
    else:
        waso = 0.0
        waso_count = 0
    metrics["true_waso_count"] = int(waso_count)
    metrics["true_waso_minutes"] = float(waso)

    # repeat for predicted WASO
    if np.sum(sleep_pred_filtered) > 0:
        sleep_pred_indices = np.where(sleep_pred_filtered)[0]
        first_sleep_pred_idx = sleep_pred_indices[0]
        last_sleep_pred_idx = sleep_pred_indices[-1]
        waso_pred_count = np.sum(
            wake_pred_filtered[first_sleep_pred_idx : last_sleep_pred_idx + 1]
        )
        waso_pred = waso_pred_count * psg_dt_minutes
    else:
        waso_pred = 0.0
        waso_pred_count = 0
    metrics["pred_waso_count"] = int(waso_pred_count)
    metrics["pred_waso_minutes"] = float(waso_pred)

    metrics["kappa"] = (
        cohen_kappa_score(sleep_mask, sleep_pred_filtered)
        if len(sleep_mask) > 0
        else 0.0
    )

    # 1-vs-rest F1 for each class
    for i, class_name in enumerate(class_names):
        y_true_i = (y_true_filtered == i).astype(int)
        y_pred_i = (y_pred_filtered == i).astype(int)
        metrics[f"{class_name.lower()}_f1"] = float(
            f1_score(y_true_i, y_pred_i, zero_division=0)
        )

    # Binary sleep-wake F1 (all non-wake = sleep)
    y_true_sw = (y_true_filtered != wake_class_label).astype(int)
    y_pred_sw = (y_pred_filtered != wake_class_label).astype(int)
    metrics["f1_sleep_wake"] = float(f1_score(y_true_sw, y_pred_sw, zero_division=0))

    # Binary wake/sleep confusion matrix
    wake_pred_mask = y_pred_filtered == wake_class_label
    wake_true_mask = y_true_filtered == wake_class_label
    sleep_true_mask = ~wake_true_mask
    sleep_pred_mask = ~wake_pred_mask

    wake_tp = int(np.sum(wake_true_mask & wake_pred_mask))
    wake_fp = int(np.sum(sleep_true_mask & wake_pred_mask))
    wake_tn = int(np.sum(sleep_true_mask & sleep_pred_mask))
    wake_fn = int(np.sum(wake_true_mask & sleep_pred_mask))

    metrics["wake_tp"] = wake_tp
    metrics["wake_fp"] = wake_fp
    metrics["wake_tn"] = wake_tn
    metrics["wake_fn"] = wake_fn

    # sleep TP/FP/TN/FN are the complement of wake's
    metrics["sleep_tp"] = wake_tn
    metrics["sleep_fp"] = wake_fn
    metrics["sleep_tn"] = wake_tp
    metrics["sleep_fn"] = wake_fp

    # Stage confusion matrix: cm_{true_name}_{pred_name}
    for i, true_class_name in enumerate(class_names):
        true_mask_i = y_true_filtered == i
        for j, pred_class_name in enumerate(class_names):
            pred_mask_j = y_pred_filtered == j
            metrics[f"cm_{true_class_name.lower()}_{pred_class_name.lower()}"] = int(
                np.sum(true_mask_i & pred_mask_j)
            )

    return y_pred_class, y_pred_prob, metrics


class CSVLogger:
    """Append-only CSV logger for per-subject evaluation results."""

    def __init__(self, filepath: str | None, fieldnames: List[str]):

        self.fieldnames = fieldnames
        self.output_dir = None
        if filepath is not None:
            self.filepath = Path(filepath)
            self.output_dir = self.filepath.parent
            os.makedirs(self.output_dir, exist_ok=True)
            if not self.filepath.exists():
                # don't knock out existing records or add extra headers.
                with open(self.filepath, mode="w") as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                    writer.writeheader()

    @property
    def has_output_dir(self) -> bool:
        return self.output_dir is not None

    def log(self, data: Dict[str, float | int | str]):
        if not self.has_output_dir:
            return
        with open(self.filepath, mode="a") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
            writer.writerow(data)
