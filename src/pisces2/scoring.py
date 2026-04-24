"""Sleep/wake scoring utilities: threshold optimisation, prediction evaluation, and CSV logging."""

import csv
import os
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Tuple, Dict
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


# ---------------------------------------------------------------------------
# MetricCSVLogger — composable, metric-driven CSV logging
# ---------------------------------------------------------------------------


@dataclass
class EvalContext:
    """Data bag passed to every metric function and callback during evaluate()."""

    y_true: np.ndarray  # ground-truth labels (masked, 1-D)
    y_pred_proba: np.ndarray  # class probabilities (masked, T×C)
    y_pred: np.ndarray | None  # hard predictions (optional, 1-D)
    identity: Dict[str, str | int]  # row-identifying column values
    row: Dict[str, float | int | str]  # metrics computed so far (mutable)
    extra: Dict[str, Any] = field(default_factory=dict)  # arbitrary caller data


MetricFn = Callable[[EvalContext], float | int | str]
"""Signature for a metric function: takes an EvalContext, returns a scalar."""


class MetricSpec:
    """A named metric function that produces one CSV column.

    Attributes:
        name: Column name in the CSV.
        func: Callable with signature (EvalContext) -> float | int | str.
    """

    __slots__ = ("name", "func")

    def __init__(self, name: str, func: MetricFn):
        self.name = name
        self.func = func

    def __repr__(self) -> str:
        return f"MetricSpec(name={self.name!r})"


class EvalCallback(ABC):
    """Called once per MetricCSVLogger.evaluate(), after metrics are computed and logged."""

    @abstractmethod
    def on_evaluate(self, ctx: EvalContext) -> None: ...


# ---- metric registry (enables JSON-specifiable metrics) -------------------

_METRIC_REGISTRY: Dict[str, MetricFn] = {}


def register_metric(name: str):
    """Decorator to register a metric function by name.

    Example::

        @register_metric("balanced_accuracy")
        def _bal_acc(ctx: EvalContext) -> float:
            return balanced_accuracy_score(ctx.y_true, _hard_preds(ctx))
    """

    def decorator(func: MetricFn) -> MetricFn:
        _METRIC_REGISTRY[name] = func
        return func

    return decorator


def get_metric(name: str) -> MetricFn:
    """Look up a registered metric by name. Raises KeyError if not found."""
    if name not in _METRIC_REGISTRY:
        raise KeyError(
            f"Metric {name!r} is not registered. "
            f"Available: {sorted(_METRIC_REGISTRY)}"
        )
    return _METRIC_REGISTRY[name]


def metric_spec_from_name(name: str) -> MetricSpec:
    """Build a MetricSpec from a registered metric name."""
    return MetricSpec(name=name, func=get_metric(name))


# ---- built-in metrics -----------------------------------------------------


def _hard_preds(ctx: EvalContext) -> np.ndarray:
    """Return hard class predictions: ctx.y_pred if provided, else argmax."""
    if ctx.y_pred is not None:
        return ctx.y_pred
    return np.argmax(ctx.y_pred_proba, axis=-1)


@register_metric("balanced_accuracy")
def _balanced_accuracy(ctx: EvalContext) -> float:
    return float(balanced_accuracy_score(ctx.y_true, _hard_preds(ctx)))


@register_metric("cohen_kappa")
def _cohen_kappa(ctx: EvalContext) -> float:
    return float(cohen_kappa_score(ctx.y_true, _hard_preds(ctx)))


@register_metric("f1_sleep_wake")
def _f1_sleep_wake(ctx: EvalContext) -> float:
    """Binary F1 treating all non-wake (label > 0) classes as sleep."""
    y_true_bin = (ctx.y_true > 0).astype(int)
    y_pred_bin = (_hard_preds(ctx) > 0).astype(int)
    return float(f1_score(y_true_bin, y_pred_bin, zero_division=0))


# ---- time / count helpers ---------------------------------------------------

def _psg_dt(ctx: EvalContext) -> float:
    return ctx.extra.get("psg_dt_minutes", 0.5)


def _min_stage_minutes(ctx: EvalContext) -> float:
    return ctx.extra.get("min_stage_minutes", 5.0)


def _waso_minutes(labels: np.ndarray, psg_dt: float) -> float:
    sleep_mask = labels > 0
    if np.sum(sleep_mask) == 0:
        return 0.0
    idxs = np.where(sleep_mask)[0]
    wake_in_span = int(np.sum(labels[idxs[0] : idxs[-1] + 1] == 0))
    return wake_in_span * psg_dt


# ---- truth / prediction counts & times ------------------------------------

@register_metric("true_tst_minutes")
def _true_tst_minutes(ctx: EvalContext) -> float:
    return float(np.sum(ctx.y_true > 0)) * _psg_dt(ctx)


@register_metric("pred_tst_minutes")
def _pred_tst_minutes(ctx: EvalContext) -> float:
    return float(np.sum(_hard_preds(ctx) > 0)) * _psg_dt(ctx)


@register_metric("true_waso_minutes")
def _true_waso_minutes(ctx: EvalContext) -> float:
    return _waso_minutes(ctx.y_true, _psg_dt(ctx))


@register_metric("pred_waso_minutes")
def _pred_waso_minutes(ctx: EvalContext) -> float:
    return _waso_minutes(_hard_preds(ctx), _psg_dt(ctx))


# ---- MAPE metrics ----------------------------------------------------------

@register_metric("tst_mape")
def _tst_mape(ctx: EvalContext) -> float:
    dt = _psg_dt(ctx)
    true_sleep = float(np.sum(ctx.y_true > 0)) * dt
    pred_sleep = float(np.sum(_hard_preds(ctx) > 0)) * dt
    if true_sleep < _min_stage_minutes(ctx):
        return float("nan")
    return abs(pred_sleep - true_sleep) / max(true_sleep, 1e-6) * 100


@register_metric("waso_mape")
def _waso_mape(ctx: EvalContext) -> float:
    dt = _psg_dt(ctx)
    true_waso = _waso_minutes(ctx.y_true, dt)
    pred_waso = _waso_minutes(_hard_preds(ctx), dt)
    if true_waso < _min_stage_minutes(ctx):
        return float("nan")
    return abs(pred_waso - true_waso) / max(true_waso, 1e-6) * 100


# ---- per-class count, MAPE, and confusion matrix factories -----------------

def _make_class_count_metric(class_idx: int, prefix: str, true: bool) -> MetricFn:
    """Factory for true_<class>_count / pred_<class>_count."""
    if true:
        def fn(ctx: EvalContext) -> int:
            return int(np.sum(ctx.y_true == class_idx))
    else:
        def fn(ctx: EvalContext) -> int:
            return int(np.sum(_hard_preds(ctx) == class_idx))
    return fn


def _make_stage_mape(class_idx: int) -> MetricFn:
    def fn(ctx: EvalContext) -> float:
        dt = _psg_dt(ctx)
        true_count = int(np.sum(ctx.y_true == class_idx))
        pred_count = int(np.sum(_hard_preds(ctx) == class_idx))
        true_min = true_count * dt
        pred_min = pred_count * dt
        if true_min < _min_stage_minutes(ctx):
            return float("nan")
        return abs(pred_min - true_min) / max(true_min, 1e-6) * 100
    return fn


def _make_cm_cell(true_idx: int, pred_idx: int) -> MetricFn:
    """Confusion matrix cell: count where y_true==true_idx AND y_pred==pred_idx."""
    def fn(ctx: EvalContext) -> int:
        y_pred = _hard_preds(ctx)
        return int(np.sum((ctx.y_true == true_idx) & (y_pred == pred_idx)))
    return fn


# ---- oura_gap (4-class only) -----------------------------------------------

_OURA_THRESHOLDS = {
    "tst": 0.13,
    "waso": 0.56,
    "light": 0.27,  # class 1
    "deep": 0.38,   # class 2
    "rem": 0.21,    # class 3
}


def _make_oura_gap(class_names: List[str]) -> MetricFn:
    """Oura gap objective: worst shortfall vs Oura MAPE thresholds.

    Returns 0 when all stages match or beat Oura targets.
    Works for 4-class (wake/light/deep/rem) models.
    """
    def fn(ctx: EvalContext) -> float:
        dt = _psg_dt(ctx)
        min_min = _min_stage_minutes(ctx)

        def _mape(true_min: float, pred_min: float) -> float:
            if true_min < min_min:
                return float("nan")
            return abs(pred_min - true_min) / max(true_min, 1e-6)

        y_pred = _hard_preds(ctx)
        true_sleep = float(np.sum(ctx.y_true > 0)) * dt
        pred_sleep = float(np.sum(y_pred > 0)) * dt
        tst = _mape(true_sleep, pred_sleep)

        true_waso = _waso_minutes(ctx.y_true, dt)
        pred_waso = _waso_minutes(y_pred, dt)
        waso = _mape(true_waso, pred_waso)

        gaps = [
            max(0, tst - _OURA_THRESHOLDS["tst"]),
            max(0, waso - _OURA_THRESHOLDS["waso"]),
        ]
        # Per-class MAPE for sleep stages (skip wake=0)
        name_to_threshold = {n.lower(): t for n, t in _OURA_THRESHOLDS.items()}
        for ci in range(1, len(class_names)):
            cn = class_names[ci].lower()
            if cn in name_to_threshold:
                true_min = float(np.sum(ctx.y_true == ci)) * dt
                pred_min = float(np.sum(y_pred == ci)) * dt
                m = _mape(true_min, pred_min)
                gaps.append(max(0, m - name_to_threshold[cn]))

        valid = [g for g in gaps if not np.isnan(g)]
        if not valid:
            return float("nan")
        return float(max(valid))

    return fn


# ---- config-driven metric construction ------------------------------------

def build_metrics_from_config(config: Dict[str, Any]) -> List[MetricSpec]:
    """Build a list of MetricSpec from a ``metrics_config`` dict.

    The config dict is designed to be embedded in a JSON experiment config::

        {
            "metrics_config": {
                "num_classes": 4,
                "psg_dt_minutes": 0.5,
                "min_stage_minutes": 5.0,
                "class_names": ["wake", "light", "deep", "rem"],
                "metrics": [
                    "balanced_accuracy",
                    "cohen_kappa",
                    "true_tst_minutes",
                    ...
                ],
                "per_class_counts": true,
                "per_class_mape": true,
                "confusion_matrix": true,
                "oura_gap": true
            }
        }

    Scalar metrics listed in ``"metrics"`` are resolved from the registry.
    Boolean flags control automatically-generated per-class / matrix columns.

    Args:
        config: The ``metrics_config`` dict (not the top-level experiment dict).

    Returns:
        List of MetricSpec ready to pass to MetricCSVLogger.
    """
    from pisces2.constants import get_class_names as _get_class_names

    num_classes = config["num_classes"]
    class_names = config.get("class_names")
    if class_names is None:
        class_names = [c.lower() for c in _get_class_names(num_classes)]
    else:
        class_names = [c.lower() for c in class_names]

    specs: List[MetricSpec] = []

    # 1. Scalar metrics from registry
    for name in config.get("metrics", []):
        specs.append(metric_spec_from_name(name))

    # 2. Per-class true/pred counts
    if config.get("per_class_counts", False):
        for ci, cn in enumerate(class_names):
            specs.append(MetricSpec(
                f"true_{cn}_count", _make_class_count_metric(ci, cn, true=True)
            ))
            specs.append(MetricSpec(
                f"pred_{cn}_count", _make_class_count_metric(ci, cn, true=False)
            ))

    # 3. Per-class MAPE (sleep stages only, skip wake=0)
    if config.get("per_class_mape", False):
        for ci in range(1, num_classes):
            cn = class_names[ci]
            specs.append(MetricSpec(f"{cn}_mape", _make_stage_mape(ci)))

    # 4. Confusion matrix
    if config.get("confusion_matrix", False):
        for ti in range(num_classes):
            for pi in range(num_classes):
                tn = class_names[ti]
                pn = class_names[pi]
                specs.append(MetricSpec(
                    f"cm_{tn}_{pn}", _make_cm_cell(ti, pi)
                ))

    # 5. Oura gap
    if config.get("oura_gap", False):
        specs.append(MetricSpec("oura_gap", _make_oura_gap(class_names)))

    return specs


# ---- MetricCSVLogger -------------------------------------------------------


class MetricCSVLogger(CSVLogger):
    """CSVLogger subclass driven by an explicit list of metrics and callbacks.

    Columns are exactly ``identity_columns + [m.name for m in metrics]``.
    No implicit columns are generated.

    Example::

        metrics = [metric_spec_from_name("balanced_accuracy"),
                   MetricSpec("n_epochs", lambda ctx: len(ctx.y_true))]
        logger = MetricCSVLogger(
            filepath="results.csv",
            identity_columns=["subject_id", "fold"],
            metrics=metrics,
        )
        row = logger.evaluate(
            y_true=y_test,
            y_pred_proba=y_pred_proba,
            identity={"subject_id": "S001", "fold": 0},
        )
    """

    def __init__(
        self,
        filepath: str | None,
        identity_columns: List[str],
        metrics: List[MetricSpec],
        callbacks: List[EvalCallback] | None = None,
    ):
        self.metrics = metrics
        self.callbacks = callbacks or []
        self._identity_columns = identity_columns

        fieldnames = list(identity_columns) + [m.name for m in metrics]
        super().__init__(filepath=filepath, fieldnames=fieldnames)

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        identity: Dict[str, str | int],
        y_pred: np.ndarray | None = None,
        extra: Dict[str, Any] | None = None,
    ) -> Dict[str, float | int | str]:
        """Compute all metrics, log a CSV row, and fire callbacks.

        Args:
            y_true: Ground-truth labels, 1-D. Values < 0 are masked out.
            y_pred_proba: Class probability matrix, shape (T, C).
            identity: Values for each identity column.
            y_pred: Optional hard class predictions, 1-D.
            extra: Arbitrary data forwarded to metrics and callbacks.

        Returns:
            The complete row dict that was logged.
        """
        extra = extra or {}

        # Mask invalid labels
        mask = y_true >= 0
        y_true_m = y_true[mask]
        y_pred_proba_m = y_pred_proba[mask]
        y_pred_m = y_pred[mask] if y_pred is not None else None

        # Build context
        row: Dict[str, float | int | str] = {}
        ctx = EvalContext(
            y_true=y_true_m,
            y_pred_proba=y_pred_proba_m,
            y_pred=y_pred_m,
            identity=identity,
            row=row,
            extra=extra,
        )

        # Compute metrics
        for spec in self.metrics:
            try:
                row[spec.name] = spec.func(ctx)
            except Exception as exc:
                row[spec.name] = float("nan")
                warnings.warn(
                    f"Metric {spec.name!r} failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Log
        full_row = {**identity, **row}
        self.log(full_row)

        # Fire callbacks
        for cb in self.callbacks:
            try:
                cb.on_evaluate(ctx)
            except Exception as exc:
                warnings.warn(
                    f"Callback {type(cb).__name__} failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return full_row
