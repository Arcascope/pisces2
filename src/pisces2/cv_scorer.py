"""Cross-validation scoring and logging utilities.

This module provides a CSVLogger subclass that handles scoring each split
of a cross-validation loop with comprehensive metrics tracking.
"""

import json
from dataclasses import dataclass
import os
import keras
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Tuple
import numpy as np
from pisces2.live_plotting import LiveCVPlotter, load_results_from_dirs
import tensorflow as tf
import pandas as pd

from pisces2.models.cv_model import CVModel
from pisces2.scoring import (
    CSVLogger,
    ThresholdFinder,
    evaluate_predictions,
    TST_ERROR_COL,
    TRUE_SLEEP_COL,
    PRED_SLEEP_COL,
    TRUE_WAKE_COL,
    PRED_WAKE_COL,
)

import pisces2.roc_analysis as roca
from pisces2.utils import to_numpy


class MetricSpec(NamedTuple):
    """Specification for a custom metric.

    Attributes:
        name: Name of the metric (used as column name in CSV)
        func: Callable with signature (y_true: np.ndarray, y_score: np.ndarray) -> float
    """

    name: str
    func: Callable[[np.ndarray, np.ndarray], float]


@dataclass
class ScorerConfig:
    """Configuration for CrossValidationScorer.

    Can be serialized to/from JSON for reproducibility.
    """

    num_classes: int
    target_sleep_accuracy: float = 0.95
    wake_class: int = 0
    sleep_class: int = 1
    psg_dt_minutes: float = 0.5
    custom_metrics: List[Tuple[str, str]] = None  # For JSON serialization

    def to_json(self, filepath: str):
        """Save configuration to JSON file."""
        data = {
            "num_classes": self.num_classes,
            "target_sleep_accuracy": self.target_sleep_accuracy,
            "wake_class": self.wake_class,
            "sleep_class": self.sleep_class,
            "psg_dt_minutes": self.psg_dt_minutes,
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, filepath: str):
        """Load configuration from JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(**data)


class CrossValidationScorer(CSVLogger):
    """CSVLogger subclass for comprehensive cross-validation scoring.

    This class handles scoring each split of a cross-validation loop, computing
    per-class accuracies, custom metrics, and finding optimal thresholds for
    sleep/wake classification.

    Features:
    - Automatic per-class accuracy computation based on num_classes
    - Custom metric registration and evaluation
    - Threshold finding for target sleep accuracy (on both train and test sets)
    - Batch and individual subject logging
    - JSON-serializable configuration

    Example:
        >>> config = ScorerConfig(num_classes=4, target_sleep_accuracy=0.95)
        >>> scorer = CrossValidationScorer(
        ...     filepath="results.csv",
        ...     config=config,
        ...     custom_metrics=[
        ...         MetricSpec("kappa", cohen_kappa_score),
        ...     ]
        ... )
        >>> scorer.evaluate(model, train_x, train_y, test_x, test_y,
        ...                test_set_names=["dataset1"], test_ids=["subj1"])
    """

    # --- Single source of truth for metric-to-column mapping ---
    # These are raw keys as returned by evaluate_predictions() in scoring.py.
    # Both _build_fieldnames() and evaluate_single_subject() derive from these.

    HEADER_COLUMNS = (
        "unique_key", "subject_id", "test_dataset", "train_dataset",
        "val_threshold", "test_threshold", "auroc",
    )

    # Threshold-independent metrics (truth values, taken from val evaluation)
    TRUTH_METRICS = (
        TRUE_WAKE_COL, TRUE_SLEEP_COL,
        "true_waso_minutes", "true_waso_count",
    )

    # Threshold-dependent metrics — each produces {key}_val_threshold,
    # {key}_test_threshold, and {key}_most_likely
    THRESHOLD_METRICS = (
        "sleep_accuracy", "wake_accuracy", "overall_accuracy",
        TST_ERROR_COL, PRED_SLEEP_COL, PRED_WAKE_COL,
        "pred_waso_minutes", "pred_waso_count", "waso_mape", "kappa",
        "f1_sleep_wake",
        # Per-class sleep stage MAPE (NaN if true stage time < 5 min)
        "light_mape", "deep_mape", "rem_mape", "nrem_mape",
        # Binary wake/sleep confusion matrix
        "wake_tp", "wake_fp", "wake_tn", "wake_fn",
        "sleep_tp", "sleep_fp", "sleep_tn", "sleep_fn",
    )

    THRESHOLD_SUFFIXES = ("_val_threshold", "_test_threshold", "_most_likely")

    def __init__(
        self,
        output_dir: Path | str | None,
        config: ScorerConfig,
        custom_metrics: List[MetricSpec] = None,
        unique_key_prefix: str = "",
        plotter: LiveCVPlotter | None = None,
        model_analyzer=None,
    ):
        """Initialize the CrossValidationScorer.

        Args:
            filepath: Path to the CSV file for individual subject results
            config: Configuration object specifying num_classes, thresholds, etc.
            custom_metrics: List of MetricSpec tuples for additional metrics
            unique_key_prefix: Optional prefix for unique_key generation
        """
        self.config = config
        self.custom_metrics = custom_metrics or []
        self.unique_key_prefix = unique_key_prefix

        # Determine class names based on num_classes
        self.class_info = self._get_class_info()
        self.class_names = list(self.class_info.values())

        # Build fieldnames for CSV
        fieldnames = self._build_fieldnames()

        self.plotter = plotter
        self.model_analyzer = model_analyzer
        self._fold_count = 0
        if output_dir is None and plotter is not None:
            output_dir = plotter.output_dir

        filepath = output_dir / "cv_results.csv" if output_dir is not None else None

        # Initialize parent CSVLogger
        # This will set self.output_dir
        super().__init__(filepath=filepath, fieldnames=fieldnames)

        self.results: pd.DataFrame = pd.DataFrame(columns=self.fieldnames)
        self.roc_curves: roca.ROCResultCollection = roca.ROCResultCollection([])
        self.stages_roc_curves: dict = {}  # Dict[int, roca.ROCResultCollection]

        if self.has_output_dir and filepath.exists():
            os.makedirs(self.output_dir / "training_artifacts", exist_ok=True)
            cached_results, cached_roc = load_results_from_dirs([output_dir])

            # Align cached results schema with current fieldnames
            # Add missing columns with NaN, reorder to match current schema
            if not cached_results.empty:
                for col in self.fieldnames:
                    if col not in cached_results.columns:
                        cached_results[col] = pd.NA
                # Reorder columns to match current schema and drop any extra columns
                cached_results = cached_results[self.fieldnames]

            self.results = cached_results
            if cached_roc is not None:
                self.roc_curves = cached_roc

            stages_npz = output_dir / "stages_roc_curves.npz"
            if stages_npz.exists():
                try:
                    self.stages_roc_curves = roca.stages_roc_from_npz(stages_npz)
                except Exception as e:
                    print(f"Warning: could not load stages ROC curves: {e}")

            print(
                f"Loaded {len(cached_results)} existing split records and {len(self.roc_curves.roc_list)} ROC curves"
            )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def _get_class_info(self) -> Dict[int, str]:
        """Get class index to name mapping based on num_classes."""
        class_info_map = {
            2: {0: "Wake", 1: "Sleep"},
            3: {0: "Wake", 1: "NREM", 2: "REM"},
            4: {0: "Wake", 1: "Light", 2: "Deep", 3: "REM"},
        }
        if self.config.num_classes not in class_info_map:
            raise ValueError(
                f"num_classes must be 2, 3, or 4, got {self.config.num_classes}"
            )
        return class_info_map[self.config.num_classes]

    def _build_fieldnames(self) -> List[str]:
        """Build the list of fieldnames for the CSV based on configuration.

        Derived from HEADER_COLUMNS, per-class metrics, TRUTH_METRICS,
        THRESHOLD_METRICS, and custom_metrics.
        """
        fieldnames = list(self.HEADER_COLUMNS)

        # Per-class accuracy, count, and F1 columns (from val threshold evaluation)
        for class_name in self.class_names:
            fieldnames.append(f"{class_name.lower()}_accuracy")
            fieldnames.append(f"{class_name.lower()}_count")
            fieldnames.append(f"{class_name.lower()}_pred_count")
            fieldnames.append(f"{class_name.lower()}_f1")

        # Threshold-independent metrics (truth values)
        fieldnames.extend(self.TRUTH_METRICS)

        # Threshold-dependent metrics: one column per (metric, suffix) pair
        for raw_key in self.THRESHOLD_METRICS:
            for suffix in self.THRESHOLD_SUFFIXES:
                fieldnames.append(f"{raw_key}{suffix}")

        # Stage confusion matrix: n^2 columns per threshold (cm_{true}_{pred})
        for true_name in self.class_names:
            for pred_name in self.class_names:
                for suffix in self.THRESHOLD_SUFFIXES:
                    fieldnames.append(f"cm_{true_name.lower()}_{pred_name.lower()}{suffix}")

        # Custom metrics
        for metric_spec in self.custom_metrics:
            fieldnames.append(metric_spec.name)

        return fieldnames

    def _get_batch_filepath(self, individual_filepath: str) -> str:
        """Generate batch filepath from individual filepath."""
        path = Path(individual_filepath)
        return str(path.parent / f"{path.stem}_batch{path.suffix}")

    def find_threshold_for_sleep_accuracy(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        target_accuracy: float = None,
        verbose: bool = False,
    ) -> float:
        """Find threshold achieving target sleep accuracy.

        Args:
            y_true: True labels (with -1 for masked values)
            y_pred_proba: Predicted probabilities (softmax output)
            target_accuracy: Target sleep accuracy (uses config default if None)
            verbose: Whether to print debug information

        Returns:
            Threshold value for sleep probability
        """
        if target_accuracy is None:
            target_accuracy = self.config.target_sleep_accuracy

        # Compute sleep probability
        sleep_proba = 1 - y_pred_proba[..., self.config.wake_class]

        # Create binary sleep/wake labels (preserving mask)
        not_masked = y_true >= 0
        not_wake = y_true != self.config.wake_class
        y_binary = np.where(not_masked, np.where(not_wake, 1, 0), y_true)

        # Find optimal threshold
        threshold = ThresholdFinder.find_optimal_threshold_binary_search(
            y_true=y_binary,
            y_pred=sleep_proba,
            target_class=1,  # Sleep is positive class
            target_accuracy=target_accuracy,
            from_logits=False,
            verbose=verbose,
        )

        return threshold

    def evaluate_with_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float | None,
    ) -> Dict[str, float]:
        """Evaluate predictions using a specific threshold.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            threshold: Threshold for sleep classification, or None for argmax (max likelihood decoding)

        Returns:
            Dictionary of metrics
        """
        _, _, metrics = evaluate_predictions(
            y_test=y_true,
            y_pred=y_pred_proba,
            sleep_threshold=threshold,
            sleep_class_label=self.config.sleep_class,
            wake_class_label=self.config.wake_class,
            num_classes=self.config.num_classes,
            class_info=self.class_info,
            from_logits=False,
            psg_dt_minutes=self.config.psg_dt_minutes,
        )
        return metrics

    def evaluate_single_subject(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        val_threshold: float,
        test_threshold: float,
    ) -> Dict[str, float]:
        """Evaluate a single subject with both validation and test thresholds.

        Args:
            y_true: True labels for this subject
            y_pred_proba: Predicted probabilities for this subject
            val_threshold: Threshold from validation set
            test_threshold: Threshold from test set

        Returns:
            Dictionary of metrics including validation, test, and most-likely results
        """
        metrics_val = self.evaluate_with_threshold(y_true, y_pred_proba, val_threshold)
        metrics_test = self.evaluate_with_threshold(y_true, y_pred_proba, test_threshold)
        metrics_abs = self.evaluate_with_threshold(y_true, y_pred_proba, None)

        # Compute WASO MAPE for each decoding mode.
        # Subjects with true WASO < 5 min are excluded (NaN) — small true values
        # inflate MAPE for minor absolute errors, making aggregation misleading.
        _MIN_STAGE_MINUTES = 5.0
        for metrics in [metrics_val, metrics_test, metrics_abs]:
            true_waso = metrics.get("true_waso_minutes", 0.0)
            pred_waso = metrics.get("pred_waso_minutes", 0.0)
            if true_waso >= _MIN_STAGE_MINUTES:
                denom = max(true_waso, 1e-6)
                metrics["waso_mape"] = abs(pred_waso - true_waso) / denom * 100
            else:
                metrics["waso_mape"] = np.nan

            # Per-class MAPE for sleep sub-stages.
            # 3-class: nrem, rem.  4-class: light, deep, rem.
            # Uses {stage}_count and {stage}_pred_count from evaluate_predictions().
            # NaN when true stage time < 5 min (same logic as WASO).
            # Stages not present in this model's class set get NaN.
            _stage_mape_candidates = ("light", "deep", "rem", "nrem")
            _active_stages = {n.lower() for n in self.class_names}
            for stage in _stage_mape_candidates:
                if stage not in _active_stages:
                    metrics[f"{stage}_mape"] = np.nan
                    continue
                true_count = metrics.get(f"{stage}_count", 0)
                pred_count = metrics.get(f"{stage}_pred_count", 0)
                true_min = true_count * self.config.psg_dt_minutes
                pred_min = pred_count * self.config.psg_dt_minutes
                if true_min >= _MIN_STAGE_MINUTES:
                    metrics[f"{stage}_mape"] = (
                        abs(pred_min - true_min) / max(true_min, 1e-6) * 100
                    )
                else:
                    metrics[f"{stage}_mape"] = np.nan


        by_threshold = {
            self.THRESHOLD_SUFFIXES[0]: metrics_val,
            self.THRESHOLD_SUFFIXES[1]: metrics_test,
            self.THRESHOLD_SUFFIXES[2]: metrics_abs,
        }

        metrics: Dict[str, float] = {}

        # Per-class accuracies, counts, predicted counts, and F1 (from val threshold evaluation)
        for class_name in self.class_names:
            for s in ("_accuracy", "_count", "_pred_count", "_f1"):
                key = f"{class_name.lower()}{s}"
                metrics[key] = metrics_val[key]

        # Threshold-independent metrics (truth values, same for both thresholds)
        for raw_key in self.TRUTH_METRICS:
            metrics[raw_key] = metrics_val[raw_key]

        # Threshold-dependent metrics
        for raw_key in self.THRESHOLD_METRICS:
            for suffix, source in by_threshold.items():
                metrics[f"{raw_key}{suffix}"] = source[raw_key]

        # Stage confusion matrix (n^2 per threshold)
        for true_name in self.class_names:
            for pred_name in self.class_names:
                raw_key = f"cm_{true_name.lower()}_{pred_name.lower()}"
                for suffix, source in by_threshold.items():
                    metrics[f"{raw_key}{suffix}"] = source[raw_key]

        return metrics

    def has_split_records(self, dataset_name, subject_id, unique_suffix: str) -> bool:
        key_col = self.results[self.unique_key_col]
        expected_key = self.make_unique_id_str(dataset_name, subject_id, unique_suffix)
        return np.any(key_col.apply(lambda s: s == expected_key))

    def make_unique_id_str(self, dataset_name, subject_id, unique_key_suffix: str = ""):
        unique_key = f"{self.unique_key_prefix}{dataset_name}_{subject_id}"
        if unique_key_suffix:
            unique_key += f"_{unique_key_suffix}"
        return unique_key

    @property
    def unique_key_col(self):
        return "unique_key"

    def evaluate(
        self,
        model: CVModel,
        val_x: np.ndarray | None,
        val_y: np.ndarray | None,
        test_x: np.ndarray,
        test_y: np.ndarray,
        test_set_names: List[str],
        test_ids: List[str],
        fmin: float = 0.0,
        fmax: float | None = None,
        train_dataset_name: str = "mixed",
        unique_key_suffix: str = "",
        verbose: bool = False,
    ) -> List[Dict[str, float]]:
        """Evaluate model on test set and log results.

        This method:
        1. Finds optimal thresholds on training data
        2. Finds optimal thresholds on test data
        3. Evaluates each test subject individually
        4. Optionally evaluates the entire batch as one recording
        5. Logs all results to CSV

        Args:
            model: Trained Keras model
            train_x: Training data (for threshold finding)
            train_y: Training labels
            test_x: Test data (shape: [n_subjects, time, features])
            test_y: Test labels (shape: [n_subjects, time])
            test_set_names: List of dataset names for each test subject
            test_ids: List of subject IDs for each test subject
            train_dataset_name: Name of training dataset
            unique_key_suffix: Optional suffix for unique_key
            verbose: Whether to print debug information

        Returns:
            List of result dictionaries (one per test subject)
        """
        # Ensure test_x is batched
        expected_ndim = val_x.ndim if val_x is not None else test_x.ndim
        if test_x.ndim == expected_ndim - 1:
            test_x = test_x[np.newaxis, ...]
            test_y = test_y[np.newaxis, ...]

        n_test_subjects = test_x.shape[0]

        if len(test_set_names) != n_test_subjects:
            raise ValueError(
                f"test_set_names length ({len(test_set_names)}) doesn't match "
                f"test batch size ({n_test_subjects})"
            )
        if len(test_ids) != n_test_subjects:
            raise ValueError(
                f"test_ids length ({len(test_ids)}) doesn't match "
                f"test batch size ({n_test_subjects})"
            )

        # Find validation threshold for sleep accuracy
        val_threshold = None
        if val_x is not None and val_y is not None:
            if verbose:
                print("Getting predictions on validation data for threshold finding...")

            val_pred_logits = model.infer(val_x)
            val_pred_proba = to_numpy(
                tf.nn.softmax(val_pred_logits, axis=-1)
                if model.returns_logits()
                else val_pred_logits
            )

            if verbose:
                print(
                    f"Finding threshold for {self.config.target_sleep_accuracy:.1%} sleep accuracy on validation data..."
                )
            val_threshold = self.find_threshold_for_sleep_accuracy(
                y_true=val_y,
                y_pred_proba=val_pred_proba,
                verbose=False,
            )

            if verbose:
                print(f"Validation threshold: {val_threshold:.4f}")

        #

        # Get predictions for test data
        if verbose:
            print("Getting predictions on test data...")
        test_pred_logits = model.infer(test_x)
        test_pred_proba = (
            tf.nn.softmax(test_pred_logits, axis=-1).numpy()
            if model.returns_logits()
            else np.array(test_pred_logits)
        )

        n_classes = test_pred_proba.shape[-1]

        # Find threshold on test data
        # Flatten test data for threshold finding

        if verbose:
            print(
                f"Finding threshold for {self.config.target_sleep_accuracy:.1%} sleep accuracy on test data..."
            )
        test_threshold = self.find_threshold_for_sleep_accuracy(
            y_true=test_y,
            y_pred_proba=test_pred_proba,
            verbose=False,
        )

        if verbose:
            print(f"Test threshold: {test_threshold:.4f}")

        # Fall back to test threshold if no validation threshold available
        if val_threshold is None:
            val_threshold = test_threshold

        # Evaluate each test subject individually
        results = []
        for i in range(n_test_subjects):
            subject_id = test_ids[i]
            dataset_name = test_set_names[i]
            # Build unique key
            unique_key = self.make_unique_id_str(
                dataset_name, subject_id, unique_key_suffix
            )

            # Get predictions for this subject
            y_true_subj = test_y[i]
            y_pred_proba_subj = test_pred_proba[i]
            # Save test_pred_proba to a file
            if self.output_dir is not None:
                np.savetxt(
                    self.output_dir
                    / "training_artifacts"
                    / f"{subject_id}_pred_from_{train_dataset_name}.csv",
                    y_pred_proba_subj.reshape(-1, n_classes),
                )
                np.savetxt(
                    self.output_dir
                    / "training_artifacts"
                    / f"{subject_id}_true_from_{train_dataset_name}.csv",
                    y_true_subj.reshape(-1),
                )

            # Evaluate with both thresholds
            metrics = self.evaluate_single_subject(
                y_true=y_true_subj,
                y_pred_proba=y_pred_proba_subj,
                val_threshold=val_threshold,
                test_threshold=test_threshold,
            )

            legend_key = f"Test: {dataset_name} Train: {train_dataset_name}"
            roc_result = roca.ROCResult.from_predictions(
                y_true=y_true_subj,
                y_proba=y_pred_proba_subj,
                unique_id=unique_key,
                test_id=subject_id,
                test_data_set=dataset_name,
                train_data_set=train_dataset_name,
                legend_key=legend_key,
            )

            # Evaluate custom metrics
            for metric_spec in self.custom_metrics:
                try:
                    metrics[metric_spec.name] = metric_spec.func(
                        y_true_subj, y_pred_proba_subj
                    )
                except Exception as e:
                    if verbose:
                        print(f"Warning: Custom metric {metric_spec.name} failed: {e}")
                    metrics[metric_spec.name] = np.nan

            # Prepare row data
            row_data = {
                self.unique_key_col: unique_key,
                "subject_id": subject_id,
                "test_dataset": dataset_name,
                "train_dataset": train_dataset_name,
                "val_threshold": float(val_threshold),
                "test_threshold": float(test_threshold),
                "auroc": roc_result.auroc,
                **metrics,
            }

            # 1-vs-rest ROC for each stage
            for class_idx, class_name in self.class_info.items():
                roc_ovr = roca.ROCResult.from_predictions_ovr(
                    y_true=y_true_subj,
                    y_proba=y_pred_proba_subj,
                    class_idx=class_idx,
                    unique_id=f"{unique_key}_c{class_idx}",
                    test_id=subject_id,
                    test_data_set=dataset_name,
                    train_data_set=train_dataset_name,
                    legend_key=legend_key,
                )
                if class_idx not in self.stages_roc_curves:
                    self.stages_roc_curves[class_idx] = roca.ROCResultCollection([])
                self.stages_roc_curves[class_idx].add(roc_ovr)

            # Log individual result
            self.log(row_data)
            results.append(row_data)
            self.roc_curves.add(roc_result)
            if self.has_output_dir:
                self.roc_curves.to_npz(self.output_dir / "roc_curves.npz")
                roca.stages_roc_to_npz(
                    self.stages_roc_curves,
                    self.output_dir / "stages_roc_curves.npz",
                )

            if verbose:
                print(f"Logged results for {subject_id} from {dataset_name}")
            if self.plotter is not None:
                self.plotter.debug_plot(
                    subject_id=subject_id,
                    dataset_name=dataset_name,
                    num_classes=self.config.num_classes,
                    class_info=self.class_info,
                    y_true_subj=y_true_subj,
                    y_pred_proba_subj=y_pred_proba_subj,
                    test_x=test_x,
                    test_x_idx=i,
                    row_data=row_data,
                    unique_key_suffix=unique_key_suffix,
                    output_dir=Path(self.filepath).parent,
                    psg_dt_minutes=self.config.psg_dt_minutes,
                    fmin=fmin, fmax=fmax
                )

        # Run model analysis once per fold (after per-subject loop)
        if self.model_analyzer is not None:
            fold_label = test_ids[0] if test_ids else unique_key_suffix
            try:
                self.model_analyzer.analyze_fold(
                    model=model,
                    fold_index=self._fold_count,
                    fold_label=fold_label,
                )
            except Exception as e:
                print(f"Warning: model_analyzer.analyze_fold failed: {e}")
            self._fold_count += 1

        # Add results to DataFrame
        for row in results:
            self.results.loc[len(self.results)] = row
        if self.plotter is not None:
            self.plotter.create_accuracy_plots(
                df=self.results, roc_curves=self.roc_curves
            )
            self.plotter.make_roc_two_boxen_story(
                df=self.results, roc_curves=self.roc_curves
            )
            self.plotter.plot_roc_grid_heatmap(self.roc_curves,
                                               etc_curves=None)
            if self.config.num_classes > 2:
                self.plotter.create_stages_mape_grid(df=self.results)
            self.plotter.create_f1_plots(df=self.results)
            self.plotter.plot_stages_roc_grid(
                self.stages_roc_curves, self.class_info
            )
        return results

    @property
    def columns(self) -> List[str]:
        """Get the list of column names for the CSV."""
        return self.fieldnames

    def save_config(self, filepath: str):
        """Save scorer configuration to JSON."""
        self.config.to_json(filepath)
