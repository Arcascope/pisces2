"""Cross-validation scoring and logging utilities.

This module provides a CSVLogger subclass that handles scoring each split
of a cross-validation loop with comprehensive metrics tracking.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Tuple
import numpy as np
from pisces2.live_plotting import LiveCVPlotter
import tensorflow as tf
import pandas as pd

from pisces2.scoring import (
    CSVLogger,
    ThresholdFinder,
    evaluate_predictions,
)
from pisces2.constants import (
    TST_ERROR_COL,
    TRUE_SLEEP_COL,
    PRED_SLEEP_COL,
    TRUE_WAKE_COL,
    PRED_WAKE_COL,
)

import pisces2.roc_analysis as roca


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
    log_batch: bool = False
    custom_metrics: List[Tuple[str, str]] = None  # For JSON serialization

    def to_json(self, filepath: str):
        """Save configuration to JSON file."""
        data = {
            "num_classes": self.num_classes,
            "target_sleep_accuracy": self.target_sleep_accuracy,
            "wake_class": self.wake_class,
            "sleep_class": self.sleep_class,
            "psg_dt_minutes": self.psg_dt_minutes,
            "log_batch": self.log_batch,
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

    def __init__(
        self,
        output_dir: Path | str | None,
        config: ScorerConfig,
        custom_metrics: List[MetricSpec] = None,
        batch_filepath: str = None,
        unique_key_prefix: str = "",
        plotter: LiveCVPlotter | None = None,
    ):
        """Initialize the CrossValidationScorer.

        Args:
            filepath: Path to the CSV file for individual subject results
            config: Configuration object specifying num_classes, thresholds, etc.
            custom_metrics: List of MetricSpec tuples for additional metrics
            batch_filepath: Optional path for batch-level results (if log_batch=True)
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
        if output_dir is None and plotter is not None:
            output_dir = plotter.output_dir

        filepath = output_dir / "cv_results.csv"

        # Initialize parent CSVLogger
        super().__init__(filepath=filepath, fieldnames=fieldnames)

        # Initialize batch logger if requested
        self.batch_logger = None
        if config.log_batch:
            batch_filepath = batch_filepath or self._get_batch_filepath(filepath)
            batch_fieldnames = self._build_batch_fieldnames()
            self.batch_logger = CSVLogger(
                filepath=batch_filepath, fieldnames=batch_fieldnames
            )

        self.results: pd.DataFrame = pd.DataFrame(columns=self.fieldnames)
        if filepath.exists():
            cached_results = pd.read_csv(filepath)
            try:
                for i, (cached_col, field_name) in enumerate(
                    zip(cached_results.columns, self.fieldnames)
                ):

                    assert (
                        cached_col == field_name
                    ), f"Index {i} columns: cached {cached_col} wanted {field_name}"
            except AssertionError as e:
                print(
                    f"{e}\nFound existing results at {str(filepath.resolve())} with columns:\n{cached_results.columns}\nbut was expecting:\n{self.fieldnames}"
                )
            self.results = cached_results

        self.roc_curves: roca.ROCResultCollection = roca.ROCResultCollection([])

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
        """Build the list of fieldnames for the CSV based on configuration."""
        fieldnames = [
            "unique_key",
            "subject_id",
            "test_dataset",
            "train_dataset",
            "train_threshold",  # Threshold achieving target sleep acc on train
            "test_threshold",  # Threshold achieving target sleep acc on test
        ]

        # Add per-class accuracy and count columns
        for class_name in self.class_names:
            fieldnames.append(f"{class_name.lower()}_accuracy")
            fieldnames.append(f"{class_name.lower()}_count")

        # Add sleep/wake aggregated metrics
        fieldnames.extend(
            [
                "sleep_accuracy_train_threshold",  # Sleep acc on test using train threshold
                "wake_accuracy_train_threshold",  # Wake acc on test using train threshold
                "sleep_accuracy_test_threshold",  # Sleep acc on test using test threshold
                "wake_accuracy_test_threshold",  # Wake acc on test using test threshold
                "overall_accuracy",
                TST_ERROR_COL,
                TRUE_SLEEP_COL,
                PRED_SLEEP_COL,
                TRUE_WAKE_COL,
                PRED_WAKE_COL,
                "true_waso_minutes",
                "pred_waso_minutes",
                "true_waso_count",
                "pred_waso_count",
                "kappa",
            ]
        )

        # Add custom metrics
        for metric_spec in self.custom_metrics:
            fieldnames.append(metric_spec.name)

        return fieldnames

    def _build_batch_fieldnames(self) -> List[str]:
        """Build fieldnames for batch-level logging."""
        fieldnames = [
            "unique_key",
            "subject_ids",  # Comma-separated list
            "test_datasets",  # Comma-separated list
            "train_dataset",
            "batch_size",
            "train_threshold",
            "test_threshold",
        ]

        # Add per-class metrics
        for class_name in self.class_names:
            fieldnames.append(f"{class_name.lower()}_accuracy")
            fieldnames.append(f"{class_name.lower()}_count")

        # Add aggregated metrics
        fieldnames.extend(
            [
                "sleep_accuracy_train_threshold",
                "wake_accuracy_train_threshold",
                "sleep_accuracy_test_threshold",
                "wake_accuracy_test_threshold",
                "overall_accuracy",
                TST_ERROR_COL,
                TRUE_SLEEP_COL,
                PRED_SLEEP_COL,
                TRUE_WAKE_COL,
                PRED_WAKE_COL,
                "true_waso_minutes",
                "pred_waso_minutes",
                "true_waso_count",
                "pred_waso_count",
                "kappa",
            ]
        )

        # Add custom metrics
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
        threshold: float,
    ) -> Dict[str, float]:
        """Evaluate predictions using a specific threshold.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            threshold: Threshold for sleep classification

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
        train_threshold: float,
        test_threshold: float,
    ) -> Tuple[Dict[str, float], roca.ROCResult]:
        """Evaluate a single subject with both train and test thresholds.

        Args:
            y_true: True labels for this subject
            y_pred_proba: Predicted probabilities for this subject
            train_threshold: Threshold from training set
            test_threshold: Threshold from test set

        Returns:
            Dictionary of metrics including both threshold results
        """
        # Evaluate with train threshold
        metrics_train_thresh = self.evaluate_with_threshold(
            y_true, y_pred_proba, train_threshold
        )

        # Evaluate with test threshold
        metrics_test_thresh = self.evaluate_with_threshold(
            y_true, y_pred_proba, test_threshold
        )

        # Combine metrics, renaming to distinguish threshold sources
        metrics = {}

        # Copy all per-class accuracies and counts from train_threshold evaluation
        for class_name in self.class_names:
            key_acc = f"{class_name.lower()}_accuracy"
            key_count = f"{class_name.lower()}_count"
            metrics[key_acc] = metrics_train_thresh[key_acc]
            metrics[key_count] = metrics_train_thresh[key_count]

        # Add sleep/wake with train threshold
        metrics["sleep_accuracy_train_threshold"] = metrics_train_thresh[
            "sleep_accuracy"
        ]
        metrics["wake_accuracy_train_threshold"] = metrics_train_thresh["wake_accuracy"]

        # Add sleep/wake with test threshold
        metrics["sleep_accuracy_test_threshold"] = metrics_test_thresh["sleep_accuracy"]
        metrics["wake_accuracy_test_threshold"] = metrics_test_thresh["wake_accuracy"]

        # Use train threshold results for other metrics (primary)
        metrics["overall_accuracy"] = metrics_train_thresh["overall_accuracy"]
        metrics[TST_ERROR_COL] = metrics_train_thresh[TST_ERROR_COL]
        metrics[TRUE_SLEEP_COL] = metrics_train_thresh[TRUE_SLEEP_COL]
        metrics[PRED_SLEEP_COL] = metrics_train_thresh[PRED_SLEEP_COL]
        metrics[TRUE_WAKE_COL] = metrics_train_thresh[TRUE_WAKE_COL]
        metrics[PRED_WAKE_COL] = metrics_train_thresh[PRED_WAKE_COL]
        metrics["true_waso_minutes"] = metrics_train_thresh["true_waso_minutes"]
        metrics["pred_waso_minutes"] = metrics_train_thresh["pred_waso_minutes"]
        metrics["true_waso_count"] = metrics_train_thresh["true_waso_count"]
        metrics["pred_waso_count"] = metrics_train_thresh["pred_waso_count"]

        return metrics

    def has_unique_suffix_records(self, unique_suffix: str) -> bool:
        key_col = self.results[self.unique_key_col]
        return np.any(key_col.apply(lambda s: s.endswith(unique_suffix)))

    @property
    def unique_key_col(self):
        return "unique_key"

    def evaluate(
        self,
        model: tf.keras.Model,
        train_x: np.ndarray,
        train_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        test_set_names: List[str],
        test_ids: List[str],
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
        if test_x.ndim == train_x.ndim - 1:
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

        # Get predictions for training data (for threshold finding)
        # Always flatten training data for threshold finding
        if verbose:
            print("Getting predictions on training data for threshold finding...")

        # Get predictions
        train_pred_logits = model(train_x, training=False)
        train_pred_proba = tf.nn.softmax(train_pred_logits, axis=-1).numpy()

        # Find threshold on training data
        if verbose:
            print(
                f"Finding threshold for {self.config.target_sleep_accuracy:.1%} sleep accuracy on training data..."
            )
        train_threshold = self.find_threshold_for_sleep_accuracy(
            y_true=train_y,
            y_pred_proba=train_pred_proba,
            verbose=False,
        )

        if verbose:
            print(f"Training threshold: {train_threshold:.4f}")

        # Get predictions for test data
        if verbose:
            print("Getting predictions on test data...")
        test_pred_logits = model(test_x, training=False)
        test_pred_proba = tf.nn.softmax(test_pred_logits, axis=-1).numpy()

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

        # Evaluate each test subject individually
        results = []
        for i in range(n_test_subjects):
            subject_id = test_ids[i]
            dataset_name = test_set_names[i]
            # Build unique key
            unique_key = f"{self.unique_key_prefix}{dataset_name}_{subject_id}"
            if unique_key_suffix:
                unique_key += f"_{unique_key_suffix}"

            # Get predictions for this subject
            y_true_subj = test_y[i]
            y_pred_proba_subj = test_pred_proba[i]

            # Evaluate with both thresholds
            metrics = self.evaluate_single_subject(
                y_true=y_true_subj,
                y_pred_proba=y_pred_proba_subj,
                train_threshold=train_threshold,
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
                "train_threshold": float(train_threshold),
                "test_threshold": float(test_threshold),
                **metrics,
            }

            # Log individual result
            self.log(row_data)
            results.append(row_data)
            self.roc_curves.add(roc_result)
            self.roc_curves.to_npz(self.output_dir / "roc_curves.npz")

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
                    test_threshold=test_threshold,
                    unique_key_suffix=unique_key_suffix,
                    row_data=row_data,
                    output_dir=Path(self.filepath).parent,
                )

        # Add results to DataFrame
        for row in results:
            self.results.loc[len(self.results)] = row
        if self.plotter is not None:
            self.plotter.create_summary_figure(
                df=self.results, roc_curves=self.roc_curves
            )
        return results

    def _log_batch_results(
        self,
        test_y_flat: np.ndarray,
        test_pred_proba_flat: np.ndarray,
        train_threshold: float,
        test_threshold: float,
        test_ids: List[str],
        test_set_names: List[str],
        train_dataset_name: str,
        unique_key_suffix: str,
        verbose: bool,
    ):
        """Log batch-level results (all subjects treated as one recording)."""
        if self.batch_logger is None:
            return

        # Evaluate batch with both thresholds
        metrics = self.evaluate_single_subject(
            y_true=test_y_flat,
            y_pred_proba=test_pred_proba_flat,
            train_threshold=train_threshold,
            test_threshold=test_threshold,
        )

        # Evaluate custom metrics on batch
        for metric_spec in self.custom_metrics:
            try:
                metrics[metric_spec.name] = metric_spec.func(
                    test_y_flat, test_pred_proba_flat
                )
            except Exception as e:
                if verbose:
                    print(
                        f"Warning: Custom metric {metric_spec.name} failed on batch: {e}"
                    )
                metrics[metric_spec.name] = np.nan

        # Build unique key for batch
        datasets_str = "+".join(sorted(set(test_set_names)))
        unique_key = f"{self.unique_key_prefix}batch_{datasets_str}"
        if unique_key_suffix:
            unique_key += f"_{unique_key_suffix}"

        # Prepare batch row data
        row_data = {
            "unique_key": unique_key,
            "subject_ids": "+".join(test_ids),
            "test_datasets": "+".join(test_set_names),
            "train_dataset": train_dataset_name,
            "batch_size": len(test_ids),
            "train_threshold": float(train_threshold),
            "test_threshold": float(test_threshold),
            **metrics,
        }

        # Log batch result
        self.batch_logger.log(row_data)

        if verbose:
            print(f"Logged batch results for {len(test_ids)} subjects")

    @property
    def columns(self) -> List[str]:
        """Get the list of column names for the CSV."""
        return self.fieldnames

    def save_config(self, filepath: str):
        """Save scorer configuration to JSON."""
        self.config.to_json(filepath)
