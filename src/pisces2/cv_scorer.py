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

    def __init__(
        self,
        output_dir: Path | str | None,
        config: ScorerConfig,
        custom_metrics: List[MetricSpec] = None,
        unique_key_prefix: str = "",
        plotter: LiveCVPlotter | None = None,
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
        if output_dir is None and plotter is not None:
            output_dir = plotter.output_dir

        filepath = output_dir / "cv_results.csv" if output_dir is not None else None

        # Initialize parent CSVLogger
        # This will set self.output_dir
        super().__init__(filepath=filepath, fieldnames=fieldnames)

        self.results: pd.DataFrame = pd.DataFrame(columns=self.fieldnames)
        self.roc_curves: roca.ROCResultCollection = roca.ROCResultCollection([])

        if self.has_output_dir and filepath.exists():
            os.makedirs(self.output_dir / "training_artifacts", exist_ok=True)
            cached_results, cached_roc = load_results_from_dirs([output_dir])
            self.results = cached_results
            if cached_roc is not None:
                self.roc_curves = cached_roc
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
        """Build the list of fieldnames for the CSV based on configuration."""
        fieldnames = [
            "unique_key",
            "subject_id",
            "test_dataset",
            "train_dataset",
            "val_threshold",  # Threshold achieving target sleep acc onval
            "test_threshold",  # Threshold achieving target sleep acc on test
            "auroc",
        ]

        # Add per-class accuracy and count columns
        for class_name in self.class_names:
            fieldnames.append(f"{class_name.lower()}_accuracy")
            fieldnames.append(f"{class_name.lower()}_count")

        # Add sleep/wake aggregated metrics
        fieldnames.extend(
            [
                "sleep_accuracy_val_threshold",  # Sleep acc on test using val threshold
                "wake_accuracy_val_threshold",  # Wake acc on test using val threshold
                "sleep_accuracy_test_threshold",  # Sleep acc on test using test threshold
                "wake_accuracy_test_threshold",  # Wake acc on test using test threshold
                "overall_accuracy_val_threshold",
                "overall_accuracy_test_threshold",
                TRUE_WAKE_COL,
                TRUE_SLEEP_COL,
                f"{TST_ERROR_COL}_val_threshold",
                f"{PRED_SLEEP_COL}_val_threshold",
                f"{PRED_WAKE_COL}_val_threshold",
                f"{TST_ERROR_COL}_test_threshold",
                f"{PRED_SLEEP_COL}_test_threshold",
                f"{PRED_WAKE_COL}_test_threshold",
                "true_waso_minutes",
                "pred_waso_minutes",
                "true_waso_count",
                "pred_waso_count",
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
        val_threshold: float,
        test_threshold: float,
    ) -> Tuple[Dict[str, float], roca.ROCResult]:
        """Evaluate a single subject with both validation and test thresholds.

        Args:
            y_true: True labels for this subject
            y_pred_proba: Predicted probabilities for this subject
            val_threshold: Threshold from validation set
            test_threshold: Threshold from test set

        Returns:
            Dictionary of metrics including both threshold results
        """
        # Evaluate with train threshold
        print("!!!... on validation threshold")
        metrics_val_thresh = self.evaluate_with_threshold(
            y_true, y_pred_proba, val_threshold
        )

        # Evaluate with test threshold
        print("!!!... on testing threshold")
        metrics_test_thresh = self.evaluate_with_threshold(
            y_true, y_pred_proba, test_threshold
        )

        # Combine metrics, renaming to distinguish threshold sources
        metrics = {}

        # Copy all per-class accuracies and counts from val_threshold evaluation
        for class_name in self.class_names:
            key_acc = f"{class_name.lower()}_accuracy"
            key_count = f"{class_name.lower()}_count"
            metrics[key_acc] = metrics_val_thresh[key_acc]
            metrics[key_count] = metrics_val_thresh[key_count]

        # Add sleep/wake with train threshold
        metrics["sleep_accuracy_val_threshold"] = metrics_val_thresh["sleep_accuracy"]
        metrics["wake_accuracy_val_threshold"] = metrics_val_thresh["wake_accuracy"]

        # Add sleep/wake with test threshold
        metrics["sleep_accuracy_test_threshold"] = metrics_test_thresh["sleep_accuracy"]
        metrics["wake_accuracy_test_threshold"] = metrics_test_thresh["wake_accuracy"]

        # Use val threshold results for other metrics (primary)
        metrics["overall_accuracy_val_threshold"] = metrics_val_thresh[
            "overall_accuracy"
        ]
        metrics["overall_accuracy_test_threshold"] = metrics_test_thresh[
            "overall_accuracy"
        ]
        metrics[TRUE_SLEEP_COL] = metrics_val_thresh[TRUE_SLEEP_COL]
        metrics[TRUE_WAKE_COL] = metrics_val_thresh[TRUE_WAKE_COL]
        metrics[f"{PRED_SLEEP_COL}_val_threshold"] = metrics_val_thresh[PRED_SLEEP_COL]
        metrics[f"{TST_ERROR_COL}_val_threshold"] = metrics_val_thresh[TST_ERROR_COL]
        metrics[f"{PRED_SLEEP_COL}_test_threshold"] = metrics_test_thresh[
            PRED_SLEEP_COL
        ]
        metrics[f"{TST_ERROR_COL}_test_threshold"] = metrics_test_thresh[TST_ERROR_COL]
        metrics[f"{PRED_WAKE_COL}_val_threshold"] = metrics_val_thresh[PRED_WAKE_COL]
        metrics[f"{PRED_WAKE_COL}_test_threshold"] = metrics_val_thresh[PRED_WAKE_COL]
        metrics["true_waso_minutes"] = metrics_val_thresh["true_waso_minutes"]
        metrics["pred_waso_minutes_val"] = metrics_val_thresh["pred_waso_minutes"]
        metrics["true_waso_count"] = metrics_val_thresh["true_waso_count"]
        metrics["pred_waso_count_val"] = metrics_val_thresh["pred_waso_count"]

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

            # Evaluate with both thresholds
            print(f"!!! EVALUATING {subject_id}")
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

            # Log individual result
            self.log(row_data)
            results.append(row_data)
            self.roc_curves.add(roc_result)
            if self.has_output_dir:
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
                    row_data=row_data,
                    unique_key_suffix=unique_key_suffix,
                    output_dir=Path(self.filepath).parent,
                )

        # Add results to DataFrame
        for row in results:
            self.results.loc[len(self.results)] = row
        if self.plotter is not None:
            self.plotter.create_summary_figure(
                df=self.results, roc_curves=self.roc_curves
            )
            self.plotter.make_roc_two_boxen_story(
                df=self.results, roc_curves=self.roc_curves
            )
            if self.config.num_classes > 2:
                self.plotter.create_stages_accuracy(df=self.results)
        return results

    @property
    def columns(self) -> List[str]:
        """Get the list of column names for the CSV."""
        return self.fieldnames

    def save_config(self, filepath: str):
        """Save scorer configuration to JSON."""
        self.config.to_json(filepath)
