"""Cross-validation scoring and logging utilities.

This module provides a CSVLogger subclass that handles scoring each split
of a cross-validation loop with comprehensive metrics tracking.
"""

import csv
import json
from dataclasses import dataclass
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Tuple
import numpy as np
import tensorflow as tf
from sklearn.metrics import cohen_kappa_score
import pandas as pd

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
    log_batch: bool = True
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
        filepath: str,
        config: ScorerConfig,
        custom_metrics: List[MetricSpec] = None,
        batch_filepath: str = None,
        unique_key_prefix: str = "",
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
        make_debug_plots: bool = False,
    ) -> Dict[str, float]:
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
        metrics["kappa"] = metrics_train_thresh["kappa"]

        return metrics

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
        make_debug_plots: bool = True,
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

            # Build unique key
            unique_key = f"{self.unique_key_prefix}{dataset_name}_{subject_id}"
            if unique_key_suffix:
                unique_key += f"_{unique_key_suffix}"

            # Prepare row data
            row_data = {
                "unique_key": unique_key,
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

            if verbose:
                print(f"Logged results for {subject_id} from {dataset_name}")
            if make_debug_plots:
                # ax 0 : predicted sleep probability
                # ax 1 : predicted sleep wake using test threshold, plotted as boxes of different heights and colors
                #    - sleep is blue box height 1, spanning x-axis indices where predicted label is sleep
                #    - wake is orange box height 1.2, spanning x-axis indices where predicted label is wake
                # ax 2 : true sleep/wake, plotted as boxes of different heights and colors
                #    - sleep is blue box height 1, spanning x-axis indices where true label is sleep
                #    - wake is orange box height 1.2, spanning x-axis indices where true label is wake
                # ax 3: stack plot of predicted class probabilities over time, plotted using .fill_between.
                #    - each class has a different color
                #    - wake on top, REM, then NREM/light, then deep on bottom (if applicable)
                #    - if 2 classes, only wake and sleep, but still use .fill_between.
                # ax 4: true class labels, plotted as boxes of different heights as above.
                #    - if 2 classes, this ends up being a duplicate of ax 2, but that's okay.
                #    - consistent coloring with the stack plot above.
                #    - if 4 classes:
                #    --- REM is a box of height 0.33, NREM light is 0.66, deep is 1.0, wake is 1.2
                #    - if 3 classes:
                #    --- REM is a box of height 0.5, NREM is 1.0, wake is 1.2
                # ax 5 and onward: individual feature line plots, indexing test_x[i, :, f]
                def class_color(idx):
                    return plt.cm.viridis((self.config.num_classes - idx - 1) / (self.config.num_classes - 1))
                time_indices = np.arange(len(y_true_subj))
                sleep_proba = 1 - y_pred_proba_subj[..., self.config.wake_class]
                pred_labels = (sleep_proba >= test_threshold).astype(int)
                true_labels = np.where(
                    y_true_subj == self.config.wake_class, 0, 1
                )  # binary for plotting
                n_features = test_x.shape[-1]
                n_rows = 5 + n_features
                fig, axes = plt.subplots(n_rows, 1, figsize=(15, 3 * n_rows), sharex=True)
                # Ax 0: predicted sleep probability
                axes[0].plot(time_indices, sleep_proba, label="Predicted Sleep Probability")
                axes[0].axhline(
                    y=test_threshold, color="r", linestyle="--", label=f"Test {100 * row_data['wake_accuracy_test_threshold']:.2f} \%"
                )
                axes[0].set_ylabel("Sleep Probability")
                axes[0].legend()

                # Ax 1: predicted sleep/wake boxes
                for label_value, color, height, label_text in [
                    (1, class_color(1), 1.0, "Sleep"),
                    (0, class_color(0), 1.2, "Wake")
                ]:
                    indices = np.where(pred_labels == label_value)[0]
                    if len(indices) > 0:
                        # Find gaps to split into contiguous blocks
                        gaps = np.where(np.diff(indices) > 1)[0]
                        blocks = np.split(indices, gaps + 1)
                        
                        # Plot each contiguous block
                        for block_idx, block in enumerate(blocks):
                            # Only add label for first block to avoid duplicates
                            label = label_text if block_idx == 0 else None
                            axes[1].axvspan(
                                xmin=time_indices[block[0]],
                                xmax=time_indices[block[-1]],
                                ymin=0,
                                ymax=height / 1.5,  # Normalize to ~0.8 for wake, ~0.67 for sleep
                                color=color,
                                label=label,
                                alpha=0.7,
                            )
                axes[1].set_ylim(0, 1.5)
                axes[1].set_ylabel("Predicted Sleep/Wake")
                axes[1].legend()

                # Ax 2: true sleep/wake boxes
                for label_value, color, height, label_text in [
                    (1, class_color(1), 1.0, "Sleep"),
                    (0, class_color(0), 1.2, "Wake")
                ]:
                    indices = np.where(true_labels == label_value)[0]
                    if len(indices) > 0:
                        gaps = np.where(np.diff(indices) > 1)[0]
                        blocks = np.split(indices, gaps + 1)
                        
                        for block_idx, block in enumerate(blocks):
                            label = label_text if block_idx == 0 else None
                            axes[2].axvspan(
                                xmin=time_indices[block[0]],
                                xmax=time_indices[block[-1]],
                                ymin=0,
                                ymax=height / 1.5,
                                color=color,
                                label=label,
                                alpha=0.7,
                            )
                axes[2].set_ylim(0, 1.5)
                axes[2].set_ylabel("True Sleep/Wake")
                axes[2].legend()

                # Ax 3: stack plot of predicted class probabilities
                class_probs = []
                class_labels = []
                def plot_sort_index(class_idx):
                    num_classes = self.config.num_classes
                    if class_idx == 0:
                        return num_classes - 1  # Wake on top
                    else:
                        if class_idx == num_classes - 1:
                            return 0  # REM at bottom
                        else:
                            return num_classes - class_idx
                sorted_classes = sorted(self.class_info.items(), key=lambda x: plot_sort_index(x[0]))
                for class_idx, class_name in sorted_classes:
                    class_probs.append(y_pred_proba_subj[..., class_idx])
                    class_labels.append(class_name)
                class_probs = np.array(class_probs)
                cumul_proba = np.zeros_like(class_probs[0])
                for j in range(len(class_labels)):
                    axes[3].fill_between(
                        time_indices,
                        cumul_proba,
                        cumul_proba + class_probs[j],
                        label=class_labels[j],
                        color=class_color(j),
                        alpha=0.7,
                    )
                    cumul_proba += class_probs[j]
                axes[3].set_ylabel("Predicted Class Probabilities")
                axes[3].legend(loc="upper left")

                # Ax 4: true class labels boxes
                # Track which classes we've added to legend
                legend_added = set()
                
                for class_idx, class_name in self.class_info.items():
                    indices = np.where(y_true_subj == class_idx)[0]
                    
                    # Determine height based on class and num_classes
                    if self.config.num_classes == 4:
                        height_map = {"REM": 0.33, "Light": 0.66, "Deep": 1.0, "Wake": 1.2}
                    elif self.config.num_classes == 3:
                        height_map = {"REM": 0.5, "NREM": 1.0, "Wake": 1.2}
                    else:
                        height_map = {"Wake": 1.2, "Sleep": 1.0}
                    
                    height = height_map.get(class_name, 1.0)
                    color = class_color(class_idx)
                    
                    if len(indices) > 0:
                        gaps = np.where(np.diff(indices) > 1)[0]
                        blocks = np.split(indices, gaps + 1)
                        
                        for block in blocks:
                            # Only add label once per class
                            label = class_name if class_name not in legend_added else None
                            if label:
                                legend_added.add(class_name)
                            
                            axes[4].axvspan(
                                xmin=time_indices[block[0]],
                                xmax=time_indices[block[-1]],
                                ymin=0,
                                ymax=height / 1.5,  # Normalize heights
                                color=color,
                                label=label,
                                alpha=0.7,
                            )
                
                axes[4].set_ylim(0, 1.5)
                axes[4].set_ylabel("True Class Labels")
                axes[4].legend(loc="upper left")

                # Ax 5 and onward: individual feature line plots
                # could have different time scale for inputs and outputs (15 second inputs, 30 second outputs)
                features_times = np.linspace(0, time_indices[-1], test_x.shape[1])
                feature_names = ["Frequency Sum", "Heart Rate", "HR STD", "Breathing Rate", "BR STD"]
                for f in range(n_features):
                    feature_name = feature_names[f] if f < len(feature_names) else f"Feature {f}"
                    axes[5 + f].plot(
                        features_times, test_x[i, :, f], label=feature_name
                    )
                    axes[5 + f].set_ylabel(feature_name)
                    axes[5 + f].legend(loc="upper left")

                axes[-1].set_xlim(0, features_times[-1])
                axes[-1].set_xlabel("Time Index")
                plt.suptitle(f"Debug Plots for Subject {subject_id} from {dataset_name}")
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                debug_plot_path = self.output_dir / "live_figures" / f"{unique_key_suffix}_debug_plot_{subject_id}.png"
                fig.savefig(debug_plot_path, dpi=250)
                print(f"Saved debug plot to {debug_plot_path}")
                plt.close(fig)


            
        # Log batch results if configured
        # if self.config.log_batch and n_test_subjects > 1:
        #     self._log_batch_results(
        #         test_y_flat=test_y_flat,
        #         test_pred_proba_flat=test_pred_proba_flat,
        #         train_threshold=train_threshold,
        #         test_threshold=test_threshold,
        #         test_ids=test_ids,
        #         test_set_names=test_set_names,
        #         train_dataset_name=train_dataset_name,
        #         unique_key_suffix=unique_key_suffix,
        #         verbose=verbose,
        #     )
        # Add results to DataFrame
        for row in results:
            self.results.loc[len(self.results)] = row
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
