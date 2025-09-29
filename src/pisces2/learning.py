import os
import json
import sys
from typing import List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import tensorflow as tf
import pandas as pd
import keras
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict
from .data_sets import DataSetObject, MotionExtraction
from .utils import get_git_commit_hash
from .scoring import ThresholdFinder
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    confusion_matrix,
    accuracy_score,
)
from .constants import (
    MAX_INPUT_LEN,
    PSG_CLASS_TO_NAME,
    SLEEP_CLASS_LABEL,
    WAKE_CLASS_LABEL,
)

TST_ERROR_COL = "tst_error"
TRUE_SLEEP_COL = "true_sleep_minutes"


class MaskedMetrics:
    """Custom metrics that handle -1 (masked) labels correctly."""

    focal_alpha: List[float] = [9.0, 1.0]
    focal_gamma: float = 2.0
    num_classes: int = 2
    psg_dt_minutes: float = 30 / 60

    @staticmethod
    def get_class_accuracy(class_idx, class_name=None):
        """Compute accuracy for a specific class ignoring -1 labels."""

        def class_accuracy(y_true, y_pred_logits):
            y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
            y_pred_class = tf.argmax(y_pred_prob, axis=-1)
            mask = tf.greater_equal(y_true, 0)
            mask = tf.cast(mask, tf.float32)
            y_true_class = tf.cast(tf.equal(y_true, class_idx), tf.float32)
            y_pred_class = tf.cast(tf.equal(y_pred_class, class_idx), tf.float32)
            masked_correct = y_true_class * y_pred_class * mask
            true_class = y_true_class * mask
            num_valid = tf.reduce_sum(true_class)
            return tf.reduce_sum(masked_correct) / num_valid

        class_name = PSG_CLASS_TO_NAME[class_idx] if class_name is None else class_name
        class_accuracy.__name__ = f"{class_idx}_{class_name}_acc"
        return class_accuracy

    @staticmethod
    # @tf.function(reduce_retracing=True)
    def masked_accuracy(y_true, y_pred_logits):
        """Compute accuracy ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            # Binary classification (similar to original)
            y_pred = tf.nn.sigmoid(y_pred_logits)
            y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
            y_true = tf.cast(y_true, tf.float32)
            y_true = tf.reshape(y_true, tf.shape(y_pred_binary))
        else:
            # Multi-class
            y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
            y_pred_binary = tf.cast(tf.argmax(y_pred_prob, axis=-1), tf.float32)
            y_true = tf.cast(y_true, tf.float32)
            y_true = tf.reshape(y_true, tf.shape(y_pred_binary))

        # Create mask for valid labels (not -1)
        mask = tf.greater_equal(y_true, 0)
        mask = tf.cast(mask, tf.float32)

        # Apply mask
        correct = tf.cast(tf.equal(y_true, y_pred_binary), tf.float32)
        masked_correct = correct * mask

        # Calculate accuracy
        num_valid = tf.reduce_sum(mask)
        accuracy = tf.cond(
            num_valid > 0,
            lambda: tf.reduce_sum(masked_correct) / num_valid,
            lambda: tf.constant(0.0),
        )

        return accuracy

    @staticmethod
    # @tf.function(reduce_retracing=True)
    def masked_focal_loss(y_true, y_pred_logits):
        """Focal loss ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            # Binary focal loss (original implementation) - DO NOT CHANGE
            y_true = tf.cast(y_true, tf.float32)
            y_true = tf.reshape(y_true, tf.shape(y_pred_logits))
            gamma = MaskedMetrics.focal_gamma
            mask = tf.greater_equal(y_true, 0)
            mask = tf.cast(mask, tf.float32)

            y_true_clipped = tf.clip_by_value(y_true, 0.0, 1.0)

            loss = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=y_true_clipped, logits=y_pred_logits
            )

            y_pred_sigmoid = tf.nn.sigmoid(y_pred_logits)
            p_t = y_pred_sigmoid * y_true_clipped + (1 - y_pred_sigmoid) * (
                1 - y_true_clipped
            )

            # Binary weights
            pos_weight, neg_weight = MaskedMetrics.focal_alpha
            alpha_t = pos_weight * y_true_clipped + neg_weight * (1 - y_true_clipped)
            focal_loss = alpha_t * tf.pow(1 - p_t, gamma) * loss

            masked_loss = focal_loss * mask
            num_valid = tf.reduce_sum(mask)
            # mean_loss = tf.cond(
            #     num_valid > 0,
            #     lambda: tf.reduce_sum(masked_loss) / num_valid,
            #     lambda: tf.constant(0.0),
            # )
            mean_loss = tf.reduce_sum(masked_loss) / num_valid
            return mean_loss
        else:
            # Multi-class focal loss - FIXED to avoid dynamic gather operations
            # Flatten inputs
            y_true_flat = tf.reshape(y_true, [-1])
            y_pred_logits_flat = tf.reshape(
                y_pred_logits, [-1, MaskedMetrics.num_classes]
            )

            # Create mask for valid labels (not -1)
            mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

            # Replace -1 labels with 0 (will be masked out anyway)
            y_true_safe = tf.cast(y_true_flat, tf.int32)

            # Clip to valid class range
            y_true_safe = tf.clip_by_value(
                y_true_safe, 0, MaskedMetrics.num_classes - 1
            )

            # Compute cross entropy loss for all samples
            ce_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y_true_safe, logits=y_pred_logits_flat
            )

            # Get softmax probabilities
            y_pred_softmax = tf.nn.softmax(y_pred_logits_flat, axis=-1)

            # Get the probability of the true class for each sample
            batch_size = tf.shape(y_true_safe)[0]
            indices = tf.stack([tf.range(batch_size), y_true_safe], axis=1)
            p_t = tf.gather_nd(y_pred_softmax, indices)

            # Clip p_t to avoid numerical issues
            p_t = tf.clip_by_value(p_t, 1e-7, 1.0 - 1e-7)

            # Get alpha values for true classes
            alpha_tensor = MaskedMetrics.focal_alpha
            alpha_t = tf.gather(alpha_tensor, y_true_safe)

            # Calculate focal loss
            gamma = MaskedMetrics.focal_gamma
            focal_weight = tf.pow(1.0 - p_t, gamma)
            focal_loss = alpha_t * focal_weight * ce_loss

            # Apply mask to zero out invalid samples
            masked_focal_loss = focal_loss * mask

            # Calculate mean loss only over valid samples
            num_valid = tf.reduce_sum(mask)
            mean_loss = tf.cond(
                num_valid > 0,
                lambda: tf.reduce_sum(masked_focal_loss) / num_valid,
                lambda: tf.constant(0.0),
            )

            return mean_loss

    @staticmethod
    # @tf.function(reduce_retracing=True)
    def masked_total_sleep_time(
        y_wake_sleep: np.ndarray,
        sleep_class_label: int = SLEEP_CLASS_LABEL,
        mask_value: int = -1,
    ):
        """Compute total sleep time ignoring -1 labels."""
        total_sleep_indices = np.sum(y_wake_sleep == sleep_class_label)
        return total_sleep_indices * MaskedMetrics.psg_dt_minutes  # convert to minutes

    @staticmethod
    # @tf.function(reduce_retracing=True)
    def masked_tst_error(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sleep_class_label: int = SLEEP_CLASS_LABEL,
        mask_value: int = -1,
    ) -> Tuple[int, int]:
        """Compute SIGNED total sleep time error ignoring -1 labels:
        TRUE - PREDICTED

        - Negative means over-estimating sleep, PREDICTED > TRUE
        - Positive means under-estimating sleep, PREDICTED < TRUE
        """
        # Flatten inputs
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()

        not_masked = y_pred_flat >= 0
        y_true_flat = y_true_flat[not_masked]
        y_pred_flat = y_pred_flat[not_masked]

        true_tst = MaskedMetrics.masked_total_sleep_time(
            y_true_flat, sleep_class_label, mask_value
        )
        pred_tst = MaskedMetrics.masked_total_sleep_time(
            y_pred_flat, sleep_class_label, mask_value
        )

        return (true_tst - pred_tst), true_tst


@dataclass
class AdaptiveFocalConfig:
    """Configuration for adaptive focal loss with confusion matrix weighting."""

    num_classes: int = 3
    focal_alpha: List[float] = None
    focal_gamma: float = 2.0
    penalty_update_rule: str = "inverse_freq"  # "inverse_freq", "log", "power"
    penalty_alpha: float = 1.0  # Power for power law rule
    smoothing_epsilon: float = 1e-6
    momentum: float = 0.9  # For penalty matrix momentum
    penalty_clip_min: float = 0.1
    penalty_clip_max: float = 10.0

    def __post_init__(self):
        if self.focal_alpha is None:
            self.focal_alpha = [1.0] * self.num_classes


class AdaptiveFocalLoss:
    """Adaptive focal loss with confusion matrix based penalty weighting."""

    def __init__(self, config: AdaptiveFocalConfig):
        self.config = config
        self.num_classes = config.num_classes

        # Initialize penalty matrix as (ones - eye)
        # i.e. equal weight to all mistakes, zero penalty for correct predictions
        self.penalty_matrix = tf.Variable(
            tf.ones([self.num_classes, self.num_classes])
            - tf.eye(self.num_classes, dtype=tf.float32),
            trainable=False,
            name="penalty_matrix",
        )

        # Momentum buffer for penalty matrix
        self.penalty_momentum = tf.Variable(
            tf.zeros((self.num_classes, self.num_classes), dtype=tf.float32),
            trainable=False,
            name="penalty_momentum",
        )

        # Track confusion matrix for updates
        self.confusion_accumulator = tf.Variable(
            tf.zeros((self.num_classes, self.num_classes), dtype=tf.float32),
            trainable=False,
            name="confusion_accumulator",
        )

        # Counter for samples processed
        self.sample_counter = tf.Variable(0, trainable=False, dtype=tf.int64)

    @tf.function(reduce_retracing=True)
    def compute_penalty_weights(self, confusion_matrix: tf.Tensor) -> tf.Tensor:
        """Compute penalty weights from confusion matrix."""
        # Normalize confusion matrix to get error probabilities
        true_counts = tf.reduce_sum(confusion_matrix, axis=1, keepdims=True)
        normalized_confusion = tf.where(
            true_counts > 0,
            confusion_matrix / (true_counts + self.config.smoothing_epsilon),
            tf.zeros_like(confusion_matrix),
        )
        mistakes = normalized_confusion - tf.linalg.eye(
            self.num_classes, dtype=tf.float32
        )
        normalized_penalty = tf.abs(mistakes)  # Ensure no negative values
        # normalized_penalty = normalized_confusion

        # Normalize to sum to 1 across each row
        row_sums = tf.reduce_sum(normalized_penalty, axis=1, keepdims=True)
        normalized_penalty = tf.where(
            row_sums > 0,
            normalized_penalty / (row_sums + self.config.smoothing_epsilon),
            tf.zeros_like(normalized_penalty),
        )

        # Apply penalty update rule
        if self.config.penalty_update_rule == "inverse_freq":
            # Higher penalty for less frequent errors
            penalty_weights = 1.0 / (normalized_penalty + self.config.smoothing_epsilon)
        elif self.config.penalty_update_rule == "log":
            # Logarithmic penalty scaling
            penalty_weights = -tf.math.log(
                normalized_penalty + self.config.smoothing_epsilon
            )
        elif self.config.penalty_update_rule == "power":
            # Power law penalty scaling
            penalty_weights = tf.pow(
                normalized_penalty + self.config.smoothing_epsilon,
                -self.config.penalty_alpha,
            )
        elif self.config.penalty_update_rule == "confusion":
            penalty_weights = normalized_penalty
        else:
            raise ValueError(
                f"Unknown penalty update rule: {self.config.penalty_update_rule}"
            )

        # Clip penalty weights to prevent instability
        penalty_weights = tf.clip_by_value(
            penalty_weights, self.config.penalty_clip_min, self.config.penalty_clip_max
        )

        # Set diagonal to no penalty for correct predictions
        # penalty_weights = tf.linalg.set_diag(penalty_weights, tf.zeros(self.num_classes))
        penalty_weights = tf.linalg.set_diag(penalty_weights, tf.ones(self.num_classes))

        return penalty_weights

    @tf.function(reduce_retracing=True)
    def update_confusion_matrix(self, y_true: tf.Tensor, y_pred_logits: tf.Tensor):
        """Update penalty matrix based on current predictions."""
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, self.num_classes])

        # Create mask for valid labels
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Get valid samples
        valid_indices = tf.where(mask > 0)[:, 0]
        y_true_valid = tf.gather(y_true_flat, valid_indices)
        y_pred_logits_valid = tf.gather(y_pred_logits_flat, valid_indices)

        # Get predicted classes
        y_pred_classes = tf.argmax(y_pred_logits_valid, axis=-1)

        # Update confusion matrix accumulator
        y_true_valid = tf.cast(y_true_valid, tf.int32)
        y_pred_classes = tf.cast(y_pred_classes, tf.int32)

        # compute confusion matrix
        confusion_matrix = tf.zeros(
            (self.num_classes, self.num_classes), dtype=tf.float32
        )
        if tf.size(y_true_valid) > 0:
            confusion_indices = tf.stack([y_true_valid, y_pred_classes], axis=1)
            # tensor_scatter_nd_add = GPU way of saying:
            #   confusion_matrix[y_true_valid[i], predicting y_pred_classes[i]] += 1
            # i.e. confusion_matrix[a, b] == number of times true label a was predicted as b
            confusion_matrix = tf.tensor_scatter_nd_add(
                confusion_matrix,
                confusion_indices,
                tf.ones(tf.shape(y_true_valid), dtype=tf.float32),
            )

        # Accumulate confusion matrix
        self.confusion_accumulator.assign_add(confusion_matrix)
        self.sample_counter.assign_add(tf.cast(tf.size(y_true_valid), tf.int64))

    @tf.function(reduce_retracing=True)
    def apply_penalty_update(self, min_samples: int = 1000):
        """Apply penalty matrix update if enough samples have been processed."""

        def update_penalties():
            # Compute new penalty weights
            new_penalty_weights = self.compute_penalty_weights(
                self.confusion_accumulator
            )

            # Apply momentum
            momentum_update = tf.abs(
                self.config.momentum * self.penalty_momentum
                + (1.0 - self.config.momentum)
                * (new_penalty_weights - self.penalty_matrix)
            ) / float(self.sample_counter)

            # Update penalty matrix
            self.penalty_matrix.assign_add(momentum_update)
            self.penalty_momentum.assign(momentum_update)

            # Reset accumulators
            self.confusion_accumulator.assign(tf.zeros_like(self.confusion_accumulator))
            self.sample_counter.assign(0)

        tf.cond(self.sample_counter >= min_samples, update_penalties, lambda: None)

    @tf.function(reduce_retracing=True)
    def __call__(self, y_true: tf.Tensor, y_pred_logits: tf.Tensor) -> tf.Tensor:
        """Compute adaptive focal loss with confusion matrix weighting."""
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, self.num_classes])

        # Create mask for valid labels
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Replace -1 labels with 0 (will be masked out)
        y_true_safe = tf.cast(y_true_flat, tf.int32)
        y_true_safe = tf.clip_by_value(y_true_safe, 0, self.num_classes - 1)
        # Convert true labels to one-hot encoding
        y_true_onehot = tf.one_hot(y_true_safe, self.num_classes, dtype=tf.float32)

        # Get softmax probabilities
        y_pred_softmax = tf.nn.softmax(y_pred_logits_flat, axis=-1)
        correct_incorrect = -tf.stack(
            [
                tf.math.log(y_pred_softmax + 1e-7),
                tf.math.log(1 - y_pred_softmax + 1e-7),
            ],
            axis=-1,
        )

        # Convert true labels to one-hot
        y_true_picker = tf.stack([y_true_onehot, 1 - y_true_onehot], axis=-1)

        # has log(y_pred) in correct column, log(1 - y_pred) in incorrect column
        log_mat = y_true_picker * correct_incorrect

        penalty_weighted_loss = tf.reduce_sum(
            tf.einsum("bi,ij,bjk->bk", y_true_onehot, self.penalty_matrix, log_mat),
            axis=-1,
        )

        # Apply focal loss modifications
        # Get probability of true class
        p_t = tf.reduce_sum(y_pred_softmax * y_true_onehot, axis=-1)
        p_t = tf.clip_by_value(p_t, 1e-7, 1.0 - 1e-7)

        # Get alpha values for true classes
        # alpha_tensor = tf.constant(self.config.focal_alpha, dtype=tf.float32)
        # alpha_t = tf.gather(alpha_tensor, y_true_safe)

        # Calculate focal weight
        focal_weight = tf.pow(1.0 - p_t, self.config.focal_gamma)

        # Combine penalty weighting with focal loss
        focal_loss = focal_weight * penalty_weighted_loss

        # Apply mask
        masked_focal_loss = focal_loss * mask

        # Calculate mean loss over valid samples
        num_valid = tf.reduce_sum(mask)
        mean_loss = tf.cond(
            num_valid > 0,
            lambda: tf.reduce_sum(masked_focal_loss) / num_valid,
            lambda: tf.constant(0.0),
        )

        return mean_loss


# Usage example and training loop integration
class AdaptiveFocalTrainer:
    """Training helper for adaptive focal loss."""

    def __init__(self, loss_fn: AdaptiveFocalLoss, update_frequency: int = 1000):
        self.loss_fn = loss_fn
        self.update_frequency = update_frequency
        self.step_counter = 0

    def initialize_penalty_matrix(self, y_true: tf.Tensor, y_pred_logits: tf.Tensor):
        """Initialize penalty matrix based on initial predictions."""
        self.loss_fn.update_confusion_matrix(y_true, y_pred_logits)
        self.loss_fn.apply_penalty_update(min_samples=1)

    def train_step(self, model, x_batch, y_batch, optimizer):
        """Single training step with adaptive loss updates."""
        with tf.GradientTape() as tape:
            y_pred_logits = model(x_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred_logits)

        # Update confusion matrix tracking
        self.loss_fn.update_confusion_matrix(y_batch, y_pred_logits)

        # Apply penalty updates periodically
        if self.step_counter % self.update_frequency == 0:
            self.loss_fn.apply_penalty_update()

        # Compute gradients and update model
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        self.step_counter += 1
        return loss

    def get_current_penalty_matrix(self) -> np.ndarray:
        """Get current penalty matrix for inspection."""
        return self.loss_fn.penalty_matrix.numpy()


# Example usage
def create_adaptive_focal_loss(num_classes: int = 3) -> AdaptiveFocalLoss:
    """Create an adaptive focal loss instance."""
    config = AdaptiveFocalConfig(
        num_classes=num_classes,
        focal_alpha=[1.0, 1.0, 1.0],
        focal_gamma=2.0,
        penalty_update_rule="inverse_freq",
        smoothing_epsilon=1e-6,
        momentum=0.9,
        penalty_clip_min=0.1,
        penalty_clip_max=10.0,
    )

    return AdaptiveFocalLoss(config)


def print_metrics(metrics: Dict[str, float | np.ndarray]):
    """Pretty print metrics, handle confusion matrix nicely."""
    metrics_to_print = {}
    for k, v in metrics.items():
        if k == "confusion_matrix" and isinstance(v, np.ndarray):
            print("\nConfusion Matrix:")
            print(v)
        else:
            metrics_to_print[k] = v
    print(json.dumps(metrics_to_print, indent=2))


def evaluate_model_with_scorer(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold_finder: ThresholdFinder,
    class_info: Dict[int, str],  # {class_index: class_name}
):
    """Evaluate model performance using a threshold finder."""
    # Get predictions (logits)
    y_pred_logits = model.predict(X_test, verbose=0)

    # Set probabilities
    if y_pred_logits.shape[-1] < 2:
        # Binary classification, assume giving single probability of class 1
        sigmoid = tf.sigmoid(y_pred_logits[..., 0])
        y_pred_prob = tf.stack([1 - sigmoid, sigmoid], axis=-1)
    else:
        # Multi-class classification
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
    y_test_expanded = False
    if y_pred_logits.shape[0] == 1 and y_test.shape[0] > 1:
        y_test = np.expand_dims(y_test, axis=0)
        y_test_expanded = True

    print(">>>> y_pred_prob shape:", y_pred_prob.shape)
    print(">>>> y_test shape:", y_test.shape)
    acc, class_acc = threshold_finder.evaluate(y_pred=y_pred_prob, y_true=y_test)
    metrics = {
        "overall_accuracy": acc.numpy().item() if isinstance(acc, tf.Tensor) else acc,
        **{
            f"{class_info.get(i, f'class_{i}').lower()}_accuracy": (
                class_acc[i].numpy().item()
                if isinstance(class_acc[i], tf.Tensor)
                else class_acc[i]
            )
            for i in range(len(class_acc))
        },
    }
    metrics["thresholds"] = threshold_finder.thresholds.numpy().tolist()
    return_prob = y_pred_prob[..., 1] if y_pred_logits.shape[-1] < 2 else y_pred_prob
    if y_test_expanded:
        return_prob = return_prob[0]
    return metrics, return_prob


def evaluate_predictions(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    sleep_threshold: float,
    sleep_class_label: int,
    wake_class_label: int,
    num_classes: int,
    class_info: dict,
    from_logits: bool = True,
):
    class_names = list(class_info.values())
    y_pred = y_pred[0] if y_pred.shape[0] == 1 else y_pred
    n_subjects = y_pred.shape[0] if y_pred.ndim > 1 else 1
    if num_classes == 1:

        # Binary classification
        # Convert to probabilities
        y_pred_sleep: np.ndarray
        if y_pred.shape[-1] == 2:
            y_pred_prob = (
                tf.nn.sigmoid(y_pred, axis=-1).numpy() if from_logits else y_pred
            )
            y_pred_sleep = y_pred_prob[..., sleep_class_label].flatten()
        else:
            y_pred_prob = 1 / (1 + np.exp(-y_pred)) if from_logits else y_pred
            y_pred_sleep = y_pred_prob.flatten()

        y_test_flat = y_test.flatten() if y_test.ndim > 1 else y_test

        # Apply threshold
        y_pred_class = (y_pred_sleep > sleep_threshold).astype(int)

        # Filter out masked values
        mask = y_test_flat >= 0
        y_true_filtered = y_test_flat[mask]
        y_pred_filtered = y_pred_class[mask]

        # Calculate metrics
        sleep_mask = y_true_filtered == sleep_class_label
        wake_mask = y_true_filtered == wake_class_label
        tst_error, true_sleep = MaskedMetrics.masked_tst_error(
            y_true_filtered, y_pred_filtered, sleep_class_label=sleep_class_label
        )

        metrics: Dict[str, float | np.ndarray] = {
            "sleep_accuracy": (
                float(np.mean(y_pred_filtered[sleep_mask]))
                if np.sum(sleep_mask) > 0
                else 0.0
            ),
            "wake_accuracy": (
                float(np.mean((1 - y_pred_filtered)[wake_mask]))
                if np.sum(wake_mask) > 0
                else 0.0
            ),
            "overall_accuracy": accuracy_score(y_true_filtered, y_pred_filtered),
            "f1_score": f1_score(y_true_filtered, y_pred_filtered, average="weighted"),
            "kappa": cohen_kappa_score(y_true_filtered, y_pred_filtered),
            "threshold": float(sleep_threshold),
            "tst_error": true_sleep,
            "true_sleep_minutes": true_sleep,
        }

    else:
        # Multi-class classification
        y_pred_prob = tf.nn.softmax(y_pred, axis=-1).numpy() if from_logits else y_pred
        sleep_prob = stage_probabilities_to_sleep(
            y_pred_prob, wake_class=wake_class_label
        )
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
                accuracy_score(y_true_filtered, y_pred_filtered)
                if len(y_true_filtered) > 0
                else 0
            )
        }

        # Per-class accuracies
        for i, class_name in enumerate(class_names):
            class_mask = y_true_filtered == i
            if np.sum(class_mask) > 0:
                class_acc = np.mean(y_pred_filtered[class_mask] == i)
                metrics[f"{class_name.lower()}_accuracy"] = class_acc
            else:
                metrics[f"{class_name.lower()}_accuracy"] = 0.0

        # compute a sleep accuracy by bundling all non-wake together
        # note we have already removed masked timestamps,
        # so != wake_class_label is equivalent to "> 0" when wake is 0.
        sleep_mask = (y_true_filtered != wake_class_label).astype(int)
        sleep_pred = (sleep_prob >= sleep_threshold).flatten().astype(int)
        sleep_pred_filtered = sleep_pred[mask]
        true_sleep_time = np.sum(sleep_mask) * MaskedMetrics.psg_dt_minutes
        pred_sleep_time = np.sum(sleep_pred_filtered) * MaskedMetrics.psg_dt_minutes
        tst_error = true_sleep_time - pred_sleep_time

        metrics["threshold"] = float(sleep_threshold)
        metrics["sleep_accuracy"] = (
            np.mean(sleep_pred_filtered * sleep_mask) if np.sum(sleep_mask) > 0 else 0.0
        )
        metrics["kappa"] = (
            cohen_kappa_score(sleep_mask, sleep_pred_filtered)
            if len(sleep_mask) > 0
            else 0.0
        )
        metrics[TST_ERROR_COL] = tst_error
        metrics[TRUE_SLEEP_COL] = true_sleep_time

    return y_pred_class, y_pred_prob, metrics


def stage_probabilities_to_sleep(
    y_pred_proba: np.ndarray, wake_class: int = 0
) -> np.ndarray:
    sleep_proba = 1 - y_pred_proba[..., wake_class]
    return sleep_proba


def argmax_with_wake_preference(
    y_pred_proba,
    threshold_for_sleep: float,
    wake_class: int = 0,
):
    sleep_proba = 1 - y_pred_proba[..., wake_class]
    wake_pred = sleep_proba <= threshold_for_sleep
    # most likely prediction from the sleep classes
    y_pred_classes = 1 + np.argmax(y_pred_proba[..., 1:], axis=-1)

    # now replace the wake predictions with the wake class, based on bias towards wake
    y_pred_classes = np.where(wake_pred, wake_class, y_pred_classes)
    return y_pred_classes


@dataclass
class ModelXY:
    X: np.ndarray
    time: np.ndarray
    y: np.ndarray | None
    data_set_name: str | None = None


def prepare_io(
    all_sequences_by_source: List[ModelXY],
    num_classes: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare input/output arrays from sequences grouped by source dataset."""
    all_X_sequences = []
    all_y_sequences = []
    all_data_set_names = []
    feature_dt = None
    for model_xy in all_sequences_by_source:
        X_seq = model_xy.X
        t_seq = model_xy.time
        y_seq = model_xy.y
        dataset_name = model_xy.data_set_name

        if feature_dt is None:
            feature_dt = t_seq[1] - t_seq[0]

        print(
            f"Processing {dataset_name} with input shaped like: {X_seq.shape} and labels: {y_seq.shape}"
        )
        all_X_sequences.append(X_seq)
        all_y_sequences.append(y_seq)
        all_data_set_names.append(dataset_name)

    # Convert to numpy arrays
    dataset_array = np.array(all_data_set_names)

    # Find maximum number of sequences
    max_y_len = max([y.shape[0] for y in all_y_sequences])
    max_X_len = max([x.shape[0] for x in all_X_sequences])
    max_y_len = MAX_INPUT_LEN // 2
    max_X_len = MAX_INPUT_LEN

    big_X_inputs: np.ndarray
    big_y_inputs: np.ndarray

    # Create padded arrays
    big_X_inputs = np.zeros(
        (len(all_X_sequences), max_X_len, all_X_sequences[0].shape[1]),
        dtype=np.float32,
    )
    # used to be able to select the values that are actually from data, versus padded to fit a fixed-size input
    # starts out all "False" because by default we assume it's padding. When processing, we will set the True where data is present
    big_X_data_select = np.full_like(big_X_inputs, False, dtype=bool)
    # This helps us select the padded part of channel 0 in the original big_X
    big_X_channel_0_select = np.full_like(big_X_inputs, True, dtype=bool)
    if num_classes == 1:
        big_y_inputs = np.full((len(all_X_sequences), max_y_len), -1, dtype=np.int32)
    else:
        big_y_inputs = np.full((len(all_X_sequences), max_y_len), -1, dtype=np.int32)
    big_time = (
        np.arange(max_X_len, dtype=np.float32) * feature_dt
    )  # Time axis for each sequence

    # Fill arrays with actual data
    for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
        if X_seq.shape[0] > max_X_len:
            X_seq = X_seq[:max_X_len]
        if X_seq.shape[0] % 2 != 0:
            X_seq = X_seq[:-1]
        if y_seq.shape[0] > max_y_len:
            y_seq = y_seq[:max_y_len]
        if y_seq.shape[0] != X_seq.shape[0] // 2:
            new_t_len = min(y_seq.shape[0], X_seq.shape[0] // 2)
            y_seq = y_seq[:new_t_len]
            X_seq = X_seq[: new_t_len * 2]

        # pad with zeros after
        pad_before = 0
        pad_after = max_X_len - X_seq.shape[0] - pad_before
        X_data_select = np.full_like(X_seq, True, dtype=bool)
        channel_0_select = np.full_like(X_seq[:, 0], True, dtype=bool)
        X_seq_padded = np.pad(X_seq, ((pad_before, pad_after), (0, 0)), mode="constant")
        # pad this boolean array with "False" entries, to show where we do NOT have data
        X_data_select_padded = np.pad(
            X_data_select,
            ((pad_before, pad_after), (0, 0)),
            mode="constant",
            constant_values=False,
        )

        channel_0_select_padded = np.pad(
            channel_0_select,
            (pad_before, pad_after),
            mode="constant",
            constant_values=False,
        )

        big_X_inputs[i] = X_seq_padded
        big_X_data_select[i] = X_data_select_padded
        big_X_channel_0_select[i, :, 0] = channel_0_select_padded

        # find the same padding for y
        pad_before_y = 0
        pad_after_y = max_y_len - y_seq.shape[0] - pad_before_y
        y_seq_padded = np.pad(
            y_seq, (pad_before_y, pad_after_y), mode="constant", constant_values=-2
        )
        big_y_inputs[i] = y_seq_padded.astype(np.int32)

    # now do normalization by dataset
    unique_sets = np.unique(dataset_array)
    for dataset_name in unique_sets:
        select = dataset_array == dataset_name
        # Stack all sequences for this dataset
        dataset_X = big_X_inputs[select]
        dataset_not_padded = big_X_data_select[select]
        dataset_to_normalize = dataset_X[dataset_not_padded]
        # 2 is the freq sum axis
        INACTIVE_THRESHOLD = 4.0
        dataset_to_normalize = dataset_to_normalize.reshape(-1, dataset_X.shape[-1])
        inactive_sel = dataset_to_normalize[..., 0] < INACTIVE_THRESHOLD
        mean_value = np.mean(dataset_to_normalize[inactive_sel], axis=0)
        std_value = np.std(dataset_to_normalize[inactive_sel], axis=0)
        dataset_X = (dataset_X - mean_value) / (std_value + 1e-7)
        dataset_X[~dataset_not_padded] = 0.0  # zero out padding
        dataset_X[~big_X_channel_0_select[select]] = INACTIVE_THRESHOLD
        big_X_inputs[select] = dataset_X

    return big_X_inputs, big_y_inputs, big_time, dataset_array


class PreparedIO:
    def __init__(
        self, X: np.ndarray, y: np.ndarray, time: np.ndarray, dataset_names: np.ndarray
    ):
        self.X = X
        self.y = y
        self.time = time
        self.dataset_names = dataset_names


def prepare_io_2(
    all_sequences_by_source: List[ModelXY],
    num_classes: int = 4,
) -> PreparedIO:
    X, y, time, dataset_names = prepare_io(all_sequences_by_source, num_classes)
    return PreparedIO(X=X, y=y, time=time, dataset_names=dataset_names)


@dataclass
class LOOClassifierConfig:
    """Configuration for LOOClassifier."""

    num_classes: int  # Number of classes
    results_base_dir: Path  # Folder into which the results are written. There are sub-folders organized by artifact type here.
    feature_cache_dir: Path  # Preprocessed features are saved in here.
    focal_alpha: List[float]  # Focal loss alpha values
    sleep_class_label: int  # Label for sleep class
    epochs: int = 50
    batch: int = 8
    force_retrain: bool = (
        False  # Whether to force retraining even if results exist. Setting to False will skip training if results already exist, allowing multi-session experiments to pick up where they left off/crashed.
    )
    kernel_width: int = 61  # Default kernel width
    base_filters: int = 4  # Base number of filters
    base_dilation: int = 2  # Base dilation factor
    dilation_multiplier: int = 2  # Dilation multiplier for each layer
    filters_multiplier: int = 2  # Filters multiplier for each layer
    num_heads: int = 2  # Number of heads in the MultiHeadedAttention
    l1reg: float = 9.351844834782761e-05  # regularization strength
    lr: float = 0.0056
    weight_decay: float = 0.008377428348159266
    adaptive_alpha_tuning: bool = False  # Whether to use adaptive alpha tuning
    balance_weights: bool = True  # Whether to balance class weights
    # these control which datasets to use for training/testing,
    # allows you to do somethign like "train on set A, test on set B" or "train on set A + B, test only on set A"
    # controls which datasets to use for training; if None, use all datasets
    training_sets: List[str] = None
    # controls which datasets to use for testing; if None, use all datasets
    testing_sets: List[str] = None
    k_new: int | List[int] | None = None
    leave_k_out: int | None = None  # If set, leave k subjects out for testing
    mc_iter: int = 1
    leave_k_out_mc_iter: int = 1  # Used in certain multi-tiered MC scenarios
    tag: str | None = None  # Optional tag for the experiment, use defined by classifier
    roc_legend: str | None = (
        None,
    )  # Optional legend entry for ROC plots, if None defaults to loop-defined one.
    # Allows setting an ultimate end extension.
    # If None, classifiers tend to put things in
    # results_base_dir / "<dataset_names_combined>" / "<start_time>_<last_commit_hash>"
    run_extn: str | None = None


class LOOClassifier:
    """Base class for classifiers that implement leave-one-out cross-validation."""

    def _set_up_results_dir(self):
        config = self.config
        results_base_dir = config.results_base_dir
        # Build output directory
        if results_base_dir is None:
            results_base_dir = Path(__file__).parent
            if config.num_classes == 2:
                results_dir = results_base_dir / "sleep_wake_results_multi"
            else:
                results_dir = results_base_dir / "sleep_stage_results_multi"
        else:
            results_dir = results_base_dir
        results_dir.mkdir(parents=True, exist_ok=True)

        # Get run metadata
        commit_hash = get_git_commit_hash()
        self.commit_hash = commit_hash
        dataset_names_combined = "+".join([ds for ds in config.training_sets])

        # Set up the experiment's output dir, which is a combinatino of the base dir and additional metadata, or a specific output folder.
        self.output_dir: Path
        self.start_time = datetime.now().strftime("%Y-%m-%d_%H-%M")
        if config.run_extn is not None:
            self.output_dir = results_dir / config.run_extn
        else:
            existing_dirs = list(
                results_dir.glob(f"{dataset_names_combined}/*_{commit_hash}")
            )
            if existing_dirs and not config.force_retrain:
                # Extract the start time from the existing directory name
                self.start_time = "_".join(existing_dirs[0].name.split("_")[:2])
                print(
                    f"FOUND EXISTING DIR, setting 'start_time' to existing name {self.start_time}"
                )
            else:
                print(
                    f"NEW RUN, setting 'start_time' to current time {self.start_time}"
                )
            self.output_dir = (
                results_dir
                / dataset_names_combined
                / f"{self.start_time}_{commit_hash}"
            )
        if config.feature_cache_dir is None:
            config.feature_cache_dir = results_dir / "all_features"
        config.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        if config.feature_cache_dir:
            self.features_cache_dir = Path(config.feature_cache_dir)
        else:
            # Default to run-specific if not specified (backward compatibility)
            self.features_cache_dir = self.training_artifacts
        self.training_artifacts = (
            self.output_dir / "training_artifacts"
        )  # Run-specific cache for models/CV
        self.training_artifacts.mkdir(parents=True, exist_ok=True)

    def __init__(
        self,
        datasets: List[DataSetObject],
        config: LOOClassifierConfig,
    ):
        self.datasets = datasets  # List of datasets
        self.config = config

        self._set_up_results_dir()

        self.sleep_class_label = config.sleep_class_label

        # Model hyperparameters
        self.kernel_width = config.kernel_width
        self.base_filters = config.base_filters
        self.base_dilation = config.base_dilation
        self.dilation_multiplier = config.dilation_multiplier
        self.filters_multiplier = config.filters_multiplier
        self.num_classes = config.num_classes

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Optional[Dict[str, List[str]]] = None,
        sleep_class_label: int = SLEEP_CLASS_LABEL,
    ):
        """Extract features from all subjects across multiple datasets."""
        raise NotImplementedError("Subclasses should implement this method.")

    def perform_cross_validation(
        self,
        all_features: Dict[str, MotionExtraction],
    ):
        """Perform cross-validation on the extracted features."""
        raise NotImplementedError("Subclasses should implement this method.")

    def summarize_results(self, cv_results: pd.DataFrame):
        """Summarize the results of the cross-validation."""
        raise NotImplementedError("Subclasses should implement this method.")


def main_pipeline(
    datasets: List[DataSetObject],
    sleep_classifier_class: LOOClassifier,
    config: LOOClassifierConfig,
    dataset_ignore_ids: Dict[str, List[str]] = None,
):
    """Main pipeline execution for multiple datasets."""
    # CUT end
    classifier = sleep_classifier_class(
        datasets,
        config=config,
    )

    # Extract features
    print(f"Extracting features from {len(datasets)} datasets...")

    # Extract features for all subjects from all datasets
    all_features = classifier.extract_all_features_multi_dataset(
        dataset_ignore_ids=dataset_ignore_ids,
        sleep_class_label=1,
    )

    if len(all_features) == 0:
        print("No valid subjects found!")
        return None, None, None

    print(
        f"Successfully extracted features for {len(all_features)} subjects across {len(datasets)} datasets"
    )

    # Run cross-validation
    print("\nRunning leave-one-out cross-validation...")
    MaskedMetrics.num_classes = config.num_classes
    MaskedMetrics.focal_alpha = config.focal_alpha
    try:
        cv_results = classifier.perform_cross_validation(
            all_features,
        )
        try:
            config_path = classifier.output_dir / "config.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config_path, "w") as f:
                config_dict = jsonify_dict(config.__dict__)
                json.dump(config_dict, f, indent=2)
        except Exception as e:
            print(f"Failed to save config: {e}")

        print("\nPipeline complete! Results saved to:", classifier.output_dir)
        return classifier, cv_results
    except Exception as e:
        raise e


def jsonify_dict(d: dict):
    for k in d:
        if isinstance(d[k], Path):
            d[k] = str(d[k])
        if isinstance(d[k], (set, tuple)):
            d[k] = list(d[k])
        if isinstance(d[k], np.ndarray):
            d[k] = d[k].tolist()
    return d


def run_multi_dataset_analysis(
    dataset_configs: List[Tuple[str, str]],
    sleep_classifier_class: LOOClassifier,
    config: LOOClassifierConfig,
    dataset_ignore_ids: Dict[str, List[str]] = None,
):
    """
    Run the complete multi-dataset sleep-wake analysis pipeline.

    Args:
        dataset_configs: List of tuples (dataset_name, data_dir_path)
        dataset_subject_ids: Optional dict mapping dataset names to lists of subject IDs to use
        sleep_classifier_class: Class implementing the sleep classifier
        num_classes: Number of sleep stages (2 for sleep/wake, 3 for NREM/REM, 4 for full stages)
        focal_alpha: List of focal alpha values for adaptive focal loss
        dataset_ignore_ids: Optional dict mapping dataset names to lists of subject IDs to ignore
        results_base_dir: Base directory to save results
        feature_cache_dir: Directory to cache extracted features
        adaptive_alpha_tuning: Whether to use adaptive alpha tuning for focal loss. This adds an additional training step to fine-tune the focal alpha values based on the confusion matrix of the model.
    """
    datasets = []

    # Load all datasets
    for dataset_name, data_dir in dataset_configs:
        data_dir_path = Path(data_dir)
        print(f"Loading dataset {dataset_name} from {data_dir_path}")

        dataset_objs = DataSetObject.find_data_sets(data_dir_path)
        dataset = dataset_objs.get(dataset_name)

        if dataset is None:
            raise ValueError(f"Dataset {dataset_name} not found in {data_dir_path}")

        # Parse the data
        dataset.parse_data()
        print(f"Loaded dataset {dataset_name} with {len(dataset.ids)} subjects")

        datasets.append(dataset)

    # Run the main pipeline
    try:
        classifier, cv_results = main_pipeline(
            datasets,
            sleep_classifier_class,
            config=config,
            dataset_ignore_ids=dataset_ignore_ids,
        )

        try:
            print("\n" + "=" * 50)
            print("MULTI-DATASET ANALYSIS COMPLETE!")
            print("=" * 50)
            print(f"Results saved to: {classifier.output_dir}")
            print(f"Number of subjects analyzed: {len(cv_results)}")
            print(f"Datasets combined: {[ds.name for ds in datasets]}")
        except Exception as e:
            print(f"Minor printing issue just proceeding...")
            print(e)

        return classifier, cv_results

    except Exception as e:
        print(f"Error during analysis: {e}")
        raise e


def keras_to_tflite(
    model_path: Path,
    save_path: Path,
) -> None:
    model = keras.models.load_model(model_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Supported types are important for matching .keras and .tflite model outputs
    converter.target_spec.supported_types = [tf.float32]
    tflite_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_model)
    print(f"Converted Keras model to TFLite and saved to {save_path}")
