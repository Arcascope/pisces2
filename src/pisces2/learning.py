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
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from .constants import PSG_CLASS_TO_NAME, SLEEP_CLASS_LABEL, WAKE_CLASS_LABEL


class MaskedMetrics:
    """Custom metrics that handle -1 (masked) labels correctly."""

    focal_alpha: List[float] = [9.0, 1.0]
    focal_gamma: float = 2.0
    num_classes: int = 2
    psg_dt_minues: float = 0.25 # 15 second step


    @staticmethod
    def get_class_accuracy(class_idx, class_name=None):
        """Compute accuracy for a specific class ignoring -1 labels."""

        def class_accuracy(y_true, y_pred_logits):
            y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
            y_pred_class = tf.argmax(y_pred_prob, axis=-1)
            mask = tf.not_equal(y_true, -1)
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
    @tf.function(reduce_retracing=True)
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
        mask = tf.not_equal(y_true, -1.0)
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
    @tf.function(reduce_retracing=True)
    def masked_focal_loss(y_true, y_pred_logits):
        """Focal loss ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            # Binary focal loss (original implementation) - DO NOT CHANGE
            y_true = tf.cast(y_true, tf.float32)
            y_true = tf.reshape(y_true, tf.shape(y_pred_logits))
            gamma = MaskedMetrics.focal_gamma
            mask = tf.not_equal(y_true, -1.0)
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
            mask = tf.cast(tf.not_equal(y_true_flat, -1), tf.float32)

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
    @tf.function(reduce_retracing=True)
    def masked_total_sleep_time(y_wake_sleep: np.ndarray,
                                sleep_class_label: int = SLEEP_CLASS_LABEL,
                                mask_value: int = -1,
                                ):
        """Compute total sleep time ignoring -1 labels."""
        # Flatten inputs
        y_wake_sleep_flat = tf.reshape(y_wake_sleep, [-1])
        # Create mask for valid labels (not -1)
        mask = tf.cast(tf.not_equal(y_wake_sleep_flat, mask_value), tf.float32)

        # Apply mask
        sleep_mask = tf.cast(tf.equal(y_wake_sleep_flat, sleep_class_label), tf.float32)
        masked_sleep = sleep_mask * mask
        total_sleep_time = tf.reduce_sum(masked_sleep)
        return total_sleep_time * MaskedMetrics.psg_dt_minues  # convert to minutes
    
    @staticmethod
    @tf.function(reduce_retracing=True) 
    def masked_tst_error(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         sleep_class_label: int = SLEEP_CLASS_LABEL,
                         mask_value: int = -1,):
        """Compute SIGNED total sleep time error ignoring -1 labels:
        TRUE - PREDICTED
        
        - Negative means over-estimating sleep, PREDICTED > TRUE
        - Positive means under-estimating sleep, PREDICTED < TRUE
        """
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])

        true_tst = MaskedMetrics.masked_total_sleep_time(y_true_flat, sleep_class_label, mask_value)
        pred_tst = MaskedMetrics.masked_total_sleep_time(y_pred_flat, sleep_class_label, mask_value)

        return true_tst - pred_tst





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
        mask = tf.cast(tf.not_equal(y_true_flat, -1), tf.float32)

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
        mask = tf.cast(tf.not_equal(y_true_flat, -1), tf.float32)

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
        mask = y_test_flat != -1
        y_true_filtered = y_test_flat[mask]
        y_pred_filtered = y_pred_class[mask]

        # Calculate metrics
        sleep_mask = y_true_filtered == sleep_class_label
        wake_mask = y_true_filtered == wake_class_label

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
            "threshold": float(sleep_threshold),
            "tst_error": MaskedMetrics.masked_tst_error(
                y_true_filtered, y_pred_filtered, sleep_class_label=sleep_class_label
            ).numpy().item()
        }

    else:
        # Multi-class classification
        y_pred_prob = tf.nn.softmax(y_pred, axis=-1).numpy() if from_logits else y_pred
        # Use a threshold to pick out the wake, then go with most likely
        sleep_threshold = sleep_threshold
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
        mask = y_test_flat != -1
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
        sleep_mask = y_true_filtered != wake_class_label
        # where is it truly sleep AND predicted sleep
        sleep_pred = y_pred_filtered[sleep_mask] != wake_class_label

        metrics["threshold"] = float(sleep_threshold)
        metrics["sleep_accuracy"] = np.mean(sleep_pred) if np.sum(sleep_mask) > 0 else 0.0
        metrics["tst_error"] = MaskedMetrics.masked_tst_error(
            y_true_filtered, y_pred_filtered, sleep_class_label=sleep_class_label
        ).numpy().item()

    return y_pred_class, y_pred_prob, metrics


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
class LOOClassifierConfig:
    """Configuration for LOOClassifier."""
    num_classes: int  # Number of classes
    feature_cache_dir: Path  # Preprocessed features are saved in here.
    focal_alpha: List[float]  # Focal loss alpha values
    sleep_class_label: int  # Label for sleep class
    kernel_width: int = 61  # Default kernel width
    base_filters: int = 4  # Base number of filters
    base_dilation: int = 2  # Base dilation factor
    dilation_multiplier: int = 2  # Dilation multiplier for each layer
    filters_multiplier: int = 2  # Filters multiplier for each layer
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
    tag: str | None = None  # Optional tag for the experiment, use defined by classifier


class LOOClassifier:
    """Base class for classifiers that implement leave-one-out cross-validation."""

    def __init__(
        self,
        datasets: List[DataSetObject],
        output_dir,
        run_metadata,
        config: LOOClassifierConfig,
    ):
        self.datasets = datasets  # List of datasets
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.cache_dir = self.output_dir / "cache"  # Run-specific cache for models/CV
        self.cache_dir.mkdir(exist_ok=True)

        # Consistent cache directory for preprocessed features
        if config.feature_cache_dir:
            self.features_cache_dir = Path(config.feature_cache_dir)
        else:
            # Default to run-specific if not specified (backward compatibility)
            self.features_cache_dir = self.cache_dir

        self.run_metadata = run_metadata
        self.sleep_class_label = config.sleep_class_label

        # Model hyperparameters
        self.kernel_width = config.kernel_width
        self.base_filters = config.base_filters
        self.base_dilation = config.base_dilation
        self.dilation_multiplier = config.dilation_multiplier
        self.filters_multiplier = config.filters_multiplier
        self.num_classes = config.num_classes

        # hold onto this for ease of access
        self.config = config

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Optional[Dict[str, List[str]]] = None,
        sleep_class_label: int = SLEEP_CLASS_LABEL,
    ):
        """Extract features from all subjects across multiple datasets."""
        raise NotImplementedError("Subclasses should implement this method.")

    def leave_one_out_cv(
        self,
        all_features,
        epochs=500,
        batch=8,
        initial_lr=5e-4,
        adaptive_alpha_tuning=False,
    ):
        """Run leave-one-out cross-validation."""
        raise NotImplementedError("Subclasses should implement this method.")
    
    def add_k_new_mc_cv(
        self,
        all_features: Dict[str, MotionExtraction],
        epochs=50,
        batch=8,
        initial_lr=1e-3,
    ):
        """Add k_new subjects to the training set."""
        raise NotImplementedError("Subclasses should implement this method.")

    def summarize_results(self, cv_results: pd.DataFrame):
        """Summarize the results of the cross-validation."""
        raise NotImplementedError("Subclasses should implement this method.")


def main_pipeline(
    datasets: List[DataSetObject],
    sleep_classifier_class: LOOClassifier,
    config: LOOClassifierConfig,
    dataset_ignore_ids: Dict[str, List[str]] = None,
    results_base_dir: Path = None,
    force_retrain: bool = False,  # If True, not skip training splits when cached results exist
):
    """Main pipeline execution for multiple datasets."""
    # CUT: moved to Cache/Artifact object, but not complete
    # Build output directory
    if results_base_dir is None:
        results_base_dir = Path(__file__).parent
    if config.num_classes == 2:
        results_dir = results_base_dir / "sleep_wake_results_multi"
    else:
        results_dir = results_base_dir / "sleep_stage_results_multi"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Get run metadata
    commit_hash = get_git_commit_hash()
    dataset_names_combined = "+".join([ds.name for ds in datasets])

    # Check for existing directories
    existing_dirs = list(results_dir.glob(f"{dataset_names_combined}/*_{commit_hash}"))
    if existing_dirs and not force_retrain:
        # Extract the start time from the existing directory name
        start_time = "_".join(existing_dirs[0].name.split("_")[:2])
        print(f"FOUND EXISTING DIR, setting 'start_time' to existing name {start_time}")
    else:
        start_time = datetime.now().strftime("%Y-%m-%d_%H-%M")

    run_metadata = {
        "data_set_names": dataset_names_combined,
        "commit_hash": commit_hash,
        "start_time": start_time,
    }

    run_dir = results_dir / dataset_names_combined / f"{start_time}_{commit_hash}"
    if config.feature_cache_dir is None:
        config.feature_cache_dir = results_dir / dataset_names_combined / "all_features"
    config.feature_cache_dir.mkdir(parents=True, exist_ok=True)
    # CUT end
    classifier = sleep_classifier_class(
        datasets,
        output_dir=run_dir,
        run_metadata=run_metadata,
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
    if config.k_new is None:
        if config.leave_k_out is not None:
            cv_results = classifier.leave_k_out_mc(
                all_features,
            )
        
        else:
            cv_results = classifier.leave_one_out_cv(
                all_features,
                epochs=500,
                batch=8,
                initial_lr=5e-3,
            )
    else:
        cv_results = classifier.add_k_new_mc_cv(
            all_features,
            epochs=500,
            batch=8,
            initial_lr=5e-3,
        )

    try:

        return classifier, cv_results
    except:
        pass
    print("\nPipeline complete! Results saved to:", classifier.output_dir)



class LOOSplitArtifacts:
    def __init__(
        self,
        results_root: str | Path | None,
        features_cache_dir: str | Path,
        model_cache_extension: str,
        num_classes: int,
        datasets: List[DataSetObject],
        force_retrain: bool = True,
    ):
        self._num_classes = num_classes
        self._results_root = (
            Path(__file__).parent if results_root is None else Path(results_root)
        )
        self._results_dir = results_root / f"{num_classes}_stages_results"
        self.features_cache_extension = Path(features_cache_dir)
        self.model_cache_dir = self._results_dir / model_cache_extension

        self._results_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)

        # Get run metadata
        commit_hash = get_git_commit_hash()
        dataset_names_combined = "+".join([ds.name for ds in datasets])

        # Check for existing directories
        existing_dirs = list(
            self._results_dir.glob(f"{dataset_names_combined}/*_{commit_hash}")
        )
        if existing_dirs and not force_retrain:
            # Extract the start time from the existing directory name
            start_time = "_".join(existing_dirs[0].name.split("_")[:2])
            print(
                f"FOUND EXISTING DIR, setting 'start_time' to existing name {start_time}"
            )
        else:
            start_time = datetime.now().strftime("%Y-%m-%d_%H-%M")

        self.run_metadata = {
            "data_set_names": dataset_names_combined,
            "commit_hash": commit_hash,
            "start_time": start_time,
        }

        run_dir = (
            self._results_dir / dataset_names_combined / f"{start_time}_{commit_hash}"
        )
        if feature_cache_dir is None:
            feature_cache_dir = (
                self._results_dir
                / dataset_names_combined
                / f"{num_classes}_all_features"
            )
        feature_cache_dir.mkdir(parents=True, exist_ok=True)

        self._run_dir = run_dir
        self._feature_cache_dir = feature_cache_dir

        self._csv_results_path = self._results_dir / f"{num_classes}_loo_cv_results.csv"

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def get_csv_header(self) -> List[str]:
        return self._base_csv_header() + self._sleep_classes_header()

    class InnerClass:
        def __init__(self):
            pass

    def _base_csv_header(self) -> List[str]:
        return [
            "subject_id",
            "dataset",
            "training_sets",
            "run_timestamp",
            "last_git_commit",
            "alpha_tuning",
            "",
        ]

    def _sleep_classes_header(self) -> List[str]:
        # we always care about these scores.
        # sleep acc is usually more of a sanity check- should be ~95%
        headers = ["sleep", "wake"]
        if self.num_classes < 3:
            # no additional sleep classes
            return headers
        else:
            nrem_headers = ["nrem"] if self.num_classes == 3 else ["light", "deep"]
            return [*headers, *nrem_headers, "rem"]


def run_multi_dataset_analysis(
    dataset_configs: List[Tuple[str, str]],
    sleep_classifier_class: LOOClassifier,
    config: LOOClassifierConfig,
    dataset_ignore_ids: Dict[str, List[str]] = None,
    results_base_dir: Path = None,
    feature_cache_dir: Path = None,
    force_retrain: bool = False,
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
            results_base_dir=results_base_dir,
            force_retrain=force_retrain,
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
