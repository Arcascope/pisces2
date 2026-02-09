from typing import List
import tensorflow as tf
import numpy as np
import sklearn
import keras

from pisces2.constants import get_class_names


@keras.saving.register_keras_serializable(package="pisces2")
class MaskedFocalLoss(keras.losses.Loss):
    """Focal loss that handles -1 (masked) labels correctly.

    This is a serializable Keras loss class that can be saved and loaded
    with compiled models.
    """

    def __init__(
        self,
        num_classes: int = 2,
        focal_alpha: List[float] | None = None,
        focal_gamma: float = 2.0,
        name: str = "masked_focal_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.focal_gamma = focal_gamma

        # Set default alpha based on num_classes
        if focal_alpha is None:
            focal_alpha = np.ones(num_classes, dtype=np.float32)
            # focal_alpha[0] *= 9.0  # Higher weight for wake class
            # if num_classes > 2:
            #     focal_alpha[-1] *= 5.0  # Higher weight for REM
        self.focal_alpha = list(focal_alpha)

    def call(self, y_true, y_pred_logits):
        """Compute focal loss ignoring -1 labels."""
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, self.num_classes])

        # Create mask for valid labels (not -1)
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Replace -1 labels with 0 (will be masked out anyway)
        y_true_safe = tf.cast(y_true_flat, tf.int32)
        y_true_safe = tf.clip_by_value(y_true_safe, 0, self.num_classes - 1)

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
        alpha_tensor = tf.constant(self.focal_alpha, dtype=tf.float32)
        alpha_t = tf.gather(alpha_tensor, y_true_safe)

        # Calculate focal loss
        focal_weight = tf.pow(1.0 - p_t, self.focal_gamma)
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

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "focal_alpha": self.focal_alpha,
            "focal_gamma": self.focal_gamma,
        })
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class MaskedClassAccuracy(keras.metrics.Metric):
    """Accuracy metric for a specific class that handles -1 (masked) labels.

    This is a serializable Keras metric class that can be saved and loaded
    with compiled models. Uses streaming computation for accurate batch metrics.
    """

    def __init__(
        self,
        class_idx: int,
        class_name: str,
        num_classes: int = 2,
        name: str | None = None,
        **kwargs,
    ):
        # Generate name from class info if not provided
        if name is None:
            name = f"{class_idx}_{class_name}_acc"
        super().__init__(name=name, **kwargs)

        self.class_idx = class_idx
        self.class_name = class_name
        self.num_classes = num_classes

        # State variables for streaming computation
        self.total_correct = self.add_weight(
            name="total_correct", initializer="zeros", dtype=tf.float32
        )
        self.total_count = self.add_weight(
            name="total_count", initializer="zeros", dtype=tf.float32
        )

    def update_state(self, y_true, y_pred_logits, sample_weight=None):
        """Update state with batch results."""
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
        y_pred_class = tf.argmax(y_pred_prob, axis=-1)

        # Flatten for consistent processing
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred_class, [-1])

        # Create mask for valid labels (not -1)
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Check where true class matches our target class
        y_true_class = tf.cast(tf.equal(y_true_flat, self.class_idx), tf.float32)
        y_pred_is_class = tf.cast(tf.equal(y_pred_flat, self.class_idx), tf.float32)

        # Correct predictions for this class (only where true is this class)
        masked_correct = y_true_class * y_pred_is_class * mask
        true_class_count = y_true_class * mask

        self.total_correct.assign_add(tf.reduce_sum(masked_correct))
        self.total_count.assign_add(tf.reduce_sum(true_class_count))

    def result(self):
        """Compute the metric result."""
        return tf.cond(
            self.total_count > 0,
            lambda: self.total_correct / self.total_count,
            lambda: tf.constant(0.0),
        )

    def reset_state(self):
        """Reset metric state."""
        self.total_correct.assign(0.0)
        self.total_count.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config.update({
            "class_idx": self.class_idx,
            "class_name": self.class_name,
            "num_classes": self.num_classes,
        })
        return config

