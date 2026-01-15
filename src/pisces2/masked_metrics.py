from typing import List
import tensorflow as tf
import numpy as np
import sklearn

from pisces2.constants import get_class_names


class MaskedMetrics:
    """Custom metrics that handle -1 (masked) labels correctly."""

    focal_alpha: List[float] = [9.0, 1.0]
    focal_gamma: float = 2.0
    num_classes: int = 2
    psg_dt_minutes: float = 30 / 60

    @classmethod
    def set_default_alpha(cls, num_classes: int | None = None):
        """Set the alpha as appropriate based on the number of classes.
        
        The .focal_alpha controls how important failures are to you. It is not a class balancing mechanism! Focal loss automatically handles class imbalance. The alpha controls how much you want to up or down weight errors based on intended application. For example, if you care more about falsely scoring wake as sleep, you want a high value for .focal_alpha[0] relative to the values in .focal_alpha[1:]."""
        if num_classes is None:
            num_classes = cls.num_classes
        biased_ones = np.ones(num_classes, dtype=np.float32)
        biased_ones[0] *= 9.0
        if num_classes > 2:
            # give REM higher importance
            biased_ones[-1] *= 5.0
        cls.focal_alpha = biased_ones

    @classmethod
    def get_class_accuracy(cls, class_idx, class_name=None):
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

        class_name = (
            get_class_names(cls.num_classes)[class_idx]
            if class_name is None
            else class_name
        )
        class_accuracy.__name__ = f"{class_idx}_{class_name}_acc"
        return class_accuracy

    @staticmethod
    def masked_accuracy(y_true, y_pred_logits):
        """Compute accuracy ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            raise NotImplementedError("Not implemented, use num_classes=2 for binary.")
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
    def masked_balanced_accuracy(y_true, y_pred_logits):
        """Balanced accuracy ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            raise NotImplementedError("Not implemented, use num_classes=2 for binary.")
        # Multi-class
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
        y_pred_class = tf.argmax(y_pred_prob, axis=-1)
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, tf.shape(y_pred_class))
        mask = tf.greater_equal(y_true, 0)
        mask = tf.cast(mask, tf.float32)

        y_true_filtered = tf.boolean_mask(y_true, tf.cast(mask, tf.bool))
        y_pred_filtered = tf.boolean_mask(y_pred_class, tf.cast(mask, tf.bool))

        class_weights = sklearn.utils.class_weight.compute_class_weight(
            "balanced",
            classes=np.unique(y_true_filtered.numpy()),
            y=y_true_filtered.numpy(),
        )
        class_weights_tensor = tf.constant(class_weights, dtype=tf.float32)
        y_true_one_hot = tf.one_hot(
            tf.cast(y_true_filtered, tf.int32),
            depth=MaskedMetrics.num_classes,
            dtype=tf.float32,
        )
        y_pred_one_hot = tf.one_hot(
            tf.cast(y_pred_filtered, tf.int32),
            depth=MaskedMetrics.num_classes,
            dtype=tf.float32,
        )
        weights = tf.reduce_sum(class_weights_tensor * y_true_one_hot, axis=-1)
        correct = tf.cast(tf.equal(y_true_filtered, y_pred_filtered), tf.float32)
        weighted_correct = correct * weights
        balanced_accuracy = tf.reduce_sum(weighted_correct) / tf.reduce_sum(weights)
        return balanced_accuracy

    @staticmethod
    def masked_kappa(y_true, y_pred_logits) -> float:
        """Cohen's kappa ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            raise NotImplementedError("Not implemented, use num_classes=2 for binary.")
        # Multi-class
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
        y_pred_class = tf.argmax(y_pred_prob, axis=-1).numpy()

        y_true_np = y_true if isinstance(y_true, np.ndarray) else y_true.numpy()
        mask = y_true_np >= 0
        y_true_filtered = y_true_np[mask]
        y_pred_filtered = y_pred_class[mask]
        kappa = sklearn.metrics.cohen_kappa_score(y_true_filtered, y_pred_filtered)
        return float(kappa)

    @staticmethod
    def masked_focal_loss(y_true, y_pred_logits):
        """Focal loss ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            raise NotImplementedError("Not implemented, use num_classes=2 for binary.")
        # Multi-class focal loss - FIXED to avoid dynamic gather operations
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, MaskedMetrics.num_classes])

        # Create mask for valid labels (not -1)
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Replace -1 labels with 0 (will be masked out anyway)
        y_true_safe = tf.cast(y_true_flat, tf.int32)

        # Clip to valid class range
        y_true_safe = tf.clip_by_value(y_true_safe, 0, MaskedMetrics.num_classes - 1)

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
    def masked_cross_entropy(y_true, y_pred_logits):
        """Cross-entropy loss ignoring -1 labels."""
        if MaskedMetrics.num_classes == 1:
            raise NotImplementedError("Not implemented, use num_classes=2 for binary.")
        # Multi-class
        # Flatten inputs
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, MaskedMetrics.num_classes])

        # Create mask for valid labels (not -1)
        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)

        # Replace -1 labels with 0 (will be masked out anyway)
        y_true_safe = tf.cast(y_true_flat, tf.int32)

        # Clip to valid class range
        y_true_safe = tf.clip_by_value(y_true_safe, 0, MaskedMetrics.num_classes - 1)

        # Compute cross entropy loss for all samples
        ce_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=y_true_safe, logits=y_pred_logits_flat
        )

        # Apply mask to zero out invalid samples
        masked_ce_loss = ce_loss * mask

        # Calculate mean loss only over valid samples
        num_valid = tf.reduce_sum(mask)
        mean_loss = tf.cond(
            num_valid > 0,
            lambda: tf.reduce_sum(masked_ce_loss) / num_valid,
            lambda: tf.constant(0.0),
        )

        return mean_loss
