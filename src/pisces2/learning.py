import json
import numpy as np
import tensorflow as tf
from typing import List
from .constants import PSG_CLASS_TO_NAME
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score


class MaskedMetrics:
    """Custom metrics that handle -1 (masked) labels correctly."""

    focal_alpha: List[float] = [9.0, 1.0]
    focal_gamma: float = 2.0
    num_classes: int = 2

    @staticmethod
    def get_class_accuracy(class_idx):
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

        class_accuracy.__name__ = f"{PSG_CLASS_TO_NAME[class_idx]}_acc"
        return class_accuracy

    @staticmethod
    @tf.function
    def masked_accuracy(y_true, y_pred_logits):
        """Compute accuracy ignoring -1 labels."""
        if MaskedMetrics.num_classes == 2:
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
    @tf.function
    def masked_focal_loss(y_true, y_pred_logits):
        """Focal loss ignoring -1 labels."""
        if MaskedMetrics.num_classes == 2:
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
            mean_loss = tf.cond(
                num_valid > 0,
                lambda: tf.reduce_sum(masked_loss) / num_valid,
                lambda: tf.constant(0.0),
            )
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


def find_optimal_threshold(
    y_true, y_pred_logits, target_metric="sleep", target_value=0.95, num_classes=2
):
    """Find threshold that achieves target performance on specified metric (binary only)."""
    if num_classes != 2:
        return None  # Not applicable for multi-class

    # Convert logits to probabilities
    y_pred_prob = tf.sigmoid(y_pred_logits).numpy().flatten()

    # Filter out masked values
    mask = y_true != -1
    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred_prob[mask]

    # Define which class we're optimizing for
    target_class = 1 if target_metric == "sleep" else 0

    # Try different thresholds
    thresholds = np.linspace(0.01, 0.99, 299)
    best_threshold = 0.5
    best_diff = float("inf")

    for thresh in thresholds:
        y_pred_binary = (y_pred_filtered > thresh).astype(int)

        # Calculate accuracy for target class
        target_mask = y_true_filtered == target_class
        if np.sum(target_mask) > 0:
            target_accuracy = np.mean(
                y_pred_binary[target_mask] == y_true_filtered[target_mask]
            )

            diff = abs(target_accuracy - target_value)
            if diff < best_diff:
                best_diff = diff
                best_threshold = thresh

    return best_threshold


def evaluate_model(model, X_test, y_test, num_classes, class_names, threshold=0.5):
    """Evaluate model performance."""
    # Get predictions (logits)
    y_pred_logits = model.predict(X_test, verbose=0)

    if num_classes == 2:
        # Binary classification
        y_pred_logits_flat = y_pred_logits.flatten()
        y_test_flat = y_test.flatten() if y_test.ndim > 1 else y_test

        # Convert to probabilities
        y_pred_prob = 1 / (1 + np.exp(-y_pred_logits_flat))

        # Apply threshold
        y_pred_binary = (y_pred_prob > threshold).astype(int)

        # Filter out masked values
        mask = y_test_flat != -1
        y_true_filtered = y_test_flat[mask]
        y_pred_filtered = y_pred_binary[mask]

        # Calculate metrics
        sleep_mask = y_true_filtered == 1
        wake_mask = y_true_filtered == 0

        metrics = {
            "sleep_accuracy": (
                np.mean(y_pred_filtered[sleep_mask] == y_true_filtered[sleep_mask])
                if np.sum(sleep_mask) > 0
                else 0
            ),
            "wake_accuracy": (
                np.mean(y_pred_filtered[wake_mask] == y_true_filtered[wake_mask])
                if np.sum(wake_mask) > 0
                else 0
            ),
            "overall_accuracy": accuracy_score(y_true_filtered, y_pred_filtered),
            "f1_score": f1_score(y_true_filtered, y_pred_filtered, average="weighted"),
            "threshold": threshold,
        }

    else:
        # Multi-class classification
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1).numpy()
        y_pred_class = np.argmax(y_pred_prob, axis=-1)

        y_test_flat = y_test.flatten() if y_test.ndim > 1 else y_test
        y_pred_class_flat = y_pred_class.flatten()

        # Filter out masked values
        mask = y_test_flat != -1
        y_true_filtered = y_test_flat[mask].astype(int)
        y_pred_filtered = y_pred_class_flat[mask]

        metrics = {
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
                class_acc = np.mean(
                    y_pred_filtered[class_mask] == y_true_filtered[class_mask]
                )
                metrics[f"{class_name.lower()}_accuracy"] = class_acc
            else:
                metrics[f"{class_name.lower()}_accuracy"] = 0.0

        # Confusion matrix
        if len(y_true_filtered) > 0:
            cm = confusion_matrix(
                y_true_filtered, y_pred_filtered, labels=list(range(num_classes))
            )
            metrics["confusion_matrix"] = cm

    print(json.dumps(metrics, indent=2))

    return metrics, y_pred_prob
