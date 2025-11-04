from typing import List, Tuple
import numpy as np
import tensorflow as tf

class ThresholdFinder:
    @staticmethod
    def find_optimal_threshold_brute_force(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_class: int,
        target_accuracy: float = 0.95,
        n_thresholds: int = 2999,
        from_logits: bool = True,
        verbose: bool = False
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
            y_pred_prob = y_pred.flatten() if isinstance(y_pred, np.ndarray) \
                else y_pred.numpy().flatten()

        # Filter out masked values
        mask = y_true != -1
        y_true_filtered = y_true[mask]
        target_mask = y_true_filtered == target_class
        if np.sum(target_mask) == 0:
            if verbose:
                print(f"find_optimal_threshold_brute_force: No instances of target class found out of {len(y_true_filtered)}, returning threshold 1.0")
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
        verbose: bool = False
    ) -> float | None:
        """Find threshold that achieves target performance on specified metric (binary only)."""

        # Convert logits to probabilities
        # elements here represent the probability of the target class
        y_pred_prob = tf.softmax(y_pred, axis=-1).numpy().flatten() if from_logits \
            else y_pred.flatten() if isinstance(y_pred, np.ndarray) \
            else y_pred.numpy().flatten()

        # Filter out masked values
        y_true = y_true.flatten() if isinstance(y_true, np.ndarray) \
            else y_true.numpy().flatten()
        mask = y_true >= 0  # unmasked values
        # apply the mask to both y_true and y_pred_prob, so target_mask and y_pred_filtered have the same length
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred_prob[mask]
        target_mask = y_true_filtered == target_class
        if np.sum(target_mask) == 0:
            return 1.0 # want no instances returned, ever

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
            threshold_accuracy = np.mean(
                y_pred_correct
            )
            if verbose:
                print(f"Threshold: {mid:.3f}, Accuracy: {threshold_accuracy:.3f}")
            # Guessing too many positives
            # Need to raise the threshold
            if best_threshold is None or np.abs(threshold_accuracy - target_accuracy) < np.abs(best_accuracy - target_accuracy):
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


