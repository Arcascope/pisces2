from typing import List
import numpy as np
import tensorflow as tf

class ThresholdFinder:
    """Given a list of (N-1) accuracies [a0, a1, ..., aN-2] and a batch of N-class probability predictions + true values,
    this class finds a list of (N-1) thresholds [t0, t1, ..., tN-2] that can applied sequentially to the predictions
    to come up with an integer class label in [0, N-1]. The thresholds are computed such that the
    '-vs-rest accuracy' in one-vs-rest scoring of the resulting class labels is as close as possible to the accuracies provided.

    For example, accuracies=[0.95] with wake as class 0 produces WASA95: Wake(0) Accuracy When Sleep Accuracy is 95%.

    More generally, this rule means that for a0, we assign class 0 to all predictions with a probability >= t0; 
    t0 is chosen so that combining classes 1, 2, ..., N-1 into a single "other" gives an accuracy of a0. Then for the
    samples with `y_proba[0] < t0` we assign class 1 to all predictions with a probability >= t1, and so on, and a similar 
    "accuracy on combined class [2, 3, ..., N-1] is a1" statement holds.
    """
    def __init__(self, accuracies=float | np.ndarray | tf.Tensor | List[float]):
        if isinstance(accuracies, float):
            self.accuracies = tf.constant([accuracies], dtype=tf.float32)
        if isinstance(accuracies, (np.ndarray, tf.Tensor)):
            self.accuracies = accuracies
        elif isinstance(accuracies, list):
            self.accuracies = np.array(accuracies)
        else:
            raise ValueError("Thresholds must be a numpy array, TensorFlow tensor, or a list of floats.")
        self.accuracies = tf.convert_to_tensor(self.accuracies, dtype=tf.float32)
        self.thresholds = tf.zeros(shape=(len(self.accuracies),), dtype=tf.float32)
    
    def fit_thresholds(self, y_proba: tf.Tensor, y_true: tf.Tensor) -> tf.Tensor:
        """Finds thresholds based on the provided accuracies and the model's probability predictions. Also saves the thresholds to this class instance to be used for scoring.

        Args:
            y_proba (tf.Tensor): A tensor of shape (batch_size, time, num_classes) containing predicted probabilities.
            y_true (tf.Tensor): A tensor of shape (batch_size, time) containing true class labels.

        Returns:
            tf.Tensor: A tensor of shape (num_classes - 1,) containing the computed thresholds.
        """
        print(y_proba.shape, ".....", y_true.shape)
        num_classes = y_proba.shape[-1]
        if len(self.accuracies) != num_classes - 1:
            raise ValueError(f"Number of accuracies ({len(self.accuracies)}) must be equal to number of classes ({num_classes}) minus one.")

        thresholds = np.zeros(shape=(num_classes - 1,), dtype='float32')
        remaining_proba = tf.ones(shape=(y_proba.shape[0], y_proba.shape[1]), dtype=tf.float32)
        for i in range(num_classes - 1):
            # Calculate the threshold for the i-th accuracy
            target_accuracy = self.accuracies[i]
            # Get the indices where the true label is either i or higher
            indices = tf.where(y_true >= i)
            # Get the corresponding probabilities
            proba = tf.gather_nd(y_proba, indices)
            true = tf.gather_nd(y_true, indices)
            indices_remaining_proba = tf.gather_nd(remaining_proba, indices)
            true_i_other = tf.cast(true > i, tf.float32)
            proba_not_i = 1 - proba[..., i] / indices_remaining_proba

            # "class 1" here is y_true > i, probability of that class is 1 - proba[:, i]
            # target_accuracy is achieved by the rule "guess class 1 if 1 - proba[:, i] >= threshold"
            # i.e. "guess class 0 if proba[:, i] < 1 - threshold"
            # NB: "class 0" here is actually class i for the original problem
            threshold_class_not_i = self.find_threshold_for_class_1_accuracy(
                proba_not_i, true_i_other, target_accuracy)
            # want thresholds to be useful as
            # "if class_proba[i] >= thresholds[i] then i"
            thresholds[i] = 1 - threshold_class_not_i.numpy()  # convert to "if class_proba[i] >= thresholds[i] then i"
            # set up remaining proba for the next round
            remaining_proba -= y_proba[..., i]  # remove the current class probability from the remaining probabilities

        self.thresholds = tf.convert_to_tensor(thresholds, dtype=tf.float32)
        return self.thresholds

    def find_threshold_for_class_1_accuracy(self, proba: tf.Tensor, true: tf.Tensor, target_accuracy: float) -> tf.Tensor:
        """Finds the threshold that achieves the target accuracy on class 1 for the given probabilities and true labels.

        Args:
            proba (tf.Tensor): A tensor of shape (batch_size, time) containing per-timestamp predicted probabilities for class 1 (binary classification).
            true (tf.Tensor): A tensor of shape (batch_size, time) containing true binary labels (0 or 1).
            target_accuracy (float): The target accuracy to achieve for class 1.

        Returns:
            tf.Tensor: The threshold that achieves the target accuracy.
        """
        # Flatten batch and time dimensions
        proba_flat = tf.reshape(proba, [-1])
        true_flat = tf.reshape(true, [-1])

        # Sort probabilities and corresponding true labels
        sorted_indices = tf.argsort(proba_flat, direction='DESCENDING')
        sorted_proba = tf.gather(proba_flat, sorted_indices)
        sorted_true = tf.gather(true_flat, sorted_indices)

        # Calculate cumulative sums
        cum_true = tf.cumsum(sorted_true)

        # Calculate accuracy at each threshold
        accuracies = cum_true / tf.reduce_sum(tf.cast(sorted_true, tf.float32))

        # Find the first threshold where accuracy meets or exceeds the target
        threshold_index = tf.where(accuracies >= target_accuracy)[0]
        
        if len(threshold_index) == 0:
            return tf.constant(0.0)
        threshold_index = threshold_index[0]
        threshold = (sorted_proba[threshold_index] + sorted_proba[threshold_index + 1]) / 2.0 \
            if threshold_index < len(sorted_proba) - 1 \
                else sorted_proba[threshold_index]
        return threshold
    
    def predict(self, y_pred: tf.Tensor) -> tf.Tensor:
        """Applies the thresholds to the predicted probabilities to get class labels.

        Args:
            y_pred (tf.Tensor): A tensor of shape (batch_size, time, num_classes) containing predicted probabilities.

        Returns:
            tf.Tensor: A tensor of shape (batch_size, time) containing predicted class labels.
        """
        batch_size, time, num_classes = y_pred.shape
        y_pred_labels = tf.zeros((batch_size, time), dtype=tf.int32) - 1

        # We are going to filter through the classes. Start with a mask that selects all predictions.
        remaining_proba = tf.reduce_sum(y_pred, axis=-1)
        print("Starting probababilities:\n", remaining_proba.numpy())
        mask = tf.zeros(shape=(batch_size, time), dtype=tf.bool)
        for i in range(num_classes - 1):
            mask = tf.logical_and(
                tf.logical_not(mask),  # mask we did NOT do before
                y_pred[:, :, i] / remaining_proba >= self.thresholds[i] # AND achieves normalized probability for class i
            )
            y_pred_labels = tf.where(mask, i, y_pred_labels)
            remaining_proba -= y_pred[:, :, i]
            print(f"CLASS {i} updates\n{y_pred_labels} ... {remaining_proba} .. {self.thresholds[i]}\n" + "=" * 10 + "\n")

        # # Assign the last class label to all remaining predictions
        y_pred_labels = tf.where(y_pred_labels == -1, num_classes - 1, y_pred_labels)

        return y_pred_labels
    
"""Example of the threshold finding algorithm

Example 1: simple
# already sorted
proba_flat = [0.9, 0.8, 0.7, 0.6, 0.5]
true_flat = [1, 1, 0, 0, 0]

cum_true = [1, 2, 2, 2, 2]  # Cumulative sum of true labels
accuracies = cum_true / 2  # Total number of true labels is 2
print(f"Accuracies: {accuracies.numpy()}")  # [0.5, 1.0, 1.0, 1.0, 1.0]

accuracies >= 0.8  # [False, True, True, True, True]
tf.where(accuracies >= 0.8)[0]  # [1]
threshold_index = tf.where(accuracies >= 0.8)[0][0]  # 1
threshold = sorted_proba[threshold_index]  # 0.8


Example 2: un poco picante
# already sorted
proba_flat = [0.9, 0.8, 0.7, 0.6, 0.5]
true_flat = [1, 1, 0, 1, 0]

cum_true = [1, 2, 2, 3, 3]  # Cumulative sum of true labels
accuracies = cum_true / 3 # Total number of true labels is 3

print(f"Accuracies: {accuracies.numpy()}") # [0.333, 0.667, 0.667, 1.0, 1.0]

accuracies >= 0.8  # [False, False, False, True, True]
"""
def run_simple_example():
    proba_flat = tf.constant([0.9, 0.8, 0.7, 0.6, 0.5], dtype=tf.float32)
    true_flat = tf.constant([1, 1, 0, 0, 0], dtype=tf.float32)
    target_accuracy = 0.8

    finder = ThresholdFinder(accuracies=[target_accuracy])
    threshold = finder.find_threshold_for_class_1_accuracy(proba_flat, true_flat, target_accuracy)
    print(f"Threshold for accuracy {target_accuracy}: {threshold.numpy()}")

def run_picante_1():
    proba_flat_1 = tf.constant([[0.9, 0.8, 0.7, 0.6, 0.5]], dtype=tf.float32)
    proba = tf.stack([1 - proba_flat_1, proba_flat_1], axis=-1)  # shape (1, 5, 2)
    true = tf.constant([[1, 1, 0, 1, 0]], dtype=tf.float32)
    target_accuracy = 0.8

    finder = ThresholdFinder(accuracies=[target_accuracy])
    threshold = finder.fit_thresholds(proba, true)
    print(f"Threshold for accuracy {target_accuracy}: {threshold.numpy()}")
    print(f"Thresholds: {finder.thresholds.numpy()}")
    preds = finder.predict(proba)
    print(f"Predicted class labels: {preds.numpy()}")

def run_multiclass():
    # do 3 classes, 5 timestamps, batch of 1
    proba = tf.constant([[[0.9, 0.05, 0.05],
                          [0.1, 0.8, 0.1],
                          [0.2, 0.3, 0.5],
                          [0.4, 0.4, 0.2],
                          [0.3, 0.3, 0.4]]], dtype=tf.float32)  # shape (1, 5, 3)
    true = tf.constant([[0, 1, 2, 1, 0]], dtype=tf.int32)  # shape (1, 5)
    accuracies = [0.95, 0.85]  # target accuracies for classes 0 and 1
    finder = ThresholdFinder(accuracies=accuracies)
    thresholds = finder.fit_thresholds(proba, true)
    print(f"Thresholds for accuracies {accuracies}: {thresholds.numpy()}")
    preds = finder.predict(proba)
    print(f"Predicted class labels: {preds.numpy()}")



if __name__ == "__main__":
    # run_simple_example()
    # run_picante_1()
    run_multiclass()