import numpy as np
import pytest

from pisces2.scoring import (
    ThresholdFinder,
    argmax_with_wake_preference,
    evaluate_predictions,
    stage_probabilities_to_sleep,
)


class TestStageProbabilitiesToSleep:
    def test_basic(self):
        # 3-class probs: [wake=0.8, N1=0.1, N2=0.1]
        proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]])
        result = stage_probabilities_to_sleep(proba, wake_class=0)
        np.testing.assert_almost_equal(result, [0.2, 0.8])


class TestArgmaxWithWakePreference:
    def test_low_sleep_prob_predicts_wake(self):
        # wake prob = 0.9, so sleep_prob = 0.1
        proba = np.array([[0.9, 0.05, 0.05]])
        result = argmax_with_wake_preference(proba, threshold_for_sleep=0.5)
        assert result[0] == 0  # wake

    def test_high_sleep_prob_predicts_sleep_class(self):
        # wake prob = 0.1, N2 = 0.6 is highest sleep class
        proba = np.array([[0.1, 0.3, 0.6]])
        result = argmax_with_wake_preference(proba, threshold_for_sleep=0.5)
        assert result[0] == 2  # N2 (index 2)


class TestThresholdFinderBruteForce:
    def test_perfect_predictions(self):
        # Target class 1: all predictions are correct
        y_true = np.array([0, 0, 1, 1, 1, 0])
        y_pred = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.1])
        threshold = ThresholdFinder.find_optimal_threshold_brute_force(
            y_true, y_pred, target_class=1, target_accuracy=0.95, from_logits=False
        )
        assert isinstance(threshold, float)
        assert 0.0 < threshold < 1.0

    def test_returns_float_for_random(self, rng):
        y_true = rng.integers(0, 2, size=100)
        y_pred = rng.random(100)
        threshold = ThresholdFinder.find_optimal_threshold_brute_force(
            y_true, y_pred, target_class=1, target_accuracy=0.8, from_logits=False
        )
        assert isinstance(threshold, float)
        assert 0.0 < threshold < 1.0


class TestThresholdFinderBinarySearch:
    def test_returns_float(self):
        y_true = np.array([0, 0, 1, 1, 1, 0])
        y_pred = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.1])
        threshold = ThresholdFinder.find_optimal_threshold_binary_search(
            y_true, y_pred, target_class=1, target_accuracy=0.95, from_logits=False
        )
        assert isinstance(threshold, (float, np.floating))
        assert 0.0 < float(threshold) < 1.0


class TestEvaluatePredictions:
    def test_known_labels(self):
        n = 20
        # Perfect predictions: wake(0) and sleep(1)
        y_test = np.array([0] * 10 + [1] * 10)
        # Probabilities: strong wake for first 10, strong sleep for last 10
        y_pred = np.zeros((n, 2))
        y_pred[:10, 0] = 0.9  # wake
        y_pred[:10, 1] = 0.1
        y_pred[10:, 0] = 0.1
        y_pred[10:, 1] = 0.9  # sleep

        class_info = {0: "Wake", 1: "Sleep"}
        y_pred_class, y_pred_prob, metrics = evaluate_predictions(
            y_test, y_pred,
            sleep_threshold=0.5,
            sleep_class_label=1,
            wake_class_label=0,
            num_classes=2,
            class_info=class_info,
            from_logits=False,
        )
        assert "overall_accuracy" in metrics
        assert "wake_accuracy" in metrics
        assert "sleep_accuracy" in metrics
        assert "kappa" in metrics
        assert "tst_error" in metrics
        assert "f1_sleep_wake" in metrics
        # Perfect predictions should give high accuracy
        assert metrics["overall_accuracy"] == 1.0

    def test_masked_values_excluded(self):
        y_test = np.array([0, 1, -1, 0, 1])  # -1 is masked
        y_pred = np.zeros((5, 2))
        y_pred[0, 0] = 0.9; y_pred[0, 1] = 0.1
        y_pred[1, 0] = 0.1; y_pred[1, 1] = 0.9
        y_pred[2, 0] = 0.5; y_pred[2, 1] = 0.5  # masked, shouldn't matter
        y_pred[3, 0] = 0.9; y_pred[3, 1] = 0.1
        y_pred[4, 0] = 0.1; y_pred[4, 1] = 0.9

        class_info = {0: "Wake", 1: "Sleep"}
        _, _, metrics = evaluate_predictions(
            y_test, y_pred,
            sleep_threshold=0.5,
            sleep_class_label=1,
            wake_class_label=0,
            num_classes=2,
            class_info=class_info,
            from_logits=False,
        )
        # Only 4 unmasked samples, all correct
        assert metrics["overall_accuracy"] == 1.0
