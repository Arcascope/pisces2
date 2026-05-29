"""Unit tests for CrossValidationScorer."""

import os
import tempfile
import numpy as np
import tensorflow as tf
import keras
from pathlib import Path

from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.models.conv_models import TwoPathSleepModel, TwoPathModelConfig


def create_test_model(time_steps, n_features, num_classes):
    """Create a simple model that preserves time dimension for testing."""
    return keras.Sequential(
        [
            keras.layers.Input(shape=(time_steps, n_features)),
            keras.layers.Conv1D(16, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(
                num_classes, 1, padding="same"
            ),  # 1x1 conv to num_classes
        ]
    )


def test_scorer_initialization():
    """Test that scorer initializes correctly with different configurations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test 2-class configuration
        config_2 = ScorerConfig(num_classes=2)
        scorer_2 = CrossValidationScorer(
            output_dir=Path(tmpdir),
            config=config_2,
        )
        assert len(scorer_2.class_names) == 2
        assert "Wake" in scorer_2.class_names
        assert "Sleep" in scorer_2.class_names

        # Test 3-class configuration
        config_3 = ScorerConfig(num_classes=3)
        scorer_3 = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config_3,
        )
        assert len(scorer_3.class_names) == 3
        assert "NREM" in scorer_3.class_names
        assert "REM" in scorer_3.class_names

        # Test 4-class configuration
        config_4 = ScorerConfig(num_classes=4)
        scorer_4 = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config_4,
        )
        assert len(scorer_4.class_names) == 4
        assert "Light" in scorer_4.class_names
        assert "Deep" in scorer_4.class_names
        assert "REM" in scorer_4.class_names

        print("✓ Scorer initialization tests passed")


def test_threshold_finding():
    """Test threshold finding functionality."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ScorerConfig(num_classes=2, target_sleep_accuracy=0.95)
        scorer = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config,
        )

        # Create synthetic data where wake=0, sleep=1
        n_samples = 1000
        y_true = np.random.randint(0, 2, size=n_samples)

        # Create probabilities that are somewhat correlated with true labels
        y_pred_proba = np.zeros((n_samples, 2))
        for i in range(n_samples):
            if y_true[i] == 0:  # Wake
                y_pred_proba[i] = [0.7, 0.3]  # High wake prob
            else:  # Sleep
                y_pred_proba[i] = [0.2, 0.8]  # High sleep prob

        # Add some noise
        y_pred_proba += np.random.randn(n_samples, 2) * 0.1
        y_pred_proba = np.clip(y_pred_proba, 0.01, 0.99)
        y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

        # Find threshold
        threshold = scorer.find_threshold_for_sleep_accuracy(
            y_true=y_true,
            y_pred_proba=y_pred_proba,
            target_accuracy=0.95,
        )

        assert 0.0 < threshold < 1.0
        print(f"✓ Threshold finding test passed (threshold={threshold:.4f})")


def test_evaluate_single_subject():
    """Test evaluation of a single subject."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ScorerConfig(num_classes=2)
        scorer = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config,
        )

        # Create synthetic data
        n_timesteps = 500
        y_true = np.random.randint(0, 2, size=n_timesteps)

        # Create probabilities
        y_pred_proba = np.random.rand(n_timesteps, 2)
        y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

        # Evaluate
        metrics = scorer.evaluate_single_subject(
            y_true=y_true,
            y_pred_proba=y_pred_proba,
            val_threshold=0.5,
            test_threshold=0.5,
        )

        # Per-class metrics (from val threshold, no suffix)
        assert "wake_accuracy" in metrics

        # Threshold-dependent metrics have proper suffixes
        for suffix in ("_val_threshold", "_test_threshold"):
            assert f"sleep_accuracy{suffix}" in metrics
            assert f"wake_accuracy{suffix}" in metrics
            assert f"overall_accuracy{suffix}" in metrics
            assert f"pred_waso_minutes{suffix}" in metrics
            assert f"pred_waso_count{suffix}" in metrics
            assert f"kappa{suffix}" in metrics

        # Truth metrics (no suffix)
        assert "true_waso_minutes" in metrics
        assert "true_waso_count" in metrics

        print("✓ Single subject evaluation test passed")


def test_fieldnames_match_evaluate_output():
    """Verify _build_fieldnames() and evaluate_single_subject() produce consistent keys.

    This test prevents the class of bug where the CSV header and the row data
    dict get out of sync.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ScorerConfig(num_classes=4)
        scorer = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config,
        )

        n_timesteps = 200
        y_true = np.random.randint(0, 4, size=n_timesteps)
        y_pred_proba = np.random.rand(n_timesteps, 4)
        y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

        metrics = scorer.evaluate_single_subject(
            y_true=y_true,
            y_pred_proba=y_pred_proba,
            val_threshold=0.5,
            test_threshold=0.5,
        )

        # Fieldnames minus header/custom columns should exactly match metrics keys
        header_and_custom = set(scorer.HEADER_COLUMNS) | {
            m.name for m in scorer.custom_metrics
        }
        expected_metric_columns = set(scorer.fieldnames) - header_and_custom
        actual_metric_keys = set(metrics.keys())

        assert expected_metric_columns == actual_metric_keys, (
            f"Fieldname mismatch!\n"
            f"  In fieldnames but not in metrics: {expected_metric_columns - actual_metric_keys}\n"
            f"  In metrics but not in fieldnames: {actual_metric_keys - expected_metric_columns}"
        )

        print("✓ Fieldnames consistency test passed")


def test_full_evaluation_pipeline():
    """Test the full evaluation pipeline with a dummy model."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create config and scorer
        config = ScorerConfig(num_classes=4)
        scorer = CrossValidationScorer(
            output_dir=Path(str(tmpdir)),
            config=config,
        )

        # Create dummy model
        time_steps = 1000
        n_features = 3
        model_cfg = TwoPathModelConfig(
            name="2path",
            num_classes=4,
            base_filters=4,
            kernel_width=7,
            n_dilated_layers=2,
            n_main_layers=2,
            channels=0,
            x_length=time_steps,
            y_length=time_steps,
        )
        model = TwoPathSleepModel(config=model_cfg)
        # Build the model
        dummy_input = tf.random.normal((1, time_steps, n_features))
        _ = model.infer(dummy_input)

        # Create dummy data
        n_train = 5
        n_test = 1
        X_train = np.random.randn(n_train, time_steps, n_features)
        y_train = np.random.randint(0, 4, size=(n_train, time_steps))
        X_test = np.random.randn(n_test, time_steps, n_features)
        y_test = np.random.randint(0, 4, size=(n_test, time_steps))

        test_ids = ["subj_001"]
        test_set_names = ["dataset_A"]

        # Evaluate
        results = scorer.evaluate(
            model=model,
            val_x=X_train,
            val_y=y_train,
            test_x=X_test,
            test_y=y_test,
            test_set_names=test_set_names,
            test_ids=test_ids,
            train_dataset_name="mixed",
            verbose=False,
        )

        # Check results
        assert len(results) == n_test
        for result in results:
            assert "unique_key" in result
            assert "subject_id" in result
            assert "val_threshold" in result
            assert "test_threshold" in result
            assert "wake_accuracy" in result
            assert "light_accuracy" in result
            assert "deep_accuracy" in result
            assert "rem_accuracy" in result

        # Check that CSV files were created
        csv_path = scorer.filepath
        assert csv_path.exists()

        # Verify CSV has correct number of rows (header + n_test)
        with open(csv_path) as f:
            lines = f.readlines()
            assert len(lines) == n_test + 1  # header + 2 data rows

        print("✓ Full evaluation pipeline test passed")


def test_config_serialization():
    """Test configuration serialization to/from JSON."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create config
        config = ScorerConfig(
            num_classes=3,
            target_sleep_accuracy=0.95,
            psg_dt_minutes=0.5,
        )

        # Save to JSON
        json_path = os.path.join(tmpdir, "config.json")
        config.to_json(json_path)
        assert os.path.exists(json_path)

        # Load from JSON
        loaded_config = ScorerConfig.from_json(json_path)

        # Verify fields match
        assert loaded_config.num_classes == config.num_classes
        assert loaded_config.target_sleep_accuracy == config.target_sleep_accuracy
        assert loaded_config.psg_dt_minutes == config.psg_dt_minutes

        print("✓ Config serialization test passed")


def test_custom_metrics():
    """Test that custom metrics are properly evaluated and logged."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Define a simple custom metric
        def dummy_metric(y_true, y_pred_proba):
            return 0.123

        config = ScorerConfig(num_classes=2)
        scorer = CrossValidationScorer(
            output_dir=Path(tmpdir),
            config=config,
            custom_metrics=[
                MetricSpec("dummy", dummy_metric),
            ],
        )

        # Check that custom metric is in fieldnames
        assert "dummy" in scorer.fieldnames

        # Create dummy model and data
        time_steps = 50
        n_features = 2
        model_cfg = TwoPathModelConfig(
            name="2path",
            num_classes=2,
            base_filters=4,
            kernel_width=7,
            n_dilated_layers=1,
            n_main_layers=1,
            channels=0,
            x_length=time_steps,
            y_length=time_steps,
        )
        model = TwoPathSleepModel(model_cfg)
        # Build model
        dummy_input = tf.random.normal((1, time_steps, n_features))
        _ = model.infer(dummy_input)

        X_train = np.random.randn(3, time_steps, n_features)
        y_train = np.random.randint(0, 2, size=(3, time_steps))
        X_test = np.random.randn(1, time_steps, n_features)
        y_test = np.random.randint(0, 2, size=(1, time_steps))

        # Evaluate
        results = scorer.evaluate(
            model=model,
            val_x=X_train,
            val_y=y_train,
            test_x=X_test,
            test_y=y_test,
            test_set_names=["test_dataset"],
            test_ids=["test_subject"],
            train_dataset_name="train_dataset",
            verbose=False,
        )

        # Check that custom metric is in results
        assert "dummy" in results[0]
        assert results[0]["dummy"] == 0.123

        print("✓ Custom metrics test passed")


if __name__ == "__main__":
    print("Running CrossValidationScorer tests...\n")

    test_scorer_initialization()
    test_threshold_finding()
    test_evaluate_single_subject()
    test_fieldnames_match_evaluate_output()
    test_full_evaluation_pipeline()
    test_config_serialization()
    test_custom_metrics()

    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)
