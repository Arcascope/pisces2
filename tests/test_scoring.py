import csv
import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from pisces2.scoring import (
    ThresholdFinder,
    argmax_with_wake_preference,
    evaluate_predictions,
    stage_probabilities_to_sleep,
    # MetricCSVLogger components
    MetricCSVLogger,
    MetricSpec,
    EvalContext,
    EvalCallback,
    build_metrics_from_config,
    metric_spec_from_name,
    register_metric,
    get_metric,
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


# ============================================================================
# MetricCSVLogger tests
# ============================================================================


class TestMetricRegistry:
    def test_builtin_metrics_registered(self):
        for name in ["balanced_accuracy", "cohen_kappa", "f1_sleep_wake",
                      "true_tst_minutes", "pred_tst_minutes",
                      "true_waso_minutes", "pred_waso_minutes",
                      "tst_mape", "waso_mape"]:
            fn = get_metric(name)
            assert callable(fn), f"{name} should be callable"

    def test_get_metric_unknown_raises(self):
        with pytest.raises(KeyError, match="not registered"):
            get_metric("nonexistent_metric_xyz")

    def test_register_custom_metric(self):
        @register_metric("_test_custom_42")
        def _custom(ctx):
            return 42

        spec = metric_spec_from_name("_test_custom_42")
        assert spec.name == "_test_custom_42"
        assert spec.func is _custom

    def test_metric_spec_from_name(self):
        spec = metric_spec_from_name("balanced_accuracy")
        assert spec.name == "balanced_accuracy"


class TestMetricCSVLoggerBasic:
    def test_fieldnames_are_identity_plus_metrics(self):
        metrics = [MetricSpec("a", lambda ctx: 1), MetricSpec("b", lambda ctx: 2)]
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = MetricCSVLogger(
                filepath=os.path.join(tmpdir, "test.csv"),
                identity_columns=["id", "fold"],
                metrics=metrics,
            )
            assert logger.fieldnames == ["id", "fold", "a", "b"]

    def test_evaluate_writes_csv_row(self):
        metrics = [
            metric_spec_from_name("balanced_accuracy"),
            MetricSpec("n_epochs", lambda ctx: len(ctx.y_true)),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            fp = os.path.join(tmpdir, "test.csv")
            logger = MetricCSVLogger(
                filepath=fp,
                identity_columns=["subject_id", "fold"],
                metrics=metrics,
            )
            rng = np.random.default_rng(42)
            y_true = rng.integers(0, 3, size=100)
            y_pred_proba = rng.dirichlet([1, 1, 1], size=100).astype(np.float32)

            row = logger.evaluate(
                y_true=y_true,
                y_pred_proba=y_pred_proba,
                identity={"subject_id": "S001", "fold": 0},
            )
            assert "balanced_accuracy" in row
            assert row["n_epochs"] == 100
            assert row["subject_id"] == "S001"

            with open(fp) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert len(rows) == 1
            assert set(reader.fieldnames) == {
                "subject_id", "fold", "balanced_accuracy", "n_epochs"
            }

    def test_evaluate_with_y_pred_provided(self):
        logger = MetricCSVLogger(
            filepath=None,
            identity_columns=["id"],
            metrics=[metric_spec_from_name("balanced_accuracy")],
        )
        y_true = np.array([0, 1, 2, 1, 0])
        y_pred = np.array([0, 1, 2, 1, 0])  # perfect
        y_pred_proba = np.eye(3)[y_pred]

        row = logger.evaluate(
            y_true=y_true, y_pred_proba=y_pred_proba, y_pred=y_pred,
            identity={"id": "test"},
        )
        assert row["balanced_accuracy"] == 1.0


class TestMetricCSVLoggerMasking:
    def test_negative_labels_masked(self):
        logger = MetricCSVLogger(
            filepath=None,
            identity_columns=["id"],
            metrics=[MetricSpec("count", lambda ctx: len(ctx.y_true))],
        )
        y_true = np.array([-1, -1, 0, 1, 2])  # 2 masked
        y_pred_proba = np.random.rand(5, 3).astype(np.float32)

        row = logger.evaluate(
            y_true=y_true, y_pred_proba=y_pred_proba, identity={"id": "z"},
        )
        assert row["count"] == 3


class TestMetricCSVLoggerCallbacks:
    def test_good_callback_fires(self):
        class GoodCallback(EvalCallback):
            def __init__(self):
                self.called = False
            def on_evaluate(self, ctx):
                self.called = True

        cb = GoodCallback()
        logger = MetricCSVLogger(
            filepath=None,
            identity_columns=["id"],
            metrics=[MetricSpec("one", lambda ctx: 1)],
            callbacks=[cb],
        )
        logger.evaluate(
            y_true=np.array([0, 1]),
            y_pred_proba=np.array([[0.9, 0.1], [0.2, 0.8]]),
            identity={"id": "x"},
        )
        assert cb.called

    def test_bad_callback_warns_but_continues(self):
        class BadCallback(EvalCallback):
            def on_evaluate(self, ctx):
                raise ValueError("intentional error")

        logger = MetricCSVLogger(
            filepath=None,
            identity_columns=["id"],
            metrics=[MetricSpec("one", lambda ctx: 1)],
            callbacks=[BadCallback()],
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            row = logger.evaluate(
                y_true=np.array([0, 1]),
                y_pred_proba=np.array([[0.9, 0.1], [0.2, 0.8]]),
                identity={"id": "x"},
            )
        assert row["one"] == 1  # metric still computed
        assert any("BadCallback" in str(warning.message) for warning in w)


class TestMetricCSVLoggerFailedMetric:
    def test_failed_metric_returns_nan_and_warns(self):
        def bad_metric(ctx):
            raise RuntimeError("boom")

        logger = MetricCSVLogger(
            filepath=None,
            identity_columns=["id"],
            metrics=[MetricSpec("good", lambda ctx: 42), MetricSpec("bad", bad_metric)],
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            row = logger.evaluate(
                y_true=np.array([0, 1]),
                y_pred_proba=np.array([[0.9, 0.1], [0.2, 0.8]]),
                identity={"id": "y"},
            )
        assert row["good"] == 42
        assert np.isnan(row["bad"])
        assert any("bad" in str(warning.message).lower() for warning in w)


# ============================================================================
# Built-in metric function tests
# ============================================================================


class TestBuiltinMetrics:
    """Test individual registered metric functions."""

    @pytest.fixture
    def perfect_4class_ctx(self):
        """Context with perfect 4-class predictions."""
        # 100 wake, 60 light, 20 deep, 20 rem
        y_true = np.array([0] * 100 + [1] * 60 + [2] * 20 + [3] * 20)
        y_pred = y_true.copy()
        y_pred_proba = np.eye(4)[y_pred]
        return EvalContext(
            y_true=y_true,
            y_pred_proba=y_pred_proba,
            y_pred=y_pred,
            identity={"subject_id": "test"},
            row={},
            extra={"psg_dt_minutes": 0.5, "min_stage_minutes": 5.0},
        )

    def test_true_tst_minutes(self, perfect_4class_ctx):
        fn = get_metric("true_tst_minutes")
        # (60 + 20 + 20) * 0.5 = 50
        assert fn(perfect_4class_ctx) == 50.0

    def test_pred_tst_minutes(self, perfect_4class_ctx):
        fn = get_metric("pred_tst_minutes")
        assert fn(perfect_4class_ctx) == 50.0

    def test_tst_mape_perfect(self, perfect_4class_ctx):
        fn = get_metric("tst_mape")
        assert fn(perfect_4class_ctx) == 0.0

    def test_waso_minutes(self):
        # sleep-wake-sleep: 10 sleep, 4 wake, 10 sleep
        y = np.array([1] * 10 + [0] * 4 + [1] * 10)
        ctx = EvalContext(
            y_true=y,
            y_pred_proba=np.eye(2)[y],
            y_pred=y,
            identity={},
            row={},
            extra={"psg_dt_minutes": 0.5},
        )
        fn = get_metric("true_waso_minutes")
        assert fn(ctx) == 2.0  # 4 * 0.5

    def test_waso_mape_perfect(self):
        y = np.array([1] * 10 + [0] * 4 + [1] * 10)
        ctx = EvalContext(
            y_true=y,
            y_pred_proba=np.eye(2)[y],
            y_pred=y,
            identity={},
            row={},
            extra={"psg_dt_minutes": 0.5, "min_stage_minutes": 1.0},
        )
        fn = get_metric("waso_mape")
        assert fn(ctx) == 0.0


class TestConfusionMatrixMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0] * 100 + [1] * 60 + [2] * 20 + [3] * 20)
        y_pred = y_true.copy()
        y_pred_proba = np.eye(4)[y_pred]
        config = {
            "num_classes": 4,
            "confusion_matrix": True,
        }
        specs = build_metrics_from_config(config)
        ctx = EvalContext(
            y_true=y_true, y_pred_proba=y_pred_proba, y_pred=y_pred,
            identity={}, row={}, extra={},
        )
        results = {s.name: s.func(ctx) for s in specs}
        assert results["cm_wake_wake"] == 100
        assert results["cm_light_light"] == 60
        assert results["cm_deep_deep"] == 20
        assert results["cm_rem_rem"] == 20
        # Off-diagonal should be 0
        assert results["cm_wake_light"] == 0
        assert results["cm_light_deep"] == 0

    def test_imperfect_predictions(self):
        y_true = np.array([0] * 100 + [1] * 60 + [2] * 20 + [3] * 20)
        y_pred = y_true.copy()
        y_pred[:10] = 1  # 10 wake mislabeled as light
        y_pred_proba = np.eye(4)[y_pred]
        config = {
            "num_classes": 4,
            "confusion_matrix": True,
            "per_class_counts": True,
        }
        specs = build_metrics_from_config(config)
        ctx = EvalContext(
            y_true=y_true, y_pred_proba=y_pred_proba, y_pred=y_pred,
            identity={}, row={}, extra={},
        )
        results = {s.name: s.func(ctx) for s in specs}
        assert results["cm_wake_light"] == 10
        assert results["cm_wake_wake"] == 90
        assert results["pred_light_count"] == 70
        assert results["pred_wake_count"] == 90


# ============================================================================
# build_metrics_from_config tests
# ============================================================================


class TestBuildMetricsFromConfig:
    def test_4_class_full_config(self):
        config = {
            "num_classes": 4,
            "metrics": ["balanced_accuracy", "cohen_kappa", "f1_sleep_wake",
                         "true_tst_minutes", "pred_tst_minutes",
                         "true_waso_minutes", "pred_waso_minutes",
                         "tst_mape", "waso_mape"],
            "per_class_counts": True,
            "per_class_mape": True,
            "confusion_matrix": True,
            "oura_gap": True,
        }
        specs = build_metrics_from_config(config)
        names = [s.name for s in specs]
        # 9 scalar + 8 counts (4*2) + 3 mape (light,deep,rem) + 16 cm (4*4) + 1 oura = 37
        assert len(specs) == 37
        assert "balanced_accuracy" in names
        assert "true_wake_count" in names
        assert "pred_rem_count" in names
        assert "light_mape" in names
        assert "cm_wake_rem" in names
        assert "oura_gap" in names

    def test_3_class_config(self):
        config = {
            "num_classes": 3,
            "metrics": ["balanced_accuracy"],
            "per_class_counts": True,
            "per_class_mape": True,
            "confusion_matrix": True,
        }
        specs = build_metrics_from_config(config)
        names = [s.name for s in specs]
        # 1 scalar + 6 counts (3*2) + 2 mape (non-rem, rem) + 9 cm (3*3) = 18
        assert len(specs) == 18
        assert "true_non-rem_count" in names
        assert "non-rem_mape" in names
        assert "cm_non-rem_rem" in names

    def test_custom_class_names(self):
        config = {
            "num_classes": 3,
            "class_names": ["W", "NREM", "REM"],
            "per_class_counts": True,
        }
        specs = build_metrics_from_config(config)
        names = [s.name for s in specs]
        assert "true_w_count" in names
        assert "true_nrem_count" in names
        assert "true_rem_count" in names

    def test_minimal_config(self):
        config = {
            "num_classes": 2,
            "metrics": ["balanced_accuracy"],
        }
        specs = build_metrics_from_config(config)
        assert len(specs) == 1
        assert specs[0].name == "balanced_accuracy"

    def test_oura_gap_with_perfect_preds(self):
        config = {
            "num_classes": 4,
            "oura_gap": True,
        }
        specs = build_metrics_from_config(config)
        assert len(specs) == 1
        y_true = np.array([0] * 100 + [1] * 60 + [2] * 20 + [3] * 20)
        ctx = EvalContext(
            y_true=y_true,
            y_pred_proba=np.eye(4)[y_true],
            y_pred=y_true.copy(),
            identity={},
            row={},
            extra={"psg_dt_minutes": 0.5, "min_stage_minutes": 5.0},
        )
        assert specs[0].func(ctx) == 0.0

    def test_from_json_file(self):
        """Test loading from the shipped 4-class config file."""
        config_path = (
            Path(__file__).parent.parent / "config" / "metrics" / "4_class_full.json"
        )
        if not config_path.exists():
            pytest.skip("Config file not found")
        with open(config_path) as f:
            config = json.load(f)
        specs = build_metrics_from_config(config)
        assert len(specs) == 37
