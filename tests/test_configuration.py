import json
import tempfile
from pathlib import Path

import pytest

from pisces2.configuration import (
    CrossValidationConfig,
    EasyToClassifyWakeConfig,
    LocalGlobalLSTMConfig,
    LogisticRegressionConfig,
    ModelConfig,
    RandomForestConfig,
    SpectralUNetTransformerConfig,
    TrainingConfig,
    TransformerModelConfig,
    TwoPathModelConfig,
    get_config_by_name,
)
from pisces2.configuration.config_loader import ConfigLoader


class TestGetConfigByName:
    @pytest.mark.parametrize(
        "name,expected_cls",
        [
            ("lstm", LocalGlobalLSTMConfig),
            ("logreg", LogisticRegressionConfig),
            ("2path", TwoPathModelConfig),
            ("tpca", None),  # TimePCAClassifierConfig - tested separately
            ("etc", EasyToClassifyWakeConfig),
            ("easy_to_classify_wake", EasyToClassifyWakeConfig),
            ("rf", RandomForestConfig),
            ("random_forest", RandomForestConfig),
            ("transformer", TransformerModelConfig),
            ("sunet_transformer", SpectralUNetTransformerConfig),
        ],
    )
    def test_supported_names(self, name, expected_cls):
        result = get_config_by_name(name)
        if expected_cls is not None:
            assert result is expected_cls

    def test_case_insensitive(self):
        assert get_config_by_name("LSTM") is LocalGlobalLSTMConfig
        assert get_config_by_name("LogReg") is LogisticRegressionConfig

    def test_unknown_raises(self):
        with pytest.raises(NotImplementedError):
            get_config_by_name("nonexistent_model")


class TestModelConfigRoundTrip:
    def test_logreg_defaults_include_intercept(self):
        config = LogisticRegressionConfig(name="logreg", num_classes=2, x_length=100, y_length=50)
        assert config.fit_intercept is True

    def test_logreg_to_dict_from_dict(self):
        config = LogisticRegressionConfig(name="logreg", num_classes=2, x_length=100, y_length=50)
        d = config.to_dict()
        restored = LogisticRegressionConfig.from_dict(d)
        assert restored.num_classes == 2
        assert restored.x_length == 100
        assert restored.y_length == 50

    def test_logreg_to_json_from_json(self):
        config = LogisticRegressionConfig(name="logreg", num_classes=2, x_length=100, y_length=50)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            config.to_json(f.name)
            restored = LogisticRegressionConfig.from_json(f.name)
        assert restored.num_classes == config.num_classes
        assert restored.solver == config.solver


class TestTrainingConfig:
    def test_defaults(self):
        tc = TrainingConfig()
        assert tc.epochs == 50
        assert tc.batch_size == 8
        assert tc.run_seed is None
        assert tc.force_retrain is False
        assert tc.focal_alpha is None


class TestConfigLoader:
    def test_load_json(self):
        data = {"model_config": {"name": "lstm"}, "cv_config": {}}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(data, f)
            f.flush()
            result = ConfigLoader.load_json(Path(f.name))
        assert result["model_config"]["name"] == "lstm"

    def test_load_example_config(self):
        example = Path(__file__).parent.parent / "example_configs" / "LogReg_train_healthy_test_hcdw.json"
        if example.exists():
            result = ConfigLoader.load_json(example)
            assert "model_config" in result
            assert result["model_config"]["name"] == "logreg"

    def test_deep_merge(self):
        base = {"a": 1, "nested": {"x": 10, "y": 20}}
        override = {"nested": {"y": 99}, "b": 2}
        result = ConfigLoader._deep_merge(base, override)
        assert result["a"] == 1
        assert result["b"] == 2
        assert result["nested"]["x"] == 10
        assert result["nested"]["y"] == 99
