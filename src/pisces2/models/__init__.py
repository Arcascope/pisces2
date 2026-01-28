from dataclasses import asdict
import json
from pathlib import Path
from typing import Callable
import zipfile
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.models.conv_models import TwoPathModelConfig, TwoPathSleepModel
from pisces2.models.easy_to_classify_wake import (
    EasyToClassifyWakeClassifier,
    EasyToClassifyWakeConfig,
)
from pisces2.models.random_forests import RandomForest, RandomForestConfig
from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
from pisces2.models.gp_kl import TimePCAClassifier, TimePCAClassifierConfig


def load_model(filepath: str | Path) -> CVModel:
    """Load any CVModel from .pisces archive.

    This is the recommended way to load models when you don't know the type.

    Args:
        filepath: Path to the .pisces archive

    Returns:
        The loaded model instance
    """
    filepath = Path(filepath)
    with zipfile.ZipFile(filepath, "r") as zf:
        metadata = json.loads(zf.read("metadata.json"))

    model_class_name = metadata["model_class"]

    # Dispatch to the correct class's load method
    if model_class_name == "TwoPathSleepModel":
        return TwoPathSleepModel.loadz(filepath)
    elif model_class_name == "LocalGlobalLSTM":
        return LocalGlobalLSTM.loadz(filepath)
    elif model_class_name == "EasyToClassifyWakeClassifier":
        return EasyToClassifyWakeClassifier.loadz(filepath)
    elif model_class_name == "RandomForest":
        return RandomForest.loadz(filepath)
    elif model_class_name == "TimePCAClassifier":
        return TimePCAClassifier.loadz(filepath)
    else:
        raise ValueError(f"Unknown model class: {model_class_name}")


def get_model_factory_from_config(config: ModelConfig) -> Callable[[], CVModel]:
    ModelClass = None
    if isinstance(config, EasyToClassifyWakeConfig):
        print("ETC")
        ModelClass = EasyToClassifyWakeClassifier
    elif isinstance(config, TwoPathModelConfig):
        print("2path")
        ModelClass = TwoPathSleepModel
    elif isinstance(config, LocalGlobalLSTMConfig):
        print("lstm")
        ModelClass = LocalGlobalLSTM
    elif isinstance(config, TimePCAClassifierConfig):
        print("tpca")
        ModelClass = TimePCAClassifier
    elif isinstance(config, RandomForestConfig):
        print("Random Forest")
        ModelClass = RandomForest
    else:
        raise ValueError(f"Unknown model config type? {type(config)}")

    print(f"`config` ModelConfig has type: {type(config)}")

    def model_factory() -> CVModel:
        return ModelClass(**asdict(config))

    return model_factory
