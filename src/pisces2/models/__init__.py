from dataclasses import asdict
from typing import Callable
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.models.conv_models import TwoPathModelConfig, TwoPathSleepModel
from pisces2.models.easy_to_classify_wake import EasyToClassifyWakeClassifier, EasyToClassifyWakeConfig
from pisces2.models.random_forests import RandomForest, RandomForestConfig
from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
from pisces2.models.gp_kl import TimePCAClassifier, TimePCAClassifierConfig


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
    