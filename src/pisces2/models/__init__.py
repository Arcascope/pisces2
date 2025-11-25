from dataclasses import asdict
from typing import Callable
from pisces2.models.cv_model import CVModel
from pisces2.models.conv_models import TwoPathSleepModel
from pisces2.models.easy_to_classify_wake import EasyToClassifyWakeClassifier
from pisces2.models.weaver_lstm import LocalGlobalLSTM
from pisces2.models.gp_kl import TimePCAClassifier
from pisces2.configuration import (
    ModelConfig,
    EasyToClassifyWakeConfig,
    LocalGlobalLSTMConfig,
    TimePCAClassifierConfig,
    TwoPathModelConfig,
)


def get_model_factory_from_config(config: ModelConfig) -> Callable[[], CVModel]:
    ModelClass = None
    if isinstance(ModelConfig, EasyToClassifyWakeConfig):
        ModelClass = EasyToClassifyWakeClassifier
    elif isinstance(ModelConfig, TwoPathModelConfig):
        ModelClass = TwoPathSleepModel
    elif isinstance(ModelConfig, LocalGlobalLSTMConfig):
        ModelClass = LocalGlobalLSTM
    elif isinstance(ModelConfig, TimePCAClassifierConfig):
        ModelClass = TimePCAClassifier
    
    def model_factory() -> CVModel:
        return ModelClass(**asdict(config))
    