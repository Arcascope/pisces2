
from pisces2.models.conv_models import TwoPathModelConfig
from pisces2.models.easy_to_classify_wake import EasyToClassifyWakeConfig
from pisces2.models.gp_kl import TimePCAClassifierConfig
from pisces2.models.logistic_regression import LogisticRegressionConfig
from pisces2.models.pca_forest import PCAForestConfig
from pisces2.models.random_forests import RandomForestConfig
from pisces2.models.se_unet import SEResUNetConfig
from pisces2.models.spectral_unet_transformer import SpectralUNetTransformerConfig
from pisces2.models.makara_net import MakaraConfig
from pisces2.models.mast import MASTConfig
from pisces2.models.transformer_model import TransformerModelConfig
from pisces2.models.weaver_lstm import LocalGlobalLSTMConfig

from pisces2.configuration.cv_configuration import CrossValidationConfig
from pisces2.configuration.training_configuration import TrainingConfig
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.configuration.processing_configuration import ProcessingConfig


def get_config_by_name(model_name: str):
    """Return the ``ModelConfig`` *class* (not instance) for a given model name.

    Supported names (case-insensitive): ``"2path"``, ``"lstm"``, ``"logreg"``,
    ``"tpca"``, ``"etc*"`` / ``"easy_to_classify*"``, ``"rf"`` / ``"random_forest"``,
    ``"transformer"``, ``"se_unet"`` / ``"se_resunet"``,
    ``"spectral_unet_transformer"`` / ``"sunet_transformer"``, ``"mast"``, ``"pca_forest"``.

    Raises:
        NotImplementedError: If *model_name* is not recognised.
    """
    model_name = model_name.lower()
    if model_name == "2path":
        return TwoPathModelConfig
    if model_name == "lstm":
        return LocalGlobalLSTMConfig
    if model_name == "logreg":
        return LogisticRegressionConfig
    if model_name == "tpca":
        return TimePCAClassifierConfig
    easy_to_classify_model = model_name.startswith("easy_to_classify")
    easy_to_classify_model |= model_name.startswith("etc")
    if easy_to_classify_model:
        return EasyToClassifyWakeConfig
    if model_name in ["rf", "random_forest"]:
        return RandomForestConfig
    if model_name == "transformer":
        return TransformerModelConfig
    if model_name in ["se_unet", "se_resunet"]:
        return SEResUNetConfig
    if model_name in ["spectral_unet_transformer", "sunet_transformer"]:
        return SpectralUNetTransformerConfig
    if model_name == "makara":
        return MakaraConfig
    if model_name == "mast":
        return MASTConfig
    if model_name in ["pca_forest"]:
        return PCAForestConfig
    else:
        raise NotImplementedError(
            "This model is not understood at this time. To implement a new model, follow the example of TwoPathModelConfig"
        )
