from dataclasses import asdict
import json
from pathlib import Path
from typing import Callable, Dict, Optional, Type
import zipfile

from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.model_analyzer import ModelAnalyzer
from pisces2.models.cv_model import CVModel
from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2.models.conv_models import TwoPathModelConfig, TwoPathSleepModel
from pisces2.models.easy_to_classify_wake import (
    EasyToClassifyWakeClassifier,
    EasyToClassifyWakeConfig,
)
from pisces2.models.pca_forest import PCAForestModel, PCAForestConfig
from pisces2.models.random_forests import RandomForest, RandomForestConfig
from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
from pisces2.models.gp_kl import TimePCAClassifier, TimePCAClassifierConfig
from pisces2.models.logistic_regression import LogisticRegression, LogisticRegressionConfig
from pisces2.models.transformer_model import TransformerModel, TransformerModelConfig
from pisces2.models.spectral_unet_transformer import (
    SpectralUNetTransformerModel,
    SpectralUNetTransformerConfig,
)
from pisces2.models.makara_net import MakaraModel, MakaraConfig
from pisces2.models.mast import MASTModel, MASTConfig
from pisces2.models.spectro_transformer import SpectroTransformer, SpectroTransformerConfig
from pisces2.saving import PiscesArchive


# Registry of model classes by name
MODEL_REGISTRY: Dict[str, Type[CVModel]] = {
    "TwoPathSleepModel": TwoPathSleepModel,
    "LocalGlobalLSTM": LocalGlobalLSTM,
    "EasyToClassifyWakeClassifier": EasyToClassifyWakeClassifier,
    "RandomForest": RandomForest,
    "PCAForestModel": PCAForestModel,
    "TimePCAClassifier": TimePCAClassifier,
    "TransformerModel": TransformerModel,
    "SpectralUNetTransformerModel": SpectralUNetTransformerModel,
    "MakaraModel": MakaraModel,
    "MASTModel": MASTModel,
    "LogisticRegression": LogisticRegression,
}


def load_model(filepath: str | Path) -> CVModel:
    """Load any CVModel from .pisces archive.

    This is the recommended way to load models when you don't know the type.

    Args:
        filepath: Path to the .pisces archive

    Returns:
        The loaded model instance
    """
    filepath = Path(filepath)

    # Peek at metadata.json for model_class
    with zipfile.ZipFile(filepath, "r") as zf:
        metadata = json.loads(zf.read("metadata.json"))

    model_class_name = metadata["model_class"]

    if model_class_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model class: {model_class_name}")

    model_class = MODEL_REGISTRY[model_class_name]
    return PiscesArchive.load(filepath, model_class)


def get_model_factory_from_config(config: ModelConfig) -> Callable[[], CVModel]:
    """Return a zero-argument callable that creates a fresh CVModel from ``config``.

    The returned factory captures the given config and, when called, instantiates
    the appropriate CVModel subclass.

    Args:
        config: A ModelConfig subclass instance (e.g. LocalGlobalLSTMConfig).

    Returns:
        A callable ``() -> CVModel`` that constructs the model.

    Raises:
        ValueError: If ``config`` is not a recognised ModelConfig subclass.
    """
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
    elif isinstance(config, PCAForestConfig):
        print("PCA Forest")
        ModelClass = PCAForestModel
    elif isinstance(config, RandomForestConfig):
        print("Random Forest")
        ModelClass = RandomForest
    elif isinstance(config, TransformerModelConfig):
        print("Transformer")
        ModelClass = TransformerModel
    elif isinstance(config, SpectralUNetTransformerConfig):
        print("Spectral U-Net Transformer")
        ModelClass = SpectralUNetTransformerModel
    elif isinstance(config, MakaraConfig):
        print("MakaraNet")
        ModelClass = MakaraModel
    elif isinstance(config, MASTConfig):
        print("MAST")
        ModelClass = MASTModel
    elif isinstance(config, LogisticRegressionConfig):
        print("Logistic Regression")
        ModelClass = LogisticRegression
    else:
        raise ValueError(f"Unknown model config type? {type(config)}")

    print(f"`config` ModelConfig has type: {type(config)}")

    def model_factory() -> CVModel:
        return ModelClass(config=config)

    return model_factory


def get_model_analyzer(
    config: ModelConfig, output_dir: Path
) -> Optional[ModelAnalyzer]:
    """Return the appropriate ModelAnalyzer for a given model config, or None.

    This is the extension point: add new model types here as they get analyzers.
    Analyzers are imported lazily to avoid circular imports and optional deps.

    Args:
        config: The model configuration for this experiment.
        output_dir: Experiment root directory. Analyzer saves to
                    output_dir / "model_analysis/".

    Returns:
        A ModelAnalyzer instance, or None if no analyzer is registered for
        this config type.
    """
    if isinstance(config, PCAForestConfig):
        from pisces2.models.pca_forest_analysis import PCAForestAnalyzer
        return PCAForestAnalyzer(output_dir=output_dir)
    # Future analyzers:
    # if isinstance(config, LogRegConfig):
    #     from pisces2.models.logreg_analysis import LogRegAnalyzer
    #     return LogRegAnalyzer(output_dir=output_dir)
    # if isinstance(config, LocalGlobalLSTMConfig):
    #     from pisces2.models.lstm_analysis import LSTMAnalyzer
    #     return LSTMAnalyzer(output_dir=output_dir)
    return None
