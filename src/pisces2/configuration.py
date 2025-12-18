"""Configuration classes for cross-validation experiments.

This module provides JSON-serializable configuration classes that replace
the monolithic LOOClassifierConfig from pisces2.learning.
"""

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional

from pisces2 import constants


def get_config_by_name(model_name: str):
    model_name = model_name.lower()
    if model_name == "2path":
        return TwoPathModelConfig
    if model_name.lower() == "lstm":
        return LocalGlobalLSTMConfig
    if model_name.lower() == "logreg":
        return LogRegConfig
    if model_name.lower() == "tpca":
        return TimePCAClassifierConfig
    easy_to_classify_model = model_name.lower().startswith("easy_to_classify")
    easy_to_classify_model |= model_name.lower().startswith("etc")
    if easy_to_classify_model:
        return EasyToClassifyWakeConfig
    
    else:
        raise NotImplementedError(
            "This model is not understood at this time. To implement a new model, follow the example of TwoPathModelConfig"
        )


@dataclass
class ModelConfig:
    num_classes: int
    x_length: int
    y_length: int

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        return cls(**data)

@dataclass
class TwoPathModelConfig(ModelConfig):
    """Configuration for Two Path model architecture and hyperparameters.

    This class defines the model structure and training hyperparameters
    that are specific to the model architecture itself.

    Attributes:
        num_classes: Number of output classes (2 for sleep/wake, 4 for full stages)
        kernel_width: Width of convolutional kernels
        base_filters: Initial number of filters in convolutional layers
        base_dilation: Initial dilation rate for convolutions
        dilation_multiplier: Factor to multiply dilation by in each layer
        filters_multiplier: Factor to multiply filters by in each layer
        l1reg: L1 regularization strength
    """

    kernel_width: int = 61
    base_filters: int = 4
    base_dilation: int = 2
    filters_multiplier: int = 3
    dilation_multiplier: int = 3
    n_main_layers: int = 2
    n_dilated_layers: int = 2
    l1reg: float = 3e-5
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "ModelConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            ModelConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

@dataclass
class LogRegConfig(TwoPathModelConfig):
    n_main_layers = 0
    n_dilated_layers = 0


@dataclass
class LocalGlobalLSTMConfig(ModelConfig):
    feature_channels: int = 1
    local_hidden_dim: int = 128
    global_hidden_dim: int = 256
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "ModelConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            ModelConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

@dataclass
class TimePCAClassifierConfig(ModelConfig):
    num_modes: int
    smoothing: float | None = None
    x_length = constants.MAX_INPUT_LEN // 2
    y_length = constants.MAX_INPUT_LEN // 2



@dataclass
class EasyToClassifyWakeConfig(ModelConfig):
    """A simple model to classify easy-to-classify wake segments.

    This model sums the input spectrogram along the frequency axis,
    applies Gaussian smoothing, centers the signal by subtracting
    a time-averaged version, and applies ReLU activation.

    Attributes:
        kernel_width: Width of the Gaussian kernel for smoothing
        mean_cutoff_scalar: Scalar to multiply the time-averaged signal
    """

    num_classes: int = 2
    kernel_width: int = 31
    mean_cutoff_scalar: float = 1.0
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "ModelConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            ModelConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class CrossValidationConfig:
    """Configuration for cross-validation strategy and training.

    This class defines how cross-validation is performed, which datasets
    to use, and training parameters.

    Attributes:
        cv_type: Type of cross-validation ("LOO", "LKO", "MC_LOO")
        training_sets: List of dataset names to use for training
        testing_sets: List of dataset names to use for testing
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        weight_decay: Weight decay for AdamW optimizer
        validation_split: Fraction or number of samples for validation
        results_base_dir: Base directory for saving results
        feature_cache_dir: Directory for caching preprocessed features
        leave_k_out: Number of subjects to leave out (for LKO)
        mc_iterations: Number of Monte Carlo iterations
        run_seed: Random seed for reproducibility
        run_extn: Optional extension for run directory name
        force_retrain: Whether to force retraining even if results exist
        target_sleep_accuracy: Target sleep accuracy for threshold finding
        focal_alpha: Focal loss alpha values (None to compute from data)
    """

    # CV Strategy
    cv_type: str = "LOO"
    training_sets: List[str] = field(default_factory=list)
    testing_sets: List[str] = field(default_factory=list)
    validation_sets: List[str] = field(default_factory=list)

    # Paths
    results_base_dir: Optional[Path] = None
    feature_cache_dir: Optional[Path] = None
    run_extn: Optional[str] = None

    # CV-specific parameters
    leave_k_out: Optional[int] = None
    mc_iterations: int = 1

    # Scoring parameters
    target_sleep_accuracy: float = 0.95

    early_stopping_patience: int = 75

    def __post_init__(self):
        """Convert Path fields after initialization."""
        if self.results_base_dir is not None and not isinstance(
            self.results_base_dir, Path
        ):
            self.results_base_dir = Path(self.results_base_dir)
        if self.feature_cache_dir is not None and not isinstance(
            self.feature_cache_dir, Path
        ):
            self.feature_cache_dir = Path(self.feature_cache_dir)

    def to_dict(self) -> dict:
        """Convert to dictionary with Path objects as strings."""
        data = asdict(self)
        # Convert Path objects to strings for JSON serialization
        if data["results_base_dir"] is not None:
            data["results_base_dir"] = str(data["results_base_dir"])
        if data["feature_cache_dir"] is not None:
            data["feature_cache_dir"] = str(data["feature_cache_dir"])
        return data

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "CrossValidationConfig":
        """Create CrossValidationConfig from dictionary."""
        # Convert string paths back to Path objects
        if "results_base_dir" in data and data["results_base_dir"] is not None:
            data["results_base_dir"] = Path(data["results_base_dir"])
        if "feature_cache_dir" in data and data["feature_cache_dir"] is not None:
            data["feature_cache_dir"] = Path(data["feature_cache_dir"])
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "CrossValidationConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            CrossValidationConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class TrainingConfig:

    # Training Parameters
    epochs: int = 50
    batch_size: int = 8
    lr: float = 4.45e-3
    l1reg: float = 3e-6
    weight_decay: float = 3e-3

    # Reproducibility and control
    run_seed: Optional[int] = None
    force_retrain: bool = False

    focal_alpha: Optional[List[float]] = None
