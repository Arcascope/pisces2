from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from typing import List
import keras
import numpy as np
from keras import layers

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedMetrics
from pisces2.models.cv_model import CVModel
from pisces2.utils import _create_archive, _extract_archive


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
    returns_logits: bool = True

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

    def make_model(self):
        return EasyToClassifyWakeClassifier(config=self)


@keras.saving.register_keras_serializable()
class EasyToClassifyWakeClassifier(keras.Model, CVModel):
    """For spectrogram inputs.
    Sums along the frequency axis and then applies a Gaussian smoother across `kernel_width` time axis inputs.
    """

    def __init__(
        self,
        config: EasyToClassifyWakeConfig,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.config = config
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.time_downsample_rate = config.x_length // config.y_length

        if self.x_length != self.y_length * self.time_downsample_rate:
            x_length = config.x_length
            y_length = config.y_length
            raise ValueError(
                f"{type(self)} requires `x_length` ({x_length}) to be an integer multiple of `y_length` ({y_length}) but got x_length = {x_length / y_length:0.2f} y_length"
            )

        self.kernel_width = config.kernel_width
        self.smoother = self._generate_gaussian_kernel()
        self.mean_cutoff_scalar = config.mean_cutoff_scalar
        self.num_classes = config.num_classes

    def returns_logits(self) -> bool:
        return True

    def _generate_gaussian_kernel(self):
        """Compute the gaussian coefficients, then store in Conv1D weights.
        this conv1d is untrainable unless changed.
        """
        # Generate Gaussian kernel
        sigma = self.kernel_width / 6  # Approx 99.7% data within ±3σ
        x = np.linspace(-3 * sigma, 3 * sigma, self.kernel_width)
        gaussian_kernel = np.exp(-0.5 * (x / sigma) ** 2)
        gaussian_kernel /= np.sum(gaussian_kernel)  # Normalize

        # Reshape to fit Conv1D weight shape (kernel_size, input_channels, output_channels)
        gaussian_kernel = gaussian_kernel.reshape((self.kernel_width, 1, 1))

        smoother = layers.Conv1D(
            filters=1,
            kernel_size=self.kernel_width,
            padding="same",
            use_bias=False,
            trainable=False,
            name="gaussian_smoother",
        )
        smoother.build(
            (None, None, 1)
        )  # Input shape: (batch_size, time_steps, channels)
        smoother.set_weights([gaussian_kernel.astype(np.float32)])

        return smoother

    def train_with_callbacks(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray | None,
        val_y: np.ndarray | None,
        initial_lr: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        callbacks: List[keras.callbacks.Callback],
        checkpoint_path: Path | None = None,
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ):
        pass

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        return self.call(input_x)

    def call(self, inputs, training=False):
        smooth_freq_sum = self._smooth_frequency_sum(inputs)
        # reduce time resolution by factor of 2
        n_pool = self.time_downsample_rate
        smooth_freq_sum = n_pool * keras.layers.AveragePooling1D(
            pool_size=n_pool, strides=n_pool
        )(smooth_freq_sum)
        smooth_freq_sum = keras.ops.squeeze(smooth_freq_sum, axis=-1)  # Shape: (B, T)
        smooth_freq_sum /= keras.ops.max(smooth_freq_sum) + 1e-6  # Normalize to [0, 1]

        # Create probability vector
        proba_remainder = 1.0 - smooth_freq_sum
        if self.num_classes == 2:
            output = keras.ops.stack([smooth_freq_sum, proba_remainder], axis=-1)
        else:
            # Distribute remainder equally among other classes
            other_class_proba = proba_remainder / (self.num_classes - 1)
            other_classes = keras.ops.repeat(
                other_class_proba, repeats=self.num_classes - 1, axis=-1
            )
            output = keras.ops.stack([smooth_freq_sum, other_classes], axis=-1)

        # Return logits
        output = keras.ops.log((output / (1 - output + 1e-6)) + 1e-6)
        return output

    def _smooth_frequency_sum(self, inputs):
        # if inputs has channels dimension, take max along it
        if len(inputs.shape) == 4:
            inputs = keras.ops.max(inputs, axis=-1)  # Shape: (B, T, F)
        # Sum along frequency axis
        freq_sum = keras.ops.sum(inputs, axis=-1, keepdims=True)  # Shape: (B, T, 1)
        # Apply Gaussian smoothing
        freq_sum = self.smoother(freq_sum)
        # Subtract time-averaged signal to center
        time_avg = keras.layers.AveragePooling1D(
            pool_size=self.kernel_width, strides=1, padding="same"
        )(freq_sum)
        freq_sum -= self.mean_cutoff_scalar * time_avg  # Centering
        freq_sum = keras.activations.relu(freq_sum)  # ReLU activation
        return freq_sum

    def make_keras_functional_model(self, input_shape):
        inputs = keras.Input(shape=input_shape)
        outputs = self.call(inputs)
        return keras.Model(inputs=inputs, outputs=outputs)

    def save(self, filepath: str | Path) -> None:
        """Save model config and weights to .zip archive.

        Args:
            filepath: Path to save the model archive (should end in .zip)
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Save metadata
            metadata = {
                "version": "1.0",
                "model_class": self.__class__.__name__,
                "config_class": self.config.__class__.__name__,
                "config": self.config.to_dict(),
                "backend": "keras",
                "is_trained": self.built,
            }
            (tmpdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

            # Save Keras model using native format
            weights_dir = tmpdir / "weights"
            weights_dir.mkdir()
            keras.saving.save_model(self, weights_dir / "model.keras")

            # Create zip archive
            _create_archive(tmpdir, filepath)

    @classmethod
    def load(cls, filepath: str | Path) -> "EasyToClassifyWakeClassifier":
        """Load model from .zip archive.

        Args:
            filepath: Path to the .zip archive

        Returns:
            New EasyToClassifyWakeClassifier instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            _extract_archive(filepath, tmpdir)

            # Load Keras model directly (it handles custom objects via registry)
            model = keras.saving.load_model(tmpdir / "weights" / "model.keras")
            return model

    def get_config(self):
        base_config = super(EasyToClassifyWakeClassifier, self).get_config()
        base_config.update({"config": self.config.to_dict()})
        return base_config

    @classmethod
    def from_config(cls, config):
        model_config = EasyToClassifyWakeConfig.from_dict(config.pop("config"))
        return cls(config=model_config)
