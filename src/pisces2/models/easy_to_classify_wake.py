from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from typing import List, Tuple
import keras
import numpy as np
from keras import layers

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.utils import create_archive, extract_archive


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


@keras.saving.register_keras_serializable(package="pisces2")
class GaussianSmoothingLayer(layers.Layer):
    """A fixed Gaussian smoothing layer for 1D signals.

    This layer applies a Gaussian kernel convolution to smooth the input signal.
    The kernel is fixed (non-trainable) and computed from the kernel_width parameter.
    """

    def __init__(self, kernel_width: int = 31, **kwargs):
        super().__init__(**kwargs)
        self.kernel_width = kernel_width
        self._kernel = None

    def build(self, input_shape):
        # Generate Gaussian kernel
        sigma = self.kernel_width / 6  # Approx 99.7% data within ±3σ
        x = np.linspace(-3 * sigma, 3 * sigma, self.kernel_width)
        gaussian_kernel = np.exp(-0.5 * (x / sigma) ** 2)
        gaussian_kernel /= np.sum(gaussian_kernel)  # Normalize

        # Reshape to fit Conv1D weight shape (kernel_size, input_channels, output_channels)
        gaussian_kernel = gaussian_kernel.reshape((self.kernel_width, 1, 1))

        self._kernel = self.add_weight(
            name="gaussian_kernel",
            shape=(self.kernel_width, 1, 1),
            initializer=keras.initializers.Constant(gaussian_kernel),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs):
        # Apply 1D convolution with the Gaussian kernel
        # inputs shape: (batch, time, 1)
        import tensorflow as tf

        return tf.nn.conv1d(inputs, self._kernel, stride=1, padding="SAME")

    def get_config(self):
        config = super().get_config()
        config.update({"kernel_width": self.kernel_width})
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class FrequencySumLayer(layers.Layer):
    """Sums input along the frequency axis and handles channel reduction."""

    def call(self, inputs):
        # if inputs has channels dimension (4D), take max along it
        if len(inputs.shape) == 4:
            inputs = keras.ops.max(inputs, axis=-1)  # Shape: (B, T, F)
        # Sum along frequency axis
        return keras.ops.sum(inputs, axis=-1, keepdims=True)  # Shape: (B, T, 1)

    def get_config(self):
        return super().get_config()


@keras.saving.register_keras_serializable(package="pisces2")
class CenteringLayer(layers.Layer):
    """Subtracts a time-averaged version of the signal and applies ReLU."""

    def __init__(
        self, kernel_width: int = 31, mean_cutoff_scalar: float = 1.0, **kwargs
    ):
        super().__init__(**kwargs)
        self.kernel_width = kernel_width
        self.mean_cutoff_scalar = mean_cutoff_scalar

    def call(self, inputs):
        # Compute time-averaged signal using average pooling
        time_avg = keras.layers.AveragePooling1D(
            pool_size=self.kernel_width, strides=1, padding="same"
        )(inputs)
        # Subtract and apply ReLU
        centered = inputs - self.mean_cutoff_scalar * time_avg
        return keras.activations.relu(centered)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "kernel_width": self.kernel_width,
                "mean_cutoff_scalar": self.mean_cutoff_scalar,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class ScaleLayer(layers.Layer):
    """Multiplies input by a fixed scale factor."""

    def __init__(self, scale_factor: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale_factor = scale_factor

    def call(self, inputs):
        return inputs * self.scale_factor

    def get_config(self):
        config = super().get_config()
        config.update({"scale_factor": self.scale_factor})
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class ProbabilityOutputLayer(layers.Layer):
    """Converts smoothed frequency sum to class logits."""

    def __init__(self, num_classes: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes

    def call(self, inputs):
        # inputs shape: (B, T, 1) - the smoothed frequency sum
        # Squeeze last dimension
        smooth_freq_sum = keras.ops.squeeze(inputs, axis=-1)  # Shape: (B, T)

        # Normalize to [0, 1]
        max_val = keras.ops.max(smooth_freq_sum, axis=-1, keepdims=True)
        smooth_freq_sum = smooth_freq_sum / (max_val + 1e-6)

        # Create probability vector
        proba_remainder = 1.0 - smooth_freq_sum
        if self.num_classes == 2:
            output = keras.ops.stack([smooth_freq_sum, proba_remainder], axis=-1)
        else:
            # Distribute remainder equally among other classes
            other_class_proba = proba_remainder / (self.num_classes - 1)
            # Expand and tile for other classes
            other_class_proba = keras.ops.expand_dims(other_class_proba, axis=-1)
            other_classes = keras.ops.tile(
                other_class_proba, [1, 1, self.num_classes - 1]
            )
            smooth_freq_sum_expanded = keras.ops.expand_dims(smooth_freq_sum, axis=-1)
            output = keras.ops.concatenate(
                [smooth_freq_sum_expanded, other_classes], axis=-1
            )

        # Convert to logits
        output = keras.ops.log((output / (1 - output + 1e-6)) + 1e-6)
        return output

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


class EasyToClassifyWakeClassifier(CVModel):
    """Wrapper for EasyToClassifyWake model.

    For spectrogram inputs. Sums along the frequency axis and then applies
    a Gaussian smoother across `kernel_width` time axis inputs.

    This is a non-trainable model that builds its internal Keras model
    immediately upon construction.
    """

    def __init__(
        self,
        config: EasyToClassifyWakeConfig,
    ):
        super().__init__(config)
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
        self.mean_cutoff_scalar = config.mean_cutoff_scalar
        self.num_classes = config.num_classes

        # Internal Keras model (will be built lazily on first use)
        self.model: keras.Model | None = None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the internal Keras Functional model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            A Keras Functional API model
        """
        inputs = keras.Input(shape=input_shape, name="input")

        # Sum along frequency axis (handles both 3D and 4D inputs)
        x = FrequencySumLayer(name="freq_sum")(inputs)

        # Apply Gaussian smoothing
        x = GaussianSmoothingLayer(
            kernel_width=self.kernel_width, name="gaussian_smooth"
        )(x)

        # Centering and ReLU
        x = CenteringLayer(
            kernel_width=self.kernel_width,
            mean_cutoff_scalar=self.mean_cutoff_scalar,
            name="centering",
        )(x)

        # Downsample time resolution
        if self.time_downsample_rate > 1:
            # Multiply by pool size to preserve energy
            x = layers.AveragePooling1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="time_downsample",
            )(x)
            x = ScaleLayer(scale_factor=float(self.time_downsample_rate), name="scale")(
                x
            )

        # Convert to class logits
        outputs = ProbabilityOutputLayer(num_classes=self.num_classes, name="output")(x)

        return keras.Model(
            inputs=inputs, outputs=outputs, name="EasyToClassifyWakeClassifier"
        )

    def returns_logits(self) -> bool:
        return True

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
        """This model is not trainable - it uses fixed Gaussian smoothing."""
        # Build model if not already built
        if self.model is None and train_x is not None:
            input_shape = train_x.shape[1:]
            self.model = self._build_model(input_shape)
        # No training needed for this fixed model
        pass

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data."""
        # Build model on first use if needed
        if self.model is None:
            input_shape = input_x.shape[1:]
            self.model = self._build_model(input_shape)
        return self.model(input_x, training=False)

    def savez(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces)
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Save metadata
            metadata = {
                "version": "2.0",
                "model_class": self.__class__.__name__,
                "config_class": self.config.__class__.__name__,
                "config": self.config.to_dict(),
                "backend": "keras",
                "is_trained": self.model is not None,
            }
            (tmpdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

            # Save Keras model using native format
            weights_dir = tmpdir / "weights"
            weights_dir.mkdir()
            if self.model is not None:
                keras.saving.save_model(self.model, weights_dir / "model.keras")

            # Create zip archive
            create_archive(tmpdir, filepath)

    @classmethod
    def loadz(cls, filepath: str | Path) -> "EasyToClassifyWakeClassifier":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New EasyToClassifyWakeClassifier instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())
            config = EasyToClassifyWakeConfig.from_dict(metadata["config"])

            # Create wrapper instance
            wrapper = cls(config=config)

            # Load internal Keras model if it was saved
            model_path = tmpdir / "weights" / "model.keras"
            if model_path.exists():
                wrapper.model = keras.saving.load_model(model_path)

            return wrapper
