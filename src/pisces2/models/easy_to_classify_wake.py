from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from typing import List
import keras
import numpy as np

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedMetrics
from pisces2.models.cv_model import CVModel
from pisces2.utils import _create_archive, _extract_archive


@keras.saving.register_keras_serializable()
class TrainableGaussianSmoother(keras.layers.Layer):
    """A Gaussian smoother with trainable sigma and amplitude.

    The kernel is always a pure Gaussian: A * exp(-0.5 * t^2 / sigma^2)
    where t = np.linspace(-3 * sigma_0, 3 * sigma_0, kernel_width) is fixed
    based on the initial sigma_0 = kernel_width / 6.
    """

    def __init__(self, kernel_width: int, trainable: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.kernel_width = kernel_width
        self._trainable_params = trainable

        # Initial sigma (same as before)
        self.sigma_0 = kernel_width / 6.0

        # Fixed time grid based on initial sigma
        self.t = np.linspace(-3 * self.sigma_0, 3 * self.sigma_0, kernel_width).astype(
            np.float32
        )

    def build(self, input_shape):
        # Initialize log_sigma and log_A
        # Initial A is chosen so the kernel sums to 1 (like before)
        initial_kernel = np.exp(-0.5 * (self.t / self.sigma_0) ** 2)
        initial_A = 1.0 / np.sum(initial_kernel)

        self.log_sigma = self.add_weight(
            name="log_sigma",
            shape=(),
            initializer=keras.initializers.Constant(np.log(self.sigma_0)),
            trainable=self._trainable_params,
        )
        self.log_A = self.add_weight(
            name="log_A",
            shape=(),
            initializer=keras.initializers.Constant(np.log(initial_A)),
            trainable=self._trainable_params,
        )
        super().build(input_shape)

    def call(self, inputs):
        # Compute current sigma and A
        sigma = keras.ops.exp(self.log_sigma)
        A = keras.ops.exp(self.log_A)

        # Compute Gaussian kernel: A * exp(-0.5 * t^2 / sigma^2)
        t_tensor = keras.ops.convert_to_tensor(self.t, dtype=inputs.dtype)
        kernel = A * keras.ops.exp(-0.5 * (t_tensor / sigma) ** 2)

        # Reshape for conv1d: (kernel_size, in_channels, out_channels)
        kernel = keras.ops.reshape(kernel, (self.kernel_width, 1, 1))

        # Apply convolution (inputs shape: batch, time, 1)
        return keras.ops.conv(inputs, kernel, padding="same")

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "kernel_width": self.kernel_width,
                "trainable": self._trainable_params,
            }
        )
        return config


@dataclass
class EasyToClassifyWakeConfig(ModelConfig):
    """A simple model to classify easy-to-classify wake segments.

    This model sums the input spectrogram along the frequency axis,
    applies Gaussian smoothing, centers the signal by subtracting
    a time-averaged version, and applies ReLU activation.

    Attributes:
        kernel_width: Width of the Gaussian kernel for smoothing
        mean_cutoff_scalar: Scalar to multiply the time-averaged signal
        trainable: If True, the Gaussian kernel's sigma and amplitude are learnable
    """

    num_classes: int = 2
    kernel_width: int = 31
    mean_cutoff_scalar: float = 1.0
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True
    trainable: bool = False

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
        self.smoother = TrainableGaussianSmoother(
            kernel_width=config.kernel_width,
            trainable=config.trainable,
            name="gaussian_smoother",
        )
        self.mean_cutoff_scalar = config.mean_cutoff_scalar
        self.num_classes = config.num_classes
        self._trainable = config.trainable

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
        if not self._trainable:
            return

        if fit_seed is not None:
            keras.utils.set_random_seed(fit_seed)

        # Build the model with the input shape before compiling/fitting
        # This is required so that load_weights() works after training
        if not self.built:
            self.build(train_x.shape)

        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr,
                weight_decay=weight_decay,
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                MaskedMetrics.get_class_accuracy(
                    i, class_name=get_class_names(self.num_classes)[i]
                )
                for i in range(self.num_classes)
            ],
        )

        validation_data = None
        if val_x is not None and val_y is not None:
            validation_data = (val_x, val_y)

        if checkpoint_path is not None:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path, save_best_only=True, monitor="val_loss"
                )
            )

        history = self.fit(
            train_x,
            train_y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=train_verbose,
        )

        if checkpoint_path is not None:
            self.load_weights(checkpoint_path)

        return history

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
