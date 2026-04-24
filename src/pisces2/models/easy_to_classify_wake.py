from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import ClassVar, List, Tuple
import keras
import tensorflow as tf
import numpy as np

from pisces2 import constants
from pisces2.masked_metrics import MaskedClassAccuracy, MaskedFocalLoss
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_keras_wrapper import CVKerasWrapper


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
    mean_cutoff_scalar: float = 0.0
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True
    trainable: bool = False

    half_sigma_per_kernel: float = 3.0
    norm_constant: float = 0.6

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
class GaussianSmoothingLayer(keras.layers.Layer):
    """A Gaussian smoothing layer for 1D signals.

    This layer applies a Gaussian kernel convolution to smooth the input signal.
    The kernel can be fixed (non-trainable) or learnable depending on the trainable parameter.

    When trainable=True, half_sigma_per_kernel and a normalization constant become
    trainable parameters, and the Gaussian kernel is recomputed on each forward pass.
    """

    def __init__(self, kernel_width: int = 31, half_sigma_per_kernel: float = 3.0, norm_constant: float = 0.6, trainable: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.kernel_width = kernel_width
        self.init_half_sigma_per_kernel = half_sigma_per_kernel
        self.is_trainable = trainable
        self.half_sigma_param = half_sigma_per_kernel
        self.norm_constant = norm_constant
        self._kernel = None

    @property
    def sigma_per_kernel(self) -> float:
        return 2.0 * self.init_half_sigma_per_kernel

    @staticmethod
    def _compute_gaussian_kernel(kernel_width, half_sigma_per_kernel, norm_constant):
        """Compute Gaussian kernel.

        Uses the established formula for sigma and x computation.
        """
        sigma = GaussianSmoothingLayer._get_sigma(kernel_width, half_sigma_per_kernel)
        x = GaussianSmoothingLayer._get_x(kernel_width, half_sigma_per_kernel)
        gaussian_kernel = tf.exp(-0.5 * (x / sigma) ** 2)
        # gaussian_kernel = gaussian_kernel / tf.reduce_sum(gaussian_kernel)  # Normalize
        gaussian_kernel = gaussian_kernel * norm_constant  # Apply normalization constant
        return gaussian_kernel

    def _current_gaussian_kernel(self):
        """Returns the Gaussian kernel given current values of `self` parameters.

        Uses the established formula for sigma and x computation.
        """
        return self._compute_gaussian_kernel(
            kernel_width=self.kernel_width,
            half_sigma_per_kernel=tf.constant(self.half_sigma_param, dtype=tf.float32),
            norm_constant=tf.constant(self.norm_constant, dtype=tf.float32)
        )
    
    @staticmethod
    def _get_sigma(kernel_width, half_sigma_per_kernel) -> float:
        return kernel_width / (2.0 * half_sigma_per_kernel)
    
    @staticmethod
    def _get_x(kernel_width, half_sigma_per_kernel):
        sigma = GaussianSmoothingLayer._get_sigma(kernel_width, half_sigma_per_kernel)
        return tf.linspace(-half_sigma_per_kernel * sigma, half_sigma_per_kernel * sigma, kernel_width)

    def build(self, input_shape):
        if self.is_trainable:
            # Create trainable parameters
            self.half_sigma_param = self.add_weight(
                name="half_sigma_per_kernel",
                shape=(),
                initializer=keras.initializers.Constant(self.init_half_sigma_per_kernel),
                trainable=True,
            )
            self.norm_constant = self.add_weight(
                name="norm_constant",
                shape=(),
                initializer=keras.initializers.Constant(1.0),
                trainable=True,
            )
        else:
            # Fixed kernel - compute once
            gaussian_kernel = self._current_gaussian_kernel()
            gaussian_kernel_np = gaussian_kernel.numpy()

            # Reshape to fit Conv1D weight shape (kernel_size, input_channels, output_channels)
            gaussian_kernel_np = gaussian_kernel_np.reshape((self.kernel_width, 1, 1))

            self._kernel = self.add_weight(
                name="gaussian_kernel",
                shape=(self.kernel_width, 1, 1),
                initializer=keras.initializers.Constant(gaussian_kernel_np),
                trainable=False,
            )
        super().build(input_shape)

    def call(self, inputs):
        # Apply 1D convolution with the Gaussian kernel
        # inputs shape: (batch, time, 1)

        if self.is_trainable:
            # Recompute kernel using current trainable parameters
            gaussian_kernel = self._compute_gaussian_kernel(self.kernel_width, self.half_sigma_param, self.norm_constant)

            # Reshape to fit Conv1D weight shape
            gaussian_kernel = tf.reshape(gaussian_kernel, (self.kernel_width, 1, 1))

            return tf.nn.conv1d(inputs, gaussian_kernel, stride=1, padding="SAME")
        else:
            # Use fixed kernel
            return tf.nn.conv1d(inputs, self._kernel, stride=1, padding="SAME")

    def get_config(self):
        config = super().get_config()
        config.update({
            "kernel_width": self.kernel_width,
            "half_sigma_per_kernel": self.init_half_sigma_per_kernel,
            "trainable": self.is_trainable,
        })
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class FrequencySumLayer(keras.layers.Layer):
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
class CenteringLayer(keras.layers.Layer):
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
class ScaleLayer(keras.layers.Layer):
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
class ReplaceNaNLayer(keras.layers.Layer):
    """Replaces NaN values with zeros."""

    def __init__(self, replacement_value: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.replacement_value = replacement_value

    def call(self, inputs):
        return keras.ops.where(keras.ops.isnan(inputs), self.replacement_value, inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"replacement_value": self.replacement_value})
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class ProbabilityOutputLayer(keras.layers.Layer):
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


class EasyToClassifyWakeClassifier(CVKerasWrapper):
    """Wrapper for EasyToClassifyWake model.

    For spectrogram inputs. Sums along the frequency axis and then applies
    a Gaussian smoother across `kernel_width` time axis inputs.

    This is a non-trainable model that builds its internal Keras model
    immediately upon construction.
    """

    config_class: ClassVar = EasyToClassifyWakeConfig
    backend: ClassVar[str] = "keras"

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
        self._trainable = config.trainable

        # Internal Keras model (will be built lazily on first use)
        self.smoother = GaussianSmoothingLayer(
            kernel_width=self.kernel_width,
            half_sigma_per_kernel=self.config.half_sigma_per_kernel,
            norm_constant=self.config.norm_constant,
            trainable=self._trainable,
            name="gaussian_smooth"
        )
        self.model: keras.Model | None = None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the internal Keras Functional model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            A Keras Functional API model
        """
        inputs = keras.Input(shape=input_shape, name="input")

        # Replace NaN with zeros to prevent propagation through smoothing
        x = ReplaceNaNLayer(name="replace_nan")(inputs)

        # Sum along frequency axis (handles both 3D and 4D inputs)
        x = FrequencySumLayer(name="freq_sum")(x)

        # Apply Gaussian smoothing
        x = self.smoother(x)

        # Centering and ReLU
        x = CenteringLayer(
            kernel_width=self.kernel_width,
            mean_cutoff_scalar=self.mean_cutoff_scalar,
            name="centering",
        )(x)

        # Downsample time resolution
        if self.time_downsample_rate > 1:
            # Multiply by pool size to preserve energy
            x = keras.layers.AveragePooling1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="time_downsample",
            )(x)
            x = ScaleLayer(scale_factor=float(self.time_downsample_rate), name="scale")(
                x
            )

        outputs = ProbabilityOutputLayer(num_classes=self.num_classes)(x)
        # # Take this convolution to be class logits.
        # # If we want proba, take softmax
        # x = keras.ops.squeeze(x, axis=-1)
        # outputs = keras.ops.stack([x, keras.ops.zeros_like(x)], axis=-1)
        # if not self.returns_logits:
        #     outputs = keras.ops.softmax(outputs)

        return keras.Model(
            inputs=inputs, outputs=outputs, name="EasyToClassifyWakeClassifier"
        )

    def returns_logits(self) -> bool:
        return self.config.returns_logits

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
        if self.model is None:
            input_shape = train_x.shape[1:]
            self.model = self._build_model(input_shape)

        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr,
                weight_decay=weight_decay,
            ),
            loss=MaskedFocalLoss(num_classes=self.num_classes),
            metrics=[
                MaskedClassAccuracy(
                    i, class_name=constants.get_class_names(self.num_classes)[i]
                )
                for i in range(self.num_classes)
            ],
        )

        validation_data = None
        if val_x is not None and val_y is not None:
            validation_data = (val_x, val_y)

        if checkpoint_path is not None:
            os.makedirs(checkpoint_path.parent, exist_ok=True)
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path, save_best_only=True, monitor="val_loss"
                )
            )

        history = self.model.fit(
            train_x,
            train_y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=train_verbose,
        )

        if checkpoint_path is not None:
            self.model.load_weights(checkpoint_path)
            print(f">>>> Norm: {self.smoother.norm_constant}\n>>>> Sigma: {self.smoother.half_sigma_param}")

        return history

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data."""
        # Build model on first use if needed
        if self.model is None:
            input_shape = input_x.shape[1:]
            self.model = self._build_model(input_shape)
        return self.model(input_x, training=False)

