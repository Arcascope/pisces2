from dataclasses import asdict, dataclass
import json
import tempfile
from typing import List, Tuple
from pathlib import Path
import keras
from keras import layers
import numpy as np
import tensorflow as tf
from sklearn.pipeline import Pipeline

from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_model import CVModel
from pisces2.utils import create_archive, extract_archive

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig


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
    channels: int = 1
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits = True
    regularizer: str = "l1l2"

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
        return TwoPathSleepModel(config=self)


@dataclass
class LogRegConfig(TwoPathModelConfig):
    n_main_layers = 0
    n_dilated_layers = 0


@keras.saving.register_keras_serializable(package="pisces2")
class ConvBlock(layers.Layer):
    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dilation_rate: int = 1,
        channels_in: bool = True,
        channels_out: bool = True,
        regularizer: keras.regularizers.Regularizer | None = None,
        use_batchnorm: bool = True,
        activation: str | None = "leaky_relu",
        name: str | None = None,
    ):
        super(ConvBlock, self).__init__(name=name)
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out
        self.use_batchnorm = use_batchnorm
        self.activation_name = activation

        # Store original values before modification for serialization
        self._orig_kernel_size = kernel_size
        self._orig_dilation_rate = dilation_rate

        # Conv1D is equivalent to Conv2D with 2nd dimension = 1.
        if not self.uses_channels_in:
            kernel_size = (kernel_size, 1)
            dilation_rate = (dilation_rate, 1)
        # Dilated convolutions are supported in Conv2D, but not Conv1D, in tensorflow lite.
        # Hence we upgraded to Conv2D and reshape the data accordingly.
        self.conv = layers.Conv2D(
            filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            activation=None,
            kernel_regularizer=regularizer,
            data_format="channels_last",
            name=f"conv_{name}",
        )
        self.bn = (
            layers.BatchNormalization(name=f"bn_{name}")
            if use_batchnorm
            else layers.Identity()
        )
        self.lky = (
            layers.Activation(activation, name=f"{activation}_{name}")
            if activation is not None
            else layers.Identity()
        )
        self._input_reshaper = (
            layers.Identity() if self.uses_channels_in else self._1d_to_2d_conversion
        )
        self._output_reshaper = (
            layers.Identity() if self.uses_channels_out else self._2d_to_1d_conversion
        )

    def _1d_to_2d_conversion(self, inputs):
        # Reshape for Conv2D compatibility
        return layers.Reshape((-1, 1, inputs.shape[-1]))(inputs)

    def _2d_to_1d_conversion(self, x):
        # Reshape back to original (B, T, F) shape
        return layers.Reshape((-1, self.conv.filters))(x)

    def call(self, inputs, training=False):
        x = self._input_reshaper(inputs)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.lky(x)
        x = self._output_reshaper(x)
        return x

    def get_config(self):
        config = super(ConvBlock, self).get_config()
        config.update(
            {
                "channels_in": self.uses_channels_in,
                "channels_out": self.uses_channels_out,
                "filters": self.conv.filters,
                "kernel_size": self._orig_kernel_size,
                "dilation_rate": self._orig_dilation_rate,
                "use_batchnorm": self.use_batchnorm,
                "activation": self.activation_name,
                "regularizer": keras.utils.serialize_keras_object(
                    self.conv.kernel_regularizer
                ),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        # Extract only the parameters our __init__ accepts
        regularizer = config.pop("regularizer", None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)

        # Remove extra Keras-added kwargs that we don't handle
        config.pop("trainable", None)
        config.pop("dtype", None)

        return cls(regularizer=regularizer, **config)


@keras.saving.register_keras_serializable(package="pisces2")
class StackedNormedConvBlocks(layers.Layer):
    MAX_FILTERS = 512
    MAX_DILATION = 8

    def __init__(
        self,
        n_layers: int,
        base_filters: int,
        filters_multiplier: int,
        kernel_size: int,
        channels_in: bool = True,
        channels_out: bool = True,
        base_dilation: int = 1,
        dilation_multiplier: int = 1,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super(StackedNormedConvBlocks, self).__init__(name=name)
        self.n_layers = n_layers
        self.base_filters = base_filters
        self.filters_multiplier = filters_multiplier
        self.kernel_size = kernel_size
        self.base_dilation = base_dilation
        self.dilation_multiplier = dilation_multiplier
        self.regularizer = regularizer
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out

        self.blocks = []
        filters = base_filters
        dilation = base_dilation
        for i in range(n_layers):
            block = ConvBlock(
                filters=int(filters),
                kernel_size=kernel_size,
                dilation_rate=dilation,
                regularizer=regularizer,
                name=f"{name}_block_{i}",
                channels_in=channels_in,
                channels_out=channels_out,
            )
            self.blocks.append(block)
            filters *= filters_multiplier
            dilation *= dilation_multiplier

            # make integers; allows for non-integer multipliers
            filters = int(filters)
            dilation = int(dilation)

            # bound the dilation and filters to reasonable values
            dilation = min(dilation, self.MAX_DILATION)
            filters = min(filters, self.MAX_FILTERS)

    def call(self, inputs, training=False):
        x = inputs
        for block in self.blocks:
            x = block(x, training=training)
        return x

    def get_config(self):
        config = super(StackedNormedConvBlocks, self).get_config()
        config.update(
            {
                "n_layers": self.n_layers,
                "base_filters": self.base_filters,
                "filters_multiplier": self.filters_multiplier,
                "kernel_size": self.kernel_size,
                "base_dilation": self.base_dilation,
                "dilation_multiplier": self.dilation_multiplier,
                "regularizer": keras.utils.serialize_keras_object(self.regularizer),
                "channels_in": self.uses_channels_in,
                "channels_out": self.uses_channels_out,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        # Extract only the parameters our __init__ accepts
        regularizer = config.pop("regularizer", None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)

        # Remove extra Keras-added kwargs that we don't handle
        config.pop("trainable", None)
        config.pop("dtype", None)

        return cls(regularizer=regularizer, **config)


@keras.saving.register_keras_serializable(package="pisces2")
class MaxReduceLayer(layers.Layer):
    """Reduces the last dimension by taking the maximum value."""

    def call(self, inputs):
        return keras.ops.max(inputs, axis=-1)

    def get_config(self):
        return super().get_config()


class TwoPathSleepModel(CVModel):
    """Wrapper for TwoPathSleepModel.

    This class holds a Keras Functional model in .model attribute.
    The wrapper handles training, saving/loading, and inference.
    """

    def __init__(
        self,
        config: TwoPathModelConfig,
    ):
        super().__init__(config)
        self.config: TwoPathModelConfig = config
        self.num_classes = config.num_classes
        self.base_filters = config.base_filters
        self.filters_multiplier = config.filters_multiplier
        self.kernel_width = config.kernel_width
        self.base_dilation = config.base_dilation
        self.dilation_multiplier = config.dilation_multiplier
        self.layer_regularization = config.l1reg
        self.regularizer = config.regularizer
        self.channels = config.channels

        self.x_length = config.x_length
        self.y_length = config.y_length
        self.time_downsample_rate = self.x_length // self.y_length

        if self.x_length != self.y_length * self.time_downsample_rate:
            x_length = self.x_length
            y_length = self.y_length
            raise ValueError(
                f"{type(self)} requires `x_length` ({x_length}) to be an integer multiple of `y_length` ({y_length}) but got x_length = {x_length / y_length:0.2f} y_length"
            )

        self.softmax_output = not config.returns_logits

        # Configuration flags for branch structure
        self.has_main_branch = config.n_main_layers > 0
        self.has_wide_branch = config.n_dilated_layers > 0
        self.has_branches = self.has_main_branch or self.has_wide_branch
        self.has_both_branches = self.has_main_branch and self.has_wide_branch

        # Internal Keras model (built lazily)
        self.model: keras.Model | None = None

    def _get_regularizer(self) -> keras.regularizers.Regularizer | None:
        """Return a regularizer for Conv1D layers."""
        if self.regularizer == "l1":
            return keras.regularizers.L1(self.layer_regularization)
        elif self.regularizer == "l1l2":
            return keras.regularizers.L1L2(l1=self.layer_regularization, l2=1e-4)
        return None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the internal Keras Functional model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            A Keras Functional API model
        """
        regularizer = self._get_regularizer()
        inputs = keras.Input(shape=input_shape, name="input")

        # Build branches based on configuration
        if self.has_both_branches:
            # Both main and wide branches
            main_branch = StackedNormedConvBlocks(
                n_layers=self.config.n_main_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                regularizer=regularizer,
                name="main_branch",
                channels_in=bool(self.channels),
                channels_out=True,
            )
            wide_branch = StackedNormedConvBlocks(
                n_layers=self.config.n_dilated_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                base_dilation=self.base_dilation,
                dilation_multiplier=self.dilation_multiplier,
                regularizer=regularizer,
                name="wide_branch",
                channels_in=bool(self.channels),
                channels_out=True,
            )
            main_out = main_branch(inputs)
            wide_out = wide_branch(inputs)
            x = layers.Concatenate(name="concat_branches")([main_out, wide_out])
            x = MaxReduceLayer(name="max_reduce")(x)

        elif self.has_main_branch:
            # Only main branch
            main_branch = StackedNormedConvBlocks(
                n_layers=self.config.n_main_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                regularizer=regularizer,
                name="main_branch",
                channels_in=bool(self.channels),
                channels_out=True,
            )
            x = main_branch(inputs)
            x = MaxReduceLayer(name="max_reduce")(x)

        elif self.has_wide_branch:
            # Only wide branch
            wide_branch = StackedNormedConvBlocks(
                n_layers=self.config.n_dilated_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                base_dilation=self.base_dilation,
                dilation_multiplier=self.dilation_multiplier,
                regularizer=regularizer,
                name="wide_branch",
                channels_in=bool(self.channels),
                channels_out=True,
            )
            x = wide_branch(inputs)
            x = MaxReduceLayer(name="max_reduce")(x)

        else:
            # No branches, just pass through
            x = inputs

        # Final convolution block
        final_block = ConvBlock(
            filters=self.num_classes,
            kernel_size=5 if self.has_branches else self.kernel_width,
            regularizer=regularizer,
            name="final_block",
            channels_in=False,
            channels_out=False,
            use_batchnorm=False,
            activation=None,
        )
        x = final_block(x)

        # Time downsampling
        if self.time_downsample_rate > 1:
            x = layers.MaxPool1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="final_maxpool",
            )(x)

        # Output activation
        if self.softmax_output:
            x = layers.Softmax(name="softmax")(x)

        return keras.Model(inputs=inputs, outputs=x, name="TwoPathSleepModel")

    def returns_logits(self) -> bool:
        return not self.softmax_output

    def get_preprocessing_pipeline(self) -> Pipeline:
        """Return preprocessing pipeline for this model.

        Returns:
            Pipeline with resampling and spectrogram computation
        """
        from pisces2.processing import Resampling, ComputeSpectrogram

        return Pipeline(
            [
                ("resample", Resampling(target_hz=50.0)),
                (
                    "spectrogram",
                    ComputeSpectrogram(sample_rate_hz=50.0, n_fft=256, hop_length=128),
                ),
            ]
        )

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data."""
        if self.model is None:
            self.model = self._build_model(input_shape=input_x.shape[1:])
        return self.model(input_x, training=False)

    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 1e-5):
        """Compile the internal model with serializable loss and metrics."""
        class_names = get_class_names(self.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedFocalLoss(num_classes=self.num_classes),
            metrics=[
                MaskedClassAccuracy(
                    class_idx=i, class_name=name, num_classes=self.num_classes
                )
                for i, name in enumerate(class_names)
            ],
        )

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
        """Train model with custom callbacks and metrics.

        Args:
            train_x: Training input data
            train_y: Training labels
            initial_lr: Initial learning rate
            weight_decay: Weight decay for AdamW
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
            train_verbose: Verbosity level for training
            fit_seed: Optional seed for reproducibility

        Returns:
            Training history from model.fit()
        """
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)

        # Build model if not already built
        if self.model is None:
            input_shape = train_x.shape[1:]  # Remove batch dimension
            self.model = self._build_model(input_shape)

        # Compile with serializable metrics
        self._compile_model(initial_lr=initial_lr, weight_decay=weight_decay)

        # Train the model
        validation_arg = (
            (val_x, val_y) if not (val_x is None or val_y is None) else None
        )

        callbacks_list = list(callbacks)  # Make a copy to avoid modifying input
        if checkpoint_path is not None:
            callbacks_list.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path, save_best_only=True, monitor="val_loss"
                )
            )

        history = self.model.fit(
            train_x,
            train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_arg,
            verbose=train_verbose,
            callbacks=callbacks_list,
        )

        if checkpoint_path is not None:
            self.model.load_weights(checkpoint_path)

        return history

    def save_to_tflite(self, tflite_path: str | Path) -> None:
        """Convert and save the model to TFLite format."""
        if self.model is None:
            raise ValueError("Model not built. Train or load a model first.")

        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()

        tflite_path = Path(tflite_path)
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f"Converted model to TFLite and saved to {tflite_path}")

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
    def loadz(cls, filepath: str | Path) -> "TwoPathSleepModel":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New TwoPathSleepModel instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())
            config = TwoPathModelConfig.from_dict(metadata["config"])

            # Create wrapper instance
            wrapper = cls(config=config)

            # Load internal Keras model if it was trained
            model_path = tmpdir / "weights" / "model.keras"
            if model_path.exists():
                wrapper.model = keras.saving.load_model(model_path)

            return wrapper
