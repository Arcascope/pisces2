from dataclasses import asdict, dataclass
import json
import tempfile
from typing import List, Optional
from pathlib import Path
import keras
from keras import layers
import numpy as np
from pisces2.models.regularizers import TotalVariationRegularizer
import tensorflow as tf
from sklearn.pipeline import Pipeline

import senpy

from pisces2.constants import get_class_names, WAKE_TO_SLEEP_PENALTY
from pisces2.masked_metrics import MaskedMetrics
from pisces2.models.cv_model import CVModel, _create_archive, _extract_archive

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
    tvreg: float = 0.1
    fftreg: float = 0.0
    channels: int = 1
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits = True
    regularizer: str = "l1l2"
    final_regularizer: str = "l1l2"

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


@keras.saving.register_keras_serializable()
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
        name: str = None,
    ):
        super(ConvBlock, self).__init__(name=name)
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out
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
                "kernel_size": self.conv.kernel_size[0],
                "dilation_rate": self.conv.dilation_rate[0],
                "regularizer": keras.utils.serialize_keras_object(
                    self.conv.kernel_regularizer
                ),
            }
        )
        return config


@keras.saving.register_keras_serializable()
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
        name: str = None,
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


@keras.saving.register_keras_serializable()
class TwoPathSleepModel(keras.Model, CVModel):
    def __init__(
        self,
        config: TwoPathModelConfig,
        **kwargs,
    ):
        super(TwoPathSleepModel, self).__init__(**kwargs)
        self.config = config
        self.num_classes = config.num_classes
        self.base_filters = config.base_filters
        self.filters_multiplier = config.filters_multiplier
        self.kernel_width = config.kernel_width
        self.base_dilation = config.base_dilation
        self.dilation_multiplier = config.dilation_multiplier
        self.layer_regularization = config.l1reg
        self.tv_regularization = config.tvreg
        self.regularizer_name = config.regularizer
        self.final_regularizer_name = config.final_regularizer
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

        self._deep_regularizer = self._get_regularizer(self.regularizer_name)
        self._final_regularizer = self._get_regularizer(self.final_regularizer_name)

        # Main branch - existing architecture
        self.main_branch = (
            StackedNormedConvBlocks(
                n_layers=config.n_main_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                regularizer=self._deep_regularizer,
                name="main_branch",
                channels_in=bool(config.channels),
                channels_out=True,
            )
            if config.n_main_layers > 0
            else None
        )

        # Wide/dilated branch for long-term temporal context
        self.wide_branch = (
            StackedNormedConvBlocks(
                n_layers=config.n_dilated_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                base_dilation=self.base_dilation,
                dilation_multiplier=self.dilation_multiplier,
                regularizer=self._deep_regularizer,
                name="wide_branch",
                channels_in=bool(config.hannels),
                channels_out=True,
            )
            if config.n_dilated_layers > 0
            else None
        )

        self.has_branches = (self.main_branch is not None) or (
            self.wide_branch is not None
        )
        self.has_both_branches = (self.main_branch is not None) and (
            self.wide_branch is not None
        )

        self.final_block = ConvBlock(
            filters=self.num_classes,
            kernel_size=5 if self.has_branches else self.kernel_width,
            regularizer=self._final_regularizer,
            name="final_block",
            channels_in=False,
            channels_out=False,
            use_batchnorm=False,
            activation=None,
        )
        self.max_pool = (
            layers.MaxPool1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="final_maxpool",
            )
            if self.time_downsample_rate > 1
            else layers.Identity()
        )
        self.output_layer = (
            layers.Softmax(name="softmax") if self.softmax_output else layers.Identity()
        )

        if not self.has_branches:
            self.call = self._call_with_final_only
        else:
            if self.has_both_branches:
                self.call = self._call_with_2_branches
            elif self.main_branch is not None:
                self.call = self._call_with_main_only
            else:
                self.call = self._call_with_wide_only

    def returns_logits(self) -> bool:
        return not self.softmax_output

    @property
    def has_wide_branch(self):
        return self.wide_branch is not None

    @property
    def has_main_branch(self):
        return self.main_branch is not None

    def _get_regularizer(
        self, regularizer_name: str
    ) -> keras.regularizers.Regularizer | None:
        """Return a regularizer for Conv1D layers."""

        # Existing options
        if regularizer_name == "l1":
            return keras.regularizers.L1(self.layer_regularization)
        elif regularizer_name == "l1l2":
            return keras.regularizers.L1L2(l1=self.layer_regularization, l2=1e-4)

        elif regularizer_name == "tv":
            return TotalVariationRegularizer(
                l1=self.layer_regularization,
                l2=1e-4,
                tv=self.tv_regularization,
                fft=self.config.fftreg,
            )

        return None

    def _call_with_2_branches(self, inputs, training=False):
        main_out = self.main_branch(inputs, training=training)
        wide_out = self.wide_branch(inputs, training=training)
        combined = layers.Concatenate()([main_out, wide_out])
        combined = keras.ops.max(combined, axis=-1)
        final_out = self.final_block(combined, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_main_only(self, inputs, training=False):
        main_out = self.main_branch(inputs, training=training)
        main_out = keras.ops.max(main_out, axis=-1)
        final_out = self.final_block(main_out, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_wide_only(self, inputs, training=False):
        wide_out = self.wide_branch(inputs, training=training)
        wide_out = keras.ops.max(wide_out, axis=-1)
        final_out = self.final_block(wide_out, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_final_only(self, inputs, training=False):
        final_out = self.final_block(inputs, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def call(self, inputs, training=False):
        raise ValueError("Not initialized?! `.call` is overwritten on init.")

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.layer_regularization)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.layer_regularization, l2=1e-4)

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
        return self.call(input_x, training=False)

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

        Returns:
            Training history from model.fit()
        """
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)

        # Compile model with masked metrics
        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                MaskedMetrics.get_class_accuracy(
                    i, class_name=get_class_names(self.num_classes)[i]
                )
                for i in range(self.num_classes)
            ],
        )

        # Train the model
        validation_arg = (
            (val_x, val_y) if not (val_x is None or val_y is None) else None
        )
        if checkpoint_path is not None:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path, save_best_only=True, monitor="val_loss"
                )
            )
        history = self.fit(
            train_x,
            train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_arg,
            verbose=train_verbose,
            callbacks=callbacks,
        )

        if checkpoint_path is not None:
            self.load_weights(checkpoint_path)

        return history

    def masked_metrics_compile(self, initial_lr=0.001, weight_decay=1e-5):
        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                MaskedMetrics.get_class_accuracy(0, class_name="wake"),
                MaskedMetrics.get_class_accuracy(1, class_name="sleep"),
            ],
        )

    def save_to_tflite(self, tflite_path: str | Path) -> None:
        """Convert and save the model to TFLite format."""
        import tensorflow as tf

        converter = tf.lite.TFLiteConverter.from_keras_model(self)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()

        tflite_path = Path(tflite_path)
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f"Converted model to TFLite and saved to {tflite_path}")

    def save(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces)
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
    def load(cls, filepath: str | Path) -> "TwoPathSleepModel":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New TwoPathSleepModel instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            _extract_archive(filepath, tmpdir)

            # Load Keras model directly (it handles custom objects via registry)
            model = keras.saving.load_model(tmpdir / "weights" / "model.keras")
            return model

    def get_config(self):
        config = super(TwoPathSleepModel, self).get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "base_filters": self.base_filters,
                "filters_multiplier": self.filters_multiplier,
                "kernel_width": self.kernel_width,
                "base_dilation": self.base_dilation,
                "dilation_multiplier": self.dilation_multiplier,
                "l1reg": self.layer_regularization,
                "regularizer": self.regularizer_name,
                "softmax_output": self.softmax_output,
            }
        )
        return config
