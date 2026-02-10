from dataclasses import asdict, dataclass
import json
from typing import ClassVar, List, Tuple
from pathlib import Path
import keras
from keras import layers
import numpy as np
import tensorflow as tf
from sklearn.pipeline import Pipeline

from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.conv_models import ConvBlock, ReshapeMaxPool1D


@keras.saving.register_keras_serializable(package="pisces2")
class SEBlock(layers.Layer):
    """Squeeze-and-Excitation block for channel attention.
    
    Applies global average pooling (squeeze) followed by two FC layers
    with a bottleneck (excitation) to learn channel-wise attention weights.
    """
    
    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
        name: str | None = None,
    ):
        super(SEBlock, self).__init__(name=name)
        self.channels = channels
        self.reduction_ratio = reduction_ratio
        self.reduced_channels = max(channels // reduction_ratio, 1)
        
        # Global average pooling (squeeze)
        self.gap = layers.GlobalAveragePooling1D(keepdims=False)
        
        # Excitation: two FC layers with bottleneck
        self.fc1 = layers.Dense(
            self.reduced_channels, 
            activation='relu',
            name=f"{name}_fc1"
        )
        self.fc2 = layers.Dense(
            channels,
            activation='sigmoid',
            name=f"{name}_fc2"
        )
    
    def call(self, inputs, training=False):
        # inputs shape: (B, T, C)
        # Squeeze: global average pooling
        squeeze = self.gap(inputs)  # (B, C)
        
        # Excitation: FC bottleneck
        excitation = self.fc1(squeeze)  # (B, C//r)
        excitation = self.fc2(excitation)  # (B, C)
        
        # Reshape to (B, 1, C) for broadcasting
        excitation = tf.expand_dims(excitation, axis=1)
        
        # Scale: element-wise multiplication
        return inputs * excitation
    
    def get_config(self):
        config = super(SEBlock, self).get_config()
        config.update({
            'channels': self.channels,
            'reduction_ratio': self.reduction_ratio,
        })
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class ResidualSEBlock(layers.Layer):
    """Residual block with Squeeze-and-Excitation.
    
    Structure: Conv -> BN -> ReLU -> Conv -> BN -> SE -> Add(skip) -> ReLU
    """
    
    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        se_reduction_ratio: int = 16,
        regularizer: keras.regularizers.Regularizer | None = None,
        downsample: bool = False,
        channels_in: bool = False,
        channels_out: bool = False,
        name: str | None = None,
    ):
        super(ResidualSEBlock, self).__init__(name=name)
        self.filters = filters
        self.kernel_size = kernel_size
        self.se_reduction_ratio = se_reduction_ratio
        self.downsample = downsample
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out
        
        stride = 2 if downsample else 1
        
        # First conv block
        self.conv1 = ConvBlock(
            filters=filters,
            kernel_size=kernel_size,
            regularizer=regularizer,
            channels_in=channels_in,
            channels_out=False,  # Keep in 1D for second conv
            name=f"{name}_conv1"
        )
        
        # Second conv block (no activation)
        self.conv2 = ConvBlock(
            filters=filters,
            kernel_size=kernel_size,
            regularizer=regularizer,
            channels_in=False,
            channels_out=channels_out,
            use_batchnorm=True,
            activation=None,  # No activation before SE
            name=f"{name}_conv2"
        )
        
        # SE block
        self.se = SEBlock(
            channels=filters,
            reduction_ratio=se_reduction_ratio,
            name=f"{name}_se"
        )
        
        # Skip connection projection if needed
        self.use_projection = channels_in or downsample
        if self.use_projection:
            self.skip_conv = ConvBlock(
                filters=filters,
                kernel_size=1,
                regularizer=regularizer,
                channels_in=channels_in,
                channels_out=channels_out,
                use_batchnorm=True,
                activation=None,
                name=f"{name}_skip"
            )
        
        # Downsampling layer
        if downsample:
            self.pool = ReshapeMaxPool1D(pool_size=2)
        
        # Final activation
        self.final_activation = layers.Activation('relu', name=f"{name}_relu")
    
    def call(self, inputs, training=False):
        # Residual path
        x = self.conv1(inputs, training=training)
        x = self.conv2(x, training=training)
        x = self.se(x, training=training)
        
        # Skip connection
        if self.use_projection:
            skip = self.skip_conv(inputs, training=training)
        else:
            skip = inputs
        
        # Add and activate
        x = x + skip
        x = self.final_activation(x)
        
        # Downsample if needed
        if self.downsample:
            x = self.pool(x)
        
        return x
    
    def get_config(self):
        config = super(ResidualSEBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'se_reduction_ratio': self.se_reduction_ratio,
            'regularizer': keras.utils.serialize_keras_object(
                self.conv1.conv.kernel_regularizer
            ),
            'downsample': self.downsample,
            'channels_in': self.uses_channels_in,
            'channels_out': self.uses_channels_out,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        regularizer = config.pop('regularizer', None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)
        
        config.pop('trainable', None)
        config.pop('dtype', None)
        
        return cls(regularizer=regularizer, **config)


@keras.saving.register_keras_serializable(package="pisces2")
class UpsampleBlock(layers.Layer):
    """Upsampling block for decoder path with optional skip connection."""
    
    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super(UpsampleBlock, self).__init__(name=name)
        self.filters = filters
        self.kernel_size = kernel_size
        
        # Transpose convolution for upsampling
        self.upsample = layers.Conv1DTranspose(
            filters=filters,
            kernel_size=2,
            strides=2,
            padding='same',
            name=f"{name}_upsample"
        )
        
        # Concatenate layer
        self.concat = layers.Concatenate(axis=-1, name=f"{name}_concat")
        
        # Conv block after concatenation
        self.conv = ConvBlock(
            filters=filters,
            kernel_size=kernel_size,
            regularizer=regularizer,
            channels_in=False,
            channels_out=False,
            name=f"{name}_conv"
        )
    
    def call(self, inputs, skip_connection=None, training=False):
        # Upsample
        x = self.upsample(inputs)
        
        # Concatenate with skip connection if provided
        if skip_connection is not None:
            # Handle potential size mismatches
            if x.shape[1] != skip_connection.shape[1]:
                # Crop or pad to match
                diff = skip_connection.shape[1] - x.shape[1]
                if diff > 0:
                    # Crop skip connection
                    skip_connection = skip_connection[:, :x.shape[1], :]
                else:
                    # Pad x
                    padding = [[0, 0], [0, -diff], [0, 0]]
                    x = tf.pad(x, padding, mode='CONSTANT')
            
            x = self.concat([x, skip_connection])
        
        # Convolve
        x = self.conv(x, training=training)
        
        return x
    
    def get_config(self):
        config = super(UpsampleBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'regularizer': keras.utils.serialize_keras_object(
                self.conv.conv.kernel_regularizer
            ),
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        regularizer = config.pop('regularizer', None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)
        
        config.pop('trainable', None)
        config.pop('dtype', None)
        
        return cls(regularizer=regularizer, **config)


@dataclass
class SEResUNetConfig(ModelConfig):
    """Configuration for SE-ResUNet architecture.
    
    Attributes:
        num_classes: Number of output classes
        base_filters: Initial number of filters (doubles at each encoder level)
        n_encoder_blocks: Number of encoder blocks (each halves spatial dim)
        kernel_size: Convolution kernel size
        se_reduction_ratio: Reduction ratio for SE block bottleneck
        l1reg: L1 regularization strength
        l2reg: L2 regularization strength
        channels: Number of input channels
        x_length: Input sequence length
        y_length: Output sequence length
        returns_logits: Whether to return logits or softmax probabilities
    """
    
    base_filters: int = 32
    n_encoder_blocks: int = 4
    kernel_size: int = 3
    se_reduction_ratio: int = 16
    l1reg: float = 1e-4
    l2reg: float = 1e-4
    channels: int = 1
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN
    returns_logits: bool = True
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self, filepath: str | Path):
        filepath = Path(filepath)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_dict(cls, data: dict) -> "SEResUNetConfig":
        return cls(**data)
    
    @classmethod
    def from_json(cls, filepath: str | Path) -> "SEResUNetConfig":
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def make_model(self):
        return SEResUNetModel(config=self)


class SEResUNetModel(CVKerasWrapper):
    """SE-ResUNet model for 1D temporal sequence segmentation.
    
    This implements a UNet architecture with residual blocks enhanced
    by Squeeze-and-Excitation attention mechanisms. The encoder path
    progressively downsamples and increases channels, while the decoder
    upsamples and uses skip connections from the encoder.
    """
    
    config_class: ClassVar = SEResUNetConfig
    backend: ClassVar[str] = "keras"
    
    def __init__(self, config: SEResUNetConfig):
        super().__init__(config)
        self.config: SEResUNetConfig = config
        self.num_classes = config.num_classes
        self.base_filters = config.base_filters
        self.n_encoder_blocks = config.n_encoder_blocks
        self.kernel_size = config.kernel_size
        self.se_reduction_ratio = config.se_reduction_ratio
        self.channels = config.channels
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.softmax_output = not config.returns_logits
        
        # Regularizer
        self.regularizer = keras.regularizers.L1L2(
            l1=config.l1reg, 
            l2=config.l2reg
        )
        
        # Model (built lazily)
        self.model: keras.Model | None = None
    
    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build SE-ResUNet model.
        
        Args:
            input_shape: (time_steps, features) for 1D or (time_steps, freq, channels) for 2D
        
        Returns:
            Keras functional model
        """
        inputs = keras.Input(shape=input_shape, name='input')
        
        # Initial convolution
        # For spectrogram input (3D), set channels_in=False to reshape to 4D
        x = ConvBlock(
            filters=self.base_filters,
            kernel_size=self.kernel_size,
            regularizer=self.regularizer,
            channels_in=False,
            channels_out=False,
            name='initial_conv'
        )(inputs)
        
        # Encoder path with skip connections
        encoder_outputs = []
        filters = self.base_filters

        for i in range(self.n_encoder_blocks):
            # Residual-SE block (no downsampling on first one)
            # Keep channels_in=False since we work in 3D space throughout
            x = ResidualSEBlock(
                filters=filters,
                kernel_size=self.kernel_size,
                se_reduction_ratio=self.se_reduction_ratio,
                regularizer=self.regularizer,
                downsample=False,
                channels_in=False,
                channels_out=False,
                name=f'encoder_block_{i}_res1'
            )(x)

            # Second block with downsampling and channel increase (except last)
            if i < self.n_encoder_blocks - 1:
                # Save skip connection BEFORE downsampling
                encoder_outputs.append(x)

                # Downsample AND increase channels together
                # downsample=True triggers skip projection automatically
                x = ResidualSEBlock(
                    filters=filters * 2,
                    kernel_size=self.kernel_size,
                    se_reduction_ratio=self.se_reduction_ratio,
                    regularizer=self.regularizer,
                    downsample=True,
                    channels_in=False,
                    channels_out=False,
                    name=f'encoder_block_{i}_res2'
                )(x)
                filters *= 2
        
        # Bottleneck
        x = ResidualSEBlock(
            filters=filters,
            kernel_size=self.kernel_size,
            se_reduction_ratio=self.se_reduction_ratio,
            regularizer=self.regularizer,
            downsample=False,
            channels_in=False,
            channels_out=False,
            name='bottleneck'
        )(x)
        
        # Decoder path with skip connections
        # We have n_encoder_blocks-1 skip connections (saved before downsampling)
        for i in range(self.n_encoder_blocks - 2, -1, -1):
            filters = self.base_filters * (2 ** i)
            skip = encoder_outputs[i]

            # Upsample and concatenate with skip
            x = UpsampleBlock(
                filters=filters,
                kernel_size=self.kernel_size,
                regularizer=self.regularizer,
                name=f'decoder_block_{i}_upsample'
            )(x, skip_connection=skip)

            # Residual-SE block
            x = ResidualSEBlock(
                filters=filters,
                kernel_size=self.kernel_size,
                se_reduction_ratio=self.se_reduction_ratio,
                regularizer=self.regularizer,
                downsample=False,
                channels_in=False,
                channels_out=False,
                name=f'decoder_block_{i}_res'
            )(x)
        
        # Output convolution
        x = layers.Conv1D(
            filters=self.num_classes,
            kernel_size=1,
            padding='same',
            kernel_regularizer=self.regularizer,
            name='output_conv'
        )(x)
        
        # Optional time downsampling
        if self.x_length != self.y_length:
            downsample_rate = self.x_length // self.y_length
            if self.x_length == self.y_length * downsample_rate:
                x = ReshapeMaxPool1D(
                    pool_size=downsample_rate,
                    name='output_downsample'
                )
        
        # Output activation
        if self.softmax_output:
            x = layers.Softmax(name='softmax')(x)
        
        return keras.Model(inputs=inputs, outputs=x, name='SEResUNet')
    
    def returns_logits(self) -> bool:
        return not self.softmax_output
    
    def get_preprocessing_pipeline(self) -> Pipeline:
        """Return preprocessing pipeline for this model."""
        from pisces2.processing import Resampling, ComputeSpectrogram
        
        return Pipeline([
            ('resample', Resampling(target_hz=50.0)),
            ('spectrogram', ComputeSpectrogram(
                sample_rate_hz=50.0, 
                n_fft=256, 
                hop_length=128
            )),
        ])
    
    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data."""
        if self.model is None:
            self.model = self._build_model(input_shape=input_x.shape[1:])
        return self.model(input_x, training=False)
    
    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 1e-5):
        """Compile model with loss and metrics."""
        class_names = get_class_names(self.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr,
                weight_decay=weight_decay
            ),
            loss=MaskedFocalLoss(num_classes=self.num_classes),
            metrics=[
                MaskedClassAccuracy(
                    class_idx=i,
                    class_name=name,
                    num_classes=self.num_classes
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
        """Train model with callbacks."""
        if fit_seed is not None:
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)
        
        if self.model is None:
            self.model = self._build_model(train_x.shape[1:])
        
        self._compile_model(initial_lr=initial_lr, weight_decay=weight_decay)
        
        validation_arg = (
            (val_x, val_y) if not (val_x is None or val_y is None) else None
        )
        
        callbacks_list = list(callbacks)
        if checkpoint_path is not None:
            callbacks_list.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path,
                    save_best_only=True,
                    monitor='val_loss'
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
        """Convert and save model to TFLite format."""
        if self.model is None:
            raise ValueError("Model not built. Train or load a model first.")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()
        
        tflite_path = Path(tflite_path)
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Converted model to TFLite and saved to {tflite_path}")