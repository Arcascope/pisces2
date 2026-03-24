"""
Spectral UNet-Transformer: Sleep stage classifier

Architecture: 2D Spectral encoder + Temporal U-Net with Transformer blocks.

Input:  (B, T, F) spectrogram → Output: (B, T, C) logits
- T = number of 30-second epochs (variable, padded per batch)
- F = frequency bins (e.g., 97 for 0-3 Hz from 32 Hz accel, NFFT=1024)
- C = number of sleep stage classes {2, 3, 4}

Key features:
- 2D Conv over spectrograms (treats as time-frequency images)
- Multi-scale temporal U-Net (captures patterns from 30s to 4min+)
- Transformer blocks at each scale (local/global attention)
- Skip connections for fine-grained detail preservation
- Optional bidirectional causal attention
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import ClassVar, List, Tuple, Optional
import numpy as np
import keras
from keras import layers
import tensorflow as tf
from sklearn.pipeline import Pipeline

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2.models.conv_models import ConvBlock, ReshapeMaxPool1D
from pisces2.models.regularizers import TotalVariationRegularizer
from pisces2.models.transformer_model import (
    TransformerBlock,
    ConvolutionalPositionalEncoding,
)


@keras.saving.register_keras_serializable(package="pisces2")
class SpectralEncoder(layers.Layer):
    """2D conv over spectrogram (time × frequency) → temporal features.

    Treats spectrogram as 2D image and applies Conv2D to capture patterns
    across both time and frequency dimensions. Reduces frequency dimension
    while preserving temporal dimension.

    Input:  (B, T, F) → Output: (B, T, d_model)
    """

    def __init__(
        self,
        d_model: int = 128,
        dropout: float = 0.1,
        regularizer: keras.regularizers.Regularizer | None = None,
        use_se: bool = False,
        se_ratio: int = 4,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.d_model = d_model
        self.dropout_rate = dropout
        self.regularizer = regularizer
        self.use_se = use_se
        self.se_ratio = se_ratio

    def build(self, input_shape):
        # Conv2D layers treating spectrogram as 2D image (time, freq)
        # Use ConvBlock pattern from pisces2 for consistency
        # Kernel sizes: (time, freq)

        # Layer 1: (3, 5) kernel - local time-frequency patterns
        self.conv1 = ConvBlock(
            filters=32,
            kernel_size=5,  # Will be expanded to (5, 5) internally
            regularizer=self.regularizer,
            channels_in=False,  # Triggers 1D→2D reshape
            channels_out=True,  # Keeps in 2D
            activation='gelu',
            name=f'{self.name}_conv1'
        )

        # Layer 2: (3, 5) kernel - deeper patterns
        self.conv2 = ConvBlock(
            filters=64,
            kernel_size=5,
            regularizer=self.regularizer,
            channels_in=True,  # Already in 2D
            channels_out=True,
            activation='gelu',
            name=f'{self.name}_conv2'
        )

        # Layer 3: (3, 3) kernel - final encoding
        self.conv3 = ConvBlock(
            filters=self.d_model,
            kernel_size=3,
            regularizer=self.regularizer,
            channels_in=True,
            channels_out=True,
            activation='gelu',
            name=f'{self.name}_conv3'
        )

        # SE channel attention (squeeze-and-excitation)
        if self.use_se:
            bottleneck = max(self.d_model // self.se_ratio, 4)
            self.se_squeeze = layers.Dense(
                bottleneck, activation='gelu',
                name=f'{self.name}_se_squeeze'
            )
            self.se_excite = layers.Dense(
                self.d_model, activation='sigmoid',
                name=f'{self.name}_se_excite'
            )

        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        self.dropout = layers.Dropout(self.dropout_rate, name=f'{self.name}_dropout')
        super().build(input_shape)

    def call(self, x, training=False):
        # x: (B, T, F)

        # ConvBlocks will handle reshaping:
        # conv1 with channels_in=False does: (B, T, F) → (B, T, F, 1) → Conv2D → (B, T, F', 32)
        x = self.conv1(x, training=training)  # (B, T, F, 32)
        x = self.conv2(x, training=training)  # (B, T, F, 64)
        x = self.conv3(x, training=training)  # (B, T, F, d_model)

        # Pool over frequency: (B, T, F, d_model) → (B, T, d_model)
        x = tf.reduce_mean(x, axis=2)  # Average over frequency dimension

        # SE channel attention: re-weight channels based on global context
        if self.use_se:
            se = keras.ops.mean(x, axis=1, keepdims=True)  # (B, 1, d_model)
            se = self.se_squeeze(se)   # (B, 1, bottleneck)
            se = self.se_excite(se)    # (B, 1, d_model) — sigmoid gate
            x = x * se                # channel-wise re-weighting

        # Normalize and dropout
        x = self.norm(x)
        x = self.dropout(x, training=training)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'dropout': self.dropout_rate,
            'regularizer': keras.utils.serialize_keras_object(self.regularizer),
            'use_se': self.use_se,
            'se_ratio': self.se_ratio,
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
class TemporalDownsample(layers.Layer):
    """Stride-2 1D conv over time: (B, T, D) → (B, T//2, D')."""

    def __init__(
        self,
        d_out: int,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.d_out = d_out
        self.regularizer = regularizer

    def build(self, input_shape):
        self.conv = layers.Conv1D(
            self.d_out,
            kernel_size=3,
            strides=2,
            padding='same',
            kernel_regularizer=self.regularizer,
            name=f'{self.name}_conv'
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        self.act = layers.Activation('gelu', name=f'{self.name}_gelu')
        super().build(input_shape)

    def call(self, x, training=False):
        x = self.conv(x)
        x = self.norm(x, training=training)
        x = self.act(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_out': self.d_out,
            'regularizer': keras.utils.serialize_keras_object(self.regularizer),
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
class TemporalUpsample(layers.Layer):
    """Stride-2 transposed conv: (B, T, D) → (B, 2T, D')."""

    def __init__(
        self,
        d_out: int,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.d_out = d_out
        self.regularizer = regularizer

    def build(self, input_shape):
        self.conv = layers.Conv1DTranspose(
            self.d_out,
            kernel_size=4,
            strides=2,
            padding='same',
            kernel_regularizer=self.regularizer,
            name=f'{self.name}_conv'
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        self.act = layers.Activation('gelu', name=f'{self.name}_gelu')
        super().build(input_shape)

    def call(self, x, training=False):
        x = self.conv(x)
        x = self.norm(x, training=training)
        x = self.act(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_out': self.d_out,
            'regularizer': keras.utils.serialize_keras_object(self.regularizer),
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
class TemporalUNet(layers.Layer):
    """Multi-scale temporal U-Net with Transformer blocks.

    Encoder progressively downsamples (30s → 60s → 2min → 4min),
    processing at multiple temporal resolutions with transformer attention.
    Decoder upsamples back with skip connections.

    Args:
        d_model: Base model dimension
        n_levels: Number of U-Net levels (default 4)
        layers_per_level: Transformer blocks per level (default 2)
        num_heads: Attention heads per transformer
        ffn_expansion: FFN expansion factor
        dropout: Dropout rate
        bidirectional: Use bidirectional causal attention
        local_window: Optional local attention window size
        regularizer: Kernel regularizer
    """

    def __init__(
        self,
        d_model: int = 128,
        n_levels: int = 4,
        layers_per_level: int = 2,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        bidirectional: bool = False,
        local_window: int | None = None,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.d_model = d_model
        self.n_levels = n_levels
        self.layers_per_level = layers_per_level
        self.num_heads = num_heads
        self.ffn_expansion = ffn_expansion
        self.dropout_rate = dropout
        self.bidirectional = bidirectional
        self.local_window = local_window
        self.regularizer = regularizer

        # Dimension progression: cap growth to keep params reasonable
        # [128, 256, 512, 512] for n_levels=4
        self.dims = [d_model * (2 ** min(i, 2)) for i in range(n_levels)]

    def build(self, input_shape):
        # Encoder path
        self.enc_pos_encodings = []
        self.enc_transformers = []
        self.downsamples = []

        for i in range(self.n_levels):
            # Positional encoding (convolutional)
            self.enc_pos_encodings.append(
                ConvolutionalPositionalEncoding(
                    kernel_size=7,
                    name=f'{self.name}_enc_pos_{i}'
                )
            )

            # Transformer stack
            enc_layers = []
            for j in range(self.layers_per_level):
                enc_layers.append(
                    TransformerBlock(
                        hidden_dim=self.dims[i],
                        num_heads=self.num_heads,
                        ffn_expansion=self.ffn_expansion,
                        dropout=self.dropout_rate,
                        bidirectional=self.bidirectional,
                        local_window=self.local_window,
                        kernel_regularizer=self.regularizer,
                        name=f'{self.name}_enc_tf_{i}_{j}'
                    )
                )
            self.enc_transformers.append(enc_layers)

            # Downsample (except last level)
            if i < self.n_levels - 1:
                self.downsamples.append(
                    TemporalDownsample(
                        d_out=self.dims[i + 1],
                        regularizer=self.regularizer,
                        name=f'{self.name}_downsample_{i}'
                    )
                )

        # Decoder path
        self.upsamples = []
        self.skip_projs = []
        self.dec_pos_encodings = []
        self.dec_transformers = []

        for i in range(self.n_levels - 2, -1, -1):
            # Upsample
            self.upsamples.append(
                TemporalUpsample(
                    d_out=self.dims[i],
                    regularizer=self.regularizer,
                    name=f'{self.name}_upsample_{i}'
                )
            )

            # Skip connection projection (concat → project)
            self.skip_projs.append(
                keras.Sequential([
                    layers.Dense(
                        self.dims[i],
                        activation='gelu',
                        kernel_regularizer=self.regularizer,
                        name=f'{self.name}_skip_dense_{i}'
                    ),
                    layers.LayerNormalization(
                        epsilon=1e-6,
                        name=f'{self.name}_skip_norm_{i}'
                    ),
                ], name=f'{self.name}_skip_proj_{i}')
            )

            # Positional encoding
            self.dec_pos_encodings.append(
                ConvolutionalPositionalEncoding(
                    kernel_size=7,
                    name=f'{self.name}_dec_pos_{i}'
                )
            )

            # Transformer stack
            dec_layers = []
            for j in range(self.layers_per_level):
                dec_layers.append(
                    TransformerBlock(
                        hidden_dim=self.dims[i],
                        num_heads=self.num_heads,
                        ffn_expansion=self.ffn_expansion,
                        dropout=self.dropout_rate,
                        bidirectional=self.bidirectional,
                        local_window=self.local_window,
                        kernel_regularizer=self.regularizer,
                        name=f'{self.name}_dec_tf_{i}_{j}'
                    )
                )
            self.dec_transformers.append(dec_layers)

        super().build(input_shape)

    def call(self, x, training=False):
        # Encoder path
        skips = []

        for i in range(self.n_levels):
            # Positional encoding
            x = self.enc_pos_encodings[i](x)

            # Transformer blocks
            for tf_layer in self.enc_transformers[i]:
                x = tf_layer(x, training=training)

            # Save skip connection and downsample (except last level)
            if i < self.n_levels - 1:
                skips.append(x)
                x = self.downsamples[i](x, training=training)

        # Decoder path
        for i, level in enumerate(range(self.n_levels - 2, -1, -1)):
            # Upsample
            x = self.upsamples[i](x, training=training)

            # Get skip connection
            skip = skips[level]

            # Handle potential length mismatch from striding
            min_t = tf.minimum(tf.shape(x)[1], tf.shape(skip)[1])
            x = x[:, :min_t, :]
            skip = skip[:, :min_t, :]

            # Concatenate and project
            x = tf.concat([x, skip], axis=-1)
            x = self.skip_projs[i](x, training=training)

            # Positional encoding
            x = self.dec_pos_encodings[i](x)

            # Transformer blocks
            for tf_layer in self.dec_transformers[i]:
                x = tf_layer(x, training=training)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'n_levels': self.n_levels,
            'layers_per_level': self.layers_per_level,
            'num_heads': self.num_heads,
            'ffn_expansion': self.ffn_expansion,
            'dropout': self.dropout_rate,
            'bidirectional': self.bidirectional,
            'local_window': self.local_window,
            'regularizer': keras.utils.serialize_keras_object(self.regularizer),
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
class SpectralUNetTransformerConfig(ModelConfig):
    """Configuration for Spectral U-Net Transformer architecture.

    Attributes:
        num_classes: Number of output classes (2, 3, or 4)
        d_model: Base hidden dimension for transformer
        n_levels: Number of U-Net resolution levels (default 4)
        layers_per_level: Transformer blocks at each U-Net level
        num_heads: Number of attention heads
        ffn_expansion: FFN expansion factor (typically 4)
        dropout: Dropout rate
        bidirectional: Use bidirectional causal attention
        local_window: Optional local attention window (None = global)
        regularizer: Regularizer type for encoder/decoder ("l1", "l1l2", "tv")
        final_regularizer: Regularizer type for output layer ("l1", "l1l2", "tv")
        l1reg: L1 regularization strength
        l2reg: L2 regularization strength
        tvreg: Total variation regularization strength
        x_length: Input sequence length
        y_length: Output sequence length
        returns_logits: Whether to return logits or softmax probabilities
    """

    d_model: int = 128
    n_levels: int = 4
    layers_per_level: int = 2
    num_heads: int = 4
    ffn_expansion: int = 4
    dropout: float = 0.1
    bidirectional: bool = False
    local_window: int | None = None
    regularizer: str = "l1l2"
    final_regularizer: str = "l1l2"
    l1reg: float = 1e-4
    l2reg: float = 1e-4
    tvreg: float = 0.0
    focal_alpha: Optional[list] = None
    global_residual: bool = False
    use_se_attention: bool = False
    se_ratio: int = 4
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
    def from_dict(cls, data: dict) -> "SpectralUNetTransformerConfig":
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "SpectralUNetTransformerConfig":
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self):
        return SpectralUNetTransformerModel(config=self)


class SpectralUNetTransformerModel(CVKerasWrapper):
    """Spectral U-Net Transformer for sleep stage classification.

    This architecture combines:
    1. 2D Spectral encoding: Conv2D over time-frequency spectrogram images
    2. Multi-scale temporal U-Net: Captures patterns at multiple time scales
    3. Transformer attention: Local/global or bidirectional causal
    4. Skip connections: Preserves fine-grained temporal detail

    Architecture progression:
    - Spectrogram (B, T, F) → 2D Conv encoder → (B, T, d_model)
    - Temporal U-Net with transformers → (B, T, d_model)
    - Output projection → (B, T, num_classes)

    Multi-scale temporal levels (with 30s base):
    - Level 0: 30s   (original resolution)
    - Level 1: 60s   (stride 2)
    - Level 2: 2min  (stride 4 cumulative)
    - Level 3: 4min  (stride 8 cumulative)
    """

    config_class: ClassVar = SpectralUNetTransformerConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: SpectralUNetTransformerConfig):
        super().__init__(config)
        self.config: SpectralUNetTransformerConfig = config
        self.num_classes = config.num_classes
        self.d_model = config.d_model
        self.n_levels = config.n_levels
        self.layers_per_level = config.layers_per_level
        self.num_heads = config.num_heads
        self.ffn_expansion = config.ffn_expansion
        self.dropout = config.dropout
        self.bidirectional = config.bidirectional
        self.local_window = config.local_window
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.softmax_output = not config.returns_logits

        # Regularizers
        self._deep_regularizer = self._get_regularizer(config.regularizer)
        self._final_regularizer = self._get_regularizer(config.final_regularizer)

        # Model (built lazily)
        self.model: keras.Model | None = None

    def _get_regularizer(
        self, regularizer_name: str
    ) -> keras.regularizers.Regularizer | None:
        """Return a regularizer instance from the config name and parameters."""
        if regularizer_name == "l1":
            return keras.regularizers.L1(self.config.l1reg)
        elif regularizer_name == "l1l2":
            return keras.regularizers.L1L2(
                l1=self.config.l1reg,
                l2=self.config.l2reg
            )
        elif regularizer_name == "tv":
            return TotalVariationRegularizer(
                l1=self.config.l1reg,
                l2=self.config.l2reg,
                tv=self.config.tvreg,
            )
        return None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build Spectral U-Net Transformer model.

        Args:
            input_shape: (time_steps, freq_bins) for spectrogram input

        Returns:
            Keras functional model
        """
        inputs = keras.Input(shape=input_shape, name='input')

        # Spectral encoder: (B, T, F) → (B, T, d_model)
        encoder_out = SpectralEncoder(
            d_model=self.d_model,
            dropout=self.dropout,
            regularizer=self._deep_regularizer,
            use_se=self.config.use_se_attention,
            se_ratio=self.config.se_ratio,
            name='spectral_encoder'
        )(inputs)

        # Temporal U-Net with transformers
        x = TemporalUNet(
            d_model=self.d_model,
            n_levels=self.n_levels,
            layers_per_level=self.layers_per_level,
            num_heads=self.num_heads,
            ffn_expansion=self.ffn_expansion,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
            local_window=self.local_window,
            regularizer=self._deep_regularizer,
            name='temporal_unet'
        )(encoder_out)

        # Global residual: preserve CNN features through the U-Net
        if self.config.global_residual:
            x = layers.Add(name='global_residual')([x, encoder_out])

        # Final layer norm
        x = layers.LayerNormalization(epsilon=1e-6, name='final_norm')(x)

        # Output projection
        x = layers.Dense(
            self.num_classes,
            kernel_regularizer=self._final_regularizer,
            name='output_projection'
        )(x)

        # Optional time downsampling
        if self.x_length != self.y_length:
            downsample_rate = self.x_length // self.y_length
            if self.x_length == self.y_length * downsample_rate:
                x = ReshapeMaxPool1D(
                    pool_size=downsample_rate,
                    name='output_downsample'
                )(x)

        # Output activation
        if self.softmax_output:
            x = layers.Softmax(name='softmax')(x)

        return keras.Model(inputs=inputs, outputs=x, name='SpectralUNetTransformer')

    def returns_logits(self) -> bool:
        return not self.softmax_output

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
            loss=MaskedFocalLoss(
                num_classes=self.num_classes,
                focal_alpha=self.config.focal_alpha
                ),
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
