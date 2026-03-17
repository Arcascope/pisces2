"""
MAST: Multi-scale Attention Sleep Transformer

A hybrid convolutional-transformer U-Net for sleep stage classification (Wake, NREM, REM).
Alternates Conv1D and self-attention blocks across multiple temporal scales:

1. Spectral encoder: Conv1D over spectrogram → (B, T, d_model)
2. Multi-scale temporal blocks: Alternating Conv1D and Transformer at each resolution
3. U-Net structure: Encoder → bottleneck → decoder with skip connections
4. Output projection: Dense layer to class logits

Input:  (B, T, F) spectrogram (T = time steps, F = frequency bins)
Output: (B, T, num_classes) class logits
"""

import numpy as np
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import ClassVar, List, Tuple
import keras
from keras import layers
import tensorflow as tf

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_keras_wrapper import CVKerasWrapper


# ============================================================================
# Configurable Blocks
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTConvBlock1D(layers.Layer):
    """Configurable 1D convolution block with optional downsampling."""

    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        stride: int = 1,
        dropout: float = 0.0,
        activation: str = "gelu",
        dilation_rate: int = 1,
        name: str = None,
    ):
        super().__init__(name=name)
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.dropout_rate = dropout
        self.activation_name = activation
        self.dilation_rate = dilation_rate

    def build(self, input_shape):
        self.conv = layers.Conv1D(
            self.filters,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding='same',
            dilation_rate=self.dilation_rate,
            activation=self.activation_name,
            name=f'{self.name}_conv'
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        if self.dropout_rate > 0:
            self.dropout = layers.Dropout(self.dropout_rate, name=f'{self.name}_dropout')
        else:
            self.dropout = None
        super().build(input_shape)

    def call(self, x, training=False):
        x = self.conv(x)
        x = self.norm(x, training=training)
        if self.dropout is not None:
            x = self.dropout(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'stride': self.stride,
            'dropout': self.dropout_rate,
            'activation': self.activation_name,
            'dilation_rate': self.dilation_rate,
        })
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class MASTTransformerBlock(layers.Layer):
    """Multi-head self-attention with FFN."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        name: str = None,
    ):
        super().__init__(name=name)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.ffn_expansion = ffn_expansion
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.attention = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.hidden_dim // self.num_heads,
            dropout=self.dropout_rate,
            name=f'{self.name}_mha'
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm1')

        ffn_dim = self.hidden_dim * self.ffn_expansion
        self.ffn = keras.Sequential([
            layers.Dense(ffn_dim, activation='gelu', name=f'{self.name}_dense1'),
            layers.Dropout(self.dropout_rate, name=f'{self.name}_dropout1'),
            layers.Dense(self.hidden_dim, name=f'{self.name}_dense2'),
            layers.Dropout(self.dropout_rate, name=f'{self.name}_dropout2'),
        ], name=f'{self.name}_ffn')
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm2')
        super().build(input_shape)

    def call(self, x, training=False):
        # Self-attention
        attn_out = self.attention(x, x, training=training)
        x = self.norm1(x + attn_out, training=training)

        # FFN
        ffn_out = self.ffn(x, training=training)
        x = self.norm2(x + ffn_out, training=training)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'hidden_dim': self.hidden_dim,
            'num_heads': self.num_heads,
            'ffn_expansion': self.ffn_expansion,
            'dropout': self.dropout_rate,
        })
        return config


# ============================================================================
# Squeeze-and-Excitation Channel Attention
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTSEBlock(layers.Layer):
    """Squeeze-and-Excitation block: recalibrates channel-wise features."""

    def __init__(self, reduction: int = 4, name: str = None):
        super().__init__(name=name)
        self.reduction = reduction

    def build(self, input_shape):
        c = input_shape[-1]
        self.fc1 = layers.Dense(max(c // self.reduction, 4), activation='relu', name=f'{self.name}_fc1')
        self.fc2 = layers.Dense(c, activation='sigmoid', name=f'{self.name}_fc2')
        super().build(input_shape)

    def call(self, x, training=False):
        # Global avg pool over time: (B, T, C) → (B, C)
        gap = tf.reduce_mean(x, axis=1, keepdims=True)  # (B, 1, C)
        h = self.fc1(gap)
        h = self.fc2(h)  # (B, 1, C)
        return x * h

    def get_config(self):
        config = super().get_config()
        config.update({'reduction': self.reduction})
        return config


# ============================================================================
# Sinusoidal Positional Encoding
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTPositionalEncoding(layers.Layer):
    """Add fixed sinusoidal positional encoding to temporal dimension."""

    def __init__(self, max_len: int = 2048, name: str = None):
        super().__init__(name=name)
        self.max_len = max_len

    def call(self, x, training=False):
        T = tf.shape(x)[1]
        d = x.shape[-1] or tf.shape(x)[-1]

        # Build positional encoding on the fly
        positions = tf.cast(tf.range(T), tf.float32)[:, tf.newaxis]  # (T, 1)
        dims = tf.cast(tf.range(d), tf.float32)[tf.newaxis, :]        # (1, d)
        angles = positions / tf.pow(10000.0, (2 * (dims // 2)) / tf.cast(d, tf.float32))
        # Apply sin to even indices, cos to odd indices
        sin_enc = tf.math.sin(angles[:, 0::2])
        cos_enc = tf.math.cos(angles[:, 1::2])
        # Interleave sin and cos
        pe = tf.reshape(
            tf.stack([sin_enc, cos_enc], axis=-1),
            [T, -1]
        )
        pe = pe[:, :d]  # Trim to exact d_model
        return x + pe[tf.newaxis, :, :]  # Broadcast over batch

    def get_config(self):
        config = super().get_config()
        config.update({'max_len': self.max_len})
        return config


# ============================================================================
# Spectral Encoder (Processes 2D Spectrogram)
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTSpectralEncoder(layers.Layer):
    """2D conv over frequency dimension to reduce feature space."""

    def __init__(
        self,
        d_model: int = 64,
        conv_filters: int = 32,
        kernel_size: int = 5,
        dropout: float = 0.1,
        name: str = None,
    ):
        super().__init__(name=name)
        self.d_model = d_model
        self.conv_filters = conv_filters
        self.kernel_size = kernel_size
        self.dropout_rate = dropout

    def build(self, input_shape):
        # Reshape (B, T, F) → (B, T, F, 1)
        # Conv1D over frequency: (F, 1) → (F, conv_filters)
        # Then project to d_model
        self.conv_freq = layers.Conv1D(
            self.conv_filters,
            kernel_size=self.kernel_size,
            padding='same',
            activation='gelu',
            name=f'{self.name}_conv_freq'
        )
        self.proj = layers.Dense(self.d_model, activation='gelu', name=f'{self.name}_proj')
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        self.dropout = layers.Dropout(self.dropout_rate, name=f'{self.name}_dropout')
        super().build(input_shape)

    def call(self, x, training=False):
        # x: (B, T, F)
        # We apply 1D conv over the frequency dimension per time step
        # Transpose to (B, F, T), apply conv1d, transpose back
        B = tf.shape(x)[0]
        T = tf.shape(x)[1]
        F = tf.shape(x)[2]

        # Reshape to (B*T, F)
        x_flat = tf.reshape(x, [B*T, F])

        # Expand dims for Conv1D: (B*T, F) → (B*T, F, 1)
        x_expanded = tf.expand_dims(x_flat, axis=-1)

        # Conv1D over F dimension (now treated as temporal)
        x_conv = self.conv_freq(x_expanded)  # (B*T, F, conv_filters)

        # Global avg pool over F: (B*T, F, conv_filters) → (B*T, conv_filters)
        x_pooled = tf.reduce_mean(x_conv, axis=1)

        # Project to d_model
        x_proj = self.proj(x_pooled)  # (B*T, d_model)

        # Reshape back to (B, T, d_model)
        x_output = tf.reshape(x_proj, [B, T, self.d_model])

        x_output = self.norm(x_output)
        x_output = self.dropout(x_output, training=training)

        return x_output

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'conv_filters': self.conv_filters,
            'kernel_size': self.kernel_size,
            'dropout': self.dropout_rate,
        })
        return config


# ============================================================================
# Multi-Scale Encoder-Decoder with Alternating Blocks
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTMultiScaleBlock(layers.Layer):
    """A single level with alternating conv and transformer blocks."""

    def __init__(
        self,
        d_model: int,
        blocks_per_level: int = 2,
        use_conv_first: bool = True,
        conv_kernel: int = 3,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        conv_dilation: int = 1,
        use_se: bool = False,
        name: str = None,
    ):
        super().__init__(name=name)
        self.d_model = d_model
        self.blocks_per_level = blocks_per_level
        self.use_conv_first = use_conv_first
        self.conv_kernel = conv_kernel
        self.num_heads = num_heads
        self.ffn_expansion = ffn_expansion
        self.dropout_rate = dropout
        self.conv_dilation = conv_dilation
        self.use_se = use_se

    def build(self, input_shape):
        self.blocks = []
        for i in range(self.blocks_per_level):
            use_conv = (self.use_conv_first and i % 2 == 0) or (not self.use_conv_first and i % 2 == 1)

            if use_conv:
                block = MASTConvBlock1D(
                    filters=self.d_model,
                    kernel_size=self.conv_kernel,
                    stride=1,
                    dropout=self.dropout_rate,
                    activation='gelu',
                    dilation_rate=self.conv_dilation,
                    name=f'{self.name}_conv_{i}'
                )
            else:
                block = MASTTransformerBlock(
                    hidden_dim=self.d_model,
                    num_heads=self.num_heads,
                    ffn_expansion=self.ffn_expansion,
                    dropout=self.dropout_rate,
                    name=f'{self.name}_tf_{i}'
                )
            self.blocks.append(block)

        if self.use_se:
            self.se = MASTSEBlock(reduction=4, name=f'{self.name}_se')
        super().build(input_shape)

    def call(self, x, training=False):
        for block in self.blocks:
            x = block(x, training=training)
        if self.use_se:
            x = self.se(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'blocks_per_level': self.blocks_per_level,
            'use_conv_first': self.use_conv_first,
            'conv_kernel': self.conv_kernel,
            'num_heads': self.num_heads,
            'ffn_expansion': self.ffn_expansion,
            'dropout': self.dropout_rate,
            'conv_dilation': self.conv_dilation,
            'use_se': self.use_se,
        })
        return config


# ============================================================================
# Downsampling / Upsampling
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2")
class MASTDownsample(layers.Layer):
    """Stride-2 downsampling."""
    def __init__(self, d_out: int, name: str = None):
        super().__init__(name=name)
        self.d_out = d_out

    def build(self, input_shape):
        self.conv = layers.Conv1D(
            self.d_out,
            kernel_size=3,
            strides=2,
            padding='same',
            activation='gelu',
            name=f'{self.name}_conv'
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        super().build(input_shape)

    def call(self, x, training=False):
        x = self.conv(x)
        x = self.norm(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({'d_out': self.d_out})
        return config


@keras.saving.register_keras_serializable(package="pisces2")
class MASTUpsample(layers.Layer):
    """Stride-2 upsampling."""
    def __init__(self, d_out: int, name: str = None):
        super().__init__(name=name)
        self.d_out = d_out

    def build(self, input_shape):
        self.conv = layers.Conv1DTranspose(
            self.d_out,
            kernel_size=4,
            strides=2,
            padding='same',
            activation='gelu',
            name=f'{self.name}_conv'
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_norm')
        super().build(input_shape)

    def call(self, x, training=False):
        x = self.conv(x)
        x = self.norm(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({'d_out': self.d_out})
        return config


# ============================================================================
# Main Architecture
# ============================================================================

@keras.saving.register_keras_serializable(package="pisces2", name="MASTCore")
class MASTCore(layers.Layer):
    """MAST: Multi-scale Attention Sleep Transformer. U-Net with alternating conv and transformer blocks."""

    def __init__(
        self,
        num_classes: int = 3,
        d_model: int = 64,
        n_levels: int = 3,
        blocks_per_level: int = 2,
        use_conv_first: bool = True,
        conv_kernel: int = 3,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        conv_dilation: int = 1,
        use_pos_encoding: bool = False,
        use_se: bool = False,
        name: str = None,
    ):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_levels = n_levels
        self.blocks_per_level = blocks_per_level
        self.use_conv_first = use_conv_first
        self.conv_kernel = conv_kernel
        self.num_heads = num_heads
        self.ffn_expansion = ffn_expansion
        self.dropout_rate = dropout
        self.conv_dilation = conv_dilation
        self.use_pos_encoding = use_pos_encoding
        self.use_se = use_se

    def build(self, input_shape):
        # Spectral encoder
        self.spectral_encoder = MASTSpectralEncoder(
            d_model=self.d_model,
            conv_filters=32,
            kernel_size=5,
            dropout=self.dropout_rate,
            name=f'{self.name}_spectral_encoder'
        )
        if self.use_pos_encoding:
            self.pos_encoding = MASTPositionalEncoding(name=f'{self.name}_pos_enc')

        # Encoder blocks + downsampling
        self.enc_blocks = []
        self.downsamples = []
        dims = [self.d_model * (2 ** min(i, 1)) for i in range(self.n_levels)]

        for i in range(self.n_levels):
            block = MASTMultiScaleBlock(
                d_model=dims[i],
                blocks_per_level=self.blocks_per_level,
                use_conv_first=self.use_conv_first,
                conv_kernel=self.conv_kernel,
                num_heads=self.num_heads,
                ffn_expansion=self.ffn_expansion,
                dropout=self.dropout_rate,
                conv_dilation=self.conv_dilation,
                use_se=self.use_se,
                name=f'{self.name}_enc_block_{i}'
            )
            self.enc_blocks.append(block)

            if i < self.n_levels - 1:
                down = MASTDownsample(d_out=dims[i+1], name=f'{self.name}_downsample_{i}')
                self.downsamples.append(down)

        # Decoder blocks + upsampling with skip connections
        self.dec_blocks = []
        self.upsamples = []
        self.skip_projs = []

        for i in range(self.n_levels - 2, -1, -1):
            up = MASTUpsample(d_out=dims[i], name=f'{self.name}_upsample_{i}')
            self.upsamples.append(up)

            # Skip connection projection (concat + project)
            skip_proj = keras.Sequential([
                layers.Dense(dims[i], activation='gelu', name=f'{self.name}_skip_dense_{i}'),
                layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_skip_norm_{i}'),
            ], name=f'{self.name}_skip_proj_{i}')
            self.skip_projs.append(skip_proj)

            block = MASTMultiScaleBlock(
                d_model=dims[i],
                blocks_per_level=self.blocks_per_level,
                use_conv_first=self.use_conv_first,
                conv_kernel=self.conv_kernel,
                num_heads=self.num_heads,
                ffn_expansion=self.ffn_expansion,
                dropout=self.dropout_rate,
                conv_dilation=self.conv_dilation,
                use_se=self.use_se,
                name=f'{self.name}_dec_block_{i}'
            )
            self.dec_blocks.append(block)

        # Global context: summarize bottleneck → broadcast back
        self.global_ctx_dense = layers.Dense(dims[0], activation='gelu', name=f'{self.name}_global_ctx')
        self.global_ctx_norm = layers.LayerNormalization(epsilon=1e-6, name=f'{self.name}_global_ctx_norm')

        # Output projection
        self.output_proj = layers.Dense(self.num_classes, name=f'{self.name}_output')

        super().build(input_shape)

    def call(self, x, training=False):
        # Spectral encoder
        x = self.spectral_encoder(x, training=training)
        if self.use_pos_encoding:
            x = self.pos_encoding(x)

        # Encoder path
        skips = []
        for i in range(self.n_levels):
            x = self.enc_blocks[i](x, training=training)
            if i < self.n_levels - 1:
                skips.append(x)
                x = self.downsamples[i](x, training=training)

        # Decoder path
        for i in range(self.n_levels - 1):
            x = self.upsamples[i](x, training=training)
            skip = skips[self.n_levels - 2 - i]

            # Handle length mismatch
            min_t = tf.minimum(tf.shape(x)[1], tf.shape(skip)[1])
            x = x[:, :min_t, :]
            skip = skip[:, :min_t, :]

            # Concatenate and project
            x = tf.concat([x, skip], axis=-1)
            x = self.skip_projs[i](x, training=training)
            x = self.dec_blocks[i](x, training=training)

        # Output
        x = self.output_proj(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_classes': self.num_classes,
            'd_model': self.d_model,
            'n_levels': self.n_levels,
            'blocks_per_level': self.blocks_per_level,
            'use_conv_first': self.use_conv_first,
            'conv_kernel': self.conv_kernel,
            'num_heads': self.num_heads,
            'ffn_expansion': self.ffn_expansion,
            'dropout': self.dropout_rate,
            'conv_dilation': self.conv_dilation,
            'use_pos_encoding': self.use_pos_encoding,
            'use_se': self.use_se,
        })
        return config


# ============================================================================
# Configuration Dataclass
# ============================================================================

@dataclass
class MASTConfig(ModelConfig):
    """Configuration for MAST (Multi-scale Attention Sleep Transformer)."""
    d_model: int = 64
    n_levels: int = 3
    blocks_per_level: int = 2
    use_conv_first: bool = True
    conv_kernel: int = 3
    num_heads: int = 4
    ffn_expansion: int = 4
    dropout: float = 0.1
    l1reg: float = 1e-4
    l2reg: float = 1e-4
    conv_dilation: int = 1
    use_pos_encoding: bool = False
    use_se: bool = False
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN
    returns_logits: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, filepath: str | Path):
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "MASTConfig":
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "MASTConfig":
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self):
        return MASTModel(config=self)


# ============================================================================
# CVKerasWrapper Implementation
# ============================================================================

class MASTModel(CVKerasWrapper):
    """MAST sleep stage classifier.

    Multi-scale Attention Sleep Transformer: U-Net with alternating Conv1D
    and Transformer blocks across multiple temporal scales.

    Architecture:
        Spectrogram (B, T, F)
          → MASTSpectralEncoder       (B, T, d_model)
          → MASTCore                  (B, T, num_classes) logits
    """

    config_class: ClassVar = MASTConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: MASTConfig):
        super().__init__(config)
        self.config: MASTConfig = config
        self.num_classes = config.num_classes
        self.d_model = config.d_model
        self.n_levels = config.n_levels
        self.blocks_per_level = config.blocks_per_level
        self.use_conv_first = config.use_conv_first
        self.conv_kernel = config.conv_kernel
        self.num_heads = config.num_heads
        self.ffn_expansion = config.ffn_expansion
        self.dropout = config.dropout
        self.conv_dilation = config.conv_dilation
        self.use_pos_encoding = config.use_pos_encoding
        self.use_se = config.use_se
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.softmax_output = not config.returns_logits

        self._regularizer = self._get_regularizer(config.l1reg, config.l2reg)
        self.model: keras.Model | None = None

    def _get_regularizer(
        self, l1reg: float, l2reg: float
    ) -> keras.regularizers.Regularizer | None:
        if l1reg > 0 or l2reg > 0:
            return keras.regularizers.L1L2(l1=l1reg, l2=l2reg)
        return None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        inputs = keras.Input(shape=input_shape, name="input")

        x = MASTCore(
            num_classes=self.num_classes,
            d_model=self.d_model,
            n_levels=self.n_levels,
            blocks_per_level=self.blocks_per_level,
            use_conv_first=self.use_conv_first,
            conv_kernel=self.conv_kernel,
            num_heads=self.num_heads,
            ffn_expansion=self.ffn_expansion,
            dropout=self.dropout,
            conv_dilation=self.conv_dilation,
            use_pos_encoding=self.use_pos_encoding,
            use_se=self.use_se,
            name="mast_core",
        )(inputs)

        # Optional temporal downsampling
        if self.x_length != self.y_length:
            downsample_rate = self.x_length // self.y_length
            if self.x_length == self.y_length * downsample_rate:
                from pisces2.models.conv_models import ReshapeMaxPool1D
                x = ReshapeMaxPool1D(pool_size=downsample_rate, name="output_downsample")(x)

        if self.softmax_output:
            x = layers.Softmax(name="softmax")(x)

        return keras.Model(inputs=inputs, outputs=x, name="MAST")

    def returns_logits(self) -> bool:
        return not self.softmax_output

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        if self.model is None:
            self.model = self._build_model(input_shape=input_x.shape[1:])
        return self.model(input_x, training=False)

    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 1e-5):
        class_names = get_class_names(self.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr,
                weight_decay=weight_decay,
            ),
            loss=MaskedFocalLoss(num_classes=self.num_classes),
            metrics=[
                MaskedClassAccuracy(
                    class_idx=i,
                    class_name=name,
                    num_classes=self.num_classes,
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
                    monitor="val_loss",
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
