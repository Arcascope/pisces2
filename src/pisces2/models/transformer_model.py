from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import ClassVar, List, Tuple
import numpy as np
import keras
from keras import layers
import tensorflow as tf

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2.models.regularizers import TotalVariationRegularizer


class SinusoidalPositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding from 'Attention Is All You Need'.

    Creates fixed positional encodings using sine and cosine functions
    at different frequencies. Each position gets a unique encoding vector.
    """

    def __init__(self, max_len: int = 2048, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len

    def build(self, input_shape):
        hidden_dim = input_shape[-1]

        # Create position indices: (max_len, 1)
        positions = np.arange(self.max_len)[:, np.newaxis]

        # Create dimension indices for the encoding formula
        dims = np.arange(hidden_dim)[np.newaxis, :]

        # Compute angles: pos / 10000^(2i/d)
        angles = positions / np.power(10000.0, (2 * (dims // 2)) / hidden_dim)

        # Apply sin to even indices, cos to odd indices
        encodings = np.zeros((self.max_len, hidden_dim), dtype=np.float32)
        encodings[:, 0::2] = np.sin(angles[:, 0::2])
        encodings[:, 1::2] = np.cos(angles[:, 1::2])

        # Store as non-trainable weight
        self.encodings = self.add_weight(
            name="positional_encodings",
            shape=(self.max_len, hidden_dim),
            initializer=keras.initializers.Constant(encodings),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.encodings[:seq_len, :]

    def get_config(self):
        config = super().get_config()
        config.update({"max_len": self.max_len})
        return config


class ConvolutionalPositionalEncoding(layers.Layer):
    """Convolutional positional encoding for temporal data.

    Uses a depthwise 1D convolution to inject local temporal context,
    acting as a learned positional encoding that captures relative
    position through local receptive fields. Inspired by CvT and Conformer.
    """

    def __init__(self, kernel_size: int = 7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size

    def build(self, input_shape):
        hidden_dim = input_shape[-1]
        self.conv = layers.Conv1D(
            filters=hidden_dim,
            kernel_size=self.kernel_size,
            padding="same",
            groups=hidden_dim,
        )
        super().build(input_shape)

    def call(self, x):
        return x + self.conv(x)

    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config


class LocalMultiHeadAttention(layers.Layer):
    """Multi-head attention with a local window constraint.

    Only attends to positions within `window_size` of the query position.
    This captures local patterns efficiently.
    """

    def __init__(
        self, num_heads: int, key_dim: int, window_size: int = 64, dropout: float = 0.0, **kwargs
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.window_size = window_size
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=self.dropout_rate,
        )
        super().build(input_shape)

    def call(self, x, training=None):
        seq_len = tf.shape(x)[1]

        # Create local attention mask: True where attention is allowed
        # Shape: (seq_len, seq_len)
        positions = tf.range(seq_len)
        query_pos = positions[:, tf.newaxis]  # (seq_len, 1)
        key_pos = positions[tf.newaxis, :]  # (1, seq_len)

        # Allow attention within window_size of query position
        distance = tf.abs(query_pos - key_pos)
        attention_mask = distance <= self.window_size

        # MHA expects mask shape (batch, heads, query_len, key_len) or broadcastable
        # We use (1, 1, seq_len, seq_len) for broadcasting
        attention_mask = tf.cast(attention_mask, tf.bool)
        attention_mask = attention_mask[tf.newaxis, tf.newaxis, :, :]

        return self.mha(x, x, attention_mask=attention_mask, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "window_size": self.window_size,
            "dropout": self.dropout_rate,
        })
        return config


class BidirectionalMultiHeadAttention(layers.Layer):
    """Bidirectional multi-head attention using causal masking.

    Uses num_heads per direction (2x total), so the attention capacity is
    doubled compared to a standard MHA with the same num_heads. Forward
    heads use a causal mask (past/current only), backward heads use a
    reverse-causal mask (future/current only). Outputs are concatenated
    along the feature axis and projected back to the input dimension,
    so the merge projection has access to both directions separately.

    Analogous to Bidirectional(LSTM(..., merge_mode='concat')) but for
    attention. Can optionally be combined with a local window constraint.
    """

    def __init__(
        self,
        num_heads: int,
        key_dim: int,
        window_size: int | None = None,
        dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.window_size = window_size
        self.dropout_rate = dropout

    def build(self, input_shape):
        hidden_dim = input_shape[-1]
        self.forward_mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=self.dropout_rate,
        )
        self.backward_mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=self.dropout_rate,
        )
        # Linear projection from concat(forward, backward) back to hidden_dim.
        # This layer sees both directions as separate features before mixing.
        self.merge_projection = layers.Dense(hidden_dim, use_bias=False)
        super().build(input_shape)

    def _make_masks(self, seq_len):
        positions = tf.range(seq_len)
        query_pos = positions[:, tf.newaxis]  # (seq_len, 1)
        key_pos = positions[tf.newaxis, :]  # (1, seq_len)

        # Forward (causal): attend to positions <= current
        forward_mask = key_pos <= query_pos
        # Backward (reverse-causal): attend to positions >= current
        backward_mask = key_pos >= query_pos

        if self.window_size is not None:
            distance = tf.abs(query_pos - key_pos)
            window_mask = distance <= self.window_size
            forward_mask = forward_mask & window_mask
            backward_mask = backward_mask & window_mask

        # (1, 1, seq_len, seq_len) for broadcasting over batch and heads
        forward_mask = tf.cast(forward_mask, tf.bool)[tf.newaxis, tf.newaxis, :, :]
        backward_mask = tf.cast(backward_mask, tf.bool)[tf.newaxis, tf.newaxis, :, :]

        return forward_mask, backward_mask

    def call(self, x, training=None):
        seq_len = tf.shape(x)[1]
        forward_mask, backward_mask = self._make_masks(seq_len)

        forward_out = self.forward_mha(
            x, x, attention_mask=forward_mask, training=training
        )
        backward_out = self.backward_mha(
            x, x, attention_mask=backward_mask, training=training
        )

        combined = tf.concat([forward_out, backward_out], axis=-1)
        return self.merge_projection(combined)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "window_size": self.window_size,
            "dropout": self.dropout_rate,
        })
        return config


class TransformerBlock(layers.Layer):
    """A single transformer block with pre-norm architecture.

    Structure:
        x -> LayerNorm -> Attention -> Dropout -> Add -> LayerNorm -> FFN -> Dropout -> Add
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        local_window: int | None = None,
        bidirectional: bool = False,
        kernel_regularizer: keras.regularizers.Regularizer | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.ffn_expansion = ffn_expansion
        self.dropout_rate = dropout
        self.local_window = local_window
        self.bidirectional = bidirectional
        self.kernel_regularizer = kernel_regularizer

    def build(self, input_shape):
        key_dim = self.hidden_dim // self.num_heads

        # Attention layer (bidirectional, local, or global)
        if self.bidirectional:
            self.attention = BidirectionalMultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=key_dim,
                window_size=self.local_window,  # None means no window constraint
                dropout=self.dropout_rate,
            )
        elif self.local_window is not None:
            self.attention = LocalMultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=key_dim,
                window_size=self.local_window,
                dropout=self.dropout_rate,
            )
        else:
            self.attention = layers.MultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=key_dim,
                dropout=self.dropout_rate,
            )

        # Layer norms
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

        # Feed-forward network
        self.ffn = keras.Sequential([
            layers.Dense(
                self.hidden_dim * self.ffn_expansion,
                activation="gelu",
                kernel_regularizer=self.kernel_regularizer,
            ),
            layers.Dropout(self.dropout_rate),
            layers.Dense(
                self.hidden_dim,
                kernel_regularizer=self.kernel_regularizer,
            ),
            layers.Dropout(self.dropout_rate),
        ])

        # Dropout for residual connections
        self.dropout1 = layers.Dropout(self.dropout_rate)
        self.dropout2 = layers.Dropout(self.dropout_rate)

        super().build(input_shape)

    def call(self, x, training=None):
        # Pre-norm attention block
        normed = self.norm1(x)
        if self.bidirectional or self.local_window is not None:
            attn_output = self.attention(normed, training=training)
        else:
            attn_output = self.attention(normed, normed, training=training)
        x = x + self.dropout1(attn_output, training=training)

        # Pre-norm FFN block
        normed = self.norm2(x)
        ffn_output = self.ffn(normed, training=training)
        x = x + self.dropout2(ffn_output, training=training)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "ffn_expansion": self.ffn_expansion,
            "dropout": self.dropout_rate,
            "local_window": self.local_window,
            "bidirectional": self.bidirectional,
            "kernel_regularizer": keras.utils.serialize_keras_object(
                self.kernel_regularizer
            ),
        })
        return config


@dataclass
class TransformerModelConfig(ModelConfig):
    """Configuration for TransformerModel.

    Attributes:
        num_classes: Number of output classes (2, 3, or 4)
        hidden_dim: Dimension of transformer hidden states
        num_heads: Number of attention heads (hidden_dim must be divisible by this)
        num_local_layers: Number of local attention transformer blocks
        num_global_layers: Number of global attention transformer blocks
        local_window: Window size for local attention (timesteps on each side)
        ffn_expansion: Expansion factor for feed-forward network (typically 4)
        dropout: Dropout rate
        x_length: Input sequence length
        y_length: Output sequence length
        returns_logits: Whether model outputs logits (True) or probabilities (False)
    """

    dim_per_head: int = 16
    num_heads: int = 4
    num_local_layers: int = 1
    num_global_layers: int = 1
    local_window: int = 32
    ffn_expansion: int = 4
    dropout: float = 0.1
    l1reg: float = 1e-3
    l2reg: float = 1e-4
    tvreg: float = 0.0
    fftreg: float = 0.0
    warmup_epochs: int = 10
    bidirectional: bool = False
    pos_encoding: str = "conv"  # "conv", "sinusoidal", or "none"
    pos_encoding_kernel: int = 7
    regularizer: str = "l1l2"
    final_regularizer: str = "l1l2"
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True

    @property
    def hidden_dim(self) -> int:
        return self.dim_per_head * self.num_heads

    def __post_init__(self):
        pass

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file."""
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "TransformerModelConfig":
        """Create config from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "TransformerModelConfig":
        """Deserialize from JSON file."""
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self):
        return TransformerModel(config=self)


class TransformerModel(CVKerasWrapper):
    """Transformer model for time series classification.

    Architecture:
        1. Input projection to hidden_dim
        2. Sinusoidal positional encoding
        3. Local transformer blocks (windowed attention for local patterns)
        4. Global transformer blocks (full attention for long-range dependencies)
        5. Output projection to num_classes
        6. Optional time downsampling

    This mirrors the LocalGlobalLSTM philosophy: local processing captures
    short-term patterns, global processing captures long-range dependencies.
    """

    config_class: ClassVar = TransformerModelConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: TransformerModelConfig):
        super().__init__(config)
        self.config = config

        self.hidden_dim = config.hidden_dim
        self.num_heads = config.num_heads
        self.num_local_layers = config.num_local_layers
        self.num_global_layers = config.num_global_layers
        self.local_window = config.local_window
        self.ffn_expansion = config.ffn_expansion
        self.dropout_rate = config.dropout
        self.num_classes = config.num_classes
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.time_downsample_rate = config.x_length // config.y_length

        if self.x_length != self.y_length * self.time_downsample_rate:
            raise ValueError(
                f"{type(self).__name__} requires `x_length` ({self.x_length}) to be an "
                f"integer multiple of `y_length` ({self.y_length})"
            )

        self._deep_regularizer = self._get_regularizer(config.regularizer)
        self._final_regularizer = self._get_regularizer(config.final_regularizer)

        self.model: keras.Model | None = None

    def _get_regularizer(
        self, regularizer_name: str
    ) -> keras.regularizers.Regularizer | None:
        """Return a regularizer instance from the config name and parameters."""
        if regularizer_name == "l1":
            return keras.regularizers.L1(self.config.l1reg)
        elif regularizer_name == "l1l2":
            return keras.regularizers.L1L2(l1=self.config.l1reg, l2=self.config.l2reg)
        elif regularizer_name == "tv":
            return TotalVariationRegularizer(
                l1=self.config.l1reg,
                l2=self.config.l2reg,
                tv=self.config.tvreg,
            )
        return None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the transformer model.

        Args:
            input_shape: Shape of input (time_steps, features) without batch

        Returns:
            Compiled Keras model
        """
        inputs = keras.Input(shape=input_shape, name="input")

        # Input projection to hidden_dim
        x = layers.Dense(
            self.hidden_dim,
            kernel_regularizer=self._deep_regularizer,
            name="input_projection",
        )(inputs)

        # Positional encoding
        if self.config.pos_encoding == "conv":
            x = ConvolutionalPositionalEncoding(
                kernel_size=self.config.pos_encoding_kernel,
                name="conv_pos_encoding",
            )(x)
        elif self.config.pos_encoding == "sinusoidal":
            x = SinusoidalPositionalEncoding(max_len=self.x_length, name="pos_encoding")(x)

        # Initial dropout
        x = layers.Dropout(self.dropout_rate, name="input_dropout")(x)

        # Local transformer blocks (windowed attention)
        for i in range(self.num_local_layers):
            x = TransformerBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                ffn_expansion=self.ffn_expansion,
                dropout=self.dropout_rate,
                local_window=self.local_window,
                bidirectional=self.config.bidirectional,
                kernel_regularizer=self._deep_regularizer,
                name=f"local_transformer_{i}",
            )(x)

        # Global transformer blocks (full attention)
        for i in range(self.num_global_layers):
            x = TransformerBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                ffn_expansion=self.ffn_expansion,
                dropout=self.dropout_rate,
                local_window=None,  # Full attention
                bidirectional=self.config.bidirectional,
                kernel_regularizer=self._deep_regularizer,
                name=f"global_transformer_{i}",
            )(x)

        # Final layer norm (common in pre-norm transformers)
        x = layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x)

        # Output projection
        x = layers.Dense(
            self.num_classes,
            kernel_regularizer=self._final_regularizer,
            name="classifier",
        )(x)

        # Time downsampling if needed
        if self.time_downsample_rate > 1:
            x = layers.MaxPool1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="time_downsample",
            )(x)

        return keras.Model(inputs=inputs, outputs=x, name="TransformerModel")

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data."""
        if self.model is None:
            self.model = self._build_model(input_shape=input_x.shape[1:])
        return self.model(input_x, training=False)

    def returns_logits(self) -> bool:
        return self.config.returns_logits

    def _get_sleep_class_names(self):
        if self.num_classes == 2:
            return ["wake", "sleep"]
        elif self.num_classes == 3:
            return ["wake", "nrem", "rem"]
        elif self.num_classes == 4:
            return ["wake", "light", "deep", "rem"]
        else:
            raise ValueError(f"Unsupported number of classes: {self.num_classes}")

    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 0.0):
        """Compile the model with loss and metrics."""
        class_names = self._get_sleep_class_names()
        self.model.compile(
            optimizer=keras.optimizers.Adam(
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
            val_x: Validation input data (optional)
            val_y: Validation labels (optional)
            initial_lr: Initial learning rate
            weight_decay: Weight decay for AdamW
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
            checkpoint_path: Path to save best model checkpoint
            train_verbose: Verbosity level for training
            fit_seed: Optional seed for reproducibility

        Returns:
            Training history from model.fit()
        """
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            # Disable XLA to avoid conflicts with deterministic ops on GPU
            tf.config.optimizer.set_jit(False)
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)

        # Build model if not already built
        if self.model is None:
            input_shape = train_x.shape[1:]
            self.model = self._build_model(input_shape)

        # Compile with loss and metrics
        self._compile_model(initial_lr=initial_lr, weight_decay=weight_decay)

        validation_arg = (
            (val_x, val_y) if not (val_x is None or val_y is None) else None
        )

        callbacks_list = list(callbacks)

        # Linear warmup: ramp from initial_lr/20 to initial_lr over warmup_epochs
        warmup_epochs = self.config.warmup_epochs
        if warmup_epochs > 0:
            warmup_start_lr = initial_lr / 20.0

            def warmup_scheduler(epoch: int, lr: float) -> float:
                if epoch < warmup_epochs:
                    return warmup_start_lr + (initial_lr - warmup_start_lr) * (
                        epoch / warmup_epochs
                    )
                return lr

            callbacks_list.append(
                keras.callbacks.LearningRateScheduler(warmup_scheduler, verbose=0)
            )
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
            validation_data=validation_arg,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=train_verbose,
            callbacks=callbacks_list,
        )

        if checkpoint_path is not None:
            self.model.load_weights(filepath=checkpoint_path)

        return history
