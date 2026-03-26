"""SpectroTransformer: minimal transformer baseline for sleep staging from spectrograms.

Architecture (starting point for organic search):

    (B, T, F)  spectrogram input
        --> Dense: F -> d_model                   (linear projection)
        --> ConvolutionalPositionalEncoding        (local temporal context via depthwise conv)
        --> N x BidirectionalTransformerBlock      (pre-norm; forward + backward causal MHA)
        --> LayerNorm                              (final norm)
        --> Dense: d_model -> num_classes          (per-timestep classifier)
    (B, T, num_classes)  raw logits

Design notes
------------
* Bidirectional MHA (forward causal + backward causal) is kept as the default.
  The two causal masks give each timestep a temporally ordered view of both
  past and future context — empirically important for sleep staging.

* Sinusoidal PE is NOT used here (was found to be harmful in prior experiments).
  ConvolutionalPositionalEncoding injects local temporal context via a learned
  depthwise conv, which is softer and more compatible with the bidirectional setup.

* nhead is decoupled from num_classes.  Setting nhead=num_classes is an
  interesting structural prior (one head per sleep stage) but constrains
  d_model to be divisible by num_classes, so it is not the default.

* No local/global split, no time downsampling — those are things to layer in
  experimentally once this baseline is established.
"""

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
from pisces2.models.transformer_model import (
    BidirectionalMultiHeadAttention,
    ConvolutionalPositionalEncoding,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SpectroTransformerConfig(ModelConfig):
    """Configuration for SpectroTransformer.

    Attributes:
        num_classes:    Number of output classes.
        num_heads:      Number of MHA heads per direction in each block.
                        d_model must be divisible by num_heads.
        dim_per_head:   Attention dimension per head.
                        d_model = num_heads * dim_per_head.
        num_layers:     Number of stacked bidirectional transformer encoder blocks.
        ffn_expansion:  Multiplier for FFN hidden dim (d_model * ffn_expansion).
        dropout:        Dropout rate used throughout.
        pos_encoding_kernel: Kernel size for the convolutional positional encoding.
        window_size:    Optional local window for attention (None = global).
        warmup_epochs:  Linear LR warm-up period (set 0 to disable).
        x_length:       Input sequence length (T dimension).
        y_length:       Output sequence length (must equal x_length).
        returns_logits: Whether the model outputs raw logits (True) or softmax probs.
    """

    num_heads: int = 4
    dim_per_head: int = 16
    num_layers: int = 2
    ffn_expansion: int = 4
    dropout: float = 0.1
    pos_encoding_kernel: int = 7
    window_size: int | None = None
    warmup_epochs: int = 10
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN
    returns_logits: bool = True

    @property
    def d_model(self) -> int:
        return self.num_heads * self.dim_per_head

    def __post_init__(self):
        if self.x_length != self.y_length:
            raise ValueError(
                f"SpectroTransformer does not downsample: "
                f"x_length ({self.x_length}) must equal y_length ({self.y_length})."
            )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, filepath: str | Path):
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "SpectroTransformerConfig":
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "SpectroTransformerConfig":
        filepath = Path(filepath)
        with open(filepath) as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self):
        return SpectroTransformer(config=self)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SpectroTransformer(CVKerasWrapper):
    """Transformer encoder for sleep staging from spectrogram inputs.

    Input shape:  (B, T, F)  — T time-steps, F frequency bins
    Output shape: (B, T, num_classes)  — raw logits per timestep

    Core architecture is intentionally minimal.  Suggested axes for search:

        Things to try
        -------------
        * window_size: local windowed attention (already supported via config)
        * num_layers / dim_per_head / num_heads: depth and width
        * ffn_expansion: FFN capacity
        * Convolutional stem before projection (1-D conv over frequency bins)
        * Time downsampling at output (MaxPool1D or strided Conv)
        * Cross-attention between frequency and time axes
        * Local + global layer split (like TransformerModel)
    """

    config_class: ClassVar = SpectroTransformerConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: SpectroTransformerConfig):
        super().__init__(config)
        self.config = config
        self.model: keras.Model | None = None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the keras model given (T, F) input shape (no batch dim)."""
        d_model = self.config.d_model
        dropout = self.config.dropout

        inputs = keras.Input(shape=input_shape, name="spectrogram_input")

        # 1. Linear projection: F -> d_model
        x = layers.Dense(d_model, use_bias=False, name="input_projection")(inputs)

        # 2. Convolutional positional encoding
        x = ConvolutionalPositionalEncoding(
            kernel_size=self.config.pos_encoding_kernel, name="conv_pos_encoding"
        )(x)

        # 3. Input dropout
        x = layers.Dropout(dropout, name="input_dropout")(x)

        # 4. Stack of bidirectional transformer encoder blocks
        for i in range(self.config.num_layers):
            x = _BidirectionalEncoderBlock(
                d_model=d_model,
                num_heads=self.config.num_heads,
                ffn_dim=d_model * self.config.ffn_expansion,
                dropout=dropout,
                window_size=self.config.window_size,
                name=f"encoder_block_{i}",
            )(x)

        # 5. Final layer norm
        x = layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x)

        # 6. Per-timestep classifier
        outputs = layers.Dense(self.config.num_classes, name="classifier")(x)

        return keras.Model(inputs=inputs, outputs=outputs, name="SpectroTransformer")

    # ------------------------------------------------------------------
    # CVKerasWrapper interface
    # ------------------------------------------------------------------

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        if self.model is None:
            self.model = self._build_model(input_x.shape[1:])
        return self.model(input_x, training=False)

    def returns_logits(self) -> bool:
        return self.config.returns_logits

    def _get_sleep_class_names(self):
        if self.config.num_classes == 2:
            return ["wake", "sleep"]
        elif self.config.num_classes == 3:
            return ["wake", "nrem", "rem"]
        elif self.config.num_classes == 4:
            return ["wake", "light", "deep", "rem"]
        else:
            raise ValueError(f"Unsupported num_classes: {self.config.num_classes}")

    def _compile_model(self, initial_lr: float = 1e-3, weight_decay: float = 0.0):
        self.model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedFocalLoss(num_classes=self.config.num_classes),
            metrics=[
                MaskedClassAccuracy(
                    class_idx=i, class_name=name,
                    num_classes=self.config.num_classes,
                )
                for i, name in enumerate(self._get_sleep_class_names())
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

        callbacks_list = list(callbacks)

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

        validation_arg = (
            (val_x, val_y) if (val_x is not None and val_y is not None) else None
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


# ---------------------------------------------------------------------------
# Internal building block
# ---------------------------------------------------------------------------

class _BidirectionalEncoderBlock(layers.Layer):
    """Pre-norm transformer encoder block with bidirectional causal MHA.

    Structure:
        x -> LN -> BidirectionalMHA -> Dropout -> residual
          -> LN -> FFN               -> Dropout -> residual

    The BidirectionalMultiHeadAttention uses:
        - Forward heads:  causal mask (each position attends to past + self)
        - Backward heads: reverse-causal mask (each position attends to future + self)
    This gives the model a temporally ordered representation from both directions
    without full global attention, which proved important for sleep staging.

    Optional window_size restricts both forward and backward attention to a
    local neighbourhood of that many timesteps.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        window_size: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.dropout_rate = dropout
        self.window_size = window_size

    def build(self, input_shape):
        key_dim = self.d_model // self.num_heads
        self.attn = BidirectionalMultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=key_dim,
            window_size=self.window_size,
            dropout=self.dropout_rate,
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn = keras.Sequential([
            layers.Dense(self.ffn_dim, activation="gelu"),
            layers.Dropout(self.dropout_rate),
            layers.Dense(self.d_model),
            layers.Dropout(self.dropout_rate),
        ])
        self.dropout1 = layers.Dropout(self.dropout_rate)
        self.dropout2 = layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=None):
        normed = self.norm1(x)
        attn_out = self.attn(normed, training=training)
        x = x + self.dropout1(attn_out, training=training)

        normed = self.norm2(x)
        ffn_out = self.ffn(normed, training=training)
        x = x + self.dropout2(ffn_out, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "dropout": self.dropout_rate,
            "window_size": self.window_size,
        })
        return config
