"""
MakaraNet: Improved sleep stage classifier

Named after the Hindu/Buddhist mythological sea beast Makara — powerful but
not ominous. "Mako" (fast, lethal shark) is hidden within, mirroring how
"TrUNet" hides "trout."

Architecture: SpectralEncoder + MakaraTemporalUNet + Dense output
Improvements over TrUNet:
  1. Attention-gated skip connections (Attention U-Net, Oktay et al. 2018)
  2. Bidirectional GRU bottleneck at coarsest scale (ultradian rhythm modeling)
  3. d_model=48 vs 32 (~2x capacity)

Input:  (B, T, F) spectrogram → Output: (B, T, C) logits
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
from pisces2.constants import get_class_names
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2.models.conv_models import ReshapeMaxPool1D
from pisces2.models.spectral_unet_transformer import (
    SpectralEncoder,
    TemporalDownsample,
    TemporalUpsample,
)
from pisces2.models.transformer_model import (
    TransformerBlock,
    ConvolutionalPositionalEncoding,
)


@keras.saving.register_keras_serializable(package="pisces2")
class AttentionGate(layers.Layer):
    """Attention gate for U-Net skip connections (Oktay et al. 2018).

    Computes a per-timestep scalar gate alpha in [0, 1] using the decoder
    context (gate signal g) and the encoder skip features s. The gate
    suppresses skip features that are irrelevant given the coarse context.

    Math:
        alpha = sigmoid(W_psi( relu(W_g(g) + W_s(s)) ))
        output = alpha * s

    Input:  [g, s] — both (B, T, C)
    Output: gated_s (B, T, C)
    """

    def __init__(
        self,
        d_inter: int,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.d_inter = d_inter
        self.regularizer = regularizer

    def build(self, input_shapes):
        # g path: projects gate signal (decoder features)
        self.W_g = layers.Dense(
            self.d_inter,
            use_bias=True,
            kernel_regularizer=self.regularizer,
            name=f"{self.name}_Wg",
        )
        # s path: projects skip features (encoder features)
        self.W_s = layers.Dense(
            self.d_inter,
            use_bias=False,
            kernel_regularizer=self.regularizer,
            name=f"{self.name}_Ws",
        )
        # psi: collapses to scalar gate per timestep
        self.psi = layers.Dense(
            1,
            use_bias=True,
            kernel_regularizer=self.regularizer,
            name=f"{self.name}_psi",
        )
        super().build(input_shapes)

    def call(self, inputs, training=False):
        g, s = inputs                                        # both (B, T, C)
        wg = self.W_g(g)                                     # (B, T, d_inter)
        ws = self.W_s(s)                                     # (B, T, d_inter)
        combined = keras.activations.relu(wg + ws)           # (B, T, d_inter)
        alpha = keras.activations.sigmoid(self.psi(combined))  # (B, T, 1)
        return alpha * s                                     # (B, T, C)

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_inter": self.d_inter,
            "regularizer": keras.utils.serialize_keras_object(self.regularizer),
        })
        return config

    @classmethod
    def from_config(cls, config):
        regularizer = config.pop("regularizer", None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)
        config.pop("trainable", None)
        config.pop("dtype", None)
        return cls(regularizer=regularizer, **config)


@keras.saving.register_keras_serializable(package="pisces2")
class BidirectionalGRUBottleneck(layers.Layer):
    """Bidirectional GRU at the coarsest U-Net scale.

    Inserted between the encoder and decoder at the deepest level. Models
    long-range temporal dependencies (ultradian ~90 min sleep cycles) that
    transformer self-attention may miss at coarse resolution.

    Uses a residual connection: output = LayerNorm(BiGRU(x)) + x
    This ensures no degradation if the GRU adds nothing useful.

    Args:
        units: GRU units per direction. Output dim = 2*units (concat merge).
               Must equal d_model // 2 so residual shapes match.
    """

    def __init__(
        self,
        units: int,
        dropout: float = 0.0,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.units = units
        self.dropout_rate = dropout
        self.regularizer = regularizer

    def build(self, input_shape):
        self.bigru = layers.Bidirectional(
            layers.GRU(
                self.units,
                return_sequences=True,
                dropout=self.dropout_rate,
                recurrent_dropout=0.0,
                kernel_regularizer=self.regularizer,
                name=f"{self.name}_gru",
            ),
            merge_mode="concat",
            name=f"{self.name}_bigru",
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name=f"{self.name}_norm")
        super().build(input_shape)

    def call(self, x, training=False):
        residual = x
        x = self.bigru(x, training=training)  # (B, T, 2*units)
        x = self.norm(x)
        return x + residual                    # residual connection

    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units,
            "dropout": self.dropout_rate,
            "regularizer": keras.utils.serialize_keras_object(self.regularizer),
        })
        return config

    @classmethod
    def from_config(cls, config):
        regularizer = config.pop("regularizer", None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)
        config.pop("trainable", None)
        config.pop("dtype", None)
        return cls(regularizer=regularizer, **config)


@keras.saving.register_keras_serializable(package="pisces2")
class MakaraTemporalUNet(layers.Layer):
    """Multi-scale temporal U-Net with attention gates and GRU bottleneck.

    Extends TemporalUNet with:
      1. Attention-gated skip connections in the decoder
      2. Bidirectional GRU at the deepest (coarsest) scale

    See MakaraNet architecture for full context.
    """

    def __init__(
        self,
        d_model: int = 48,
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

        # Dimension schedule: cap growth at 2^2 to keep params manageable
        # e.g. d_model=48 → [48, 96, 192, 192]
        self.dims = [d_model * (2 ** min(i, 2)) for i in range(n_levels)]

    def build(self, input_shape):
        # ---- Encoder path (identical to TemporalUNet) ----
        self.enc_pos_encodings = []
        self.enc_transformers = []
        self.downsamples = []

        for i in range(self.n_levels):
            self.enc_pos_encodings.append(
                ConvolutionalPositionalEncoding(
                    kernel_size=7,
                    name=f"{self.name}_enc_pos_{i}",
                )
            )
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
                        name=f"{self.name}_enc_tf_{i}_{j}",
                    )
                )
            self.enc_transformers.append(enc_layers)

            if i < self.n_levels - 1:
                self.downsamples.append(
                    TemporalDownsample(
                        d_out=self.dims[i + 1],
                        regularizer=self.regularizer,
                        name=f"{self.name}_down_{i}",
                    )
                )

        # ---- Bottleneck GRU (NEW) ----
        bottleneck_dim = self.dims[-1]
        self.bottleneck_gru = BidirectionalGRUBottleneck(
            units=bottleneck_dim // 2,
            dropout=self.dropout_rate,
            regularizer=self.regularizer,
            name=f"{self.name}_bottleneck_gru",
        )

        # ---- Decoder path with attention gates (NEW) ----
        self.upsamples = []
        self.attention_gates = []
        self.skip_projs = []
        self.dec_pos_encodings = []
        self.dec_transformers = []

        for i, level in enumerate(range(self.n_levels - 2, -1, -1)):
            dim = self.dims[level]

            self.upsamples.append(
                TemporalUpsample(
                    d_out=dim,
                    regularizer=self.regularizer,
                    name=f"{self.name}_up_{level}",
                )
            )

            # Attention gate: d_inter = dim // 2
            self.attention_gates.append(
                AttentionGate(
                    d_inter=max(dim // 2, 1),
                    regularizer=self.regularizer,
                    name=f"{self.name}_attn_gate_{level}",
                )
            )

            # concat([upsampled, gated_skip]) → Dense(dim) → LayerNorm
            self.skip_projs.append(
                keras.Sequential(
                    [
                        layers.Dense(
                            dim,
                            activation="gelu",
                            kernel_regularizer=self.regularizer,
                            name=f"{self.name}_skip_dense_{level}",
                        ),
                        layers.LayerNormalization(
                            epsilon=1e-6,
                            name=f"{self.name}_skip_norm_{level}",
                        ),
                    ],
                    name=f"{self.name}_skip_proj_{level}",
                )
            )

            self.dec_pos_encodings.append(
                ConvolutionalPositionalEncoding(
                    kernel_size=7,
                    name=f"{self.name}_dec_pos_{level}",
                )
            )

            dec_layers = []
            for j in range(self.layers_per_level):
                dec_layers.append(
                    TransformerBlock(
                        hidden_dim=dim,
                        num_heads=self.num_heads,
                        ffn_expansion=self.ffn_expansion,
                        dropout=self.dropout_rate,
                        bidirectional=self.bidirectional,
                        local_window=self.local_window,
                        kernel_regularizer=self.regularizer,
                        name=f"{self.name}_dec_tf_{level}_{j}",
                    )
                )
            self.dec_transformers.append(dec_layers)

        super().build(input_shape)

    def call(self, x, training=False):
        # ---- Encoder ----
        skips = []
        for i in range(self.n_levels):
            x = self.enc_pos_encodings[i](x)
            for tf_layer in self.enc_transformers[i]:
                x = tf_layer(x, training=training)
            if i < self.n_levels - 1:
                skips.append(x)
                x = self.downsamples[i](x, training=training)

        # ---- Bottleneck GRU ----
        x = self.bottleneck_gru(x, training=training)

        # ---- Decoder with attention gates ----
        for i, level in enumerate(range(self.n_levels - 2, -1, -1)):
            x = self.upsamples[i](x, training=training)
            skip = skips[level]

            # Align lengths (stride-induced mismatch)
            min_t = tf.minimum(tf.shape(x)[1], tf.shape(skip)[1])
            x = x[:, :min_t, :]
            skip = skip[:, :min_t, :]

            # Attention-gate the skip connection
            gated_skip = self.attention_gates[i]([x, skip], training=training)

            # Concat upsampled + gated skip, then project
            x = tf.concat([x, gated_skip], axis=-1)
            x = self.skip_projs[i](x, training=training)

            # Positional encoding + transformer stack
            x = self.dec_pos_encodings[i](x)
            for tf_layer in self.dec_transformers[i]:
                x = tf_layer(x, training=training)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "n_levels": self.n_levels,
            "layers_per_level": self.layers_per_level,
            "num_heads": self.num_heads,
            "ffn_expansion": self.ffn_expansion,
            "dropout": self.dropout_rate,
            "bidirectional": self.bidirectional,
            "local_window": self.local_window,
            "regularizer": keras.utils.serialize_keras_object(self.regularizer),
        })
        return config

    @classmethod
    def from_config(cls, config):
        regularizer = config.pop("regularizer", None)
        if regularizer is not None:
            regularizer = keras.utils.deserialize_keras_object(regularizer)
        config.pop("trainable", None)
        config.pop("dtype", None)
        return cls(regularizer=regularizer, **config)


@dataclass
class MakaraConfig(ModelConfig):
    """Configuration for MakaraNet.

    Shares all parameters with SpectralUNetTransformerConfig.
    Key defaults differ: d_model=48, name="makara".
    """

    d_model: int = 48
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
    def from_dict(cls, data: dict) -> "MakaraConfig":
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "MakaraConfig":
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self):
        return MakaraModel(config=self)


class MakaraModel(CVKerasWrapper):
    """MakaraNet sleep stage classifier.

    Improvements over TrUNet (SpectralUNetTransformerModel):
      1. Attention-gated skip connections — suppresses irrelevant encoder
         features based on decoder context at each U-Net level.
      2. Bidirectional GRU bottleneck — explicitly models ultradian
         (~90 min) sleep cycles at the coarsest temporal scale.
      3. d_model=48 — ~2x parameter budget vs TrUNet's d_model=32.

    Architecture:
        Spectrogram (B, T, F)
          → SpectralEncoder        (B, T, d_model)
          → MakaraTemporalUNet     (B, T, d_model)
          → LayerNormalization
          → Dense(num_classes)     (B, T, C)
    """

    config_class: ClassVar = MakaraConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: MakaraConfig):
        super().__init__(config)
        self.config: MakaraConfig = config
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

        self._deep_regularizer = self._get_regularizer(config.regularizer)
        self._final_regularizer = self._get_regularizer(config.final_regularizer)

        self.model: keras.Model | None = None

    def _get_regularizer(
        self, regularizer_name: str
    ) -> keras.regularizers.Regularizer | None:
        from pisces2.models.regularizers import TotalVariationRegularizer
        if regularizer_name == "l1":
            return keras.regularizers.L1(self.config.l1reg)
        elif regularizer_name == "l1l2":
            return keras.regularizers.L1L2(
                l1=self.config.l1reg, l2=self.config.l2reg
            )
        elif regularizer_name == "tv":
            return TotalVariationRegularizer(
                l1=self.config.l1reg,
                l2=self.config.l2reg,
                tv=self.config.tvreg,
            )
        return None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        inputs = keras.Input(shape=input_shape, name="input")

        # 2D spectral encoding: (B, T, F) → (B, T, d_model)
        x = SpectralEncoder(
            d_model=self.d_model,
            dropout=self.dropout,
            regularizer=self._deep_regularizer,
            name="spectral_encoder",
        )(inputs)

        # Multi-scale U-Net with attention gates + GRU bottleneck
        x = MakaraTemporalUNet(
            d_model=self.d_model,
            n_levels=self.n_levels,
            layers_per_level=self.layers_per_level,
            num_heads=self.num_heads,
            ffn_expansion=self.ffn_expansion,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
            local_window=self.local_window,
            regularizer=self._deep_regularizer,
            name="makara_unet",
        )(x)

        x = layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x)
        x = layers.Dense(
            self.num_classes,
            kernel_regularizer=self._final_regularizer,
            name="output_projection",
        )(x)

        # Optional temporal downsampling
        if self.x_length != self.y_length:
            downsample_rate = self.x_length // self.y_length
            if self.x_length == self.y_length * downsample_rate:
                x = ReshapeMaxPool1D(pool_size=downsample_rate, name="output_downsample")(x)

        if self.softmax_output:
            x = layers.Softmax(name="softmax")(x)

        return keras.Model(inputs=inputs, outputs=x, name="MakaraNet")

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
