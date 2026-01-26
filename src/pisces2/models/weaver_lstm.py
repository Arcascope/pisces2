from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from typing import List
import numpy as np
import keras
from keras import layers
import tensorflow as tf

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.masked_metrics import MaskedMetrics
from pisces2.models.cv_model import CVModel, _create_archive, _extract_archive


@dataclass
class LocalGlobalLSTMConfig(ModelConfig):
    feature_channels: int = 1
    local_hidden_dim: int = 128
    global_hidden_dim: int = 256
    dropout: float = 0.1
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True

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
        return LocalGlobalLSTM(config=self)


@keras.saving.register_keras_serializable()
class LocalGlobalLSTM(keras.Model, CVModel):
    def __init__(
        self,
        config: LocalGlobalLSTMConfig,
    ):
        super().__init__()
        self.config = config

        # Store initialization parameters for serialization
        self.feature_channels = config.feature_channels or 1
        self.local_hidden_dim = config.local_hidden_dim
        self.global_hidden_dim = config.global_hidden_dim
        self.dropout_rate = config.dropout
        self.num_classes = config.num_classes
        self.x_length = config.x_length
        self.y_length = config.y_length
        self.time_downsample_rate = config.x_length // config.y_length

        if self.x_length != self.y_length * self.time_downsample_rate:
            x_length = self.x_length
            y_length = self.y_length
            raise ValueError(
                f"{type(self)} requires `x_length` ({x_length}) to be an integer multiple of `y_length` ({y_length}) but got x_length = {x_length / y_length:0.2f} y_length"
            )

        # Local LSTM - bidirectional
        self.local_lstm = layers.Bidirectional(
            layers.LSTM(config.local_hidden_dim, return_sequences=True)
        )

        # Local FC layers
        self.local_dense1 = layers.Dense(config.local_hidden_dim, activation="relu")
        self.local_dropout = layers.Dropout(config.dropout)
        self.local_dense2 = layers.Dense(config.local_hidden_dim)

        # Global LSTM - bidirectional
        self.global_lstm = layers.Bidirectional(
            layers.LSTM(config.global_hidden_dim, return_sequences=True)
        )

        # Final classification layer
        self.fc = layers.Dense(config.num_classes)
        self.softmax = layers.Softmax(axis=-1)

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        return self.call(input_x)

    def returns_logits(self) -> bool:
        return self.config.returns_logits

    def call(self, x, lengths=None, training=None):
        batch_size = keras.ops.shape(x)[0]
        time_steps = keras.ops.shape(x)[1]
        feature_dim = keras.ops.shape(x)[2]

        # Reshape: (batch, time_steps, channels, features) -> (batch*time_steps, channels, features)
        x_reshaped = keras.ops.reshape(
            x, (batch_size, time_steps, feature_dim * self.feature_channels)
        )

        # Local LSTM
        local_lstm_out = self.local_lstm(x_reshaped)

        # Flatten and apply FC layers
        # local_lstm_out = keras.ops.reshape(local_lstm_out, (batch_size * time_steps, -1))
        local_lstm_out = self.local_dense1(local_lstm_out)
        local_lstm_out = self.local_dropout(local_lstm_out, training=training)
        local_lstm_out = self.local_dense2(local_lstm_out)

        # Reshape to (batch, time_steps, local_hidden_dim)
        # local_lstm_out = keras.ops.reshape(
        #     local_lstm_out,
        #     (batch_size, time_steps, feature_dim * self.local_hidden_dim),
        # )

        # Create mask from lengths if provided
        mask = None
        if lengths is not None:
            mask = keras.ops.arange(time_steps)[None, :] < lengths[:, None]

        # Global LSTM with masking
        global_lstm_out = self.global_lstm(local_lstm_out, mask=mask)

        # Final classification
        output = self.fc(global_lstm_out)

        # Match input to output ratio
        if self.time_downsample_rate > 1:
            output = keras.layers.MaxPool1D(
                pool_size=self.time_downsample_rate, strides=self.time_downsample_rate
            )(output)

        return output

    def masked_metrics_compile(self, initial_lr=0.001, weight_decay=0.0):
        self.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                *[
                    MaskedMetrics.get_class_accuracy(i, class_name=name)
                    for i, name in enumerate(self._get_sleep_class_names())
                ],
            ],
        )

    def _get_sleep_class_names(self):
        if self.num_classes == 2:
            return ["wake", "sleep"]
        elif self.num_classes == 3:
            return ["wake", "nrem", "rem"]
        elif self.num_classes == 4:
            return ["wake", "nrem1", "nrem2", "rem"]
        else:
            raise ValueError(f"Unsupported number of classes: {self.num_classes}")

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
        self.masked_metrics_compile(initial_lr=initial_lr, weight_decay=weight_decay)
        validation_arg = (
            (val_x, val_y) if not (val_x is None or val_y is None) else None
        )
        if checkpoint_path is not None:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path,
                    save_best_only=True,
                    monitor="val_loss"
                ))
        history = self.fit(
            train_x,
            train_y,
            epochs=epochs,
            validation_data=validation_arg,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=train_verbose,
            callbacks=callbacks,
        )

        if checkpoint_path is not None:
            self.load_weights(filepath=checkpoint_path)

        return history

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
    def load(cls, filepath: str | Path) -> "LocalGlobalLSTM":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New LocalGlobalLSTM instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            _extract_archive(filepath, tmpdir)

            # Load Keras model directly (it handles custom objects via registry)
            model = keras.saving.load_model(tmpdir / "weights" / "model.keras")
            return model

    def get_config(self):
        config = super(LocalGlobalLSTM, self).get_config()
        config.update(
            {
                "local_hidden_dim": self.local_hidden_dim,
                "global_hidden_dim": self.global_hidden_dim,
                "dropout": self.dropout_rate,
                "n_class": self.num_classes,
            }
        )
        return config
