from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from typing import List, Tuple
import numpy as np
import keras
from keras import layers
import tensorflow as tf

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.utils import create_archive, extract_archive
from pisces2.models.cv_model import CVModel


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


class LocalGlobalLSTM(CVModel):
    """Wrapper for LocalGlobalLSTM model.

    This class holds a Keras Functional model in .model attribute.
    The wrapper handles training, saving/loading, and inference.
    """

    def __init__(
        self,
        config: LocalGlobalLSTMConfig,
    ):
        super().__init__(config)
        self.config = config

        # Store initialization parameters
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

        # Internal Keras model (built lazily)
        self.model: keras.Model | None = None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build the internal Keras Functional model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            A Keras Functional API model
        """
        inputs = keras.Input(shape=input_shape, name="input")

        # Reshape if needed: (time_steps, features) or (time_steps, features, channels)
        if len(input_shape) == 2:
            x = inputs
        else:
            # Flatten channels into features
            x = layers.Reshape(
                (input_shape[0], input_shape[1] * self.feature_channels)
            )(inputs)

        # Local LSTM - bidirectional
        x = layers.Bidirectional(
            layers.LSTM(self.local_hidden_dim, return_sequences=True),
            name="local_lstm",
        )(x)

        # Local FC layers
        x = layers.Dense(self.local_hidden_dim, activation="relu", name="local_dense1")(
            x
        )
        x = layers.Dropout(self.dropout_rate, name="local_dropout")(x)
        x = layers.Dense(self.local_hidden_dim, name="local_dense2")(x)

        # Global LSTM - bidirectional
        x = layers.Bidirectional(
            layers.LSTM(self.global_hidden_dim, return_sequences=True),
            name="global_lstm",
        )(x)

        # Final classification layer
        x = layers.Dense(self.num_classes, name="classifier")(x)

        # Match input to output ratio
        if self.time_downsample_rate > 1:
            x = layers.MaxPool1D(
                pool_size=self.time_downsample_rate,
                strides=self.time_downsample_rate,
                name="time_downsample",
            )(x)

        return keras.Model(inputs=inputs, outputs=x, name="LocalGlobalLSTM")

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
            return ["wake", "nrem1", "nrem2", "rem"]
        else:
            raise ValueError(f"Unsupported number of classes: {self.num_classes}")

    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 0.0):
        """Compile the internal model with serializable loss and metrics."""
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
            validation_data=validation_arg,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=train_verbose,
            callbacks=callbacks_list,
        )

        if checkpoint_path is not None:
            self.model.load_weights(filepath=checkpoint_path)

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
    def loadz(cls, filepath: str | Path) -> "LocalGlobalLSTM":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New LocalGlobalLSTM instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())
            config = LocalGlobalLSTMConfig.from_dict(metadata["config"])

            # Create wrapper instance
            wrapper = cls(config=config)

            # Load internal Keras model if it was trained
            model_path = tmpdir / "weights" / "model.keras"
            if model_path.exists():
                wrapper.model = keras.saving.load_model(model_path)

            return wrapper
