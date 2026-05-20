from dataclasses import asdict, dataclass
import json
import pickle
from pathlib import Path
from typing import ClassVar, Dict
import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLogReg
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.utils import pad_or_truncate


@dataclass
class LogisticRegressionConfig(ModelConfig):
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    window: int = 101
    returns_logits: bool = False

    # Sklearn hyperparameters
    solver: str = "lbfgs"
    fit_intercept: bool = True
    max_iter: int = 100
    penalty: str = "l2"
    C: float = 1.0
    class_weight: str | None = None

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
        return LogisticRegression(config=self)


class LogisticRegression(CVModel):
    config_class: ClassVar = LogisticRegressionConfig
    backend: ClassVar[str] = "sklearn"

    def __init__(self, config: LogisticRegressionConfig):
        super().__init__(config=config)
        self.config: LogisticRegressionConfig

        self.pipeline: Pipeline | None = None

    def returns_logits(self):
        return False

    @property
    def is_trained(self) -> bool:
        """Check if the logistic regression has been trained."""
        return self.pipeline is not None

    def save_weights_to_directory(self, weights_dir: Path) -> None:
        """Save sklearn pipeline to the weights directory.

        Args:
            weights_dir: Directory to save weights to
        """
        if self.pipeline is not None:
            model_path = weights_dir / "model.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(self.pipeline, f)

    def load_weights_from_directory(
        self, weights_dir: Path, input_shape: tuple[int, ...] | None = None
    ) -> None:
        """Load sklearn pipeline from the weights directory.

        Args:
            weights_dir: Directory containing saved weights
            input_shape: Accepted for archive loader compatibility; sklearn models
                restore their input shape from the saved pipeline.
        """
        del input_shape
        model_path = weights_dir / "model.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                self.pipeline = pickle.load(f)

    @property
    def label_name(self) -> str:
        return "psg"

    @property
    def input_name(self) -> str:
        return "input"

    @property
    def mask_name(self) -> str:
        return "sample_weights"

    @property
    def y_len(self) -> int:
        return self.config.y_length

    def _make_pipeline(self, random_state: int | None = None) -> object:
        """Create sklearn pipeline with StandardScaler and LogisticRegression.

        Args:
            random_state: Random seed for reproducibility
        """
        lr = SklearnLogReg(
            solver=self.config.solver,
            fit_intercept=self.config.fit_intercept,
            max_iter=self.config.max_iter,
            penalty=self.config.penalty,
            C=self.config.C,
            class_weight=self.config.class_weight,
            random_state=random_state,
        )
        scaler = StandardScaler()
        return make_pipeline(scaler, lr)

    def train_with_callbacks(
        self,
        train_x,
        train_y,
        val_x,
        val_y,
        initial_lr,
        weight_decay,
        epochs,
        batch_size,
        callbacks,
        checkpoint_path,
        train_verbose=1,
        fit_seed=None,
    ):
        # Create pipeline with optional random seed for reproducibility
        self.pipeline = self._make_pipeline(random_state=fit_seed)
        training_input = self.make_input(train_x, train_y)
        valid_mask = training_input[self.mask_name] > 0

        if not np.any(valid_mask):
            raise ValueError("No valid training labels found for logistic regression.")

        # Exclude masked epochs entirely so they do not distort the scaler statistics.
        self.pipeline.fit(
            training_input[self.input_name][valid_mask],
            training_input[self.label_name][valid_mask],
        )
        if checkpoint_path is not None:
            self.savez(checkpoint_path.with_suffix('.pisces'))

    def _pad_x(self, input_x: np.ndarray) -> np.ndarray:
        """Pad input symmetrically to accommodate windowing."""
        padded_x = pad_or_truncate(
            input_x,
            target_length=self.config.x_length + self.config.window - 1,
            axis=1,
            mode="sym",
        )
        return padded_x

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data.

        Args:
            input_x: Input array of shape (batch, time, features)

        Returns:
            Predictions of shape (batch, y_length, num_classes)
        """
        x_b = input_x.shape[0]
        x_2d = self._unbatch_x(input_x)

        # Get predictions
        pred = self.pipeline.predict_proba(x_2d)

        # Reshape back to (batch, time, classes)
        pred_b = pred.reshape(x_b, self.y_len, -1)

        if self.config.window > 1:
            # Adjust output length to match expected
            pred_b = pad_or_truncate(
                pred_b, target_length=self.config.y_length, axis=1, mode="sym"
            )

        # For binary classification, ensure we have both class probabilities
        if self.config.num_classes < 3 and pred_b.shape[-1] == 2:
            # Already have both classes from predict_proba
            pass
        elif self.config.num_classes < 3:
            # Single column output - add complement
            pred_b = np.concatenate([1 - pred_b, pred_b], axis=-1)

        return pred_b

    def _unbatch_x(self, x):
        """Convert batched time series to 2D array with sliding windows.

        Args:
            x: Input of shape (batch, time, features)

        Returns:
            2D array of shape (batch * time_steps, features * window)
        """
        x_pad = self._pad_x(x)
        # Create sliding windows: (batch, time_steps, features, window)
        x_rolling = np.lib.stride_tricks.sliding_window_view(
            x=x_pad, window_shape=self.config.window, axis=1
        )[:, :: self.config.x_length // self.config.y_length]

        x_b = x_rolling.shape[0]
        x_t = x_rolling.shape[1]
        # Flatten windows into features: (batch * time_steps, features * window)
        x_2d = x_rolling.reshape(x_b * x_t, -1)
        return x_2d

    def _unbatch_y(self, y):
        """Flatten batched labels to 1D array.

        Args:
            y: Labels of shape (batch, time)

        Returns:
            1D array of shape (batch * time,)
        """
        return y.reshape(-1)

    def make_input(self, x, y) -> Dict[str, np.ndarray]:
        """Prepare input dictionary for training.

        Args:
            x: Input array of shape (batch, time, features)
            y: Labels of shape (batch, time)

        Returns:
            Dictionary with keys: input_name, label_name, mask_name
        """
        x_2d = self._unbatch_x(x)
        y_1d = self._unbatch_y(y)

        # Create mask: 1.0 for valid labels (>= 0), 0.0 for invalid (<0)
        mask = np.where(y_1d < 0, 0.0, 1.0)

        # Replace invalid labels with 0 for sklearn
        y_1d = np.where(y_1d < 0, 0, y_1d).astype(int)

        return {
            self.input_name: x_2d,
            self.label_name: y_1d,
            self.mask_name: mask,
        }
