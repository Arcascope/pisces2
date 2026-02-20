from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import time
from typing import ClassVar, Dict, Optional
import numpy as np
import ydf
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.utils import pad_or_truncate


@dataclass
class RandomForestConfig(ModelConfig):
    num_trees: int = 300
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    window: int = 2 * 45
    returns_logits: bool = False

    # YDF hyperparameters for HPO
    max_depth: Optional[int] = None
    min_examples: int = 5
    bootstrap_size_ratio: float = 1.0
    num_candidate_attributes_ratio: float = 1.0
    growing_strategy: str = "LOCAL"
    split_axis: str = "AXIS_ALIGNED"

    # backend
    backend: str = "ydf"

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
        return RandomForest(config=self)


class RandomForest(CVModel):
    config_class: ClassVar = RandomForestConfig
    backend: ClassVar[str] = "ydf"

    def __init__(self, config: RandomForestConfig):
        super().__init__(config=config)
        self.config: RandomForestConfig

        self.forest: ydf.GenericModel | SkRandomForestClassifier | None = None

    def returns_logits(self):
        return False

    @property
    def is_trained(self) -> bool:
        """Check if the random forest has been trained."""
        return self.forest is not None

    def save_weights_to_directory(self, weights_dir: Path) -> None:
        """Save YDF model to the weights directory.

        Args:
            weights_dir: Directory to save weights to
        """
        if self.forest is not None:
            self.forest.save(str(weights_dir / "model"))

    def load_weights_from_directory(self, weights_dir: Path) -> None:
        """Load YDF model from the weights directory.

        Args:
            weights_dir: Directory containing saved weights
        """
        model_path = weights_dir / "model"
        if model_path.exists():
            self.forest = ydf.load_model(str(model_path))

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

    def _make_learner(self, fit_seed: int | None = None) -> ydf.RandomForestLearner:
        if self.config.num_trees > 1:
            # RandomForest with multiple trees and full hyperparameter support
            learner_kwargs = {
                "label": self.label_name,
                "weights": self.mask_name,
                "num_trees": self.config.num_trees,
                "random_seed": fit_seed or int(time()),
                "min_examples": self.config.min_examples,
                "bootstrap_size_ratio": self.config.bootstrap_size_ratio,
                "num_candidate_attributes_ratio": self.config.num_candidate_attributes_ratio,
                "growing_strategy": self.config.growing_strategy,
                "split_axis": self.config.split_axis,
            }

            # Only add max_depth if it's specified (None means unlimited)
            if self.config.max_depth is not None:
                learner_kwargs["max_depth"] = self.config.max_depth

            return ydf.RandomForestLearner(**learner_kwargs)
        else:
            # Single tree (CART) learner
            learner_kwargs = {
                "label": self.label_name,
                "weights": self.mask_name,
                "random_seed": fit_seed or int(time()),
                "min_examples": self.config.min_examples,
                "growing_strategy": self.config.growing_strategy,
                "split_axis": self.config.split_axis,
            }

            # Only add max_depth if it's specified
            if self.config.max_depth is not None:
                learner_kwargs["max_depth"] = self.config.max_depth

            return ydf.CartLearner(**learner_kwargs)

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
        learner = self._make_learner(fit_seed=fit_seed)
        training_ds = self.make_input(train_x, train_y)
        self.forest = learner.train(
            ds=training_ds,
        )

    def _pad_x(self, input_x: np.ndarray) -> np.ndarray:
        padded_x = pad_or_truncate(
            input_x,
            target_length=self.config.x_length + self.config.window - 1,
            axis=1,
            mode="sym",
        )
        return padded_x

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        x_b = input_x.shape[0]
        pred = self.forest.predict({self.input_name: self._unbatch_x(input_x)})
        pred_b = pred.reshape(x_b, self.y_len, -1)
        if self.config.window > 1:
            # adjust output length to match expected
            # NB: probably better to pad the corresponding x instead.
            pred_b = pad_or_truncate(
                pred_b, target_length=self.config.y_length, axis=1, mode="sym"
            )
        if self.config.num_classes < 3:
            pred_b = np.concatenate([1 - pred_b, pred_b], axis=-1)
        return pred_b

    def _unbatch_x(self, x):
        x_pad = self._pad_x(x)
        # (batch, (time - window + 1), features, window)
        x_rolling = np.lib.stride_tricks.sliding_window_view(
            x=x_pad, window_shape=self.config.window, axis=1
        )[:, :: self.config.x_length // self.config.y_length]
        x_b = x_rolling.shape[0]
        x_t = x_rolling.shape[1]
        x_2d = x_rolling.reshape(x_b * x_t, -1)
        return x_2d

    def _unbatch_y(self, y):
        # y_rolling = np.lib.stride_tricks.sliding_window_view(
        #     x=y, window_shape=self.config.window, axis=1
        # )
        # y_1d = y_rolling[..., self.config.window // 2].reshape(-1)
        # return y_1d
        return y.reshape(-1)

    def make_input(self, x, y) -> Dict[str, np.ndarray]:
        x_2d = self._unbatch_x(x)
        y_1d = self._unbatch_y(y)
        mask = np.where(y_1d < 0, 0.0, 1.0)
        y_1d = np.where(y_1d < 0, 0, y_1d).astype(int)  # YDF requires int labels
        return {self.input_name: x_2d, self.label_name: y_1d, self.mask_name: mask}

