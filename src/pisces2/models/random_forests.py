from dataclasses import asdict, dataclass
import json
import tempfile
from pathlib import Path
from time import time
from typing import Dict
import numpy as np
import ydf
from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.utils import create_archive, extract_archive
from pisces2.models.cv_model import CVModel
from pisces2.utils import pad_or_truncate


@dataclass
class RandomForestConfig(ModelConfig):
    num_trees: int = 300
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    window: int = 2 * 45
    returns_logits: bool = False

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
    def __init__(self, config: RandomForestConfig):
        super().__init__(config=config)
        self.config: RandomForestConfig

        self.forest = None

    def returns_logits(self):
        return False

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
        return (
            ydf.RandomForestLearner(
                label=self.label_name,
                weights=self.mask_name,
                num_trees=self.config.num_trees,
                random_seed=fit_seed or int(time()),
            )
            if self.config.num_trees > 1
            else ydf.CartLearner(
                label=self.label_name,
                weights=self.mask_name,
                random_seed=fit_seed or int(time()),
            )
        )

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
        y_1d = np.where(y_1d < 0, 0, y_1d)
        return {self.input_name: x_2d, self.label_name: y_1d, self.mask_name: mask}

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
                "version": "1.0",
                "model_class": "RandomForest",
                "config_class": "RandomForestConfig",
                "config": self.config.to_dict(),
                "backend": "ydf",
                "is_trained": self.forest is not None,
            }
            (tmpdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

            weights_dir = tmpdir / "weights"
            weights_dir.mkdir()

            if self.forest is not None:
                self.forest.save(str(weights_dir / "model"))  # YDF saves as directory

            # Create zip archive
            create_archive(tmpdir, filepath)

    @classmethod
    def loadz(cls, filepath: str | Path) -> "RandomForest":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New RandomForest instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())
            config = RandomForestConfig.from_dict(metadata["config"])
            model = cls(config=config)

            if metadata.get("is_trained", False):
                model.forest = ydf.load_model(str(tmpdir / "weights" / "model"))

            return model
