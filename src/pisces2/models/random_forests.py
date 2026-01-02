
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import time
from typing import Dict
import numpy as np
import ydf
from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel


@dataclass
class RandomForestConfig(ModelConfig):
    x_length = constants.MAX_INPUT_LEN // 2
    y_length = constants.MAX_INPUT_LEN // 2
    returns_logits = False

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
    
    def _make_learner(self, fit_seed: int | None = None) -> ydf.RandomForestLearner:
        return ydf.RandomForestLearner(
            label=self.label_name,
            weights=self.mask_name,
            random_seed=fit_seed or int(time()))
    
    def train_with_callbacks(self, train_x, train_y, val_x, val_y, initial_lr, weight_decay, epochs, batch_size, callbacks, train_verbose = 1, fit_seed = None):
        learner = self._make_learner(fit_seed=fit_seed)
        self.forest = learner.train(
            ds=self.make_input(train_x, train_y),)
    
    def infer(self, input_x: np.ndarray) -> np.ndarray:
        x_b = input_x.shape[0]
        pred = self.forest.predict(
            {
                self.input_name: self._unbatch_x(input_x)
            })
        pred_b = pred.reshape(x_b, self.config.y_length, -1)
        if self.config.num_classes < 3:
            pred_b = np.concatenate([1 - pred_b, pred_b], axis=-1)
        return pred_b
    
    @classmethod
    def _unbatch_x(cls, x):
        if len(x.shape) < 3:
            return x
        x_b = x.shape[0]
        x_t = x.shape[1]
        x_2d = x.reshape(x_b * x_t, -1)
        return x_2d
    
    @classmethod
    def _unbatch_y(cls, y):
        if len(y.shape) < 2:
            return y
        y_b = y.shape[0]
        y_t = y.shape[1]
        y_1d = y.reshape(y_b * y_t)
        return y_1d
    
    def make_input(self, x, y) -> Dict[str, np.ndarray]:
        y_1d = self._unbatch_y(y)
        mask = np.where(
                y_1d < 0, 0.0, 1.0)
        y_1d = np.where(y_1d < 0, 0, y_1d)
        return {
            self.input_name: self._unbatch_x(x),
            self.label_name: y_1d,
            self.mask_name: mask
        }