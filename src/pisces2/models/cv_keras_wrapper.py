"""CVKerasWrapper: Base class for CVModels that wrap a Keras model."""

from pathlib import Path
from typing import ClassVar

import keras
import numpy as np

from pisces2.models.cv_model import CVModel


class CVKerasWrapper(CVModel):
    """Base class for CVModels that wrap a Keras model.

    This class provides common functionality for Keras-based models:
    - Model storage in self.model attribute
    - is_trained property based on model existence
    - Weight save/load using keras.saving
    - infer() and __call__() delegation to the Keras model
    """

    model: keras.Model | None = None
    backend: ClassVar[str] = "keras"

    @property
    def is_trained(self) -> bool:
        """Check if the model has been trained (i.e., model is built)."""
        return self.model is not None

    def save_weights_to_directory(self, weights_dir: Path) -> None:
        """Save Keras model to the weights directory.

        Args:
            weights_dir: Directory to save weights to
        """
        if self.model is not None:
            keras.saving.save_model(self.model, weights_dir / "model.keras")

    def load_weights_from_directory(self, weights_dir: Path) -> None:
        """Load Keras model from the weights directory.

        Args:
            weights_dir: Directory containing saved weights
        """
        model_path = weights_dir / "model.keras"
        if model_path.exists():
            self.model = keras.saving.load_model(model_path)

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data.

        Args:
            input_x: Input data array

        Returns:
            Model predictions
        """
        if self.model is not None:
            return self.model(input_x, training=False)
        raise NotImplementedError("Model not built. Call _build_model first.")

    def __call__(self, input_x: np.ndarray, training: bool = False) -> np.ndarray:
        """Convenience method that delegates to internal model.

        Args:
            input_x: Input data array
            training: Whether to run in training mode

        Returns:
            Model predictions
        """
        if self.model is not None:
            return self.model(input_x, training=training)
        raise NotImplementedError("Model not built. Call _build_model first.")
