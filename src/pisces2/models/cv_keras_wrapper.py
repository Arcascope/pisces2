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
        """Save Keras model weights to the weights directory.

        Args:
            weights_dir: Directory to save weights to
        """
        if self.model is not None:
            # Save only weights, not the compiled model
            self.model.save_weights(weights_dir / "model.weights.h5")

            # Also save input shape for reconstruction
            import json
            shape_file = weights_dir / "input_shape.json"
            input_shape = self.model.input_shape[1:]  # Remove batch dimension
            shape_file.write_text(json.dumps(list(input_shape)))

    def load_weights_from_directory(self, weights_dir: Path) -> None:
        """Load Keras model weights from the weights directory.

        Args:
            weights_dir: Directory containing saved weights
        """
        weights_path = weights_dir / "model.weights.h5"
        shape_file = weights_dir / "input_shape.json"

        if weights_path.exists() and shape_file.exists():
            # Load input shape and build model
            import json
            input_shape = tuple(json.loads(shape_file.read_text()))

            # Build model if not already built
            if self.model is None:
                # Subclasses should implement _build_model
                self.model = self._build_model(input_shape)

            # Load weights
            self.model.load_weights(weights_path)
        else:
            raise ValueError(f"Incorrect format for .pisces archives! Must have 'weights/{weights_path.name}' and 'weights/{shape_file.name}'")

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
