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

        Saves weights by index position (not by Keras variable name) so that
        load_weights_from_directory works correctly regardless of how far the
        global Keras layer-naming counter has advanced at load time.

        Args:
            weights_dir: Directory to save weights to
        """
        if self.model is not None:
            import json

            # Save weights as positional numpy arrays
            weights = self.model.get_weights()
            np.savez(weights_dir / "model_weights.npz", *weights)

            # Save input shape for model reconstruction
            shape_file = weights_dir / "input_shape.json"
            input_shape = self.model.input_shape[1:]  # Remove batch dimension
            shape_file.write_text(json.dumps(list(input_shape)))

    def load_weights_from_directory(
        self, weights_dir: Path, input_shape: tuple[int, ...] | None = None
    ) -> None:
        """Load Keras model weights from the weights directory.

        Args:
            weights_dir: Directory containing saved weights
            input_shape: Optional override for the saved input shape.
                         Useful when running inference on sequences longer
                         than the model was trained on.
        """
        import json

        weights_path = weights_dir / "model_weights.npz"
        shape_file = weights_dir / "input_shape.json"

        if weights_path.exists() and shape_file.exists():
            if input_shape is None:
                input_shape = tuple(json.loads(shape_file.read_text()))

            if self.model is None:
                self.model = self._build_model(input_shape)

            data = np.load(weights_path, allow_pickle=False)
            # Keys are 'arr_0', 'arr_1', ... in positional order
            weights = [data[k] for k in sorted(data.files, key=lambda s: int(s[4:]))]
            self.model.set_weights(weights)
        elif not weights_path.exists() and not shape_file.exists():
            # Untrained model: no weights were saved, nothing to load
            pass
        else:
            raise ValueError(
                f"Incorrect format for .pisces archives! "
                f"Expected both 'weights/model_weights.npz' and 'weights/input_shape.json' "
                f"but only one was found in {weights_dir}."
            )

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
