from abc import abstractmethod
from pathlib import Path
from typing import List, TYPE_CHECKING, Tuple
import numpy as np
import keras

if TYPE_CHECKING:
    from pisces2.models.cv_model import CVModel


class CVModel:
    """Protocol for cross-validation compatible models.

    Models implementing this protocol can:
    - Define their own preprocessing from raw data
    - Prepare input/output bundles with caching
    - Train with custom callbacks and metrics

    The wrapper pattern separates the CVModel (training logic, config)
    from the internal Keras model (architecture, weights). This enables:
    - Proper model.summary() with shape information
    - Clean serialization without custom metric deserialization issues
    - Easy extraction of the internal model for deployment
    """

    # The internal Keras Functional model
    model: keras.Model | None = None

    def __init__(self, config):
        self.config = config

    def returns_logits(self) -> bool:
        raise NotImplementedError("Models should determine this at the model level.")

    @abstractmethod
    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build and return the internal Keras Functional model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            A Keras Functional API model
        """
        raise NotImplementedError(
            "Models should implement _build_model to create their Keras Functional model."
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
        raise NotImplementedError(
            "Models should define their own training loop that compiles appropriate metrics."
        )

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        """Run inference on input data.

        Default implementation delegates to self.model if available.
        Subclasses may override for custom inference logic.
        """
        if self.model is not None:
            return self.model(input_x, training=False)
        raise NotImplementedError(
            "Models should define their own method for turning inputs into outputs, "
            "or set self.model to a Keras model."
        )

    def __call__(self, input_x: np.ndarray, training: bool = False) -> np.ndarray:
        """Convenience method that delegates to internal model."""
        if self.model is not None:
            return self.model(input_x, training=training)
        raise NotImplementedError("Model not built. Call _build_model first.")

    def savez(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces )
        """
        raise NotImplementedError("Models should implement their own save method.")

    @classmethod
    def loadz(cls, filepath: str | Path) -> "CVModel":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New instance of the model with restored weights
        """
        raise NotImplementedError("Models should implement their own load classmethod.")
