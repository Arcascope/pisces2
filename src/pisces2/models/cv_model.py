from abc import abstractmethod
from pathlib import Path
from typing import List, TYPE_CHECKING, Tuple, ClassVar, Type
import numpy as np

if TYPE_CHECKING:
    from pisces2.configuration.model_configuration import ModelConfig


class CVModel:
    """Protocol for cross-validation compatible models.

    Models implementing this protocol can:
    - Define their own preprocessing from raw data
    - Prepare input/output bundles with caching
    - Train with custom callbacks and metrics

    The wrapper pattern separates the CVModel (training logic, config)
    from the internal model (architecture, weights). This enables:
    - Proper model.summary() with shape information
    - Clean serialization without custom metric deserialization issues
    - Easy extraction of the internal model for deployment

    Subclasses must define:
    - config_class: ClassVar pointing to the config dataclass
    - backend: ClassVar string identifying the backend ("keras", "ydf", "hybrid")
    - is_trained: property indicating if the model has been trained
    - save_weights_to_directory(): save model weights to a directory
    - load_weights_from_directory(): load model weights from a directory
    """

    # Subclasses must define these class attributes
    config_class: ClassVar[Type["ModelConfig"]]
    backend: ClassVar[str] = "keras"

    def __init__(self, config):
        self.config = config

    def returns_logits(self) -> bool:
        raise NotImplementedError("Models should determine this at the model level.")

    @abstractmethod
    def _build_model(self, input_shape: Tuple[int, ...]):
        """Build and return the internal model.

        Args:
            input_shape: Shape of input data (without batch dimension)

        Returns:
            The built model (Keras model or other)
        """
        raise NotImplementedError(
            "Models should implement _build_model to create their internal model."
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
        callbacks: List,
        checkpoint_path: Path | None = None,
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ) -> dict | None:
        raise NotImplementedError(
            "Models should define their own training loop that compiles appropriate metrics."
        )

    @property
    @abstractmethod
    def is_trained(self) -> bool:
        """Check if the model has been trained.

        Returns:
            True if the model has been trained, False otherwise
        """
        raise NotImplementedError("Subclasses must implement is_trained property.")

    @abstractmethod
    def save_weights_to_directory(self, weights_dir: Path) -> None:
        """Save model weights to a directory.

        Args:
            weights_dir: Directory to save weights to
        """
        raise NotImplementedError(
            "Subclasses must implement save_weights_to_directory."
        )

    @abstractmethod
    def load_weights_from_directory(self, weights_dir: Path, input_shape: tuple[int, ...] | None = None) -> None:
        """Load model weights from a directory.

        Args:
            weights_dir: Directory containing saved weights
        """
        raise NotImplementedError(
            "Subclasses must implement load_weights_from_directory."
        )

    def savez(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces)
        """
        from pisces2.saving import PiscesArchive

        PiscesArchive(self).save(Path(filepath))

    @classmethod
    def loadz(
        cls,
        filepath: str | Path,
        input_shape: tuple[int, ...] | None = None,
    ) -> "CVModel":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive
            input_shape: Optional override for the saved input shape.
                         Useful when running inference on sequences longer
                         than the model was trained on.

        Returns:
            New instance of the model with restored weights
        """
        from pisces2.saving import PiscesArchive

        return PiscesArchive.load(Path(filepath), cls, input_shape=input_shape)
