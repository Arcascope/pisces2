from pathlib import Path
from typing import List, TYPE_CHECKING
import json
import shutil
import tempfile
import zipfile
import numpy as np
import keras

if TYPE_CHECKING:
    from pisces2.models.cv_model import CVModel


def _create_archive(source_dir: Path, dest_path: Path) -> None:
    """Create a .pisces archive from a directory."""
    # shutil.make_archive adds .zip, so we create with temp name then rename
    archive_base = dest_path.with_suffix("")
    shutil.make_archive(str(archive_base), "zip", source_dir)
    Path(str(archive_base) + ".zip").rename(dest_path)


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .pisces archive to a directory."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest_dir)


class CVModel:
    """Protocol for cross-validation compatible models.

    Models implementing this protocol can:
    - Define their own preprocessing from raw data
    - Prepare input/output bundles with caching
    - Train with custom callbacks and metrics
    """
    def __init__(self, config):
        self.config = config
    
    def returns_logits(self) -> bool:
        raise NotImplementedError("Models should determine this at the model level.")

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
        # In case your model subclasses keras.Model, you can replace this method with:
        # def infer(self, input_x: np.ndarray) -> np.ndarray:
        #     return self.call(input_x, training=False)


        raise NotImplementedError(
            "Models should define their own method for turning inputs into outputs."
        )

    def save(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces)
        """
        raise NotImplementedError(
            "Models should implement their own save method."
        )

    @classmethod
    def load(cls, filepath: str | Path) -> "CVModel":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New instance of the model with restored weights
        """
        raise NotImplementedError(
            "Models should implement their own load classmethod."
        )
