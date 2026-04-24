"""PiscesArchive: Centralized model archive handling for .pisces files."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Type, TypeVar

from pisces2.utils import create_archive, extract_archive

if TYPE_CHECKING:
    from pisces2.models.cv_model import CVModel

T = TypeVar("T", bound="CVModel")


class PiscesArchive:
    """Handles saving and loading CVModel instances to/from .pisces archives.

    The archive format is a zip file containing:
    - metadata.json: Model class name, config, version info
    - weights/: Directory for model-specific weight files

    Example usage:
        # Save a model
        PiscesArchive(model).save(Path("model.pisces"))

        # Load a model
        model = PiscesArchive.load(Path("model.pisces"), TwoPathSleepModel)
    """

    ARCHIVE_VERSION = "2.0"

    def __init__(self, model: CVModel):
        """Initialize with a model instance.

        Args:
            model: The CVModel instance to save
        """
        self.model = model

    def save(self, filepath: Path) -> None:
        """Save the model to a .pisces archive.

        Args:
            filepath: Path to save the archive (should end in .pisces)
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Save metadata
            metadata = {
                "version": self.ARCHIVE_VERSION,
                "model_class": self.model.__class__.__name__,
                "config_class": self.model.config.__class__.__name__,
                "config": self.model.config.to_dict(),
                "backend": getattr(self.model, "backend", "keras"),
                "is_trained": self.model.is_trained,
            }
            (tmpdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

            # Create weights directory and let the model save its weights
            weights_dir = tmpdir / "weights"
            weights_dir.mkdir()
            self.model.save_weights_to_directory(weights_dir)

            # Create zip archive
            create_archive(tmpdir, filepath)

    @classmethod
    def load(
        cls,
        filepath: Path,
        model_class: Type[T],
        input_shape: tuple[int, ...] | None = None,
    ) -> T:
        """Load a model from a .pisces archive.

        Args:
            filepath: Path to the .pisces archive
            model_class: The CVModel subclass to instantiate
            input_shape: Optional override for the saved input shape.
                         Useful when running inference on sequences longer
                         than the model was trained on.

        Returns:
            A new instance of model_class with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())

            # Get the config class from the model class
            config_class = model_class.config_class
            config = config_class.from_dict(metadata["config"])

            # Create model instance
            model = model_class(config=config)

            # Load weights
            weights_dir = tmpdir / "weights"
            model.load_weights_from_directory(weights_dir, input_shape=input_shape)

            return model
