
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from pisces2.models.cv_model import CVModel


@dataclass
class ModelConfig:
    """Base dataclass for model hyperparameter configurations.

    Every model architecture defines a subclass that adds its own fields.
    The three required fields shared by all models are:

    Attributes:
        num_classes: Number of output classes (e.g. 2 for sleep/wake).
        x_length: Input sequence length (number of time steps fed to the model).
        y_length: Output sequence length (number of predicted time steps).
    """

    name: str | None
    num_classes: int
    x_length: int
    y_length: int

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
    
    def make_model(self) -> CVModel:
        """Construct and return the ``CVModel`` subclass for this configuration.

        Subclasses must override this method.
        """
        raise NotImplementedError("Models should define their specific CVModel type here.")
