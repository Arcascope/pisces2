
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from pisces2.models.cv_model import CVModel


@dataclass
class ModelConfig:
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
        # Something like: return CVModel(config=self)
        raise NotImplementedError("Models should define their specific CVModel type here.")
