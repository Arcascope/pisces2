
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional

from pisces2 import constants


@dataclass
class CrossValidationConfig:
    """Configuration for cross-validation strategy and training.

    This class defines how cross-validation is performed, which datasets
    to use, and training parameters.

    Attributes:
        cv_type: Type of cross-validation ("LOO", "LKO", "MC_LOO")
        training_sets: List of dataset names to use for training
        testing_sets: List of dataset names to use for testing
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        weight_decay: Weight decay for AdamW optimizer
        validation_split: Fraction or number of samples for validation
        results_base_dir: Base directory for saving results
        feature_cache_dir: Directory for caching preprocessed features
        leave_k_out: Number of subjects to leave out (for LKO)
        mc_iterations: Number of Monte Carlo iterations
        run_seed: Random seed for reproducibility
        run_extn: Optional extension for run directory name
        force_retrain: Whether to force retraining even if results exist
        target_sleep_accuracy: Target sleep accuracy for threshold finding
        focal_alpha: Focal loss alpha values (None to compute from data)
    """

    # CV Strategy
    cv_type: str = "LOO"
    training_sets: List[str] = field(default_factory=list)
    testing_sets: List[str] = field(default_factory=list)
    validation_sets: List[str] = field(default_factory=list)

    # Paths
    results_base_dir: Optional[Path] = None
    feature_cache_dir: Optional[Path] = None
    run_extn: Optional[str] = None

    # CV-specific parameters
    leave_k_out: Optional[int] = None
    mc_iterations: int = 1

    # Scoring parameters
    target_sleep_accuracy: float = 0.95

    early_stopping_patience: int = 75

    def __post_init__(self):
        """Convert Path fields after initialization."""
        if self.results_base_dir is not None and not isinstance(
            self.results_base_dir, Path
        ):
            self.results_base_dir = Path(self.results_base_dir)
        if self.feature_cache_dir is not None and not isinstance(
            self.feature_cache_dir, Path
        ):
            self.feature_cache_dir = Path(self.feature_cache_dir)

    def to_dict(self) -> dict:
        """Convert to dictionary with Path objects as strings."""
        data = asdict(self)
        # Convert Path objects to strings for JSON serialization
        if data["results_base_dir"] is not None:
            data["results_base_dir"] = str(data["results_base_dir"])
        if data["feature_cache_dir"] is not None:
            data["feature_cache_dir"] = str(data["feature_cache_dir"])
        return data

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "CrossValidationConfig":
        """Create CrossValidationConfig from dictionary."""
        # Convert string paths back to Path objects
        if "results_base_dir" in data and data["results_base_dir"] is not None:
            data["results_base_dir"] = Path(data["results_base_dir"])
        if "feature_cache_dir" in data and data["feature_cache_dir"] is not None:
            data["feature_cache_dir"] = Path(data["feature_cache_dir"])
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "CrossValidationConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            CrossValidationConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)