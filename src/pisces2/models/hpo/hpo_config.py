"""
HPO configuration dataclass.

Defines the configuration for hyperparameter optimization runs, including:
- Number of trials and timeout settings
- Optimization metric and direction
- CV fold strategy (k-fold, single-fold, full-LOO)
- Study persistence settings
- Visualization settings
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json


@dataclass
class HPOConfig:
    """Configuration for hyperparameter optimization."""

    # Trial settings
    n_trials: int = 50
    timeout_seconds: Optional[int] = None

    # Optimization target
    optimization_metric: str = "sleep_accuracy_val_threshold"
    optimization_direction: str = "maximize"  # or "minimize"

    # Study settings
    study_name: Optional[str] = None
    storage: Optional[str] = None  # e.g., "sqlite:///hpo_study.db" for persistence
    sampler: str = "TPE"  # TPE, RandomSampler, GridSampler
    pruner: Optional[str] = "MedianPruner"  # MedianPruner, HyperbandPruner, None

    # CV strategy for HPO trials
    # - "single_fold": Fast, use first fold only (~1 trial/hour)
    # - "k_fold": Balanced, use k-fold CV (~5 trials/hour with k=5) [DEFAULT]
    # - "full_loo": Slow but accurate, use full LOO CV (~0.5 trials/hour)
    cv_fold_strategy: str = "k_fold"
    n_cv_folds: int = 5  # Only used if cv_fold_strategy is "k_fold"

    # Complexity penalty: penalizes complex models to prefer simpler ones
    # in near-tie situations. The penalty is: complexity_weight * complexity_score
    # where complexity_score is in [0, 1] (model-specific, see param_spaces.py).
    # Set to 0.0 to disable. A value of 0.01 means two trials must differ by
    # more than 1% in the optimization metric for complexity to not matter.
    complexity_weight: float = 0.0

    # Visualization settings
    visualization_dir: Optional[Path] = None
    checkpoint_frequency: int = 5  # Save visualizations every N trials

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result = asdict(self)
        # Convert Path to string for JSON serialization
        if result["visualization_dir"] is not None:
            result["visualization_dir"] = str(result["visualization_dir"])
        return result

    def to_json(self, filepath: str | Path):
        """Serialize to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "HPOConfig":
        """Create HPOConfig from dictionary."""
        # Convert visualization_dir string to Path if present
        if "visualization_dir" in data and data["visualization_dir"] is not None:
            data["visualization_dir"] = Path(data["visualization_dir"])
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "HPOConfig":
        """Deserialize from JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            HPOConfig instance
        """
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)
