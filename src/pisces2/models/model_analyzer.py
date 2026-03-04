"""Abstract base class for per-fold model analysis.

Each model type that wants to generate analysis plots during cross-validation
should subclass ModelAnalyzer and implement analyze_fold().

The factory function get_model_analyzer() in models/__init__.py maps model
configs to their corresponding analyzer.

Output convention: all artifacts go to <output_dir>/model_analysis/
(not live_figures/), updated progressively after each LOO fold.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class ModelAnalyzer(ABC):
    """Base class for progressive model analysis during cross-validation.

    Follows the same injection pattern as LiveCVPlotter:
        - Created once by CVOrchestrator
        - Passed to CrossValidationScorer as model_analyzer=
        - analyze_fold() called once per LOO fold after evaluate()
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.analysis_dir = self.output_dir / "model_analysis"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        print(f"Model analysis plots will be saved to: {self.analysis_dir}")

    @abstractmethod
    def analyze_fold(self, model, fold_index: int, fold_label: str = "") -> None:
        """Run analysis for one completed LOO fold.

        Args:
            model: Trained CVModel instance.
            fold_index: Zero-based fold counter (used for directory naming).
            fold_label: Human-readable label for this fold (e.g. subject ID).
        """
        ...

    def finalize(self) -> None:
        """Optional hook called after all folds complete. Override if needed."""
        pass
