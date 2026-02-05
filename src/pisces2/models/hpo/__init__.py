"""
Hyperparameter Optimization (HPO) submodule for pisces2.

This module provides hyperparameter optimization capabilities using Optuna,
with support for:
- Model-specific parameter search spaces
- K-fold, single-fold, and full-LOO cross-validation strategies
- CVScorer metric optimization
- Beautiful visualizations of HPO results
- Study persistence and resumption
- Live progress tracking with callbacks
"""

from .hpo_config import HPOConfig
from .param_spaces import ParamSpaceRegistry
from .hpo_orchestrator import HPOOrchestrator
from .visualizations import HPOVisualizer
from .callbacks import (
    ProgressCallback,
    VisualizationCallback,
    BestTrialSaver,
    create_standard_callbacks,
)

__all__ = [
    "HPOConfig",
    "ParamSpaceRegistry",
    "HPOOrchestrator",
    "HPOVisualizer",
    "ProgressCallback",
    "VisualizationCallback",
    "BestTrialSaver",
    "create_standard_callbacks",
]
