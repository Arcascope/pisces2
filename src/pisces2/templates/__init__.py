"""
Configuration templates for pisces2 experiments.

This module provides pre-defined configuration templates for models, cross-validation,
training, and complete experiments. Templates are Python Config dataclass instances
that can be:
1. Used programmatically in Python code
2. Exported to JSON or YAML configuration files
3. Combined to create complete experiment configurations

Usage:
    from pisces2.templates import models, experiments

    # Use a model template
    lstm_config = models.LSTM_BASE

    # Get a complete experiment
    experiment = experiments.EXPERIMENTS["LSTM_train_healthy_test_hc"]
"""

from . import models
from . import cross_validation
from . import training
from . import processing
from . import experiments

__all__ = [
    "models",
    "cross_validation",
    "training",
    "processing",
    "experiments",
]
