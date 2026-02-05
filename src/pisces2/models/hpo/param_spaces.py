"""
Hyperparameter search space definitions for different model types.

This module defines the parameter search spaces that Optuna will explore
for each model type. Search spaces are defined as functions that take an
Optuna Trial object and return a dict of hyperparameters.
"""

from typing import Any, Dict, Callable
import optuna


class ParamSpaceRegistry:
    """Registry of hyperparameter search spaces for different model types."""

    @staticmethod
    def random_forest_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        YDF RandomForest hyperparameter search space.

        Args:
            trial: Optuna trial object
            base_config: Base RandomForestConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        return {
            # Number of trees: more is usually better but slower
            "num_trees": trial.suggest_int("num_trees", 50, 500, step=50),

            # Maximum depth: controls overfitting
            # None means unlimited depth (YDF will grow until stopping condition)
            "max_depth": trial.suggest_int("max_depth", 4, 32)
            if trial.suggest_categorical("use_max_depth", [True, False])
            else None,

            # Minimum examples per node: higher values prevent overfitting
            "min_examples": trial.suggest_int("min_examples", 2, 20),

            # Bootstrap sample ratio: fraction of training data to use per tree
            "bootstrap_size_ratio": trial.suggest_float("bootstrap_size_ratio", 0.5, 1.0),

            # Attribute sampling ratio: fraction of features to consider per split
            "num_candidate_attributes_ratio": trial.suggest_float(
                "num_candidate_attributes_ratio", 0.1, 1.0
            ),

            # Window size: controls temporal context
            "window": trial.suggest_int("window", 9, 45, step=2),

            # Growing strategy: how the tree is constructed
            "growing_strategy": trial.suggest_categorical(
                "growing_strategy", ["LOCAL", "BEST_FIRST_GLOBAL"]
            ),

            # Split axis: how to split features
            "split_axis": trial.suggest_categorical(
                "split_axis", ["AXIS_ALIGNED", "SPARSE_OBLIQUE"]
            ),
        }

    @staticmethod
    def lstm_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        LSTM hyperparameter search space.

        Args:
            trial: Optuna trial object
            base_config: Base LocalGlobalLSTMConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        return {
            "local_hidden_dim": trial.suggest_int("local_hidden_dim", 24, 128, step=8),
            "global_hidden_dim": trial.suggest_int("global_hidden_dim", 48, 256, step=16),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        }

    @staticmethod
    def logreg_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        Logistic Regression (TwoPath with 0 layers) hyperparameter search space.

        Args:
            trial: Optuna trial object
            base_config: Base TwoPathModelConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        return {
            "l1reg": trial.suggest_float("l1reg", 1e-6, 1e-2, log=True),
            "kernel_width": trial.suggest_int("kernel_width", 51, 201, step=10),
            "base_filters": trial.suggest_int("base_filters", 2, 16, step=2),
        }

    @staticmethod
    def logreg_tv_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        Logistic Regression with TV regularization search space.

        Args:
            trial: Optuna trial object
            base_config: Base TwoPathModelConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        return {
            "l1reg": trial.suggest_float("l1reg", 1e-6, 1e-2, log=True),
            "tvreg": trial.suggest_float("tvreg", 1e-7, 1e-3, log=True),
            "kernel_width": trial.suggest_int("kernel_width", 51, 201, step=10),
            "base_filters": trial.suggest_int("base_filters", 2, 16, step=2),
        }

    @staticmethod
    def get_space_for_model(model_name: str) -> Callable:
        """
        Get the appropriate search space function for a model type.

        Args:
            model_name: Name of the model (e.g., "random_forest", "lstm", "logreg")

        Returns:
            Search space function

        Raises:
            ValueError: If model_name is not recognized
        """
        spaces = {
            "random_forest": ParamSpaceRegistry.random_forest_space,
            "lstm": ParamSpaceRegistry.lstm_space,
            "logreg": ParamSpaceRegistry.logreg_space,
            "logreg_tv": ParamSpaceRegistry.logreg_tv_space,
        }

        if model_name not in spaces:
            raise ValueError(
                f"Unknown model type: {model_name}. "
                f"Available: {list(spaces.keys())}"
            )

        return spaces[model_name]
