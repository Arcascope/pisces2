"""
Hyperparameter search space definitions for different model types.

This module defines the parameter search spaces that Optuna will explore
for each model type. Search spaces are defined as functions that take an
Optuna Trial object and return a dict of hyperparameters.

Each model type also has a complexity function that maps hyperparameters
to a normalized [0, 1] score (higher = more complex). This is used by
the HPO orchestrator to apply a complexity penalty when configured.
"""

from typing import Any, Dict, Callable
import numpy as np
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
    def random_forest_complexity(params: Dict[str, Any]) -> float:
        """Normalized complexity for RandomForest in [0, 1].

        Dominated by num_trees (most expensive parameter), with smaller
        contributions from max_depth and window size.
        """
        scores = []
        weights = []
        if "num_trees" in params:
            scores.append((params["num_trees"] - 50) / (500 - 50))
            weights.append(3.0)
        if "max_depth" in params:
            if params["max_depth"] is None:
                scores.append(1.0)
            else:
                scores.append((params["max_depth"] - 4) / (32 - 4))
            weights.append(1.0)
        if "window" in params:
            scores.append((params["window"] - 9) / (45 - 9))
            weights.append(1.0)
        if not scores:
            return 0.0
        weights = np.array(weights)
        return float(np.average(scores, weights=weights))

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
    def lstm_complexity(params: Dict[str, Any]) -> float:
        """Normalized complexity for LSTM in [0, 1]."""
        scores = []
        weights = []
        if "local_hidden_dim" in params:
            scores.append((params["local_hidden_dim"] - 24) / (128 - 24))
            weights.append(1.0)
        if "global_hidden_dim" in params:
            scores.append((params["global_hidden_dim"] - 48) / (256 - 48))
            weights.append(1.0)
        if not scores:
            return 0.0
        weights = np.array(weights)
        return float(np.average(scores, weights=weights))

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
    def logreg_complexity(params: Dict[str, Any]) -> float:
        """Normalized complexity for LogReg in [0, 1].

        Lower regularization = more complex (inverse relationship).
        """
        scores = []
        weights = []
        if "kernel_width" in params:
            scores.append((params["kernel_width"] - 51) / (201 - 51))
            weights.append(1.0)
        if "base_filters" in params:
            scores.append((params["base_filters"] - 2) / (16 - 2))
            weights.append(1.0)
        if not scores:
            return 0.0
        weights = np.array(weights)
        return float(np.average(scores, weights=weights))

    @staticmethod
    def transformer_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        Transformer hyperparameter search space.

        Uses dim_per_head * num_heads to guarantee hidden_dim divisibility.

        Args:
            trial: Optuna trial object
            base_config: Base TransformerModelConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        num_heads = trial.suggest_categorical("num_heads", [2, 4])
        dim_per_head = trial.suggest_int("dim_per_head", 4, 16, step=4)
        hidden_dim = num_heads * dim_per_head

        regularizer = trial.suggest_categorical(
            "regularizer", ["l1", "l1l2", "tv"]
        )
        final_regularizer = trial.suggest_categorical(
            "final_regularizer", ["l1", "l1l2", "tv"]
        )

        params = {
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_local_layers": trial.suggest_int("num_local_layers", 1, 3),
            "num_global_layers": trial.suggest_int("num_global_layers", 1, 3),
            "local_window": trial.suggest_int("local_window", 11, 61, step=10),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "l1reg": trial.suggest_float("l1reg", 1e-5, 1e-1, log=True),
            "tvreg": trial.suggest_float("tvreg", 1e-7, 1e-2, log=True),
            "regularizer": regularizer,
            "final_regularizer": final_regularizer,
        }

        return params

    @staticmethod
    def transformer_complexity(params: Dict[str, Any]) -> float:
        """Normalized complexity for Transformer in [0, 1].

        Dominated by hidden_dim and layer counts (most expensive parameters).
        """
        scores = []
        weights = []
        if "hidden_dim" in params:
            # Range: 8 (2*4) to 64 (4*16)
            scores.append((params["hidden_dim"] - 8) / (64 - 8))
            weights.append(2.0)
        if "num_local_layers" in params:
            scores.append((params["num_local_layers"] - 1) / (3 - 1))
            weights.append(1.5)
        if "num_global_layers" in params:
            scores.append((params["num_global_layers"] - 1) / (3 - 1))
            weights.append(1.5)
        if "local_window" in params:
            scores.append((params["local_window"] - 11) / (61 - 11))
            weights.append(1.0)
        if not scores:
            return 0.0
        weights = np.array(weights)
        return float(np.average(scores, weights=weights))

    @staticmethod
    def etc_wake_space(trial: optuna.Trial, base_config: Any) -> Dict[str, Any]:
        """
        EasyToClassifyWake (ETC) hyperparameter search space.

        Searches over the Gaussian smoother parameters. From logistic regression
        kernel analysis we know the optimum is a narrow, high-amplitude Gaussian,
        so the ranges are biased accordingly.

        Args:
            trial: Optuna trial object
            base_config: Base EasyToClassifyWakeConfig to use as starting point

        Returns:
            Dictionary of hyperparameters to override in the config
        """
        return {
            # half_sigma_per_kernel: higher = narrower Gaussian
            # (sigma = kernel_width / (2 * half_sigma_per_kernel))
            "half_sigma_per_kernel": trial.suggest_float(
                "half_sigma_per_kernel", 1.0, 50
            ),
            # norm_constant: amplitude scaling of the Gaussian kernel
            "norm_constant": trial.suggest_float("norm_constant", 0.1, 5.0),
            # kernel_width: width of the convolution kernel (odd values)
            "kernel_width": trial.suggest_int("kernel_width", 91, 121),
            # mean_cutoff_scalar: controls centering aggressiveness
            "mean_cutoff_scalar": 0.0,
        }

    @staticmethod
    def etc_wake_complexity(params: Dict[str, Any]) -> float:
        """Normalized complexity for ETC wake in [0, 1].

        Wider kernels are more complex (more smoothing context).
        """
        scores = []
        weights = []
        if "kernel_width" in params:
            scores.append((params["kernel_width"] - 11) / (101 - 11))
            weights.append(1.0)
        if not scores:
            return 0.0
        weights = np.array(weights)
        return float(np.average(scores, weights=weights))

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
            "transformer": ParamSpaceRegistry.transformer_space,
            "etc": ParamSpaceRegistry.etc_wake_space,
            "etc_wake": ParamSpaceRegistry.etc_wake_space,
            "easy_to_classify": ParamSpaceRegistry.etc_wake_space,
        }

        if model_name not in spaces:
            raise ValueError(
                f"Unknown model type: {model_name}. "
                f"Available: {list(spaces.keys())}"
            )

        return spaces[model_name]

    @staticmethod
    def get_complexity_fn_for_model(model_name: str) -> Callable[[Dict[str, Any]], float]:
        """Get the complexity scoring function for a model type.

        Returns a function that maps hyperparameters -> float in [0, 1].
        Returns a no-op (always 0) for unknown model types.
        """
        fns = {
            "random_forest": ParamSpaceRegistry.random_forest_complexity,
            "lstm": ParamSpaceRegistry.lstm_complexity,
            "logreg": ParamSpaceRegistry.logreg_complexity,
            "logreg_tv": ParamSpaceRegistry.logreg_complexity,
            "transformer": ParamSpaceRegistry.transformer_complexity,
            "etc": ParamSpaceRegistry.etc_wake_complexity,
            "etc_wake": ParamSpaceRegistry.etc_wake_complexity,
            "easy_to_classify": ParamSpaceRegistry.etc_wake_complexity,
        }
        return fns.get(model_name, lambda params: 0.0)
