"""
HPO Orchestrator - Main hyperparameter optimization runner.

This module provides the HPOOrchestrator class that coordinates:
- Optuna study creation and management
- Model training and evaluation using k-fold/single-fold/full-LOO CV
- Metric extraction from CVScorer
- Visualization generation
- Best hyperparameter selection
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable
import json
import numpy as np
from sklearn.model_selection import KFold
import optuna
from optuna.samplers import TPESampler, RandomSampler
from optuna.pruners import MedianPruner, HyperbandPruner

from pisces2.configuration import ModelConfig, CrossValidationConfig, TrainingConfig
from pisces2.model_io import ModelIOBundle
from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.models import CVModel
from pisces2.masked_metrics import MaskedMetrics

from .hpo_config import HPOConfig
from .param_spaces import ParamSpaceRegistry
from .visualizations import HPOVisualizer
from .callbacks import create_standard_callbacks


class HPOOrchestrator:
    """Orchestrates hyperparameter optimization using Optuna."""

    def __init__(
        self,
        base_model_config: ModelConfig,
        cv_config: CrossValidationConfig,
        training_config: TrainingConfig,
        hpo_config: HPOConfig,
        io_bundle: ModelIOBundle,
        val_io_bundle: ModelIOBundle | None = None,
        model_type: str = "random_forest",
    ):
        """
        Initialize HPO orchestrator.

        Args:
            base_model_config: Base model configuration to modify
            cv_config: Cross-validation configuration
            training_config: Training configuration
            hpo_config: HPO-specific configuration
            io_bundle: Prepared data bundle (X, y, subject_ids, datasets)
                       for training/testing subjects only
            val_io_bundle: Optional separate validation data bundle for
                          threshold calibration (mirrors LOO flow)
            model_type: Model type for param space selection
        """
        self.base_model_config = base_model_config
        self.cv_config = cv_config
        self.training_config = training_config
        self.hpo_config = hpo_config
        self.io_bundle = io_bundle
        self.val_io_bundle = val_io_bundle
        self.model_type = model_type

        # Get the appropriate parameter space and complexity functions
        self.param_space_fn = ParamSpaceRegistry.get_space_for_model(model_type)
        self.complexity_fn = ParamSpaceRegistry.get_complexity_fn_for_model(model_type)

        # Set up MaskedMetrics
        MaskedMetrics.num_classes = base_model_config.num_classes
        MaskedMetrics.set_default_alpha()

        # Create study
        self.study = self._create_study()

    def _create_study(self) -> optuna.Study:
        """Create Optuna study with configured settings."""
        # Select sampler
        if self.hpo_config.sampler == "TPE":
            sampler = TPESampler(seed=self.training_config.run_seed)
        elif self.hpo_config.sampler == "RandomSampler":
            sampler = RandomSampler(seed=self.training_config.run_seed)
        else:
            raise ValueError(f"Unknown sampler: {self.hpo_config.sampler}")

        # Select pruner
        pruner = None
        if self.hpo_config.pruner == "MedianPruner":
            pruner = MedianPruner()
        elif self.hpo_config.pruner == "HyperbandPruner":
            pruner = HyperbandPruner()

        # Create study
        study = optuna.create_study(
            study_name=self.hpo_config.study_name,
            storage=self.hpo_config.storage,
            sampler=sampler,
            pruner=pruner,
            direction=self.hpo_config.optimization_direction,
            load_if_exists=True if self.hpo_config.storage else False,
        )

        return study

    def _evaluate_hyperparameters(
        self,
        trial: optuna.Trial,
        hyperparams: Dict[str, Any],
    ) -> float:
        """
        Evaluate a set of hyperparameters using the configured CV strategy.

        Args:
            trial: Optuna trial object
            hyperparams: Dictionary of hyperparameters to evaluate

        Returns:
            Metric value (to be maximized or minimized)
        """
        # Create modified model config with these hyperparameters
        model_config_dict = self.base_model_config.to_dict()
        model_config_dict.update(hyperparams)
        model_config = type(self.base_model_config).from_dict(model_config_dict)

        # Select CV strategy
        if self.hpo_config.cv_fold_strategy == "single_fold":
            metric_value = self._evaluate_single_fold(model_config)
        elif self.hpo_config.cv_fold_strategy == "k_fold":
            metric_value = self._evaluate_k_fold(model_config, trial)
        elif self.hpo_config.cv_fold_strategy == "full_loo":
            metric_value = self._evaluate_full_loo(model_config)
        else:
            raise ValueError(
                f"Unknown cv_fold_strategy: {self.hpo_config.cv_fold_strategy}"
            )

        return metric_value

    def _evaluate_single_fold(self, model_config: ModelConfig) -> float:
        """
        Fast evaluation using just the first fold.

        Args:
            model_config: Model configuration to evaluate

        Returns:
            Metric value on the first fold
        """
        # Split data into training and test using first fold
        n_subjects = len(self.io_bundle.subject_ids)
        kf = KFold(n_splits=5, shuffle=True, random_state=self.training_config.run_seed)
        train_idx, test_idx = next(kf.split(range(n_subjects)))

        # Get training and test data
        X_train = self.io_bundle.X[train_idx]
        y_train = self.io_bundle.y[train_idx]
        X_test = self.io_bundle.X[test_idx]
        y_test = self.io_bundle.y[test_idx]

        # Use separate validation bundle if available, otherwise None
        val_x = self.val_io_bundle.X if self.val_io_bundle is not None else None
        val_y = self.val_io_bundle.y if self.val_io_bundle is not None else None

        # Train model
        model = model_config.make_model()
        model.train_with_callbacks(
            train_x=X_train,
            train_y=y_train,
            val_x=val_x,
            val_y=val_y,
            initial_lr=self.training_config.lr,
            weight_decay=self.training_config.weight_decay,
            epochs=self.training_config.epochs,
            batch_size=self.training_config.batch_size,
            callbacks=[],
            checkpoint_path=Path("/tmp/hpo_checkpoint.keras"),
            train_verbose=0,
            fit_seed=self.training_config.run_seed,
        )

        # Create scorer
        scorer = CrossValidationScorer(
            output_dir=None,
            config=ScorerConfig(num_classes=model_config.num_classes),
            custom_metrics=[MetricSpec("kappa", MaskedMetrics.masked_kappa)],
        )

        # Evaluate using scorer — uses val data for threshold finding
        test_subject_ids = self.io_bundle.subject_ids[test_idx]
        test_datasets = self.io_bundle.datasets[test_idx]

        results = scorer.evaluate(
            model=model,
            val_x=val_x,
            val_y=val_y,
            test_x=X_test,
            test_y=y_test,
            test_set_names=list(test_datasets),
            test_ids=list(test_subject_ids),
            train_dataset_name="hpo",
        )

        # Extract optimization metric
        metric_value = self._extract_metric_from_results(results)
        return metric_value

    def _evaluate_k_fold(
        self, model_config: ModelConfig, trial: optuna.Trial
    ) -> float:
        """
        Balanced evaluation using k-fold cross-validation.

        Args:
            model_config: Model configuration to evaluate
            trial: Optuna trial for pruning

        Returns:
            Average metric value across folds
        """
        n_subjects = len(self.io_bundle.subject_ids)
        kf = KFold(
            n_splits=self.hpo_config.n_cv_folds,
            shuffle=True,
            random_state=self.training_config.run_seed,
        )

        fold_metrics = []

        # Use separate validation bundle if available, otherwise None
        val_x = self.val_io_bundle.X if self.val_io_bundle is not None else None
        val_y = self.val_io_bundle.y if self.val_io_bundle is not None else None

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(range(n_subjects))):
            # Get training and test data
            X_train = self.io_bundle.X[train_idx]
            y_train = self.io_bundle.y[train_idx]
            X_test = self.io_bundle.X[test_idx]
            y_test = self.io_bundle.y[test_idx]

            # Train model
            model = model_config.make_model()
            model.train_with_callbacks(
                train_x=X_train,
                train_y=y_train,
                val_x=val_x,
                val_y=val_y,
                initial_lr=self.training_config.lr,
                weight_decay=self.training_config.weight_decay,
                epochs=self.training_config.epochs,
                batch_size=self.training_config.batch_size,
                callbacks=[],
                checkpoint_path=Path(f"/tmp/hpo_checkpoint_fold{fold_idx}.keras"),
                train_verbose=0,
                fit_seed=self.training_config.run_seed,
            )

            # Create scorer
            scorer = CrossValidationScorer(
                output_dir=None,
                config=ScorerConfig(num_classes=model_config.num_classes),
            )

            # Evaluate using scorer — uses val data for threshold finding
            test_subject_ids = self.io_bundle.subject_ids[test_idx]
            test_datasets = self.io_bundle.datasets[test_idx]

            results = scorer.evaluate(
                model=model,
                val_x=val_x,
                val_y=val_y,
                test_x=X_test,
                test_y=y_test,
                test_set_names=list(test_datasets),
                test_ids=list(test_subject_ids),
                train_dataset_name="hpo",
            )

            # Extract optimization metric
            metric_value = self._extract_metric_from_results(results)
            fold_metrics.append(metric_value)

            # Report intermediate value for pruning
            trial.report(np.mean(fold_metrics), fold_idx)

            # Check if trial should be pruned
            if trial.should_prune():
                raise optuna.TrialPruned()

        return np.mean(fold_metrics)

    def _evaluate_full_loo(self, model_config: ModelConfig) -> float:
        """
        Thorough evaluation using full leave-one-out cross-validation.

        Args:
            model_config: Model configuration to evaluate

        Returns:
            Metric value across all LOO folds
        """
        # This would use the existing leave_one_out_with_scorer function
        # For now, raise NotImplementedError as it requires more integration
        raise NotImplementedError(
            "full_loo strategy not yet implemented. Use k_fold or single_fold."
        )

    def _extract_metric_from_results(self, results: List[Dict[str, Any]]) -> float:
        """
        Extract the optimization metric from scorer results.

        Args:
            results: List of per-subject result dicts from CrossValidationScorer.evaluate()

        Returns:
            Mean metric value across all subjects

        Raises:
            ValueError: If metric not found in results
        """
        metric_name = self.hpo_config.optimization_metric

        values = []
        for result in results:
            if metric_name in result:
                values.append(result[metric_name])

        if not values:
            available = list(results[0].keys()) if results else []
            raise ValueError(
                f"Metric '{metric_name}' not found in results. "
                f"Available keys: {available}"
            )

        return float(np.mean(values))

    def _objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.

        Args:
            trial: Optuna trial object

        Returns:
            Metric value to optimize (with optional complexity penalty)
        """
        # Suggest hyperparameters
        hyperparams = self.param_space_fn(trial, self.base_model_config)

        # Evaluate
        metric_value = self._evaluate_hyperparameters(trial, hyperparams)

        # Apply complexity penalty if configured
        complexity_weight = self.hpo_config.complexity_weight
        if complexity_weight > 0:
            complexity_score = self.complexity_fn(hyperparams)
            penalty = complexity_weight * complexity_score
            # For "maximize", subtract penalty; for "minimize", add penalty
            if self.hpo_config.optimization_direction == "maximize":
                adjusted_value = metric_value - penalty
            else:
                adjusted_value = metric_value + penalty
            trial.set_user_attr("raw_metric", metric_value)
            trial.set_user_attr("complexity_score", complexity_score)
            trial.set_user_attr("complexity_penalty", penalty)
            print(
                f"Trial {trial.number}: {hyperparams} -> "
                f"raw={metric_value:.4f}, complexity={complexity_score:.3f}, "
                f"penalty={penalty:.4f}, adjusted={adjusted_value:.4f}"
            )
            return adjusted_value

        # Log trial info
        print(f"Trial {trial.number}: {hyperparams} -> {metric_value:.4f}")

        return metric_value

    def run_optimization(self) -> Dict[str, Any]:
        """
        Run the HPO optimization with live visualizations.

        Returns:
            Dictionary with best hyperparameters and results
        """
        print("\n" + "=" * 80)
        print("HYPERPARAMETER OPTIMIZATION")
        print("=" * 80)
        print(f"Model: {self.model_type}")
        print(f"Metric: {self.hpo_config.optimization_metric} ({self.hpo_config.optimization_direction})")
        print(f"CV Strategy: {self.hpo_config.cv_fold_strategy}")
        if self.hpo_config.cv_fold_strategy == "k_fold":
            print(f"K-Folds: {self.hpo_config.n_cv_folds}")
        print(f"Trials: {self.hpo_config.n_trials}")
        print(f"Sampler: {self.hpo_config.sampler}")
        print(f"Pruner: {self.hpo_config.pruner}")
        if self.hpo_config.visualization_dir:
            print(f"Visualizations: {self.hpo_config.visualization_dir}")
        print("=" * 80 + "\n")

        # Account for already-completed trials when resuming
        completed_trials = len([
            t for t in self.study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ])
        remaining_trials = max(0, self.hpo_config.n_trials - completed_trials)

        if completed_trials > 0:
            print(f"Resuming: {completed_trials} trials already completed, "
                  f"{remaining_trials} remaining")
            print(f"Current best: {self.study.best_value:.4f}")

        if remaining_trials == 0:
            print("All trials already completed. Skipping optimization.")
        else:
            # Create callbacks for live updates
            callbacks = create_standard_callbacks(
                output_dir=self.hpo_config.visualization_dir,
                checkpoint_frequency=self.hpo_config.checkpoint_frequency,
                study_name=self.hpo_config.study_name,
            )

            # Run optimization with callbacks
            self.study.optimize(
                self._objective,
                n_trials=remaining_trials,
                timeout=self.hpo_config.timeout_seconds,
                callbacks=callbacks,
                show_progress_bar=True,
            )

        # Get best results
        best_trial = self.study.best_trial
        best_params = best_trial.params
        best_value = best_trial.value

        print("\n" + "=" * 80)
        print("OPTIMIZATION COMPLETE")
        print("=" * 80)
        if self.hpo_config.complexity_weight > 0 and "raw_metric" in best_trial.user_attrs:
            raw = best_trial.user_attrs["raw_metric"]
            cs = best_trial.user_attrs["complexity_score"]
            print(f"Best {self.hpo_config.optimization_metric} (raw): {raw:.4f}")
            print(f"Best adjusted (with complexity penalty): {best_value:.4f}")
            print(f"Complexity score: {cs:.3f} (weight={self.hpo_config.complexity_weight})")
        else:
            print(f"Best {self.hpo_config.optimization_metric}: {best_value:.4f}")
        print(f"Best hyperparameters:")
        for param, value in best_params.items():
            if isinstance(value, float):
                print(f"  {param}: {value:.4f}")
            else:
                print(f"  {param}: {value}")
        print("=" * 80 + "\n")

        # Generate final comprehensive visualizations
        if self.hpo_config.visualization_dir:
            print("📊 Generating final visualizations...")
            try:
                visualizer = HPOVisualizer(
                    self.study,
                    self.hpo_config.visualization_dir / "visualizations"
                )
                visualizer.generate_all_visualizations(create_html=True, create_png=True)
            except Exception as e:
                print(f"⚠️  Error generating final visualizations: {e}")

        # Create updated model config with best params
        best_model_config_dict = self.base_model_config.to_dict()
        best_model_config_dict.update(best_params)
        best_model_config = type(self.base_model_config).from_dict(best_model_config_dict)

        return {
            "best_params": best_params,
            "best_value": best_value,
            "best_model_config": best_model_config,
            "study": self.study,
            "n_trials": len(self.study.trials),
        }

    def save_study(self, output_path: Path):
        """
        Save study results to JSON.

        Args:
            output_path: Path to save JSON file
        """
        study_data = {
            "best_params": self.study.best_params,
            "best_value": self.study.best_value,
            "n_trials": len(self.study.trials),
            "optimization_metric": self.hpo_config.optimization_metric,
            "optimization_direction": self.hpo_config.optimization_direction,
            "trials": [
                {
                    "number": t.number,
                    "params": t.params,
                    "value": t.value,
                    "state": str(t.state),
                }
                for t in self.study.trials
            ],
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(study_data, f, indent=2)

        print(f"✓ Saved HPO study to: {output_path}")
