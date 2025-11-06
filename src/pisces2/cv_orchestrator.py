"""Cross-validation orchestration for modular pisces2 architecture.

This module coordinates the CV loop, model training, and logging using
the modular components from pisces2.models, pisces2.cv_scorer, and
pisces2.cross_validation.
"""

from pathlib import Path
from datetime import datetime
from typing import List, Callable, Dict, Optional
import numpy as np
import pandas as pd
import keras

from pisces2.configuration import ModelConfig, CrossValidationConfig
from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.cross_validation import (
    leave_one_out_with_scorer,
    leave_k_out_with_scorer,
    lr_adjust_and_early_stopping_callbacks,
)
from pisces2.models import CVModel
from pisces2.model_io import ModelIOBundle
from pisces2.data_sets import DataSetObject
from pisces2.masked_metrics import MaskedMetrics
from pisces2.utils import get_git_commit_hash
from sklearn.metrics import cohen_kappa_score


class CVOrchestrator:
    """Orchestrates cross-validation experiments with modular components.

    This class coordinates:
    - Data loading and preprocessing via model.prepare_io()
    - Cross-validation strategy (LOO, LKO, MC)
    - Model training with callbacks
    - Result logging via CrossValidationScorer
    - Optional live visualization
    """

    def __init__(
        self,
        model_factory: Callable[[], CVModel],
        model_config: ModelConfig,
        cv_config: CrossValidationConfig,
        data_sets: List[DataSetObject],
        ignore_ids: Optional[Dict[str, List[str]]] = None,
    ):
        """Initialize the orchestrator.

        Args:
            model_factory: Function that creates fresh model instances
            model_config: Model architecture configuration
            cv_config: Cross-validation configuration
            data_sets: List of DataSetObject instances
            ignore_ids: Optional dict mapping dataset names to subject IDs to ignore
        """
        self.model_factory = model_factory
        self.model_config = model_config
        self.cv_config = cv_config
        self.data_sets = data_sets
        self.ignore_ids = ignore_ids or {}

        # Set up MaskedMetrics global configuration
        MaskedMetrics.num_classes = model_config.num_classes
        if cv_config.focal_alpha is not None:
            MaskedMetrics.focal_alpha = cv_config.focal_alpha

        # Set up directories
        self._setup_directories()

        # Initialize scorer
        self._setup_scorer()

        # Optionally set up live plotting
        self.plotter = None
        if hasattr(self, "_setup_plotter"):
            self._setup_plotter()

    def _setup_directories(self):
        """Create output directories based on configuration."""
        self.output_dir = self._build_output_path()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.training_artifacts = self.output_dir / "training_artifacts"
        self.training_artifacts.mkdir(exist_ok=True)

        # Set up feature cache if not specified
        if self.cv_config.feature_cache_dir is None:
            self.cv_config.feature_cache_dir = self.output_dir.parent / "feature_cache"
        self.cv_config.feature_cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"Output directory: {self.output_dir}")
        print(f"Feature cache: {self.cv_config.feature_cache_dir}")

    def _build_output_path(self) -> Path:
        """Build output path from configs and metadata."""
        if self.cv_config.run_extn:
            return self.cv_config.results_base_dir / self.cv_config.run_extn

        # Build path from training sets, timestamp, and git hash
        dataset_names = "+".join(sorted(self.cv_config.training_sets or ["all"]))
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        commit_hash = get_git_commit_hash()

        return (
            self.cv_config.results_base_dir
            / self.cv_config.cv_type
            / dataset_names
            / f"{timestamp}_{commit_hash}"
        )

    def _setup_scorer(self):
        """Initialize CrossValidationScorer with appropriate configuration."""
        scorer_config = ScorerConfig(
            num_classes=self.model_config.num_classes,
            target_sleep_accuracy=self.cv_config.target_sleep_accuracy,
            log_batch=True,
        )

        csv_path = (
            self.output_dir / f"cv_results_{self.model_config.num_classes}_stages.csv"
        )

        # Define custom metrics
        custom_metrics = [
            MetricSpec("kappa", cohen_kappa_score),
        ]

        self.scorer = CrossValidationScorer(
            filepath=str(csv_path), config=scorer_config, custom_metrics=custom_metrics
        )

        print(f"Results will be logged to: {csv_path}")

    def run(self) -> pd.DataFrame:
        """Execute the complete cross-validation experiment.

        Returns:
            DataFrame containing CV results for all folds
        """
        print("\n" + "=" * 80)
        print("PREPARING DATA")
        print("=" * 80)

        # 1. Prepare data using model's preprocessing
        io_bundle = self._prepare_data()

        # 2. Filter subjects based on training/testing sets and ignore lists
        X, y, subject_ids, dataset_names = self._filter_subjects(io_bundle)

        print(f"\nTotal subjects after filtering: {len(subject_ids)}")
        print(f"Training sets: {self.cv_config.training_sets}")
        print(f"Testing sets: {self.cv_config.testing_sets}")

        # 3. Set random seed if specified
        if self.cv_config.run_seed is not None:
            print(f"\nSetting random seed: {self.cv_config.run_seed}")
            np.random.seed(self.cv_config.run_seed)
            import random

            random.seed(self.cv_config.run_seed)
            keras.utils.set_random_seed(self.cv_config.run_seed)

        # 4. Run appropriate CV strategy
        print("\n" + "=" * 80)
        print(f"RUNNING {self.cv_config.cv_type} CROSS-VALIDATION")
        print("=" * 80 + "\n")

        if self.cv_config.cv_type == "LOO":
            results = self._run_loo(X, y, subject_ids, dataset_names)
        elif self.cv_config.cv_type == "LKO":
            results = self._run_lko(X, y, subject_ids, dataset_names)
        elif self.cv_config.cv_type == "MC_LOO":
            results = self._run_mc_loo(X, y, subject_ids, dataset_names)
        else:
            raise ValueError(f"Unknown cv_type: {self.cv_config.cv_type}")

        # 5. Save configurations
        self._save_configs()

        # 6. Create final visualizations if plotter is available
        if self.plotter:
            self._update_visualizations()

        return results

    def _prepare_data(self) -> ModelIOBundle:
        """Prepare features using model's preprocessing pipeline."""
        print("Creating model instance for preprocessing...")
        model_instance = self.model_factory()

        # Create cache key based on dataset names and model type
        dataset_str = "+".join(sorted([ds.name for ds in self.data_sets]))
        model_name = model_instance.__class__.__name__
        cache_name = f"{model_name}_{dataset_str}_io_bundle.npz"
        cache_path = self.cv_config.feature_cache_dir / cache_name

        # Check for cached features
        if cache_path.exists() and not self.cv_config.force_retrain:
            print(f"Loading cached features from: {cache_path}")
            return ModelIOBundle.from_npz(cache_path)

        print("Extracting features from raw data...")
        print(f"This may take a while. Results will be cached at: {cache_path}")

        io_bundle = model_instance.prepare_io(
            self.data_sets, feature_cache_dir=self.cv_config.feature_cache_dir
        )

        # Cache the bundle
        print(f"Caching features to: {cache_path}")
        io_bundle.save_npz(cache_path)

        return io_bundle

    def _filter_subjects(self, io_bundle: ModelIOBundle):
        """Filter subjects based on training/testing sets and ignore lists.

        Returns:
            Tuple of (X, y, subject_ids, dataset_names) arrays
        """
        # Start with all subjects
        keep_mask = np.ones(len(io_bundle.subject_ids), dtype=bool)

        # Filter by training/testing sets if specified
        if self.cv_config.training_sets or self.cv_config.testing_sets:
            all_sets = set(self.cv_config.training_sets or []) | set(
                self.cv_config.testing_sets or []
            )
            set_mask = np.zeros(len(io_bundle.datasets), dtype=bool)
            for dataset_name in all_sets:
                set_mask |= io_bundle.datasets == dataset_name
            keep_mask &= set_mask

        # Filter by ignore lists
        for dataset_name, ignore_list in self.ignore_ids.items():
            for subject_id in ignore_list:
                ignore_mask = ~(
                    (io_bundle.datasets == dataset_name)
                    & (io_bundle.subject_ids == subject_id)
                )
                keep_mask &= ignore_mask

        # Apply filter
        X = io_bundle.X[keep_mask]
        y = io_bundle.y[keep_mask]
        subject_ids = io_bundle.subject_ids[keep_mask]
        dataset_names = io_bundle.datasets[keep_mask]

        print(f"Filtered {np.sum(~keep_mask)} subjects")
        print(f"Remaining subjects: {len(subject_ids)}")
        for dataset_name in np.unique(dataset_names):
            count = np.sum(dataset_names == dataset_name)
            print(f"  {dataset_name}: {count} subjects")

        return X, y, subject_ids, dataset_names

    def _run_loo(self, X, y, subject_ids, dataset_names):
        """Run leave-one-out cross-validation."""
        return leave_one_out_with_scorer(
            model_factory=self._create_compiled_model,
            X_data=X,
            y_data=y,
            subject_ids=subject_ids,
            dataset_names=dataset_names,
            scorer=self.scorer,
            training_sets=self.cv_config.training_sets,
            testing_sets=self.cv_config.testing_sets,
            epochs=self.cv_config.epochs,
            batch_size=self.cv_config.batch_size,
            callbacks=self._get_callbacks(),
            verbose=1,
        )

    def _run_lko(self, X, y, subject_ids, dataset_names):
        """Run leave-k-out cross-validation."""
        if self.cv_config.leave_k_out is None:
            raise ValueError("leave_k_out must be specified for LKO cross-validation")

        return leave_k_out_with_scorer(
            model_factory=self._create_compiled_model,
            X_data=X,
            y_data=y,
            subject_ids=subject_ids,
            dataset_names=dataset_names,
            scorer=self.scorer,
            k=self.cv_config.leave_k_out,
            n_iterations=self.cv_config.mc_iterations,
            training_sets=self.cv_config.training_sets,
            testing_sets=self.cv_config.testing_sets,
            epochs=self.cv_config.epochs,
            batch_size=self.cv_config.batch_size,
            callbacks=self._get_callbacks(),
            verbose=1,
            random_seed=self.cv_config.run_seed,
        )

    def _run_mc_loo(self, X, y, subject_ids, dataset_names):
        """Run Monte Carlo leave-one-out cross-validation."""
        # MC_LOO is essentially LKO with k=1 and multiple iterations
        return leave_k_out_with_scorer(
            model_factory=self._create_compiled_model,
            X_data=X,
            y_data=y,
            subject_ids=subject_ids,
            dataset_names=dataset_names,
            scorer=self.scorer,
            k=1,
            n_iterations=self.cv_config.mc_iterations,
            training_sets=self.cv_config.training_sets,
            testing_sets=self.cv_config.testing_sets,
            epochs=self.cv_config.epochs,
            batch_size=self.cv_config.batch_size,
            callbacks=self._get_callbacks(),
            verbose=1,
            random_seed=self.cv_config.run_seed,
        )

    def _create_compiled_model(self) -> keras.Model:
        """Factory function that creates and compiles a model instance."""
        model = self.model_factory()

        # Compile with masked metrics
        model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=self.cv_config.lr,
                weight_decay=self.cv_config.weight_decay,
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[MaskedMetrics.masked_accuracy],
        )

        return model

    def _get_callbacks(self) -> List[keras.callbacks.Callback]:
        """Get Keras callbacks for training."""
        checkpoint_path = self.training_artifacts / "best_model.keras"
        return lr_adjust_and_early_stopping_callbacks(
            checkpoint_path=checkpoint_path, monitor_metric="loss", metric_mode="min"
        )

    def _save_configs(self):
        """Save model and CV configs to JSON for reproducibility."""
        print("\nSaving configurations...")
        self.model_config.to_json(self.output_dir / "model_config.json")
        self.cv_config.to_json(self.output_dir / "cv_config.json")
        print(f"  Saved model_config.json")
        print(f"  Saved cv_config.json")

    def _update_visualizations(self):
        """Update live visualizations (if plotter is available)."""
        if self.plotter:
            csv_path = (
                self.output_dir
                / f"cv_results_{self.model_config.num_classes}_stages.csv"
            )
            if csv_path.exists():
                self.plotter.update_plots(csv_path)
