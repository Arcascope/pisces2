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

from pisces2.live_plotting import LiveCVPlotter
import pisces2.processing as proc
from pisces2.configuration import ModelConfig, CrossValidationConfig, TrainingConfig
from pisces2.constants import PSG_MAPPING_WLDR, PSG_MAPPING_WNR, PSG_MAPPING_WS
from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.cross_validation import (
    leave_one_out_with_scorer,
    leave_k_out_with_scorer,
    lr_adjust_and_early_stopping_callbacks,
)
from pisces2.models import CVModel
from pisces2.model_io import ModelIOBundle
from pisces2.data_sets import DataSetObject, psg_map, psg_to_sleep_wake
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
        model_config: ModelConfig,
        cv_config: CrossValidationConfig,
        training_config: TrainingConfig,
        data_sets: List[DataSetObject],
        ignore_ids: Optional[Dict[str, List[str]]] = None,
        make_plots: bool = True,
        title_tag: Optional[str] = None,
        diagnosis_csv: str | Path | None = None
    ):
        """Initialize the orchestrator.

        Args:
            model_factory: Function that creates fresh model instances
            model_config: Model architecture configuration
            cv_config: Cross-validation configuration
            data_sets: List of DataSetObject instances
            ignore_ids: Optional dict mapping dataset names to subject IDs to ignore
        """
        self.model_factory = model_config.make_model
        self.model_config = model_config
        self.cv_config = cv_config
        self.training_config = training_config
        self.data_sets = data_sets
        self.ignore_ids = ignore_ids or {}

        # Set up MaskedMetrics global configuration
        MaskedMetrics.num_classes = model_config.num_classes
        if training_config.focal_alpha is not None:
            MaskedMetrics.focal_alpha = training_config.focal_alpha

        # Set up directories
        self._setup_directories()

        # Optionally set up live plotting
        self.plotter = None
        if make_plots:
            self.plotter = LiveCVPlotter(
                output_dir=self.output_dir,
                diagnosis_csv=diagnosis_csv,
                title_tag=title_tag,
            )

        # Initialize scorer
        self._setup_scorer()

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
            log_batch=False,
        )

        csv_path = (
            self.output_dir / f"cv_results_{self.model_config.num_classes}_stages.csv"
        )

        # Define custom metrics
        custom_metrics = [
            MetricSpec("kappa", MaskedMetrics.masked_kappa),
        ]

        self.scorer = CrossValidationScorer(
            output_dir=self.plotter.output_dir,
            config=scorer_config,
            custom_metrics=custom_metrics,
            plotter=self.plotter,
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

        return results.results

    def _prepare_data(self) -> ModelIOBundle:
        """Prepare features using model's preprocessing pipeline."""
        print("Creating model instance for preprocessing...")
        model_instance = self.model_factory()

        io_bundle: ModelIOBundle

        # Create cache key based on dataset names and model type
        dataset_str = "+".join(sorted([ds.name for ds in self.data_sets]))
        model_name = model_instance.__class__.__name__
        cache_name = f"{model_name}_{dataset_str}_io_bundle.npz"
        cache_path = self.cv_config.feature_cache_dir / cache_name

        # Check for cached features
        if cache_path.exists() and not self.training_config.force_retrain:
            print(f"Loading cached features from: {cache_path}")
            io_bundle = ModelIOBundle.from_npz(cache_path)
        else:
            print("Extracting features from raw data...")
            print(f"This may take a while. Results will be cached at: {cache_path}")

            io_bundle = proc.prepare_io_standard(
                self.data_sets, feature_cache_dir=self.cv_config.feature_cache_dir
            )

            # Cache the bundle
            print(f"Caching features to: {cache_path}")
            io_bundle.save_npz(cache_path)

        # map y values to the appropriate ones for the CV config
        io_bundle.y = self._prepare_y(io_bundle.y, self.model_config.num_classes)

        return io_bundle

    def _prepare_y(self, psg: np.ndarray, num_classes: int) -> np.ndarray:
        # create a numpy function to map psg values
        psg_mapping = {}
        if num_classes == 2:
            psg_mapping = PSG_MAPPING_WS
        elif num_classes == 3:
            psg_mapping = PSG_MAPPING_WNR
        elif num_classes == 4:
            psg_mapping = PSG_MAPPING_WLDR
        psg_map = np.vectorize(lambda x: psg_mapping.get(x, x))
        return psg_map(psg)

    def _filter_subjects(self, io_bundle: ModelIOBundle):
        """Filter subjects based on training/testing sets and ignore lists."""
        # Start with all subjects
        n_subjects = len(io_bundle.subject_ids)

        # Filter by dataset membership
        if self.cv_config.training_sets or self.cv_config.testing_sets:
            relevant_sets = set(
                self.cv_config.training_sets + self.cv_config.testing_sets
            )
            # Use np.isin or create mask correctly
            set_mask = np.zeros(n_subjects, dtype=bool)
            for dataset_name in relevant_sets:
                # Create a temporary mask and combine with OR
                temp_mask = io_bundle.datasets == dataset_name
                print("temp maks shape: ", temp_mask.shape)
                set_mask = set_mask | temp_mask  # Use regular OR, not in-place
        else:
            set_mask = np.ones(n_subjects, dtype=bool)

        # Filter by ignore lists
        ignore_mask = np.ones(n_subjects, dtype=bool)
        for sub_idx in range(n_subjects):
            dataset_name = io_bundle.datasets[sub_idx][0]
            subject_id = io_bundle.subject_ids[sub_idx][0]
            if dataset_name in self.ignore_ids:
                if subject_id in self.ignore_ids[dataset_name]:
                    ignore_mask[sub_idx] = False

        # Combine masks
        final_mask = set_mask & ignore_mask

        print(f"io bundle X shape: {io_bundle.X.shape}")
        print(f"io bundle y shape: {io_bundle.y.shape}")
        print(f"set mask shape: {set_mask.shape}, num kept: {np.sum(set_mask)}")
        print(
            f"ignore mask shape: {ignore_mask.shape}, num kept: {np.sum(ignore_mask)}"
        )
        print(f"mask shape: {final_mask.shape}, num kept: {np.sum(final_mask)}")

        return (
            io_bundle.X[final_mask],
            io_bundle.y[final_mask],
            io_bundle.subject_ids[final_mask],
            io_bundle.datasets[final_mask],
        )

    def _run_loo(self, X, y, subject_ids, dataset_names):
        """Run leave-one-out cross-validation."""
        return leave_one_out_with_scorer(
            model_factory=self.model_factory,
            X_data=X,
            y_data=y,
            subject_ids=subject_ids,
            dataset_names=dataset_names,
            scorer=self.scorer,
            training_sets=self.cv_config.training_sets,
            testing_sets=self.cv_config.testing_sets,
            initial_lr=self.training_config.lr,
            weight_decay=self.training_config.weight_decay,
            epochs=self.training_config.epochs,
            batch_size=self.training_config.batch_size,
            callbacks_factory=self._get_callbacks,
            verbose=1,
        )

    def _run_lko(self, X, y, subject_ids, dataset_names):
        """Run leave-k-out cross-validation."""
        if self.cv_config.leave_k_out is None:
            raise ValueError("leave_k_out must be specified for LKO cross-validation")

        return leave_k_out_with_scorer(
            model_factory=self.model_factory,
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
            model_factory=self.model_factory,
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
                self.plotter.update_plots_from_csv(csv_path)
