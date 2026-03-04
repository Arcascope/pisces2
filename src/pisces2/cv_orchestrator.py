"""Cross-validation orchestration for modular pisces2 architecture.

This module coordinates the CV loop, model training, and logging using
the modular components from pisces2.models, pisces2.cv_scorer, and
pisces2.cross_validation.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Callable, Dict, Optional
import numpy as np
import pandas as pd
import keras

from pisces2 import constants
from pisces2.live_plotting import LiveCVPlotter
import pisces2.processing as proc
from pisces2.configuration import ModelConfig, CrossValidationConfig, TrainingConfig
from pisces2.constants import PSG_MAPPING_WLDR, PSG_MAPPING_WNR, PSG_MAPPING_WS
from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.cross_validation import (
    leave_one_out_with_scorer,
    lr_scheduler_callback,
)
from pisces2.model_io import ModelIOBundle
from pisces2.data_sets import DataSetObject
from pisces2.utils import get_git_commit_hash
from pisces2.models import get_model_analyzer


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
        diagnosis_csv: str | Path | None = None,
        processing_type: Optional[str] = None,
        processing_kwargs: dict = {},
        shard_residue: Optional[int] = None,
        shard_mod: Optional[int] = None,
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
        self.processing_type = processing_type or constants.DEFAULT_FEATURES
        self.processing_kwargs = processing_kwargs
        self.shard_residue = shard_residue
        self.shard_mod = shard_mod

        # Set up directories
        self._setup_directories()

        # Optionally set up live plotting
        self.plotter = None
        if make_plots:
            self.shard_output_dir.mkdir(parents=True, exist_ok=True)
            self.plotter = LiveCVPlotter(
                output_dir=self.shard_output_dir,
                diagnosis_csv=diagnosis_csv,
                title_tag=title_tag,
            )

        # Optionally set up model analysis (extensible; returns None for unsupported models)
        self.model_analyzer = None
        if make_plots:
            self.model_analyzer = get_model_analyzer(
                config=model_config,
                output_dir=self.shard_output_dir,
            )

        # Initialize scorer
        self._setup_scorer()

    @property
    def feature_cache_dir(self) -> Path | None:
        if self.cv_config.feature_cache_dir is None:
            return None
        return self.cv_config.feature_cache_dir / self.processing_type

    @property
    def shard_output_dir(self) -> Path:
        """Per-shard output directory for scorer and plotter artifacts.

        Returns output_dir unchanged when not sharding, or
        output_dir/shards/<R>_of_<N>/ when both shard params are set.
        """
        if self.shard_mod is not None and self.shard_residue is not None:
            return self.output_dir / "shards" / f"{self.shard_residue}_of_{self.shard_mod}"
        return self.output_dir

    def _setup_directories(self):
        """Create output directories based on configuration."""
        self.output_dir = self._build_output_path()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.training_artifacts = self.output_dir / "training_artifacts"
        self.training_artifacts.mkdir(exist_ok=True)

        # Set up feature cache if not specified
        if self.cv_config.feature_cache_dir is None:
            self.cv_config.feature_cache_dir = self.output_dir.parent / "feature_cache"
        self.feature_cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"Output directory: {self.output_dir}")
        print(f"Feature cache: {self.feature_cache_dir}")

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
        )

        scorer_output_dir = self.shard_output_dir
        scorer_output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = scorer_output_dir / f"cv_results_{self.model_config.num_classes}_stages.csv"

        self.scorer = CrossValidationScorer(
            output_dir=scorer_output_dir,
            config=scorer_config,
            custom_metrics=[],
            plotter=self.plotter,
            model_analyzer=self.model_analyzer,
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

        for mc_iter in range(self.cv_config.mc_iterations):
            progress_str = f"{mc_iter + 1} / {self.cv_config.mc_iterations}"
            print(f"\n=== MC_LOO Iteration {progress_str} ===\n")
            if self.cv_config.cv_type == "LOO":
                results = self._run_loo(
                    X, y, subject_ids, dataset_names, mc_iter=mc_iter
                )
            elif self.cv_config.cv_type == "LKO":
                results = self._run_lko(
                    X, y, subject_ids, dataset_names, mc_iter=mc_iter
                )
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

        io_bundle: ModelIOBundle

        # prepare_io appends "{fs}Hz/" to feature_cache_dir before writing/reading
        # cache files. Pass the same resolved path to load_data so it can skip
        # CSV loading for subjects that are already cached.
        fs = self.processing_kwargs.get("fs", 32.0)
        load_cache_dir = (
            self.feature_cache_dir / f"{fs}Hz"
            if self.feature_cache_dir is not None
            else None
        )
        loaded_sets = proc.load_data(
            self.data_sets,
            cache_dir=load_cache_dir,
        )

        io_bundle = proc.prepare_io(
            processing_type=self.processing_type,
            processing_kwargs=self.processing_kwargs,
            data_tuples=loaded_sets,
            feature_cache_dir=self.feature_cache_dir,
            target_x_length=self.model_config.x_length,
            target_y_length=self.model_config.y_length,
        )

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
        relevant_sets = set(
            self.cv_config.training_sets
            + self.cv_config.testing_sets
            + self.cv_config.validation_sets
        )
        if relevant_sets:
            # Use np.isin or create mask correctly
            set_mask = np.zeros(n_subjects, dtype=bool)
            for dataset_name in relevant_sets:
                # Create a temporary mask and combine with OR
                temp_mask = io_bundle.datasets == dataset_name
                print("temp mask shape: ", temp_mask.shape)
                set_mask = set_mask | temp_mask  # Use regular OR, not in-place
        else:
            set_mask = np.ones(n_subjects, dtype=bool)

        # Filter by ignore lists
        ignore_mask = np.ones(n_subjects, dtype=bool)
        for sub_idx in range(n_subjects):
            dataset_name = io_bundle.datasets[sub_idx]
            subject_id = io_bundle.subject_ids[sub_idx]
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

    def _run_loo(self, X, y, subject_ids, dataset_names, mc_iter: int = 0):
        """Run leave-one-out cross-validation."""
        fit_seed = self.training_config.run_seed
        if fit_seed is not None and mc_iter is not None:
            fit_seed += mc_iter
        return leave_one_out_with_scorer(
            model_factory=self.model_factory,
            X_data=X,
            y_data=y,
            subject_ids=subject_ids,
            dataset_names=dataset_names,
            scorer=self.scorer,
            training_sets=self.cv_config.training_sets,
            validation_sets=self.cv_config.validation_sets,
            testing_sets=self.cv_config.testing_sets,
            initial_lr=self.training_config.lr,
            weight_decay=self.training_config.weight_decay,
            epochs=self.training_config.epochs,
            batch_size=self.training_config.batch_size,
            callbacks_factory=self._get_callbacks,
            checkpoint_path_factory=self._get_checkpoint_path,
            verbose=1,
            fit_seed=fit_seed,
            shard_residue=self.shard_residue,
            shard_mod=self.shard_mod,
        )

    def _run_lko(self, X, y, subject_ids, dataset_names):
        """Run leave-k-out cross-validation."""
        raise NotImplementedError("LKO is not implemented at this time.")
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

    def _get_checkpoint_path(self, split_id: str) -> Path:
        return self.training_artifacts / f"{split_id}_best_model.keras"

    def _get_model_checkpoint_callback(
        self, split_id: str
    ) -> keras.callbacks.ModelCheckpoint:
        return keras.callbacks.ModelCheckpoint(
            self._get_checkpoint_path(split_id=split_id),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=0,
        )

    def _get_callbacks(self, split_id: str) -> List[keras.callbacks.Callback]:
        """Get Keras callbacks for training."""
        return lr_scheduler_callback()

    def _save_configs(self):
        """Save model and CV configs to JSON for reproducibility."""
        print("\nSaving configurations...")
        self.model_config.to_json(self.output_dir / "model_config.json")
        self.cv_config.to_json(self.output_dir / "cv_config.json")
        with open(self.output_dir / "processing_config.json", "w") as f:
            json.dump(
                {
                    "type": self.processing_type,
                    "kwargs": self.processing_kwargs,
                },
                f,
                indent=2,
            )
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
