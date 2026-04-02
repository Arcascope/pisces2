"""Cross-validation orchestration for modular pisces2 architecture.

This module coordinates the CV loop, model training, and logging using
the modular components from pisces2.models, pisces2.cv_scorer, and
pisces2.cross_validation.
"""

import os
from pathlib import Path
from datetime import datetime
from typing import List, Callable, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import keras

from pisces2 import constants, utils
from pisces2.live_plotting import LiveCVPlotter
import pisces2.processing as proc
import pisces2.data_sets as pds
from pisces2.configuration import ModelConfig, CrossValidationConfig, TrainingConfig, ProcessingConfig
from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig, MetricSpec
from pisces2.scoring import CSVLogger
from pisces2.cross_validation import (
    k_fold_with_scorer,
    leave_one_out_with_scorer,
    leave_one_out_with_logger,
    lr_scheduler_callback,
)
from pisces2.model_io import ModelIOBundle
from pisces2.data_sets import DataSetObject
from pisces2.utils import get_git_commit_hash
from pisces2.models import get_model_analyzer
from typing import Tuple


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
        processing_config: Optional[ProcessingConfig] = None,
        shard_residue: Optional[int] = None,
        shard_mod: Optional[int] = None,
        scorer: Optional[CSVLogger] = None,
    ):
        self.model_factory = model_config.make_model
        self.model_config = model_config
        self.cv_config = cv_config
        self.training_config = training_config
        self.data_sets = data_sets
        self.ignore_ids = ignore_ids or {}
        self.shard_residue = shard_residue
        self.shard_mod = shard_mod

        self.processing_config = processing_config or ProcessingConfig(
            type=constants.DEFAULT_FEATURES
        )
        # Fill padding lengths from model config if not set on the processing config
        if self.processing_config.target_X_length is None:
            self.processing_config.target_X_length = model_config.x_length
        if self.processing_config.target_Y_length is None:
            self.processing_config.target_Y_length = model_config.y_length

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

        # Use caller-provided scorer, or build default CrossValidationScorer
        if scorer is not None:
            self.scorer = scorer
        else:
            self._setup_scorer()

    @property
    def feature_cache_dir(self) -> Path | None:
        if self.cv_config.feature_cache_dir is None:
            return None
        return self.cv_config.feature_cache_dir / self.processing_config.type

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
            DataFrame containing CV results for all folds.
            When using a MetricCSVLogger, reads the CSV back into a DataFrame.
        """
        from pisces2.scoring import MetricCSVLogger

        print("\n" + "=" * 80)
        print("PREPARING DATA")
        print("=" * 80)

        # 1. Prepare data — fits processing_config norm_stats as a side effect
        io_bundle = self._prepare_data()

        # 2. Save configs now that processing_config has fitted norm_stats
        self._save_configs()

        # 2. Filter subjects based on training/testing sets and ignore lists
        filtered_io = self._filter_subjects(io_bundle)

        print(f"\nTotal subjects after filtering: {len(io_bundle.subject_ids)}")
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
                    filtered_io, mc_iter=mc_iter
                )
            elif self.cv_config.cv_type in ["KFOLD", "K_FOLD"]:
                k = self.cv_config.leave_k_out
                if k is None:
                    raise ValueError("cv_type=KFOLD requires leave_k_out to specify the number of folds.")
                results = self._run_k_fold(
                    filtered_io, k=k, mc_iter=mc_iter
                )
            else:
                raise ValueError(f"Unknown cv_type: {self.cv_config.cv_type}")

        # 6. Create final visualizations if plotter is available
        if self.plotter:
            self._update_visualizations()

        if isinstance(self.scorer, MetricCSVLogger):
            if self.scorer.has_output_dir:
                return pd.read_csv(self.scorer.filepath)
            return pd.DataFrame()
        return results.results

    def _prepare_data(self) -> ModelIOBundle:
        """Extract features per subject (with caching), normalize, and combine."""
        cache_dir = proc.resolve_feature_cache_dir(
            self.processing_config, self.cv_config.feature_cache_dir
        )
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

        # load_data skips CSV loading for subjects with existing NPZ caches
        data_tuples = proc.load_data(self.data_sets, cache_dir=cache_dir)

        all_features: List[Tuple[np.ndarray, str]] = []
        all_y: List[np.ndarray] = []
        all_datasets: List[str] = []
        all_subject_ids: List[str] = []

        for named_df in data_tuples:
            subject_id = named_df.subject_id
            dataset_name = named_df.data_set_name

            cache_path = None
            if cache_dir is not None:
                cache_path = cache_dir / proc.get_features_cache_name(
                    dataset_name, subject_id
                )
                os.makedirs(cache_dir / "plots", exist_ok=True)


            if cache_path is not None and cache_path.exists():
                print(f"Loading cached features for {dataset_name} subject {subject_id}")
                bundle = ModelIOBundle.from_npz(cache_path)
                features = bundle.X[0]  # (T, F)
                y = bundle.y[0]         # (T,)
            else:
                aligned = proc.align_and_mask(named_df)
                accel_np = aligned.accel_df.to_numpy()
                features = self.processing_config.apply(accel_np,
                                                        normalize=False,
                                                        padding=False, 
                                                        save_plots_to=None if cache_path is None else (cache_dir / "plots" / f"{dataset_name}_{subject_id}.png"))
                y = aligned.psg_df[pds.PSG_COL].to_numpy()
                bundle = ModelIOBundle(
                    X=features[None],
                    y=y[None],
                    time=None,
                    datasets=np.array([dataset_name]),
                    subject_ids=np.array([subject_id]),
                )
                if cache_path is not None:
                    bundle.save_npz(cache_path)
                    print(f"Cached features for {dataset_name} subject {subject_id}")

            all_features.append((features, dataset_name))
            all_y.append(y)
            all_datasets.append(dataset_name)
            all_subject_ids.append(subject_id)

        # fit_transform: fits per-dataset norm stats, normalizes, pads → (B, target_X_length, F)
        X = self.processing_config.fit_transform(all_features)

        target_y = self.processing_config.target_Y_length
        if target_y is None:
            target_y = (
                self.processing_config.target_X_length // 2
                if self.processing_config.target_X_length
                else max(yi.shape[0] for yi in all_y)
            )
        y_padded = np.stack([
            utils.pad_or_truncate(yi, target_length=target_y, pad_value=-2, axis=0)
            for yi in all_y
        ])

        freqs = None
        if (self.processing_config.fmax is not None) and X.ndim > 2:
            freqs = np.linspace(self.processing_config.fmin,
                                self.processing_config.fmax,
                                X.shape[2])
        io_bundle = ModelIOBundle(
            X=X,
            y=y_padded,
            time=None,
            freq=freqs,
            datasets=np.array(all_datasets),
            subject_ids=np.array(all_subject_ids),
        )
        io_bundle.y = io_bundle.y_for_n_classes(self.model_config.num_classes)
        return io_bundle

    def _filter_subjects(self, io_bundle: ModelIOBundle) -> ModelIOBundle:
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

        return ModelIOBundle(
            X=io_bundle.X[final_mask],
            y=io_bundle.y[final_mask],
            time=io_bundle.time,
            freq=io_bundle.freq,
            subject_ids=io_bundle.subject_ids[final_mask],
            datasets=io_bundle.datasets[final_mask]
        )

    def _run_loo(self, io_bundle: ModelIOBundle, mc_iter: int = 0):
        """Run leave-one-out cross-validation."""
        from pisces2.scoring import MetricCSVLogger

        fit_seed = self.training_config.run_seed
        if fit_seed is not None and mc_iter is not None:
            fit_seed += mc_iter

        common_kwargs = dict(
            model_factory=self.model_factory,
            io_bundle=io_bundle,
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
            fmin=self.processing_config.fmin,
            fmax=self.processing_config.fmax
        )

        if isinstance(self.scorer, MetricCSVLogger):
            return leave_one_out_with_logger(
                logger=self.scorer,
                plotter=self.plotter,
                psg_dt_minutes=getattr(self.model_config, "psg_dt_minutes", 0.5),
                **common_kwargs,
            )
        return leave_one_out_with_scorer(
            scorer=self.scorer, **common_kwargs
        )
    
    def _run_k_fold(self, io_bundle: ModelIOBundle, k: int, mc_iter: int = 0):
        fit_seed = self.training_config.run_seed
        if fit_seed is not None and mc_iter is not None:
            fit_seed += mc_iter
        return k_fold_with_scorer(
            k=k,
            model_factory=self.model_factory,
            io_bundle=io_bundle,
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
        """Save model, CV, and processing configs to JSON for reproducibility."""
        print("\nSaving configurations...")
        self.model_config.to_json(self.output_dir / "model_config.json")
        self.cv_config.to_json(self.output_dir / "cv_config.json")
        self.processing_config.to_json(self.output_dir / "processing_config.json")
        print(f"  Saved model_config.json")
        print(f"  Saved cv_config.json")
        print(f"  Saved processing_config.json")

    def _update_visualizations(self):
        """Update live visualizations (if plotter is available)."""
        if self.plotter:
            csv_path = (
                self.output_dir
                / f"cv_results_{self.model_config.num_classes}_stages.csv"
            )
            if csv_path.exists():
                self.plotter.update_plots_from_csv(csv_path)
