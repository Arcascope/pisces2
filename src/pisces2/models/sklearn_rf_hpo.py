"""
Sklearn-based hyperparameter optimization for Random Forests.

Uses GridSearchCV or RandomizedSearchCV with GroupKFold (subjects as groups)
so there is no data leakage across subject boundaries.

Supports sharding across hyperparameter combinations:
  --shard-mod N   : total shards
  --shard-residue R : this worker processes combinations where index % N == R

After all shard workers finish, the parent process calls
merge_hpo_shard_results() to produce a single ranked CSV.

Param names in the JSON config use pisces2 names (e.g. ``num_trees``) which
are automatically translated to sklearn names (e.g. ``n_estimators``).

Example HPO config JSON
-----------------------
{
    "param_grid": {
        "num_trees":                      [100, 200, 300, 500],
        "max_depth":                      [null, 5, 10, 20],
        "min_examples":                   [1, 5, 10],
        "num_candidate_attributes_ratio": [0.5, 0.7, 1.0],
        "bootstrap_size_ratio":           [0.8, 1.0]
    },
    "search_type": "grid",
    "cv_folds":    5,
    "scoring":     "roc_auc_ovr",
    "n_jobs":      1,
    "verbose":     1
}

For random search add:
    "search_type": "random",
    "n_iter": 50
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    ParameterGrid,
    RandomizedSearchCV,
)

from pisces2.model_io import ModelIOBundle
from pisces2.models.random_forests import RandomForest, RandomForestConfig


# ---------------------------------------------------------------------------
# Pisces2 → sklearn parameter name mapping
# ---------------------------------------------------------------------------

_PISCES2_TO_SKLEARN: Dict[str, str] = {
    "num_trees": "n_estimators",
    "max_depth": "max_depth",
    "min_examples": "min_samples_leaf",
    "bootstrap_size_ratio": "max_samples",
    "num_candidate_attributes_ratio": "max_features",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class SklearnRFHPOConfig:
    """Configuration for sklearn-based Random Forest HPO.

    Attributes
    ----------
    param_grid:
        Dict mapping pisces2 param names to lists of values to search.
        Supports ``null`` / ``None`` for params like ``max_depth``.
    search_type:
        ``"grid"`` (exhaustive, default) or ``"random"`` (sampled).
    n_iter:
        Number of iterations for random search (ignored for grid).
    cv_folds:
        Number of folds for GroupKFold cross-validation.
    scoring:
        Sklearn scoring string.  Defaults to ``"roc_auc_ovr"`` which works
        for both binary and multiclass.  For binary-only you can use
        ``"roc_auc"``.
    n_jobs:
        Parallelism inside each ``GridSearchCV`` / ``RandomizedSearchCV``
        call.  Keep at 1 when running multiple shard workers in parallel.
    verbose:
        Sklearn verbosity level passed to the searcher.
    """

    param_grid: Dict[str, List[Any]] = field(default_factory=dict)
    search_type: str = "grid"
    n_iter: int = 50
    cv_folds: int = 5
    scoring: str = "roc_auc_ovr"
    n_jobs: int = 1
    verbose: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> "SklearnRFHPOConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def from_json(cls, path: "Path | str") -> "SklearnRFHPOConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return {
            "param_grid": self.param_grid,
            "search_type": self.search_type,
            "n_iter": self.n_iter,
            "cv_folds": self.cv_folds,
            "scoring": self.scoring,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _translate_param_grid(
    pisces2_grid: Dict[str, List[Any]],
) -> Dict[str, List[Any]]:
    """Translate pisces2 param names → sklearn param names.

    ``None`` values (from JSON ``null``) are preserved as-is because sklearn
    params like ``max_depth=None`` mean "no limit".
    """
    sklearn_grid: Dict[str, List[Any]] = {}
    for key, values in pisces2_grid.items():
        sklearn_key = _PISCES2_TO_SKLEARN.get(key, key)
        # bootstrap_size_ratio >= 1.0 means "use all samples" → max_samples=None
        if key == "bootstrap_size_ratio":
            values = [None if v is None or v >= 1.0 else v for v in values]
        sklearn_grid[sklearn_key] = values
    return sklearn_grid


def _shard_combinations(
    all_combinations: List[Dict[str, Any]],
    shard_residue: int,
    shard_mod: int,
) -> List[Dict[str, Any]]:
    """Return the subset of combinations assigned to this shard."""
    return [p for i, p in enumerate(all_combinations) if i % shard_mod == shard_residue]


# ---------------------------------------------------------------------------
# Main HPO runner
# ---------------------------------------------------------------------------


def run_sklearn_rf_hpo(
    io_bundle: ModelIOBundle,
    base_config: RandomForestConfig,
    hpo_config: SklearnRFHPOConfig,
    output_dir: Path,
    shard_residue: Optional[int] = None,
    shard_mod: Optional[int] = None,
) -> dict:
    """Run sklearn-based HPO for a Random Forest model.

    Data is preprocessed once using the RF model's own ``make_input()``
    method (sliding-window flattening) and then passed to sklearn's
    ``GridSearchCV`` / ``RandomizedSearchCV``.

    Cross-validation uses ``GroupKFold`` with subjects as groups so no
    subject's data appears in both train and validation splits.

    Parameters
    ----------
    io_bundle:
        Prepared, filtered ``ModelIOBundle`` (training subjects only).
    base_config:
        Base ``RandomForestConfig`` — used for data-preprocessing parameters
        (``x_length``, ``y_length``, ``window``) and fixed estimator settings
        (``n_jobs``).  Params listed in ``hpo_config.param_grid`` will be
        overridden during search.
    hpo_config:
        HPO settings (search space, search type, scoring, …).
    output_dir:
        Directory where result CSVs and JSON files are written.
    shard_residue:
        Index of this shard worker (0 to shard_mod-1).  ``None`` = no sharding.
    shard_mod:
        Total number of shards.  ``None`` = no sharding.

    Returns
    -------
    dict with keys:
        ``best_params`` (sklearn names), ``best_score`` (float),
        ``cv_results`` (DataFrame).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Flatten X / y using the RF's own preprocessing
    # ------------------------------------------------------------------
    print("Preparing data for sklearn HPO...")
    rf_for_prep = RandomForest(config=base_config)
    train_data = rf_for_prep.make_input(io_bundle.X, io_bundle.y)
    X_flat = train_data[rf_for_prep.input_name]   # (B*T, F*W)
    y_flat = train_data[rf_for_prep.label_name]   # (B*T,)
    w_flat = train_data[rf_for_prep.mask_name]    # (B*T,)  0 = masked

    # Build group labels so GroupKFold splits by subject, not by sample
    n_subjects = len(io_bundle.subject_ids)
    n_time = base_config.y_length
    groups = np.repeat(np.arange(n_subjects), n_time)

    valid_mask = w_flat > 0
    print(f"  Data shape   : X={X_flat.shape}, y={y_flat.shape}")
    print(f"  Valid samples: {valid_mask.sum()} / {len(y_flat)}")
    print(f"  Unique labels: {np.unique(y_flat[valid_mask]).tolist()}")
    print(f"  Subjects     : {n_subjects}")

    # ------------------------------------------------------------------
    # 2. Build sklearn param grid
    # ------------------------------------------------------------------
    sklearn_param_grid = _translate_param_grid(hpo_config.param_grid)
    all_combinations = list(ParameterGrid(sklearn_param_grid))
    total = len(all_combinations)

    # ------------------------------------------------------------------
    # 3. Apply sharding
    # ------------------------------------------------------------------
    if shard_mod is not None and shard_residue is not None:
        shard_combos = _shard_combinations(all_combinations, shard_residue, shard_mod)
        print(
            f"\nShard {shard_residue}/{shard_mod}: "
            f"{len(shard_combos)}/{total} combinations"
        )
    else:
        shard_combos = all_combinations
        print(f"\nProcessing all {total} combinations")

    if not shard_combos:
        print("No combinations for this shard — nothing to do.")
        return {"best_params": None, "best_score": None, "cv_results": pd.DataFrame()}

    # ------------------------------------------------------------------
    # 4. Determine output filename tag
    # ------------------------------------------------------------------
    if shard_mod is not None and shard_residue is not None:
        shard_tag = f"shard_{shard_residue}_of_{shard_mod}"
    else:
        shard_tag = "full"

    # ------------------------------------------------------------------
    # 5. Build base estimator
    # Fixed sklearn params that are NOT in the search grid go here.
    # Params that ARE in the search grid must be omitted (sklearn will set
    # them per trial).
    # ------------------------------------------------------------------
    searched_sklearn_keys = set(sklearn_param_grid.keys())

    estimator_kwargs: Dict[str, Any] = {
        "class_weight": "balanced",
        "n_jobs": base_config.n_jobs,
    }
    # Inject fixed values for params not being searched
    fixed_mappings = {
        "n_estimators": base_config.num_trees,
        "max_depth": base_config.max_depth,
        "min_samples_leaf": base_config.min_examples,
        "max_samples": (
            None
            if base_config.bootstrap_size_ratio >= 1.0
            else base_config.bootstrap_size_ratio
        ),
        "max_features": base_config.num_candidate_attributes_ratio,
    }
    for k, v in fixed_mappings.items():
        if k not in searched_sklearn_keys:
            estimator_kwargs[k] = v

    base_estimator = RandomForestClassifier(**estimator_kwargs)

    # ------------------------------------------------------------------
    # 6. Cross-validation splitter
    # ------------------------------------------------------------------
    cv = GroupKFold(n_splits=min(hpo_config.cv_folds, n_subjects))

    # ------------------------------------------------------------------
    # 7. Build searcher
    # ------------------------------------------------------------------
    print(f"\nRunning {hpo_config.search_type} search — scoring: {hpo_config.scoring}")

    if hpo_config.search_type == "random":
        n_iter = hpo_config.n_iter
        if shard_mod is not None:
            n_iter = max(1, n_iter // shard_mod)
        searcher = RandomizedSearchCV(
            estimator=base_estimator,
            param_distributions=sklearn_param_grid,
            n_iter=min(n_iter, len(shard_combos)),
            cv=cv,
            scoring=hpo_config.scoring,
            n_jobs=hpo_config.n_jobs,
            verbose=hpo_config.verbose,
            random_state=shard_residue if shard_residue is not None else 42,
            refit=False,
            error_score="raise",
        )
    else:
        # GridSearchCV accepts a list of dicts where each dict has
        # single-element lists — giving exactly the shard's combinations.
        param_grid_for_cv = [{k: [v] for k, v in combo.items()} for combo in shard_combos]
        searcher = GridSearchCV(
            estimator=base_estimator,
            param_grid=param_grid_for_cv,
            cv=cv,
            scoring=hpo_config.scoring,
            n_jobs=hpo_config.n_jobs,
            verbose=hpo_config.verbose,
            refit=False,
            error_score="raise",
        )

    # ------------------------------------------------------------------
    # 8. Fit  (sample_weight passed through to each fold's estimator.fit)
    # ------------------------------------------------------------------
    searcher.fit(X_flat, y_flat, groups=groups, sample_weight=w_flat)

    # ------------------------------------------------------------------
    # 9. Collect & save results
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(searcher.cv_results_)
    results_df = results_df.sort_values("mean_test_score", ascending=False)

    csv_path = output_dir / f"hpo_results_{shard_tag}.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved results  : {csv_path}")

    best_idx = results_df.index[0]
    best_params = {
        k.removeprefix("param_"): results_df.loc[best_idx, k]
        for k in results_df.columns
        if k.startswith("param_")
    }
    best_score = float(results_df.loc[best_idx, "mean_test_score"])

    best_info = {
        "best_params_sklearn": best_params,
        "best_score": best_score,
        "scoring": hpo_config.scoring,
        "shard_residue": shard_residue,
        "shard_mod": shard_mod,
    }
    best_path = output_dir / f"hpo_best_{shard_tag}.json"
    with open(best_path, "w") as f:
        json.dump(best_info, f, indent=2, default=str)
    print(f"Saved best     : {best_path}")
    print(f"\nBest {hpo_config.scoring}: {best_score:.4f}")
    print(f"Best params    : {best_params}")

    return {
        "best_params": best_params,
        "best_score": best_score,
        "cv_results": results_df,
    }


# ---------------------------------------------------------------------------
# Merge shards
# ---------------------------------------------------------------------------


def merge_hpo_shard_results(output_dir: Path, shard_mod: int) -> dict:
    """Merge per-shard HPO result CSVs into a single ranked file.

    Parameters
    ----------
    output_dir:
        Directory that contains ``hpo_results_shard_*_of_*.csv`` files.
    shard_mod:
        Total number of shards (used to locate files).

    Returns
    -------
    dict with ``best_params``, ``best_score``, ``cv_results`` (DataFrame).
    """
    frames: List[pd.DataFrame] = []
    for r in range(shard_mod):
        p = output_dir / f"hpo_results_shard_{r}_of_{shard_mod}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
        else:
            print(f"  WARNING: missing shard file {p.name}")

    if not frames:
        print("No shard result files found — nothing to merge.")
        return {}

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("mean_test_score", ascending=False).reset_index(drop=True)

    merged_csv = output_dir / "hpo_results_merged.csv"
    merged.to_csv(merged_csv, index=False)
    print(f"Merged {len(frames)} shards → {merged_csv}")
    print(f"Total combinations evaluated: {len(merged)}")

    best_row = merged.iloc[0]
    param_cols = [c for c in merged.columns if c.startswith("param_")]
    best_params = {
        c.removeprefix("param_"): best_row[c] for c in param_cols
    }
    best_score = float(best_row["mean_test_score"])

    best_merged_path = output_dir / "hpo_best_merged.json"
    best_info = {
        "best_params_sklearn": best_params,
        "best_score": best_score,
        "rank": merged[["mean_test_score"] + param_cols]
        .head(10)
        .to_dict(orient="records"),
    }
    with open(best_merged_path, "w") as f:
        json.dump(best_info, f, indent=2, default=str)
    print(f"Saved merged best → {best_merged_path}")
    print(f"\nOverall best score: {best_score:.4f}")
    print(f"Overall best params: {best_params}")

    return {"best_params": best_params, "best_score": best_score, "cv_results": merged}
