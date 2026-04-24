"""Composable data preparation pipeline for pisces2.

Provides atomic functions for loading, extracting, filtering, normalizing,
and combining ModelIOBundles — usable independently of CVOrchestrator.

Typical usage::

    from pisces2.data_pipeline import extract_all_bundles, normalize_and_combine, filter_bundles

    bundles = extract_all_bundles(data_sets, proc_config, cache_dir=Path("feature_cache"))
    train = filter_bundles(bundles, include_datasets=["healthy"])
    test  = filter_bundles(bundles, include_datasets=["dreamt"])

    train_io = normalize_and_combine(train, proc_config, 1024, 512, fit=True)
    test_io  = normalize_and_combine(test,  proc_config, 1024, 512, fit=False)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import pisces2.data_sets as pds
import pisces2.processing as proc
from pisces2 import utils
from pisces2.configuration import ProcessingConfig
from pisces2.data_sets import DataSetObject
from pisces2.model_io import ModelIOBundle
from pisces2.processing import NamedDF


def extract_subject_bundle(
    named_df: NamedDF,
    processing_config: ProcessingConfig,
    cache_dir: Path | None = None,
) -> ModelIOBundle:
    """Extract features for a single subject, returning a 1-subject ModelIOBundle.

    Uses NPZ cache when available. Returns unnormalized, unpadded features
    with shape ``X=(1, T, F)``, ``y=(1, T)``.

    Args:
        named_df: Raw data for one subject (from ``proc.load_data``).
        processing_config: Feature extraction settings.
        cache_dir: Directory for NPZ feature caches. ``None`` disables caching.

    Returns:
        A single-subject ModelIOBundle.
    """
    subject_id = named_df.subject_id
    dataset_name = named_df.data_set_name

    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / proc.get_features_cache_name(dataset_name, subject_id)
        os.makedirs(cache_dir / "plots", exist_ok=True)

    if cache_path is not None and cache_path.exists():
        print(f"Loading cached features for {dataset_name} subject {subject_id}")
        return ModelIOBundle.from_npz(cache_path)

    aligned = proc.align_and_mask(named_df)
    accel_np = aligned.accel_df.to_numpy()
    features = processing_config.apply(
        accel_np,
        normalize=False,
        padding=False,
        save_plots_to=(
            None if cache_path is None
            else (cache_dir / "plots" / f"{dataset_name}_{subject_id}.png")
        ),
    )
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

    return bundle


def extract_all_bundles(
    data_sets: List[DataSetObject],
    processing_config: ProcessingConfig,
    cache_dir: Path | None = None,
) -> List[ModelIOBundle]:
    """Load data and extract features for all subjects across all datasets.

    Returns a list of single-subject ModelIOBundles (unnormalized, unpadded).
    Each bundle has ``X=(1, T_i, F)``, ``y=(1, T_i)``.

    Args:
        data_sets: Dataset objects to load from.
        processing_config: Feature extraction settings.
        cache_dir: Base feature-cache directory (before type/Hz resolution).
            Pass ``cv_config.feature_cache_dir`` and this function will resolve
            the full path. ``None`` disables caching.

    Returns:
        List of single-subject ModelIOBundles.
    """
    resolved_cache = proc.resolve_feature_cache_dir(processing_config, cache_dir)
    if resolved_cache is not None:
        resolved_cache.mkdir(parents=True, exist_ok=True)

    data_tuples = proc.load_data(data_sets, cache_dir=resolved_cache)

    bundles: List[ModelIOBundle] = []
    for named_df in data_tuples:
        bundle = extract_subject_bundle(named_df, processing_config, cache_dir=resolved_cache)
        bundles.append(bundle)

    return bundles


def normalize_and_combine(
    bundles: List[ModelIOBundle],
    processing_config: ProcessingConfig,
    target_X_length: int,
    target_Y_length: int | None = None,
    num_classes: int | None = None,
    fit: bool = True,
) -> ModelIOBundle:
    """Normalize, pad, and combine single-subject bundles into one ModelIOBundle.

    Args:
        bundles: List of single-subject bundles (as from ``extract_all_bundles``).
        processing_config: Must have ``target_X_length`` set. When ``fit=False``,
            must already have ``norm_stats`` populated.
        target_X_length: Pad/truncate X time axis to this length.
        target_Y_length: Pad/truncate y time axis to this length.
            Defaults to ``target_X_length // 2`` when ``None``.
        num_classes: If provided, remap y to this many sleep stages.
        fit: If ``True``, fit normalization stats on these bundles (training path).
            If ``False``, use existing ``processing_config.norm_stats`` (inference path).

    Returns:
        Combined ModelIOBundle with ``X=(B, target_X_length, F)``,
        ``y=(B, target_Y_length)``.
    """
    if len(bundles) == 0:
        raise ValueError("No bundles to combine")

    # Ensure processing_config has the right target lengths for fit_transform/transform
    old_target_X = processing_config.target_X_length
    processing_config.target_X_length = target_X_length

    # Build (features, dataset_name) pairs for ProcessingConfig
    recordings = []
    all_y = []
    all_datasets = []
    all_subject_ids = []
    for bundle in bundles:
        recordings.append((bundle.X[0], bundle.datasets[0]))
        all_y.append(bundle.y[0])
        all_datasets.append(bundle.datasets[0])
        all_subject_ids.append(bundle.subject_ids[0])

    if fit:
        X = processing_config.fit_transform(recordings)
    else:
        X = processing_config.transform(recordings)

    # Restore original target_X_length in case caller reuses the config
    processing_config.target_X_length = old_target_X

    if target_Y_length is None:
        target_Y_length = target_X_length // 2

    y_padded = np.stack([
        utils.pad_or_truncate(yi, target_length=target_Y_length, pad_value=-2, axis=0)
        for yi in all_y
    ])

    freqs = None
    if (processing_config.fmax is not None) and X.ndim > 2:
        freqs = np.linspace(processing_config.fmin, processing_config.fmax, X.shape[2])

    io_bundle = ModelIOBundle(
        X=X,
        y=y_padded,
        time=None,
        freq=freqs,
        datasets=np.array(all_datasets),
        subject_ids=np.array(all_subject_ids),
    )

    if num_classes is not None:
        io_bundle.y = io_bundle.y_for_n_classes(num_classes)

    return io_bundle


def filter_bundles(
    bundles: List[ModelIOBundle],
    include_datasets: List[str] | None = None,
    exclude_ids: Dict[str, List[str]] | None = None,
) -> List[ModelIOBundle]:
    """Filter a list of single-subject bundles by dataset and/or subject ID.

    Args:
        bundles: List of single-subject ModelIOBundles.
        include_datasets: Keep only bundles whose dataset is in this list.
            ``None`` keeps all datasets.
        exclude_ids: Map of ``{dataset_name: [subject_ids_to_skip]}``.

    Returns:
        Filtered list of ModelIOBundles.
    """
    result = []
    for bundle in bundles:
        dataset = bundle.datasets[0]
        subject_id = bundle.subject_ids[0]

        if include_datasets is not None and dataset not in include_datasets:
            continue
        if exclude_ids and dataset in exclude_ids and subject_id in exclude_ids[dataset]:
            continue

        result.append(bundle)
    return result
