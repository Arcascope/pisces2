from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ProcessingConfig:
    """Portable, self-contained processing pipeline: raw accel (N, 4) → features (T, F).

    Supports fit/transform pattern for normalization reproducibility:

        proc = ProcessingConfig.from_json("config/processing/spectrogram.json")
        proc.fit([(accel_A, "healthy"), (accel_B, "healthy"), (accel_C, "hf_cleaned")])
        proc.to_json("spectrogram_fitted.json")  # saves stats too

        # Later, in a notebook:
        proc = ProcessingConfig.from_json("spectrogram_fitted.json")
        features = proc(accel_A, dataset="healthy")  # uses stored stats from full dataset

    accel arrays passed to fit() and __call__() must have shape (N, 4) with
    columns [t, x, y, z], where t is in microseconds (as loaded from CSV).
    """

    type: str
    fs: float = 32.0
    window_seconds: int = 32
    window_step_seconds: int = 15
    fmin: float = 0.0
    fmax: Optional[float] = None
    time_downsample_rate: int = 1
    normalization_mode: str = "znorm_axis0"
    feature_index: int = 0
    normalize_below: float = 4.0
    target_X_length: Optional[int] = None
    norm_stats: Optional[Dict[str, Dict[str, list]]] = field(default=None)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: Path | str) -> "ProcessingConfig":
        with open(path) as f:
            d = json.load(f)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict) -> "ProcessingConfig":
        """Handles both flat format and legacy {'type': ..., 'kwargs': {...}} format."""
        d = dict(d)
        if "kwargs" in d:
            kwargs = d.pop("kwargs")
            d.update(kwargs)
        # Only pass fields the dataclass knows about
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)

    def to_dict(self) -> dict:
        d: dict = {
            "type": self.type,
            "fs": self.fs,
            "window_seconds": self.window_seconds,
            "window_step_seconds": self.window_step_seconds,
            "fmin": self.fmin,
            "fmax": self.fmax,
            "time_downsample_rate": self.time_downsample_rate,
            "normalization_mode": self.normalization_mode,
            "feature_index": self.feature_index,
            "normalize_below": self.normalize_below,
            "target_X_length": self.target_X_length,
        }
        if self.norm_stats is not None:
            # Ensure numpy arrays are converted to lists for JSON serialization
            safe_stats: Dict[str, Dict[str, list]] = {}
            for dataset, stats in self.norm_stats.items():
                safe_stats[dataset] = {
                    "mean": np.asarray(stats["mean"]).tolist(),
                    "std": np.asarray(stats["std"]).tolist(),
                }
            d["norm_stats"] = safe_stats
        return d

    def to_json(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ------------------------------------------------------------------
    # Pipeline helpers
    # ------------------------------------------------------------------

    def _build_pipeline(self):
        """Build the processing pipeline (Resampling → Jerk → Spectrogram → Features)."""
        from pisces2.processing import spectrogram_based_features

        n_fft = int(self.fs * self.window_seconds)
        hop_length = int(self.fs * self.window_step_seconds)
        feature_kwargs = {
            "fmin": self.fmin,
            "fmax": self.fmax,
            "time_downsample_rate": self.time_downsample_rate,
        }
        return spectrogram_based_features(
            target_hz=self.fs,
            n_fft=n_fft,
            hop_length=hop_length,
            features=self.type.split(","),
            feature_kwargs=feature_kwargs,
        )

    def _extract_features(self, accel: np.ndarray) -> np.ndarray:
        """Run the pipeline on a single (N, 4) accel array. Returns (T, F) features."""
        pipeline = self._build_pipeline()
        features = pipeline.transform(accel)
        # Ensure 2D output
        if features.ndim == 1:
            features = features[:, np.newaxis]
        return features

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, recordings: List[Tuple[np.ndarray, str]]) -> None:
        """Compute and store per-dataset normalization stats.

        Args:
            recordings: List of (accel_array, dataset_name) tuples.
                accel_array has shape (N, 4) with columns [t, x, y, z].
        """
        # Extract features for all recordings, grouped by dataset
        dataset_features: dict = defaultdict(list)
        for accel, dataset_name in recordings:
            features = self._extract_features(accel)  # (T, F)
            dataset_features[dataset_name].append(features)

        if self.normalization_mode == "znorm_global":
            self._fit_global(dataset_features)
        elif self.normalization_mode == "znorm_axis1":
            # Per-sample normalization — no stored stats needed; computed at call time
            self.norm_stats = {}
        else:
            # znorm_axis0 or original_norm: per-dataset stats
            self._fit_per_dataset(dataset_features)

    def _fit_per_dataset(self, dataset_features: dict) -> None:
        norm_stats: Dict[str, Dict[str, list]] = {}
        for dataset_name, feature_list in dataset_features.items():
            all_X = np.concatenate(feature_list, axis=0)  # (total_T, F)
            all_X[np.isnan(all_X)] = 0.0
            region = all_X[:, self.feature_index] < self.normalize_below
            mean = np.mean(all_X[region], axis=0)
            if self.normalization_mode == "original_norm":
                std = np.mean(all_X[region], axis=0)
            else:
                std = np.std(all_X[region], axis=0)
            norm_stats[dataset_name] = {"mean": mean.tolist(), "std": std.tolist()}
        self.norm_stats = norm_stats

    def _fit_global(self, dataset_features: dict) -> None:
        all_X = np.concatenate(
            [feat for feats in dataset_features.values() for feat in feats], axis=0
        )
        all_X[np.isnan(all_X)] = 0.0
        region = all_X[:, self.feature_index] < self.normalize_below
        mean = np.mean(all_X[region], axis=0)
        std = np.std(all_X[region], axis=0)
        # Store global stats under every dataset key so __call__ can look up by dataset name
        norm_stats: Dict[str, Dict[str, list]] = {}
        for dataset_name in dataset_features:
            norm_stats[dataset_name] = {"mean": mean.tolist(), "std": std.tolist()}
        self.norm_stats = norm_stats

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def __call__(
        self,
        accel: np.ndarray,
        dataset: Optional[str] = None,
        padding: bool = False,
    ) -> np.ndarray:
        """Transform a single accel recording into model features.

        Args:
            accel: Shape (N, 4) array with columns [t, x, y, z].
                Timestamps (column 0) should be in microseconds.
            dataset: Dataset name used to look up stored normalization stats.
                Required to apply normalization (unless normalization_mode is
                "znorm_axis1", which normalizes per-sample at call time).
            padding: If True and target_X_length is set, pad/truncate the
                time axis to target_X_length.

        Returns:
            np.ndarray of shape (T, F) or (target_X_length, F).
        """
        features = self._extract_features(accel)  # (T, F)

        if self.normalization_mode == "znorm_axis1":
            # Per-sample: normalize across features (or across time if F==1)
            norm_axis = 0 if features.shape[1] == 1 else 1
            mean = np.mean(features, axis=norm_axis, keepdims=True)
            std = np.std(features, axis=norm_axis, keepdims=True)
            features = (features - mean) / (std + 1e-7)
        elif (
            dataset is not None
            and self.norm_stats is not None
            and dataset in self.norm_stats
        ):
            mean = np.array(self.norm_stats[dataset]["mean"])
            std = np.array(self.norm_stats[dataset]["std"])
            features[np.isnan(features)] = 0.0
            features = (features - mean) / (std + 1e-7)

        if padding and self.target_X_length is not None:
            from pisces2 import utils
            features = utils.pad_or_truncate(
                features, target_length=self.target_X_length, pad_value=0.0, axis=0
            )

        return features
