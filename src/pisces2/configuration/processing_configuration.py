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

    Usage — feature extraction only (no normalization):
        proc = ProcessingConfig.from_json("config/processing/spectrogram.json")
        features = proc(accel_array, normalize=False)  # (T, F)

    Usage — normalize a single recording against itself (e.g. in a notebook):
        features = proc(accel_array, normalize=True)  # stats computed from this recording

    Usage — reproduce training-set normalization on a new recording:
        proc = ProcessingConfig.from_json("spectrogram_fitted.json")  # has norm_stats
        features = proc(accel_array, data_set_name="healthy")  # uses stored stats

    Usage — fit on a full dataset during training (called by CVOrchestrator):
        X = proc.fit_transform([(features_A, "healthy"), (features_B, "hf_cleaned"), ...])
        # → (B, target_X_length, F); also stores norm_stats in proc.norm_stats

    accel arrays passed to __call__() must have shape (N, 4) with columns
    [t, x, y, z], where t is in microseconds (as loaded from CSV).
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
    target_Y_length: Optional[int] = None
    norm_stats: Optional[Dict[str, Dict[str, list]]] = field(default=None)
    make_plots: bool = True
    jerk_diff: bool = True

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
        known = {f for f in cls.__dataclass_fields__}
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
            "target_Y_length": self.target_Y_length,
        }
        if self.norm_stats is not None:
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
    # Pipeline
    # ------------------------------------------------------------------

    @property
    def nfft(self) -> int:
        return int(self.fs * self.window_seconds)
    
    @property
    def hop_length(self) -> int:
        return int(self.fs * self.window_step_seconds)
    
    def get_frequencies(self) -> np.ndarray:
        all_freq = np.fft.rfftfreq(n=self.nfft, d=1/self.fs)
        filt_freq = all_freq >= self.fmin
        if self.fmax is not None:
            filt_freq &= all_freq <= self.fmax
        return all_freq[filt_freq]

    def _build_pipeline(self):
        """Build the processing pipeline.

        Supports two types:
        - "spectrogram": Resampling → Jerk → Spectrogram → Features
        - "nufft": (no resampling) Jerk → NUFFTSpectrogram → Features
        """
        feature_kwargs = {
            "fmin": self.fmin,
            "fmax": self.fmax,
            "time_downsample_rate": self.time_downsample_rate,
        }
        secoverlap = self.window_seconds - self.window_step_seconds
        from pisces2.processing import nufft_based_features

        if self.type == "nufft":

            return nufft_based_features(
                secperseg=self.window_seconds,
                secoverlap=secoverlap,
                features=["spectrogram"],
                target_fs=self.fs,
                feature_kwargs=feature_kwargs,
                use_diff=self.jerk_diff
            )
        else:
            return nufft_based_features(
                secperseg=self.window_seconds,
                secoverlap=secoverlap,
                features=self.type.split(","),
                target_fs=self.fs,
                feature_kwargs=feature_kwargs,
                use_diff=self.jerk_diff
            )
            # from pisces2.processing import spectrogram_based_features
            # return spectrogram_based_features(
            #     target_hz=self.fs,
            #     secperseg=self.window_seconds,
            #     secoverlap=secoverlap,
            #     features=,
            #     feature_kwargs=feature_kwargs,
            #     use_diff=self.jerk_diff
            # )

    def extract_features(self, accel: np.ndarray, save_plots_to: Path | None = None) -> np.ndarray:
        """Run the pipeline on a single (N, 4) accel array. Returns (T, F) features."""
        pipeline = self._build_pipeline()
        features = pipeline.plot_transform(accel, save_plots_to) \
            if save_plots_to is not None \
                else pipeline.transform(accel)
        if features.ndim == 1:
            features = features[:, np.newaxis]
        return features

    # ------------------------------------------------------------------
    # Normalize
    # ------------------------------------------------------------------

    def normalize(
        self,
        features: np.ndarray,
        data_set_name: Optional[str] = None,
    ) -> np.ndarray:
        """Apply normalization to a pre-extracted (T, F) feature array.

        Args:
            features: Shape (T, F).
            data_set_name: If None, normalizes this recording against itself (no stored
                stats needed). If provided, uses stored norm_stats for that dataset and
                raises RuntimeError if not yet fitted.

        Returns:
            Normalized (T, F) array.
        """
        features = features.copy()
        features[np.isnan(features)] = 0.0

        if self.normalization_mode == "none":
            return features

        if self.normalization_mode == "znorm_axis1":
            norm_axis = 0 if features.shape[1] == 1 else 1
            mean = np.mean(features, axis=norm_axis, keepdims=True)
            std = np.std(features, axis=norm_axis, keepdims=True)
            return (features - mean) / (std + 1e-7)

        if data_set_name is not None:
            # Use stored stats
            if self.norm_stats is None or data_set_name not in self.norm_stats:
                raise RuntimeError(
                    f"No normalization stats for dataset '{data_set_name}'. "
                    "Call fit_transform() first."
                )
            mean = np.array(self.norm_stats[data_set_name]["mean"])
            std = np.array(self.norm_stats[data_set_name]["std"])
        else:
            # Normalize this recording against itself
            mean, std = self._compute_stats(features)

        return (features - mean) / (std + 1e-7)

    def _compute_stats(self, all_X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute mean and std from the normalization region of all_X (total_T, F)."""
        region = all_X[:, self.feature_index] < self.normalize_below
        if not np.any(region):
            region = np.ones(len(all_X), dtype=bool)
        mean = np.mean(all_X[region], axis=0)
        if self.normalization_mode == "original_norm":
            std = np.mean(all_X[region], axis=0)
        else:
            std = np.std(all_X[region], axis=0)
        return mean, std

    # ------------------------------------------------------------------
    # Fit + transform
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        recordings: List[Tuple[np.ndarray, str]],
    ) -> np.ndarray:
        """Fit normalization stats and transform all recordings.

        Args:
            recordings: List of (features, dataset_name) where features is (T, F).
                These are pre-extracted feature arrays (as returned by extract_features
                or by __call__ with normalize=False).

        Returns:
            np.ndarray of shape (B, target_X_length, F) — normalized and padded.
            Raises ValueError if target_X_length is not set on the config.
        """
        if self.target_X_length is None:
            raise ValueError(
                "target_X_length must be set on ProcessingConfig before calling fit_transform."
            )

        # Group by dataset for fitting
        dataset_features: dict = defaultdict(list)
        for features, dataset_name in recordings:
            dataset_features[dataset_name].append(features)

        # Fit: compute and store norm_stats
        if self.normalization_mode == "none":
            self.norm_stats = {}
        elif self.normalization_mode == "znorm_global":
            self._fit_global(dataset_features)
        elif self.normalization_mode == "znorm_axis1":
            self.norm_stats = {}
        else:
            self._fit_per_dataset(dataset_features)

        # Transform: normalize and pad each recording
        from pisces2 import utils

        result = []
        for features, dataset_name in recordings:
            if self.normalization_mode == "none":
                normed = features
            else:
                normed = self.normalize(features, data_set_name=dataset_name)
            padded = utils.pad_or_truncate(
                normed, target_length=self.target_X_length, pad_value=0.0, axis=0
            )
            result.append(padded)

        return np.stack(result, axis=0)  # (B, target_X_length, F)

    def transform(
        self,
        recordings: List[Tuple[np.ndarray, str]],
    ) -> np.ndarray:
        """Normalize and pad recordings using already-fitted norm_stats.

        Like fit_transform() but skips fitting — uses existing self.norm_stats.
        Call fit_transform() first (or load a ProcessingConfig that already has
        norm_stats) before using this method.

        Args:
            recordings: List of (features, dataset_name) where features is (T, F).

        Returns:
            np.ndarray of shape (B, target_X_length, F) — normalized and padded.
        """
        if self.target_X_length is None:
            raise ValueError(
                "target_X_length must be set on ProcessingConfig before calling transform."
            )
        if (
            self.normalization_mode not in ("none", "znorm_axis1")
            and not self.norm_stats
        ):
            raise RuntimeError(
                "No norm_stats available. Call fit_transform() first or load a "
                "ProcessingConfig with pre-fitted stats."
            )

        from pisces2 import utils

        result = []
        for features, dataset_name in recordings:
            if self.normalization_mode == "none":
                normed = features
            else:
                normed = self.normalize(features, data_set_name=dataset_name)
            padded = utils.pad_or_truncate(
                normed, target_length=self.target_X_length, pad_value=0.0, axis=0
            )
            result.append(padded)

        return np.stack(result, axis=0)  # (B, target_X_length, F)

    def _fit_per_dataset(self, dataset_features: dict) -> None:
        norm_stats: Dict[str, Dict[str, list]] = {}
        for dataset_name, feature_list in dataset_features.items():
            all_X = np.concatenate(feature_list, axis=0)
            all_X[np.isnan(all_X)] = 0.0
            mean, std = self._compute_stats(all_X)
            norm_stats[dataset_name] = {"mean": mean.tolist(), "std": std.tolist()}
        self.norm_stats = norm_stats

    def _fit_global(self, dataset_features: dict) -> None:
        all_X = np.concatenate(
            [feat for feats in dataset_features.values() for feat in feats], axis=0
        )
        all_X[np.isnan(all_X)] = 0.0
        mean, std = self._compute_stats(all_X)
        norm_stats: Dict[str, Dict[str, list]] = {}
        for dataset_name in dataset_features:
            norm_stats[dataset_name] = {"mean": mean.tolist(), "std": std.tolist()}
        self.norm_stats = norm_stats

    def apply(
        self,
        accel_array: np.ndarray,
        data_set_name: Optional[str] = None,
        normalize: bool = True,
        padding: bool = False,
        save_plots_to: Path | None = None
    ) -> np.ndarray:
        """Transform a single accel recording into model features.

        Args:
            accel_array: Shape (N, 4) with columns [t, x, y, z].
                Timestamps (column 0) should be in microseconds.
            data_set_name: Dataset name for normalization lookup.
                - None + normalize=True: normalize against this recording itself.
                - Provided + normalize=True: use stored stats (raises if not fitted).
                - Ignored when normalize=False.
            normalize: If False, return raw extracted features with no normalization.
            padding: If True and target_X_length is set, pad/truncate time axis.

        Returns:
            np.ndarray of shape (T, F) or (target_X_length, F).
        """
        features = self.extract_features(accel_array, save_plots_to)

        if normalize:
            features = self.normalize(features, data_set_name=data_set_name)

        if padding and self.target_X_length is not None:
            from pisces2 import utils
            features = utils.pad_or_truncate(
                features, target_length=self.target_X_length, pad_value=0.0, axis=0
            )

        return features
