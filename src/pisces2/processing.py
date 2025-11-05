"""Provides a set of preprocessing functions for use with models defined here. Users can combine these to form (pre)processing pipelines of their own design.

To avoid re-inventing the wheel, we use sklearn's Pipeline class to chain together preprocessing steps.  This class requires only a .fit and a .transform method for each step in the pipeline.
"""

from typing import Callable
import numpy as np
from keras import layers, Model
from sklearn.pipeline import Pipeline


from pisces2.model_io import ModelIOBundle
import senpy


class ProcessingStep:
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ProcessingStep":
        raise NotImplementedError("Override fit method in subclass")

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Override transform method in subclass")


class Resampling(ProcessingStep):
    def __init__(
        self,
        target_hz: float,
    ):
        self.target_hz = target_hz

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Resampling":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        accel_resampled = senpy.resample_accelerometer(
            timestamps=X[..., 0],
            x=X[..., 1],
            y=X[..., 2],
            z=X[..., 3],
            target_fs=self.target_hz,
        )

        # return in shape (n_samples, 3)
        return np.vstack([accel_resampled.x, accel_resampled.y, accel_resampled.z]).T


class ComputeJerk(ProcessingStep):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ComputeJerk":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        times, jerk = senpy.compute_jerk(
            timestamps=X[..., 0],
            x=X[..., 1],
            y=X[..., 2],
            z=X[..., 3],
        )

        # return in shape (n_samples, 3)
        return np.vstack([jerk.jerk_x, jerk.jerk_y, jerk.jerk_z]).T


class ComputeSpectrogram(ProcessingStep):
    def __init__(
        self,
        sample_rate_hz: float,
        n_fft: int = 256,
        hop_length: int = 128,
    ):
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_length = hop_length

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ComputeSpectrogram":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        spectrograms = []
        for i in range(X.shape[0]):
            spec = senpy.compute_spectrogram(
                signal=X[i],
                sample_rate_hz=self.sample_rate_hz,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            spectrograms.append(spec.Sxx)
        return np.stack(spectrograms, axis=0)
