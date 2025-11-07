"""Provides a set of preprocessing functions for use with models defined here. Users can combine these to form (pre)processing pipelines of their own design.
"""

from typing import Callable
import numpy as np
from keras import layers, Model
from sklearn.pipeline import Pipeline


from pisces2.model_io import ModelIOBundle
import pisces2.features as pf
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

    def transform(self, X: np.ndarray) -> senpy.AccelerometerData:
        accel_resampled = senpy.resample_accelerometer(
            timestamps=X[..., 0],
            x=X[..., 1],
            y=X[..., 2],
            z=X[..., 3],
            target_fs=self.target_hz,
        )
        return accel_resampled


class ComputeJerk(ProcessingStep):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ComputeJerk":
        return self

    def transform(self, accel: senpy.AccelerometerData) -> senpy.JerkData:
        times, jerk = senpy.compute_jerk(
            timestamps=accel.timestamps,
            x=accel.x,
            y=accel.y,
            z=accel.z,
        )

        return jerk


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

    def transform(self, jerk: senpy.JerkData) -> senpy.SpectrogramResult:
        spectrogram = senpy.compute_spectrogram(
            signal=jerk.jerk,
            fs=self.sample_rate_hz,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
        )
        return spectrogram


class GetFeatures(ProcessingStep):
    def __init__(
        self,
        features: list[str | pf.SPECTROGRAM_CALLABLE],
    ):
        feature_fns: list[pf.FrequencyFeature] = []
        for feat in features:
            fn: pf.FrequencyFeature
            if isinstance(feat, str):
                fn = pf.get_feature_by_name(name=feat)
            else:
                fn = feat
            feature_fns.append(fn)
            
        self.feature_fns = feature_fns

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FeatureExtraction":
        return self

    def transform(self, spectrogram: senpy.SpectrogramResult) -> np.ndarray:
        features = [fn.compute(spectrogram) for fn in self.feature_fns]
        features_stacked = np.stack(features, axis=-1)
        return features_stacked
