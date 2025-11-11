from typing import Callable
from enum import Enum, auto

import numpy as np

import senpy

SpectrogramCallable = Callable[[senpy.SpectrogramResult], np.ndarray]


class FrequencyFeature:
    """Each case specifies an operation to be performed on a spectrogram. They assume the spectrogram is in shape (n_epochs, n_frequencies). This is the format returned by senpy.compute_spectrogram."""

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        raise NotImplementedError()


class FrequencyCallable(FrequencyFeature):
    """Apply a custom callable to the spectrogram."""

    def __init__(self, func: SpectrogramCallable):
        self.func = func

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        return self.func(spectrogram_result)


class SpectrogramFeature(FrequencyFeature):
    """Return the full spectrogram as is. Optionally apply frequency band filtering."""

    def __init__(self, min_freq: float | None = None, max_freq: float | None = None):
        self.min_freq = min_freq
        self.max_freq = max_freq

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Apply frequency band filtering if min_freq and max_freq are specified
        frequency_filter = np.ones(spectrogram_result.Sxx.shape[1], dtype=bool)
        if self.min_freq is not None:
            frequency_filter &= spectrogram_result.frequencies >= self.min_freq
        if self.max_freq is not None:
            frequency_filter &= spectrogram_result.frequencies <= self.max_freq
        return spectrogram_result.Sxx[:, frequency_filter]


class FrequencySum(FrequencyFeature):
    """Sum the spectrogram across frequencies."""

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Sum across frequency axis (axis=1)
        return np.sum(spectrogram_result.Sxx, axis=1)


class FrequencyBandAverage(FrequencyFeature):
    """Average the spectrogram across a specified frequency band."""

    def __init__(self, fmin: float, fmax: float):
        self.fmin = fmin
        self.fmax = fmax

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Find indices corresponding to fmin and fmax
        freq_indices = np.where(
            (spectrogram_result.frequencies >= self.fmin)
            & (spectrogram_result.frequencies <= self.fmax)
        )[0]
        # Average across the selected frequency band (axis=1)
        return np.mean(spectrogram_result.spectrogram[:, freq_indices], axis=1)


class FrequencyIndex(FrequencyFeature):
    """Extract a specific frequency index from the spectrogram."""

    def __init__(self, index: int):
        self.index = index

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Extract the specified frequency index
        return spectrogram_result.Sxx[:, self.index]


class FrequencyBandPeaks(FrequencyFeature):
    """Find the peak frequency within a specified band for each epoch."""

    def __init__(self, fmin: float, fmax: float):
        self.fmin = fmin
        self.fmax = fmax

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # # Find indices corresponding to fmin and fmax
        freq_indices = np.where(
            (spectrogram_result.frequencies >= self.fmin)
            & (spectrogram_result.frequencies <= self.fmax)
        )[0]
        # # Find peak frequency index within the band for each epoch
        # peak_indices = np.argmax(
        #     spectrogram_result.Sxx[:, freq_indices], axis=1
        # )
        # spectrogram_result.Sxx = 10 * np.log10(spectrogram_result.Sxx + 1e-10)
        peak_freqs = spectrogram_result.find_peaks(
            prominence_threshold=0.1, freq_min=self.fmin, freq_max=self.fmax
        )

        from scipy import signal

        sxx_max = np.max(spectrogram_result.Sxx[:, freq_indices], axis=1)
        sxx_min = np.min(spectrogram_result.Sxx[:, freq_indices], axis=1)
        sxx_range = sxx_max - sxx_min + 1e-10
        peak_idx = signal.find_peaks(
            spectrogram_result.Sxx[:, freq_indices], prominence=0.1 * sxx_range
        )[0]

        smooth_peak_freqs = senpy.gaussian_filter_1d(peak_freqs, sigma=2.0)
        return smooth_peak_freqs
        # return peak_freqs


class HeartRateFeature(FrequencyBandPeaks):
    """Extract heart rate feature from spectrogram."""

    def __init__(self):
        # Typical heart rate band: 30 BPM to 120 BPM
        super().__init__(fmin=30 / 60, fmax=120 / 60)


def get_feature_by_name(name: str, **kwargs) -> FrequencyFeature | None:
    """Factory function to get feature extractor by name."""
    feature_classes = {
        "SpectrogramFeature": SpectrogramFeature,
        "spectrogram": SpectrogramFeature,
        "FrequencySum": FrequencySum,
        "frequency_sum": FrequencySum,
        "FrequencyBandAverage": FrequencyBandAverage,
        "frequency_band_average": FrequencyBandAverage,
        "FrequencyIndex": FrequencyIndex,
        "frequency_index": FrequencyIndex,
        "FrequencyBandPeaks": FrequencyBandPeaks,
        "frequency_band_peaks": FrequencyBandPeaks,
        "HeartRateFeature": HeartRateFeature,
        "heart_rate": HeartRateFeature,
    }
    if name not in feature_classes:
        return None
    return feature_classes[name](**kwargs)
