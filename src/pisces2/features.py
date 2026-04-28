"""Frequency-domain feature extraction from spectrograms for sleep classification.

Each feature class takes a ``senpy.SpectrogramResult`` (shape ``(n_epochs, n_frequencies)``)
and returns a 1-D or 2-D numpy array of extracted features.
"""

from pathlib import Path
from typing import Callable
from enum import Enum, auto

import numpy as np

import pisces2.data_sets as pds
import senpy

SpectrogramCallable = Callable[[senpy.SpectrogramResult], np.ndarray]


def plot_output(
    spectrogram_result: senpy.SpectrogramResult,
    freq_min: float | None,
    freq_max: float | None,
    saveto: Path,
    comparison_feature: np.ndarray | None = None,
    comparison_feature_label: str | None = None,
):
    import matplotlib.pyplot as plt

    if spectrogram_result.Sxx.size == 0:
        import warnings
        warnings.warn("Spectrogram has no data (Sxx is empty), skipping plot.")
        return

    filt_min = (
        freq_min if freq_min is not None else spectrogram_result.frequencies.min()
    )
    filt_max = (
        freq_max if freq_max is not None else spectrogram_result.frequencies.max()
    )
    freq_mask = (spectrogram_result.frequencies >= filt_min) & (
        spectrogram_result.frequencies <= filt_max
    )
    freq_plot = spectrogram_result.frequencies[freq_mask]
    sxx_plot = spectrogram_result.Sxx[:, freq_mask]

    fig = plt.figure(figsize=(30, 6))
    plt.imshow(
        10 * np.log10(sxx_plot.T + 1e-10),
        aspect="auto",
        origin="lower",
        extent=[
            spectrogram_result.times[0],
            spectrogram_result.times[-1],
            freq_plot[0],
            freq_plot[-1],
        ],
    )

    if comparison_feature is not None:
        feature_times = np.linspace(
            spectrogram_result.times[0],
            spectrogram_result.times[-1],
            comparison_feature.shape[0],
        )
        plt.plot(
            feature_times,
            comparison_feature,
            color="red",
            label=comparison_feature_label,
            alpha=0.6,
        )
    plt.savefig(saveto, dpi=300)
    plt.close(fig)


def plot_peaks(
    sxx_plot,
    freqs,
    peaks,
    max_peak_indices,
    all_peak_indices,
    n_peaks,
    tag: str,
):
    import matplotlib.pyplot as plt
    import os

    for i in range(sxx_plot.shape[0]):
        plt.figure(figsize=(15, 8))
        plt.plot(freqs, sxx_plot[i])
        n_i_peaks = n_peaks[i]
        # print("n_i_peaks:", n_i_peaks)
        i_peaks = all_peak_indices[i, :n_i_peaks]
        max_i = max_peak_indices[i]
        reported_peak = peaks[i]
        reported_peak_index = np.searchsorted(freqs, reported_peak)

        # Plot all peaks found
        plt.scatter(freqs[i_peaks], sxx_plot[i, i_peaks])

        # Plot max peak found
        plt.scatter([freqs[max_i]], [sxx_plot[i, max_i]], marker="x", c="red")

        plt.scatter(
            [reported_peak],
            [sxx_plot[i, reported_peak_index]],
            marker="*",
            c="black",
            s=65,
        )
        plt.title(f"Epoch {i} Spectrogram Slice with Peaks")
        plt.xlabel("Frequency (Hz)")
        os.makedirs("debug_peaks", exist_ok=True)
        plt.savefig(f"debug_peaks/{tag}_epoch_{i}_peaks.png")
        plt.close()


class FrequencyFeature:
    """Each case specifies an operation to be performed on a spectrogram. They assume the spectrogram is in shape (n_epochs, n_frequencies). This is the format returned by senpy.compute_spectrogram."""

    def __init__(self, **kwargs):
        pass

    @property
    def name(self) -> str:
        return "frequency_feature"

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        raise NotImplementedError()

    def plot_compute(
        self, spectrogram_result: senpy.SpectrogramResult, saveto: Path
    ) -> np.ndarray:
        return self.compute(spectrogram_result)


class FrequencyCallable(FrequencyFeature):
    """Apply a custom callable to the spectrogram."""

    def __init__(self, func: SpectrogramCallable, **kwargs):
        self.func = func

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        return self.func(spectrogram_result)


class SpectrogramFeature(FrequencyFeature):
    """Return the spectrogram, optionally filtered to ``[fmin, fmax]`` Hz and time-downsampled.

    Args:
        fmin: Lower frequency bound (Hz). None means no lower bound.
        fmax: Upper frequency bound (Hz). None means no upper bound.
        time_downsample_rate: Keep every N-th time step (1 = no downsampling).
    """

    def __init__(
        self,
        fmin: float | None = None,
        fmax: float | None = None,
        time_downsample_rate: int = 1,
        **kwargs,
    ):
        self.fmin = fmin
        self.fmax = fmax
        self.time_downsample_rate = int(time_downsample_rate)

    @property
    def name(self):
        return "spectrogram"

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Apply frequency band filtering if min_freq and max_freq are specified
        frequency_filter = np.ones(spectrogram_result.Sxx.shape[1], dtype=bool)
        if self.fmin is not None:
            frequency_filter &= spectrogram_result.frequencies >= self.fmin
        if self.fmax is not None:
            frequency_filter &= spectrogram_result.frequencies <= self.fmax
        return spectrogram_result.Sxx[:: self.time_downsample_rate, frequency_filter]

    def plot_compute(
        self, spectrogram_result: senpy.SpectrogramResult, saveto: Path
    ) -> np.ndarray:
        computed_output = self.compute(spectrogram_result)
        plot_output(
            spectrogram_result, freq_min=self.fmin, freq_max=self.fmax, saveto=saveto
        )
        return computed_output


class FrequencySum(FrequencyFeature):
    """Sum the spectrogram across frequencies."""

    def __init__(self, time_downsample_rate: int = 1, **kwargs):
        self.time_downsample_rate = int(time_downsample_rate)

    @property
    def name(self):
        return "frequency_sum"

    def compute(
        self, spectrogram_result: senpy.SpectrogramResult, **kwargs
    ) -> np.ndarray:
        # Sum across frequency axis (axis=1)
        freq_sum = np.sum(spectrogram_result.Sxx, axis=1)
        # Pad to a multiple of time_downsample_rate, then sum in blocks
        n = len(freq_sum)
        remainder = n % self.time_downsample_rate
        if remainder:
            freq_sum = np.pad(freq_sum, (0, self.time_downsample_rate - remainder))
        return freq_sum.reshape(-1, self.time_downsample_rate).sum(axis=1)


class FrequencyBandAverage(FrequencyFeature):
    """Average the spectrogram across a specified frequency band."""

    def __init__(self, fmin: float, fmax: float, time_downsample_rate: int = 1, **kwargs):
        self.fmin = fmin
        self.fmax = fmax
        self.time_downsample_rate = int(time_downsample_rate)

    @property
    def name(self):
        return f"frequency_average_{self.fmin}_{self.fmax}"

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Find indices corresponding to fmin and fmax
        freq_indices = np.where(
            (spectrogram_result.frequencies >= self.fmin)
            & (spectrogram_result.frequencies <= self.fmax)
        )[0]
        # Average across the selected frequency band (axis=1)
        return np.mean(spectrogram_result.spectrogram[:: self.time_downsample_rate, freq_indices], axis=1)


class FrequencyIndex(FrequencyFeature):
    """Extract a specific frequency index from the spectrogram."""

    def __init__(self, index: int, time_downsample_rate: int = 1, **kwargs):
        self.index = index
        self.time_downsample_rate = int(time_downsample_rate)

    @property
    def name(self):
        return f"frequency_index_{self.index}"

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        # Extract the specified frequency index
        return spectrogram_result.Sxx[:: self.time_downsample_rate, self.index]


class FrequencyBandPeaks(FrequencyFeature):
    """Find the peak frequency within a specified band for each epoch."""

    def __init__(self, fmin: float, fmax: float, peak_scalar: float = 1.0, time_downsample_rate: int = 1, relative_prominence = 0.1, **kwargs):
        self.fmin = fmin
        self.fmax = fmax
        self.peak_scalar = peak_scalar
        self.relative_prominence = relative_prominence
        self.time_downsample_rate = int(time_downsample_rate)

    @property
    def name(self):
        return f"frequency_band_peaks_{self.fmin}_{self.fmax}"

    def compute(self, spectrogram_result: senpy.SpectrogramResult) -> np.ndarray:
        from senpy import find_spectrogram_peaks

        sxx = spectrogram_result.Sxx
        freq_select = (spectrogram_result.frequencies >= self.fmin) \
            & (spectrogram_result.frequencies <= self.fmax)
        sxx = sxx[:: self.time_downsample_rate, freq_select]
        peak_freqs = find_spectrogram_peaks(
            Sxx=np.ascontiguousarray(sxx, dtype=np.float64),
            prominence_threshold=self.relative_prominence,
            frequencies=np.ascontiguousarray(spectrogram_result.frequencies[freq_select], dtype=np.float64),
            scaling_factor=self.peak_scalar,
        )

        peaks = senpy.smooth_spectrogram_peaks(
            peak_freqs,
            sampling_rate=1.0 / spectrogram_result.time_resolution,
        )

        # from scipy import signal
        # import matplotlib.pyplot as plt
        # import os
        # import time

        # sxx_search = spectrogram_result.Sxx[:: self.time_downsample_rate, freq_select]
        # sxx_max = np.max(sxx_search, axis=1, keepdims=True)
        # # sxx_min = np.min(spectrogram_result.Sxx[:, freq_select], axis=1)
        # sxx_max[sxx_max == 0.0] = 1.0
        # sxx_search /= sxx_max
        # sxx_min = np.min(sxx_search)
        # sxx_range = 1.0 - sxx_min + 1e-10
        # freq_search = spectrogram_result.frequencies[freq_select]
        # n_times = sxx_search.shape[0]
        # peaks = np.zeros(n_times)
        # max_peak_indices = np.zeros(n_times, dtype=int)
        # all_peak_indices = np.zeros_like(sxx_search, dtype=int)
        # n_peaks = np.zeros(n_times, dtype=int)
        # compute_time = time.time()

        # for i in range(sxx_search.shape[0]):
        #     slice_peak_idx, _ = signal.find_peaks(
        #         sxx_search[i], prominence=0.1 * sxx_range
        #     )

        #     if slice_peak_idx.size > 0:
        #         peak_heights = sxx_search[i][slice_peak_idx]
        #         peak_max = np.argmax(peak_heights)
        #         max_peak_index = slice_peak_idx[peak_max]
        #         max_peak_indices[i] = max_peak_index
        #         peaks[i] = freq_search[max_peak_index]
        #         n_peaks_i = len(slice_peak_idx)
        #         all_peak_indices[i, :n_peaks_i] = slice_peak_idx
        #         n_peaks[i] = n_peaks_i

        # peaks = senpy.smooth_spectrogram_peaks(
        #     peak_freqs, sampling_rate=spec_dt
        # )
        # peaks *= self.peak_scalar

        # smooth_peak_freqs = senpy.gaussian_filter_1d(peak_freqs, sigma=2.0)
        # return smooth_peak_freqs
        return peaks

    def get_feature_label(self) -> str:
        return f"Frequency Band Peaks {self.fmin} -- {self.fmax} Hz"

    def plot_compute(self, spectrogram_result, saveto):
        feature = self.compute(spectrogram_result)

        plot_output(
            spectrogram_result,
            freq_min=self.fmin,
            freq_max=self.fmax,
            saveto=saveto,
            comparison_feature=feature,
            comparison_feature_label=self.get_feature_label(),
        )
        return feature


class HeartRateFeature(FrequencyBandPeaks):
    """Extract heart rate as the dominant peak frequency in the 0.5--2.0 Hz band (30--120 BPM)."""

    def __init__(self, **kwargs):
        kwargs['fmin'] = 30 / 60
        kwargs['fmax'] = 120 / 60
        super().__init__(
            peak_scalar=1.0, **kwargs)

    @property
    def name(self):
        return "heart_rate"

    def get_feature_label(self) -> str:
        return f"Heart Rate, Beats/Second"


def get_feature_by_name(name: str, **kwargs) -> FrequencyFeature | None:
    """Return a ``FrequencyFeature`` instance for *name*, or ``None`` if unknown.

    Supported names (case-sensitive): ``"spectrogram"`` / ``"SpectrogramFeature"``,
    ``"frequency_sum"`` / ``"FrequencySum"``, ``"frequency_band_average"``,
    ``"frequency_index"``, ``"frequency_band_peaks"``, ``"heart_rate"``.
    Extra ``kwargs`` are forwarded to the feature constructor.
    """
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
