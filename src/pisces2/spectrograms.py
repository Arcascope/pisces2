from dataclasses import dataclass
import numpy as np
from typing import List


@dataclass
class SpectrogramResult:
    frequencies: List[float]      # length = filtered frequency bins
    times: List[float]            # length = nSegments
    sxx: List[List[float]]        # shape = [len(frequencies), nSegments]

    # Cached Hann window (normalized by sum), just like the Dart static cache
    _cached_window: List[float] = []

    @classmethod
    def _get_hann_window(cls, n: int) -> List[float]:
        if len(cls._cached_window) != n:
            cls._cached_window = cls._create_normalized_hann_window(n)
        return cls._cached_window

    @staticmethod
    def _create_normalized_hann_window(n: int) -> List[float]:
        window = []
        window_sum = 0.0
        # 0.5 * (1 - cos(2*pi*i/(n-1)))
        for i in range(n):
            w = 0.5 * (1.0 - float(np.cos(2.0 * np.pi * i / (n - 1))))
            window.append(w)
            window_sum += w
        # Normalize by sum
        return [w / window_sum for w in window]

    @staticmethod
    def _apply_hann_window(segment: List[float]) -> List[float]:
        n = len(segment)
        hann = SpectrogramResult._get_hann_window(n)
        return [segment[i] * hann[i] for i in range(n)]

    @staticmethod
    def _compute_simple_fft(windowed: List[float]) -> List[float]:
        """
        Naive DFT magnitude for bins k = 0..floor(n/2), matching the Dart code.
        """
        n = len(windowed)
        spectrum: List[float] = []
        # Ensure we use Python floats (not numpy arrays) to mirror summation semantics
        for k in range(n // 2 + 1):
            real = 0.0
            imag = 0.0
            # angle = -2*pi*k*j/n
            for j in range(n):
                angle = -2.0 * np.pi * k * j / n
                c = float(np.cos(angle))
                s = float(np.sin(angle))
                xj = windowed[j]
                real += xj * c
                imag += xj * s
            spectrum.append(float(np.sqrt(real * real + imag * imag)))
        return spectrum

    @classmethod
    def compute_spectrogram(
        cls,
        signal: List[float],
        fs: float,
        nperseg: int,
        noverlap: int,
        minFrequency: float = 0.0,
        maxFrequency: float = -1.0,
    ) -> 'SpectrogramResult':
        """
        Reproduces the provided Dart spectrogram algorithm exactly:
        - step = nperseg - noverlap
        - nSegments = floor((len(signal) - nperseg)/step) + 1
        - nFreqs = floor(nperseg/2) + 1
        - frequencies[k] = k*fs/nperseg
        - Hann window normalized by sum
        - Naive DFT magnitude (no FFT) for 0..floor(n/2)
        - Sxx[f][seg] = |X_k|^2 (magnitude squared)
        - times[seg] = startIdx / fs
        - Filter frequencies by [minFrequency, maxFrequency] if maxFrequency >= 0
        - Orientation matches Dart: Sxx is [freq][time]
        """
        step = nperseg - noverlap
        if step <= 0:
            raise ValueError("step must be positive: nperseg - noverlap > 0")

        nSegments = (len(signal) - nperseg) // step + 1
        if nSegments <= 0:
            # Mirror Dart behavior: this situation wouldn't occur with the formula,
            # but guard anyway for short inputs.
            return SpectrogramResult(frequencies=[], times=[], sxx=[])

        nFreqs = nperseg // 2 + 1

        # Generate frequency array and mask
        frequencies: List[float] = []
        useFrequencies: List[bool] = []
        for k in range(nFreqs):
            freq = k * fs / nperseg
            frequencies.append(freq)
            useFrequencies.append(freq >= minFrequency and (maxFrequency < 0.0 or freq <= maxFrequency))

        # Initialize Sxx as [freq][segment] with zeros
        sxx: List[List[float]] = [[0.0 for _ in range(nSegments)] for _ in range(len(frequencies))]

        # Times vector
        times: List[float] = []

        # Compute spectrogram over segments
        for seg in range(nSegments):
            startIdx = seg * step
            times.append(startIdx / fs)

            # Extract segment using the same min(...) bound as the Dart code
            endIdx = min(startIdx + nperseg, len(signal))
            segment = signal[startIdx:endIdx]

            # Apply Hann window (window is cached and matches segment length)
            windowed = cls._apply_hann_window(segment)

            # Naive DFT magnitude for single-sided spectrum
            spectrum = cls._compute_simple_fft(windowed)

            # Store magnitude squared
            # (Dart does sxx[f][seg] = spectrum[f] * spectrum[f])
            for f in range(len(frequencies)):
                val = spectrum[f]
                sxx[f][seg] = val * val

        # Filter frequencies and Sxx by mask
        filteredFrequencies: List[float] = []
        filteredSxx: List[List[float]] = []
        for f, use in enumerate(useFrequencies):
            if use:
                filteredFrequencies.append(frequencies[f])
                filteredSxx.append(sxx[f])

        return SpectrogramResult(
            frequencies=filteredFrequencies,
            times=times,
            sxx=filteredSxx,
        )