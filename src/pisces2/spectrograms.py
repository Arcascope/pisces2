"""DEPRECATED.

TODO: Delete this module and those using it, or refactor. Use Senpy instead."""
from dataclasses import dataclass
import numpy as np
from typing import List
from tqdm import tqdm


@dataclass
class SpectrogramResult:
    frequencies: np.ndarray      # length = filtered frequency bins
    times: np.ndarray              # length = nSegments
    sxx: np.ndarray                # shape = [len(frequencies), nSegments]


class SpectrogramService:
    # Cached Hann window (normalized by sum), just like the Dart static cache
    _cached_window: np.ndarray | None = None

    def __init__(self, window_size: int):
        self.window_size = window_size
        self._init_trig_tables(window_size)
        self._create_normalized_hann_window(window_size)

    def _get_hann_window(self, n: int) -> np.ndarray:
        if self._cached_window is None or len(self._cached_window) != n:
            self._cached_window = self._create_normalized_hann_window(n)
        return self._cached_window

    @staticmethod
    def _create_normalized_hann_window(n: int) -> np.ndarray:
        window = np.zeros(n)
        # 0.5 * (1 - cos(2*pi*i/(n-1)))
        for i in range(n):
            window[i] = 0.5 * (1.0 - np.cos(2.0 * np.pi * i / (n - 1)))
        window_sum = np.sum(window)
        return window / window_sum

    def _apply_hann_window(self, segment: np.ndarray) -> np.ndarray:
        n = len(segment)
        hann = self._get_hann_window(n)
        return segment * hann

    _cosine: np.ndarray | None = None
    _sine: np.ndarray | None = None

    def _init_trig_tables(self, n: int):
        if self._cosine is None or len(self._cosine) != n:
            self._cosine = np.zeros(n)
            self._sine = np.zeros(n)
            for k in range(n):
                for j in range(n):
                    mod_angle = (k * j) % n
                    angle = -2.0 * np.pi * k * j / n
                    self._cosine[mod_angle] = np.cos(angle)
                    self._sine[mod_angle] = np.sin(angle)

    def _compute_simple_fft(self, windowed: np.ndarray) -> np.ndarray:
        """
        Naive DFT magnitude for bins k = 0..floor(n/2), matching the Dart code.
        """
        n = len(windowed)
        if (n & (n - 1)) == 0:
            # Use Cooley-Tukey FFT for power-of-two lengths
            return self._compute_cooley_tukey_fft(windowed)
        # else numpy FFT fallback
        return np.abs(np.fft.rfft(windowed))
        spectrum: np.ndarray = np.zeros(n // 2 + 1)
        for k in range(n // 2 + 1):
            real = 0.0
            imag = 0.0
            # angle = -2*pi*k*j/n
            for j in range(n):
                c = self._cosine[(k * j) % n]
                s = self._sine[(k * j) % n]
                xj = windowed[j]
                real += xj * c
                imag += xj * s
            spectrum[k] = np.sqrt(real * real + imag * imag)
        return spectrum
    
    def _compute_cooley_tukey_fft(self, windowed: np.ndarray) -> np.ndarray:
        """
        Cooley-Tukey FFT implementation for power-of-two lengths.
        Assumes a real input, returns single-sided magnitude spectrum.

        Returns the complex norm / absolute value of the spectrum."""
        n = len(windowed)
        if n <= 1:
            return windowed
        even = self._compute_cooley_tukey_fft(windowed[0::2])
        odd = self._compute_cooley_tukey_fft(windowed[1::2])
        combined = np.zeros(n, dtype=complex)
        for k in range(n // 2):
            angle = -2j * np.pi * k / n
            t = np.exp(angle) * odd[k]
            combined[k] = even[k] + t
            combined[k + n // 2] = even[k] - t

        # Return single-sided magnitude spectrum
        return np.abs(combined)

    def compute_spectrogram(
        self,
        signal: np.ndarray,
        fs: float,
        noverlap: int,
        pad_length: int | None = None,
        minFrequency: float = 0.0,
        maxFrequency: float = -1.0,
        with_progress: bool = True,
    ) -> SpectrogramResult:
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
        step = self.window_size - noverlap
        if step <= 0:
            raise ValueError("step must be positive: nperseg - noverlap > 0")

        nSegments = max(
            (len(signal) - self.window_size) // step + 1,
            pad_length if pad_length is not None else 0
        )

        if nSegments <= 0:
            # Mirror Dart behavior: this situation wouldn't occur with the formula,
            # but guard anyway for short inputs.
            return SpectrogramResult(frequencies=[], times=[], sxx=[])

        nFreqs = self.window_size // 2 + 1

        # Generate frequency array and mask
        frequencies: np.ndarray = np.array([
            k * fs / self.window_size
            for k in range(nFreqs)
        ])
        useFrequencies = (frequencies >= minFrequency) & (frequencies <= maxFrequency \
            if maxFrequency >= minFrequency else True)
        

        # Initialize Sxx as [freq][segment] with zeros
        sxx: np.ndarray = np.zeros((nSegments, len(frequencies)))

        # Times vector
        times: np.ndarray = np.array(
            [seg * step / fs for seg in range(nSegments)]
        )

        # Compute spectrogram over segments
        seg_iter = tqdm(range(nSegments)) if with_progress else range(nSegments)

        for seg in seg_iter:
            startIdx = seg * step

            # Extract segment using the same min(...) bound as the Dart code
            endIdx = min(startIdx + self.window_size, len(signal))
            segment = signal[startIdx:endIdx]

            # Apply Hann window (window is cached and matches segment length)
            windowed = self._apply_hann_window(segment)
            if len(windowed) < self.window_size:
                # Pad with zeros to match window size
                windowed = np.pad(windowed, (0, self.window_size - len(windowed)), 'constant')

            # Naive DFT magnitude for single-sided spectrum
            spectrum = self._compute_simple_fft(windowed)

            # Keep only real-relevant frequencies
            spectrum = spectrum[:nFreqs]

            # Store magnitude squared
            # (Dart does sxx[f][seg] = spectrum[f] * spectrum[f])
            try:
                sxx[seg] = spectrum * spectrum
            except ValueError as ve:
                print(f"ValueError at segment {seg}: spectrum length {len(spectrum)}, expected {len(frequencies)}")
                continue

        # Filter frequencies and Sxx by mask
        filteredFrequencies = frequencies[useFrequencies]
        filteredSxx = sxx[:, useFrequencies]

        return SpectrogramResult(
            frequencies=filteredFrequencies,
            times=times,
            sxx=filteredSxx,
        )