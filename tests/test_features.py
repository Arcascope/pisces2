import numpy as np
import pytest

from pisces2.features import (
    FrequencyBandAverage,
    FrequencySum,
    HeartRateFeature,
    SpectrogramFeature,
    get_feature_by_name,
)


class _MockSpectrogramResult:
    """Minimal mock of senpy.SpectrogramResult for unit testing."""

    def __init__(self, Sxx, frequencies, times):
        self.Sxx = Sxx
        self.spectrogram = Sxx  # alias used by FrequencyBandAverage
        self.frequencies = frequencies
        self.times = times
        self.time_resolution = times[1] - times[0] if len(times) > 1 else 1.0


class TestGetFeatureByName:
    @pytest.mark.parametrize(
        "name",
        ["spectrogram", "SpectrogramFeature", "frequency_sum", "FrequencySum",
         "heart_rate", "HeartRateFeature"],
    )
    def test_known_names_return_feature(self, name):
        feature = get_feature_by_name(name)
        assert feature is not None

    def test_unknown_returns_none(self):
        assert get_feature_by_name("nonexistent_feature") is None


class TestFrequencySum:
    def test_sums_across_frequencies(self):
        # 5 time steps, 3 frequencies
        Sxx = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]], dtype=float)
        freqs = np.array([0.5, 1.0, 1.5])
        times = np.arange(5, dtype=float)
        mock = _MockSpectrogramResult(Sxx, freqs, times)

        feature = FrequencySum(time_downsample_rate=1)
        result = feature.compute(mock)
        expected = np.sum(Sxx, axis=1)
        np.testing.assert_array_equal(result, expected)


class TestSpectrogramFeature:
    def test_frequency_filtering(self):
        Sxx = np.ones((10, 5))  # 10 time steps, 5 freq bins
        freqs = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        times = np.arange(10, dtype=float)
        mock = _MockSpectrogramResult(Sxx, freqs, times)

        feature = SpectrogramFeature(fmin=1.0, fmax=2.0)
        result = feature.compute(mock)
        # freqs 1.0, 1.5, 2.0 -> 3 frequency bins
        assert result.shape == (10, 3)


class TestHeartRateFeature:
    def test_frequency_range(self):
        hr = HeartRateFeature()
        assert hr.fmin == pytest.approx(0.5)
        assert hr.fmax == pytest.approx(2.0)
        assert hr.name == "heart_rate"
