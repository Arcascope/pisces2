import numpy as np
import pytest

from pisces2.processing import (
    CompositeStep,
    DictWrapperStep,
    FlattenDictStep,
    GetFeatures,
    ProcessingStep,
    RegulariseNUFFTGrid,
)


class _DoubleStep(ProcessingStep):
    """Test step that doubles its input."""

    def transform(self, X):
        return X * 2


class _AddOneStep(ProcessingStep):
    """Test step that adds one."""

    def transform(self, X):
        return X + 1


class TestCompositeStep:
    def test_sequential_execution(self):
        pipe = CompositeStep(substeps=[_DoubleStep(), _AddOneStep()])
        result = pipe.transform(np.array([3.0]))
        np.testing.assert_array_equal(result, [7.0])  # (3*2)+1

    def test_flatten_nested(self):
        inner = CompositeStep(substeps=[_DoubleStep(), _AddOneStep()])
        outer = CompositeStep(substeps=[inner, _DoubleStep()])
        flattened = outer.flatten(inplace=False)
        assert len(flattened.substeps) == 3
        assert not any(isinstance(s, CompositeStep) for s in flattened.substeps)

    def test_flatten_already_flat(self):
        pipe = CompositeStep(substeps=[_DoubleStep(), _AddOneStep()])
        flattened = pipe.flatten(inplace=False)
        assert len(flattened.substeps) == 2


class TestDictWrapperStep:
    def test_applies_to_all_values(self):
        step = DictWrapperStep(_DoubleStep())
        data = {"a": np.array([1.0]), "b": np.array([2.0])}
        result = step.transform(data)
        np.testing.assert_array_equal(result["a"], [2.0])
        np.testing.assert_array_equal(result["b"], [4.0])


class TestFlattenDictStep:
    def test_stacks_sorted_keys(self):
        step = FlattenDictStep(axis=-1)
        data = {"b": np.array([1.0, 2.0]), "a": np.array([3.0, 4.0])}
        result = step.transform(data)
        # Keys sorted: "a" first, "b" second -> stacked on last axis
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result[:, 0], [3.0, 4.0])  # "a"
        np.testing.assert_array_equal(result[:, 1], [1.0, 2.0])  # "b"

    def test_empty_dict_raises(self):
        step = FlattenDictStep()
        with pytest.raises(ValueError, match="empty"):
            step.transform({})


class TestGetFeaturesCollect:
    def test_1d_features_stacked(self):
        """_collect_features should stack 1-D arrays into (T, N)."""
        gf = GetFeatures.__new__(GetFeatures)
        a = np.ones(10)
        b = np.ones(10) * 2
        result = gf._collect_features([a, b])
        assert result.shape == (10, 2)
        np.testing.assert_array_equal(result[:, 0], 1.0)
        np.testing.assert_array_equal(result[:, 1], 2.0)

    def test_2d_features_flattened(self):
        """_collect_features should flatten (T, F, N) -> (T, F*N)."""
        gf = GetFeatures.__new__(GetFeatures)
        a = np.ones((10, 5))
        b = np.ones((10, 5)) * 2
        result = gf._collect_features([a, b])
        assert result.shape == (10, 10)  # 5*2


class TestRegulariseNUFFTGrid:
    """Tests for the gap-filling step that maps sparse NUFFT output to a uniform grid."""

    def _make_result(self, times, n_freqs=97):
        import senpy
        rng = np.random.default_rng(0)
        Sxx = rng.random((len(times), n_freqs))
        return senpy.SpectrogramResult(
            frequencies=np.linspace(0, 3, n_freqs),
            times=times,
            Sxx=Sxx,
        )

    def test_no_gaps_passthrough(self):
        """When no windows are missing the output grid matches the input."""
        hop = 30.0
        times = np.arange(0, 300, hop)  # 10 evenly-spaced windows
        result = self._make_result(times)
        step = RegulariseNUFFTGrid(hop_seconds=hop)
        out = step.transform(result)
        assert len(out.times) == len(times)
        np.testing.assert_allclose(out.times, times, atol=1e-6)
        np.testing.assert_array_equal(out.Sxx, result.Sxx)

    def test_gap_filled_with_zeros(self):
        """Windows missing from a gap region should become zero rows."""
        hop = 30.0
        all_times = np.arange(0, 300, hop)   # 10 windows expected
        gap_indices = [3, 4, 5]
        sparse_mask = np.ones(len(all_times), dtype=bool)
        sparse_mask[gap_indices] = False
        sparse_times = all_times[sparse_mask]

        result = self._make_result(sparse_times)
        step = RegulariseNUFFTGrid(hop_seconds=hop)
        out = step.transform(result)

        assert len(out.times) == len(all_times)
        for i in gap_indices:
            np.testing.assert_array_equal(out.Sxx[i], 0.0)

    def test_non_gap_rows_preserved(self):
        """Non-gap rows should carry over the original NUFFT spectra."""
        hop = 30.0
        all_times = np.arange(0, 300, hop)
        sparse_mask = np.ones(len(all_times), dtype=bool)
        sparse_mask[[3, 4, 5]] = False
        sparse_times = all_times[sparse_mask]

        result = self._make_result(sparse_times)
        step = RegulariseNUFFTGrid(hop_seconds=hop)
        out = step.transform(result)

        # Sparse input row 0 → dense output row 0
        np.testing.assert_array_equal(out.Sxx[0], result.Sxx[0])
        # Sparse input row 3 (was index 6 before gap) → dense output row 6
        np.testing.assert_array_equal(out.Sxx[6], result.Sxx[3])

    def test_empty_input_returned_unchanged(self):
        """An empty SpectrogramResult should be returned as-is."""
        import senpy
        empty = senpy.SpectrogramResult(
            frequencies=np.linspace(0, 3, 97),
            times=np.array([]),
            Sxx=np.zeros((0, 97)),
        )
        step = RegulariseNUFFTGrid(hop_seconds=30.0)
        out = step.transform(empty)
        assert len(out.times) == 0

    def test_output_shape_matches_spectrogram(self):
        """Dense output T should equal the spectrogram T for the same recording length."""
        hop = 30.0
        # Simulate a ~1-hour recording with a 15-minute gap in the middle
        all_times = np.arange(0, 3600, hop)
        gap_mask = (all_times >= 1800) & (all_times < 2700)
        sparse_times = all_times[~gap_mask]

        result = self._make_result(sparse_times)
        step = RegulariseNUFFTGrid(hop_seconds=hop)
        out = step.transform(result)

        assert len(out.times) == len(all_times)
