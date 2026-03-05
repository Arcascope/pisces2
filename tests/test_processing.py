import numpy as np
import pytest

from pisces2.processing import (
    CompositeStep,
    DictWrapperStep,
    FlattenDictStep,
    GetFeatures,
    ProcessingStep,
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
