import numpy as np
import pytest
import tensorflow as tf

from pisces2.utils import (
    convert_bytes,
    pad_or_truncate,
    pad_with_reflection,
    to_numpy,
)


class TestToNumpy:
    def test_numpy_passthrough(self):
        arr = np.array([1, 2, 3])
        result = to_numpy(arr)
        assert result is arr

    def test_list_conversion(self):
        result = to_numpy([1, 2, 3])
        np.testing.assert_array_equal(result, np.array([1, 2, 3]))

    def test_tf_tensor(self):
        t = tf.constant([4.0, 5.0, 6.0])
        result = to_numpy(t)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_almost_equal(result, [4.0, 5.0, 6.0])


class TestPadOrTruncate:
    def test_no_op_when_same_length(self):
        arr = np.ones((10, 3))
        result = pad_or_truncate(arr, target_length=10, axis=0)
        np.testing.assert_array_equal(result, arr)

    def test_truncation(self):
        arr = np.arange(20).reshape(20, 1)
        result = pad_or_truncate(arr, target_length=5, axis=0)
        assert result.shape == (5, 1)
        np.testing.assert_array_equal(result, arr[:5])

    def test_post_padding(self):
        arr = np.ones((3, 2))
        result = pad_or_truncate(arr, target_length=6, axis=0, mode="post")
        assert result.shape == (6, 2)
        np.testing.assert_array_equal(result[:3], np.ones((3, 2)))
        np.testing.assert_array_equal(result[3:], np.zeros((3, 2)))

    def test_pre_padding(self):
        arr = np.ones((3,))
        result = pad_or_truncate(arr, target_length=5, axis=0, mode="pre")
        assert result.shape == (5,)
        np.testing.assert_array_equal(result[:2], [0, 0])
        np.testing.assert_array_equal(result[2:], [1, 1, 1])

    def test_symmetric_padding(self):
        arr = np.ones((4,))
        result = pad_or_truncate(arr, target_length=8, axis=0, mode="sym")
        assert result.shape == (8,)
        # 4 to pad, sym -> 2 before, 2 after
        np.testing.assert_array_equal(result[:2], [0, 0])
        np.testing.assert_array_equal(result[2:6], [1, 1, 1, 1])
        np.testing.assert_array_equal(result[6:], [0, 0])

    def test_vector_pad_value(self):
        arr = np.zeros((2, 3))
        pad_val = np.array([10.0, 20.0, 30.0])
        result = pad_or_truncate(arr, target_length=4, pad_value=pad_val, axis=0, mode="post")
        assert result.shape == (4, 3)
        np.testing.assert_array_equal(result[2], [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(result[3], [10.0, 20.0, 30.0])

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unsupported mode"):
            pad_or_truncate(np.ones(3), target_length=5, mode="bad")


class TestPadWithReflection:
    def test_padding(self):
        arr = np.array([1.0, 2.0, 3.0])
        result = pad_with_reflection(arr, target_length=6)
        assert result.shape == (6,)
        # reflect mode mirrors: [1,2,3] -> pad with [2,1,2]
        assert result[0] == 1.0

    def test_truncation(self):
        arr = np.arange(10.0)
        result = pad_with_reflection(arr, target_length=5)
        assert result.shape == (5,)
        np.testing.assert_array_equal(result, arr[:5])


class TestConvertBytes:
    def test_kb(self):
        assert convert_bytes(1024, "KB") == 1.0

    def test_mb(self):
        assert convert_bytes(1024**2, "MB") == 1.0

    def test_gb(self):
        assert convert_bytes(1024**3, "GB") == 1.0

    def test_invalid_unit(self):
        with pytest.raises(ValueError):
            convert_bytes(100, "TB")
