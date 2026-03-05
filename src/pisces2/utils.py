"""Utility functions for array manipulation, format conversion, and archiving."""

import argparse
import shutil
import subprocess
from pathlib import Path
import sys
import zipfile

import numpy as np
import tensorflow as tf
import keras


class StoreDictKeyPair(argparse.Action):
    """Argparse action that collects repeated ``--flag key value`` pairs into a dict."""
    def __call__(self, parser, namespace, values, option_string=None):
        # Initialize the dictionary if it doesn't exist yet
        if getattr(namespace, self.dest) is None:
            setattr(namespace, self.dest, {})

        # values will be a list of 2 items because of nargs=2
        key, value = values
        getattr(namespace, self.dest)[key] = value


def get_git_commit_hash():
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def convert_bytes(nbytes, units="MB"):
    """Convert bytes to the specified units (KB, MB, GB)."""
    units = units.upper()
    if units == "KB":
        return nbytes / 1024
    elif units == "MB":
        return nbytes / (1024**2)
    elif units == "GB":
        return nbytes / (1024**3)
    else:
        raise ValueError("Unsupported unit. Use 'KB', 'MB', or 'GB'.")


def get_memory_size(obj, units="MB"):
    nbytes = 0
    if hasattr(obj, "nbytes"):  # numpy array
        nbytes = obj.nbytes

    elif hasattr(obj, "numpy"):  # tf/torch tensor
        nbytes = obj.numpy().nbytes
    elif hasattr(obj, "__array__"):  # pandas series/dataframe
        nbytes = obj.__array__().nbytes
    else:  # fallback
        nbytes = sys.getsizeof(obj)
    return convert_bytes(nbytes, units)


def to_numpy(arr) -> np.ndarray:
    """Convert ``arr`` to a numpy array, handling numpy arrays, lists, and TF tensors."""
    if isinstance(arr, np.ndarray):
        return arr
    if isinstance(arr, list):
        return np.array(arr)
    if isinstance(arr, tf.Tensor):
        return arr.numpy()


def pad_or_truncate(
    array: np.ndarray,
    target_length: int,
    pad_value: float = 0.0,
    axis: int = 0,
    mode: str = "post",
) -> np.ndarray:
    """Pad or truncate ``array`` along ``axis`` to exactly ``target_length``.

    Args:
        array: Input array of any shape.
        target_length: Desired size along ``axis``.
        pad_value: Scalar or 1-D array of per-feature pad values. When a 1-D
            array is given its length must match the last dimension of ``array``.
        axis: Axis to pad/truncate along.
        mode: Where to add padding -- ``"pre"``, ``"post"``, or ``"sym"``
            (split evenly, with the remainder going after).

    Returns:
        Array with ``shape[axis] == target_length``.
    """
    current_length = array.shape[axis]

    if current_length > target_length:
        # Truncate the array
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(0, target_length)
        return array[tuple(slices)]

    elif current_length < target_length:
        total_pad_amount = target_length - current_length

        # Determine padding amounts based on mode
        if mode == "pre":
            pad_before = total_pad_amount
            pad_after = 0
        elif mode == "post":
            pad_before = 0
            pad_after = total_pad_amount
        elif mode == "sym":
            pad_before = total_pad_amount // 2
            pad_after = total_pad_amount - pad_before
        else:
            raise ValueError(f"Unsupported mode '{mode}'. Use 'pre', 'post', or 'sym'.")

        # Handle per-feature padding values (vector padding)
        if isinstance(pad_value, np.ndarray):
            # We need to construct the padding arrays manually and concatenate

            # Helper to create a padding block of a specific size
            def make_pad_block(size):
                if size == 0:
                    return None
                pad_shape = list(array.shape)
                pad_shape[axis] = size

                # Broadcast pad_value to match the feature dimensions
                # Assuming features are on the last axis for broadcasting logic
                broadcast_shape = [1] * array.ndim
                broadcast_shape[-1] = len(pad_value)
                pad_value_reshaped = pad_value.reshape(broadcast_shape)

                return np.broadcast_to(pad_value_reshaped, pad_shape)

            parts = []
            pre_pad = make_pad_block(pad_before)
            if pre_pad is not None:
                parts.append(pre_pad)

            parts.append(array)

            post_pad = make_pad_block(pad_after)
            if post_pad is not None:
                parts.append(post_pad)

            return np.concatenate(parts, axis=axis)

        else:
            # Scalar padding - use np.pad
            pad_width = [(0, 0)] * array.ndim
            pad_width[axis] = (pad_before, pad_after)
            return np.pad(array, pad_width, mode="constant", constant_values=pad_value)

    else:
        return array


def pad_with_reflection(
    array: np.ndarray, target_length: int, axis: int = 0
) -> np.ndarray:
    """Pad ``array`` to ``target_length`` using reflection, or truncate if longer."""
    current_length = array.shape[axis]
    if current_length >= target_length:
        # Truncate the array
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(0, target_length)
        return array[tuple(slices)]
    else:
        # Pad the array with reflection
        pad_width = [(0, 0)] * array.ndim
        pad_width[axis] = (0, target_length - current_length)
        return np.pad(array, pad_width, mode="reflect")


def keras_to_tflite(
    model_path: Path,
    save_path: Path,
) -> None:
    """Convert a saved Keras model to TFLite format with DEFAULT optimisation (float32)."""
    model = keras.models.load_model(model_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Supported types are important for matching .keras and .tflite model outputs
    converter.target_spec.supported_types = [tf.float32]
    tflite_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_model)
    print(f"Converted Keras model to TFLite and saved to {save_path}")


def create_archive(source_dir: Path, dest_path: Path) -> None:
    """Create a .zip archive from a directory."""
    # shutil.make_archive adds .zip, so we create with temp name then rename
    archive_base = dest_path.with_suffix("")
    shutil.make_archive(str(archive_base), "zip", source_dir)
    Path(str(archive_base) + ".zip").rename(dest_path)


def extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .zip archive to a directory."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest_dir)
