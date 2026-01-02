import subprocess
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
import keras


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
        return nbytes / (1024 ** 2)
    elif units == "GB":
        return nbytes / (1024 ** 3)
    else:
        raise ValueError("Unsupported unit. Use 'KB', 'MB', or 'GB'.")

def get_memory_size(obj, units="MB"):
    nbytes = 0
    if hasattr(obj, 'nbytes'): # numpy array
        nbytes = obj.nbytes
    
    elif hasattr(obj, 'numpy'): # tf/torch tensor
        nbytes = obj.numpy().nbytes
    elif hasattr(obj, '__array__'): # pandas series/dataframe
        nbytes = obj.__array__().nbytes
    else: # fallback
        nbytes = sys.getsizeof(obj)
    return convert_bytes(nbytes, units)

def to_numpy(arr) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if isinstance(arr, list):
        return np.array(list)
    if isinstance(arr, tf.Tensor):
        return arr.numpy()

#MARK: Pad Or Truncate
# Pads or truncates numpy arrays, ensuring they are all the same length on some axis.
def pad_or_truncate(
    array: np.ndarray, target_length: int, pad_value: float = 0.0, axis: int = 0
) -> np.ndarray:
    current_length = array.shape[axis]
    if current_length > target_length:
        # Truncate the array
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(0, target_length)
        return array[tuple(slices)]
    elif current_length < target_length:
        # Pad the array
        pad_amount = target_length - current_length
        
        # Handle per-feature padding values
        if isinstance(pad_value, np.ndarray):
            # Create padding array with the same shape as array except along the padding axis
            pad_shape = list(array.shape)
            pad_shape[axis] = pad_amount
            
            # Broadcast pad_value to match the feature dimensions
            # Reshape pad_value to broadcast correctly
            broadcast_shape = [1] * array.ndim
            broadcast_shape[-1] = len(pad_value)  # Assuming features are on last axis
            pad_value_reshaped = pad_value.reshape(broadcast_shape)
            
            # Create the padding array
            padding = np.broadcast_to(pad_value_reshaped, pad_shape)
            
            # Concatenate along the specified axis
            return np.concatenate([array, padding], axis=axis)
        else:
            # Scalar padding - use np.pad as before
            pad_width = [(0, 0)] * array.ndim
            pad_width[axis] = (0, pad_amount)
            return np.pad(array, pad_width, mode="constant", constant_values=pad_value)
    else:
        return array

def pad_with_reflection(
    array: np.ndarray, target_length: int, axis: int = 0
) -> np.ndarray:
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

#MARK: Keras to TFLite conversion
def keras_to_tflite(
    model_path: Path,
    save_path: Path,
) -> None:
    model = keras.models.load_model(model_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Supported types are important for matching .keras and .tflite model outputs
    converter.target_spec.supported_types = [tf.float32]
    tflite_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_model)
    print(f"Converted Keras model to TFLite and saved to {save_path}")

