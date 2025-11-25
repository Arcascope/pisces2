import subprocess
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
import keras

from copy import deepcopy
from typing import Dict, List
import warnings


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


class SimplifiablePrefixTree:
    """
    A standard prefix tree with the ability to "simplify" itself by combining nodes with only one child.
    These also have the ability to "flatten" themselves, which means to convert all nodes at and below a certain depth into leaves on the most recent ancestor of that depth.
    """

    def __init__(
        self,
        delimiter: str = "",  # The delimiter to use when splitting words into characters. If empty, the words are treated as sequences of characters.
        key: str = "",  # The key of the current node in its parent's `.children` dictionary. If empty, the node is (likely) the root of the tree.
    ):
        """
        key : str
            The key of the current node in its parent's `.children` dictionary. If empty, the node is (likely) the root of the tree.
        children : Dict[str, SimplifiablePrefixTree]
            The children of the current node, stored in a dictionary with the keys being the children's keys.
        is_end_of_word : bool
            Whether the current node is the end of a word. Basically, is this a leaf node?
        delimiter : str
            The delimiter to use when splitting words into characters. If empty, the words are treated as sequences of characters.
        print_spacer : str
            The string to use to indent the printed tree.
        """
        self.key = key
        self.children: Dict[str, SimplifiablePrefixTree] = {}
        self.is_end_of_word = False
        self.delimiter = delimiter
        self.print_spacer = "++"

    def chars_from(self, word: str):
        """
        Splits a word into characters, using the `delimiter` attribute as the delimiter.
        """
        return word.split(self.delimiter) if self.delimiter else word

    def insert(self, word: str):
        """
        Inserts a word into the tree. If the word is already in the tree, nothing happens.
        """
        node = self
        for char in self.chars_from(word):
            if char not in node.children:
                node.children[char] = SimplifiablePrefixTree(self.delimiter, key=char)
            node = node.children[char]
        node.is_end_of_word = True

    def search(self, word: str) -> bool:
        """
        Searches for a word in the tree.
        """
        node = self
        for char in self.chars_from(word):
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_end_of_word

    def simplified(self) -> "SimplifiablePrefixTree":
        """
        Returns a simplified copy of the tree. The original tree is not modified.
        """
        self_copy = deepcopy(self)
        return self_copy.simplify()

    def simplify(self):
        """
        Simplifies the tree in place.
        """
        if len(self.children) == 1 and not self.is_end_of_word:
            child_key = list(self.children.keys())[0]
            self.key += child_key
            self.children = self.children[child_key].children
            self.simplify()
        else:
            current_keys = list(self.children.keys())
            for key in current_keys:
                child = self.children.pop(key)
                child.simplify()
                self.children[child.key] = child
        return self

    def reversed(self) -> "SimplifiablePrefixTree":
        """
        Returns a reversed copy of the tree, except with with `node.key` reversed versus the node in `self.children`. The original tree is not modified.
        """
        rev_self = SimplifiablePrefixTree(self.delimiter, key=self.key[::-1])
        rev_self.children = {k[::-1]: v.reversed() for k, v in self.children.items()}
        return rev_self

    def flattened(self, max_depth: int = 1) -> "SimplifiablePrefixTree":
        """
        Returns a Tree identical to `self` up to the given depth, but with all nodes at + below `max_depth` converted into leaves on the most recent ancestor of depth `max_depth - 1`.
        """
        flat_self = SimplifiablePrefixTree(self.delimiter, key=self.key)
        if max_depth == 0:
            if not self.is_end_of_word:
                warnings.warn(f"max_depth is 0, but {self.key} is not a leaf.")
            return flat_self
        if max_depth == 1:
            for k, v in self.children.items():
                if v.is_end_of_word:
                    flat_self.children[k] = SimplifiablePrefixTree(
                        self.delimiter, key=k
                    )
                else:
                    # flattened_children = v._pushdown()
                    for flattened_child in v._pushdown():
                        flat_self.children[flattened_child.key] = flattened_child
        else:
            for k, v in self.children.items():
                flat_self.children[k] = v.flattened(max_depth - 1)
        return flat_self

    def _pushdown(self) -> List["SimplifiablePrefixTree"]:
        """
        Returns a list corresponding to the children of `self`, with `self.key` prefixed to each child's key.
        """
        pushed_down = [c for k in self.children.values() for c in k._pushdown()]
        for i in range(len(pushed_down)):
            pushed_down[i].key = self.key + self.delimiter + pushed_down[i].key

        if not pushed_down:
            return [SimplifiablePrefixTree(self.delimiter, key=self.key)]
        else:
            return pushed_down

    def __str__(self):
        # prints .children recursively with indentation
        return self.key + "\n" + self.print_tree()

    def print_tree(self, indent=0) -> str:
        result = ""
        for key, child in self.children.items():
            result += self.print_spacer * indent + "( " + child.key + "\n"
            result += SimplifiablePrefixTree.print_tree(child, indent + 1)
        return result


class IdExtractor(SimplifiablePrefixTree):
    """
    Class extending the prefix trees that incorporates the algorithm for extracting IDs from a list of file names. The algorithm is somewhat oblique, so it's better to just use the `extract_ids` method versus trying to use the prfix trees directly at the call site.

    The algorithm is based on the assumption that the IDs are the same across all file names, but that the file names may have different suffixes. The algorithm reverses the file names, inserts them into the tree, and then simplifes and flattens that tree in order to find the IDs as leaves of that simplified tree.

    1. Insert the file name string into the tree, but with each string **reversed**.
    2. Simplify the tree, combining nodes with only one child.
    3. There may be unexpected suffix matches for these IDs, so we flatten the tree to depth 1, meaning all children of the root are combined to make leaves.
    4. The leaves are the IDs we want to extract. However, we must reverse these leaf keys to get the original IDs, since we reversed the file names in step 1.

    TODO:
    * If we want to find IDs for files with differing prefixes instead, we should instead insert the file names NOT reversed and then NOT reverse in the last step.

    * To handle IDs that appear in the middle of file names, we can use both methods to come up with a list of potential IDs based on prefix and suffix, then figure out the "intersection" of those lists. (Maybe using another prefix tree?)

    """

    def __init__(self, delimiter: str = "", key: str = ""):
        super().__init__(delimiter, key)

    def extract_ids(
        self, files: List[str], id_template: str | None, id_symbol: str
    ) -> List[str]:
        """
        Extracts IDs from a list of file names. If an ID template is provided, the algorithm will use that to extract the IDs. If not, the algorithm will extract the IDs based on the assumption that the files share a common structure.
        When providing an ID template, do it as follows: `"prefix" + id_symbol + "suffix"`. Either the prefix or suffix can be empty, but the `id_symbol` part must be present.
        An id_symbol is used to separate the prefix and suffix from the ID.
        """
        if len(files) == 0:
            raise ValueError("Please provide at least one file name to extract IDs")

        if len(files) == 1:
            if not id_template:
                raise ValueError(
                    "Please provide an ID template if you only have one file name."
                )
            else:
                file = files[0]
                prefix, suffix = id_template.split(id_symbol)
                id_str = file.replace(prefix, "").replace(suffix, "")
                return [id_str]

        if not id_template:
            for file in files:
                self.insert(file[::-1])
            return sorted([c.key for c in self.prefix_flattened().children.values()])
        else:
            ids = []
            for file in files:
                prefix, suffix = id_template.split(id_symbol)
                id_str = file.replace(prefix, "").replace(suffix, "")
                ids.append(id_str)

            return sorted(ids)

    def prefix_flattened(self) -> "IdExtractor":
        return self.simplified().flattened(1).reversed()