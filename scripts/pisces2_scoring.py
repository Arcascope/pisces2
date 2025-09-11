import os
import gc
import time
import csv
from collections import defaultdict
from dataclasses import dataclass
import random
from pathlib import Path
import pickle
from typing import Callable, Dict, List, Tuple

import scipy
import seaborn as sns
import tensorflow as tf
tf.data.experimental.enable_debug_mode()
tf.config.run_functions_eagerly(True)  # Disable ALL tf.function compilation
import keras
from keras import layers

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sklearn.metrics


import pisces2.data_sets as pds
import pisces2.learning as plearn
import pisces2.scoring as pscore
import pisces2.plotting as plotting
import pisces2.utils as putils
from pisces2.constants import END_HZ, TIMESTAMP_COL

# configuration
KERNEL_WIDTH = 15 * 4 + 1  # 15 minutes, 0.25 minutes per step
BASE_FILTERS = 8  # Base number of filters for Conv1D layers
BASE_DILATION = 3  # Base dilation rate for Conv1D layers
NUM_HEADS = 6  # number of attention heads
DILATION_MULTIPLIER = 2
FILTERS_MULTIPLIER = 2
# if this is True, class weights are overwritten below with empirically determined values.
BALANCE_WEIGHTS = False
ALPHA_TUNING = False
NUM_CLASSES = 4

MAX_INPUT_LEN = 2048


# Global configuration
WAKE_CLASS = 0
SLEEP_CLASS = 1 - WAKE_CLASS
# 1 for binary (sleep logits only),
# 2 for binary (wake+sleep probs),
# 3 for wake-NREM-REM,
# 4 for full stages
CLASS_NAMES = {
    4: ["Wake", "Light", "Deep", "REM"],
    3: ["Wake", "NREM", "REM"],
    2: ["Wake", "Sleep"],
    1: ["Wake", "Sleep"],  # Still binary, but only sleep output
}[NUM_CLASSES]

CLASS_INFO = {
    4: {
        0: "Wake",
        1: "Light",
        2: "Deep",
        3: "REM",
    },
    3: {
        0: "Wake",
        1: "NREM",
        2: "REM",
    },
    2: {
        0: "Wake",
        1: "Sleep",
    },
    1: {
        0: "Wake",
        1: "Sleep",
    },
}[NUM_CLASSES]

# [wake_weight, ...sleep_weight(s)]
wake_bias_weights = [10.0] + [1.0] * max(NUM_CLASSES - 1, 1)
CLASS_WEIGHTS = {
    4: [10.0, 0.2, 1.0, 1.0],
    3: [10.0, 0.2, 1.0],
}.get(NUM_CLASSES, wake_bias_weights)

# When N_CLASSES <= 2 and sleep class == 1, [0.95] equiv. to WASA95
SLEEP_CLASS_TARGET_ACCS = [0.95]

DATA_SET_PRETTY_NAMES = {
    "walch_et_al": "Healthy",
    "hf_disordered": "Clinical",
    "hf_raw": "Clinical",
    "dreamt": "DREAMT",
}

BASE_FREQUENCY = {
    "walch": 50.0,  # Hz
    "dreamt": 64.0,  # Hz
    "hf_disordered": 50.0,  # Hz
    "hf_raw": 50.0,  # Hz
}

MASK = {
    "walch": True,  # Mask PSG for Walch dataset
    "hf_disordered": True,  # Mask PSG for HF Disordered dataset
    "hf_raw": True,  # Mask PSG for HF Disordered dataset
    "dreamt": False,  # do not MASK PSG for Dreamt dataset
}

ACC_G = {
    "walch": 1.0,  # g factor for Walch dataset
    "hf_disordered": 1.0,  # g factor for HF Disordered dataset
    "hf_raw": 1.0,  # g factor for HF Raw dataset
    "dreamt": 1 / 64,  # g factor for Dreamt dataset
}

# def nuke_memory(threshold_gb=20):
#     """Force cleanup if memory usage exceeds threshold."""
#     import psutil
#     import gc
    
#     process = psutil.Process()
#     mem_gb = process.memory_info().rss / 1e9
    
#     if mem_gb > threshold_gb:
#         print(f"Memory usage {mem_gb:.1f}GB exceeds threshold, forcing cleanup...")
        
#         # Clear all TensorFlow state
#         keras.backend.clear_session()
        
#         # Force garbage collection
#         for _ in range(3):
#             gc.collect()
        
#         # Optional: restart TensorFlow
#         # This is drastic but effective
#         import sys
#         tf_modules = [m for m in sys.modules if 'tensorflow' in m]
#         for m in tf_modules:
#             del sys.modules[m]
        
#         # Re-import
#         import tensorflow as tf
#         tf.config.run_functions_eagerly(True)
        
#         return True
#     return False

def get_base_freq(data_set_name):
    for key in BASE_FREQUENCY:
        if key in data_set_name:
            return BASE_FREQUENCY[key]


def should_mask_psg(data_set_name):
    for key in MASK:
        if key in data_set_name:
            return MASK[key]


def get_acc_g_factor(data_set_name):
    for key in ACC_G:
        if key in data_set_name:
            return ACC_G[key]


def prepare_io(
    all_X_sequences: List[np.ndarray],
    all_y_sequences: List[np.ndarray],
    feature_dt: float,
    len_X: int,
    len_y: int = None,
    normalize_eps: float | None = 0.05,
    num_classes: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Prepare input/output arrays
    if len_y is None:
        len_y = len_X
    if num_classes is None:
        num_classes = NUM_CLASSES
    X = np.zeros((len(all_X_sequences), len_X, all_X_sequences[0].shape[1]))
    y = (
        np.full((len(all_y_sequences), len_y), -1, dtype=np.int32)
        if num_classes == 4
        else np.full((len(all_y_sequences), len_y, 1), -1.0, dtype=np.int32)
    )
    dt = np.arange(len_X, dtype=np.float32) * feature_dt  # Time axis for each sequence

    if normalize_eps is not None:
        # Normalize features within a data set
        # Compute mean and std for this dataset
        eps = normalize_eps
        max_X, min_X = np.quantile(np.vstack(all_X_sequences), [1 - eps, eps], axis=0)
        # Normalize each sequence
        all_X_sequences = [
            (seq - min_X) / (max_X - min_X + 1e-7) for seq in all_X_sequences
        ]

    for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
        X[i, : X_seq.shape[0]] = X_seq
        y[i, : y_seq.shape[0]] = y_seq

    return X, y, dt


@dataclass
class ModelXY:
    X: np.ndarray
    time: np.ndarray
    y: np.ndarray | None
    data_set_name: str | None = None


class SleepClassifier(plearn.LOOClassifier):

    @staticmethod
    def prepare_io(
        all_sequences_by_source: List[ModelXY],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare input/output arrays from sequences grouped by source dataset."""
        all_X_sequences = []
        all_y_sequences = []
        all_data_set_names = []
        feature_dt = None
        for model_xy in all_sequences_by_source:
            X_seq = model_xy.X
            t_seq = model_xy.time
            y_seq = model_xy.y
            dataset_name = model_xy.data_set_name

            if feature_dt is None:
                feature_dt = t_seq[1] - t_seq[0]

            print(
                f"Processing {dataset_name} with input shaped like: {X_seq.shape} and labels: {y_seq.shape}"
            )
            all_X_sequences.append(X_seq)
            all_y_sequences.append(y_seq)
            all_data_set_names.append(dataset_name)

        # Convert to numpy arrays
        dataset_array = np.array(all_data_set_names)

        # Find maximum number of sequences
        max_y_len = max([y.shape[0] for y in all_y_sequences])
        max_X_len = max([x.shape[0] for x in all_X_sequences])
        max_y_len = min(
            int(
                2 ** np.ceil(np.log2(max_y_len))
            ),  # Round up to nearest power of 2
            MAX_INPUT_LEN
        )
        max_X_len = min(
            int(
                2 ** np.ceil(np.log2(max_X_len))
            ),  # Round up to nearest power of 2
            MAX_INPUT_LEN
        )

        big_X_inputs: np.ndarray
        big_y_inputs: np.ndarray

        # Create padded arrays
        big_X_inputs = np.zeros(
            (len(all_X_sequences), max_X_len, all_X_sequences[0].shape[1]),
            dtype=np.float32,
        )
        # used to be able to select the values that are actually from data, versus padded to fit a fixed-size input
        # starts out all "False" because by default we assume it's padding. When processing, we will set the True where data is present
        big_X_data_select = np.full_like(big_X_inputs, False, dtype=bool)
        # This helps us select the padded part of channel 0 in the original big_X
        big_X_channel_0_select = np.full_like(big_X_inputs, True, dtype=bool)
        if NUM_CLASSES == 1:
            big_y_inputs = np.full(
                (len(all_X_sequences), max_y_len), -1, dtype=np.int32
            )
        else:
            big_y_inputs = np.full(
                (len(all_X_sequences), max_y_len), -1, dtype=np.int32
            )
        big_time = (
            np.arange(max_X_len, dtype=np.float32) * feature_dt
        )  # Time axis for each sequence

        # Fill arrays with actual data
        for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
            if X_seq.shape[0] > max_X_len:
                X_seq = X_seq[:max_X_len]
            if y_seq.shape[0] > max_y_len:
                y_seq = y_seq[:max_y_len]
            # pad with zeros before + after
            pad_before = (max_X_len - X_seq.shape[0]) // 2
            pad_after = max_X_len - X_seq.shape[0] - pad_before
            X_data_select = np.full_like(X_seq, True, dtype=bool)
            channel_0_select = np.full_like(X_seq[:, 0], True, dtype=bool)
            X_seq_padded = np.pad(
                X_seq, ((pad_before, pad_after), (0, 0)), mode="constant"
            )
            # pad this boolean array with "False" entries, to show where we do NOT have data
            X_data_select_padded = np.pad(
                X_data_select,
                ((pad_before, pad_after), (0, 0)),
                mode="constant",
                constant_values=False,
            )

            channel_0_select_padded = np.pad(
                channel_0_select,
                (pad_before, pad_after),
                mode="constant",
                constant_values=False,
            )

            big_X_inputs[i] = X_seq_padded
            big_X_data_select[i] = X_data_select_padded
            big_X_channel_0_select[i, :, 0] = channel_0_select_padded

            # find the same padding for y
            pad_before_y = (max_y_len - y_seq.shape[0]) // 2
            pad_after_y = max_y_len - y_seq.shape[0] - pad_before_y
            y_seq_padded = np.pad(
                y_seq, (pad_before_y, pad_after_y), mode="constant", constant_values=-1
            )
            big_y_inputs[i] = y_seq_padded.astype(np.int32)

        # now do normalization by dataset
        unique_sets = np.unique(dataset_array)
        for dataset_name in unique_sets:
            select = dataset_array == dataset_name
            # Stack all sequences for this dataset
            dataset_X = big_X_inputs[select]
            dataset_not_padded = big_X_data_select[select]
            dataset_to_normalize = dataset_X[dataset_not_padded]
            # 2 is the freq sum axis
            INACTIVE_THRESHOLD = 4.0
            dataset_to_normalize = dataset_to_normalize.reshape(-1, dataset_X.shape[-1])
            inactive_sel = dataset_to_normalize[..., 0] < INACTIVE_THRESHOLD 
            mean_value = np.mean(dataset_to_normalize[inactive_sel], axis=0)
            std_value = np.std(dataset_to_normalize[inactive_sel], axis=0)
            dataset_X = (dataset_X - mean_value) / (
                std_value + 1e-7
            )
            dataset_X[~dataset_not_padded] = 0.0  # zero out padding
            dataset_X[~big_X_channel_0_select[select]] = INACTIVE_THRESHOLD
            big_X_inputs[select] = dataset_X

        return big_X_inputs, big_y_inputs, big_time, dataset_array

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Dict[str, List[str]] = None,
        sleep_class_label: int = None,
    ) -> Dict[str, pds.MotionExtraction]:
        """Extract features for all subjects from all datasets."""
        all_features = {}

        # Use the consistent features cache directory instead of the passed parameter
        effective_cache_dir = self.features_cache_dir
        if effective_cache_dir:
            os.makedirs(effective_cache_dir, exist_ok=True)

        for dataset in self.datasets:
            dataset_name = dataset.name
            print(f"\nExtracting features for dataset: {dataset_name}")

            # Get subject IDs for this dataset
            if dataset_ignore_ids and dataset_name in dataset_ignore_ids:
                subject_ids = [
                    idno
                    for idno in dataset.ids
                    if idno not in dataset_ignore_ids[dataset_name]
                ]
            else:
                subject_ids = dataset.ids

            # Extract features for each subject in this dataset
            for subject_id in tqdm(
                subject_ids, desc=f"Extracting features from {dataset_name}"
            ):
                # Create a unique key combining dataset and subject
                unique_key = f"{dataset_name}_{subject_id}"

                # Cache file name
                def cache_name(unique_key):
                    return f"{unique_key}_features.pkl"

                if effective_cache_dir:
                    cache_path = Path(effective_cache_dir) / cache_name(unique_key)
                    if cache_path.exists():
                        print(f"Loading cached features from {cache_path}")
                        with open(cache_path, "rb") as f:
                            extraction = pickle.load(f)
                        all_features[unique_key] = extraction
                        continue

                try:
                    raw_accelerometer_data, raw_psg_data = pds.get_subject_data(
                        dataset, subject_id
                    )
                    if (raw_accelerometer_data is None) or (raw_psg_data is None):
                        print("Missing data for subject:", subject_id, "skipping!")
                        continue

                    # Handle dataset-specific preprocessing
                    if "dreamt" in dataset_name:
                        raw_psg_data = pds.map_psg_to_numeric_dreamt(raw_psg_data)
                    if "hf" in dataset_name:
                        raw_psg_data = pds.map_psg_to_numeric_hf_disordered(
                            raw_psg_data
                        )
                    

                    # Extract features
                    set_freq = END_HZ
                    nfft = 1024
                    extraction = pds.extract_motion(
                        raw_accelerometer_data=raw_accelerometer_data,
                        raw_psg_data=raw_psg_data,
                        resampling_frequency=set_freq,
                        mask_psg=should_mask_psg(dataset_name),
                        acc_g_factor=get_acc_g_factor(dataset_name),
                        sleep_class_label=sleep_class_label,
                        nfft=nfft,
                        # set up 15 second time step between FFT window
                        # to nicely align with 30 second PSG epochs
                        noverlap=(nfft - 15 * set_freq),
                        num_classes=NUM_CLASSES,
                    )

                    # Add metadata to track dataset and subject
                    extraction.dataset_name = dataset_name
                    extraction.subject_id = subject_id

                    all_features[unique_key] = extraction

                    if effective_cache_dir:
                        # Save to cache
                        cache_path = Path(effective_cache_dir) / cache_name(unique_key)
                        with open(cache_path, "wb") as f:
                            pickle.dump(extraction, f)
                        print(f"Features for {unique_key} saved to {cache_path}")

                except Exception as e:
                    print(
                        f"Error processing subject {subject_id} from {dataset_name}: {e}"
                    )
                    raise e
                    continue

        return all_features

    def _regularizer(self):
        """Return a regularizer for Conv1D layers."""
        return self._l1reg()

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.config.l1reg)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.config.l1reg, l2=1e-4)

    def create_model(
        self,
        input_shape: tuple,
        name="sleep_conv1d",
    ) -> keras.Model:
        """Create a Conv1D-based neural network for sleep classification."""

        # Multi-class classification
        # Main branch - existing architecture
        main_input = layers.Input(shape=input_shape)

        # Main processing path
        main_branch = self.create_main_path(
            main_input,
            n_layers=2,
            base_filters=self.base_filters,
            filters_multiplier=self.filters_multiplier,
            kernel_width=self.kernel_width,
        )

        wide_branch = self.create_wide_path(
            main_input,
            n_layers=2,
            base_filters=self.base_filters,
            kernel_width=self.kernel_width,
            base_dilation=self.base_dilation,
            dilation_multiplier=self.dilation_multiplier,
        )

        # Concatenate branches before final classification
        combined = layers.Concatenate()([main_branch, wide_branch])

        pre_output = self.attention_block(
            combined,
            num_heads=self.config.num_heads,
        )
        # pre_output = combined
        # pre_output = main_branch
        # Polish the distribution with a final 1D conv
        final_filters = self.num_classes
        output = layers.Conv1D(
            final_filters,
            kernel_size=5,
            padding="same",
            activation=None,
            kernel_regularizer=self._regularizer(),
        )(pre_output)

        # add Pool with input width 2, stride 2, to halve the output time (axis 1)
        output = layers.MaxPooling1D(pool_size=2, strides=2)(output)

        model = keras.Model(inputs=main_input, outputs=output, name=name)

        # Create debug model for visualization
        debug_outputs = {
            'main_branch': main_branch,
            'wide_branch': wide_branch, 
            'combined': combined,
            'attention_output': pre_output,
            'final_output': output
        }
        debug_model = keras.Model(inputs=main_input, outputs=debug_outputs, name=f"{name}_debug")
        model.debug_model = debug_model

        return model
    
    def create_wide_path(
        self,
        main_input: layers.Input,
        kernel_width: int,
        n_layers: int = 3,
        base_filters: int = 4,
        base_dilation: int = 2,
        dilation_multiplier: int = 2,
    ) -> layers.Layer:
        """Create a wide path for long-term temporal context."""
        filters = base_filters
        dilation = base_dilation

        # Wide/dilated branch for long-term temporal context
        wide_branch = main_input
        for i in range(n_layers):
            wide_branch = self.conv1d_block(
                x=wide_branch,
                filters=int(filters),
                kernel_size=kernel_width,
                dilation_rate=dilation,
                name=f"wide_{i}",
            )
            dilation *= dilation_multiplier

        return wide_branch

    def create_main_path(
        self,
        main_input: layers.Input,
        kernel_width: int,
        n_layers: int = 2,
        base_filters: int = 4,
        filters_multiplier: int = 2,
    ) -> layers.Layer:
        """Create the main path for short-term temporal context."""
        filters = base_filters

        main_branch = main_input
        for i in range(n_layers):
            main_branch = self.conv1d_block(
                x=main_branch,
                filters=int(filters),
                kernel_size=kernel_width,
                name=f"main_{i}",
            )
            filters *= filters_multiplier

        return main_branch

    def conv1d_block(
        self, x, filters: int, kernel_size: int, dilation_rate: int = 1, name: str = None
    ):
        y = layers.Conv1D(
            filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            activation=None,
            kernel_regularizer=self._regularizer(),
            name=f"conv_{name}",
        )(x)
        y = layers.BatchNormalization(name=f"bn_{name}")(y)
        y = layers.LeakyReLU(name=f"lky_{name}")(y)

        return y

    def attention_block(self, x, num_heads=4, ff_filters=None, ff_kernel_size=3, block_idx: int = 0):
        if ff_filters is None:
            ff_filters = x.shape[-1] * 2

        # Multi-head attention with causal masking for temporal dependencies
        attention = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=x.shape[-1] // num_heads,
            dropout=0.1
        )
        
        attn_out = attention(x, x, use_causal_mask=True)
            
        x = layers.Add(name=f"attn_add_0_{block_idx}")([x, attn_out])
        x = layers.LayerNormalization(name=f"attn_ln_0_{block_idx}")(x)

        # Feed forward with wider kernels for local temporal patterns
        # This captures short-term transition patterns between sleep stages
        ff = layers.Conv1D(
            ff_filters,
            kernel_size=ff_kernel_size,
            padding="same",
            activation="gelu",  # Better for sequence modeling
            kernel_regularizer=self._regularizer(),
            name=f"attn_c1_{block_idx}",
        )(x)
        ff = layers.Dropout(0.1, name=f"attn_dropout_{block_idx}")(ff)
        ff = layers.Conv1D(
            x.shape[-1], 
            kernel_size=ff_kernel_size, 
            padding="same",
            kernel_regularizer=self._regularizer(),
            name=f"attn_c2_{block_idx}"
        )(ff)
        x = layers.Add(name=f"attn_add_1_{block_idx}")([x, ff])
        x = layers.LayerNormalization(name=f"attn_ln_1_{block_idx}")(x)
        
        return x

    def perform_cross_validation(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        if self.config.k_new is not None:
            if self.config.leave_k_out is not None:
                return self.add_new_leave_k_out_fixed_mc(
                    all_features,
                )
            else:
                return self.add_k_new_mc_cv(
                    all_features,
                )
        elif self.config.leave_k_out is not None:
            return self.leave_k_out_mc(
                all_features,
            )
        else:
            return self.leave_one_out_cv(
                all_features,
            )
        

    def add_k_new_mc_cv(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        """Runs an experiment where we add k subjects from the testing set to the training set.

        Otherwise, artifacts are very similar to leave_one_out_cv.


        This is inspired by discovering that the performance of the model improves when we include more diverse subjects in the training set, according to LOO CV. That leads us to wonder: how many do we need to add to the training set before the performance is significantly better?
        """
        unique_keys = list(all_features.keys())
        results = []

        # Initialize CSV file with headers if it doesn't exist
        csv_path = self.output_dir.parent / f"cv_results_{NUM_CLASSES}_stages_added_subjects.csv"
        # we'll use csv DictWriter below, headers are defined via the keys

        # First, prepare all sequences and find max length
        all_sequences_with_source = []
        subject_ids = []

        print("Preparing sequences for all subjects from all datasets...")
        feature_dt = None
        for unique_key in unique_keys:
            dataset_name = all_features[unique_key].dataset_name
            if dataset_name not in (self.config.testing_sets + self.config.training_sets):
                continue
            features = all_features[unique_key].features
            labels = all_features[unique_key].labels
            times = all_features[unique_key].feature_time
            subject_id = all_features[unique_key].subject_id

            print(
                f"Processing {unique_key} (dataset: {dataset_name}, subject: {subject_id}) "
                f"with input shaped like: {features.shape} and labels: {labels.shape}"
            )
            print("Unique labels:", np.unique(labels))

            # Add data validation
            assert not np.any(
                np.isnan(features)
            ), f"{unique_key}: features contains NaN values"
            assert not np.any(
                np.isinf(features)
            ), f"{unique_key}: features contains Inf values"
            assert not np.any(
                np.isnan(labels)
            ), f"{unique_key}: labels contains NaN values"
            assert not np.any(
                np.isinf(labels)
            ), f"{unique_key}: labels contains Inf values"

            # Debugging data statistics
            print(
                f">>> {unique_key} features stats: min={np.min(features)}, max={np.max(features)}, mean={np.mean(features)}"
            )
            print(f">>> {unique_key} unique labels: {np.unique(labels)}")

            all_sequences_with_source.append(
                ModelXY(X=features, y=labels, time=times, data_set_name=dataset_name)
            )
            subject_ids.append(subject_id)

        subject_ids = np.array(subject_ids)
        big_X_inputs, big_y_inputs, big_time, dataset_array = self.prepare_io(
            all_sequences_with_source
        )
        del all_sequences_with_source

        # save these inputs
        np.savez_compressed(self.features_cache_dir / f"cv_inputs.npz",
                            X=big_X_inputs, y=big_y_inputs, time=big_time, datasets=dataset_array,
                            subject_ids=subject_ids)

        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=CLASS_NAMES[idx]
                    )
                )

        summary_model = self.create_model(input_shape=big_X_inputs[0].shape)
        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        training_set = np.isin(dataset_array, training_sets)
        testing_set = np.isin(dataset_array, testing_sets)

        base_training_X = big_X_inputs[training_set]
        base_training_y = big_y_inputs[training_set]
        base_training_datasets = dataset_array[training_set]
        base_training_subjects = subject_ids[training_set]

        new_data_set = big_X_inputs[testing_set]
        new_data_labels = big_y_inputs[testing_set]
        new_data_datasets = dataset_array[testing_set]
        new_data_subjects = subject_ids[testing_set]

        roc_curves = {}
        # convert single k-new into list, for uniformity of processing
        if isinstance(self.config.k_new, int):
            self.config.k_new = [self.config.k_new]

        for k in self.config.k_new:
            if k < 0:
                k = len(new_data_set) + k
            print(f"Adding {k} subjects to training set from testing set.")
            for iter_i in range(self.config.mc_iter):
                if k > 0:
                    new_train_pop = random.sample(range(len(new_data_set)), k)
                    test_pop = np.array([i for i in range(len(new_data_set)) if i not in new_train_pop])
                    new_train_pop = np.array(new_train_pop)
                    # Prepare train/test split
                    # Get test data
                    test_subjects = new_data_subjects[test_pop]

                    X_test: np.ndarray = new_data_set[test_pop]
                    y_test: np.ndarray = new_data_labels[test_pop]
                    test_dataset: np.ndarray = np.unique(new_data_datasets[test_pop])
                    if testing_sets and not any([ts in test_dataset for ts in testing_sets]):
                        print(
                            f"Skipping subject {test_subjects} from dataset {test_dataset} as it's not in testing sets."
                        )
                        continue

                    # Get training data by stacking the base X with the train_idx
                    X_train = np.concatenate([
                        base_training_X,
                        new_data_set[new_train_pop],
                    ], axis=0)
                    y_train = np.concatenate([
                        base_training_y,
                        new_data_labels[new_train_pop],
                    ], axis=0)
                    sets_train = np.concatenate([
                        base_training_datasets,
                        new_data_datasets[new_train_pop],
                    ], axis=0)
                else:
                    X_train = base_training_X
                    y_train = base_training_y
                    sets_train = base_training_datasets

                    X_test = new_data_set
                    y_test = new_data_labels
                    test_subjects = new_data_subjects
                    test_dataset = np.unique(new_data_datasets).tolist()

                set_counts = np.unique(sets_train, return_counts=True, equal_nan=False)
                set_count_dict = {k: v for k, v in zip(set_counts[0], set_counts[1])}
                print(f"Training data shape: {X_train.shape}, labels: {y_train.shape}, sets: {set_count_dict}")

                test_key = f"{k}_new_{iter_i+1}_of_{self.config.mc_iter}_added_subjects"

                # Check cache
                cache_file = self.cache_dir / f"cv_fold_{test_key}_minimal.pkl"
                print(f"Checking cache for {test_key} at {cache_file}")
                if cache_file.exists():
                    print(f"Loading cached results for {test_key}")
                    with open(cache_file, "rb") as f:
                        fold_result = pickle.load(f)
                    results.append(fold_result)
                    continue


                # Create and compile model
                model = self.create_model(input_shape=X_train[0].shape)

                # Create the physiological model
                # model = PhysiologicalSleepTrainer(num_classes=NUM_CLASSES)  # Adjust num_classes as needed

                # # Build the model
                # model.build(input_shape=[None, X_train.shape[1], X_train.shape[2]])

                # Compile (loss is handled internally now)
                optimizer = keras.optimizers.AdamW(learning_rate=self.config.initial_lr)
                model.compile(
                    optimizer=optimizer,
                    loss=plearn.MaskedMetrics.masked_focal_loss,
                    metrics=training_metrics,
                )
                # model.compile(
                #     optimizer=optimizer,
                #     metrics=training_metrics,  # Your existing metrics
                # )
                # Setup callbacks
                checkpoint_path = self.cache_dir / f"best_model_{test_key}.keras"
                monitor_metric = "val_masked_accuracy"
                # metric_mode = 'min'
                metric_mode = "max"  # We want to maximize accuracy
                callbacks = [
                    keras.callbacks.EarlyStopping(
                        monitor=monitor_metric,
                        patience=30,
                        restore_best_weights=True,
                        verbose=0,
                        mode=metric_mode,
                    ),
                    keras.callbacks.ModelCheckpoint(
                        checkpoint_path,
                        monitor=monitor_metric,
                        save_best_only=True,
                        verbose=0,
                        mode=metric_mode,
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor=monitor_metric,
                        factor=0.8,
                        patience=15,
                        min_lr=1e-6,
                        verbose=0,
                        mode=metric_mode,
                    ),
                ]

                # Train model
                history = model.fit(
                    X_train,
                    y_train,
                    batch_size=self.config.batch,
                    epochs=self.config.epochs,
                    validation_split=0.2,
                    callbacks=callbacks,
                    verbose=0,
                )

                # contextualize the results, compare stats of train and test sets
                print(
                    f"X_train\n\tmean: {np.mean(X_train, axis=(0, 1))}\n\t std: {np.std(X_train, axis=(0, 1))}"
                )
                print(
                    f"X_test\n\tmean: {np.mean(X_test, axis=(0, 1))}\n\t std: {np.std(X_test, axis=(0, 1))}"
                )

                if k > 0:
                    set_select = np.isin(sets_train, test_dataset)
                    X_train_from_test_set = X_train[set_select]
                    y_train_from_test_set = y_train[set_select]
                else:
                    X_train_from_test_set = X_train
                    y_train_from_test_set = y_train
                y_train_pred_logits = model(X_train_from_test_set, training=False)
                outputs_1d = y_train_pred_logits.shape[-1] == 1
                if outputs_1d:
                    y_train_pred_logits = y_train_pred_logits[
                        ..., -1
                    ]  # Get logits for the sleep class
                    y_train_pred_proba = 1 / (1 + np.exp(-y_train_pred_logits))
                    y_train_pred_proba = tf.stack(
                        [1 - y_train_pred_proba, y_train_pred_proba], axis=-1
                    ).numpy()
                else:
                    y_train_pred_proba = tf.nn.softmax(y_train_pred_logits, axis=-1).numpy()

                if SLEEP_CLASS_TARGET_ACCS is not None:
                    thresholds = np.zeros(len(SLEEP_CLASS_TARGET_ACCS), dtype=np.float32)
                    # Find optimal threshold for each sleep accuracy point
                    sleep_proba = 1 - y_train_pred_proba[..., WAKE_CLASS]
                    not_i = y_train_from_test_set != WAKE_CLASS
                    for i in range(len(SLEEP_CLASS_TARGET_ACCS)):
                        thresholds[i] = (
                            pscore.ThresholdFinder.find_optimal_threshold_binary_search(
                                y_true=not_i,
                                y_pred=sleep_proba,
                                target_class=1,
                                target_accuracy=SLEEP_CLASS_TARGET_ACCS[i],
                                from_logits=False,
                            )
                        )

                    print(f"Optimal thresholds from {test_dataset}: {thresholds.tolist()}")
                else:
                    thresholds = [None]  # hacky way to turn off threshold, just argmax
                # optimal_threshold.thresholds = tf.constant(thresholds, dtype=tf.float32)

                print("Evaluating model on training data to find optimal thresholds...")
                y_train_pred, y_train_proba, metrics_train = plearn.evaluate_predictions(
                    y_test=y_train_from_test_set,
                    y_pred=y_train_pred_proba,
                    class_info=CLASS_INFO,
                    sleep_threshold=thresholds[0],
                    sleep_class_label=SLEEP_CLASS,
                    wake_class_label=WAKE_CLASS,
                    from_logits=False,
                    num_classes=NUM_CLASSES,
                )
                plearn.print_metrics(metrics_train)

                # Evaluate on test set
                print("Evaluating model on test data...")
                y_test_logits = model(X_test, training=False)
                if outputs_1d:
                    y_test_logits = y_test_logits[..., -1]  # Get logits for the sleep class
                    y_test_proba = 1 / (1 + np.exp(-y_test_logits))
                    y_test_proba = tf.stack(
                        [1 - y_test_proba, y_test_proba], axis=-1
                    ).numpy()
                else:
                    y_test_proba = tf.nn.softmax(y_test_logits, axis=-1).numpy()
                y_pred_class, y_pred_prob, metrics = plearn.evaluate_predictions(
                    y_test=y_test,
                    y_pred=y_test_proba,
                    class_info=CLASS_INFO,
                    sleep_threshold=thresholds[0],
                    sleep_class_label=SLEEP_CLASS,
                    wake_class_label=WAKE_CLASS,
                    from_logits=False,
                    num_classes=NUM_CLASSES,
                )
                plearn.print_metrics(metrics)

                # Now use sklearn to compute ROC curves for wake vs sleep
                test_y_flattened = y_test.reshape(-1,)
                test_y_flat_sleep_proba = (1 - y_pred_prob[..., WAKE_CLASS]).reshape(-1,)
                test_y_flattened_not_masked = test_y_flattened >= 0
                test_y_flattened = test_y_flattened[test_y_flattened_not_masked]
                test_y_flat_sleep_proba = test_y_flat_sleep_proba[test_y_flattened_not_masked]

                # with sleep as the positive class
                fpr, tpr, thresholds = sklearn.metrics.roc_curve(
                    y_true=(test_y_flattened != WAKE_CLASS).astype(int),
                    y_score=test_y_flat_sleep_proba,
                    pos_label=1,
                )
                roc_curves[f"{test_key}_{iter_i+1}"] = {
                    "fpr": fpr,
                    "tpr": tpr,
                    "thresholds": thresholds,
                    "test_dataset": f"{k} added"
                }
                #MARK: ROC curves
                np.savez(self.output_dir / "roc_curves.npz", roc_curves, allow_pickle=True)
                assert (self.output_dir / "roc_curves.npz").exists(), "Failed to save ROC curves"
                fig, ax = plotting.plot_roc_curves(
                    roc_curves,
                    figsize=(20, 10),
                    title=f"{self.config.mc_iter} x Adding new subjects to training set",
                    dataset_pretty_names=DATA_SET_PRETTY_NAMES,
                    mean_curves_only=True,
                    add_ci_shading=False
                )
                roc_plot_path = self.output_dir / "roc_curves.png"
                fig.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
                if not roc_plot_path.exists():
                    raise Exception("Failed to save ROC curve plot")
                print(f"Saved ROC curve to: {roc_plot_path}")
                plt.close(fig)

                #MARK: Save the model
                model_save_path = self.cache_dir / "final" / f"model_{test_key}.keras"
                os.makedirs(model_save_path.parent, exist_ok=True)
                model.save(model_save_path)
                print(f"Model saved to {model_save_path}")

                # Get original test features for plotting
                test_features = X_test

                #MARK: CSV results
                datasets_combined = "+".join([ds for ds in training_sets]) \
                    + "+" + f"{k}"
                if "confusion_matrix" in metrics:
                    metrics.pop("confusion_matrix")
                row_data = {
                    "unique_key": test_key,
                    "train_dataset": datasets_combined,
                    "commit_hash": self.run_metadata["commit_hash"],
                    "run_start_time": self.run_metadata["start_time"],
                    **metrics,
                }
                # row_data_training = {
                #     "unique_key": f"{test_key}_train",
                #     "subject_id": test_subject,
                #     "test_dataset": f"{test_dataset}_train",
                #     "train_dataset": datasets_combined,
                #     "commit_hash": self.run_metadata["commit_hash"],
                #     "run_start_time": self.run_metadata["start_time"],
                #     **metrics_train,
                # }

                # Write row to CSV using csv.DictWriter
                with open(csv_path, "a", newline="") as f:
                    fieldnames = list(row_data.keys())
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    # Write header only if file is empty
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row_data)

                results.append(row_data)
                self.print_memory_usage()

        # Print summary of model architecture
        summary_model.summary()

        return results
    def print_memory_usage(self):
        import psutil

        process = psutil.Process()
        print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")
    
    def _run_single_iteration(self,
                              X_train: np.ndarray,
                              y_train: np.ndarray,
                              X_test: np.ndarray,
                              y_test: np.ndarray,
                              sets_train: np.ndarray,
                              ids_test: np.ndarray,
                              ids_train: np.ndarray,
                              roc_legend_key: str,
                              training_sets: List[str],
                              testing_sets: List[str],
                              training_metrics: List[Callable],
                              loss: Callable,
                              initial_lr: float,
                              test_key: str,
                              epochs: int,
                              batch: int,
                              fit_verbose: int = 0):
        start = time.time()
        # Create and compile model
        model = self.create_model(input_shape=X_train[0].shape)

        # Compile
        optimizer = keras.optimizers.AdamW(learning_rate=self.config.initial_lr,
                                           weight_decay=self.config.weight_decay,
                                           clipnorm=1.0)
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=training_metrics,
        )
        # Setup callbacks
        checkpoint_path = self.cache_dir / f"best_model_{test_key}.keras"
        monitor_metric = "val_masked_accuracy"
        metric_mode = "max"  # We want to maximize accuracy
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=30,
                restore_best_weights=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor=monitor_metric,
                save_best_only=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.8,
                patience=15,
                min_lr=1e-6,
                verbose=0,
                mode=metric_mode,
            ),
        ]

        # Train model
        print(f"\nTraining shape: {X_train.shape} -> {y_train.shape}")
        print(f"Testing shape: {X_test.shape} -> {y_test.shape}")

        start = time.time()
        _ = model.fit(
            X_train,
            y_train,
            batch_size=batch,
            epochs=epochs,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=fit_verbose,
        )
        end = time.time()
        print(f">>>>>>> Took {end - start:.2f} seconds to train 1 split")


        # contextualize the results, compare stats of train and test sets
        print(
            f"X_train\n\tmean: {np.mean(X_train, axis=(0, 1))}\n\t std: {np.std(X_train, axis=(0, 1))}"
        )
        test_means = np.mean(X_test, axis=0)
        while test_means.ndim > 1:
            test_means = np.mean(test_means, axis=0)

        test_stds = np.std(X_test, axis=0)
        while test_stds.ndim > 1:
            test_stds = np.std(test_stds, axis=0)
        print(
            f"X_test\n\tmean: {test_means}\n\t std: {test_stds}"
        )

        if testing_sets:
            set_select = np.full(
                shape=sets_train.shape,
                fill_value=False,
                dtype=bool)
            for ds in testing_sets:
                if ds in training_sets:
                    set_select = np.logical_or(set_select, sets_train == ds)
            if np.sum(set_select) > 0:
                X_train_from_test_set = X_train[set_select]
                y_train_from_test_set = y_train[set_select]
            else:
                print("Warning: No training data from testing sets, using all training data for thresholding.")
                X_train_from_test_set = X_train
                y_train_from_test_set = y_train
        else:
            X_train_from_test_set = X_train
            y_train_from_test_set = y_train
        print(f"Evaluating on {X_train_from_test_set.shape[0]} subjects")
        y_train_pred_logits = model(X_train_from_test_set, training=False)
        outputs_1d = y_train_pred_logits.shape[-1] == 1
        if outputs_1d:
            y_train_pred_logits = y_train_pred_logits[
                ..., -1
            ]  # Get logits for the sleep class
            y_train_pred_proba = 1 / (1 + np.exp(-y_train_pred_logits))
            y_train_pred_proba = tf.stack(
                [1 - y_train_pred_proba, y_train_pred_proba], axis=-1
            ).numpy()
        else:
            y_train_pred_proba = tf.nn.softmax(y_train_pred_logits, axis=-1).numpy()

        sleep_proba = 1 - y_train_pred_proba[..., WAKE_CLASS]
        if SLEEP_CLASS_TARGET_ACCS is not None:
            thresholds = np.zeros(len(SLEEP_CLASS_TARGET_ACCS), dtype=np.float32)
            # Find optimal threshold for each sleep accuracy point
            not_masked = y_train_from_test_set >= 0
            not_i = y_train_from_test_set != WAKE_CLASS
            for i in range(len(SLEEP_CLASS_TARGET_ACCS)):
                thresholds[i] = (
                    pscore.ThresholdFinder.find_optimal_threshold_binary_search(
                        y_true=not_masked & not_i,
                        y_pred=sleep_proba,
                        target_class=1,
                        target_accuracy=SLEEP_CLASS_TARGET_ACCS[i],
                        from_logits=False,
                    )
                )

            print(f"Optimal thresholds from {roc_legend_key}: {thresholds.tolist()}")
        else:
            thresholds = [None]  # hacky way to turn off threshold, just argmax
        # optimal_threshold.thresholds = tf.constant(thresholds, dtype=tf.float32)

        print("Evaluating model on training data to find optimal thresholds...")
        y_train_pred, y_train_proba, metrics_train = plearn.evaluate_predictions(
            y_test=y_train_from_test_set,
            y_pred=y_train_pred_proba,
            class_info=CLASS_INFO,
            sleep_threshold=thresholds[0],
            sleep_class_label=SLEEP_CLASS,
            wake_class_label=WAKE_CLASS,
            from_logits=False,
            num_classes=NUM_CLASSES,
        )
        plearn.print_metrics(metrics_train)

        # Evaluate on test set
        print("Evaluating model on test data...")
        X_eval = X_test[None, ...] if X_test.ndim < X_train.ndim else X_test
        y_test_logits = model(X_eval, training=False)
        if outputs_1d:
            y_test_logits = y_test_logits[..., -1]  # Get logits for the sleep class
            y_test_proba = 1 / (1 + np.exp(-y_test_logits))
            y_test_proba = tf.stack(
                [1 - y_test_proba, y_test_proba], axis=-1
            ).numpy()
        else:
            y_test_proba = tf.nn.softmax(y_test_logits, axis=-1).numpy()
        y_pred_class, y_pred_prob, metrics = plearn.evaluate_predictions(
            y_test=y_test,
            y_pred=y_test_proba,
            class_info=CLASS_INFO,
            sleep_threshold=thresholds[0],
            sleep_class_label=SLEEP_CLASS,
            wake_class_label=WAKE_CLASS,
            from_logits=False,
            num_classes=NUM_CLASSES,
        )
        plearn.print_metrics(metrics)


        #MARK: Save the model
        model_save_path = self.cache_dir / "final" / f"model_{test_key}.keras"
        os.makedirs(model_save_path.parent, exist_ok=True)
        model.save(model_save_path)
        print(f"Model saved to {model_save_path}")

        # Get original test features for plotting

        training_datasets_combined = "+".join([ds for ds in training_sets])
        testing_datasets_combined = "+".join([ds for ds in testing_sets])
        row_data = {
            "unique_key": test_key,
            "roc_legend_key": roc_legend_key,
            "test_ids": "+".join(ids_test.astype(str).tolist()),
            "test_dataset": testing_datasets_combined,
            "train_dataset": training_datasets_combined,
            "commit_hash": self.commit_hash,
            "run_start_time": self.start_time,
            **metrics,
        }

        roc_data = self.compute_roc_data(
            y_test=y_test,
            y_test_proba=y_test_proba,
            legend_key=roc_legend_key,
            test_ids=ids_test
        )

        # remove confusion matrix
        if "confusion_matrix" in row_data:
            row_data.pop("confusion_matrix")
        self.print_memory_usage()
        end = time.time()
        print(f">>>>>>> Single split took {end - start:.2f} seconds.")

        return row_data, roc_data, y_pred_prob, y_pred_class, model
    
    def load_csv_results(self, csv_path: Path):
        """Load results from a CSV file."""

        self.csv_path = csv_path
        if csv_path.exists():
            self.results = pd.read_csv(csv_path)
            return

        self.results = None
    
    def add_result_row(self,
                       row_data: Dict[str, float | int | str],
                       save_csv: bool = True):
        if self.results is None:
            print(f"Setting up new results table. First row: {row_data}")
            self.results = pd.DataFrame([row_data])
        else:
            self.results.loc[len(self.results)] = row_data
        if save_csv:
            csv_path = self.csv_path
            # Ensure the directory exists
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            # Save to CSV
            self.results.to_csv(csv_path, index=False)
            print(f"Results saved to {csv_path}")

        return len(self.results)
    
    def get_csv_path(self) -> Path:
        """Get the path to the CSV file where results are saved."""
        return self.output_dir.parent / f"cv_results_{NUM_CLASSES}_stages.csv"
    
    def get_lko_add_n_path(self) -> Path:
        """Get the path to the leave-k-out cross-validation results file."""
        return self.output_dir.parent / f"lko_add_n_results_{NUM_CLASSES}_stages.csv"
    
    def get_roc_path(self) -> Path:
        """Get the path to the ROC curves file."""
        return self.get_roc_extn_path("npz")
    
    def get_roc_plot_path(self) -> Path:
        """Get the path to the ROC curves plot."""
        return self.get_roc_extn_path("png")
    
    def get_roc_extn_path(self, extn: str) -> Path:
        return self.output_dir / f"roc_curves.{extn}"
    
    def save_roc_data(self,
                     roc_curves: Dict[str, np.ndarray | float],
                     fpr_to_mark: float | Dict[str, float] = None,
                     title: str | None = None,
                     save_npz: bool = True,
                     plot_curves: bool = True) -> Dict[str, np.ndarray | float]:
        """Add ROC data to the existing dictionary and optionally save it."""
        roc_path = self.get_roc_path()
        if roc_curves is None:
            # Load existing ROC curves if they exist
            roc_curves = {}
            if roc_path.exists():
                with np.load(roc_path, allow_pickle=True) as data:
                    roc_curves = data['arr_0'].item()


        if save_npz:
            np.savez(roc_path, roc_curves, allow_pickle=True)
            print(f"ROC curves saved to {roc_path}")
        if plot_curves:
            fig, ax = plotting.plot_roc_curves(
                roc_curves,
                figsize=(20, 10),
                title=title or "ROC Curves",
                dataset_pretty_names=DATA_SET_PRETTY_NAMES,
                fpr_to_mark=fpr_to_mark,
                mean_curves_only=True,
                add_ci_shading=False
            )
            roc_plot_path = self.get_roc_plot_path()
            fig.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
            if not roc_plot_path.exists():
                raise Exception("Failed to save ROC curve plot")
            print(f"Saved ROC curve to: {roc_plot_path}")
            plt.close(fig)

        return roc_curves

    def compute_roc_data(self,
                          y_test: np.ndarray,
                          y_test_proba: np.ndarray,
                          test_ids: np.ndarray,
                          legend_key: str,
                          plot_bottom_tpr: bool = False):
        #MARK: ROC Curves
        # Now use sklearn to compute ROC curves for wake vs sleep
        # with sleep as the positive class
        y_test_sleep_proba = (1 - y_test_proba[..., WAKE_CLASS])
        y_test_proba_flat_sleep = y_test_sleep_proba.reshape(-1,)
        y_test_flat = y_test.reshape(-1,)
        y_test_valid = y_test_flat >= 0  # discard -1 labels
        y_test_flat = y_test_flat[y_test_valid]
        y_test_proba_flat_sleep = y_test_proba_flat_sleep[y_test_valid]
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(
            y_true=(y_test_flat != WAKE_CLASS).astype(int),
            y_score=y_test_proba_flat_sleep,
            pos_label=1,
        )
        roc_data = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "legend_key": legend_key,
        }

        if plot_bottom_tpr:
            # There is a threshold giving 0.0 FPR and > 0.0 TPR.
            # This picks the largest threshold with FPR == 0.0,
            # applies the threshold, and plots the resulting hypnogram.
            bottom_idx = np.where(fpr == 0)[0][-1]
            bottom_threshold = thresholds[bottom_idx]
            bottom_tpr = tpr[bottom_idx]
            print(f"Bottom threshold: {bottom_threshold}, TPR: {bottom_tpr}")
            y_test_pred = (y_test_sleep_proba >= bottom_threshold).astype(int)
            # make 3d to uniformize when there's a batch of testers
            # if y_test_pred.ndim == 2:
            #     y_test_pred = y_test_pred[None, ...]
            for i in range(y_test_pred.shape[0]):
                subject_id = test_ids[i]
                print(f"Plotting hypnogram for {subject_id} with bottom threshold {bottom_threshold}")
                this_y_true = y_test[i]
                this_y_pred = y_test_pred[i]
                this_mask = this_y_true >= 0
                this_y_true_filt = this_y_true[this_mask]
                this_y_pred_filt = this_y_pred[this_mask]
                true_wakes = this_y_true_filt != WAKE_CLASS 
                correct_pred_wakes = this_y_pred_filt[true_wakes] != WAKE_CLASS
                this_tpr = np.mean(correct_pred_wakes)
                plotting.plot_hypnogram(
                    y_true=np.where(this_y_true > 0, 1, this_y_true),
                    y_pred=y_test_pred[i],
                    y_proba=y_test_sleep_proba[i],
                    threshold=bottom_threshold,
                    title=f"ID: {subject_id} Thr: {bottom_threshold} TPR: {this_tpr:.3f}",
                    saveto=self.output_dir / f"{subject_id}_bottom_tpr_hypnogram.png",
                )


        return roc_data
    
    def visualize_branch_activations(self, model, X_sample, y_sample, subject_id="unknown", save_dir=None):
        """Visualize what each branch (main, wide, attention) is learning."""
        import matplotlib.pyplot as plt
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        
        if not hasattr(model, 'debug_model'):
            print("Model doesn't have debug_model. Create model with visualization enabled.")
            return
            
        if save_dir is None:
            save_dir = self.output_dir / "branch_visualizations"
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        # Get intermediate outputs
        debug_outputs = model.debug_model(X_sample[None, ...])
        
        # Create subplots for each branch + final with consistent alignment
        fig, axes = plt.subplots(6, 1, figsize=(20, 24))
        
        # Plot input features
        ax = axes[0]
        im = ax.imshow(X_sample.T, aspect='auto', cmap='viridis', interpolation='nearest')
        ax.set_title(f'Input Features - Subject {subject_id}')
        ax.set_ylabel('Feature Channel')
        ax.set_xlim(0, len(X_sample))
        
        # Plot main branch activations (average across filters)
        ax = axes[1]
        main_avg = np.mean(debug_outputs['main_branch'][0], axis=-1)
        ax.imshow(debug_outputs['main_branch'][0].numpy().T, label='Main Branch (Short-term)', aspect="auto", cmap="spring")
        ax.set_title('Main Branch: Short-term Temporal Features')
        ax.set_ylabel('Activation')
        ax.set_xlim(0, len(main_avg))
        
        # Plot wide branch activations
        ax = axes[2] 
        wide_avg = np.mean(debug_outputs['wide_branch'][0], axis=-1)
        ax.imshow(debug_outputs['wide_branch'][0].numpy().T, label='Wide Branch (Long-term)', aspect="auto", cmap='summer')
        # ax.plot(wide_avg, label='Wide Branch (Long-term)', color='red')
        ax.set_title('Wide Branch: Long-term Temporal Features (Dilated)')
        ax.set_ylabel('Activation')
        ax.set_xlim(0, len(wide_avg))
        
        # Plot attention output
        ax = axes[3]
        attn_avg = np.mean(debug_outputs['attention_output'][0], axis=-1)
        ax.imshow(debug_outputs['attention_output'][0].numpy().T, label='Attention Output', aspect="auto", cmap='cool')
        # ax.plot(attn_avg, label='Attention Output', color='green')
        ax.set_title('Attention Block: Sequence Dependencies')
        ax.set_ylabel('Activation')
        ax.set_xlim(0, len(attn_avg))
        
        # Plot final predictions vs ground truth
        ax = axes[4]
        final_logits = debug_outputs['final_output'][0]
        if final_logits.shape[-1] == 1:
            # Binary case
            probs = 1 / (1 + np.exp(-final_logits[..., 0]))
            ax.plot(probs, label='Sleep Probability', color='purple')
        else:
            # Multi-class case  
            probs = tf.nn.softmax(final_logits, axis=-1).numpy()
            ax.stackplot(
                np.arange(final_logits.shape[0]),
                *[probs[:, i] for i, class_name in enumerate(CLASS_NAMES)],
                labels=CLASS_NAMES,
                )
        
        # Plot ground truth
        valid_mask = y_sample >= 0
        if np.any(valid_mask):
            y_valid = y_sample[valid_mask]
            time_valid = np.arange(len(y_sample))[valid_mask]
            ax.scatter(time_valid, y_valid / max(NUM_CLASSES-1, 1), 
                      label='Ground Truth', color='black', alpha=0.6, s=10)
        
        ax.set_title('Final Predictions vs Ground Truth')
        ax.set_ylabel('Probability / Scaled GT')
        ax.set_xlim(0, len(y_sample))
        ax.legend()
        
        # Feature correlation heatmap
        ax = axes[5]
        combined_features = debug_outputs['combined'][0].numpy()  # [time, features]
        corr_matrix = np.corrcoef(combined_features.T)
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_title('Combined Feature Correlations')
        ax.set_xlabel('Feature Index')
        ax.set_ylabel('Feature Index')
        
        plt.tight_layout()
        
        # Save plot
        save_path = save_dir / f"branch_analysis_{subject_id}.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Branch visualization saved to: {save_path}")
        plt.close()
        
        # Also save attention weights if possible
        self._visualize_attention_weights(model, X_sample, subject_id, save_dir)
        
        return debug_outputs
    
    def _visualize_attention_weights(self, model, X_sample, subject_id, save_dir):
        """Extract and visualize attention weights."""
        try:
            # This is trickier - need to modify attention block to return weights
            # For now, just placeholder
            print(f"Attention weight visualization for {subject_id} - TODO: implement weight extraction")
        except Exception as e:
            print(f"Could not extract attention weights: {e}")
    
    def make_violin_plot(self,
                         x_col="train_dataset",
                         y_col="wake_accuracy",
                         hue_col="test_dataset"):
                # Violin plots of training results so far
                fig, (wake, kappa) = plt.subplots(nrows=2, figsize=(25,20), sharey=True)
                loo = self.results

                sns.violinplot(loo, 
                            x=x_col, 
                            y=y_col,
                            hue=hue_col,
                            cut=0,
                            fill=False,
                            ax=wake)
                wake.set_xlabel("")
                # remove x-axis tick labels, but preserve the ticks
                wake.set_xticklabels([])
                wake.set_ylabel("Wake accuracy")

                sns.violinplot(loo,
                            x=x_col,
                            y="kappa",
                            hue=hue_col,
                            cut=0,
                            fill=False,
                            ax=kappa)
                kappa.set_xlabel("Training data set")
                x_groups = kappa.get_xticklabels()
                x_ticks = np.arange(len(x_groups))
                kappa.set_xticks(x_ticks)
                x_tick_labels = [
                    f"...{group.get_text()[-15:]}"
                    for group in x_groups
                ]
                kappa.set_xticklabels(x_tick_labels)
                kappa.set_ylabel("Kappa agreement")
                kappa.set_ylim(0, 1)
                # fig.suptitle("Clinical validation")
                fig.tight_layout()
                fig.savefig(self.output_dir / f"violin_plot.png", dpi=300)


    def leave_one_out_cv(
        self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        """Perform leave-one-out cross-validation over union of all subjects."""
        unique_keys = list(all_features.keys())
        results = []

        subject_ids, big_X_inputs, big_y_inputs, big_time, dataset_array = self.prepare_data_arrays(all_features, unique_keys)

        # save these inputs
        np.savez_compressed(self.cache_dir / f"cv_inputs.npz",
                            X=big_X_inputs, y=big_y_inputs, time=big_time, datasets=dataset_array,
                            subject_ids=subject_ids)


        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        # Now perform leave-one-out CV
        roc_curves = {}
        self.load_csv_results(self.get_csv_path())
        roc_path = self.output_dir / "roc_curves.npz"
        if roc_path.exists():
            print(f"Loading existing ROC curves from {roc_path}")
            with np.load(roc_path, allow_pickle=True) as data:
                roc_curves = data['arr_0'].item()
        
        hypno_dir = self.output_dir / "hypnograms"
        bland_atlman_dir = self.output_dir / "bland_altman"
        os.makedirs(hypno_dir, exist_ok=True)
        os.makedirs(bland_atlman_dir, exist_ok=True)
        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=CLASS_NAMES[idx]
                    )
                )
        
        cv_tqdm = tqdm(total=len(big_X_inputs), desc="LOO non-MC Cross-validation")
        # MARK: LOO Split for loop
        for mc_i in range(self.config.mc_iter):
            bland_altman_rows = []
            per_test_set_cumul_fpr = defaultdict(float)
            per_test_set_avg_fpr = defaultdict(float)
            per_test_set_count = defaultdict(int)

            def update_thresholds(roc_legend_key, row_data):
                per_test_set_cumul_fpr[roc_legend_key] += 1 - row_data['wake_accuracy']
                per_test_set_count[roc_legend_key] += 1

                per_test_set_avg_fpr[roc_legend_key] = per_test_set_cumul_fpr[roc_legend_key] / per_test_set_count[roc_legend_key] 

            for i in range(len(big_X_inputs)):
                test_subject = subject_ids[i]
                test_dataset = dataset_array[i]
                test_key = f"{test_dataset}_{test_subject}"
                pretty_test_set = DATA_SET_PRETTY_NAMES.get(test_dataset, test_dataset)
                roc_legend_key = f"{self.config.roc_legend} (Test: {pretty_test_set})"
                cv_tqdm.set_postfix({"Leaving out": (pretty_test_set, test_subject)})
                final_model_id = f"model_{test_dataset}_{test_subject}_mc_{mc_i+1}_of_{self.config.mc_iter}.keras"
                test_key_i = f"{test_key}_LOO_mc_{mc_i+1}_of_{self.config.mc_iter}_{self.config.tag}"
                if (self.cache_dir / "final" / final_model_id).exists():
                    print(f"Skipping {test_dataset}_{test_subject} MC {mc_i+1} of {self.config.mc_iter} as it's already been computed.")
                    model_row = self.results[self.results['unique_key'] == test_key_i].to_dict()
                    update_thresholds(roc_legend_key, model_row)
                    continue
                # Prepare train/test split
                # Get test data
                X_test: np.ndarray = big_X_inputs[i]
                y_test: np.ndarray = big_y_inputs[i]
                if testing_sets and not any([ts in test_dataset for ts in testing_sets]):
                    print(
                        f"Skipping subject {test_subject} from dataset {test_dataset} as it's not in testing sets."
                    )
                    continue

                # Get training data by stacking all subjects except test
                train_indices = np.array(range(len(big_X_inputs))) != i
                if training_sets:
                    # filter out those training sets that are not in the training_sets list
                    train_indices = train_indices & np.isin(dataset_array, training_sets)
                X_train: np.ndarray = big_X_inputs[train_indices]
                y_train: np.ndarray = big_y_inputs[train_indices]
                sets_train: np.ndarray = dataset_array[train_indices]



                # MARK: Random iteration for loop
                if test_key_i in roc_curves:
                    print(f"Skipping {test_key_i} as it's already been computed.")
                    continue
                row_data, roc_data, y_pred_prob, y_pred_class, model = self._run_single_iteration(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    training_metrics=training_metrics,
                    loss=plearn.MaskedMetrics.masked_focal_loss,
                    ids_test=np.array([test_subject]),
                    ids_train=subject_ids[train_indices],
                    sets_train=sets_train,
                    initial_lr=self.config.initial_lr,
                    test_key=test_key_i,
                    roc_legend_key=roc_legend_key,
                    training_sets=training_sets,
                    testing_sets=[test_dataset],
                    epochs=self.config.epochs,
                    batch=self.config.batch,
                )

                row_data = {
                    **row_data,
                    "mc_iter": mc_i + 1,
                    "subject_id": test_subject,
                }

                update_thresholds(roc_legend_key=roc_legend_key,
                                  row_data=row_data)
                self.add_result_row(row_data)
                roc_curves[test_key_i] = roc_data
                self.save_roc_data(roc_curves,
                                   fpr_to_mark=per_test_set_avg_fpr,
                                   save_npz=True,
                                   plot_curves=True)

                self.make_violin_plot(
                    x_col="train_dataset",
                    y_col="wake_accuracy",
                    hue_col="test_dataset"
                )

                # Bland-Altman TST error plots
                bland_altman_rows.append(row_data)
                fig, ax = plt.subplots(figsize=(15, 10))
                plotting.plot_bland_altman_tst(
                    cv_results=pd.DataFrame(bland_altman_rows),
                    ax=ax,
                )
                fig.tight_layout()
                fig.savefig(bland_atlman_dir / f"bland_altman_tst_mc_{mc_i+1}_of_{self.config.mc_iter}.png", dpi=300)

                # Optional: print memory usage
                if i % 2 == 0:
                    import psutil

                    process = psutil.Process()
                    print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")

                
                if mc_i == 0:
                    plot_save_path = hypno_dir / f"{test_key}_results.png"
                    # Plot results
                    test_features = X_test
                    y_pred_prob = y_pred_prob[0] if y_pred_prob.shape[0] == 1 else y_pred_prob
                    if NUM_CLASSES <= 2:
                        y_pred_prob = y_pred_prob[
                            ..., -1
                        ]  # Get probabilities for the sleep class
                    y_test = y_test[0] if y_test.shape[0] == 1 else y_test
                    accel_df = all_features[test_key].accel_df
                    if accel_df[TIMESTAMP_COL].iloc[0] > 1e9:
                        accel_df[TIMESTAMP_COL] /= 1000  # Convert to seconds if needed
                    try:
                        plotting.plot_subject_results(
                            subject_id=test_subject,
                            accel_df=None,  # comment out for now, it's not aligned with the time-centered features
                            features=test_features,
                            # trim the data to test_features;
                            # this might do nothing, or it
                            # might cut off the padding added
                            # to the end of this subject.
                            feature_times=big_time[: len(test_features)],
                            y_pred_prob=y_pred_prob[: len(test_features)],
                            true_psg=y_test[: len(test_features)],
                            y_pred_class=y_pred_class[: len(test_features)],
                            num_classes=NUM_CLASSES,
                            class_names=CLASS_NAMES,
                            save_path=plot_save_path,
                            dataset_name=test_dataset,
                        )
                        self.visualize_branch_activations(
                            model=model,
                            X_sample=test_features[0] if test_features.ndim == 3 else test_features,
                            y_sample=y_test[0] if y_test.ndim == 2 else y_test,
                            subject_id=test_subject,
                            save_dir=self.output_dir / "branch_visualizations",
                        )
                    except Exception as e:
                        print(f"Error plotting results for {test_key}: {e}")
                        raise e

                    plt.close("all")

                self.print_memory_usage()
                print(f"ROC data: {putils.get_memory_size(roc_curves, units="kb"):.1f} kb")
                # print(f"Head of ROC curve:")
                # print(f"fpr: {roc_data['fpr'][:7]}"
                #         f"\ntpr: {roc_data['tpr'][:7]}"
                #         f"\nthresholds: {roc_data['thresholds'][:7]}")


        # Print summary of model architecture
        summary_model = self.create_model(input_shape=big_X_inputs[0].shape)
        summary_model.summary()

        return results
    
    def leave_k_out_mc(self,
        all_features: Dict[str, pds.MotionExtraction],
    ):
        """Perform leave-k-out cross-validation over union of all subjects."""
        banner = "*" * 50
        print(banner)
        print(f"Running leave-k-out cross-validation with k={self.config.k_new} and {self.config.mc_iter} Monte Carlo iterations.")
        print(banner)
        unique_keys = list(all_features.keys())

        subject_ids, big_X_inputs, big_y_inputs, big_time, dataset_array = self.prepare_data_arrays(all_features, unique_keys)

        # save these inputs
        np.savez_compressed(self.cache_dir / f"cv_inputs.npz",
                            X=big_X_inputs, y=big_y_inputs, time=big_time, datasets=dataset_array,
                            subject_ids=subject_ids)

        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        training_sel = np.isin(dataset_array, training_sets) if training_sets else np.ones(len(dataset_array), dtype=bool)
        testing_sel = np.isin(dataset_array, testing_sets) if testing_sets else np.ones(len(dataset_array), dtype=bool)

        training_X = big_X_inputs[training_sel]
        training_y = big_y_inputs[training_sel]
        training_sets_array = dataset_array[training_sel]

        testing_X = big_X_inputs[testing_sel]
        testing_y = big_y_inputs[testing_sel]
        testing_sets_array = dataset_array[testing_sel]

        # Now perform leave-k-out CV
        roc_curves = {}
        self.load_csv_results(self.get_csv_path())
        roc_path = self.output_dir / "roc_curves.npz"
        if roc_path.exists():
            print(f"Loading existing ROC curves from {roc_path}")
            with np.load(roc_path, allow_pickle=True) as data:
                roc_curves = data['arr_0'].item()

        cv_tqdm = tqdm(total=len(big_X_inputs), desc="Cross-validation")

        def make_test_key(k: int, mc_i: int) -> str:
            """Create a unique test key for the current iteration."""
            return f"{self.config.tag}_lko_k_{k}_mc_{mc_i+1}_of_{self.config.mc_iter}"
        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=CLASS_NAMES[idx]
                    )
                )
        
        # MARK: MC loop
        training_n = len(training_X)
        if isinstance(self.config.leave_k_out, int):
            self.config.leave_k_out = [self.config.leave_k_out]
        for k in self.config.leave_k_out:
            # Prepare train/test split
            # Get test data
            for mc_i in range(self.config.mc_iter):
                cv_tqdm.set_postfix({"MC Iter": (mc_i + 1, self.config.mc_iter)})
                k_sel = np.array(random.sample(range(training_n), k))
                print(f"Leaving out idx {k_sel}")
                k_train = np.array([ i for i in range(training_n) if i not in k_sel ])
                test_subject = subject_ids[k_sel]
                X_test: np.ndarray = training_X[k_sel]
                y_test: np.ndarray = training_y[k_sel]
                X_train: np.ndarray = training_X[k_train]
                y_train: np.ndarray = training_y[k_train]
                sets_train: np.ndarray = training_sets_array[k_train]
                test_dataset: np.ndarray = f"Leave {k} out" 

                test_key_i = f"{make_test_key(k=k, mc_i=mc_i)}"

                row_data, roc_data, *_ = self._run_single_iteration(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    training_metrics= training_metrics,
                    loss=plearn.MaskedMetrics.masked_focal_loss,
                    ids_test=test_subject,
                    ids_train=subject_ids[k_train],
                    sets_train=sets_train,
                    initial_lr=self.config.initial_lr,
                    test_key=test_key_i,
                    roc_legend_key=test_dataset,
                    training_sets=training_sets,
                    testing_sets=testing_sets,
                    epochs=self.config.epochs,
                    batch=self.config.batch,)
                self.add_result_row(row_data)
                print(f"ROC data: {putils.get_memory_size(roc_curves, units="kb"):.1f} kb")
                # print(f"Head of ROC curve:")
                # print(f"fpr: {roc_data['fpr'][:7]}"
                #         f"\ntpr: {roc_data['tpr'][:7]}"
                #         f"\nthresholds: {roc_data['thresholds'][:7]}")
                roc_curves[test_key_i] = roc_data
                self.save_roc_data(roc_curves=roc_curves,
                                save_npz=True, plot_curves=True)
        return self.results

    def add_new_leave_k_out_fixed_mc(self,
                                     all_features: Dict[str, pds.MotionExtraction],
                                     ): 
        """Perform leave-k-out cross-validation over union of all subjects."""
        banner = "*" * 50
        print(banner)
        print(f"Running leave-k-out cross-validation with k={self.config.k_new} and {self.config.mc_iter} Monte Carlo iterations.")
        print(banner)
        unique_keys = list(all_features.keys())

        subject_ids, big_X_inputs, big_y_inputs, big_time, dataset_array = self.prepare_data_arrays(all_features, unique_keys)

        # save these inputs
        np.savez_compressed(self.cache_dir / f"cv_inputs.npz",
                            X=big_X_inputs, y=big_y_inputs, time=big_time, datasets=dataset_array,
                            subject_ids=subject_ids)

        training_sets = self.config.training_sets
        testing_sets = self.config.testing_sets

        training_sel = np.isin(dataset_array, training_sets) if training_sets else np.ones(len(dataset_array), dtype=bool)
        testing_sel = np.isin(dataset_array, testing_sets) if testing_sets else np.ones(len(dataset_array), dtype=bool)

        training_X = big_X_inputs[training_sel]
        training_y = big_y_inputs[training_sel]
        training_sets_array = dataset_array[training_sel]

        testing_X = big_X_inputs[testing_sel]
        testing_y = big_y_inputs[testing_sel]
        testing_sets_array = dataset_array[testing_sel]
        testing_ids = subject_ids[testing_sel]

        # Now perform leave-k-out CV
        roc_curves = {}
        self.load_csv_results(self.get_lko_add_n_path())
        roc_path = self.get_roc_path()
        if roc_path.exists():
            print(f"Loading existing ROC curves from {roc_path}")
            with np.load(roc_path, allow_pickle=True) as data:
                roc_curves = data['arr_0'].item()

        cv_tqdm = tqdm(total=len(big_X_inputs), desc="Cross-validation")

        def make_test_key(k: int, k_mc_i: int, add_mc_i: int, added: int) -> str:
            """Create a unique test key for the current iteration."""
            return f"{self.config.tag}_{k}_lo_{k_mc_i+1}_of_{self.config.leave_k_out_mc_iter}_add_{added}_mc_{add_mc_i+1}_of_{self.config.mc_iter}"
        
        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=CLASS_NAMES[idx]
                    )
                )
        # MARK: MC loop
        testing_n = len(testing_X)
        if isinstance(self.config.leave_k_out, int):
            self.config.leave_k_out = [self.config.leave_k_out]
        for k_mc_i in range(self.config.leave_k_out_mc_iter):
            for k in self.config.leave_k_out:
                # Prepare train/test split
                # Choose k subjects to leave out
                test_idx = np.random.choice(
                    range(testing_n), k, replace=False
                )
                test_subject = testing_ids[test_idx]
                test_set_names = testing_sets_array[test_idx]
                X_test: np.ndarray = testing_X[test_idx]
                y_test: np.ndarray = testing_y[test_idx]
                idx_to_add = [ i for i in range(testing_n) if i not in test_idx ]
                # Get test data
                for mc_i in range(self.config.mc_iter):
                    for add_n in self.config.k_new:
                        if add_n < 0:
                            # allow for specifying how many to leave out with negative numbers
                            add_n = len(idx_to_add) + add_n
                        cv_tqdm.set_postfix({"MC Iter": (mc_i + 1, self.config.mc_iter)})
                        test_added_to_train = np.random.choice(
                            idx_to_add, add_n, replace=False
                        )
                        print(f"Leaving out k={k} from testing set  for scoring. {test_subject}")
                        print(f"Adding N={len(test_added_to_train)} from remaining testing set to training.")

                        X_train: np.ndarray = np.concatenate(
                            [training_X, testing_X[test_added_to_train]], axis=0
                        )
                        y_train: np.ndarray = np.concatenate(
                            [training_y, testing_y[test_added_to_train]], axis=0
                        )
                        sets_train: np.ndarray = np.concatenate(
                            [training_sets_array, testing_sets_array[test_added_to_train]], axis=0
                        )
                        ids_train: np.ndarray = np.concatenate(
                            [subject_ids[training_sel], subject_ids[testing_sel][test_added_to_train]], axis=0
                        )
                        # test_dataset: np.ndarray = f"Clinical {k}LO, tr: H+C" 

                        test_key_i = f"{make_test_key(k=k, k_mc_i=k_mc_i, add_mc_i=mc_i, added=add_n)}"

                        roc_legend_key = f"{self.config.roc_legend} add {add_n}"
                        row_data, roc_data, *_ = self._run_single_iteration(
                            X_train=X_train,
                            y_train=y_train,
                            X_test=X_test,
                            y_test=y_test,
                            training_metrics=training_metrics,
                            loss=plearn.MaskedMetrics.masked_focal_loss,
                            ids_test=test_subject,
                            ids_train=ids_train,
                            sets_train=sets_train,
                            initial_lr=self.config.initial_lr,
                            test_key=test_key_i,
                            roc_legend_key=roc_legend_key,
                            training_sets=training_sets,
                            testing_sets=testing_sets,
                            epochs=self.config.epochs,
                            batch=self.config.batch,
                            fit_verbose=0)
                        self.add_result_row(row_data)
                        self.make_violin_plot(
                            x_col="roc_legend_key",
                            y_col="wake_accuracy",
                            hue_col=None
                        )
                        print(f"ROC data: {putils.get_memory_size(roc_curves, units="kb"):.1f} kb")
                        # print(f"Head of ROC curve:")
                        # print(f"fpr: {roc_data['fpr'][:7]}"
                        #         f"\ntpr: {roc_data['tpr'][:7]}"
                        #         f"\nthresholds: {roc_data['thresholds'][:7]}")
                        roc_curves[test_key_i] = roc_data
                        self.save_roc_data(roc_curves=roc_curves,
                                        title=f"{'+'.join(map(lambda t: DATA_SET_PRETTY_NAMES.get(t, t), np.unique(test_set_names).tolist()))} ROC Curves",
                                        save_npz=True, plot_curves=True)

        # return the CSV
        return self.results

    def prepare_data_arrays(self, all_features, unique_keys):
        plearn.MaskedMetrics.num_classes = NUM_CLASSES
        # First, prepare all sequences and find max length
        all_sequences_with_source = []
        subject_ids = []

        print("Preparing sequences for all subjects from all datasets...")
        feature_dt = None
        for unique_key in unique_keys:
            features = all_features[unique_key].features
            labels = all_features[unique_key].labels
            dataset_name = all_features[unique_key].dataset_name
            times = all_features[unique_key].feature_time
            subject_id = all_features[unique_key].subject_id

            print(
                f"Processing {unique_key} (dataset: {dataset_name}, subject: {subject_id}) "
                f"with input shaped like: {features.shape} and labels: {labels.shape}"
            )
            print("Unique labels:", np.unique(labels))

            # Add data validation
            assert not np.any(
                np.isnan(features)
            ), f"{unique_key}: features contains NaN values"
            assert not np.any(
                np.isinf(features)
            ), f"{unique_key}: features contains Inf values"
            assert not np.any(
                np.isnan(labels)
            ), f"{unique_key}: labels contains NaN values"
            assert not np.any(
                np.isinf(labels)
            ), f"{unique_key}: labels contains Inf values"

            # Debugging data statistics
            print(
                f">>> {unique_key} features stats: min={np.min(features)}, max={np.max(features)}, mean={np.mean(features)}"
            )
            print(f">>> {unique_key} unique labels: {np.unique(labels)}")

            all_sequences_with_source.append(
                ModelXY(X=features, y=labels, time=times, data_set_name=dataset_name)
            )
            subject_ids.append(subject_id)

        big_X_inputs, big_y_trues, big_time, dataset_array = self.prepare_io(
            all_sequences_with_source
        )

        # Now mask some minutes on either side of a -1 label
        # time_dt = big_time[1] - big_time[0]
        # one_minute = int(np.round(60 / time_dt))
        # mask_kernel = np.ones((one_minute,))
        # for b_idx in range(len(big_y_trues)):
        #     b_mask = big_y_trues[b_idx] < 0
        #     big_y_mask = np.where(
        #         b_mask,  # Mask for -1 labels
        #         np.nan,
        #         1.0,)
        #     big_y_mask = np.convolve(big_y_mask, mask_kernel, mode="same")
        #     nans = np.isnan(big_y_mask)
        #     print(f"New nans: {np.sum(nans)} from {np.sum(b_mask)}")
        #     big_y_trues[b_idx] = np.where(
        #         np.isnan(big_y_mask), 
        #         -1,
        #         big_y_trues[b_idx]
        #     )  # Set to -1 if within 1 minute of -1 label
            
        
        return (np.array(subject_ids),
                big_X_inputs,
                big_y_trues,
                big_time,
                dataset_array)


    def alpha_tuning(self,
                     X_train,
                     y_train,
                     model,
                     batch,
                     adaptive_alpha_epochs,
                     optimizer):
                """ Fine-tune training that attempts to make the confusion matrix diagonal.

                This does not seem to improve wake-sleep discrimination, but it does
                improve sleep stage classification.
                """
                config = plearn.AdaptiveFocalConfig(
                    num_classes=max(NUM_CLASSES, 2),
                    focal_alpha=plearn.MaskedMetrics.focal_alpha,  # Your existing alpha values
                    focal_gamma=2.0,
                    # penalty_update_rule="inverse_freq",
                    # penalty_update_rule="log",
                    penalty_update_rule="confusion",
                    momentum=0.9,
                )

                alpha_patience = 5

                adaptive_loss = plearn.AdaptiveFocalLoss(config)
                trainer = plearn.AdaptiveFocalTrainer(adaptive_loss, update_frequency=1)

                # set up a batch splitter on X_train, y_train
                train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
                train_dataset = train_dataset.batch(batch // 2).shuffle(
                    buffer_size=1024
                )

                # In your training loop:
                last_loss = tf.constant(np.inf, dtype=tf.float32)
                patience_steps = 0
                for epoch in range(adaptive_alpha_epochs):
                    print(f"Epoch {epoch + 1}/{adaptive_alpha_epochs}")
                    # Reset the penalty matrix at the start of each epoch
                    y_train_pred = model(X_train, training=False)
                    trainer.initialize_penalty_matrix(
                        y_true=y_train, y_pred_logits=y_train_pred
                    )
                    step_report_freq = 2000
                    trainer.step_counter = 1  # Reset step counter for each epoch
                    epoch_loss = tf.zeros(shape=(), dtype=tf.float32)
                    for train_batch in train_dataset:
                        x_batch, y_batch = train_batch
                        loss = trainer.train_step(model, x_batch, y_batch, optimizer)

                        epoch_loss += loss

                        # Monitor penalty matrix evolution
                        if trainer.step_counter % step_report_freq == 0:
                            penalty_matrix = trainer.get_current_penalty_matrix()
                            print(f"Current penalty matrix:\n{penalty_matrix}")
                            print(f"Loss at step {trainer.step_counter}: {loss:.4f}")
                    epoch_loss /= len(train_dataset)
                    print(f"Epoch {epoch + 1} loss: {epoch_loss:.4f}")

                    # Check for convergence
                    if tf.abs(epoch_loss - last_loss) < 1e-4:
                        patience_steps += 1

                        if patience_steps >= alpha_patience:
                            print("Loss converged, stopping early.")
                            break
                    last_loss = epoch_loss

    def summarize_results(self, cv_results: pd.DataFrame, hist_path=None, cm_path=None):
        """Summarize cross-validation results with dataset breakdown."""
        all_metrics = cv_results

        # Plot performance histograms
        hist_path = (
            self.output_dir / "performance_histograms.png"
            if hist_path is None
            else hist_path
        )
        plotting.plot_sleep_wake_performance(
            all_metrics, save_path=hist_path, dataset_pretty_names=DATA_SET_PRETTY_NAMES
        )

        # Print summary statistics
        print("\n" + "=" * 50)
        print("CROSS-VALIDATION SUMMARY")
        print("=" * 50)

        # Overall statistics
        try:
            print(
                all_metrics[
                    [c for c in all_metrics.columns if "accuracy" in c]
                ].describe()
            )
        except Exception as e:
            print(f"Error summarizing results: {e}")
            print("Metrics may not be available or improperly formatted.")

        return pd.DataFrame(all_metrics)


# Example usage
if __name__ == "__main__":
    # Example 1: Run analysis on multiple datasets
    pisces_dir = Path(__file__).parent.parent if __file__ else Path.cwd()
    results_base_dir = pisces_dir / "results" / "mc_iter"
    dataset_configs = [
        ("walch_et_al", pisces_dir / "data/walch_et_al"),
        ("hf_disordered", pisces_dir / "data/hf_disordered"),
        # ("dreamt", pisces_dir / "data/dreamt"),
    ]

    # Optional: Specify which subjects to use from each dataset
    # If None, all subjects will be used
    walch_ignored = ["7749105", "8258170", "5383425"]
    dreamt_ignored = ["S004"]
    hf_disordered_ignored = ["AWS020", "AWS022"]
    dataset_ignore_ids = {
        "walch_et_al": walch_ignored,
        "dreamt": dreamt_ignored,
        "hf_disordered": hf_disordered_ignored,
    }

    # Run the multi-dataset analysis
    import time
    start_time = time.time()
    add_k_dir = results_base_dir / "add_k"
    lko = 1
    WALCH_TOTAL = 28
    WALCH_LEFT = WALCH_TOTAL - lko
    WALCH_K_NEW = [20, 25]
    if WALCH_LEFT > 0:
        WALCH_K_NEW = WALCH_K_NEW + [WALCH_LEFT]
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=NUM_CLASSES,
        epochs=50,
        focal_alpha=CLASS_WEIGHTS,
        sleep_class_label=SLEEP_CLASS,
        kernel_width=KERNEL_WIDTH,
        base_filters=BASE_FILTERS,
        base_dilation=BASE_DILATION,
        dilation_multiplier=2,  # Dilation multiplier for each layer
        filters_multiplier=2,  # Filters multiplier for each layer
        adaptive_alpha_tuning=ALPHA_TUNING,  # Whether to use adaptive alpha tuning
        balance_weights=BALANCE_WEIGHTS,  # Whether to balance class weights
        # training_sets=["walch_et_al"],  # Datasets to use for testing
        training_sets=["walch_et_al", "hf_disordered"],  # Datasets to use for testing
        testing_sets=["hf_disordered"],  # Datasets to use for testing
        # testing_sets=["walch_et_al"],
        # testing_sets=['dreamt'],
        k_new=[0],
        leave_k_out=lko,
        leave_k_out_mc_iter=77,
        mc_iter=1,
        feature_cache_dir=results_base_dir / "feature_cache",
        tag=f"{int(start_time)}",
        force_retrain=False
    )
    # classifier, results, summary | None
    _ = plearn.run_multi_dataset_analysis(
        dataset_configs,
        SleepClassifier,
        dataset_ignore_ids=dataset_ignore_ids,
        results_base_dir=add_k_dir,
        # results_base_dir=results_base_dir,
        config=classifier_config,
    )
    end_time = time.time()
    print(f"Analysis completed in {end_time - start_time:.2f} seconds.")
