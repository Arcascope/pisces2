import os

from pisces2.scoring import ThresholdFinder
from collections import defaultdict
from datetime import datetime
import os
import pickle
from pathlib import Path
import subprocess
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import keras
from keras import layers
import tensorflow as tf

import pisces2.data_sets as pds
import pisces2.learning as plearn
import pisces2.scoring as pscore
import pisces2.plotting as plotting
from pisces2.constants import TIMESTAMP_COL

# Global configuration
WAKE_CLASS = 0
SLEEP_CLASS = 1 - WAKE_CLASS
# 1 for binary (sleep logits only), 
# 2 for binary (wake+sleep probs), 
# 3 for wake-NREM-REM,
# 4 for full stages
NUM_CLASSES = 3  
ALPHA_TUNING = False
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
# CLASS_WEIGHTS = [9.0] + [1.0] * max(NUM_CLASSES - 1, 1)  
CLASS_WEIGHTS = [10.0, 0.1, 0.5]
# {
#     4: [9.0, 1.0, 1.0, 1.0],
#     3: [1.0] * 3,
#     2: [9.0, 1.0],
#     1: [9.0, 1.0],  # [wake_weight, sleep_weight] even though we only output sleep
# }[NUM_CLASSES]

# if this is True, class weights are overwritten below with empirically determined values.
BALANCE_WEIGHTS = False
# When N_CLASSES <= 2 and sleep class == 1, [0.95] equiv. to WASA95
CLASS_TARGET_ACCS = {
    4: [0.95, 0.33, 0.33],
    3: [0.95, 0.5],
    2: [0.95],
    1: [0.95]  # Wake accuracy target (sleep threshold will be derived)
}[NUM_CLASSES]

BASE_FREQUENCY = {
    "walch": 50.0,  # Hz
    "dreamt": 64.0,  # Hz
    "hf_disordered": 50.0,  # Hz
}

MASK = {
    "walch": True,  # Mask PSG for Walch dataset
    "hf_disordered": True,  # Mask PSG for HF Disordered dataset
    "dreamt": False,  # do not MASK PSG for Dreamt dataset
}

ACC_G = {
    "walch": 1.0,  # g factor for Walch dataset
    "hf_disordered": 1.0,  # g factor for HF Disordered dataset
    "dreamt": 1 / 64,  # g factor for Dreamt dataset
}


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


class SleepClassifier:

    def __init__(
        self,
        datasets: List[pds.DataSetObject],
        output_dir,
        run_metadata,
        feature_cache_dir: str,
        sleep_class_label: int = SLEEP_CLASS,
    ):
        self.datasets = datasets  # List of datasets
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.cache_dir = self.output_dir / "cache"  # Run-specific cache for models/CV
        self.cache_dir.mkdir(exist_ok=True)

        # Consistent cache directory for preprocessed features
        if feature_cache_dir:
            self.features_cache_dir = Path(feature_cache_dir)
        else:
            # Default to run-specific if not specified (backward compatibility)
            self.features_cache_dir = self.cache_dir

        self.run_metadata = run_metadata
        self.sleep_class_label = sleep_class_label

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Dict[str, List[str]] = None,
        cache_dir=None,  # Deprecated - will use self.features_cache_dir instead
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

                    # Handle dataset-specific preprocessing
                    if "dreamt" in dataset_name:
                        raw_psg_data = pds.map_psg_to_numeric_dreamt(raw_psg_data)

                    # Extract features
                    extraction = pds.extract_motion(
                        raw_accelerometer_data=raw_accelerometer_data,
                        raw_psg_data=raw_psg_data,
                        resampling_frequency=get_base_freq(dataset_name),
                        mask_psg=should_mask_psg(dataset_name),
                        acc_g_factor=get_acc_g_factor(dataset_name),
                        sleep_class_label=sleep_class_label,
                        seconds_per_window=30,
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
                    continue

        return all_features
    
    @classmethod
    def _regularizer(cls):
        """Return a regularizer for Conv1D layers."""
        # return cls._l1reg()
        return cls._l1l2reg()
    
    @classmethod
    def _l1reg(cls):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(1e-5)
    
    @classmethod
    def _l1l2reg(cls):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=1e-5, l2=1e-4)

    @classmethod
    def create_model(
        cls,
        input_shape: tuple,
        name="sleep_conv1d",
        base_filters=4,
        num_classes=NUM_CLASSES,
    ) -> keras.Model:
        """Create a Conv1D-based neural network for sleep classification."""
        big_kernel = 15 * 4 + 1

        # Multi-class classification
        # Main branch - existing architecture
        main_input = layers.Input(shape=input_shape)

        BASE_FILT = base_filters
        # Main processing path
        # 1
        main_branch = layers.Conv1D(
            BASE_FILT,
            kernel_size=big_kernel,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(main_input)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.LeakyReLU()(main_branch)

        # 2
        main_branch = layers.Conv1D(
            2 * BASE_FILT,
            kernel_size=big_kernel,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(main_input)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.LeakyReLU()(main_branch)

        # main_branch = layers.Conv1D(
        #     4 * BASE_FILT,
        #     kernel_size=big_kernel,
        #     padding="same",
        #     activation=None,
        #     kernel_regularizer=cls._regularizer(),
        # )(main_branch)
        # main_branch = layers.BatchNormalization()(main_branch)
        # main_branch = layers.LeakyReLU()(main_branch)
        # main_branch = layers.Conv1D(
        #     8 * BASE_FILT,
        #     kernel_size=big_kernel,
        #     padding="same",
        #     activation=None,
        #     kernel_regularizer=cls._regularizer(),
        # )(main_branch)
        # main_branch = layers.BatchNormalization()(main_branch)
        # main_branch = layers.LeakyReLU()(main_branch)

        # Wide/dilated branch for long-term temporal context
        # 1
        dilation_multiplier = 2
        dilation = 2
        wide_branch = layers.Conv1D(
            BASE_FILT,
            kernel_size=big_kernel,
            dilation_rate=dilation,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(main_input)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)

        # 2
        dilation *= dilation_multiplier
        wide_branch = layers.Conv1D(
            2 * BASE_FILT,
            kernel_size=big_kernel,
            dilation_rate=dilation,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(wide_branch)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)

        # 3
        dilation *= dilation_multiplier
        wide_branch = layers.Conv1D(
            4 * BASE_FILT,
            kernel_size=big_kernel,
            dilation_rate=dilation,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(wide_branch)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)

        # Concatenate branches before final classification
        combined = layers.Concatenate()([main_branch, wide_branch])

        pre_output = SleepClassifier.attention_block(
            main_input,
            num_heads=10,
        )
        # pre_output = combined
        # Polish the distribution with a final 1D conv
        final_filters = num_classes
        output = layers.Conv1D(
            final_filters,
            kernel_size=1,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(pre_output)


        model = keras.Model(inputs=main_input, outputs=output, name=name)

        return model

    @staticmethod
    def attention_block(x, num_heads=4, ff_filters=None, ff_kernel_size=1):
        if ff_filters is None:
            ff_filters = x.shape[-1] * 2
        
        # Multi-head attention
        attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=x.shape[-1]//num_heads)
        attn_out = attention(x, x)
        x = layers.Add()([x, attn_out])
        x = layers.LayerNormalization()(x)
        
        # Feed forward with optional wider kernels for local temporal patterns
        ff = layers.Conv1D(ff_filters, kernel_size=ff_kernel_size, padding='same', activation='relu')(x)
        ff = layers.Conv1D(x.shape[-1], kernel_size=ff_kernel_size, padding='same')(ff)
        x = layers.Add()([x, ff])
        x = layers.LayerNormalization()(x)
        return x

    @staticmethod
    def tcn_block(x, filters, kernel_size, dilation_rate):
        """Temporal Convolutional Block with residual connection."""
        residual = x
        x = layers.Conv1D(filters, kernel_size, dilation_rate=dilation_rate, 
                        padding='causal', activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Conv1D(filters, kernel_size, dilation_rate=dilation_rate, 
                        padding='causal', activation='relu')(x)
        
        # Residual connection with 1x1 conv if needed
        if residual.shape[-1] != filters:
            residual = layers.Conv1D(filters, 1)(residual)
        
        return layers.Add()([x, residual])

    def leave_one_out_cv(
        self,
        all_features: Dict[str, pds.MotionExtraction],
        epochs=50,
        batch=8,
        initial_lr=1e-3,
        adaptive_alpha_tuning=False,
        adaptive_alpha_epochs=10,
    ):
        """Perform leave-one-out cross-validation over union of all subjects."""
        unique_keys = list(all_features.keys())
        results = []

        # Initialize CSV file with headers if it doesn't exist
        csv_path = self.output_dir.parent / f"cv_results_{NUM_CLASSES}_stages.csv"
        if not csv_path.exists():
            # Create header
            if NUM_CLASSES <= 2:
                headers = [
                    "unique_key",
                    "dataset",
                    "subject",
                    "sleep_accuracy",
                    "wake_accuracy",
                    "overall_accuracy",
                    "optimal_threshold",
                    "datasets_combined",
                    "commit_hash",
                    "run_start_time",
                ]
            else:
                headers = (
                    ["unique_key", "dataset", "subject", "overall_accuracy"]
                    + [f"{class_name.lower()}_accuracy" for class_name in CLASS_NAMES]
                    + ["datasets_combined", "commit_hash", "run_start_time"]
                )

            with open(csv_path, "w") as f:
                f.write(",".join(headers) + "\n")

        plearn.MaskedMetrics.num_classes = NUM_CLASSES
        # First, prepare all sequences and find max length
        all_X_sequences_source = defaultdict(
            list
        )  # Use defaultdict to handle missing keys
        all_y_sequences = []

        print("Preparing sequences for all subjects from all datasets...")
        feature_dt = None
        for unique_key in unique_keys:
            features = all_features[unique_key].features
            labels = all_features[unique_key].labels
            dataset_name = all_features[unique_key].dataset_name
            subject_id = all_features[unique_key].subject_id
            this_dt = (
                all_features[unique_key].feature_time[1]
                - all_features[unique_key].feature_time[0]
            )
            if feature_dt is None:
                feature_dt = this_dt
            else:
                assert (
                    feature_dt == this_dt
                ), f"Feature time step mismatch for {unique_key}: {feature_dt} vs {this_dt}"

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

            all_X_sequences_source[dataset_name].append(features)
            if NUM_CLASSES == 1:
                all_y_sequences.append(
                    labels.reshape(-1, 1)
                )  # Ensure labels are 2D for binary
            else:
                all_y_sequences.append(labels)  # Keep as is for multi-class

        # normalize features within a data set
        # we tried several different things, like mean 0/std 1, [min, max] to [0, 1], etc.
        # settled on [0.05, 0.95] quantiles to [0, 1]
        all_X_sequences = []
        dataset_list = []
        for dataset_name, sequences in all_X_sequences_source.items():
            # all_X_sequences.extend(sequences)
            # continue  # turn off normalization for now
            print(f"Normalizing features for dataset: {dataset_name}")
            # Stack all sequences for this dataset
            stacked_X = np.vstack(sequences)
            # Compute mean and std for this dataset
            eps = 0.05
            max_X, min_X = np.quantile(stacked_X, [1 - eps, eps], axis=0)
            # Normalize each sequence
            normalized_sequences = [
                (seq - min_X) / (max_X - min_X + 1e-7) for seq in sequences
            ]
            # raw_stacked_with_norm = [tf.concat([seq, (seq - min_X) / (max_X - min_X + 1e-7)], axis=-1) for seq in sequences]
            # normalized_sequences = raw_stacked_with_norm
            # no normalization, just use the raw sequences
            # normalized_sequences = sequences
            all_X_sequences.extend(normalized_sequences)
            dataset_list.extend([dataset_name] * len(normalized_sequences))
        # Convert to numpy arrays
        dataset_array = np.array(dataset_list)

        # Find maximum number of sequences
        max_y = max([y.shape[0] for y in all_y_sequences])
        max_X = max([x.shape[0] for x in all_X_sequences])
        max_y = int(2 ** np.ceil(np.log2(max_y)))  # Round up to nearest power of 2
        max_X = int(2 ** np.ceil(np.log2(max_X)))  # Round up to nearest power of 2

        big_X_inputs: np.ndarray
        big_y_inputs: np.ndarray

        # Create padded arrays
        big_X_inputs = np.zeros(
            (len(unique_keys), max_X, all_X_sequences[0].shape[1]), dtype=np.float32
        )
        if NUM_CLASSES == 1:
            big_y_inputs = np.full((len(unique_keys), max_y, 1), -1, dtype=np.int32)
        else:
            big_y_inputs = np.full((len(unique_keys), max_y), -1, dtype=np.int32)
        big_time = (
            np.arange(max_X, dtype=np.float32) * feature_dt
        )  # Time axis for each sequence

        # Fill arrays with actual data
        for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
            big_X_inputs[i, : X_seq.shape[0]] = X_seq
            big_y_inputs[i, : y_seq.shape[0]] = y_seq.astype(np.int32)

        # Clear temporary sequences to free memory
        del all_X_sequences
        del all_y_sequences
        import gc

        gc.collect()

        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 1:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(plearn.MaskedMetrics.get_class_accuracy(idx))
        
        summary_model = self.create_model(input_shape=big_X_inputs[0].shape)

        # Now perform leave-one-out CV
        for i, test_key in enumerate(tqdm(unique_keys, desc="Cross-validation")):
            test_dataset = all_features[test_key].dataset_name
            test_subject = all_features[test_key].subject_id
            print(
                f"\nLeaving out: {test_key} (dataset: {test_dataset}, subject: {test_subject})"
            )

            if "walch" not in test_dataset:
                print(f"Skipping {test_key} as it is not from the 'walch' dataset.")
                continue

            # Check cache
            cache_file = self.cache_dir / f"cv_fold_{test_key}_minimal.pkl"
            print(f"Checking cache for {test_key} at {cache_file}")
            if cache_file.exists():
                print(f"Loading cached results for {test_key}")
                with open(cache_file, "rb") as f:
                    fold_result = pickle.load(f)
                results.append(fold_result)
                continue

            # Prepare train/test split
            train_indices = np.array(range(len(unique_keys))) != i

            # Get training data by stacking all subjects except test
            X_train: np.ndarray = big_X_inputs[train_indices]
            y_train: np.ndarray = big_y_inputs[train_indices]
            sets_train: np.ndarray = dataset_array[train_indices]

            # Get test data
            X_test: np.ndarray = big_X_inputs[i]
            y_test: np.ndarray = big_y_inputs[i]
            sets_test: np.ndarray = dataset_array[i]

            # Create and compile model
            model = self.create_model(input_shape=X_train[0].shape)
            if BALANCE_WEIGHTS:
                # Get alpha values for true classes
                # compute class balancing weights based on y_true
                # 1. Count occurrences of each class, limiting to only valid classes
                class_counts = tf.math.bincount(
                    y_train + 1,
                    minlength=NUM_CLASSES + 1,  # +1 to account for -1 class)
                )
                # Remove the count for -1 (masked) class
                class_counts = class_counts[1:]
                # 2. Calculate balanced class weights
                total_count = tf.reduce_sum(class_counts)
                balanced_weights = tf.cast(total_count, tf.float32) / (
                    NUM_CLASSES * tf.cast(class_counts, tf.float32) + 1e-7
                )
                plearn.MaskedMetrics.focal_alpha = balanced_weights.numpy().tolist()
                plearn.MaskedMetrics.focal_alpha[1] = 0.01
            # always print the weights, to verify
            print("class weights (focal alpha):", plearn.MaskedMetrics.focal_alpha)

            # Create the physiological model
            # model = PhysiologicalSleepTrainer(num_classes=NUM_CLASSES)  # Adjust num_classes as needed

            # # Build the model
            # model.build(input_shape=[None, X_train.shape[1], X_train.shape[2]])

            # Compile (loss is handled internally now)
            optimizer = keras.optimizers.AdamW(learning_rate=initial_lr)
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
                    patience=20,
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
                    patience=5,
                    min_lr=1e-6,
                    verbose=0,
                    mode=metric_mode,
                ),
            ]

            # Train model
            history = model.fit(
                X_train,
                y_train,
                batch_size=batch,
                epochs=epochs,
                validation_split=0.2,
                callbacks=callbacks,
                verbose=0,
            )

            if adaptive_alpha_tuning:
                # Replace your existing loss function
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
                    y_train_pred = model.predict(X_train, verbose=0)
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

            # contextualize the results, compare stats of train and test sets
            print(
                f"X_train\n\tmean: {np.mean(X_train, axis=(0, 1))}\n\tstd: {np.std(X_train, axis=(0, 1))}"
            )
            print(
                f"X_test\n\tmean: {np.mean(X_test, axis=0)}\n\tstd: {np.std(X_test, axis=0)}"
            )

            set_select = sets_train == sets_test
            X_train_from_test_set = X_train[set_select]
            y_train_from_test_set = y_train[set_select]
            y_train_pred_logits = model.predict(X_train_from_test_set, verbose=0)
            outputs_1d = y_train_pred_logits.shape[-1] == 1
            if outputs_1d:
                y_train_pred_logits = y_train_pred_logits[..., -1]  # Get logits for the sleep class
                y_train_pred_proba = 1 / (1 + np.exp(-y_train_pred_logits))
                y_train_pred_proba = tf.stack(
                    [1 - y_train_pred_proba, y_train_pred_proba], axis=-1
                ).numpy()
            else:
                y_train_pred_proba = tf.nn.softmax(y_train_pred_logits, axis=-1).numpy()

            accuracies = np.array(CLASS_TARGET_ACCS, dtype=np.float32)
            thresholds = np.zeros_like(accuracies, dtype=np.float32)
            for i in range(len(accuracies)):
                # i = 0: wake vs sleep
                not_i = y_train_from_test_set != i
                pred_not_i = 1 - y_train_pred_proba[..., i]
                thresholds[i] = pscore.ThresholdFinder.find_optimal_threshold_binary_search(
                    y_true=not_i,
                    y_pred=pred_not_i,
                    target_class=1,
                    target_accuracy=accuracies[i],
                    from_logits=False,
                )
                
            print(f"Optimal thresholds from {sets_test[0]}: {thresholds.tolist()}")
            # optimal_threshold.thresholds = tf.constant(thresholds, dtype=tf.float32)

            # oacc, cacc = optimal_threshold.evaluate(
            #     y_true=y_train_from_test_set,
            #     y_pred=y_train_pred_proba)
            # print(f"Optimal threshold evaluation ON TRAINING DATA matching eval set")
            # print(f"Overall: {oacc.numpy():.4f}")
            # for i in range(NUM_CLASSES):
            #     print(f"{CLASS_INFO[i]}: {cacc[i].numpy():.4f}")
            print("Evaluating model on training data to find optimal thresholds...")
            y_train_pred, y_train_proba, metrics_train = plearn.evaluate_predictions(
                y_test=y_train_from_test_set,
                y_pred=y_train_pred_proba,
                class_info=CLASS_INFO,
                sleep_threshold=thresholds[0],
                sleep_class_label=SLEEP_CLASS,
                wake_class_label=WAKE_CLASS,
                from_logits=False
            )
            plearn.print_metrics(metrics_train)


            # Evaluate on test set
            print("Evaluating model on test data...")
            y_test_logits = model.predict(X_test[None, ...], verbose=0)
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
                from_logits=False
            )
            plearn.print_metrics(metrics)

            # Save the model
            model_save_path = self.cache_dir / "final" / f"model_{test_key}.keras"
            os.makedirs(model_save_path.parent, exist_ok=True)
            model.save(model_save_path)
            print(f"Model saved to {model_save_path}")

            # Get original test features for plotting
            test_features = X_test

            # Plot results
            plot_dir = self.output_dir / "hypnograms"
            os.makedirs(plot_dir, exist_ok=True)
            plot_save_path = plot_dir / f"{test_key}_results.png"
            y_pred_prob = y_pred_prob[0] if y_pred_prob.shape[0] == 1 else y_pred_prob
            if NUM_CLASSES <= 2:
                y_pred_prob = y_pred_prob[..., -1]  # Get probabilities for the sleep class
            y_test = y_test[0] if y_test.shape[0] == 1 else y_test
            accel_df = all_features[test_key].accel_df
            if accel_df[TIMESTAMP_COL].iloc[0] > 1e9:
                accel_df[TIMESTAMP_COL] /= 1000  # Convert to seconds if needed
            try:
                plotting.plot_subject_results(
                    test_subject,
                    accel_df,
                    test_features,
                    # trim the data to test_features;
                    # this might do nothing, or it
                    # might cut off the padding added
                    # to the end of this subject.
                    big_time[: len(test_features)],
                    y_pred_prob[: len(test_features)],
                    y_test[: len(test_features)],
                    y_pred_class=y_pred_class[: len(test_features)],
                    num_classes=NUM_CLASSES,
                    class_names=CLASS_NAMES,
                    save_path=plot_save_path,
                    dataset_name=test_dataset,
                )
            except Exception as e:
                print(f"Error plotting results for {test_key}: {e}")
                raise e

            plt.close("all")

            # Save results with minimal data
            fold_result = {
                "test_key": test_key,
                "test_dataset": test_dataset,
                "test_subject": test_subject,
                "metrics": metrics,
                "optimal_threshold": thresholds[0],
            }

            # Append to CSV immediately
            datasets_combined = "+".join([ds.name for ds in self.datasets])
            row_data = {
                "unique_key": test_key,
                "dataset": test_dataset,
                "subject": test_subject,
                **metrics,
                "datasets_combined": datasets_combined,
                "commit_hash": self.run_metadata["commit_hash"],
                "run_start_time": self.run_metadata["start_time"],
            }

            # convert confusion matrix to list if it exists
            if "confusion_matrix" in row_data:
                cm = row_data["confusion_matrix"]
                # convert true class I predicted class J into column tIpJ
                # eg t0p1 for true class 0 predicted class 1
                for i in range(len(cm)):
                    for j in range(len(cm[i])):
                        row_data[f"t{i}p{j}"] = cm[i, j]

            # Write row to CSV
            with open(csv_path, "a") as f:
                row = [
                    row_data["unique_key"],
                    row_data["dataset"],
                    row_data["subject"],
                    row_data["overall_accuracy"],
                ]
                try:
                    for class_name in CLASS_NAMES:
                        row.append(row_data[f"{class_name.lower()}_accuracy"])
                except KeyError as ke:
                    print(f"Possible keys: {list(row_data.keys())}")
                    raise ke 
                row.extend(
                    [
                        row_data["datasets_combined"],
                        row_data["commit_hash"],
                        row_data["run_start_time"],
                    ]
                )

                f.write(",".join(map(str, row)) + "\n")

            # Save minimal cache (no history)
            cache_file = self.cache_dir / f"cv_fold_{test_key}_minimal.pkl"
            with open(cache_file, "wb") as f:
                pickle.dump(fold_result, f)

            results.append(fold_result)

            # # Aggressive memory cleanup
            # del model
            # del history
            # del metrics
            # del y_pred_prob
            # del X_train
            # del y_train
            # del X_test
            # del y_test

            # # Clear Keras session
            # keras.backend.clear_session()
            # tf.keras.backend.clear_session()

            # # Force garbage collection
            # gc.collect()

            # Optional: print memory usage
            if i % 2 == 0:
                import psutil

                process = psutil.Process()
                print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")
        
        # Print summary of model architecture
        summary_model.summary()


        return results

    def summarize_results(self, cv_results, hist_path=None, cm_path=None):
        """Summarize cross-validation results with dataset breakdown."""
        all_metrics = [
            {**r["metrics"], "test_dataset": r.get("test_dataset")} for r in cv_results
        ]

        # Plot performance histograms
        hist_path = (
            self.output_dir / "performance_histograms.png"
            if hist_path is None
            else hist_path
        )
        plotting.plot_performance_histograms(
            all_metrics, NUM_CLASSES, CLASS_NAMES, save_path=hist_path
        )

        # Plot confusion matrix for multi-class
        if NUM_CLASSES > 2:
            cm_sum = np.zeros((NUM_CLASSES, NUM_CLASSES))
            valid_cms = 0

            for m in all_metrics:
                if "confusion_matrix" in m:
                    cm_sum += m["confusion_matrix"]
                    valid_cms += 1

            if valid_cms > 0:
                cm_avg = cm_sum / valid_cms

                plt.figure(figsize=(8, 6))
                sns.heatmap(
                    cm_avg,
                    annot=True,
                    fmt=".0f",
                    cmap="Blues",
                    xticklabels=CLASS_NAMES,
                    yticklabels=CLASS_NAMES,
                )
                plt.title("Average Confusion Matrix")
                plt.ylabel("True Label")
                plt.xlabel("Predicted Label")
                cm_path = (
                    self.output_dir / "confusion_matrix.png"
                    if cm_path is None
                    else cm_path
                )
                plt.savefig(cm_path, dpi=300, bbox_inches="tight")
                plt.close()

        # Print summary statistics
        print("\n" + "=" * 50)
        print("CROSS-VALIDATION SUMMARY")
        print("=" * 50)

        # Overall statistics
        if NUM_CLASSES == 2:
            metrics_names = [
                "sleep_accuracy",
                "wake_accuracy",
                "overall_accuracy",
            ]
            for metric in metrics_names:
                values = [m[metric] for m in all_metrics]
                print(
                    f"{metric.replace('_', ' ').title()}: {np.mean(values):.3f} ± {np.std(values):.3f}"
                )
        else:
            print(
                f"Overall Accuracy: {np.mean([m['overall_accuracy'] for m in all_metrics]):.3f} ± {np.std([m['overall_accuracy'] for m in all_metrics]):.3f}"
            )
            for class_name in CLASS_NAMES:
                metric_key = f"{class_name.lower()}_accuracy"
                values = [m[metric_key] for m in all_metrics]
                print(
                    f"{class_name} Accuracy: {np.mean(values):.3f} ± {np.std(values):.3f}"
                )

        # Per-dataset breakdown
        print("\n" + "-" * 50)
        print("PER-DATASET BREAKDOWN:")
        print("-" * 50)

        # Group results by dataset
        dataset_results = {}
        for result in cv_results:
            dataset = result["test_dataset"]
            if dataset not in dataset_results:
                dataset_results[dataset] = []
            dataset_results[dataset].append(result["metrics"])

        # Print statistics for each dataset
        for dataset_name, dataset_metrics in dataset_results.items():
            print(f"\nDataset: {dataset_name} (n={len(dataset_metrics)})")

            if NUM_CLASSES == 2:
                for metric in metrics_names:
                    values = [m[metric] for m in dataset_metrics]
                    print(
                        f"  {metric.replace('_', ' ').title()}: {np.mean(values):.3f} ± {np.std(values):.3f}"
                    )
            else:
                print(
                    f"  Overall Accuracy: {np.mean([m['overall_accuracy'] for m in dataset_metrics]):.3f} ± {np.std([m['overall_accuracy'] for m in dataset_metrics]):.3f}"
                )
                for class_name in CLASS_NAMES:
                    metric_key = f"{class_name.lower()}_accuracy"
                    values = [m[metric_key] for m in dataset_metrics]
                    print(
                        f"  {class_name} Accuracy: {np.mean(values):.3f} ± {np.std(values):.3f}"
                    )

        return pd.DataFrame(all_metrics)


# Example usage
if __name__ == "__main__":
    # Example 1: Run analysis on multiple datasets
    pisces_dir = Path(__file__).parent.parent if __file__ else Path.cwd()
    results_base_dir = pisces_dir / "results"
    dataset_configs = [
        ("walch_et_al", pisces_dir / "data/walch_et_al"),
        # ("hf_disordered", pisces_dir / "data/hf_disordered"),
        # ("dreamt", pisces_dir / "data/dreamt"),
    ]

    # Optional: Specify which subjects to use from each dataset
    # If None, all subjects will be used
    walch_ignored = ["7749105", "8258170", "5383425"]
    dreamt_ignored = ["S004"]
    hf_disordered_ignored = []
    dataset_ignore_ids = {
        "walch_et_al": walch_ignored,
        "dreamt": dreamt_ignored,
        "hf_disordered": hf_disordered_ignored,
    }
    # For debugging purposes, we can ignore most of the subjects
    # so the pipeline runs faster
    # dreamt_ignored = [f"S0{i:02d}" for i in range(1, 100)]
    # walch_ignored = [
    #     "46343", "759667", "781756", "844359", "1066528", "1360686",
    #     "1449548", "1455390", "1818471", "2598705", "2638030", "3509524",
    #     "3997827", "4018081", "4314139", "4426783", "5132496", "5383425", "5498603",
    #     "5797046", "6220552", "7749105", "8000685", "8173033", "8258170", "8530312",
    #     "8686948", "8692923",
    #     # "9106476", "9618981", "9961348"
    # ]
    # dataset_ignore_ids = {
    #     "walch_et_al": walch_ignored,
    #     "dreamt": dreamt_ignored,
    # }

    # Or you can specify specific subjects:
    # dataset_subject_ids = {
    #     "walch_et_al": ["subject1", "subject2", "subject3"],
    #     "dreamt": ["subject_a", "subject_b"],
    # }

    # Run the multi-dataset analysis
    n_iter = 1  # do this many iterations of the analysis
    for j in range(n_iter):
        print(f"\nRunning iteration {j+1}/{n_iter} of multi-dataset analysis...")
        classifier, results, summary = plearn.run_multi_dataset_analysis(
            dataset_configs,
            SleepClassifier,
            NUM_CLASSES,
            focal_alpha=CLASS_WEIGHTS,
            dataset_ignore_ids=dataset_ignore_ids,
            results_base_dir=results_base_dir,
            adaptive_alpha_tuning=ALPHA_TUNING,
            force_retrain=True,  # Set to True to force retraining
        )
