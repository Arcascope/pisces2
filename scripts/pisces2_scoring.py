from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
import os
import pickle
from pathlib import Path
import subprocess
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import keras
from keras import layers
import tensorflow as tf

import pisces2.data_sets as pds
import pisces2.learning as plearn
import pisces2.plotting as plotting
from pisces2.constants import WAKE_CLASS_LABEL, SLEEP_CLASS_LABEL, TIMESTAMP_COL, X_COL, Y_COL, Z_COL, PSG_COL

# Global configuration
NUM_CLASSES = 3  # Wake, Sleep (can be changed to 4 for full stages)
CLASS_NAMES = {
    4: ['Wake', 'Light', 'Deep', 'REM'],
    3: ['Wake', 'Non-REM', 'REM'],
    2: ['Wake', 'Sleep']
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
        1: "Non-REM",
        2: "REM",
    },
    2: {
        WAKE_CLASS_LABEL: "Wake",
        SLEEP_CLASS_LABEL: "Sleep",
    },
}[
    NUM_CLASSES
]  # {class_index: class_name}

CLASS_WEIGHTS = {
    # 4: [.25] * 4,  # equal weights, to fine-tune per split
    # tuned weights based on class accuracy, to balance the class outcome.
    4: [0.25 * 1.52 / x for x in [0.67, 0.37, 0.33, 0.15]],
    # 3: [0.33] * 3,  # equal weights for 3 classes
    # 3: [0.33 * 1.205 / x for x in [0.23, 0.43, 0.545]],
    3: [0.33 / x for x in [0.556, 0.487, 0.157]],
    2: [9.0, 1.0]
}[NUM_CLASSES]

BASE_FREQUENCY = {
    "walch": 50.0,  # Hz
    "dreamt": 64.0,  # Hz
}

MASK = {
    "walch": True,  # Mask PSG for Walch dataset
    "dreamt": False,  # do not MASK PSG for Dreamt dataset
}

ACC_G = {
    "walch": 1.0,  # g factor for Walch dataset
    "dreamt": 1/64,  # g factor for Dreamt dataset
}

BALANCE_WEIGHTS = True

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


class SleepClassifier:

    def __init__(
        self,
        datasets: List[pds.DataSetObject],
        output_dir,
        run_metadata,
        sleep_class_label: int = SLEEP_CLASS_LABEL,
    ):
        self.datasets = datasets  # List of datasets
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.cache_dir = self.output_dir / "cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.run_metadata = run_metadata
        self.sleep_class_label = sleep_class_label

    def extract_all_features_multi_dataset(
        self,
        dataset_ignore_ids: Dict[str, List[str]] = None,
        cache_dir=None,
        sleep_class_label: int = None,
    ) -> Dict[str, pds.MotionExtraction]:
        """Extract features for all subjects from all datasets."""
        all_features = {}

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

                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                    cache_path = Path(cache_dir) / cache_name(unique_key)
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

                    if cache_dir:
                        # Save to cache
                        cache_path = Path(cache_dir) / cache_name(unique_key)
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
    def create_model(cls, input_shape: tuple, name="sleep_conv1d",
                     base_filters=4, num_classes=NUM_CLASSES) -> keras.Model:
        """Create a Conv1D-based neural network for sleep classification."""
        big_kernel = 15 * 3 + 1  # 15 minutes in seconds, plus one for odd kernel size
        
        # Multi-class classification
        # Main branch - existing architecture
        main_input = layers.Input(shape=input_shape)

        BASE_FILT = base_filters
        # Main processing path
        main_branch = layers.Conv1D(BASE_FILT, kernel_size=big_kernel, padding='same', activation=None,
                        kernel_regularizer=keras.regularizers.L1L2())(main_input)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.LeakyReLU()(main_branch)
        main_branch = layers.Conv1D(2 * BASE_FILT, kernel_size=big_kernel, padding='same', activation=None,
                        kernel_regularizer=keras.regularizers.L1L2())(main_input)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.LeakyReLU()(main_branch)

        main_branch = layers.Conv1D(4 * BASE_FILT, kernel_size=big_kernel, padding='same', activation=None,
                        kernel_regularizer=keras.regularizers.L1L2())(main_branch)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.LeakyReLU()(main_branch)
        if NUM_CLASSES > 2:
            main_branch = layers.Conv1D(8 * BASE_FILT, kernel_size=big_kernel, padding='same', activation=None,
                            kernel_regularizer=keras.regularizers.L1L2())(main_branch)
        main_branch = layers.BatchNormalization()(main_branch)
        main_branch = layers.ReLU()(main_branch)

        # Wide/dilated branch for long-term temporal context
        wide_branch = layers.Conv1D(BASE_FILT,
                                    kernel_size=big_kernel,
                                    dilation_rate=2,
                                    padding='same', 
                                    activation=None,
                                    kernel_regularizer=keras.regularizers.L1L2()
                                    )(main_input)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)
        
        wide_branch = layers.Conv1D(2 * BASE_FILT,
                                    kernel_size=big_kernel,
                                    dilation_rate=4,
                                    padding='same',
                                    activation=None,
                                    kernel_regularizer=keras.regularizers.L1L2())(wide_branch)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)

        wide_branch = layers.Conv1D(2 * BASE_FILT,
                                    kernel_size=big_kernel,
                                    dilation_rate=6,
                                    padding='same',
                                    activation=None,
                                    kernel_regularizer=keras.regularizers.L1L2())(wide_branch)
        wide_branch = layers.BatchNormalization()(wide_branch)
        wide_branch = layers.LeakyReLU()(wide_branch)
        
        # Concatenate branches before final classification
        combined = layers.Concatenate()([main_branch, wide_branch])

        output = layers.Conv1D(4 * BASE_FILT, kernel_size=5, padding='same', activation=None,
                        kernel_regularizer=keras.regularizers.L1L2())(combined)
        output = layers.BatchNormalization()(output)
        output = layers.ReLU()(output)
        
        # Polish the distribution with a final 1D conv
        final_filters = num_classes if num_classes > 2 else 1
        output = layers.Conv1D(final_filters, kernel_size=1, padding='same', activation=None,
                        kernel_regularizer=keras.regularizers.L1L2())(output)
        
        model = keras.Model(inputs=main_input, outputs=output, name=name)

        return model

    def leave_one_out_cv(
        self,
        all_features: Dict[str, pds.MotionExtraction],
        epochs=50,
        batch=8,
        initial_lr=1e-3,
    ):
        """Perform leave-one-out cross-validation over union of all subjects."""
        unique_keys = list(all_features.keys())
        results = []

        # Initialize CSV file with headers if it doesn't exist
        csv_path = self.output_dir.parent / "cv_results_multi_dataset.csv"
        if not csv_path.exists():
            # Create header
            if NUM_CLASSES == 2:
                headers = [
                    "unique_key",
                    "dataset",
                    "subject",
                    "sleep_accuracy",
                    "wake_accuracy",
                    "f1_score",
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

        # First, prepare all sequences and find max length
        all_X_sequences_source = defaultdict(list)  # Use defaultdict to handle missing keys
        all_y_sequences = []

        print("Preparing sequences for all subjects from all datasets...")
        feature_dt = None
        for unique_key in unique_keys:
            features = all_features[unique_key].features
            labels = all_features[unique_key].labels
            dataset_name = all_features[unique_key].dataset_name
            subject_id = all_features[unique_key].subject_id
            this_dt = all_features[unique_key].feature_time[1] - all_features[unique_key].feature_time[0]
            if feature_dt is None:
                feature_dt = this_dt
            else:
                assert feature_dt == this_dt, f"Feature time step mismatch for {unique_key}: {feature_dt} vs {this_dt}"

            print(f"Processing {unique_key} (dataset: {dataset_name}, subject: {subject_id}) "
                  f"with input shaped like: {features.shape} and labels: {labels.shape}")
            print("Unique labels:", np.unique(labels))
            
            # Add data validation
            assert not np.any(np.isnan(features)), f"{unique_key}: features contains NaN values"
            assert not np.any(np.isinf(features)), f"{unique_key}: features contains Inf values"
            assert not np.any(np.isnan(labels)), f"{unique_key}: labels contains NaN values"
            assert not np.any(np.isinf(labels)), f"{unique_key}: labels contains Inf values"
            
            # Debugging data statistics
            print(f">>> {unique_key} features stats: min={np.min(features)}, max={np.max(features)}, mean={np.mean(features)}")
            print(f">>> {unique_key} unique labels: {np.unique(labels)}")
            
            all_X_sequences_source[dataset_name].append(features)
            if NUM_CLASSES == 2:
                all_y_sequences.append(labels.reshape(-1, 1))  # Ensure labels are 2D for binary
            else:
                all_y_sequences.append(labels)  # Keep as is for multi-class
        
        # subtract the mean and divide by the std deviation, grouping by dataset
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
            max_X, min_X = np.quantile(stacked_X, [1-eps, eps], axis=0)
            # Normalize each sequence
            normalized_sequences = [(seq - min_X) / (max_X - min_X + 1e-7) for seq in sequences]
            all_X_sequences.extend(normalized_sequences)
            dataset_list.extend([dataset_name] * len(normalized_sequences))
        # Convert to numpy arrays
        dataset_array = np.array(dataset_list)
        
        # Find maximum number of sequences
        max_y = max([y.shape[0] for y in all_y_sequences])
        max_X = max([x.shape[0] for x in all_X_sequences])
        
        # Create padded arrays
        big_X_inputs = np.zeros((len(unique_keys), max_X, all_X_sequences[0].shape[1]), dtype=np.float32)
        if NUM_CLASSES == 2:
            big_y_inputs = np.full((len(unique_keys), max_y, 1), -1.0)
        else:
            big_y_inputs = np.full((len(unique_keys), max_y), -1, dtype=np.int32)
        big_time = np.arange(max_X, dtype=np.float32) * feature_dt  # Time axis for each sequence

        
        # Fill arrays with actual data
        for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
            big_X_inputs[i, :X_seq.shape[0]] = X_seq
            if NUM_CLASSES == 2:
                big_y_inputs[i, :y_seq.shape[0]] = y_seq
            else:
                big_y_inputs[i, :y_seq.shape[0]] = y_seq.astype(np.int32)
        
        # Clear temporary sequences to free memory
        del all_X_sequences
        del all_y_sequences
        import gc
        gc.collect()

        training_metrics = [plearn.MaskedMetrics.masked_accuracy]
        if NUM_CLASSES > 2:
            # Add per-class accuracy metrics for multi-class
            for idx in range(NUM_CLASSES):
                training_metrics.append(plearn.MaskedMetrics.get_class_accuracy(idx))

        # Now perform leave-one-out CV
        for i, test_key in enumerate(tqdm(unique_keys, desc="Cross-validation")):
            test_dataset = all_features[test_key].dataset_name
            test_subject = all_features[test_key].subject_id
            print(f"\nLeaving out: {test_key} (dataset: {test_dataset}, subject: {test_subject})")

            if "walch" not in test_dataset:
                print(f"Skipping {test_key} as it is not from the 'walch' dataset.")
                continue
            
            # Check cache
            cache_file = self.cache_dir / f'cv_fold_{test_key}_minimal.pkl'
            print(f"Checking cache for {test_key} at {cache_file}")
            if cache_file.exists():
                print(f"Loading cached results for {test_key}")
                with open(cache_file, 'rb') as f:
                    fold_result = pickle.load(f)
                results.append(fold_result)
                continue
            
            # Prepare train/test split
            train_indices = np.array(range(len(unique_keys))) != i
            
            # Get training data by stacking all subjects except test
            X_train = big_X_inputs[train_indices]
            y_train = big_y_inputs[train_indices]
            sets_train = dataset_array[train_indices]
            
            # Get test data
            X_test = big_X_inputs[i]
            y_test = big_y_inputs[i]
            sets_test = dataset_array[i]

            
            # Create and compile model
            model = self.create_model(input_shape=X_train[0].shape)
            if BALANCE_WEIGHTS:
                # Get alpha values for true classes
                # compute class balancing weights based on y_true
                # 1. Count occurrences of each class, limiting to only valid classes
                class_counts = tf.math.bincount(
                    y_train+1,
                    minlength=NUM_CLASSES+1,  # +1 to account for -1 class)
                )
                print("padded counts shape 1: ", class_counts.shape)
                # Remove the count for -1 (masked) class
                class_counts = class_counts[1:]
                print("[1:]counts shape 2: ", class_counts.shape)
                # 2. Calculate balanced class weights
                total_count = tf.reduce_sum(class_counts)
                balanced_weights = tf.cast(total_count, tf.float32) / (
                    NUM_CLASSES * tf.cast(class_counts, tf.float32) + 1e-7
                )
                plearn.MaskedMetrics.focal_alpha = balanced_weights.numpy().tolist()
            # always print the weights, to verify
            print("class weights (focal alpha):", plearn.MaskedMetrics.focal_alpha)

            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=initial_lr),
                loss=plearn.MaskedMetrics.masked_focal_loss,
                metrics=training_metrics,
            )

            # Setup callbacks
            checkpoint_path = self.cache_dir / f'best_model_{test_key}.keras'
            monitor_metric = 'val_loss'
            metric_mode = 'min'
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor=monitor_metric,
                    patience=50,
                    restore_best_weights=True,
                    verbose=1,
                    mode=metric_mode
                ),
                keras.callbacks.ModelCheckpoint(
                    checkpoint_path,
                    monitor=monitor_metric,
                    save_best_only=True,
                    verbose=0,
                    mode=metric_mode
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor=monitor_metric,
                    factor=0.8,
                    patience=5,
                    min_lr=1e-6,
                    verbose=0,
                    mode=metric_mode
                )
            ]

            # Train model
            history = model.fit(
                X_train, y_train,
                batch_size=batch,
                epochs=epochs,
                validation_split=0.2,
                callbacks=callbacks,
                verbose=1
            )

            # contextualize the results, compare stats of train and test sets
            print(f"X_train\n\tmean: {np.mean(X_train, axis=(0, 1))}\n\tstd: {np.std(X_train, axis=(0, 1))}")
            print(f"X_test\n\tmean: {np.mean(X_test, axis=0)}\n\tstd: {np.std(X_test, axis=0)}")
            
            # Find optimal threshold (binary only)
            optimal_threshold = 0.5
            if NUM_CLASSES == 2:
                set_select = sets_train == sets_test
                X_train_from_test_set = X_train[set_select]
                y_train_from_test_set = y_train[set_select]
                y_train_pred_logits = model.predict(
                    X_train_from_test_set, verbose=0)
                optimal_threshold = plearn.find_optimal_threshold(
                    y_train_from_test_set.flatten(),
                    y_train_pred_logits.flatten(), 
                    target_class=self.sleep_class_label, 
                    target_value=0.95,
                    n_thresholds=750
                )
                print(f"Optimal threshold from {sets_test[0]}: {optimal_threshold:.3f}")
                # Clean up predictions
                del y_train_pred_logits
            
            # Evaluate on test set
            metrics, y_pred_prob = plearn.evaluate_model(
                model,
                X_test[None, ...],
                y_test,
                CLASS_INFO,
                optimal_threshold,
            )

            # Get original test features for plotting
            test_features = X_test
            
            # Plot results
            plot_dir = self.output_dir / 'hypnograms'
            os.makedirs(plot_dir, exist_ok=True)
            plot_save_path = plot_dir / f'{test_key}_results.png'
            y_pred_prob = y_pred_prob[0] if NUM_CLASSES > 2 else y_pred_prob
            try:
                plotting.plot_subject_results(
                    test_subject,
                    all_features[test_key].accel_df,
                    test_features,
                    # trim the data to test_features;
                    # this might do nothing, or it 
                    # might cut off the padding added 
                    # to the end of this subject.
                    big_time[:len(test_features)],
                    y_pred_prob[:len(test_features)],
                    y_test[:len(test_features)],
                    optimal_threshold=optimal_threshold,
                    num_classes=NUM_CLASSES,
                    class_names=CLASS_NAMES,
                    save_path=plot_save_path,
                    dataset_name=test_dataset
                )
            except Exception as e:
                print(f"Error plotting results for {test_key}: {e}")

            plt.close("all")

            # Save results with minimal data
            fold_result = {
                "test_key": test_key,
                "test_dataset": test_dataset,
                "test_subject": test_subject,
                "metrics": metrics,
                "optimal_threshold": optimal_threshold if NUM_CLASSES == 2 else None,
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
            if 'confusion_matrix' in row_data:
                cm = row_data['confusion_matrix']
                # convert true class I predicted class J into column tIpJ
                # eg t0p1 for true class 0 predicted class 1
                for i in range(len(cm)):
                    for j in range(len(cm[i])):
                        row_data[f't{i}p{j}'] = cm[i, j]
            if 'threshold' in row_data and NUM_CLASSES > 2:
                del row_data['threshold']
            
            # Write row to CSV
            with open(csv_path, "a") as f:
                if NUM_CLASSES == 2:
                    row = [
                        row_data["unique_key"],
                        row_data["dataset"],
                        row_data["subject"],
                        row_data["sleep_accuracy"],
                        row_data["wake_accuracy"],
                        row_data["f1_score"],
                        row_data["overall_accuracy"],
                        row_data.get("threshold", optimal_threshold),
                        row_data["datasets_combined"],
                        row_data["commit_hash"],
                        row_data["run_start_time"],
                    ]
                else:
                    row = [
                        row_data["unique_key"],
                        row_data["dataset"],
                        row_data["subject"],
                        row_data["overall_accuracy"],
                    ]
                    for class_name in CLASS_NAMES:
                        row.append(row_data[f"{class_name.lower()}_accuracy"])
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

            # Aggressive memory cleanup
            del model
            del history
            del metrics
            del y_pred_prob
            del X_train
            del y_train
            del X_test
            del y_test

            # Clear Keras session
            keras.backend.clear_session()
            tf.keras.backend.clear_session()

            # Force garbage collection
            gc.collect()

            # Optional: print memory usage
            if i % 2 == 0:
                import psutil

                process = psutil.Process()
                print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")

        return results

    def summarize_results(self, cv_results, save_path=None):
        """Summarize cross-validation results with dataset breakdown."""
        all_metrics = [{**r['metrics'], 'test_dataset': r.get('test_dataset')} for r in cv_results]
        
        # Plot performance histograms
        hist_path = self.output_dir / "performance_histograms.png"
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
                cm_path = self.output_dir / "confusion_matrix.png"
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
                "f1_score",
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
                print(f"{class_name} Accuracy: {np.mean(values):.3f} ± {np.std(values):.3f}")
        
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

def get_git_commit_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent).decode().strip()
    except Exception:
        return "unknown"

def main(datasets: List[pds.DataSetObject], 
         dataset_ignore_ids: Dict[str, List[str]] = None):
    """Main pipeline execution for multiple datasets."""
    # Build output directory
    if NUM_CLASSES == 2:
        results_dir = Path(__file__).parent / 'sleep_wake_results_multi'
    else:
        results_dir = Path(__file__).parent / 'sleep_stage_results_multi'
    results_dir.mkdir(exist_ok=True)
    
    # Get run metadata
    commit_hash = get_git_commit_hash()
    dataset_names_combined = "+".join([ds.name for ds in datasets])
    
    # Check for existing directories
    existing_dirs = list(results_dir.glob(f"{dataset_names_combined}/*_{commit_hash}"))
    if existing_dirs:
        # Extract the start time from the existing directory name
        start_time = '_'.join(existing_dirs[0].name.split('_')[:2])
        print(f"FOUND EXISTING DIR, setting 'start_time' to existing name {start_time}")
    else:
        start_time = datetime.now().strftime('%Y-%m-%d_%H-%M')
    
    run_metadata = {
        'data_set_names': dataset_names_combined,
        'commit_hash': commit_hash,
        'start_time': start_time
    }
    
    run_dir = (results_dir / dataset_names_combined / f"{start_time}_{commit_hash}")
    classifier = SleepClassifier(datasets, output_dir=run_dir, run_metadata=run_metadata)
    
    # Extract features
    print(f"Extracting features from {len(datasets)} datasets...")
    all_features_cache = run_dir / 'all_features'
    
    # Extract features for all subjects from all datasets
    all_features = classifier.extract_all_features_multi_dataset(
        dataset_ignore_ids=dataset_ignore_ids,
        cache_dir=all_features_cache,
        sleep_class_label=1
    )
    
    if len(all_features) == 0:
        print("No valid subjects found!")
        return None, None, None
    
    print(f"Successfully extracted features for {len(all_features)} subjects across {len(datasets)} datasets")
    
    # Run cross-validation
    print("\nRunning leave-one-out cross-validation...")
    cv_results = classifier.leave_one_out_cv(
        all_features,
        epochs=500,
        batch=2,
        initial_lr=1e-3
    )
    
    # Summarize results
    print("\nSummarizing results...")
    summary_df = classifier.summarize_results(
        cv_results,
        save_path=run_dir / 'cv_results_summary.csv'
    )
    
    print("\nPipeline complete! Results saved to:", classifier.output_dir)
    
    return classifier, cv_results, summary_df


def run_multi_dataset_analysis(dataset_configs: List[Tuple[str, str]], 
                              dataset_ignore_ids: Dict[str, List[str]] = None):
    """
    Run the complete multi-dataset sleep-wake analysis pipeline.
    
    Args:
        dataset_configs: List of tuples (dataset_name, data_dir_path)
        dataset_subject_ids: Optional dict mapping dataset names to lists of subject IDs to use
    """
    datasets = []
    
    # Load all datasets
    for dataset_name, data_dir in dataset_configs:
        data_dir_path = Path(data_dir)
        print(f"Loading dataset {dataset_name} from {data_dir_path}")
        
        dataset_objs = pds.DataSetObject.find_data_sets(data_dir_path)
        dataset = dataset_objs.get(dataset_name)
        
        if dataset is None:
            raise ValueError(f"Dataset {dataset_name} not found in {data_dir_path}")
        
        # Parse the data
        dataset.parse_data()
        print(f"Loaded dataset {dataset_name} with {len(dataset.ids)} subjects")
        
        datasets.append(dataset)
    
    # Run the main pipeline
    try:
        classifier, cv_results, summary = main(datasets, dataset_ignore_ids)
        
        print("\n" + "="*50)
        print("MULTI-DATASET ANALYSIS COMPLETE!")
        print("="*50)
        print(f"Results saved to: {classifier.output_dir}")
        print(f"Number of subjects analyzed: {len(cv_results)}")
        print(f"Datasets combined: {[ds.name for ds in datasets]}")
        print("Focal Alpha:", plearn.MaskedMetrics.focal_alpha)
        print(f"Balance weights: {BALANCE_WEIGHTS}")
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print(summary.describe())
        
        return classifier, cv_results, summary
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        raise


# Example usage
if __name__ == "__main__":
    # Example 1: Run analysis on multiple datasets
    pisces_dir = Path(__file__).parent.parent if __file__ else Path.cwd()
    results_base_dir = pisces_dir / "results"
    dataset_configs = [
        ("walch_et_al", pisces_dir / "data/walch_et_al"),
        # ("dreamt", pisces_dir / "data/dreamt"),
    ]
    
    # Optional: Specify which subjects to use from each dataset
    # If None, all subjects will be used
    walch_ignored = ["7749105", "8258170", "5383425"]
    dreamt_ignored = ["S004"]
    dataset_ignore_ids = {
        "walch_et_al": walch_ignored,
        "dreamt": dreamt_ignored,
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
    classifier, results, summary = plearn.run_multi_dataset_analysis(
        dataset_configs,
        SleepClassifier,
        NUM_CLASSES,
        focal_alpha=CLASS_WEIGHTS,
        dataset_ignore_ids=dataset_ignore_ids,
        results_base_dir=results_base_dir,
    )
