from typing import List, Callable
from pathlib import Path
import numpy as np
import keras


from pisces2.cv_scorer import CrossValidationScorer
from pisces2.model_io import ModelIOBundle
from pisces2.models import CVModel
import pisces2.constants as constants


def lr_adjust_and_early_stopping_callbacks(
    checkpoint_path: Path,
    monitor_metric: str = "loss",
    metric_mode: str = "min"
) -> List[keras.callbacks.Callback]:
    monitor_metric = "loss"
    metric_mode = "min"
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

    return callbacks


def leave_one_out_with_scorer(
    model_factory: Callable[[], CVModel],
    X_data: np.ndarray,
    y_data: np.ndarray,
    subject_ids: List[str],
    dataset_names: List[str],
    scorer: CrossValidationScorer,
    training_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    initial_lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None = None,
    verbose: int = 0,
    fit_seed: int | None = None,
) -> CrossValidationScorer:
    """Leave-one-out cross-validation with CrossValidationScorer integration.

    This is a convenience function that demonstrates how to integrate
    CrossValidationScorer into a leave-one-out cross-validation loop.

    Args:
        model_factory: Function that creates a fresh compiled model
        X_data: Input data (shape: [n_subjects, time, features])
        y_data: Target labels (shape: [n_subjects, time])
        subject_ids: List of subject identifiers
        dataset_names: List of dataset names for each subject
        scorer: CrossValidationScorer instance for evaluation and logging
        training_sets: Optional list of datasets to use for training
        testing_sets: Optional list of datasets to use for testing
        epochs: Number of training epochs
        batch_size: Training batch size
        callbacks: Optional Keras callbacks for training
        verbose: Keras fit verbosity level

    Returns:
        List of all evaluation results

    """
    n_subjects = len(X_data)
    all_results = []

    #MARK: LOO
    for i in range(n_subjects):
        subject_id = subject_ids[i]
        dataset_name = dataset_names[i]

        # Check if this subject should be tested
        if testing_sets is not None and dataset_name not in testing_sets:
            print(f"Skipping {subject_id} (not in testing_sets)")
            continue

        print(f"\nLeave-one-out iteration {i+1}/{n_subjects}: Testing {subject_id}")
        fold_0_padded = str(i).zfill(3)
        unique_run_id = f"LOO_{dataset_name}_{subject_id}_fold_{fold_0_padded}"
        unique_key_suffix = f"LOO_fold_{fold_0_padded}"
        if scorer.has_unique_suffix_records(unique_key_suffix):
            print(f"Records found for this split. Skipping!")
            continue

        # Create train/test split
        test_idx = i
        train_idx = [j for j in range(n_subjects) if j != i]

        # Filter training set if specified
        if training_sets is not None:
            train_idx = [j for j in train_idx if dataset_names[j] in training_sets]
            #MARK: (LOOX)
            # Also ensure we don't train on the test subject even
            # if their dataset is in training_sets
            train_idx = [j for j in train_idx if subject_ids[j] != subject_id]

        if len(train_idx) == 0:
            print(f"Warning: No training data for {subject_id}, skipping")
            continue

        X_train = X_data.copy()[train_idx]
        y_train = y_data.copy()[train_idx]
        X_test = X_data.copy()[test_idx : test_idx + 1]  # Keep batch dimension
        y_test = y_data.copy()[test_idx : test_idx + 1]

        # Determine training dataset name(s)
        train_datasets = sorted(set([dataset_names[j] for j in train_idx]))
        train_datasets_pretty = [
            constants.SET_NAMES_PRETTY.get(s, s) for s in train_datasets
        ]
        train_dataset_name = "+".join(train_datasets_pretty)

        pretty_test_set = constants.SET_NAMES_PRETTY.get(dataset_name, dataset_name)


        # Create and train model
        print(f"Training on {len(train_idx)} subjects...")
        model = model_factory()
        callbacks = callbacks_factory(unique_run_id) if callbacks_factory is not None else []
        model.train_with_callbacks(
            train_x=X_train,
            train_y=y_train,
            initial_lr=initial_lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            train_verbose=verbose,
            fit_seed=fit_seed,
        )

        # Evaluate and log using scorer
        results = scorer.evaluate(
            model=model,
            train_x=X_train,
            train_y=y_train,
            test_x=X_test,
            test_y=y_test,
            test_set_names=[pretty_test_set],
            test_ids=[subject_id],
            train_dataset_name=train_dataset_name,
            unique_key_suffix=unique_key_suffix,
            verbose=True,
        )

        all_results.extend(results)

        print(f"Wake accuracy: {results[0]['wake_accuracy_train_threshold']:.3f}")
        print(f"Sleep accuracy: {results[0]['sleep_accuracy_train_threshold']:.3f}")

    print(f"\nCompleted {len(all_results)} leave-one-out iterations")
    return scorer


def leave_k_out_with_scorer(
    model_factory: Callable[[], CVModel],
    X_data: np.ndarray,
    y_data: np.ndarray,
    subject_ids: List[str],
    dataset_names: List[str],
    initial_lr: float,
    weight_decay: float,
    scorer: CrossValidationScorer,
    k: int = 5,
    n_iterations: int = 10,
    training_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks: List[keras.callbacks.Callback] | None = None,
    verbose: int = 0,
    fit_seed: int | None = None,
):
    """Leave-k-out cross-validation with CrossValidationScorer integration.

    This function demonstrates how to integrate CrossValidationScorer into
    a leave-k-out cross-validation loop with batch evaluation.

    Args:
        model_factory: Function that creates a fresh compiled model
        X_data: Input data (shape: [n_subjects, time, features])
        y_data: Target labels (shape: [n_subjects, time])
        subject_ids: List of subject identifiers
        dataset_names: List of dataset names for each subject
        scorer: CrossValidationScorer instance (should have log_batch=True)
        k: Number of subjects to leave out per iteration
        n_iterations: Number of random leave-k-out iterations
        training_sets: Optional list of datasets to use for training
        testing_sets: Optional list of datasets to use for testing
        epochs: Number of training epochs
        batch_size: Training batch size
        callbacks: Optional Keras callbacks for training
        verbose: Keras fit verbosity level
        random_seed: Random seed for reproducibility

    Returns:
        List of all evaluation results (includes both individual and batch)

    """
    n_subjects = len(X_data)
    all_results = []

    # Filter subjects for testing if specified
    test_eligible_idx = list(range(n_subjects))
    if testing_sets is not None:
        test_eligible_idx = [
            i for i in range(n_subjects) if dataset_names[i] in testing_sets
        ]

    if len(test_eligible_idx) < k:
        raise ValueError(
            f"Not enough eligible test subjects ({len(test_eligible_idx)}) "
            f"for k={k}"
        )

    for iter_i in range(n_iterations):
        print(f"\n{'='*80}")
        print(f"Leave-{k}-out iteration {iter_i+1}/{n_iterations}")
        print(f"{'='*80}")

        # Randomly select k subjects to leave out
        test_idx = np.random.choice(test_eligible_idx, k, replace=False)
        train_idx = [i for i in range(n_subjects) if i not in test_idx]

        # Filter training set if specified
        if training_sets is not None:
            train_idx = [i for i in train_idx if dataset_names[i] in training_sets]

        if len(train_idx) == 0:
            print(f"Warning: No training data for iteration {iter_i+1}, skipping")
            continue

        X_train = X_data[train_idx]
        y_train = y_data[train_idx]
        X_test = X_data[test_idx]
        y_test = y_data[test_idx]

        test_ids_batch = [subject_ids[i] for i in test_idx]
        test_datasets_batch = [dataset_names[i] for i in test_idx]

        # Create and train model
        print(f"Training on {len(train_idx)} subjects...")
        model = model_factory()

        model.train_with_callbacks(
            train_x=X_train,
            train_y=y_train,
            initial_lr=initial_lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            fit_seed=fit_seed,
            callbacks=callbacks,
            train_verbose=verbose,
        )

        # Determine training dataset name(s)
        train_datasets = sorted(set([dataset_names[i] for i in train_idx]))
        train_dataset_name = "+".join(train_datasets)

        # Evaluate and log (both individual and batch)
        results = scorer.evaluate(
            model=model,
            train_x=X_train,
            train_y=y_train,
            test_x=X_test,
            test_y=y_test,
            test_set_names=test_datasets_batch,
            test_ids=test_ids_batch,
            train_dataset_name=train_dataset_name,
            unique_key_suffix=f"LKO_k{k}_iter_{iter_i}",
            verbose=True,
        )

        all_results.extend(results)

        print(f"Tested {k} subjects: {', '.join(test_ids_batch)}")
        avg_wake_acc = np.mean([r["wake_accuracy_train_threshold"] for r in results])
        avg_sleep_acc = np.mean([r["sleep_accuracy_train_threshold"] for r in results])
        print(f"Average wake accuracy: {avg_wake_acc:.3f}")
        print(f"Average sleep accuracy: {avg_sleep_acc:.3f}")

    print(f"\nCompleted {n_iterations} leave-{k}-out iterations")
    print(f"Total results logged: {len(all_results)}")
    return all_results
