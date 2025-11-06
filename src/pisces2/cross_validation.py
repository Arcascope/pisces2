from typing import List, Callable
from pathlib import Path
import numpy as np
import keras


from pisces2.model_io import ModelIOBundle


def lr_adjust_and_early_stopping_callbacks(
    checkpoint_path: Path, monitor_metric: str = "loss", metric_mode: str = "min"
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
    model_factory: Callable[[], keras.Model],
    X_data: np.ndarray,
    y_data: np.ndarray,
    subject_ids: List[str],
    dataset_names: List[str],
    scorer,  # CrossValidationScorer
    training_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks: List[keras.callbacks.Callback] | None = None,
    verbose: int = 0,
):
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

    Example:
        >>> from pisces2.cv_scorer import CrossValidationScorer, ScorerConfig
        >>> from pisces2.cross_validation import leave_one_out_with_scorer
        >>>
        >>> config = ScorerConfig(num_classes=4, target_sleep_accuracy=0.95)
        >>> scorer = CrossValidationScorer("results.csv", config)
        >>>
        >>> def make_model():
        ...     model = keras.Sequential([...])
        ...     model.compile(...)
        ...     return model
        >>>
        >>> results = leave_one_out_with_scorer(
        ...     model_factory=make_model,
        ...     X_data=X,
        ...     y_data=y,
        ...     subject_ids=ids,
        ...     dataset_names=datasets,
        ...     scorer=scorer,
        ... )
    """
    n_subjects = len(X_data)
    all_results = []

    for i in range(n_subjects):
        subject_id = subject_ids[i]
        dataset_name = dataset_names[i]

        # Check if this subject should be tested
        if testing_sets is not None and dataset_name not in testing_sets:
            print(f"Skipping {subject_id} (not in testing_sets)")
            continue

        print(f"\nLeave-one-out iteration {i+1}/{n_subjects}: Testing {subject_id}")

        # Create train/test split
        test_idx = i
        train_idx = [j for j in range(n_subjects) if j != i]

        # Filter training set if specified
        if training_sets is not None:
            train_idx = [j for j in train_idx if dataset_names[j] in training_sets]

        if len(train_idx) == 0:
            print(f"Warning: No training data for {subject_id}, skipping")
            continue

        X_train = X_data[train_idx]
        y_train = y_data[train_idx]
        X_test = X_data[test_idx : test_idx + 1]  # Keep batch dimension
        y_test = y_data[test_idx : test_idx + 1]

        # Create and train model
        print(f"Training on {len(train_idx)} subjects...")
        model = model_factory()

        # Flatten training data for fit
        X_train_flat = X_train.reshape(-1, *X_train.shape[2:])
        y_train_flat = y_train.reshape(-1)

        model.fit(
            X_train_flat,
            y_train_flat,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )

        # Determine training dataset name(s)
        train_datasets = sorted(set([dataset_names[j] for j in train_idx]))
        train_dataset_name = "+".join(train_datasets)

        # Evaluate and log using scorer
        results = scorer.evaluate(
            model=model,
            train_x=X_train,
            train_y=y_train,
            test_x=X_test,
            test_y=y_test,
            test_set_names=[dataset_name],
            test_ids=[subject_id],
            train_dataset_name=train_dataset_name,
            unique_key_suffix=f"LOO_fold_{i}",
            verbose=True,
        )

        all_results.extend(results)

        print(f"Wake accuracy: {results[0]['wake_accuracy_train_threshold']:.3f}")
        print(f"Sleep accuracy: {results[0]['sleep_accuracy_train_threshold']:.3f}")

    print(f"\nCompleted {len(all_results)} leave-one-out iterations")
    return all_results


def leave_k_out_with_scorer(
    model_factory: Callable[[], keras.Model],
    X_data: np.ndarray,
    y_data: np.ndarray,
    subject_ids: List[str],
    dataset_names: List[str],
    scorer,  # CrossValidationScorer
    k: int = 5,
    n_iterations: int = 10,
    training_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks: List[keras.callbacks.Callback] | None = None,
    verbose: int = 0,
    random_seed: int | None = None,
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

    Example:
        >>> config = ScorerConfig(num_classes=3, log_batch=True)
        >>> scorer = CrossValidationScorer("lko_results.csv", config)
        >>>
        >>> results = leave_k_out_with_scorer(
        ...     model_factory=make_model,
        ...     X_data=X,
        ...     y_data=y,
        ...     subject_ids=ids,
        ...     dataset_names=datasets,
        ...     scorer=scorer,
        ...     k=5,
        ...     n_iterations=10,
        ... )
    """
    if random_seed is not None:
        np.random.seed(random_seed)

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

        # Flatten training data for fit
        X_train_flat = X_train.reshape(-1, *X_train.shape[2:])
        y_train_flat = y_train.reshape(-1)

        model.fit(
            X_train_flat,
            y_train_flat,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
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
