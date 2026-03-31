from __future__ import annotations

import os
from time import time
from typing import List, Callable, Dict, Any, TYPE_CHECKING
from pathlib import Path
import numpy as np
import keras

from sklearn.model_selection import KFold


from pisces2.cv_scorer import CrossValidationScorer
from pisces2.model_io import ModelIOBundle
from pisces2.models import CVModel
import pisces2.constants as constants

if TYPE_CHECKING:
    from pisces2.live_plotting import LiveCVPlotter
    from pisces2.scoring import MetricCSVLogger


def print_timing_report(timings: List[float], tag: str = ""):
    if len(timings) == 0:
        print("Timings: Empty list!")
    mean = np.mean(timings)
    stdev = 0.0
    if len(timings) > 1:
        stdev = np.std(timings)
    print(f"{tag} > LAST: {timings[-1]:0.3f} seconds")
    print(f"{tag} > MEAN: {mean:0.3f}±{stdev:0.3f} seconds")


def lr_scheduler_callback(
    monitor_metric: str = "val_loss",
    metric_mode: str = "min",
    initial_patience: int = 10,
    reduce_every: int = 10,
    natural_decay_rate: float = -0.2,
) -> List[keras.callbacks.Callback]:
    """Exponential decay on LR on fixed epoch schedule, after initial patience."""

    def scheduler(epoch: int, lr: float) -> float:
        # if initial period is over, and epoch is divisible by step frequency,
        # scale `lr` by `e^(lnr)` where `lnr` = natural decay rate
        if (epoch >= initial_patience) and (epoch % reduce_every == 0):
            return lr * np.exp(natural_decay_rate)
        return lr

    # callbacks = [ keras.callbacks.LearningRateScheduler(scheduler, verbose=0)]
    callbacks = [ 
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.8,
            patience=reduce_every,
            min_lr=1e-6,
            verbose=0,
            mode=metric_mode,
        ),
    ]

    return callbacks


def lr_adjust_and_early_stopping_callbacks(
    checkpoint_path: Path,
    monitor_metric: str = "val_loss",
    metric_mode: str = "min",
    early_stopping_patience: int = 75,
    reduce_lr_patience: int = 15,
) -> List[keras.callbacks.Callback]:
    """Provides callbacks that stop early once `monitor_metric` fails to improve (as defined by `metric_mode`), and adjust learning rate on the same improvement but with a different patience.

    NOTE! This can give inconsistent behavior, eg early stopping before the model is trained sufficiently if the validation set takes longer to grok.
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=early_stopping_patience,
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
            patience=reduce_lr_patience,
            min_lr=1e-6,
            verbose=0,
            mode=metric_mode,
        ),
    ]

    return callbacks

def run_single_with_evaluation(
    io_bundle: ModelIOBundle,
    train_idx,
    test_idx,
    val_idx,
    fit_seed: int,
    model_factory,
    callbacks_factory,
    checkpoint_path_factory,
    unique_run_id,
    initial_lr,
    weight_decay,
    epochs,
    batch_size,
    scorer,
    training_times: list = [],
    verbose: bool = False
):
    X_data = io_bundle.X
    y_data = io_bundle.y
    X_train = X_data.copy()[train_idx]
    y_train = y_data.copy()[train_idx]
    X_test = X_data.copy()[test_idx]
    y_test = y_data.copy()[test_idx]
    X_val = X_data.copy()[val_idx]
    y_val = y_data.copy()[val_idx]

    print(f"Training on {len(train_idx)} subjects...")
    model = model_factory()
    callbacks = (
        callbacks_factory(unique_run_id)
        if callbacks_factory is not None
        else []
    )
    checkpoint_path = (
        checkpoint_path_factory(unique_run_id)
        if checkpoint_path_factory is not None
        else None
    )
    pisces_path = None
    if checkpoint_path is not None:
        pisces_path = checkpoint_path.with_suffix(".pisces")

    if pisces_path is not None and pisces_path.exists():
        print(f"Loading trained model at {pisces_path}!")
        model.loadz(pisces_path)
    else:
        train_start = time()
        history = model.train_with_callbacks(
            train_x=X_train,
            train_y=y_train,
            val_x=X_val,
            val_y=y_val,
            initial_lr=initial_lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            checkpoint_path=checkpoint_path,
            train_verbose=verbose,
            fit_seed=fit_seed,
        )
        if hasattr(scorer, "plotter") and scorer.plotter is not None and history is not None:
            try:
                scorer.plotter.plot_training_history(history, save_name=unique_run_id)
            except Exception as e:
                print(f"Warning: Failed to plot training history: {e}")
        if pisces_path is not None:
            model.savez(pisces_path)
        train_end = time()

        training_times.append(train_end - train_start)
        print_timing_report(training_times, "TRAINING")

    results = scorer.evaluate(
        model=model,
        val_x=X_val,
        val_y=y_val,
        test_x=X_test,
        test_y=y_test,
        test_set_names=io_bundle.datasets[test_idx].tolist(),
        test_ids=io_bundle.subject_ids[test_idx].tolist(),
        # train_dataset_name=train_dataset_name,
        # unique_key_suffix=unique_key_suffix,
        verbose=True,
    )


def run_single_loo_fold(
    i: int,
    training_data: ModelIOBundle,
    validation_data: ModelIOBundle | None,
    scorer: CrossValidationScorer,
    model_factory: Callable[[], CVModel],
    training_sets: List[str] | None,
    testing_sets: List[str] | None,
    initial_lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None,
    checkpoint_path_factory: Callable[[str], Path] | None,
    verbose: int,
    allow_cache: bool,
    fit_seed: int,
    cached_models: dict,
    training_times: list,
    loop_iter_times: list,
) -> list | None:
    """Run a single LOO fold iteration.

    Returns list of results if the fold was run, None if skipped.
    Mutates cached_models, training_times, and loop_iter_times in place.
    """
    loop_start = time()
    X_data = training_data.X
    y_data = training_data.y
    n_subjects = len(X_data)

    subject_ids = training_data.subject_ids
    dataset_names = training_data.datasets
    subject_id = subject_ids[i]
    data_set_i = dataset_names[i]

    X_val = None if validation_data is None else validation_data.X
    y_val = None if validation_data is None else validation_data.y

    id_str = f"{subject_id} ({data_set_i})"
    if testing_sets is not None and data_set_i not in testing_sets:
        print(f"Skipping {id_str} (not in testing_sets)")
        return None
    print(f"\nLeave-one-out iteration {i+1}/{n_subjects}: Testing {id_str}")
    fold_0_padded = str(i).zfill(3)
    unique_run_id = (
        f"LOO_{data_set_i}_{subject_id}_fold_{fold_0_padded}_seed_{fit_seed}"
    )
    unique_key_suffix = unique_run_id
    pretty_test_set = constants.SET_NAMES_PRETTY.get(data_set_i, data_set_i)

    if scorer.has_split_records(
        dataset_name=pretty_test_set,
        subject_id=subject_id,
        unique_suffix=unique_key_suffix,
    ):
        print(f"Records found for this split. Skipping!")
        return None

    # Create train/test split
    test_idx = i
    train_idx = [j for j in range(n_subjects) if j != i]

    if training_sets is not None:
        train_idx = [j for j in train_idx if dataset_names[j] in training_sets]
        train_idx = [j for j in train_idx if subject_ids[j] != subject_id]

    if len(train_idx) == 0:
        print(f"Warning: No training data for {subject_id}, skipping")
        return None

    X_train = X_data.copy()[train_idx]
    y_train = y_data.copy()[train_idx]
    X_test = X_data.copy()[test_idx : test_idx + 1]
    y_test = y_data.copy()[test_idx : test_idx + 1]

    train_datasets = sorted(set([dataset_names[j] for j in train_idx]))
    train_datasets_pretty = [
        constants.SET_NAMES_PRETTY.get(s, s) for s in train_datasets
    ]
    train_dataset_name = "+".join(train_datasets_pretty)

    test_dataset_not_in_training = training_sets and data_set_i not in np.unique(
        training_sets
    )
    cache_key = (train_dataset_name, fit_seed)

    model: CVModel
    if (
        allow_cache
        and test_dataset_not_in_training
        and (cache_key in cached_models)
    ):
        print(f"Using cached model for training dataset {data_set_i} (seed {fit_seed})")
        model = cached_models[cache_key]
    else:
        print(f"Training on {len(train_idx)} subjects...")
        model = model_factory()
        callbacks = (
            callbacks_factory(unique_run_id)
            if callbacks_factory is not None
            else []
        )
        checkpoint_path = (
            checkpoint_path_factory(unique_run_id)
            if checkpoint_path_factory is not None
            else None
        )
        pisces_path = None
        if checkpoint_path is not None:
            pisces_path = checkpoint_path.with_suffix(".pisces")

        if pisces_path is not None and pisces_path.exists():
            print(f"Loading trained model at {pisces_path}!")
            model.loadz(pisces_path)
        else:
            train_start = time()
            history = model.train_with_callbacks(
                train_x=X_train,
                train_y=y_train,
                val_x=X_val,
                val_y=y_val,
                initial_lr=initial_lr,
                weight_decay=weight_decay,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                checkpoint_path=checkpoint_path,
                train_verbose=verbose,
                fit_seed=fit_seed,
            )
            if hasattr(scorer, "plotter") and scorer.plotter is not None and history is not None:
                try:
                    scorer.plotter.plot_training_history(history, save_name=unique_run_id)
                except Exception as e:
                    print(f"Warning: Failed to plot training history: {e}")
            if pisces_path is not None:
                model.savez(pisces_path)
            train_end = time()

            training_times.append(train_end - train_start)
            print_timing_report(training_times, "TRAINING")

        if allow_cache and test_dataset_not_in_training:
            print(
                "Caching trained model for later test subjects from disjoint data set."
            )
            cached_models[cache_key] = model

    results = scorer.evaluate(
        model=model,
        val_x=X_val,
        val_y=y_val,
        test_x=X_test,
        test_y=y_test,
        test_set_names=[pretty_test_set],
        test_ids=[subject_id],
        train_dataset_name=train_dataset_name,
        unique_key_suffix=unique_key_suffix,
        verbose=True,
    )

    print(f"Wake accuracy: {results[0]['wake_accuracy_val_threshold']:.3f}")
    print(f"Sleep accuracy: {results[0]['sleep_accuracy_val_threshold']:.3f}")
    loop_end = time()
    loop_iter_times.append(loop_end - loop_start)
    print_timing_report(loop_iter_times, "LOOP")

    return results


def leave_one_out_with_scorer(
    model_factory: Callable[[], CVModel],
    io_bundle: ModelIOBundle,
    scorer: CrossValidationScorer,
    training_sets: List[str] | None = None,
    validation_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    initial_lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None = None,
    checkpoint_path_factory: Callable[[str], Path] | None = None,
    verbose: int = 0,
    allow_cache: bool = True,
    fit_seed: int | None = None,
    shard_residue: int | None = None,
    shard_mod: int | None = None,
) -> CrossValidationScorer:
    """Leave-one-out cross-validation with CrossValidationScorer integration.

    This is a convenience function that demonstrates how to integrate
    CrossValidationScorer into a leave-one-out cross-validation loop.

    Args:
        model_factory: Function that creates a fresh compiled model
        io_bundle: IO Bundle object holding model inputs and ground truth, and metadata.
        scorer: CrossValidationScorer instance for evaluation and logging
        training_sets: Optional list of datasets to use for training
        validation_sets: Optional list of datasets to use for validation. If given, this is used to choose the sleep-wake threshold.
        testing_sets: Optional list of datasets to use for testing
        epochs: Number of training epochs
        batch_size: Training batch size
        callbacks: Optional Keras callbacks for training
        verbose: Keras fit verbosity level

    Returns:
        List of all evaluation results

    """
    if fit_seed is None:
        fit_seed = int(time())
    all_results = []

    # Sort the bundle itself so downstream masking/indexing stays aligned.
    sort_key = np.lexsort((io_bundle.subject_ids, io_bundle.datasets))
    io_bundle = io_bundle[sort_key]

    X_data = io_bundle.X
    y_data = io_bundle.y
    subject_ids = io_bundle.subject_ids
    dataset_names = io_bundle.datasets

    X_val = None
    y_val = None

    if validation_sets:
        val_select = np.isin(dataset_names, validation_sets)
        X_val = X_data[val_select]
        y_val = y_data[val_select]
        X_data = X_data[~val_select]
        y_data = y_data[~val_select]
        dataset_names = dataset_names[~val_select]
        subject_ids = subject_ids[~val_select]

    # Optimization: Cache models for test datasets not in training sets
    cached_models = {}  # key: (train_data_set, fit_seed), value: trained_model
    n_subjects = len(X_data)
    training_times = []
    loop_iter_times = []
    for i in range(n_subjects):
        if shard_mod is not None and shard_residue is not None:
            if i % shard_mod != shard_residue:
                continue
        fold_results = run_single_loo_fold(
            i=i,
            training_data=io_bundle[~val_select],
            validation_data=io_bundle[val_select],
            scorer=scorer,
            model_factory=model_factory,
            training_sets=training_sets,
            testing_sets=testing_sets,
            initial_lr=initial_lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            callbacks_factory=callbacks_factory,
            checkpoint_path_factory=checkpoint_path_factory,
            verbose=verbose,
            allow_cache=allow_cache,
            fit_seed=fit_seed,
            cached_models=cached_models,
            training_times=training_times,
            loop_iter_times=loop_iter_times,
        )
        if fold_results is not None:
            all_results.extend(fold_results)

    print(f"\nCompleted {len(all_results)} leave-one-out iterations")
    return scorer

def k_fold_with_scorer(
    k: int,
    model_factory: Callable[[], CVModel],
    io_bundle: ModelIOBundle,
    scorer: CrossValidationScorer,
    training_sets: List[str] | None = None,
    validation_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    initial_lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None = None,
    checkpoint_path_factory: Callable[[str], Path] | None = None,
    verbose: int = 0,
    allow_cache: bool = True,
    fit_seed: int | None = None,
    shard_residue: int | None = None,
    shard_mod: int | None = None,
) -> CrossValidationScorer:
    """K-fold cross-validation with CrossValidationScorer integration.

    Splits subjects into k folds. For each fold, trains one model on the
    training subjects and evaluates on all test subjects in that fold.
    This gives k training runs total (vs n_subjects for LOO), so it is much
    faster for large datasets.

    Args:
        k: Number of folds (e.g. 3 for 3-fold CV).
        model_factory: Zero-argument callable returning a fresh CVModel.
        io_bundle: Input/output bundle with features, labels, and metadata.
        scorer: CrossValidationScorer for evaluation and CSV logging.
        training_sets: Dataset names to include in training splits.
        validation_sets: Dataset names used only for threshold selection.
        testing_sets: Dataset names to evaluate (others are skipped).
        fit_seed: Random seed; controls fold assignment and training.

    Returns:
        The scorer after all folds have been evaluated.
    """
    if fit_seed is None:
        fit_seed = int(time())

    # Sort the bundle itself so downstream masking/indexing stays aligned.
    sort_key = np.lexsort((io_bundle.subject_ids, io_bundle.datasets))
    io_bundle = io_bundle[sort_key]

    X_data = io_bundle.X
    y_data = io_bundle.y
    subject_ids = io_bundle.subject_ids
    dataset_names = io_bundle.datasets

    # Carve out validation subjects (used only for threshold selection)
    X_val = None
    y_val = None
    if validation_sets:
        val_select = np.isin(dataset_names, validation_sets)
        X_val = X_data[val_select]
        y_val = y_data[val_select]
        X_data = X_data[~val_select]
        y_data = y_data[~val_select]
        dataset_names = dataset_names[~val_select]
        subject_ids = subject_ids[~val_select]

    n_subjects = len(X_data)
    training_times = []

    folder = KFold(n_splits=k, shuffle=True, random_state=fit_seed)
    for fold_idx, (train_indices, test_indices) in enumerate(folder.split(range(n_subjects))):
        if shard_mod is not None and shard_residue is not None:
            if fold_idx % shard_mod != shard_residue:
                continue

        # Filter test subjects to testing_sets if specified
        if testing_sets is not None:
            test_indices = np.array([i for i in test_indices
                                     if dataset_names[i] in testing_sets])
        if len(test_indices) == 0:
            print(f"K-Fold {fold_idx+1}/{k}: No test subjects in testing_sets, skipping")
            continue

        # Filter train subjects to training_sets if specified
        effective_train_indices = train_indices
        if training_sets is not None:
            effective_train_indices = np.array([i for i in train_indices
                                                if dataset_names[i] in training_sets])
        if len(effective_train_indices) == 0:
            print(f"K-Fold {fold_idx+1}/{k}: No training subjects in training_sets, skipping")
            continue

        fold_id = f"KFOLD{k}_fold{fold_idx}_seed{fit_seed}"
        X_train = X_data[effective_train_indices]
        y_train = y_data[effective_train_indices]
        X_test = X_data[test_indices]
        y_test = y_data[test_indices]
        pretty_test_names = [
            constants.SET_NAMES_PRETTY.get(dataset_names[i], dataset_names[i])
            for i in test_indices
        ]
        test_subject_ids = subject_ids[test_indices].tolist()

        print(f"\nK-Fold {fold_idx+1}/{k}: "
              f"train={len(effective_train_indices)} subjects, "
              f"test={len(test_indices)} subjects")

        # Train (or load from checkpoint)
        model = model_factory()
        callbacks = callbacks_factory(fold_id) if callbacks_factory is not None else []
        checkpoint_path = (
            checkpoint_path_factory(fold_id) if checkpoint_path_factory is not None else None
        )
        pisces_path = checkpoint_path.with_suffix(".pisces") if checkpoint_path is not None else None

        if pisces_path is not None and pisces_path.exists():
            print(f"Loading trained model at {pisces_path}!")
            model.loadz(pisces_path)
        else:
            train_start = time()
            history = model.train_with_callbacks(
                train_x=X_train,
                train_y=y_train,
                val_x=X_val,
                val_y=y_val,
                initial_lr=initial_lr,
                weight_decay=weight_decay,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                checkpoint_path=checkpoint_path,
                train_verbose=verbose,
                fit_seed=fit_seed,
            )
            if hasattr(scorer, "plotter") and scorer.plotter is not None and history is not None:
                try:
                    scorer.plotter.plot_training_history(history, save_name=fold_id)
                except Exception as e:
                    print(f"Warning: Failed to plot training history: {e}")
            if pisces_path is not None:
                model.savez(pisces_path)
            training_times.append(time() - train_start)
            print_timing_report(training_times, "TRAINING")

        # Evaluate all test subjects in this fold
        scorer.evaluate(
            model=model,
            val_x=X_val,
            val_y=y_val,
            test_x=X_test,
            test_y=y_test,
            test_set_names=pretty_test_names,
            test_ids=test_subject_ids,
            verbose=verbose > 0,
        )

    print(f"\nCompleted {k}-fold cross-validation")
    return scorer


def leave_one_out_x_channels(
    model_factory: Callable[[], CVModel],
    X_data: np.ndarray,
    y_data: np.ndarray,
    subject_ids: List[str],
    dataset_names: List[str],
    scorer: CrossValidationScorer,
    training_channels: List[int] = [0],
    training_sets: List[str] | None = None,
    validation_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    initial_lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None = None,
    verbose: int = 0,
    allow_cache: bool = False,
    fit_seed: int | None = None,
):
    """LOOX: Leave-one-out cross validation that enables scoring on a variety of 'versions' of a test subject.

    LOO splits are done on axis 0 of the X_data. For each split, train on the provided channels treated as separate training examples. Then, evaluate the left-out subject channel by channel and report accuracy metrics per channel.
    """
    all_results = []

    subject_ids = np.array(subject_ids)
    dataset_names = np.array(dataset_names)

    # sort by subject ID, then data set name.
    sort_key = np.lexsort((dataset_names, subject_ids))

    subject_ids = subject_ids[sort_key]
    dataset_names = dataset_names[sort_key]
    X_data = X_data[sort_key]
    y_data = y_data[sort_key]

    X_val = None
    y_val = None

    if validation_sets:
        val_select = np.isin(dataset_names, validation_sets)
        X_val = X_data[val_select]
        y_val = y_data[val_select]
        X_data = X_data[~val_select]
        y_data = y_data[~val_select]
        dataset_names = dataset_names[~val_select]
        subject_ids = subject_ids[~val_select]

    # Optimization: Cache models for test datasets not in training sets
    cached_models = {}  # key: (test_dataset, fit_seed), value: trained_model
    n_subjects = len(X_data)
    for i in range(n_subjects):
        subject_id = subject_ids[i]
        data_set_i = dataset_names[i]

        # Check if this subject should be tested
        id_str = f"{subject_id} ({data_set_i})"
        if testing_sets is not None and data_set_i not in testing_sets:
            print(f"Skipping {id_str} (not in testing_sets)")
            continue
        print(f"\nLeave-one-out iteration {i+1}/{n_subjects}: Testing {id_str}")
        fold_0_padded = str(i).zfill(3)
        unique_run_id = f"LOO_{data_set_i}_{subject_id}_fold_{fold_0_padded}"
        unique_key_suffix = f"LOO_fold_{fold_0_padded}"
        pretty_test_set = constants.SET_NAMES_PRETTY.get(data_set_i, data_set_i)

        if scorer.has_split_records(
            dataset_name=pretty_test_set,
            subject_id=subject_id,
            unique_suffix=unique_key_suffix,
        ):
            print(f"Records found for this split. Skipping!")
            continue

        # Create train/test split
        test_idx = i
        train_idx = [j for j in range(n_subjects) if j != i]

        # Filter training set if specified
        if training_sets is not None:
            train_idx = [j for j in train_idx if dataset_names[j] in training_sets]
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

        test_dataset_not_in_training = training_sets and data_set_i not in np.unique(
            training_sets
        )
        cache_key = (data_set_i, fit_seed)

        # Use cached model if available, otherwise train once for this dataset
        model: CVModel
        if (
            allow_cache
            and test_dataset_not_in_training
            and (cache_key in cached_models)
        ):
            print(f"Using cached model for dataset {data_set_i} (seed {fit_seed})")
            model = cached_models[cache_key]
        else:
            # Create and train model
            print(f"Training on {len(train_idx)} subjects...")
            model = model_factory()
            callbacks = (
                callbacks_factory(unique_run_id)
                if callbacks_factory is not None
                else []
            )
            X_train = X_train[..., training_channels]
            X_train = X_train.reshape(-1, X_train.shape[1:-1])
            if len(training_channels) > 1:
                y_train = np.repeat(y_train, len(training_channels), axis=0)
            model.train_with_callbacks(
                train_x=X_train,
                train_y=y_train,
                val_x=X_val,
                val_y=y_val,
                initial_lr=initial_lr,
                weight_decay=weight_decay,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                train_verbose=verbose,
                fit_seed=fit_seed,
            )

            if allow_cache and test_dataset_not_in_training:
                print(
                    "Caching trained model for later test subjects from disjoing data set."
                )
                cached_models[cache_key] = model

        # Evaluate and log using scorer
        results = scorer.evaluate(
            model=model,
            val_x=X_val,
            val_y=y_val,
            test_x=X_test,
            test_y=y_test,
            test_set_names=[pretty_test_set],
            test_ids=[subject_id],
            train_dataset_name=train_dataset_name,
            unique_key_suffix=unique_key_suffix,
            verbose=True,
        )

        all_results.extend(results)

        print(f"Wake accuracy: {results[0]['wake_accuracy_val_threshold']:.3f}")
        print(f"Sleep accuracy: {results[0]['sleep_accuracy_val_threshold']:.3f}")

    print(f"\nCompleted {len(all_results)} leave-one-out iterations")
    return scorer


# ---------------------------------------------------------------------------
# MetricCSVLogger-compatible CV loops
# ---------------------------------------------------------------------------


def _infer_probabilities(model: CVModel, x: np.ndarray) -> np.ndarray:
    """Run model inference and return class probabilities as a numpy array.

    Handles the logit-vs-probability distinction automatically.
    """
    import tensorflow as tf
    from pisces2.utils import to_numpy

    raw = model.infer(x)
    if model.returns_logits():
        return to_numpy(tf.nn.softmax(raw, axis=-1))
    return np.asarray(raw)


def leave_one_out_with_logger(
    model_factory: Callable[[], CVModel],
    io_bundle: ModelIOBundle,
    logger: MetricCSVLogger,
    training_sets: List[str] | None = None,
    validation_sets: List[str] | None = None,
    testing_sets: List[str] | None = None,
    initial_lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 32,
    callbacks_factory: Callable[[str], List[keras.callbacks.Callback]] | None = None,
    checkpoint_path_factory: Callable[[str], Path] | None = None,
    verbose: int = 0,
    allow_cache: bool = True,
    fit_seed: int | None = None,
    shard_residue: int | None = None,
    shard_mod: int | None = None,
    extra: Dict[str, Any] | None = None,
    plotter: LiveCVPlotter | None = None,
    psg_dt_minutes: float = 0.5,
) -> MetricCSVLogger:
    """Leave-one-out cross-validation using a MetricCSVLogger for evaluation.

    Unlike ``leave_one_out_with_scorer``, this function performs model
    inference itself and passes pre-computed (y_true, y_pred_proba) to
    ``logger.evaluate()``, decoupling the CV loop from any specific
    metric implementation.

    Args:
        model_factory: Creates a fresh compiled model.
        io_bundle: Data bundle with X, y, subject_ids, datasets.
        logger: MetricCSVLogger instance for evaluation and logging.
        training_sets: Datasets used for training.
        validation_sets: Datasets used for validation (held out from LOO).
        testing_sets: Datasets whose subjects are evaluated.
        initial_lr: Learning rate.
        weight_decay: Weight decay.
        epochs: Training epochs.
        batch_size: Batch size.
        callbacks_factory: Produces Keras callbacks given a split ID.
        checkpoint_path_factory: Produces a checkpoint path given a split ID.
        verbose: Keras fit verbosity.
        allow_cache: Cache trained models for disjoint test sets.
        fit_seed: Random seed for reproducibility.
        shard_residue: For distributed runs — process only subjects where
            i % shard_mod == shard_residue.
        shard_mod: Modulus for sharding.
        extra: Extra data forwarded to logger.evaluate() for each subject.
        plotter: Optional LiveCVPlotter for generating debug plots each split.
        psg_dt_minutes: PSG epoch length in minutes (for debug plot x-axis).

    Returns:
        The logger (for convenience / chaining).
    """
    if fit_seed is None:
        fit_seed = int(time())
    extra = extra or {}

    sort_key = np.lexsort((io_bundle.subject_ids, io_bundle.datasets))
    io_bundle = io_bundle[sort_key]

    X_data = io_bundle.X
    y_data = io_bundle.y
    subject_ids = io_bundle.subject_ids
    dataset_names = io_bundle.datasets

    X_val, y_val = None, None
    if validation_sets:
        val_select = np.isin(dataset_names, validation_sets)
        X_val = X_data[val_select]
        y_val = y_data[val_select]
        X_data = X_data[~val_select]
        y_data = y_data[~val_select]
        dataset_names = dataset_names[~val_select]
        subject_ids = subject_ids[~val_select]

    cached_models: dict = {}
    n_subjects = len(X_data)
    training_times: List[float] = []
    loop_iter_times: List[float] = []
    n_evaluated = 0

    for i in range(n_subjects):
        if shard_mod is not None and shard_residue is not None:
            if i % shard_mod != shard_residue:
                continue

        loop_start = time()
        subject_id = subject_ids[i]
        data_set_i = dataset_names[i]
        id_str = f"{subject_id} ({data_set_i})"
        pretty_test_set = constants.SET_NAMES_PRETTY.get(data_set_i, data_set_i)

        if testing_sets is not None and data_set_i not in testing_sets:
            if verbose:
                print(f"Skipping {id_str} (not in testing_sets)")
            continue

        print(f"\nLOO {i + 1}/{n_subjects}: Testing {id_str}")
        fold_0_padded = str(i).zfill(3)
        unique_run_id = (
            f"LOO_{data_set_i}_{subject_id}_fold_{fold_0_padded}_seed_{fit_seed}"
        )

        # --- train / test split ---
        train_idx = [j for j in range(n_subjects) if j != i]
        if training_sets is not None:
            train_idx = [j for j in train_idx if dataset_names[j] in training_sets]
            train_idx = [j for j in train_idx if subject_ids[j] != subject_id]

        if len(train_idx) == 0:
            print(f"Warning: No training data for {subject_id}, skipping")
            continue

        X_train = X_data[train_idx]
        y_train = y_data[train_idx]
        X_test = X_data[i : i + 1]
        y_test = y_data[i : i + 1]

        train_datasets = sorted({dataset_names[j] for j in train_idx})
        train_datasets_pretty = [
            constants.SET_NAMES_PRETTY.get(s, s) for s in train_datasets
        ]
        train_dataset_name = "+".join(train_datasets_pretty)

        test_dataset_not_in_training = (
            training_sets and data_set_i not in np.unique(training_sets)
        )
        cache_key = (train_dataset_name, fit_seed)

        # --- train or reuse model ---
        model: CVModel
        if allow_cache and test_dataset_not_in_training and cache_key in cached_models:
            print(f"Using cached model for {data_set_i} (seed {fit_seed})")
            model = cached_models[cache_key]
        else:
            print(f"Training on {len(train_idx)} subjects...")
            model = model_factory()
            callbacks = (
                callbacks_factory(unique_run_id)
                if callbacks_factory is not None
                else []
            )
            checkpoint_path = (
                checkpoint_path_factory(unique_run_id)
                if checkpoint_path_factory is not None
                else None
            )
            pisces_path = None
            if checkpoint_path is not None:
                pisces_path = checkpoint_path.with_suffix(".pisces")

            if pisces_path is not None and pisces_path.exists():
                print(f"Loading trained model at {pisces_path}!")
                model.loadz(pisces_path)
            else:
                train_start = time()
                model.train_with_callbacks(
                    train_x=X_train,
                    train_y=y_train,
                    val_x=X_val,
                    val_y=y_val,
                    initial_lr=initial_lr,
                    weight_decay=weight_decay,
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=callbacks,
                    checkpoint_path=checkpoint_path,
                    train_verbose=verbose,
                    fit_seed=fit_seed,
                )
                if pisces_path is not None:
                    model.savez(pisces_path)
                training_times.append(time() - train_start)
                print_timing_report(training_times, "TRAINING")

            if allow_cache and test_dataset_not_in_training:
                cached_models[cache_key] = model

        # --- inference ---
        y_pred_proba = _infer_probabilities(model, X_test)

        # Flatten batch dim: (1, T, C) → (T, C) and (1, T) → (T,)
        y_true_subj = y_test[0]
        y_pred_proba_subj = y_pred_proba[0]

        # --- evaluate & log ---
        identity = {
            "subject_id": subject_id,
            "dataset": pretty_test_set,
            "train_dataset": train_dataset_name,
            "fold": unique_run_id,
        }
        # Only include identity keys that are in the logger's identity_columns
        identity = {
            k: v for k, v in identity.items()
            if k in logger._identity_columns
        }

        row = logger.evaluate(
            y_true=y_true_subj,
            y_pred_proba=y_pred_proba_subj,
            identity=identity,
            extra=extra,
        )

        if checkpoint_path is not None:
            checkpoint_parent = checkpoint_path.parent
            o_path = checkpoint_parent / "model_outputs"
            os.makedirs(o_path, exist_ok=True)
            np.savetxt(o_path / f"{identity}_predictions.csv", y_pred_proba_subj, delimiter=",")
            np.savetxt(o_path / f"{identity}_labels.csv", y_true_subj, delimiter=",")

        if plotter is not None:
            num_classes = y_pred_proba_subj.shape[-1]
            class_info_map = {
                2: {0: "Wake", 1: "Sleep"},
                3: {0: "Wake", 1: "NREM", 2: "REM"},
                4: {0: "Wake", 1: "Light", 2: "Deep", 3: "REM"},
            }
            try:
                plotter.debug_plot(
                    subject_id=subject_id,
                    dataset_name=pretty_test_set,
                    num_classes=num_classes,
                    class_info=class_info_map.get(num_classes, {i: str(i) for i in range(num_classes)}),
                    y_true_subj=y_true_subj,
                    y_pred_proba_subj=y_pred_proba_subj,
                    test_x=X_test,
                    test_x_idx=0,
                    unique_key_suffix=unique_run_id,
                    output_dir=Path(logger.filepath).parent if logger.filepath else plotter.output_dir,
                    row_data=row,
                    psg_dt_minutes=psg_dt_minutes,
                )
            except Exception as e:
                print(f"Warning: Failed to generate debug plot: {e}")
                raise e

        n_evaluated += 1
        loop_iter_times.append(time() - loop_start)
        print_timing_report(loop_iter_times, "LOOP")

    print(f"\nCompleted {n_evaluated} leave-one-out iterations")
    return logger
