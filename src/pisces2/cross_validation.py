from typing import List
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


def leave_one_out(
    io_data: ModelIOBundle,
    training_sets: np.ndarray | None = None,
    testing_sets: np.ndarray | None = None,
):
    """Performs leave-one-out cross-validation on the provided ModelIOBundle.

    If specified, training data will be limited to those indices of io_data.X such that io_data.datasets is one of the training sets. Similarly, if provided, testing data will be limited to those indices of io_data.X such that io_data.datasets is one of the testing sets.

    If training_sets is None, all data in the io_data.X will be used for training, except for the currently left-out data. If testing_sets is None, each index of io_data.X will be used for testing in turn.
    """
