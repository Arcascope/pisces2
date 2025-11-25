from typing import List, Optional
from pathlib import Path
import numpy as np

import keras

import pisces2.data_sets as pds
from pisces2.model_io import ModelIOBundle


class CVModel:
    """Protocol for cross-validation compatible models.

    Models implementing this protocol can:
    - Define their own preprocessing from raw data
    - Prepare input/output bundles with caching
    - Train with custom callbacks and metrics
    """

    def train_with_callbacks(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray | None,
        val_y: np.ndarray | None,
        initial_lr: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        callbacks: List[keras.callbacks.Callback],
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ):
        raise NotImplementedError(
            "Models should define their own training loop that compiles appropriate metrics."
        )
