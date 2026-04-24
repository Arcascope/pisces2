"""Shared pytest fixtures for pisces2 tests."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Seeded random number generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_binary_data(rng):
    """Synthetic (X, y) arrays for 2-class problems.

    Returns (X, y) where X has shape (10, 200, 3) and y has shape (10, 200)
    with labels in {0, 1}.
    """
    n_subjects, time_steps, n_features = 10, 200, 3
    X = rng.standard_normal((n_subjects, time_steps, n_features)).astype(np.float32)
    y = rng.integers(0, 2, size=(n_subjects, time_steps))
    return X, y


@pytest.fixture
def synthetic_multiclass_data(rng):
    """Synthetic (X, y) arrays for 4-class problems.

    Returns (X, y) where X has shape (10, 200, 3) and y has shape (10, 200)
    with labels in {0, 1, 2, 3}.
    """
    n_subjects, time_steps, n_features = 10, 200, 3
    X = rng.standard_normal((n_subjects, time_steps, n_features)).astype(np.float32)
    y = rng.integers(0, 4, size=(n_subjects, time_steps))
    return X, y
