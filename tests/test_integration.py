"""Integration tests: end-to-end train/infer/save/load cycles on tiny synthetic data.

These tests verify that the pipeline works, not that models achieve good accuracy.
Marked @pytest.mark.slow so they can be skipped with ``pytest -m "not slow"``.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pisces2.models.logistic_regression import LogisticRegression, LogisticRegressionConfig
from pisces2.models.easy_to_classify_wake import (
    EasyToClassifyWakeClassifier,
    EasyToClassifyWakeConfig,
)


def _make_tiny_data(rng, n_subjects=5, time_steps=100, n_features=2, num_classes=2):
    """Generate tiny synthetic data for integration testing."""
    X = rng.standard_normal((n_subjects, time_steps, n_features)).astype(np.float32)
    y = rng.integers(0, num_classes, size=(n_subjects, time_steps))
    return X, y


@pytest.mark.slow
class TestLogRegIntegration:
    def test_masked_epochs_do_not_shift_scaler(self):
        train_x = np.array(
            [
                [[0.0], [1.0], [100.0], [100.0]],
                [[0.0], [1.0], [100.0], [100.0]],
            ],
            dtype=np.float32,
        )
        train_y = np.array(
            [
                [0, 1, -1, -1],
                [0, 1, -1, -1],
            ]
        )

        config = LogisticRegressionConfig(
            name="logreg",
            num_classes=2,
            x_length=4,
            y_length=4,
            window=1,
        )
        model = LogisticRegression(config=config)

        model.train_with_callbacks(
            train_x=train_x,
            train_y=train_y,
            val_x=None,
            val_y=None,
            initial_lr=0.01,
            weight_decay=0.0,
            epochs=1,
            batch_size=8,
            callbacks=[],
            checkpoint_path=None,
        )

        scaler = model.pipeline.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, np.array([0.5]))

    def test_train_infer_cycle(self, rng):
        X, y = _make_tiny_data(rng, n_subjects=5, time_steps=100, n_features=2)

        config = LogisticRegressionConfig(
            name="logreg",
            num_classes=2,
            x_length=100,
            y_length=50,
            window=11,
        )
        model = LogisticRegression(config=config)
        assert not model.is_trained

        model.train_with_callbacks(
            train_x=X[:3],
            train_y=y[:3, :50],  # y_length = 50
            val_x=X[3:4],
            val_y=y[3:4, :50],
            initial_lr=0.01,
            weight_decay=0.0,
            epochs=1,
            batch_size=8,
            callbacks=[],
            checkpoint_path=None,
        )
        assert model.is_trained

        preds = model.infer(X[4:5])
        assert preds.shape[0] == 1
        assert preds.shape[1] == config.y_length
        assert preds.shape[2] == config.num_classes
        assert np.all(np.isfinite(preds))


@pytest.mark.slow
class TestETCIntegration:
    def test_train_infer_cycle(self, rng):
        time_steps = 200
        X, y = _make_tiny_data(rng, n_subjects=5, time_steps=time_steps, n_features=1)

        config = EasyToClassifyWakeConfig(
            name="etc",
            num_classes=2,
            x_length=time_steps,
            y_length=time_steps,
            kernel_width=11,
            trainable=False,
        )
        model = EasyToClassifyWakeClassifier(config=config)

        model.train_with_callbacks(
            train_x=X[:3],
            train_y=y[:3],
            val_x=X[3:4],
            val_y=y[3:4],
            initial_lr=0.01,
            weight_decay=0.0,
            epochs=2,
            batch_size=8,
            callbacks=[],
            checkpoint_path=None,
        )
        # Non-trainable ETC builds model lazily on first infer(), so
        # is_trained is False until infer is called.

        preds = model.infer(X[4:5])
        assert model.is_trained  # model is now built
        assert preds.shape[0] == 1
        assert preds.shape[-1] == config.num_classes
        assert np.all(np.isfinite(preds))


@pytest.mark.slow
class TestModelSaveLoadRoundtrip:
    def test_logreg_save_load(self, rng):
        X, y = _make_tiny_data(rng, n_subjects=5, time_steps=100, n_features=2)

        config = LogisticRegressionConfig(
            name="logreg",
            num_classes=2,
            x_length=100,
            y_length=50,
            window=11,
        )
        model = LogisticRegression(config=config)
        model.train_with_callbacks(
            train_x=X[:3],
            train_y=y[:3, :50],
            val_x=None,
            val_y=None,
            initial_lr=0.01,
            weight_decay=0.0,
            epochs=1,
            batch_size=8,
            callbacks=[],
            checkpoint_path=None,
        )

        test_input = X[4:5]
        original_preds = model.infer(test_input)

        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "model.pisces"
            model.savez(save_path)

            loaded_model = LogisticRegression.loadz(save_path)

        loaded_preds = loaded_model.infer(test_input)
        np.testing.assert_array_almost_equal(original_preds, loaded_preds)
