"""
Test that SpectralUNetTransformerModel (TruNet) survives a savez/loadz round-trip
without producing garbage outputs.

The test builds a synthetic dataset with a learnable structure:
  - 4 distinct pure-cosine frequencies are chosen at random (integers).
  - Each 1,500,000-sample series is built by concatenating long blocks, each
    block using one of the four frequencies for (random_int_in_10..300) * 50
    samples.
  - The spectrogram is computed with NFFT=1500, NOVERLAP=0, producing
    (1000, F) per series.
  - Labels are the dominant frequency *index* (0..3) in each FFT window.
  - 100 such series are generated; 80 train / 20 test.

After training for a small number of epochs, the model is saved with .savez(),
reloaded with .loadz(), and run on both splits.  The outputs must match the
pre-save outputs to within a tight numerical tolerance.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pisces2.models.spectral_unet_transformer import (
    SpectralUNetTransformerConfig,
    SpectralUNetTransformerModel,
)


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

_TOTAL_SAMPLES = 1_500_000
_NFFT = 1500
_N_EPOCHS = _TOTAL_SAMPLES // _NFFT          # 1000 windows per series
_FS = 50.0                                   # Hz (one sample per "tick")
_N_SERIES = 100
_TRAIN_N = 80
_SEED = 42


def _make_cosine_series(rng: np.random.Generator, freqs: np.ndarray) -> np.ndarray:
    """Build a 1,500,000-sample cosine series composed of long frequency blocks.

    Args:
        rng: NumPy random generator.
        freqs: 1-D array of 4 integer frequencies (Hz).

    Returns:
        1-D float32 array of length 1,500,000.
    """
    series = np.empty(_TOTAL_SAMPLES, dtype=np.float32)
    t = np.arange(_NFFT, dtype=np.float64)   # reusable time index per window
    pos = 0
    freq_idx = 0   # walk through frequencies round-robin-ish, random lengths
    while pos < _TOTAL_SAMPLES:
        # Block length: random multiple of 50 in [10*50, 300*50]
        n_windows = int(rng.integers(10, 301))
        block_len = n_windows * _NFFT
        block_len = min(block_len, _TOTAL_SAMPLES - pos)

        # Choose a frequency index (cycle through randomly)
        freq_idx = int(rng.integers(0, 4))
        f = freqs[freq_idx]
        # Build the block sample-by-sample
        t_block = np.arange(block_len, dtype=np.float64)
        series[pos : pos + block_len] = np.cos(
            2.0 * np.pi * f * t_block / _FS
        ).astype(np.float32)
        pos += block_len

    return series


def _series_to_spectrogram(series: np.ndarray) -> np.ndarray:
    """Compute magnitude spectrogram with NFFT=1500, NOVERLAP=0.

    Returns array of shape (1000, NFFT//2 + 1) = (1000, 751).
    """
    n_windows = _TOTAL_SAMPLES // _NFFT   # 1000
    windows = series[: n_windows * _NFFT].reshape(n_windows, _NFFT)
    # Real FFT: output shape (n_windows, NFFT//2 + 1)
    spec = np.abs(np.fft.rfft(windows, axis=1)).astype(np.float32)
    return spec


def _make_labels(series: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Assign each FFT window the index of the dominant frequency.

    For a pure cosine window, the dominant frequency *is* the cosine
    frequency — we find the closest freq in *freqs*.

    Returns int32 array of shape (1000,).
    """
    n_windows = _TOTAL_SAMPLES // _NFFT
    windows = series[: n_windows * _NFFT].reshape(n_windows, _NFFT)
    fft_mag = np.abs(np.fft.rfft(windows, axis=1))   # (1000, 751)

    # Frequency axis (Hz)
    freq_axis = np.fft.rfftfreq(_NFFT, d=1.0 / _FS)  # length 751

    labels = np.empty(n_windows, dtype=np.int32)
    for i in range(n_windows):
        dominant_hz = freq_axis[np.argmax(fft_mag[i])]
        # Assign to the nearest known frequency
        labels[i] = int(np.argmin(np.abs(freqs - dominant_hz)))

    return labels


def _make_dataset(seed: int = _SEED):
    """Return (X, y) with shapes (100, 1000, 751) and (100, 1000)."""
    rng = np.random.default_rng(seed)
    # Choose 4 distinct integer frequencies well-separated from DC/Nyquist
    while True:
        freqs = rng.integers(2, 20, size=4)
        if len(set(freqs.tolist())) == 4:
            break

    X_list, y_list = [], []
    for _ in range(_N_SERIES):
        series = _make_cosine_series(rng, freqs)
        spec = _series_to_spectrogram(series)
        labels = _make_labels(series, freqs)
        X_list.append(spec)
        y_list.append(labels)

    X = np.stack(X_list, axis=0)   # (100, 1000, 751)
    y = np.stack(y_list, axis=0)   # (100, 1000)
    return X, y


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dataset():
    return _make_dataset(_SEED)


@pytest.fixture(scope="module")
def train_test_split(dataset):
    X, y = dataset
    return X[:_TRAIN_N], y[:_TRAIN_N], X[_TRAIN_N:], y[_TRAIN_N:]


@pytest.fixture(scope="module")
def trained_model_and_outputs(train_test_split):
    """Train a small TruNet for a handful of epochs and return model + outputs."""
    X_train, y_train, X_test, y_test = train_test_split

    _, _, F = X_train.shape

    cfg = SpectralUNetTransformerConfig(
        name="sunet_transformer",
        num_classes=4,
        x_length=_N_EPOCHS,
        y_length=_N_EPOCHS,
        d_model=16,
        n_levels=2,
        layers_per_level=1,
        num_heads=2,
        ffn_expansion=2,
        dropout=0.0,
        bidirectional=True,
        l1reg=0.0,
        l2reg=0.0,
        returns_logits=True,
        focal_alpha=None,
    )
    model = SpectralUNetTransformerModel(config=cfg)

    model.train_with_callbacks(
        train_x=X_train,
        train_y=y_train,
        val_x=X_test,
        val_y=y_test,
        initial_lr=1e-3,
        weight_decay=1e-5,
        epochs=3,
        batch_size=4,
        callbacks=[],
        checkpoint_path=None,
        train_verbose=0,
        fit_seed=_SEED,
    )

    # Capture pre-save outputs (numpy)
    out_train_before = model.infer(X_train).numpy()
    out_test_before = model.infer(X_test).numpy()

    return model, X_train, X_test, out_train_before, out_test_before


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTruNetSavezRoundtrip:
    """Verify that savez/loadz preserves model outputs exactly."""

    def test_outputs_match_after_roundtrip_train(
        self, trained_model_and_outputs, tmp_path
    ):
        """Loaded model must produce identical outputs on the training set."""
        model, X_train, X_test, out_train_before, out_test_before = (
            trained_model_and_outputs
        )
        archive = tmp_path / "model.pisces"
        model.savez(archive)

        loaded = SpectralUNetTransformerModel.loadz(archive)
        out_train_after = loaded.infer(X_train).numpy()

        np.testing.assert_allclose(
            out_train_before,
            out_train_after,
            rtol=1e-5,
            atol=1e-5,
            err_msg=(
                "Train-set outputs diverged after savez/loadz. "
                "This indicates that weights were not correctly restored."
            ),
        )

    def test_outputs_match_after_roundtrip_test(
        self, trained_model_and_outputs, tmp_path
    ):
        """Loaded model must produce identical outputs on the test set."""
        model, X_train, X_test, out_train_before, out_test_before = (
            trained_model_and_outputs
        )
        archive = tmp_path / "model.pisces"
        model.savez(archive)

        loaded = SpectralUNetTransformerModel.loadz(archive)
        out_test_after = loaded.infer(X_test).numpy()

        np.testing.assert_allclose(
            out_test_before,
            out_test_after,
            rtol=1e-5,
            atol=1e-5,
            err_msg=(
                "Test-set outputs diverged after savez/loadz. "
                "This indicates that weights were not correctly restored."
            ),
        )

    def test_outputs_not_random_noise(self, trained_model_and_outputs, tmp_path):
        """Sanity check: the loaded model's outputs should not be near-uniform noise.

        If the reloaded model had random weights, logit standard-deviation across
        classes would be very small for a well-initialised network.  Here we
        check that logit variance is meaningful (> 0.01) — a very weak signal
        that weights were actually restored.
        """
        model, X_train, X_test, out_train_before, out_test_before = (
            trained_model_and_outputs
        )
        archive = tmp_path / "model.pisces"
        model.savez(archive)

        loaded = SpectralUNetTransformerModel.loadz(archive)
        out = loaded.infer(X_test).numpy()   # (20, 1000, 4)

        std_per_timestep = out.std(axis=-1)  # std over class dim: (20, 1000)
        mean_std = float(std_per_timestep.mean())

        assert mean_std > 0.01, (
            f"Logit std across classes is only {mean_std:.4f} — model outputs "
            "look like near-random initialisation, suggesting weights were NOT restored."
        )

    def test_outputs_differ_from_fresh_model(self, trained_model_and_outputs, tmp_path):
        """A freshly-constructed (untrained) model should give DIFFERENT outputs
        from the trained+loaded model, confirming the test is actually sensitive."""
        model, X_train, X_test, out_train_before, out_test_before = (
            trained_model_and_outputs
        )
        archive = tmp_path / "model.pisces"
        model.savez(archive)

        loaded = SpectralUNetTransformerModel.loadz(archive)
        out_loaded = loaded.infer(X_test).numpy()

        # Build a brand-new model (random weights)
        fresh = SpectralUNetTransformerModel(config=loaded.config)
        out_fresh = fresh.infer(X_test).numpy()

        max_abs_diff = float(np.abs(out_loaded - out_fresh).max())
        assert max_abs_diff > 0.01, (
            f"Loaded model and fresh random model produce almost identical outputs "
            f"(max |diff| = {max_abs_diff:.6f}). "
            "Either training did nothing or weight loading silently failed."
        )

    def test_csv_roundtrip(self, trained_model_and_outputs, tmp_path):
        """Save outputs to CSV pre-save, reload from CSV post-load, compare."""
        model, X_train, X_test, out_train_before, out_test_before = (
            trained_model_and_outputs
        )
        archive = tmp_path / "model.pisces"
        csv_train = tmp_path / "out_train.csv"
        csv_test = tmp_path / "out_test.csv"

        # Flatten (N, T, C) → (N*T, C) for CSV
        def _to_df(arr: np.ndarray) -> pd.DataFrame:
            n, t, c = arr.shape
            flat = arr.reshape(n * t, c)
            return pd.DataFrame(flat, columns=[f"class_{i}" for i in range(c)])

        _to_df(out_train_before).to_csv(csv_train, index=False)
        _to_df(out_test_before).to_csv(csv_test, index=False)

        model.savez(archive)
        loaded = SpectralUNetTransformerModel.loadz(archive)

        out_train_after = loaded.infer(X_train).numpy()
        out_test_after = loaded.infer(X_test).numpy()

        df_train_expected = pd.read_csv(csv_train).values.astype(np.float32)
        df_test_expected = pd.read_csv(csv_test).values.astype(np.float32)

        df_train_got = out_train_after.reshape(-1, out_train_after.shape[-1])
        df_test_got = out_test_after.reshape(-1, out_test_after.shape[-1])

        np.testing.assert_allclose(
            df_train_expected,
            df_train_got,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Train CSV values do not match post-load inference.",
        )
        np.testing.assert_allclose(
            df_test_expected,
            df_test_got,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Test CSV values do not match post-load inference.",
        )
