from typing import List, Tuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pisces2.spectrograms as pspec
import pisces2.data_sets as pds

data_dir = Path(__file__).parent / "data"


def test_spectrogram_matches_dart():
    target_fs = 32.0
    dart_specgram = np.loadtxt(data_dir / "106_dart_specgram.csv", delimiter=",")
    dart_specgram = dart_specgram.reshape(dart_specgram.shape[0], dart_specgram.shape[1] // 3, 3)
    motion = np.loadtxt(data_dir / "106_motion.csv", delimiter=",")
    motion_filtered = (motion[:, 0] >= 0.01594) & (motion[:, 0] <= 28379.9858)
    motion = motion[motion_filtered]
    motion_df = pd.DataFrame(motion, columns=[pds.TIMESTAMP_COL, pds.X_COL, pds.Y_COL, pds.Z_COL])
    accel_data_resampled = pds.resample_accelerometer_data(
        motion_df, every_ms=1000 / target_fs
    )

    assert len(accel_data_resampled) == 908159

    accel_data_np = accel_data_resampled[[pds.X_COL, pds.Y_COL, pds.Z_COL]].to_numpy()

    print("Computing spectrogram using Pisces2 implementation...")
    print("X axis...")
    window_seconds = 32
    target_spec_dt = 30  # seconds
    spec_maker = pspec.SpectrogramService(
        window_size=int(target_fs * window_seconds)
    )
    noverlap = int(target_fs * (window_seconds - target_spec_dt))
    x_specgram_result = spec_maker.compute_spectrogram(
        signal=np.diff(accel_data_np[:, 0]),  # X axis
        fs=target_fs,
        noverlap=noverlap,
        minFrequency=0.0,
        maxFrequency=1.5,
        pad_length=dart_specgram.shape[0],
    )
    py_sxx = x_specgram_result.sxx
    py_sxx -= np.min(py_sxx)
    py_sxx /= np.max(py_sxx)
    py_sxx = np.log10(py_sxx + 1e-10)  # log scale for better visualization
    py_sxx -= np.min(py_sxx)
    py_sxx /= np.max(py_sxx)

    fig, ax = plt.subplots(1, 2, figsize=(20, 6))
    py_im = ax[0].imshow(py_sxx.T, aspect='auto', origin='lower', cmap='viridis')
    ax[0].set_title("Pisces2 Spectrogram (X axis)")
    ax[0].set_xlabel("Time Segments")
    ax[0].set_ylabel("Frequency Bins")

    dart_im = ax[1].imshow(dart_specgram[:, :, 0].T, aspect='auto', origin='lower', cmap='viridis')
    ax[1].set_title("Dart Spectrogram (X axis)")
    ax[1].set_xlabel("Time Segments")
    ax[1].set_ylabel("Frequency Bins")

    # add colorbars
    fig.colorbar(py_im, ax=ax[0], orientation='vertical', label='Normalized Magnitude')
    fig.colorbar(dart_im, ax=ax[1], orientation='vertical', label='Normalized Magnitude')


    fig.tight_layout()
    fig.savefig(data_dir / "spectrogram_comparison.png")



    dart_x_specgram = dart_specgram[:, :, 0]

    print(f"Computed shape: {x_specgram_result.sxx.shape}")
    print(f"Expected shape: {dart_x_specgram.shape}")
    assert x_specgram_result.sxx.shape == dart_x_specgram.shape, "Spectrogram shape does not match Dart implementation."

    # Compare the values
    np.testing.assert_allclose(x_specgram_result.sxx, dart_x_specgram, rtol=1e-5, atol=1e-8)


if __name__ == "__main__":
    test_spectrogram_matches_dart()
    print("All tests passed.")
