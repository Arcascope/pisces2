import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pisces2.spectrograms as pspec
import pisces2.data_sets as pds


class TestSpectrogram(unittest.TestCase):
    """Test cases for spectrogram computation against Dart implementation."""

    @classmethod
    def setUpClass(cls):
        """Set up class-level fixtures."""
        cls.data_dir = Path(__file__).parent / "data"
        cls.target_fs = 32.0

    def test_spectrogram_matches_dart(self):
        """Test that Pisces2 spectrogram matches the Dart implementation."""
        # Load Dart spectrogram reference data
        dart_specgram = np.loadtxt(self.data_dir / "106_dart_specgram.csv", delimiter=",")
        dart_specgram = dart_specgram.reshape(dart_specgram.shape[0], dart_specgram.shape[1] // 3, 3)
        
        # Load and filter motion data
        motion = np.loadtxt(self.data_dir / "106_motion.csv", delimiter=",")
        motion_filtered = (motion[:, 0] >= 0.01594) & (motion[:, 0] <= 28379.9858)
        motion = motion[motion_filtered]
        
        # Create dataframe and resample
        motion_df = pd.DataFrame(motion, columns=[pds.TIMESTAMP_COL, pds.X_COL, pds.Y_COL, pds.Z_COL])
        accel_data_resampled = pds.resample_accelerometer_data(
            motion_df, every_ms=1000 / self.target_fs
        )

        self.assertEqual(len(accel_data_resampled), 908159, "Resampled data length does not match expected value")

        accel_data_np = accel_data_resampled[[pds.X_COL, pds.Y_COL, pds.Z_COL]].to_numpy()

        # Compute spectrogram using Pisces2 implementation
        window_seconds = 32
        target_spec_dt = 30  # seconds
        spec_maker = pspec.SpectrogramService(
            window_size=int(self.target_fs * window_seconds)
        )
        noverlap = int(self.target_fs * (window_seconds - target_spec_dt))
        x_specgram_result = spec_maker.compute_spectrogram(
            signal=np.diff(accel_data_np[:, 0]),  # X axis
            fs=self.target_fs,
            noverlap=noverlap,
            minFrequency=0.0,
            maxFrequency=1.5,
            pad_length=dart_specgram.shape[0],
        )
        
        # Normalize for visualization
        py_sxx = x_specgram_result.sxx.copy()
        py_sxx -= np.min(py_sxx)
        py_sxx /= np.max(py_sxx)
        py_sxx = np.log10(py_sxx + 1e-10)  # log scale for better visualization
        py_sxx -= np.min(py_sxx)
        py_sxx /= np.max(py_sxx)

        # Create comparison plot
        fig, ax = plt.subplots(1, 2, figsize=(20, 6))
        py_im = ax[0].imshow(py_sxx.T, aspect='auto', origin='lower', cmap='viridis')
        ax[0].set_title("Pisces2 Spectrogram (X axis)")
        ax[0].set_xlabel("Time Segments")
        ax[0].set_ylabel("Frequency Bins")

        dart_im = ax[1].imshow(dart_specgram[:, :, 0].T, aspect='auto', origin='lower', cmap='viridis')
        ax[1].set_title("Dart Spectrogram (X axis)")
        ax[1].set_xlabel("Time Segments")
        ax[1].set_ylabel("Frequency Bins")

        # Add colorbars
        fig.colorbar(py_im, ax=ax[0], orientation='vertical', label='Normalized Magnitude')
        fig.colorbar(dart_im, ax=ax[1], orientation='vertical', label='Normalized Magnitude')

        fig.tight_layout()
        fig.savefig(self.data_dir / "spectrogram_comparison.png")
        plt.close(fig)

        # Extract Dart X-axis spectrogram for comparison
        dart_x_specgram = dart_specgram[:, :, 0]

        # Assert shape matches
        self.assertEqual(
            x_specgram_result.sxx.shape, 
            dart_x_specgram.shape,
            f"Spectrogram shape {x_specgram_result.sxx.shape} does not match Dart implementation {dart_x_specgram.shape}"
        )

        # Assert values are close
        np.testing.assert_allclose(
            x_specgram_result.sxx, 
            dart_x_specgram, 
            rtol=1e-5, 
            atol=1e-8,
            err_msg="Spectrogram values do not match Dart implementation"
        )


if __name__ == "__main__":
    unittest.main()
