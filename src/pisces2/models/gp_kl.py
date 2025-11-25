"""Gaussian Processes and the Karhunen–Loève representation (PCA for temporal RVs) of a stochastic process.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
import keras
from scipy.ndimage import gaussian_filter1d

from pisces2 import utils
import pisces2.data_sets as pds
import pisces2.processing as pproc
from pisces2.constants import get_class_names

class MatrixKLExpansionLogSpace:
    """
    Simulates deviations using Karhunen–Loève Expansion, but intended for Log-Space.
    Includes AR(1) temporal correlation to fix the 'constant banding' issue.
    """

    def __init__(self, data_matrix, num_eigenfunctions=None):
        """
        Args:
            data_matrix: (N_samples, F_features) array of LOG-TRANSFORMED data.
        """
        self.data = tf.cast(data_matrix, dtype=tf.float64)
        self.F = tf.shape(self.data)[1]

        # 1. Compute Mean Vector (The "Base" Spectrum)
        self.mean_vector = tf.reduce_mean(self.data, axis=0)

        # 2. Compute Covariance of the Residuals (Fluctuations)
        residuals = self.data - self.mean_vector
        # Covariance = (R.T @ R) / (N - 1)
        self.cov_matrix = tf.matmul(residuals, residuals, transpose_a=True) / tf.cast(
            tf.shape(self.data)[0] - 1, tf.float64
        )

        # 3. Eigen Decomposition
        # If k is not specified, use full rank or smaller of dimensions
        self.k = num_eigenfunctions if num_eigenfunctions else self.F

        self.eigenvalues = None
        self.eigenvectors = None
        self.fit()

    def fit(self):
        # Enforce symmetry for numerical stability
        sym_matrix = 0.5 * (self.cov_matrix + tf.transpose(self.cov_matrix))
        e_vals, e_vecs = tf.linalg.eigh(sym_matrix)

        # Sort Descending
        e_vals = e_vals[::-1]
        e_vecs = e_vecs[:, ::-1]

        # Truncate
        self.eigenvalues = tf.maximum(e_vals[: self.k], 0.0)  # Clip negatives
        self.eigenvectors = e_vecs[:, : self.k]

    def simulate_paths(self, num_steps, correlation_phi=0.95):
        """
        Generates paths X = Mean + Sum( sqrt(lam) * Z * v )

        Args:
            correlation_phi: 0.0 to 1.0.
                             0.0 = White Noise (Vertical banding).
                             0.95 = Smooth Random Walk (Horizontal Waviness).
        """
        if self.eigenvalues is None:
            raise ValueError("Run .fit() before simulating.")

        # 1. Generate Correlated Latent Variables (Z)
        # We use an AR(1) process: z_t = phi * z_{t-1} + sqrt(1-phi^2) * eps
        # This preserves unit variance while adding time correlation.

        z_noise = tf.random.normal((self.k, num_steps), dtype=tf.float64)

        if correlation_phi > 0:
            # Vectorized AR(1) generation using scan is possible, but simple loop is clear
            # or we can use cumulative sum approximation for Brownian motion,
            # but strict AR(1) keeps variance stable.

            # Simple Python loop for AR(1) filter (fast enough for spectrogram sizes)
            z_time = np.zeros((self.k, num_steps))
            z_current = np.random.normal(size=(self.k,))
            sigma_noise = np.sqrt(1 - correlation_phi**2)

            # Note: For very long sequences, a pure TF scan is better,
            # but numpy is fine here.
            noise_np = z_noise.numpy()
            for t in range(num_steps):
                z_current = correlation_phi * z_current + sigma_noise * noise_np[:, t]
                z_time[:, t] = z_current

            z = tf.convert_to_tensor(z_time, dtype=tf.float64)
        else:
            z = z_noise

        # 2. Scale by eigenvalues
        coeffs = z * tf.sqrt(self.eigenvalues)[:, None]

        # 3. Project onto eigenvectors -> (F, num_steps)
        fluctuations = tf.matmul(self.eigenvectors, coeffs)

        # 4. Add Mean Vector
        # (F, num_steps) + (F, 1)
        simulated_log = fluctuations + self.mean_vector[:, None]

        # Return (num_steps, F)
        return tf.transpose(simulated_log)


class LogSpaceRegimeSwitchingSimulator:
    def __init__(self, sxx, num_regimes=4, smoothing_sigma=5.0):
        """
        Args:
            sxx: The raw spectrogram (T, F). Must be positive.
            num_regimes: Number of regimes.
        """
        # Work in Log Space immediately to handle scale issues
        self.sxx_log = np.log10(sxx + 1e-9)
        self.T = self.sxx_log.shape[0]
        self.F = self.sxx_log.shape[1]
        self.K = num_regimes

        self.alphas_ = None
        self.kmeans_ = None
        self.regime_solvers_ = []
        self.smoothing_sigma = smoothing_sigma

    def fit(self):
        print("Clustering in Log-Space...")

        # 1. Cluster the log-vectors directly
        # This groups timeframes with similar spectral shapes (magnitude included)
        kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=42)
        labels = kmeans.fit_predict(self.sxx_log)
        self.kmeans_ = kmeans

        # 2. Compute Alphas (Switching Coefficients)
        self.alphas_ = self._labels_to_alpha(
            labels, smoothing_sigma=self.smoothing_sigma
        )

        # 3. Fit Local Solvers (Mean + Covariance) for each regime
        self.regime_solvers_ = []
        for k in range(self.K):
            # Extract data belonging to this regime (weighted or hard assignment)
            # Using hard assignment for solver fitting is more robust
            mask = labels == k
            if np.sum(mask) < 2:
                # Fallback if cluster is empty
                regime_data = self.sxx_log
            else:
                regime_data = self.sxx_log[mask]

            solver = MatrixKLExpansionLogSpace(regime_data)
            self.regime_solvers_.append(solver)

        return self.alphas_

    def predict_alpha(self, sxx: np.ndarray) -> np.ndarray:
        if self.kmeans_ is None:
            raise Exception(".kmeans_ is none. Call .fit() first")
        labels = self.kmeans_.predict(sxx)
        return self._labels_to_alpha(
            labels=labels, smoothing_sigma=self.smoothing_sigma
        )

    def _labels_to_alpha(
        self, labels: np.ndarray, smoothing_sigma: float | None = None
    ) -> np.ndarray:
        if smoothing_sigma is None:
            smoothing_sigma = self.smoothing_sigma
        one_hot = np.eye(self.K)[labels]
        alphas_ = gaussian_filter1d(one_hot, sigma=smoothing_sigma, axis=0)
        alphas_ /= alphas_.sum(axis=1, keepdims=True)
        alphas_ = tf.cast(alphas_, dtype=tf.float64)

        return alphas_

    def simulate(self, correlation_phi=0.98):
        """
        Args:
            correlation_phi: Controls horizontal 'waviness'.
                             0.9-0.99 is good for spectrograms.
        """
        if self.alphas_ is None:
            raise ValueError("Run .fit() first")

        regime_outputs = []

        print(f"Simulating with temporal correlation phi={correlation_phi}...")
        for k in range(self.K):
            # Simulate Log-Spectrogram for full duration
            sim_log = self.regime_solvers_[k].simulate_paths(
                num_steps=self.T, correlation_phi=correlation_phi
            )
            regime_outputs.append(sim_log)

        # Stack: (K, T, F)
        regime_stack = tf.stack(regime_outputs, axis=0)

        # Blend Regimes in Log Space?
        # Option A: Blend Log-Spectra -> exp(Blend)
        # Option B: exp(Log-Spectra) -> Blend
        # Generally, blending in Log space preserves geometric relationships better for audio/spectra
        log_sxx_simulated = tf.einsum("tk, ktf -> tf", self.alphas_, regime_stack)

        # Convert back to Linear Domain
        sxx_simulated = tf.pow(10.0, log_sxx_simulated)

        return sxx_simulated
