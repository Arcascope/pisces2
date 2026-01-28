"""Gaussian Processes and the Karhunen–Loève representation (PCA for temporal RVs) of a stochastic process."""

import json
import pickle
import tempfile
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional
from typing import List, Tuple
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
import keras
from scipy.ndimage import gaussian_filter1d

from pisces2 import utils
from pisces2.configuration.model_configuration import ModelConfig
import pisces2.data_sets as pds
import pisces2.processing as pproc
from pisces2.constants import get_class_names
from pisces2.models.cv_model import CVModel
from pisces2.utils import create_archive, extract_archive
from pisces2.models.conv_models import TwoPathSleepModel, TwoPathModelConfig

from pisces2 import constants


@dataclass(kw_only=True)
class TimePCAClassifierConfig(ModelConfig):
    num_modes: int
    smoothing: float | None = None
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TimePCAClassifierConfig":
        """Create TimePCAClassifierConfig from dictionary."""
        return cls(**data)

    def make_model(self):
        return TimePCAClassifier(config=self)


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

    def simulate_paths(self, num_steps, correlation_phi=0.1):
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
    def __init__(self, num_modes=4, smoothing_sigma=5.0):
        """
        Args:
            sxx: The raw spectrogram (T, F). Must be positive.
            num_regimes: Number of regimes.
        """
        # Work in Log Space immediately to handle scale issues
        self.n_t = None  # will have a value after .fit
        self.n_f = None  # will have a value after .fit
        self.n_modes = num_modes

        self.kmeans_ = None
        self.regime_solvers_ = []
        self.smoothing_sigma = smoothing_sigma

    def fit(self, sxx: np.ndarray, is_log: bool = False):
        print("Clustering in Log-Space...")

        sxx_log = self._log_sxx(sxx) if not is_log else sxx
        self.n_t = sxx_log.shape[0]
        self.n_f = sxx_log.shape[1]
        # 1. Cluster the log-vectors directly
        # This groups timeframes with similar spectral shapes (magnitude included)
        kmeans = KMeans(n_clusters=self.n_modes, n_init=10, random_state=42)
        kmeans.fit(sxx_log)
        self.kmeans_ = kmeans

        # 2. Compute Alphas (Switching Coefficients)
        alphas, labels = self.predict_alpha(sxx_log, is_log=True)

        # 3. Fit Local Solvers (Mean + Covariance) for each regime
        self.regime_solvers_ = []
        for k in range(self.n_modes):
            # Extract data belonging to this regime (weighted or hard assignment)
            # Using hard assignment for solver fitting is more robust
            mask = labels == k
            if np.sum(mask) < 2:
                # Fallback if cluster is empty
                regime_data = sxx_log
            else:
                regime_data = sxx_log[mask]

            solver = MatrixKLExpansionLogSpace(regime_data)
            self.regime_solvers_.append(solver)

        return alphas

    def _log_sxx(self, sxx: np.ndarray) -> np.ndarray:
        return np.log10(sxx + 1e-9)

    def predict_labels(self, sxx: np.ndarray, is_log: bool = False) -> np.ndarray:
        if self.kmeans_ is None:
            raise Exception(".kmeans_ is none. Call .fit() first")
        sxx_log = sxx if is_log else self._log_sxx(sxx)
        labels = self.kmeans_.predict(sxx_log)
        return labels

    def predict_alpha(
        self, sxx: np.ndarray, is_log: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        labels = self.predict_labels(sxx, is_log=is_log)
        return (
            self._labels_to_alpha(labels=labels, smoothing_sigma=self.smoothing_sigma),
            labels,
        )

    def _labels_to_alpha(
        self, labels: np.ndarray, smoothing_sigma: float | None = None
    ) -> np.ndarray:
        one_hot = np.eye(self.n_modes)[labels]
        if smoothing_sigma is not None:
            alphas_ = gaussian_filter1d(one_hot, sigma=smoothing_sigma, axis=0)
        alphas_ /= alphas_.sum(axis=1, keepdims=True)
        alphas_ = tf.cast(alphas_, dtype=tf.float64)

        return alphas_

    def simulate(self, sxx, correlation_phi=0.1):
        """
        Args:
            correlation_phi: Controls horizontal 'waviness'. 0.1 seems to be a good value.
        """

        regime_outputs = []

        print(f"Simulating with temporal correlation phi={correlation_phi}...")
        for k in range(self.n_modes):
            # Simulate Log-Spectrogram for full duration
            sim_log = self.regime_solvers_[k].simulate_paths(
                num_steps=self.n_t, correlation_phi=correlation_phi
            )
            regime_outputs.append(sim_log)

        # Stack: (K, T, F)
        regime_stack = tf.stack(regime_outputs, axis=0)

        # Blend Regimes in Log Space
        alphas = self.predict_alpha(sxx, is_log=False)
        log_sxx_simulated = tf.einsum("tk, ktf -> tf", alphas, regime_stack)

        # Convert back to Linear Domain
        sxx_simulated = tf.pow(10.0, log_sxx_simulated)

        return sxx_simulated


class TimePCAClassifier(CVModel):
    """Uses the KL expansion as an embedding for classification."""

    def __init__(
        self,
        config: TimePCAClassifierConfig,
        #  num_classes: int,
        #  num_modes: int,
        #  x_length: int,
        #  y_length: int,
        #  smoothing: float | None = None
    ):
        super().__init__(config=config)
        self.num_classes = config.num_classes
        self.mixing_coefficient_model = LogSpaceRegimeSwitchingSimulator(
            num_modes=config.num_modes, smoothing_sigma=config.smoothing
        )

        two_path_cfg = TwoPathModelConfig(
            x_length=config.x_length,
            y_length=config.y_length,
            num_classes=config.num_classes,
            n_main_layers=1,
            n_dilated_layers=0,
        )

        self.coeff_classifier = TwoPathSleepModel(config=two_path_cfg)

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
        checkpoint_path=None,
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ):
        train_x_batches = train_x.ndim > 2
        val_x_batches = val_x.ndim > 2
        train_batch = train_x.shape[0]
        n_train_time = train_x.shape[1]
        val_batch = val_x.shape[0]
        n_val_time = val_x.shape[1]
        unbatched_train_x = self._unbatch_x(train_x)
        unbatched_val_x = self._unbatch_x(val_x)
        unbatched_train_x -= tf.reduce_min(unbatched_train_x)
        unbatched_val_x -= tf.reduce_min(unbatched_val_x)
        train_coeffs = self.mixing_coefficient_model.fit(unbatched_train_x)
        val_coeffs, labels = self.mixing_coefficient_model.predict_alpha(
            unbatched_val_x
        )

        history = self.coeff_classifier.train_with_callbacks(
            train_x=self._rebatch_x(train_coeffs, n_train_time),
            train_y=train_y,
            val_x=self._rebatch_x(val_coeffs, n_val_time),
            val_y=val_y,
            initial_lr=initial_lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            checkpoint_path=checkpoint_path,
            train_verbose=train_verbose,
            fit_seed=fit_seed,
        )

        return history

    @classmethod
    def _unbatch_x(cls, x: np.ndarray | tf.Tensor):
        if x.ndim < 3:
            return x
        x_batch = x.shape[0]
        x_t = x.shape[1]

        x_unbatched = tf.reshape(x, [x_batch * x_t, *x.shape[2:]])
        return x_unbatched

    @classmethod
    def _rebatch_x(cls, x: np.ndarray | tf.Tensor, n_t: int):
        x_reshaped: tf.Tensor = tf.reshape(x, [x.shape[0] // n_t, n_t, *x.shape[1:]])
        if x_reshaped.ndim < 4:
            x_reshaped = x_reshaped[..., None]
        return x_reshaped

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        return self.call(input_x, training=False)

    def call(self, input, training=False):
        return self.__call__(input, training=training)

    def __call__(self, input, training=False):
        input_t = input.shape[1]
        input_unbatched = self._unbatch_x(input)
        input_unbatched -= tf.reduce_min(input_unbatched)

        input_coeffs, _ = self.mixing_coefficient_model.predict_alpha(input_unbatched)

        return self.coeff_classifier(
            self._rebatch_x(input_coeffs, n_t=input_t), training=training
        )

    def returns_logits(self) -> bool:
        return self.config.returns_logits

    def savez(self, filepath: str | Path) -> None:
        """Save model config and weights to .pisces archive.

        Args:
            filepath: Path to save the model archive (should end in .pisces)
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Determine if trained (kmeans_ is set after fit)
            is_trained = self.mixing_coefficient_model.kmeans_ is not None

            # Save metadata
            metadata = {
                "version": "1.0",
                "model_class": "TimePCAClassifier",
                "config_class": "TimePCAClassifierConfig",
                "config": self.config.to_dict(),
                "backend": "hybrid",
                "is_trained": is_trained,
            }
            (tmpdir / "metadata.json").write_text(json.dumps(metadata, indent=2))

            weights_dir = tmpdir / "weights"
            weights_dir.mkdir()

            if is_trained:
                # Pickle the mixing coefficient model's fitted state
                mcm = self.mixing_coefficient_model
                fitted_state = {
                    "n_t": mcm.n_t,
                    "n_f": mcm.n_f,
                    "kmeans_": mcm.kmeans_,  # sklearn KMeans is picklable
                    "smoothing_sigma": mcm.smoothing_sigma,
                    "n_modes": mcm.n_modes,
                    "regime_solvers": [
                        {
                            "mean_vector": solver.mean_vector.numpy(),
                            "eigenvalues": solver.eigenvalues.numpy(),
                            "eigenvectors": solver.eigenvectors.numpy(),
                            "k": solver.k,
                        }
                        for solver in mcm.regime_solvers_
                    ],
                }
                with open(weights_dir / "mixing_model.pkl", "wb") as f:
                    pickle.dump(fitted_state, f)

            # Save embedded classifier using nested .pisces
            self.coeff_classifier.savez(weights_dir / "coeff_classifier.pisces")

            # Create zip archive
            create_archive(tmpdir, filepath)

    @classmethod
    def loadz(cls, filepath: str | Path) -> "TimePCAClassifier":
        """Load model from .pisces archive.

        Args:
            filepath: Path to the .pisces archive

        Returns:
            New TimePCAClassifier instance with restored weights
        """
        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # Load metadata
            metadata = json.loads((tmpdir / "metadata.json").read_text())
            config = TimePCAClassifierConfig.from_dict(metadata["config"])
            model = cls(config=config)

            weights_dir = tmpdir / "weights"

            if metadata.get("is_trained", False):
                # Restore mixing coefficient model state
                with open(weights_dir / "mixing_model.pkl", "rb") as f:
                    fitted_state = pickle.load(f)

                mcm = model.mixing_coefficient_model
                mcm.n_t = fitted_state["n_t"]
                mcm.n_f = fitted_state["n_f"]
                mcm.kmeans_ = fitted_state["kmeans_"]
                mcm.smoothing_sigma = fitted_state["smoothing_sigma"]
                mcm.n_modes = fitted_state["n_modes"]

                # Reconstruct regime solvers
                mcm.regime_solvers_ = []
                for solver_state in fitted_state["regime_solvers"]:
                    # Create a minimal solver object with the saved state
                    solver = _ReconstructedKLSolver(
                        mean_vector=tf.constant(
                            solver_state["mean_vector"], dtype=tf.float64
                        ),
                        eigenvalues=tf.constant(
                            solver_state["eigenvalues"], dtype=tf.float64
                        ),
                        eigenvectors=tf.constant(
                            solver_state["eigenvectors"], dtype=tf.float64
                        ),
                        k=solver_state["k"],
                    )
                    mcm.regime_solvers_.append(solver)

            # Load embedded classifier
            model.coeff_classifier = TwoPathSleepModel.loadz(
                weights_dir / "coeff_classifier.pisces"
            )

            return model


class _ReconstructedKLSolver:
    """A lightweight stand-in for MatrixKLExpansionLogSpace with just the fitted attributes."""

    def __init__(self, mean_vector, eigenvalues, eigenvectors, k):
        self.mean_vector = mean_vector
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.k = k
