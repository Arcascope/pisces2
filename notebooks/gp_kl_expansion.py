from pisces2 import utils
import tensorflow as tf
import numpy as np

import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.ndimage import gaussian_filter1d
import tqdm

import pisces2.data_sets as pds
import pisces2.processing as pproc
from pisces2.constants import PSG_MAPPING_WLDR, PSG_MAPPING_WNR, PSG_MAPPING_WS
import senpy

HZ = 32.0
WINDOW_SECONDS = 32
WINDOW_SIZE = int(HZ * WINDOW_SECONDS)
WINDOW_STEP_SECONDS = 30
WINDOW_OVERLAP = int(HZ * (WINDOW_SECONDS - WINDOW_STEP_SECONDS))


class MatrixKLExpansionTF:
    def __init__(self, cov_matrix, num_eigenfunctions=None):
        """
        Args:
            cov_matrix: A (N, N) symmetric positive definite matrix (Tensor or array).
            num_eigenfunctions: int (optional). Number of top modes to use for simulation.
                                If None, keeps all modes (exact simulation).
        """
        self.cov_matrix = tf.cast(cov_matrix, dtype=tf.float64)
        self.N = tf.shape(self.cov_matrix)[0]

        # If k is not specified, use full rank
        self.k = num_eigenfunctions if num_eigenfunctions else self.N

        self.eigenvalues = None
        self.eigenvectors = None

    def fit(self):
        """
        Performs eigendecomposition on the provided covariance matrix.
        """
        # 1. Eigendecomposition
        # tf.linalg.eigh is optimized for symmetric matrices.
        # It is robust, but requires the input to be symmetric.
        # We enforce symmetry to handle potential float errors in the input: 0.5*(A + A.T)
        sym_matrix = 0.5 * (self.cov_matrix + tf.transpose(self.cov_matrix))

        e_vals, e_vecs = tf.linalg.eigh(sym_matrix)

        # 2. Sort Descending and Truncate
        # eigh returns eigenvalues in ascending order. We reverse them.
        e_vals = e_vals[::-1]
        e_vecs = e_vecs[:, ::-1]

        # 3. Truncate to top k modes
        self.eigenvalues = e_vals[: self.k]
        self.eigenvectors = e_vecs[:, : self.k]

        # 4. Numerical Cleanup
        # Sometimes tiny negative eigenvalues appear due to float precision. Clip to 0.
        self.eigenvalues = tf.maximum(self.eigenvalues, 0.0)

        return self.eigenvalues, self.eigenvectors

    def simulate_paths(self, num_paths=1):
        """
        Generates random paths X with covariance approx equal to the input matrix.
        X = sum( sqrt(lambda_i) * Z_i * v_i )
        """
        if self.eigenvalues is None:
            raise ValueError("Run .fit() before simulating.")

        # Z ~ N(0, I) of shape (k, num_paths)
        z = tf.random.normal((self.k, num_paths), dtype=tf.float64)

        # Scale by sqrt(eigenvalues) -> shape (k, num_paths)
        coeffs = z * tf.sqrt(self.eigenvalues)[:, None]

        # Project onto eigenvectors
        # (N, k) @ (k, num_paths) -> (N, num_paths)
        paths = tf.matmul(self.eigenvectors, coeffs)

        return paths

    def get_reconstructed_covariance(self):
        """
        Returns the covariance matrix reconstructed from the truncated modes.
        Useful to check how much information was lost by truncating k.
        """
        # K_approx = V * diag(lambda) * V.T
        scaled_vecs = self.eigenvectors * tf.sqrt(self.eigenvalues)[None, :]
        return tf.matmul(scaled_vecs, scaled_vecs, transpose_b=True)


class RegimeSwitchingSimulator:
    def __init__(self, autocov_tensor, num_regimes=6):
        """
        Args:
            autocov_tensor: (T, F, F) tensor.
            num_regimes: Number of clusters to find.
        """
        self.autocov = tf.cast(autocov_tensor, dtype=tf.float64)
        self.T = tf.shape(self.autocov)[0]
        self.F = tf.shape(self.autocov)[1]
        self.K = num_regimes

        self.alphas_ = None
        self.regime_solvers_ = []

    def fit(self, smoothing_sigma=5.0):
        # A. Log-Euclidean Clustering
        # ---------------------------
        vals, vecs = tf.linalg.eigh(self.autocov)
        # Logarithm of eigenvalues for Riemannian metric
        log_vals = tf.math.log(tf.maximum(vals, 1e-9))

        # Map to Log-Euclidean Space: V * diag(log_lambda) * V.T
        # broadcasting: (T, F, 1) * (T, F, F) scales rows of vecs
        scaled_vecs = vecs * log_vals[:, None, :]
        log_covs = tf.matmul(scaled_vecs, vecs, transpose_b=True)

        # Flatten for clustering: (T, F*F)
        features = tf.reshape(log_covs, (self.T, -1)).numpy()

        # KMeans
        kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=42)
        labels = kmeans.fit_predict(features)

        # B. Compute Alphas (Switching Coefficients)
        # ------------------------------------------
        one_hot = np.eye(self.K)[labels]
        # Smooth the hard labels to create the "steep but continuous" transition
        self.alphas_ = gaussian_filter1d(one_hot, sigma=smoothing_sigma, axis=0)
        # Normalize rows to sum to 1
        self.alphas_ /= self.alphas_.sum(axis=1, keepdims=True)
        self.alphas_ = tf.cast(self.alphas_, dtype=tf.float64)

        # C. Initialize Solvers for Centroids
        # -----------------------------------
        log_centers = kmeans.cluster_centers_.reshape(self.K, self.F, self.F)

        self.regime_solvers_ = []
        for k in range(self.K):
            # Map center back to Covariance Domain: exp(Log-Euc)
            lc = log_centers[k]
            lc_vals, lc_vecs = np.linalg.eigh(lc)
            center_cov = lc_vecs @ np.diag(np.exp(lc_vals)) @ lc_vecs.T

            # Use the REQUIRED class on the centroid
            solver = MatrixKLExpansionTF(center_cov)
            solver.fit()  # Must call fit() as per class definition
            self.regime_solvers_.append(solver)

        return self.alphas_

    def simulate(self, running_avg_window=5):
        """
        1. Generate paths for each regime (length T).
        2. Apply running average to enforce temporal continuity.
        3. Blend using alphas.
        """
        if self.alphas_ is None:
            raise ValueError("Run .fit() first")

        regime_outputs = []

        # Create smoothing kernel for running average
        # Shape: (window, 1, 1) for conv1d
        kernel = tf.ones((running_avg_window, 1, 1), dtype=tf.float64) / tf.cast(
            running_avg_window, tf.float64
        )

        for k in range(self.K):
            # 1. Generate Raw Paths: (F, T)
            # The class generates num_paths independent samples.
            # We use T as num_paths to get a time series.
            raw_paths = self.regime_solvers_[k].simulate_paths(num_paths=self.T)

            # Transpose to (T, F) for filtering
            # Shape: (1, T, F) for conv1d batch dimension
            path_reshaped = tf.transpose(raw_paths)[None, :, :]

            # 2. Apply Running Average (Temporal Smoothing)
            # This turns the white noise (uncorrelated in time) into colored noise (correlated)
            smoothed_path = tf.nn.avg_pool1d(
                path_reshaped, ksize=running_avg_window, strides=1, padding="SAME"
            )

            # Remove batch dim: (T, F)
            regime_outputs.append(smoothed_path[0])

        # Stack: (K, T, F)
        regime_stack = tf.stack(regime_outputs, axis=0)

        # 3. Blend Regimes
        # alpha[t, k] * stack[k, t, f] -> sxx[t, f]
        sxx_simulated = tf.einsum("tk, ktf -> tf", self.alphas_, regime_stack)

        return sxx_simulated


# --- 3. Execution and Visualization ---
def analyze_and_plot(autocov_tensor, num_regimes=4):
    # Fit Simulator
    sim = RegimeSwitchingSimulator(autocov_tensor, num_regimes=num_regimes)
    alphas = sim.fit(smoothing_sigma=5.0)

    # Simulate (with running average for continuity)
    sxx = sim.simulate(running_avg_window=3)

    # Plotting
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [1, 2]}
    )

    # Plot Alphas
    time_steps = np.arange(alphas.shape[0])
    axes[0].stackplot(
        time_steps,
        alphas.numpy().T,
        labels=[f"Regime {i}" for i in range(num_regimes)],
        alpha=0.8,
    )
    axes[0].set_title("Inferred Regime Weights $\\alpha_k(t)$")
    axes[0].set_ylabel("Probability")
    axes[0].legend(loc="upper right", fontsize="small")
    axes[0].set_xlim(0, len(time_steps))

    # Plot Simulated Sxx
    sxx_transposed = tf.transpose(sxx).numpy()
    im = axes[1].imshow(
        sxx_transposed, aspect="auto", cmap="RdBu_r", interpolation="nearest"
    )
    axes[1].set_title(
        f"Simulated Non-Stationary Process $S_{{xx}}$ (Smoothed & Blended)"
    )
    axes[1].set_ylabel("Features (F)")
    axes[1].set_xlabel("Time")
    plt.colorbar(im, ax=axes[1], orientation="horizontal", pad=0.2, label="Amplitude")

    plt.tight_layout()
    plt.show()
    return sxx


def analyze_and_plot(
    autocov_tensor,
    sxx_min: float,
    sxx_vspan: float,
    saveto: Path | None,
    num_regimes=4,
    additional_scatter: np.ndarray | None = None,
):
    # Fit Simulator
    sim = RegimeSwitchingSimulator(autocov_tensor, num_regimes=num_regimes)
    alphas = sim.fit(smoothing_sigma=2.0)

    # Simulate (with running average for continuity)
    sxx = sim.simulate(running_avg_window=2)

    # Plotting
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [1, 2]}
    )

    # Plot Alphas
    time_steps = np.arange(alphas.shape[0])
    axes[0].stackplot(
        time_steps,
        alphas.numpy().T,
        labels=[f"Regime {i}" for i in range(num_regimes)],
        alpha=0.8,
    )
    if additional_scatter is not None:
        pad_scatter = utils.pad_or_truncate(
            additional_scatter, target_length=len(time_steps), pad_value=np.nan
        )
        axes[0].scatter(time_steps, pad_scatter)
    axes[0].set_title("Inferred Regime Weights $\\alpha_k(t)$")
    axes[0].set_ylabel("Probability")
    axes[0].legend(loc="upper right", fontsize="small")
    axes[0].set_xlim(0, len(time_steps))

    # Plot Simulated Sxx
    sxx_np = sxx.numpy()
    sxx_transposed = sxx_np.T
    sxx_min = sxx_np.min()
    sxx_vspan = sxx_np.max() - sxx_np.min()
    im = axes[1].imshow(
        (sxx_transposed - sxx_min) / sxx_vspan,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="none",
    )
    axes[1].set_title(
        f"Simulated Non-Stationary Process $S_{{xx}}$ (Smoothed & Blended)"
    )
    axes[1].set_ylabel("Features (F)")
    axes[1].set_xlabel("Time")
    fig.colorbar(im, ax=axes[1], orientation="horizontal", pad=0.2, label="Amplitude")

    fig.tight_layout()
    if saveto is not None:
        fig.savefig(saveto, dpi=300)
    else:
        fig.show()
    plt.close(fig)
    return sxx


def main():

    file_dir = Path(__file__).parent
    subject_id = "1818471"
    walch_base = Path(file_dir.parent / "data/walch_et_al")
    accel_base = walch_base / "cleaned_accelerometer"
    psg_base = walch_base / "cleaned_psg"
    df = pd.read_csv(
        accel_base / f"{subject_id}_cleaned_motion.out", sep=" ", header=None
    )
    df.columns = [pds.TIMESTAMP_COL, pds.X_COL, pds.Y_COL, pds.Z_COL]

    psg = pd.read_csv(psg_base / f"{subject_id}_cleaned_psg.out", sep=" ", header=None)
    psg.columns = [pds.TIMESTAMP_COL, pds.PSG_COL]

    model_io = pproc.prepare_io(
        "spectrogram",
        [
            pproc.NamedDF(
                subject_id=subject_id,
                data_set_name="walch_et_al",
                accel_df=df,
                psg_df=psg,
            )
        ],
        feature_cache_dir=None,
        fs=HZ,
        window_seconds=WINDOW_SECONDS,
        window_step_seconds=WINDOW_STEP_SECONDS,
        target_x_length=None,
        target_y_length=None,
    )

    sxx = model_io.X[0]
    y = model_io.y[0]
    sxx_t = np.linspace(0, 1, sxx.shape[0])

    sxx_min = sxx.min()
    sxx_plot = sxx - sxx_min
    sxx_vspan = sxx_plot.max()
    sxx_plot /= sxx_vspan

    n_t = sxx.shape[0]
    n_freqs = 32  # sxx.shape[1]
    all_t_freq_autocov = np.zeros((n_t, n_freqs, n_freqs))
    for t_idx in tqdm.tqdm(range(n_t)):
        for i in range(n_freqs):
            for j in range(n_freqs):
                ij_product = sxx[t_idx, i] * sxx[t_idx, j]
                all_t_freq_autocov[t_idx, i, j] = ij_product

                all_t_freq_autocov[t_idx, j, i] = all_t_freq_autocov[t_idx, i, j]

    # savez_fn = file_dir / f"{subject_id}_autocorr_tensor.npz"
    # savez_path = Path(savez_fn)

    # if savez_path.exists():
    #     all_t_freq_autocov = np.load(savez_fn, allow_pickle=True)["arr_0"]
    # else:
    #     for t_idx in tqdm.tqdm(range(n_t)):
    #         for i in range(n_freqs):
    #             for j in range(n_freqs):
    #                 ij_product = sxx[t_idx, i] * sxx[t_idx, j]
    #                 all_t_freq_autocov[t_idx, i, j] = ij_product

    #                 all_t_freq_autocov[t_idx, j, i] = all_t_freq_autocov[t_idx, i, j]
    #     np.savez_compressed(savez_fn, all_t_freq_autocov)

    num_classes = 3
    psg_mapping = {}
    if num_classes == 2:
        psg_mapping = PSG_MAPPING_WS
    elif num_classes == 3:
        psg_mapping = PSG_MAPPING_WNR
    elif num_classes == 4:
        psg_mapping = PSG_MAPPING_WLDR
    psg_map = np.vectorize(lambda x: psg_mapping.get(x, x))
    psg_wldr = psg_map(y)

    analyze_and_plot(
        autocov_tensor=all_t_freq_autocov,
        sxx_min=sxx_min,
        sxx_vspan=sxx_vspan,
        num_regimes=num_classes,
        saveto=file_dir / f"{subject_id}_regimes.png",
        additional_scatter=psg_wldr / (num_classes - 1),
    )


if __name__ == "__main__":
    main()
