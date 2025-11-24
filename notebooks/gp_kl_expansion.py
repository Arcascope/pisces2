import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
import tqdm
from scipy.ndimage import gaussian_filter1d

from pisces2 import utils
import pisces2.data_sets as pds
import pisces2.processing as pproc
from pisces2.constants import PSG_MAPPING_WLDR, PSG_MAPPING_WNR, PSG_MAPPING_WS

HZ = 32.0
WINDOW_SECONDS = 32
WINDOW_STEP_SECONDS = 30


# Helper for consistent plotting
def plot_spec(ax, data, title):
    # We plot log10(data) because that's how spectrograms are viewed
    # Add epsilon to avoid log(0)
    im = ax.imshow(
        np.log10(data.T + 1e-9),
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",  # 'nearest' is often sharper for physics data
    )
    ax.set_title(title)
    ax.set_ylabel("Frequency")
    return im


class MatrixKLExpansionLogSpace:
    """
    Simulates deviations using KL Expansion, but intended for Log-Space.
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
    def __init__(self, sxx, num_regimes=4):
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
        self.regime_solvers_ = []

    def fit(self, smoothing_sigma=5.0):
        print("Clustering in Log-Space...")

        # 1. Cluster the log-vectors directly
        # This groups timeframes with similar spectral shapes (magnitude included)
        kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=42)
        labels = kmeans.fit_predict(self.sxx_log)

        # 2. Compute Alphas (Switching Coefficients)
        one_hot = np.eye(self.K)[labels]
        self.alphas_ = gaussian_filter1d(one_hot, sigma=smoothing_sigma, axis=0)
        self.alphas_ /= self.alphas_.sum(axis=1, keepdims=True)
        self.alphas_ = tf.cast(self.alphas_, dtype=tf.float64)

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


def analyze_and_plot_improved(
    sxx_original,
    saveto: Path | None,
    num_regimes=4,
    smoothing_sigma: float = 20.0,  # Increased for smoother regime transitions
    temporal_phi: float = 0.98,
    additional_scatter: np.ndarray | None = None,
):
    # Fit Simulator (using Log Space class)
    sim = LogSpaceRegimeSwitchingSimulator(sxx_original, num_regimes=num_regimes)
    alphas = sim.fit(smoothing_sigma=smoothing_sigma)

    # Simulate
    sxx_sim = sim.simulate(correlation_phi=temporal_phi)

    # --- Plotting ---
    nrows = 3
    fig, axes = plt.subplots(
        nrows, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 2, 2]}
    )

    # 1. Alphas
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

    axes[0].set_title("Inferred Regime Weights (Log-Space Clustering)")
    axes[0].set_xlim(0, len(time_steps))

    # 2. Simulation
    im_sim = plot_spec(
        axes[1],
        sxx_sim.numpy(),
        "Simulated $S_{xx}$ (via Log-Space KL + AR(1) Correlations)",
    )
    fig.colorbar(im_sim, ax=axes[1], label="Log Amplitude", orientation="horizontal")

    # 3. Original
    im_orig = plot_spec(axes[2], sxx_original, "Original $S_{xx}$ (Log Amplitude)")
    fig.colorbar(im_orig, ax=axes[2], label="Log Amplitude", orientation="horizontal")

    axes[-1].set_xlabel("Time steps")
    fig.tight_layout()

    if saveto:
        print(f"Saving plot to {saveto}")
        fig.savefig(saveto, dpi=150)
    else:
        fig.show()


def main():
    # --- LOAD DATA (Reusing your logic) ---
    n_freqs = 256  # sxx.shape[1]
    num_classes = 4
    num_clusters = 10
    psg_mapping = {}
    if num_classes == 2:
        psg_mapping = PSG_MAPPING_WS
    elif num_classes == 3:
        psg_mapping = PSG_MAPPING_WNR
    elif num_classes == 4:
        psg_mapping = PSG_MAPPING_WLDR
    psg_map = np.vectorize(lambda x: psg_mapping.get(x, x))

    file_dir = Path(__file__).parent
    # Assuming the script is in the same folder as data or paths are correct
    subject_id = "1818471"

    # Try to load mock data if specific paths unavailable for this run
    walch_base = Path(file_dir.parent / "data/walch_et_al")
    accel_base = walch_base / "cleaned_accelerometer"
    psg_base = walch_base / "cleaned_psg"

    # NOTE: Using your exact loading logic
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
        window_seconds=32,  # Hardcoded from your constants
        window_step_seconds=30,
        target_x_length=None,
        target_y_length=None,
    )
    sxx = model_io.X[0]  # (Time, Freq)
    y = model_io.y[0]
    psg_wldr = psg_map(y) / (num_classes - 1)
    psg_wldr[psg_wldr < 0] = np.nan

    print(f"Data Shape: {sxx.shape}, Range: [{sxx.min():.2e}, {sxx.max():.2e}]")

    # Run Improved Analysis
    # Note: We pass 'sxx' directly. We do NOT need the expensive autocov_tensor anymore.
    analyze_and_plot_improved(
        sxx_original=sxx - sxx.min(),
        saveto=Path(f"{subject_id}_improved_regimes.png"),
        num_regimes=4,
        temporal_phi=0.98,  # Adjust this for more/less waviness (0.0 to 0.99)
        additional_scatter=psg_wldr,
    )


if __name__ == "__main__":
    main()
