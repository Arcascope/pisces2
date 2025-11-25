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
    Simulates deviations using Karhunen-Loève Expansion, but intended for Log-Space.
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


def _analyze(sxx_original, num_regimes, smoothing_sigma, temporal_phi):
    # Fit Simulator (using Log Space class)
    sim = LogSpaceRegimeSwitchingSimulator(
        sxx_original, num_regimes=num_regimes, smoothing_sigma=smoothing_sigma
    )
    alphas = sim.fit()

    # Simulate
    sxx_sim = sim.simulate(correlation_phi=temporal_phi)

    return sim, sxx_sim, alphas


def _plot(alphas, num_regimes, additional_scatter, sxx_original, sxx_sim, saveto):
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
            additional_scatter, target_length=len(time_steps), pad_value=-1.0
        )
        pad_scatter[pad_scatter < 0] = np.nan
        axes[0].scatter(time_steps, pad_scatter, color="black", marker="x")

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


def analyze_and_plot(
    sxx_original,
    saveto: Path | None,
    num_regimes=4,
    smoothing_sigma: float = 20.0,  # Increased for smoother regime transitions
    temporal_phi: float = 0.98,
    additional_scatter: np.ndarray | None = None,
):
    sim, sxx_sim, alphas = _analyze(
        sxx_original, num_regimes, smoothing_sigma, temporal_phi
    )

    _plot(
        alphas=alphas,
        num_regimes=num_regimes,
        additional_scatter=additional_scatter,
        sxx_original=sxx_original,
        sxx_sim=sxx_sim,
        saveto=saveto,
    )

    return sim


def train_refinement(
    training_alpha: np.ndarray,
    training_y_true: np.ndarray,
    testing_alpha: np.ndarray,
    testing_y_true: np.ndarray,
    num_classes: int | None = None,
) -> keras.Model:
    import pisces2.masked_metrics as mm
    import pisces2.models as models
    from pisces2.models import conv_models
    import pisces2.constants as constants
    import seaborn as sns

    if num_classes is None:
        num_classes = max(training_y_true.max() + 1, testing_y_true.max() + 1)
    class_names = constants.get_class_names(num_classes)
    training_alpha = tf.cast(training_alpha, dtype=tf.float32)
    input = keras.layers.Input(shape=training_alpha.shape)
    lr_block = conv_models.StackedNormedConvBlocks(
        n_layers=1,
        kernel_size=15,
        base_filters=5,
        filters_multiplier=2,
        channels_in=False,
        channels_out=False,
    )
    final = keras.layers.Conv1D(
        filters=num_classes,
        kernel_size=5,
        kernel_regularizer=keras.regularizers.l1(),
        padding="same",
    )

    x = lr_block(input)
    output = final(x)
    model = keras.Model(input, output)
    mm.MaskedMetrics.num_classes = num_classes
    # alpha gives relative preference for 1 class over another.
    # balancing is handled by the gamma
    mm.MaskedMetrics.focal_alpha = np.ones(num_classes, dtype=np.float32)
    mm.MaskedMetrics.focal_alpha[0] *= 3.0

    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss=mm.MaskedMetrics.masked_focal_loss,
        metrics=[
            mm.MaskedMetrics.get_class_accuracy(i, class_name=class_names[i])
            for i in range(num_classes)
        ],
    )

    # returns a dict with keys "loss" and one for each metric in the metrics list of .compile
    hist = model.fit(
        training_alpha[None, ...],
        training_y_true[None, ...],
        validation_data=(testing_alpha[None, ...], testing_y_true[None, ...]),
        epochs=1000,
        verbose=0,
    )
    hist_dict: dict = hist.history
    hd_keys = list(hist_dict.keys())
    hd_keys = [hdk for hdk in hd_keys if hdk.startswith("val")]
    n_keys = len(hd_keys)
    sp_mosaic = [hd_keys] + [["alpha_in"] * n_keys, ["alpha_out"] * n_keys]
    hfig, hax = plt.subplot_mosaic(mosaic=sp_mosaic, figsize=(20, 10))
    for key in hd_keys:
        metric = hist_dict[key]
        hax[key].plot(metric)
        hax[key].set_title(key)

    alpha_fitted_logits = model(testing_alpha[None, ...], training=False)
    alpha_fitted_softmax = tf.nn.softmax(alpha_fitted_logits)
    alpha_fitted_softmax = tf.squeeze(alpha_fitted_softmax)
    time_steps = np.arange(testing_alpha.shape[0])

    if isinstance(testing_alpha, tf.Tensor):
        testing_alpha = testing_alpha.numpy()

    hax["alpha_in"].stackplot(time_steps, testing_alpha.T, alpha=0.8)
    hax["alpha_out"].stackplot(time_steps, alpha_fitted_softmax.numpy().T, alpha=0.8)
    y_time_steps = np.arange(testing_y_true.shape[0])
    y_plot = testing_y_true / (num_classes - 1)
    y_plot[y_plot < 0] = np.nan

    hax["alpha_out"].step(y_time_steps, y_plot, color="black", where="post")

    hfig.savefig("training_hist.png")


def main():
    # --- LOAD DATA (Reusing your logic) ---
    num_classes = 3
    num_clusters = 15
    t_phi = 0.05  # Adjust this for more/less waviness (0.0 to 0.99)
    smoothing_sigma = 5.0
    psg_mapping = {}
    if num_classes == 2:
        psg_mapping = PSG_MAPPING_WS
    elif num_classes == 3:
        psg_mapping = PSG_MAPPING_WNR
    elif num_classes == 4:
        psg_mapping = PSG_MAPPING_WLDR
    psg_map = np.vectorize(lambda x: psg_mapping.get(x, x))

    file_dir = Path(__file__).parent
    subject_ids = ["1818471", "2638030"]
    set_name = "walch_et_al"

    walch_base = Path(file_dir.parent / f"data/{set_name}")
    accel_base = walch_base / "cleaned_accelerometer"
    psg_base = walch_base / "cleaned_psg"

    named_dfs = []
    for sid in subject_ids:
        df = pd.read_csv(accel_base / f"{sid}_cleaned_motion.out", sep=" ", header=None)
        df.columns = [pds.TIMESTAMP_COL, pds.X_COL, pds.Y_COL, pds.Z_COL]
        psg = pd.read_csv(psg_base / f"{sid}_cleaned_psg.out", sep=" ", header=None)
        psg.columns = [pds.TIMESTAMP_COL, pds.PSG_COL]
        named_dfs.append(pproc.NamedDF(sid, set_name, df, psg))

    psg_seconds = 30
    step_seconds = 30
    repeat_times = psg_seconds // step_seconds
    model_io = pproc.prepare_io(
        "spectrogram",
        named_dfs,
        feature_cache_dir=None,
        fs=HZ,
        window_seconds=32,
        window_step_seconds=step_seconds,
        target_x_length=repeat_times * 1024,
        target_y_length=1024,
    )
    sxx = model_io.X[0]  # (Time, Freq)
    y = model_io.y[0]
    psg_wldr = psg_map(y)
    if repeat_times > 1:
        psg_wldr = np.repeat(psg_wldr, repeat_times)
    scoring_trim_len = min(len(psg_wldr), len(sxx))

    print(f"Data Shape: {sxx.shape}, Range: [{sxx.min():.2e}, {sxx.max():.2e}]")

    # Run Improved Analysis
    # Note: We pass 'sxx' directly. We do NOT need the expensive autocov_tensor anymore.
    sim = analyze_and_plot(
        sxx_original=sxx - sxx.min(),
        saveto=Path(file_dir / f"{subject_ids[0]}_improved_regimes.png"),
        num_regimes=num_clusters,
        smoothing_sigma=smoothing_sigma,
        temporal_phi=t_phi,
        additional_scatter=psg_wldr / (num_classes - 1),
    )

    sim_alpha = sim.alphas_._numpy()
    sim_alpha = sim_alpha[:scoring_trim_len]
    psg_wldr = psg_wldr[:scoring_trim_len]
    sim_max_llh = np.argmax(sim_alpha, axis=-1)
    k_accs = np.zeros(num_classes)
    k_most_likely_cluster = np.zeros(num_classes)
    for k in range(num_classes):
        true_k = psg_wldr == k
        print(f"# true {k}: {np.sum(true_k)}")
        most_likely_p = 0
        max_k_acc = 0.0
        for p in range(num_clusters):
            pred_k = sim_max_llh == p

            k_acc = np.mean(pred_k[true_k]) if np.sum(true_k) > 0 else 0.0

            if k_acc > max_k_acc:
                most_likely_p = p
                max_k_acc = k_acc

        k_accs[k] = max_k_acc
        k_most_likely_cluster[k] = most_likely_p
    print("Highest shuffled-index accuracy:", k_accs)
    print("Most likely mapping:")
    for i, p in enumerate(k_most_likely_cluster):
        print(f"{i} → {p}")

    train_refinement(
        training_alpha=sim_alpha,
        training_y_true=psg_wldr,
        testing_alpha=sim.predict_alpha(model_io.X[1]),
        testing_y_true=psg_map(model_io.y[1]),
        num_classes=num_classes,
    )


if __name__ == "__main__":
    main()
