import abc
import numpy as np
import zipfile
import tempfile
import h5py
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union, List

import matplotlib.pyplot as plt
from scipy import stats

from pisces2.utils import extract_archive


# =============================================================================
# Dataclasses
# =============================================================================


@dataclass
class FixedGaussianKernel:
    """Container for fixed reference Gaussian kernel."""

    t: np.ndarray  # Time/index grid
    kernel: np.ndarray  # Kernel values
    sigma: float  # Sigma used
    n_points: int


@dataclass
class ETCKernelParams:
    """Container for EasyToClassify kernel parameters."""

    kernel: np.ndarray
    log_sigma: float
    log_A: float
    sigma: float
    A: float
    t: np.ndarray


@dataclass
class KernelAnalysisResult:
    """Container for kernel analysis results from multiple models."""

    kernels_ch0: np.ndarray  # Shape (n_models, n_points)
    kernels_ch1: Optional[np.ndarray]
    biases_ch0: np.ndarray
    biases_ch1: Optional[np.ndarray]
    model_paths: List[Path]
    cluster_labels_ch0: Optional[np.ndarray] = None
    cluster_labels_ch1: Optional[np.ndarray] = None


@dataclass
class KernelWeights:
    """Container for raw extracted model weights."""

    kernel: np.ndarray
    bias: Union[float, np.ndarray]


@dataclass
class TaylorTerms:
    """Container for Taylor series expansion terms at a specific operating point."""

    order: int
    p_ref: Union[float, np.ndarray]
    gradient: np.ndarray  # First derivative vector (Sensitivity)
    hessian: Optional[np.ndarray] = None  # Second derivative matrix (Curvature)


# =============================================================================
# Utility Functions
# =============================================================================


def gaussian(x: np.ndarray, amplitude: float, mean: float, std: float) -> np.ndarray:
    """Gaussian function."""
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std**2))


def generate_fixed_gaussian_kernel(n_points: int = 71) -> FixedGaussianKernel:
    """
    Generate a normalized Gaussian kernel for comparison.

    The kernel has sigma = n_points / 6, which places ~99.7% of the
    distribution within the kernel width (±3σ).
    """
    sigma = n_points / 6
    t = np.linspace(-3 * sigma, 3 * sigma, n_points)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= np.sum(kernel)  # Normalize

    return FixedGaussianKernel(t=t, kernel=kernel, sigma=sigma, n_points=n_points)


# =============================================================================
# Abstract Base Class
# =============================================================================


class KernelAnalyzer(abc.ABC):
    """Abstract base class for kernel analysis of classifier models."""

    @abc.abstractmethod
    def load_weights(self, path: Union[str, Path]) -> bool:
        """Load weights from a model file."""
        pass

    @abc.abstractmethod
    def compute_gradient(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """Compute the gradient (first-order term) at probability p."""
        pass

    @abc.abstractmethod
    def compute_hessian(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """Compute the Hessian (second-order term) at probability p."""
        pass


class LogRegAnalyzer(KernelAnalyzer):
    """
    Analyzer for Logistic Regression models.

    Formalizes the expansion:
    p(a) = p(0) + p(1-p) w^T a + 0.5 * p(1-p)(1-2p) a^T (w w^T) a + ...
    """

    def __init__(self):
        self.weights: Optional[KernelWeights] = None
        self.effective_kernel: Optional[np.ndarray] = (
            None  # w (difference between classes if binary)
        )

    def load_weights_from_cv_model(self, filepath: str | Path) -> bool:
        """
        Extract weights from Pisces2 CVModel save file, which contain the .keras weights and model config.
        """

        filepath = Path(filepath)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            extract_archive(filepath, tmpdir)

            # keras weights are saved in subdir of persistence zip
            keras_path = tmpdir / "weights" / "model.keras"
            return self.load_weights(keras_path)

    def load_weights(self, model_path: Union[str, Path]) -> bool:
        """
        Extract weights directly from .keras file (which is a zip archive) without loading the full model.
        Returns True if successful.
        """
        path = Path(model_path)
        if not path.exists():
            return False

        weights_dict = {}
        try:
            with zipfile.ZipFile(path, "r") as z:
                # Try to find the weights file.
                try:
                    weights_data = z.read("model.weights.h5")
                except KeyError:
                    # Fallback for different save formats if necessary
                    return False

                # Write to temp file and read with h5py
                # We use a temp file because h5py requires a filename (doesn't read from bytes directly)
                with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
                    tmp.write(weights_data)
                    tmp_path = tmp.name

                try:
                    with h5py.File(tmp_path, "r") as f:
                        # Access logic tailored for the project's specific Conv/LogReg structure
                        # usually "final_block/conv/vars/0" for kernel and "final_block/conv/vars/1" for bias
                        try:
                            kernel = f["final_block/conv/vars/0"][()]
                            bias = f["final_block/conv/vars/1"][()]
                            weights_dict["kernel"] = kernel
                            weights_dict["bias"] = bias
                        except KeyError:
                            # Try generic top-level search if specific path fails?
                            # For now, return False to indicate specific structure missing
                            pass
                finally:
                    if os.path.exists(tmp_path):
                        Path(tmp_path).unlink()

            if "kernel" in weights_dict:
                self.weights = KernelWeights(
                    kernel=weights_dict["kernel"], bias=weights_dict["bias"]
                )
                self._compute_effective_kernel()
                return True

            return False

        except Exception as e:
            print(f"Error reading {path}: {e}")
            return False

    def _compute_effective_kernel(self):
        """
        Process raw kernel into effective weight vector w.
        If output has 2 channels (binary classification), w = w_class0 - w_class1.
        If output has 1 channel, w = w_class0.
        """
        if self.weights is None:
            return

        k = self.weights.kernel

        # Squeeze generic dimensions (spatial dims usually 1 for global pooling or flattened inputs)
        # Target shape is (n_features, n_classes) or (n_features,)

        # Handle shapes like (kernel_width, 1, n_classes) or (kernel_width, n_classes)
        if k.ndim > 2:
            k = np.squeeze(k)

        if k.ndim == 2:
            if k.shape[1] == 2:
                # Binary classification with 2 output neurons
                # w = w0 - w1 (log-odds for class 0 vs class 1)
                self.effective_kernel = k[:, 0] - k[:, 1]
            elif k.shape[1] == 1:
                self.effective_kernel = k[:, 0]
            else:
                # Multiclass? For now treat column 0 as target
                self.effective_kernel = k[:, 0]
        elif k.ndim == 1:
            self.effective_kernel = k
        else:
            # Fallback
            self.effective_kernel = k.flatten()

    def compute_gradient(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """
        Compute gradient vector (sensitivity) at probability p.
        Formula: grad = p * (1 - p) * w
        """
        if self.effective_kernel is None:
            raise ValueError("Weights not loaded.")

        # Ensure shapes align for broadcasting
        # p can be scalar or array. w is vector (n_features,)
        # result should be (n_p, n_features) or (n_features,)

        w = self.effective_kernel

        if isinstance(p, np.ndarray):
            # p: (N,), w: (D,) -> result: (N, D)
            return np.outer(p * (1 - p), w)
        else:
            return (p * (1 - p)) * w

    def compute_hessian(
        self, p: Union[float, np.ndarray]
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Compute Hessian matrix (curvature) at probability p.
        Formula: H = p(1 - p)(1 - 2p) * (w @ w.T)

        Returns:
            If p is scalar: Matrix (D, D)
            If p is array: List of Matrices or Tensor (N, D, D)
        """
        if self.effective_kernel is None:
            raise ValueError("Weights not loaded.")

        w = self.effective_kernel
        W_outer = np.outer(w, w)  # (D, D)

        coef = p * (1 - p) * (1 - 2 * p)

        if isinstance(p, np.ndarray):
            # Result: (N, D, D)
            # Reshape coef for broadcasting: (N, 1, 1)
            return coef[:, np.newaxis, np.newaxis] * W_outer[np.newaxis, :, :]
        else:
            return coef * W_outer

    def get_taylor_terms(self, p: float, order: int = 2) -> TaylorTerms:
        """Get structured Taylor expansion terms."""
        grad = self.compute_gradient(p)
        hess = self.compute_hessian(p) if order >= 2 else None

        return TaylorTerms(order=order, p_ref=p, gradient=grad, hessian=hess)

    def get_effective_kernel(self) -> np.ndarray:
        """Return the effective kernel (w0 - w1 for binary)."""
        if self.effective_kernel is None:
            raise ValueError("Weights not loaded.")
        return self.effective_kernel

    @classmethod
    def analyze_model_directory(
        cls, model_dir: Path, n_clusters: int = 1
    ) -> KernelAnalysisResult:
        """
        Load and analyze all .keras models in a directory.

        Args:
            model_dir: Path to directory containing .keras model files
            n_clusters: Number of clusters for K-means clustering (1 = no clustering)

        Returns:
            KernelAnalysisResult containing kernels, biases, and optional cluster labels
        """
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Directory {model_dir} does not exist.")

        model_files = sorted(model_path.glob("*.keras"))
        if not model_files:
            raise FileNotFoundError(f"No .keras files found in {model_dir}")

        print(f"Found {len(model_files)} model files in {model_dir}")

        kernels_ch0 = []
        kernels_ch1 = []
        biases_ch0 = []
        biases_ch1 = []

        for mf in model_files:
            analyzer = cls()
            if not analyzer.load_weights(mf):
                continue

            k = analyzer.weights.kernel
            b = analyzer.weights.bias

            if k.ndim > 3:
                k = np.squeeze(k)

            if k.ndim == 2:
                if k.shape[1] == 2:
                    kernels_ch0.append(k[:, 0].flatten())
                    biases_ch0.append(b[0])
                    kernels_ch1.append(k[:, 1].flatten())
                    biases_ch1.append(b[1])
                elif k.shape[1] == 1:
                    kernels_ch0.append(k[:, 0].flatten())
                    biases_ch0.append(b[0])
                else:
                    kernels_ch0.append(k.flatten())
                    biases_ch0.append(b[0] if isinstance(b, (list, np.ndarray)) else b)
            elif k.ndim == 1:
                kernels_ch0.append(k)
                biases_ch0.append(b[0] if isinstance(b, (list, np.ndarray)) else b)
            elif k.ndim == 3:
                if k.shape[2] == 2:
                    kernels_ch0.append(k[:, 0, 0].flatten())
                    biases_ch0.append(b[0])
                    kernels_ch1.append(k[:, 0, 1].flatten())
                    biases_ch1.append(b[1])
                elif k.shape[2] == 1:
                    kernels_ch0.append(k[:, 0, 0].flatten())
                    biases_ch0.append(b[0])
            else:
                print(f"Unexpected kernel shape {k.shape} in {mf.name}")

        if not kernels_ch0:
            raise ValueError("No kernels extracted from models.")

        kernels_ch0 = np.array(kernels_ch0)
        kernels_ch1 = (
            np.array(kernels_ch1) if kernels_ch1 else None
        )
        biases_ch0 = np.array(biases_ch0)
        biases_ch1 = np.array(biases_ch1) if biases_ch1 else None

        print(f"Collected Ch0 kernels shape: {kernels_ch0.shape}")
        if kernels_ch1 is not None:
            print(f"Collected Ch1 kernels shape: {kernels_ch1.shape}")

        # Clustering
        labels_ch0 = None
        labels_ch1 = None

        if n_clusters > 1 and len(kernels_ch0) >= n_clusters:
            try:
                from sklearn.cluster import KMeans

                print(f"\nPerforming K-means clustering with {n_clusters} clusters...")

                kmeans_ch0 = KMeans(
                    n_clusters=n_clusters, random_state=0, n_init="auto"
                ).fit(kernels_ch0)
                labels_ch0 = kmeans_ch0.labels_

                if kernels_ch1 is not None and len(kernels_ch1) >= n_clusters:
                    kmeans_ch1 = KMeans(
                        n_clusters=n_clusters, random_state=0, n_init="auto"
                    ).fit(kernels_ch1)
                    labels_ch1 = kmeans_ch1.labels_
                elif kernels_ch1 is not None:
                    labels_ch1 = np.zeros(len(kernels_ch1), dtype=int)

                # Print cluster assignments
                print("\n--- Cluster Assignments ---")
                for i in range(n_clusters):
                    ch0_indices = np.where(labels_ch0 == i)[0]
                    print(
                        f"Cluster {i} (Ch0) has {len(ch0_indices)} models: {list(ch0_indices)}"
                    )
                if labels_ch1 is not None and len(labels_ch1) > 0:
                    for i in range(n_clusters):
                        ch1_indices = np.where(labels_ch1 == i)[0]
                        print(
                            f"Cluster {i} (Ch1) has {len(ch1_indices)} models: {list(ch1_indices)}"
                        )

            except ImportError:
                print(
                    "\nWARNING: scikit-learn is not installed. Cannot perform clustering."
                )
                print("Please install it: pip install scikit-learn\n")
        elif n_clusters > 1:
            print(
                f"\nNOTE: Number of models ({len(kernels_ch0)}) is less than n_clusters ({n_clusters}). Treating as 1 cluster."
            )

        return KernelAnalysisResult(
            kernels_ch0=kernels_ch0,
            kernels_ch1=kernels_ch1,
            biases_ch0=biases_ch0,
            biases_ch1=biases_ch1,
            model_paths=model_files,
            cluster_labels_ch0=labels_ch0,
            cluster_labels_ch1=labels_ch1,
        )


class ETCAnalyzer(KernelAnalyzer):
    """Analyzer for EasyToClassify models with TrainableGaussianSmoother."""

    def __init__(self, kernel_width: int = 71):
        self.kernel_width = kernel_width
        self.params: Optional[ETCKernelParams] = None

    def load_weights(self, path: Union[str, Path]) -> bool:
        """
        Extract ETC kernel parameters from .keras file.

        The TrainableGaussianSmoother stores log_sigma and log_A, and the kernel is:
            A * exp(-0.5 * t^2 / sigma^2)
        where t is a fixed grid based on the initial sigma_0 = kernel_width / 6.
        """
        model_path = Path(path)
        try:
            with zipfile.ZipFile(model_path, "r") as z:
                try:
                    weights_data = z.read("model.weights.h5")
                except KeyError:
                    return False

                with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
                    tmp.write(weights_data)
                    tmp_path = tmp.name

                try:
                    with h5py.File(tmp_path, "r") as f:
                        try:
                            log_sigma = f["layers/trainable_gaussian_smoother/vars/0"][
                                ()
                            ]
                            log_A = f["layers/trainable_gaussian_smoother/vars/1"][()]
                        except KeyError:
                            print(
                                f"Could not find trainable_gaussian_smoother keys in {model_path.name}"
                            )
                            return False
                finally:
                    if os.path.exists(tmp_path):
                        Path(tmp_path).unlink()

            # Compute the kernel from the learned parameters
            sigma_0 = self.kernel_width / 6.0
            t = np.linspace(-3 * sigma_0, 3 * sigma_0, self.kernel_width).astype(
                np.float32
            )

            sigma = float(np.exp(log_sigma))
            A = float(np.exp(log_A))
            kernel = A * np.exp(-0.5 * (t / sigma) ** 2)

            self.params = ETCKernelParams(
                kernel=kernel,
                log_sigma=float(log_sigma),
                log_A=float(log_A),
                sigma=sigma,
                A=A,
                t=t,
            )
            return True

        except Exception as e:
            print(f"Error reading ETC weights from {model_path}: {e}")
            return False

    def compute_gradient(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """
        Compute gradient for the ETC parametric kernel.

        For the Gaussian smoother, the gradient w.r.t. inputs follows
        the same form as LogReg since the smoother is applied before classification.
        """
        if self.params is None:
            raise ValueError("Weights not loaded.")
        w = self.params.kernel
        if isinstance(p, np.ndarray):
            return np.outer(p * (1 - p), w)
        else:
            return (p * (1 - p)) * w

    def compute_hessian(
        self, p: Union[float, np.ndarray]
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """Compute Hessian for the ETC parametric kernel."""
        if self.params is None:
            raise ValueError("Weights not loaded.")
        w = self.params.kernel
        W_outer = np.outer(w, w)
        coef = p * (1 - p) * (1 - 2 * p)
        if isinstance(p, np.ndarray):
            return coef[:, np.newaxis, np.newaxis] * W_outer[np.newaxis, :, :]
        else:
            return coef * W_outer

    @classmethod
    def analyze_model_directory(
        cls, model_dir: Path, kernel_width: int = 71
    ) -> List[ETCKernelParams]:
        """
        Load ETC params from all models in directory.

        Args:
            model_dir: Path to directory containing .keras model files
            kernel_width: Width of the Gaussian kernel

        Returns:
            List of ETCKernelParams for each successfully loaded model
        """
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Directory {model_dir} does not exist.")

        model_files = sorted(model_path.glob("*.keras"))
        if not model_files:
            raise FileNotFoundError(f"No .keras files found in {model_dir}")

        print(f"Found {len(model_files)} model files in {model_dir}")

        params_list = []
        for mf in model_files:
            analyzer = cls(kernel_width=kernel_width)
            if analyzer.load_weights(mf):
                params_list.append(analyzer.params)
                print(
                    f"  {mf.name}: sigma={analyzer.params.sigma:.4f}, A={analyzer.params.A:.6f}"
                )

        if not params_list:
            raise ValueError("No ETC kernels extracted.")

        return params_list


# =============================================================================
# Plotting Functions
# =============================================================================


def plot_kernel_analysis(
    result: KernelAnalysisResult,
    fixed_kernel: FixedGaussianKernel,
    output_path: Path,
    cluster_idx: int = 0,
) -> None:
    """
    Generate multi-panel kernel analysis plot.

    Args:
        result: KernelAnalysisResult from LogRegAnalyzer.analyze_model_directory
        fixed_kernel: Reference Gaussian kernel for comparison
        output_path: Path to save the figure
        cluster_idx: Which cluster to plot (if clustering was used)
    """
    t = fixed_kernel.t
    fixed_k = fixed_kernel.kernel
    n_points = fixed_kernel.n_points

    # Get cluster mask
    if result.cluster_labels_ch0 is not None:
        k_ch0_cluster = result.kernels_ch0[result.cluster_labels_ch0 == cluster_idx]
        if result.kernels_ch1 is not None and result.cluster_labels_ch1 is not None:
            k_ch1_cluster = result.kernels_ch1[
                result.cluster_labels_ch1 == cluster_idx
            ]
        else:
            k_ch1_cluster = np.array([])
        n_clusters = len(np.unique(result.cluster_labels_ch0))
    else:
        k_ch0_cluster = result.kernels_ch0
        k_ch1_cluster = result.kernels_ch1 if result.kernels_ch1 is not None else np.array([])
        n_clusters = 1

    if len(k_ch0_cluster) == 0:
        print(f"Skipping Cluster {cluster_idx}: No channel 0 kernels assigned.")
        return

    fig = plt.figure(figsize=(18, 12))
    title = "Kernel Analysis"
    if n_clusters > 1:
        title = f"Cluster {cluster_idx} Analysis ({len(k_ch0_cluster)} models)"
    fig.suptitle(title, fontsize=16)

    gs = fig.add_gridspec(2, 3)

    # 1. Mean Kernel Weights (Time Domain)
    ax1 = fig.add_subplot(gs[0, 0])
    mean_ch0 = np.mean(k_ch0_cluster, axis=0)
    ax1.plot(t, mean_ch0, marker="+", lw=2, ls="-", label="Mean Ch0")
    if len(k_ch1_cluster) > 0:
        mean_ch1 = np.mean(k_ch1_cluster, axis=0)
        ax1.plot(t, mean_ch1, marker="^", lw=2, ls="-", label="Mean Ch1")
    ax1.plot(t, fixed_k, color="red", lw=2, ls="--", label="Fixed (Target)")
    ax1.set_title("Mean Kernel Weights (Time Domain)")
    ax1.set_xlabel("Time/Index (centered)")
    ax1.set_ylabel("Weight Magnitude")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Activity-Gradient of Softmax Kernel
    ax2 = fig.add_subplot(gs[0, 1])
    if len(k_ch1_cluster) > 0:
        mean_ch1 = np.mean(k_ch1_cluster, axis=0)
    else:
        mean_ch1 = np.zeros_like(mean_ch0)
    mc0_1 = mean_ch0.reshape(-1, 1)
    mc1_1 = mean_ch1.reshape(-1, 1)
    p = np.linspace(0, 1, 500)
    grad = p * (1 - p) * (mc0_1 - mc1_1)

    for i in range(grad.shape[1]):
        ax2.plot(t, grad[:, i], color="blue")
        ax2.plot(
            t,
            (p * (1 - p) * fixed_k.reshape(-1, 1))[:, i],
            color="red",
            alpha=0.5,
        )
    ax2.set_title("Activity-Gradient of Softmax Kernel (Index-wise)")
    ax2.set_xlabel("Time/Index (centered)")
    ax2.grid(True, alpha=0.3)

    # 3. Frequency Domain (FFT)
    ax3 = fig.add_subplot(gs[0, 2])
    freqs = np.fft.rfftfreq(n_points)
    fft_mags_ch0 = [np.abs(np.fft.rfft(k)) for k in k_ch0_cluster]
    mean_fft_ch0 = np.mean(fft_mags_ch0, axis=0)
    ax3.plot(freqs, mean_fft_ch0, color="blue", label="Mean FFT Ch0")
    if len(k_ch1_cluster) > 0:
        fft_mags_ch1 = [np.abs(np.fft.rfft(k)) for k in k_ch1_cluster]
        mean_fft_ch1 = np.mean(fft_mags_ch1, axis=0)
        ax3.plot(freqs, mean_fft_ch1, color="orange", label="Mean FFT Ch1")
    fft_fixed = np.abs(np.fft.rfft(fixed_k))
    ax3.plot(freqs, fft_fixed, color="red", ls="--", label="Fixed FFT")
    ax3.set_title("Frequency Domain (smoothness check)")
    ax3.set_xlabel("Frequency")
    ax3.set_ylabel("Magnitude")
    ax3.set_yscale("log")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Global Weight Distribution Histogram
    ax4 = fig.add_subplot(gs[1, :])
    flat_ch0 = k_ch0_cluster.flatten()
    ax4.hist(
        flat_ch0,
        bins=100,
        density=True,
        alpha=0.5,
        color="blue",
        label="Ch0 Weights",
    )
    if len(k_ch1_cluster) > 0:
        flat_ch1 = k_ch1_cluster.flatten()
        ax4.hist(
            flat_ch1,
            bins=100,
            density=True,
            alpha=0.5,
            color="orange",
            label="Ch1 Weights",
        )
    ax4.hist(
        fixed_k,
        bins=30,
        density=True,
        alpha=0.5,
        color="red",
        label="Fixed (ETC) Weights",
    )
    mu, sigma_dist = stats.norm.fit(flat_ch0)
    x_dist = np.linspace(flat_ch0.min(), flat_ch0.max(), 1000)
    pdf = stats.norm.pdf(x_dist, mu, sigma_dist)
    ax4.plot(
        x_dist,
        pdf,
        "b-",
        lw=2,
        label=f"Ch0 Fit ($\\mu$={mu:.2f}, $\\sigma$={sigma_dist:.2f})",
    )
    ax4.set_title("Global Weight Distribution")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Analysis plot saved to: {output_path}")

    # Print textual analysis
    print(f"\n--- Deep Analysis Report (Cluster {cluster_idx}) ---")
    print(f"Total Models in Cluster: {len(k_ch0_cluster)}")
    print(f"Kernel Size: {n_points}")
    print(f"Ch0 Global Mean: {np.mean(flat_ch0):.4f}, Std: {np.std(flat_ch0):.4f}")
    if len(k_ch1_cluster) > 0:
        print(
            f"Ch1 Global Mean: {np.mean(flat_ch1):.4f}, Std: {np.std(flat_ch1):.4f}"
        )

    diffs_ch0 = np.abs(np.diff(k_ch0_cluster, axis=1)).mean()
    diffs_fixed = np.abs(np.diff(fixed_k)).mean()
    print(f"Smoothness Metric (Mean Abs Diff):")
    print(f"  Ch0: {diffs_ch0:.4f}")
    if len(k_ch1_cluster) > 0:
        diffs_ch1 = np.abs(np.diff(k_ch1_cluster, axis=1)).mean()
        print(f"  Ch1: {diffs_ch1:.4f}")
    print(f"  Fixed: {diffs_fixed:.4f}")


def plot_etc_kernel_analysis(
    etc_params: List[ETCKernelParams],
    fixed_kernel: FixedGaussianKernel,
    output_path: Path,
) -> None:
    """
    Generate ETC kernel analysis plot.

    Args:
        etc_params: List of ETCKernelParams from ETCAnalyzer.analyze_model_directory
        fixed_kernel: Reference Gaussian kernel for comparison
        output_path: Path to save the figure
    """
    trained_kernels = np.array([p.kernel for p in etc_params])
    sigmas = np.array([p.sigma for p in etc_params])
    amplitudes = np.array([p.A for p in etc_params])
    t = etc_params[0].t
    kernel_width = len(t)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("EasyToClassify Kernel Analysis: Trained vs Fixed", fontsize=14)

    # 1. Kernel overlay (spaghetti + mean)
    ax1 = axes[0, 0]
    for i, k in enumerate(trained_kernels):
        ax1.plot(t, k, alpha=0.3, color="blue", label="Trained" if i == 0 else None)
    mean_trained = np.mean(trained_kernels, axis=0)
    ax1.plot(t, mean_trained, color="blue", lw=2, label="Mean Trained")
    ax1.plot(t, fixed_kernel.kernel, color="red", lw=2, ls="--", label="Fixed (Initial)")
    ax1.set_title("Kernel Weights (Time Domain)")
    ax1.set_xlabel("Time (centered)")
    ax1.set_ylabel("Weight")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Sigma distribution
    ax2 = axes[0, 1]
    sigma_0 = kernel_width / 6.0
    ax2.hist(
        sigmas,
        bins=max(10, len(sigmas) // 2),
        alpha=0.7,
        color="blue",
        edgecolor="black",
    )
    ax2.axvline(sigma_0, color="red", ls="--", lw=2, label=f"Initial σ₀={sigma_0:.2f}")
    ax2.axvline(
        np.mean(sigmas),
        color="blue",
        ls="-",
        lw=2,
        label=f"Mean σ={np.mean(sigmas):.2f}",
    )
    ax2.set_title("Learned Sigma Distribution")
    ax2.set_xlabel("σ (sigma)")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Amplitude distribution
    ax3 = axes[1, 0]
    initial_kernel_unnorm = np.exp(-0.5 * (t / sigma_0) ** 2)
    initial_A = 1.0 / np.sum(initial_kernel_unnorm)
    ax3.hist(
        amplitudes,
        bins=max(10, len(amplitudes) // 2),
        alpha=0.7,
        color="blue",
        edgecolor="black",
    )
    ax3.axvline(
        initial_A, color="red", ls="--", lw=2, label=f"Initial A={initial_A:.4f}"
    )
    ax3.axvline(
        np.mean(amplitudes),
        color="blue",
        ls="-",
        lw=2,
        label=f"Mean A={np.mean(amplitudes):.4f}",
    )
    ax3.set_title("Learned Amplitude Distribution")
    ax3.set_xlabel("A (amplitude)")
    ax3.set_ylabel("Count")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. FFT comparison
    ax4 = axes[1, 1]
    freqs = np.fft.rfftfreq(kernel_width)
    fft_fixed = np.abs(np.fft.rfft(fixed_kernel.kernel))
    fft_trained_mean = np.abs(np.fft.rfft(mean_trained))
    ax4.plot(freqs, fft_fixed, color="red", ls="--", lw=2, label="Fixed FFT")
    ax4.plot(freqs, fft_trained_mean, color="blue", lw=2, label="Mean Trained FFT")
    ax4.set_title("Frequency Domain")
    ax4.set_xlabel("Frequency")
    ax4.set_ylabel("Magnitude")
    ax4.set_yscale("log")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\nETC kernel analysis saved to: {output_path}")

    # Summary statistics
    print("\n--- ETC Kernel Analysis Summary ---")
    print(f"Number of models: {len(trained_kernels)}")
    print(f"Initial σ₀: {sigma_0:.4f}")
    print(
        f"Learned σ: mean={np.mean(sigmas):.4f}, std={np.std(sigmas):.4f}, range=[{np.min(sigmas):.4f}, {np.max(sigmas):.4f}]"
    )
    print(f"Initial A: {initial_A:.6f}")
    print(
        f"Learned A: mean={np.mean(amplitudes):.6f}, std={np.std(amplitudes):.6f}, range=[{np.min(amplitudes):.6f}, {np.max(amplitudes):.6f}]"
    )


def plot_cluster_mapping(
    result: KernelAnalysisResult,
    output_path: Path,
) -> None:
    """
    Plot kernel index to cluster mapping.

    Args:
        result: KernelAnalysisResult with cluster labels
        output_path: Path to save the figure
    """
    if result.cluster_labels_ch0 is None:
        print("No cluster labels available. Skipping cluster mapping plot.")
        return

    labels_ch0 = result.cluster_labels_ch0
    labels_ch1 = result.cluster_labels_ch1
    n_models = len(labels_ch0)
    n_clusters = len(np.unique(labels_ch0))

    fig, ax = plt.subplots(figsize=(12, max(6, n_clusters)))
    x_indices = np.arange(n_models)
    ax.scatter(x_indices, labels_ch0, label="Channel 0", marker="o", alpha=0.7)
    if labels_ch1 is not None and len(labels_ch1) > 0:
        ax.scatter(x_indices, labels_ch1, label="Channel 1", marker="x", alpha=0.7)
    ax.set_title("Kernel Index to Cluster Mapping")
    ax.set_xlabel("Kernel Index (e.g., LOO Split)")
    ax.set_ylabel("Assigned Cluster ID")
    ax.set_yticks(np.arange(n_clusters))
    ax.set_xticks(np.arange(n_models))
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Cluster mapping plot saved to: {output_path}")
