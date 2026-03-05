import abc
import numpy as np
import zipfile
import tempfile
import h5py
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict

import matplotlib.pyplot as plt
from pisces2.models.weaver_lstm import LocalGlobalLSTM
from pisces2.models import load_model
from pisces2.models.easy_to_classify_wake import GaussianSmoothingLayer
from scipy import stats


# =============================================================================
# Constants
# =============================================================================

# Default window half-widths for LSTM receptive field analysis
DEFAULT_WINDOW_HALF_SIZES: List[int] = [2, 5, 10, 20, 30, 40, 50]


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
# LSTM-specific Dataclasses
# =============================================================================


@dataclass
class TemporalKernel:
    """
    Container for temporal Jacobian at a specific output timestep.

    For sequence-to-sequence LSTM with input x ∈ ℝ^{T×D} and output p ∈ ℝ^{T'×C}:
        J_{t',c}[s,d] = ∂p_{t',c}/∂x_{s,d}

    This tells us how the probability at output time t' for class c depends on
    input at time s, dimension d.
    """

    output_time: int  # t' - the output timestep being analyzed
    class_idx: int  # c - which class probability
    window_start: int  # Start of input window (inclusive)
    window_end: int  # End of input window (exclusive)
    jacobian: np.ndarray  # Shape: (window_size, D) - the sensitivity matrix
    input_times: np.ndarray  # Actual input time indices corresponding to jacobian rows


@dataclass
class TemporalReceptiveField:
    """
    Container for aggregated temporal sensitivity analysis across multiple output timesteps.

    Captures how sensitivity varies with temporal lag and provides statistics.
    """

    output_times: np.ndarray  # Which output timesteps were sampled
    class_idx: int  # Which class probability
    window_half_width: int  # W - half-width of temporal window
    jacobians: np.ndarray  # Shape: (n_output_times, 2*W+1, D) - all Jacobians
    mean_sensitivity: np.ndarray  # Shape: (2*W+1, D) - mean across output times
    std_sensitivity: np.ndarray  # Shape: (2*W+1, D) - std across output times


@dataclass
class LSTMKernelAnalysisResult:
    """
    Container for complete LSTM kernel analysis results.
    """

    model_path: Optional[Path]  # Path to model weights if loaded from file
    receptive_fields: Dict[int, TemporalReceptiveField]  # Keyed by class_idx
    reference_input: np.ndarray  # The input used for analysis
    reference_output: np.ndarray  # Model output at reference input
    convergence_data: Optional[Dict[int, float]] = None  # Window size -> kernel energy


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

    def load_weights_from_pisces(self, filepath: str | Path) -> bool:
        """
        Extract weights from Pisces2 .pisces save file using the load_model registry.
        """
        filepath = Path(filepath)

        # Load the full model using the registry
        model = load_model(filepath)

        # Extract weights from the Keras model's final layer
        if hasattr(model, "model") and model.model is not None:
            keras_model = model.model

            # Find the final conv layer and extract its weights
            for layer in keras_model.layers:
                if hasattr(layer, "get_weights"):
                    weights = layer.get_weights()
                    if len(weights) >= 2 and ("conv" in layer.name.lower() or "block" in layer.name.lower()):
                        # Found a conv layer with kernel and bias
                        self.weights = KernelWeights(kernel=weights[0], bias=weights[1])
                        self._compute_effective_kernel()
                        return True
        else:
            print("Model does not have .model")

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
        Load and analyze all .pisces models in a directory.

        Args:
            model_dir: Path to directory containing .pisces model files
            n_clusters: Number of clusters for K-means clustering (1 = no clustering)

        Returns:
            KernelAnalysisResult containing kernels, biases, and optional cluster labels
        """
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Directory {model_dir} does not exist.")

        model_files = sorted(model_path.glob("*.pisces"))
        if not model_files:
            raise FileNotFoundError(f"No .pisces files found in {model_dir}")

        print(f"Found {len(model_files)} model files in {model_dir}")

        kernels_ch0 = []
        kernels_ch1 = []
        biases_ch0 = []
        biases_ch1 = []

        for mf in model_files:
            analyzer = cls()
            if not analyzer.load_weights_from_pisces(mf):
                continue

            print(">> weights loaded")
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
        kernels_ch1 = np.array(kernels_ch1) if kernels_ch1 else None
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
    """Analyzer for EasyToClassify models with GaussianSmoothingLayer."""

    def __init__(self, kernel_width: int = 71):
        self.kernel_width = kernel_width
        self.params: Optional[ETCKernelParams] = None

    def load_weights_from_pisces(self, filepath: str | Path) -> bool:
        """
        Extract weights from Pisces2 .pisces save file using the load_model registry.
        """
        filepath = Path(filepath)

        # Load the full model using the registry
        model = load_model(filepath)

        # Extract trainable Gaussian smoother parameters from the Keras model
        if hasattr(model, "model") and model.model is not None:
            keras_model = model.model

            # Find the GaussianSmoothingLayer layer
            for layer in keras_model.layers:
                if (
                    "gaussian" in layer.name.lower()
                    or "smoother" in layer.name.lower()
                ):
                    layer: GaussianSmoothingLayer
                    weights = layer.get_weights()
                    if len(weights) >= 2:
                        half_sigma = float(weights[0])
                        a = float(weights[1])

                        # Compute the kernel from the learned parameters
                        sigma = GaussianSmoothingLayer._get_sigma(layer.kernel_width, half_sigma)
                        t = GaussianSmoothingLayer._get_x(layer.kernel_width, half_sigma)
                        kernel = GaussianSmoothingLayer._compute_gaussian_kernel(layer.kernel_width, half_sigma, a)

                        self.params = ETCKernelParams(
                            kernel=kernel,
                            sigma=sigma,
                            A=a,
                            t=t,
                        )
                        return True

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
            model_dir: Path to directory containing .pisces model files
            kernel_width: Width of the Gaussian kernel

        Returns:
            List of ETCKernelParams for each successfully loaded model
        """
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Directory {model_dir} does not exist.")

        model_files = sorted(model_path.glob("*.pisces"))
        if not model_files:
            raise FileNotFoundError(f"No .pisces files found in {model_dir}")

        print(f"Found {len(model_files)} model files in {model_dir}")

        params_list = []
        for mf in model_files:
            analyzer = cls(kernel_width=kernel_width)
            if analyzer.load_weights_from_pisces(mf):
                params_list.append(analyzer.params)
                print(
                    f"  {mf.name}: sigma={analyzer.params.sigma:.4f}, A={analyzer.params.A:.6f}"
                )

        if not params_list:
            raise ValueError("No ETC kernels extracted.")

        return params_list


class LSTMAnalyzer(KernelAnalyzer):
    """
    Analyzer for LocalGlobalLSTM using GradientTape for temporal Jacobians.

    Computes temporal Jacobians J_{t',c}[s,d] = ∂p_{t',c}/∂x_{s,d} which capture
    how the probability at output time t' for class c depends on input at time s.

    The analysis is performed in probability space (∂p/∂x) to match the LogReg
    analysis and provide interpretable "change in predicted probability" values.
    """

    def __init__(self, model=None, verbose: bool = True):
        """
        Initialize the LSTM analyzer.

        Args:
            model: Optional LocalGlobalLSTM model instance. If None, must call
                   load_weights() before analysis.
            verbose: Whether to show progress bars and status messages.
        """
        self.model: "LocalGlobalLSTM" = model
        self._model_path: Optional[Path] = None
        self.verbose = verbose

    def _compute_jacobians_batch(
        self,
        x: np.ndarray,
        output_times: np.ndarray,
        class_idx: int,
    ) -> np.ndarray:
        """
        Compute Jacobians for multiple output timesteps using individual gradient calls.

        Note: We use individual tape.gradient calls instead of tape.jacobian because
        tape.jacobian has a bug with recurrent models where it only returns correct
        gradients for the first timestep and zeros for all others.

        Args:
            x: Input tensor of shape (1, T, D)
            output_times: Array of output timesteps to compute gradients for
            class_idx: Class index c

        Returns:
            Jacobians of shape (n_output_times, T_in, D)
        """
        import tensorflow as tf

        x_tf = tf.constant(x, dtype=tf.float32)
        jacobians = []

        # Compute gradient for each output timestep individually
        for t in output_times:
            with tf.GradientTape() as tape:
                tape.watch(x_tf)
                logits = self.model(x_tf, training=False)
                probs = tf.nn.softmax(logits, axis=-1)
                # Select the specific output probability
                target_prob = probs[0, t, class_idx]

            grad = tape.gradient(target_prob, x_tf)
            if grad is not None:
                jacobians.append(grad.numpy()[0])
            else:
                jacobians.append(np.zeros((x.shape[1], x.shape[2])))

        return np.array(jacobians)  # (n_output_times, T_in, D)

    def compute_jacobian_at_timestep(
        self,
        x: np.ndarray,
        output_time: int,
        class_idx: int,
        window_half_width: int,
    ) -> TemporalKernel:
        """
        Compute the temporal Jacobian for a specific output timestep within a window.

        Args:
            x: Input array of shape (T, D) or (1, T, D)
            output_time: Output timestep t' to analyze
            class_idx: Which class probability to differentiate
            window_half_width: Half-width W of the temporal window around t'

        Returns:
            TemporalKernel containing the windowed Jacobian
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_weights() first.")

        # Ensure batch dimension
        if x.ndim == 2:
            x = x[np.newaxis, ...]  # (1, T, D)

        T_in = x.shape[1]

        # Compute full Jacobian
        full_jacobian = self._compute_jacobian_tf(x, output_time, class_idx)

        # Map output time to input time (accounting for downsampling)
        # For LocalGlobalLSTM, output is downsampled by time_downsample_rate
        downsample_rate = getattr(self.model, "time_downsample_rate", 1)
        # The output at time t' corresponds to input window around t' * downsample_rate
        input_center = output_time * downsample_rate + downsample_rate // 2

        # Compute window bounds
        window_start = max(0, input_center - window_half_width)
        window_end = min(T_in, input_center + window_half_width + 1)

        # Extract windowed Jacobian
        windowed_jacobian = full_jacobian[window_start:window_end, :]
        input_times = np.arange(window_start, window_end)

        return TemporalKernel(
            output_time=output_time,
            class_idx=class_idx,
            window_start=window_start,
            window_end=window_end,
            jacobian=windowed_jacobian,
            input_times=input_times,
        )

    def compute_receptive_field(
        self,
        x: np.ndarray,
        class_idx: int,
        window_half_width: int,
        n_output_samples: int = 10,
        output_times: Optional[np.ndarray] = None,
    ) -> TemporalReceptiveField:
        """
        Compute the temporal receptive field by sampling multiple output timesteps.

        Args:
            x: Input array of shape (T, D) or (1, T, D)
            class_idx: Which class probability to analyze
            window_half_width: Half-width W of temporal windows
            n_output_samples: Number of output timesteps to sample
            output_times: Optional specific output times to use (overrides n_output_samples)

        Returns:
            TemporalReceptiveField with aggregated statistics
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_weights() first.")

        # Ensure batch dimension
        if x.ndim == 2:
            x = x[np.newaxis, ...]

        # Get output sequence length
        with np.errstate(all="ignore"):
            test_output = self.model(x, training=False)
        T_out = test_output.shape[1]
        T_in = x.shape[1]

        # Determine which output times to sample
        if output_times is None:
            # Sample evenly across middle portion (avoid edges)
            margin = max(1, T_out // 10)
            output_times = np.linspace(
                margin, T_out - margin - 1, n_output_samples, dtype=int
            )
        else:
            output_times = np.asarray(output_times)

        window_size = 2 * window_half_width + 1
        D = x.shape[2]
        downsample_rate = getattr(self.model, "time_downsample_rate", 1)

        # Compute Jacobians using individual gradient calls (more reliable than tape.jacobian)
        if self.verbose:
            print(f"    Computing Jacobians for class {class_idx}...")
        full_jacobians = self._compute_jacobians_batch(x, output_times, class_idx)
        # full_jacobians shape: (n_output_times, T_in, D)

        jacobians = []
        for i, t_out in enumerate(output_times):
            input_center = t_out * downsample_rate + downsample_rate // 2

            window_start = max(0, input_center - window_half_width)
            window_end = min(T_in, input_center + window_half_width + 1)

            windowed_jac = full_jacobians[i, window_start:window_end, :]

            aligned_jac = np.zeros((window_size, D))
            actual_size = windowed_jac.shape[0]

            rel_start = window_start - (input_center - window_half_width)
            rel_end = rel_start + actual_size

            src_start = max(0, -rel_start)
            src_end = actual_size - max(0, rel_end - window_size)
            dst_start = max(0, rel_start)
            dst_end = min(window_size, rel_end)

            if src_end > src_start and dst_end > dst_start:
                aligned_jac[dst_start:dst_end, :] = windowed_jac[src_start:src_end, :]

            jacobians.append(aligned_jac)

        jacobians = np.array(jacobians)  # (n_output_times, window_size, D)

        return TemporalReceptiveField(
            output_times=output_times,
            class_idx=class_idx,
            window_half_width=window_half_width,
            jacobians=jacobians,
            mean_sensitivity=np.mean(jacobians, axis=0),
            std_sensitivity=np.std(jacobians, axis=0),
        )

    def analyze_kernel_convergence(
        self,
        x: np.ndarray,
        class_idx: int,
        window_sizes: List[int],
        output_time: Optional[int] = None,
    ) -> Dict[int, float]:
        """
        Analyze how kernel energy changes with window size.

        As the window grows, the total Jacobian energy should plateau once
        the effective receptive field is captured.

        Args:
            x: Input array of shape (T, D) or (1, T, D)
            class_idx: Which class to analyze
            window_sizes: List of window half-widths to test
            output_time: Specific output time to analyze (default: middle)

        Returns:
            Dictionary mapping window_size -> total Jacobian energy (Frobenius norm)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_weights() first.")

        if x.ndim == 2:
            x = x[np.newaxis, ...]

        # Default to middle output time
        if output_time is None:
            test_output = self.model(x, training=False)
            T_out = test_output.shape[1]
            output_time = T_out // 2

        convergence = {}
        for W in window_sizes:
            kernel = self.compute_jacobian_at_timestep(x, output_time, class_idx, W)
            # Frobenius norm as measure of "kernel energy"
            energy = np.linalg.norm(kernel.jacobian, "fro")
            convergence[W] = float(energy)

        return convergence

    def compute_gradient(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """
        Compute a representative gradient for ABC compliance.

        For LSTM, returns the mean Jacobian across output timesteps, aggregated
        over the temporal dimension. This provides a feature-level sensitivity measure.

        Note: This is an approximation since LSTM sensitivity varies by timestep.
        For detailed analysis,  compute_receptive_field() instead.

        Args:
            p: Operating probability (used for weighting, similar to LogReg)

        Returns:
            Aggregated gradient vector of shape (D,)
        """
        raise NotImplementedError(
            "compute_gradient() requires an input tensor. For LSTM analysis, "
            "use compute_jacobian_at_timestep() or compute_receptive_field() "
            "which take explicit inputs."
        )

    def compute_hessian(self, p: Union[float, np.ndarray]) -> np.ndarray:
        """
        Compute Gauss-Newton approximation of the Hessian.

        For LSTM, we use H ≈ J^T J which captures the main curvature direction
        efficiently (O(TD) instead of O(T²D²) for full Hessian).

        Note: This is a Gauss-Newton approximation, not the exact Hessian.

        Args:
            p: Operating probability (not used directly for LSTM)

        Returns:
            Gauss-Newton Hessian approximation
        """
        raise NotImplementedError(
            "compute_hessian() requires an input tensor. For LSTM analysis, "
            "compute the Jacobian first using compute_jacobian_at_timestep() "
            "then form H ≈ J^T J manually."
        )

    def compute_gauss_newton_hessian(
        self,
        x: np.ndarray,
        output_time: int,
        class_idx: int,
    ) -> np.ndarray:
        """
        Compute the Gauss-Newton approximation of the Hessian: H ≈ J^T J.

        This approximation is efficient and captures the dominant curvature
        direction for the specific output.

        Args:
            x: Input array of shape (T, D) or (1, T, D)
            output_time: Output timestep t' to analyze
            class_idx: Which class probability

        Returns:
            Gauss-Newton Hessian of shape (T*D, T*D) or windowed version
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_weights() first.")

        if x.ndim == 2:
            x = x[np.newaxis, ...]

        # Get full Jacobian
        jacobian = self._compute_jacobian_tf(x, output_time, class_idx)
        # Flatten to vector: (T*D,)
        J_flat = jacobian.flatten()
        # Gauss-Newton: H ≈ J^T J (outer product since J is 1D here)
        H_gn = np.outer(J_flat, J_flat)

        return H_gn

    def analyze(
        self,
        x: np.ndarray,
        window_half_widths: List[int] = None,
        n_output_samples: int = 10,
        class_indices: Optional[List[int]] = None,
        compute_convergence: bool = True,
    ) -> LSTMKernelAnalysisResult:
        """
        Perform full LSTM kernel analysis.

        Args:
            x: Input array of shape (T, D), (1, T, D), or (N, T, D)
               If N > 1, results are aggregated across all N samples
            window_half_widths: Window sizes for receptive field analysis
                               Default: [100, 500, 1000, 2000]
            n_output_samples: Number of output timesteps to sample
            class_indices: Which classes to analyze (default: all)
            compute_convergence: Whether to compute convergence data (slower)

        Returns:
            LSTMKernelAnalysisResult with receptive fields and convergence data
            If N > 1, receptive fields contain aggregated statistics across all samples
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_weights() first.")

        if window_half_widths is None:
            window_half_widths = DEFAULT_WINDOW_HALF_SIZES

        if x.ndim == 2:
            x = x[np.newaxis, ...]

        n_samples = x.shape[0]

        # Check if we need to aggregate across multiple samples
        if n_samples > 1:
            if self.verbose:
                print(f"  Analyzing {n_samples} samples...")

            # Analyze each sample individually
            sample_results = []
            for i in range(n_samples):
                if self.verbose:
                    print(f"    Sample {i+1}/{n_samples}...")
                sample_x = x[i:i+1]  # Keep batch dimension
                sample_result = self._analyze_single(
                    sample_x,
                    window_half_widths,
                    n_output_samples,
                    class_indices,
                    compute_convergence,
                )
                sample_results.append(sample_result)

            # Aggregate results across all samples
            if self.verbose:
                print(f"  Aggregating results across {n_samples} samples...")
            return self._aggregate_results(sample_results, window_half_widths, x)

        else:
            # Single sample, process normally
            return self._analyze_single(
                x, window_half_widths, n_output_samples, class_indices, compute_convergence
            )

    def _analyze_single(
        self,
        x: np.ndarray,
        window_half_widths: List[int],
        n_output_samples: int,
        class_indices: Optional[List[int]],
        compute_convergence: bool,
    ) -> LSTMKernelAnalysisResult:
        """
        Analyze a single input sample (internal method).

        Args:
            x: Input array of shape (1, T, D)
            window_half_widths: Window sizes for receptive field analysis
            n_output_samples: Number of output timesteps to sample
            class_indices: Which classes to analyze
            compute_convergence: Whether to compute convergence data

        Returns:
            LSTMKernelAnalysisResult for the single sample
        """
        # Get model output for reference
        reference_output = self.model(x, training=False).numpy()[0]
        num_classes = reference_output.shape[-1]

        if class_indices is None:
            class_indices = list(range(num_classes))

        # Compute receptive fields for each class using vectorized Jacobian
        # This computes the full Jacobian once per class, which is efficient
        receptive_fields = {}
        max_window = max(window_half_widths)

        for c in class_indices:
            rf = self.compute_receptive_field(
                x, c, max_window, n_output_samples=n_output_samples
            )
            receptive_fields[c] = rf

        # Analyze convergence - extract from the full Jacobian we already computed
        convergence_data = {}
        if compute_convergence:
            for c in class_indices:
                rf = receptive_fields[c]
                conv = {}
                # Compute energy for each window size from the stored jacobians
                center = rf.window_half_width
                for W in window_half_widths:
                    # Extract sub-window from the full window
                    start = center - W
                    end = center + W + 1
                    if start >= 0 and end <= rf.jacobians.shape[1]:
                        sub_jac = rf.mean_sensitivity[start:end, :]
                        conv[W] = float(np.linalg.norm(sub_jac, "fro"))
                    else:
                        # Window larger than what we have - use full
                        conv[W] = float(np.linalg.norm(rf.mean_sensitivity, "fro"))
                convergence_data[c] = conv

        return LSTMKernelAnalysisResult(
            model_path=self._model_path,
            receptive_fields=receptive_fields,
            reference_input=x[0],  # Remove batch dim
            reference_output=reference_output,
            convergence_data=convergence_data if compute_convergence else None,
        )

    def _aggregate_results(
        self,
        sample_results: List[LSTMKernelAnalysisResult],
        window_half_widths: List[int],
        x_all: np.ndarray,
    ) -> LSTMKernelAnalysisResult:
        """
        Aggregate results from multiple samples (internal method).

        Args:
            sample_results: List of results from individual samples
            window_half_widths: Window sizes used
            x_all: Full batch of input samples (N, T, D)

        Returns:
            Aggregated LSTMKernelAnalysisResult
        """
        n_samples = len(sample_results)

        # Get number of classes from first result
        num_classes = len(sample_results[0].receptive_fields)

        # Aggregate receptive fields for each class
        aggregated_receptive_fields = {}
        for class_idx in range(num_classes):
            # Collect all receptive fields for this class across samples
            all_mean_sensitivities = []
            all_jacobians = []

            for sample_result in sample_results:
                if class_idx in sample_result.receptive_fields:
                    rf = sample_result.receptive_fields[class_idx]
                    all_mean_sensitivities.append(rf.mean_sensitivity)
                    # Collect individual jacobians for aggregation
                    all_jacobians.append(rf.jacobians)

            if all_mean_sensitivities:
                # Average the mean sensitivities across all samples
                avg_mean_sensitivity = np.mean(all_mean_sensitivities, axis=0)
                # Compute std across samples (variability between samples)
                std_across_samples = np.std(all_mean_sensitivities, axis=0)

                # Use the receptive field from the first sample as a template
                rf_template = sample_results[0].receptive_fields[class_idx]

                # Stack all jacobians from all samples
                stacked_jacobians = np.concatenate(all_jacobians, axis=0)

                # Create an aggregated receptive field
                aggregated_rf = TemporalReceptiveField(
                    output_times=rf_template.output_times,
                    class_idx=class_idx,
                    window_half_width=rf_template.window_half_width,
                    jacobians=stacked_jacobians,
                    mean_sensitivity=avg_mean_sensitivity,
                    std_sensitivity=std_across_samples,
                )
                aggregated_receptive_fields[class_idx] = aggregated_rf

        # Aggregate convergence data
        aggregated_convergence = {}
        if sample_results[0].convergence_data:
            for class_idx in range(num_classes):
                aggregated_convergence[class_idx] = {}
                for W in window_half_widths:
                    energies = []
                    for sample_result in sample_results:
                        if sample_result.convergence_data and class_idx in sample_result.convergence_data:
                            conv = sample_result.convergence_data[class_idx]
                            if W in conv:
                                energies.append(conv[W])
                    if energies:
                        aggregated_convergence[class_idx][W] = float(np.mean(energies))

        # Use the reference output from the first sample
        reference_output = sample_results[0].reference_output

        return LSTMKernelAnalysisResult(
            model_path=self._model_path,
            receptive_fields=aggregated_receptive_fields,
            reference_input=x_all,  # Keep all samples
            reference_output=reference_output,
            convergence_data=aggregated_convergence if aggregated_convergence else None,
        )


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
            k_ch1_cluster = result.kernels_ch1[result.cluster_labels_ch1 == cluster_idx]
        else:
            k_ch1_cluster = np.array([])
        n_clusters = len(np.unique(result.cluster_labels_ch0))
    else:
        k_ch0_cluster = result.kernels_ch0
        k_ch1_cluster = (
            result.kernels_ch1 if result.kernels_ch1 is not None else np.array([])
        )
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
    ax2.plot(t, mc0_1 - mc1_1, color="blue")

    # for i in range(grad.shape[1]):
    #     ax2.plot(t, grad[:, i], color="blue")
        # ax2.plot(
        #     t,
        #     (p * (1 - p) * fixed_k.reshape(-1, 1))[:, i],
        #     color="red",
        #     alpha=0.5,
        # )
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
        print(f"Ch1 Global Mean: {np.mean(flat_ch1):.4f}, Std: {np.std(flat_ch1):.4f}")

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
    ax1.plot(
        t, fixed_kernel.kernel, color="red", lw=2, ls="--", label="Fixed (Initial)"
    )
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
    initial_A = 1.0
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


def plot_taylor_expansion_analysis(
    result: KernelAnalysisResult,
    fixed_kernel: FixedGaussianKernel,
    output_path: Path,
    p_values: List[float] = None,
    cluster_idx: int = 0,
) -> None:
    """
    Visualize Taylor expansion terms including Hessian analysis.

    This plot shows:
    1. Hessian heatmap at selected operating point p
    2. How the Hessian scaling coefficient varies with p
    3. Eigenvalue spectrum comparison (trained vs fixed)
    4. Effective curvature direction (principal eigenvector)

    Args:
        result: KernelAnalysisResult from LogRegAnalyzer.analyze_model_directory
        fixed_kernel: Reference Gaussian kernel for comparison
        output_path: Path to save the figure
        p_values: Operating points to analyze (default: [0.3, 0.5, 0.7])
        cluster_idx: Which cluster to plot (if clustering was used)
    """
    if p_values is None:
        p_values = [0.3, 0.5, 0.7]

    t = fixed_kernel.t
    fixed_k = fixed_kernel.kernel
    n_points = fixed_kernel.n_points

    # Get cluster mask
    if result.cluster_labels_ch0 is not None:
        k_ch0_cluster = result.kernels_ch0[result.cluster_labels_ch0 == cluster_idx]
        if result.kernels_ch1 is not None and result.cluster_labels_ch1 is not None:
            k_ch1_cluster = result.kernels_ch1[result.cluster_labels_ch1 == cluster_idx]
        else:
            k_ch1_cluster = np.array([])
        n_clusters = len(np.unique(result.cluster_labels_ch0))
    else:
        k_ch0_cluster = result.kernels_ch0
        k_ch1_cluster = (
            result.kernels_ch1 if result.kernels_ch1 is not None else np.array([])
        )
        n_clusters = 1

    if len(k_ch0_cluster) == 0:
        print(f"Skipping Cluster {cluster_idx}: No channel 0 kernels assigned.")
        return

    # Compute effective kernel (w = w0 - w1 for binary)
    mean_ch0 = np.mean(k_ch0_cluster, axis=0)
    if len(k_ch1_cluster) > 0:
        mean_ch1 = np.mean(k_ch1_cluster, axis=0)
        w_trained = mean_ch0 - mean_ch1
    else:
        w_trained = mean_ch0

    w_fixed = fixed_k

    fig = plt.figure(figsize=(18, 14))
    title = "Taylor Expansion Analysis (Hessian)"
    if n_clusters > 1:
        title = f"Cluster {cluster_idx} Taylor Analysis ({len(k_ch0_cluster)} models)"
    fig.suptitle(title, fontsize=16)

    gs = fig.add_gridspec(3, 3)

    # 1. Hessian coefficient curve: p(1-p)(1-2p)
    ax1 = fig.add_subplot(gs[0, 0])
    p_range = np.linspace(0.01, 0.99, 500)
    hess_coef = p_range * (1 - p_range) * (1 - 2 * p_range)
    ax1.plot(p_range, hess_coef, "b-", lw=2, label="p(1-p)(1-2p)")
    ax1.axhline(0, color="gray", ls="--", alpha=0.5)
    ax1.axvline(0.5, color="gray", ls=":", alpha=0.5, label="p=0.5 (inflection)")
    for p_val in p_values:
        coef_at_p = p_val * (1 - p_val) * (1 - 2 * p_val)
        ax1.plot(p_val, coef_at_p, "ro", markersize=10)
        ax1.annotate(
            f"p={p_val}",
            (p_val, coef_at_p),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
        )
    ax1.set_title("Hessian Scaling Coefficient")
    ax1.set_xlabel("Operating Point p")
    ax1.set_ylabel("Coefficient")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Gradient coefficient curve: p(1-p)
    ax2 = fig.add_subplot(gs[0, 1])
    grad_coef = p_range * (1 - p_range)
    ax2.plot(p_range, grad_coef, "g-", lw=2, label="p(1-p)")
    ax2.axvline(0.5, color="gray", ls=":", alpha=0.5, label="p=0.5 (max)")
    for p_val in p_values:
        coef_at_p = p_val * (1 - p_val)
        ax2.plot(p_val, coef_at_p, "ro", markersize=10)
    ax2.set_title("Gradient Scaling Coefficient")
    ax2.set_xlabel("Operating Point p")
    ax2.set_ylabel("Coefficient")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Eigenvalue comparison
    ax3 = fig.add_subplot(gs[0, 2])
    # For H = coef * w w^T, the only non-zero eigenvalue is coef * ||w||^2
    norm_trained = np.linalg.norm(w_trained)
    norm_fixed = np.linalg.norm(w_fixed)

    eigenval_trained = np.abs(hess_coef) * norm_trained**2
    eigenval_fixed = np.abs(hess_coef) * norm_fixed**2

    ax3.plot(
        p_range,
        eigenval_trained,
        "b-",
        lw=2,
        label=f"Trained (||w||={norm_trained:.3f})",
    )
    ax3.plot(
        p_range, eigenval_fixed, "r--", lw=2, label=f"Fixed (||w||={norm_fixed:.3f})"
    )
    ax3.set_title("Dominant Eigenvalue of Hessian")
    ax3.set_xlabel("Operating Point p")
    ax3.set_ylabel("|λ₁| = |coef| × ||w||²")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4-6. Hessian heatmaps at different p values
    for idx, p_val in enumerate(p_values[:3]):
        ax = fig.add_subplot(gs[1, idx])
        coef = p_val * (1 - p_val) * (1 - 2 * p_val)
        H_trained = coef * np.outer(w_trained, w_trained)

        # Use symmetric colormap centered at 0
        vmax = np.max(np.abs(H_trained))
        im = ax.imshow(
            H_trained,
            cmap="RdBu_r",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=[t[0], t[-1], t[-1], t[0]],
        )
        ax.set_title(f"Trained Hessian (p={p_val})\ncoef={coef:.4f}")
        ax.set_xlabel("Time index j")
        ax.set_ylabel("Time index i")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 7-9. Fixed kernel Hessian for comparison
    for idx, p_val in enumerate(p_values[:3]):
        ax = fig.add_subplot(gs[2, idx])
        coef = p_val * (1 - p_val) * (1 - 2 * p_val)
        H_fixed = coef * np.outer(w_fixed, w_fixed)

        vmax = np.max(np.abs(H_fixed))
        im = ax.imshow(
            H_fixed,
            cmap="RdBu_r",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=[t[0], t[-1], t[-1], t[0]],
        )
        ax.set_title(f"Fixed Hessian (p={p_val})\ncoef={coef:.4f}")
        ax.set_xlabel("Time index j")
        ax.set_ylabel("Time index i")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Taylor expansion analysis plot saved to: {output_path}")

    # Print analysis summary
    print(f"\n--- Taylor Expansion Analysis (Cluster {cluster_idx}) ---")
    print(f"Kernel size: {n_points}")
    print(f"Trained effective kernel ||w||: {norm_trained:.6f}")
    print(f"Fixed kernel ||w||: {norm_fixed:.6f}")
    print(f"Ratio (trained/fixed): {norm_trained/norm_fixed:.4f}")
    print("\nHessian coefficient at selected p values:")
    for p_val in p_values:
        coef = p_val * (1 - p_val) * (1 - 2 * p_val)
        print(
            f"  p={p_val}: coef={coef:.6f}, |λ₁|_trained={abs(coef)*norm_trained**2:.6f}"
        )


def plot_higher_order_taylor(
    result: KernelAnalysisResult,
    fixed_kernel: FixedGaussianKernel,
    output_path: Path,
    p_ref: float = 0.3,
    activity_range: float = 0.5,
    cluster_idx: int = 0,
) -> None:
    """
    Visualize Taylor approximation accuracy at different orders.

    Shows how well the 1st and 2nd order Taylor approximations capture
    the true sigmoid response near the operating point.

    Args:
        result: KernelAnalysisResult from LogRegAnalyzer.analyze_model_directory
        fixed_kernel: Reference Gaussian kernel for comparison
        output_path: Path to save the figure
        p_ref: Reference probability (operating point)
        activity_range: Range of activity perturbation to visualize
        cluster_idx: Which cluster to plot (if clustering was used)
    """
    fixed_k = fixed_kernel.kernel

    # Get cluster mask
    if result.cluster_labels_ch0 is not None:
        k_ch0_cluster = result.kernels_ch0[result.cluster_labels_ch0 == cluster_idx]
        if result.kernels_ch1 is not None and result.cluster_labels_ch1 is not None:
            k_ch1_cluster = result.kernels_ch1[result.cluster_labels_ch1 == cluster_idx]
        else:
            k_ch1_cluster = np.array([])
    else:
        k_ch0_cluster = result.kernels_ch0
        k_ch1_cluster = (
            result.kernels_ch1 if result.kernels_ch1 is not None else np.array([])
        )

    if len(k_ch0_cluster) == 0:
        print(f"Skipping Cluster {cluster_idx}: No channel 0 kernels assigned.")
        return

    # Compute effective kernel
    mean_ch0 = np.mean(k_ch0_cluster, axis=0)
    if len(k_ch1_cluster) > 0:
        mean_ch1 = np.mean(k_ch1_cluster, axis=0)
        w = mean_ch0 - mean_ch1
    else:
        w = mean_ch0

    # Simulate 1D activity perturbation along the kernel direction
    alpha_range = np.linspace(-activity_range, activity_range, 200)

    # Compute exact sigmoid response
    # For activity a, the logit change is w^T a = alpha * ||w||
    logit_ref = np.log(p_ref / (1 - p_ref))  # logit at reference
    w_magnitude = np.linalg.norm(w)

    # Exact: p(a) = sigmoid(logit_ref + w^T a)
    logits = logit_ref + alpha_range * w_magnitude
    p_exact = 1 / (1 + np.exp(-logits))

    # 1st order Taylor: p ≈ p_ref + p_ref(1-p_ref) * w^T a
    grad_coef = p_ref * (1 - p_ref)
    p_taylor1 = p_ref + grad_coef * alpha_range * w_magnitude

    # 2nd order Taylor: p ≈ p_ref + grad_coef * w^T a + 0.5 * hess_coef * (w^T a)^2
    hess_coef = p_ref * (1 - p_ref) * (1 - 2 * p_ref)
    p_taylor2 = (
        p_ref
        + grad_coef * alpha_range * w_magnitude
        + 0.5 * hess_coef * (alpha_range * w_magnitude) ** 2
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Taylor Approximation Analysis (p_ref={p_ref}, cluster {cluster_idx})",
        fontsize=14,
    )

    # 1. Response curves
    ax1 = axes[0, 0]
    ax1.plot(alpha_range, p_exact, "k-", lw=2, label="Exact sigmoid")
    ax1.plot(alpha_range, p_taylor1, "b--", lw=2, label="1st order Taylor")
    ax1.plot(alpha_range, p_taylor2, "r:", lw=2, label="2nd order Taylor")
    ax1.axhline(p_ref, color="gray", ls=":", alpha=0.5)
    ax1.axvline(0, color="gray", ls=":", alpha=0.5)
    ax1.set_title("Probability Response to Activity")
    ax1.set_xlabel("Activity α (along kernel direction)")
    ax1.set_ylabel("Probability p(α)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)

    # 2. Approximation error
    ax2 = axes[0, 1]
    error1 = np.abs(p_taylor1 - p_exact)
    error2 = np.abs(p_taylor2 - p_exact)
    ax2.plot(alpha_range, error1, "b-", lw=2, label="1st order error")
    ax2.plot(alpha_range, error2, "r-", lw=2, label="2nd order error")
    ax2.set_title("Approximation Error")
    ax2.set_xlabel("Activity α")
    ax2.set_ylabel("|p_approx - p_exact|")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale("log")

    # 3. Error ratio (improvement from 2nd order)
    ax3 = axes[1, 0]
    # Avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        improvement = error1 / error2
        improvement = np.where(np.isfinite(improvement), improvement, np.nan)
    ax3.plot(alpha_range, improvement, "g-", lw=2)
    ax3.axhline(1, color="gray", ls="--", alpha=0.5, label="No improvement")
    ax3.set_title("Error Reduction Ratio (1st/2nd order)")
    ax3.set_xlabel("Activity α")
    ax3.set_ylabel("Error ratio")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 10)

    # 4. Comparison with fixed kernel
    w_fixed = fixed_k
    w_fixed_magnitude = np.linalg.norm(w_fixed)

    logits_fixed = logit_ref + alpha_range * w_fixed_magnitude
    p_exact_fixed = 1 / (1 + np.exp(-logits_fixed))
    p_taylor2_fixed = (
        p_ref
        + grad_coef * alpha_range * w_fixed_magnitude
        + 0.5 * hess_coef * (alpha_range * w_fixed_magnitude) ** 2
    )

    ax4 = axes[1, 1]
    ax4.plot(alpha_range, p_exact, "b-", lw=2, label="Trained (exact)")
    ax4.plot(alpha_range, p_taylor2, "b--", lw=1.5, label="Trained (2nd order)")
    ax4.plot(alpha_range, p_exact_fixed, "r-", lw=2, label="Fixed (exact)")
    ax4.plot(alpha_range, p_taylor2_fixed, "r--", lw=1.5, label="Fixed (2nd order)")
    ax4.axhline(p_ref, color="gray", ls=":", alpha=0.5)
    ax4.set_title("Trained vs Fixed Kernel Response")
    ax4.set_xlabel("Activity α")
    ax4.set_ylabel("Probability p(α)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Higher-order Taylor analysis plot saved to: {output_path}")

    # Summary statistics
    print(f"\n--- Higher-Order Taylor Analysis ---")
    print(f"Operating point: p_ref = {p_ref}")
    print(f"Activity range: [{-activity_range}, {activity_range}]")
    print(f"Trained kernel ||w||: {w_magnitude:.6f}")
    print(f"Fixed kernel ||w||: {w_fixed_magnitude:.6f}")
    print(f"\nMean absolute errors:")
    print(f"  1st order: {np.nanmean(error1):.6f}")
    print(f"  2nd order: {np.nanmean(error2):.6f}")
    print(f"  Improvement: {np.nanmean(error1)/np.nanmean(error2):.2f}x")


# =============================================================================
# LSTM Plotting Functions
# =============================================================================


def plot_temporal_kernel_decay(
    receptive_field: TemporalReceptiveField,
    output_path: Path,
    feature_aggregation: str = "norm",
) -> None:
    """
    Plot sensitivity decay as a function of temporal lag from output.

    Shows how ||J[s]|| decays as |s - t'| increases, revealing the effective
    temporal receptive field of the LSTM.

    Args:
        receptive_field: TemporalReceptiveField from LSTMAnalyzer
        output_path: Path to save the figure
        feature_aggregation: How to aggregate across features:
                            "norm" (L2 norm), "max", "mean"
    """
    W = receptive_field.window_half_width
    window_size = 2 * W + 1

    # Create relative time axis (centered at 0)
    relative_time = np.arange(-W, W + 1)

    # Aggregate across features
    mean_jac = receptive_field.mean_sensitivity  # (window_size, D)
    std_jac = receptive_field.std_sensitivity

    if feature_aggregation == "norm":
        # L2 norm across features at each time
        sensitivity = np.linalg.norm(mean_jac, axis=1)
        sensitivity_std = np.linalg.norm(std_jac, axis=1)
        ylabel = "||J[s]||₂ (L2 norm)"
    elif feature_aggregation == "max":
        sensitivity = np.max(np.abs(mean_jac), axis=1)
        sensitivity_std = np.max(std_jac, axis=1)
        ylabel = "max|J[s,d]|"
    else:  # mean
        sensitivity = np.mean(np.abs(mean_jac), axis=1)
        sensitivity_std = np.mean(std_jac, axis=1)
        ylabel = "mean|J[s,d]|"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Temporal Kernel Decay Analysis (Class {receptive_field.class_idx})",
        fontsize=14,
    )

    # 1. Sensitivity decay curve
    ax1 = axes[0, 0]
    ax1.plot(relative_time, sensitivity, "b-", lw=2, label="Mean sensitivity")
    ax1.fill_between(
        relative_time,
        sensitivity - sensitivity_std,
        sensitivity + sensitivity_std,
        alpha=0.3,
        color="blue",
        label="±1 std",
    )
    ax1.axvline(0, color="gray", ls="--", alpha=0.5, label="Output time")
    ax1.set_title("Sensitivity vs Temporal Lag")
    ax1.set_xlabel("Relative time (s - t')")
    ax1.set_ylabel(ylabel)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Log-scale decay (to see exponential decay)
    ax2 = axes[0, 1]
    ax2.semilogy(relative_time, sensitivity + 1e-10, "b-", lw=2)
    ax2.axvline(0, color="gray", ls="--", alpha=0.5)
    ax2.set_title("Sensitivity Decay (log scale)")
    ax2.set_xlabel("Relative time (s - t')")
    ax2.set_ylabel(ylabel + " (log)")
    ax2.grid(True, alpha=0.3)

    # 3. Cumulative energy (to find effective receptive field)
    ax3 = axes[1, 0]
    # Sort by distance from center and compute cumulative
    distances = np.abs(relative_time)
    sorted_indices = np.argsort(distances)
    cumulative_energy = np.cumsum(sensitivity[sorted_indices] ** 2)
    cumulative_energy /= cumulative_energy[-1]  # Normalize to [0, 1]

    sorted_distances = distances[sorted_indices]
    ax3.plot(sorted_distances, cumulative_energy, "g-", lw=2)
    ax3.axhline(0.9, color="red", ls="--", alpha=0.7, label="90% energy")
    ax3.axhline(0.95, color="orange", ls="--", alpha=0.7, label="95% energy")
    ax3.axhline(0.99, color="purple", ls="--", alpha=0.7, label="99% energy")

    # Find effective widths
    for threshold, color in [(0.9, "red"), (0.95, "orange"), (0.99, "purple")]:
        idx = np.searchsorted(cumulative_energy, threshold)
        if idx < len(sorted_distances):
            width = sorted_distances[idx]
            ax3.axvline(width, color=color, ls=":", alpha=0.5)

    ax3.set_title("Cumulative Energy vs Distance")
    ax3.set_xlabel("|s - t'| (distance from output)")
    ax3.set_ylabel("Fraction of total energy")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Forward vs backward sensitivity
    ax4 = axes[1, 1]
    forward_sens = sensitivity[W:]  # t' to t'+W
    backward_sens = sensitivity[: W + 1][::-1]  # t'-W to t'
    lags = np.arange(W + 1)

    ax4.plot(lags, forward_sens, "b-", lw=2, label="Forward (future inputs)")
    ax4.plot(lags, backward_sens, "r-", lw=2, label="Backward (past inputs)")
    ax4.set_title("Forward vs Backward Sensitivity")
    ax4.set_xlabel("Lag |s - t'|")
    ax4.set_ylabel(ylabel)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Temporal kernel decay plot saved to: {output_path}")

    # Summary statistics
    total_energy = np.sum(sensitivity**2)
    center_energy = sensitivity[W] ** 2
    print(f"\n--- Temporal Kernel Decay Summary ---")
    print(f"Window half-width: {W}")
    print(f"Total energy: {total_energy:.6f}")
    print(f"Center energy fraction: {center_energy / total_energy:.4f}")

    # Effective receptive field widths
    for threshold in [0.9, 0.95, 0.99]:
        idx = np.searchsorted(cumulative_energy, threshold)
        if idx < len(sorted_distances):
            print(f"  {threshold*100:.0f}% energy within lag ±{sorted_distances[idx]}")


def _plot_receptive_field_on_axes(
    ax: plt.Axes,
    receptive_field_data: np.ndarray,
    relative_time: np.ndarray,
    plot_abs: bool,
    title: str,
    nfft: int = 1024,
    fs: float = 1/32,
    xlabel: str = "Relative time (s - t')",
    ylabel: str = "Frequency (Hz)",
    colorbar_label: Optional[str] = None
) -> None:
    """
    Plot receptive field heatmap on a given axes using imshow.

    Args:
        ax: Matplotlib axes to plot on
        receptive_field_data: 2D array of shape (time, features)
        relative_time: 1D array of relative time values for x-axis
        plot_abs: If True, plot np.abs(receptive_field_data), else plot signed values
        title: Title for the subplot
        nfft: Number of FFT points for frequency axis labeling
        fs: Sampling frequency for frequency axis labeling
        xlabel: Label for x-axis
        ylabel: Label for y-axis
        colorbar_label: Label for colorbar (if None, uses default based on plot_abs)
    """
    # Compute frequency labels
    freqs = np.fft.rfftfreq(nfft, fs)

    # Determine what to plot
    if plot_abs:
        data_to_plot = np.abs(receptive_field_data).T
        cmap = "viridis"
        vmin = None
        vmax = None
        default_colorbar_label = "|Sensitivity|"
    else:
        data_to_plot = receptive_field_data.T
        cmap = "RdBu_r"
        vmax_val = np.max(np.abs(receptive_field_data))
        vmin = -vmax_val
        vmax = vmax_val
        default_colorbar_label = "Sensitivity"

    # Plot with imshow
    im = ax.imshow(
        data_to_plot,
        cmap=cmap,
        aspect="auto",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        extent=[relative_time[0], relative_time[-1], data_to_plot.shape[0], 0],
    )

    # Set up y-axis ticks with frequency labels
    n_yticks = min(10, data_to_plot.shape[0])
    ytick_indices = np.linspace(0, data_to_plot.shape[0] - 1, n_yticks, dtype=int)
    y_positions = np.linspace(data_to_plot.shape[0], 0, n_yticks)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{freqs[i % len(freqs)]:.3f}" for i in ytick_indices])

    # Set labels and title
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Add colorbar
    if colorbar_label is None:
        colorbar_label = default_colorbar_label
    plt.colorbar(im, ax=ax, label=colorbar_label)


def plot_receptive_field_heatmap(
    receptive_field: TemporalReceptiveField,
    output_path: Path,
    max_features: int = 250,
    nfft: int = 1024,
    fs: float = 1/32.0
) -> None:
    """
    Plot 2D heatmap of temporal Jacobian (input time vs feature dimension).

    Args:
        receptive_field: TemporalReceptiveField from LSTMAnalyzer
        output_path: Path to save the figure
        max_features: Maximum number of features to show (for readability)
    """
    W = receptive_field.window_half_width
    mean_jac = receptive_field.mean_sensitivity  # (window_size, D)
    D = mean_jac.shape[1]

    # Subsample features if too many
    if D > max_features:
        feature_indices = np.linspace(0, D - 1, max_features, dtype=int)
        mean_jac_plot = mean_jac[:, feature_indices]
        feature_labels = [str(i) for i in feature_indices]
    else:
        mean_jac_plot = mean_jac
        feature_labels = [str(i) for i in range(D)]

    relative_time = np.arange(-W, W + 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Temporal Receptive Field Heatmap (Class {receptive_field.class_idx})",
        fontsize=14,
    )

    # 1. Full heatmap (signed values)
    _plot_receptive_field_on_axes(
        ax=axes[0],
        receptive_field_data=mean_jac_plot,
        relative_time=relative_time,
        plot_abs=False,
        title="Mean Jacobian ∂p/∂x",
        nfft=nfft,
        fs=fs
    )

    # 2. Absolute value heatmap
    _plot_receptive_field_on_axes(
        ax=axes[1],
        receptive_field_data=mean_jac_plot,
        relative_time=relative_time,
        plot_abs=True,
        title="|Mean Jacobian|",
        nfft=nfft,
        fs=fs
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Receptive field heatmap saved to: {output_path}")


def plot_kernel_convergence(
    convergence_data: Dict[int, Dict[int, float]],
    output_path: Path,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Plot kernel energy convergence as window size increases.

    Shows whether the LSTM has a finite effective receptive field
    (energy plateaus) or long-range dependencies (energy keeps growing).

    Args:
        convergence_data: Dict mapping class_idx -> {window_size -> energy}
        output_path: Path to save the figure
        class_names: Optional names for classes
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Kernel Energy Convergence Analysis", fontsize=14)

    colors = plt.cm.tab10(np.linspace(0, 1, len(convergence_data)))

    # 1. Raw energy vs window size
    ax1 = axes[0]
    for idx, (class_idx, conv) in enumerate(convergence_data.items()):
        window_sizes = sorted(conv.keys())
        energies = [conv[w] for w in window_sizes]

        label = class_names[class_idx] if class_names else f"Class {class_idx}"
        ax1.plot(window_sizes, energies, "o-", color=colors[idx], lw=2, label=label)

    ax1.set_title("Jacobian Energy vs Window Size")
    ax1.set_xlabel("Window half-width W")
    ax1.set_ylabel("||J||_F (Frobenius norm)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Normalized (relative to max) to see convergence
    ax2 = axes[1]
    for idx, (class_idx, conv) in enumerate(convergence_data.items()):
        window_sizes = sorted(conv.keys())
        energies = np.array([conv[w] for w in window_sizes])
        max_energy = energies[-1] if len(energies) > 0 else 1.0
        normalized = energies / max_energy if max_energy > 0 else energies

        label = class_names[class_idx] if class_names else f"Class {class_idx}"
        ax2.plot(window_sizes, normalized, "o-", color=colors[idx], lw=2, label=label)

    ax2.axhline(0.95, color="red", ls="--", alpha=0.7, label="95% of max")
    ax2.axhline(0.99, color="orange", ls="--", alpha=0.7, label="99% of max")
    ax2.set_title("Normalized Energy Convergence")
    ax2.set_xlabel("Window half-width W")
    ax2.set_ylabel("Energy / max(Energy)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Kernel convergence plot saved to: {output_path}")

    # Summary
    print("\n--- Kernel Convergence Summary ---")
    for class_idx, conv in convergence_data.items():
        window_sizes = sorted(conv.keys())
        energies = [conv[w] for w in window_sizes]
        if len(energies) >= 2:
            growth = (
                (energies[-1] - energies[0]) / energies[0] if energies[0] > 0 else 0
            )
            print(
                f"Class {class_idx}: Energy growth from W={window_sizes[0]} to W={window_sizes[-1]}: {growth*100:.1f}%"
            )


def plot_lstm_kernel_analysis(
    result: LSTMKernelAnalysisResult,
    output_path: Path,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Generate combined multi-panel LSTM kernel analysis dashboard.

    Args:
        result: LSTMKernelAnalysisResult from LSTMAnalyzer.analyze()
        output_path: Path to save the figure
        class_names: Optional names for classes
    """
    n_classes = len(result.receptive_fields)
    if n_classes == 0:
        print("No receptive fields to plot.")
        return

    # Determine grid layout
    n_cols = min(3, n_classes)
    n_rows = 4  # decay, heatmap, forward/backward, convergence

    fig = plt.figure(figsize=(6 * n_cols, 4 * n_rows))
    fig.suptitle("LSTM Temporal Kernel Analysis Dashboard", fontsize=16)

    gs = fig.add_gridspec(n_rows, n_cols, hspace=0.3, wspace=0.25)

    class_indices = sorted(result.receptive_fields.keys())[:n_cols]

    for col, class_idx in enumerate(class_indices):
        rf = result.receptive_fields[class_idx]
        W = rf.window_half_width
        relative_time = np.arange(-W, W + 1)
        sensitivity = np.linalg.norm(rf.mean_sensitivity, axis=1)

        class_label = class_names[class_idx] if class_names else f"Class {class_idx}"

        # Row 1: Decay curve
        ax1 = fig.add_subplot(gs[0, col])
        ax1.plot(relative_time, sensitivity, "b-", lw=2)
        ax1.axvline(0, color="gray", ls="--", alpha=0.5)
        ax1.set_title(f"{class_label}: Sensitivity Decay")
        ax1.set_xlabel("Relative time")
        ax1.set_ylabel("||J||₂")
        ax1.grid(True, alpha=0.3)

        # Row 2: Heatmap
        ax2 = fig.add_subplot(gs[1, col])
        mean_jac = rf.mean_sensitivity

        _plot_receptive_field_on_axes(
            ax=ax2,
            receptive_field_data=mean_jac,
            relative_time=relative_time,
            plot_abs=True,
            title=f"{class_label}: |Jacobian| Heatmap",
            xlabel="Relative time",
            nfft=1024,
            fs=1/32
        )

        # Row 3: Forward vs Backward
        ax3 = fig.add_subplot(gs[2, col])
        forward_sens = sensitivity[W:]
        backward_sens = sensitivity[: W + 1][::-1]
        lags = np.arange(W + 1)
        ax3.plot(lags, forward_sens, "b-", lw=2, label="Forward")
        ax3.plot(lags, backward_sens, "r-", lw=2, label="Backward")
        ax3.set_title(f"{class_label}: Directionality")
        ax3.set_xlabel("Lag")
        ax3.set_ylabel("||J||₂")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # Row 4: Convergence (if available)
        ax4 = fig.add_subplot(gs[3, col])
        if result.convergence_data and class_idx in result.convergence_data:
            conv = result.convergence_data[class_idx]
            window_sizes = sorted(conv.keys())
            energies = [conv[w] for w in window_sizes]
            ax4.plot(window_sizes, energies, "go-", lw=2)
            ax4.set_title(f"{class_label}: Energy Convergence")
            ax4.set_xlabel("Window half-width")
            ax4.set_ylabel("||J||_F")
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, "No convergence data", ha="center", va="center")
            ax4.set_title(f"{class_label}: Convergence")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"LSTM kernel analysis dashboard saved to: {output_path}")

    # Summary statistics
    print("\n--- LSTM Kernel Analysis Summary ---")
    print(f"Number of classes analyzed: {len(result.receptive_fields)}")
    print(f"Reference input shape: {result.reference_input.shape}")
    print(f"Reference output shape: {result.reference_output.shape}")

    for class_idx, rf in result.receptive_fields.items():
        class_label = class_names[class_idx] if class_names else f"Class {class_idx}"
        total_energy = np.sum(np.linalg.norm(rf.mean_sensitivity, axis=1) ** 2)
        center_sens = np.linalg.norm(rf.mean_sensitivity[rf.window_half_width])
        print(f"\n{class_label}:")
        print(f"  Window half-width: {rf.window_half_width}")
        print(f"  Total Jacobian energy: {total_energy:.6f}")
        print(f"  Center sensitivity: {center_sens:.6f}")


# =============================================================================
# Sklearn LogisticRegression Analyzer
# =============================================================================


class SklearnLogRegAnalyzer:
    """
    Analyzer for sklearn-backed LogisticRegression models saved as .pisces archives.

    Extracts coef_ from the sklearn pipeline and provides kernel plotting.
    """

    def __init__(self):
        self.coef: Optional[np.ndarray] = None  # Shape: (n_classes, n_features)
        self.intercept: Optional[np.ndarray] = None
        self.config = None

    def load_weights_from_pisces(self, filepath: str | Path) -> bool:
        """
        Load sklearn LogisticRegression weights from a .pisces archive.

        Args:
            filepath: Path to .pisces archive containing a LogisticRegression model

        Returns:
            True if weights were successfully loaded, False otherwise
        """
        from pisces2.models.logistic_regression import (
            LogisticRegression as PiscesLogReg,
        )
        from pisces2.saving import PiscesArchive

        filepath = Path(filepath)
        try:
            model = PiscesArchive.load(filepath, PiscesLogReg)
            if model.pipeline is None:
                print(f"  WARNING: {filepath.name} has no fitted pipeline")
                return False

            # Extract the sklearn LogisticRegression (last step in pipeline)
            lr = model.pipeline.steps[-1][1]
            self.coef = lr.coef_.copy()  # (n_classes, n_features)
            self.intercept = lr.intercept_.copy()
            self.config = model.config
            return True
        except Exception as e:
            print(f"  WARNING: Failed to load {filepath.name}: {e}")
            return False

    def get_kernels(self) -> np.ndarray:
        """
        Return the squeezed coefficient matrix.

        Returns:
            (n_features,) for binary, (n_classes, n_features) for multiclass
        """
        if self.coef is None:
            raise ValueError("Weights not loaded.")
        return np.squeeze(self.coef)

    @classmethod
    def analyze_model_directory(
        cls, model_dir: Path
    ) -> List[tuple]:
        """
        Load all .pisces models in a directory and extract their kernels.

        Args:
            model_dir: Path to directory containing .pisces model files

        Returns:
            List of (name, squeezed_coef) tuples, one per successfully loaded model
        """
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Directory {model_dir} does not exist.")

        model_files = sorted(model_path.glob("*.pisces"))
        if not model_files:
            raise FileNotFoundError(f"No .pisces files found in {model_dir}")

        print(f"Found {len(model_files)} model files in {model_dir}")

        results = []
        for mf in model_files:
            analyzer = cls()
            if analyzer.load_weights_from_pisces(mf):
                kernels = analyzer.get_kernels()
                results.append((mf.stem, kernels))
                print(f"  {mf.name}: coef shape={kernels.shape}")

        if not results:
            raise ValueError("No sklearn LogReg kernels could be extracted.")

        return results


def plot_sklearn_logreg_kernels(
    kernels: List[tuple],
    output_path: Path,
    title: str = "Sklearn LogReg Kernels",
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Plot sklearn logistic regression coef_ kernels with summary statistics.

    Layout mirrors plot_kernel_analysis: 3 rows × n_classes columns.
      Row 0 – individual model traces (faint) + mean ± 1 std band (time domain)
      Row 1 – mean ± 1 std FFT magnitude (log scale)
      Row 2 – weight distribution histogram with fitted normal

    Args:
        kernels: List of (label, squeezed_coef) from
                 SklearnLogRegAnalyzer.analyze_model_directory.
                 Each coef is (n_features,) for binary or
                 (n_classes, n_features) for multiclass.
        output_path: Where to save the figure
        title: Figure super-title
        class_names: Optional list of class label strings
    """
    # Normalise all kernels to (n_classes, n_features)
    all_kernels = []
    for _, k in kernels:
        if k.ndim == 1:
            k = k[np.newaxis, :]
        all_kernels.append(-k)
    all_kernels = np.array(all_kernels)  # (n_models, n_classes, n_features)

    n_models, n_classes, n_features = all_kernels.shape
    x = np.arange(n_features)

    if class_names is None:
        if n_classes == 1:
            class_names = ["Wake"]
        else:
            class_names = [f"Class {c}" for c in range(n_classes)]

    fig, axes = plt.subplots(3, n_classes, figsize=(6 * n_classes, 12), squeeze=False)

    for c in range(n_classes):
        class_label = class_names[c]
        kc = all_kernels[:, c, :]  # (n_models, n_features)
        mean_k = np.mean(kc, axis=0)
        std_k = np.std(kc, axis=0)

        # --- Row 0: time-domain kernels ---
        ax = axes[0, c]
        for k in kc:
            ax.plot(x, k, color="steelblue", alpha=0.2, lw=0.8)
        ax.plot(x, mean_k, color="steelblue", lw=2, label="Mean")
        ax.fill_between(
            x,
            mean_k - std_k,
            mean_k + std_k,
            alpha=0.3,
            color="steelblue",
            label="±1 std",
        )
        ax.axhline(0, color="k", lw=0.5, ls="--", alpha=0.4)
        ax.set_title(f"{class_label}: Kernel Weights")
        ax.set_xlabel("Feature index")
        ax.set_ylabel("Coefficient")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # --- Row 1: frequency domain ---
        ax = axes[1, c]
        freqs = np.fft.rfftfreq(n_features)
        fft_mags = np.array([np.abs(np.fft.rfft(k)) for k in kc])
        mean_fft = np.mean(fft_mags, axis=0)
        std_fft = np.std(fft_mags, axis=0)
        ax.plot(freqs, mean_fft, color="steelblue", lw=2)
        ax.fill_between(
            freqs,
            np.maximum(mean_fft - std_fft, 1e-10),
            mean_fft + std_fft,
            alpha=0.3,
            color="steelblue",
        )
        ax.set_title(f"{class_label}: Frequency Domain")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Magnitude")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        # --- Row 2: weight distribution ---
        ax = axes[2, c]
        flat = kc.flatten()
        ax.hist(flat, bins=80, density=True, alpha=0.6, color="steelblue",
                label=f"n={n_models} models")
        mu, sigma_dist = stats.norm.fit(flat)
        x_dist = np.linspace(flat.min(), flat.max(), 500)
        ax.plot(
            x_dist,
            stats.norm.pdf(x_dist, mu, sigma_dist),
            color="steelblue",
            lw=2,
            label=f"Fit ($\\mu$={mu:.3f}, $\\sigma$={sigma_dist:.3f})",
        )
        ax.set_title(f"{class_label}: Weight Distribution")
        ax.set_xlabel("Coefficient value")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{title}  (n={n_models} models)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sklearn LogReg kernel plot to: {output_path}")

    # Print textual summary
    print(f"\n--- Sklearn LogReg Kernel Summary ---")
    print(f"Models: {n_models}  |  Classes: {n_classes}  |  Features: {n_features}")
    for c in range(n_classes):
        flat = all_kernels[:, c, :].flatten()
        print(f"  {class_names[c]}: mean={np.mean(flat):.4f}, std={np.std(flat):.4f}, "
              f"max_abs={np.max(np.abs(flat)):.4f}")
