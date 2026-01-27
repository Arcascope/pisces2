import abc
import numpy as np
import zipfile
import tempfile
import h5py
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Union, Dict, Tuple, List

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
        self.effective_kernel: Optional[np.ndarray] = None # w (difference between classes if binary)

    def load_weights(self, model_path: Union[str, Path]) -> bool:
        """
        Extract weights directly from .keras file (zip archive) without loading the full model.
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
                    kernel=weights_dict["kernel"],
                    bias=weights_dict["bias"]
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

    def compute_hessian(self, p: Union[float, np.ndarray]) -> Union[np.ndarray, List[np.ndarray]]:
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
        W_outer = np.outer(w, w) # (D, D)
        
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
        
        return TaylorTerms(
            order=order,
            p_ref=p,
            gradient=grad,
            hessian=hess
        )
