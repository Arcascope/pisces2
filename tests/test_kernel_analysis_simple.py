import numpy as np
import sys
from pathlib import Path

# Ensure src is in path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from pisces2.kernel_analysis import (
    LogRegAnalyzer,
)


def test_log_reg_math():
    print("Testing LogRegAnalyzer Math...")

    analyzer = LogRegAnalyzer()

    # Manually inject weights
    # w = [1.0, -1.0]
    analyzer.effective_kernel = np.array([1.0, -1.0])

    # Test Gradient at p=0.5
    # grad = 0.5 * (1-0.5) * w = 0.25 * w
    p = 0.5
    expected_grad = 0.25 * analyzer.effective_kernel
    computed_grad = analyzer.compute_gradient(p)

    print(f"Gradient at p={p}:")
    print(f"  Expected: {expected_grad}")
    print(f"  Computed: {computed_grad}")

    assert np.allclose(computed_grad, expected_grad), "Gradient calculation failed!"

    # Test Hessian at p=0.2
    # H = p(1-p)(1-2p) * w w^T
    # coef = 0.2 * 0.8 * (1 - 0.4) = 0.16 * 0.6 = 0.096
    p = 0.2
    coef = 0.2 * (1 - 0.2) * (1 - 2 * 0.2)
    w = analyzer.effective_kernel
    expected_hess = coef * np.outer(w, w)
    computed_hess = analyzer.compute_hessian(p)

    print(f"\nHessian at p={p}:")
    print(f"  Coefficient: {coef}")
    print(f"  Expected:\n{expected_hess}")
    print(f"  Computed:\n{computed_hess}")

    assert np.allclose(computed_hess, expected_hess), "Hessian calculation failed!"

    # Test Array inputs
    p_arr = np.array([0.5, 0.2])
    grad_arr = analyzer.compute_gradient(p_arr)
    # Expected: shape (2, 2)
    # Row 0: [0.25, -0.25]
    # Row 1: 0.16 * [1, -1] = [0.16, -0.16]

    print(f"\nArray Gradient test:")
    print(f"  Computed shape: {grad_arr.shape}")
    expected_arr = np.vstack([0.25 * w, (0.2 * 0.8) * w])
    assert np.allclose(grad_arr, expected_arr), "Array gradient calculation failed!"

    print("\nAll math tests passed!")


if __name__ == "__main__":
    test_log_reg_math()
    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
