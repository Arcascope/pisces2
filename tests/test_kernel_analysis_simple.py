import numpy as np
import sys
from pathlib import Path

# Ensure src is in path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from pisces2.kernel_analysis import (
    LogRegAnalyzer,
    TaylorTerms,
    LSTMAnalyzer,
    TemporalKernel,
    TemporalReceptiveField,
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


def test_lstm_analyzer_jacobian():
    """Test LSTMAnalyzer Jacobian computation with a synthetic LSTM."""
    print("\nTesting LSTMAnalyzer Jacobian computation...")

    try:
        import tensorflow as tf
        from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
    except ImportError as e:
        print(f"  Skipping LSTM test (missing dependency): {e}")
        return

    # Create a small synthetic LSTM
    config = LocalGlobalLSTMConfig(
        feature_channels=1,
        local_hidden_dim=8,
        global_hidden_dim=16,
        dropout=0.0,
        x_length=100,
        y_length=50,
        num_classes=2,
    )
    model = LocalGlobalLSTM(config=config)

    # Build model with dummy input
    dummy_input = np.random.randn(1, 100, 1).astype(np.float32)
    _ = model(dummy_input, training=False)

    # Create analyzer
    analyzer = LSTMAnalyzer(model=model)

    # Test Jacobian computation
    x = np.random.randn(100, 1).astype(np.float32)
    output_time = 25  # Middle of output sequence
    class_idx = 0
    window_half_width = 20

    kernel = analyzer.compute_jacobian_at_timestep(
        x, output_time, class_idx, window_half_width
    )

    print(f"  Input shape: {x.shape}")
    print(f"  Output time: {output_time}")
    print(f"  Jacobian shape: {kernel.jacobian.shape}")
    print(f"  Window: [{kernel.window_start}, {kernel.window_end})")

    # Verify Jacobian has correct shape
    expected_window_size = min(
        2 * window_half_width + 1, kernel.window_end - kernel.window_start
    )
    assert kernel.jacobian.shape[0] <= 2 * window_half_width + 1, "Jacobian too large"
    assert kernel.jacobian.shape[1] == 1, "Feature dimension mismatch"

    # Verify Jacobian is not all zeros (model should have gradients)
    assert np.any(kernel.jacobian != 0), "Jacobian is all zeros"

    print("  Jacobian computation test passed!")


def test_lstm_taylor_accuracy():
    """
    Verify Taylor approximation accuracy: compare p(x+ε) - p(x) vs J^T ε.
    """
    print("\nTesting LSTM Taylor approximation accuracy...")

    try:
        import tensorflow as tf
        from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
    except ImportError as e:
        print(f"  Skipping Taylor accuracy test (missing dependency): {e}")
        return

    # Create a small synthetic LSTM
    config = LocalGlobalLSTMConfig(
        feature_channels=1,
        local_hidden_dim=8,
        global_hidden_dim=16,
        dropout=0.0,
        x_length=100,
        y_length=50,
        num_classes=2,
    )
    model = LocalGlobalLSTM(config=config)

    # Build model
    dummy_input = np.random.randn(1, 100, 1).astype(np.float32)
    _ = model(dummy_input, training=False)

    analyzer = LSTMAnalyzer(model=model)

    # Reference input
    x = np.random.randn(1, 100, 1).astype(np.float32)
    output_time = 25
    class_idx = 0

    # Get reference output probability
    logits_ref = model(x, training=False).numpy()
    probs_ref = tf.nn.softmax(logits_ref, axis=-1).numpy()
    p_ref = probs_ref[0, output_time, class_idx]

    # Compute Jacobian
    jacobian = analyzer._compute_jacobian_tf(x, output_time, class_idx)

    # Small perturbation
    epsilon = 1e-4
    delta_x = np.random.randn(*x.shape).astype(np.float32) * epsilon

    # Perturbed output
    x_perturbed = x + delta_x
    logits_pert = model(x_perturbed, training=False).numpy()
    probs_pert = tf.nn.softmax(logits_pert, axis=-1).numpy()
    p_pert = probs_pert[0, output_time, class_idx]

    # Actual change
    actual_delta_p = p_pert - p_ref

    # Taylor approximation: δp ≈ J^T δx
    taylor_delta_p = np.sum(jacobian * delta_x[0])

    # Compute relative error
    if abs(actual_delta_p) > 1e-10:
        relative_error = abs(taylor_delta_p - actual_delta_p) / abs(actual_delta_p)
    else:
        relative_error = abs(taylor_delta_p - actual_delta_p)

    print(f"  Reference p: {p_ref:.6f}")
    print(f"  Actual Δp: {actual_delta_p:.8f}")
    print(f"  Taylor Δp: {taylor_delta_p:.8f}")
    print(f"  Relative error: {relative_error:.4f}")

    # Taylor should be accurate for small perturbations
    assert relative_error < 0.1, f"Taylor approximation error too large: {relative_error}"

    print("  Taylor accuracy test passed!")


def test_lstm_receptive_field():
    """Test receptive field computation."""
    print("\nTesting LSTM receptive field computation...")

    try:
        import tensorflow as tf
        from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
    except ImportError as e:
        print(f"  Skipping receptive field test (missing dependency): {e}")
        return

    config = LocalGlobalLSTMConfig(
        feature_channels=1,
        local_hidden_dim=8,
        global_hidden_dim=16,
        dropout=0.0,
        x_length=100,
        y_length=50,
        num_classes=2,
    )
    model = LocalGlobalLSTM(config=config)

    dummy_input = np.random.randn(1, 100, 1).astype(np.float32)
    _ = model(dummy_input, training=False)

    analyzer = LSTMAnalyzer(model=model)

    x = np.random.randn(100, 1).astype(np.float32)

    rf = analyzer.compute_receptive_field(
        x, class_idx=0, window_half_width=20, n_output_samples=5
    )

    print(f"  Output times sampled: {rf.output_times}")
    print(f"  Jacobians shape: {rf.jacobians.shape}")
    print(f"  Mean sensitivity shape: {rf.mean_sensitivity.shape}")
    print(f"  Std sensitivity shape: {rf.std_sensitivity.shape}")

    # Verify shapes
    expected_window_size = 2 * 20 + 1
    assert rf.jacobians.shape[0] == 5, "Wrong number of samples"
    assert rf.jacobians.shape[1] == expected_window_size, "Wrong window size"
    assert rf.mean_sensitivity.shape == (expected_window_size, 1), "Wrong mean shape"
    assert rf.std_sensitivity.shape == (expected_window_size, 1), "Wrong std shape"

    print("  Receptive field test passed!")


def test_lstm_convergence():
    """Test kernel convergence analysis."""
    print("\nTesting LSTM kernel convergence analysis...")

    try:
        import tensorflow as tf
        from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
    except ImportError as e:
        print(f"  Skipping convergence test (missing dependency): {e}")
        return

    config = LocalGlobalLSTMConfig(
        feature_channels=1,
        local_hidden_dim=8,
        global_hidden_dim=16,
        dropout=0.0,
        x_length=100,
        y_length=50,
        num_classes=2,
    )
    model = LocalGlobalLSTM(config=config)

    dummy_input = np.random.randn(1, 100, 1).astype(np.float32)
    _ = model(dummy_input, training=False)

    analyzer = LSTMAnalyzer(model=model)

    x = np.random.randn(100, 1).astype(np.float32)

    # Test with increasing window sizes
    window_sizes = [5, 10, 20, 30]
    convergence = analyzer.analyze_kernel_convergence(x, class_idx=0, window_sizes=window_sizes)

    print(f"  Window sizes: {window_sizes}")
    print(f"  Energies: {[f'{convergence[w]:.6f}' for w in window_sizes]}")

    # Energy should generally increase (or plateau) with window size
    energies = [convergence[w] for w in window_sizes]
    assert all(e >= 0 for e in energies), "Energies should be non-negative"

    # Larger windows should capture more or equal energy
    for i in range(len(energies) - 1):
        # Allow small tolerance for numerical issues
        assert energies[i + 1] >= energies[i] - 1e-6, \
            f"Energy should not decrease: {energies[i]} -> {energies[i+1]}"

    print("  Convergence test passed!")


def test_lstm_gauss_newton():
    """Test Gauss-Newton Hessian computation."""
    print("\nTesting LSTM Gauss-Newton Hessian...")

    try:
        import tensorflow as tf
        from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig
    except ImportError as e:
        print(f"  Skipping Gauss-Newton test (missing dependency): {e}")
        return

    config = LocalGlobalLSTMConfig(
        feature_channels=1,
        local_hidden_dim=8,
        global_hidden_dim=16,
        dropout=0.0,
        x_length=50,  # Smaller for faster test
        y_length=25,
        num_classes=2,
    )
    model = LocalGlobalLSTM(config=config)

    dummy_input = np.random.randn(1, 50, 1).astype(np.float32)
    _ = model(dummy_input, training=False)

    analyzer = LSTMAnalyzer(model=model)

    x = np.random.randn(50, 1).astype(np.float32)

    H_gn = analyzer.compute_gauss_newton_hessian(x, output_time=12, class_idx=0)

    print(f"  Gauss-Newton Hessian shape: {H_gn.shape}")

    # H_gn should be (T*D, T*D)
    expected_size = 50 * 1
    assert H_gn.shape == (expected_size, expected_size), "Wrong Hessian shape"

    # H_gn = J^T J should be symmetric
    assert np.allclose(H_gn, H_gn.T), "Gauss-Newton Hessian not symmetric"

    # H_gn should be positive semi-definite (all eigenvalues >= 0)
    eigenvalues = np.linalg.eigvalsh(H_gn)
    assert np.all(eigenvalues >= -1e-10), "Hessian not positive semi-definite"

    # H_gn = J^T J is rank-1, so should have exactly one non-zero eigenvalue
    nonzero_eigs = eigenvalues[eigenvalues > 1e-10]
    print(f"  Non-zero eigenvalues: {len(nonzero_eigs)}")
    assert len(nonzero_eigs) == 1, "Gauss-Newton should be rank-1"

    print("  Gauss-Newton test passed!")


if __name__ == "__main__":
    test_log_reg_math()
    test_lstm_analyzer_jacobian()
    test_lstm_taylor_accuracy()
    test_lstm_receptive_field()
    test_lstm_convergence()
    test_lstm_gauss_newton()
    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
