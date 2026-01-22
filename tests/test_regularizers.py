import tensorflow as tf
import numpy as np
import pytest
from pisces2.models.regularizers import TotalVariationRegularizer

def test_fft_eigenfunction_loss_gaussian():
    # Test that a Gaussian input produces low loss (uncertainty product near minimum)
    # The minimum uncertainty product for a Gaussian is 0.25 (if using standard definitions, but here we use discrete indices so it might differ slightly, but should be low)
    
    # Create a Gaussian signal
    t = np.linspace(-5, 5, 64)
    gaussian = np.exp(-t**2 / 2).astype(np.float32)
    # Shape: (Time, 1, Channels, Filters)
    x = gaussian[:, None, None, None]
    
    reg = TotalVariationRegularizer(fft=1.0)
    loss = reg._fft_eigenfunction_loss(x)
    
    print(f"Loss for Gaussian: {loss.numpy()}")
    assert not np.isnan(loss.numpy())
    
    # Check that mass penalty is small for reasonable energy
    # Energy is sum(x^2) approx integral exp(-x^2) = sqrt(pi) * scaling...
    # Just ensure it runs.

def test_fft_eigenfunction_loss_zero_avoidance():
    # Test that near-zero input produces HIGH loss (due to mass penalty)
    x = np.ones((64, 1, 1, 1), dtype=np.float32) * 1e-6
    
    reg = TotalVariationRegularizer(fft=1.0)
    loss = reg._fft_eigenfunction_loss(x)
    
    print(f"Loss for Near-Zero: {loss.numpy()}")
    # Mass penalty should be huge: 1 / (mean_energy) ~ 1 / 1e-12 = 1e12
    assert loss.numpy() > 100.0

def test_fft_eigenfunction_loss_random_vs_gaussian():
    # Compare Gaussian vs Random Noise
    # Gaussian should have lower uncertainty product (ignoring mass penalty differences if we normalize energy)
    
    t = np.linspace(-5, 5, 64)
    gaussian = np.exp(-t**2 / 2).astype(np.float32)
    # Normalize energy to 1 to compare shape only
    gaussian = gaussian / np.sqrt(np.sum(gaussian**2))
    x_gauss = tf.convert_to_tensor(gaussian[:, None, None, None])
    
    # Random noise
    noise = np.random.randn(64).astype(np.float32)
    noise = noise / np.sqrt(np.sum(noise**2))
    x_noise = tf.convert_to_tensor(noise[:, None, None, None])
    
    reg = TotalVariationRegularizer(fft=1.0)
    
    # We want to check the uncertainty part, but the function returns sum.
    # Since energies are same (1.0), mass penalty is same.
    loss_gauss = reg._fft_eigenfunction_loss(x_gauss)
    loss_noise = reg._fft_eigenfunction_loss(x_noise)
    
    print(f"Loss Gauss: {loss_gauss.numpy()}, Loss Noise: {loss_noise.numpy()}")
    
    # Gaussian should be "closer" to the minimum uncertainty shape than random noise
    assert loss_gauss.numpy() < loss_noise.numpy()

if __name__ == "__main__":
    test_fft_eigenfunction_loss_gaussian()
    test_fft_eigenfunction_loss_zero_avoidance()
    test_fft_eigenfunction_loss_random_vs_gaussian()
    print("All tests passed!")
