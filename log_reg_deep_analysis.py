import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import h5py
import zipfile
import tempfile
import argparse

def gaussian(x, amplitude, mean, std):
    """Gaussian function."""
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std**2))

def generate_fixed_kernel(n_points=71):
    """
    Generates the specific fixed Gaussian kernel requested by the user.
    """
    # Generate Gaussian kernel
    sigma = n_points / 6  # Approx 99.7% data within ±3σ
    x = np.linspace(-3 * sigma, 3 * sigma, n_points)
    gaussian_kernel = np.exp(-0.5 * (x / sigma) ** 2)
    gaussian_kernel /= np.sum(gaussian_kernel)  # Normalize
    
    return x, gaussian_kernel

def extract_weights_from_keras(model_path):
    """Extract weights directly from .keras file without loading the model."""
    weights_dict = {}
    try:
        with zipfile.ZipFile(model_path, "r") as z:
            # Try to find the weights file. It might be named differently depending on Keras version/save format
            # The previous script used "model.weights.h5"
            try:
                weights_data = z.read("model.weights.h5")
            except KeyError:
                # Fallback or other potential names? 
                # For now assume the previous script was correct for this project
                return None

            # Write to temp file and read with h5py
            with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
                tmp.write(weights_data)
                tmp_path = tmp.name

            with h5py.File(tmp_path, "r") as f:
                # The previous script accessed "final_block/conv/vars/0"
                # We will wrap this in try/except in case structure varies
                try:
                    kernel = f["final_block/conv/vars/0"][()]
                    bias = f["final_block/conv/vars/1"][()]
                    weights_dict["kernel"] = kernel
                    weights_dict["bias"] = bias
                except KeyError:
                    print(f"Could not find expected keys in {model_path.name}")
                    pass

            Path(tmp_path).unlink()  # Clean up

        return weights_dict
    except Exception as e:
        print(f"Error reading {model_path}: {e}")
        return None

def analyze_kernels(model_dir: str):
    model_path = Path(model_dir)
    if not model_path.exists():
        print(f"Directory {model_dir} does not exist.")
        return

    model_files = sorted(model_path.glob("*.keras"))
    if not model_files:
        print(f"No .keras files found in {model_dir}")
        return

    print(f"Found {len(model_files)} model files in {model_dir}")

    kernels = []
    biases = []

    for mf in model_files:
        wd = extract_weights_from_keras(mf)
        if wd and "kernel" in wd:
            k = wd["kernel"]
            # Shape expectation: (71, 1, 1) or (71, 1) or (71,) depending on conv type
            # We want 1D array of size 71
            k = k.flatten()
            kernels.append(k)
            biases.append(wd["bias"])

    if not kernels:
        print("No kernels extracted.")
        return

    kernels = np.array(kernels) # Shape (N_models, 71)
    biases = np.array(biases)
    
    n_models, n_points = kernels.shape
    print(f"Collected kernels shape: {kernels.shape}")

    # --- Generate Fixed Kernel for Comparison ---
    # Using the user provided logic
    _, fixed_k = generate_fixed_kernel(n_points)
    
    # Generate time axis for plotting (aligned with kernel points)
    # The user's snippet uses linspace(-3*sigma, 3*sigma, n_points) where sigma = n_points/6
    # effectively linspace(-n_points/2, n_points/2, n_points)
    sigma = n_points / 6
    t = np.linspace(-3 * sigma, 3 * sigma, n_points)
    
    fixed_label = "Fixed (Target)"


    # ================= PLOTTING =================
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3)

    # 1. Spaghetti Plot (Time Domain)
    ax1 = fig.add_subplot(gs[0, 0])
    # Plot individual trained kernels
    # Subsample if too many lines
    n_plot = min(len(kernels), 100)
    for i in range(n_plot):
        ax1.plot(t, kernels[i], color='blue', alpha=0.1, linewidth=1)
    
    mean_kernel = np.mean(kernels, axis=0)
    # Plot Mean Kernel
    ax1.plot(t, mean_kernel, color='black', linewidth=2, linestyle='-', label='Mean Trained')
    # Plot Fixed Kernel
    ax1.plot(t, fixed_k, color='red', linewidth=2, linestyle='--', label=fixed_label)
    
    ax1.set_title("Kernel Weights (Time Domain)")
    ax1.set_xlabel("Time/Index (centered)")
    ax1.set_ylabel("Weight Magnitude")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Index-wise Statistics (Variance/Chaos Check)
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Mean +/- Std
    std_kernel = np.std(kernels, axis=0)
    ax2.plot(t, mean_kernel, color='black', label='Mean')
    ax2.fill_between(t, mean_kernel - std_kernel, mean_kernel + std_kernel, color='gray', alpha=0.3, label='Mean +/- 1 Std')
    
    # Plot Fixed Kernel for reference
    ax2.plot(t, fixed_k, color='red', linestyle='--', label='Fixed Reference')
    
    # Plot a single random trained kernel to contrast with the mean
    ax2.plot(t, kernels[0], color='blue', alpha=0.5, linestyle=':', label='Single Trained Sample')
    
    ax2.set_title("Kernel Statistics (Index-wise)")
    ax2.set_xlabel("Time/Index (centered)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Frequency Domain (FFT) Analysis
    # Analyze if the "chaos" is high-frequency noise
    ax3 = fig.add_subplot(gs[0, 2])
    
    # FFT of fixed kernel
    fft_fixed = np.abs(np.fft.rfft(fixed_k))
    freqs = np.fft.rfftfreq(n_points)
    
    # FFT of trained kernels (average magnitude spectrum)
    fft_trained_mags = []
    for k in kernels:
        fft_trained_mags.append(np.abs(np.fft.rfft(k)))
    mean_fft_trained = np.mean(fft_trained_mags, axis=0)
    
    ax3.plot(freqs, mean_fft_trained, color='blue', label='Mean Trained FFT')
    ax3.plot(freqs, fft_fixed, color='red', linestyle='--', label='Fixed FFT')
    
    ax3.set_title("Frequency Domain (smoothness check)")
    ax3.set_xlabel("Frequency")
    ax3.set_ylabel("Magnitude")
    ax3.set_yscale('log')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Global Histogram (Distribution)
    ax4 = fig.add_subplot(gs[1, :])
    
    flat_kernels = kernels.flatten()
    # Histogram of trained
    ax4.hist(flat_kernels, bins=100, density=True, alpha=0.6, color='blue', label='Trained Weights Dist')
    
    # Histogram of fixed (discrete points)
    # ax4.hist(fixed_k, bins=20, density=True, alpha=0.6, color='red', label='Fixed Weights Dist')
    
    # Fit Normal to Trained
    mu, sigma = stats.norm.fit(flat_kernels)
    x = np.linspace(flat_kernels.min(), flat_kernels.max(), 1000)
    pdf = stats.norm.pdf(x, mu, sigma)
    ax4.plot(x, pdf, 'k-', linewidth=2, label=f'Fit Normal ($\\mu$={mu:.2f}, $\\sigma$={sigma:.2f})')

    ax4.set_title("Global Weight Distribution")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = model_path / "deep_kernel_analysis.png"
    plt.savefig(save_path, dpi=150)
    print(f"\nAnalysis plot saved to: {save_path}")
    
    # Textual Analysis
    print("\n--- Deep Analysis Report ---")
    print(f"Total Models: {n_models}")
    print(f"Kernel Size: {n_points}")
    print(f"Global Mean: {np.mean(flat_kernels):.4f}")
    print(f"Global Std: {np.std(flat_kernels):.4f}")
    
    # Smoothness metric: Average change between adjacent weights
    # Smooth kernels have low diffs. Chaotic ones have high diffs.
    diffs_trained = np.abs(np.diff(kernels, axis=1)).mean()
    diffs_fixed = np.abs(np.diff(fixed_k)).mean()
    print(f"Smoothness Metric (Mean Abs Diff):")
    print(f"  Trained: {diffs_trained:.4f}")
    print(f"  Fixed:   {diffs_fixed:.4f}")
    print(f"  Ratio (Trained/Fixed): {diffs_trained/diffs_fixed:.2f} (Higher = More Chaotic)")


if __name__ == "__main__":
    from scipy.optimize import curve_fit # Import here if needed globally or clean up
    
    parser = argparse.ArgumentParser(description="Deep analysis of Logistic Regression weights.")
    parser.add_argument("--dir", "-d", type=str, required=True, help="Path to results directory containing .keras files")
    
    args = parser.parse_args()
    analyze_kernels(args.dir)
