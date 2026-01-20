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

    kernels_ch0 = []
    kernels_ch1 = []
    biases_ch0 = []
    biases_ch1 = []

    for mf in model_files:
        wd = extract_weights_from_keras(mf)
        if wd and "kernel" in wd:
            k = wd["kernel"]
            b = wd["bias"]

            # Squeeze out singleton dimensions (handling 4D shapes like 101,1,1,2)
            if k.ndim > 3:
                k = np.squeeze(k)
                # If squeeze went too far (e.g. resulted in (71,)), verify against original intent if possible
                # But for (71, 1, 1, 2) -> (71, 2) is desired.
                # For (71, 1, 1, 1) -> (71,) is desired.
                # Let's handle re-adding dims if needed for consistent logic below

            # Re-verify shape after squeeze
            # Expected variants after squeeze:
            # (K, C_in, C_out) - standard 3D conv
            # (K, C_out) - if C_in=1 was squeezed
            # (K,) - if C_in=1 and C_out=1 were squeezed

            if k.ndim == 2:
                # Could be (K, C_out) or (K, C_in) if C_out=1
                # Usually (Time, OutputChannels)
                if k.shape[1] == 2:
                    # Dual channel
                    kernels_ch0.append(k[:, 0].flatten())
                    biases_ch0.append(b[0])
                    kernels_ch1.append(k[:, 1].flatten())
                    biases_ch1.append(b[1])
                elif k.shape[1] == 1:
                    # Single channel (kept as 2D)
                    kernels_ch0.append(k[:, 0].flatten())
                    biases_ch0.append(b[0])
                else:
                    # Unsure, assume flat
                    kernels_ch0.append(k.flatten())
                    biases_ch0.append(b[0] if isinstance(b, (list, np.ndarray)) else b)

            elif k.ndim == 1:
                # Single channel flat
                kernels_ch0.append(k)
                biases_ch0.append(b[0] if isinstance(b, (list, np.ndarray)) else b)

            elif k.ndim == 3:
                # (K, C_in, C_out)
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
        print("No kernels extracted.")
        return

    # Convert to arrays
    kernels_ch0 = np.array(kernels_ch0)
    kernels_ch1 = (
        np.array(kernels_ch1) if kernels_ch1 else np.zeros((0, kernels_ch0.shape[1]))
    )

    n_models, n_points = kernels_ch0.shape
    print(f"Collected Ch0 kernels shape: {kernels_ch0.shape}")
    print(f"Collected Ch1 kernels shape: {kernels_ch1.shape}")

    # --- Generate Fixed Kernel for Comparison ---
    _, fixed_k = generate_fixed_kernel(n_points)

    sigma = n_points / 6
    t = np.linspace(-3 * sigma, 3 * sigma, n_points)
    fixed_label = "Fixed (Target)"

    # ================= PLOTTING =================
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3)

    # 1. Spaghetti Plot (Time Domain)
    ax1 = fig.add_subplot(gs[0, 0])

    # Plot Mean Kernels
    mean_ch0 = np.mean(kernels_ch0, axis=0)
    ax1.plot(
        t,
        mean_ch0,
        marker="+",
        color="blue",
        linewidth=2,
        linestyle="-",
        label="Mean Ch0",
    )

    if len(kernels_ch1) > 0:
        mean_ch1 = np.mean(kernels_ch1, axis=0)
        ax1.plot(
            t,
            mean_ch1,
            marker="^",
            color="orange",
            linewidth=2,
            linestyle="-",
            label="Mean Ch1",
        )

    # Plot Fixed Kernel
    ax1.plot(t, fixed_k, color="red", linewidth=2, linestyle="--", label=fixed_label)

    ax1.set_title("Mean Kernel Weights (Time Domain)")
    ax1.set_xlabel("Time/Index (centered)")
    ax1.set_ylabel("Weight Magnitude")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Index-wise Statistics (Variance/Chaos Check)
    ax2 = fig.add_subplot(gs[0, 1])

    # Ch0 Statistics
    std_ch0 = np.std(kernels_ch0, axis=0)
    ax2.plot(t, mean_ch0, color="blue", label="Mean Ch0")
    ax2.fill_between(
        t,
        mean_ch0 - std_ch0,
        mean_ch0 + std_ch0,
        color="blue",
        alpha=0.1,
        label="Ch0 +/- 1 Std",
    )

    # Ch1 Statistics
    if len(kernels_ch1) > 0:
        std_ch1 = np.std(kernels_ch1, axis=0)
        ax2.plot(t, mean_ch1, color="orange", label="Mean Ch1")
        ax2.fill_between(
            t,
            mean_ch1 - std_ch1,
            mean_ch1 + std_ch1,
            color="orange",
            alpha=0.1,
            label="Ch1 +/- 1 Std",
        )

    # Fixed Ref
    ax2.plot(t, fixed_k, color="red", linestyle="--", alpha=0.5, label="Fixed")

    ax2.set_title("Kernel Statistics (Index-wise)")
    ax2.set_xlabel("Time/Index (centered)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Frequency Domain (FFT) Analysis
    ax3 = fig.add_subplot(gs[0, 2])

    freqs = np.fft.rfftfreq(n_points)

    # Ch0 FFT
    fft_mags_ch0 = [np.abs(np.fft.rfft(k)) for k in kernels_ch0]
    mean_fft_ch0 = np.mean(fft_mags_ch0, axis=0)
    ax3.plot(freqs, mean_fft_ch0, color="blue", label="Mean FFT Ch0")

    # Ch1 FFT
    if len(kernels_ch1) > 0:
        fft_mags_ch1 = [np.abs(np.fft.rfft(k)) for k in kernels_ch1]
        mean_fft_ch1 = np.mean(fft_mags_ch1, axis=0)
        ax3.plot(freqs, mean_fft_ch1, color="orange", label="Mean FFT Ch1")

    # Fixed FFT
    fft_fixed = np.abs(np.fft.rfft(fixed_k))
    ax3.plot(freqs, fft_fixed, color="red", linestyle="--", label="Fixed FFT")

    ax3.set_title("Frequency Domain (smoothness check)")
    ax3.set_xlabel("Frequency")
    ax3.set_ylabel("Magnitude")
    ax3.set_yscale("log")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Global Histogram (Distribution)
    ax4 = fig.add_subplot(gs[1, :])

    flat_ch0 = kernels_ch0.flatten()
    ax4.hist(
        flat_ch0, bins=100, density=True, alpha=0.5, color="blue", label="Ch0 Weights"
    )

    if len(kernels_ch1) > 0:
        flat_ch1 = kernels_ch1.flatten()
        ax4.hist(
            flat_ch1,
            bins=100,
            density=True,
            alpha=0.5,
            color="orange",
            label="Ch1 Weights",
        )

    # Plot Fixed Kernel Histogram
    ax4.hist(
        fixed_k,
        bins=30,
        density=True,
        alpha=0.5,
        color="red",
        label="Fixed (ETC) Weights",
    )

    # Fit Normal to Ch0 (for reference)
    mu, sigma_dist = stats.norm.fit(flat_ch0)
    x_dist = np.linspace(flat_ch0.min(), flat_ch0.max(), 1000)
    pdf = stats.norm.pdf(x_dist, mu, sigma_dist)
    ax4.plot(
        x_dist,
        pdf,
        "b-",
        linewidth=2,
        label=f"Ch0 Fit ($\\mu$={mu:.2f}, $\\sigma$={sigma_dist:.2f})",
    )

    ax4.set_title("Global Weight Distribution")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = model_path / ".." / "deep_kernel_analysis_dual.png"
    plt.savefig(save_path, dpi=150)
    print(f"\nAnalysis plot saved to: {save_path}")

    # Textual Analysis
    print("\n--- Deep Analysis Report ---")
    print(f"Total Models: {n_models}")
    print(f"Kernel Size: {n_points}")
    print(f"Ch0 Global Mean: {np.mean(flat_ch0):.4f}, Std: {np.std(flat_ch0):.4f}")
    if len(kernels_ch1) > 0:
        print(f"Ch1 Global Mean: {np.mean(flat_ch1):.4f}, Std: {np.std(flat_ch1):.4f}")

    diffs_ch0 = np.abs(np.diff(kernels_ch0, axis=1)).mean()
    diffs_fixed = np.abs(np.diff(fixed_k)).mean()
    print(f"Smoothness Metric (Mean Abs Diff):")
    print(f"  Ch0: {diffs_ch0:.4f}")
    if len(kernels_ch1) > 0:
        diffs_ch1 = np.abs(np.diff(kernels_ch1, axis=1)).mean()
        print(f"  Ch1: {diffs_ch1:.4f}")
    print(f"  Fixed: {diffs_fixed:.4f}")


if __name__ == "__main__":
    from scipy.optimize import curve_fit  # Import here if needed globally or clean up

    parser = argparse.ArgumentParser(
        description="Deep analysis of Logistic Regression weights."
    )
    parser.add_argument(
        "--dir",
        "-d",
        type=str,
        required=True,
        help="Path to results directory containing .keras files",
    )

    args = parser.parse_args()
    analyze_kernels(args.dir)
