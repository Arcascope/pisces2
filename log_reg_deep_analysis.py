import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import h5py
import zipfile
import tempfile
import argparse

from pisces2.model_io import ModelIOBundle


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


def analyze_kernels(model_dir: str, n_clusters: int = 1, cache_dir: str | None = None):
    model_path = Path(model_dir)
    if not model_path.exists():
        print(f"Directory {model_dir} does not exist.")
        return

    model_files = sorted(model_path.glob("*.keras"))
    if not model_files:
        print(f"No .keras files found in {model_dir}")
        return

    print(f"Found {len(model_files)} model files in {model_dir}")

    combined_io: ModelIOBundle | None = None
    if cache_dir is not None:
        cache_path = Path(cache_dir)

        # glob for *.npz files inside cache dir
        # load each with ModelIOBundle.from_npz(npz_path)
        # Then ModelIOBundle.combine_and_normalize(io_list)
        npz_files = sorted(cache_path.glob("*.npz"))
        io_list = [ModelIOBundle.from_npz(f) for f in npz_files]

        if io_list:
            combined_io = ModelIOBundle.combine_and_normalize(
                io_list,
                feature_index=0,
                normalize_below=4.0,
                target_X_length=io_list[0].X.shape[1],
                target_y_length=io_list[0].y.shape[1],
            )
            print(f"Loaded and combined {len(io_list)} IO bundles from cache.")
        else:
            print(f"No .npz files found in {cache_dir}")

    kernels_ch0 = []
    kernels_ch1 = []
    biases_ch0 = []
    biases_ch1 = []

    for mf in model_files:
        wd = extract_weights_from_keras(mf)
        if wd and "kernel" in wd:
            k = wd["kernel"]
            b = wd["bias"]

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
        print("No kernels extracted.")
        return

    kernels_ch0 = np.array(kernels_ch0)
    kernels_ch1 = (
        np.array(kernels_ch1) if kernels_ch1 else np.zeros((0, kernels_ch0.shape[1]))
    )

    n_models, n_points = kernels_ch0.shape
    print(f"Collected Ch0 kernels shape: {kernels_ch0.shape}")
    print(f"Collected Ch1 kernels shape: {kernels_ch1.shape}")

    # --- Clustering ---
    labels_ch0, labels_ch1 = None, None
    effective_n_clusters = 1

    if n_clusters > 1:
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            print(
                "\nWARNING: scikit-learn is not installed. Cannot perform clustering."
            )
            print("Please install it: pip install scikit-learn\n")
            n_clusters = 1

    if n_clusters > 1 and len(kernels_ch0) >= n_clusters:
        effective_n_clusters = n_clusters
        print(f"\nPerforming K-means clustering with {n_clusters} clusters...")

        kmeans_ch0 = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto").fit(
            kernels_ch0
        )
        labels_ch0 = kmeans_ch0.labels_

        if len(kernels_ch1) >= n_clusters:
            kmeans_ch1 = KMeans(
                n_clusters=n_clusters, random_state=0, n_init="auto"
            ).fit(kernels_ch1)
            labels_ch1 = kmeans_ch1.labels_
        else:
            labels_ch1 = np.zeros(len(kernels_ch1), dtype=int)

        # --- Cluster Assignment Plot ---
        fig_map, ax_map = plt.subplots(figsize=(12, max(6, n_clusters)))
        x_indices = np.arange(n_models)
        ax_map.scatter(x_indices, labels_ch0, label="Channel 0", marker="o", alpha=0.7)
        if labels_ch1 is not None and len(labels_ch1) > 0:
            ax_map.scatter(
                x_indices, labels_ch1, label="Channel 1", marker="x", alpha=0.7
            )
        ax_map.set_title("Kernel Index to Cluster Mapping")
        ax_map.set_xlabel("Kernel Index (e.g., LOO Split)")
        ax_map.set_ylabel("Assigned Cluster ID")
        ax_map.set_yticks(np.arange(n_clusters))
        ax_map.set_xticks(np.arange(n_models))
        ax_map.grid(True, which="both", linestyle="--", linewidth=0.5)
        ax_map.legend()
        plt.tight_layout()
        map_save_path = model_path.parent / "kernel_cluster_mapping.png"
        plt.savefig(map_save_path, dpi=150)
        print(f"\nCluster mapping plot saved to: {map_save_path}")
        plt.close(fig_map)

        # Print text summary of cluster assignments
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

    else:
        if n_clusters > 1:
            print(
                f"\nNOTE: Number of models ({len(kernels_ch0)}) is less than n_clusters ({n_clusters}). Treating as 1 cluster."
            )
        labels_ch0 = np.zeros(len(kernels_ch0), dtype=int)
        labels_ch1 = np.zeros(len(kernels_ch1), dtype=int)

    # --- Generate Fixed Kernel for Comparison ---
    t, fixed_k = generate_fixed_kernel(n_points)
    fixed_label = "Fixed (Target)"

    # ================= PLOTTING LOOP =================
    for i in range(effective_n_clusters):
        k_ch0_cluster = kernels_ch0[labels_ch0 == i]
        k_ch1_cluster = (
            kernels_ch1[labels_ch1 == i] if len(kernels_ch1) > 0 else np.array([])
        )

        if len(k_ch0_cluster) == 0:
            print(f"\nSkipping Cluster {i}: No channel 0 kernels assigned.")
            continue

        fig = plt.figure(figsize=(18, 12))
        title = "Kernel Analysis"
        if effective_n_clusters > 1:
            title = f"Cluster {i} Analysis ({len(k_ch0_cluster)} models)"
        fig.suptitle(title, fontsize=16)

        gs = fig.add_gridspec(2, 3)

        # 1. Spaghetti Plot
        ax1 = fig.add_subplot(gs[0, 0])
        mean_ch0 = np.mean(k_ch0_cluster, axis=0)
        ax1.plot(t, mean_ch0, marker="+", lw=2, ls="-", label="Mean Ch0")
        if len(k_ch1_cluster) > 0:
            mean_ch1 = np.mean(k_ch1_cluster, axis=0)
            ax1.plot(t, mean_ch1, marker="^", lw=2, ls="-", label="Mean Ch1")
        ax1.plot(t, fixed_k, color="red", lw=2, ls="--", label=fixed_label)
        ax1.set_title("Mean Kernel Weights (Time Domain)")
        ax1.set_xlabel("Time/Index (centered)"), ax1.set_ylabel("Weight Magnitude")
        ax1.legend(), ax1.grid(True, alpha=0.3)

        # 2. Index-wise Statistics
        ax2 = fig.add_subplot(gs[0, 1])
        mc0_1 = mean_ch0.reshape(-1, 1)
        mc1_1 = mean_ch1.reshape(-1, 1)
        mean_channels = np.concatenate([mc0_1, mc1_1], axis=1)

        kernel_shape = mean_ch0.shape[0]

        if combined_io is not None:
            print("USING ACTUAL DATA")
            a = np.lib.stride_tricks.sliding_window_view(
                combined_io.X, window_shape=kernel_shape, axis=1
            ).reshape(-1, kernel_shape)
        else:
            print("USING SYNTHETIC DATA")
            a = 1e-3 * np.random.random_sample(size=[5000, kernel_shape])
        # a =  * np.random.poisson(5.0, size=[5000, kernel_shape])
        mean_a = np.dot(a, mean_channels)
        # p = (np.exp(mean_a) / np.sum(np.exp(mean_a), axis=1, keepdims=True))[:, 0]
        p = np.linspace(0, 1, 500)
        # grad = np.mean(p * (1 - p)) * (mc0_1 - mc1_1)
        print(f"a: {a.shape}")
        print(f"mean a: {mean_a.shape}")
        print(f"p shape: {p.shape}")
        grad = p * (1 - p) * (mc0_1 - mc1_1)
        print(f"grad shape: {grad.shape}")

        for i in range(grad.shape[0]):
            ax2.plot(t, grad[:, i], color="blue")
            ax2.plot(
                t,
                (p * (1 - p) * fixed_k.reshape(-1, 1))[:, i],
                color="red",
                # linestyle="--",
                alpha=0.5,
            )
        # std_ch0 = np.std(k_ch0_cluster, axis=0)
        # ax2.fill_between(
        #     t,
        #     grad - std_ch0,
        #     grad + std_ch0,
        #     color="blue",
        #     alpha=0.1,
        #     label="Ch0 +/- 1 Std",
        # )
        # if len(k_ch1_cluster) > 0:
        #     std_ch1 = np.std(k_ch1_cluster, axis=0)
        #     mean_ch1 = 1.0 / (1.0 + np.prod(np.exp(mean_ch0 - mean_ch1)))
        #     ax2.plot(t, mean_ch1, color="orange", label="Mean Ch1")
        #     ax2.fill_between(
        #         t,
        #         mean_ch1 - std_ch1,
        #         mean_ch1 + std_ch1,
        #         color="orange",
        #         alpha=0.1,
        #         label="Ch1 +/- 1 Std",
        #     )
        # ax2.plot(
        #     t,
        #     p * (1 - p) * fixed_k,
        #     color="red",
        #     linestyle="--",
        #     alpha=0.5,
        #     label="Fixed",
        # )
        ax2.set_title(
            "Activity-Gradient of Softmax Kernel (Index-wise)"
        ), ax2.set_xlabel("Time/Index (centered)")
        ax2.legend(), ax2.grid(True, alpha=0.3)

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
        ax3.set_title("Frequency Domain (smoothness check)"), ax3.set_xlabel(
            "Frequency"
        ), ax3.set_ylabel("Magnitude")
        ax3.set_yscale("log"), ax3.legend(), ax3.grid(True, alpha=0.3)

        # 4. Global Histogram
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
        ax4.set_title("Global Weight Distribution"), ax4.legend(), ax4.grid(
            True, alpha=0.3
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if effective_n_clusters > 1:
            save_path = model_path.parent / f"deep_kernel_analysis_cluster_{i}.png"
        else:
            save_path = model_path.parent / "deep_kernel_analysis_dual.png"
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"\nAnalysis plot for cluster {i} saved to: {save_path}")

        # Textual Analysis
        print(f"\n--- Deep Analysis Report (Cluster {i}) ---")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deep analysis of Logistic Regression weights, with optional clustering."
    )
    parser.add_argument(
        "--dir",
        "-d",
        type=str,
        required=True,
        help="Path to results directory containing .keras files",
    )
    parser.add_argument(
        "--io-path",
        "-io",
        type=str,
        required=False,
        help="Path to cached data, from ModelIOBundle().to_npz(io_path)",
    )
    parser.add_argument(
        "--n-clusters",
        "-n",
        type=int,
        default=1,
        help="Number of clusters for K-means. Default=1 (no clustering).",
    )

    args = parser.parse_args()
    analyze_kernels(args.dir, args.n_clusters, args.io_path)
