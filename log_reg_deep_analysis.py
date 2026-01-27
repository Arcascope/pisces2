"""
Deep analysis of Logistic Regression and EasyToClassify kernel weights.

This script provides command-line access to kernel analysis functionality
implemented in pisces2.kernel_analysis.
"""

import argparse
from pathlib import Path

from pisces2.kernel_analysis import (
    LogRegAnalyzer,
    ETCAnalyzer,
    generate_fixed_gaussian_kernel,
    plot_kernel_analysis,
    plot_etc_kernel_analysis,
    plot_cluster_mapping,
)


def analyze_kernels(model_dir: str, n_clusters: int = 1):
    """Analyze LogReg kernels and generate plots."""
    model_path = Path(model_dir)

    # Load and analyze all models
    result = LogRegAnalyzer.analyze_model_directory(model_path, n_clusters=n_clusters)

    # Generate fixed kernel for comparison
    n_points = result.kernels_ch0.shape[1]
    fixed_kernel = generate_fixed_gaussian_kernel(n_points)

    # Determine number of clusters
    if result.cluster_labels_ch0 is not None:
        effective_n_clusters = len(set(result.cluster_labels_ch0))

        # Plot cluster mapping
        map_save_path = model_path.parent / "kernel_cluster_mapping.png"
        plot_cluster_mapping(result, map_save_path)
    else:
        effective_n_clusters = 1

    # Generate analysis plots for each cluster
    for cluster_idx in range(effective_n_clusters):
        if effective_n_clusters > 1:
            save_path = model_path.parent / f"deep_kernel_analysis_cluster_{cluster_idx}.png"
        else:
            save_path = model_path.parent / "deep_kernel_analysis_dual.png"

        plot_kernel_analysis(
            result=result,
            fixed_kernel=fixed_kernel,
            output_path=save_path,
            cluster_idx=cluster_idx,
        )


def analyze_etc_kernels(model_dir: str, kernel_width: int = 71):
    """Analyze EasyToClassify kernels and generate plots."""
    model_path = Path(model_dir)

    # Load ETC params from all models
    etc_params = ETCAnalyzer.analyze_model_directory(model_path, kernel_width=kernel_width)

    # Generate fixed kernel for comparison
    fixed_kernel = generate_fixed_gaussian_kernel(kernel_width)

    # Generate analysis plot
    save_path = model_path.parent / "etc_kernel_analysis.png"
    plot_etc_kernel_analysis(etc_params, fixed_kernel, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deep analysis of Logistic Regression weights, with optional clustering."
    )
    parser.add_argument(
        "--dir",
        "-d",
        type=str,
        required=False,
        help="Path to LogReg results directory containing .keras files",
    )
    parser.add_argument(
        "--etc-dir",
        "-e",
        type=str,
        required=False,
        help="Path to EasyToClassify results directory containing .keras files",
    )
    parser.add_argument(
        "--n-clusters",
        "-n",
        type=int,
        default=1,
        help="Number of clusters for K-means. Default=1 (no clustering).",
    )
    parser.add_argument(
        "--kernel-width",
        "-k",
        type=int,
        default=71,
        help="Kernel width for ETC analysis. Default=71.",
    )

    args = parser.parse_args()

    if not args.dir and not args.etc_dir:
        parser.error("At least one of --dir (-d) or --etc-dir (-e) is required.")

    if args.dir:
        analyze_kernels(args.dir, args.n_clusters)

    if args.etc_dir:
        analyze_etc_kernels(args.etc_dir, args.kernel_width)
