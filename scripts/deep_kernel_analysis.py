"""
Deep analysis of Logistic Regression, EasyToClassify, and LSTM kernel weights.

This script provides command-line access to kernel analysis functionality
implemented in pisces2.kernel_analysis.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from pisces2.kernel_analysis import (
    LogRegAnalyzer,
    ETCAnalyzer,
    LSTMAnalyzer,
    SklearnLogRegAnalyzer,
    DEFAULT_WINDOW_HALF_SIZES,
    generate_fixed_gaussian_kernel,
    plot_kernel_analysis,
    plot_etc_kernel_analysis,
    plot_cluster_mapping,
    plot_taylor_expansion_analysis,
    plot_higher_order_taylor,
    plot_temporal_kernel_decay,
    plot_receptive_field_heatmap,
    plot_kernel_convergence,
    plot_lstm_kernel_analysis,
    plot_sklearn_logreg_kernels,
)
from pisces2.model_io import ModelIOBundle
from pisces2.models import load_model


def analyze_kernels(
    model_dir: str,
    n_clusters: int = 1,
    plot_taylor: bool = False,
    p_values: list = None,
    p_ref: float = 0.3,
):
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
            save_path = (
                model_path.parent / f"deep_kernel_analysis_cluster_{cluster_idx}.png"
            )
        else:
            save_path = model_path.parent / "deep_kernel_analysis_dual.png"

        plot_kernel_analysis(
            result=result,
            fixed_kernel=fixed_kernel,
            output_path=save_path,
            cluster_idx=cluster_idx,
        )

        # Generate Taylor expansion / Hessian plots if requested
        if plot_taylor:
            if effective_n_clusters > 1:
                taylor_path = (
                    model_path.parent / f"taylor_analysis_cluster_{cluster_idx}.png"
                )
                higher_order_path = (
                    model_path.parent / f"higher_order_taylor_cluster_{cluster_idx}.png"
                )
            else:
                taylor_path = model_path.parent / "taylor_analysis.png"
                higher_order_path = model_path.parent / "higher_order_taylor.png"

            plot_taylor_expansion_analysis(
                result=result,
                fixed_kernel=fixed_kernel,
                output_path=taylor_path,
                p_values=p_values,
                cluster_idx=cluster_idx,
            )

            plot_higher_order_taylor(
                result=result,
                fixed_kernel=fixed_kernel,
                output_path=higher_order_path,
                p_ref=p_ref,
                cluster_idx=cluster_idx,
            )


def analyze_etc_kernels(model_dir: str, kernel_width: int = 71):
    """Analyze EasyToClassify kernels and generate plots."""
    model_path = Path(model_dir)

    # Load ETC params from all models
    etc_params = ETCAnalyzer.analyze_model_directory(
        model_path, kernel_width=kernel_width
    )

    # Generate fixed kernel for comparison
    fixed_kernel = generate_fixed_gaussian_kernel(kernel_width)

    # Generate analysis plot
    save_path = model_path.parent / "etc_kernel_analysis.png"
    plot_etc_kernel_analysis(etc_params, fixed_kernel, save_path)


def load_and_combine_data(
    glob_patterns: List[str],
    model_path: Path,
    feature_index: int = 0,
    normalize_below: float = 4.0,
) -> Optional[ModelIOBundle]:
    """
    Load .npz files matching glob pattern and combine them.

    Args:
        glob_pattern: File glob pattern (e.g., 'feature_cache/spectrogram/walch*.npz')
        model_path: Path to model directory to get target lengths
        feature_index: Feature index for normalization
        normalize_below: Threshold for normalization

    Returns:
        Combined and normalized ModelIOBundle, or None if no files found
    """
    # Find matching files

    matching_files = []
    for pattern in glob_patterns:
        matching_files.extend(sorted(glob.glob(pattern)))

    if not matching_files:
        print(f"WARNING: No files found matching pattern: {glob_patterns}")
        return None

    print(f"Found {len(matching_files)} files matching pattern '{glob_patterns}'")

    # Load all bundles
    model_ios: List[ModelIOBundle] = []
    for npz_path in matching_files:
        try:
            bundle = ModelIOBundle.from_npz(Path(npz_path))
            model_ios.append(bundle)
            print(f"  Loaded: {npz_path} (X shape: {bundle.X.shape})")
        except Exception as e:
            print(f"  WARNING: Failed to load {npz_path}: {e}")
            continue

    if not model_ios:
        print("ERROR: No valid bundles loaded")
        return None

    # Load a model to get target lengths
    pisces_files = sorted(model_path.glob("*.pisces"))
    if not pisces_files:
        artifacts_path = model_path / "training_artifacts"
        if artifacts_path.exists():
            pisces_files = sorted(artifacts_path.glob("*.pisces"))

    if not pisces_files:
        print(f"ERROR: No .pisces files found in {model_path}")
        return None

    print(f"\nLoading model from {pisces_files[0]} to get target lengths...")
    model = load_model(pisces_files[0])
    target_x_length = model.x_length
    target_y_length = model.y_length

    print(f"Target X length: {target_x_length}, Target Y length: {target_y_length}")

    # Combine and normalize
    print(f"\nCombining and normalizing {len(model_ios)} bundles...")
    combined_ios = ModelIOBundle.combine_and_normalize(
        model_ios,
        feature_index=feature_index,
        normalize_below=normalize_below,
        target_X_length=target_x_length,
        target_y_length=target_y_length,
    )

    print(f"Combined data shape: X={combined_ios.X.shape}, y={combined_ios.y.shape}")
    return combined_ios


def analyze_lstm_kernels(
    model_dir: str,
    input_shape: Tuple[int, int] = (1024, 97),
    window_half_widths: Optional[List[int]] = None,
    n_output_samples: int = 10,
    class_names: Optional[List[str]] = None,
    max_models: Optional[int] = None,
    skip_individual_plots: bool = False,
    data_glob: Optional[str] = None,
    plot_dir: str = "analysis_plots",
):
    """
    Analyze LSTM kernels and generate temporal Jacobian plots.

    Args:
        model_dir: Path to directory containing .keras files and model_config.json
        input_shape: Input shape (T, D) for the LSTM model (used if data_glob not provided)
        window_half_widths: Window sizes for receptive field analysis
        n_output_samples: Number of output timesteps to sample for analysis
        class_names: Optional names for classes (e.g., ["wake", "sleep"])
        max_models: Maximum number of models to analyze (None = all)
        skip_individual_plots: If True, only generate aggregated plots
        data_glob: Optional glob pattern to load real input data (e.g., 'feature_cache/spectrogram/walch*.npz')
    """
    from pisces2.models.weaver_lstm import LocalGlobalLSTM, LocalGlobalLSTMConfig

    try:
        from tqdm import tqdm

        has_tqdm = True
    except ImportError:
        has_tqdm = False
        print("Note: Install tqdm for progress bars (pip install tqdm)")

    model_path = Path(model_dir)

    if window_half_widths is None:
        window_half_widths = DEFAULT_WINDOW_HALF_SIZES

    # Find all .keras files, or .zip files which are saved Pisces2 models
    glob_pattern = "*.pisces"
    pisces_files = sorted(model_path.glob(glob_pattern))
    if not pisces_files:
        # Try looking in training_artifacts subdirectory
        artifacts_path = model_path / "training_artifacts"
        if artifacts_path.exists():
            pisces_files = sorted(artifacts_path.glob(glob_pattern))

    if not pisces_files:
        raise FileNotFoundError(f"No {glob_pattern} files found in {model_path}")

    # we need to get a config for code below.
    model = LocalGlobalLSTM.loadz(pisces_files[0])
    config = model.config

    total_models = len(pisces_files)
    if max_models is not None:
        pisces_files = pisces_files[:max_models]

    print(f"Found {total_models} LSTM model files, analyzing {len(pisces_files)}")

    # Set class names from config if not provided
    if class_names is None:
        if config.num_classes == 2:
            class_names = ["wake", "sleep"]
        elif config.num_classes == 3:
            class_names = ["wake", "nrem", "rem"]
        elif config.num_classes == 4:
            class_names = ["wake", "nrem1", "nrem2", "rem"]
        else:
            class_names = [f"class_{i}" for i in range(config.num_classes)]

    # Load real data or create synthetic input
    if data_glob is not None and len(data_glob) > 0:
        print(f"\nLoading real data from glob pattern(s): {','.join(data_glob)}")
        combined_data = load_and_combine_data(data_glob, model_path)
        if combined_data is None:
            raise ValueError("ERROR: Failed to load data, exiting.")
        else:
            # Use ALL the combined and normalized data
            # Shape is (Batch, Time, Features)
            # The LSTMAnalyzer will aggregate results across all samples
            x_reference = combined_data.X.astype(np.float32)
            n_samples, T, D = x_reference.shape
            print(f"\nUsing real data with shape: {x_reference.shape}")
            print(f"Analyzer will process {n_samples} samples and aggregate results")
    else:
        print("\nNo data glob provided, using synthetic random noise as reference")
        np.random.seed(42)  # For reproducibility
        T, D = input_shape
        x_reference = np.random.randn(1, T, D).astype(np.float32) * 0.1

    # Pre-build model once to avoid repeated warnings
    print("Building model architecture, this will generate a warning...")
    model_template = LocalGlobalLSTM(config)
    # Run once to initialize (use first sample)
    _ = model_template.infer(x_reference[0:1])

    # Analyze each model with progress bar
    all_results = []
    iterator = tqdm(pisces_files, desc="Analyzing models") if has_tqdm else pisces_files
    analysis_plot_dir = model_path.parent / plot_dir 
    os.makedirs(analysis_plot_dir, exist_ok=True)

    for i, keras_file in enumerate(iterator):
        if not has_tqdm:
            print(
                f"\rAnalyzing model {i+1}/{len(pisces_files)}: {keras_file.name}",
                end="",
                flush=True,
            )

        # Create fresh model and load weights
        model: LocalGlobalLSTM
        model = LocalGlobalLSTM.loadz(keras_file)

        # Create analyzer with verbose=False for cleaner output
        analyzer = LSTMAnalyzer(model=model, verbose=False)
        analyzer._model_path = keras_file

        # Run analysis
        result = analyzer.analyze(
            x_reference,
            window_half_widths=window_half_widths,
            n_output_samples=n_output_samples,
            compute_convergence=True,
        )
        all_results.append(result)

        # Generate individual model plots for each model (unless skipped)
        if not skip_individual_plots:
            if not has_tqdm and i == 0:
                print()  # Newline after progress
            if i == 0:
                print("\nGenerating individual plots for each model...")

            keras_id = keras_file.stem  # Use stem to remove extension

            # Dashboard plot
            dashboard_path = (
                analysis_plot_dir / f"{keras_id}_lstm_kernel_analysis_dashboard.png"
            )
            plot_lstm_kernel_analysis(result, dashboard_path, class_names=class_names)

            # Decay plot for each class
            for class_idx, rf in result.receptive_fields.items():
                decay_path = (
                    analysis_plot_dir
                    / f"{keras_id}_lstm_kernel_decay_class_{class_idx}.png"
                )
                plot_temporal_kernel_decay(rf, decay_path)

                heatmap_path = (
                    analysis_plot_dir
                    / f"{keras_id}_lstm_receptive_field_class_{class_idx}.png"
                )
                plot_receptive_field_heatmap(rf, heatmap_path)

    if not has_tqdm:
        print()  # Final newline

    # Aggregate results across all models
    if len(all_results) > 1:
        print(f"\nAggregating results across {len(all_results)} models...")

        # Aggregate receptive fields for each class
        aggregated_receptive_fields = {}
        for class_idx in range(config.num_classes):
            # Collect all receptive fields for this class
            all_mean_sensitivities = []
            all_std_sensitivities = []

            for result in all_results:
                if class_idx in result.receptive_fields:
                    rf = result.receptive_fields[class_idx]
                    all_mean_sensitivities.append(rf.mean_sensitivity)
                    all_std_sensitivities.append(rf.std_sensitivity)

            if all_mean_sensitivities:
                # Average the mean sensitivities across all models
                avg_mean_sensitivity = np.mean(all_mean_sensitivities, axis=0)
                avg_std_sensitivity = np.mean(all_std_sensitivities, axis=0)

                # Use the receptive field from the first model as a template
                rf_template = all_results[0].receptive_fields[class_idx]

                # Create an aggregated receptive field
                from pisces2.kernel_analysis import TemporalReceptiveField

                aggregated_rf = TemporalReceptiveField(
                    output_times=rf_template.output_times,
                    class_idx=class_idx,
                    window_half_width=rf_template.window_half_width,
                    jacobians=np.array(all_mean_sensitivities),  # Stack all models
                    mean_sensitivity=avg_mean_sensitivity,
                    std_sensitivity=avg_std_sensitivity,
                )
                aggregated_receptive_fields[class_idx] = aggregated_rf

        # Plot aggregated receptive fields
        print("\nGenerating aggregated receptive field plots...")
        for class_idx, rf in aggregated_receptive_fields.items():
            # Aggregated heatmap
            agg_heatmap_path = (
                analysis_plot_dir
                / f"aggregated_lstm_receptive_field_class_{class_idx}.png"
            )
            plot_receptive_field_heatmap(rf, agg_heatmap_path)

            # Aggregated decay plot
            agg_decay_path = (
                analysis_plot_dir
                / f"aggregated_lstm_kernel_decay_class_{class_idx}.png"
            )
            plot_temporal_kernel_decay(rf, agg_decay_path)

        # Average convergence data
        avg_convergence = {}
        std_convergence = {}
        for class_idx in range(config.num_classes):
            avg_convergence[class_idx] = {}
            std_convergence[class_idx] = {}
            for W in window_half_widths:
                energies = []
                for result in all_results:
                    if result.convergence_data and class_idx in result.convergence_data:
                        conv = result.convergence_data[class_idx]
                        if W in conv:
                            energies.append(conv[W])
                if energies:
                    avg_convergence[class_idx][W] = np.mean(energies)
                    std_convergence[class_idx][W] = np.std(energies)

        # Print summary statistics
        print("\n--- Aggregated LSTM Kernel Analysis ---")
        for class_idx, class_name in enumerate(class_names):
            print(f"\n{class_name}:")
            for W in window_half_widths:
                if W in avg_convergence[class_idx]:
                    mean_e = avg_convergence[class_idx][W]
                    std_e = std_convergence[class_idx][W]
                    print(f"  W={W}: energy = {mean_e:.6f} ± {std_e:.6f}")

        # Plot aggregated convergence
        convergence_path = analysis_plot_dir / "aggregated_lstm_kernel_convergence.png"
        plot_kernel_convergence(
            avg_convergence, convergence_path, class_names=class_names
        )

    elif len(all_results) == 1:
        # Single model convergence
        result = all_results[0]
        if result.convergence_data:
            convergence_path = analysis_plot_dir / "lstm_kernel_convergence.png"
            plot_kernel_convergence(
                result.convergence_data, convergence_path, class_names=class_names
            )

    print(f"\nLSTM kernel analysis complete. Plots saved to: {analysis_plot_dir}")


def analyze_sklearn_logreg_kernels(
    model_dir: str,
    plot_dir: str = "analysis_plots",
) -> None:
    """
    Analyze sklearn-backend LogisticRegression kernels and generate plots.

    Loads all .pisces models in model_dir, extracts coef_ from each
    sklearn pipeline, and saves a multi-row kernel plot.

    Args:
        model_dir: Path to directory containing .pisces LogisticRegression files
        plot_dir: Subdirectory name (relative to model_dir's parent) for output plots
    """
    model_path = Path(model_dir)
    analysis_plot_dir = model_path.parent / plot_dir
    os.makedirs(analysis_plot_dir, exist_ok=True)

    kernels = SklearnLogRegAnalyzer.analyze_model_directory(model_path)
    print(f"Extracted kernels from {len(kernels)} models")

    save_path = analysis_plot_dir / "sklearn_logreg_kernels.png"
    plot_sklearn_logreg_kernels(kernels, save_path)


def parse_p_values(p_str: str) -> list:
    """Parse comma-separated p values."""
    if not p_str:
        return None
    return [float(p.strip()) for p in p_str.split(",")]


def parse_input_shape(shape_str: str) -> Tuple[int, int]:
    """Parse input shape string like '1024,97' into tuple."""
    parts = shape_str.split(",")
    if len(parts) != 2:
        raise ValueError(
            f"Input shape must be 'T,D' (e.g., '1024,97'), got: {shape_str}"
        )
    return (int(parts[0].strip()), int(parts[1].strip()))


def parse_window_sizes(sizes_str: str) -> List[int]:
    """Parse comma-separated window sizes."""
    if not sizes_str:
        return None
    return [int(s.strip()) for s in sizes_str.split(",")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deep analysis of Logistic Regression, EasyToClassify, and LSTM weights."
    )
    parser.add_argument(
        "--dir",
        "-d",
        type=str,
        required=False,
        help="Path to LogReg results directory containing .pisces files",
    )
    parser.add_argument(
        "--etc-dir",
        "-e",
        type=str,
        required=False,
        help="Path to EasyToClassify results directory containing .pisces files",
    )
    parser.add_argument(
        "--lstm-dir",
        "-l",
        type=str,
        required=False,
        help="Path to LSTM results directory containing .pisces files",
    )
    parser.add_argument(
        "--n-clusters",
        "-n",
        type=int,
        default=1,
        help="Number of clusters for K-means (LogReg). Default=1 (no clustering).",
    )
    parser.add_argument(
        "--kernel-width",
        "-k",
        type=int,
        default=71,
        help="Kernel width for ETC analysis. Default=71.",
    )
    parser.add_argument(
        "--taylor",
        "-t",
        action="store_true",
        help="Generate Taylor expansion and Hessian analysis plots (LogReg).",
    )
    parser.add_argument(
        "--p-values",
        "-p",
        type=str,
        default="0.3,0.5,0.7",
        help="Comma-separated operating points for Hessian visualization. Default='0.3,0.5,0.7'.",
    )
    parser.add_argument(
        "--p-ref",
        type=float,
        default=0.3,
        help="Reference probability for higher-order Taylor analysis. Default=0.3.",
    )
    # LSTM-specific arguments
    parser.add_argument(
        "--lstm-input-shape",
        type=str,
        default="1024,97",
        help="Input shape for LSTM as 'T,D' (sequence_length,features). Default='1024,97'.",
    )
    # Generate default string from constant
    default_window_sizes_str = ",".join(map(str, DEFAULT_WINDOW_HALF_SIZES))
    parser.add_argument(
        "--lstm-window-sizes",
        "-win",
        type=str,
        default=default_window_sizes_str,
        help=f"Comma-separated window half-widths for LSTM receptive field analysis. Default is --lstm-window-sizes='{default_window_sizes_str}'.",
    )
    parser.add_argument(
        "--lstm-n-samples",
        "-nt",
        type=int,
        default=10,
        help="Number of output timesteps to sample for LSTM analysis. Default=10.",
    )
    parser.add_argument(
        "--lstm-max-models",
        type=int,
        default=None,
        help="Maximum number of LSTM models to analyze (default: all). Use to limit analysis time.",
    )
    parser.add_argument(
        "--lstm-skip-plots",
        action="store_true",
        help="Skip individual model plots, only generate aggregated results.",
    )
    parser.add_argument(
        "--glob",
        "-g",
        type=str,
        action="append",
        default=None,
        help="Glob pattern for loading real input data from .npz files (e.g., 'feature_cache/spectrogram/walch*.npz'). If not provided, synthetic random noise is used.",
    )
    parser.add_argument(
        "--plot-dir",
        "-o",
        type=str,
        default="analysis_plots",
        help=f"Output to path dir. Default: analysis_plots.",
    )
    parser.add_argument(
        "--sklearn-dir",
        "-sk",
        type=str,
        required=False,
        help="Path to directory containing sklearn-backend LogisticRegression .pisces files.",
    )

    args = parser.parse_args()

    if not args.dir and not args.etc_dir and not args.lstm_dir and not args.sklearn_dir:
        parser.error(
            "At least one of --dir (-d), --etc-dir (-e), --lstm-dir (-l), or --sklearn-dir (-sk) is required."
        )

    p_values = parse_p_values(args.p_values)

    if args.dir:
        analyze_kernels(
            args.dir,
            args.n_clusters,
            plot_taylor=args.taylor,
            p_values=p_values,
            p_ref=args.p_ref,
        )

    if args.etc_dir:
        analyze_etc_kernels(args.etc_dir, args.kernel_width)

    if args.lstm_dir:
        input_shape = parse_input_shape(args.lstm_input_shape)
        window_sizes = parse_window_sizes(args.lstm_window_sizes)
        analyze_lstm_kernels(
            args.lstm_dir,
            input_shape=input_shape,
            window_half_widths=window_sizes,
            n_output_samples=args.lstm_n_samples,
            max_models=args.lstm_max_models,
            skip_individual_plots=args.lstm_skip_plots,
            data_glob=args.glob,
            plot_dir=args.plot_dir
        )

    if args.sklearn_dir:
        analyze_sklearn_logreg_kernels(args.sklearn_dir, plot_dir=args.plot_dir)
