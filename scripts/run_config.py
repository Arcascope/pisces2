"""
Modern cross-validation runner using modular pisces2 architecture.

Replaces the monolithic pisces2.learning approach with:
- Separate model and CV configurations
- Model-driven preprocessing
- Integrated live visualization
- Cleaner separation of concerns

Usage:
    python run_config.py --json config.json
    python run_config.py --create-examples  # Create example configs
"""

import os
from pathlib import Path
import json
import time
from typing import List, Tuple, Callable

# Set TensorFlow environment before importing
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import tensorflow as tf

from pisces2.configuration import ModelConfig, CrossValidationConfig
from pisces2.models import TwoPathSleepModel
from pisces2.cv_orchestrator import CVOrchestrator
from pisces2.data_sets import DataSetObject
from pisces2.live_plotting import LiveCVPlotter


# =============================================================================
# Configuration
# =============================================================================

PISCES_DIR = Path(__file__).parent.parent
RESULTS_BASE_DIR = PISCES_DIR / "modular_cv_results"

dataset_configs = [
    ("walch_et_al", PISCES_DIR / "data" / "walch_et_al"),
    ("hf_cleaned", PISCES_DIR / "data" / "hf_cleaned"),
    ("dreamt", PISCES_DIR / "data" / "dreamt"),
    ("hybrid_motion", PISCES_DIR / "data" / "hybrid_motion"),
    ("chop", PISCES_DIR / "data" / "chop"),
]

dataset_ignore_ids = {
    "walch_et_al": ["7749105", "8258170", "5383425"],
    "dreamt": ["S098", "S092", "S088", "S079", "S070", "S069", "S052", "S049", "S046"],
    "hf_cleaned": [
        "AWS001",
        "AWS002",
        "AWS003",
        "AWS005",
        "AWS014",
        "AWS022",
        "AWS026",
        "AWS031",
        "AWS033",
    ],
    "hybrid_motion": ["7749105", "8258170", "5383425"],
    "chop": ["332"],
}

set_names_pretty = {
    "walch_et_al": "Healthy",
    "hf_cleaned": "Clinical",
    "dreamt": "DREAMT",
    "hybrid_motion": "Hybrid",
    "chop": "CHOP",
}


# =============================================================================
# Helper Functions
# =============================================================================


def load_datasets(dataset_names: List[str]) -> List[DataSetObject]:
    """Load and parse specified datasets."""
    datasets = []
    for name, path in dataset_configs:
        if name in dataset_names:
            print(f"Loading dataset {name} from {path}")
            all_sets = DataSetObject.find_data_sets(path)
            dataset = all_sets.get(name)
            if dataset:
                dataset.parse_data()
                print(f"  Loaded {len(dataset.ids)} subjects")
                datasets.append(dataset)
            else:
                print(f"  WARNING: Dataset {name} not found at {path}")
    return datasets


def create_model_factory(model_config: ModelConfig) -> Callable[[], TwoPathSleepModel]:
    """Create a factory function that builds fresh model instances."""

    def factory():
        return TwoPathSleepModel(
            num_classes=model_config.num_classes,
            base_filters=model_config.base_filters,
            filters_multiplier=model_config.filters_multiplier,
            kernel_width=model_config.kernel_width,
            base_dilation=model_config.base_dilation,
            dilation_multiplier=model_config.dilation_multiplier,
            regularization=model_config.l1reg,
            regularizer="l1",
            softmax_output=False,
        )

    return factory


def run_from_json(json_dict: dict):
    """Run cross-validation experiment from JSON configuration.

    Args:
        json_dict: Dictionary with keys:
            - training_sets: List of dataset names for training
            - testing_sets: List of dataset names for testing
            - num_classes: Number of sleep stages (2, 3, or 4)
            - params: Dict of model/training hyperparameters
            - cv_type: "LOO", "LKO", or "MC_LOO"
            - leave_k_out: k value for LKO (optional)
            - mc_iterations: Number of MC iterations (optional)
            - run_seed: Random seed (optional)
            - run_time: Timestamp for run ID (optional)
            - enable_plotting: Whether to enable live plotting (optional, default True)
    """
    # Parse JSON configuration
    run_time = json_dict.get("run_time")
    if run_time is None:
        run_time = int(time.time())
    run_time_str = str(run_time)

    training_sets = json_dict["training_sets"]
    testing_sets = json_dict["testing_sets"]
    num_classes = json_dict.get("num_classes", 4)
    params = json_dict.get("params", {})
    enable_plotting = json_dict.get("enable_plotting", True)

    print("=" * 80)
    print(f"STARTING CV EXPERIMENT - Run ID: {run_time_str}")
    print("=" * 80)
    print(f"Training datasets: {training_sets}")
    print(f"Testing datasets: {testing_sets}")
    print(f"Number of classes: {num_classes}")
    print()

    # Create model configuration
    model_config = ModelConfig(
        num_classes=num_classes,
        kernel_width=params.get("kernel_width", 61),
        base_filters=params.get("base_filters", 4),
        base_dilation=params.get("base_dilation", 2),
        dilation_multiplier=params.get("dilation_multiplier", 3),
        filters_multiplier=params.get("filters_multiplier", 3),
        l1reg=params.get("l1reg", 9.35e-05),
    )

    # Create cross-validation configuration
    cv_config = CrossValidationConfig(
        cv_type=json_dict.get("cv_type", "LOO"),
        leave_k_out=json_dict.get("leave_k_out"),
        mc_iterations=json_dict.get("mc_iterations", 1),
        training_sets=training_sets,
        testing_sets=testing_sets,
        epochs=params.get("epochs", 50),
        batch_size=params.get("batch", 8),
        lr=params.get("lr", 0.0056),
        weight_decay=params.get("weight_decay", 0.008377),
        validation_split=params.get("validation_split", 0.1),
        results_base_dir=RESULTS_BASE_DIR,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        run_extn=json_dict.get("run_extn", f"CV-{run_time_str}"),
        run_seed=json_dict.get("run_seed"),
        force_retrain=json_dict.get("force_retrain", False),
        target_sleep_accuracy=params.get("target_sleep_accuracy", 0.95),
        focal_alpha=params.get(
            "focal_alpha"
        ),  # Will be computed from class weights if None
    )

    # Load datasets
    print("Loading datasets...")
    all_dataset_names = list(set(training_sets + testing_sets))
    datasets = load_datasets(all_dataset_names)

    if not datasets:
        raise ValueError("No datasets loaded! Check dataset paths.")

    print(f"\nSuccessfully loaded {len(datasets)} datasets")
    print()

    # Create model factory
    model_factory = create_model_factory(model_config)

    # Create orchestrator
    print("Initializing cross-validation orchestrator...")
    orchestrator = CVOrchestrator(
        model_factory=model_factory,
        model_config=model_config,
        cv_config=cv_config,
        data_sets=datasets,
        ignore_ids=dataset_ignore_ids,
    )

    # Optionally add live plotting
    if enable_plotting:
        training_name = " + ".join([set_names_pretty.get(s, s) for s in training_sets])
        orchestrator.plotter = LiveCVPlotter(
            output_dir=orchestrator.output_dir,
            training_set_name=training_name,
            num_classes=num_classes,
        )

    print(f"Output directory: {orchestrator.output_dir}")
    print()

    # Run the experiment
    print("=" * 80)
    print("STARTING CROSS-VALIDATION")
    print("=" * 80)
    results_df = orchestrator.run()

    # Create final summary figure if plotting is enabled
    if enable_plotting and orchestrator.plotter:
        csv_path = orchestrator.output_dir / f"cv_results_{num_classes}_stages.csv"
        orchestrator.plotter.create_summary_figure(csv_path)

    # Print summary
    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETE!")
    print("=" * 80)
    print(f"Total subjects evaluated: {len(results_df)}")
    print(f"Results saved to: {orchestrator.output_dir}")

    # Print aggregate metrics
    if len(results_df) > 0:
        print("\nAggregate Performance:")
        print("-" * 40)
        metrics_to_show = [
            "wake_accuracy_train_threshold",
            "sleep_accuracy_train_threshold",
            "overall_accuracy",
            "kappa",
        ]
        for metric in metrics_to_show:
            try:
                if metric in results_df.columns:
                    mean_val = float(results_df[metric].mean())
                    std_val = float(results_df[metric].std())
                    print(f"  {metric}: {mean_val:.4f} ± {std_val:.4f}")
            except Exception as e:
                print(f"Error with {metric}: {e}")
        print()

    return results_df


def timed_run_wrapper(run_fn: Callable, *args, **kwargs):
    """Wrapper to time experiment execution."""
    start_time = time.time()
    result = run_fn(*args, **kwargs)
    end_time = time.time()
    elapsed = end_time - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)
    print()
    print(f"Total execution time: {hours:02d}:{minutes:02d}:{seconds:02d}")
    return result


# =============================================================================
# Example JSON Configurations
# =============================================================================


def create_example_configs():
    """Create example JSON configuration files."""

    examples_dir = PISCES_DIR / "example_configs"
    examples_dir.mkdir(exist_ok=True)

    # Example 1: Simple LOO on healthy + clinical (2-class)
    config_1 = {
        "training_sets": ["walch_et_al", "hf_cleaned"],
        "testing_sets": ["walch_et_al", "hf_cleaned"],
        "num_classes": 2,
        "cv_type": "LOO",
        "enable_plotting": True,
        "params": {
            "epochs": 50,
            "batch": 8,
            "lr": 0.0056,
            "weight_decay": 0.008377,
            "kernel_width": 61,
            "base_filters": 4,
            "target_sleep_accuracy": 0.95,
        },
    }

    # Example 2: Leave-3-out with multiple iterations (4-class)
    config_2 = {
        "training_sets": ["walch_et_al", "hf_cleaned"],
        "testing_sets": ["hf_cleaned"],
        "num_classes": 4,
        "cv_type": "LKO",
        "leave_k_out": 3,
        "mc_iterations": 10,
        "run_seed": 42,
        "enable_plotting": True,
        "params": {
            "epochs": 50,
            "batch": 8,
            "lr": 0.0056,
            "weight_decay": 0.008377,
        },
    }

    # Example 3: Train on healthy, test on clinical (2-class)
    config_3 = {
        "training_sets": ["walch_et_al"],
        "testing_sets": ["hf_cleaned"],
        "num_classes": 2,
        "cv_type": "LOO",
        "enable_plotting": True,
        "params": {
            "epochs": 50,
            "batch": 8,
        },
    }

    # Example 4: Monte Carlo LOO (3-class, Wake-NREM-REM)
    config_4 = {
        "training_sets": ["walch_et_al", "hf_cleaned"],
        "testing_sets": ["walch_et_al", "hf_cleaned"],
        "num_classes": 3,
        "cv_type": "MC_LOO",
        "mc_iterations": 5,
        "run_seed": 123,
        "enable_plotting": True,
        "params": {
            "epochs": 50,
            "batch": 8,
            "validation_split": 0.15,
        },
    }

    # Save examples
    configs = [
        ("loo_2class_healthy_clinical.json", config_1),
        ("lko_4class_with_mc.json", config_2),
        ("loo_train_healthy_test_clinical.json", config_3),
        ("mc_loo_3class.json", config_4),
    ]

    for filename, config in configs:
        filepath = examples_dir / filename
        with open(filepath, "w") as f:
            json.dump(config, f, indent=2)
        print(f"Created {filepath}")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run cross-validation experiments with modular pisces2 architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create example configuration files
  python run_config.py --create-examples
  
  # Run an experiment from a JSON config
  python run_config.py --json example_configs/loo_2class_healthy_clinical.json
  
  # Run with custom output directory
  python run_config.py --json config.json --output-dir ./my_results
        """,
    )
    parser.add_argument(
        "--json", "-j", type=str, help="Path to JSON configuration file"
    )
    parser.add_argument(
        "--create-examples",
        action="store_true",
        help="Create example configuration files and exit",
    )
    parser.add_argument(
        "--output-dir", type=str, help="Override results base directory"
    )

    args = parser.parse_args()

    if args.create_examples:
        print("Creating example configurations...")
        create_example_configs()
        print("\nExample configurations created in example_configs/")
        print("\nRun with:")
        print(
            "  python run_config.py --json example_configs/loo_2class_healthy_clinical.json"
        )
        exit(0)

    if not args.json:
        parser.print_help()
        print("\nError: --json argument is required (or use --create-examples)")
        exit(1)

    # Override results directory if specified
    if args.output_dir:
        RESULTS_BASE_DIR = Path(args.output_dir)

    # Load and validate JSON
    json_path = Path(args.json)
    if not json_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {json_path}")

    print(f"Loading configuration from: {json_path}")
    with open(json_path, "r") as f:
        json_dict = json.load(f)

    # Run experiment
    results = timed_run_wrapper(run_from_json, json_dict)

    print("\n✓ Done!")
