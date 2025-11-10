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

from copy import deepcopy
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

from pisces2.configuration import ModelConfig, CrossValidationConfig, TrainingConfig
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


def create_model_factory(model_config: ModelConfig,
                         training_config: TrainingConfig) -> Callable[[], TwoPathSleepModel]:
    """Create a factory function that builds fresh model instances."""

    def factory():
        return TwoPathSleepModel(
            num_classes=model_config.num_classes,
            base_filters=model_config.base_filters,
            filters_multiplier=model_config.filters_multiplier,
            kernel_width=model_config.kernel_width,
            base_dilation=model_config.base_dilation,
            dilation_multiplier=model_config.dilation_multiplier,
            regularization=training_config.l1reg,
            narrow_layers=model_config.n_main_layers,
            wide_layers=model_config.n_dilated_layers,
            regularizer="l1l2",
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
    num_classes = json_dict.get("num_classes", 4)
    enable_plotting = json_dict.get("enable_plotting", True)

    if (cfg_json := json_dict.get("model_config")) is not None:
        model_config = ModelConfig(num_classes=num_classes, **cfg_json)
    if (cfg_json := json_dict.get("cv_config")) is not None:
        cv_config = CrossValidationConfig(**cfg_json)
    if (cfg_json := json_dict.get("training_config")) is not None:
        training_config = TrainingConfig(**cfg_json)
    
    if cv_config.run_extn is None:
        cv_config.run_extn = f"CV_{num_classes}_classes_{run_time_str}"
    cv_config.results_base_dir = RESULTS_BASE_DIR
    cv_config.feature_cache_dir = PISCES_DIR / "feature_cache"

    training_sets = cv_config.training_sets
    testing_sets = cv_config.testing_sets

    print("=" * 80)
    print(f"STARTING CV EXPERIMENT - Run ID: {run_time_str}")
    print("=" * 80)
    print(f"Training datasets: {training_sets}")
    print(f"Testing datasets: {testing_sets}")
    print(f"Number of classes: {num_classes}")
    print()

    # Load datasets
    print("Loading datasets...")
    all_dataset_names = list(set(training_sets + testing_sets))
    datasets = load_datasets(all_dataset_names)

    if not datasets:
        raise ValueError("No datasets loaded! Check dataset paths.")

    print(f"\nSuccessfully loaded {len(datasets)} datasets")
    print()

    # Create model factory
    model_factory = create_model_factory(model_config,
                                         training_config)

    # Create orchestrator
    print("Initializing cross-validation orchestrator...")
    orchestrator = CVOrchestrator(
        model_factory=model_factory,
        model_config=model_config,
        training_config=training_config,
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
            "wake_accuracy_test_threshold",
            "sleep_accuracy_test_threshold",
            "overall_accuracy",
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

    # Logistic Regression
    config_base = {
        "num_classes": 2,
        "enable_plotting": True,
        "model_config": {
            "base_dilation": 2,
            "base_filters": 4,
            "dilation_multiplier": 3,
            "filters_multiplier": 3,
            "kernel_width": 31,
        },
        "cv_config": {
            "training_sets": [],
            "testing_sets": [],
            "cv_type": "LOO",
            "leave_k_out": None,
            "mc_iterations": 1,
        },
        "training_config": {
            "l1reg": 3.02e-6,
            "run_seed": 123,
            "epochs": 100,
            "batch_size": 16,
            "lr": 4.45e-3,
            "weight_decay": 3e-3,
        }

    }

    # Example 0: LOO on healthy only
    config_0 = deepcopy(config_base)
    config_0["cv_config"]["training_sets"] = ["walch_et_al"]
    config_0["cv_config"]["testing_sets"] = ["walch_et_al"]
    # Example: Log Reg on healthy
    # set these layers to 0, to only use final Conv1D
    config_lr = deepcopy(config_0)
    config_lr["model_config"]["n_main_layers"] = 0
    config_lr["model_config"]["n_dilated_layers"] = 0


    # Example 1: Simple LOO on healthy + clinical (2-class)
    config_1 = deepcopy(config_base)
    config_1["cv_config"]["training_sets"] = ["walch_et_al", "hf_cleaned"]
    config_1["cv_config"]["testing_sets"] = ["walch_et_al", "hf_cleaned"]


    # Save examples
    configs = [
        ("loo_2class_healthy.json", config_0),
        ("loo_2class_LogReg_healthy.json", config_lr),
        ("loo_2class_healthy_clinical.json", config_1),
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
        "--output-dir", "-o", type=str, help="Override results base directory"
    )

    args = parser.parse_args()

    if args.create_examples:
        print("Creating example configurations...")
        create_example_configs()
        print("\nExample configurations created in example_configs/")
        print("\nRun with:")
        print(
            "  python run_config.py --json example_configs/....json"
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
