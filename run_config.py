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

from pisces2.configuration import (
    CrossValidationConfig,
    TrainingConfig,
    get_config_by_name,
)
from pisces2.cv_orchestrator import CVOrchestrator
from pisces2.data_sets import DataSetObject


# =============================================================================
# Configuration
# =============================================================================

PISCES_DIR = Path(__file__).parent
RESULTS_BASE_DIR = PISCES_DIR / "results"


def expected_data_dir(data_set_name: str) -> Path:
    return PISCES_DIR / "data" / data_set_name

DREAMT_NO_OSA = ["S015",
"S016",
"S020",
"S027",
"S036",
"S049",
"S050",
"S052",
"S063",
"S065",
"S069",
"S070",
"S079",
"S080",
"S087",
"S088",
"S092",
"S094",
"S095",
"S098",]

dataset_ignore_ids = {
    "buzz_walch_et_al": ["7749105", "8258170", "5383425"],
    "walch_et_al": ["7749105", "8258170", "5383425"],
    "dreamt": list(set(DREAMT_NO_OSA + ["S098", "S092", "S088", "S079", "S070", "S069", "S052", "S049", "S046"])),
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
    "weaver": [
        '7514022123',
        '7514040523',
        '7515112122'
    ],
    "hybrid_motion": ["7749105", "8258170", "5383425"],
    "chop": ["332"],
}


# =============================================================================
# Helper Functions
# =============================================================================


def load_datasets(dataset_names: List[str]) -> List[DataSetObject]:
    """Load and parse specified datasets."""
    datasets = []
    data_set_paths = [(name, expected_data_dir(name)) for name in dataset_names]
    for name, path in data_set_paths:
        print(f"Loading dataset {name} from {path}")
        all_sets = DataSetObject.find_data_sets(path)
        dataset = all_sets.get(name)
        if dataset:
            dataset.parse_data()
            print(f"  Loaded {len(dataset.ids)} subjects")
            datasets.append(dataset)
        else:
            raise ValueError(f"  WARNING: Dataset {name} not found at {path}")

    return datasets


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
    assert (cfg_json := json_dict.get("model_config")) is not None
    enable_plotting = json_dict.get("enable_plotting", True)

    assert (model_cfg_json := json_dict.get("model_config")) is not None
    assert (cv_cfg_json := json_dict.get("cv_config")) is not None
    assert (training_cfg_json := json_dict.get("training_config")) is not None
    num_classes = model_cfg_json["num_classes"]
    config_class = get_config_by_name(model_cfg_json.pop("name"))

    # Set up configurations
    model_config = config_class(**model_cfg_json)
    cv_config = CrossValidationConfig(**cv_cfg_json)
    training_config = TrainingConfig(**training_cfg_json)

    processing_type = None
    processing_kwargs = {}
    if "processing_config" in json_dict:
        processing_type = json_dict["processing_config"]["type"]
        processing_kwargs = json_dict["processing_config"].get("kwargs", {})

    if cv_config.run_extn is None:
        cv_config.run_extn = f"CV_{num_classes}_classes_{run_time_str}"
    cv_config.results_base_dir = RESULTS_BASE_DIR
    cv_config.feature_cache_dir = PISCES_DIR / "feature_cache"

    training_sets = cv_config.training_sets
    testing_sets = cv_config.testing_sets
    validation_sets = cv_config.validation_sets

    print("=" * 80)
    print(f"STARTING CV EXPERIMENT - Run ID: {run_time_str}")
    print("=" * 80)
    print(f"Training datasets: {training_sets}")
    print(f"Validation datasets: {validation_sets}")
    print(f"Testing datasets: {testing_sets}")
    print(f"Number of classes: {num_classes}")
    print()

    # Load datasets
    print("Loading datasets...")
    all_dataset_names = list(set(training_sets + validation_sets + testing_sets))
    datasets = load_datasets(all_dataset_names)

    if not datasets:
        raise ValueError("No datasets loaded! Check dataset paths.")

    print(f"\nSuccessfully loaded {len(datasets)} datasets")
    print()

    # Create orchestrator
    print("Initializing cross-validation orchestrator...")
    orchestrator = CVOrchestrator(
        model_config=model_config,
        training_config=training_config,
        cv_config=cv_config,
        data_sets=datasets,
        ignore_ids=dataset_ignore_ids,
        make_plots=enable_plotting,
        title_tag=json_dict.get("title_tag"),
        diagnosis_csv=json_dict.get("diagnosis_csv"),
        processing_type=processing_type,
        processing_kwargs=processing_kwargs,
    )

    print(f"Output directory: {orchestrator.output_dir}")
    print()

    # Run the experiment
    print("=" * 80)
    print("STARTING CROSS-VALIDATION")
    print("=" * 80)
    results_df = orchestrator.run()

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
            "wake_accuracy_val_threshold",
            "sleep_accuracy_val_threshold",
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
  # Run an experiment from a JSON config
  python run_config.py --json example_configs/LogReg_healthy.json
  
  # Run with custom output directory
  python run_config.py --json config.json --output-dir ./my_results
        """,
    )
    parser.add_argument(
        "--json", "-j", type=str, help="Path to JSON configuration file"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, help="Override results base directory"
    )
    parser.add_argument(
        "--diagnosis-csv",
        type=str,
        help="Path to clinical diagnosis CSV file (optional). This will be added to the JSON config and forwarded to the live plotter.",
    )
    parser.add_argument(
        "--title-tag",
        type=str,
        help="Custom title tag for live plotting (optional)",
    )

    args = parser.parse_args()

    if not args.json:
        parser.print_help()
        print("\nError: --json argument is required")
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

    # If user provided diagnosis CSV on CLI, inject/override into JSON config
    if args.diagnosis_csv:
        json_dict["diagnosis_csv"] = Path(args.diagnosis_csv)

    if args.title_tag:
        json_dict["title_tag"] = args.title_tag

    # Run experiment
    results = timed_run_wrapper(run_from_json, json_dict)

    print("\n✓ Done!")
