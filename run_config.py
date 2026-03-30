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
    ProcessingConfig,
    get_config_by_name,
)
from pisces2.configuration.config_loader import ConfigLoader
from pisces2.cv_orchestrator import CVOrchestrator
from pisces2.model_io import ModelIOBundle
from pisces2.data_sets import DataSetObject
from pisces2 import templates
from pisces2.models.hpo import HPOConfig, HPOOrchestrator
from pisces2.models.random_forests import RandomForestConfig
from pisces2.models.sklearn_rf_hpo import (
    SklearnRFHPOConfig,
    merge_hpo_shard_results,
    run_sklearn_rf_hpo,
)
import pisces2.processing as proc


# =============================================================================
# Configuration
# =============================================================================

PISCES_DIR = Path(__file__).parent
RESULTS_BASE_DIR = Path(os.environ.get("PISCES_RESULTS_DIR", PISCES_DIR / "results"))
DATA_BASE_DIR = Path(os.environ.get("PISCES_DATA_DIR", PISCES_DIR / "data"))
FEATURE_CACHE_DIR = Path(os.environ.get("PISCES_FEATURE_CACHE_DIR", PISCES_DIR / "feature_cache"))


def expected_data_dir(data_set_name: str) -> Path:
    return DATA_BASE_DIR / data_set_name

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
        "AWS008",
        "AWS011",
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
        print(all_sets)
        dataset = all_sets.get(name)
        if dataset:
            dataset.parse_data()
            print(f"  Loaded {len(dataset.ids)} subjects")
            datasets.append(dataset)
        else:
            raise ValueError(f"  WARNING: Dataset {name} not found at {path}")

    return datasets


def _build_scorer_from_config(
    metrics_config: dict,
    output_dir: Path,
    num_classes: int,
) -> "MetricCSVLogger":
    """Build a MetricCSVLogger from a metrics_config dict.

    If metrics_config does not specify num_classes, it is filled from
    the model config.
    """
    from pisces2.scoring import MetricCSVLogger, build_metrics_from_config

    cfg = metrics_config.copy()
    cfg.setdefault("num_classes", num_classes)
    metrics = build_metrics_from_config(cfg)

    identity_columns = cfg.get(
        "identity_columns",
        ["subject_id", "dataset", "train_dataset", "fold"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"cv_results_{num_classes}_stages.csv"

    return MetricCSVLogger(
        filepath=str(csv_path),
        identity_columns=identity_columns,
        metrics=metrics,
    )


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
            - metrics_config: Optional dict controlling MetricCSVLogger metrics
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

    processing_config = None
    if "processing_config" in json_dict:
        processing_config = ProcessingConfig.from_dict(json_dict["processing_config"])

    shard_residue = json_dict.get("shard_residue")
    shard_mod = json_dict.get("shard_mod")
    if shard_mod is not None and shard_residue is not None:
        print(f"Shard mode: processing residue {shard_residue} of {shard_mod}")

    if cv_config.run_extn is None:
        cv_config.run_extn = f"CV_{num_classes}_classes_{run_time_str}"
    cv_config.results_base_dir = RESULTS_BASE_DIR
    cv_config.feature_cache_dir = FEATURE_CACHE_DIR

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
    all_dataset_names = sorted(set(training_sets + validation_sets + testing_sets))
    datasets = load_datasets(all_dataset_names)

    if not datasets:
        raise ValueError("No datasets loaded! Check dataset paths.")

    print(f"\nSuccessfully loaded {len(datasets)} datasets")
    print()

    # Build scorer: use MetricCSVLogger when metrics_config is provided
    scorer = None
    metrics_config = json_dict.get("metrics_config")
    if metrics_config is not None:
        output_dir = RESULTS_BASE_DIR / cv_config.run_extn
        scorer = _build_scorer_from_config(metrics_config, output_dir, num_classes)
        # Disable plotting when using MetricCSVLogger (no plotter integration yet)
        enable_plotting = False
        print(f"Using MetricCSVLogger with {len(scorer.metrics)} metrics")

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
        processing_config=processing_config,
        shard_residue=shard_residue,
        shard_mod=shard_mod,
        scorer=scorer,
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


def spawn_shard_workers(shard_mod: int) -> list[int]:
    """Spawn shard_mod worker subprocesses, each handling one residue class.

    Reconstructs sys.argv without any existing shard args, then launches
    N copies with --shard-residue=R --shard-mod=N added explicitly.

    Returns list of return codes (one per worker).
    """
    import subprocess
    import sys

    # Strip any pre-existing shard args from argv so we can append fresh ones
    base_argv = []
    skip_next = False
    for arg in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--shard-mod", "--shard-residue", "-mod", "-res"):
            skip_next = True
            continue
        if any(
            arg.startswith(p)
            for p in ("--shard-mod=", "--shard-residue=", "-mod=", "-res=")
        ):
            continue
        base_argv.append(arg)

    processes = []
    for r in range(shard_mod):
        cmd = (
            [sys.executable, sys.argv[0]]
            + base_argv
            + [f"--shard-residue={r}", f"--shard-mod={shard_mod}"]
        )
        print(f"Spawning shard worker {r}/{shard_mod}: {' '.join(cmd)}")
        processes.append(subprocess.Popen(cmd))

    print(f"Waiting for {shard_mod} shard worker(s) to complete...")
    for p in processes:
        p.wait()

    return_codes = [p.returncode for p in processes]
    for r, rc in enumerate(return_codes):
        status = "OK" if rc == 0 else f"FAILED (code {rc})"
        print(f"  Shard {r}/{shard_mod}: {status}")
    return return_codes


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
# HPO Functions
# =============================================================================


def run_hpo_from_json(json_dict: dict):
    """
    Run hyperparameter optimization from a JSON configuration.

    Args:
        json_dict: Configuration dictionary with model_config, cv_config,
                  training_config, hpo_config, and processing_config

    Returns:
        Dictionary with HPO results and best model config
    """
    # Parse configurations
    model_cfg_json = json_dict["model_config"].copy()
    model_name = model_cfg_json.pop("name")
    config_class = get_config_by_name(model_name)
    model_config = config_class(**model_cfg_json)

    cv_config = CrossValidationConfig(**json_dict["cv_config"])
    training_config = TrainingConfig(**json_dict["training_config"])
    hpo_config = HPOConfig.from_dict(json_dict["hpo_config"])

    # Get processing config
    processing_config = ProcessingConfig.from_dict(
        json_dict.get("processing_config", {"type": "spectrogram"})
    )
    processing_config.target_X_length = model_config.x_length
    processing_config.target_Y_length = model_config.y_length

    # Get optional parameters
    diagnosis_csv = json_dict.get("diagnosis_csv")
    title_tag = json_dict.get("title_tag")

    # Load data sets
    all_set_names = sorted(set(
        cv_config.training_sets + cv_config.testing_sets + cv_config.validation_sets
    ))
    data_sets = load_datasets(all_set_names)

    # Prepare data using processing pipeline
    print("\n" + "=" * 80)
    print("DATA PREPARATION")
    print("=" * 80)

    io_bundle = proc.load_and_prepare(
        data_sets=data_sets,
        processing_config=processing_config,
        feature_cache_dir=FEATURE_CACHE_DIR,
        plots=False,
    )

    num_classes = model_config.num_classes
    io_bundle.y = io_bundle.y_for_n_classes(num_classes)

    # Separate training/testing subjects from validation subjects
    # (mirrors LOO flow in cross_validation.py which splits val out first)
    n_subjects = len(io_bundle.subject_ids)
    train_test_sets = set(cv_config.training_sets + cv_config.testing_sets)
    val_only_sets = set(cv_config.validation_sets) - train_test_sets

    train_test_mask = np.zeros(n_subjects, dtype=bool)
    for dataset_name in train_test_sets:
        train_test_mask |= (io_bundle.datasets == dataset_name)

    val_mask = np.zeros(n_subjects, dtype=bool)
    for dataset_name in val_only_sets:
        val_mask |= (io_bundle.datasets == dataset_name)

    # Apply ignore_ids (same as cv_orchestrator._filter_subjects)
    ignore_mask = np.ones(n_subjects, dtype=bool)
    for sub_idx in range(n_subjects):
        ds = io_bundle.datasets[sub_idx]
        sid = io_bundle.subject_ids[sub_idx]
        if ds in dataset_ignore_ids and sid in dataset_ignore_ids[ds]:
            ignore_mask[sub_idx] = False

    train_test_mask &= ignore_mask
    val_mask &= ignore_mask

    # Create validation bundle if validation sets exist
    val_io_bundle = None
    if np.any(val_mask):
        val_io_bundle = ModelIOBundle(
            X=io_bundle.X[val_mask],
            y=io_bundle.y[val_mask],
            time=io_bundle.time,
            datasets=io_bundle.datasets[val_mask],
            subject_ids=io_bundle.subject_ids[val_mask],
        )

    # Main bundle = only training/testing subjects
    io_bundle = ModelIOBundle(
        X=io_bundle.X[train_test_mask],
        y=io_bundle.y[train_test_mask],
        time=io_bundle.time,
        datasets=io_bundle.datasets[train_test_mask],
        subject_ids=io_bundle.subject_ids[train_test_mask],
    )

    print(f"Training/testing subjects: {len(io_bundle.subject_ids)}")
    if val_io_bundle is not None:
        print(f"Validation subjects: {len(val_io_bundle.subject_ids)}")
    print(f"Data shape: X={io_bundle.X.shape}, y={io_bundle.y.shape}")
    print("=" * 80 + "\n")

    # Set up output directory and default storage for study persistence
    output_dir = RESULTS_BASE_DIR / cv_config.run_extn if cv_config.run_extn else RESULTS_BASE_DIR / "hpo_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    if hpo_config.study_name is None:
        hpo_config.study_name = cv_config.run_extn or "hpo_study"

    if hpo_config.storage is None:
        db_path = output_dir / "hpo_study.db"
        hpo_config.storage = f"sqlite:///{db_path}"
        print(f"HPO study storage: {db_path}")

    if hpo_config.visualization_dir is None:
        hpo_config.visualization_dir = output_dir
    hpo_config.visualization_dir.mkdir(parents=True, exist_ok=True)

    # Create HPO orchestrator
    orchestrator = HPOOrchestrator(
        base_model_config=model_config,
        cv_config=cv_config,
        training_config=training_config,
        hpo_config=hpo_config,
        io_bundle=io_bundle,
        val_io_bundle=val_io_bundle,
        model_type=model_name,
    )

    # Run optimization
    hpo_results = orchestrator.run_optimization()

    # Save study results
    study_path = output_dir / "hpo_study.json"
    orchestrator.save_study(study_path)

    # Save best model config
    best_config_path = output_dir / "best_model_config.json"
    ConfigLoader.save_config_as_json(
        {"model_config": hpo_results["best_model_config"]},
        best_config_path
    )
    print(f"✓ Saved best model config to: {best_config_path}")

    return hpo_results


# =============================================================================
# Sklearn RF HPO
# =============================================================================


def run_sklearn_rf_hpo_from_json(
    json_dict: dict,
    hpo_config_dict: dict,
    shard_residue: int | None = None,
    shard_mod: int | None = None,
):
    """Run sklearn grid/random-search HPO for a Random Forest model.

    Args:
        json_dict: Standard run config dict (must contain model_config,
            cv_config, training_config, and optionally processing_config).
        hpo_config_dict: Sklearn HPO config dict (param_grid, search_type, …).
        shard_residue: This worker's shard index (0 … shard_mod-1).
        shard_mod: Total number of shards.

    Returns:
        dict with best_params, best_score, cv_results.
    """
    from pisces2.configuration import get_config_by_name
    from pisces2.models.random_forests import RandomForestConfig

    # ------------------------------------------------------------------ #
    # Parse configs
    # ------------------------------------------------------------------ #
    run_time = json_dict.get("run_time", int(time.time()))
    run_time_str = str(run_time)

    model_cfg_json = json_dict["model_config"].copy()
    model_name = model_cfg_json.pop("name")
    config_class = get_config_by_name(model_name)
    if not issubclass(config_class, RandomForestConfig):
        raise ValueError(
            f"Sklearn HPO is only supported for RandomForest models, got {model_name}"
        )

    model_config: RandomForestConfig = config_class(**model_cfg_json)
    cv_config = CrossValidationConfig(**json_dict["cv_config"])
    num_classes = model_config.num_classes

    processing_config = ProcessingConfig.from_dict(
        json_dict.get("processing_config", {"type": "spectrogram"})
    )
    processing_config.target_X_length = model_config.x_length
    processing_config.target_Y_length = model_config.y_length

    if cv_config.run_extn is None:
        cv_config.run_extn = f"RF_HPO_{num_classes}_classes_{run_time_str}"
    cv_config.results_base_dir = RESULTS_BASE_DIR
    cv_config.feature_cache_dir = FEATURE_CACHE_DIR

    hpo_config = SklearnRFHPOConfig.from_dict(hpo_config_dict)

    # Auto-pick scoring from num_classes if not explicitly set in hpo_config
    if "scoring" not in hpo_config_dict:
        hpo_config.scoring = "roc_auc" if num_classes == 2 else "roc_auc_ovr"

    output_dir = RESULTS_BASE_DIR / cv_config.run_extn
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"SKLEARN RF HPO — Run ID: {run_time_str}")
    print("=" * 80)
    print(f"Model        : {model_name}")
    print(f"Num classes  : {num_classes}")
    print(f"Search type  : {hpo_config.search_type}")
    print(f"Scoring      : {hpo_config.scoring}")
    print(f"CV folds     : {hpo_config.cv_folds}")
    print(f"Param grid   : {hpo_config.param_grid}")
    print(f"Output dir   : {output_dir}")
    if shard_mod is not None and shard_residue is not None:
        print(f"Shard        : {shard_residue} / {shard_mod}")
    print()

    # ------------------------------------------------------------------ #
    # Load datasets
    # ------------------------------------------------------------------ #
    all_dataset_names = sorted(
        set(cv_config.training_sets + cv_config.validation_sets + cv_config.testing_sets)
    )
    datasets = load_datasets(all_dataset_names)
    if not datasets:
        raise ValueError("No datasets loaded!")

    # ------------------------------------------------------------------ #
    # Prepare IO bundle
    # ------------------------------------------------------------------ #
    loaded_sets = proc.load_data(datasets, cache_dir=None)
    io_bundle = proc.prepare_io(
        processing_config=processing_config,
        data_tuples=loaded_sets,
        feature_cache_dir=FEATURE_CACHE_DIR,
    )

    io_bundle.y = io_bundle.y_for_n_classes(num_classes)

    # ------------------------------------------------------------------ #
    # Filter to training subjects only (exclude val-only sets)
    # ------------------------------------------------------------------ #
    train_test_sets = set(cv_config.training_sets + cv_config.testing_sets)
    n_subjects = len(io_bundle.subject_ids)

    # Dataset membership mask
    use_mask = np.zeros(n_subjects, dtype=bool)
    for ds_name in train_test_sets:
        use_mask |= io_bundle.datasets == ds_name

    # Ignore-list mask
    ignore_mask = np.ones(n_subjects, dtype=bool)
    for idx in range(n_subjects):
        ds = io_bundle.datasets[idx]
        sid = io_bundle.subject_ids[idx]
        if ds in dataset_ignore_ids and sid in dataset_ignore_ids[ds]:
            ignore_mask[idx] = False

    combined_mask = use_mask & ignore_mask
    from pisces2.model_io import ModelIOBundle

    train_bundle = ModelIOBundle(
        X=io_bundle.X[combined_mask],
        y=io_bundle.y[combined_mask],
        time=io_bundle.time,
        datasets=io_bundle.datasets[combined_mask],
        subject_ids=io_bundle.subject_ids[combined_mask],
    )
    print(f"Training subjects: {len(train_bundle.subject_ids)}")

    # ------------------------------------------------------------------ #
    # Save HPO config alongside results
    # ------------------------------------------------------------------ #
    with open(output_dir / "hpo_config.json", "w") as f:
        json.dump(hpo_config.to_dict(), f, indent=2)

    # ------------------------------------------------------------------ #
    # Run HPO
    # ------------------------------------------------------------------ #
    return run_sklearn_rf_hpo(
        io_bundle=train_bundle,
        base_config=model_config,
        hpo_config=hpo_config,
        output_dir=output_dir,
        shard_residue=shard_residue,
        shard_mod=shard_mod,
    )


# =============================================================================
# Template Management Functions
# =============================================================================


def list_all_templates():
    """List all available config templates."""
    print("\n" + "=" * 80)
    print("AVAILABLE TEMPLATES")
    print("=" * 80)

    print("\n📦 Experiment Templates (Full Configs):")
    print("-" * 80)
    experiments = sorted(templates.experiments.EXPERIMENTS.keys())
    for exp in experiments:
        print(f"  • {exp}")

    print("\n🧠 Model Templates:")
    print("-" * 80)
    models = sorted(templates.models.MODEL_TEMPLATES.keys())
    for model in models:
        print(f"  • {model}")

    print("\n🔄 Cross-Validation Templates:")
    print("-" * 80)
    cvs = sorted(templates.cross_validation.CV_TEMPLATES.keys())
    for cv in cvs:
        print(f"  • {cv}")

    print("\n⚙️  Training Templates:")
    print("-" * 80)
    trainings = sorted(templates.training.TRAINING_TEMPLATES.keys())
    for training in trainings:
        print(f"  • {training}")

    print("\n🔧 Processing Templates:")
    print("-" * 80)
    processings = sorted(templates.processing.PROCESSING_TEMPLATES.keys())
    for processing in processings:
        print(f"  • {processing}")

    print("\n" + "=" * 80)
    print(f"Total: {len(experiments)} experiments, {len(models)} models, "
          f"{len(cvs)} CV configs, {len(trainings)} training configs, "
          f"{len(processings)} processing configs")
    print("=" * 80 + "\n")


def generate_config_from_template(template_name: str, output_path: Path, format: str = "json"):
    """
    Generate a config file from an experiment template.

    Args:
        template_name: Name of experiment template
        output_path: Where to save the generated config
        format: "json" or "yaml"
    """
    if template_name not in templates.experiments.EXPERIMENTS:
        print(f"❌ Error: Unknown template '{template_name}'")
        print(f"\nAvailable templates:")
        for name in sorted(templates.experiments.EXPERIMENTS.keys()):
            print(f"  • {name}")
        return False

    experiment = templates.experiments.EXPERIMENTS[template_name]

    try:
        if format == "json":
            ConfigLoader.save_config_as_json(experiment, output_path)
        elif format == "yaml":
            ConfigLoader.save_config_as_yaml(experiment, output_path)
        else:
            print(f"❌ Error: Unknown format '{format}'. Use 'json' or 'yaml'.")
            return False

        print(f"✓ Generated {format.upper()} config: {output_path}")
        return True
    except Exception as e:
        print(f"❌ Error generating config: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_from_template(template_name: str):
    """
    Run an experiment directly from a template (no file needed).

    Args:
        template_name: Name of experiment template
    """
    if template_name not in templates.experiments.EXPERIMENTS:
        print(f"❌ Error: Unknown template '{template_name}'")
        print(f"\nAvailable templates:")
        for name in sorted(templates.experiments.EXPERIMENTS.keys()):
            print(f"  • {name}")
        return None

    print(f"📋 Running experiment from template: {template_name}")
    experiment = templates.experiments.EXPERIMENTS[template_name]

    # Convert to JSON dict format expected by run_from_json
    json_dict = ConfigLoader._config_to_dict(experiment)

    return run_from_json(json_dict)


def run_batch_experiments(yaml_config: dict):
    """
    Run multiple experiments from a YAML batch config.

    Args:
        yaml_config: Dict with 'experiments' key containing multiple experiment configs
    """
    if "experiments" not in yaml_config:
        print("❌ Error: YAML config must have 'experiments' key for batch mode")
        return None

    experiments = yaml_config["experiments"]
    results = {}

    print(f"\n{'=' * 80}")
    print(f"BATCH EXPERIMENT MODE: Running {len(experiments)} experiments")
    print(f"{'=' * 80}\n")

    for exp_name, exp_config in experiments.items():
        print(f"\n{'=' * 80}")
        print(f"🚀 Running experiment: {exp_name}")
        print(f"{'=' * 80}\n")

        try:
            result = run_from_json(exp_config)
            results[exp_name] = result
            print(f"\n✓ Completed: {exp_name}")
        except Exception as e:
            print(f"\n❌ Failed: {exp_name}")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            results[exp_name] = None

    print(f"\n{'=' * 80}")
    print(f"BATCH COMPLETE: {len([r for r in results.values() if r is not None])}/{len(experiments)} succeeded")
    print(f"{'=' * 80}\n")

    return results


# =============================================================================
# Example JSON Configurations
# =============================================================================


def create_example_configs():
    """Create example JSON configuration files."""

    examples_dir = PISCES_DIR / "example_configs"
    examples_dir.mkdir(exist_ok=True)

    # Logistic Regression


def _run_sklearn_hpo_cli(json_dict: dict, hpo_config_dict: dict, args):
    """Run sklearn-based HPO from CLI args (RF models only). Exits when done."""
    if args.shard_mod is not None and args.shard_residue is None:
        return_codes = spawn_shard_workers(args.shard_mod)
        _hpo_run_extn = json_dict.get("cv_config", {}).get("run_extn")
        if args.run_extn:
            _hpo_run_extn = args.run_extn
        if _hpo_run_extn:
            _merge_dir = RESULTS_BASE_DIR / _hpo_run_extn
        else:
            import time as _time
            _merge_dir = RESULTS_BASE_DIR / f"RF_HPO_{int(_time.time())}"
        print(f"\nMerging shard results in: {_merge_dir}")
        merge_hpo_shard_results(_merge_dir, args.shard_mod)
        exit(0 if all(rc == 0 for rc in return_codes) else 1)

    print("\n" + "=" * 80)
    print("SKLEARN RF HPO MODE")
    print("=" * 80 + "\n")
    results = timed_run_wrapper(
        run_sklearn_rf_hpo_from_json,
        json_dict,
        hpo_config_dict,
        shard_residue=args.shard_residue,
        shard_mod=args.shard_mod,
    )
    print("\n✓ Done!")
    exit(0)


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
  # List all available templates
  python run_config.py --list-templates

  # Generate config from template
  python run_config.py --generate LSTM_train_healthy_test_hc -o config.json
  python run_config.py --generate LogReg_train_clinical_test_hc -o config.yaml --format yaml

  # Run directly from template (no file needed)
  python run_config.py --template LSTM_train_healthy_test_hc

  # Run from JSON config (traditional)
  python run_config.py --json example_configs/LogReg_healthy.json

  # Run from YAML config
  python run_config.py --yaml experiments/lstm_healthy.yaml

  # Run batch experiments from YAML
  python run_config.py --yaml experiments/suite.yaml --batch

  # Run HPO from config
  python run_config.py --json experiments/rf_hpo.json --hpo
        """,
    )

    # Template operations
    parser.add_argument(
        "--list-templates",
        action="store_true",
        help="List all available config templates"
    )
    parser.add_argument(
        "--generate",
        type=str,
        metavar="TEMPLATE",
        help="Generate config file from template name"
    )
    parser.add_argument(
        "--template",
        type=str,
        metavar="TEMPLATE",
        help="Run experiment directly from template (no file needed)"
    )

    # Config file inputs
    parser.add_argument(
        "--json", "-j",
        type=str,
        help="Path to JSON configuration file"
    )
    parser.add_argument(
        "--yaml", "-y",
        type=str,
        help="Path to YAML configuration file"
    )

    # Output options
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output path for --generate (default: <template>.json)"
    )
    parser.add_argument(
        "--format",
        choices=["json", "yaml"],
        default="json",
        help="Output format for --generate (default: json)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Override results base directory"
    )

    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="Run batch of experiments from YAML"
    )

    # Separate config file inputs
    parser.add_argument(
        "--processing-config", "-pc",
        type=str,
        metavar="JSON_FILE",
        help="Path to processing config JSON file (combine with -mc, -cvc, -tc)"
    )
    parser.add_argument(
        "--model-config", "-mc",
        type=str,
        metavar="JSON_FILE",
        help="Path to model config JSON file"
    )
    parser.add_argument(
        "--cv-config", "-cvc",
        type=str,
        metavar="JSON_FILE",
        help="Path to CV config JSON file"
    )
    parser.add_argument(
        "--training-config", "-tc",
        type=str,
        metavar="JSON_FILE",
        help="Path to training config JSON file"
    )
    parser.add_argument(
        "--metrics-config", "-mtc",
        type=str,
        metavar="JSON_FILE",
        help="Path to metrics config JSON file (enables MetricCSVLogger instead of CrossValidationScorer)"
    )

    # Shard / fan-out options
    parser.add_argument(
        "--shard-mod", "-mod",
        type=int,
        default=None,
        metavar="N",
        help="Total number of shards. With -res: process only iterations where i %% N == R. Without -res: spawn N worker subprocesses.",
    )
    parser.add_argument(
        "--shard-residue", "-res",
        type=int,
        default=None,
        metavar="R",
        help="Shard index for this worker (0 to N-1). Must be used with --shard-mod.",
    )

    # Sklearn HPO config
    parser.add_argument(
        "--hpo-config", "-hpoc",
        type=str,
        metavar="JSON_FILE",
        help=(
            "Path to sklearn HPO config JSON (param_grid, search_type, cv_folds, scoring, …). "
            "When provided, runs sklearn GridSearchCV / RandomizedSearchCV instead of a standard CV run."
        ),
    )

    # Additional options
    parser.add_argument(
        "--enable-plotting", "-ep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable live plotting (default: True)"
    )
    parser.add_argument(
        "--run-extn", "-extn",
        type=str,
        help="Override cv_config run_extn (output directory name)"
    )
    parser.add_argument(
        "--diagnosis-csv",
        type=str,
        help="Path to clinical diagnosis CSV file (optional)"
    )
    parser.add_argument(
        "--title-tag",
        type=str,
        help="Custom title tag for live plotting (optional)"
    )

    args = parser.parse_args()

    # Handle template operations (these exit after completing)
    if args.list_templates:
        list_all_templates()
        exit(0)

    if args.generate:
        output_path = Path(args.output) if args.output else Path(f"{args.generate}.{args.format}")
        success = generate_config_from_template(args.generate, output_path, args.format)
        exit(0 if success else 1)

    if args.template:
        # Run directly from template
        results = timed_run_wrapper(run_from_template, args.template)
        print("\n✓ Done!")
        exit(0)

    # Override results directory if specified
    if args.output_dir:
        RESULTS_BASE_DIR = Path(args.output_dir)

    # Load configuration from JSON or YAML
    json_dict = None

    if args.json:
        json_path = Path(args.json)
        if not json_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {json_path}")

        print(f"Loading configuration from: {json_path}")
        json_dict = ConfigLoader.load_config(json_path)

    elif args.yaml:
        yaml_path = Path(args.yaml)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

        print(f"Loading configuration from: {yaml_path}")
        json_dict = ConfigLoader.load_yaml(yaml_path)

        # Check for batch mode
        if args.batch:
            if "experiments" in json_dict:
                results = run_batch_experiments(json_dict)
                print("\n✓ Done!")
                exit(0)
            else:
                print("❌ Error: --batch requires YAML with 'experiments' key")
                exit(1)

    elif any([args.processing_config, args.model_config, args.cv_config, args.training_config]):
        json_dict = {}
        for key, path_str in [
            ("processing_config", args.processing_config),
            ("model_config", args.model_config),
            ("cv_config", args.cv_config),
            ("training_config", args.training_config),
        ]:
            if path_str:
                p = Path(path_str)
                if not p.exists():
                    raise FileNotFoundError(f"Config file not found: {p}")
                print(f"Loading {key} from: {p}")
                json_dict[key] = ConfigLoader.load_config(p)
        json_dict["enable_plotting"] = True if args.enable_plotting is None else args.enable_plotting

    else:
        parser.print_help()
        print("\n❌ Error: Must specify one of: --json, --yaml, --template, --generate, --list-templates, or separate configs (-mc, -cvc, -tc [-pc] [-ep])")
        exit(1)

    # Inject CLI overrides into config
    if args.run_extn:
        json_dict.setdefault("cv_config", {})["run_extn"] = args.run_extn

    if args.enable_plotting is not None:
        json_dict["enable_plotting"] = args.enable_plotting

    if args.diagnosis_csv:
        json_dict["diagnosis_csv"] = Path(args.diagnosis_csv)

    if hasattr(args, "metrics_config") and args.metrics_config:
        p = Path(args.metrics_config)
        if not p.exists():
            raise FileNotFoundError(f"Metrics config file not found: {p}")
        print(f"Loading metrics_config from: {p}")
        json_dict["metrics_config"] = json.loads(p.read_text())

    if args.title_tag:
        json_dict["title_tag"] = args.title_tag

    # ------------------------------------------------------------------ #
    # HPO mode (--hpoc): sklearn for RF models, Optuna for everything else
    # ------------------------------------------------------------------ #
    if args.hpo_config:
        hpo_config_path = Path(args.hpo_config)
        if not hpo_config_path.exists():
            raise FileNotFoundError(f"HPO config file not found: {hpo_config_path}")
        print(f"Loading HPO config from: {hpo_config_path}")
        with open(hpo_config_path) as _f:
            hpo_config_dict = json.load(_f)

        model_name = json_dict.get("model_config", {}).get("name", "")
        config_class = get_config_by_name(model_name)

        if issubclass(config_class, RandomForestConfig):
            _run_sklearn_hpo_cli(json_dict, hpo_config_dict, args)
        else:
            # Non-sklearn model: route to Optuna HPO
            json_dict["hpo_config"] = hpo_config_dict

    # ------------------------------------------------------------------ #
    # Standard CV / Optuna HPO mode
    # ------------------------------------------------------------------ #

    # Fan-out: --shard-mod N alone spawns N worker subprocesses
    if args.shard_mod is not None and args.shard_residue is None:
        return_codes = spawn_shard_workers(args.shard_mod)
        exit(0 if all(rc == 0 for rc in return_codes) else 1)

    # Worker mode: inject shard params so run_from_json routes them through
    if args.shard_mod is not None:
        json_dict["shard_mod"] = args.shard_mod
    if args.shard_residue is not None:
        json_dict["shard_residue"] = args.shard_residue

    # Check if HPO mode
    if "hpo_config" in json_dict:
        print("\n" + "=" * 80)
        print("HPO MODE ENABLED")
        print("=" * 80 + "\n")
        results = timed_run_wrapper(run_hpo_from_json, json_dict)
    else:
        # Run standard experiment
        results = timed_run_wrapper(run_from_json, json_dict)

    print("\n✓ Done!")
