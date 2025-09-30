"""
1. Standard LOO training: test on every subject, one-by-one
2. MC LOO training: 
    - test on 1 subject, 
    - chosen at random, 
    - repeat N >> 0 times
3. MC L3O training: 
    - test on sets of 3 subjects, 
    - chosen at random from a single test data set, 
    - repeat N >> 0 times

Each of these is done for:
A. Healthy + Clinical training data (Walch + HF Disordered)
B. Healthy only training data (Walch only)
"""
import os
from pathlib import Path

# Control TensorFlow's C++ logging verbosity
# 0 = all messages
# 1 = filter out INFO messages
# 2 = filter out INFO + WARNING messages
# 3 = show only ERROR messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Allow TensorFlow to grow GPU memory usage as needed
# instead of pre-allocating all memory at start
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

# Control which GPU to use
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Control oneDNN operations
# 0 = disable oneDNN optimizations
# 1 = enable oneDNN optimizations (it can speed up CPU ops but may cause numerical differences)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

# Disable Intel MKL (Math Kernel Library) optimizations 
# 0 = enable MKL
# 1 = disable MKL (TF uses standard ops)
os.environ["TF_DISABLE_MKL"] = "0"

# Force synchronous GPU operations for easier debugging (may slow down performance)
# 0 = asynchronous (default, faster)
# 1 = synchronous (easier to debug errors)
os.environ["CUDA_LAUNCH_BLOCKING"] = "0" 

# Better GPU memory management
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

# os.environ["TF_DETERMINISTIC_OPS"] = "1"  # More predictable behavior

# Control Python memory allocator
os.environ["PYTHONMALLOC"] = "malloc"  # Use standard malloc

import time
from pathlib import Path
from typing import Callable, List, Tuple
import pisces2.learning as plearn
import pisces2_scoring as p2s
PISCES_DIR = Path(__file__).parent.parent if __file__ else Path.cwd()
RESULTS_BASE_DIR = PISCES_DIR / "paper_results"
os.makedirs(RESULTS_BASE_DIR, exist_ok=True)
dataset_configs = [
    ("walch_et_al", PISCES_DIR / "data/walch_et_al"),
    ("hf_disordered", PISCES_DIR / "data/hf_disordered"),
    ("hf_raw", PISCES_DIR / "data/hf_raw"),
    ("hf_cleaned", PISCES_DIR / "data/hf_cleaned"),
    ("dreamt", PISCES_DIR / "data/dreamt"),
]
# If None, all subjects will be used
walch_ignored = ["7749105", "8258170", "5383425"]
subjects_with_None_disorders = [
    "S098",
    "S092",
    "S088",
    "S079",
    "S070",
    "S069",
    "S052",
    "S049",
]

# subjects_with_zero_shift = [
#     'S002', 'S003', 'S005', 'S006', 'S007', 'S009', 'S010', 'S011', 'S013', 'S015',
#     'S016', 'S017', 'S018', 'S019', 'S020', 'S021', 'S022', 'S023', 'S024', 'S025',
#     'S027', 'S028', 'S029', 'S030', 'S032', 'S035', 'S036', 'S037', 'S038', 'S040',
#     'S042', 'S043', 'S045', 'S047', 'S048', 'S049', 'S051', 'S053', 'S054', 'S055',
#     'S056', 'S058', 'S059', 'S061', 'S062', 'S063', 'S065', 'S066', 'S067', 'S068',
#     'S071', 'S072', 'S075', 'S076', ' eveS078', 'S081', 'S082', 'S083', 'S084', 'S086',
#     'S087', 'S088', 'S089', 'S090', 'S093', 'S095', 'S096', 'S097', 'S098', 'S099',
#     'S102', 'S103'
# ]
dreamt_ignored = subjects_with_None_disorders + ['S046'] # S046 has bad accelerometer data
hf_disordered_ignored = [
    "AWS001",  # healthy
    "AWS002",  # narcolepsy
    "AWS003",  # narcolepsy
    "AWS005",  # narcolepsy
    "AWS014",  # very short recording
    "AWS022",  # very short recording
    # "AWS020",
    # "AWS022",
    "AWS026",  # healthy
    "AWS031",  # healthy
    "AWS033",  # healthy 
    ]
dataset_ignore_ids = {
    "walch_et_al": walch_ignored,
    "dreamt": dreamt_ignored,
    "hf_disordered": hf_disordered_ignored,
    "hf_raw": hf_disordered_ignored,
    "hf_cleaned": hf_disordered_ignored,
}

BEST_DICT = {
    "params": {
        "base_dilation": 2,
        "base_filters": 8,
        "dilation_multiplier": 3,
        "filters_multiplier": 3,
        "kernel_width": 76,
        "l1reg": 3.0184161084745957e-06,
        "lr": 0.004454505021481448,
        "num_heads": 1,
        "weight_decay": 0.003020833190612237
    }
}


def run_with_config(config: plearn.LOOClassifierConfig,
                    dataset_roots: List[Tuple[str, Path]]):


    # classifier, results, summary | None
    _ = plearn.run_multi_dataset_analysis(
        dataset_roots,
        p2s.SleepClassifier,
        dataset_ignore_ids=dataset_ignore_ids,
        config=config,
    )

def run_standard_loo_trained_healthy_and_clinical(mc_iter: int = 1, experiment_flag: str = ""):
    training_sets = ["walch_et_al", "hf_raw"]
    testing_sets = training_sets
    run_time = int(time.time())
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        **BEST_DICT["params"],
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        leave_k_out=None,  # default is true LOO
        mc_iter=mc_iter,  # repeats LOO this many times
        results_base_dir=RESULTS_BASE_DIR,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        tag=f"{run_time}_{experiment_flag}",  # provide a uniqueness tag for the run
        roc_legend=f"Tr: Healthy + Clin.: {experiment_flag}",
        run_extn=f"LOO-{experiment_flag}",
        force_retrain=True
    )

    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])


def run_standard_loo_trained_healthy_only(mc_iter: int = 1, experiment_flag: str = ""):
    run_time = int(time.time())
    training_sets = ["walch_et_al"]
    testing_sets = ["walch_et_al", "hf_raw"]
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        **BEST_DICT["params"],
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        leave_k_out=None,  # default is true LOO
        mc_iter=mc_iter,  # repeats LOO this many times
        results_base_dir=RESULTS_BASE_DIR,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        tag=f"{run_time}_{experiment_flag}",  # provide a uniqueness tag for the run
        roc_legend=f"Tr: Healthy Only {experiment_flag}",
        run_extn=f"LOO-{experiment_flag}",
        force_retrain=True,
    )

    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])


def run_standard_loo_clinical_only(mc_iter: int = 1, experiment_flag: str = ""):
    testing_sets = ["hf_disordered"]
    training_sets = testing_sets
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        **BEST_DICT["params"],
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        leave_k_out=None,  # default is true LOO
        mc_iter=mc_iter,  # repeats LOO this many times
        results_base_dir=RESULTS_BASE_DIR,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        tag=f"{int(time.time())}_{experiment_flag}",  # provide a uniqueness tag for the run
        roc_legend="Tr: Clin. Only",
        run_extn=f"LOO-clin-only-{experiment_flag}",
        force_retrain=True
    )

    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])

def run_random_l3o_healthy_and_clinical(lko_mc_iter: 5, same_k_mc_iter: int = 5,
                                        experiment_flag: str = ""):
    lko = 3
    training_sets = ["walch_et_al"]
    testing_sets = ["hf_raw"]
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        **BEST_DICT['params'],
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        results_base_dir=RESULTS_BASE_DIR,
        tag=f"{int(time.time())}",  # provide a uniqueness tag for the run
        leave_k_out=lko,
        leave_k_out_mc_iter=lko_mc_iter,
        k_new=[0, 1, 2, 5, 10, 20, -lko],
        # k_new=[-lko],
        mc_iter=same_k_mc_iter,
        roc_legend=f"Tr: Healthy + Clin. (L{lko}O) {experiment_flag}",
        run_extn=f"L{lko}O-{experiment_flag}",
    )
    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])

def old_params_run_random_l3o_healthy_and_clinical(lko_mc_iter: 5, same_k_mc_iter: int = 5,
                                        experiment_flag: str = ""):
    lko = 3
    training_sets = ["walch_et_al"]
    testing_sets = ["hf_raw"]
    run_time = int(time.time())
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        kernel_width=61,
        base_filters=4,
        base_dilation=2,
        dilation_multiplier=2,
        filters_multiplier=2,
        num_heads=6,
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        results_base_dir=RESULTS_BASE_DIR,
        tag=f"{run_time}",  # provide a uniqueness tag for the run
        leave_k_out=lko,
        leave_k_out_mc_iter=lko_mc_iter,
        k_new=[0, 1, 2, 5, 10, 20, -lko],
        # k_new=[-lko],
        mc_iter=same_k_mc_iter,
        roc_legend=f"Tr: Healthy + Clin. (L{lko}O) {experiment_flag}",
        run_extn=f"L{lko}O-{experiment_flag}",
    )
    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])

set_names_pretty = {
    "walch_et_al": "Healthy",
    "hf_raw": "Clinical 1",
    "dreamt": "Clinical 2",
}
def run_from_json(json_dict: dict):
    run_time = json_dict.get("run_time", int(time.time()))
    run_time = f"{run_time}_b"
    training_sets = json_dict['training_sets']
    testing_sets = json_dict['testing_sets']
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        **json_dict['params'],
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=training_sets,
        testing_sets=testing_sets,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        results_base_dir=RESULTS_BASE_DIR,
        tag=f"{run_time}",  # provide a uniqueness tag for the run
        leave_k_out=json_dict.get('leave_k_out', None),
        leave_k_out_mc_iter=json_dict.get('leave_k_out_mc_iter', None),
        k_new=json_dict.get('k_new', []),
        mc_iter=json_dict.get('mc_iter', 1),
        roc_legend=json_dict.get(
            'roc_legend',
            f"Tr: {' + '.join(map(lambda t: set_names_pretty.get(t, t), training_sets))}"),
        run_extn=json_dict.get('run_extn', f"CV-{run_time}"),
    )
    run_with_config(classifier_config, 
                    [d for d in dataset_configs if d[0] in training_sets + testing_sets])


def timed_run_wrapper(run_fn: Callable, *args, **kwargs):
    start_time = time.time()
    run_fn(*args, **kwargs)
    end_time = time.time()
    print(f"Analysis completed in {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    import argparse

    args = argparse.ArgumentParser()
    args.add_argument("--experiment_flag", type=str, default="")
    args.add_argument("--json", "-j", nargs=1, action="store", help="Path to JSON config file")
    parsed_args = args.parse_args()
    experiment_flag = parsed_args.experiment_flag
    json_file = parsed_args.json[0] if parsed_args.json else None
    if json_file:
        import json
        with open(json_file, 'r') as jf:
            json_dict = json.load(jf)
        timed_run_wrapper(run_from_json, json_dict)
    else:
        # timed_run_wrapper(run_standard_loo_trained_healthy_only, experiment_flag=experiment_flag)
        # timed_run_wrapper(run_standard_loo_trained_healthy_and_clinical, experiment_flag=experiment_flag)
        # timed_run_wrapper(run_standard_loo_clinical_only, experiment_flag=experiment_flag)
        timed_run_wrapper(lambda : run_random_l3o_healthy_and_clinical(10, 1, experiment_flag=experiment_flag))
        # timed_run_wrapper(lambda : old_params_run_random_l3o_healthy_and_clinical(4, 2, experiment_flag=experiment_flag))
