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
    # ("dreamt", PISCES_DIR / "data/dreamt"),
]
# If None, all subjects will be used
walch_ignored = ["7749105", "8258170", "5383425"]
dreamt_ignored = ["S004"]
hf_disordered_ignored = [
    "AWS001",  # healthy
    "AWS002",  # narcolepsy
    "AWS003",  # narcolepsy
    "AWS005",  # narcolepsy
    "AWS014",  # very short recording
    "AWS020",
    "AWS022",
    "AWS026",  # healthy
    "AWS031",  # healthy
    "AWS033",  # healthy 
    ]
dataset_ignore_ids = {
    "walch_et_al": walch_ignored,
    "dreamt": dreamt_ignored,
    "hf_disordered": hf_disordered_ignored,
    "hf_raw": hf_disordered_ignored,
}

KERNEL_WIDTH=76
BASE_FILTERS=8
BASE_DILATION=3
DILATION_MULTIPLIER=4
FILTERS_MULTIPLIER=3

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
        kernel_width=KERNEL_WIDTH,
        base_filters=BASE_FILTERS,
        base_dilation=BASE_DILATION,
        dilation_multiplier=DILATION_MULTIPLIER,
        filters_multiplier=FILTERS_MULTIPLIER,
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
        kernel_width=KERNEL_WIDTH,
        base_filters=BASE_FILTERS,
        base_dilation=BASE_DILATION,
        dilation_multiplier=DILATION_MULTIPLIER,
        filters_multiplier=FILTERS_MULTIPLIER,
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
        kernel_width=KERNEL_WIDTH,
        base_filters=BASE_FILTERS,
        base_dilation=BASE_DILATION,
        dilation_multiplier=DILATION_MULTIPLIER,
        filters_multiplier=FILTERS_MULTIPLIER,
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
        kernel_width=KERNEL_WIDTH,
        base_filters=BASE_FILTERS,
        base_dilation=BASE_DILATION,
        dilation_multiplier=DILATION_MULTIPLIER,
        filters_multiplier=FILTERS_MULTIPLIER,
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
    p2s.NUM_HEADS = 6
    run_time = int(time.time())
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        kernel_width=p2s.KERNEL_WIDTH,
        base_filters=p2s.BASE_FILTERS,
        base_dilation=p2s.BASE_DILATION,
        dilation_multiplier=p2s.DILATION_MULTIPLIER,
        filters_multiplier=p2s.FILTERS_MULTIPLIER,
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


def timed_run_wrapper(run_fn: Callable, *args, **kwargs):
    start_time = time.time()
    run_fn(*args, **kwargs)
    end_time = time.time()
    print(f"Analysis completed in {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    experiment_flag = "ATTN-NOT-opt-2"
    # timed_run_wrapper(run_standard_loo_trained_healthy_only, experiment_flag=experiment_flag)
    # timed_run_wrapper(run_standard_loo_trained_healthy_and_clinical, experiment_flag=experiment_flag)
    # timed_run_wrapper(run_standard_loo_clinical_only, experiment_flag=experiment_flag)
    # timed_run_wrapper(lambda : run_random_l3o_healthy_and_clinical(10, 1, experiment_flag=experiment_flag))
    timed_run_wrapper(lambda : old_params_run_random_l3o_healthy_and_clinical(4, 2, experiment_flag=experiment_flag))
