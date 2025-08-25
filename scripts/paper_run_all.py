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
import time
from pathlib import Path
from typing import Callable, List, Tuple
import pisces2.learning as plearn
import pisces2_scoring as p2s
PISCES_DIR = Path(__file__).parent.parent if __file__ else Path.cwd()
RESULTS_BASE_DIR = PISCES_DIR / "paper_results"
dataset_configs = [
    ("walch_et_al", PISCES_DIR / "data/walch_et_al"),
    ("hf_disordered", PISCES_DIR / "data/hf_disordered"),
    # ("dreamt", PISCES_DIR / "data/dreamt"),
]
# If None, all subjects will be used
walch_ignored = ["7749105", "8258170", "5383425"]
WALCH_TOTAL = 31 - len(walch_ignored)  # 28 at time of writing
dreamt_ignored = ["S004"]
hf_disordered_ignored = ["AWS020", "AWS022"]
dataset_ignore_ids = {
    "walch_et_al": walch_ignored,
    "dreamt": dreamt_ignored,
    "hf_disordered": hf_disordered_ignored,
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

def run_standard_loo_trained_healthy_and_clinical(mc_iter: int = 10):
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        kernel_width=p2s.KERNEL_WIDTH,
        base_filters=p2s.BASE_FILTERS,
        base_dilation=p2s.BASE_DILATION,
        dilation_multiplier=2,
        filters_multiplier=2,
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=["walch_et_al"],
        testing_sets=["walch_et_al", "hf_disordered"],
        leave_k_out=None,  # default is true LOO
        mc_iter=mc_iter,  # repeats LOO this many times
        results_base_dir=RESULTS_BASE_DIR,
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        tag=f"{int(time.time())}",  # provide a uniqueness tag for the run
        roc_legend="Tr: Healthy + Clin.",
        run_extn="LOO",
        force_retrain=True
    )

    run_with_config(classifier_config, dataset_configs[:2])


def run_standard_loo_trained_healthy_only(mc_iter: int = 10):
    classifier_config = plearn.LOOClassifierConfig(
        num_classes=4,
        epochs=50,
        focal_alpha=p2s.CLASS_WEIGHTS,
        sleep_class_label=p2s.SLEEP_CLASS,
        kernel_width=p2s.KERNEL_WIDTH,
        base_filters=p2s.BASE_FILTERS,
        base_dilation=p2s.BASE_DILATION,
        dilation_multiplier=2,
        filters_multiplier=2,
        adaptive_alpha_tuning=False,
        balance_weights=False,
        training_sets=["walch_et_al"],
        testing_sets=["walch_et_al", "hf_disordered"],
        leave_k_out=None,  # default is true LOO
        mc_iter=mc_iter,  # repeats LOO this many times
        results_base_dir=RESULTS_BASE_DIR,
        run_extn="LOO",
        feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
        tag=f"{int(time.time())}",  # provide a uniqueness tag for the run
        roc_legend="Tr: Healthy Only",
        force_retrain=True,
    )

    run_with_config(classifier_config, dataset_configs[:2])


# def run_random_loo_healthy_and_clinical(mc_iter: int = 100):
#     lko = 1
#     classifier_config = plearn.LOOClassifierConfig(
#         num_classes=4,
#         epochs=50,
#         focal_alpha=p2s.CLASS_WEIGHTS,
#         sleep_class_label=p2s.SLEEP_CLASS,
#         kernel_width=p2s.KERNEL_WIDTH,
#         base_filters=p2s.BASE_FILTERS,
#         base_dilation=p2s.BASE_DILATION,
#         dilation_multiplier=2,
#         filters_multiplier=2,
#         adaptive_alpha_tuning=False,
#         balance_weights=False,
#         training_sets=["walch_et_al", "hf_disordered"],
#         # TODO: modify what this does so it scores/cares about how many test sets you have in random LOO
#         testing_sets=["walch_et_al", "hf_disordered"],
#         leave_k_out=lko,
#         mc_iter=mc_iter,
#         feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
#         tag=f"{int(time.time())}"  # provide a uniqueness tag for the run
#     )

#     run_with_config(classifier_config, dataset_configs[:2])


# def run_random_loo_healthy(mc_iter: int = 1):
#     lko = 1
#     WALCH_TOTAL = 28
#     WALCH_LEFT = WALCH_TOTAL - lko
#     WALCH_K_NEW = [20, 25]
#     if WALCH_LEFT > 0:
#         WALCH_K_NEW = WALCH_K_NEW + [WALCH_LEFT]
#     classifier_config = plearn.LOOClassifierConfig(
#         num_classes=4,
#         epochs=50,
#         focal_alpha=p2s.CLASS_WEIGHTS,
#         sleep_class_label=p2s.SLEEP_CLASS,
#         kernel_width=p2s.KERNEL_WIDTH,
#         base_filters=p2s.BASE_FILTERS,
#         base_dilation=p2s.BASE_DILATION,
#         dilation_multiplier=2,
#         filters_multiplier=2,
#         adaptive_alpha_tuning=False,
#         balance_weights=False,
#         training_sets=["walch_et_al"],
#         testing_sets=["walch_et_al", "hf_disordered"],
#         leave_k_out=lko,
#         mc_iter=mc_iter,
#         feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
#         tag=f"{int(time.time())}"  # provide a uniqueness tag for the run
#     )

#     run_with_config(classifier_config, dataset_configs[:2])

# def run_random_l3o_healthy_and_clinical(mc_iter: int = 1):
#     lko = 3
#     WALCH_TOTAL = 28
#     WALCH_LEFT = WALCH_TOTAL - lko
#     WALCH_K_NEW = [20, 25]
#     if WALCH_LEFT > 0:
#         WALCH_K_NEW = WALCH_K_NEW + [WALCH_LEFT]
#     classifier_config = plearn.LOOClassifierConfig(
#         num_classes=4,
#         epochs=50,
#         focal_alpha=p2s.CLASS_WEIGHTS,
#         sleep_class_label=p2s.SLEEP_CLASS,
#         kernel_width=p2s.KERNEL_WIDTH,
#         base_filters=p2s.BASE_FILTERS,
#         base_dilation=p2s.BASE_DILATION,
#         dilation_multiplier=2,
#         filters_multiplier=2,
#         adaptive_alpha_tuning=False,
#         balance_weights=False,
#         training_sets=["walch_et_al", "hf_disordered"],
#         testing_sets=["walch_et_al", "hf_disordered"],
#         leave_k_out=lko,
#         mc_iter=mc_iter,
#         feature_cache_dir=RESULTS_BASE_DIR / "feature_cache",
#         tag=f"{int(time.time())}"  # provide a uniqueness tag for the run
#     )


def timed_run_wrapper(run_fn: Callable):
    start_time = time.time()
    run_fn()
    end_time = time.time()
    print(f"Analysis completed in {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    timed_run_wrapper(run_standard_loo_trained_healthy_only)
    timed_run_wrapper(run_standard_loo_trained_healthy_and_clinical)
