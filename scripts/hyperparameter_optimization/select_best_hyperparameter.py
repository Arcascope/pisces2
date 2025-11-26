# TODO: refactor to use new pisces2 functions
import os
import ast
import numpy as np
import pandas as pd
from pathlib import Path
from paretoset import paretoset
from pisces2.plotting import plot_hyperparameter_pareto_selection

HPO_TRIALS_CSV = Path(__file__).parent.parent / "paper_results" / "HPO" / "sleep_hpo_trials_full.csv"
FIGURE_PATH = Path(__file__).parent.parent / "paper_results" / "HPO" / "figures"
os.makedirs(FIGURE_PATH, exist_ok=True)
FIG_SAVE_NAME = "pareto_selection.png"
FOLD_METRICS_COL = "user_attrs_fold_metrics"
HYPERPARAMETER_COLS = [
    "params_base_dilation",
    "params_base_filters",
    "params_dilation_multiplier",
    "params_filters_multiplier",
    "params_kernel_width",
    "params_l1reg",
    "params_lr",
    "params_num_heads",
    "params_weight_decay",
]
OBJECTIVE_COLUMNS = [
    "wake_accuracy", 
    "light_accuracy", 
    "deep_accuracy", 
    "rem_accuracy"
]
COLUMNS_TO_KEEP = [
    "number",
    "auc",
] + OBJECTIVE_COLUMNS + HYPERPARAMETER_COLS

IDEAL_ACCURACY = [1.0, 1.0, 1.0, 1.0]

trial_results = pd.read_csv(HPO_TRIALS_CSV)
trial_results = trial_results[trial_results["value"] != 0]

for idx, row in trial_results.iterrows():
    metrics = pd.DataFrame(ast.literal_eval(row[FOLD_METRICS_COL]))
    metrics = metrics.mean().to_dict()
    for k, v in metrics.items():
        trial_results.at[idx, k] = v

trial_results = trial_results[COLUMNS_TO_KEEP]

objectives = trial_results[OBJECTIVE_COLUMNS]
pareto_mask = paretoset(objectives.values, sense=["max"] * 4)
pareto_front = trial_results[pareto_mask].copy()

pareto_front["distance_to_ideal"] = np.linalg.norm(pareto_front[OBJECTIVE_COLUMNS].values - IDEAL_ACCURACY, axis=1)
best_trial = pareto_front.loc[pareto_front["distance_to_ideal"].idxmin()]

print("Best trial:")
print(best_trial)

# Create the Pareto selection plot
plot_hyperparameter_pareto_selection(
    trial_results=trial_results,
    pareto_mask=pareto_mask,
    best_trial_index=best_trial.name, 
    columns_to_plot=OBJECTIVE_COLUMNS,
    save_path=FIGURE_PATH / FIG_SAVE_NAME
)
