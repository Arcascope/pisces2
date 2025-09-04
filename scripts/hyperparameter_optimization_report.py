import os
import optuna, json
from optuna.visualization import (
    plot_param_importances, plot_slice,
    plot_parallel_coordinate, plot_contour,
    plot_optimization_history
)

# Define output directory
OUTPUT_DIR = "/workspaces/arcascope/pisces2/paper_results/HPO"
STORAGE = f"sqlite:///{OUTPUT_DIR}/sleep_hpo.db"

def main():
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    study = optuna.load_study(study_name="sleep_hpo", storage=STORAGE)

    # Wide DF with expanded columns
    df = study.trials_dataframe(attrs=("number","value","state","params","user_attrs"))
    df.to_csv(f"{OUTPUT_DIR}/sleep_hpo_trials_full.csv", index=False)

    # Top-k CSV
    complete = df[df["state"] == "COMPLETE"].dropna(subset=["value"])
    cols = (["number","value","state"] +
            [c for c in df.columns if c.startswith("params_")] +
            [c for c in df.columns if c.startswith("user_attrs_")])
    topk = complete.nlargest(20, "value")[cols]
    topk.to_csv(f"{OUTPUT_DIR}/sleep_hpo_top20.csv", index=False)
    print(topk.head(5))

    # Also make a tidy JSON (nested params/user_attrs)
    records = []
    for t in study.get_trials(deepcopy=False):
        if t.value is None: continue
        records.append({
            "number": t.number,
            "state": str(t.state),
            "value": float(t.value),
            "params": dict(t.params),
            "user_attrs": dict(t.user_attrs),
        })
    records = sorted(records, key=lambda r: r["value"], reverse=True)[:20]
    with open(f"{OUTPUT_DIR}/sleep_hpo_top20.json","w") as f:
        json.dump(records, f, indent=2)

    # Save HTML plots (portable)
    plot_param_importances(study).write_html(f"{OUTPUT_DIR}/viz_param_importance.html")
    plot_slice(study).write_html(f"{OUTPUT_DIR}/viz_slice.html")
    plot_parallel_coordinate(study).write_html(f"{OUTPUT_DIR}/viz_parallel.html")
    plot_contour(study).write_html(f"{OUTPUT_DIR}/viz_contour.html")
    plot_optimization_history(study).write_html(f"{OUTPUT_DIR}/viz_history.html")

    print(f"All results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()