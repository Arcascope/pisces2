# TODO: refactor to use new pisces2 functions
import os
from pathlib import Path
import optuna, json
from optuna.visualization import (
    plot_param_importances, plot_slice,
    plot_parallel_coordinate, plot_contour,
    plot_optimization_history
)

# Define output directory
OUTPUT_DIR = Path(__file__).parent.parent / "paper_results" / "HPO-auc"
# OUTPUT_DIR = "/home/ftavella/arcascope/pisces2/paper_results/HPO"
STUDY_NAME = "sleep_hpo"
STORAGE = f"sqlite:///{OUTPUT_DIR}/{STUDY_NAME}.db"

def main():
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)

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

    # Save HTML plots (portable) with better formatting
    # Parameter importance plot - increase height for better label spacing
    fig = plot_param_importances(study)
    fig.write_html(f"{OUTPUT_DIR}/viz_param_importance.html")

    # Slice plot - use subplots to reduce crowding
    fig = plot_slice(study)
    fig.write_html(f"{OUTPUT_DIR}/viz_slice.html")

    # Parallel coordinate plot - increase width and adjust layout
    fig = plot_parallel_coordinate(study)
    fig.write_html(f"{OUTPUT_DIR}/viz_parallel.html")

    # Contour plot - adjust for better label visibility
    fig = plot_contour(study)
    fig.update_layout(
        height=1500,
        width=1500,
        font=dict(size=9),
        margin=dict(l=60, r=60, t=60, b=120),  # Extra space for rotated titles
    )
    for axis in fig.layout:
        if axis.startswith("xaxis") or axis.startswith("yaxis"):
            fig.layout[axis].title.standoff = 10
            fig.layout[axis].tickangle = 45
    fig.write_html(f"{OUTPUT_DIR}/viz_contour.html")

    # Optimization history - usually fine but add some margin
    fig = plot_optimization_history(study)
    fig.write_html(f"{OUTPUT_DIR}/viz_history.html")

    print(f"All results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()