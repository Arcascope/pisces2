from datetime import timedelta
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path if needed, but assuming it's in the environment or current dir
import sys

sys.path.append(os.path.join(os.getcwd(), "src"))

from pisces2.models.easy_to_classify_wake import (
    EasyToClassifyWakeClassifier,
    EasyToClassifyWakeConfig,
)
from pisces2.model_io import ModelIOBundle
import pisces2.plotting as plotting
import keras

SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60


def main():
    ROOT_DIR = Path(__file__).parent.parent
    # 1. Load the cached data
    data_path = (
        ROOT_DIR / "feature_cache/frequency_sum/32.0Hz/dreamt_subject_S003_features.npz"
    )
    data = ModelIOBundle.from_npz(data_path)
    X = data.X
    y = data.y

    # Squeeze to handle batch dimension
    X_subj = np.squeeze(X, axis=0)  # (T_x, 1)
    y_true = np.squeeze(y, axis=0)  # (T_y)

    # 2. Instantiate ETC classifier
    config_path = ROOT_DIR / "example_configs/EasyToClassify_dreamt.json"
    with open(config_path, "r") as f:
        config_dict = json.load(f)

    # Extract model_config from the full config if necessary
    if "model_config" in config_dict:
        model_config_dict = config_dict["model_config"]
        model_config_dict.pop("name")
    else:
        model_config_dict = config_dict

    config = EasyToClassifyWakeConfig.from_dict(model_config_dict)
    model = EasyToClassifyWakeClassifier(config=config)

    # 3. Evaluate the ETC classifier
    # model.infer(X) returns logits of shape (B, T_y, num_classes)
    logits = model.infer(X)
    # Convert to probabilities using softmax
    probs = keras.activations.softmax(logits).numpy()
    # Class 0 is wake, Class 1 is sleep
    sleep_probs = probs[0, :, 1]

    # 4. Load results and get metrics for S003
    results_path = ROOT_DIR / "results/ETC-wake/cv_results.csv"
    results_df = pd.read_csv(results_path)
    s003_row = results_df[results_df["subject_id"] == "S003"].iloc[0]

    val_thresh = s003_row["val_threshold"]
    test_thresh = s003_row["test_threshold"]
    auroc = s003_row["auroc"]
    sleep_val_acc = s003_row["sleep_accuracy_val_threshold"]
    wake_val_acc = s003_row["wake_accuracy_val_threshold"]
    sleep_test_acc = s003_row["sleep_accuracy_test_threshold"]
    wake_test_acc = s003_row["wake_accuracy_test_threshold"]

    # Predictions based on val_threshold
    pred_sleep = sleep_probs >= val_thresh

    # 5. Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

    # Time axes
    y_dt_minutes = 30 / SECONDS_PER_MINUTE
    x_y_ratio = float(np.ceil(len(X_subj) / len(y_true)))
    x_dt_minutes = y_dt_minutes / x_y_ratio

    y_dt_hours = y_dt_minutes / MINUTES_PER_HOUR
    x_dt_hours = x_dt_minutes / MINUTES_PER_HOUR

    time_x = np.arange(len(X_subj), dtype=float)
    time_y = np.arange(len(y_true), dtype=float)

    time_x *= x_dt_hours
    time_y *= y_dt_hours

    # we want to scale the values displayed by time_x

    # Top Row: Activity
    ax1.plot(time_x, X_subj, color="black", linewidth=0.5)

    title = (
        f"DREAMT: S003\n"
        f"ETC AUROC: {auroc:.3f}\n"
        f"Sleep: {100 * sleep_val_acc:.1f}% Wake: {100 * wake_val_acc:.1f}%\n"
        f"Sleep: {100 * sleep_test_acc:.1f}% Wake: {100 * wake_test_acc:.1f}%"
    )
    ax1.set_title(title)
    ax1.set_ylabel("Activity")

    # Middle Row: True sleep stages
    # y=0 is wake, y=1 is sleep.
    ax2.step(
        time_y,
        np.where(y_true > 0, 1, y_true),
        where="post",
        color="black",
        alpha=0.7,
        linewidth=2,
        label="True Sleep Stage",
    )
    ax2.set_ylabel("Sleep State")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Wake", "Sleep"])
    ax2.set_ylim(-0.1, 1.1)

    # Shading for true wake epochs
    # We need to align time_y epochs.
    for i in range(len(y_true)):
        segment_arr = np.array([i, i + 1]) * y_dt_hours
        if y_true[i] == 0:  # True Wake
            is_pred_wake = not pred_sleep[i]
            color = "green" if is_pred_wake else "tab:red"
            ax2.fill_between(segment_arr, 0, 1, color=color, alpha=0.3)
        if y_true[i] < 0:  # Missing data
            ax2.fill_between(segment_arr, 0, 1, color="gray", alpha=0.5)

    ax1.set_xlim(time_x[0], time_x[-1])
    ax2.set_xlim(time_y[0], time_y[-1])
    ax2.grid(True, "major", "x")
    ax2.set_xlabel("Time (hours)")
    # Labeling

    plotting.make_plot_pretty(ax1)
    plotting.make_plot_pretty(ax2)
    plt.tight_layout()

    # Save the output
    output_dir = ROOT_DIR / "final_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "high_etc_example.png"
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")


if __name__ == "__main__":
    main()
