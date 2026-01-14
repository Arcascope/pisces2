import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path if needed, but assuming it's in the environment or current dir
import sys
sys.path.append(os.path.join(os.getcwd(), 'src'))

from pisces2.models.easy_to_classify_wake import EasyToClassifyWakeClassifier, EasyToClassifyWakeConfig
from pisces2.model_io import ModelIOBundle
import pisces2.plotting as plotting
import keras

def main():
    # 1. Load the cached data
    data_path = './feature_cache/frequency_sum/dreamt_subject_S003_features.npz'
    data = ModelIOBundle.from_npz(data_path)
    X = data.X
    y = data.y

    # Squeeze to handle batch dimension
    X_subj = np.squeeze(X, axis=0) # (T_x, 1)
    y_true = np.squeeze(y, axis=0) # (T_y)

    # 2. Instantiate ETC classifier
    config_path = './example_configs/EasyToClassify_dreamt.json'
    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    # Extract model_config from the full config if necessary
    if 'model_config' in config_dict:
        model_config_dict = config_dict['model_config']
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
    results_path = './results/ETC-wake/cv_results.csv'
    results_df = pd.read_csv(results_path)
    s003_row = results_df[results_df['subject_id'] == 'S003'].iloc[0]

    val_thresh = s003_row['val_threshold']
    test_thresh = s003_row['test_threshold']
    auroc = s003_row['auroc']
    sleep_val_acc = s003_row['sleep_accuracy_val_threshold']
    wake_val_acc = s003_row['wake_accuracy_val_threshold']
    sleep_test_acc = s003_row['sleep_accuracy_test_threshold']
    wake_test_acc = s003_row['wake_accuracy_test_threshold']

    # Predictions based on val_threshold
    pred_sleep = sleep_probs >= val_thresh

    # 5. Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=False)

    # Time axes
    time_x = np.arange(len(X_subj))
    time_y = np.arange(len(y_true))
    # Map time_y to time_x scale if we want shared x, but the request says
    # "plotting time aligned series" and "X on top row ... true sleep stages on middle row"
    # The X series is longer (2x). Let's use time_y as the common time unit (epochs).
    # X_subj has 2134 samples, y_true has 1069. 2134 / 1069 approx 2.
    # We can scale the x-axis of X to match y.

    # Top Row: Activity
    ax1.plot(time_x, X_subj, color='black', linewidth=0.5)
    ax1.set_xlim(0, len(X_subj))

    title = (f"DREAMT: S003\n"
             f"ETC AUROC: {auroc:.3f}\n"
             f"Sleep: {100 * sleep_val_acc:.1f}% Wake: {100 * wake_val_acc:.1f}%\n"
             f"Sleep: {100 * sleep_test_acc:.1f}% Wake: {100 * wake_test_acc:.1f}%")
    ax1.set_title(title)
    ax1.set_ylabel("Activity")

    # Middle Row: True sleep stages
    # y=0 is wake, y=1 is sleep.
    ax2.step(time_y, np.where(y_true > 0, 1, y_true), where='post', color='black', alpha=0.7, linewidth=2, label='True Sleep Stage')
    ax2.set_ylabel("Sleep State")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Wake', 'Sleep'])
    ax2.set_ylim(-0.1, 1.1)

    # Shading for true wake epochs
    # We need to align time_y epochs.
    for i in range(len(y_true)):
        if y_true[i] == 0: # True Wake
            is_pred_wake = not pred_sleep[i]
            color = 'green' if is_pred_wake else 'tab:red'
            ax2.fill_between([i, i+1], 0, 1, color=color, alpha=0.3)
        if y_true[i] < 0: # Missing data
            ax2.fill_between([i, i+1], 0, 1, color='gray', alpha=0.5)

    # To align the two plots visually, we can set the x-lim of ax1 to match the time scale of ax2
    # Since X is approx 2x longer, we can set ax1 x-lim to match 2 * len(y_true)
    ax1.set_xlim(0, len(X_subj))
    ax2.set_xlim(0, len(y_true))

    plotting.make_plot_pretty(ax1)
    plotting.make_plot_pretty(ax2)

    # Labeling
    ax2.set_xlabel("Epoch index")

    plt.tight_layout()

    # Save the output
    output_dir = Path('./final_figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / 'high_etc_example.png'
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    main()
