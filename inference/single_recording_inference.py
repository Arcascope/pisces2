from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# from pisces2.learning import 
from pisces2.constants import END_HZ
import pisces2.data_sets as pds
import pisces2.learning as plearn
import pisces2.plotting as plotting
import pisces2.constants as p2c

def load_keras_file(file: str | Path) -> keras.Model:
    """Load a Keras model from an .keras or HDF5 file."""
    return keras.models.load_model(file, compile=False)

@dataclass
class ModelSpec:
    model: keras.Model
    wake_threshold: float

def load_model_spec(spec_path: str | Path) -> ModelSpec:
    """Load a model specification from a JSON file."""
    import json

    with open(spec_path, "r") as f:
        spec = json.load(f)
    
    model_path = spec["path"]
    spec_parent = Path(spec_path).parent
    model_path = spec_parent / "keras" / model_path if not Path(model_path).is_absolute() else model_path
    wake_threshold = spec["wake_threshold"]
    model = load_keras_file(model_path)
    
    return ModelSpec(model=model, wake_threshold=wake_threshold)

NUM_CLASSES = 4

def load_accel_and_psg(accel_path: str | Path, psg_path: str | Path | None) -> plearn.PreparedIO:
    """Load accelerometer and PSG data from .npz files."""
    accel_data = pd.read_csv(accel_path, sep=' ', header=None)
    accel_data.columns = [p2c.TIMESTAMP_COL, p2c.X_COL, p2c.Y_COL, p2c.Z_COL]
    raw_psg_data = None if psg_path is None else pd.read_csv(psg_path, sep=' ', header=None)
    if raw_psg_data is not None:
        raw_psg_data.columns = [p2c.TIMESTAMP_COL, p2c.PSG_COL]
    
    # Extract features
    set_freq = END_HZ
    nfft = 1024
    extraction = pds.extract_motion(
        raw_accelerometer_data=accel_data,
        raw_psg_data=raw_psg_data,
        resampling_frequency=set_freq,
        mask_psg=False,
        acc_g_factor=1.0,
        sleep_class_label=1,
        nfft=nfft,
        # set up 15 second time step between FFT window
        # to nicely align with 30 second PSG epochs
        noverlap=(nfft - 15 * set_freq),
        num_classes=NUM_CLASSES,
    )

    extraction_xy = plearn.ModelXY(
        X=extraction.features,
        y=extraction.labels,
        time=extraction.feature_time
    )

    inputs_xy = plearn.prepare_io_2([extraction_xy], num_classes=NUM_CLASSES)

    return inputs_xy


def run_inference(
    mspec: ModelSpec,
    inputs_xy: plearn.PreparedIO,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on the prepared input data."""
    X_test = inputs_xy.X
    # Reshape X_test to add channel dimension if necessary
    if len(X_test.shape) == 2:
        X_test = X_test[:, :, np.newaxis]
    predictions = mspec.model(X_test, training=False)
    # apply softmax
    predictions = keras.activations.softmax(predictions).numpy()[0]
    # wake threshold is chosen so that P(sleep) > threshold is classified as sleep
    wake_predictions = (predictions[:, 0] <= mspec.wake_threshold).astype(int)
    print(f"Fraction of epochs predicted as sleep: {np.mean(wake_predictions)}")

    # predicted_classes = np.zeros_like(inputs_xy.y[0])
    # predicted_classes[wake_predictions] = 0
    # # take most likely sleep class when not under wake threshold
    # predicted_classes[~wake_predictions] = np.argmax(predictions[~wake_predictions, 1:], axis=1) + 1
    predicted_classes = np.argmax(predictions, axis=1)
    return predicted_classes, predictions

def plot_results(
    inputs_xy: plearn.PreparedIO,
    predicted_classes: np.ndarray,
    predicted_proba: np.ndarray = None,
    save_path: str | Path | None = None,
):
    """Plot the results of the inference."""
    y_true = inputs_xy.y[0]
    X_in = inputs_xy.X[0]
    output_time_axis = np.arange(len(y_true)) * 30 / 3600  # in hours
    input_time_axis = np.linspace(0, output_time_axis[-1], X_in.shape[0])
    # Build a mosaic layout using simple string variables and a nested-list mosaic
    # Row 1: input signal spanning both columns
    # Row 2: true and predicted stages spanning both columns
    # Row 3: left -> wake/sleep ROC, right -> stage distribution bar chart
    x_in = "x_in"
    y_out = "y_out"
    wake_sleep_roc = "wake_sleep_roc"
    stage_bar = "stage_bar"

    mosaic = [
        [x_in, x_in],
        [y_out, y_out],
        [wake_sleep_roc, stage_bar],
    ]

    fig, axes = plt.subplot_mosaic(mosaic, figsize=(18, 12))

    # Input accelerometer plot (spans top row)
    ax_x = axes[x_in]
    ax_x.plot(input_time_axis, X_in[:, 0], label="activity", color="black")
    ax_x.set_ylabel("Activity")
    ax_x.set_title("Input Accelerometer Data")
    ax_x.set_xlim(0, output_time_axis[-1])
    ax_x.legend()
    ax_x.grid(True)

    # True vs Predicted stages (spans middle row)

    drop_mask = y_true >= 0
    ax_y = axes[y_out]
    ax_y.plot(output_time_axis, y_true, label="True PSG", drawstyle="steps-post")
    ax_y.plot(output_time_axis[drop_mask], predicted_classes[drop_mask], label="Predicted Sleep Stages", drawstyle="steps-post", alpha=0.7)
    # if predicted_proba is not None:
    #     # show soft probabilities as faint lines stacked slightly for visibility
    #     for i in range(predicted_proba.shape[1]):
    #         ax_y.plot(output_time_axis, predicted_proba[:, i] * (NUM_CLASSES - 1) / NUM_CLASSES + i * 0.05, label=f"Prob Class {i}", alpha=0.3)

    # y-ticks and labels from mapping
    class_keys = list(plearn.PSG_CLASS_TO_NAME.keys())
    class_labels = [plearn.PSG_CLASS_TO_NAME[k] for k in class_keys]
    ax_y.set_yticks(class_keys)
    ax_y.set_yticklabels(class_labels)
    ax_y.set_xlabel("Time (hours)")
    ax_y.set_ylabel("Sleep Stage")
    ax_y.set_title("Sleep Stage Prediction")
    ax_y.legend(loc="upper right")
    ax_y.grid(True)
    ax_y.set_xlim(0, output_time_axis[-1])

    # Bottom-left: Wake vs Sleep ROC
    ax_roc = axes[wake_sleep_roc]
    if predicted_proba is not None:
        # Define positive = sleep (non-wake classes)
        y_sleep = (y_true[drop_mask] != 0).astype(int)
        # Score: probability of being sleep = 1 - P(wake)
        if predicted_proba.ndim == 2:
            p_wake = predicted_proba[drop_mask, 0]
            score = 1.0 - p_wake
        else:
            score = None

        from sklearn.metrics import roc_curve, auc

        if score is not None:
            fpr, tpr, _ = roc_curve(y_sleep, score)
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
            ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("Wake vs Sleep ROC")
            ax_roc.legend()
        else:
            ax_roc.text(0.5, 0.5, "No score available for ROC", ha="center")
    else:
        ax_roc.text(0.5, 0.5, "Predicted probabilities not provided\nskipping ROC", ha="center")

    # Bottom-right: Stage distribution bar chart (true vs predicted)
    ax_bar = axes[stage_bar]
    # Ensure class order is 0..NUM_CLASSES-1
    counts_true = np.bincount(y_true[y_true >= 0], minlength=NUM_CLASSES)
    counts_pred = np.bincount(predicted_classes[y_true >= 0], minlength=NUM_CLASSES)
    ind = np.arange(NUM_CLASSES)
    width = 0.35
    ax_bar.bar(ind - width / 2, counts_true, width, label="True")
    ax_bar.bar(ind + width / 2, counts_pred, width, label="Predicted")
    ax_bar.set_xticks(ind)
    ax_bar.set_xticklabels([plearn.PSG_CLASS_TO_NAME.get(i, str(i)) for i in range(NUM_CLASSES)])
    ax_bar.set_ylabel("Count")
    ax_bar.set_title("Stage Distribution: True vs Predicted")
    ax_bar.legend()
    ax_bar.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
    else:
        fig.show()
    plt.close()

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run sleep stage inference on a single recording.")
    parser.add_argument("--accel_path", type=str, help="Path to the accelerometer data file (CSV format).")
    parser.add_argument("--psg_path", type=str, default=None, help="Path to the PSG data file (CSV format). Optional.")
    parser.add_argument("--model_spec", type=str, required=True, help="Path to the model specification JSON file.")
    parser.add_argument("--output_plot", type=str, default=None, help="Path to save the output plot. If not provided, the plot will be shown.")
    
    args = parser.parse_args()

    mspec = load_model_spec(args.model_spec)
    inputs_xy = load_accel_and_psg(args.accel_path, args.psg_path)
    predicted_classes, predicted_proba = run_inference(mspec, inputs_xy)
    plot_results(
        inputs_xy=inputs_xy,
        predicted_classes=predicted_classes,
        predicted_proba=predicted_proba,
        save_path=args.output_plot)

if __name__ == "__main__":
    main()
