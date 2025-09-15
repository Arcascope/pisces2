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

    fig, (x_ax, ax) = plt.subplots(nrows=2, figsize=(20, 10), sharex=True)
    x_ax.plot(input_time_axis, X_in[:, 0], label="activity", color='black')
    x_ax.set_ylabel("Activity")
    x_ax.set_title("Input Accelerometer Data")
    x_ax.legend()
    x_ax.grid(True)

    ax.plot(output_time_axis, y_true, label="True PSG", drawstyle="steps-post")
    ax.plot(output_time_axis, predicted_classes, label="Predicted Sleep Stages", drawstyle="steps-post", alpha=0.7)
    if predicted_proba is not None:
        for i in range(predicted_proba.shape[1]):
            ax.plot(output_time_axis, predicted_proba[:, i] * (NUM_CLASSES - 1) / NUM_CLASSES + i * 0.1, label=f"Prob Class {i}", alpha=0.3)
    ax.set_yticks(list(plearn.PSG_CLASS_TO_NAME.keys()), list(plearn.PSG_CLASS_TO_NAME.values()))
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Sleep Stage")
    ax.set_title("Sleep Stage Prediction")
    ax.legend()
    ax.grid(True)

    ax.set_xlim(0, output_time_axis[-1])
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
