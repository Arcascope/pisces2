from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import keras
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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

def g_normalize(txyz_df: pd.DataFrame, g_value: float) -> pd.DataFrame:
    """Normalize accelerometer data to units of g.
    
    This makes the gravitational acceleration equal to 1.0 in the data.
    """
    for col in [p2c.X_COL, p2c.Y_COL, p2c.Z_COL]:
        txyz_df[col] = txyz_df[col] / g_value
    return txyz_df

def uniform_accel_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [p2c.TIMESTAMP_COL, p2c.X_COL, p2c.Y_COL, p2c.Z_COL]
    return df

def uniform_psg_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [p2c.TIMESTAMP_COL, p2c.PSG_COL]
    return df

def load_space_sep_csv(path: Path) -> pd.DataFrame:
    """Load a Walch-format PSG CSV file and map labels to standard classes."""
    data = pd.read_csv(path, sep=' ', header=None)
    return data 

def load_comma_sep_csv(path: Path) -> pd.DataFrame:
    """Load an ArcaWatch-format PSG CSV file and map labels to standard classes."""
    data = pd.read_csv(path, sep=',')
    return data

def load_walch_psg(path: Path) -> pd.DataFrame:
    """Load a Walch-format PSG CSV file and map labels to standard classes."""
    data = load_space_sep_csv(path)
    data = uniform_psg_columns(data)
    return data

def load_walch_accel(path: Path) -> pd.DataFrame:
    """Load a Walch-format accelerometer CSV file."""
    data = load_space_sep_csv(path)
    data = uniform_accel_columns(data)
    data = g_normalize(data, g_value=1.0)  # g=1.0 for Apple watch
    return data

def load_hf_accel(path: Path) -> pd.DataFrame:
    """Load a HF-format accelerometer CSV file."""
    data = load_comma_sep_csv(path)
    data = uniform_accel_columns(data)
    data = g_normalize(data, g_value=1.0)  # g=64.0 for HF
    return data

def load_hf_psg(path: Path) -> pd.DataFrame:
    """Load a HF-format PSG CSV file and map labels to standard classes."""
    data = load_comma_sep_csv(path)
    data = uniform_psg_columns(data)
    data = pds.map_psg_to_numeric_hf_disordered(data)
    return data

def load_arcawatch_accel(path: Path) -> pd.DataFrame:
    """Load an ArcaWatch-format accelerometer CSV file."""
    data = load_comma_sep_csv(path)
    data = uniform_accel_columns(data)
    data[p2c.TIMESTAMP_COL] /= 1000  # convert ms to s
    data = g_normalize(data, g_value=64.0)
    return data

def load_arcawatch_psg(path: Path) -> pd.DataFrame:
    """Load an ArcaWatch-format PSG CSV file and map labels to standard classes."""
    data = load_comma_sep_csv(path)
    data = uniform_psg_columns(data)
    return data

def load_dreamt_psg(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep=",", header=1)
    data = uniform_psg_columns(data)
    data = pds.map_psg_to_numeric_dreamt(data)
    # dreamt PSG has a very high sampling rate, so downsample to 30s epochs
    epoch_length = 30  # seconds
    start_time = data[p2c.TIMESTAMP_COL].iloc[0]
    end_time = data[p2c.TIMESTAMP_COL].iloc[-1]
    epoch_times = np.arange(start_time, end_time+epoch_length, epoch_length)
    epoch_labels = []
    for t in epoch_times:
        mask = (data[p2c.TIMESTAMP_COL] >= t) & (data[p2c.TIMESTAMP_COL] < t + epoch_length)
        if np.any(mask):
            # take the most frequent label in the epoch
            labels, counts = np.unique(data.loc[mask, p2c.PSG_COL], return_counts=True)
            most_frequent_label = labels[np.argmax(counts)]
            epoch_labels.append(most_frequent_label)
        else:
            epoch_labels.append(-1)  # no data in this epoch
    data = pd.DataFrame({
        p2c.TIMESTAMP_COL: epoch_times,
        p2c.PSG_COL: epoch_labels
    })
    return data

def load_dreamt_acc(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep=",", header=1)
    data = uniform_accel_columns(data)
    data = g_normalize(data, g_value=64.0)
    data[p2c.TIMESTAMP_COL] -= 201.5625
    return data


def load_accel_and_psg(accel_path: str | Path, psg_path: str | Path | None,
                       format: str = "walch") -> Tuple[plearn.PreparedIO, plearn.MotionExtraction]:
    """Load accelerometer and PSG data from .npz files."""
    if format == "walch":
        accel_data = load_walch_accel(accel_path)
        raw_psg_data = None if psg_path is None else load_walch_psg(psg_path)
    elif format == "arcawatch":
        accel_data = load_arcawatch_accel(accel_path)
        raw_psg_data = None if psg_path is None else load_arcawatch_psg(psg_path)
    elif format == "dreamt":
        accel_data = load_dreamt_acc(accel_path)
        raw_psg_data = None if psg_path is None else load_dreamt_psg(psg_path)
    elif format == "hf":
        accel_data = load_hf_accel(accel_path)
        raw_psg_data = None if psg_path is None else load_hf_psg(psg_path)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    # Extract features
    set_freq = END_HZ
    nfft = 1024
    if raw_psg_data is None:
        # create dummy PSG data with all 0 labels
        dummy_times = np.arange(0, accel_data[p2c.TIMESTAMP_COL].iloc[-1] + 15, 30)
        raw_psg_data = pd.DataFrame({
            p2c.TIMESTAMP_COL: dummy_times,
            p2c.PSG_COL: 0 * np.ones(len(dummy_times), dtype=int)
        })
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
        return_specgram=True,
    )

    extraction_xy = plearn.ModelXY(
        X=extraction.features,
        y=extraction.labels,
        time=extraction.feature_time
    )

    inputs_xy = plearn.prepare_io_2([extraction_xy], num_classes=NUM_CLASSES)

    return inputs_xy, extraction


def run_inference(
    mspec: ModelSpec,
    inputs_xy: plearn.PreparedIO,
    use_threshold: bool = False,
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

    if use_threshold:
        predicted_classes = np.zeros_like(inputs_xy.y[0])
        predicted_classes[wake_predictions] = 0
        # take most likely sleep class when not under wake threshold
        predicted_classes[~wake_predictions] = np.argmax(predictions[~wake_predictions, 1:], axis=1) + 1
    else:
        predicted_classes = np.argmax(predictions, axis=1)
    return predicted_classes, predictions

def plot_results(
    inputs_xy: plearn.PreparedIO,
    predicted_classes: np.ndarray,
    spectrogram: np.ndarray | None = None,
    spectrogram_time: np.ndarray | None = None,
    predicted_proba: np.ndarray = None,
    save_path: str | Path | None = None,
):
    """Plot the results of the inference."""
    time_in = inputs_xy.time
    time_out = time_in[::2]  # assuming 30s epochs from 15s input steps
    y_true = inputs_xy.y[0]
    X_in = inputs_xy.X[0]


    valid_time_select = y_true >= -1
    y_true = y_true[valid_time_select]
    predicted_classes = predicted_classes[valid_time_select]
    if predicted_proba is not None:
        predicted_proba = predicted_proba[valid_time_select]
    output_time_axis = time_out[valid_time_select]

    valid_input_time = np.repeat(valid_time_select, 2)
    input_time_axis = time_in[valid_input_time]
    print(f"Input times start like: {input_time_axis[:5]}")
    X_in = X_in[valid_input_time]

    assert len(output_time_axis) == len(y_true)
    assert len(input_time_axis) == len(X_in)
    assert len(input_time_axis) == 2 * len(output_time_axis)


    # output_time_axis = np.arange(len(y_true)) * 30 / 3600  # in hours
    # # input_time_axis = np.linspace(0, output_time_axis[-1], X_in.shape[0])
    # input_time_axis = np.arange(X_in.shape[0]) * (15 / 3600)
    #spectrogram_time[:X_in.shape[0]] / 3600 \
        # if spectrogram_time is not None and spectrogram_time.shape[0] > X_in.shape[0] \
        #     else np.linspace(0, output_time_axis[-1], X_in.shape[0])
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

    if spectrogram is not None:
        spec_ax = "spec_ax"
        # Insert spectrogram above input signal, spanning both columns
        mosaic.insert(0, [spec_ax, spec_ax])

    fig, axes = plt.subplot_mosaic(mosaic, figsize=(18, 12))

    ax_x = axes[x_in]
    ax_y = axes[y_out]
    if spectrogram is not None:
        ax_spec = axes[spec_ax]
        # Plot spectrogram
        if spectrogram.ndim == 2:
            Sxx = spectrogram  # shape (freq_bins, time_steps)
        elif spectrogram.ndim == 3:
            Sxx = spectrogram[0]  # take first channel if multiple
        else:
            raise ValueError("Spectrogram has invalid number of dimensions")
        Sxx = Sxx[:, :X_in.shape[0]]  # Trim to match input length if necessary
        print(f"Sxx shape: {Sxx.shape}")
        freq_bins = Sxx.shape[0]
        # time_steps = Sxx.shape[1]
        # Compute log-power
        logPS_norm = 10 * np.log10(Sxx + 1e-10)
        vmin = np.percentile(logPS_norm, 25)
        vmax = np.percentile(logPS_norm, 99)

        # # true_times correspond to where the spectrogram actually sits in the full recording
        # true_times = output_time_axis[y_true >= 0]
        # t0 = float(true_times[0])
        # t1 = float(true_times[-1]) + 15 / 3600
        # total_duration = len(output_time_axis) * 30 / 3600  # in hours
        # print(f"Estimated time duration: {t0} to {t1} ({t0 / total_duration:.2%} to {t1 / total_duration:.2%}) of total {total_duration:.5} hours")
        # # Guard against degenerate durations
        # if total_duration <= 0 or t1 <= t0:
        #     left_pad = right_pad = 0
        # else:
        #     # Estimate padding in spectrogram time steps proportional to the empty regions
        #     left_fraction = max(0.0, t0 / total_duration)
        #     right_fraction = max(0.0, (total_duration - t1) / total_duration)
        #     spec_fraction = (time_steps / (t1 - t0)) * total_duration
        #     spec_total_time_steps = min(int(round(spec_fraction)), X_in.shape[0])
        #     print(f"Spectrogram time steps: {time_steps}, estimated total time steps: {spec_total_time_steps}")
        #     left_pad = int(round(left_fraction * spec_total_time_steps))
        #     right_pad = int(round(right_fraction * spec_total_time_steps))
        #     print(f"Padding spectrogram with {left_pad} left and {right_pad} right time steps ({left_fraction:.2%} and {1 - right_fraction:.2%} of total)")

        # # Build a larger spectrogram with zeros and insert the real data in the middle
        # new_time_steps = time_steps + left_pad + right_pad
        big_logPS = logPS_norm # np.zeros((freq_bins, time_steps), dtype=logPS_norm.dtype)
        # big_logPS[:, left_pad : left_pad + time_steps] = logPS_norm

        # Create edge grids so the mesh spans 0..output_time_axis[-1]
        input_time_diff = input_time_axis[1] - input_time_axis[0] if len(input_time_axis) > 1 else 15 / 3600
        t_edges = np.linspace(input_time_axis[0], input_time_axis[-1] + input_time_diff, big_logPS.shape[1] + 1)
        f_edges = np.linspace(0.0, END_HZ / 2, freq_bins + 1)

        # Draw mesh using the big padded spectrogram
        pcm = ax_spec.pcolormesh(t_edges, f_edges, big_logPS, shading='auto', cmap='YlOrBr_r',
                                 vmin=vmin, vmax=vmax)
        ax_spec.set_ylabel('Frequency (Hz)')
        ax_spec.set_title('Accelerometer Spectrogram')
        ax_spec.set_xlim(input_time_axis[0], input_time_axis[-1])
        ax_spec.set_facecolor('white')
        hand_sum = np.sum(big_logPS, axis=0)
        hand_sum -= np.median(hand_sum)
        hand_sum /= np.max(np.abs(hand_sum)) + 1e-10
        hand_sum[hand_sum < 0] = 0
        hand_sum *= 20

        print(f"X IN SHAPE: {X_in.shape}, specgram shape: {Sxx.shape}, hand sum shape: {hand_sum.shape}, input time shape: {input_time_axis.shape}")
        ax_x.plot(input_time_axis, hand_sum, label="2nd Sum of Spectrum", color="blue", alpha=0.3)
        # ax_y.plot(input_time_axis, 1 - (hand_sum / hand_sum.max()), label="2nd Sum of Spectrum", color="blue")
        ax_spec.plot(input_time_axis, hand_sum, label="2nd Sum of Spectrum", color="blue")
        # Inset the colorbar inside the spectrogram axis so it behaves like a legend
        try:
            cax = inset_axes(ax_spec, width="3%", height="40%", loc='upper right',
                             bbox_to_anchor=(0.98, 0.95, 0.04, 0.4), bbox_transform=ax_spec.transAxes,
                             borderpad=0)
            fig.colorbar(pcm, cax=cax, label='Intensity')
        except Exception:
            # Fallback to normal colorbar if inset_axes is unavailable or fails
            fig.colorbar(pcm, ax=ax_spec, label='Intensity')

    # Input accelerometer plot (spans top row)
    ax_x.plot(input_time_axis, X_in[:, 0], label="activity", color="black")
    ax_x.set_ylabel("Activity")
    ax_x.set_title("Input Accelerometer Data")
    ax_x.set_xlim(input_time_axis[0], input_time_axis[-1])
    ax_x.legend()
    ax_x.grid(True)

    # True vs Predicted stages (spans middle row)

    ax_y.plot(output_time_axis, y_true, label="True PSG", drawstyle="steps-post")
    # ax_y.plot(output_time_axis, predicted_classes, label="Predicted Sleep Stages", drawstyle="steps-post", alpha=0.7)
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
    # ax_y.legend(loc="upper right")
    ax_y.grid(True)
    ax_y.set_xlim(0, output_time_axis[-1])

    # Ensure the time-series axes (spectrogram, input, and y) share the same x-axis
    time_axes = []
    if spectrogram is not None:
        time_axes.append(ax_spec)
    time_axes.extend([ax_x, ax_y])
    try:
        # join their shared x-axes so zoom/pan and tick alignment are precise
        ax_x.get_shared_x_axes().join(*time_axes)
    except Exception:
        # ignore if join fails for any reason
        pass

    # Bottom-left: Wake vs Sleep ROC
    ax_roc = axes[wake_sleep_roc]
    if predicted_proba is not None:
        # Define positive = sleep (non-wake classes)
        y_sleep = (y_true != 0).astype(int)
        # Score: probability of being sleep = 1 - P(wake)
        if predicted_proba.ndim == 2:
            p_wake = predicted_proba[:, 0]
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
    counts_true = np.bincount(y_true, minlength=NUM_CLASSES)
    counts_pred = np.bincount(predicted_classes, minlength=NUM_CLASSES)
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
    parser.add_argument("--format", type=str, choices=["walch", "arcawatch", "dreamt", "hf"], default="walch", help="Format of the input CSV files.")
    parser.add_argument("--threshold", "-t", action="store_true", help="If you want to use the configured threshold for wake/sleep separation, or a simple argmax.")
    
    args = parser.parse_args()

    mspec = load_model_spec(args.model_spec)
    inputs_xy, motion_ex = load_accel_and_psg(args.accel_path, args.psg_path, args.format)
    predicted_classes, predicted_proba = run_inference(mspec, inputs_xy, use_threshold=args.threshold)
    plot_results(
        inputs_xy=inputs_xy,
        predicted_classes=predicted_classes,
        predicted_proba=predicted_proba,
        save_path=args.output_plot,
        spectrogram=motion_ex.jerk_spectrogram,
        spectrogram_time=motion_ex.spectrogram_time)

if __name__ == "__main__":
    main()
