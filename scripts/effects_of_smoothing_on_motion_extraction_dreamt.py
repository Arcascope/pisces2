import os
import numpy as np
import pandas as pd
import polars as pl
import pisces2.data_sets as pds
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from pisces2.constants import TIMESTAMP_COL, X_COL, Y_COL, Z_COL, PSG_COL


def preprocess_accel(
    accel_df,
    timestamp_col=TIMESTAMP_COL,
    x_col=X_COL,
    y_col=Y_COL,
    z_col=Z_COL,
    target_fs=50.0,
    sigma_scaling=3.46,  # Scale factor for sigma in gaussian filter
    smoothing=True,
):
    # Ensure time is in seconds (int or float)
    if np.issubdtype(accel_df[timestamp_col].dtype, np.datetime64):
        accel_df = accel_df.copy()
        accel_df[timestamp_col] = (
            pd.to_datetime(accel_df[timestamp_col]).astype(np.int64) // 10**9
        )

    x = np.nan_to_num(accel_df[x_col].values)
    y = np.nan_to_num(accel_df[y_col].values)
    z = np.nan_to_num(accel_df[z_col].values)
    t = accel_df[timestamp_col].values

    # resample to 50 Hz
    if len(t) == 0:
        return None
    fs = len(t) / (t[-1] - t[0])
    if fs != target_fs:
        num_samples = int(len(t) * target_fs / fs)
        t_new = np.linspace(t[0], t[-1], num_samples)
        x = np.interp(t_new, t, x)
        y = np.interp(t_new, t, y)
        z = np.interp(t_new, t, z)
        t = t_new
        fs = target_fs

    if smoothing:
        filter_len = int(1 * fs)  # 1 second smoothing
        gaussian_sigma = filter_len / sigma_scaling
        x = gaussian_filter1d(x, sigma=gaussian_sigma)
        y = gaussian_filter1d(y, sigma=gaussian_sigma)
        z = gaussian_filter1d(z, sigma=gaussian_sigma)

    # Return a polars DataFrame
    return pl.DataFrame(
        {
            TIMESTAMP_COL: t,
            X_COL: x,
            Y_COL: y,
            Z_COL: z,
        }
    )


data_location = "../data/dreamt"

datasets_location = "../data"
dataset_name = "dreamt"
id_templates = "<<ID>>_whole_df.csv"
resampling_frequency = 50  # Hz
seconds_per_window = 30
overlap_seconds = 15
nperseg = int(seconds_per_window * resampling_frequency)
noverlap = int(overlap_seconds * resampling_frequency)
save_fig = True
show_fig = False

sets = pds.DataSetObject.find_data_sets(datasets_location, try_parse=False)
data = sets[dataset_name]
data.parse_data(id_templates=id_templates)

fig_save_location = f"../figures/{dataset_name}/smoothing_effects"

if not os.path.exists(fig_save_location):
    os.makedirs(fig_save_location)

for subject_id in data.ids:
    print(f"Processing subject {subject_id}...")
    raw_accelerometer_data, raw_psg_data = pds.get_subject_data_dreamt(data, subject_id)

    resampled_accelerometer_data_no_smoothing = pds.resample_accelerometer_data(
        raw_accelerometer_data,
        every_ms=int(1000 * 1 / resampling_frequency),
    )

    motion_result_no_smoothing = pds.compute_motion_rates(
        resampled_accelerometer_data_no_smoothing,
        data_sampling_frequency=resampling_frequency,
        time_resolution=seconds_per_window,
    )

    resampled_accelerometer_data_smoothing = preprocess_accel(
        raw_accelerometer_data.to_pandas(), smoothing=True
    )

    motion_result_smoothing = pds.compute_motion_rates(
        resampled_accelerometer_data_smoothing,
        data_sampling_frequency=resampling_frequency,
        time_resolution=seconds_per_window,
    )

    fig, axs = plt.subplots(6, 2, figsize=(12 * 2, 2 * 4), sharex=True)

    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[X_COL],
        label="X",
        alpha=0.7,
    )
    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[Y_COL],
        label="Y",
        alpha=0.7,
    )
    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[Z_COL],
        label="Z",
        alpha=0.7,
    )
    axs[0, 0].set_title("Accelerometer resampling without smoothing")
    axs[0, 0].set_ylabel("Acceleration (g)")
    axs[0, 0].legend()

    # Full spectrogram
    axs[1, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_full"],
        motion_result_no_smoothing["p_full"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[1, 0].set_ylabel("Frequency (Hz)")
    axs[1, 0].set_xlabel("Time (s)")
    axs[1, 0].set_title("Full Spectrogram")

    # HR spectrogram
    axs[2, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_hr"],
        motion_result_no_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[2, 0].set_ylabel("Frequency (Hz)")
    axs[2, 0].set_xlabel("Time (s)")
    axs[2, 0].set_title("HR Spectrogram")

    # HR spectrogram + found peaks
    axs[3, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_hr"],
        motion_result_no_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[3, 0].scatter(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["HR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="HR Peaks",
        alpha=0.5,
    )
    axs[3, 0].set_ylabel("Frequency (Hz)")
    axs[3, 0].set_xlabel("Time (s)")
    axs[3, 0].set_title("HR Spectrogram + Peaks")

    # BR spectrogram
    axs[4, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_breathing"],
        motion_result_no_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[4, 0].set_ylabel("Frequency (Hz)")
    axs[4, 0].set_xlabel("Time (s)")
    axs[4, 0].set_title("BR Spectrogram")

    # BR spectrogram + found peaks
    axs[5, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_breathing"],
        motion_result_no_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[5, 0].scatter(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["BR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="BR Peaks",
        alpha=0.5,
    )
    axs[5, 0].set_ylabel("Frequency (Hz)")
    axs[5, 0].set_xlabel("Time (s)")
    axs[5, 0].set_title("BR Spectrogram + Peaks")

    # Resampled accelerometer data
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[X_COL],
        label="X",
        alpha=0.7,
    )
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[Y_COL],
        label="Y",
        alpha=0.7,
    )
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[Z_COL],
        label="Z",
        alpha=0.7,
    )
    axs[0, 1].set_title("Accelerometer resampling with smoothing")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_ylabel("Acceleration (g)")
    axs[0, 1].legend()

    # Full spectrogram
    axs[1, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_full"],
        motion_result_smoothing["p_full"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[1, 1].set_ylabel("Frequency (Hz)")
    axs[1, 1].set_xlabel("Time (s)")
    axs[1, 1].set_title("Full Spectrogram")

    # HR spectrogram
    axs[2, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_hr"],
        motion_result_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[2, 1].set_ylabel("Frequency (Hz)")
    axs[2, 1].set_xlabel("Time (s)")
    axs[2, 1].set_title("HR Spectrogram")

    # HR spectrogram + found peaks
    axs[3, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_hr"],
        motion_result_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[3, 1].scatter(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["HR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="HR Peaks",
        alpha=0.5,
    )
    axs[3, 1].set_ylabel("Frequency (Hz)")
    axs[3, 1].set_xlabel("Time (s)")
    axs[3, 1].set_title("HR Spectrogram + Peaks")

    # BR spectrogram
    axs[4, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_breathing"],
        motion_result_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[4, 1].set_ylabel("Frequency (Hz)")
    axs[4, 1].set_xlabel("Time (s)")
    axs[4, 1].set_title("BR Spectrogram")

    # BR spectrogram + found peaks
    axs[5, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_breathing"],
        motion_result_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[5, 1].scatter(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["BR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="BR Peaks",
        alpha=0.5,
    )
    axs[5, 1].set_ylabel("Frequency (Hz)")
    axs[5, 1].set_xlabel("Time (s)")
    axs[5, 1].set_title("BR Spectrogram + Peaks")

    plt.tight_layout()

    if save_fig == True:
        plt.savefig(
            f"{fig_save_location}/subject_{subject_id}_smoothing_effects.png", dpi=350
        )
    if show_fig == True:
        plt.show()

    plt.close(fig)
