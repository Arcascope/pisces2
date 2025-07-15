import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
from .constants import *
import matplotlib.pyplot as plt
from collections import defaultdict
from .data_sets import rescale_spectrogram


def plot_accelerometer_data_summary(
    raw_accelerometer_data=None,
    raw_accelerometer_data_delta_t=None,
    resampled_accelerometer_data=None,
    resampled_accelerometer_data_delta_t=None,
    raw_psg_data=None,
    raw_psg_data_delta_t=None,
    sleep_wake_psg_data=None,
    sleep_wake_psg_data_delta_t=None,
    norm=None,
    jerk=None,
    freq_norm=None,
    t_norm=None,
    Sxx_norm=None,
    freq_jerk=None,
    t_jerk=None,
    Sxx_jerk=None,
    mksize=1,
    original_frequency_accel=50,
    expected_frequency_accel=50,
    figsize=(15, 1.5 * 14),
    save_fig=False,
    show_fig=True,
    fig_name="accelerometer_data_plot.pdf",
    fig_title=None,
    timestamp_col=TIMESTAMP_COL,
    x_col=X_COL,
    y_col=Y_COL,
    z_col=Z_COL,
    delta_t_col=DELTA_T_COL,
    psg_col=PSG_COL,
    sleep_class_label=SLEEP_CLASS_LABEL,
    wake_class_label=WAKE_CLASS_LABEL,
    original_psg_dt=PSG_DT,
    expected_psg_dt=PSG_DT,
):
    """
        Plot a summary of accelerometer and PSG data for a subject.
        This function creates a series of subplots to visualize raw and resampled accelerometer data, as well as raw and resampled PSG data.
        It also includes the norm and jerk calculations, their spectrograms, and delta time plots for both accelerometer and PSG data.
    Parameters:
        - raw_accelerometer_data: DataFrame containing raw accelerometer data.
        - raw_accelerometer_data_delta_t: DataFrame containing delta time for raw accelerometer data.
        - resampled_accelerometer_data: DataFrame containing resampled accelerometer data.
        - resampled_accelerometer_data_delta_t: DataFrame containing delta time for resampled accelerometer data.
        - raw_psg_data: DataFrame containing raw PSG data.
        - raw_psg_data_delta_t: DataFrame containing delta time for raw PSG data.
        - sleep_wake_psg_data: DataFrame containing sleep/wake PSG data.
        - sleep_wake_psg_data_delta_t: DataFrame containing delta time for sleep/wake PSG data.
        - norm: Array of norm values calculated from the accelerometer data.
        - jerk: Array of jerk values calculated from the accelerometer data.
        - freq_norm: Frequencies for the norm spectrogram.
        - t_norm: Time vector for the norm spectrogram.
        - Sxx_norm: Spectrogram of the norm values.
        - freq_jerk: Frequencies for the jerk spectrogram.
        - t_jerk: Time vector for the jerk spectrogram.
        - Sxx_jerk: Spectrogram of the jerk values.
        - mksize: Marker size for the plots.
        - original_frequency_accel: Original sampling frequency of the accelerometer data.
        - expected_frequency_accel: Expected sampling frequency of the resampled accelerometer data.
        - figsize: Size of the figure for the plots.
        - save_fig: Boolean indicating whether to save the figure.
        - show_fig: Boolean indicating whether to display the figure.
        - fig_name: Name of the file to save the figure.
        - timestamp_col: Name of the timestamp column in the DataFrame.
        - x_col: Name of the X-axis column in the DataFrame.
        - y_col: Name of the Y-axis column in the DataFrame.
        - z_col: Name of the Z-axis column in the DataFrame.
        - delta_t_col: Name of the delta time column in the DataFrame.
        - psg_col: Name of the PSG column in the DataFrame.
        - sleep_class_label: Label for the sleep class in the PSG data.
        - wake_class_label: Label for the wake class in the PSG data.
        - original_psg_dt: Original delta time for the PSG data.
        - expected_psg_dt: Expected delta time for the resampled PSG data.
    Returns:
        - None: Displays or saves the figure with the plots.
    """
    has_raw = raw_accelerometer_data is not None and not raw_accelerometer_data.empty
    has_resampled = (
        resampled_accelerometer_data is not None
        and not resampled_accelerometer_data.empty
    )
    has_raw_psg = raw_psg_data is not None and not raw_psg_data.empty
    has_sleep_wake_psg = (
        sleep_wake_psg_data is not None and not sleep_wake_psg_data.empty
    )
    has_raw_psg_delta_t = (
        raw_psg_data_delta_t is not None and not raw_psg_data_delta_t.empty
    )
    has_sleep_wake_psg_delta_t = (
        sleep_wake_psg_data_delta_t is not None
        and not sleep_wake_psg_data_delta_t.empty
    )
    has_raw_accelerometer_data_delta_t = (
        raw_accelerometer_data_delta_t is not None
        and not raw_accelerometer_data_delta_t.empty
    )
    has_resampled_accelerometer_data_delta_t = (
        resampled_accelerometer_data_delta_t is not None
        and not resampled_accelerometer_data_delta_t.empty
    )
    has_norm = norm is not None and len(norm) > 0
    has_jerk = jerk is not None and len(jerk) > 0
    has_freq_norm = freq_norm is not None and len(freq_norm) > 0
    has_t_norm = t_norm is not None and len(t_norm) > 0
    has_Sxx_norm = Sxx_norm is not None and Sxx_norm.size > 0
    has_freq_jerk = freq_jerk is not None and len(freq_jerk) > 0
    has_t_jerk = t_jerk is not None and len(t_jerk) > 0
    has_Sxx_jerk = Sxx_jerk is not None and Sxx_jerk.size > 0

    # figure out how many plots to add based on the data available
    fig, axs = plt.subplots(14, 1, figsize=figsize, sharex=True)
    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=16, fontweight="bold")

    # Raw accelerometer data
    if has_raw:
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[x_col],
            label="X-axis",
            color="tab:red",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[y_col],
            label="Y-axis",
            color="tab:green",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[z_col],
            label="Z-axis",
            color="tab:blue",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].legend(ncols=3, loc="upper right", bbox_to_anchor=(0.995, 1.4))
    axs[0].set_ylabel("Acceleration (g)")
    axs[0].set_title(f"Raw Accelerometer Data")
    axs[0].set_xlabel("Time (s)")

    # Delta time raw accelerometer data
    if has_raw_accelerometer_data_delta_t:
        axs[1].plot(
            raw_accelerometer_data_delta_t[timestamp_col],
            raw_accelerometer_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[1].axhline(
            y=1 / original_frequency_accel,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        axs[1].legend(loc="upper right")
    axs[1].set_ylabel("Delta Time (s)")
    axs[1].set_title(f"Delta Time Raw Accelerometer Data")
    axs[1].set_xlabel("Time (s)")

    # Raw PSG data
    if has_raw_psg:
        axs[2].plot(
            raw_psg_data[timestamp_col],
            raw_psg_data[psg_col],
            color="tab:purple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        yticks = axs[2].get_yticks()
        axs[2].set_ylim(min(yticks) - 0.5, max(yticks) + 0.5)
    axs[2].set_ylabel("PSG Signal")
    axs[2].set_title(f"Raw PSG Data")
    axs[2].set_xlabel("Time (s)")

    # Delta time raw PSG data
    if has_raw_psg_delta_t:
        axs[3].plot(
            raw_psg_data_delta_t[timestamp_col],
            raw_psg_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[3].axhline(
            y=original_psg_dt,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        axs[3].legend(loc="upper right")
        # Check if there are any delta_t values outside the expected range for raw PSG data
        if (raw_psg_data_delta_t[delta_t_col] < 0.8 * original_psg_dt).any() or (
            raw_psg_data_delta_t[delta_t_col] > 1.2 * original_psg_dt
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[3].set_ylim(0.8 * original_psg_dt, 1.2 * original_psg_dt)
    axs[3].set_ylabel("Delta Time (s)")
    axs[3].set_title(f"Delta Time Raw PSG Data")
    axs[3].set_xlabel("Time (s)")

    # Resampled accelerometer data
    if has_resampled:
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[x_col],
            label="X-axis",
            color="tab:red",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[y_col],
            label="Y-axis",
            color="tab:green",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[z_col],
            label="Z-axis",
            color="tab:blue",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
    axs[4].set_ylabel("Acceleration (g)")
    axs[4].set_title(f"Resampled Accelerometer Data at {expected_frequency_accel} Hz")

    # Delta time for resampled data
    if has_resampled_accelerometer_data_delta_t:
        axs[5].plot(
            resampled_accelerometer_data_delta_t[timestamp_col],
            resampled_accelerometer_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[5].set_xlabel("Time (s)")
        axs[5].set_ylabel("Delta Time (s)")
        axs[5].axhline(
            y=1 / expected_frequency_accel,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        if (
            resampled_accelerometer_data_delta_t[delta_t_col]
            < 0.8 * (1.0 / expected_frequency_accel)
        ).any() or (
            resampled_accelerometer_data_delta_t[delta_t_col]
            > 1.2 * (1.0 / expected_frequency_accel)
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[5].set_ylim(
                0.8 * (1.0 / expected_frequency_accel),
                1.2 * (1.0 / expected_frequency_accel),
            )
    axs[5].set_title(f"Delta Time Resampled Accelerometer Data")

    # Sleep/Wake PSG data
    if has_sleep_wake_psg:
        axs[6].plot(
            sleep_wake_psg_data[timestamp_col],
            sleep_wake_psg_data[psg_col],
            color="tab:purple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        yticks = [-1, 0, 1]
        ytick_labels = [
            (
                "Sleep"
                if y == sleep_class_label
                else "Wake" if y == wake_class_label else "Mask"
            )
            for y in yticks
        ]
        axs[6].set_yticks(yticks)
        axs[6].set_yticklabels(ytick_labels)
    axs[6].set_ylim(-1.5, 1.5)
    axs[6].set_title(f"Sleep/Wake PSG Data")
    axs[6].set_xlabel("Time (s)")

    # Delta time for sleep/wake PSG data
    if has_sleep_wake_psg_delta_t:
        axs[7].plot(
            sleep_wake_psg_data_delta_t[timestamp_col],
            sleep_wake_psg_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[7].axhline(
            y=expected_psg_dt,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        if (sleep_wake_psg_data_delta_t[delta_t_col] < 0.8 * expected_psg_dt).any() or (
            sleep_wake_psg_data_delta_t[delta_t_col] > 1.2 * expected_psg_dt
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[7].set_ylim(0.8 * expected_psg_dt, 1.2 * expected_psg_dt)
    axs[7].set_xlabel("Time (s)")
    axs[7].set_ylabel("Delta Time (s)")

    if has_norm:
        # Norm
        axs[8].plot(
            resampled_accelerometer_data[timestamp_col],
            norm,
            color="mediumseagreen",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[8].axhline(y=1.0, color="r", linestyle="--", label="Norm = 1g")
        axs[8].legend(loc="upper right")
    axs[8].set_title(f"Norm of Resampled Accelerometer Data")
    axs[8].set_ylabel("Norm (g)")
    axs[8].set_xlabel("Time (s)")

    # Spectrogram of norm
    if has_Sxx_norm and has_freq_norm and has_t_norm:
        logPS_norm = rescale_spectrogram(Sxx_norm)
        vmin = np.percentile(logPS_norm, 25)
        vmax = np.percentile(logPS_norm, 99)

        axs[9].pcolormesh(
            t_norm,
            freq_norm,
            logPS_norm,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )

        # Spectrogram of norm but focused between 0 and 2 Hz
        focused_freq_mask = (freq_norm >= 0) & (freq_norm <= 2)
        logPS_norm = logPS_norm[focused_freq_mask, :]
        freq_norm = freq_norm[focused_freq_mask]
        t_norm = t_norm[
            : logPS_norm.shape[1]
        ]  # Ensure time vector matches the spectrogram shape
        vmin = np.percentile(logPS_norm, 25)
        vmax = np.percentile(logPS_norm, 99)

        axs[10].pcolormesh(
            t_norm,
            freq_norm,
            logPS_norm,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )
    axs[9].set_ylabel("Frequency (Hz)")
    axs[9].set_xlabel("Time (s)")
    axs[9].set_title(f"Spectrogram of Norm")
    axs[10].set_ylabel("Frequency (Hz)")
    axs[10].set_xlabel("Time (s)")
    axs[10].set_ylim(0, 2)  # Focus on low frequencies
    axs[10].set_title(f"Spectrogram of Norm (0-2 Hz)")

    # Jerk
    if has_jerk:
        axs[11].plot(
            resampled_accelerometer_data[timestamp_col],
            jerk,
            color="mediumpurple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
    axs[11].set_ylabel("Jerk (g/s)")
    axs[11].set_xlabel("Time (s)")
    axs[11].set_title(f"Jerk of Resampled Accelerometer Data")

    # Spectrogram of jerk
    if has_Sxx_jerk and has_freq_jerk and has_t_jerk:
        logPS_jerk = rescale_spectrogram(Sxx_jerk)
        vmin = np.percentile(logPS_jerk, 25)
        vmax = np.percentile(logPS_jerk, 99)

        axs[12].pcolormesh(
            t_jerk,
            freq_jerk,
            logPS_jerk,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )

        # Spectrogram of jerk but focused between 0 and 2 Hz
        focused_freq_mask = (freq_jerk >= 0) & (freq_jerk <= 2)
        logPS_jerk = logPS_jerk[focused_freq_mask, :]
        freq_jerk = freq_jerk[focused_freq_mask]
        t_jerk = t_jerk[
            : logPS_jerk.shape[1]
        ]  # Ensure time vector matches the spectrogram shape
        vmin = np.percentile(logPS_jerk, 25)
        vmax = np.percentile(logPS_jerk, 99)

        axs[13].pcolormesh(
            t_jerk,
            freq_jerk,
            logPS_jerk,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )
    axs[12].set_ylabel("Frequency (Hz)")
    axs[12].set_xlabel("Time (s)")
    axs[12].set_title(f"Spectrogram of Jerk")
    axs[13].set_ylabel("Frequency (Hz)")
    axs[13].set_xlabel("Time (s)")
    axs[13].set_ylim(0, 2)  # Focus on low frequencies
    axs[13].set_title(f"Spectrogram of Jerk (0-2 Hz)")

    plt.tight_layout()

    if save_fig:
        fig.savefig(fig_name, bbox_inches="tight", dpi=350)
        print(f"Figure saved as {fig_name}")

    if show_fig:
        plt.show()

    plt.close(fig)


def plot_smoothing_effects(
    resampled_accelerometer_data_no_smoothing,
    motion_result_no_smoothing,
    resampled_accelerometer_data_smoothing,
    motion_result_smoothing,
    subject_id,
    fig_save_location,
    save_fig=True,
    show_fig=False,
):
    """
    Plot the effects of smoothing on motion extraction.

    Parameters:
    -----------
    resampled_accelerometer_data_no_smoothing : pd.DataFrame
        Accelerometer data without smoothing
    motion_result_no_smoothing : dict
        Motion analysis results without smoothing
    resampled_accelerometer_data_smoothing : pd.DataFrame
        Accelerometer data with smoothing
    motion_result_smoothing : dict
        Motion analysis results with smoothing
    subject_id : str
        Subject identifier
    fig_save_location : str
        Directory to save the figure
    save_fig : bool, optional
        Whether to save the figure (default: True)
    show_fig : bool, optional
        Whether to display the figure (default: False)
    """
    fig, axs = plt.subplots(6, 2, figsize=(12 * 2, 2 * 4), sharex=True)

    # Left column - No smoothing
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

    # Right column - With smoothing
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

    if save_fig:
        plt.savefig(
            f"{fig_save_location}/subject_{subject_id}_smoothing_effects.png", dpi=350
        )
    if show_fig:
        plt.show()

    plt.close(fig)


def plot_subject_results(
    subject_id,
    accel_df: pd.DataFrame,
    features: np.ndarray,
    feature_times: np.ndarray,
    y_pred_prob: np.ndarray,
    true_psg: np.ndarray,
    num_classes: int,
    class_names: list,
    optimal_threshold=None,
    save_path=None,
    dataset_name=None,
):
    """Create time series plots for a single subject."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)

    n_plots = 6 if num_classes > 2 else 5
    fig, axes = plt.subplots(n_plots, 1, figsize=(15, 2.5 * n_plots), sharex=True)

    # 1. Accelerometer data (x, y, z)
    try:
        t, x, y, z = (
            accel_df[TIMESTAMP_COL].values,
            accel_df[X_COL].values,
            accel_df[Y_COL].values,
            accel_df[Z_COL].values,
        )
        x_aligned = np.interp(feature_times, t, x)
        y_aligned = np.interp(feature_times, t, y)
        z_aligned = np.interp(feature_times, t, z)
        axes[0].plot(
            feature_times, x_aligned, "b-", alpha=0.7, label="X", linewidth=0.8
        )
        axes[0].plot(
            feature_times, y_aligned, "r-", alpha=0.7, label="Y", linewidth=0.8
        )
        axes[0].plot(
            feature_times, z_aligned, "g-", alpha=0.7, label="Z", linewidth=0.8
        )
        axes[0].legend(loc="upper right")
        axes[0].set_title("Accelerometer data")
    except Exception as e:
        print(f"Error plotting accelerometer data for subject {subject_id}: {e}")
        axes[0].set_title("Accelerometer data not available")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylabel("Acceleration", fontsize=10)

    # 2. Heart rate
    hr_series = features[:, 1]
    axes[1].plot(feature_times, hr_series, "r-", linewidth=1.5)
    axes[1].set_ylabel("Heart Rate\n(bpm)", fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # 3. Breathing rate
    br_series = features[:, 0]
    axes[2].plot(feature_times, br_series, "c-", linewidth=1.5)
    axes[2].set_ylabel("Breathing Rate\n(breaths/min)", fontsize=10)
    axes[2].grid(True, alpha=0.3)

    # 4. Frequency sum
    freq_sum_series = features[:, 2]
    axes[3].plot(feature_times, freq_sum_series, "m-", linewidth=1.5)
    axes[3].set_ylabel("Frequency Sum\n(normalized)", fontsize=10)
    axes[3].grid(True, alpha=0.3)

    if features.shape[1] > 3:
        # 5. Breathing rate standard deviation as a blue bar, like an error bar
        br_std_series = features[:, 3]
        axes[2].fill_between(
            feature_times,
            br_series - br_std_series,
            br_series + br_std_series,
            color="blue",
            alpha=0.3,
            label="BR Std",
        )

        # 6. Heart rate standard deviation
        hr_std_series = features[:, 4]
        axes[1].fill_between(
            feature_times,
            hr_series - hr_std_series,
            hr_series + hr_std_series,
            color="black",
            alpha=0.3,
            label="HR Std",
        )

    if num_classes == 2:
        # Binary: probability of sleep
        axes[4].plot(feature_times, y_pred_prob, "k-", linewidth=1.5)
        axes[4].set_ylabel("P(Sleep)", fontsize=10)
        axes[4].set_ylim(-0.05, 1.05)
        axes[4].grid(True, alpha=0.3)

        # PSG ground truth
        if true_psg is not None:
            axes[4].step(
                feature_times,
                true_psg,
                where="post",
                color="purple",
                linewidth=1.5,
                label="PSG Label",
            )
            axes[4].legend(loc="upper right")
        if optimal_threshold is not None:
            axes[4].axhline(optimal_threshold,
                            color='tab:orange',
                            linestyle='--',
                            linewidth=1.5,
                            label='Training set best threshold')
            axes[4].step(feature_times,
                         y_pred_prob > optimal_threshold,
                         where='post',
                         color='orange', linewidth=1.5, label='Prediction')
            axes[4].legend(loc='upper right')
    else:
        # Multi-class: stacked probability plot
        colors = ["yellow", "lightblue", "darkblue", "red"]
        axes[4].stackplot(
            feature_times,
            *[y_pred_prob[:, i] for i in range(num_classes)],
            colors=colors[:num_classes],
            labels=class_names,
            alpha=0.8,
        )
        axes[4].set_ylabel("Class Probabilities", fontsize=10)
        axes[4].set_ylim(0, 1)
        axes[4].legend(loc="upper right", ncol=num_classes)
        axes[4].grid(True, alpha=0.3)

        # PSG ground truth and predictions
        if true_psg is not None:
            print("Unique PSG labels:", np.unique(true_psg))

            axes[5].step(
                feature_times,
                true_psg,
                where="post",
                color="black",
                linewidth=2,
                label="PSG Truth",
                alpha=0.7,
            )

            y_pred_class = np.argmax(y_pred_prob, axis=1)
            axes[5].step(
                feature_times,
                y_pred_class,
                where="post",
                marker="1",
                color="red",
                linewidth=1.5,
                label="Prediction",
                alpha=0.9,
            )

            axes[5].set_ylabel("Sleep Stage", fontsize=10)
            axes[5].set_ylim(-0.5, num_classes - 0.5)
            axes[5].set_yticks(list(range(num_classes)))
            axes[5].set_yticklabels(class_names)
            axes[5].legend(loc="upper right")
            axes[5].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    title = f"Sleep Analysis - Subject {subject_id}"
    if dataset_name:
        title += f" (Dataset: {dataset_name})"
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_performance_histograms(all_metrics, num_classes, class_names, save_path=None):
    """Create histograms of performance metrics across all cross-validation folds."""
    # Group metrics by dataset
    metrics_by_dataset = defaultdict(list)
    for m in all_metrics:
        dataset_name = m.get("dataset", "unknown")
        metrics_by_dataset[dataset_name].append(m)

    dataset_colors = sns.color_palette(
        "husl", len(metrics_by_dataset)
    )  # Generate distinct colors for datasets
    dataset_color_map = {
        dataset: color
        for dataset, color in zip(metrics_by_dataset.keys(), dataset_colors)
    }

    if num_classes == 2:
        # Binary classification histograms
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        bins_to_use = np.linspace(0, 1, 15)

        for dataset_name, metrics in metrics_by_dataset.items():
            sleep_acc = [m["sleep_accuracy"] for m in metrics]
            wake_acc = [m["wake_accuracy"] for m in metrics]
            f1_scores = [m["f1_score"] for m in metrics]
            overall_acc = [m["overall_accuracy"] for m in metrics]
            color = dataset_color_map[dataset_name]

            dataset_label = f"{dataset_name} mean {np.mean(overall_acc):.2f} ± {np.std(overall_acc):.2f}"
            axes[0, 0].hist(
                sleep_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
            )
            axes[0, 1].hist(
                wake_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
            )
            axes[1, 0].hist(
                f1_scores,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
            )
            axes[1, 1].hist(
                overall_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
            )

            # plot the mean as a vertical dashed line at 60% opacity
            alpha = 0.6
            linestyle = "--"
            axes[0, 0].axvline(
                np.mean(sleep_acc), color=color, linestyle=linestyle, alpha=alpha
            )
            axes[0, 1].axvline(
                np.mean(wake_acc), color=color, linestyle=linestyle, alpha=alpha
            )
            axes[1, 0].axvline(
                np.mean(f1_scores), color=color, linestyle=linestyle, alpha=alpha
            )
            axes[1, 1].axvline(
                np.mean(overall_acc), color=color, linestyle=linestyle, alpha=alpha
            )

        sleep_acc = np.array([m["sleep_accuracy"] for m in all_metrics])
        wake_acc = np.array([m["wake_accuracy"] for m in all_metrics])
        f1_scores = np.array([m["f1_score"] for m in all_metrics])
        overall_acc = np.array([m["overall_accuracy"] for m in all_metrics])

        axes[0, 0].set_xlabel("Sleep Accuracy")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].set_title(
            f"Sleep Accuracy Distribution\nMean: {np.mean(sleep_acc):.3f} ± {np.std(sleep_acc):.3f}"
        )
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_xlabel("Wake Accuracy")
        axes[0, 1].set_ylabel("Count")
        axes[0, 1].set_title(
            f"Wake Accuracy Distribution\nMean: {np.mean(wake_acc):.3f} ± {np.std(wake_acc):.3f}"
        )
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_xlabel("F1 Score")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].set_title(
            f"F1 Score Distribution\nMean: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}"
        )
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].hist(
            overall_acc, bins=bins_to_use, alpha=0.7, color="red", edgecolor="black"
        )
        axes[1, 1].set_xlabel("Overall Accuracy")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title(
            f"Overall Accuracy Distribution\nMean: {np.mean(overall_acc):.3f} ± {np.std(overall_acc):.3f}"
        )
        axes[1, 1].grid(True, alpha=0.3)

        for ax in axes.flatten():
            ax.legend(loc="upper right")
    else:
        # Multi-class histograms
        n_metrics = 1 + len(class_names)
        n_cols = 2
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        axes = axes.flatten()

        bins_to_use = np.linspace(0, 1, 15)

        # Overall accuracy
        for dataset_name, metrics in metrics_by_dataset.items():
            overall_acc = [m["overall_accuracy"] for m in metrics]
            color = dataset_color_map[dataset_name]
            dataset_label = f"{dataset_name} mean {np.mean(overall_acc):.2f} ± {np.std(overall_acc):.2f}"
            axes[0].hist(
                overall_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
            )
            axes[0].axvline(
                np.mean(overall_acc), color=color, linestyle="--", alpha=0.6
            )

        overall_acc = np.concatenate([m["overall_accuracy"] for m in all_metrics])
        axes[0].set_xlabel("Overall Accuracy")
        axes[0].set_ylabel("Count")
        axes[0].set_title(
            f"Overall Accuracy Distribution\nMean: {np.mean(overall_acc):.3f} ± {np.std(overall_acc):.3f}"
        )
        axes[0].grid(True, alpha=0.3)

        # Per-class accuracies
        for i, class_name in enumerate(class_names):
            metric_key = f"{class_name.lower()}_accuracy"
            for dataset_name, metrics in metrics_by_dataset.items():
                class_acc = [m[metric_key] for m in metrics]
                color = dataset_color_map[dataset_name]
                dataset_label = f"{dataset_name} mean {np.mean(class_acc):.2f} ± {np.std(class_acc):.2f}"
                axes[i + 1].hist(
                    class_acc,
                    bins=bins_to_use,
                    alpha=0.5,
                    color=color,
                    edgecolor="black",
                    label=dataset_label,
                )

            axes[i + 1].set_xlabel(f"{class_name} Accuracy")
            axes[i + 1].set_ylabel("Count")
            axes[i + 1].set_title(f"{class_name} Accuracy Distribution")
            axes[i + 1].grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(n_metrics, len(axes)):
            axes[i].set_visible(False)

        for ax in axes[:n_metrics]:
            ax.legend(loc="upper right")

    plt.suptitle("Cross-Validation Performance Metrics", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
