import numpy as np
from .constants import *
import matplotlib.pyplot as plt
from .data_sets import rescale_spectrogram


def plot_accelerometer_data_summary(
    raw_accelerometer_data,
    raw_accelerometer_data_delta_t,
    resampled_accelerometer_data,
    resampled_accelerometer_data_delta_t,
    raw_psg_data,
    raw_psg_data_delta_t,
    sleep_wake_psg_data,
    sleep_wake_psg_data_delta_t,
    norm,
    jerk,
    freq_norm,
    t_norm,
    Sxx_norm,
    freq_jerk,
    t_jerk,
    Sxx_jerk,
    mksize=1,
    original_frequency_accel=50,
    expected_frequency_accel=50,
    figsize=(15, 1.5 * 14),
    save_fig=False,
    show_fig=True,
    fig_name="accelerometer_data_plot.pdf",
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
    fig, axs = plt.subplots(14, 1, figsize=figsize, sharex=True)

    # Raw accelerometer data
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
    axs[0].set_ylabel("Acceleration (g)")
    axs[0].legend(ncols=3, loc="upper right", bbox_to_anchor=(0.995, 1.4))
    axs[0].set_title(f"Raw Accelerometer Data")
    axs[0].set_xlabel("Time (s)")

    # Delta time raw accelerometer data
    axs[1].plot(
        raw_accelerometer_data_delta_t[timestamp_col],
        raw_accelerometer_data_delta_t[delta_t_col],
        color="k",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[1].set_ylabel("Delta Time (s)")
    axs[1].axhline(
        y=1 / original_frequency_accel,
        color="r",
        linestyle="--",
        label=r"Expected $\Delta t$",
    )
    axs[1].legend(loc="upper right")
    axs[1].set_title(f"Delta Time Raw Accelerometer Data")
    axs[1].set_xlabel("Time (s)")

    # Raw PSG data
    axs[2].plot(
        raw_psg_data[timestamp_col],
        raw_psg_data[psg_col],
        color="tab:purple",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[2].set_ylabel("PSG Signal")
    axs[2].set_title(f"Raw PSG Data")
    axs[2].set_xlabel("Time (s)")
    yticks = axs[2].get_yticks()
    axs[2].set_ylim(min(yticks) - 0.5, max(yticks) + 0.5)

    # Delta time raw PSG data
    axs[3].plot(
        raw_psg_data_delta_t[timestamp_col],
        raw_psg_data_delta_t[delta_t_col],
        color="k",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[3].set_ylabel("Delta Time (s)")
    axs[3].axhline(
        y=original_psg_dt,
        color="r",
        linestyle="--",
        label=r"Expected $\Delta t$",
    )
    axs[3].legend(loc="upper right")
    axs[3].set_title(f"Delta Time Raw PSG Data")
    axs[3].set_xlabel("Time (s)")
    # Check if there are any delta_t values outside the expected range for raw PSG data
    if (raw_psg_data_delta_t[delta_t_col] < 0.8 * original_psg_dt).any() or (
        raw_psg_data_delta_t[delta_t_col] > 1.2 * original_psg_dt
    ).any():
        print("Warning: Some delta_t values are outside the expected range.")
    else:
        axs[3].set_ylim(0.8 * original_psg_dt, 1.2 * original_psg_dt)

    # Resampled accelerometer data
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
    axs[6].plot(
        sleep_wake_psg_data[timestamp_col],
        sleep_wake_psg_data[psg_col],
        color="tab:purple",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[6].set_title(f"Sleep/Wake PSG Data")
    axs[6].set_xlabel("Time (s)")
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

    # Delta time for sleep/wake PSG data
    axs[7].plot(
        sleep_wake_psg_data_delta_t[timestamp_col],
        sleep_wake_psg_data_delta_t[delta_t_col],
        color="k",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[7].set_xlabel("Time (s)")
    axs[7].set_ylabel("Delta Time (s)")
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

    # Norm
    axs[8].plot(
        resampled_accelerometer_data[timestamp_col],
        norm,
        color="mediumseagreen",
        linestyle="None",
        marker="o",
        markersize=mksize,
    )
    axs[8].set_ylabel("Norm (g)")
    axs[8].set_xlabel("Time (s)")
    axs[8].axhline(y=1.0, color="r", linestyle="--", label="Norm = 1g")
    axs[8].legend(loc="upper right")
    axs[8].set_title(f"Norm of Resampled Accelerometer Data")

    # Spectrogram of norm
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
    axs[9].set_ylabel("Frequency (Hz)")
    axs[9].set_xlabel("Time (s)")
    axs[9].set_title(f"Spectrogram of Norm")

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
    axs[10].set_ylabel("Frequency (Hz)")
    axs[10].set_xlabel("Time (s)")
    axs[10].set_ylim(0, 2)  # Focus on low frequencies
    axs[10].set_title(f"Spectrogram of Norm (0-2 Hz)")

    # Jerk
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
    axs[12].set_ylabel("Frequency (Hz)")
    axs[12].set_xlabel("Time (s)")
    axs[12].set_title(f"Spectrogram of Jerk")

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
