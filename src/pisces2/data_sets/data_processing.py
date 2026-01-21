"""Data processing functions for PSG and accelerometer data."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal, ndimage

from pisces2.constants import (
    TIMESTAMP_COL,
    X_COL,
    Y_COL,
    Z_COL,
    PSG_COL,
    PSG_DT,
    PSG_MASK,
    MINIMUM_ACCEL_SAMPLES_PER_PSG,
    SLEEP_CLASS_LABEL,
    WAKE_CLASS_LABEL,
)


def check_duplicate_timestamps(
    df: pd.DataFrame, timestamp_col: str = TIMESTAMP_COL
) -> pd.DataFrame:
    """
    Returns a DataFrame of timestamp values that are duplicated in the input.
    Useful for diagnosing issues with interpolation or resampling.
    """
    return df[df[timestamp_col].duplicated()]


def psg_map(
    psg_data: pd.DataFrame,
    mapping_dict: Dict[str, int],
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
) -> pd.DataFrame:
    """
    Convert PSG data to Wake Light Deep REM labels.
    - Wake => Wake
    - (1, 2) N1, N2 => Light
    - (3) N3 => Deep
    - (5) REM => REM
    - PSG_MASK => PSG_MASK (masked data)
    Assumes that PSG data has been masked.
    """
    psg_data[psg_col] = psg_data[psg_col].map(mapping_dict).fillna(psg_mask).astype(int)
    return psg_data


def psg_to_sleep_wake(
    psg_data: pd.DataFrame,
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
    sleep_class_label: int = SLEEP_CLASS_LABEL,  # class label for sleep
    wake_class_label: int = WAKE_CLASS_LABEL,  # class label for wake
) -> pd.DataFrame:
    """
    Convert PSG data to sleep/wake labels.
    Assumes that PSG data has been masked.
    """
    # any value larger or equal than 1 is sleep, if 0 is wake, if psg_mask then value stays
    psg_data_copy = psg_data.copy()
    psg_data_copy[psg_col] = np.where(
        psg_data[psg_col] >= 1,
        sleep_class_label,
        np.where(psg_data[psg_col] == 0, wake_class_label, psg_mask),
    )
    return psg_data_copy


def resample_accelerometer_data(
    acc_raw: pd.DataFrame,
    every_ms: float,
    start_timestamp: Optional[float] = None,
    end_timestamp: Optional[float] = None,
    timestamp_col: str = TIMESTAMP_COL,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
    acc_g_factor: float = 1.0,
) -> pd.DataFrame:
    """
    Resample accelerometer data to a fixed frequency, interpolating missing values.
    This function assumes the input DataFrame has columns for timestamps, x, y, and z accelerometer data.
    Timestamps should be in seconds, and the output will also have timestamps in seconds.
    """
    x = np.nan_to_num(acc_raw[x_col].values)
    y = np.nan_to_num(acc_raw[y_col].values)
    z = np.nan_to_num(acc_raw[z_col].values)
    t = acc_raw[timestamp_col].values

    if start_timestamp is None:
        start_timestamp = min(t)
    if end_timestamp is None:
        end_timestamp = max(t)

    num_samples = int((end_timestamp - start_timestamp) * 1000 / every_ms)
    t_new = np.linspace(start_timestamp, end_timestamp, num_samples)

    x = np.interp(t_new, t, x)
    y = np.interp(t_new, t, y)
    z = np.interp(t_new, t, z)
    t = t_new

    return pd.DataFrame(
        {
            timestamp_col: t,
            x_col: x * acc_g_factor,
            y_col: y * acc_g_factor,
            z_col: z * acc_g_factor,
        }
    )


def resample_psg_data(
    psg_raw: pd.DataFrame,
    every_ms: int,
    start_timestamp: Optional[float] = None,
    end_timestamp: Optional[float] = None,
    timestamp_col: str = TIMESTAMP_COL,
) -> pd.DataFrame:
    """
    Resample PSG data to a fixed frequency, interpolating missing values.
    This function assumes the input DataFrame has a column for timestamps and a column for PSG data.
    Timestamps should be in seconds, and the output will also have timestamps in seconds.
    """
    psg = np.nan_to_num(psg_raw[PSG_COL].values)
    t = psg_raw[timestamp_col].values

    if start_timestamp is None:
        start_timestamp = min(t)
    if end_timestamp is None:
        end_timestamp = max(t)

    num_samples = int((end_timestamp - start_timestamp) * 1000 / every_ms)
    t_new = np.linspace(start_timestamp, end_timestamp, num_samples)

    psg = np.interp(t_new, t, psg)
    t = t_new

    return pd.DataFrame(
        {
            timestamp_col: t,
            PSG_COL: psg,
        }
    )


def align_trim(
    accelerometer_data: pd.DataFrame,
    psg_data: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align and trim accelerometer and PSG data based on their timestamps.
    This function finds the overlapping time section between the two datasets and trims them accordingly.
    """
    # Sort both datasets by timestamp
    accelerometer_data = accelerometer_data.sort_values(by=timestamp_col)
    psg_data = psg_data.sort_values(by=timestamp_col)
    # Trim data to common time range
    start_time = max(
        PSG_DT * round(accelerometer_data[timestamp_col].iloc[0] / PSG_DT),
        psg_data[timestamp_col].iloc[0],
    )
    end_time = min(
        PSG_DT * round(accelerometer_data[timestamp_col].iloc[-1] / PSG_DT),
        psg_data[timestamp_col].iloc[-1],
    )
    psg_data = psg_data[
        (psg_data[timestamp_col] >= start_time) & (psg_data[timestamp_col] <= end_time)
    ]

    accelerometer_data = accelerometer_data[
        (accelerometer_data[timestamp_col] >= start_time)
        & (accelerometer_data[timestamp_col] <= end_time)
    ]

    return accelerometer_data, psg_data


def mask_data(
    accelerometer_data: pd.DataFrame,
    psg_data: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
    psg_dt: int = PSG_DT,  # seconds, the duration of each PSG sample
    minimum_accel_samples_per_psg: int = MINIMUM_ACCEL_SAMPLES_PER_PSG,
    psg_col: str = PSG_COL,  # column in psg_data to mask
    mask_value: int = -2,
    extra_mask_minutes = 1.5
) -> pd.DataFrame:
    """
    Mask accelerometer data based on PSG data.
    Assumes that PSG and accelerometer data have been aligned and trimmed.
    """
    masks_added = 0
    for tidx, psg_time in enumerate(psg_data[timestamp_col]):
        accel_window = accelerometer_data[
            (accelerometer_data[timestamp_col] >= psg_time)
            & (accelerometer_data[timestamp_col] < psg_time + psg_dt)
        ]
        if len(accel_window) < minimum_accel_samples_per_psg:
            extra_mask_idx = extra_mask_minutes * 60 // psg_dt
            start = max(0, tidx - extra_mask_idx)
            end = min(len(psg_data) - 1, tidx + extra_mask_idx)
            psg_data.loc[start:end, psg_col] = mask_value
            masks_added += 1
    return psg_data


def align_labels(
    num_class_resolved_psg: pd.DataFrame,
    t_spec: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    aligned_labels = []
    psg_times = num_class_resolved_psg[TIMESTAMP_COL].to_numpy()
    mapped_labels = num_class_resolved_psg[PSG_COL].to_numpy()

    return mapped_labels

    non_masked_labels = mapped_labels != PSG_MASK
    psg_dt = psg_times[1] - psg_times[0]
    psg_times -= psg_times[0]  # Normalize to start at 0
    t_spec -= t_spec[0]  # Normalize feature times to start at 0
    t_spec_dt = t_spec[1] - t_spec[0]
    aligned_labels = np.full_like(t_spec, fill_value=PSG_MASK, dtype=int)
    if psg_dt % t_spec_dt == 0:
        n_repeat = psg_dt // t_spec_dt
        print(
            f"PSG dt {psg_dt}={n_repeat} * {t_spec_dt}, aligning labels by repeating {n_repeat}x"
        )
        aligned_labels = np.repeat(mapped_labels, n_repeat)
        aligned_labels = aligned_labels[
            : len(t_spec)
        ]  # Trim to match feature length, repeat might not be exactly divisible
    else:
        for idx, ft in enumerate(t_spec):
            # See how many PSG labels are between the current feature time and the next one, if idx is < end
            if idx < len(t_spec) - 1:
                next_ft = t_spec[idx + 1]
                # Find the indices of PSG labels that fall within this range
                mask = (psg_times >= ft) & (psg_times < next_ft)
                if np.any(mask):
                    # If there are any labels, take the most common one
                    label_counts = np.bincount(
                        mapped_labels[mask & non_masked_labels], minlength=num_classes
                    )
                    aligned_labels[idx] = np.argmax(label_counts)
                elif (
                    insert_time := np.searchsorted(psg_times, ft, side="right")
                ) < len(psg_times):
                    # If no labels, take the label at the next time point
                    next_label = mapped_labels[insert_time]
                    aligned_labels[idx] = next_label
            else:
                # For the last feature time, take the tail
                mask = psg_times >= ft
                if np.any(mask):
                    label_counts = np.bincount(
                        mapped_labels[mask & non_masked_labels], minlength=num_classes
                    )
                    aligned_labels[idx] = np.argmax(label_counts)
                elif (
                    insert_time := np.searchsorted(psg_times, ft, side="right")
                ) < len(psg_times):
                    next_label = mapped_labels[insert_time]
                    aligned_labels[idx] = next_label
    return aligned_labels


def calculate_binary_activity(
    accelerometer_data: pd.DataFrame,
    threshold: float = 50.0,
) -> pd.DataFrame:
    """
    Calculate binary activity from accelerometer data using a threshold on the norm of the accelerometer.
    """
    norm = np.sqrt(
        accelerometer_data[X_COL] ** 2
        + accelerometer_data[Y_COL] ** 2
        + accelerometer_data[Z_COL] ** 2
    )
    norm = (norm - norm.mean()) / norm.std()
    norm = norm**2
    binary_activity = np.where(norm > threshold, 1, 0)
    return binary_activity


def calculate_norm(
    accelerometer_data: pd.DataFrame,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
) -> pd.DataFrame:
    """
    Calculate the norm of the accelerometer data.
    """
    return np.sqrt(
        accelerometer_data[x_col] ** 2
        + accelerometer_data[y_col] ** 2
        + accelerometer_data[z_col] ** 2
    )


def calculate_jerk(
    accelerometer_data: pd.DataFrame,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
) -> pd.DataFrame:
    """
    Calculate the jerk of the accelerometer data.
    Jerk is the derivative of acceleration.
    """
    diff_x = accelerometer_data[x_col].diff().fillna(0)
    diff_y = accelerometer_data[y_col].diff().fillna(0)
    diff_z = accelerometer_data[z_col].diff().fillna(0)
    return np.sqrt(diff_x**2 + diff_y**2 + diff_z**2)


def calculate_spectrogram(
    data: np.ndarray,
    data_sampling_frequency: float,
    samples_per_segment: int,
    samples_overlap: int,
    window: str = "hann",
    return_onesided: bool = True,
    mode: str = "magnitude",
    scaling: str = "density",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the spectrogram of the accelerometer data.
    """
    f, t, Sxx = signal.spectrogram(
        data,
        fs=data_sampling_frequency,
        nperseg=samples_per_segment,
        noverlap=samples_overlap,
        window=window,
        return_onesided=return_onesided,
        mode=mode,
        scaling=scaling,
    )
    return f, t, Sxx


def rescale_spectrogram(
    Sxx: np.ndarray,
    axis=0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """
    Rescale the spectrogram
    """
    return Sxx / np.maximum(Sxx.max(axis=axis, keepdims=True), epsilon)


def find_spectrogram_peaks(
    power_spectrum: np.ndarray,
    n_timepoints: int,
    prominence_threshold: float = 0.2,
) -> np.ndarray:

    peak_idx = np.zeros(n_timepoints, dtype=int)
    for i in range(n_timepoints):
        peaks, _ = signal.find_peaks(
            power_spectrum[:, i], prominence=prominence_threshold
        )
        if len(peaks) > 0:
            peak_idx[i] = peaks[np.argmax(power_spectrum[:, i][peaks])]
        else:
            peak_idx[i] = 0
    return peak_idx


def smooth_spectrogram_peaks(
    spectrogram_peaks: np.ndarray,
    sampling_rate: float,
    max_change_per_sec: float = 10.0,
    filter_sigma: float = 2.0,
) -> np.ndarray:
    """
    Smooth the spectrogram peaks using a Gaussian filter,
    then enforce a maximum allowable rate of change per second.

    Parameters:
        spectrogram_peaks: array of peak values (e.g., heart rate in BPM)
        max_change_per_sec: maximum allowed delta in BPM per second
        sampling_rate: frequency at which spectrogram peaks are sampled (Hz)
        filter_sigma: standard deviation for Gaussian filter

    Returns:
        np.ndarray: smoothed peak signal
    """
    # Smooth using Gaussian filter
    smoothed = ndimage.gaussian_filter1d(spectrogram_peaks, sigma=filter_sigma)
    # smoothed = spectrogram_peaks.copy()

    # Apply maximum change constraint (clamp derivative)
    max_delta = max_change_per_sec / sampling_rate
    constrained = smoothed.copy()
    for i in range(1, len(smoothed)):
        delta = constrained[i] - constrained[i - 1]
        if np.abs(delta) > max_delta:
            constrained[i] = constrained[i - 1] + np.sign(delta) * max_delta
    return constrained


def calculate_motion_std(
    HR: np.ndarray,
    BR: np.ndarray,
    window_minutes: float = 5.0,
    seconds_per_window: float = 30.0,
) -> dict[str, np.ndarray]:
    """
    Calculate the standard deviation of heart rate and breathing rate.
    """
    window_idx = int(window_minutes * 60 / seconds_per_window)
    BR_std = np.array(
        [np.std(BR[max(0, i - window_idx) : i + window_idx]) for i in range(len(BR))]
    )
    HR_std = np.array(
        [np.std(HR[max(0, i - window_idx) : i + window_idx]) for i in range(len(HR))]
    )
    return {"HR_std": HR_std, "BR_std": BR_std}
