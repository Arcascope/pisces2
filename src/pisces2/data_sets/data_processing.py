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
    Identify duplicate timestamp values in a DataFrame.
    
    This function is useful for diagnosing issues with interpolation or resampling,
    as duplicate timestamps can cause problems in time-series analysis.
    
    Args:
        df: DataFrame containing timestamp data
        timestamp_col: Name of the column containing timestamps (default: TIMESTAMP_COL)
    
    Returns:
        DataFrame containing only the rows with duplicated timestamp values
    
    Example:
        >>> duplicates = check_duplicate_timestamps(accelerometer_data)
        >>> print(f"Found {len(duplicates)} duplicate timestamps")
    """
    return df[df[timestamp_col].duplicated()]


def psg_map(
    psg_data: pd.DataFrame,
    mapping_dict: Dict[str, int],
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
) -> pd.DataFrame:
    """
    Map PSG sleep stage values to consolidated sleep stage labels.
    
    This function remaps PSG sleep stages (e.g., N1, N2, N3, REM) to simplified
    class labels. Common mappings include:
    - Wake/Light/Deep/REM (4 classes)
    - Wake/Non-REM/REM (3 classes)
    - Wake/Sleep (2 classes)
    
    Args:
        psg_data: DataFrame containing PSG sleep stage data
        mapping_dict: Dictionary mapping original PSG values to new class labels.
                     Use PSG_MAPPING_WLDR, PSG_MAPPING_WNR, or PSG_MAPPING_WS constants.
        psg_col: Column name containing PSG stage data (default: PSG_COL)
        psg_mask: Value to use for masked/invalid data (default: PSG_MASK)
    
    Returns:
        DataFrame with PSG values remapped to new class labels. Original DataFrame is modified.
    
    Note:
        This function assumes PSG data has already been masked for invalid epochs.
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
    Convert PSG sleep stage data to binary sleep/wake classification.
    
    All sleep stages (N1, N2, N3, REM) are mapped to a single 'sleep' class,
    while wake stages (W, P) are mapped to 'wake'. Masked values are preserved.
    
    Args:
        psg_data: DataFrame containing PSG sleep stage data
        psg_col: Column name containing PSG stage data (default: PSG_COL)
        psg_mask: Value indicating masked/invalid data (default: PSG_MASK)
        sleep_class_label: Integer label for sleep class (default: SLEEP_CLASS_LABEL)
        wake_class_label: Integer label for wake class (default: WAKE_CLASS_LABEL)
    
    Returns:
        New DataFrame with binary sleep/wake labels. Original DataFrame is not modified.
    
    Note:
        Values >= 1 are considered sleep, value 0 is wake, masked values are preserved.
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
    Resample accelerometer data to a uniform sampling rate using linear interpolation.
    
    This function takes irregularly sampled or variable-rate accelerometer data and
    resamples it to a consistent sampling interval. Missing values are interpolated
    linearly, and NaN values are replaced with zeros.
    
    Args:
        acc_raw: DataFrame with columns for timestamp, x, y, and z acceleration
        every_ms: Target sampling interval in milliseconds (e.g., 20 for 50 Hz)
        start_timestamp: Start time in seconds (default: minimum timestamp in data)
        end_timestamp: End time in seconds (default: maximum timestamp in data)
        timestamp_col: Name of timestamp column (default: TIMESTAMP_COL)
        x_col: Name of X-axis acceleration column (default: X_COL)
        y_col: Name of Y-axis acceleration column (default: Y_COL)
        z_col: Name of Z-axis acceleration column (default: Z_COL)
        acc_g_factor: Scaling factor to convert to g-force units (default: 1.0)
    
    Returns:
        DataFrame with uniformly sampled accelerometer data at the specified interval
    
    Example:
        >>> # Resample to 50 Hz (20 ms intervals)
        >>> resampled = resample_accelerometer_data(raw_accel, every_ms=20)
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
    Synchronize accelerometer and PSG data to their overlapping time range.
    
    This function identifies the common time window between accelerometer and PSG
    recordings and trims both datasets to this shared range. The accelerometer
    timestamps are aligned to PSG epoch boundaries (typically 30-second intervals).
    
    Args:
        accelerometer_data: DataFrame containing accelerometer recordings
        psg_data: DataFrame containing PSG sleep stage data
        timestamp_col: Name of timestamp column in both DataFrames (default: TIMESTAMP_COL)
    
    Returns:
        Tuple of (trimmed_accelerometer_data, trimmed_psg_data) covering the same time range
    
    Note:
        Both input DataFrames are sorted by timestamp before trimming.
        Accelerometer start/end times are rounded to nearest PSG epoch boundary.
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
    Identify and mask PSG epochs with insufficient accelerometer coverage.
    
    This function flags PSG epochs where the accelerometer has too few samples,
    which typically indicates missing data, device removal, or recording gaps.
    Epochs with insufficient data are masked, along with a buffer window around them.
    
    Args:
        accelerometer_data: DataFrame containing accelerometer recordings
        psg_data: DataFrame containing PSG sleep stage data (will be modified)
        timestamp_col: Name of timestamp column (default: TIMESTAMP_COL)
        psg_dt: Duration of each PSG epoch in seconds (default: PSG_DT = 30)
        minimum_accel_samples_per_psg: Minimum required accelerometer samples per PSG epoch
                                       (default: MINIMUM_ACCEL_SAMPLES_PER_PSG)
        psg_col: Column name for PSG stage data (default: PSG_COL)
        mask_value: Value to assign to masked epochs (default: -2)
        extra_mask_minutes: Minutes before/after insufficient data to also mask (default: 1.5)
    
    Returns:
        PSG DataFrame with masked epochs marked with mask_value
    
    Note:
        This function assumes data has been aligned and trimmed. The PSG DataFrame is modified in-place.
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
    Compute binary activity indicator from accelerometer magnitude.
    
    This function calculates the L2 norm of the accelerometer vector, normalizes it,
    squares it, and applies a threshold to create a binary activity indicator.
    Values above the threshold indicate movement/activity.
    
    Args:
        accelerometer_data: DataFrame with X_COL, Y_COL, Z_COL acceleration columns
        threshold: Threshold value for binary classification (default: 50.0)
    
    Returns:
        Binary array where 1 indicates activity above threshold, 0 otherwise
    
    Note:
        The norm is z-score normalized before squaring and thresholding.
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
    Calculate the L2 norm (magnitude) of 3-axis accelerometer data.
    
    Computes sqrt(x² + y² + z²) for each time point, representing the
    total acceleration magnitude regardless of device orientation.
    
    Args:
        accelerometer_data: DataFrame with acceleration columns
        x_col: Name of X-axis column (default: X_COL)
        y_col: Name of Y-axis column (default: Y_COL)
        z_col: Name of Z-axis column (default: Z_COL)
    
    Returns:
        Series containing the L2 norm at each time point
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
    Calculate jerk (rate of change of acceleration) from accelerometer data.
    
    Jerk is the first derivative of acceleration and represents the rate of change
    in movement. It's useful for detecting sudden movements or transitions between
    activity states.
    
    Args:
        accelerometer_data: DataFrame with acceleration columns
        x_col: Name of X-axis column (default: X_COL)
        y_col: Name of Y-axis column (default: Y_COL)
        z_col: Name of Z-axis column (default: Z_COL)
    
    Returns:
        Series containing the L2 norm of jerk vector at each time point
    
    Note:
        Missing values at the first time point are filled with 0.
        Derivative is not normalized by time interval; assumes uniform sampling.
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
    Compute the spectrogram of a time-series signal using Short-Time Fourier Transform.
    
    This function calculates frequency content over time by applying STFT to
    overlapping windows of the input signal. Commonly used to extract heart rate
    and breathing rate from accelerometer jerk signals.
    
    Args:
        data: 1D array of signal values (e.g., jerk magnitude)
        data_sampling_frequency: Sampling rate of the data in Hz
        samples_per_segment: Number of samples per FFT window (higher = better frequency resolution)
        samples_overlap: Number of overlapping samples between windows (higher = better time resolution)
        window: Window function to apply (default: "hann")
        return_onesided: Return only positive frequencies for real signals (default: True)
        mode: Type of spectrogram - "magnitude", "psd", etc. (default: "magnitude")
        scaling: Scaling mode - "density" or "spectrum" (default: "density")
    
    Returns:
        Tuple of (frequencies, times, spectrogram_values):
        - frequencies: 1D array of frequency bins (Hz)
        - times: 1D array of time points (seconds)
        - spectrogram_values: 2D array of power/magnitude values (frequencies × times)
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
    Normalize spectrogram values to [0, 1] range.
    
    Rescales spectrogram by dividing by the maximum value along the specified axis.
    This normalization makes it easier to identify peaks and compare spectrograms
    with different absolute power levels.
    
    Args:
        Sxx: Spectrogram array to rescale
        axis: Axis along which to find maximum (default: 0 = frequency axis)
        epsilon: Small value to prevent division by zero (default: 1e-12)
    
    Returns:
        Rescaled spectrogram with values in [0, 1] range
    """
    return Sxx / np.maximum(Sxx.max(axis=axis, keepdims=True), epsilon)


def find_spectrogram_peaks(
    power_spectrum: np.ndarray,
    n_timepoints: int,
    prominence_threshold: float = 0.2,
) -> np.ndarray:
    """
    Identify dominant frequency peaks at each time point in a spectrogram.
    
    For each time point, this function finds the most prominent frequency peak
    in the power spectrum. This is used to extract instantaneous heart rate or
    breathing rate from accelerometer spectrograms.
    
    Args:
        power_spectrum: 2D array of power values (frequencies × time)
        n_timepoints: Number of time points in the spectrogram
        prominence_threshold: Minimum peak prominence for detection (default: 0.2)
    
    Returns:
        1D array of peak frequency indices for each time point (length = n_timepoints)
    
    Note:
        If no peak is found at a time point, the index is set to 0.
    """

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
    Compute rolling standard deviation of heart rate and breathing rate.
    
    This function calculates the variability in HR and BR over a sliding time window,
    which can be used as features for sleep/wake classification. Higher variability
    may indicate wakefulness or transitions between sleep stages.
    
    Args:
        HR: Array of heart rate values (beats per minute)
        BR: Array of breathing rate values (breaths per minute)
        window_minutes: Duration of rolling window in minutes (default: 5.0)
        seconds_per_window: Time resolution of HR/BR samples in seconds (default: 30.0)
    
    Returns:
        Dictionary with keys 'HR_std' and 'BR_std', each containing an array of
        standard deviation values computed over the rolling window
    
    Example:
        >>> std_features = calculate_motion_std(heart_rate, breathing_rate)
        >>> hr_variability = std_features['HR_std']
    """
    window_idx = int(window_minutes * 60 / seconds_per_window)
    BR_std = np.array(
        [np.std(BR[max(0, i - window_idx) : i + window_idx]) for i in range(len(BR))]
    )
    HR_std = np.array(
        [np.std(HR[max(0, i - window_idx) : i + window_idx]) for i in range(len(HR))]
    )
    return {"HR_std": HR_std, "BR_std": BR_std}
