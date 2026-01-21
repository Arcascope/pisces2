"""Motion extraction functionality for sleep/wake classification."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage
import senpy

from pisces2.constants import (
    TIMESTAMP_COL,
    X_COL,
    Y_COL,
    Z_COL,
    PSG_COL,
    PSG_MASK,
    SLEEP_CLASS_LABEL,
    PSG_MAPPING_WNR,
    PSG_MAPPING_WLDR,
)
from .data_processing import (
    align_trim,
    resample_accelerometer_data,
    mask_data,
    psg_to_sleep_wake,
    psg_map,
    align_labels,
    calculate_jerk,
    calculate_spectrogram,
    rescale_spectrogram,
    find_spectrogram_peaks,
    smooth_spectrogram_peaks,
)


@dataclass
class MotionExtraction:
    """
    Container for motion-based sleep/wake classification features and labels.
    
    This dataclass holds the results of motion feature extraction from accelerometer
    and PSG data, including the computed features, aligned labels, and intermediate
    processing results.
    
    Attributes:
        features: 2D array of extracted features (n_epochs × n_features)
                 Typically includes frequency_sum and heart_rate
        labels: 1D array of sleep stage labels aligned with features (n_epochs)
        feature_time: 1D array of timestamps for each feature epoch (seconds)
        psg_df: DataFrame containing processed PSG labels with timestamps
        accel_df: DataFrame containing resampled accelerometer data
        jerk_spectrogram: Optional 2D array of jerk spectrogram (frequencies × time)
                         Only populated if return_specgram=True in extract_motion()
    
    Example:
        >>> result = extract_motion(accel_data, psg_data)
        >>> X_train = result.features
        >>> y_train = result.labels
    """
    features: np.ndarray
    labels: np.ndarray
    feature_time: np.ndarray
    psg_df: pd.DataFrame
    accel_df: pd.DataFrame
    jerk_spectrogram: np.ndarray | None = None


def compute_motion_rates(
    accelerometer_data: pd.DataFrame,
    data_sampling_frequency: float,
    nfft: int = None,
    noverlap: int = None,
    seconds_per_fft_window: float = 30.0,
    seconds_per_overlap: float = 15.0,
    freq_sum_smoothing: float = 1.0,
    spectrogram_smoothing: list[float, float] = (1.0, 2.0),
    breathing_range=(9 / 60, 25 / 60),  # Hz
    hr_range=(30 / 60, 120 / 60),  # Hz
    hr_max_change_per_second_smoothing=15,
    br_max_change_per_second_smoothing=7.5,
    smooth_HR_spectrogram: bool = True,
    smooth_BR_spectrogram: bool = False,
    x_col=X_COL,
    y_col=Y_COL,
    z_col=Z_COL,
) -> senpy.MotionFeatures:
    """
    Extract heart rate, breathing rate, and frequency sum from accelerometer data.
    
    This function computes a spectrogram from accelerometer jerk and extracts
    physiological features (heart rate and breathing rate) by identifying dominant
    frequencies in specific ranges. These features are useful for sleep/wake classification.
    
    The process:
    1. Calculate jerk (derivative of acceleration)
    2. Compute spectrogram using Short-Time Fourier Transform
    3. Extract dominant peaks in HR and BR frequency ranges
    4. Smooth extracted rates to remove artifacts
    5. Compute frequency sum as an overall motion indicator
    
    Args:
        accelerometer_data: DataFrame with resampled accelerometer data
        data_sampling_frequency: Sampling rate in Hz (e.g., 50.0)
        nfft: FFT window size in samples (default: auto-calculated from seconds_per_fft_window)
        noverlap: Number of overlapping samples between windows (default: auto-calculated)
        seconds_per_fft_window: Duration of each FFT window in seconds (default: 30.0)
        seconds_per_overlap: Overlap duration in seconds (default: 15.0)
        freq_sum_smoothing: Smoothing parameter for frequency sum (default: 1.0)
        spectrogram_smoothing: (freq_sigma, time_sigma) for Gaussian smoothing (default: (1.0, 2.0))
        breathing_range: Min/max breathing rate in Hz, not BPM (default: (0.15, 0.42) = 9-25 breaths/min)
        hr_range: Min/max heart rate in Hz, not BPM (default: (0.5, 2.0) = 30-120 beats/min)
        hr_max_change_per_second_smoothing: Max HR change per second in BPM for smoothing (default: 15)
        br_max_change_per_second_smoothing: Max BR change per second in BPM for smoothing (default: 7.5)
        smooth_HR_spectrogram: Apply Gaussian smoothing to HR spectrogram (default: True)
        smooth_BR_spectrogram: Apply Gaussian smoothing to BR spectrogram (default: False)
        x_col: Column name for X-axis acceleration (default: X_COL)
        y_col: Column name for Y-axis acceleration (default: Y_COL)
        z_col: Column name for Z-axis acceleration (default: Z_COL)
    
    Returns:
        MotionFeatures object with attributes:
        - heart_rate: Smoothed heart rate in BPM (1D array)
        - breathing_rate: Smoothed breathing rate in BPM (1D array)
        - frequency_sum: Sum of all frequencies, motion indicator (1D array)
        - spectrogram: SpectrogramResult with frequencies, times, and power spectrum
    
    Note:
        Heart rate and breathing rate are returned in beats/breaths per minute,
        while the input ranges are in Hz.
    """

    samples_per_segment = (
        nfft
        if nfft is not None
        else int(seconds_per_fft_window * data_sampling_frequency)
    )
    samples_overlap: int = (
        noverlap
        if noverlap is not None
        else int(seconds_per_overlap * data_sampling_frequency)
    )

    time_resolution = (
        nfft / data_sampling_frequency if nfft is not None else seconds_per_fft_window
    )
    # try:
    #     jerk = spa.compute_jerk(
    #         timestamps=accelerometer_data[TIMESTAMP_COL].to_numpy(),
    #         x=accelerometer_data[x_col].to_numpy(),
    #         y=accelerometer_data[y_col].to_numpy(),
    #         z=accelerometer_data[z_col].to_numpy(),
    #     )
    #     features = spa.compute_motion_features(
    #         jerk_signal=jerk,
    #         fs=data_sampling_frequency,
    #         window_size=samples_per_segment,
    #         overlap=samples_overlap,
    #         breathing_rate_min_hz=breathing_range[0],
    #         breathing_rate_max_hz=breathing_range[1],
    #         heart_rate_min_hz=hr_range[0],
    #         heart_rate_max_hz=hr_range[1],
    #         smooth_br_spectrogram=smooth_BR_spectrogram,
    #         smooth_hr_spectrogram=smooth_HR_spectrogram,
    #         spectrogram_smoothing_freq=spectrogram_smoothing[0],
    #         spectrogram_smoothing_time=spectrogram_smoothing[1],
    #         hr_max_change_per_sec=hr_max_change_per_second_smoothing,
    #         br_max_change_per_sec=br_max_change_per_second_smoothing,
    #         time_resolution=time_resolution,
    #     )
    #     return features_dict
    # except Exception as e:
    #     # print("Error computing motion features with senpy:", e)
    #     raise e

    # without the use of senpy:
    jerk = calculate_jerk(
        accelerometer_data,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
    )

    f_full, t_spec, Sxx_full = calculate_spectrogram(
        jerk,
        data_sampling_frequency=data_sampling_frequency,
        samples_per_segment=samples_per_segment,
        samples_overlap=samples_overlap,
    )
    print(
        f"NFFT: {samples_per_segment} OVERLAP: {samples_overlap} DT: {t_spec[1] - t_spec[0]}"
    )
    p_full = Sxx_full

    freq_sum = np.sum(Sxx_full, axis=0)
    freq_sum -= np.median(freq_sum)
    freq_sum[freq_sum < 0] = 0  # Ensure non-negative
    freq_sum[freq_sum < np.percentile(freq_sum, 10)] = 0  # Remove low values

    breathing_mask = (f_full >= breathing_range[0]) & (f_full <= breathing_range[1])
    hr_mask = (f_full >= hr_range[0]) & (f_full <= hr_range[1])

    # Process heart rate
    f_hr = f_full[hr_mask]
    Sxx_hr = Sxx_full[hr_mask, :]
    p_hr = rescale_spectrogram(Sxx_hr)
    if smooth_HR_spectrogram:
        p_hr = ndimage.gaussian_filter(p_hr, sigma=spectrogram_smoothing)

    HR_prominence_threshold = (p_hr.max() - p_hr.min()) * 0.1
    HR_idx = find_spectrogram_peaks(
        p_hr, len(t_spec), prominence_threshold=HR_prominence_threshold
    )
    HR = 60 * f_hr[HR_idx]
    HR_smooth = smooth_spectrogram_peaks(
        HR,
        max_change_per_sec=hr_max_change_per_second_smoothing,
        sampling_rate=1 / time_resolution,
    )

    # Process breathing rate
    f_breathing = f_full[breathing_mask]
    Sxx_breathing = Sxx_full[breathing_mask, :]
    p_breathing = rescale_spectrogram(Sxx_breathing)
    if smooth_BR_spectrogram:
        p_breathing = ndimage.gaussian_filter(p_breathing, sigma=spectrogram_smoothing)

    BR_prominence_threshold = (p_breathing.max() - p_breathing.min()) * 0.1
    BR_idx = find_spectrogram_peaks(
        p_breathing, len(t_spec), prominence_threshold=BR_prominence_threshold
    )
    BR = 60 * f_breathing[BR_idx]
    BR_smooth = smooth_spectrogram_peaks(
        BR,
        max_change_per_sec=br_max_change_per_second_smoothing,
        sampling_rate=1 / time_resolution,
    )
    return senpy.MotionFeatures(
        breathing_rate=BR_smooth,
        heart_rate=HR_smooth,
        frequency_sum=freq_sum,
        breathing_rate_std=None,
        heart_rate_std=None,
        spectrogram=senpy.SpectrogramResult(
            frequencies=f_full,
            times=t_spec,
            Sxx=p_full,
        ),
    )


def extract_motion(
    raw_accelerometer_data: pd.DataFrame,
    raw_psg_data: pd.DataFrame,
    acc_g_factor: float = 1.0,
    mask_psg: bool = True,
    resampling_frequency: float = 50.0,
    seconds_per_window: float = 30,
    nfft: Optional[int] = None,
    noverlap: Optional[int] = None,
    sleep_class_label: int = SLEEP_CLASS_LABEL,
    num_classes: int = 2,
    return_specgram: bool = False,
) -> MotionExtraction:
    """
    Complete pipeline for extracting motion-based features and labels from accelerometer and PSG data.
    
    This is the main entry point for sleep/wake classification feature extraction. It handles
    the full processing pipeline:
    1. Align and trim accelerometer and PSG data to overlapping time range
    2. Resample accelerometer to uniform sampling rate
    3. Mask PSG epochs with insufficient accelerometer data
    4. Map PSG stages to classification labels (2, 3, or 4 classes)
    5. Compute motion features (heart rate, breathing rate, frequency sum)
    6. Align feature time points with PSG labels
    
    Args:
        raw_accelerometer_data: DataFrame with columns [timestamp, x, y, z]
        raw_psg_data: DataFrame with columns [timestamp, psg_stage]
        acc_g_factor: Scaling factor to convert accelerometer to g-force (default: 1.0)
        mask_psg: Whether to mask PSG epochs with insufficient accel data (default: True)
        resampling_frequency: Target accelerometer sampling rate in Hz (default: 50.0)
        seconds_per_window: Duration of feature extraction windows (default: 30)
        nfft: FFT window size in samples (default: auto-calculated)
        noverlap: FFT overlap in samples (default: auto-calculated)
        sleep_class_label: Integer label for sleep class in binary classification (default: SLEEP_CLASS_LABEL)
        num_classes: Number of classification classes (default: 2)
                    - 2: Wake/Sleep
                    - 3: Wake/Non-REM/REM  
                    - 4: Wake/Light/Deep/REM
        return_specgram: Include full jerk spectrogram in results (default: False)
    
    Returns:
        MotionExtraction object containing:
        - features: 2D array of motion features (n_epochs × n_features)
        - labels: 1D array of sleep stage labels (n_epochs)
        - feature_time: 1D array of timestamps for each epoch
        - psg_df: Processed PSG DataFrame
        - accel_df: Resampled accelerometer DataFrame
        - jerk_spectrogram: Full spectrogram if return_specgram=True, else None
    
    Raises:
        ValueError: If num_classes is not 2, 3, or 4
    
    Example:
        >>> result = extract_motion(
        ...     accelerometer_df, psg_df,
        ...     resampling_frequency=50.0,
        ...     num_classes=2
        ... )
        >>> X = result.features  # Shape: (n_epochs, 2) - [frequency_sum, heart_rate]
        >>> y = result.labels    # Shape: (n_epochs,) - binary sleep/wake labels
    
    Note:
        The last 2 PSG epochs are typically dropped due to spectrogram window alignment.
    """
    sleep_class = (
        sleep_class_label if sleep_class_label is not None else SLEEP_CLASS_LABEL
    )
    wake_class = 1 - sleep_class
    # Align, trim, and resample accelerometer and PSG data
    trimmed_accelerometer_data, trimmed_psg_data = align_trim(
        raw_accelerometer_data,
        raw_psg_data,
    )
    start_resampling = trimmed_psg_data[TIMESTAMP_COL].min()
    end_resampling = trimmed_psg_data[TIMESTAMP_COL].max()
    print(f"Resampling data from {start_resampling} to {end_resampling} seconds")
    resampled_accelerometer_data = resample_accelerometer_data(
        trimmed_accelerometer_data,
        every_ms=1000 * 1 / resampling_frequency,
        acc_g_factor=acc_g_factor,
        start_timestamp=start_resampling,
        end_timestamp=end_resampling,
    )
    trimmed_psg_data = trimmed_psg_data
    print(
        "Resampled accelerometer data time span: ",
        resampled_accelerometer_data[TIMESTAMP_COL].iloc[0],
        " to ",
        resampled_accelerometer_data[TIMESTAMP_COL].iloc[-1],
    )
    print("N points:", len(resampled_accelerometer_data))
    print(
        "N 30 second epochs:",
        len(resampled_accelerometer_data) / (30 * resampling_frequency),
    )
    # Mask PSG data and convert to class labels
    masked_psg_data = (
        mask_data(
            raw_accelerometer_data,
            trimmed_psg_data,
        )
        if mask_psg
        else trimmed_psg_data
    )

    num_class_resolved_psg: np.ndarray
    if num_classes == 2:
        # repeat the cast here, since we un-mask pre and post sleep wake above
        num_class_resolved_psg = psg_to_sleep_wake(
            masked_psg_data,
            sleep_class_label=sleep_class,
            wake_class_label=wake_class,
        )
    elif num_classes == 3:
        num_class_resolved_psg = psg_map(masked_psg_data, mapping_dict=PSG_MAPPING_WNR)
    elif num_classes == 4:
        num_class_resolved_psg = psg_map(masked_psg_data, mapping_dict=PSG_MAPPING_WLDR)
    else:
        raise ValueError(
            f"Unsupported number of classes: {num_classes}. "
            "Supported values are 2 (Sleep/Wake), 3 (Wake/Non-REM/REM), and 4 (Wake/Light/Deep/REM)."
        )

    results = compute_motion_rates(
        resampled_accelerometer_data,
        data_sampling_frequency=resampling_frequency,
        nfft=nfft,
        noverlap=noverlap,
    )
    # std_dict = calculate_motion_std(
    #     results["HR_smooth"],
    #     results["BR_smooth"],
    # )
    features = np.column_stack(
        (
            results.frequency_sum,
            results.heart_rate,
            # std_dict["HR_std"],
            # results["BR_smooth"],
            # std_dict["BR_std"],
        )
    )
    features = np.nan_to_num(features, nan=0.0)
    aligned_labels = align_labels(
        num_class_resolved_psg,
        results.spectrogram.times,
        num_classes=num_classes,
    )
    # missing last 2 PSG epochs, due to 1024 NFFT = 32 seconds, specgram skips non-full windows
    aligned_labels = aligned_labels[:-2]

    x_len = features.shape[0]
    y_len = 2 * aligned_labels.shape[0]

    print(">>>>>> X features shape:", features.shape)
    print(">>>>>> y labels shape:", aligned_labels.shape)

    return MotionExtraction(
        **{
            "features": features,
            "labels": aligned_labels,
            "feature_time": results.spectrogram.times,
            "psg_df": num_class_resolved_psg,
            "accel_df": resampled_accelerometer_data,
            "jerk_spectrogram": results.spectrogram.Sxx if return_specgram else None,
        }
    )
