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
    # Positions from enumerate() are positional, but after align_trim the PSG
    # index labels may not start at 0, so mask by position (iloc), not label.
    psg_col_idx = psg_data.columns.get_loc(psg_col)
    extra_mask_idx = int(extra_mask_minutes * 60 // psg_dt)
    for tidx, psg_time in enumerate(psg_data[timestamp_col]):
        accel_window = accelerometer_data[
            (accelerometer_data[timestamp_col] >= psg_time)
            & (accelerometer_data[timestamp_col] < psg_time + psg_dt)
        ]
        if len(accel_window) < minimum_accel_samples_per_psg:
            start = max(0, tidx - extra_mask_idx)
            end = min(len(psg_data) - 1, tidx + extra_mask_idx)
            psg_data.iloc[start : end + 1, psg_col_idx] = mask_value
            masks_added += 1
    return psg_data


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