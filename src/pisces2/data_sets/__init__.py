"""
Pisces2 data_sets module 

This module provides functionality for:
- Loading and managing multi-feature datasets (accelerometer, PSG, etc.)
- Preprocessing accelerometer and PSG data
- Extracting motion features for sleep/wake classification
- Data resampling, alignment, and masking utilities
"""

# Export constants from pisces2.constants
from pisces2.constants import (
    LOG_LEVEL,
    TIMESTAMP_COL,
    X_COL,
    Y_COL,
    Z_COL,
    PSG_DT,
    ACC_HZ,
    END_HZ,
    MINIMUM_ACCEL_SAMPLES_PER_PSG,
    PSG_MASK,
    PSG_COL,
    PSG_MAPPING_DREAMT,
    PSG_MAPPING_NO_N4,
    PSG_MAPPING_WLDR,
    PSG_MAPPING_WNR,
    PSG_MAPPING_WS,
    SLEEP_CLASS_LABEL,
    WAKE_CLASS_LABEL,
)

# Export DataSetObject
from pisces2.data_sets.data_set_object import DataSetObject

# Export data loading functions
from pisces2.data_sets.data_loading import (
    determine_header_rows_and_delimiter,
    load_weaver,
    get_subject_data,
)

# Export data processing functions
from pisces2.data_sets.data_processing import (
    check_duplicate_timestamps,
    psg_map,
    psg_to_sleep_wake,
    resample_accelerometer_data,
    resample_psg_data,
    align_trim,
    mask_data,
    align_labels,
    calculate_binary_activity,
    calculate_norm,
    calculate_jerk,
    calculate_spectrogram,
    rescale_spectrogram,
    find_spectrogram_peaks,
    smooth_spectrogram_peaks,
    calculate_motion_std,
)

# Export motion extraction
from pisces2.data_sets.motion_extraction import (
    MotionExtraction,
    extract_motion,
    compute_motion_rates,
)

# This is for defining what is available when importing * from this module
__all__ = [
    # Constants (re-exported from constants.py which gets them from pisces2.constants)
    "LOG_LEVEL",
    "TIMESTAMP_COL",
    "X_COL",
    "Y_COL",
    "Z_COL",
    "PSG_DT",
    "ACC_HZ",
    "END_HZ",
    "MINIMUM_ACCEL_SAMPLES_PER_PSG",
    "PSG_MASK",
    "PSG_COL",
    "PSG_MAPPING_DREAMT",
    "PSG_MAPPING_NO_N4",
    "PSG_MAPPING_WLDR",
    "PSG_MAPPING_WNR",
    "PSG_MAPPING_WS",
    "SLEEP_CLASS_LABEL",
    "WAKE_CLASS_LABEL",
    # DataSetObject
    "DataSetObject",
    # Data loading
    "determine_header_rows_and_delimiter",
    "load_weaver",
    "get_subject_data",
    # Preprocessing
    "check_duplicate_timestamps",
    "psg_map",
    "psg_to_sleep_wake",
    "resample_accelerometer_data",
    "resample_psg_data",
    "align_trim",
    "mask_data",
    "align_labels",
    # Utilities
    "calculate_binary_activity",
    "calculate_norm",
    "calculate_jerk",
    "calculate_spectrogram",
    "rescale_spectrogram",
    "find_spectrogram_peaks",
    "smooth_spectrogram_peaks",
    "calculate_motion_std",
    # Motion extraction
    "MotionExtraction",
    "extract_motion",
    "compute_motion_rates",
]
