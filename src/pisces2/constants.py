import logging
from typing import List

SET_NAMES_PRETTY = {
    "walch_et_al": "Healthy",
    "hf_cleaned": "Clinical",
    "dreamt": "DREAMT",
    "hybrid_motion": "Hybrid",
    "chop": "CHOP",
    "buzz_walch_et_al": "Simulated Noise",
    "hf_cleaned+walch_et_al": "Healthy+Clinical",
    # "hf_cleaned+walch_et_al": "Clinical+Healthy",
    "walch_et_al+hf_cleaned": "Clinical+Healthy"
}

DEFAULT_FEATURES = "frequency_sum,heart_rate"

LOG_LEVEL = logging.INFO
TIMESTAMP_COL = "TIMESTAMP"  # The name of the timestamp column in the data files
X_COL = "ACC_X"  # The name of the X-axis accelerometer column
Y_COL = "ACC_Y"  # The name of the Y-axis accelerometer column
Z_COL = "ACC_Z"  # The name of the Z-axis accelerometer column
DELTA_T_COL = "DELTA_T"  # The name of the delta time column in the data files
MAX_INPUT_LEN = 2048
WALCH_ACC_G_FACTOR = 1.0
DREAMT_ACC_G_FACTOR = (
    1.0 / 64.0
)  # The factor to convert accelerometer data to g's, assuming 64Hz sampling rate
PSG_DT = 30  # seconds
ACC_HZ = 50  # Hz, the expected sampling frequency of the accelerometer data
END_HZ = 32
MINIMUM_ACCEL_SAMPLES_PER_PSG = END_HZ
# FRACTION_OF_PSG = 0.75  # Fraction of PSG data to consider for accelerometer data
# MINIMUM_ACCEL_SAMPLES_PER_PSG = (
#     ACC_HZ * PSG_DT * FRACTION_OF_PSG
# )  # Minimum number of accelerometer samples per PSG file
PSG_MASK = -1  # Mask value for PSG data, used to indicate missing or invalid data
PSG_COL = "PSG"  # The name of the PSG column in the data files
PSG_MAPPING_DREAMT = {
    "Missing": PSG_MASK,
    "P": 0,
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "R": 5,
}
PSG_STAGING_LEGEND = {
    "Mask": PSG_MASK,
    "Wake": 0,
    "Light": 1,
    "Deep": 2,
    "REM": 3,
}

# Use this to normalize the labels to the "old" format
# Wake-N1-N2-N3-(N4)-REM
# N4 is no longer scored, so some newer PSG has class 4 as REM.
PSG_MAPPING_NO_N4 = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Wake
    1: 1,  # Light
    2: 2,  # Light
    3: 3,  # Deep
    4: 5,  # REM
}

PSG_CLASS_TO_NAME = {
    PSG_MASK: "Mask",
    0: "Wake",
    1: "Light",  # N1 and N2 are combined into Light
    2: "Deep",  # N3 is considered Deep
    3: "REM",
}

WALCH_PSG_LABELS = {
    "Mask": -1,
    "Wake": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "N4": 4,  # nb: this is no longer accepted, rescore as N3/Deep
    "REM": 5,
}

PSG_MAPPING_WLDR = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Wake
    1: 1,  # N1 => Light
    2: 1,  # N2 => Light
    3: 2,  # N3 => Deep
    4: 2,  # N4 => Deep
    5: 3,  # REM
}

PSG_MAPPING_WNR = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Wake
    1: 1,  # N1 => Non-rem
    2: 1,  # N2 => Non-rem
    3: 1,  # N3 => Non-rem
    4: 1,  # N4 => Non-rem
    5: 2,  # REM
}

PSG_MAPPING_WS = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Wake
    1: 1,  # Sleep
    2: 1,  # Sleep
    3: 1,  # Sleep
    4: 1,  # Sleep
    5: 1,  # Sleep
}
SLEEP_CLASS_LABEL = 1  # The class label for sleep in the dataset
WAKE_CLASS_LABEL = 0  # The class label for wake in the dataset

MINUTES_TO_SECONDS = 60

WAKE_TO_SLEEP_PENALTY = 5.0  # Penalty for misclassifying wake as sleep


def get_class_names(n_classes: int) -> List[str]:
    """Get class names based on number of classes."""
    if n_classes == 2:
        return ["Wake", "Sleep"]
    elif n_classes == 3:
        return ["Wake", "Non-REM", "REM"]
    elif n_classes == 4:
        return ["Wake", "Light", "Deep", "REM"]
    else:
        raise ValueError(f"Unsupported number of classes: {n_classes}")
