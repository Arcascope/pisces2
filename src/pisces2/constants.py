import logging

LOG_LEVEL = logging.INFO
TIMESTAMP_COL = "TIMESTAMP"  # The name of the timestamp column in the data files
X_COL = "ACC_X"  # The name of the X-axis accelerometer column
Y_COL = "ACC_Y"  # The name of the Y-axis accelerometer column
Z_COL = "ACC_Z"  # The name of the Z-axis accelerometer column
DELTA_T_COL = "DELTA_T"  # The name of the delta time column in the data files
ACC_G_FACTOR = (
    1 / 64
)  # The factor to convert accelerometer data to g's, assuming 64Hz sampling rate
PSG_DT = 30  # seconds
ACC_HZ = 50  # Hz, the expected sampling frequency of the accelerometer data
MINIMUM_ACCEL_SAMPLES_PER_PSG = (
    ACC_HZ * PSG_DT * 0.75
)  # Minimum number of accelerometer samples per PSG file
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

PSG_CLASS_TO_NAME = {
    PSG_MASK: "Mask",
    0: "Wake",
    1: "Light",  # N1 and N2 are combined into Light
    2: "Deep",   # N3 is considered Deep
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
    5: 3,  # REM
}
PSG_STAGING_LEGEND = {
    "Mask": PSG_MASK,
    "Wake": 0,
    "Light": 1,
    "Deep": 2,
    "REM": 3,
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
    5: 3,  # REM
}
SLEEP_CLASS_LABEL = 0  # The class label for sleep in the dataset
WAKE_CLASS_LABEL = 1  # The class label for wake in the dataset
EXCLUDED_SUBJECTS_DREAMT = [
    f"S0{num:02d}" for num in range(1, 100)
] # For testing purposes
EXCLUDED_SUBJECTS_WALCH = [
    "7749105", "8258170", "5383425"
]
