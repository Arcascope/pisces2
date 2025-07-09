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

PSG_MAPPING_WLDR = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Wake
    1: 1,  # N1 => Light
    2: 1,  # N2 => Light
    3: 2,  # N3 => Deep
    5: 4,  # REM
}
PSG_TO_WLDR_DREAMT = {
    PSG_MASK: PSG_MASK,
    0: 0,  # Sleep
    1: 1,  # Light sleep
    2: 1,  # Light sleep
    3: 2,  # Deep sleep
    4: 3,  # REM sleep
}
SLEEP_CLASS_LABEL = 0  # The class label for sleep in the dataset
WAKE_CLASS_LABEL = 1  # The class label for wake in the dataset
