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
