import os
import numpy as np
import pandas as pd
import polars as pl
from scipy import signal
import matplotlib.pyplot as plt
import pisces2.data_sets as pds
from pisces2.plotting import plot_accelerometer_data_summary
from pisces2.constants import TIMESTAMP_COL, X_COL, Y_COL, Z_COL, DELTA_T_COL

data_location = "../data/walch_et_al"

datasets_location = "../data"
dataset_name = "walch_et_al"
resampling_frequency = 50  # Hz
seconds_per_window = 30
overlap_seconds = 15
nperseg = int(seconds_per_window * resampling_frequency)
noverlap = int(overlap_seconds * resampling_frequency)

sets = pds.DataSetObject.find_data_sets(datasets_location, try_parse=False)
walch_data = sets[dataset_name]
walch_data.parse_data()

accelerometer_data = walch_data.get_feature_data("accelerometer", walch_data.ids[0])
accelerometer_data = accelerometer_data.rename(
    {"column_1": TIMESTAMP_COL, "column_2": X_COL, "column_3": Y_COL, "column_4": Z_COL}
)


def get_subject_data(subject_id):
    accelerometer_data = walch_data.get_feature_data("accelerometer", subject_id)
    accelerometer_data = accelerometer_data.rename(
        {
            "column_1": TIMESTAMP_COL,
            "column_2": X_COL,
            "column_3": Y_COL,
            "column_4": Z_COL,
        }
    )
    return accelerometer_data


for subject_id in walch_data.ids:
    print(f"Processing subject {subject_id}...")
    raw_accelerometer_data = get_subject_data(subject_id)

    # Make data start at 0
    raw_accelerometer_data = raw_accelerometer_data.with_columns(
        (pl.col(TIMESTAMP_COL) - pl.col(TIMESTAMP_COL).min()).alias(TIMESTAMP_COL)
    )

    accelerometer_data_delta_t = raw_accelerometer_data.select(
        pl.col(TIMESTAMP_COL), pl.col(TIMESTAMP_COL).diff().alias(DELTA_T_COL)
    )

    resampled_accelerometer_data = pds.resample_acc(
        raw_accelerometer_data,
        every_ms=int(1000 * 1 / resampling_frequency),
        acc_g_factor=1.0,
    )

    resampled_accelerometer_data_delta_t = resampled_accelerometer_data.select(
        pl.col(TIMESTAMP_COL), pl.col(TIMESTAMP_COL).diff().alias(DELTA_T_COL)
    )

    norm = pds.calculate_norm(resampled_accelerometer_data)
    jerk = pds.calculate_jerk(resampled_accelerometer_data)

    freq_norm, t_norm, Sxx_norm = pds.calculate_spectrogram(
        norm,
        data_sampling_frequency=resampling_frequency,
        samples_per_segment=nperseg,
        samples_overlap=noverlap,
    )

    freq_jerk, t_jerk, Sxx_jerk = pds.calculate_spectrogram(
        jerk,
        data_sampling_frequency=resampling_frequency,
        samples_per_segment=nperseg,
        samples_overlap=noverlap,
    )

    if not os.path.exists(f"../figures/{dataset_name}"):
        os.makedirs(f"../figures/{dataset_name}")

    plot_accelerometer_data_summary(
        raw_accelerometer_data,
        accelerometer_data_delta_t,
        resampled_accelerometer_data,
        resampled_accelerometer_data_delta_t,
        norm,
        jerk,
        freq_norm,
        t_norm,
        Sxx_norm,
        freq_jerk,
        t_jerk,
        Sxx_jerk,
        save_fig=True,
        show_fig=False,
        fig_name=f"../figures/{dataset_name}/accelerometer_data_{dataset_name}_plot_{subject_id}.png",
    )
