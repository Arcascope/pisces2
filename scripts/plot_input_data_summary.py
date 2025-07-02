import os
import numpy as np
import pandas as pd
import polars as pl
from scipy import signal
import matplotlib.pyplot as plt
import pisces2.data_sets as pds
from pisces2.plotting import plot_accelerometer_data_summary
from pisces2.constants import TIMESTAMP_COL, X_COL, Y_COL, Z_COL, DELTA_T_COL, PSG_COL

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
    psg_data = walch_data.get_feature_data("psg", subject_id)
    psg_data = psg_data.rename({"column_1": TIMESTAMP_COL, "column_2": PSG_COL})

    return accelerometer_data, psg_data


for subject_id in walch_data.ids:
    subject_id = "1360686"
    print(f"Processing subject {subject_id}...")
    raw_accelerometer_data, raw_psg_data = get_subject_data(subject_id)

    accelerometer_data_delta_t = raw_accelerometer_data.select(
        pl.col(TIMESTAMP_COL), pl.col(TIMESTAMP_COL).diff().alias(DELTA_T_COL)
    )

    raw_psg_data_delta_t = raw_psg_data.select(
        pl.col(TIMESTAMP_COL), pl.col(TIMESTAMP_COL).diff().alias(DELTA_T_COL)
    )

    trimmed_accelerometer_data, trimmed_psg_data = pds.align_trim(
        raw_accelerometer_data,
        raw_psg_data,
    )

    # Resample accelerometer data to a range that matches the PSG data
    start_resampling = trimmed_psg_data[TIMESTAMP_COL].min()
    end_resampling = trimmed_psg_data[TIMESTAMP_COL].max()

    resampled_accelerometer_data = pds.resample_accelerometer_data(
        trimmed_accelerometer_data,
        every_ms=int(1000 * 1 / resampling_frequency),
        acc_g_factor=1.0,
        start_timestamp=start_resampling,
        end_timestamp=end_resampling,
    )

    resampled_accelerometer_data_delta_t = resampled_accelerometer_data.select(
        pl.col(TIMESTAMP_COL), pl.col(TIMESTAMP_COL).diff().alias(DELTA_T_COL)
    )

    masked_psg_data = pds.mask_data(
        raw_accelerometer_data,
        trimmed_psg_data,
    )

    sleep_wake_psg_data = pds.psg_to_sleep_wake(
        masked_psg_data,
    )

    sleep_wake_psg_data_delta_t = sleep_wake_psg_data.select(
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
    t_norm = t_norm + start_resampling  # Adjust time to start at the same time as PSG

    freq_jerk, t_jerk, Sxx_jerk = pds.calculate_spectrogram(
        jerk,
        data_sampling_frequency=resampling_frequency,
        samples_per_segment=nperseg,
        samples_overlap=noverlap,
    )
    t_jerk = t_jerk + start_resampling  # Adjust time to start at the same time as PSG

    if not os.path.exists(f"../figures/{dataset_name}"):
        os.makedirs(f"../figures/{dataset_name}")

    plot_accelerometer_data_summary(
        raw_accelerometer_data,
        accelerometer_data_delta_t,
        resampled_accelerometer_data,
        resampled_accelerometer_data_delta_t,
        raw_psg_data,
        raw_psg_data_delta_t,
        sleep_wake_psg_data,
        sleep_wake_psg_data_delta_t,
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
    break