import os
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
import pisces2.data_sets as pds
from pisces2.plotting import plot_accelerometer_data_summary
from pisces2.constants import TIMESTAMP_COL, DELTA_T_COL, PSG_DT

data_location = "../data/dreamt"

datasets_location = "../data"
dataset_name = "dreamt"
id_templates = "<<ID>>_whole_df.csv"
original_frequency = 64  # Hz
resampling_frequency = 50  # Hz
seconds_per_window = 30
overlap_seconds = 15
nperseg = int(seconds_per_window * resampling_frequency)
noverlap = int(overlap_seconds * resampling_frequency)

sets = pds.DataSetObject.find_data_sets(datasets_location, try_parse=False)
data = sets[dataset_name]
data.parse_data(id_templates=id_templates)

for subject_id in data.ids:
    print(f"Processing subject {subject_id}...")
    raw_accelerometer_data, raw_psg_data = pds.get_subject_data(data, subject_id)

    raw_psg_data = pds.map_psg_to_numeric_dreamt(raw_psg_data)

    accelerometer_data_delta_t = raw_accelerometer_data[[TIMESTAMP_COL]].copy()
    accelerometer_data_delta_t[DELTA_T_COL] = (
        accelerometer_data_delta_t[TIMESTAMP_COL]
        .diff()
        .fillna(1.0 / original_frequency)
    )

    raw_psg_data_delta_t = raw_psg_data[[TIMESTAMP_COL]].copy()
    raw_psg_data_delta_t[DELTA_T_COL] = (
        raw_psg_data_delta_t[TIMESTAMP_COL].diff().fillna(1.0 / original_frequency)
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
        start_timestamp=start_resampling,
        end_timestamp=end_resampling,
    )

    resampled_accelerometer_data_delta_t = resampled_accelerometer_data[
        [TIMESTAMP_COL]
    ].copy()
    resampled_accelerometer_data_delta_t[DELTA_T_COL] = (
        resampled_accelerometer_data_delta_t[TIMESTAMP_COL]
        .diff()
        .fillna(1.0 / resampling_frequency)
    )

    resampled_psg_data = pds.resample_psg_data(
        trimmed_psg_data,
        every_ms=int(1000 * 1 / resampling_frequency),
        start_timestamp=start_resampling,
        end_timestamp=end_resampling,
    )

    # NO ADDITIONAL MASKING FOR DREAMT DATA

    sleep_wake_psg_data = pds.psg_to_sleep_wake(
        resampled_psg_data,
    )

    sleep_wake_psg_data_delta_t = sleep_wake_psg_data[[TIMESTAMP_COL]].copy()
    sleep_wake_psg_data_delta_t[DELTA_T_COL] = (
        sleep_wake_psg_data_delta_t[TIMESTAMP_COL]
        .diff()
        .fillna(1.0 / resampling_frequency)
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
        original_frequency_accel=original_frequency,
        expected_frequency_accel=resampling_frequency,
        original_psg_dt=1.0 / original_frequency,
        expected_psg_dt=1.0 / resampling_frequency,
        save_fig=True,
        show_fig=False,
        fig_name=f"../figures/{dataset_name}/accelerometer_data/accelerometer_data_{dataset_name}_plot_{subject_id}.png",
    )
