import os
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
import pisces2.data_sets as pds
from pisces2.plotting import plot_accelerometer_data_summary
from pisces2.constants import (
    TIMESTAMP_COL,
    DELTA_T_COL,
    PSG_DT,
    WALCH_ACC_G_FACTOR,
    DREAMT_ACC_G_FACTOR,
)


def process_dataset(dataset_name, datasets_location="../data"):
    """
    Process a dataset and generate accelerometer data summary plots.

    Parameters:
    -----------
    dataset_name : str
        Name of the dataset to process ('dreamt' or 'walch_et_al')
    datasets_location : str
        Path to the datasets directory
    """

    # Dataset-specific configurations
    if dataset_name == "dreamt":
        id_templates = "<<ID>>_whole_df.csv"
        original_frequency = 64  # Hz
        needs_psg_mapping = True
        use_masking = False
    elif dataset_name == "walch_et_al":
        id_templates = None
        original_frequency = 50  # Hz (estimated from the script)
        needs_psg_mapping = False
        use_masking = True
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Common parameters
    resampling_frequency = 50  # Hz
    seconds_per_window = 30
    overlap_seconds = 15
    nperseg = int(seconds_per_window * resampling_frequency)
    noverlap = int(overlap_seconds * resampling_frequency)

    # Load and parse data
    sets = pds.DataSetObject.find_data_sets(datasets_location, try_parse=False)
    data = sets[dataset_name]

    if id_templates:
        data.parse_data(id_templates=id_templates)
    else:
        data.parse_data()

    # Create figures directory
    if not os.path.exists(f"../figures/{dataset_name}"):
        os.makedirs(f"../figures/{dataset_name}")

    if not os.path.exists(f"../figures/{dataset_name}/accelerometer_data"):
        os.makedirs(f"../figures/{dataset_name}/accelerometer_data")

    # Process each subject
    for subject_id in data.ids:
        print(f"Processing subject {subject_id} from {dataset_name}...")
        raw_accelerometer_data, raw_psg_data = pds.get_subject_data(data, subject_id)

        # Apply dataset-specific PSG mapping if needed
        if needs_psg_mapping:
            raw_psg_data = pds.map_psg_to_numeric_dreamt(raw_psg_data)

        # Calculate delta_t for accelerometer data
        accelerometer_data_delta_t = raw_accelerometer_data[[TIMESTAMP_COL]].copy()
        accelerometer_data_delta_t[DELTA_T_COL] = (
            accelerometer_data_delta_t[TIMESTAMP_COL]
            .diff()
            .fillna(1.0 / original_frequency)
        )

        # Calculate delta_t for PSG data
        raw_psg_data_delta_t = raw_psg_data[[TIMESTAMP_COL]].copy()
        raw_psg_data_delta_t[DELTA_T_COL] = (
            raw_psg_data_delta_t[TIMESTAMP_COL].diff().fillna(1.0 / original_frequency)
        )

        # Align and trim data
        trimmed_accelerometer_data, trimmed_psg_data = pds.align_trim(
            raw_accelerometer_data,
            raw_psg_data,
        )

        # Resample accelerometer data to a range that matches the PSG data
        start_resampling = trimmed_psg_data[TIMESTAMP_COL].min()
        end_resampling = trimmed_psg_data[TIMESTAMP_COL].max()

        # Resample accelerometer data with dataset-specific parameters
        if dataset_name == "walch_et_al":
            resampled_accelerometer_data = pds.resample_accelerometer_data(
                trimmed_accelerometer_data,
                every_ms=int(1000 * 1 / resampling_frequency),
                acc_g_factor=WALCH_ACC_G_FACTOR,
                start_timestamp=start_resampling,
                end_timestamp=end_resampling,
            )
        elif dataset_name == "dreamt":
            resampled_accelerometer_data = pds.resample_accelerometer_data(
                trimmed_accelerometer_data,
                every_ms=int(1000 * 1 / resampling_frequency),
                acc_g_factor=DREAMT_ACC_G_FACTOR,
                start_timestamp=start_resampling,
                end_timestamp=end_resampling,
            )
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        # Calculate delta_t for resampled accelerometer data
        resampled_accelerometer_data_delta_t = resampled_accelerometer_data[
            [TIMESTAMP_COL]
        ].copy()
        resampled_accelerometer_data_delta_t[DELTA_T_COL] = (
            resampled_accelerometer_data_delta_t[TIMESTAMP_COL]
            .diff()
            .fillna(1.0 / resampling_frequency)
        )

        # Apply masking if needed (Walch dataset)
        if use_masking:
            masked_psg_data = pds.mask_data(
                raw_accelerometer_data,
                trimmed_psg_data,
            )
            psg_data_for_sleep_wake = masked_psg_data
        else:
            # For DREAMT, resample PSG data
            psg_data_for_sleep_wake = pds.resample_psg_data(
                trimmed_psg_data,
                every_ms=int(1000 * 1 / resampling_frequency),
                start_timestamp=start_resampling,
                end_timestamp=end_resampling,
            )

        # Convert to sleep/wake data
        sleep_wake_psg_data = pds.psg_to_sleep_wake(psg_data_for_sleep_wake)

        # Calculate delta_t for sleep/wake data
        sleep_wake_psg_data_delta_t = sleep_wake_psg_data[[TIMESTAMP_COL]].copy()
        if use_masking:
            sleep_wake_psg_data_delta_t[DELTA_T_COL] = (
                sleep_wake_psg_data_delta_t[TIMESTAMP_COL].diff().fillna(PSG_DT)
            )
        else:
            sleep_wake_psg_data_delta_t[DELTA_T_COL] = (
                sleep_wake_psg_data_delta_t[TIMESTAMP_COL]
                .diff()
                .fillna(1.0 / resampling_frequency)
            )

        # Calculate norm and jerk
        norm = pds.calculate_norm(resampled_accelerometer_data)
        jerk = pds.calculate_jerk(resampled_accelerometer_data)

        # Calculate spectrograms
        freq_norm, t_norm, Sxx_norm = pds.calculate_spectrogram(
            norm,
            data_sampling_frequency=resampling_frequency,
            samples_per_segment=nperseg,
            samples_overlap=noverlap,
        )
        t_norm = (
            t_norm + start_resampling
        )  # Adjust time to start at the same time as PSG

        freq_jerk, t_jerk, Sxx_jerk = pds.calculate_spectrogram(
            jerk,
            data_sampling_frequency=resampling_frequency,
            samples_per_segment=nperseg,
            samples_overlap=noverlap,
        )
        t_jerk = (
            t_jerk + start_resampling
        )  # Adjust time to start at the same time as PSG

        # Generate plot
        plot_kwargs = {
            "save_fig": True,
            "show_fig": False,
            "fig_name": f"../figures/{dataset_name}/accelerometer_data/accelerometer_data_{dataset_name}_plot_{subject_id}.png",
        }

        # Add dataset-specific parameters if needed
        if dataset_name == "dreamt":
            plot_kwargs.update(
                {
                    "original_frequency_accel": original_frequency,
                    "expected_frequency_accel": resampling_frequency,
                    "original_psg_dt": 1.0 / original_frequency,
                    "expected_psg_dt": 1.0 / resampling_frequency,
                }
            )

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
            **plot_kwargs
        )


def main():
    """Main function to process both datasets."""
    datasets_to_process = ["dreamt", "walch_et_al"]

    for dataset_name in datasets_to_process:
        print(f"\n{'='*50}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'='*50}")

        try:
            process_dataset(dataset_name)
            print(f"Successfully processed {dataset_name}")
        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            continue


if __name__ == "__main__":
    main()
