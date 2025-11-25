# TODO: refactor to use new pisces2 functions
import os
import pisces2.data_sets as pds
from pisces2.plotting import plot_smoothing_effects
from pisces2.arcana import old_preprocess_accel


def process_smoothing_effects(dataset_name, datasets_location="../data"):
    """
    Process smoothing effects for a dataset and generate comparison plots.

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
    elif dataset_name == "walch_et_al":
        id_templates = None
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Common parameters
    resampling_frequency = 50  # Hz
    seconds_per_window = 30
    save_fig = True
    show_fig = False

    # Load and parse data
    sets = pds.DataSetObject.find_data_sets(datasets_location, try_parse=False)
    data = sets[dataset_name]

    if id_templates:
        data.parse_data(id_templates=id_templates)
    else:
        data.parse_data()

    # Create figures directory
    fig_save_location = f"../figures/{dataset_name}/smoothing_effects"
    if not os.path.exists(fig_save_location):
        os.makedirs(fig_save_location)

    # Process each subject
    for subject_id in data.ids:
        print(f"Processing subject {subject_id} from {dataset_name}...")
        raw_accelerometer_data, raw_psg_data = pds.get_subject_data(data, subject_id)

        # Process data without smoothing
        resampled_accelerometer_data_no_smoothing = pds.resample_accelerometer_data(
            raw_accelerometer_data,
            every_ms=int(1000 * 1 / resampling_frequency),
        )

        motion_result_no_smoothing = pds.compute_motion_rates(
            resampled_accelerometer_data_no_smoothing,
            data_sampling_frequency=resampling_frequency,
            time_resolution=seconds_per_window,
        )

        # Process data with smoothing
        resampled_accelerometer_data_smoothing = old_preprocess_accel(
            raw_accelerometer_data, smoothing=True
        )

        motion_result_smoothing = pds.compute_motion_rates(
            resampled_accelerometer_data_smoothing,
            data_sampling_frequency=resampling_frequency,
            time_resolution=seconds_per_window,
        )

        # Generate comparison plot
        plot_smoothing_effects(
            resampled_accelerometer_data_no_smoothing,
            motion_result_no_smoothing,
            resampled_accelerometer_data_smoothing,
            motion_result_smoothing,
            subject_id,
            fig_save_location,
            save_fig=save_fig,
            show_fig=show_fig,
        )


def main():
    """Main function to process smoothing effects for both datasets."""
    datasets_to_process = ["dreamt", "walch_et_al"]

    for dataset_name in datasets_to_process:
        print(f"\n{'='*60}")
        print(f"Processing smoothing effects for dataset: {dataset_name}")
        print(f"{'='*60}")

        try:
            process_smoothing_effects(dataset_name)
            print(f"Successfully processed smoothing effects for {dataset_name}")
        except Exception as e:
            print(f"Error processing smoothing effects for {dataset_name}: {e}")
            continue


if __name__ == "__main__":
    main()
