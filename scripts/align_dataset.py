# TODO: refactor to use new pisces2 functions. Also combine so we can run on both dreamt and walch with a single script. Rename script to align_dataset.py
#       Also, check what `dreamt_preprocessing_alignment_plots.py` is doing and see if we can merge that functionality here too.
import os
import numpy as np
import pandas as pd
from pathlib import Path
import scipy.signal as signal
import pisces2.plotting as ppl
import pisces2.data_sets as pds
from pisces2.constants import PSG_COL, TIMESTAMP_COL, MINUTES_TO_SECONDS, PSG_DT

DATASET_NAME = "walch_et_al"  # "dreamt" or "walch_et_al"
SAVE_ALIGNED_DATASET = False
MAKE_ALIGNMENT_PLOTS = True

ID_TEMPLATES = {
    "dreamt": "<<ID>>_whole_df.csv",
    "walch_et_al": None
}[DATASET_NAME]
DATASET_LOCATION = str(Path(__file__).parent.parent / "data" / DATASET_NAME)
ALIGNED_DATASET_OUTPUT_DIR = str(Path(__file__).parent.parent / "data" / f"{DATASET_NAME}_aligned")
if SAVE_ALIGNED_DATASET:
    new_dataset = pds.DataSetObject(ALIGNED_DATASET_OUTPUT_DIR, f"{DATASET_NAME}_aligned")

ORIGINAL_SAMPLING_FREQ_HZ = {
    "dreamt": 64,
    "walch_et_al": 50,
}[DATASET_NAME]
MIN_TIME_SHIFT_MIN = -20
MAX_TIME_SHIFT_MIN = 20
SHIFTS_TO_TEST = 50
OVERLAP_IMPROVEMENT_THRESHOLD = 0.1  # Minimum improvement in overlap to consider a shift worthwhile
WAKE_LABEL = {
    "dreamt": "W",
    "walch_et_al": 0,
}[DATASET_NAME]
PREPARATION_LABEL = {
    "dreamt": "P",
    "walch_et_al": None
}[DATASET_NAME]

CLEANED_ACCELEROMETER_FOLDER = "cleaned_accelerometer"
ACC_SAVE_PATH = os.path.join(ALIGNED_DATASET_OUTPUT_DIR, CLEANED_ACCELEROMETER_FOLDER)
if SAVE_ALIGNED_DATASET and not os.path.exists(ACC_SAVE_PATH):
    os.makedirs(ACC_SAVE_PATH)
CLEANED_PSG_FOLDER = "cleaned_psg"
PSG_SAVE_PATH = os.path.join(ALIGNED_DATASET_OUTPUT_DIR, CLEANED_PSG_FOLDER)
if SAVE_ALIGNED_DATASET and not os.path.exists(PSG_SAVE_PATH):
    os.makedirs(PSG_SAVE_PATH)
FIG_SAVE_DIR = os.path.join(ALIGNED_DATASET_OUTPUT_DIR, "figures")
if MAKE_ALIGNMENT_PLOTS and not os.path.exists(FIG_SAVE_DIR):
    os.makedirs(FIG_SAVE_DIR)

if __name__ == "__main__":
    sets = pds.DataSetObject.find_data_sets(DATASET_LOCATION, try_parse=False)
    data = sets[DATASET_NAME]
    if ID_TEMPLATES is not None:
        data.parse_data(id_templates=ID_TEMPLATES)
    else:
        data.parse_data()

    time_shift_samples = range(MIN_TIME_SHIFT_MIN * MINUTES_TO_SECONDS * ORIGINAL_SAMPLING_FREQ_HZ, 
                            MAX_TIME_SHIFT_MIN * MINUTES_TO_SECONDS * ORIGINAL_SAMPLING_FREQ_HZ + 1, 
                            SHIFTS_TO_TEST)

    best_alignments = {}

    for subject_id in data.ids:
        print(f"Processing subject {subject_id} from {DATASET_NAME}...")
        raw_accelerometer_data, raw_psg_data = pds.get_subject_data(data, subject_id)

        if DATASET_NAME == "walch_et_al":
            trimmed_accelerometer_data, trimmed_psg_data = pds.align_trim(
                raw_accelerometer_data,
                raw_psg_data,
            )
            start_resampling = trimmed_psg_data[TIMESTAMP_COL].min()
            end_resampling = trimmed_psg_data[TIMESTAMP_COL].max()
            resampled_accelerometer_data = pds.resample_accelerometer_data(
                trimmed_accelerometer_data,
                every_ms=1000 * 1 / ORIGINAL_SAMPLING_FREQ_HZ,
                acc_g_factor=1.0,
                start_timestamp=start_resampling,
                end_timestamp=end_resampling,
            )

            resampled_psg_data = pds.resample_psg_data(
                trimmed_psg_data,
                every_ms=1000 * 1 / ORIGINAL_SAMPLING_FREQ_HZ,
                start_timestamp=start_resampling,
                end_timestamp=end_resampling,
            )

            masked_psg_data = pds.mask_data(
                raw_accelerometer_data,
                trimmed_psg_data,
            )

            masked_sections = np.zeros(len(resampled_accelerometer_data), dtype=bool)
            for _, psg_row in masked_psg_data.iterrows():
                psg_time = psg_row[TIMESTAMP_COL] 
                psg_value = psg_row[PSG_COL]
                accel_window = resampled_accelerometer_data[
                    (resampled_accelerometer_data[TIMESTAMP_COL] >= psg_time)
                    & (resampled_accelerometer_data[TIMESTAMP_COL] < psg_time + PSG_DT)
                ]
                if psg_value == -1 and not accel_window.empty:
                    start_idx = accel_window.index[0]
                    end_idx = accel_window.index[-1] + 1  # +1 to include the end index
                    masked_sections[start_idx:end_idx] = True

        if DATASET_NAME == "dreamt":
            binary_activity = pds.calculate_binary_activity(raw_accelerometer_data)
            binary_wake = (raw_psg_data[PSG_COL] == WAKE_LABEL).astype(int).values
        elif DATASET_NAME == "walch_et_al":
            binary_activity = pds.calculate_binary_activity(resampled_accelerometer_data)
            binary_activity[masked_sections] = 0
            binary_wake = (resampled_psg_data[PSG_COL] == WAKE_LABEL).astype(int).values

        # Zero-out binary_activity for preparation stages
        if PREPARATION_LABEL is not None:
            prep_indices = raw_psg_data[PSG_COL] == PREPARATION_LABEL
            activity_for_overlap = binary_activity.copy()
            activity_for_overlap[prep_indices] = 0
        else:
            activity_for_overlap = binary_activity

        # Precompute constants
        sum_act = np.sum(activity_for_overlap)
        sum_wake = np.sum(binary_wake)
        den = min(sum_act, sum_wake)
        # Compute cross-correlation (mode='full' for all lags)
        corr = signal.correlate(activity_for_overlap.astype(float), binary_wake.astype(float), mode='full')
        N = len(activity_for_overlap)
        intersection = corr[N - 1]  # Zero lag
        original_overlap = intersection / den if den > 0 else 0.0
        # Calculate overlaps
        overlaps = []
        for shift in time_shift_samples:
            idx = N - 1 - shift
            if 0 <= idx < len(corr):
                intersection = corr[idx]
                overlap = intersection / den if den > 0 else 0.0
                overlaps.append(overlap)
            else:
                overlaps.append(0.0)

        # Find the best shift
        best_overlap = overlaps[np.argmax(overlaps)]
        overlap_difference = np.abs(best_overlap - original_overlap)
        if overlap_difference < OVERLAP_IMPROVEMENT_THRESHOLD:
            best_shift_samples = 0  # No significant improvement
            best_overlap = original_overlap
        else:
            best_shift_samples = time_shift_samples[np.argmax(overlaps)]

        best_alignments[subject_id] = {
            "best_shift_samples": best_shift_samples,
            "best_shift_seconds": best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ,
            "original_overlap": original_overlap,
            "best_overlap": best_overlap,
        }

        

        if MAKE_ALIGNMENT_PLOTS:
            if DATASET_NAME == "dreamt":
                accel_to_plot = raw_accelerometer_data
            elif DATASET_NAME == "walch_et_al":
                accel_to_plot = resampled_accelerometer_data
            else:
                accel_to_plot = raw_accelerometer_data
            ppl.plot_data_alignment(
                subject_id,
                accel_to_plot,
                raw_psg_data,
                binary_activity,
                original_overlap,
                best_shift_seconds=best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ,
                time_shift_seconds=[s / ORIGINAL_SAMPLING_FREQ_HZ for s in time_shift_samples],
                overlaps=overlaps,
                best_overlap=best_overlap,
                fig_save_dir=FIG_SAVE_DIR,
                wake_class_label=WAKE_LABEL,
                needs_mapping=True,
            )
            print(f"Saved alignment plot for subject {subject_id}.")

        if SAVE_ALIGNED_DATASET:
            # Shift accelerometer data timestamps and save
            shift_seconds = best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ
            aligned_accelerometer_data = raw_accelerometer_data.copy()
            aligned_accelerometer_data[TIMESTAMP_COL] += shift_seconds
            file_name = ID_TEMPLATES.replace("<<ID>>", subject_id)
            acc_save_path = os.path.join(ACC_SAVE_PATH, file_name)
            # Save psg data as it is
            aligned_accelerometer_data.to_csv(acc_save_path, index=False)
            psg_save_path = os.path.join(PSG_SAVE_PATH, file_name)
            raw_psg_data.to_csv(psg_save_path, index=False, columns=[TIMESTAMP_COL, PSG_COL])
            print(f"Saved aligned data for subject {subject_id}.")

    # Create and save csv summary of alignments
    best_alignments_df = pd.DataFrame.from_dict(best_alignments, orient='index')
    best_alignments_df.index.name = 'subject_id'
    best_alignments_df.reset_index(inplace=True)
    summary_csv_path = os.path.join(ALIGNED_DATASET_OUTPUT_DIR, "alignment_summary.csv")
    best_alignments_df.to_csv(summary_csv_path, index=False)