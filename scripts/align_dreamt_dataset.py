import os
import numpy as np
import pandas as pd
from pathlib import Path
import scipy.signal as signal
import pisces2.plotting as ppl
import pisces2.data_sets as pds
from pisces2.constants import PSG_COL, MINUTES_TO_SECONDS

DATASET_LOCATION = str(Path(__file__).parent.parent / "data" / "dreamt")
ALIGNED_DATASET_OUTPUT_DIR = str(Path(__file__).parent.parent / "data" / "dreamt_aligned")
if not os.path.exists(ALIGNED_DATASET_OUTPUT_DIR):
    os.makedirs(ALIGNED_DATASET_OUTPUT_DIR)

ORIGINAL_SAMPLING_FREQ_HZ = 64
MIN_TIME_SHIFT_MIN = -20
MAX_TIME_SHIFT_MIN = 20
SHIFTS_TO_TEST = 50
OVERLAP_IMPROVEMENT_THRESHOLD = 0.1  # Minimum improvement in overlap to consider a shift worthwhile
WAKE_LABEL = "W"
PREPARATION_LABEL = "P"

DATASET_NAME = "dreamt"
ID_TEMPLATES = "<<ID>>_whole_df.csv"
CLEANED_ACCELEROMETER_FOLDER = "cleaned_accelerometer"
CLEANED_PSG_FOLDER = "cleaned_psg"

MAKE_ALIGNMENT_PLOTS = True
FIG_SAVE_DIR = os.path.join(ALIGNED_DATASET_OUTPUT_DIR, "figures")
if MAKE_ALIGNMENT_PLOTS and not os.path.exists(FIG_SAVE_DIR):
    os.makedirs(FIG_SAVE_DIR)

# Load data
sets = pds.DataSetObject.find_data_sets(DATASET_LOCATION, try_parse=False)
data = sets[DATASET_NAME]
data.parse_data(id_templates=ID_TEMPLATES)

time_shift_samples = range(MIN_TIME_SHIFT_MIN * MINUTES_TO_SECONDS * ORIGINAL_SAMPLING_FREQ_HZ, 
                           MAX_TIME_SHIFT_MIN * MINUTES_TO_SECONDS * ORIGINAL_SAMPLING_FREQ_HZ + 1, 
                           SHIFTS_TO_TEST)

best_alignments = {}

for subject_id in data.ids:
    print(f"Processing subject {subject_id} from {DATASET_NAME}...")
    raw_accelerometer_data, raw_psg_data = pds.get_subject_data(data, subject_id)

    binary_activity = pds.calculate_binary_activity(raw_accelerometer_data)
    binary_wake = (raw_psg_data[PSG_COL] == WAKE_LABEL).astype(int).values
    original_overlap = pds.calculate_overlap_activity_wake(binary_activity, binary_wake)

    # Zero-out binary_activity for preparation stages
    prep_indices = raw_psg_data[PSG_COL] == PREPARATION_LABEL
    activity_for_overlap = binary_activity.copy()
    activity_for_overlap[prep_indices] = 0

    # Calculate overlap for each shift
    # Precompute constants
    sum_act = np.sum(activity_for_overlap)
    sum_wake = np.sum(binary_wake)
    den = min(sum_act, sum_wake)
    # Compute cross-correlation (mode='full' for all lags)
    corr = signal.correlate(activity_for_overlap.astype(float), binary_wake.astype(float), mode='full')
    N = len(activity_for_overlap)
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

    print(f"Original overlap: {original_overlap:.3f}, Overlap difference: {overlap_difference:.3f}, Best overlap: {best_overlap:.3f} with shift {best_shift_samples} samples ({best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ:.2f} seconds)"  )

    best_alignments[subject_id] = {
        "best_shift_samples": best_shift_samples,
        "best_shift_seconds": best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ,
        "original_overlap": original_overlap,
        "best_overlap": best_overlap,
    }

    if MAKE_ALIGNMENT_PLOTS:
        ppl.plot_data_alignment(
            subject_id,
            raw_accelerometer_data,
            raw_psg_data,
            binary_activity,
            original_overlap,
            best_shift_seconds=best_shift_samples / ORIGINAL_SAMPLING_FREQ_HZ,
            time_shift_seconds=[s / ORIGINAL_SAMPLING_FREQ_HZ for s in time_shift_samples],
            overlaps=overlaps,
            best_overlap=best_overlap,
            fig_save_dir=FIG_SAVE_DIR,
        )
        print(f"Saved alignment plot for subject {subject_id}.")

    



