# TODO: refactor to use new pisces2 functions
import os
import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path
import pisces2_scoring as p2s
import pisces2.plotting as ppl
import pisces2.data_sets as pds
import matplotlib.pyplot as plt
import pisces2.learning as plearn
import pisces2.constants as pconst


DATA_PATH = Path(__file__).parent.parent / "data"
FIGURE_PATH = DATA_PATH / "figures"
SHOW_FIGURES = False
SAVE_FIGURES = True
os.makedirs(FIGURE_PATH, exist_ok=True)
ORIGINAL_NAME = "dreamt"
ALIGNED_NAME = "dreamt_aligned"
ID_TEMPLATES = "<<ID>>_whole_df.csv"
RESAMPLING_FREQUENCY = 64  # Hz
NUM_CLASSES = 4
NFFT = 1024
NOVERLAP = (NFFT - 15 * RESAMPLING_FREQUENCY)  # 15-second step
MASK_PSG = False
MAX_INPUT_LEN = 2048
EVERY_MS = 30 * 1000  # 30 seconds in milliseconds
PREPARATION_LABEL = "P"
ALIGNMENT_SUMMARY_FILE = DATA_PATH / ALIGNED_NAME / "alignment_summary.csv"

sets = pds.DataSetObject.find_data_sets(DATA_PATH, try_parse=False)

original_dataset = sets[ORIGINAL_NAME]
original_dataset.parse_data(id_templates=ID_TEMPLATES)
aligned_dataset = sets[ALIGNED_NAME]
aligned_dataset.parse_data(id_templates=ID_TEMPLATES)

print(f"Original DREAMT has {len(original_dataset.ids)} subjects.")
print(f"Aligned DREAMT has {len(aligned_dataset.ids)} subjects.")

alignment_summary = pd.read_csv(ALIGNMENT_SUMMARY_FILE)


for subject_id in original_dataset.ids:
    best_shift_seconds = alignment_summary.loc[alignment_summary['subject_id'] == subject_id, 'best_shift_seconds'].values
    if best_shift_seconds == 0:
        continue  # skip subjects with no alignment change
    print(f"Processing subject {subject_id}, best shift: {best_shift_seconds} seconds")
    # -----------------------------------------------------------------------------------------------
    # Original data
    raw_accelerometer_original, raw_psg_original = pds.get_subject_data(
        original_dataset, subject_id
    )
    numeric_psg_original = pds.map_psg_to_numeric_dreamt(raw_psg_original)
    resampled_psg_original = pds.resample_psg_data(numeric_psg_original, every_ms=EVERY_MS)
    original_motion = pds.extract_motion(
        raw_accelerometer_original,
        resampled_psg_original,
        resampling_frequency=RESAMPLING_FREQUENCY,
        num_classes=NUM_CLASSES,
        mask_psg=MASK_PSG,
        nfft=NFFT,
        noverlap=NOVERLAP,
    )
    extraction_xy_original = p2s.ModelXY(
        X=original_motion.features,
        y=original_motion.labels,
        time=original_motion.feature_time
    )
    X, y, time, _ = plearn.prepare_io([extraction_xy_original], num_classes=NUM_CLASSES)
    ## --------------------------------------
    # TEST 2
    # plot before and after prepare_io
    fig = plt.figure(figsize=(30, 6))
    plt.plot(original_motion.feature_time, original_motion.features[:, 0], label='before prepare_io')
    plt.plot(time, X[0][:, 0], label='after prepare_io')
    plt.legend()
    plt.savefig(FIGURE_PATH / f'subject_{subject_id}_prepare_io_comparison_X.png')

    # now the same for y
    fig = plt.figure(figsize=(30, 6))
    plt.plot(original_motion.labels, label='before prepare_io')
    plt.plot(y[0], label='after prepare_io')
    plt.legend()
    plt.savefig(FIGURE_PATH / f'subject_{subject_id}_prepare_io_comparison_y.png')
    # --------------------------------------


    y_true_original = y[0]
    X_in_original = X[0]
    output_time_original = np.arange(len(y_true_original)) * 30 / 3600  # in hours
    input_time_original = np.linspace(0, output_time_original[-1], X_in_original.shape[0])

    # calculate activity peaks
    trimmed_accelerometer_data, trimmed_psg_data = pds.align_trim(
        raw_accelerometer_original,
        numeric_psg_original,
    )
    binary_activity_original = pds.calculate_binary_activity(trimmed_accelerometer_data)
    prep_indices = trimmed_psg_data[pconst.PSG_COL] == PREPARATION_LABEL
    binary_activity_original[prep_indices] = 0
    binary_activity_original_time = trimmed_accelerometer_data[pconst.TIMESTAMP_COL].to_numpy() / 3600 # in hours

    # -----------------------------------------------------------------------------------------------
    # Aligned data
    raw_accelerometer_aligned, raw_psg_aligned = pds.get_subject_data(
        aligned_dataset, subject_id
    )
    numeric_psg_aligned = pds.map_psg_to_numeric_dreamt(raw_psg_aligned)
    resampled_psg_aligned = pds.resample_psg_data(numeric_psg_aligned, every_ms=EVERY_MS)
    aligned_motion = pds.extract_motion(
        raw_accelerometer_aligned,
        resampled_psg_aligned,
        resampling_frequency=RESAMPLING_FREQUENCY,
        num_classes=NUM_CLASSES,
        mask_psg=MASK_PSG,
        nfft=NFFT,
        noverlap=NOVERLAP,
    )
    # _______________________
    # TEST
    jerk = pds.calculate_jerk(
        raw_accelerometer_aligned,
    )
    samples_per_segment = NFFT
    samples_overlap: int = NOVERLAP
    f_full, t_spec, Sxx_full = pds.calculate_spectrogram(
        jerk,
        data_sampling_frequency=RESAMPLING_FREQUENCY,
        samples_per_segment=samples_per_segment,
        samples_overlap=samples_overlap,
    )
    freq_sum_overlap = np.sum(Sxx_full, axis=0)
    plt.figure(figsize=(30, 6))
    plt.plot(t_spec, freq_sum_overlap, label='with overlap')
    plt.plot(raw_accelerometer_aligned[pconst.TIMESTAMP_COL] - raw_accelerometer_aligned[pconst.TIMESTAMP_COL].iloc[0], jerk * 50, label='jerk x50', alpha=0.5)
    print(f"LEN WITH OVERLAP: {len(t_spec)}")
    f_full, t_spec, Sxx_full = pds.calculate_spectrogram(
        jerk,
        data_sampling_frequency=RESAMPLING_FREQUENCY,
        samples_per_segment=samples_per_segment,
        samples_overlap=0,
    )
    print(f"LEN WITHout OVERLAP: {len(t_spec)}")
    freq_sum_no_overlap = np.sum(Sxx_full, axis=0)

    plt.plot(t_spec, freq_sum_no_overlap, label='no overlap')
    # plot one line of Sxx_full
    plt.plot(t_spec, Sxx_full[10, :] * 200, label='one freq bin', alpha=0.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency Sum')
    plt.title(f'Subject {subject_id} Spectrogram Frequency Sum Comparison')
    plt.legend()
    plt.savefig(FIGURE_PATH / f'subject_{subject_id}_spectrogram_overlap_comparison.png')

    N = len(jerk)
    print("N =", N, "nperseg =", samples_per_segment, "noverlap =", samples_overlap)
    for ov in [samples_overlap, 0]:
        step = samples_per_segment - ov
        nseg = (N - samples_per_segment) // step + 1
        print(f"noverlap={ov}, step={step}, segments={nseg}")
    # _______________________
    extraction_xy_aligned = p2s.ModelXY(
        X=aligned_motion.features,
        y=aligned_motion.labels,
        time=aligned_motion.feature_time
    )
    X_aligned, y_aligned, time_aligned, _ = plearn.prepare_io([extraction_xy_aligned], num_classes=NUM_CLASSES)
    y_true_aligned = y_aligned[0]
    X_in_aligned = X_aligned[0]
    output_time_aligned = np.arange(len(y_true_aligned)) * 30 / 3600  # in hours
    input_time_aligned = np.linspace(0, output_time_aligned[-1], X_in_aligned.shape[0])

    # calculate activity peaks
    trimmed_accelerometer_data, trimmed_psg_data = pds.align_trim(
        raw_accelerometer_aligned,
        numeric_psg_aligned,
    )
    binary_activity_aligned = pds.calculate_binary_activity(trimmed_accelerometer_data)
    prep_indices = trimmed_psg_data[pconst.PSG_COL] == PREPARATION_LABEL
    binary_activity_aligned[prep_indices] = 0
    binary_activity_aligned_time = trimmed_accelerometer_data[pconst.TIMESTAMP_COL].to_numpy() / 3600 # in hours

    ppl.plot_data_alignment_comparison(
        input_time_original,
        X_in_original[:, 0],  # freq_sum
        output_time_original,
        y_true_original,
        input_time_aligned,
        X_in_aligned[:, 0],  # freq_sum
        output_time_aligned,
        y_true_aligned,
        binary_activity_original_time,
        binary_activity_original,
        binary_activity_aligned_time,
        binary_activity_aligned,
        subject_id,
        best_shift_seconds,
        FIGURE_PATH,
        show_fig=SHOW_FIGURES,
        save_fig=SAVE_FIGURES,
    )