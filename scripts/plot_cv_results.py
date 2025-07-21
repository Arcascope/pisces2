from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

N_STAGES = 4

# Load CSV
results_dir = Path(__file__).parent.parent / "results" / "sleep_stage_results_multi" / "walch_et_al"
df = pd.read_csv(results_dir / f"cv_results_{N_STAGES}_stages.csv")

# Columns to plot
plot_columns = {
    3: ['overall_accuracy', 'wake_accuracy', 'nrem_accuracy', 'rem_accuracy'],
    4: ['overall_accuracy', 'wake_accuracy', 'light_accuracy', 'deep_accuracy', 'rem_accuracy']
}.get(N_STAGES, [])

# Get unique subjects
subjects = df['subject'].unique()
subject_colors = dict(zip(subjects, cm.get_cmap('tab20')(np.linspace(0, 1, len(subjects)))))

# Sort by run_start_time
rst = 'run_start_time'
df = df.sort_values(rst)

# Prepare x-ticks: first 6 chars of commit_hash
df['commit_short'] = df['commit_hash'].str[:6]

fig, axes = plt.subplots(nrows=len(plot_columns), ncols=1, figsize=(16, 3 * len(plot_columns)), sharex=True)

# use for x-ticks; this one is the longest one,
# they're all equal when a run is complete but this allows us to plot the results mid-training.
sub0 = df[df['subject'] == subjects[0]]

# Calculate cumulative average for each subject
# over the course of the training, to smooth out the results
n_average = 5

for i, col in enumerate(plot_columns):
    ax = axes[i]
    for subject in subjects:
        sub_df = df[df['subject'] == subject]
        sub_over_time: pd.DataFrame
        if n_average is not None:
            sub_over_time = sub_df[col].rolling(window=n_average, min_periods=1).mean()
        else:
            sub_over_time = sub_df[col].cumsum() / (np.arange(len(sub_df)) + 1)
        ax.plot(sub_df[rst], sub_over_time,
            # label=str(subject), 
            color=subject_colors[subject],
            alpha=0.5)
    # add plot from median for each time stamp
    group_by_cols = [rst]
    median_values = df.groupby(group_by_cols)[col].median()
    ax.plot(sub0[rst], median_values.values, color='black', linestyle='--', label='commit median', linewidth=2)
    mean_values = df.groupby(group_by_cols)[col].mean()
    ax.plot(sub0[rst], mean_values.values, color='red', linestyle='--', label='Commit Mean', linewidth=2)
    line_to_beat = 0.65
    ax.axhline(y=line_to_beat, color='red', linestyle='--', label=f'Baseline ({line_to_beat})', linewidth=1)
    ax.set_xticklabels(sub0['commit_short'], rotation=45, ha='right')


    ax.set_ylabel(col)
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize='small')
    ax.set_title(f"{col} by subject")
    ax.set_ylim(0, 1)  # Assuming accuracy metrics are between 0 and 1

axes[-1].set_xlabel("Commit (first 6 chars)")
plt.tight_layout()
plt.savefig(results_dir / f"cv_results_{N_STAGES}_stages_plot.png", dpi=300)