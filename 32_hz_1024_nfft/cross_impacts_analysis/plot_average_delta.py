from pathlib import Path
import sys
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def cluster_map_cross_impacts(
        monitor_png: str, 
        before_training: np.ndarray,
        after_training: np.ndarray,
        metric: str = "auc"
):
    """Monitor the cross impacts by saving a cluster map of the cross impact matrix."""
    fig, ax = plt.subplots(nrows=2, figsize=(10, 8))
    delta_plot = sns.clustermap(after_training - before_training,
                cmap="Grays",
                ax=ax[0],
                dendrogram_ratio=0.1,
                )
    # colorbar = delta_plot.collections[0].colorbar
    # colorbar.set_label(
    #     f"Delta {'Wake Accuracy' if metric.startswith('wasa') else 'AUC'}",
    #     fontsize=14)
    # colorbar.set_ticks(
    #     np.concatenate(
    #         [np.arange(vmin, 0.0, 0.2),
    #         np.linspace(0.0, delta_max, 5)]
    #     ))
    # sns.heatmap(before_training, 
    #             cmap="Grays",
    #             ax=ax[1],
    #             vmin=0.0,
    #             vmax=1.0)
    titlestr = f"Cross Impact Matrix"
    # remove x mark labels from ax[0]
    ax[0].set_xticklabels([])
    ax[0].set_ylabel("Clinical Subject Added", fontsize=14)
    ax[1].set_xlabel("Evaluation Subject Index", fontsize=14)
    fig.tight_layout(pad=0.5)
    plt.savefig(monitor_png)
    plt.close()

def heat_map_monitor_cross_impacts(
                        monitor_png: str, 
                        before_training: np.ndarray,
                        after_training: np.ndarray,
                        metric: str = "auc"):
    """Monitor the cross impacts by saving a heatmap of the cross impact matrix."""
    fig, ax = plt.subplots(nrows=2, figsize=(10, 8))
    from matplotlib.colors import TwoSlopeNorm
    after_training_avg = np.mean(after_training, axis=1).reshape(-1, 1)
    before_training_avg = np.mean(before_training, axis=1).reshape(-1, 1)
    after_training = np.concatenate([after_training, after_training_avg], axis=1)
    before_training = np.concatenate([before_training, before_training_avg], axis=1)
    delta_arr = after_training - before_training
    delta_max = np.max(delta_arr)
    delta_min = np.min(delta_arr)
    # vmin = -0.01
    # norm = TwoSlopeNorm(vmin=delta_min, vcenter=0.0, vmax=delta_max)
    delta_plot = sns.heatmap(
                delta_arr,
                # after_training,
                # cmap="coolwarm",
                # norm=norm,
                ax=ax[0],
                # center=0.75,
                center=0.0,
                )
    # draw a diagonal line wiht slope -1 from top to bottom corner, to show heatmap diagonal
    end = len(delta_arr)
    ax[0].add_line(plt.Line2D([0, end], [0, end], ls=":", color="green", lw=1))
    colorbar = delta_plot.collections[0].colorbar
    colorbar.set_label(
        f"Delta {'Wake Accuracy' if metric.startswith('wasa') else 'AUC'}",
        fontsize=14)
    # colorbar.set_ticks(
    #     np.concatenate(
    #         [np.arange(vmin, 0.0, 0.2),
    #         np.linspace(0.0, delta_max, 5)]
    #     ))
    before_heatmap = sns.heatmap(before_training, 
                # cmap="Grays",
                ax=ax[1],
                center=np.median(before_training),
                )
    colorbar_before = before_heatmap.collections[0].colorbar
    colorbar_before.set_label(
        f"Healthy-trained Average {'Wake Accuracy' if metric.startswith('wasa') else 'AUC'}",
        fontsize=14)
    # remove x mark labels from ax[0]
    ax[0].set_xticklabels([])
    ax[0].set_ylabel("Clinical Subject Added", fontsize=14)
    ax[1].set_xlabel("Evaluation Subject Index", fontsize=14)
    fig.tight_layout(pad=0.5)
    plt.savefig(monitor_png)
    plt.close()

# walk the current dir, looking for .npy files
npy_files = list(Path(".").rglob("*.npy"))

# the file names are like AWS001_....npy, group all the ones from teh same AWSxyz together
grouped_files = {}
for f in npy_files:
    key = f.stem.split("_")[0]  # Get the AWSxxx part
    if key not in grouped_files:
        grouped_files[key] = []
    grouped_files[key].append(f)

print(f"found {len(grouped_files)}: {sorted(list(grouped_files.keys()))}")

# now load these as (before, after) tuples, in a list
loaded_tuples = []
for key, files in grouped_files.items():
    before = [f for f in files if "before" in f.stem]
    after = [f for f in files if "after" in f.stem]
    before_npy = np.load(before[0]) if before else None
    after_npy = np.load(after[0]) if after else None
    if before_npy is not None and after_npy is not None:
        loaded_tuples.append((before_npy, after_npy))

# numpy array with before on channel 0, after on channel 1
# channels is the -1 axis
before_after_stack = np.zeros(
    (len(loaded_tuples), *loaded_tuples[0][0].shape, 3)
)

for i in range(len(loaded_tuples)):
    before_after_stack[i, :, :, 0] = loaded_tuples[i][0]
    before_after_stack[i, :, :, 1] = loaded_tuples[i][1]
    # also include this diff
    before_after_stack[i, :, :, 2] = loaded_tuples[i][1] - loaded_tuples[i][0]

before_after_averages = np.mean(before_after_stack, axis=0)

heat_map_monitor_cross_impacts(
    before_training=before_after_averages[:, :, 0],
    after_training=before_after_averages[:, :, 1],
    monitor_png="delta_avg_cross_impacts_monitor.png"
)