import os
from pathlib import Path
import sys
from typing import Dict, Optional
import numpy as np
import pandas as pd
import seaborn as sns

import scipy
from scipy.interpolate import interp1d
from pisces2.scoring import ThresholdFinder
from pisces2.learning import TST_ERROR_COL, TRUE_SLEEP_COL
from pisces2.stats import quick_ci95
from .constants import *

import matplotlib.pyplot as plt
from cycler import cycler
from collections import defaultdict
from typing import List
from matplotlib.patches import Patch
from .data_sets import rescale_spectrogram, MotionExtraction
from matplotlib.colors import LinearSegmentedColormap

# Set ggplot2 style and colorblind-friendly palette
# plt.style.use("ggplot")
SNS_PALETTE_NAME = "colorblind"
sns.set_palette(SNS_PALETTE_NAME)

# increase the font size for plots
plt.rcParams.update({"font.size": 20})


def add_subplot_title(ax: plt.Axes, title: str, fontsize: int):
    """
    Add a title to the subplot with a specific font size.
    """
    ax.set_title(title, fontsize=fontsize, fontweight="bold", loc="left", pad=20)


def plot_bland_altman_tst(
    cv_results: pd.DataFrame,
    ax: plt.Axes,
):
    palette = sns.color_palette(SNS_PALETTE_NAME)
    group_by_col = "roc_legend_key"
    ci_col = "tst_ci95"

    sns.scatterplot(
        data=cv_results,
        x=TRUE_SLEEP_COL,
        y=TST_ERROR_COL,
        hue=group_by_col,
        s=100,
        ax=ax,

    )

    ax.set_xlabel("True Sleep Minutes")
    ax.set_ylabel("TST Error (min)")
    ax.axhline(0, color="black", linestyle="--")
    means = cv_results.groupby(by=group_by_col)[TST_ERROR_COL].mean()
    sorted_items = sorted(means.items())
    for i, (label, mean) in enumerate(sorted_items):
        ax.axhline(mean,
                      color=palette[i % len(palette)],
                      linestyle=":",
                      label=f"{label} Mean: {mean:.1f} min")
    if ci_col in cv_results.columns:
        for i, (label, group) in enumerate(sorted(cv_results.groupby(by=group_by_col))):
            for _, row in group.iterrows():
                ax.plot([row[TRUE_SLEEP_COL], row[TRUE_SLEEP_COL]],
                        [row[TST_ERROR_COL] - row[ci_col],
                         row[TST_ERROR_COL] + row[ci_col]],
                        color=palette[i],
                        alpha=0.5)
    ax.legend(bbox_to_anchor=(0.5, -0.25), loc='upper center', borderaxespad=0., ncol=2)
    ax.set_title("Bland-Altman Plot of TST Error by Model Type", fontsize=24)

def set_colorblind_friendly_colors():
    """
    Set a colorblind-friendly color palette for the current matplotlib session.
    This uses a variant of the Okabe-Ito colorblind-friendly palette.
    """
    # Okabe-Ito colorblind-friendly palette
    colors = [
        '#E69F00',  # orange
        '#56B4E9',  # sky blue
        '#009E73',  # bluish green
        '#F0E442',  # yellow
        '#0072B2',  # blue
        '#D55E00',  # vermilion
        '#CC79A7',  # reddish purple
        '#000000',  # black
    ]
    
    plt.rcParams['axes.prop_cycle'] = cycler('color', colors)
    
    return colors

def move_legend_to_side(ax: plt.Axes, side: str, stretch: bool = True):
    """
    Move the legend outside of a plot to a specified side.
    
    Parameters:
    -----------
    ax : plt.Axes
        The matplotlib axes object containing the plot
    side : str
        Which side to place the legend on: "left", "right", "top", or "bottom"
    stretch : bool, default True
        Whether to stretch the legend to match the axis dimension
    
    Raises:
    -------
    ValueError
        If side is not one of the valid options
    """
    
    valid_sides = {"left", "right", "top", "bottom"}
    if side not in valid_sides:
        raise ValueError(f"side must be one of {valid_sides}, got '{side}'")
    
    # Get the legend (create one if it doesn't exist)
    legend = ax.get_legend()
    if legend is None:
        legend = ax.legend()
    
    # Configuration for each side
    configs = {
        "right": {
            "bbox_to_anchor": (1.02, 1) if stretch else (1.02, 0.5),
            "loc": "upper left" if stretch else "center left"
        },
        "left": {
            "bbox_to_anchor": (-0.02, 1) if stretch else (-0.02, 0.5),
            "loc": "upper right" if stretch else "center right"
        },
        "top": {
            "bbox_to_anchor": (0.5, 1.02) if stretch else (0.5, 1.02),
            "loc": "lower center"
        },
        "bottom": {
            "bbox_to_anchor": (0.5, -0.02) if stretch else (0.5, -0.02),
            "loc": "upper center"
        }
    }
    
    config = configs[side]
    
    # Apply the configuration
    legend.set_bbox_to_anchor(config["bbox_to_anchor"])
    legend.set_loc(config["loc"])
    
    # For top/bottom placement with stretch, configure ncol for horizontal layout
    if side in ["top", "bottom"] and stretch:
        # Get number of legend entries to spread them horizontally
        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > 1:
            legend.remove()  # Remove the old legend
            ax.legend(handles, labels, 
                    bbox_to_anchor=config["bbox_to_anchor"],
                    loc=config["loc"],
                    ncol=len(handles),
                    title=legend.get_title().get_text())
    
    # Adjust layout to prevent clipping
    plt.tight_layout()


def plot_roc_curves(
    roc_curves,
    mark_thresholds: bool=False,
    fpr_to_mark: float | Dict[str, float]=None,
    figsize=(35, 10),
    title="Sleep vs Wake ROC Curves",
    add_legend: bool = True,
    axis: plt.Axes = None,
    title_size: int = 24,
    axis_label_size: int = 20,
    legend_size: int = 20,
    dataset_pretty_names: Optional[Dict[str, str]] = None,
    mean_curves_only: bool = False,
    add_ci_shading: bool = True,
    gradient_start_color: str = "#003c67",
    gradient_end_color: str = "#ffb300",
    average: str = "mean",
    dataset_color_map: Optional[Dict[str, str]] = None,
    hue: str = "train",  # NEW: "train" or "test" - determines what gets different colors
    style: str = "test", # NEW: "train" or "test" - determines what gets different line styles
):
    """
    Plot ROC curves for multiple test splits with average curve per dataset.

    Parameters:
    -----------
    roc_curves : dict
        Dictionary with test keys as keys and dict with 'fpr', 'tpr', 'thresholds', 'legend_key' as values.
    dataset_color_map : dict, optional
        Dictionary mapping dataset names to colors. If provided, overrides gradient coloring.
    hue : str, default "train"
        Whether to assign colors based on "train" or "test" dataset descriptions
    style : str, default "test" 
        Whether to assign line styles based on "train" or "test" dataset descriptions
    figsize : tuple
        Figure size (width, height)
    title : str
        Plot title

    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """

    if axis is not None:
        fig, ax = axis.figure, axis
    else:
        fig, ax = plt.subplots(figsize=figsize)

    # Helper function to parse dataset descriptions
    def parse_dataset_key(legend_key):
        """Parse legend key to extract training and test set descriptions"""
        # Expected format: "Tr: <training set description> (Test: <testing set description>)"
        try:
            if " (Test: " in legend_key and legend_key.startswith("Tr: "):
                train_part = legend_key.split(" (Test: ")[0].replace("Tr: ", "")
                test_part = legend_key.split(" (Test: ")[1].rstrip(")")
                return train_part, test_part
            else:
                # Fallback - use the whole key as both train and test
                return legend_key, legend_key
        except:
            return legend_key, legend_key

    # Group curves by dataset and parse training/test descriptions
    dataset_curves = {}
    train_descriptions = set()
    test_descriptions = set()
    
    for test_key, roc_data in roc_curves.items():
        if "test_dataset" in roc_data:
            roc_data["legend_key"] = roc_data["test_dataset"]
        dataset = roc_data.get("legend_key", "unknown")
        
        # Apply pretty names if provided
        if dataset_pretty_names and dataset in dataset_pretty_names:
            dataset = dataset_pretty_names[dataset]
            
        # Parse the dataset key
        train_desc, test_desc = parse_dataset_key(dataset)
        train_descriptions.add(train_desc)
        test_descriptions.add(test_desc)
        
        # Store parsed info in roc_data for later use
        roc_data["train_desc"] = train_desc
        roc_data["test_desc"] = test_desc
        
        if dataset not in dataset_curves:
            dataset_curves[dataset] = {}
        dataset_curves[dataset][test_key] = roc_data

    # Convert sets to sorted lists for consistent ordering
    train_descriptions = sorted(list(train_descriptions))
    test_descriptions = sorted(list(test_descriptions))
    
    # Get colorblind-friendly colors
    cb_colors = set_colorblind_friendly_colors()
    
    # Define line styles
    line_styles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 1)), (0, (3, 5, 1, 5))]
    
    # Create color and style mappings based on hue and style parameters
    if hue == "train":
        hue_descriptions = train_descriptions
        hue_key = "train_desc"
    else:  # hue == "test"
        hue_descriptions = test_descriptions
        hue_key = "test_desc"
        
    if style == "train":
        style_descriptions = train_descriptions
        style_key = "train_desc"
    else:  # style == "test"
        style_descriptions = test_descriptions
        style_key = "test_desc"
    
    # Create mappings
    color_map = {desc: cb_colors[i % len(cb_colors)] for i, desc in enumerate(hue_descriptions)}
    style_map = {desc: line_styles[i % len(line_styles)] for i, desc in enumerate(style_descriptions)}
    
    # Override with user-provided color map if available
    if dataset_color_map is not None:
        # If user provides a color map for datasets, we need to map it to our hue descriptions
        # For now, let's assume the user knows what they're doing and use it as-is for backwards compatibility
        pass
    
    # Common threshold points for interpolation (for averaging)
    common_fpr = np.linspace(0, 1, 1001)
    mean_tprs = np.zeros((len(dataset_curves), common_fpr.shape[0]))

    # Process each dataset
    sorted_data_curves = sorted(dataset_curves.items(), key=lambda x: x[0])
    for dataset_idx, (dataset, curves) in enumerate(sorted_data_curves):
        n_curves = len(curves)
        
        # Get the first curve to extract train/test descriptions for this dataset
        first_curve = next(iter(curves.values()))
        dataset_hue_desc = first_curve[hue_key]
        dataset_style_desc = first_curve[style_key]
        
        # Get color and style for this dataset
        dataset_color = color_map[dataset_hue_desc]
        dataset_style = style_map[dataset_style_desc]
        
        interpolated_tprs = np.zeros((n_curves, common_fpr.shape[0]))
        interpolated_thresholds = np.zeros((n_curves, common_fpr.shape[0]))
        training_thresholds = np.full(n_curves, np.nan)
        aucs = []

        # Plot individual curves for this dataset
        for i, (test_key, roc_data) in enumerate(curves.items()):
            fpr = roc_data["fpr"]
            tpr = roc_data["tpr"]
            thresholds = roc_data["thresholds"]
            if "training_threshold" in roc_data:
                training_thresholds[i] = roc_data["training_threshold"]

            # Calculate AUC
            auc = np.trapz(tpr, fpr)
            aucs.append(auc)

            # Create interpolation function
            interpolated_tpr = np.interp(common_fpr, fpr, tpr)
            interpolated_tpr[0] = 0
            interpolated_tprs[i] = interpolated_tpr

            interpolated_threshold = np.interp(common_fpr, fpr, thresholds)
            interpolated_thresholds[i] = interpolated_threshold

            # Plot individual curve with lighter version of dataset color and style
            if not mean_curves_only:
                ax.plot(
                    fpr,
                    tpr,
                    color=dataset_color,
                    linestyle=dataset_style,
                    alpha=0.3,
                    linewidth=1,
                    label=None,
                )

        # Calculate and plot average ROC curve for this dataset
        mean_tpr: np.ndarray
        mean_fpr: np.ndarray
        if len(interpolated_tprs) > 1:
            avg_func = np.mean if average == "mean" else np.median
            mean_tpr = avg_func(interpolated_tprs, axis=0)
            mean_fpr = common_fpr
            mean_tprs[dataset_idx] = mean_tpr
            std_tpr = np.std(interpolated_tprs, axis=0)
            mean_auc = scipy.integrate.trapezoid(mean_tpr, mean_fpr)
            ci = quick_ci95(aucs)

            # Create legend label with hue and style info
            legend_label = f"{dataset_hue_desc} → {dataset_style_desc}, N={len(curves)} AUC CI: ({mean_auc-ci:.3f}|{mean_auc:.3f}|{mean_auc+ci:.3f})"

            # Plot mean curve for this dataset
            ax.plot(
                mean_fpr,
                mean_tpr,
                color=dataset_color,
                linestyle=dataset_style,
                linewidth=3,
                label=legend_label,
            )

            # Add confidence interval for this dataset
            if add_ci_shading:
                ax.fill_between(
                    mean_fpr,
                    np.clip(mean_tpr - std_tpr, 0, 1),
                    np.clip(mean_tpr + std_tpr, 0, 1),
                    alpha=0.15,
                    color=dataset_color,
                )
        elif len(interpolated_tprs) == 1:
            # Single curve for this dataset
            mean_tpr = interpolated_tprs[0]
            mean_fpr = common_fpr
            mean_auc = aucs[0]
            legend_label = f"{dataset_hue_desc} → {dataset_style_desc} (AUC = {mean_auc:.3f})"
            ax.plot(
                mean_fpr,
                mean_tpr,
                color=dataset_color,
                linestyle=dataset_style,
                linewidth=3,
                alpha=0.9,
                label=legend_label,
            )

        #MARK: WASA95 / threshold
        if fpr_to_mark is not None:
            # assume the keys will match the legend key
            dataset_fpr_to_mark = fpr_to_mark[dataset] \
                if isinstance(fpr_to_mark, dict) \
                else fpr_to_mark
            ax.axvline(x=dataset_fpr_to_mark,)
            fpr_idx = np.searchsorted(mean_fpr, dataset_fpr_to_mark)
            tpr_at_fpr_05 = mean_tpr[fpr_idx]
            ax.axhline(
                y=tpr_at_fpr_05, xmin=0.0, xmax=dataset_fpr_to_mark,
                color=dataset_color,
                linestyle=dataset_style,
                label=f"{dataset_hue_desc} → {dataset_style_desc} @ FPR={dataset_fpr_to_mark:.2f}: TPR={tpr_at_fpr_05:.2f}"
            )

    # Add diagonal line for random classifier
    ax.plot(
        [0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random Classifier"
    )

    # Formatting
    ax.set_xlabel(
        "Wake scored as NREM or REM (False Positive Rate)", fontsize=axis_label_size
    )
    ax.set_ylabel(
        "Sleep scored as Sleep (True Positive Rate)", fontsize=axis_label_size
    )
    
    # Update title to reflect hue and style choices
    title_suffix = f" (Color: {hue.title()}, Style: {style.title()})"
    ax.set_title(title + title_suffix, fontsize=title_size, fontweight="bold")
    
    # Changed: Position legend outside the plot on the right side
    move_legend_to_side(ax, side="right", stretch=True)
    
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Changed: Use subplots_adjust to control layout - ensure plot gets 60% of horizontal space
    plt.subplots_adjust(right=0.75)  # Plot area ends at 75% of figure width, leaving 25% for legend
    plt.tight_layout(rect=[0, 0, 0.75, 1])  # Tight layout only applies to the plot area (left 75%)
    
    # Keep the AUC difference plot as before
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    auc_diffs = np.diff(mean_tprs, axis=0)
    auc_deltas = np.trapz(auc_diffs, common_fpr, axis=1)  # Calculate AUC delta
    print(auc_deltas)
    curve_keys = list(map(lambda s: s.split(' ')[0], dataset_curves.keys()))
    dataset_colors_list = [color_map[parse_dataset_key(key)[0 if hue == "train" else 1]] for key in dataset_curves.keys()]
    
    for i in range(auc_diffs.shape[0]):
        dataset_color = dataset_colors_list[(i+1) % len(dataset_colors_list)]
        auc_diffs_pos = np.clip(auc_diffs[i], 0, None)
        auc_area_pos = np.trapz(auc_diffs_pos, common_fpr)
        auc_diffs_neg = np.clip(auc_diffs[i], None, 0)
        auc_area_neg = -np.trapz(auc_diffs_neg, common_fpr)
        ax2.fill_between(
            common_fpr,
            auc_diffs_pos,
            color='green',
            alpha=0.15,
        )
        ax2.fill_between(
            common_fpr,
            auc_diffs_neg,
            color='red',
            alpha=0.15,
        )
        ax2.plot(common_fpr,
                 auc_diffs[i],
                 c=dataset_color,
                 alpha=0.7,
                 label=f"{curve_keys[i]}->{curve_keys[i+1]}: {auc_deltas[i]:.4f} = ({auc_area_pos:.4f} - {auc_area_neg:.4f})")
        ax2.legend()
        fig2.show()

    return fig, ax

def plot_accelerometer_data_summary(
    raw_accelerometer_data=None,
    raw_accelerometer_data_delta_t=None,
    resampled_accelerometer_data=None,
    resampled_accelerometer_data_delta_t=None,
    raw_psg_data=None,
    raw_psg_data_delta_t=None,
    sleep_wake_psg_data=None,
    sleep_wake_psg_data_delta_t=None,
    norm=None,
    jerk=None,
    freq_norm=None,
    t_norm=None,
    Sxx_norm=None,
    freq_jerk=None,
    t_jerk=None,
    Sxx_jerk=None,
    mksize=1,
    original_frequency_accel=50,
    expected_frequency_accel=50,
    figsize=(15, 1.5 * 14),
    save_fig=False,
    show_fig=True,
    fig_name="accelerometer_data_plot.pdf",
    fig_title=None,
    timestamp_col=TIMESTAMP_COL,
    x_col=X_COL,
    y_col=Y_COL,
    z_col=Z_COL,
    delta_t_col=DELTA_T_COL,
    psg_col=PSG_COL,
    sleep_class_label=SLEEP_CLASS_LABEL,
    wake_class_label=WAKE_CLASS_LABEL,
    original_psg_dt=PSG_DT,
    expected_psg_dt=PSG_DT,
):
    """
        Plot a summary of accelerometer and PSG data for a subject.
        This function creates a series of subplots to visualize raw and resampled accelerometer data, as well as raw and resampled PSG data.
        It also includes the norm and jerk calculations, their spectrograms, and delta time plots for both accelerometer and PSG data.
    Parameters:
        - raw_accelerometer_data: DataFrame containing raw accelerometer data.
        - raw_accelerometer_data_delta_t: DataFrame containing delta time for raw accelerometer data.
        - resampled_accelerometer_data: DataFrame containing resampled accelerometer data.
        - resampled_accelerometer_data_delta_t: DataFrame containing delta time for resampled accelerometer data.
        - raw_psg_data: DataFrame containing raw PSG data.
        - raw_psg_data_delta_t: DataFrame containing delta time for raw PSG data.
        - sleep_wake_psg_data: DataFrame containing sleep/wake PSG data.
        - sleep_wake_psg_data_delta_t: DataFrame containing delta time for sleep/wake PSG data.
        - norm: Array of norm values calculated from the accelerometer data.
        - jerk: Array of jerk values calculated from the accelerometer data.
        - freq_norm: Frequencies for the norm spectrogram.
        - t_norm: Time vector for the norm spectrogram.
        - Sxx_norm: Spectrogram of the norm values.
        - freq_jerk: Frequencies for the jerk spectrogram.
        - t_jerk: Time vector for the jerk spectrogram.
        - Sxx_jerk: Spectrogram of the jerk values.
        - mksize: Marker size for the plots.
        - original_frequency_accel: Original sampling frequency of the accelerometer data.
        - expected_frequency_accel: Expected sampling frequency of the resampled accelerometer data.
        - figsize: Size of the figure for the plots.
        - save_fig: Boolean indicating whether to save the figure.
        - show_fig: Boolean indicating whether to display the figure.
        - fig_name: Name of the file to save the figure.
        - timestamp_col: Name of the timestamp column in the DataFrame.
        - x_col: Name of the X-axis column in the DataFrame.
        - y_col: Name of the Y-axis column in the DataFrame.
        - z_col: Name of the Z-axis column in the DataFrame.
        - delta_t_col: Name of the delta time column in the DataFrame.
        - psg_col: Name of the PSG column in the DataFrame.
        - sleep_class_label: Label for the sleep class in the PSG data.
        - wake_class_label: Label for the wake class in the PSG data.
        - original_psg_dt: Original delta time for the PSG data.
        - expected_psg_dt: Expected delta time for the resampled PSG data.
    Returns:
        - None: Displays or saves the figure with the plots.
    """
    has_raw = raw_accelerometer_data is not None and not raw_accelerometer_data.empty
    has_resampled = (
        resampled_accelerometer_data is not None
        and not resampled_accelerometer_data.empty
    )
    has_raw_psg = raw_psg_data is not None and not raw_psg_data.empty
    has_sleep_wake_psg = (
        sleep_wake_psg_data is not None and not sleep_wake_psg_data.empty
    )
    has_raw_psg_delta_t = (
        raw_psg_data_delta_t is not None and not raw_psg_data_delta_t.empty
    )
    has_sleep_wake_psg_delta_t = (
        sleep_wake_psg_data_delta_t is not None
        and not sleep_wake_psg_data_delta_t.empty
    )
    has_raw_accelerometer_data_delta_t = (
        raw_accelerometer_data_delta_t is not None
        and not raw_accelerometer_data_delta_t.empty
    )
    has_resampled_accelerometer_data_delta_t = (
        resampled_accelerometer_data_delta_t is not None
        and not resampled_accelerometer_data_delta_t.empty
    )
    has_norm = norm is not None and len(norm) > 0
    has_jerk = jerk is not None and len(jerk) > 0
    has_freq_norm = freq_norm is not None and len(freq_norm) > 0
    has_t_norm = t_norm is not None and len(t_norm) > 0
    has_Sxx_norm = Sxx_norm is not None and Sxx_norm.size > 0
    has_freq_jerk = freq_jerk is not None and len(freq_jerk) > 0
    has_t_jerk = t_jerk is not None and len(t_jerk) > 0
    has_Sxx_jerk = Sxx_jerk is not None and Sxx_jerk.size > 0

    # figure out how many plots to add based on the data available
    fig, axs = plt.subplots(14, 1, figsize=figsize, sharex=True)
    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=16, fontweight="bold")

    # Raw accelerometer data
    if has_raw:
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[x_col],
            label="X-axis",
            color="tab:red",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[y_col],
            label="Y-axis",
            color="tab:green",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].plot(
            raw_accelerometer_data[timestamp_col],
            raw_accelerometer_data[z_col],
            label="Z-axis",
            color="tab:blue",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[0].legend(ncols=3, loc="upper right", bbox_to_anchor=(0.995, 1.4))
    axs[0].set_ylabel("Acceleration (g)")
    axs[0].set_title(f"Raw Accelerometer Data")
    axs[0].set_xlabel("Time (s)")

    # Delta time raw accelerometer data
    if has_raw_accelerometer_data_delta_t:
        axs[1].plot(
            raw_accelerometer_data_delta_t[timestamp_col],
            raw_accelerometer_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[1].axhline(
            y=1 / original_frequency_accel,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        axs[1].legend(loc="upper right")
    axs[1].set_ylabel("Delta Time (s)")
    axs[1].set_title(f"Delta Time Raw Accelerometer Data")
    axs[1].set_xlabel("Time (s)")

    # Raw PSG data
    if has_raw_psg:
        axs[2].plot(
            raw_psg_data[timestamp_col],
            raw_psg_data[psg_col],
            color="tab:purple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        yticks = axs[2].get_yticks()
        axs[2].set_ylim(min(yticks) - 0.5, max(yticks) + 0.5)
    axs[2].set_ylabel("PSG Signal")
    axs[2].set_title(f"Raw PSG Data")
    axs[2].set_xlabel("Time (s)")

    # Delta time raw PSG data
    if has_raw_psg_delta_t:
        axs[3].plot(
            raw_psg_data_delta_t[timestamp_col],
            raw_psg_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[3].axhline(
            y=original_psg_dt,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        axs[3].legend(loc="upper right")
        # Check if there are any delta_t values outside the expected range for raw PSG data
        if (raw_psg_data_delta_t[delta_t_col] < 0.8 * original_psg_dt).any() or (
            raw_psg_data_delta_t[delta_t_col] > 1.2 * original_psg_dt
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[3].set_ylim(0.8 * original_psg_dt, 1.2 * original_psg_dt)
    axs[3].set_ylabel("Delta Time (s)")
    axs[3].set_title(f"Delta Time Raw PSG Data")
    axs[3].set_xlabel("Time (s)")

    # Resampled accelerometer data
    if has_resampled:
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[x_col],
            label="X-axis",
            color="tab:red",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[y_col],
            label="Y-axis",
            color="tab:green",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[4].plot(
            resampled_accelerometer_data[timestamp_col],
            resampled_accelerometer_data[z_col],
            label="Z-axis",
            color="tab:blue",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
    axs[4].set_ylabel("Acceleration (g)")
    axs[4].set_title(f"Resampled Accelerometer Data at {expected_frequency_accel} Hz")

    # Delta time for resampled data
    if has_resampled_accelerometer_data_delta_t:
        axs[5].plot(
            resampled_accelerometer_data_delta_t[timestamp_col],
            resampled_accelerometer_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[5].set_xlabel("Time (s)")
        axs[5].set_ylabel("Delta Time (s)")
        axs[5].axhline(
            y=1 / expected_frequency_accel,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        if (
            resampled_accelerometer_data_delta_t[delta_t_col]
            < 0.8 * (1.0 / expected_frequency_accel)
        ).any() or (
            resampled_accelerometer_data_delta_t[delta_t_col]
            > 1.2 * (1.0 / expected_frequency_accel)
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[5].set_ylim(
                0.8 * (1.0 / expected_frequency_accel),
                1.2 * (1.0 / expected_frequency_accel),
            )
    axs[5].set_title(f"Delta Time Resampled Accelerometer Data")

    # Sleep/Wake PSG data
    if has_sleep_wake_psg:
        axs[6].plot(
            sleep_wake_psg_data[timestamp_col],
            sleep_wake_psg_data[psg_col],
            color="tab:purple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        yticks = [-1, 0, 1]
        ytick_labels = [
            (
                "Sleep"
                if y == sleep_class_label
                else "Wake" if y == wake_class_label else "Mask"
            )
            for y in yticks
        ]
        axs[6].set_yticks(yticks)
        axs[6].set_yticklabels(ytick_labels)
    axs[6].set_ylim(-1.5, 1.5)
    axs[6].set_title(f"Sleep/Wake PSG Data")
    axs[6].set_xlabel("Time (s)")

    # Delta time for sleep/wake PSG data
    if has_sleep_wake_psg_delta_t:
        axs[7].plot(
            sleep_wake_psg_data_delta_t[timestamp_col],
            sleep_wake_psg_data_delta_t[delta_t_col],
            color="k",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[7].axhline(
            y=expected_psg_dt,
            color="r",
            linestyle="--",
            label=r"Expected $\Delta t$",
        )
        if (sleep_wake_psg_data_delta_t[delta_t_col] < 0.8 * expected_psg_dt).any() or (
            sleep_wake_psg_data_delta_t[delta_t_col] > 1.2 * expected_psg_dt
        ).any():
            print("Warning: Some delta_t values are outside the expected range.")
        else:
            axs[7].set_ylim(0.8 * expected_psg_dt, 1.2 * expected_psg_dt)
    axs[7].set_xlabel("Time (s)")
    axs[7].set_ylabel("Delta Time (s)")

    if has_norm:
        # Norm
        axs[8].plot(
            resampled_accelerometer_data[timestamp_col],
            norm,
            color="mediumseagreen",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
        axs[8].axhline(y=1.0, color="r", linestyle="--", label="Norm = 1g")
        axs[8].legend(loc="upper right")
    axs[8].set_title(f"Norm of Resampled Accelerometer Data")
    axs[8].set_ylabel("Norm (g)")
    axs[8].set_xlabel("Time (s)")

    # Spectrogram of norm
    if has_Sxx_norm and has_freq_norm and has_t_norm:
        logPS_norm = rescale_spectrogram(Sxx_norm)
        vmin = np.percentile(logPS_norm, 25)
        vmax = np.percentile(logPS_norm, 99)

        axs[9].pcolormesh(
            t_norm,
            freq_norm,
            logPS_norm,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )

        # Spectrogram of norm but focused between 0 and 2 Hz
        focused_freq_mask = (freq_norm >= 0) & (freq_norm <= 2)
        logPS_norm = logPS_norm[focused_freq_mask, :]
        freq_norm = freq_norm[focused_freq_mask]
        t_norm = t_norm[
            : logPS_norm.shape[1]
        ]  # Ensure time vector matches the spectrogram shape
        vmin = np.percentile(logPS_norm, 25)
        vmax = np.percentile(logPS_norm, 99)

        axs[10].pcolormesh(
            t_norm,
            freq_norm,
            logPS_norm,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )
    axs[9].set_ylabel("Frequency (Hz)")
    axs[9].set_xlabel("Time (s)")
    axs[9].set_title(f"Spectrogram of Norm")
    axs[10].set_ylabel("Frequency (Hz)")
    axs[10].set_xlabel("Time (s)")
    axs[10].set_ylim(0, 2)  # Focus on low frequencies
    axs[10].set_title(f"Spectrogram of Norm (0-2 Hz)")

    # Jerk
    if has_jerk:
        axs[11].plot(
            resampled_accelerometer_data[timestamp_col],
            jerk,
            color="mediumpurple",
            linestyle="None",
            marker="o",
            markersize=mksize,
        )
    axs[11].set_ylabel("Jerk (g/s)")
    axs[11].set_xlabel("Time (s)")
    axs[11].set_title(f"Jerk of Resampled Accelerometer Data")

    # Spectrogram of jerk
    if has_Sxx_jerk and has_freq_jerk and has_t_jerk:
        logPS_jerk = rescale_spectrogram(Sxx_jerk)
        vmin = np.percentile(logPS_jerk, 25)
        vmax = np.percentile(logPS_jerk, 99)

        axs[12].pcolormesh(
            t_jerk,
            freq_jerk,
            logPS_jerk,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )

        # Spectrogram of jerk but focused between 0 and 2 Hz
        focused_freq_mask = (freq_jerk >= 0) & (freq_jerk <= 2)
        logPS_jerk = logPS_jerk[focused_freq_mask, :]
        freq_jerk = freq_jerk[focused_freq_mask]
        t_jerk = t_jerk[
            : logPS_jerk.shape[1]
        ]  # Ensure time vector matches the spectrogram shape
        vmin = np.percentile(logPS_jerk, 25)
        vmax = np.percentile(logPS_jerk, 99)

        axs[13].pcolormesh(
            t_jerk,
            freq_jerk,
            logPS_jerk,
            shading="gouraud",
            cmap="YlOrBr_r",
            vmin=vmin,
            vmax=vmax,
        )
    axs[12].set_ylabel("Frequency (Hz)")
    axs[12].set_xlabel("Time (s)")
    axs[12].set_title(f"Spectrogram of Jerk")
    axs[13].set_ylabel("Frequency (Hz)")
    axs[13].set_xlabel("Time (s)")
    axs[13].set_ylim(0, 2)  # Focus on low frequencies
    axs[13].set_title(f"Spectrogram of Jerk (0-2 Hz)")

    plt.tight_layout()

    if save_fig:
        fig.savefig(fig_name, bbox_inches="tight", dpi=350)
        print(f"Figure saved as {fig_name}")

    if show_fig:
        plt.show()

    plt.close(fig)

def plot_hypnogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    threshold: float | None = None,
    time_axis: np.ndarray | None = None,
    class_labels: list[str] = [WAKE_CLASS_LABEL, SLEEP_CLASS_LABEL],
    title: str | None = None,
    ax: plt.Axes | None = None,
    proba_ax: plt.Axes | None = None,
    saveto: str | Path | None = None,
):
    has_proba = y_proba is not None
    if has_proba and proba_ax is None:
        fig, (ax, proba_ax) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    elif ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(15, 4))
    else:
        fig = ax.figure
    time_axis = (time_axis if time_axis is not None else np.arange(len(y_true)))
    ax.step(time_axis, y_true, where="post", label="True", linewidth=2)
    ax.step(time_axis, y_pred, where="post", label="Predicted", linewidth=2)
    ax.set_yticks(np.arange(len(class_labels)))
    ax.set_yticklabels(class_labels)
    ax.set_ylim(-0.5, len(class_labels) + 0.5)

    ax.set_xlabel("Time (epochs)")
    ax.set_ylabel("Sleep Stage")

    if has_proba:
        proba_ax.plot(time_axis, y_proba, label="Predicted Probability", color="C2")
        if threshold is not None:
            proba_ax.axhline(
                y=threshold, color="r", linestyle="--", label="Decision Threshold"
            )
        proba_ax.set_ylim(-0.05, 1.05)
        proba_ax.set_ylabel("Sleep Probability")
        proba_ax.set_xlabel("Time (epochs)")
        proba_ax.legend()
    ax.legend()
    if title is not None:
        fig.suptitle(title, fontsize=16, fontweight="bold")
    plt.tight_layout()
    if saveto is not None:
        fig.savefig(saveto, bbox_inches="tight", dpi=300)
        print(f"Figure saved as {saveto}")
    else:
        plt.show()
    plt.close(fig)

    return fig, ax, proba_ax if has_proba else None
    


def plot_smoothing_effects(
    resampled_accelerometer_data_no_smoothing,
    motion_result_no_smoothing,
    resampled_accelerometer_data_smoothing,
    motion_result_smoothing,
    subject_id,
    fig_save_location,
    save_fig=True,
    show_fig=False,
):
    """
    Plot the effects of smoothing on motion extraction.

    Parameters:
    -----------
    resampled_accelerometer_data_no_smoothing : pd.DataFrame
        Accelerometer data without smoothing
    motion_result_no_smoothing : dict
        Motion analysis results without smoothing
    resampled_accelerometer_data_smoothing : pd.DataFrame
        Accelerometer data with smoothing
    motion_result_smoothing : dict
        Motion analysis results with smoothing
    subject_id : str
        Subject identifier
    fig_save_location : str
        Directory to save the figure
    save_fig : bool, optional
        Whether to save the figure (default: True)
    show_fig : bool, optional
        Whether to display the figure (default: False)
    """
    fig, axs = plt.subplots(6, 2, figsize=(12 * 2, 2 * 4), sharex=True)

    # Left column - No smoothing
    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[X_COL],
        label="X",
        alpha=0.7,
    )
    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[Y_COL],
        label="Y",
        alpha=0.7,
    )
    axs[0, 0].plot(
        resampled_accelerometer_data_no_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_no_smoothing[Z_COL],
        label="Z",
        alpha=0.7,
    )
    axs[0, 0].set_title("Accelerometer resampling without smoothing")
    axs[0, 0].set_ylabel("Acceleration (g)")
    axs[0, 0].legend()

    # Full spectrogram
    axs[1, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_full"],
        motion_result_no_smoothing["p_full"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[1, 0].set_ylabel("Frequency (Hz)")
    axs[1, 0].set_xlabel("Time (s)")
    axs[1, 0].set_title("Full Spectrogram")

    # HR spectrogram
    axs[2, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_hr"],
        motion_result_no_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[2, 0].set_ylabel("Frequency (Hz)")
    axs[2, 0].set_xlabel("Time (s)")
    axs[2, 0].set_title("HR Spectrogram")

    # HR spectrogram + found peaks
    axs[3, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_hr"],
        motion_result_no_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[3, 0].scatter(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["HR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="HR Peaks",
        alpha=0.5,
    )
    axs[3, 0].set_ylabel("Frequency (Hz)")
    axs[3, 0].set_xlabel("Time (s)")
    axs[3, 0].set_title("HR Spectrogram + Peaks")

    # BR spectrogram
    axs[4, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_breathing"],
        motion_result_no_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[4, 0].set_ylabel("Frequency (Hz)")
    axs[4, 0].set_xlabel("Time (s)")
    axs[4, 0].set_title("BR Spectrogram")

    # BR spectrogram + found peaks
    axs[5, 0].pcolormesh(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["f_breathing"],
        motion_result_no_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[5, 0].scatter(
        motion_result_no_smoothing["t_spec"],
        motion_result_no_smoothing["BR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="BR Peaks",
        alpha=0.5,
    )
    axs[5, 0].set_ylabel("Frequency (Hz)")
    axs[5, 0].set_xlabel("Time (s)")
    axs[5, 0].set_title("BR Spectrogram + Peaks")

    # Right column - With smoothing
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[X_COL],
        label="X",
        alpha=0.7,
    )
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[Y_COL],
        label="Y",
        alpha=0.7,
    )
    axs[0, 1].plot(
        resampled_accelerometer_data_smoothing[TIMESTAMP_COL],
        resampled_accelerometer_data_smoothing[Z_COL],
        label="Z",
        alpha=0.7,
    )
    axs[0, 1].set_title("Accelerometer resampling with smoothing")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_ylabel("Acceleration (g)")
    axs[0, 1].legend()

    # Full spectrogram
    axs[1, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_full"],
        motion_result_smoothing["p_full"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[1, 1].set_ylabel("Frequency (Hz)")
    axs[1, 1].set_xlabel("Time (s)")
    axs[1, 1].set_title("Full Spectrogram")

    # HR spectrogram
    axs[2, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_hr"],
        motion_result_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[2, 1].set_ylabel("Frequency (Hz)")
    axs[2, 1].set_xlabel("Time (s)")
    axs[2, 1].set_title("HR Spectrogram")

    # HR spectrogram + found peaks
    axs[3, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_hr"],
        motion_result_smoothing["p_hr"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[3, 1].scatter(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["HR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="HR Peaks",
        alpha=0.5,
    )
    axs[3, 1].set_ylabel("Frequency (Hz)")
    axs[3, 1].set_xlabel("Time (s)")
    axs[3, 1].set_title("HR Spectrogram + Peaks")

    # BR spectrogram
    axs[4, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_breathing"],
        motion_result_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[4, 1].set_ylabel("Frequency (Hz)")
    axs[4, 1].set_xlabel("Time (s)")
    axs[4, 1].set_title("BR Spectrogram")

    # BR spectrogram + found peaks
    axs[5, 1].pcolormesh(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["f_breathing"],
        motion_result_smoothing["p_breathing"],
        shading="gouraud",
        cmap="YlOrBr_r",
    )
    axs[5, 1].scatter(
        motion_result_smoothing["t_spec"],
        motion_result_smoothing["BR_smooth"] / 60,  # Convert to Hz
        c="deepskyblue",
        s=10,
        label="BR Peaks",
        alpha=0.5,
    )
    axs[5, 1].set_ylabel("Frequency (Hz)")
    axs[5, 1].set_xlabel("Time (s)")
    axs[5, 1].set_title("BR Spectrogram + Peaks")

    plt.tight_layout()

    if save_fig:
        plt.savefig(
            f"{fig_save_location}/subject_{subject_id}_smoothing_effects.png", dpi=350
        )
    if show_fig:
        plt.show()

    plt.close(fig)


def plot_subject_results(
    subject_id,
    accel_df: pd.DataFrame | None,
    features: np.ndarray | None,
    feature_times: np.ndarray,
    y_pred_prob: np.ndarray | None,
    true_psg: np.ndarray | None,
    num_classes: int,
    class_names: list,
    y_pred_class: np.ndarray = None,
    optimal_threshold=None,
    scorer: ThresholdFinder = None,
    save_path=None,
    dataset_name=None,
):
    """Create time series plots for a single subject."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    has_accel_df = accel_df is not None and not accel_df.empty
    has_features = features is not None and features.size > 0
    has_y_pred_prob = y_pred_prob is not None and len(y_pred_prob) > 0
    has_true_psg = true_psg is not None and len(true_psg) > 0
    has_y_pred_class = y_pred_class is not None
    has_threshold = optimal_threshold is not None

    named_plots = []
    if has_accel_df:
        named_plots.append("accel_df")
    if has_features:
        named_plots += ["breathing_rate", "heart_rate", "frequency_sum"]

    n_plots = 5
    if accel_df is not None:
        n_plots += 1 # Accelerometer data plot
    fig, axes = plt.subplots(n_plots, 1, figsize=(15, 2.5 * n_plots), sharex=True)
    # fig, axes = plt.subplot_mosaic(
    #     mosaic=[]
    # )

    # we can subtract 1 from each index when no accelerometer, to shift all the plots up
    idx_adj = 0 if accel_df is not None else 1
    # 1. Accelerometer data (x, y, z)
    if accel_df is not None:
        t, x, y, z = (
            accel_df[TIMESTAMP_COL].values,
            accel_df[X_COL].values,
            accel_df[Y_COL].values,
            accel_df[Z_COL].values,
        )
        x_aligned = np.interp(feature_times, t, x)
        y_aligned = np.interp(feature_times, t, y)
        z_aligned = np.interp(feature_times, t, z)
        axes[0].plot(
            feature_times, x_aligned, "b-", alpha=0.7, label="X", linewidth=0.8
        )
        axes[0].plot(
            feature_times, y_aligned, "r-", alpha=0.7, label="Y", linewidth=0.8
        )
        axes[0].plot(
            feature_times, z_aligned, "g-", alpha=0.7, label="Z", linewidth=0.8
        )
        axes[0].legend(loc="upper right")
        axes[0].set_title("Accelerometer data")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylabel("Acceleration", fontsize=10)

    # 2. Heart rate
    hr_series = features[:, 3]
    axes[1 - idx_adj].plot(feature_times, hr_series, "r-", linewidth=1.5)
    axes[1 - idx_adj].set_ylabel("Heart Rate\n(bpm)", fontsize=10)
    axes[1 - idx_adj].grid(True, alpha=0.3)

    # 3. Breathing rate
    br_series = features[:, 1]
    axes[2 - idx_adj].plot(feature_times, br_series, "c-", linewidth=1.5)
    axes[2 - idx_adj].set_ylabel("Breathing Rate\n(breaths/min)", fontsize=10)
    axes[2 - idx_adj].grid(True, alpha=0.3)

    # 4. Frequency sum
    freq_sum_series = features[:, 0]
    axes[3 - idx_adj].plot(feature_times, freq_sum_series, "m-", linewidth=1.5)
    axes[3 - idx_adj].set_ylabel("Frequency Sum\n(normalized)", fontsize=10)
    axes[3 - idx_adj].grid(True, alpha=0.3)

    if features.shape[1] > 3:
        # 5. Breathing rate standard deviation as a blue bar, like an error bar
        br_std_series = features[:, 3]
        axes[2 - idx_adj].fill_between(
            feature_times,
            br_series - br_std_series,
            br_series + br_std_series,
            color="blue",
            alpha=0.3,
            label="BR Std",
        )

        # 6. Heart rate standard deviation
        hr_std_series = features[:, 4]
        axes[1 - idx_adj].fill_between(
            feature_times,
            hr_series - hr_std_series,
            hr_series + hr_std_series,
            color="black",
            alpha=0.3,
            label="HR Std",
        )

    if num_classes <= 2:
        # Binary: probability of sleep
        output_times = feature_times[::len(feature_times)//len(y_pred_prob)]
        axes[4 - idx_adj].plot(output_times, y_pred_prob, "k-", linewidth=1.5)
        axes[4 - idx_adj].set_ylabel("P(Sleep)", fontsize=10)
        axes[4 - idx_adj].set_ylim(-0.05, 1.05)
        axes[4 - idx_adj].grid(True, alpha=0.3)

        # PSG ground truth
        if true_psg is not None:
            axes[4 - idx_adj].step(
                output_times,
                true_psg,
                where="post",
                color="purple",
                linewidth=1.5,
                label="PSG Label",
            )
            axes[4 - idx_adj].legend(loc="upper right")
        if scorer is not None:
            optimal_threshold = scorer.thresholds[0]
        if optimal_threshold is not None:
            axes[4 - idx_adj].axhline(optimal_threshold,
                            color='tab:orange',
                            linestyle='--',
                            linewidth=1.5,
                            label='Training set best threshold')
            y_pred_class = y_pred_class or y_pred_prob > optimal_threshold
            axes[4 - idx_adj].step(output_times,
                         y_pred_class,
                         where='post',
                         color='orange', linewidth=1.5, label='Prediction')
            axes[4 - idx_adj].legend(loc='upper right')
    else:
        # Multi-class: stacked probability plot
        colors = ["yellow", "lightblue", "darkblue", "red"]
        output_times = feature_times[::len(feature_times)//len(y_pred_prob)]
        axes[4 - idx_adj].stackplot(
            output_times,
            *[y_pred_prob[:, i] for i in range(num_classes)],
            colors=colors[:num_classes],
            labels=class_names,
            alpha=0.8,
        )
        axes[4 - idx_adj].set_ylabel("Class Probabilities", fontsize=10)
        axes[4 - idx_adj].set_ylim(0, 1)
        axes[4 - idx_adj].legend(loc="upper right", ncol=num_classes)
        axes[4 - idx_adj].grid(True, alpha=0.3)

        # PSG ground truth and predictions
        if true_psg is not None:
            print("Unique PSG labels:", np.unique(true_psg))

            axes[5 - idx_adj].step(
                output_times,
                true_psg,
                where="post",
                color="black",
                linewidth=2,
                label="PSG Truth",
                alpha=0.7,
            )

            if y_pred_class is None:
                y_pred_class = (np.argmax(y_pred_prob, axis=1) \
                    if scorer is None else scorer.predict(y_pred=y_pred_prob))
            axes[5 - idx_adj].step(
                output_times,
                y_pred_class,
                where="post",
                marker="1",
                color="red",
                linewidth=1.5,
                label="Prediction",
                alpha=0.9,
            )

            axes[5 - idx_adj].set_ylabel("Sleep Stage", fontsize=10)
            axes[5 - idx_adj].set_ylim(-0.5, num_classes - 0.5)
            axes[5 - idx_adj].set_yticks(list(range(num_classes)))
            axes[5 - idx_adj].set_yticklabels(class_names)
            axes[5 - idx_adj].legend(loc="upper right")
            axes[5 - idx_adj].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    title = f"Sleep Analysis - Subject {subject_id}"
    if dataset_name:
        title += f" (Dataset: {dataset_name})"
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def add_subplot_title(ax: plt.Axes, title: str, fontsize: int):
    """
    Add a title to the subplot with a specific font size.
    """
    ax.set_title(title, fontsize=fontsize, fontweight="bold", loc="left", pad=20)

def plot_sleep_wake_performance(cv_results: pd.DataFrame,
                                dataset_pretty_names: dict | None = None,
                                save_path=None):
    """Create box plots of sleep/wake performance metrics across all cross-validation folds."""
    # Group metrics by dataset
    train_datasets = cv_results["train_dataset"].unique()
    fig, axes = plt.subplots(nrows=2, 
                             ncols=len(train_datasets),
                             figsize=(15, 10),
                             sharex=True,
                             sharey=True)
    # if just 1 set, make the code below work by reshaping the (numpy array) axes
    if len(train_datasets) == 1:
        axes = axes[None, :]

    row_labels = ["A", "B"][:len(train_datasets)]
    subplot_title_size = 24
    axes[0, 0].set_xlim(0, 1)

    for i, train_dataset in enumerate(train_datasets):
        # Filter data for current train dataset
        train_data = cv_results[cv_results["train_dataset"] == train_dataset]

        pretty_set_names = [
            dataset_pretty_names.get(name, name) for name in train_dataset.split("+")
        ]
        pretty_train_name = "+".join(pretty_set_names)

        # Create pretty names for test datasets
        train_data_copy = train_data.copy()
        train_data_copy["test_dataset_pretty"] = train_data_copy["test_dataset"].map(
            dataset_pretty_names
        )

        # Wake accuracy histogram
        sns.histplot(
            data=train_data_copy,
            x="wake_accuracy",
            hue="test_dataset_pretty",
            bins=20,
            ax=axes[i, 0],
            alpha=0.7,
            kde=True,
        )
        add_subplot_title(
            axes[i, 0], title=f"{row_labels[i]}1", fontsize=subplot_title_size
        )
        axes[i, 0].set_xlabel("Wake Accuracy"
                              if i == (len(train_datasets) - 1)
                              else None)
        # Remove legend title if legend exists
        # legend = axes[i, 0].get_legend()
        # if legend:
        #     legend.set_title("")

        # Add mean lines for wake accuracy
        means = []
        stds = []
        for j, test_dataset in enumerate(train_data_copy["test_dataset_pretty"].unique()):
            subset = train_data_copy[train_data_copy["test_dataset_pretty"] == test_dataset]
            mean_val = subset["wake_accuracy"].mean()
            means.append(mean_val)
            std_val = subset["wake_accuracy"].std()
            stds.append(std_val)
            color = sns.color_palette("colorblind")[j]
            axes[i, 0].axvline(
                mean_val,
                color=color,
                linestyle="--",
                alpha=0.8,
                linewidth=2,
            )
        axes[i, 0].legend(
            [
                f"{test_dataset} ({mean:.2f} ± {std:.2f})"
                for test_dataset, mean, std in zip(
                    train_data_copy["test_dataset_pretty"].unique(), means, stds
                )
            ]
        )

        # Sleep accuracy histogram
        sns.histplot(
            data=train_data_copy,
            x="sleep_accuracy",
            hue="test_dataset_pretty",
            bins=20,
            ax=axes[i, 1],
            alpha=0.7,
            kde=True,
        )
        add_subplot_title(
            axes[i, 1], title=f"{row_labels[i]}2", fontsize=subplot_title_size
        )
        axes[i, 1].set_xlabel("Sleep Accuracy" if i == 1 else None)
        axes[i, 1].set_ylabel(None)
        # Remove legend title if legend exists
        # legend = axes[i, 1].get_legend()
        # if legend:
        #     legend.set_title("")

        # Add mean lines for sleep accuracy
        sleep_means = []
        sleep_stds = []
        for j, test_dataset in enumerate(train_data_copy["test_dataset_pretty"].unique()):
            subset = train_data_copy[train_data_copy["test_dataset_pretty"] == test_dataset]
            mean_val = subset["sleep_accuracy"].mean()
            sleep_means.append(mean_val)
            std_val = subset["sleep_accuracy"].std()
            sleep_stds.append(std_val)
            color = sns.color_palette("colorblind")[j]
            axes[i, 1].axvline(
                mean_val,
                color=color,
                linestyle="--",
                alpha=0.8,
                linewidth=2,
                label=f"{test_dataset} mean {mean_val:.2f}",
            )
        axes[i, 1].legend(
            [
                f"{test_dataset} ({mean:.2f} ± {std:.2f})"
                for test_dataset, mean, std in zip(
                    train_data_copy["test_dataset_pretty"].unique(), sleep_means, sleep_stds
                )
            ]
        )

    fig.tight_layout(pad=0.5)
    plt.savefig(save_path, dpi=300, bbox_inches="tight") if save_path else plt.show()

def plot_performance_histograms_complete(all_metrics, num_classes, class_names, save_path=None):
    """Create histograms of performance metrics across all cross-validation folds."""
    # Group metrics by dataset
    metrics_by_dataset = defaultdict(list)
    for m in all_metrics:
        dataset_name = m.get("test_dataset", "unknown")
        metrics_by_dataset[dataset_name].append(m)

    dataset_colors = sns.color_palette(
        "husl", len(metrics_by_dataset)
    )  # Generate distinct colors for datasets
    dataset_color_map = {
        dataset: color
        for dataset, color in zip(metrics_by_dataset.keys(), dataset_colors)
    }

    bins_to_use = np.arange(0, 1.01, 0.05)
    if num_classes == 2:
        # Binary classification histograms
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        for dataset_name, metrics in metrics_by_dataset.items():
            sleep_acc = [m["sleep_accuracy"] for m in metrics]
            wake_acc = [m["wake_accuracy"] for m in metrics]
            overall_acc = [m["overall_accuracy"] for m in metrics]
            color = dataset_color_map[dataset_name]

            dataset_label = f"{dataset_name} mean {np.mean(overall_acc):.2f} ± {np.std(overall_acc):.2f}"
            axes[0, 0].hist(
                sleep_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
                density=True
            )
            axes[0, 1].hist(
                wake_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
                density=True
            )
            axes[1, 1].hist(
                overall_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
                density=True
            )

            # plot the mean as a vertical dashed line at 60% opacity
            alpha = 0.6
            linestyle = "--"
            axes[0, 0].axvline(
                np.mean(sleep_acc), color=color, linestyle=linestyle, alpha=alpha
            )
            axes[0, 1].axvline(
                np.mean(wake_acc), color=color, linestyle=linestyle, alpha=alpha
            )
            axes[1, 1].axvline(
                np.mean(overall_acc), color=color, linestyle=linestyle, alpha=alpha
            )

        sleep_acc = np.array([m["sleep_accuracy"] for m in all_metrics])
        wake_acc = np.array([m["wake_accuracy"] for m in all_metrics])
        overall_acc = np.array([m["overall_accuracy"] for m in all_metrics])

        axes[0, 0].set_xlabel("Sleep Accuracy")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].set_title(
            f"Sleep Accuracy Distribution\nMean: {np.mean(sleep_acc):.3f} ± {np.std(sleep_acc):.3f}"
        )
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_xlabel("Wake Accuracy")
        axes[0, 1].set_ylabel("Count")
        axes[0, 1].set_title(
            f"Wake Accuracy Distribution\nMean: {np.mean(wake_acc):.3f} ± {np.std(wake_acc):.3f}"
        )
        axes[0, 1].grid(True, alpha=0.3)


        axes[1, 1].hist(
            overall_acc, bins=bins_to_use, alpha=0.7, color="red", edgecolor="black", density=True
        )
        axes[1, 1].set_xlabel("Overall Accuracy")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title(
            f"Overall Accuracy Distribution\nMean: {np.mean(overall_acc):.3f} ± {np.std(overall_acc):.3f}"
        )
        axes[1, 1].grid(True, alpha=0.3)

        for ax in axes.flatten():
            ax.legend(loc="upper right")
    else:
        # Multi-class histograms
        n_metrics = 2 + len(class_names)
        n_cols = 2
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        axes = axes.flatten()


        # Overall accuracy
        for dataset_name, metrics in metrics_by_dataset.items():
            overall_acc = [m["overall_accuracy"] for m in metrics]
            color = dataset_color_map[dataset_name]
            dataset_label = f"{dataset_name} mean {np.mean(overall_acc):.2f} ± {np.std(overall_acc):.2f}"
            axes[0].hist(
                overall_acc,
                bins=bins_to_use,
                alpha=0.5,
                color=color,
                edgecolor="black",
                label=dataset_label,
                density=True
            )
            axes[0].axvline(
                np.mean(overall_acc), color=color, linestyle="--", alpha=0.6
            )

        overall_acc = np.array([m["overall_accuracy"] for m in all_metrics])
        axes[0].set_xlabel("Overall Accuracy")
        axes[0].set_ylabel("Count")
        axes[0].set_title(
            f"Overall Accuracy Distribution\nMean: {np.mean(overall_acc):.3f} ± {np.std(overall_acc):.3f}"
        )
        axes[0].grid(True, alpha=0.3)

        # Per-class accuracies
        class_names = [*class_names, "sleep"]
        for i, class_name in enumerate(class_names):
            metric_key = f"{class_name.lower()}_accuracy"
            for dataset_name, metrics in metrics_by_dataset.items():
                if metric_key not in metrics[0]:
                    continue
                class_acc = [m[metric_key] for m in metrics]
                color = dataset_color_map[dataset_name]
                dataset_label = f"{dataset_name} mean {np.mean(class_acc):.2f} ± {np.std(class_acc):.2f}"
                axes[i + 1].hist(
                    class_acc,
                    bins=bins_to_use,
                    alpha=0.5,
                    color=color,
                    edgecolor="black",
                    label=dataset_label,
                    density=True
                )

            axes[i + 1].set_xlabel(f"{class_name} Accuracy")
            axes[i + 1].set_ylabel("Count")
            axes[i + 1].set_title(f"{class_name} Accuracy Distribution")
            axes[i + 1].grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(n_metrics, len(axes)):
            axes[i].set_visible(False)

        for ax in axes[:n_metrics]:
            ax.legend(loc="upper right")

    plt.suptitle("Cross-Validation Performance Metrics", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_data_alignment(
    subject_id: str,
    accelerometer_data: pd.DataFrame,
    psg_data: pd.DataFrame,
    binary_activity: List[int],
    original_overlap: float,
    best_shift_seconds: float,
    time_shift_seconds: List[float],
    overlaps: List[float],
    best_overlap: float,
    fig_save_dir: str,
    n_plots=5,
    wake_class_label='W',
    needs_mapping=False,
):
    unique_psg = psg_data[PSG_COL].unique()
    if needs_mapping:
        mapping = {label: idx for idx, label in enumerate(unique_psg)}
        psg_data[f'{PSG_COL}_numeric'] = psg_data[PSG_COL].apply(lambda x: mapping[x] if x in mapping else np.nan)
    else:
        psg_data[f'{PSG_COL}_numeric'] = psg_data[PSG_COL]
    min_x = best_shift_seconds - 500
    max_x = accelerometer_data[TIMESTAMP_COL].max() + best_shift_seconds + 500

    plt.style.use("default")
    fig, axs = plt.subplots(n_plots, 1, figsize=(25, n_plots * 3), sharex=False)
    # make all tick and label sizes larger
    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.tick_params(axis='both', which='minor', labelsize=14)
        ax.xaxis.label.set_size(18)
        ax.yaxis.label.set_size(18)
        ax.title.set_size(18)


    axs[0].plot(accelerometer_data[TIMESTAMP_COL], accelerometer_data[X_COL], label='X')
    axs[0].plot(accelerometer_data[TIMESTAMP_COL], accelerometer_data[Y_COL], label='Y')
    axs[0].plot(accelerometer_data[TIMESTAMP_COL], accelerometer_data[Z_COL], label='Z')
    axs[0].set_title(f'Accelerometer Data for Subject {subject_id}', fontsize=18)
    axs[0].set_ylabel('Acceleration')
    axs[0].set_xlim(min_x, max_x)
    axs[0].legend()
    axs[0].grid()

    # Wake periods
    wake_mask = psg_data[PSG_COL] == wake_class_label
    wake_starts = psg_data[TIMESTAMP_COL][wake_mask & (~wake_mask.shift(1, fill_value=False))]
    wake_ends = psg_data[TIMESTAMP_COL][wake_mask & (~wake_mask.shift(-1, fill_value=False))]
    for i in [0, 2, 4]:
        for start, end in zip(wake_starts, wake_ends):
            axs[i].axvspan(start, end, color='grey', alpha=0.3)
        wake_patch = Patch(color='grey', alpha=0.3, label='Wake Periods')
        axs[i].legend(handles=[wake_patch] + axs[i].get_legend_handles_labels()[0], loc='upper right')


    axs[1].plot(psg_data[TIMESTAMP_COL], psg_data[f'{PSG_COL}_numeric'], color='orange')
    axs[1].set_title(f'PSG Data for Subject {subject_id}', fontsize=18)
    axs[1].set_ylabel('PSG Stage')
    axs[1].set_xlabel('Time')
    axs[1].set_ylim(-0.5, len(unique_psg) + 0.5)
    axs[1].set_yticks(range(len(unique_psg)))
    axs[1].set_yticklabels(unique_psg)
    axs[1].set_xlim(min_x, max_x)
    axs[1].grid()
    print("finished plotting PSG")

    # Activity proxy
    axs[2].plot(accelerometer_data[TIMESTAMP_COL], binary_activity, color='green')
    axs[2].set_title(f'Activity for Subject {subject_id} - Overlap with Wake: {original_overlap:.2f}',
                     fontsize=18)
    axs[2].set_ylabel('Activity')
    axs[2].set_xlabel('Time')
    axs[2].set_xlim(min_x, max_x)
    axs[2].grid()
    print("finished plotting activity")

    axs[3].plot(time_shift_seconds, overlaps, marker='o')
    axs[3].set_title(f'Overlap between Activity and Wake vs. Time Shift for Subject {subject_id}',
                     fontsize=18)
    axs[3].set_xlabel('Activity time shift (seconds)')
    axs[3].set_ylabel('Overlap')
    axs[3].axvline(best_shift_seconds, color='red', linestyle='--', label='Selected Shift')
    axs[3].legend()
    axs[3].grid()
    print("finished plotting overlap vs shift")

    axs[4].plot(accelerometer_data[TIMESTAMP_COL] + best_shift_seconds, binary_activity, color='purple', label='Shifted Activity')
    axs[4].set_title(f'Best Alignment for Subject {subject_id} - Shift: {best_shift_seconds} seconds - Overlap: {best_overlap:.2f}',
                     fontsize=18)
    axs[4].set_ylabel('Binary Indicator')
    axs[4].set_xlabel('Time')
    axs[4].legend()
    axs[4].set_xlim(min_x, max_x)
    axs[4].grid()

    print(f"Saving alignment figure for subject {subject_id} to {fig_save_dir}")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_save_dir, f'{subject_id}_accel_psg.png'))
    plt.close()


def get_wake_periods(y_true, output_time):
    wake_mask = np.array(y_true) == WAKE_CLASS_LABEL
    wake_mask = wake_mask.astype(bool)
    # Find transitions: start when wake_mask goes from False to True, end when True to False
    wake_starts_idx = np.where(np.diff(wake_mask.astype(int)) == 1)[0] + 1
    wake_ends_idx = np.where(np.diff(wake_mask.astype(int)) == -1)[0] + 1
    # If wake starts at the beginning
    if wake_mask[0]:
        wake_starts_idx = np.insert(wake_starts_idx, 0, 0)
    # If wake ends at the last element
    if wake_mask[-1]:
        wake_ends_idx = np.append(wake_ends_idx, len(wake_mask) - 1)
    # Ensure indices are within bounds
    wake_starts_idx = wake_starts_idx[wake_starts_idx < len(output_time)]
    wake_ends_idx = wake_ends_idx[wake_ends_idx < len(output_time)]
    wake_starts = output_time[wake_starts_idx]
    wake_ends = output_time[wake_ends_idx]
    return wake_starts, wake_ends


def plot_data_alignment_comparison(
        input_time_original,
        freq_sum_original,
        output_time_original,
        y_true_original,
        input_time_aligned,
        freq_sum_aligned,
        output_time_aligned,
        y_true_aligned,
        binary_activity_original_time,
        binary_activity_original,
        binary_activity_aligned_time,
        binary_activity_aligned,
        subject_id: str,
        best_shift_seconds: float,
        fig_save_location: str,
        show_fig: bool = False,
        save_fig: bool = True
):

    plt.style.use("default")
    n_plots = 2
    fig, axs = plt.subplots(n_plots, 1, figsize=(25, n_plots * 5), sharex=True)

    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.tick_params(axis='both', which='minor', labelsize=14)
        ax.xaxis.label.set_size(18)
        ax.yaxis.label.set_size(18)
        ax.title.set_size(18)

    # Original plot
    axs[0].plot(input_time_original, freq_sum_original, label='Original Freq sum', color='blue')
    axs[0].step(binary_activity_original_time, binary_activity_original * np.max(freq_sum_original), label='Original Activity', where='post', color='tab:red', alpha=0.5)
    wake_starts, wake_ends = get_wake_periods(y_true_original, output_time_original)
    for start, end in zip(wake_starts, wake_ends):
        axs[0].axvspan(start, end, color='grey', alpha=0.3)
    wake_patch = Patch(color='grey', alpha=0.3, label='Wake Periods')
    axs[0].legend(handles=[wake_patch] + axs[0].get_legend_handles_labels()[0], loc='upper right')
    axs[0].set_title(f'Original Data for Subject {subject_id}', fontsize=18)
    axs[0].set_ylabel('Frequency Sum')
    axs[0].set_xlabel('Time (hours)')

    # Aligned plot
    axs[1].plot(input_time_aligned, freq_sum_aligned, label='Aligned Freq sum', color='blue')
    axs[1].step(binary_activity_aligned_time, binary_activity_aligned * np.max(freq_sum_aligned), label='Aligned Activity', where='post', color='tab:red', alpha=0.5)
    wake_starts, wake_ends = get_wake_periods(y_true_aligned, output_time_aligned)
    for start, end in zip(wake_starts, wake_ends):
        axs[1].axvspan(start, end, color='grey', alpha=0.3)
    wake_patch = Patch(color='grey', alpha=0.3, label='Wake Periods')
    axs[1].legend(handles=[wake_patch] + axs[1].get_legend_handles_labels()[0], loc='upper right')
    axs[1].set_title(f'Aligned Data for Subject {subject_id}, shift: {best_shift_seconds} seconds', fontsize=18)
    axs[1].set_ylabel('Frequency Sum')
    axs[1].set_xlabel('Time (hours)')

    plt.tight_layout()

    if show_fig:
        plt.show()
    if save_fig:
        plt.savefig(f"{fig_save_location}/subject_{subject_id}_alignment_comparison.png", dpi=350)

def plot_hyperparameter_pareto_selection(
        trial_results: pd.DataFrame,
        pareto_mask: np.ndarray,
        best_trial_index: int,
        columns_to_plot: list[str],
        save_path: str | Path | None = None,
        axis_label_fontsize: int = 18,
        axis_tick_fontsize: int = 16,
):
    """
    Create a pairwise scatter plot matrix of accuracy metrics, highlighting 
    the Pareto front and the selected best trial.
    
    Parameters:
    -----------
    trial_results : pd.DataFrame
        DataFrame containing all trial results with accuracy columns
    pareto_mask : np.ndarray
        Boolean mask indicating which trials are on the Pareto front
    best_trial_index : int
        Index of the selected best trial to highlight
    columns_to_plot : list[str]
        List of column names to plot (e.g., accuracy metrics)
    save_path : str | Path | None
        Path to save the figure, if None will show the plot
    """
    n_metrics = len(columns_to_plot)
    
    # Create larger figure with more spacing
    fig, axes = plt.subplots(n_metrics, n_metrics, figsize=(16, 16))
    
    # Adjust spacing between subplots
    plt.subplots_adjust(hspace=0.3, wspace=0.3)
    
    # Create color mapping based on AUC if available
    if 'auc' in trial_results.columns:
        colors = trial_results['auc'].values
        colormap = 'winter'  # Changed from 'viridis'
    else:
        colors = 'lightblue'
        colormap = None
    
    # Create shorter labels for better readability
    short_labels = [col.replace('_accuracy', '') for col in columns_to_plot]
    
    for i in range(n_metrics):
        for j in range(n_metrics):
            ax = axes[i, j]
            
            if i == j:
                # Diagonal: histogram of the metric
                ax.hist(trial_results[columns_to_plot[i]], bins=20, alpha=0.7, color='lightblue')
                ax.set_xlabel(short_labels[i], fontsize=axis_label_fontsize)
                ax.set_ylabel('Count', fontsize=axis_label_fontsize)
                
                # Add vertical line for best trial
                best_value = trial_results.loc[best_trial_index, columns_to_plot[i]]
                ax.axvline(best_value, color='red', linestyle='--', linewidth=1)
                ax.tick_params(labelsize=axis_tick_fontsize)

                
            elif i > j:  # Lower triangle only
                # Off-diagonal: scatter plot
                x_col = columns_to_plot[j]
                y_col = columns_to_plot[i]
                
                # Plot all trials
                scatter = ax.scatter(
                    trial_results[x_col], 
                    trial_results[y_col], 
                    c=colors, 
                    cmap=colormap, 
                    alpha=0.6, 
                    s=25,
                    label='All Trials' if i == n_metrics-1 and j == 0 else ""
                )
                
                # Highlight Pareto front trials
                pareto_trials = trial_results[pareto_mask]
                pareto_scatter = ax.scatter(
                    pareto_trials[x_col], 
                    pareto_trials[y_col], 
                    facecolors='none', 
                    edgecolors='gray', 
                    s=50, 
                    linewidths=1.5,
                    alpha=0.75,
                    label='Pareto Front' if i == n_metrics-1 and j == 0 else ""
                )
                
                # Highlight the selected best trial
                best_x = trial_results.loc[best_trial_index, x_col]
                best_y = trial_results.loc[best_trial_index, y_col]
                best_scatter = ax.scatter(
                    best_x, 
                    best_y, 
                    color='red', 
                    s=80, 
                    marker='*', 
                    edgecolors='black', 
                    linewidths=1,
                    zorder=5,
                    label='Best Trial' if i == n_metrics-1 and j == 0 else ""
                )
                
                # Add crosshairs for the best trial
                ax.axvline(best_x, color='red', linestyle='--', alpha=0.7, linewidth=1)
                ax.axhline(best_y, color='red', linestyle='--', alpha=0.7, linewidth=1)
                
                ax.set_xlabel(short_labels[j], fontsize=axis_label_fontsize)
                ax.set_ylabel(short_labels[i], fontsize=axis_label_fontsize)
                ax.grid(True, alpha=0.3)
                
                # Improve tick formatting
                ax.tick_params(labelsize=axis_tick_fontsize)
                
            else:  # Upper triangle - hide these
                ax.set_visible(False)
    
    # Create legend in the upper right corner
    # Use one of the empty upper triangle spaces for the legend
    legend_ax = axes[0, -1]  # Top-right corner
    legend_ax.set_visible(True)
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.axis('off')
    
    # Create dummy scatter plots for legend
    legend_elements = [
        plt.scatter([], [], c='lightblue', s=25, alpha=0.6, label='All Trials'),
        plt.scatter([], [], facecolors='none', edgecolors='gray', s=50, 
                   linewidths=1.5, alpha=0.75, label='Pareto Front'),
        plt.scatter([], [], color='red', s=80, marker='*', edgecolors='black', 
                   linewidths=1, label='Best Trial')
    ]
    
    legend_ax.legend(handles=legend_elements, loc='center', fontsize=axis_tick_fontsize,
                    frameon=True, fancybox=True, shadow=True)
    
    # Add a colorbar if using AUC coloring
    if 'auc' in trial_results.columns and colormap:
        # Find a scatter plot to use for colorbar
        scatter_ax = None
        for i in range(n_metrics):
            for j in range(n_metrics):
                if i > j:
                    scatter_ax = axes[i, j]
                    break
            if scatter_ax:
                break
        
        if scatter_ax:
            # Create colorbar on the right side of the figure
            cbar = fig.colorbar(
                scatter, ax=axes.ravel().tolist(), 
                shrink=0.6, aspect=30, pad=0.02, 
                location='right', fraction=0.03,
            )
            cbar.set_label('AUC', rotation=270, labelpad=20, fontsize=axis_label_fontsize)
            cbar.ax.tick_params(labelsize=axis_tick_fontsize)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor='white')
        plt.close()
    else:
        plt.show()
    
    return fig, axes