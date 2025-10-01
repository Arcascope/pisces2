"""
We have a 1 figure budget to communicate the impact of the training data on the outcome on the testing set, but we can have multiple sub-figures.

This produces this single figure, with 5 sub-figures arranged in a (2, 2) array with 1 double-wide plot at the bottom.

---------------------------------
| LOO Wake Acc  | LOO Sleep Acc  |
---------------------------------
| LOO Wake / diagnosis | LOO ROC |
---------------------------------
| ------- L3O Wake Acc -------   |
---------------------------------
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import seaborn as sns
from matplotlib.lines import Line2D

import scipy
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.font_manager as fm
from cycler import cycler
import numpy as np

from pisces2.stats import quick_ci95
import pisces2.plotting as plotting
import pisces2.data_sets as pds

pisces_root = Path(__file__).parent.parent
results_base_dir = pisces_root / "paper_results"
results_dir = results_base_dir
tag = "final"
loo_results_dir = results_dir / f"LOO-{tag}"
loo_training_arts = loo_results_dir / "training_artifacts"
l3o_results_dir = results_dir / f"L3O-{tag}"
clinical_data_dir = pisces_root / "data" / "hf_cleaned"


def set_tag(new_tag: str):
    global tag, results_dir, loo_results_dir, loo_training_arts, l3o_results_dir
    tag = new_tag
    results_dir = results_base_dir
    loo_results_dir = results_dir / f"LOO-{tag}"
    loo_training_arts = loo_results_dir / "training_artifacts"
    l3o_results_dir = results_dir / f"L3O-{tag}"


@dataclass
class CSVBundle:
    loo: pd.DataFrame
    l3o: pd.DataFrame
    clinical_diagnoses: pd.DataFrame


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
            "loc": "upper left" if stretch else "center left",
        },
        "left": {
            "bbox_to_anchor": (-0.02, 1) if stretch else (-0.02, 0.5),
            "loc": "upper right" if stretch else "center right",
        },
        "top": {
            "bbox_to_anchor": (0.5, 1.02) if stretch else (0.5, 1.02),
            "loc": "lower center",
        },
        "bottom": {
            "bbox_to_anchor": (0.5, -0.02) if stretch else (0.5, -0.02),
            "loc": "upper center",
        },
    }

    config = configs[side]

    # Apply the configuration
    legend.set_bbox_to_anchor(config["bbox_to_anchor"])
    legend.set_loc(config["loc"])

    # For top/bottom placement with stretch, configure ncol for horizontal layout
    if side in ["top", "bottom"] and stretch:
        # Get number of legend entries to spread them horizontally
        handles, labels = ax.get_legend_handles_labels()
        legend.remove()  # Remove the old legend
        ax.legend(
            handles,
            labels,
            bbox_to_anchor=config["bbox_to_anchor"],
            loc=config["loc"],
            ncol=len(handles),
            title=legend.get_title().get_text(),
        )

    # Adjust layout to prevent clipping
    plt.tight_layout()


TRUE_SLEEP_COL = "true_sleep_minutes"
TST_ERROR_COL = "tst_error"


def plot_tst_bland_altman(
    cv_results: pd.DataFrame,
    true_sleep_col: str = TRUE_SLEEP_COL,
    tst_error_col: str = TST_ERROR_COL,
    palette: List[str] = None,
    axis: plt.Axes = None,
    add_title: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a Bland-Altman plot showing true sleep time on the x-axis and the difference between predicted and true sleep time on the y-axis.

    Parameters:
    -----------
    cv_results : pd.DataFrame
        DataFrame containing cross-validation results with true sleep and TST error columns.
    """
    if axis is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig, ax = axis.figure, axis

    # Define color and style mappers following the same pattern as plot_roc_curves
    cb_colors = set_colorblind_friendly_colors()

    # apply color based on the testing set
    def color_mapper(s: str):
        if "+" in s:
            return cb_colors[2]
        elif "Healthy" in s:
            return cb_colors[0]
        elif "Clinical" in s:
            return cb_colors[1]
        elif "DREAMT" in s:
            return cb_colors[6]
        else:
            return "#333333"

    # colors = {key: color_mapper(key) for key in np.unique(cv_results[""])}

    def style_mapper(s: str):
        if "Healthy" in s:
            return ":"
        else:
            return "-"

    def marker_mapper(s: str):
        marker_map = {"Healthy": "o", "Clinical": "s", "DREAMT": "^"}
        return marker_map.get(s, "o")

    # styles = ["-", ":"]
    # # apply style based on if clinical was included
    # styles = {
    #     key: styles[int("Test: Healthy" in key)]
    #     for i, key in enumerate(np.unique(cv_results["roc_legend_key"]))
    # }

    # # Create color and style maps for train and test datasets
    color_col = "train_dataset"
    style_col = "test_dataset"
    color_datasets = cv_results[color_col].unique()
    style_datasets = cv_results[style_col].unique()

    color_map = {ds: color_mapper(ds) for ds in color_datasets}
    test_style_map = {ds: style_mapper(ds) for ds in style_datasets}

    # Use palette if provided, otherwise use color mapper
    if palette is not None and isinstance(palette, dict):
        color_map.update(palette)

    # Scatter plot of true sleep vs TST error
    sns.scatterplot(
        data=cv_results,
        x=true_sleep_col,
        y=tst_error_col,
        style=style_col,
        hue=color_col,
        palette=color_map,
        markers={ds: marker_mapper(ds) for ds in style_datasets},
        ax=ax,
        alpha=0.6,
        edgecolor="w",
        s=50,
        legend=False,  # We'll create custom legend
    )

    # Plot mean lines and calculate statistics for legend
    legend_data = []

    # Group by both train and test datasets to get all combinations
    grouped = cv_results.groupby(["train_dataset", "test_dataset"])

    for (train_name, test_name), group in grouped:
        mean_y = group[tst_error_col].mean()
        ci = quick_ci95(group[tst_error_col])
        color = color_map.get(train_name, "#333333")

        # Plot mean line
        ax.axhline(
            y=mean_y,
            color=color,
            linestyle="-",
            linewidth=2,
        )

        # Add confidence interval shading
        ax.axhline(
            mean_y - ci,
            color=color,
            linestyle="--",
        )
        ax.axhline(
            mean_y + ci,
            color=color,
            linestyle="--",
        )

        # Store data for legend
        legend_data.append(
            {
                "train_dataset": train_name,
                "test_dataset": test_name,
                "mean_error": mean_y,
                "ci": ci,
                "color": color,
                "style": test_style_map.get(test_name, ":"),
            }
        )

    # Create custom legend below the plot
    legend_handles = []
    legend_labels = []

    # Sort legend data for consistent ordering
    legend_data.sort(key=lambda x: (x["train_dataset"], x["test_dataset"]))

    for item in legend_data:
        # Create legend handle
        handle = Line2D(
            [0],
            [0],
            color=item["color"],
            linestyle=item["style"],
            linewidth=2,
            marker=marker_mapper(item["test_dataset"]),
            markersize=6,
            markerfacecolor=item["color"],
            markeredgecolor="white",
            alpha=0.8,
        )

        # Create legend label with both training and testing info plus mean error
        label = f"Training: {item['train_dataset']}, Testing: {item['test_dataset']} | Mean Error: {item['mean_error']:.1f}±{item['ci']:.1f} min"

        legend_handles.append(handle)
        legend_labels.append(label)

    # Position legend below the plot
    legend = ax.legend(
        legend_handles,
        legend_labels,
        bbox_to_anchor=(0.5, -0.20),
        loc="upper center",
        ncol=1,
        frameon=True,
        fancybox=True,
        shadow=True,
        fontsize=15,
        title="Training Dataset (Color) & Testing Dataset | Mean TST Error",
    )

    # Style the legend box
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_edgecolor("gray")

    # Style the legend title
    legend.get_title().set_fontsize(17)
    legend.get_title().set_weight("bold")

    # Labels and title
    ax.set_xlabel("True Sleep Time (minutes)")
    ax.set_ylabel("True - Predicted Sleep")
    if add_title:
        ax.set_title("Bland-Altman Plot of TST Prediction Errors")

    return fig, ax


def plot_roc_curves(
    roc_curves,
    legend_pretty_names: Callable[[str], str],
    legend_color_map: Dict[str, str],
    legend_style_map: Dict[str, str],
    axis: plt.Axes,
    mean_curves_only: bool = False,
    add_ci_shading: bool = True,
    average: str = "mean",
    average_axis: str = "y",
):
    """
    Plot ROC curves for multiple test splits with average curve per dataset.

    Parameters:
    -----------
    roc_curves : dict
        Dictionary with test keys as keys and dict with 'fpr', 'tpr', 'thresholds', 'legend_key' as values.
    dataset_color_map : dict, optional
        Dictionary mapping dataset names to colors. If provided, overrides gradient coloring.
    figsize : tuple
        Figure size (width, height)
    title : str
        Plot title
    axis : plt.Axes, optional
        Matplotlib axis to plot on. If None, a new figure and axis are created.
    mean_curves_only : bool
        If True, only plot the mean ROC curves per dataset, not individual curves.
    add_ci_shading : bool
        If True, add shading for standard deviation around mean curves.
    average : str
        Method to average curves: 'mean' or 'median'
    average_axis : str
        Axis along which to average: 'x' or 'y'. Default is 'y', which averages TPR at common FPR points.

    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """

    fig, ax = axis.figure, axis

    # Group curves by dataset
    dataset_curves = {}
    for test_key, roc_data in roc_curves.items():
        if "test_dataset" in roc_data:
            roc_data["legend_key"] = roc_data["test_dataset"]
        dataset = roc_data.get("legend_key", "unknown")
        dataset = legend_pretty_names(dataset)
        if dataset not in dataset_curves:
            dataset_curves[dataset] = {}
        dataset_curves[dataset][test_key] = roc_data

    # Use provided color map or build a gradient color map
    # If user provides a color map, use it directly
    # Convert hex strings to RGBA if needed
    def to_rgba(color):
        import matplotlib.colors as mcolors

        return mcolors.to_rgba(color)

    legend_color_map = {k: to_rgba(v) for k, v in legend_color_map.items()}
    dataset_colors = [
        legend_color_map.get(ds, "#333333") for ds in dataset_curves.keys()
    ]

    # Common threshold points for interpolation (for averaging)
    # _prs = _tprs or _fprs depending on average_axis
    common_pr = np.linspace(0, 1, 1001)
    mean_prs = np.zeros((len(dataset_curves), common_pr.shape[0]))
    colors_used = []
    data_set_curve_list = list(dataset_curves.items())
    data_set_curve_list = sorted(data_set_curve_list, key=lambda x: x[0])[::-1]

    def interp(tpr, fpr):
        y = tpr if average_axis == "y" else fpr
        x = fpr if average_axis == "y" else tpr
        return np.interp(common_pr, x, y)

    # Process each dataset
    for dataset_idx, (dataset, curves) in enumerate(data_set_curve_list):
        n_curves = len(curves)
        dataset_color = legend_color_map.get(dataset, "#333333")
        interpolated_prs = np.zeros((n_curves, common_pr.shape[0]))
        interpolated_thresholds = np.zeros((n_curves, common_pr.shape[0]))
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
            auc = scipy.integrate.trapezoid(tpr, fpr)
            aucs.append(auc)

            # # Interpolate TPR at common FPR points for averaging
            # # Handle edge case where TPR might not start at 0 or end at 1
            # fpr[0] = 0.0
            # tpr[0] = 0.0
            # fpr[-1] = 1
            # tpr[-1] = 1

            # Create interpolation function
            interpolated_pr = interp(fpr=fpr, tpr=tpr)
            interpolated_threshold = interp(fpr=fpr, tpr=tpr)
            interpolated_pr[0] = 0
            interpolated_prs[i] = interpolated_pr

            interpolated_thresholds[i] = interpolated_threshold

            # Plot individual curve with lighter version of dataset color
            if not mean_curves_only:
                ax.plot(
                    fpr,
                    tpr,
                    color=dataset_color,
                    ls=legend_style_map.get(dataset, "-"),
                    alpha=0.3,
                    linewidth=1,
                    label=None,
                )

        # Calculate and plot average ROC curve for this dataset
        mean_pr: np.ndarray
        mean_fpr: np.ndarray
        if len(interpolated_prs) > 1:
            avg_func = np.mean if average == "mean" else np.median
            mean_pr = avg_func(interpolated_prs, axis=0)
            mean_y = mean_pr if average_axis == "y" else common_pr
            mean_x = common_pr if average_axis == "y" else mean_pr
            mean_prs[dataset_idx] = mean_pr
            std_tpr = np.std(interpolated_prs, axis=0)
            mean_auc = scipy.integrate.trapezoid(mean_y, mean_x)
            ci = quick_ci95(aucs)

            # Plot mean curve for this dataset
            ax.plot(
                mean_x,
                mean_y,
                color=dataset_color,
                linewidth=3,
                ls=legend_style_map.get(dataset, "-"),
                label=f"{dataset} AUC CI: ({mean_auc-ci:3f}|{mean_auc:.3f}|{mean_auc+ci:.3f})",
            )
            colors_used.append(dataset_color)

            # Add confidence interval for this dataset
            if add_ci_shading:
                ax.fill_between(
                    mean_x,
                    np.clip(mean_y - std_tpr, 0, 1),
                    np.clip(mean_y + std_tpr, 0, 1),
                    alpha=0.15,
                    color=dataset_color,
                )
        elif len(interpolated_prs) == 1:
            # Single curve for this dataset
            mean_tpr = interpolated_prs[0]
            mean_fpr = common_pr
            mean_auc = aucs[0]
            ax.plot(
                mean_fpr,
                mean_tpr,
                color=dataset_color,
                ls=legend_style_map.get(dataset, "-"),
                linewidth=3,
                alpha=0.9,
                label=f"{dataset} (AUC = {mean_auc:.2f})",
            )

    # Add diagonal line for random classifier
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random Classifier")

    # Formatting
    ax.set_xlabel("Wake scored as NREM or REM (False Positive Rate)")
    ax.set_ylabel("Sleep scored as Sleep (True Positive Rate)")

    # Changed: Position legend outside the plot on the right side
    # ax.legend(bbox_to_anchor=(0., 1.02, 1, .102), loc='lower left', mode='expand')
    ax.legend(loc="lower right")

    # ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Changed: Use subplots_adjust to control layout - ensure plot gets 60% of horizontal space
    # plt.subplots_adjust(right=0.75)  # Plot area ends at 75% of figure width, leaving 25% for legend
    # plt.tight_layout(rect=[0, 0, 0.75, 1])  # Tight layout only applies to the plot area (left 75%)

    fig2, ax2 = plt.subplots(figsize=(10, 8))
    auc_diffs = np.diff(mean_prs, axis=0)
    auc_deltas = scipy.integrate.trapezoid(
        auc_diffs, common_pr, axis=1
    )  # Calculate AUC delta
    curve_keys = list(map(lambda s: s.split(" ")[0], dataset_curves.keys()))
    for i in range(auc_diffs.shape[0]):
        dataset_color = dataset_colors[(i + 1) % len(dataset_colors)]
        auc_diffs_pos = np.clip(auc_diffs[i], 0, None)
        auc_area_pos = scipy.integrate.trapezoid(auc_diffs_pos, common_pr)
        auc_diffs_neg = np.clip(auc_diffs[i], None, 0)
        auc_area_neg = -scipy.integrate.trapezoid(auc_diffs_neg, common_pr)
        ax2.fill_between(
            common_pr,
            auc_diffs_pos,
            color="green",
            alpha=0.15,
        )
        ax2.fill_between(
            common_pr,
            auc_diffs_neg,
            color="red",
            alpha=0.15,
        )
        ax2.plot(
            common_pr,
            auc_diffs[i],
            c=dataset_color,
            alpha=0.7,
            label=f"{curve_keys[i]}->{curve_keys[i+1]}: {auc_deltas[i]:.4f} = ({auc_area_pos:.4f} - {auc_area_neg:.4f})",
        )
        ax2.legend()
        fig2.show()

    return fig, ax


def load_cached_model_in_out() -> pds.ModelIOBundle:
    healthy_clinical = pds.ModelIOBundle.from_npz(loo_training_arts / "cv_inputs_1.npz")
    dreamt = pds.ModelIOBundle.from_npz(loo_training_arts / "cv_inputs_6.npz")
    return pds.ModelIOBundle.combine([healthy_clinical, dreamt])



def load_rocs() -> dict:
    roc_csv = loo_results_dir / "roc_curves.npz"
    # dict
    roc_data = np.load(roc_csv, allow_pickle=True)["arr_0"].item()
    return roc_data


def load_csvs() -> CSVBundle:
    loo_csv = loo_results_dir / "cv_results_4_stages.csv"
    l3o_csv = l3o_results_dir / "lko_add_n_results_4_stages.csv"
    diagnosis_csv = (
        clinical_data_dir / "HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"
    )

    loo_df = pd.read_csv(loo_csv)  # if loo_csv.exists() else None
    l3o_df = pd.read_csv(l3o_csv)  # if l3o_csv.exists() else None
    diagnosis = pd.read_csv(diagnosis_csv)  # if diagnosis_csv.exists() else None
    if diagnosis is not None:
        # Standardize subject IDs to match those in the LOO results
        diagnosis["Subject"] = diagnosis["Subject"].str.replace("AWS", "AWS0")

    return CSVBundle(loo=loo_df, l3o=l3o_df, clinical_diagnoses=diagnosis)


OSA_COL = "OSA status"
N_ADDED_COL = "N added"
TRAINING_SET_COL = "Training Data Set"
TESTING_SET_COL = "Testing Data Set"
WSS_FPR_COL = "Wake Scored as Sleep (FPR)"
WAKE_ACC_COL = "Wake Accuracy"
DATA_SET_PRETTY_NAMES = {
    "walch_et_al": "Healthy",
    "hf_disordered": "Clinical",
    "hf_raw": "Clinical",
    "hf_cleaned": "Clinical",
    "dreamt": "DREAMT",
}


def enrich_csvs(bundle: CSVBundle) -> CSVBundle:
    bundle.loo = bundle.loo.merge(
        bundle.clinical_diagnoses, left_on="test_ids", right_on="Subject", how="left"
    )
    bundle.loo[OSA_COL] = bundle.loo[OSA_COL].map(
        {"mildosa": "Mild", "modosa": "Moderate", "sevosa": "Severe"}
    )

    bundle.loo[TRAINING_SET_COL] = bundle.loo["train_dataset"].map(
        lambda tds: " + ".join(
            map(lambda s: DATA_SET_PRETTY_NAMES.get(s, ""), tds.split("+"))
        )
    )
    bundle.loo[TESTING_SET_COL] = bundle.loo["test_dataset"].map(DATA_SET_PRETTY_NAMES)
    bundle.loo[WAKE_ACC_COL] = bundle.loo["wake_accuracy"]
    bundle.loo[WSS_FPR_COL] = 1 - bundle.loo["wake_accuracy"]

    bundle.l3o[N_ADDED_COL] = (
        bundle.l3o["roc_legend_key"].str.split(" ").map(lambda e: e[-1])
    )
    bundle.l3o[WAKE_ACC_COL] = bundle.l3o["wake_accuracy"]

    return bundle


def set_global_plotting_style():
    font_names = [f.name for f in fm.fontManager.ttflist]
    if "Arial" in font_names:
        font_family = "Arial"
    elif "Helvetica" in font_names:
        font_family = "Helvetica"
    else:
        font_family = "sans-serif"

    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.size"] = 20


def make_plot_pretty(ax, fontsize_labels=16, fontsize_ticks=14):
    """
    Apply Olivia's design guidelines to make matplotlib plots look more professional.

    Parameters:
    -----------
    ax : plt.Axes
        The matplotlib Axes object to be styled
    fontsize_labels : int
        Font size for x and y labels (default: 16)
    fontsize_ticks : int
        Font size for tick labels (default: 14)

    Returns:
    --------
    ax : plt.Axes
        The styled matplotlib Axes object
    """
    # Set font to Arial or Helvetica
    # Check if Arial is available, otherwise fall back to Helvetica or sans-serif

    # Turn off the top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Set font sizes for labels and ticks
    if ax.get_xlabel():
        ax.set_xlabel(ax.get_xlabel(), fontsize=fontsize_labels)
    if ax.get_ylabel():
        ax.set_ylabel(ax.get_ylabel(), fontsize=fontsize_labels)

    ax.tick_params(axis="both", which="major", labelsize=fontsize_ticks)

    # Remove grid if present
    ax.grid(False)

    # Automatically reposition the legend to avoid overlapping with data
    if ax.get_legend() is not None:
        ax.legend(frameon=False, loc="best")

    return ax


def set_colorblind_friendly_colors():
    """
    Set a colorblind-friendly color palette for the current matplotlib session.
    This uses a variant of the Okabe-Ito colorblind-friendly palette.
    """
    # Okabe-Ito colorblind-friendly palette
    colors = [
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#009E73",  # bluish green
        "#F0E442",  # yellow
        "#0072B2",  # blue
        "#D55E00",  # vermilion
        "#CC79A7",  # reddish purple
        "#000000",  # black
    ]

    plt.rcParams["axes.prop_cycle"] = cycler("color", colors)

    return colors


def save_figure(fig, filename, dpi=300):
    """
    Save a figure as a PNG with the specified DPI.

    Parameters:
    -----------
    fig : plt.Figure
        The figure to save
    filename : str
        The filename to save to (will add .png if not present)
    dpi : int
        The resolution in dots per inch (default: 300)
    """
    if not filename.endswith(".png"):
        filename += ".png"

    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    print(f"Figure saved as {filename}")


def create_multipart_figure(
    image_paths,
    labels=None,
    figsize=(10, 10),
    label_positions=None,
    label_fontsize=18,
    spacings=None,
    bg_color=(255, 255, 255),
):
    """
    Create a multipart figure from individual image files.

    Parameters:
    -----------
    image_paths : list
        List of paths to the individual figure images
    labels : list, optional
        List of labels (e.g., 'A', 'B', 'C') for each subfigure
    figsize : tuple, optional
        Size of the output figure in inches (width, height)
    label_positions : list, optional
        List of (x, y) positions for each label
    label_fontsize : int, optional
        Font size for the labels
    spacings : tuple, optional
        Tuple of (horizontal_spacing, vertical_spacing) in pixels
    bg_color : tuple, optional
        Background color as RGB tuple

    Returns:
    --------
    PIL.Image
        The composed multipart figure
    """
    from PIL import Image, ImageDraw, ImageFont
    import os

    # Default spacings
    if spacings is None:
        spacings = (50, 50)  # Default horizontal and vertical spacing

    # Load all images
    images = [Image.open(path) for path in image_paths]

    # Calculate canvas size based on image sizes and spacings
    max_width = 0
    total_height = 0

    for img in images:
        max_width = max(max_width, img.width)
        total_height += img.height

    # Add spacing
    total_height += (len(images) - 1) * spacings[1]

    # Create a new blank image with white background
    canvas = Image.new("RGB", (max_width, total_height), bg_color)

    # Paste images onto the canvas
    y_offset = 0
    for i, img in enumerate(images):
        # Center the image horizontally
        x_offset = (max_width - img.width) // 2
        canvas.paste(img, (x_offset, y_offset))

        # If labels are provided, add them
        if labels and i < len(labels):
            draw = ImageDraw.Draw(canvas)

            # Try to load Arial font, fall back to default if not available
            try:
                font = ImageFont.truetype("arial.ttf", label_fontsize)
            except IOError:
                font = ImageFont.load_default()

            # Default label position (top-left of each subfigure)
            if label_positions and i < len(label_positions):
                label_x, label_y = label_positions[i]
                label_x += x_offset
                label_y += y_offset
            else:
                label_x = x_offset - 30
                label_y = y_offset + 10

            draw.text((label_x, label_y), labels[i], fill=(0, 0, 0), font=font)

        y_offset += img.height + spacings[1]

    return canvas


def make_figure_1_dreamt():
    loo_wake = "loo-wake"
    loo_sleep = "loo-sleep"
    loo_roc = "loo-roc"
    l3o_wake = "l3o-wake"
    loo_diagnosis = "loo-diagnosis"
    cb_colors = set_colorblind_friendly_colors()
    set_global_plotting_style()
    fig, ax = plt.subplot_mosaic(
        mosaic=[[loo_wake, loo_sleep], [loo_diagnosis, loo_roc], [l3o_wake, l3o_wake]],
        sharex=False,
        sharey=False,
        figsize=(25, 20),
    )

    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)
    df_bundle.loo = df_bundle.loo[
        (df_bundle.loo["test_dataset"] != "hf_cleaned")
    ]
    roc_data = load_rocs()
    roc_data = {
        k: v
        for k, v in roc_data.items()
        if ("hf_cleaned" not in k)
    }
    for k in ax:
        make_plot_pretty(ax[k], fontsize_labels=25, fontsize_ticks=18)
        # ax[k].grid(True, axis='y')

    violin_kws = {
        "cut": 0,
        "fill": True,
        "split": False,
        "inner": "quart",
        "inner_kws": {
            "linestyle": "-",
            "linewidth": 5,
        },
    }

    # MARK: loo wake
    sns.boxenplot(
        data=df_bundle.loo,
        y=WAKE_ACC_COL,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_wake],
        # **violin_kws,
    )
    ax[loo_wake].set_ylabel(WAKE_ACC_COL)

    # Add text below each boxen indicating the median value to 3 decimals
    # Get unique combinations for positioning
    testing_sets = df_bundle.loo[TESTING_SET_COL].unique()
    training_sets = df_bundle.loo[TRAINING_SET_COL].unique()
    
    for i, test_set in enumerate(testing_sets):
        for j, train_set in enumerate(training_sets):
            subset_data = df_bundle.loo[
                (df_bundle.loo[TESTING_SET_COL] == test_set) & 
                (df_bundle.loo[TRAINING_SET_COL] == train_set)
            ]
            if len(subset_data) > 0:
                median_val = subset_data[WAKE_ACC_COL].median()
                # Position based on boxenplot layout: x position for test set, offset for hue
                x_pos = i + (j - len(training_sets)/2 + 0.5) * 0.25
                ax[loo_wake].text(
                    x_pos, median_val, f"{median_val:.3f}", 
                    ha="center", va="bottom", fontsize=10
                )

    # MARK: loo sleep
    sns.boxenplot(
        data=df_bundle.loo,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        y="sleep_accuracy",
        ax=ax[loo_sleep],
        # **violin_kws,
    )
    # ax[loo_sleep].axhline(y=0.95, ls=":", c="black")
    ax[loo_sleep].set_ylim(0, 1)

    # MARK: l3o wake

    df_bundle.l3o = df_bundle.l3o[df_bundle.l3o["test_dataset"] != "dreamt"]
    # create a linear color map from cb_colors[0] to cb_colors[1]
    n_groups = df_bundle.l3o[N_ADDED_COL].nunique()

    l3o_violin_kwargs = deepcopy(violin_kws)
    l3o_violin_kwargs["split"] = False
    gradient_map = LinearSegmentedColormap.from_list(
        "l3o_palette",
        [cb_colors[0], cb_colors[2]],
        N=n_groups,
    )

    # now make a list of actual colors to use for each violin
    gradient_colors = [gradient_map(i / (n_groups - 1)) for i in range(n_groups)]
    l3o_violin_kwargs["palette"] = gradient_colors

    sns.boxenplot(
        data=df_bundle.l3o,
        x=N_ADDED_COL,
        y=WAKE_ACC_COL,
        hue=N_ADDED_COL,
        width=0.5,
        ax=ax[l3o_wake],
        palette=gradient_colors,
        # **l3o_violin_kwargs,
    )
    ax[l3o_wake].set_ylim(0, 1)
    ax[l3o_wake].set_xlabel("Number of Clinical Subjects Added to Training Set")
    ax[l3o_wake].set_ylabel("Wake Accuracy")

    # Add text below each boxen indicating the median value to 3 decimals
    medians = df_bundle.l3o.groupby(N_ADDED_COL)[WAKE_ACC_COL].median().values
    for i, median in enumerate(medians):
        ax[l3o_wake].text(
            i, median, f"{median:.3f}", ha="center", va="bottom", fontsize=12
        )

    # MARK: loo vs diagnosis
    just_clinicals = df_bundle.loo  # [df_bundle.loo['test_dataset'] == "hf_raw"]
    ndiag_str = "Healthy"
    sns.boxenplot(
        data=just_clinicals.fillna(value=ndiag_str),
        x=OSA_COL,
        y=WAKE_ACC_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_diagnosis],
        order=[ndiag_str, "Mild", "Moderate", "Severe"],
        # **violin_kws,
    )
    ax[loo_diagnosis].set_ylim(0, 1)

    # Add text below each boxen indicating the median value to 3 decimals
    osa_order = [ndiag_str, "Mild", "Moderate", "Severe"]
    training_sets_diag = just_clinicals.fillna(value=ndiag_str)[TRAINING_SET_COL].unique()
    
    for i, osa_status in enumerate(osa_order):
        for j, train_set in enumerate(training_sets_diag):
            subset_data = just_clinicals.fillna(value=ndiag_str)[
                (just_clinicals.fillna(value=ndiag_str)[OSA_COL] == osa_status) & 
                (just_clinicals.fillna(value=ndiag_str)[TRAINING_SET_COL] == train_set)
            ]
            if len(subset_data) > 0:
                median_val = subset_data[WAKE_ACC_COL].median()
                # Position based on boxenplot layout: x position for OSA status, offset for hue
                x_pos = i + (j - len(training_sets_diag)/2 + 0.5) * 0.25
                ax[loo_diagnosis].text(
                    x_pos, median_val, f"{median_val:.3f}", 
                    ha="center", va="bottom", fontsize=10
                )

    # apply color based on the testing set
    def color_mapper(s: str):
        if "Tr: Healthy" in s and "+" not in s:
            return cb_colors[0]
        elif "Tr: Clinical" in s and "+" not in s:
            return cb_colors[1]
        elif "Tr: Mix" in s or "+" in s:
            return cb_colors[2]
        elif "DREAMT" in s:
            return cb_colors[6]
        else:
            return "#333333"

    colors = {
        key: color_mapper(key) for key in np.unique(df_bundle.loo["roc_legend_key"])
    }
    styles = ["-", ":"]
    # apply style based on if clinical was included
    styles = {
        key: styles[int("Test: Healthy" in key)]
        for i, key in enumerate(np.unique(df_bundle.loo["roc_legend_key"]))
    }

    plot_roc_curves(
        roc_curves=roc_data,
        axis=ax[loo_roc],
        legend_pretty_names=lambda s: s,
        legend_color_map=colors,
        legend_style_map=styles,
        mean_curves_only=True,
        add_ci_shading=False,
        # average="median",
        average="mean",
        average_axis="y",
    )

    ax[loo_sleep].set_ylabel("Sleep Accuracy")
    ax[l3o_wake].set_ylabel("Wake Accuracy")
    # move_legend_to_side(ax[loo_wake], side="top", stretch=True)
    # move_legend_to_side(ax[loo_sleep], side="top", stretch=True)
    # move_legend_to_side(ax[loo_diagnosis], side="top", stretch=True)
    if ax[loo_wake].get_legend():
        ax[loo_wake].get_legend().remove()
    if ax[loo_diagnosis].get_legend():
        ax[loo_diagnosis].get_legend().remove()

    # make loo_sleep legend horizontal,
    # with title
    try:
        legend = ax[loo_sleep].get_legend()
        handles, labels = ax[loo_sleep].get_legend_handles_labels()
        ax[loo_sleep].legend(
            handles=handles,
            labels=labels,
            ncol=len(handles),
            title=legend.get_title().get_text(),
            loc="lower center",
        )
    except:
        pass

    title_font_size = 30
    plotting.add_subplot_title(ax[loo_wake], "A", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_sleep], "B", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_diagnosis], "C", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_roc], "D", fontsize=title_font_size)
    plotting.add_subplot_title(ax[l3o_wake], "E", fontsize=title_font_size)
    fig.tight_layout(pad=0.5)
    
    # Generate quantile information CSV with one row per train set + test set combination
    quantile_data = []
    
    # Process LOO data for wake accuracy
    for train_set in df_bundle.loo[TRAINING_SET_COL].unique():
        for test_set in df_bundle.loo[TESTING_SET_COL].unique():
            subset = df_bundle.loo[
                (df_bundle.loo[TRAINING_SET_COL] == train_set) & 
                (df_bundle.loo[TESTING_SET_COL] == test_set)
            ]
            if len(subset) > 0:
                wake_acc_data = subset[WAKE_ACC_COL]
                quantiles = wake_acc_data.quantile([0.25, 0.5, 0.75])
                quantile_data.append({
                    'train_set': train_set,
                    'test_set': test_set,
                    'metric': 'wake_accuracy',
                    'count': len(wake_acc_data),
                    'mean': wake_acc_data.mean(),
                    'std': wake_acc_data.std(),
                    'min': wake_acc_data.min(),
                    'q25': quantiles[0.25],
                    'median': quantiles[0.5],
                    'q75': quantiles[0.75],
                    'max': wake_acc_data.max()
                })
    
    # Process LOO data for sleep accuracy
    for train_set in df_bundle.loo[TRAINING_SET_COL].unique():
        for test_set in df_bundle.loo[TESTING_SET_COL].unique():
            subset = df_bundle.loo[
                (df_bundle.loo[TRAINING_SET_COL] == train_set) & 
                (df_bundle.loo[TESTING_SET_COL] == test_set)
            ]
            if len(subset) > 0:
                sleep_acc_data = subset["sleep_accuracy"]
                quantiles = sleep_acc_data.quantile([0.25, 0.5, 0.75])
                quantile_data.append({
                    'train_set': train_set,
                    'test_set': test_set,
                    'metric': 'sleep_accuracy',
                    'count': len(sleep_acc_data),
                    'mean': sleep_acc_data.mean(),
                    'std': sleep_acc_data.std(),
                    'min': sleep_acc_data.min(),
                    'q25': quantiles[0.25],
                    'median': quantiles[0.5],
                    'q75': quantiles[0.75],
                    'max': sleep_acc_data.max()
                })
    
    # Process L3O data for wake accuracy
    for n_added in df_bundle.l3o[N_ADDED_COL].unique():
        subset = df_bundle.l3o[df_bundle.l3o[N_ADDED_COL] == n_added]
        if len(subset) > 0:
            wake_acc_data = subset[WAKE_ACC_COL]
            quantiles = wake_acc_data.quantile([0.25, 0.5, 0.75])
            quantile_data.append({
                'train_set': f'L3O_n_added_{n_added}',
                'test_set': 'Clinical',
                'metric': 'wake_accuracy',
                'count': len(wake_acc_data),
                'mean': wake_acc_data.mean(),
                'std': wake_acc_data.std(),
                'min': wake_acc_data.min(),
                'q25': quantiles[0.25],
                'median': quantiles[0.5],
                'q75': quantiles[0.75],
                'max': wake_acc_data.max()
            })
    
    # Create DataFrame and save to CSV
    quantile_df = pd.DataFrame(quantile_data)
    quantile_csv_path = results_dir / "figure_1_dreamt_quantile_summary.csv"
    quantile_df.to_csv(quantile_csv_path, index=False)
    print(f"Quantile summary saved to: {quantile_csv_path}")
    
    fig.savefig(results_dir / "figure_1_dreamt.png", dpi=300)

def make_figure_1():
    loo_wake = "loo-wake"
    loo_sleep = "loo-sleep"
    loo_roc = "loo-roc"
    l3o_wake = "l3o-wake"
    loo_diagnosis = "loo-diagnosis"
    cb_colors = set_colorblind_friendly_colors()
    set_global_plotting_style()
    fig, ax = plt.subplot_mosaic(
        mosaic=[[loo_wake, loo_sleep], [loo_diagnosis, loo_roc], [l3o_wake, l3o_wake]],
        sharex=False,
        sharey=False,
        figsize=(25, 20),
    )

    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)
    df_bundle.loo = df_bundle.loo[
        (df_bundle.loo["test_dataset"] != "dreamt")
        & (~(df_bundle.loo["train_dataset"].str.contains("dreamt")))
    ]
    roc_data = load_rocs()
    roc_data = {
        k: v
        for k, v in roc_data.items()
        if ("dreamt" not in k)
        and ("DREAMT" not in v["legend_key"])
        and (
            "Tr: Mix" not in v["legend_key"]
        )  # Tr: H+C is the code for healthy+clinical
    }
    for k in ax:
        make_plot_pretty(ax[k], fontsize_labels=25, fontsize_ticks=18)
        # ax[k].grid(True, axis='y')

    violin_kws = {
        "cut": 0,
        "fill": True,
        "split": False,
        "inner": "quart",
        "inner_kws": {
            "linestyle": "-",
            "linewidth": 5,
        },
    }

    # MARK: loo wake
    sns.boxenplot(
        data=df_bundle.loo,
        y=WAKE_ACC_COL,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_wake],
        # **violin_kws,
    )
    ax[loo_wake].set_ylabel(WAKE_ACC_COL)

    # Add text below each boxen indicating the median value to 3 decimals
    # Get unique combinations for positioning
    testing_sets = df_bundle.loo[TESTING_SET_COL].unique()
    training_sets = df_bundle.loo[TRAINING_SET_COL].unique()
    
    for i, test_set in enumerate(testing_sets):
        for j, train_set in enumerate(training_sets):
            subset_data = df_bundle.loo[
                (df_bundle.loo[TESTING_SET_COL] == test_set) & 
                (df_bundle.loo[TRAINING_SET_COL] == train_set)
            ]
            if len(subset_data) > 0:
                median_val = subset_data[WAKE_ACC_COL].median()
                # Position based on boxenplot layout: x position for test set, offset for hue
                x_pos = i + (j - len(training_sets)/2 + 0.5) * 0.25
                ax[loo_wake].text(
                    x_pos, median_val, f"{median_val:.3f}", 
                    ha="center", va="bottom", fontsize=10
                )

    # MARK: loo sleep
    sns.boxenplot(
        data=df_bundle.loo,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        y="sleep_accuracy",
        ax=ax[loo_sleep],
        # **violin_kws,
    )
    # ax[loo_sleep].axhline(y=0.95, ls=":", c="black")
    ax[loo_sleep].set_ylim(0, 1)

    # MARK: l3o wake

    df_bundle.l3o = df_bundle.l3o[df_bundle.l3o["test_dataset"] != "dreamt"]
    # create a linear color map from cb_colors[0] to cb_colors[1]
    n_groups = df_bundle.l3o[N_ADDED_COL].nunique()

    l3o_violin_kwargs = deepcopy(violin_kws)
    l3o_violin_kwargs["split"] = False
    gradient_map = LinearSegmentedColormap.from_list(
        "l3o_palette",
        [cb_colors[0], cb_colors[2]],
        N=n_groups,
    )

    # now make a list of actual colors to use for each violin
    gradient_colors = [gradient_map(i / (n_groups - 1)) for i in range(n_groups)]
    l3o_violin_kwargs["palette"] = gradient_colors

    sns.boxenplot(
        data=df_bundle.l3o,
        x=N_ADDED_COL,
        y=WAKE_ACC_COL,
        hue=N_ADDED_COL,
        width=0.5,
        ax=ax[l3o_wake],
        palette=gradient_colors,
        # **l3o_violin_kwargs,
    )
    ax[l3o_wake].set_ylim(0, 1)
    ax[l3o_wake].set_xlabel("Number of Clinical Subjects Added to Training Set")
    ax[l3o_wake].set_ylabel("Wake Accuracy")

    # Add text below each boxen indicating the median value to 3 decimals
    medians = df_bundle.l3o.groupby(N_ADDED_COL)[WAKE_ACC_COL].median().values
    for i, median in enumerate(medians):
        ax[l3o_wake].text(
            i, median, f"{median:.3f}", ha="center", va="bottom", fontsize=12
        )

    # MARK: loo vs diagnosis
    just_clinicals = df_bundle.loo  # [df_bundle.loo['test_dataset'] == "hf_raw"]
    ndiag_str = "Healthy"
    sns.boxenplot(
        data=just_clinicals.fillna(value=ndiag_str),
        x=OSA_COL,
        y=WAKE_ACC_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_diagnosis],
        order=[ndiag_str, "Mild", "Moderate", "Severe"],
        # **violin_kws,
    )
    ax[loo_diagnosis].set_ylim(0, 1)

    # Add text below each boxen indicating the median value to 3 decimals
    osa_order = [ndiag_str, "Mild", "Moderate", "Severe"]
    training_sets_diag = just_clinicals.fillna(value=ndiag_str)[TRAINING_SET_COL].unique()
    
    for i, osa_status in enumerate(osa_order):
        for j, train_set in enumerate(training_sets_diag):
            subset_data = just_clinicals.fillna(value=ndiag_str)[
                (just_clinicals.fillna(value=ndiag_str)[OSA_COL] == osa_status) & 
                (just_clinicals.fillna(value=ndiag_str)[TRAINING_SET_COL] == train_set)
            ]
            if len(subset_data) > 0:
                median_val = subset_data[WAKE_ACC_COL].median()
                # Position based on boxenplot layout: x position for OSA status, offset for hue
                x_pos = i + (j - len(training_sets_diag)/2 + 0.5) * 0.25
                ax[loo_diagnosis].text(
                    x_pos, median_val, f"{median_val:.3f}", 
                    ha="center", va="bottom", fontsize=10
                )

    # apply color based on the testing set
    def color_mapper(s: str):
        if "Tr: Healthy" in s and "+" not in s:
            return cb_colors[0]
        elif "Tr: Clinical" in s and "+" not in s:
            return cb_colors[1]
        elif "Tr: Mix" in s or "+" in s:
            return cb_colors[2]
        elif "DREAMT" in s:
            return cb_colors[6]
        else:
            return "#333333"

    colors = {
        key: color_mapper(key) for key in np.unique(df_bundle.loo["roc_legend_key"])
    }
    styles = ["-", ":"]
    # apply style based on if clinical was included
    styles = {
        key: styles[int("Test: Healthy" in key)]
        for i, key in enumerate(np.unique(df_bundle.loo["roc_legend_key"]))
    }

    plot_roc_curves(
        roc_curves=roc_data,
        axis=ax[loo_roc],
        legend_pretty_names=lambda s: s,
        legend_color_map=colors,
        legend_style_map=styles,
        mean_curves_only=True,
        add_ci_shading=False,
        # average="median",
        average="mean",
        average_axis="y",
    )

    ax[loo_sleep].set_ylabel("Sleep Accuracy")
    ax[l3o_wake].set_ylabel("Wake Accuracy")
    # move_legend_to_side(ax[loo_wake], side="top", stretch=True)
    # move_legend_to_side(ax[loo_sleep], side="top", stretch=True)
    # move_legend_to_side(ax[loo_diagnosis], side="top", stretch=True)
    ax[loo_wake].get_legend().remove()
    ax[loo_diagnosis].get_legend().remove()

    # make loo_sleep legend horizontal,
    # with title
    legend = ax[loo_sleep].get_legend()
    handles, labels = ax[loo_sleep].get_legend_handles_labels()
    ax[loo_sleep].legend(
        handles=handles,
        labels=labels,
        ncol=len(handles),
        title=legend.get_title().get_text(),
        loc="lower center",
    )

    title_font_size = 30
    plotting.add_subplot_title(ax[loo_wake], "A", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_sleep], "B", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_diagnosis], "C", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_roc], "D", fontsize=title_font_size)
    plotting.add_subplot_title(ax[l3o_wake], "E", fontsize=title_font_size)
    fig.tight_layout(pad=0.5)
    
    # Generate quantile information CSV with one row per train set + test set combination
    quantile_data = []
    
    # Process LOO data for wake accuracy
    for train_set in df_bundle.loo[TRAINING_SET_COL].unique():
        for test_set in df_bundle.loo[TESTING_SET_COL].unique():
            subset = df_bundle.loo[
                (df_bundle.loo[TRAINING_SET_COL] == train_set) & 
                (df_bundle.loo[TESTING_SET_COL] == test_set)
            ]
            if len(subset) > 0:
                wake_acc_data = subset[WAKE_ACC_COL]
                quantiles = wake_acc_data.quantile([0.25, 0.5, 0.75])
                quantile_data.append({
                    'train_set': train_set,
                    'test_set': test_set,
                    'metric': 'wake_accuracy',
                    'count': len(wake_acc_data),
                    'mean': wake_acc_data.mean(),
                    'std': wake_acc_data.std(),
                    'min': wake_acc_data.min(),
                    'q25': quantiles[0.25],
                    'median': quantiles[0.5],
                    'q75': quantiles[0.75],
                    'max': wake_acc_data.max()
                })
    
    # Process LOO data for sleep accuracy
    for train_set in df_bundle.loo[TRAINING_SET_COL].unique():
        for test_set in df_bundle.loo[TESTING_SET_COL].unique():
            subset = df_bundle.loo[
                (df_bundle.loo[TRAINING_SET_COL] == train_set) & 
                (df_bundle.loo[TESTING_SET_COL] == test_set)
            ]
            if len(subset) > 0:
                sleep_acc_data = subset["sleep_accuracy"]
                quantiles = sleep_acc_data.quantile([0.25, 0.5, 0.75])
                quantile_data.append({
                    'train_set': train_set,
                    'test_set': test_set,
                    'metric': 'sleep_accuracy',
                    'count': len(sleep_acc_data),
                    'mean': sleep_acc_data.mean(),
                    'std': sleep_acc_data.std(),
                    'min': sleep_acc_data.min(),
                    'q25': quantiles[0.25],
                    'median': quantiles[0.5],
                    'q75': quantiles[0.75],
                    'max': sleep_acc_data.max()
                })
    
    # Process L3O data for wake accuracy
    for n_added in df_bundle.l3o[N_ADDED_COL].unique():
        subset = df_bundle.l3o[df_bundle.l3o[N_ADDED_COL] == n_added]
        if len(subset) > 0:
            wake_acc_data = subset[WAKE_ACC_COL]
            quantiles = wake_acc_data.quantile([0.25, 0.5, 0.75])
            quantile_data.append({
                'train_set': f'L3O_n_added_{n_added}',
                'test_set': 'Clinical',
                'metric': 'wake_accuracy',
                'count': len(wake_acc_data),
                'mean': wake_acc_data.mean(),
                'std': wake_acc_data.std(),
                'min': wake_acc_data.min(),
                'q25': quantiles[0.25],
                'median': quantiles[0.5],
                'q75': quantiles[0.75],
                'max': wake_acc_data.max()
            })
    
    # Create DataFrame and save to CSV
    quantile_df = pd.DataFrame(quantile_data)
    quantile_csv_path = results_dir / "figure_1_quantile_summary.csv"
    quantile_df.to_csv(quantile_csv_path, index=False)
    print(f"Quantile summary saved to: {quantile_csv_path}")
    
    fig.savefig(results_dir / "figure_1.png", dpi=300)


def easy_wake_level_t(
    activity: np.ndarray, wakes: np.ndarray, non_masked: np.ndarray, t: float
) -> np.ndarray:
    """Returns the fraction of easy to score wakes at threshold `t`. Assumes that `activty`, `wakes`, and `non_masked` all have the same shape or broadcastable shapes, and that the axes are (Batch, Time).

    The return has shape (Batch,) and dtype float"""
    high_activity = activity >= t
    non_masked_weights = wakes * non_masked
    c = np.sum(high_activity * non_masked_weights, axis=1) / np.sum(
        non_masked_weights, axis=1
    )
    return c


def make_figure_2_compact():
    cb_colors = set_colorblind_friendly_colors()

    # Create a 2-row layout: large regplot on top, compact boxen plot below (shared x-axis).
    fig, (ax_reg, ax_box) = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        sharex=True,
    )

    model_io = load_cached_model_in_out()
    activity = model_io.X[..., 0]
    # bin wake activity into 30s epochs, currently at 15 seconds
    activity30 = activity.reshape(activity.shape[0], -1, 2).sum(axis=2)

    wakes = model_io.y == 0
    non_masked = model_io.y >= 0

    easy = easy_wake_level_t(
        activity30,
        wakes,
        non_masked,
        t=5,
    )
    easy_df = pd.DataFrame({"test_ids": model_io.subject_ids, "easy_wakes": easy})

    rocs = load_rocs()
    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)

    cvr = df_bundle.loo
    aurocs = {
        k: scipy.integrate.trapezoid(y=rocs[k]["tpr"], x=rocs[k]["fpr"]) for k in rocs
    }
    auroc_df = pd.DataFrame(list(aurocs.items()), columns=["unique_key", "auroc"])
    cv_auc = pd.merge(cvr, auroc_df, on="unique_key")

    cvr_plus = pd.merge(cv_auc, easy_df, on="test_ids")
    cvr_diag = cvr_plus[(cvr_plus["train_dataset"] == cvr_plus["test_dataset"])]

    # datasets of interest and mapping -> colors/markers/pretty names
    sets = ["walch_et_al", "hf_cleaned", "dreamt"]
    marker_map = {"walch_et_al": "o", "hf_cleaned": "s", "dreamt": "^"}
    colors_map = dict(zip(sets, [cb_colors[0], cb_colors[1], cb_colors[6]]))
    pretty = {k: DATA_SET_PRETTY_NAMES[k] for k in sets}

    # --- Regression line fitted to all points (no scatter) ---
    if len(cvr_diag) > 1:
        sns.regplot(
            data=cvr_diag,
            x="easy_wakes",
            y="auroc",
            scatter=False,
            ax=ax_reg,
            line_kws={"color": "black", "linewidth": 2},
            ci=95,
        )

    # --- Scatter points per dataset with different symbols, plotted on same axes ---
    for ds in sets:
        sub = cvr_diag[cvr_diag["test_dataset"] == ds]
        if sub.shape[0] == 0:
            print(f"No data for dataset {ds}, skipping scatter points.")
            continue
        ax_reg.scatter(
            sub["easy_wakes"],
            sub["auroc"],
            label=pretty[ds],
            marker=marker_map[ds],
            s=60,
            c=[colors_map[ds]],
            edgecolor="k",
            alpha=0.9,
        )
        easy_wake_max = sub["easy_wakes"].max()
        easy_wake_index = sub["easy_wakes"].idxmax()
        easy_wake_auroc = sub.loc[easy_wake_index, "auroc"]
        print(
            f"Dataset {ds}: max easy_wakes={easy_wake_max:.3f} with auroc={easy_wake_auroc:.3f}, subject id={sub.loc[easy_wake_index, 'test_ids']}"
        )

    ax_reg.set_ylim(0.0, 1.05)
    ax_reg.set_ylabel("AUROC")
    ax_reg.set_xlabel("")  # shared x-label shown on the bottom axis
    make_plot_pretty(ax_reg, fontsize_labels=16, fontsize_ticks=14)
    # moved legend to bottom-right as requested
    ax_reg.legend(frameon=False, fontsize=12, loc="lower right")

    # compute p-value for the overall fit and add bottom-center text
    p_value = np.nan
    if cvr_diag.shape[0] >= 2:
        x = cvr_diag["easy_wakes"].to_numpy(dtype=float)
        y = cvr_diag["auroc"].to_numpy(dtype=float)
        try:

            lr = stats.linregress(x, y)
            p_value = lr.pvalue
        except Exception:
            p_value = np.nan

    # --- Embedded horizontal boxen (boxen ~ catplot boxen style) on bottom axis ---
    order = sets[::-1]
    cvr_diag["test_dataset"] = pd.Categorical(
        cvr_diag["test_dataset"], categories=order, ordered=True
    )

    sns.boxenplot(
        data=cvr_diag,
        x="easy_wakes",
        y="test_dataset",
        order=order,
        orient="h",
        ax=ax_box,
        palette=[colors_map[k] for k in order],
        linewidth=1.0,
    )

    # Replace categorical tick labels with pretty names and remove spines for a cleaner look
    ax_box.set_yticklabels([pretty[k] for k in order])
    ax_box.set_xlabel("Fraction of Easy to Score Wakes")
    ax_box.set_ylabel("")
    make_plot_pretty(ax_box, fontsize_labels=14, fontsize_ticks=12)
    ax_box.spines["top"].set_visible(False)
    ax_box.spines["right"].set_visible(False)
    ax_box.spines["left"].set_visible(False)

    # Align x-limits between plots (use combined data extents with a small margin)
    if not cvr_diag["easy_wakes"].empty:
        xmin, xmax = cvr_diag["easy_wakes"].min(), cvr_diag["easy_wakes"].max()
        margin = max(0.01, (xmax - xmin) * 0.05)
        ax_reg.set_xlim(xmin - margin, xmax + margin)
        ax_box.set_xlim(xmin - margin, xmax + margin)

    fig.tight_layout()

    # embed p-value text at bottom-center of the figure
    p_text = f"p={p_value:.3g}" if not np.isnan(p_value) else "p=nan"
    fig.text(0.5, 0.5, p_text, ha="center", va="bottom", fontsize=12)

    fig.savefig(results_dir / "figure_2.png", dpi=300)


def make_figure_2_supplemental():
    cb_colors = set_colorblind_friendly_colors()
    fig, axes = plt.subplots(2, 3, figsize=(17.6075, 7), sharey=False, sharex=True)
    model_io = load_cached_model_in_out()
    activity = model_io.X[..., 0]
    yy = np.repeat(model_io.y, 2, axis=1)
    wakes = yy == 0
    non_masked = yy >= 0

    easy = easy_wake_level_t(activity, wakes, non_masked, t=5)
    easy_df = pd.DataFrame({"test_ids": model_io.subject_ids, "easy_wakes": easy})

    rocs = load_rocs()
    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)

    cvr = df_bundle.loo
    aurocs = {
        k: scipy.integrate.trapezoid(y=rocs[k]["tpr"], x=rocs[k]["fpr"]) for k in rocs
    }
    auroc_df = pd.DataFrame(list(aurocs.items()), columns=["unique_key", "auroc"])
    cv_auc = pd.merge(cvr, auroc_df, on="unique_key")

    cvr_plus = pd.merge(cv_auc, easy_df, on="test_ids")
    cvr_diag = cvr_plus[(cvr_plus["train_dataset"] == cvr_plus["test_dataset"])]

    sets = ["walch_et_al", "hf_cleaned", "dreamt"]
    walch_hf_dreamt_colors = [*cb_colors[:2], cb_colors[6]]
    for i, s in enumerate(sets):
        set_cvr = cvr_diag[cvr_diag["test_dataset"] == s]
        sns.regplot(
            set_cvr,
            x="easy_wakes",
            y="auroc",
            color=walch_hf_dreamt_colors[sets.index(s)],
            ax=axes[0][i],
        )
        sns.histplot(
            set_cvr,
            x="easy_wakes",
            ax=axes[1][i],
            stat="density",
            color=walch_hf_dreamt_colors[sets.index(s)],
        )
        # add a vertical dashed line, black, at the median of easy_wakes
        avg_easy = np.mean(set_cvr["easy_wakes"])
        axes[1][i].axvline(x=avg_easy, color="black", linestyle="--")
        axes[0][i].set_title(DATA_SET_PRETTY_NAMES[s])
        axes[0][i].set_xlabel("")
        axes[0][i].set_ylim(0.0, 1.05)
        axes[1][i].set_ylim(0.0, 22)
        # ax.set_ylim(0.4, 1.05)
        if i == 0:
            axes[0][i].set_ylabel("AUROC")
        else:
            axes[0][i].set_ylabel("")
            axes[1][i].set_ylabel("")
        if i == len(sets) // 2:
            axes[1][i].set_xlabel("Fraction of Easy to Score Wakes")
        else:
            axes[1][i].set_xlabel("")
        make_plot_pretty(axes[0][i], fontsize_labels=16, fontsize_ticks=14)
        make_plot_pretty(axes[1][i], fontsize_labels=16, fontsize_ticks=14)

    fig.tight_layout()
    fig.savefig(results_dir / "figure_2_supplemental.png", dpi=300)


def make_bland_altman():
    """Loads the data as the other functions do, and use the Bland Altman method from this script to make a figure."""
    cb_colors = set_colorblind_friendly_colors()
    palette = {
        "Healthy": cb_colors[0],
        "Clinical": cb_colors[1],
        "Healthy + Clinical": cb_colors[2],
    }
    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)
    df_loo = df_bundle.loo[
        (df_bundle.loo["test_dataset"] != "dreamt")
        & (~(df_bundle.loo["train_dataset"].str.contains("dreamt")))
    ]

    df_loo = df_loo[
        df_loo["train_dataset"].isin(
            ["walch_et_al", "hf_cleaned", "walch_et_al+hf_cleaned"]
        )
    ]
    pretty_names = {
        "walch_et_al": "Healthy",
        "hf_cleaned": "Clinical",
        "walch_et_al+hf_cleaned": "Healthy + Clinical",
    }
    df_loo["train_dataset"] = df_loo["train_dataset"].map(pretty_names)
    df_loo["test_dataset"] = df_loo["test_dataset"].map(pretty_names)

    # Create 2x3 grid: rows for test datasets, columns for training datasets
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True, sharex=True)

    # Define the order for training and test datasets
    train_order = ["Healthy", "Healthy + Clinical", "Clinical"]
    test_order = ["Healthy", "Clinical"]

    for test_idx, test_dataset in enumerate(test_order):
        for train_idx, train_dataset in enumerate(train_order):
            ax = axes[test_idx, train_idx]

            # Filter data for this specific train/test combination
            subset = df_loo[
                (df_loo["train_dataset"] == train_dataset)
                & (df_loo["test_dataset"] == test_dataset)
            ]

            # Apply basic styling
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", which="major", labelsize=12)
            ax.grid(False)

            if len(subset) > 0:
                # Plot the Bland-Altman for this subset (without legend and title)
                plot_tst_bland_altman(subset, axis=ax, palette=palette, add_title=False)

                # Remove the legend from individual subplots
                legend = ax.get_legend()
                if legend is not None:
                    legend.remove()
            else:
                # If no data for this combination, add a "No Data" message
                ax.text(
                    0.5,
                    0.5,
                    "No Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=14,
                    alpha=0.7,
                )

            # Add column headers (training datasets) only on top row
            if test_idx == 0:  # Top row
                ax.set_title(
                    f"Training: {train_dataset}", fontweight="bold", fontsize=14
                )

            # Add row labels (testing datasets) only on rightmost column
            if train_idx == 2:  # Rightmost column (Clinical training)
                ax.text(
                    1.15,
                    0.5,
                    f"Testing: {test_dataset}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    rotation=270,  # Rotate clockwise
                    fontweight="bold",
                    fontsize=14,
                )

            # Set axis labels only for edge subplots
            if test_idx == 1:  # Bottom row
                ax.set_xlabel("True Sleep Time (minutes)", fontsize=12)
            if train_idx == 0:  # Left column
                ax.set_ylabel("True - Predicted Sleep Time (minutes)", fontsize=12)

    # Add overall title
    fig.suptitle(
        "Bland-Altman Plots by Training and Testing Dataset",
        fontsize=16,
        fontweight="bold",
    )

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)  # Make room for suptitle

    fig.savefig(results_dir / "figure_bland_altman.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    make_figure_1()
    make_figure_1_dreamt()
    make_figure_2_compact()
    make_bland_altman()
