"""
We have a 1 figure budget to communicate the impact of the training data on the outcome on the testing set, but we can have multiple sub-figures.

This produces this single figure, with 4 sub-figures arranged in a (2, 2) array.

The format is violin plots, for showing quartiles and distribution without multiple overlapping histograms, which can be difficult to interpret precisely.
---------------------------------
| LOO Wake Acc  | L3O Wake Acc  |
---------------------------------
| LOO Sleep Acc | LOO Wake by diagnosis     |
---------------------------------
"""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import seaborn as sns

import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.font_manager as fm
from cycler import cycler
import numpy as np

from pisces2.stats import quick_ci95
import pisces2.plotting as plotting
pisces_root = Path(__file__).parent.parent
results_base_dir = pisces_root / "paper_results"
results_dir = results_base_dir 
tag = "hpo-auc"
loo_results_dir = results_dir/ f"LOO-{tag}"
l3o_results_dir = results_dir / f"L3O-{tag}"
clinical_data_dir = pisces_root / "data" / "hf_raw" 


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
    legend_pretty_names: Callable[[str], str],
    legend_color_map: Dict[str, str],
    legend_style_map: Dict[str, str], 
    axis: plt.Axes = None,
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

    if axis is not None:
        fig, ax = axis.figure, axis
    else:
        fig, ax = plt.subplots(figsize=figsize)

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
    dataset_colors = [legend_color_map.get(ds, "#333333") for ds in dataset_curves.keys()]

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
        dataset_color = legend_color_map[dataset]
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
                    mean_fpr,
                    np.clip(mean_tpr - std_tpr, 0, 1),
                    np.clip(mean_tpr + std_tpr, 0, 1),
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
    ax.plot(
        [0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random Classifier"
    )

    # Formatting
    ax.set_xlabel(
        "Wake scored as NREM or REM (False Positive Rate)"
    )
    ax.set_ylabel(
        "Sleep scored as Sleep (True Positive Rate)"
    )
    
    # Changed: Position legend outside the plot on the right side
    # ax.legend(bbox_to_anchor=(0., 1.02, 1, .102), loc='lower left', mode='expand')
    ax.legend(loc='lower right')
    
    # ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Changed: Use subplots_adjust to control layout - ensure plot gets 60% of horizontal space
    # plt.subplots_adjust(right=0.75)  # Plot area ends at 75% of figure width, leaving 25% for legend
    # plt.tight_layout(rect=[0, 0, 0.75, 1])  # Tight layout only applies to the plot area (left 75%)
    
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    auc_diffs = np.diff(mean_prs, axis=0)
    auc_deltas = np.trapz(auc_diffs, common_pr, axis=1)  # Calculate AUC delta
    curve_keys = list(map(lambda s: s.split(' ')[0], dataset_curves.keys()))
    for i in range(auc_diffs.shape[0]):
        dataset_color = dataset_colors[(i+1) % len(dataset_colors)]
        auc_diffs_pos = np.clip(auc_diffs[i], 0, None)
        auc_area_pos = np.trapz(auc_diffs_pos, common_pr)
        auc_diffs_neg = np.clip(auc_diffs[i], None, 0)
        auc_area_neg = -np.trapz(auc_diffs_neg, common_pr)
        ax2.fill_between(
            common_pr,
            auc_diffs_pos,
            color='green',
            alpha=0.15,
        )
        ax2.fill_between(
            common_pr,
            auc_diffs_neg,
            color='red',
            alpha=0.15,
        )
        ax2.plot(common_pr,
                 auc_diffs[i],
                 c=dataset_color,
                 alpha=0.7,
                 label=f"{curve_keys[i]}->{curve_keys[i+1]}: {auc_deltas[i]:.4f} = ({auc_area_pos:.4f} - {auc_area_neg:.4f})")
        ax2.legend()
        fig2.show()

    return fig, ax


def load_rocs() -> dict:
    roc_csv = loo_results_dir / "roc_curves.npz"
    # dict 
    roc_data = np.load(roc_csv, allow_pickle=True)['arr_0'].item()
    return roc_data

def load_csvs() -> CSVBundle:
    loo_csv = loo_results_dir / "cv_results_4_stages.csv"
    l3o_csv = l3o_results_dir / "lko_add_n_results_4_stages.csv"
    diagnosis_csv = clinical_data_dir / "HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

    loo_df = pd.read_csv(loo_csv) if loo_csv.exists() else None
    l3o_df = pd.read_csv(l3o_csv) if l3o_csv.exists() else None
    diagnosis = pd.read_csv(diagnosis_csv) if diagnosis_csv.exists() else None
    if diagnosis is not None:
        # Standardize subject IDs to match those in the LOO results
        diagnosis['Subject'] = diagnosis['Subject'].str.replace("AWS", "AWS0")

    return CSVBundle(
        loo=loo_df,
        l3o=l3o_df,
        clinical_diagnoses=diagnosis
    )

OSA_COL = "OSA status"
N_ADDED_COL = 'N added'
TRAINING_SET_COL = "Training Data Set"
TESTING_SET_COL = "Testing Data Set"
WSS_FPR_COL = 'Wake Scored as Sleep (FPR)'
WAKE_ACC_COL = 'Wake Accuracy'
DATA_SET_PRETTY_NAMES = {
    "walch_et_al": "Healthy",
    "hf_disordered": "Clinical",
    "hf_raw": "Clinical",
    "dreamt": "DREAMT",
}
def enrich_csvs(bundle: CSVBundle) -> CSVBundle:
    bundle.loo = bundle.loo.merge(
        bundle.clinical_diagnoses,
        left_on="test_ids",
        right_on="Subject",
        how="left"
    )
    bundle.loo[OSA_COL] = bundle.loo[OSA_COL].map({
        "mildosa": "Mild",
        "modosa": "Moderate",
        "sevosa": "Severe"
    })

    

    bundle.loo[TRAINING_SET_COL] = bundle.loo['train_dataset'].map(
        lambda tds: " + ".join(map(
            lambda s : DATA_SET_PRETTY_NAMES.get(s, ""), tds.split("+")))
    )
    bundle.loo[TESTING_SET_COL] = bundle.loo["test_dataset"].map(DATA_SET_PRETTY_NAMES)
    bundle.loo[WAKE_ACC_COL] = bundle.loo['wake_accuracy']
    bundle.loo[WSS_FPR_COL] = 1 - bundle.loo['wake_accuracy']


    bundle.l3o[N_ADDED_COL] = bundle.l3o['roc_legend_key'].str.split(" ").map(lambda e: e[-1])
    bundle.l3o[WAKE_ACC_COL] = bundle.l3o['wake_accuracy']

    return bundle

def set_global_plotting_style():
    font_names = [f.name for f in fm.fontManager.ttflist]
    if 'Arial' in font_names:
        font_family = 'Arial'
    elif 'Helvetica' in font_names:
        font_family = 'Helvetica'
    else:
        font_family = 'sans-serif'
    
    plt.rcParams['font.family'] = font_family
    plt.rcParams['font.size'] = 20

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
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Set font sizes for labels and ticks
    if ax.get_xlabel():
        ax.set_xlabel(ax.get_xlabel(), fontsize=fontsize_labels)
    if ax.get_ylabel():
        ax.set_ylabel(ax.get_ylabel(), fontsize=fontsize_labels)
    
    ax.tick_params(axis='both', which='major', labelsize=fontsize_ticks)
    
    # Remove grid if present
    ax.grid(False)
    
    # Automatically reposition the legend to avoid overlapping with data
    if ax.get_legend() is not None:
        ax.legend(frameon=False, loc='best')
    
    return ax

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
    if not filename.endswith('.png'):
        filename += '.png'
    
    fig.savefig(filename, dpi=dpi, bbox_inches='tight')
    print(f"Figure saved as {filename}")

def create_multipart_figure(image_paths, labels=None, figsize=(10, 10), 
                           label_positions=None, label_fontsize=18, 
                           spacings=None, bg_color=(255, 255, 255)):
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
    canvas = Image.new('RGB', (max_width, total_height), bg_color)
    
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

def make_figure_1():
    loo_wake = 'loo-wake' 
    loo_sleep = 'loo-sleep'
    loo_roc = 'loo-roc'
    l3o_wake = 'l3o-wake'
    loo_diagnosis = 'loo-diagnosis'
    cb_colors = set_colorblind_friendly_colors()
    set_global_plotting_style()
    fig, ax = plt.subplot_mosaic(
        mosaic=[
            [ loo_wake, loo_sleep],
            [loo_diagnosis, loo_roc],
            [l3o_wake, l3o_wake]
        ],
        sharex=False,
        sharey=False,
        figsize=(25, 20)
    )

    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)
    roc_data = load_rocs()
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
        }
    }

    #MARK: loo wake
    sns.violinplot(
        data=df_bundle.loo,
        y=WAKE_ACC_COL,
        # x=TRAINING_SET_COL,
        # hue=TESTING_SET_COL,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_wake],
        **violin_kws
    ) 
    # ax[loo_wake].yaxis.set_label_position("right")
    # ax[loo_wake].yaxis.set_ticks_position("right")
    # ax[loo_wake].set_ylabel("Wake Accuracy")
    ax[loo_wake].set_ylabel(WAKE_ACC_COL)



    #MARK: loo sleep
    sns.violinplot(
        data=df_bundle.loo,
        x=TESTING_SET_COL,
        hue=TRAINING_SET_COL,
        y="sleep_accuracy",
        ax=ax[loo_sleep],
        **violin_kws
    )
    ax[loo_sleep].axhline(y=0.95, ls=":", c="black")
    ax[loo_sleep].set_ylim(0, 1)
    # ax[loo_wake].set_xlim(0, 1)
    # ax[loo_wake].grid(True, axis='x')
    #MARK: l3o wake

    l3o_violin_kwargs = deepcopy(violin_kws)
    l3o_violin_kwargs['split'] = False

    sns.violinplot(
        data=df_bundle.l3o,
        x=N_ADDED_COL,
        y=WAKE_ACC_COL,
        color=cb_colors[2],
        width=0.5,
        ax=ax[l3o_wake],
        **l3o_violin_kwargs
    )
    ax[l3o_wake].set_ylim(0, 1)
    ax[l3o_wake].set_xlabel("Number of Clinical Subjects Added to Training Set")
    ax[l3o_wake].set_ylabel("Wake Accuracy")

    #MARK: loo vs diagnosis
    just_clinicals = df_bundle.loo#[df_bundle.loo['test_dataset'] == "hf_raw"]
    ndiag_str = "Healthy"
    sns.violinplot(
        data=just_clinicals.fillna(value=ndiag_str),
        x=OSA_COL,
        y=WAKE_ACC_COL,
        hue=TRAINING_SET_COL,
        ax=ax[loo_diagnosis],
        order=[ndiag_str, "Mild", "Moderate", "Severe"],
        **violin_kws
    )
    ax[loo_diagnosis].set_ylim(0, 1)

    def legend_name_mapper(s: str) -> str:
        train_part = ""
        if s.startswith("Tr: Healthy"):
            train_part = "Tr: Healthy"
        else:
            train_part = "Tr: Mix"
        
        test_part = ""
        if s.split("Test: ")[-1].startswith("Healthy"):
            test_part = "Healthy"
        else:
            test_part = "Clinical"
        
        return f"{test_part} ({train_part})"
    
    # apply color based on the testing set
    colors = {
        legend_name_mapper(key): cb_colors[1 - int("Test: Healthy" in key)]
        for i, key in enumerate(
            np.unique(df_bundle.loo['roc_legend_key']))
    } 
    styles = ["-", ":"]
    # apply style based on if clinical was included
    styles = {
        legend_name_mapper(key): styles[int("Mix" not in key)]
        for i, key in enumerate(
            np.unique(df_bundle.loo['roc_legend_key']))
    }

    plot_roc_curves(roc_curves=roc_data, axis=ax[loo_roc],
                    legend_pretty_names=legend_name_mapper,
                    legend_color_map=colors,
                    legend_style_map=styles,
                    mean_curves_only=True,
                    add_ci_shading=False,
                    # average="median",
                    average="mean",
                    average_axis="y")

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
    ax[loo_sleep].legend(handles=handles,
                         labels=labels,
                         ncol=len(handles),
                         title=legend.get_title().get_text(),
                         loc='lower center')



    title_font_size = 30
    plotting.add_subplot_title(ax[loo_wake], "A", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_sleep], "B", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_diagnosis], "C", fontsize=title_font_size)
    plotting.add_subplot_title(ax[loo_roc], "D", fontsize=title_font_size)
    plotting.add_subplot_title(ax[l3o_wake], "E", fontsize=title_font_size)
    fig.tight_layout(pad=0.5)
    fig.savefig(results_dir / "figure_1.png", dpi=300)

if __name__ == "__main__":
    make_figure_1()
    