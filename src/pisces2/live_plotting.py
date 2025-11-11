"""Live visualization during cross-validation experiments.

This module provides real-time plotting of CV results, generating
figures similar to those in make_all_figures_training_set_section.py
with consistent colors and styling.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from scipy import stats

import senpy


def set_colorblind_friendly_colors():
    """Return colorblind-friendly palette matching paper figures."""
    return [
        "#0173B2",  # Blue - Healthy
        "#DE8F05",  # Orange - Clinical
        "#029E73",  # Green - Healthy + Clinical
        "#CC78BC",  # Purple
        "#CA9161",  # Tan
        "#FBAFE4",  # Pink
        "#949494",  # Gray - DREAMT
        "#ECE133",  # Yellow
    ]


def make_plot_pretty(ax, grid=True):
    """Apply consistent styling to plot axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)


class LiveCVPlotter:
    """Create and update plots during CV experiments.

    This class generates visualizations that match the style and colors
    of make_all_figures_training_set_section.py for consistency across
    experiments.
    """

    def __init__(
        self,
        output_dir: Path,
        training_set_name: str,
        num_classes: int = 2,
        palette: Optional[Dict[str, str]] = None,
    ):
        """Initialize the plotter.

        Args:
            output_dir: Directory to save figures
            training_set_name: Name of training set(s) for titles
            num_classes: Number of classes being predicted
            palette: Optional custom color palette (dataset_name -> color)
        """
        self.output_dir = output_dir
        self.training_set_name = training_set_name
        self.num_classes = num_classes
        self.palette = palette or self._default_palette()

        # Set up figure directory
        self.fig_dir = output_dir / "live_figures"
        self.fig_dir.mkdir(exist_ok=True)

        # Configure matplotlib style
        self._setup_style()

        print(f"Live plots will be saved to: {self.fig_dir}")

    def _default_palette(self) -> Dict[str, str]:
        """Default color palette matching paper figures."""
        cb_colors = set_colorblind_friendly_colors()
        return {
            "Healthy": cb_colors[0],
            "walch_et_al": cb_colors[0],
            "Clinical": cb_colors[1],
            "hf_cleaned": cb_colors[1],
            "hf_raw": cb_colors[1],
            "Healthy + Clinical": cb_colors[2],
            "DREAMT": cb_colors[6],
            "dreamt": cb_colors[6],
            "Hybrid": cb_colors[3],
            "hybrid_motion": cb_colors[3],
            "CHOP": cb_colors[4],
            "chop": cb_colors[4],
        }

    def _setup_style(self):
        """Configure matplotlib styling for consistent appearance."""
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
        plt.rcParams["font.size"] = 10
        plt.rcParams["axes.labelsize"] = 11
        plt.rcParams["axes.titlesize"] = 12
        plt.rcParams["xtick.labelsize"] = 9
        plt.rcParams["ytick.labelsize"] = 9
        plt.rcParams["legend.fontsize"] = 9

    def update_plots(self, csv_path: Path):
        """Read CSV and regenerate all plots.

        Args:
            csv_path: Path to CSV file with CV results
        """
        if not csv_path.exists():
            print(f"CSV file not found: {csv_path}")
            return

        df = pd.read_csv(csv_path)

        if len(df) == 0:
            print("No data in CSV yet")
            return

        print(f"\nUpdating live plots ({len(df)} results)...")

        # Generate each plot type
        try:
            self._plot_boxen_wake_accuracy(df)
            self._plot_boxen_sleep_accuracy(df)

            if self.num_classes == 2:
                self._plot_sleep_vs_wake_tradeoff(df)

            # Only generate if we have ROC data
            if "fpr" in df.columns or any("roc" in col.lower() for col in df.columns):
                self._plot_roc_curves(df)

            print(f"  Plots saved to {self.fig_dir}")

        except Exception as e:
            print(f"Error generating plots: {e}")

    def _plot_boxen_wake_accuracy(self, df: pd.DataFrame):
        """Create boxenplot of wake accuracy by test dataset."""
        fig, ax = plt.subplots(figsize=(10, 6))

        # Determine which column to use
        if "wake_accuracy_train_threshold" in df.columns:
            y_col = "wake_accuracy_train_threshold"
        elif "class_0_accuracy" in df.columns:
            y_col = "class_0_accuracy"
        else:
            print("No wake accuracy column found")
            plt.close(fig)
            return

        # Create plot
        try:
            sns.boxenplot(
                data=df,
                x="test_dataset" if "test_dataset" in df.columns else "dataset",
                y=y_col,
                hue="train_dataset" if "train_dataset" in df.columns else None,
                palette=self.palette,
                ax=ax,
            )
        except Exception as e:
            print(f"Could not create wake accuracy boxenplot: {e}")
            plt.close(fig)
            return

        ax.set_ylabel("Wake Accuracy", fontweight="bold")
        ax.set_xlabel("Test Dataset", fontweight="bold")
        ax.set_title(
            f"Wake Accuracy - Training: {self.training_set_name}", fontweight="bold"
        )
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, linewidth=1)

        make_plot_pretty(ax)
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / "wake_accuracy_boxen.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    def _plot_boxen_sleep_accuracy(self, df: pd.DataFrame):
        """Create boxenplot of sleep accuracy by test dataset."""
        fig, ax = plt.subplots(figsize=(10, 6))

        # Determine which column to use
        if "sleep_accuracy_train_threshold" in df.columns:
            y_col = "sleep_accuracy_train_threshold"
        elif "class_1_accuracy" in df.columns:
            y_col = "class_1_accuracy"
        else:
            print("No sleep accuracy column found")
            plt.close(fig)
            return

        # Create plot
        try:
            sns.boxenplot(
                data=df,
                x="test_dataset" if "test_dataset" in df.columns else "dataset",
                y=y_col,
                hue="train_dataset" if "train_dataset" in df.columns else None,
                palette=self.palette,
                ax=ax,
            )
        except Exception as e:
            print(f"Could not create sleep accuracy boxenplot: {e}")
            plt.close(fig)
            return

        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_xlabel("Test Dataset", fontweight="bold")
        ax.set_title(
            f"Sleep Accuracy - Training: {self.training_set_name}", fontweight="bold"
        )
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, linewidth=1)

        make_plot_pretty(ax)
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / "sleep_accuracy_boxen.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    def _plot_sleep_vs_wake_tradeoff(self, df: pd.DataFrame):
        """Plot sleep accuracy vs wake accuracy tradeoff."""
        fig, ax = plt.subplots(figsize=(8, 8))

        wake_col = (
            "wake_accuracy_train_threshold"
            if "wake_accuracy_train_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_train_threshold"
            if "sleep_accuracy_train_threshold" in df.columns
            else "class_1_accuracy"
        )

        if wake_col not in df.columns or sleep_col not in df.columns:
            plt.close(fig)
            return

        # Group by dataset
        dataset_col = "test_dataset" if "test_dataset" in df.columns else "dataset"

        for dataset_name in df[dataset_col].unique():
            subset = df[df[dataset_col] == dataset_name]
            color = self.palette.get(dataset_name, "#333333")

            ax.scatter(
                subset[wake_col],
                subset[sleep_col],
                alpha=0.6,
                s=50,
                color=color,
                label=dataset_name,
                edgecolors="white",
                linewidth=0.5,
            )

        # Add reference lines
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.3, linewidth=1)
        ax.axvline(x=0.95, color="gray", linestyle="--", alpha=0.3, linewidth=1)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.2, linewidth=1)

        ax.set_xlabel("Wake Accuracy", fontweight="bold")
        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_title(
            f"Sleep vs Wake Tradeoff - Training: {self.training_set_name}",
            fontweight="bold",
        )
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right")
        ax.set_aspect("equal")

        make_plot_pretty(ax)
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / "sleep_wake_tradeoff.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    def _plot_roc_curves(self, df: pd.DataFrame):
        """Create averaged ROC curves if ROC data is available.

        Note: This is a placeholder. Full implementation would require
        ROC data to be saved by the scorer.
        """
        # This would need ROC curve data (fpr, tpr arrays) saved during CV
        # For now, just create a placeholder
        pass

    def create_summary_figure(self, csv_path: Path):
        """Create a comprehensive summary figure with multiple subplots.

        This creates a figure similar to make_all_figures_training_set_section.py
        with multiple panels showing different aspects of performance.

        Args:
            csv_path: Path to CSV file with CV results
        """
        if not csv_path.exists():
            return

        df = pd.read_csv(csv_path)
        if len(df) == 0:
            return

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # Top left: Wake accuracy boxenplot
        ax1 = fig.add_subplot(gs[0, 0])
        self._add_wake_accuracy_subplot(df, ax1)

        # Top right: Sleep accuracy boxenplot
        ax2 = fig.add_subplot(gs[0, 1])
        self._add_sleep_accuracy_subplot(df, ax2)

        # Bottom left: Tradeoff plot
        ax3 = fig.add_subplot(gs[1, 0])
        self._add_tradeoff_subplot(df, ax3)

        # Bottom right: Summary statistics
        ax4 = fig.add_subplot(gs[1, 1])
        self._add_summary_stats(df, ax4)

        fig.suptitle(
            f"Cross-Validation Summary - Training: {self.training_set_name}",
            fontsize=14,
            fontweight="bold",
        )

        fig.savefig(self.fig_dir / "summary_figure.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _add_wake_accuracy_subplot(self, df: pd.DataFrame, ax: plt.Axes):
        """Add wake accuracy plot to existing axes."""
        y_col = (
            "wake_accuracy_train_threshold"
            if "wake_accuracy_train_threshold" in df.columns
            else "class_0_accuracy"
        )
        if y_col not in df.columns:
            return

        dataset_col = "test_dataset" if "test_dataset" in df.columns else "dataset"

        sns.boxenplot(
            data=df,
            x=dataset_col,
            y=y_col,
            hue="train_dataset" if "train_dataset" in df.columns else None,
            palette=self.palette,
            ax=ax,
        )
        ax.set_ylabel("Wake Accuracy", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5)
        make_plot_pretty(ax)

    def _add_sleep_accuracy_subplot(self, df: pd.DataFrame, ax: plt.Axes):
        """Add sleep accuracy plot to existing axes."""
        y_col = (
            "sleep_accuracy_train_threshold"
            if "sleep_accuracy_train_threshold" in df.columns
            else "class_1_accuracy"
        )
        if y_col not in df.columns:
            return

        dataset_col = "test_dataset" if "test_dataset" in df.columns else "dataset"

        sns.boxenplot(
            data=df,
            x=dataset_col,
            y=y_col,
            hue="train_dataset" if "train_dataset" in df.columns else None,
            palette=self.palette,
            ax=ax,
        )
        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5)
        make_plot_pretty(ax)

    def _add_tradeoff_subplot(self, df: pd.DataFrame, ax: plt.Axes):
        """Add sleep/wake tradeoff plot to existing axes."""
        wake_col = (
            "wake_accuracy_train_threshold"
            if "wake_accuracy_train_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_train_threshold"
            if "sleep_accuracy_train_threshold" in df.columns
            else "class_1_accuracy"
        )

        if wake_col not in df.columns or sleep_col not in df.columns:
            return

        dataset_col = "test_dataset" if "test_dataset" in df.columns else "dataset"

        for dataset_name in df[dataset_col].unique():
            subset = df[df[dataset_col] == dataset_name]
            color = self.palette.get(dataset_name, "#333333")
            ax.scatter(
                subset[wake_col],
                subset[sleep_col],
                alpha=0.6,
                s=40,
                color=color,
                label=dataset_name,
                edgecolors="white",
                linewidth=0.5,
            )

        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.3)
        ax.axvline(x=0.95, color="gray", linestyle="--", alpha=0.3)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.2)
        ax.set_xlabel("Wake Accuracy", fontweight="bold")
        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_aspect("equal")
        make_plot_pretty(ax)

    def _add_summary_stats(self, df: pd.DataFrame, ax: plt.Axes):
        """Add summary statistics table to existing axes."""
        ax.axis("off")

        # Compute summary statistics
        wake_col = (
            "wake_accuracy_train_threshold"
            if "wake_accuracy_train_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_train_threshold"
            if "sleep_accuracy_train_threshold" in df.columns
            else "class_1_accuracy"
        )

        stats_text = f"Summary Statistics (n={len(df)})\n\n"

        if wake_col in df.columns:
            stats_text += f"Wake Accuracy:\n"
            stats_text += (
                f"  Mean: {df[wake_col].mean():.3f} ± {df[wake_col].std():.3f}\n"
            )
            stats_text += f"  Median: {df[wake_col].median():.3f}\n"
            stats_text += f"  Min: {df[wake_col].min():.3f}\n"
            stats_text += f"  Max: {df[wake_col].max():.3f}\n\n"

        if sleep_col in df.columns:
            stats_text += f"Sleep Accuracy:\n"
            stats_text += (
                f"  Mean: {df[sleep_col].mean():.3f} ± {df[sleep_col].std():.3f}\n"
            )
            stats_text += f"  Median: {df[sleep_col].median():.3f}\n"
            stats_text += f"  Min: {df[sleep_col].min():.3f}\n"
            stats_text += f"  Max: {df[sleep_col].max():.3f}\n"

        ax.text(
            0.1,
            0.9,
            stats_text,
            transform=ax.transAxes,
            fontfamily="monospace",
            fontsize=9,
            verticalalignment="top",
        )

    def _plot_spectrogram_and_predictions(
        self,
        test_x,
        test_y,
        out_bin,
        sleep_proba,
        threshold,
        out_proba,
        test_set,
        test_sub_ids,
        test_id,
        output_dir,
        num_classes,
    ):
        # make debug plot
        nrows = 3 if num_classes == 2 else 4
        fig, ax = plt.subplots(nrows=nrows, figsize=(20, 5), sharex=True)
        test_x_plot = np.max(test_x, axis=-1)
        ax[0].imshow(
            test_x_plot.T,
            aspect="auto",
            origin="lower",
            interpolation="none",
            resample=False,
        )
        ax[0].set_title(f"Spectrogram for {test_set[0]} {test_sub_ids[0]}")
        ax[1].plot(test_y)
        ax[1].plot(out_bin)
        ax[2].plot(sleep_proba, color="blue")
        # ax[2].set_ylim(0, 1)
        ax[2].fill_between(
            np.arange(len(sleep_proba)),
            sleep_proba,
            1,
            where=(sleep_proba >= threshold),
            color="blue",
            alpha=0.3,
            label="predicted sleep",
            ec="black",
        )
        ax[2].fill_between(
            np.arange(len(sleep_proba)),
            0,
            sleep_proba,
            where=(sleep_proba < threshold),
            color="yellow",
            label="predicted wake",
            ec="orange",
        )
        ax[1].set_title(f"PSG for {test_set[0]} {test_sub_ids[0]}")
        ax[2].set_title(
            f"Probabilities predicted by LSTM for {test_set[0]} {test_sub_ids[0]}"
        )
        if nrows == 4:
            # plot class probabilities
            classes = (
                ["wake", "nrem", "rem"]
                if num_classes == 3
                else ["wake", "nrem_light", "nrem_deep", "rem"]
            )
            for cls in range(num_classes):
                fill_low = 0 if cls == 0 else np.sum(out_proba[0][:, :cls], axis=-1)
                fill_high = fill_low + out_proba[0][:, cls]
                ax[3].fill_between(
                    np.arange(len(sleep_proba)),
                    fill_low,
                    fill_high,
                    color=plt.cm.viridis(cls / num_classes),
                    alpha=0.3,
                    label=f"predicted {classes[cls]}",
                    ec="black",
                )
            ax[3].legend(loc="upper right")
            ax[3].set_title(
                f"Class probabilities predicted by LSTM for {test_set[0]} {test_sub_ids[0]}"
            )
        save_path = output_dir / f"{test_id}_predictions.png"
        fig.tight_layout()
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
