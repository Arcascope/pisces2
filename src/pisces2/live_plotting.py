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
        palette: Optional[Dict[str, str]] = None,
        pretty_set_names: Optional[Dict[str, str]] = None,
    ):
        """Initialize the plotter.

        Args:
            output_dir: Directory to save figures
            training_set_name: Name of training set(s) for titles
            num_classes: Number of classes being predicted
            palette: Optional custom color palette (dataset_name -> color)
        """
        self.output_dir = output_dir
        self.palette = palette or self._default_palette()
        self.pretty_set_names = pretty_set_names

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
            "hf_cleaned+walch_et_al": cb_colors[2],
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

    def update_plots_from_csv(self, csv_path: Path):
        if not csv_path.exists():
            print(f"CSV file not found: {csv_path}")
            return

        df = pd.read_csv(csv_path)
        self.update_plots(df)

    def update_plots_from_multiple_csvs(self, csv_paths: List[Path]):
        df_list = []
        columns_found = []
        for csv_path in csv_paths:
            try:
                df = pd.read_csv(csv_path)
            except:
                # TODO: add logging
                print(f"Error loading CSV: {csv_path}")
                continue
            if not columns_found:
                columns_found = df.columns
                continue
            try:
                n_col = len(df.columns)
                assert n_col == len(columns_found)
                assert np.all([df.columns[i] == columns_found[i] for i in range(n_col)])
            except AssertionError:
                print(
                    "CSVs do not all have the same columns!\n"
                    f"Expected:\t{columns_found}\n"
                    f"Found:\t{df.columns}"
                )
        self.update_plots(df_list)

    def update_plots(self, df: pd.DataFrame | List[pd.DataFrame]):
        """Read CSV and regenerate all plots.

        Args:
            csv_path: Path to CSV file with CV results
        """
        if isinstance(df, list):
            df = pd.concat(df, ignore_index=True)

        if len(df) == 0:
            print("No data in CSV yet")
            return

        print(f"\nUpdating live plots ({len(df)} results)...")

        # Generate each plot type
        try:
            self._plot_boxen_wake_accuracy(df)
            self._plot_boxen_sleep_accuracy(df)

            # Only generate if we have ROC data
            if "fpr" in df.columns or any("roc" in col.lower() for col in df.columns):
                self._plot_roc_curves(df)

            print(f"  Plots saved to {self.fig_dir}")

        except Exception as e:
            print(f"Error generating plots: {e}")

    def get_pretty_set_name(self, combined_set_name: str, delimiter: str = "+") -> str:
        if self.pretty_set_names is None:
            return combined_set_name
        individual_sets = combined_set_name.split(delimiter)

        pretty_sets = map(lambda s: self.pretty_set_names.get(s, s), individual_sets)
        return "+".join(list(pretty_sets))

    def _enrich_df(self, df: pd.DataFrame, pretty_x_col: str, pretty_hue_col: str):
        df_copy = df.copy()
        x_col = "test_dataset" if "test_dataset" in df.columns else "dataset"
        hue_col = "train_dataset" if "train_dataset" in df.columns else None
        df_copy[pretty_x_col] = df_copy[x_col].apply(self.get_pretty_set_name)
        df_copy[pretty_hue_col] = df_copy[hue_col].apply(self.get_pretty_set_name)
        return df_copy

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

        self._add_wake_accuracy_subplot(df, ax)

        ax.set_ylabel("Wake Accuracy", fontweight="bold")
        ax.set_xlabel("Test Dataset", fontweight="bold")
        ax.set_title(f"Wake Accuracy by Training Set", fontweight="bold")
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

        added = self._add_sleep_accuracy_subplot(df, ax)

        if not added:
            return
        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_xlabel("Test Dataset", fontweight="bold")
        ax.set_title(f"Sleep Accuracy by Training Set", fontweight="bold")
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
            f"Sleep vs Wake Tradeoff by Training Set",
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
            f"Cross-Validation Summary by Training Set",
            fontsize=14,
            fontweight="bold",
        )

        fig.savefig(self.fig_dir / "summary_figure.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _add_wake_accuracy_subplot(self, df: pd.DataFrame, ax: plt.Axes) -> bool:
        """Add wake accuracy plot to existing axes."""
        y_col = (
            "wake_accuracy_train_threshold"
            if "wake_accuracy_train_threshold" in df.columns
            else "class_0_accuracy"
        )
        if y_col not in df.columns:
            return
        # Create plot
        x_col = "pretty_x"
        hue_col = "pretty_hue"
        try:
            sns.boxenplot(
                data=self._enrich_df(df, pretty_x_col=x_col, pretty_hue_col=hue_col),
                x=x_col,
                y=y_col,
                hue=hue_col,
                palette=self.palette,
                ax=ax,
            )
        except Exception as e:
            print(f"Could not create wake accuracy boxenplot: {e}")
            plt.close(fig)
            return False
        ax.set_ylabel("Wake Accuracy", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5)
        make_plot_pretty(ax)
        return True

    def _add_sleep_accuracy_subplot(self, df: pd.DataFrame, ax: plt.Axes) -> bool:
        """Add sleep accuracy plot to existing axes."""
        y_col = (
            "sleep_accuracy_train_threshold"
            if "sleep_accuracy_train_threshold" in df.columns
            else "class_1_accuracy"
        )
        if y_col not in df.columns:
            return

        # Create plot
        x_col = "pretty_x"
        hue_col = "pretty_hue"
        try:
            sns.boxenplot(
                data=self._enrich_df(df, pretty_x_col=x_col, pretty_hue_col=hue_col),
                x=x_col,
                y=y_col,
                hue=hue_col,
                palette=self.palette,
                ax=ax,
            )
        except Exception as e:
            print(f"Could not create sleep accuracy boxenplot: {e}")
            plt.close(fig)
            return False
        ax.set_ylabel("Sleep Accuracy", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5)
        make_plot_pretty(ax)
        return True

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

    def debug_plot(
        subject_id: str,
        dataset_name: str,
        num_classes: int,
        class_info: Dict[int, str],
        y_true_subj: np.ndarray,
        y_pred_proba_subj: np.ndarray,
        test_x: np.ndarray,
        test_x_idx: int,
        test_threshold: float,
        unique_key_suffix: str,
        output_dir: Path,
        row_data: Dict[str, float],
        wake_class: int = 0,
    ):
        """Generate and save debug plots for a single subject."""

        # ax 0 : predicted sleep probability
        # ax 1 : predicted sleep wake using test threshold, plotted as boxes of different heights and colors
        #    - sleep is blue box height 1, spanning x-axis indices where predicted label is sleep
        #    - wake is orange box height 1.2, spanning x-axis indices where predicted label is wake
        # ax 2 : true sleep/wake, plotted as boxes of different heights and colors
        #    - sleep is blue box height 1, spanning x-axis indices where true label is sleep
        #    - wake is orange box height 1.2, spanning x-axis indices where true label is wake
        # ax 3: stack plot of predicted class probabilities over time, plotted using .fill_between.
        #    - each class has a different color
        #    - wake on top, REM, then NREM/light, then deep on bottom (if applicable)
        #    - if 2 classes, only wake and sleep, but still use .fill_between.
        # ax 4: true class labels, plotted as boxes of different heights as above.
        #    - if 2 classes, this ends up being a duplicate of ax 2, but that's okay.
        #    - consistent coloring with the stack plot above.
        #    - if 4 classes:
        #    --- REM is a box of height 0.33, NREM light is 0.66, deep is 1.0, wake is 1.2
        #    - if 3 classes:
        #    --- REM is a box of height 0.5, NREM is 1.0, wake is 1.2
        # ax 5 and onward: individual feature line plots, indexing test_x[i, :, f]
        def plot_sort_index(class_name):
            sort_order_map = {
                "wake": 5,
                "sleep": 1,
                "nrem": 1,
                "light": 1,
                "deep": 2,
                "rem": 4,
            }
            return sort_order_map.get(class_name.lower(), 99)

        def class_color(class_name: str):
            color_map = {
                "wake": "orange",  # Wake
                "sleep": "blue",  # Sleep / NREM / Light
                "nrem": "blue",  # NREM
                "deep": "blue",  # Deep
                "light": "lightblue",  # Light
                "rem": "purple",  # REM
            }
            return color_map.get(class_name.lower(), "gray")

        def class_box_height(idx, classes_in_plot: int = num_classes):
            # Wake, (Sleep/NREM/Light)
            height_map = {0: 1.2, 1: 1.0}
            if classes_in_plot == 4:
                # Deep, REM
                height_map |= {2: 0.66, 3: 0.33}
            elif classes_in_plot == 3:
                # REM
                height_map |= {2: 0.5}
            return height_map.get(idx, 1.0)

        time_indices = np.arange(len(y_true_subj))
        sleep_proba = 1 - y_pred_proba_subj[..., wake_class]
        pred_labels = (sleep_proba >= test_threshold).astype(int)
        sleep_class = 1 - wake_class
        true_labels = np.where(
            y_true_subj == sleep_class, 1, y_true_subj
        )  # binary for plotting
        n_features = test_x.shape[-1]
        n_rows = 5 + n_features
        fig, axes = plt.subplots(n_rows, 1, figsize=(15, 3 * n_rows), sharex=True)
        # Ax 0: predicted sleep probability
        axes[0].plot(time_indices, sleep_proba, label="Predicted Sleep Probability")
        axes[0].axhline(
            y=test_threshold,
            color="r",
            linestyle="--",
            label=f"Test {100 * row_data['wake_accuracy_test_threshold']:.2f} \%",
        )
        axes[0].set_ylabel("Sleep Probability")
        axes[0].legend()

        # Ax 1: predicted sleep/wake boxes
        for label_value, label_text in [(1, "Sleep"), (0, "Wake")]:
            color = class_color(label_text)
            height = class_box_height(label_value, 2)
            indices = np.where(pred_labels == label_value)[0]
            if len(indices) > 0:
                # Find gaps to split into contiguous blocks
                gaps = np.where(np.diff(indices) > 1)[0]
                blocks = np.split(indices, gaps + 1)

                # Plot each contiguous block
                for block_idx, block in enumerate(blocks):
                    # Only add label for first block to avoid duplicates
                    label = label_text if block_idx == 0 else None
                    axes[1].axvspan(
                        xmin=time_indices[block[0]],
                        xmax=time_indices[block[-1]],
                        ymin=0,
                        ymax=height
                        / 1.5,  # Normalize to ~0.8 for wake, ~0.67 for sleep
                        color=color,
                        label=label,
                        alpha=0.7,
                    )
        axes[1].set_ylim(0, 1.5)
        axes[1].set_ylabel("Predicted Sleep/Wake")
        axes[1].legend()

        # Ax 2: true sleep/wake boxes
        for label_value, label_text in [(1, "Sleep"), (0, "Wake")]:
            color = class_color(label_text)
            height = class_box_height(label_value, 2)
            indices = np.where(true_labels == label_value)[0]
            if len(indices) > 0:
                gaps = np.where(np.diff(indices) > 1)[0]
                blocks = np.split(indices, gaps + 1)

                for block_idx, block in enumerate(blocks):
                    label = label_text if block_idx == 0 else None
                    axes[2].axvspan(
                        xmin=time_indices[block[0]],
                        xmax=time_indices[block[-1]],
                        ymin=0,
                        ymax=height / 1.5,
                        color=color,
                        label=label,
                        alpha=0.7,
                    )
        axes[2].set_ylim(0, 1.5)
        axes[2].set_ylabel("True Sleep/Wake")
        axes[2].legend()

        # Ax 3: stack plot of predicted class probabilities
        class_probs = []
        class_labels = []
        indexed_items = list(
            map(
                lambda item: (plot_sort_index(item[1]), item[0], item[1]),
                class_info.items(),
            )
        )
        indexed_items.sort()
        for sort_key, class_idx, class_name in indexed_items:
            class_probs.append(y_pred_proba_subj[..., class_idx])
            class_labels.append(class_name)

        class_probs = np.array(class_probs)
        cumul_proba = np.zeros_like(class_probs[0])
        for j in range(len(class_labels)):
            this_label = class_labels[j]
            this_probs = class_probs[j]
            axes[3].fill_between(
                time_indices,
                cumul_proba,
                cumul_proba + this_probs,
                label=this_label,
                color=class_color(this_label),
                alpha=0.7,
            )
            cumul_proba += this_probs
        axes[3].set_ylabel("Predicted Class Probabilities")
        axes[3].legend(loc="upper left")

        # Ax 4: true class labels boxes
        # Track which classes we've added to legend
        legend_added = set()

        for sort_idx, class_idx, class_name in indexed_items:
            indices = np.where(y_true_subj == class_idx)[0]

            height = class_box_height(class_idx, num_classes)
            color = class_color(class_name)

            if len(indices) > 0:
                gaps = np.where(np.diff(indices) > 1)[0]
                blocks = np.split(indices, gaps + 1)

                for block in blocks:
                    # Only add label once per class
                    label = class_name if class_name not in legend_added else None
                    if label:
                        legend_added.add(class_name)

                    axes[4].axvspan(
                        xmin=time_indices[block[0]],
                        xmax=time_indices[block[-1]],
                        ymin=0,
                        ymax=height / 1.5,  # Normalize heights
                        color=color,
                        label=label,
                        alpha=0.7,
                    )

        axes[4].set_ylim(0, 1.5)
        axes[4].set_ylabel("True Class Labels")
        axes[4].legend(loc="upper left")

        # Ax 5 and onward: individual feature line plots
        # could have different time scale for inputs and outputs (15 second inputs, 30 second outputs)
        features_times = np.linspace(0, time_indices[-1], test_x.shape[1])
        feature_names = [
            "Frequency Sum",
            "Heart Rate",
            "HR STD",
            "Breathing Rate",
            "BR STD",
        ]
        feature_colors = ["black", "red", "blue", "orange", "purple"]
        for f in range(n_features):
            feature_name = (
                feature_names[f] if f < len(feature_names) else f"Feature {f}"
            )
            axes[5 + f].plot(
                features_times,
                test_x[test_x_idx, :, f],
                color=feature_colors[f],
                label=feature_name,
            )
            axes[5 + f].set_ylabel(feature_name)
            axes[5 + f].legend(loc="upper left")

        axes[-1].set_xlim(0, features_times[-1])
        axes[-1].set_xlabel("Time Index")
        plt.suptitle(f"Debug Plots for Subject {subject_id} from {dataset_name}")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        debug_plot_path = (
            output_dir
            / "live_figures"
            / f"{unique_key_suffix}_debug_plot_{subject_id}.png"
        )
        fig.savefig(debug_plot_path, dpi=250)
        print(f"Saved debug plot to {debug_plot_path}")
        plt.close(fig)


if __name__ == "__main__":
    import argparse
