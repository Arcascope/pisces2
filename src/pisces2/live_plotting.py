"""Live visualization during cross-validation experiments.

This module provides real-time plotting of CV results, generating
figures similar to those in make_all_figures_training_set_section.py
with consistent colors and styling.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
from scipy import stats

import pisces2.roc_analysis as roca
import pisces2.plotting as plotting
from pisces2.stats import quick_ci95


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
        diagnosis_csv: Optional[Path] = None,
        title_tag: Optional[str] = None,
    ):
        """Initialize the plotter.

        Args:
            output_dir: Directory to save figures
            palette: Optional custom color palette (dataset_name -> color)
            pretty_set_names: Optional mapping of dataset names to display names
            diagnosis_csv: Optional path to clinical diagnosis CSV file
        """
        plotting.set_global_plotting_style()
        plotting.set_colorblind_friendly_colors()
        self.output_dir = output_dir
        self.palette = palette or plotting.DEFAULT_PALETTE
        self.pretty_set_names = pretty_set_names
        self.diagnosis_csv = diagnosis_csv
        self.diagnosis_df = None
        self.title_tag = title_tag

        # Load diagnosis data if provided
        if self.diagnosis_csv is not None and self.diagnosis_csv.exists():
            self.diagnosis_df = pd.read_csv(diagnosis_csv)

        # Set up figure directory
        self.fig_dir = output_dir / "live_figures"
        self.fig_dir.mkdir(exist_ok=True)

        # Configure matplotlib style
        self._setup_style()

        print(f"Live plots will be saved to: {self.fig_dir}")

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

    @staticmethod
    def _ensure_mape_cols(df: pd.DataFrame) -> pd.DataFrame:
        """Compute WASO MAPE and TST MAPE columns if not already present.

        Note: WASO MAPE is now computed in cv_scorer.py, so this is primarily
        for backward compatibility with older CSV files that don't have the column.
        """
        copied = False
        for suffix in ["_val_threshold", "_test_threshold"]:
            # WASO MAPE = |pred_waso - true_waso| / true_waso * 100
            # This computation matches the one in cv_scorer.py
            pred_waso = f"pred_waso_minutes{suffix}"
            true_waso = "true_waso_minutes"
            waso_mape = f"waso_mape{suffix}"
            if pred_waso in df.columns and true_waso in df.columns and waso_mape not in df.columns:
                if not copied:
                    df = df.copy()
                    copied = True
                denom = df[true_waso].clip(lower=1e-6)
                df[waso_mape] = (df[pred_waso] - df[true_waso]).abs() / denom * 100

            # TST MAPE = |tst_error| / true_sleep * 100
            tst_err = f"tst_error{suffix}"
            true_sleep = "true_sleep_minutes"
            tst_mape = f"tst_mape{suffix}"
            if tst_err in df.columns and true_sleep in df.columns and tst_mape not in df.columns:
                if not copied:
                    df = df.copy()
                    copied = True
                denom = df[true_sleep].clip(lower=1e-6)
                df[tst_mape] = df[tst_err].abs() / denom * 100
        return df

    @staticmethod
    def _get_waso_mape_col(df: pd.DataFrame) -> str | None:
        for col in ["waso_mape_val_threshold", "waso_mape_test_threshold"]:
            if col in df.columns:
                return col
        return None

    @staticmethod
    def _get_tst_mape_col(df: pd.DataFrame) -> str | None:
        for col in ["tst_mape_val_threshold", "tst_mape_test_threshold"]:
            if col in df.columns:
                return col
        return None

    def _add_metric_bar_subplot(
        self,
        df: pd.DataFrame,
        ax: plt.Axes,
        y_col: str,
        ylabel: str,
        legend: bool = False,
        label_fmt: str = "{:.1f}%",
        label_offset: float = 0.2,
    ) -> bool:
        """Bar plot with mean height, value label on top, and 95% CI error bars."""
        if y_col not in df.columns:
            return False
        x_col = self.x_col()
        hue_col = self.hue_col()
        df_enriched = self._enrich_df(df, pretty_x_col=x_col, pretty_hue_col=hue_col)
        df_enriched.dropna(subset=y_col, inplace=True)
        hue_datasets = df_enriched[hue_col].unique()

        # Compute mean and CI per (x, hue) group
        grouped = df_enriched.groupby([x_col, hue_col])[y_col]
        means = grouped.mean()
        cis = grouped.apply(lambda g: quick_ci95(g.values) if len(g) > 1 else 0.0)

        # Build a tidy summary for plotting
        summary = means.rename("mean").to_frame()
        summary["ci"] = cis
        summary = summary.reset_index()

        boxen_kws = self._get_boxen_kws(hue_datasets)
        palette_used = boxen_kws["palette"]
        hue_order = boxen_kws["hue_order"]
        x_categories = sorted(summary[x_col].unique())

        n_hue = len(hue_order)
        n_x = len(x_categories)
        bar_width = 0.8 / max(n_hue, 1)

        for j, hue_val in enumerate(hue_order):
            for i, x_val in enumerate(x_categories):
                row = summary[(summary[x_col] == x_val) & (summary[hue_col] == hue_val)]
                if row.empty:
                    continue
                mean_val = row["mean"].iloc[0]
                ci_val = row["ci"].iloc[0]
                x_pos = i + (j - (n_hue - 1) / 2) * bar_width
                color = palette_used.get(hue_val, "#333333")
                label = hue_val if i == 0 else None
                ax.bar(
                    x_pos, mean_val, width=bar_width, color=color,
                    label=label, edgecolor="white", linewidth=0.5,
                )
                ax.errorbar(
                    x_pos, mean_val, yerr=ci_val,
                    fmt="none", ecolor="black", capsize=3, linewidth=1.2,
                )
                ax.text(
                    x_pos - bar_width/3, mean_val + label_offset,
                    label_fmt.format(mean_val),
                    ha="center", va="bottom", fontsize=8,
                )

        ax.set_xticks(range(n_x))
        ax.set_xticklabels(x_categories)
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_xlabel("Test Subject Data Set")
        self.adjust_legend(ax, legend)
        plotting.make_plot_pretty(ax)
        return True

    def _add_metric_boxen_subplot(
        self,
        df: pd.DataFrame,
        ax: plt.Axes,
        y_col: str,
        ylabel: str,
        ref_line: float | None = None,
        ylim: Tuple[float, float] | None = None,
        legend: bool = False,
    ) -> bool:
        """Generic boxenplot subplot for any metric column."""
        if y_col not in df.columns:
            return False
        x_col = self.x_col()
        hue_col = self.hue_col()
        df_enriched = self._enrich_df(df, pretty_x_col=x_col, pretty_hue_col=hue_col)
        hue_datasets = df_enriched[hue_col].unique()
        sns.boxenplot(
            data=df_enriched,
            x=x_col,
            y=y_col,
            hue=hue_col,
            ax=ax,
            **self._get_boxen_kws(hue_datasets),
        )
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_xlabel("Test Subject Data Set")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if ref_line is not None:
            ax.axhline(y=ref_line, color="gray", linestyle="--", alpha=0.5)
        self.adjust_legend(ax, legend)
        plotting.make_plot_pretty(ax)
        return True

    def plot_training_history(self, history, save_name: str = "latest"):
        """Plot all training metrics from a model.fit() history in a grid.

        Pairs train/val metrics in the same subplot. Saves to fig_dir.

        Args:
            history: A keras History object or a dict of {metric: [values]}.
            save_name: Identifier for the saved figure filename.
        """
        try:
            history_dict = history.history if hasattr(history, "history") else history
            if not history_dict:
                return

            # Group metrics by base name (strip "val_" prefix)
            base_metrics = sorted(
                {k.replace("val_", "") for k in history_dict}
            )
            n_metrics = len(base_metrics)
            ncols = min(3, n_metrics)
            nrows = (n_metrics + ncols - 1) // ncols

            fig, axes = plt.subplots(
                nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False
            )

            for idx, base_name in enumerate(base_metrics):
                row, col = divmod(idx, ncols)
                ax = axes[row][col]

                train_key = base_name
                val_key = f"val_{base_name}"
                epochs = None

                if train_key in history_dict:
                    vals = history_dict[train_key]
                    epochs = range(1, len(vals) + 1)
                    ax.plot(epochs, vals, label="train", linewidth=1.5)
                if val_key in history_dict:
                    vals = history_dict[val_key]
                    epochs = range(1, len(vals) + 1)
                    ax.plot(epochs, vals, label="val", linewidth=1.5, linestyle="--")

                ax.set_title(base_name)
                if row == nrows - 1:
                    ax.set_xlabel("Epoch")
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)

            # Hide unused axes
            for idx in range(n_metrics, nrows * ncols):
                row, col = divmod(idx, ncols)
                axes[row][col].set_visible(False)

            fig.suptitle(
                f"Training History — {save_name}",
                fontsize=12,
                fontweight="bold",
            )
            fig.tight_layout()
            save_path = self.fig_dir / f"training_history_{save_name}.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved training history plot to {save_path}")

        except Exception as e:
            print(f"Warning: Failed to plot training history: {e}")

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

    def update_plots(
        self,
        df: pd.DataFrame | List[pd.DataFrame],
        roc_curves: roca.ROCResultCollection | None = None,
    ):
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
            self.create_accuracy_plots(df, roc_curves)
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
        x_col = "test_dataset"
        hue_col = "train_dataset"
        df_copy[pretty_x_col] = df_copy[x_col].apply(self.get_pretty_set_name)
        df_copy[pretty_hue_col] = df_copy[hue_col].apply(self.get_pretty_set_name)
        return df_copy

    def _plot_sleep_vs_wake_tradeoff(self, df: pd.DataFrame):
        """Plot sleep accuracy vs wake accuracy tradeoff."""
        fig, ax = plt.subplots(figsize=(8, 8))

        wake_col = (
            "wake_accuracy_val_threshold"
            if "wake_accuracy_val_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_val_threshold"
            if "sleep_accuracy_val_threshold" in df.columns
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
            f"Sleep vs Wake Tradeoff",
            fontweight="bold",
        )
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right")
        ax.set_aspect("equal")

        plotting.make_plot_pretty(ax)
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / "sleep_wake_tradeoff.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)

    def plot_auroc_ci_intervals(
        self,
        roc_curves: roca.ROCResultCollection,
        etc_curves: Optional[roca.ROCResultCollection] = None,
    ):
        """Plot mean AUROC with 95% CI as a whisker plot, with one plot per test set."""
        from itertools import combinations
        import matplotlib.patches as mpatches

        # Process main ROC curves, excluding ETC
        all_curves = roc_curves.roc_list

        etc_color = plotting.DREAMT_COLOR
        etc_alpha = 0.3
        dodge_width = 0.15
        sig_box_width = 0.2

        curves_by_group = defaultdict(list)
        for curve in all_curves:
            group_key = (curve.test_data_set, curve.train_data_set, curve.legend_key)
            curves_by_group[group_key].append(curve.auroc)

        plot_data = []
        for (test_set, train_set, legend_key), aurocs in curves_by_group.items():
            if len(aurocs) > 0:
                mean_auc = np.mean(aurocs)
                ci = quick_ci95(aurocs) if len(aurocs) > 1 else 0
                plot_data.append(
                    {
                        "test_set": test_set,
                        "train_set": train_set,
                        "legend_key": legend_key,
                        "mean_auc": mean_auc,
                        "ci": ci,
                    }
                )

        if not plot_data:
            print("No data to plot for AUROC CI intervals.")
            return

        df = pd.DataFrame(plot_data)

        unique_test_sets = sorted(df["test_set"].unique())

        for test_set in unique_test_sets:
            test_set_df = df[df["test_set"] == test_set].copy()

            if test_set_df.empty:
                continue

            fig, ax = plt.subplots(figsize=(12, 8))

            # ETC background region
            if etc_curves:
                etc_aurocs = [
                    c.auroc for c in etc_curves.roc_list if c.test_data_set == test_set
                ]
                if etc_aurocs:
                    mean_etc = np.mean(etc_aurocs)
                    ci_etc = quick_ci95(etc_aurocs) if len(etc_aurocs) > 1 else 0
                    ax.axhspan(
                        mean_etc - ci_etc,
                        mean_etc + ci_etc,
                        color=etc_color,
                        alpha=etc_alpha,
                        zorder=0,
                        label="ETC CI",
                    )
                    ax.axhline(
                        y=mean_etc,
                        color="black",
                        linestyle="--",
                        linewidth=1,
                        label="ETC Mean AUROC",
                    )
                    ax.set_ylim(mean_etc - ci_etc - 0.07, mean_etc + ci_etc + 0.07)

            legend_keys = sorted(test_set_df["legend_key"].unique())
            train_sets = sorted(test_set_df["train_set"].unique())
            n_train = len(train_sets)

            # Highlighting disjoint intervals
            for i, legend_key in enumerate(legend_keys):
                intervals_data = []
                for train_set in train_sets:
                    subset = test_set_df[
                        (test_set_df["legend_key"] == legend_key)
                        & (test_set_df["train_set"] == train_set)
                    ]
                    if not subset.empty:
                        row = subset.iloc[0]
                        intervals_data.append((row["mean_auc"], row["ci"]))

                if len(intervals_data) >= 2:
                    is_disjoint_found = False
                    for (m1, c1), (m2, c2) in combinations(intervals_data, 2):
                        interval1_max = m1 + c1
                        interval2_min = m2 - c2
                        if not (
                            interval1_max >= interval2_min and (m2 + c2) >= (m1 - c1)
                        ):
                            is_disjoint_found = True
                            break
                    if is_disjoint_found:
                        ax.axvspan(
                            i - sig_box_width,
                            i + sig_box_width,
                            color="gray",
                            alpha=0.2,
                            zorder=0,
                        )

            # Plotting the error bars
            for i, legend_key in enumerate(legend_keys):
                for j, train_set in enumerate(train_sets):
                    subset = test_set_df[
                        (test_set_df["legend_key"] == legend_key)
                        & (test_set_df["train_set"] == train_set)
                    ]
                    if not subset.empty:
                        row = subset.iloc[0]
                        x_pos = i + (j - (n_train - 1) / 2) * (dodge_width / n_train)
                        color = self.palette.get(train_set, "#333333")

                        ax.errorbar(
                            x=x_pos,
                            y=row["mean_auc"],
                            yerr=row["ci"],
                            fmt="o",
                            color=color,
                            capsize=5,
                            label=train_set,
                        )

            ax.set_xticks(range(len(legend_keys)))
            ax.set_xticklabels(legend_keys, rotation=45, ha="right")
            ax.set_ylabel("Mean AUROC with 95% CI")
            ax.set_title(
                f"AUROC Confidence Intervals on Test Set: {self.get_pretty_set_name(test_set)}"
            )
            ax.grid(axis="y", linestyle="--", alpha=0.7)

            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))

            # Manually add ETC CI to legend
            if etc_curves and etc_aurocs:
                etc_patch = mpatches.Patch(
                    color=etc_color, alpha=etc_alpha, label="ETC CI"
                )
                by_label["ETC CI"] = etc_patch

            ax.legend(by_label.values(), by_label.keys(), title="Train Set")

            fig.tight_layout()
            plotting.make_plot_pretty(ax)
            save_path = self.fig_dir / f"auroc_ci_intervals_{test_set}.png"
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"Saved AUROC CI intervals plot to {save_path}")
            plt.close(fig)

    def plot_roc_curves(
        self,
        roc_curves: roca.ROCResultCollection,
        ax: plt.Axes,
        average_axis: str = "x",
        average: str = "mean",
        mean_curves_only: bool = True,
        add_ci_shading: bool = False,
        hue_attr: str = "train",
    ):
        curves_by_legend_key = defaultdict(list)

        for curve in roc_curves.roc_list:
            curves_by_legend_key[
                (curve.test_data_set, curve.train_data_set, curve.legend_key)
            ].append(curve)

        data_set_curve_list: List[Tuple[str, List[roca.ROCResult]]] = list(
            curves_by_legend_key.items()
        )
        data_set_curve_list = sorted(data_set_curve_list, key=lambda x: x[0])
        # Common threshold points for interpolation (for averaging)
        # _prs = _tprs or _fprs depending on average_axis
        common_pr = np.linspace(0, 1, 1001)
        mean_prs = np.zeros((len(curves_by_legend_key), common_pr.shape[0]))

        def interp(tpr, fpr):
            y = tpr if average_axis == "y" else fpr
            x = fpr if average_axis == "y" else tpr
            return np.interp(common_pr, x, y)

        # Process each dataset
        for dataset_idx, (dataset, curves) in enumerate(data_set_curve_list):
            n_curves = len(curves)
            test_set, train_set, legend_key = dataset
            def parse_hue_attr(attr: str) -> str:
                options = ["train", "test", "legend"]
                outcomes = [train_set, test_set, legend_key]
                try:
                    outcome_idx = options.index(attr)
                    return outcomes[outcome_idx]
                except ValueError:
                    raise ValueError(f"hue_attr must be one of: {options}")
            is_etc = "ETC" in legend_key
            color_key = parse_hue_attr(attr=hue_attr)
            dataset_color = mcolors.to_rgba(plotting.boxen_color_mapper(color_key))
            data_set_style = "-" if not is_etc else ":"
            interpolated_prs = np.zeros((n_curves, common_pr.shape[0]))
            interpolated_thresholds = np.zeros((n_curves, common_pr.shape[0]))
            training_thresholds = np.full(n_curves, np.nan)
            aucs = []

            # Plot individual curves for this dataset
            for i, roc_data in enumerate(curves):
                roc_data: roca.ROCResult
                fpr = roc_data.fpr
                tpr = roc_data.tpr
                auc = roc_data.auroc
                if any(np.isnan(fpr)) or any(np.isnan(tpr)) or np.isnan(auc):
                    continue

                # Calculate AUC
                aucs.append(auc)

                # # Interpolate TPR at common FPR points for averaging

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
                        ls=data_set_style,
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
                train_str = parse_hue_attr(hue_attr)
                if is_etc:
                    train_str = f"ETC {train_str}"
                ax.plot(
                    mean_x,
                    mean_y,
                    color=dataset_color,
                    linewidth=3,
                    ls=data_set_style,
                    label=f"{train_str} AUC CI: ({mean_auc-ci:.6f}|{mean_auc:.6f}|{mean_auc+ci:.6f})",
                )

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
                # Single curve for this dataset — skip if it was all NaN
                if not aucs:
                    continue
                mean_pr = interpolated_prs[0]
                mean_y = mean_pr if average_axis == "y" else common_pr
                mean_x = common_pr if average_axis == "y" else mean_pr
                mean_auc = aucs[0]
                ax.plot(
                    mean_x,
                    mean_y,
                    color=dataset_color,
                    ls=data_set_style,
                    linewidth=3,
                    alpha=0.9,
                    label=f"{train_set} (AUC = {mean_auc:.2f})",
                )

        # Add diagonal line for random classifier
        ax.plot(
            [0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random Classifier"
        )

        # Formatting
        ax.set_xlabel("Wake scored as Sleep (FPR)")
        ax.set_ylabel("Sleep scored as Sleep (TPR)")

        ax.legend(loc="lower right")

        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        plotting.make_plot_pretty(ax)

    def plot_roc_grid(
        self,
        roc_curves: roca.ROCResultCollection,
        etc_curves: roca.ROCResultCollection | None,
    ):
        """Create a grid of ROC curves with rows=legend_key and cols=test_data_set."""
        if etc_curves is None:
            etc_curves = roca.ROCResultCollection([])
        # Get unique keys and test sets
        legend_keys = sorted(list(set(r.legend_key for r in roc_curves.roc_list)))
        test_sets = sorted(list(set(r.test_data_set for r in roc_curves.roc_list)))

        if not legend_keys or not test_sets:
            print("No ROC curves to plot in grid.")
            return

        nrows = len(legend_keys)
        ncols = len(test_sets)

        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(5 * ncols, 5 * nrows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )

        for i, l_key in enumerate(legend_keys):
            for j, t_set in enumerate(test_sets):
                ax = axes[i, j]

                # Filter curves for this cell
                cell_curves = [
                    r
                    for r in roc_curves.roc_list
                    if r.legend_key == l_key and r.test_data_set == t_set
                ]

                cell_etc = [r for r in etc_curves.roc_list if r.test_data_set == t_set]
                print(
                    f"# ({l_key}, {t_set}) cell curves: ${len(cell_curves)}; # ETC curves: ${len(cell_etc)}"
                )

                if cell_curves:
                    # Create a temporary collection for the existing method
                    cell_collection = roca.ROCResultCollection(
                        roc_list=cell_curves + cell_etc
                    )
                    self.plot_roc_curves(cell_collection, ax=ax)
                else:
                    ax.text(0.5, 0.5, "No Data", ha="center", va="center")

                # Set column titles (Test Sets) on the first row
                if i == 0:
                    ax.set_title(
                        f"Test: {self.get_pretty_set_name(t_set)}", fontweight="bold"
                    )

                # Set row labels (Legend Keys) on the first column
                if j == 0:
                    ax.set_ylabel(f"{l_key}\nTPR", fontweight="bold")
                else:
                    ax.set_ylabel("")

                # Only show x label on bottom row
                if i == nrows - 1:
                    ax.set_xlabel("FPR", fontweight="bold")
                else:
                    ax.set_xlabel("")

        plt.tight_layout()
        save_path = self.fig_dir / "roc_grid.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved ROC grid to {save_path}")
        plt.close(fig)

    def plot_roc_grid_heatmap(
        self,
        roc_curves: roca.ROCResultCollection,
        etc_curves: roca.ROCResultCollection | None,
    ):
        """Create a heatmap version of the ROC grid.

        Rows are legend_keys (models), columns are test_data_sets.
        When etc_curves is provided, values show relative diff vs ETC AUROC,
        centered at 0.0.  When etc_curves is None, values show mean AUROC
        directly.
        """
        have_etc = etc_curves is not None and len(etc_curves.roc_list) > 0
        if not have_etc:
            etc_curves = roca.ROCResultCollection([])

        # Get unique keys and test sets
        legend_keys = sorted(list(set(r.legend_key for r in roc_curves.roc_list)))
        test_sets = sorted(list(set(r.test_data_set for r in roc_curves.roc_list)))

        if not legend_keys or not test_sets:
            print("No ROC curves to plot in heatmap grid.")
            return

        matrix = np.full((len(legend_keys), len(test_sets)), np.nan)

        if have_etc:
            # Build a dictionary of ETC AUROC values per test set
            etc_auroc_by_test_set_and_id = defaultdict(dict)
            for t_set in test_sets:
                cell_etc = [r for r in etc_curves.roc_list if r.test_data_set == t_set]
                for cell in cell_etc:
                    etc_auroc_by_test_set_and_id[t_set][cell.test_id] = cell.auroc

            for i, l_key in enumerate(legend_keys):
                for j, t_set in enumerate(test_sets):
                    cell_curves = [
                        r
                        for r in roc_curves.roc_list
                        if r.legend_key == l_key and r.test_data_set == t_set
                    ]
                    if cell_curves and etc_auroc_by_test_set_and_id[t_set]:
                        aurocs = []
                        for cc in cell_curves:
                            etc = etc_auroc_by_test_set_and_id[t_set].get(cc.test_id)
                            if etc is not None:
                                aurocs.append([etc, cc.auroc])
                        if aurocs:
                            aurocs = np.array(aurocs)
                            etc_vals = aurocs[:, 0]
                            model_vals = aurocs[:, 1]
                            matrix[i, j] = np.mean((model_vals - etc_vals) / etc_vals)
        else:
            # No ETC baseline — show absolute mean AUROC per cell
            for i, l_key in enumerate(legend_keys):
                for j, t_set in enumerate(test_sets):
                    cell_curves = [
                        r
                        for r in roc_curves.roc_list
                        if r.legend_key == l_key and r.test_data_set == t_set
                    ]
                    if cell_curves:
                        matrix[i, j] = np.mean([c.auroc for c in cell_curves])

        if have_etc:
            # Prepend a top row for ETC (relative to itself = 0.0 per test set)
            etc_label = etc_curves.roc_list[0].legend_key if etc_curves.roc_list else "ETC"
            etc_row = np.array([
                0.0 if etc_auroc_by_test_set_and_id[t_set] else np.nan
                for t_set in test_sets
            ])
            matrix = np.vstack([etc_row, matrix])
            legend_keys = [etc_label] + legend_keys

        # Color scale
        valid_vals = matrix[~np.isnan(matrix)]
        if have_etc:
            # Exclude the ETC baseline row (all zeros) from driving the color scale
            model_vals = matrix[1:][~np.isnan(matrix[1:])]
            abs_max = float(np.max(np.abs(model_vals))) * 1.1 + 0.01 if len(model_vals) else 0.1
            vmin, vmax, center = -abs_max, abs_max, 0.0
            cbar_label = "AUROC: Mean((Model − ETC) / ETC)"
            title = "Model AUROC vs ETC"
        else:
            vmin = float(valid_vals.min()) - 0.01 if len(valid_vals) else 0.0
            vmax = float(valid_vals.max()) + 0.01 if len(valid_vals) else 1.0
            center = None
            cbar_label = "Mean AUROC"
            title = "Model AUROC"

        # Create figure
        figsize_width = max(8, len(test_sets) * 2)
        figsize_height = max(6, len(legend_keys) * 0.8)
        fig, ax = plt.subplots(figsize=(figsize_width, figsize_height))

        heatmap_kwargs = dict(
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            cbar_kws={"label": cbar_label},
            xticklabels=[self.get_pretty_set_name(t) for t in test_sets],
            yticklabels=legend_keys,
            linewidths=0.5,
            linecolor="gray",
        )
        if center is not None:
            heatmap_kwargs["center"] = center

        sns.heatmap(matrix, **heatmap_kwargs)

        ax.set_title(title, fontweight="bold", fontsize=14)
        ax.set_xlabel("Test Dataset", fontweight="bold")
        ax.set_ylabel("Model", fontweight="bold")

        # Rotate x-axis labels for better readability
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

        plotting.make_plot_pretty(ax)

        plt.tight_layout()
        save_path = self.fig_dir / "roc_grid_heatmap.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved ROC grid heatmap to {save_path}")
        plt.close(fig)

    def plot_stages_roc_grid(
        self,
        stages_roc: dict,  # Dict[int, roca.ROCResultCollection]
        class_info: dict,  # Dict[int, str]  e.g. {0: "Wake", 1: "NREM", 2: "REM"}
    ):
        """Per-stage 1-vs-rest ROC grid.

        One panel per class; within each panel the mean ROC curve is plotted
        per test dataset following the same conventions as the main ROC plot.
        Saves to ``live_figures/stages_roc.png``.
        """
        if not stages_roc:
            return

        class_indices = sorted(stages_roc.keys())
        n_classes = len(class_indices)

        if n_classes == 0:
            return

        # Layout: 1 row for ≤3 classes, 2×2 for 4 classes
        if n_classes <= 3:
            nrows, ncols = 1, n_classes
        else:
            nrows, ncols = 2, (n_classes + 1) // 2

        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(5 * ncols, 5 * nrows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )

        for plot_idx, class_idx in enumerate(class_indices):
            row, col = divmod(plot_idx, ncols)
            ax = axes[row][col]
            class_name = class_info.get(class_idx, str(class_idx))
            collection = stages_roc[class_idx]

            if len(collection.roc_list) == 0:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center",
                        transform=ax.transAxes)
            else:
                self.plot_roc_curves(
                    collection,
                    ax=ax,
                    hue_attr="test",
                    mean_curves_only=True,
                    add_ci_shading=False,
                )
                # Override axis labels set by plot_roc_curves
                ax.set_xlabel(f"FPR (not {class_name})", fontweight="bold")
                ax.set_ylabel(f"TPR ({class_name})", fontweight="bold")

            ax.set_title(f"{class_name} vs Rest", fontweight="bold")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label=None)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            plotting.make_plot_pretty(ax)

        # Hide any unused panels (only possible when ncols*nrows > n_classes)
        for plot_idx in range(n_classes, nrows * ncols):
            row, col = divmod(plot_idx, ncols)
            axes[row][col].set_visible(False)

        fig.suptitle(
            f"Per-Stage ROC Curves (1-vs-Rest)"
            f"{f' — {self.title_tag}' if self.title_tag else ''}",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout()
        save_path = self.fig_dir / "stages_roc.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved stages ROC grid to {save_path}")

    def plot_grid_heatmap(
        self,
        test_df: pd.DataFrame,
        etc_df: pd.DataFrame | None,
        heat: str = "auroc",
        rows: str = "legend_key",
        columns: str = "test_data_set",
        join_on: list[str] | None = None,
        mode: str = "relative_diff",
        title: str | None = None,
        cbar_label: str | None = None,
        save_name: str = "grid_heatmap.png",
        cmap: str = "RdYlGn",
        fmt: str = ".3f",
    ):
        """Generalized grid heatmap from DataFrames.

        Rows and columns of the heatmap are determined by unique values in
        ``test_df[rows]`` and ``test_df[columns]`` respectively.  Cell values
        come from ``test_df[heat]``, optionally compared against a baseline
        ``etc_df[heat]`` via paired observations joined on ``join_on``.

        Parameters
        ----------
        test_df : pd.DataFrame
            Main data (e.g. model results).
        etc_df : pd.DataFrame | None
            Baseline data for comparison.  ``None`` forces ``mode="raw_mean"``.
        heat : str
            Column containing the numeric values to visualize.
        rows : str
            Column whose unique values become row labels.
        columns : str
            Column whose unique values become column labels.
        join_on : list[str] | None
            Columns to join ``test_df`` and ``etc_df`` on.  Required when
            ``mode`` is ``"relative_diff"`` or ``"diff"``.
        mode : str
            ``"relative_diff"`` – mean((test − etc) / etc) per cell.
            ``"diff"`` – mean(test − etc) per cell.
            ``"raw_mean"`` – mean(test) per cell, no baseline needed.
        title : str | None
            Plot title.  Auto-generated when ``None``.
        cbar_label : str | None
            Colorbar label.  Auto-generated when ``None``.
        save_name : str
            Filename for saved figure.
        cmap : str
            Colormap name passed to ``sns.heatmap``.
        fmt : str
            Annotation format string.
        """
        valid_modes = ("relative_diff", "diff", "raw_mean")
        if mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")

        # --- validate columns exist in test_df ---
        for col, label in [(heat, "heat"), (rows, "rows"), (columns, "columns")]:
            if col not in test_df.columns:
                raise ValueError(f"{label}={col!r} is not a column in test_df")

        # --- validate baseline requirements ---
        if etc_df is None:
            if mode != "raw_mean":
                print(
                    f"Warning: etc_df is None, forcing mode='raw_mean' "
                    f"(was {mode!r})"
                )
                mode = "raw_mean"
        else:
            if mode != "raw_mean":
                if join_on is None:
                    raise ValueError(
                        "join_on is required when etc_df is provided and "
                        f"mode={mode!r}"
                    )
                if heat not in etc_df.columns:
                    raise ValueError(
                        f"heat={heat!r} is not a column in etc_df"
                    )
                for col in join_on:
                    if col not in test_df.columns:
                        raise ValueError(f"join_on column {col!r} not in test_df")
                    if col not in etc_df.columns:
                        raise ValueError(f"join_on column {col!r} not in etc_df")

        # --- extract row / column labels ---
        row_labels = sorted(test_df[rows].unique())
        col_labels = sorted(test_df[columns].unique())

        if not len(row_labels) or not len(col_labels):
            print("No data to plot in grid heatmap.")
            return

        # --- build the value matrix ---
        matrix = np.full((len(row_labels), len(col_labels)), np.nan)

        if mode == "raw_mean":
            grouped = test_df.groupby([rows, columns])[heat].mean()
            for i, r_label in enumerate(row_labels):
                for j, c_label in enumerate(col_labels):
                    if (r_label, c_label) in grouped.index:
                        matrix[i, j] = grouped[(r_label, c_label)]
        else:
            # merge test and baseline on join_on columns
            merged = test_df.merge(
                etc_df,
                on=join_on,
                suffixes=("_test", "_etc"),
            )
            # after merge, heat columns become heat_test and heat_etc
            heat_test = f"{heat}_test"
            heat_etc = f"{heat}_etc"
            # rows column: if it existed in etc_df too, it will have been
            # suffixed; we need the test side
            rows_col = f"{rows}_test" if f"{rows}_test" in merged.columns else rows
            cols_col = (
                f"{columns}_test"
                if f"{columns}_test" in merged.columns
                else columns
            )

            for i, r_label in enumerate(row_labels):
                for j, c_label in enumerate(col_labels):
                    cell = merged[
                        (merged[rows_col] == r_label)
                        & (merged[cols_col] == c_label)
                    ]
                    if len(cell) == 0:
                        continue
                    test_vals = cell[heat_test].values
                    etc_vals = cell[heat_etc].values
                    if mode == "diff":
                        matrix[i, j] = np.mean(test_vals - etc_vals)
                    else:  # relative_diff
                        # guard against division by zero
                        safe = etc_vals != 0
                        if safe.any():
                            matrix[i, j] = np.mean(
                                (test_vals[safe] - etc_vals[safe])
                                / etc_vals[safe]
                            )

        # --- color scale ---
        valid_vals = matrix[~np.isnan(matrix)]
        if mode == "raw_mean":
            # no centering
            vmin = float(valid_vals.min()) if len(valid_vals) else 0.0
            vmax = float(valid_vals.max()) if len(valid_vals) else 1.0
            center = None
        else:
            # symmetric around 0
            abs_max = (
                float(np.max(np.abs(valid_vals))) if len(valid_vals) else 0.1
            )
            abs_max = abs_max * 1.1 + 0.01
            vmin = -abs_max
            vmax = abs_max
            center = 0.0

        # --- auto-generate title / cbar_label ---
        if title is None:
            title = {
                "relative_diff": f"{heat}: Model vs Baseline (relative)",
                "diff": f"{heat}: Model vs Baseline",
                "raw_mean": f"Mean {heat}",
            }[mode]
        if cbar_label is None:
            cbar_label = {
                "relative_diff": "Mean((Model - Baseline) / Baseline)",
                "diff": "Mean(Model - Baseline)",
                "raw_mean": f"Mean {heat}",
            }[mode]

        # --- plot ---
        figsize_width = max(8, len(col_labels) * 2)
        figsize_height = max(6, len(row_labels) * 0.8)
        fig, ax = plt.subplots(figsize=(figsize_width, figsize_height))

        heatmap_kwargs = dict(
            annot=True,
            fmt=fmt,
            cmap=cmap,
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            cbar_kws={"label": cbar_label},
            xticklabels=[self.get_pretty_set_name(str(c)) for c in col_labels],
            yticklabels=row_labels,
            linewidths=0.5,
            linecolor="gray",
        )
        if center is not None:
            heatmap_kwargs["center"] = center

        sns.heatmap(matrix, **heatmap_kwargs)

        ax.set_title(title, fontweight="bold", fontsize=14)
        ax.set_xlabel(columns, fontweight="bold")
        ax.set_ylabel(rows, fontweight="bold")

        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

        plotting.make_plot_pretty(ax)

        plt.tight_layout()
        save_path = self.fig_dir / save_name
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved grid heatmap to {save_path}")
        plt.close(fig)

    def per_test_roc_grid(
        self,
        roc_curves: roca.ROCResultCollection,
        etc_curves: roca.ROCResultCollection | None,
    ):
        """Create a separate ROC grid for each test set."""
        if etc_curves is None:
            etc_curves = roca.ROCResultCollection([])

        # Get unique test sets
        test_sets = sorted(list(set(r.test_data_set for r in roc_curves.roc_list)))

        for test_set in test_sets:
            # Filter curves for this test set
            test_set_curves = [
                r for r in roc_curves.roc_list if r.test_data_set == test_set
            ]
            if not test_set_curves:
                continue

            # Filter ETC curves for this test set
            cell_etc = [r for r in etc_curves.roc_list if r.test_data_set == test_set]

            # Get unique keys and sort them
            legend_keys = sorted(list(set(r.legend_key for r in test_set_curves)))
            print(legend_keys)

            n_keys = len(legend_keys)
            if n_keys == 0:
                continue

            ncols = (n_keys + 1) // 2 \
                if n_keys > 3 else n_keys
            nrows = 2 if n_keys > 3 else 1

            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(5 * ncols, 5 * nrows),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            if nrows == 1:
                axes = axes.reshape(1, ncols)

            # Main title for the whole figure
            fig.suptitle(
                f"ROC Grid for Test Set: {self.get_pretty_set_name(test_set)}",
                fontsize=16,
                fontweight="bold",
            )

            for col in range(ncols):
                for row in range(nrows):
                    idx = nrows * col + row
                    ax = axes[row, col]

                    if idx < n_keys:
                        l_key = legend_keys[idx]

                        # Filter curves for this cell
                        cell_curves = [
                            r for r in test_set_curves if r.legend_key == l_key
                        ]

                        if cell_curves:
                            cell_collection = roca.ROCResultCollection(
                                roc_list=cell_curves + cell_etc
                            )
                            self.plot_roc_curves(cell_collection, ax=ax)
                        else:
                            ax.text(0.5, 0.5, "No Data", ha="center", va="center")

                        # Set title
                        ax.set_title(l_key, fontweight="bold")

                        # Labels
                        if col == 0:
                            ax.set_ylabel("Sleep scored as sleep", fontweight="bold")
                        else:
                            ax.set_ylabel("")

                        if row == nrows - 1:
                            ax.set_xlabel("Wake scored as sleep", fontweight="bold")
                        else:
                            ax.set_xlabel("")

                    else:
                        ax.axis("off")

            plt.tight_layout()
            # Adjust layout to make room for suptitle
            plt.subplots_adjust(top=0.9)

            save_path = self.output_dir / f"{test_set}_model_roc_grid.png"
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"Saved per-test ROC grid to {save_path}")
            plt.close(fig)

    def auroc_heat_map(
        self, rocs: roca.ROCResultCollection, etc_roc: roca.ROCResultCollection
    ):
        """Create a heatmap of AUROC values."""
        # Get unique test sets
        test_sets = sorted(list(set(r.test_data_set for r in rocs.roc_list)))

        for test_set in test_sets:
            # Filter curves for this test set
            test_set_curves = [r for r in rocs.roc_list if r.test_data_set == test_set]
            if not test_set_curves:
                continue
            etc_from_test = [e for e in etc_roc.roc_list if e.test_data_set == test_set]

            # Create DataFrame for plotting
            data = []
            for r in test_set_curves:
                data.append(
                    {
                        "train_dataset": r.train_data_set,
                        "legend_key": r.legend_key,
                        "auroc": r.auroc,
                    }
                )

            df = pd.DataFrame(data)

            if df.empty:
                continue

            # Aggregate by averaging AUROC
            pivot_df = df.pivot_table(
                values="auroc",
                index="train_dataset",
                columns="legend_key",
                aggfunc="mean",
            )

            # Sort index/columns if needed (optional, but good for consistency)
            pivot_df = pivot_df.sort_index(axis=0).sort_index(axis=1)

            # Prepend ETC AUROC as leftmost column(s) — ETC has no train concept
            # so the same mean value is repeated across all train_dataset rows.
            if etc_from_test:
                etc_by_key = defaultdict(list)
                for e in etc_from_test:
                    etc_by_key[e.legend_key].append(e.auroc)
                etc_col_df = pd.DataFrame(
                    {key: np.mean(aurocs) for key, aurocs in etc_by_key.items()},
                    index=pivot_df.index,
                )
                pivot_df = pd.concat([etc_col_df, pivot_df], axis=1)

            # Create plot
            # Adjust figure size based on number of rows/cols
            figsize_width = max(10, len(pivot_df.columns) * 1.5)
            figsize_height = max(8, len(pivot_df.index) * 1.0)

            fig, ax = plt.subplots(figsize=(figsize_width, figsize_height))

            # adjust vmin and vmax so that vmid corresponds to 0.5
            ci_span = 1.1 * quick_ci95(df["auroc"])
            ci_mean = df["auroc"].mean()
            vmid = (
                ci_mean
                if not etc_from_test
                else np.mean([e.auroc for e in etc_from_test])
            )
            auroc_min = ci_mean - ci_span
            auroc_max = ci_mean + ci_span

            vspan = max(abs(auroc_max - vmid), abs(auroc_min - vmid)) + 0.05

            sns.heatmap(
                pivot_df,
                annot=True,
                fmt=".3f",
                cmap="RdYlGn",
                ax=ax,
                vmin=vmid - vspan,
                vmax=vmid + vspan,
                cbar_kws={"label": "AUROC"},
            )

            ax.set_title(
                f"AUROC Heatmap - Test Set: {self.get_pretty_set_name(test_set)}"
            )
            ax.set_xlabel("")
            ax.set_ylabel("Train Data Set")

            # Rotate x-axis labels to 60 degrees
            ax.tick_params(axis="x", rotation=75)

            plotting.make_plot_pretty(ax)

            plt.tight_layout()

            save_path = self.output_dir / f"{test_set}_auroc_heat_map.png"
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"Saved AUROC heatmap to {save_path}")
            plt.close(fig)

    def create_summary_figure_from_csv(self, csv_path: Path):
        if not csv_path.exists():
            return

        df = pd.read_csv(csv_path)
        self.create_accuracy_plots(df)

    def create_accuracy_plots(
        self,
        df: pd.DataFrame,
        roc_curves: roca.ROCResultCollection | None = None,
    ):
        """Create a comprehensive summary figure with multiple subplots.

        This creates a figure similar to make_all_figures_training_set_section.py
        with multiple panels showing different aspects of performance.

        Args:
            df: DataFrame with CV results
            roc_curves: Optional ROC curves collection
        """
        if len(df) == 0:
            return

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # Top left: WASO MAPE (preferred) or Wake accuracy boxenplot
        ax1 = fig.add_subplot(gs[0, 0])
        # Top right: TST MAPE (preferred) or Sleep accuracy boxenplot
        ax2 = fig.add_subplot(gs[0, 1])

        df_with_mape = self._ensure_mape_cols(df)
        try:
            if not self._add_waso_mape_subplot(df_with_mape, ax1):
                self._add_wake_accuracy_subplot(df, ax1)
            if not self._add_tst_mape_subplot(df_with_mape, ax2):
                self._add_sleep_accuracy_subplot(df, ax2)

        except Exception as e:
            print(f"Error while making boxen: {e}")

        # Bottom left: diagnosis subplot, F1 bar chart, or summary stats fallback
        ax3 = fig.add_subplot(gs[1, 0])
        if self.diagnosis_df is not None:
            self._add_diagnosis_subplot(df, ax3)
        elif not self._add_f1_bar_subplot(df_with_mape, ax3):
            self._add_summary_stats(df, ax3)

        # Bottom right: ROC or MAPE tradeoff (preferred) or sleep-wake tradeoff
        ax4 = fig.add_subplot(gs[1, 1])
        if roc_curves is not None:
            self.plot_roc_curves(roc_curves=roc_curves, ax=ax4, hue_attr="test",
                                 mean_curves_only=True,
                                 add_ci_shading=False)
        elif self._get_waso_mape_col(df_with_mape) and self._get_tst_mape_col(df_with_mape):
            self._add_mape_tradeoff_subplot(df_with_mape, ax4)
        else:
            self._add_tradeoff_subplot(df, ax4)

        fig.suptitle(
            f"Cross-Validation Summary{f' - {self.title_tag}' if self.title_tag else ''}",
            fontsize=14,
            fontweight="bold",
        )

        plotting.add_subplot_title(ax1, "A.")
        plotting.add_subplot_title(ax2, "B.")
        plotting.add_subplot_title(ax3, "C.")
        plotting.add_subplot_title(ax4, "D.")

        fig.savefig(self.fig_dir / "cv_summary.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    def x_col(self) -> str:
        return "Test Subject Data Set"

    def hue_col(self) -> str:
        return "Training Data Set"

    def adjust_legend(self, ax: plt.Axes, legend: bool, title: str | None = None):
        if not legend:
            if (ax_legend := ax.get_legend()) is not None:
                ax_legend.remove()
        else:
            legend = ax.get_legend()
            if legend is None:
                return
            handles, labels = ax.get_legend_handles_labels()
            if title is None:
                title = self.hue_col()
            ax.legend(
                handles=handles,
                labels=labels,
                ncol=len(handles),
                title=title,
                loc="lower center",
            )

    def create_stages_accuracy(self, df: pd.DataFrame):
        accuracy_cols = [c for c in df.columns if "accuracy" in c]
        if not accuracy_cols:
            raise ValueError("No columns of the data frame contain 'accuracy'.")
        fig, ax = plt.subplots(
            ncols=len(accuracy_cols), figsize=(5 * len(accuracy_cols), 10)
        )
        for i, c in enumerate(accuracy_cols):
            sns.histplot(df, x=c, ax=ax[i], hue="test_dataset", legend=True)
            ax[i].set_xlim(0.0, 1.0)
        fig.savefig(
            self.fig_dir / "stages_histograms.png", dpi=250, bbox_inches="tight"
        )
        plt.close(fig)

    @staticmethod
    def _get_stage_mape_col(df: pd.DataFrame, stage: str) -> str | None:
        """Return the first available MAPE column for a given sleep stage."""
        for col in [f"{stage}_mape_val_threshold", f"{stage}_mape_test_threshold"]:
            if col in df.columns and not df[col].isna().all():
                return col
        return None

    def _detect_n_classes(self, df: pd.DataFrame) -> int:
        """Infer number of sleep classes from available columns."""
        if self._get_stage_mape_col(df, "light") is not None:
            return 4  # wake, light, deep, rem
        if self._get_stage_mape_col(df, "nrem") is not None:
            return 3  # wake, nrem, rem
        return 2  # wake, sleep

    def create_stages_mape_grid(self, df: pd.DataFrame):
        """Create a grid of per-stage MAPE bar plots.

        Layout depends on number of classes:
          2-class: 1×2  [WASO MAPE] [TST MAPE]
          3-class: 2×2  [WASO MAPE] [TST MAPE]
                        [NREM MAPE] [REM MAPE]
          4-class: 2×3  [WASO MAPE] [TST MAPE] [       ]
                        [Light MAPE] [Deep MAPE] [REM MAPE]
        """
        df = self._ensure_mape_cols(df)
        n_classes = self._detect_n_classes(df)

        if n_classes == 2:
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            panels = [
                (axes[0], "waso", "WASO MAPE (%)"),
                (axes[1], "tst", "TST MAPE (%)"),
            ]
        elif n_classes == 3:
            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            panels = [
                (axes[0, 0], "waso", "WASO MAPE (%)"),
                (axes[0, 1], "tst", "TST MAPE (%)"),
                (axes[1, 0], "nrem", "NREM MAPE (%)"),
                (axes[1, 1], "rem", "REM MAPE (%)"),
            ]
        else:  # 4-class
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            panels = [
                (axes[0, 0], "waso", "WASO MAPE (%)"),
                (axes[0, 1], "tst", "TST MAPE (%)"),
                (axes[1, 0], "light", "Light MAPE (%)"),
                (axes[1, 1], "deep", "Deep MAPE (%)"),
                (axes[1, 2], "rem", "REM MAPE (%)"),
            ]
            # Hide the empty top-right panel
            axes[0, 2].set_visible(False)

        for ax, stage, ylabel in panels:
            if stage in ("waso", "tst"):
                getter = self._get_waso_mape_col if stage == "waso" else self._get_tst_mape_col
                y_col = getter(df)
            else:
                y_col = self._get_stage_mape_col(df, stage)

            if y_col is not None:
                self._add_metric_bar_subplot(df, ax, y_col=y_col, ylabel=ylabel)
            else:
                ax.set_visible(False)

        fig.suptitle(
            f"Stage MAPE{f' — {self.title_tag}' if self.title_tag else ''}",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / "stages_histograms.png", dpi=250, bbox_inches="tight"
        )
        plt.close(fig)

    def create_f1_plots(self, df: pd.DataFrame):
        """Create F1 score bar charts and heatmaps, saved as separate figures.

        Produces two figures:
          - f1_bar_charts.png: mean ± 95% CI bar charts per test dataset
          - f1_heatmap.png:    train × test dataset heatmap of mean F1
        """
        if len(df) == 0:
            return

        # Collect (column, display label) pairs for all available F1 metrics
        available_f1: List[Tuple[str, str]] = []
        sw_col = "f1_sleep_wake_val_threshold"
        if sw_col in df.columns and not df[sw_col].isna().all():
            available_f1.append((sw_col, "Sleep-Wake F1"))

        per_class_f1_cols = [
            c for c in df.columns
            if c.endswith("_f1") and not c.startswith("f1_") and not df[c].isna().all()
        ]
        for c in per_class_f1_cols:
            class_label = c.replace("_f1", "").title()
            available_f1.append((c, f"{class_label} F1 (1-vs-rest)"))

        if not available_f1:
            return

        n_metrics = len(available_f1)

        # ── Bar chart figure ──────────────────────────────────────────────────
        try:
            ncols = min(3, n_metrics)
            nrows = (n_metrics + ncols - 1) // ncols
            fig_bar, axes_bar = plt.subplots(
                nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False
            )
            for idx, (col, label) in enumerate(available_f1):
                row, c = divmod(idx, ncols)
                self._add_metric_bar_subplot(
                    df, axes_bar[row][c], y_col=col, ylabel=label,
                    legend=False, label_fmt="{:.3f}", label_offset=0.01,
                )
                axes_bar[row][c].set_ylim(0.0, 1.0)
            for idx in range(n_metrics, nrows * ncols):
                row, c = divmod(idx, ncols)
                axes_bar[row][c].set_visible(False)
            fig_bar.suptitle(
                f"F1 Scores{f' — {self.title_tag}' if self.title_tag else ''}",
                fontsize=12, fontweight="bold",
            )
            fig_bar.tight_layout()
            bar_path = self.fig_dir / "f1_bar_charts.png"
            fig_bar.savefig(bar_path, dpi=200, bbox_inches="tight")
            plt.close(fig_bar)
            print(f"Saved F1 bar charts to {bar_path}")
        except Exception as e:
            print(f"Warning: Failed to create F1 bar charts: {e}")

        # ── Heatmap figure ────────────────────────────────────────────────────
        try:
            train_datasets = (
                sorted(df["train_dataset"].unique())
                if "train_dataset" in df.columns else []
            )
            test_datasets = (
                sorted(df["test_dataset"].unique())
                if "test_dataset" in df.columns else []
            )
            if not train_datasets or not test_datasets:
                return

            figsize_w = max(8, len(test_datasets) * 2)
            figsize_h = max(4, len(train_datasets) * 1.2)
            heat_ncols = min(3, n_metrics)
            heat_nrows = (n_metrics + heat_ncols - 1) // heat_ncols

            fig_heat, axes_heat = plt.subplots(
                heat_nrows, heat_ncols,
                figsize=(figsize_w * heat_ncols, figsize_h * heat_nrows),
                squeeze=False,
            )

            for idx, (col, label) in enumerate(available_f1):
                row, c = divmod(idx, heat_ncols)
                ax = axes_heat[row][c]
                if col not in df.columns:
                    ax.axis("off")
                    continue

                matrix = np.full(
                    (len(train_datasets), len(test_datasets)), np.nan
                )
                grouped = df.groupby(["train_dataset", "test_dataset"])[col].mean()
                for i, train in enumerate(train_datasets):
                    for j, test in enumerate(test_datasets):
                        if (train, test) in grouped.index:
                            matrix[i, j] = grouped[(train, test)]

                valid_vals = matrix[~np.isnan(matrix)]
                vmin = float(valid_vals.min()) - 0.02 if len(valid_vals) else 0.0
                vmax = float(valid_vals.max()) + 0.02 if len(valid_vals) else 1.0

                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt=".3f",
                    cmap="RdYlGn",
                    ax=ax,
                    vmin=vmin,
                    vmax=vmax,
                    xticklabels=[self.get_pretty_set_name(t) for t in test_datasets],
                    yticklabels=train_datasets,
                    linewidths=0.5,
                    linecolor="gray",
                    cbar_kws={"label": label},
                )
                ax.set_title(label, fontweight="bold")
                ax.set_xlabel("Test Dataset", fontweight="bold")
                ax.set_ylabel("Train Dataset", fontweight="bold")
                ax.tick_params(axis="x", rotation=45)
                ax.tick_params(axis="y", rotation=0)
                plotting.make_plot_pretty(ax)

            for idx in range(n_metrics, heat_nrows * heat_ncols):
                row, c = divmod(idx, heat_ncols)
                axes_heat[row][c].set_visible(False)
            fig_heat.suptitle(
                f"F1 Score Heatmaps{f' — {self.title_tag}' if self.title_tag else ''}",
                fontsize=12, fontweight="bold",
            )
            fig_heat.tight_layout()
            heat_path = self.fig_dir / "f1_heatmap.png"
            fig_heat.savefig(heat_path, dpi=200, bbox_inches="tight")
            plt.close(fig_heat)
            print(f"Saved F1 heatmap to {heat_path}")
        except Exception as e:
            print(f"Warning: Failed to create F1 heatmap: {e}")

    def _get_boxen_kws(self, all_sets: List[str]):
        palette_used = {ds: self.palette.get(ds, "#333333") for ds in all_sets}
        return {
            "palette": palette_used,
            "hue_order": sorted(
                palette_used.keys(), key=lambda x: plotting.set_order_mapper(x)
            ),
        }

    def _add_diagnosis_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = False
    ):
        """Add diagnosis-stratified performance plot to existing axes."""
        if self.diagnosis_df is None:
            ax.text(0.5, 0.5, "No diagnosis data available")
            return

        # Merge with diagnosis data
        df_with_diag = df.merge(
            self.diagnosis_df,
            left_on="subject_id",
            right_on="Subject",
            how="left",
        )
        osa_col = "OSA status"

        # Map OSA status to readable names
        if osa_col in df_with_diag.columns:
            df_with_diag[osa_col] = df_with_diag[osa_col].map(
                {"mildosa": "Mild", "modosa": "Moderate", "sevosa": "Severe"}
            )

        # Prefer WASO MAPE, fall back to wake accuracy
        df_with_diag = self._ensure_mape_cols(df_with_diag)
        y_col = self._get_waso_mape_col(df_with_diag)
        if y_col is not None:
            ylabel = "WASO MAPE (%)"
            ref_line = 0
            ylim = None
        else:
            y_col = (
                "wake_accuracy_val_threshold"
                if "wake_accuracy_val_threshold" in df.columns
                else "class_0_accuracy"
            )
            ylabel = "Wake Accuracy"
            ref_line = 0.95
            ylim = (0, 1.05)

        if osa_col not in df_with_diag.columns or y_col not in df_with_diag.columns:
            return

        # Fill NA with "Healthy" label
        ndiag_str = "Healthy"
        df_filled = df_with_diag.fillna(value={osa_col: ndiag_str})

        x_col = self.x_col()
        hue_col = self.hue_col()
        df_enriched = self._enrich_df(
            df_filled, pretty_x_col=x_col, pretty_hue_col=hue_col
        )

        # Get unique training datasets for palette
        val_datasets = df_enriched[hue_col].unique()

        try:
            sns.boxenplot(
                data=df_enriched,
                x=osa_col,
                y=y_col,
                hue=hue_col,
                ax=ax,
                order=[ndiag_str, "Mild", "Moderate", "Severe"],
                **self._get_boxen_kws(val_datasets),
            )
            ax.set_ylabel(ylabel, fontweight="bold")
            ax.set_xlabel("OSA Status", fontweight="bold")
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.axhline(y=ref_line, color="gray", linestyle="--", alpha=0.5)
            self.adjust_legend(ax, legend)
            plotting.make_plot_pretty(ax)

        except Exception as e:
            print(f"Could not create diagnosis plot: {e}")
            self._add_summary_stats(df, ax)

    def _add_wake_accuracy_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = False
    ) -> bool:
        """Add wake accuracy plot to existing axes."""
        y_col = (
            "wake_accuracy_val_threshold"
            if "wake_accuracy_val_threshold" in df.columns
            else "class_0_accuracy"
        )
        return self._add_metric_boxen_subplot(
            df, ax, y_col=y_col, ylabel="Wake Accuracy",
            ref_line=0.95, ylim=(0, 1.05), legend=legend,
        )

    def _add_sleep_accuracy_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = True
    ) -> bool:
        """Add sleep accuracy plot to existing axes."""
        y_col = (
            "sleep_accuracy_val_threshold"
            if "sleep_accuracy_val_threshold" in df.columns
            else "class_1_accuracy"
        )
        return self._add_metric_boxen_subplot(
            df, ax, y_col=y_col, ylabel="Sleep Accuracy",
            ref_line=0.95, ylim=(0, 1.05), legend=legend,
        )

    def _add_waso_mape_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = False
    ) -> bool:
        """Add WASO MAPE bar plot to existing axes."""
        df = self._ensure_mape_cols(df)
        y_col = self._get_waso_mape_col(df)
        if y_col is None:
            return False
        return self._add_metric_bar_subplot(
            df, ax, y_col=y_col, ylabel="WASO MAPE (%)",
            legend=legend,
        )

    def _add_tst_mape_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = True
    ) -> bool:
        """Add TST MAPE bar plot to existing axes."""
        df = self._ensure_mape_cols(df)
        y_col = self._get_tst_mape_col(df)
        if y_col is None:
            return False
        return self._add_metric_bar_subplot(
            df, ax, y_col=y_col, ylabel="TST MAPE (%)",
            legend=legend,
        )

    def _add_f1_bar_subplot(
        self, df: pd.DataFrame, ax: plt.Axes, legend: bool = False
    ) -> bool:
        """Add wake (1-vs-rest) F1 bar chart to existing axes."""
        wake_col = "wake_f1"
        if wake_col in df.columns and not df[wake_col].isna().all():
            return self._add_metric_bar_subplot(
                df, ax, y_col=wake_col, ylabel="Wake F1 (1-vs-rest)",
                legend=legend, label_fmt="{:.3f}", label_offset=0.01,
            )
        f1_col = "f1_sleep_wake_val_threshold"
        if f1_col not in df.columns or df[f1_col].isna().all():
            return False
        return self._add_metric_bar_subplot(
            df, ax, y_col=f1_col, ylabel="Sleep-Wake F1",
            legend=legend, label_fmt="{:.3f}", label_offset=0.01,
        )

    def _add_tradeoff_subplot(self, df: pd.DataFrame, ax: plt.Axes):
        """Add sleep/wake tradeoff plot to existing axes."""
        wake_col = (
            "wake_accuracy_val_threshold"
            if "wake_accuracy_val_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_val_threshold"
            if "sleep_accuracy_val_threshold" in df.columns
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
        plotting.make_plot_pretty(ax)

    def _add_mape_tradeoff_subplot(self, df: pd.DataFrame, ax: plt.Axes):
        """Add WASO MAPE vs TST MAPE scatter plot to existing axes."""
        df = self._ensure_mape_cols(df)
        waso_col = self._get_waso_mape_col(df)
        tst_col = self._get_tst_mape_col(df)

        if waso_col is None or tst_col is None:
            return

        dataset_col = "test_dataset" if "test_dataset" in df.columns else "dataset"

        for dataset_name in df[dataset_col].unique():
            subset = df[df[dataset_col] == dataset_name]
            color = self.palette.get(dataset_name, "#333333")
            ax.scatter(
                subset[waso_col],
                subset[tst_col],
                alpha=0.6,
                s=40,
                color=color,
                label=dataset_name,
                edgecolors="white",
                linewidth=0.5,
            )

        ax.set_xlabel("WASO MAPE (%)", fontweight="bold")
        ax.set_ylabel("TST MAPE (%)", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_aspect("equal")
        plotting.make_plot_pretty(ax)

    def _add_summary_stats(self, df: pd.DataFrame, ax: plt.Axes):
        """Add summary statistics table to existing axes."""
        ax.axis("off")

        # Compute summary statistics
        wake_col = (
            "wake_accuracy_val_threshold"
            if "wake_accuracy_val_threshold" in df.columns
            else "class_0_accuracy"
        )
        sleep_col = (
            "sleep_accuracy_val_threshold"
            if "sleep_accuracy_val_threshold" in df.columns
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

    def create_tri_plot_histograms(self, df: pd.DataFrame):
        """Tri plot = histograms of:
        1) sleep accuracy at train threshold
        2) wake accuracy at train threshold
        3) TST error at train threshold
        """
        plotting.set_global_plotting_style()
        custom_renaming = {
            "Healthy": "Stationary",
            "Clinical": "Clinical",
            "Hybrid": "Hybrid",
        }
        df["test_dataset"] = df["test_dataset"].apply(
            lambda s: custom_renaming.get(s, s)
        )
        df["train_dataset"] = df["train_dataset"].apply(
            lambda s: custom_renaming.get(s, s)
        )

        grouped_combos = df.groupby([f"train_dataset", f"test_dataset"])
        sub_moscaic = []
        threshold_types = ["Val", "Test"]
        for key, group in grouped_combos:
            _, test_set = key
            for tt in threshold_types:
                row = []
                for metric in ["sleep", "wake", "tst"]:
                    row.append(f"{key[0]}_{key[1]}_{tt}_{metric}")

                sub_moscaic = [row] + sub_moscaic

        n_combos = len(sub_moscaic)
        print(sub_moscaic)

        fig, ax = plt.subplot_mosaic(
            mosaic=sub_moscaic,
            figsize=(20, n_combos * 5),
        )

        custom_palette = {
            "Clinical": self.palette.get("Clinical"),
            "Stationary": self.palette.get("Healthy"),
            "Hybrid": "#1B37B4",
        }
        # +/- "infinity"
        tst_max = -1e5
        tst_min = 1e5

        for tt in threshold_types:
            tst_max = max(tst_max, df[f"tst_error_{tt}_threshold".lower()].max())
            tst_min = min(tst_min, df[f"tst_error_{tt}_threshold".lower()].min())

        for i, (combo, group) in enumerate(grouped_combos):
            train_set, test_set = combo

            # sleep accuracy
            for tt in threshold_types:
                ax_key = f"{train_set}_{test_set}_{tt}"
                # palette_str = test_set
                sleep_acc_plot = f"{ax_key}_sleep"
                descr_str = f"on {test_set} data, using {tt}ing set threshold"
                sns.histplot(
                    data=group,
                    x=f"sleep_accuracy_{tt}_threshold".lower(),
                    ax=ax[sleep_acc_plot],
                    color=custom_palette.get(test_set, "#333333"),
                    binwidth=0.05,
                    binrange=[0.0, 1.0],
                )
                ax[sleep_acc_plot].set_title(f"Sleep Accuracy {descr_str}")
                ax[sleep_acc_plot].set_xlim(0, 1)

                # wake accuracy
                wake_acc_plot = f"{ax_key}_wake"
                sns.histplot(
                    data=group,
                    x=f"wake_accuracy_{tt}_threshold".lower(),
                    ax=ax[wake_acc_plot],
                    color=custom_palette.get(test_set, "#333333"),
                    binwidth=0.05,
                    binrange=[0.0, 1.0],
                )
                ax[wake_acc_plot].set_title(f"Wake Accuracy {descr_str}")
                ax[wake_acc_plot].set_xlim(0, 1)

                # TST error
                tst_error_plot = f"{ax_key}_tst"
                sns.histplot(
                    data=group,
                    x=f"tst_error_{tt}_threshold".lower(),
                    ax=ax[tst_error_plot],
                    color=custom_palette.get(test_set, "#333333"),
                )
                ax[tst_error_plot].set_title(f"TST Error (minutes) {descr_str}")
                ax[tst_error_plot].set_xlim(tst_min, tst_max)
        for key in ax:
            ax[key].set_xlabel("")
            ax[key].set_ylim(0, 15)
            plotting.make_plot_pretty(ax[key])
        fig.suptitle(self.title_tag)
        fig.tight_layout()
        fig.savefig(
            self.fig_dir / f"tri_plot_histograms.png", dpi=250, bbox_inches="tight"
        )
        plt.close(fig)

    def make_roc_two_boxen_story(
        self,
        df: pd.DataFrame,
        roc_curves: roca.ROCResultCollection,
    ):
        """Figure 1

        ROC curve in 2x2 grid, then 4x1 grid of
        [metric_a at val threshold, metric_a at test threshold],
        [metric_b at val threshold, metric_b at test threshold]

        Prefers WASO error / TST error when present, falls back to
        wake accuracy / sleep accuracy.
        """
        roc_key = "roc_curve"

        df = self._ensure_mape_cols(df)
        if self._get_waso_mape_col(df):
            metric_a_val = "waso_mape_val_threshold"
            metric_a_special = "waso_mape_test_threshold"
        else:
            metric_a_val = "wake_accuracy_val_threshold"
            metric_a_special = "wake_accuracy_test_threshold"

        if self._get_tst_mape_col(df):
            metric_b_val = "tst_mape_val_threshold"
            metric_b_special = "tst_mape_test_threshold"
        else:
            metric_b_val = "sleep_accuracy_val_threshold"
            metric_b_special = "sleep_accuracy_test_threshold"

        x_col = self.x_col()
        hue_col = self.hue_col()
        df_enriched = self._enrich_df(df, pretty_x_col=x_col, pretty_hue_col=hue_col)

        mosaic = [
            [roc_key, roc_key, metric_a_val, metric_a_special],
            [roc_key, roc_key, metric_b_val, metric_b_special],
        ]
        fig, ax = plt.subplot_mosaic(
            mosaic=mosaic, figsize=(25, 10), width_ratios=[1.3 / 2, 1.3 / 2, 1.0, 1.0]
        )
        self.plot_roc_curves(ax=ax[roc_key], roc_curves=roc_curves, hue_attr="legend",
                             mean_curves_only=(len(roc_curves) > 10))
        plotting.make_plot_pretty(ax[roc_key])
        boxens = [*mosaic[0][2:], *mosaic[1][2:]]
        for box in boxens:
            # sns.boxenplot(
            patterns = ["", "///", "xx", "oo"]
            sns.histplot(
                df_enriched,
                # x=x_col,
                y=box,
                hue=hue_col,
                ax=ax[box],
                **self._get_boxen_kws(df_enriched[hue_col].unique()),
            )
            bars = ax[box].patches
            num_bins = len(bars) // len(df_enriched[hue_col].unique())
            for i, bar in enumerate(bars):
                # Determine which hue group this bar belongs to
                hue_index = i // num_bins
                bar.set_hatch(patterns[hue_index % len(patterns)])
                # 4. Update legend to show patterns
            # This requires a bit of manual tweaking to make the legend match
            for patch, pattern in zip(ax[box].get_legend().get_patches(), patterns):
                patch.set_hatch(pattern)
            plotting.make_plot_pretty(ax[box])
        fig.tight_layout()
        fig.savefig(self.output_dir / "live_figures" / "figure_1_revised.png", dpi=300)
        plt.close(fig)

    def make_auroc_vs_etcwake(
        self,
        df: pd.DataFrame,
        easy_df: pd.DataFrame,
    ):
        """Figure 2"""
        cb_colors = plotting.set_colorblind_friendly_colors()

        # Create a 2-row layout: large regplot on top, compact boxen plot below (shared x-axis).
        fig, (ax_reg, ax_box) = plt.subplots(
            2,
            1,
            figsize=(10, 6),
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
            sharex=True,
        )

        # aurocs = {k.unique_id: k.auroc for k in rocs.roc_list}
        # auroc_df = pd.DataFrame(list(aurocs.items()), columns=["unique_key", "auroc"])
        cv_auc = df  # pd.merge(df, auroc_df, on="unique_key")
        x_col = "easy_wakes"
        y_col = "auroc"

        easy_df_subset = pd.DataFrame(
            {
                "subject_id": easy_df["subject_id"],
                "test_dataset": easy_df["test_dataset"],
                "easy_wakes": easy_df["auroc"],
            }
        )
        cvr_plus = pd.merge(
            cv_auc,
            easy_df_subset,
            on=["subject_id", "test_dataset"],
            suffixes=("_cv", "_etc"),
            how="left",
        )
        cvr_diag = cvr_plus.dropna(subset=[x_col]).copy()

        # datasets of interest and mapping -> colors/markers/pretty names
        # sets = ["walch_et_al", "hf_cleaned", "dreamt"]
        sets = ["Healthy", "Clinical", "DREAMT", "Weaver"]
        # marker_map = {"walch_et_al": "o", "hf_cleaned": "s", "dreamt": "^"}
        marker_map = {sets[0]: "o", sets[1]: "s", sets[2]: "^", sets[3]: "x"}
        colors_map = dict(zip(sets, [cb_colors[0], cb_colors[1], cb_colors[6], cb_colors[7]]))


        # --- Regression line fitted to all points (no scatter) ---
        if len(cvr_diag) > 1:
            sns.regplot(
                data=cvr_diag,
                x=x_col,
                y=y_col,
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
                sub[x_col],
                sub[y_col],
                label=ds,
                marker=marker_map[ds],
                s=30,
                c=[colors_map[ds]],
                edgecolor="k",
                alpha=0.3,
            )
        # easy_wake_max = sub[x_col].max()
        # easy_wake_index = sub[x_col].idxmax()
        # easy_wake_auroc = sub.loc[easy_wake_index, y_col]
        # print(
        #     f"Dataset {ds}: max {x_col}={easy_wake_max:.3f} with {y_col}={easy_wake_auroc:.3f}, subject id={sub.loc[easy_wake_index, 'subject_id']}"
        # )

        ax_reg.set_ylim(0.0, 1.05)
        ax_reg.set_ylabel("Non-ETC Model AUROC" if y_col == "auroc" else y_col)
        ax_reg.set_xlabel("")  # shared x-label shown on the bottom axis
        plotting.make_plot_pretty(ax_reg, fontsize_labels=16, fontsize_ticks=14)
        # moved legend to bottom-right as requested
        ax_reg.legend(frameon=False, fontsize=12, loc="lower right")

        # compute p-value for the overall fit and add bottom-center text
        p_value = np.nan
        if cvr_diag.shape[0] >= 2:
            xy = cvr_diag[[x_col, y_col]].dropna().copy()
            x = xy[x_col].to_numpy(dtype=float)
            y = xy[y_col].to_numpy(dtype=float)
            lr = stats.linregress(x, y)
            p_value = lr.pvalue

        # --- Embedded horizontal boxen (boxen ~ catplot boxen style) on bottom axis ---
        order = sets[::-1]
        cvr_diag["test_dataset"] = pd.Categorical(
            cvr_diag["test_dataset"], categories=order, ordered=True
        )

        sns.boxenplot(
            data=cvr_diag,
            x=x_col,
            y="test_dataset",
            order=order,
            orient="h",
            ax=ax_box,
            palette=colors_map,
            linewidth=1.0,
            width_method="linear",
        )

        # Replace categorical tick labels with pretty names and remove spines for a cleaner look
        # ax_box.set_yticklabels([pretty[k] for k in order])
        ax_box.set_xlabel("ETC model AUROC")
        ax_box.set_ylabel("")
        plotting.make_plot_pretty(ax_box, fontsize_labels=14, fontsize_ticks=12)
        ax_box.spines["top"].set_visible(False)
        ax_box.spines["right"].set_visible(False)
        ax_box.spines["left"].set_visible(False)

        # Align x-limits between plots (use combined data extents with a small margin)
        if not cvr_diag[x_col].empty:
            xmin, xmax = cvr_diag[x_col].min(), cvr_diag[x_col].max()
            margin = max(0.01, (xmax - xmin) * 0.05)
            ax_reg.set_xlim(xmin - margin, xmax + margin)
            ax_box.set_xlim(xmin - margin, xmax + margin)

        fig.tight_layout()

        # embed p-value text at bottom-center of the figure
        p_text = f"p={p_value:.3g}"
        if np.isnan(p_value):
            p_text = "p=nan"
        if p_value < 0.01:
            p_text = "p<0.01"

        fig.text(0.5, 0.5, p_text, ha="center", va="bottom", fontsize=12)

        fig.savefig(self.output_dir / "auroc_etc.png", dpi=300)
        plt.close(fig)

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
        ax[2].set_title(f"Probabilities predicted for {test_set[0]} {test_sub_ids[0]}")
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
                f"Class probabilities predicted for {test_set[0]} {test_sub_ids[0]}"
            )
        save_path = output_dir / f"{test_id}_predictions.png"
        fig.tight_layout()
        fig.savefig(save_path, dpi=300)
        plt.close(fig)

    def debug_plot(
        self,
        subject_id: str,
        dataset_name: str,
        num_classes: int,
        class_info: Dict[int, str],
        y_true_subj: np.ndarray,
        y_pred_proba_subj: np.ndarray,
        test_x: np.ndarray,
        test_x_idx: int,
        unique_key_suffix: str,
        output_dir: Path,
        row_data: Dict[str, float],
        wake_class: int = 0,
        psg_dt_minutes: float = 0.5,
        fmin: float = 0.0,
        fmax: float = None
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
        # ax 4 (stages mode only): argmax predicted stage labels, plotted as boxes of different heights.
        #    - only shown when num_classes > 2
        #    - consistent coloring and heights with the stack plot above.
        # ax 4/5: true class labels, plotted as boxes of different heights as above.
        #    - if 2 classes, this ends up being a duplicate of ax 2, but that's okay.
        #    - consistent coloring with the stack plot above.
        #    - if 4 classes:
        #    --- REM is a box of height 0.33, NREM light is 0.66, deep is 1.0, wake is 1.2
        #    - if 3 classes:
        #    --- REM is a box of height 0.5, NREM is 1.0, wake is 1.2
        # ax 5/6 and onward: individual feature line plots, indexing test_x[i, :, f]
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

        threshold = row_data.get("val_threshold", 0.5)
        subject_dataset = row_data.get("dataset", row_data.get("test_dataset", "(unknown set)"))
        time_indices = np.arange(len(y_true_subj))
        sleep_proba = 1 - y_pred_proba_subj[..., wake_class]
        pred_labels = (sleep_proba >= threshold).astype(int)
        sleep_class = 1 - wake_class
        # Convert to binary: wake_class -> 0, all other classes -> 1 (sleep)
        true_labels = np.where(
            (y_true_subj >= 0) & (y_true_subj != wake_class), 1,
            y_true_subj 
        )  # binary for plotting
        n_features = test_x.shape[-1]
        # Add extra row for argmax predicted stage in stages mode
        n_rows = 5 + n_features + (1 if num_classes > 2 else 0)
        spectrogram_plot = False
        if n_rows > 10:
            spectrogram_plot = True
            n_rows = 5 + 1 + (1 if num_classes > 2 else 0)  # + 1 for .imshow

        fig, axes = plt.subplots(n_rows, 1, figsize=(15, 3 * n_rows), sharex=True)
        # Ax 0: predicted sleep probability
        axes[0].plot(time_indices, sleep_proba, label="Predicted Sleep Probability")
        # axes[0].axhline(
        #     y=threshold,
        #     color="r",
        #     linestyle="--",
        #     label=f"{100 * row_data['wake_accuracy_val_threshold']:.2f}% wake acc @ {threshold}",
        # )
        axes[0].set_ylabel("Sleep Probability")
        axes[0].set_ylim(-0.05, 1.05)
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

        # Determine next axis index based on whether we add argmax stage plot
        next_ax_idx = 4

        # Ax 4 (optional): argmax predicted stage (only in stages mode)
        if num_classes > 2:
            pred_stage_labels = np.argmax(y_pred_proba_subj, axis=-1)
            legend_added_pred = set()

            for sort_idx, class_idx, class_name in indexed_items:
                indices = np.where(pred_stage_labels == class_idx)[0]

                height = class_box_height(class_idx, num_classes)
                color = class_color(class_name)

                if len(indices) > 0:
                    gaps = np.where(np.diff(indices) > 1)[0]
                    blocks = np.split(indices, gaps + 1)

                    for block in blocks:
                        # Only add label once per class
                        label = class_name if class_name not in legend_added_pred else None
                        if label:
                            legend_added_pred.add(class_name)

                        axes[next_ax_idx].axvspan(
                            xmin=time_indices[block[0]],
                            xmax=time_indices[block[-1]],
                            ymin=0,
                            ymax=height / 1.5,  # Normalize heights
                            color=color,
                            label=label,
                            alpha=0.7,
                        )

            axes[next_ax_idx].set_ylim(0, 1.5)
            axes[next_ax_idx].set_ylabel("Predicted Stage (Argmax)")
            axes[next_ax_idx].legend(loc="upper left")
            next_ax_idx += 1

        # True class labels boxes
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

                    axes[next_ax_idx].axvspan(
                        xmin=time_indices[block[0]],
                        xmax=time_indices[block[-1]],
                        ymin=0,
                        ymax=height / 1.5,  # Normalize heights
                        color=color,
                        label=label,
                        alpha=0.7,
                    )

        axes[next_ax_idx].set_ylim(0, 1.5)
        axes[next_ax_idx].set_ylabel("True Class Labels")
        axes[next_ax_idx].legend(loc="upper left")
        next_ax_idx += 1

        # Individual feature line plots or spectrogram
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
        if not spectrogram_plot:
            for f in range(n_features):
                feature_name = (
                    feature_names[f] if f < len(feature_names) else f"Feature {f}"
                )
                axes[next_ax_idx + f].plot(
                    features_times,
                    test_x[test_x_idx, :, f],
                    color=feature_colors[f],
                    label=feature_name,
                )
                axes[next_ax_idx + f].set_ylabel(feature_name)
                axes[next_ax_idx + f].legend(loc="upper left")
        else:
            denormalized_spec = test_x[test_x_idx].T.copy()
            # >= 0
            denormalized_spec -= denormalized_spec.min()
            denormalized_spec /= denormalized_spec.max()
            # >= 1e-7
            denormalized_spec += 1e-8
            axes[next_ax_idx].imshow(
                10 * np.log10(10 * denormalized_spec[:, ::2]),
                aspect="auto",
                origin="lower",
                extent=[features_times[0], features_times[-1], fmin, fmax],
            )
            

        # Shade masked times (y_true < 0) on all axes with gray, alpha=0.4
        masked_indices = np.where(y_true_subj < 0)[0]
        if len(masked_indices) > 0:
            masked_gaps = np.where(np.diff(masked_indices) > 1)[0]
            masked_blocks = np.split(masked_indices, masked_gaps + 1)
            for ax in axes:
                for block in masked_blocks:
                    ax.axvspan(
                        xmin=time_indices[block[0]],
                        xmax=time_indices[block[-1]],
                        color="gray",
                        alpha=0.4,
                        zorder=10,
                    )

        axes[-1].set_xlim(0, features_times[-1])
        axes[-1].set_xlabel("Time Index")
        # Build suptitle: subject description + AUROC, then MAPE lines
        title_line = (
            f"Subject {subject_id} from {subject_dataset} "
            f"(tr:{row_data['train_dataset']})"
        )
        auc = row_data.get('auroc')
        if auc is not None:
            title_line += f" AUROC: {auc:0.3f}"

        # Always show both TST and WASO on the debug plot, even when values are missing.
        def _format_debug_metric(metric_name: str, mape_val, true_val, pred_val) -> str:
            mape_str = f"{mape_val:.0f}%" if pd.notna(mape_val) else "NA%"
            abs_str = (
                f"{abs(pred_val - true_val):.0f} min"
                if pd.notna(true_val) and pd.notna(pred_val)
                else "NA min"
            )
            return f"{mape_str} ({abs_str}) {metric_name}"

        tst_mape = (
            row_data.get("tst_mape_val_threshold")
            or row_data.get("tst_mape_test_threshold")
            or row_data.get("tst_mape")
        )
        true_tst = row_data.get("true_tst_minutes")
        pred_tst = row_data.get("pred_tst_minutes")

        waso_mape = (
            row_data.get("waso_mape_val_threshold")
            or row_data.get("waso_mape_test_threshold")
            or row_data.get("waso_mape")
        )
        true_waso = row_data.get("true_waso_minutes")
        pred_waso = row_data.get("pred_waso_minutes")

        mape_line = " -- ".join(
            [
                _format_debug_metric("TST", tst_mape, true_tst, pred_tst),
                _format_debug_metric("WASO", waso_mape, true_waso, pred_waso),
            ]
        )

        # Per-class MAPE (only for stages beyond wake/sleep)
        stage_mape_parts = []
        if num_classes == 3:
            stage_names = [("nrem", "NREM"), ("rem", "REM")]
        elif num_classes >= 4:
            stage_names = [("light", "Light"), ("deep", "Deep"), ("rem", "REM")]
        else:
            stage_names = []

        for stage_key, stage_label in stage_names:
            mape_val = row_data.get(f"{stage_key}_mape")
            true_count = row_data.get(f"{stage_key}_count")
            pred_count = row_data.get(f"{stage_key}_pred_count")
            if mape_val is None:
                continue
            if true_count is not None and pred_count is not None:
                abs_min = abs(pred_count - true_count) * psg_dt_minutes
                stage_mape_parts.append(f"{mape_val:.0f}% ({abs_min:.0f} min) {stage_label}")
            else:
                stage_mape_parts.append(f"{mape_val:.0f}% {stage_label}")

        per_class_line = " -- ".join(stage_mape_parts) if stage_mape_parts else ""

        suptitle_parts = [p for p in [title_line, mape_line, per_class_line] if p]

        fig.suptitle("\n".join(suptitle_parts), fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        hypno_dir = output_dir / "live_figures" / "hypnograms"
        os.makedirs(hypno_dir, exist_ok=True)
        debug_plot_path = (
            hypno_dir
            / f"{dataset_name}_{unique_key_suffix}_debug_plot_{subject_id}.png"
        )
        fig.savefig(debug_plot_path, dpi=250)
        print(f"Saved debug plot to {debug_plot_path}")
        plt.close(fig)


def load_results_from_dirs(
    result_dirs: List[Path],
) -> Tuple[pd.DataFrame, Optional[roca.ROCResultCollection]]:
    """Load CV results and ROC curves from multiple directories.

    Args:
        result_dirs: List of directories containing CV results

    Returns:
        Tuple of (concatenated DataFrame, concatenated ROC collection)
    """
    df_list = []
    roc_list = []

    for result_dir in result_dirs:
        # Try to load CSV
        csv_path = result_dir / "cv_results.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                df_list.append(df)
                print(f"Loaded {len(df)} results from {csv_path}")
            except Exception as e:
                print(f"Error loading CSV from {csv_path}: {e}")
        else:
            print(f"CSV not found: {csv_path}")

        # Try to load ROC curves
        roc_path = result_dir / "roc_curves.npz"
        if roc_path.exists():
            try:
                roc_collection = roca.ROCResultCollection.from_npz(roc_path)
                roc_list.extend(roc_collection.roc_list)
                print(
                    f"Loaded {len(roc_collection.roc_list)} ROC curves from {roc_path}"
                )
            except Exception as e:
                print(f"Error loading ROC curves from {roc_path}: {e}")
        else:
            print(f"ROC curves not found: {roc_path}")

    # Concatenate results
    df_concat = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()
    roc_concat = roca.ROCResultCollection(roc_list=roc_list) if roc_list else None

    print(
        f"\nTotal results loaded: {len(df_concat)} CV results, "
        f"{len(roc_list) if roc_list else 0} ROC curves"
    )

    return df_concat, roc_concat


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate live plots from cross-validation results"
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for plots",
    )
    parser.add_argument(
        "-d",
        "--result-dirs",
        type=Path,
        action="append",
        required=True,
        help="Directory containing CV results (can be specified multiple times)",
    )
    parser.add_argument(
        "--diagnosis-csv",
        type=Path,
        help="Path to clinical diagnosis CSV file",
    )
    parser.add_argument(
        "--palette",
        type=str,
        help="JSON file with custom color palette",
    )
    parser.add_argument(
        "--pretty-names",
        type=str,
        help="JSON file with dataset pretty names mapping",
    )
    parser.add_argument(
        "--title-tag",
        type=str,
        help="Optional title tag for plots",
    )
    parser.add_argument(
        "--triplot",
        "-3",
        action="store_true",
        help="Generate tri plot figures for each train/test combo",
    )
    parser.add_argument(
        "--etc", "-e", type=str, help="Path to CSV to be used as easy wake baseline."
    )
    parser.add_argument(
        "--grid-only",
        "-go",
        action="store_true",
        help="Only generate ROC grid with legend key on rows, test set on columns.",
    )
    parser.add_argument(
        "--no-grid",
        "-ng",
        action="store_true",
        help="Do not generate ROC grid plots. If specified with --grid-only, exits after loading data.",
    )

    return parser.parse_args()


def main():
    """Main entry point for command-line execution."""
    args = parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load optional configuration files
    palette = None
    if args.palette:
        import json

        with open(args.palette) as f:
            palette = json.load(f)

    pretty_names = None
    if args.pretty_names:
        import json

        with open(args.pretty_names) as f:
            pretty_names = json.load(f)

    # Load results from all directories
    print(f"Loading results from {len(args.result_dirs)} directories...")
    df_concat, roc_concat = load_results_from_dirs(args.result_dirs)

    if (len(df_concat) == 0) and (len(roc_concat) == 0):
        print("No results loaded. Exiting.")
        sys.exit(1)

    # Create plotter and generate figures
    plotter = LiveCVPlotter(
        output_dir=args.output_dir,
        palette=palette,
        pretty_set_names=pretty_names,
        diagnosis_csv=args.diagnosis_csv,
        title_tag=args.title_tag,
    )

    roc_filt = roc_concat
    df_filt = df_concat
    easy_roc = None
    if args.etc is not None:
        print(f"LOADING ETC wake! from ${args.etc}")
        easy_df, easy_roc = load_results_from_dirs([Path(args.etc)])
        if len(df_filt):
            plotter.make_auroc_vs_etcwake(
                df=df_filt,
                easy_df=easy_df,
            )
    if not args.no_grid:
        plotter.plot_roc_grid(roc_concat, easy_roc)
        plotter.plot_roc_grid_heatmap(roc_concat, easy_roc)
        plotter.per_test_roc_grid(roc_concat, easy_roc)
        plotter.auroc_heat_map(roc_concat, easy_roc)
        plotter.plot_auroc_ci_intervals(roc_concat, easy_roc)
    if args.grid_only:
        print('"Grid-only" mode specified with `--grid-only` or `-go`, exiting.')
        exit(0)
    if len(df_concat) == 0:
        print("No CSV results loaded, remaining plots require some results. Exiting!")
        exit(1)
    # roc_filt = roca.ROCResultCollection(
    #     [r for r in roc_concat.roc_list if r.test_data_set != "DREAMT"]
    # )
    # df_filt = df_concat[df_concat["test_dataset"] != "DREAMT"]
    plotter.create_accuracy_plots(df_filt, roc_filt)
    plotter.make_roc_two_boxen_story(df_filt, roc_filt)
    plotter.create_f1_plots(df_filt)
    if args.triplot:
        plotter.create_tri_plot_histograms(df_filt)
    plotter.create_stages_mape_grid(df_filt)

    print(f"\nFigures saved to {plotter.fig_dir}")


if __name__ == "__main__":
    main()
