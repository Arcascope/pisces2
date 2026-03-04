#!/usr/bin/env python3
"""Compare WASO MAPE and TST MAPE across multiple experiment runs.

Produces:
  - mape_comparison_all.png : one figure aggregating all test datasets,
                               x-axis = model type, bars = training sets.
  - mape_comparison_<DATASET>.png : one figure per test dataset, same layout.

Usage:
    python mape_plots.py \\
        -d ./results/LSTM-Healthy  -n "LSTM (Healthy)" \\
        -d ./results/LSTM-Clinical -n "LSTM (Clinical)" \\
        -d ./results/LR-Healthy    -n "LR (Healthy)" \\
        -d ./results/LR-Clinical   -n "LR (Clinical)" \\
        -o ./final_figures/mape

The nth -n/--name argument labels the nth -d directory.
Names in the form "ModelType (TrainingSet)" drive the visual encoding:
  - x-axis = model type  (e.g. "LSTM", "LR")
  - color  = training set (matches live_plotting.py / DEFAULT_PALETTE)
  - a gray band highlights the middle x-group as a visual anchor
If a name has no parenthesised training set, the whole name is the model type.
If fewer names than directories are provided the directory basename is used.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

import pisces2.live_plotting as lvp
import pisces2.plotting as plotting
from pisces2.stats import quick_ci95


def _parse_model_name(name: str) -> Tuple[str, Optional[str]]:
    """Split 'ModelType (TrainingSet)' into (model_type, train_set).

    Returns (name, None) when the pattern is not found.
    """
    m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", name.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return name, None


def _load_extra_data(path: Path) -> Dict[str, dict]:
    """Load an extra-data JSON config.

    Accepts either a single spec object or a list of them.  Returns a dict
    keyed by test_dataset name, each value being ``{"label": str, "entries": list}``.

    JSON format (one dataset; wrap in a list for multiple)::

        {
          "test_dataset": "Weaver",
          "label": "Literature",
          "entries": [
            {"model_type": "LogReg", "waso": 43.9, "tst": 32.5},
            {"model_type": "RF",     "waso": 37.4, "tst": 27.5},
            {"model_type": "LSTM",   "waso": 13.0, "tst": 13.5}
          ]
        }

    Metric keys in entries:
      ``"waso"``      — absolute WASO error (minutes)
      ``"tst"``       — absolute TST error (minutes)
      ``"waso_mape"`` — WASO MAPE (%)
      ``"tst_mape"``  — TST MAPE (%)
    """
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        raw = [raw]
    result: Dict[str, dict] = {}
    for spec in raw:
        ds = spec["test_dataset"]
        result[ds] = {"label": spec.get("label", "Reference"), "entries": spec.get("entries", [])}
    return result


def _extra_bars_for_col(extra_specs: Optional[dict], col_name: Optional[str]):
    """Return ``(bars, label)`` for a given y_col from an extra-data spec.

    ``bars`` is a list of ``{"model_type": str, "value": float}``, or ``None``
    when there is no matching data.
    """
    if extra_specs is None or col_name is None:
        return None, None
    if "waso" in col_name and "mape" in col_name:
        key = "waso_mape"
    elif "waso" in col_name:
        key = "waso"
    elif "tst" in col_name and "mape" in col_name:
        key = "tst_mape"
    elif "tst" in col_name:
        key = "tst"
    else:
        return None, None
    bars = [
        {"model_type": e["model_type"], "value": e[key]}
        for e in extra_specs["entries"]
        if key in e
    ]
    return (bars or None), extra_specs["label"]


def _ensure_abs_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Compute absolute WASO and TST error columns (in minutes) if not already present."""
    copied = False
    for suffix in ["_val_threshold", "_test_threshold"]:
        pred_waso = f"pred_waso_minutes{suffix}"
        true_waso = "true_waso_minutes"
        abs_waso = f"abs_waso_error{suffix}"
        if pred_waso in df.columns and true_waso in df.columns and abs_waso not in df.columns:
            if not copied:
                df = df.copy()
                copied = True
            df[abs_waso] = (df[pred_waso] - df[true_waso]).abs()

        tst_err = f"tst_error{suffix}"
        abs_tst = f"abs_tst_error{suffix}"
        if tst_err in df.columns and abs_tst not in df.columns:
            if not copied:
                df = df.copy()
                copied = True
            df[abs_tst] = df[tst_err].abs()
    return df


def _get_waso_abs_col(df: pd.DataFrame) -> Optional[str]:
    for col in ["abs_waso_error_val_threshold", "abs_waso_error_test_threshold"]:
        if col in df.columns:
            return col
    return None


def _get_tst_abs_col(df: pd.DataFrame) -> Optional[str]:
    for col in ["abs_tst_error_val_threshold", "abs_tst_error_test_threshold"]:
        if col in df.columns:
            return col
    return None


class MapeComparisonPlotter(lvp.LiveCVPlotter):
    """Grouped bar chart: model types on x-axis, one bar per training set per group.

    Color encodes training set (matches DEFAULT_PALETTE / live_plotting.py).
    A gray band is drawn behind the middle x-group as a visual anchor.
    Names must follow "ModelType (TrainingSet)" format.
    """

    def _add_metric_bar_subplot(
        self,
        df: pd.DataFrame,
        ax: plt.Axes,
        y_col: str,
        ylabel: str,
        legend: bool = False,
        label_fmt: str = "{:.1f}%",
        label_offset: float = 0.2,
        extra_bars: Optional[List[Dict]] = None,
        extra_label: Optional[str] = None,
    ) -> bool:
        """Grouped bars: model type on x, training set as the bar hue within each group.

        When ``extra_bars`` is provided (a list of ``{"model_type": str, "value": float}``),
        an additional polka-dot bar is drawn at the rightmost slot of each group,
        representing reference/literature values.
        """
        if y_col not in df.columns:
            return False

        df_plot = df.dropna(subset=[y_col]).copy()

        # Decompose model_name into (model_type, train_set), preserving encounter order.
        df_plot["_mt"] = df_plot["model_name"].map(lambda n: _parse_model_name(n)[0])
        df_plot["_ts"] = df_plot["model_name"].map(
            lambda n: _parse_model_name(n)[1] or ""
        )
        model_type_order = list(dict.fromkeys(df_plot["_mt"]))
        train_set_order = list(dict.fromkeys(df_plot["_ts"]))

        n_types = len(model_type_order)
        n_sets = len(train_set_order)
        # Reserve one extra slot per group when reference bars are present.
        n_extra = 1 if extra_bars else 0
        n_total = n_sets + n_extra
        bar_width = 0.8 / max(n_total, 1)

        # Opaque gray band behind the middle model-type group.
        if n_types >= 2:
            mid = n_types // 2
            ax.axvspan(mid - 0.5, mid + 0.5, color="#cccccc", zorder=0)

        seen_labels: set = set()
        for j, train_set in enumerate(train_set_order):
            for i, model_type in enumerate(model_type_order):
                mask = (df_plot["_mt"] == model_type) & (df_plot["_ts"] == train_set)
                vals = df_plot.loc[mask, y_col].values
                if len(vals) == 0:
                    continue
                model_name = df_plot.loc[mask, "model_name"].iloc[0]
                mean_val = vals.mean()
                ci_val = quick_ci95(vals) if len(vals) > 1 else 0.0
                x_pos = i + (j - (n_total - 1) / 2) * bar_width
                color = self.palette.get(model_name, "#333333")
                label = train_set if train_set not in seen_labels else None
                seen_labels.add(train_set)
                ax.bar(
                    x_pos, mean_val, width=bar_width, color=color,
                    label=label, edgecolor="white", linewidth=0.5, zorder=2,
                )
                ax.errorbar(
                    x_pos, mean_val, yerr=ci_val,
                    fmt="none", ecolor="black", capsize=3, linewidth=1.2, zorder=3,
                )
                ax.text(
                    x_pos, mean_val + label_offset, label_fmt.format(mean_val),
                    ha="center", va="bottom", fontsize=8, zorder=3,
                )

        # Extra (reference) bars — rightmost slot in each group, polka-dot hatch.
        if extra_bars:
            extra_by_type = {e["model_type"]: e["value"] for e in extra_bars}
            extra_drawn = False
            for i, model_type in enumerate(model_type_order):
                val = extra_by_type.get(model_type)
                if val is None:
                    continue
                x_pos = i + (n_sets - (n_total - 1) / 2) * bar_width
                ax.bar(
                    x_pos, val, width=bar_width,
                    facecolor="white", edgecolor="#333333", linewidth=1.0,
                    hatch="....", zorder=2,
                    label=extra_label if not extra_drawn else None,
                )
                ax.text(
                    x_pos, val + label_offset, label_fmt.format(val),
                    ha="center", va="bottom", fontsize=8, zorder=3,
                )
                extra_drawn = True

        ax.set_xticks(range(n_types))
        ax.set_xticklabels(model_type_order)
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_xlabel("")
        self.adjust_legend(ax, legend)
        plotting.make_plot_pretty(ax)
        return True


def load_and_label(dirs: List[Path], names: List[str]) -> pd.DataFrame:
    """Load cv_results.csv from each directory and tag with model_name."""
    dfs = []
    for i, result_dir in enumerate(dirs):
        model_name = names[i] if i < len(names) else result_dir.name
        csv_path = result_dir / "cv_results.csv"
        if not csv_path.exists():
            print(f"Warning: no cv_results.csv in {result_dir}, skipping.")
            continue
        df = pd.read_csv(csv_path)
        df["model_name"] = model_name
        print(f"Loaded {len(df)} rows from {csv_path}  →  model '{model_name}'")
        dfs.append(df)
    if not dfs:
        print("No CSV data found in any of the provided directories.", file=sys.stderr)
        sys.exit(1)
    return pd.concat(dfs, ignore_index=True)


def apply_filters(
    df: pd.DataFrame,
    min_waso_minutes: Optional[float],
    min_tst_minutes: Optional[float],
) -> pd.DataFrame:
    """Drop rows that don't meet the minimum WASO / TST thresholds."""
    n_before = len(df)
    if min_waso_minutes is not None and "true_waso_minutes" in df.columns:
        df = df[df["true_waso_minutes"] >= min_waso_minutes]
        print(
            f"Filter --minimum-waso-minutes {min_waso_minutes}: "
            f"{n_before - len(df)} rows removed, {len(df)} remaining."
        )
    if min_tst_minutes is not None and "true_sleep_minutes" in df.columns:
        n_before = len(df)
        df = df[df["true_sleep_minutes"] >= min_tst_minutes]
        print(
            f"Filter --minimum-tst-minutes {min_tst_minutes}: "
            f"{n_before - len(df)} rows removed, {len(df)} remaining."
        )
    return df


def make_mape_comparison_plots(
    dirs: List[Path],
    names: List[str],
    output_dir: Path,
    title_tag: Optional[str] = None,
    min_waso_minutes: Optional[float] = None,
    min_tst_minutes: Optional[float] = None,
    absolute: bool = False,
    extra_data_path: Optional[Path] = None,
):
    """Create WASO MAPE + TST MAPE comparison figures.

    Saves:
      - One combined figure (all test datasets × models).
      - One figure per test dataset (bars = models).

    Args:
        dirs: Results directories, each containing cv_results.csv.
        names: Display name for each directory (positional match).
        output_dir: Where to save figures.
        title_tag: Optional string appended in parentheses to figure titles.
        min_waso_minutes: Exclude subjects whose true_waso_minutes < this value.
        min_tst_minutes: Exclude subjects whose true_sleep_minutes < this value.
        extra_data_path: Optional JSON file with reference bars (see _load_extra_data).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_label(dirs, names)
    df = apply_filters(df, min_waso_minutes, min_tst_minutes)

    # Models that do sleep staging (e.g. LSTM) don't emit a flat sleep_f1 column;
    # they only have f1_sleep_wake_val_threshold.  Since the two are identical for
    # models that produce both, fill any gaps so all models appear in the subplot.
    if "f1_sleep_wake_val_threshold" in df.columns:
        if "sleep_f1" not in df.columns:
            df["sleep_f1"] = df["f1_sleep_wake_val_threshold"]
        else:
            df["sleep_f1"] = df["sleep_f1"].fillna(df["f1_sleep_wake_val_threshold"])

    # Parse model names into (model_type, train_set) and build color palette.
    # Names like "LSTM (Healthy)" → color keyed by training set.
    model_order = list(dict.fromkeys(df["model_name"].tolist()))
    parsed = {name: _parse_model_name(name) for name in model_order}

    # Color: keyed by model_name, derived from training set via DEFAULT_PALETTE.
    model_palette = {
        name: plotting.boxen_color_mapper(train_set if train_set is not None else name)
        for name, (_, train_set) in parsed.items()
    }

    plotter = MapeComparisonPlotter(
        output_dir=output_dir,
        palette=model_palette,
        title_tag=title_tag,
    )

    if absolute:
        df = _ensure_abs_cols(df)
        waso_col = _get_waso_abs_col(df)
        tst_col = _get_tst_abs_col(df)
    else:
        df = plotter._ensure_mape_cols(df)
        waso_col = plotter._get_waso_mape_col(df)
        tst_col = plotter._get_tst_mape_col(df)
    wake_f1_col = "wake_f1"
    sleep_f1_col = "sleep_f1"
    has_wake_f1 = wake_f1_col in df.columns and not df[wake_f1_col].isna().all()
    has_sleep_f1 = sleep_f1_col in df.columns and not df[sleep_f1_col].isna().all()
    has_f1 = has_wake_f1 and has_sleep_f1

    if waso_col is None and tst_col is None:
        metric = "absolute error" if absolute else "MAPE"
        print(f"No {metric} columns found in the loaded data. Exiting.", file=sys.stderr)
        sys.exit(1)

    def _make_figure(
        df_plot: pd.DataFrame,
        filename: str,
        title: str,
        extra_specs: Optional[dict] = None,
    ):
        nrows = 1 if not (has_wake_f1 and has_sleep_f1) else 2
        ncols = sum([waso_col is not None, has_wake_f1, has_sleep_f1, tst_col is not None])
        mosaic = [
            [waso_col, tst_col]
        ]
        if has_f1:
            mosaic += [[wake_f1_col, sleep_f1_col]]
        elif (has_wake_f1 or has_sleep_f1):
            col_has = wake_f1_col if has_wake_f1 else sleep_f1_col
            mosaic[0].insert(0, col_has)
        ncols = len(mosaic[0])
        nrows = len(mosaic)
        fig, axes = plt.subplot_mosaic(mosaic=mosaic, figsize=(5 * ncols, 5 * nrows))

        full_title = title + (f" ({title_tag})" if title_tag else "")
        fig.suptitle(full_title, fontweight="bold", fontsize=13)

        if has_wake_f1:
            eb, lbl = _extra_bars_for_col(extra_specs, wake_f1_col)
            plotter._add_metric_bar_subplot(
                df_plot, axes[wake_f1_col], y_col=wake_f1_col, ylabel="Wake F1",
                legend=False, label_fmt="{:.3f}", label_offset=0.005,
                extra_bars=eb, extra_label=lbl,
            )
        if has_sleep_f1:
            eb, lbl = _extra_bars_for_col(extra_specs, sleep_f1_col)
            plotter._add_metric_bar_subplot(
                df_plot, axes[sleep_f1_col], y_col=sleep_f1_col, ylabel="Sleep F1",
                legend=False, label_fmt="{:.3f}", label_offset=0.005,
                extra_bars=eb, extra_label=lbl,
            )
        if waso_col is not None:
            if absolute:
                eb, lbl = _extra_bars_for_col(extra_specs, waso_col)
                plotter._add_metric_bar_subplot(
                    df_plot, axes[waso_col], y_col=waso_col,
                    ylabel="WASO Error (min)", legend=False,
                    label_fmt="{:.1f}", label_offset=0.2,
                    extra_bars=eb, extra_label=lbl,
                )
            else:
                plotter._add_waso_mape_subplot(df_plot, axes[waso_col], legend=False)
        if tst_col is not None:
            if absolute:
                eb, lbl = _extra_bars_for_col(extra_specs, tst_col)
                plotter._add_metric_bar_subplot(
                    df_plot, axes[tst_col], y_col=tst_col,
                    ylabel="TST Error (min)", legend=False,
                    label_fmt="{:.1f}", label_offset=0.2,
                    extra_bars=eb, extra_label=lbl,
                )
            else:
                plotter._add_tst_mape_subplot(df_plot, axes[tst_col], legend=False)

        # Collect bar handles from first populated axis for the shared legend
        handles, labels = [], []
        for ax in axes:
            h, l = axes[ax].get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break

        if handles:
            handles, labels = zip(*sorted(zip(handles, labels), key=lambda x: x[1]))
            fig.legend(
                handles, labels,
                title="Training Set",
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                frameon=True,
                fontsize=9,
                title_fontsize=10,
            )

        fig.tight_layout()
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    # Load extra reference bars keyed by test_dataset name.
    extra_data: Dict[str, dict] = {}
    if extra_data_path is not None:
        extra_data = _load_extra_data(extra_data_path)
        print(f"Loaded extra reference data for: {sorted(extra_data.keys())}")

    # --- Combined figure: all test datasets (no extra bars — they are dataset-specific) ---
    if absolute:
        _make_figure(df, "abs_comparison_all.png", "Absolute Error Comparison — All Test Sets")
    else:
        _make_figure(df, "mape_comparison_all.png", "MAPE Comparison — All Test Sets")

    # --- Per-test-dataset figures ---
    test_datasets = sorted(df["test_dataset"].dropna().unique())
    print(f"\nGenerating per-test-dataset figures for: {test_datasets}")
    for test_ds in test_datasets:
        df_ds = df[df["test_dataset"] == test_ds].copy()
        if df_ds.empty:
            continue
        # Look up extra bars by raw name or pretty name.
        specs = extra_data.get(test_ds) or extra_data.get(
            plotter.get_pretty_set_name(test_ds)
        )
        safe_name = test_ds.replace(" ", "_").replace("/", "_")
        if absolute:
            _make_figure(
                df_ds, f"abs_comparison_{safe_name}.png",
                f"Absolute Error — {test_ds}", extra_specs=specs,
            )
        else:
            _make_figure(
                df_ds, f"mape_comparison_{safe_name}.png",
                f"MAPE — {test_ds}", extra_specs=specs,
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare WASO MAPE and TST MAPE across multiple experiment runs. "
            "One figure is produced per test dataset, plus a combined figure."
        )
    )
    parser.add_argument(
        "-d", "--result-dirs",
        type=Path, action="append", required=True,
        metavar="DIR",
        help="Results directory (repeatable); must contain cv_results.csv",
    )
    parser.add_argument(
        "-n", "--name",
        action="append", default=[],
        metavar="NAME",
        help=(
            "Display name for the corresponding -d directory (repeatable). "
            "The nth -n value labels the nth -d directory. "
            "Defaults to the directory basename."
        ),
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path, required=True,
        metavar="DIR",
        help="Directory where figures are saved",
    )
    parser.add_argument(
        "--title-tag",
        type=str, default=None,
        metavar="TAG",
        help="Optional tag appended to figure titles",
    )
    parser.add_argument(
        "-mw", "--minimum-waso-minutes",
        type=float, default=None,
        metavar="MIN",
        help="Exclude subjects whose true WASO is less than MIN minutes",
    )
    parser.add_argument(
        "-mt", "--minimum-tst-minutes",
        type=float, default=None,
        metavar="MIN",
        help="Exclude subjects whose true TST (sleep minutes) is less than MIN minutes",
    )
    parser.add_argument(
        "--absolute",
        action="store_true", default=False,
        help="Report WASO and TST as absolute errors (minutes) instead of MAPE",
    )
    parser.add_argument(
        "--extra-data",
        type=Path, default=None,
        metavar="JSON",
        help=(
            "JSON file with reference/literature bars to overlay on per-dataset figures. "
            "See _load_extra_data docstring for the format."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    make_mape_comparison_plots(
        dirs=args.result_dirs,
        names=args.name,
        output_dir=args.output_dir,
        title_tag=args.title_tag,
        min_waso_minutes=args.minimum_waso_minutes,
        min_tst_minutes=args.minimum_tst_minutes,
        absolute=args.absolute,
        extra_data_path=args.extra_data,
    )


if __name__ == "__main__":
    main()
