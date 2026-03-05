"""CLI tool for analysing cross-validation result CSVs and producing summary heatmaps."""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

import pisces2.plotting as plotting


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze CSV results and produce heatmaps."
    )
    parser.add_argument(
        "-d",
        "--dirs",
        type=Path,
        action="append",
        required=True,
        help="Directory containing results CSVs (can be specified multiple times).",
    )
    parser.add_argument(
        "-c",
        "--columns",
        type=str,
        required=True,
        help="Comma-separated list of columns to generate heatmaps for.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for plots.",
    )
    return parser.parse_args()


def load_data(directories: List[Path]) -> pd.DataFrame:
    df_list = []
    for d in directories:
        if not d.exists():
            print(f"Warning: Directory {d} does not exist.")
            continue
        
        # Look for cv_results.csv in the directory
        csv_path = d / "cv_results.csv"
        
        if not csv_path.exists():
             print(f"No cv_results.csv found in {d}")
             continue
             
        try:
            # Read csv
            tmp_df = pd.read_csv(csv_path)
            # Basic validation of expected structure
            if "train_dataset" in tmp_df.columns and "test_dataset" in tmp_df.columns:
                df_list.append(tmp_df)
            else:
                print(f"Skipping {csv_path}: missing 'train_dataset' or 'test_dataset' columns.")
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")

    if not df_list:
        return pd.DataFrame()
    
    return pd.concat(df_list, ignore_index=True)


def create_heatmaps(df: pd.DataFrame, columns: List[str], output_dir: Path):
    if df.empty:
        print("No data to plot.")
        return

    # Filter out columns that don't exist
    valid_columns = [c for c in columns if c in df.columns]
    if len(valid_columns) < len(columns):
        missing = set(columns) - set(valid_columns)
        print(f"Warning: The following columns were not found in the data: {missing}")

    if not valid_columns:
        print("No valid columns to plot.")
        return

    # Setup plot
    plotting.set_global_plotting_style()

    n_cols = len(valid_columns)
    # Decide layout: maybe a grid? Or just vertical stack?
    # Vertical stack is safer for labels.
    fig, axes = plt.subplots(
        nrows=n_cols, ncols=1, figsize=(10, 6 * n_cols), squeeze=False
    )
    axes = axes.flatten()

    for i, col in enumerate(valid_columns):
        ax = axes[i]

        # Pivot data
        # Aggregate by mean if there are multiple entries for the same pair
        # This handles the case where multiple subjects are in the same train/test pair
        pivot_table = df.pivot_table(
            index="train_dataset", columns="test_dataset", values=col, aggfunc="mean"
        )

        # Sort index/columns if possible for consistency
        # Try to sort alphabetically
        pivot_table = pivot_table.sort_index(axis=0).sort_index(axis=1)

        sns.heatmap(
            pivot_table,
            annot=True,
            fmt=".3f",
            cmap="viridis",
            ax=ax,
            cbar_kws={"label": col},
        )

        ax.set_title(f"Mean {col}")
        ax.set_xlabel("Test Dataset")
        ax.set_ylabel("Train Dataset")

    plt.tight_layout()
    output_path = output_dir / "heat_map.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved heatmap to {output_path}")
    plt.close(fig)


def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    columns_to_plot = [c.strip() for c in args.columns.split(",")]

    print("Loading data...")
    df = load_data(args.dirs)

    if df.empty:
        print("No valid data loaded. Exiting.")
        sys.exit(1)

    print(f"Loaded {len(df)} rows. Generating heatmaps for: {columns_to_plot}")
    create_heatmaps(df, columns_to_plot, args.output_dir)


if __name__ == "__main__":
    main()
