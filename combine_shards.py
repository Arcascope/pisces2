#!/usr/bin/env python3
"""Combine shard outputs from a parallelised LOO cross-validation run.

Each worker writes its results under:
    <results_dir>/shards/<R>_of_<N>/cv_results.csv
    <results_dir>/shards/<R>_of_<N>/roc_curves.npz
    <results_dir>/shards/<R>_of_<N>/stages_roc_curves.npz

This script discovers those subdirectories, merges the three file types,
and writes combined outputs to the target directory (defaults to results_dir):
    cv_results.csv           -- all subject rows concatenated
    roc_curves.npz           -- roc_list arrays concatenated
    stages_roc_curves.npz    -- per-class roc arrays merged

Usage:
    python combine_shards.py results/my_run
    python combine_shards.py results/my_run --output-dir results/my_run_combined
    python combine_shards.py results/my_run --dry-run
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


def find_shard_dirs(results_dir: Path) -> list[Path]:
    """Return all shards/<R>_of_<N>/ directories, sorted by residue index."""
    shards_root = results_dir / "shards"
    if not shards_root.exists():
        return []

    dirs = [d for d in shards_root.iterdir() if d.is_dir()]

    def _residue(d: Path) -> int:
        try:
            return int(d.name.split("_of_")[0])
        except (ValueError, IndexError):
            return 0

    return sorted(dirs, key=_residue)


def combine_csv(
    shard_dirs: list[Path], output_path: Path, dry_run: bool = False
) -> int:
    """Concatenate cv_results.csv from each shard dir.

    Returns total number of rows combined.
    """
    frames = []
    for d in shard_dirs:
        p = d / "cv_results.csv"
        if p.exists():
            df = pd.read_csv(p)
            print(f"  {d.name}: {len(df)} rows")
            frames.append(df)
        else:
            print(f"  {d.name}: cv_results.csv not found, skipping")

    if not frames:
        print("  No CSV data found.")
        return 0

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Combined: {len(combined)} rows total")

    if not dry_run:
        combined.to_csv(output_path, index=False)
        print(f"  -> {output_path}")

    return len(combined)


def combine_roc_npz(
    shard_dirs: list[Path], output_path: Path, dry_run: bool = False
) -> int:
    """Concatenate roc_list arrays from roc_curves.npz across all shards.

    Returns total number of ROC curves combined.
    """
    all_roc = []
    for d in shard_dirs:
        p = d / "roc_curves.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            if "roc_list" in data:
                items = list(data["roc_list"])
                print(f"  {d.name}: {len(items)} curves")
                all_roc.extend(items)
            else:
                print(f"  {d.name}: roc_curves.npz has no 'roc_list' key, skipping")
        else:
            print(f"  {d.name}: roc_curves.npz not found, skipping")

    print(f"  Combined: {len(all_roc)} curves total")

    if not dry_run and all_roc:
        np.savez(output_path, roc_list=np.array(all_roc, dtype=object))
        print(f"  -> {output_path}")

    return len(all_roc)


def combine_stages_roc_npz(
    shard_dirs: list[Path], output_path: Path, dry_run: bool = False
) -> None:
    """Merge per-class ROC arrays from stages_roc_curves.npz across all shards.

    The npz format uses keys class_0, class_1, … (one per stage class).
    """
    merged: dict[str, list] = {}

    for d in shard_dirs:
        p = d / "stages_roc_curves.npz"
        if p.exists():
            data = np.load(p, allow_pickle=True)
            for key in data.files:
                if key.startswith("class_"):
                    items = list(data[key])
                    merged.setdefault(key, []).extend(items)
                    print(f"  {d.name} [{key}]: {len(items)} curves")
        else:
            print(f"  {d.name}: stages_roc_curves.npz not found, skipping")

    if not merged:
        print("  No stages ROC data found.")
        return

    for key, items in sorted(merged.items()):
        print(f"  [{key}] combined: {len(items)} curves")

    if not dry_run:
        save_data = {k: np.array(v, dtype=object) for k, v in merged.items()}
        np.savez(output_path, **save_data)
        print(f"  -> {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Combine shard outputs from a parallelised LOO run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Main results directory that contains the shards/ subdirectory",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=None,
        help="Where to write combined files (default: same as results_dir)",
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Print what would be combined without writing any files",
    )
    args = parser.parse_args()

    results_dir: Path = args.results_dir
    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    output_dir: Path = args.output_dir or results_dir
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    shard_dirs = find_shard_dirs(results_dir)
    if not shard_dirs:
        print(f"No shard directories found under {results_dir / 'shards'}")
        sys.exit(1)

    print(f"Found {len(shard_dirs)} shard(s) in {results_dir / 'shards'}:")
    for d in shard_dirs:
        print(f"  {d.name}")
    print()

    if args.dry_run:
        print("[DRY RUN — no files will be written]\n")

    print("=" * 50)
    print("cv_results.csv")
    print("=" * 50)
    combine_csv(shard_dirs, output_dir / "cv_results.csv", args.dry_run)
    print()

    print("=" * 50)
    print("roc_curves.npz")
    print("=" * 50)
    combine_roc_npz(shard_dirs, output_dir / "roc_curves.npz", args.dry_run)
    print()

    print("=" * 50)
    print("stages_roc_curves.npz")
    print("=" * 50)
    combine_stages_roc_npz(
        shard_dirs, output_dir / "stages_roc_curves.npz", args.dry_run
    )
    print()

    if not args.dry_run:
        print("Done.")


if __name__ == "__main__":
    main()
