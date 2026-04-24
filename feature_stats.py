"""
feature_stats.py

Summarise and compare feature cache .npz files.

Single-set mode (one or more globs):
    python feature_stats.py "feature_cache/nufft/32.0Hz/dreamt_*.npz"

Diff/comparison mode (-d, exactly two globs matched by stem):
    python feature_stats.py -d "feature_cache/nufft/32.0Hz/*.npz" \
                               "feature_cache/spectrogram/32.0Hz/*.npz"

    Prints per-subject and aggregate stats for nufft_mean, spec_mean,
    ratio (a/b), masked to indices where both arrays exceed --floor.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from pisces2.model_io import ModelIOBundle


DEFAULT_FLOOR = 1e-10


def _load(path: Path) -> np.ndarray:
    bundle = ModelIOBundle.from_npz(path)
    return bundle.X[0].astype(float)  # (T, F)


def _stats_str(arr: np.ndarray) -> str:
    return (
        f"mean={arr.mean():.3e}  std={arr.std():.3e}"
        f"  min={arr.min():.3e}  max={arr.max():.3e}"
    )


# ---------------------------------------------------------------------------
# Single-set mode
# ---------------------------------------------------------------------------

def run_single(files: list[Path]) -> None:
    print(f"{'stem':55s}  T       F    mean          std           min           max")
    print("-" * 120)

    all_vals = []
    for path in files:
        arr = _load(path)
        all_vals.append(arr.ravel())
        T, F = arr.shape
        flat = arr.ravel()
        print(
            f"{path.stem:55s}  {T:6d}  {F:3d}"
            f"  {flat.mean():.3e}    {flat.std():.3e}"
            f"    {flat.min():.3e}    {flat.max():.3e}"
        )

    all_vals = np.concatenate(all_vals)
    print("-" * 120)
    print(f"{'AGGREGATE':55s}  {'':6s}  {'':3s}  {_stats_str(all_vals)}")


# ---------------------------------------------------------------------------
# Diff/comparison mode
# ---------------------------------------------------------------------------

def run_diff(files_a: dict[str, Path], files_b: dict[str, Path], floor: float) -> None:
    common = sorted(set(files_a) & set(files_b))
    only_a = set(files_a) - set(files_b)
    only_b = set(files_b) - set(files_a)
    if only_a:
        print(f"[info] {len(only_a)} stem(s) only in first glob (skipped)", file=sys.stderr)
    if only_b:
        print(f"[info] {len(only_b)} stem(s) only in second glob (skipped)", file=sys.stderr)
    if not common:
        print("[error] no overlapping stems.", file=sys.stderr)
        sys.exit(1)

    # derive labels from parent directory names
    label_a = next(iter(files_a.values())).parent.name
    label_b = next(iter(files_b.values())).parent.name

    col = 52
    header = (
        f"{'stem':{col}s}  T_a     T_b     T_common"
        f"  {label_a+'_mean':13s}  {label_b+'_mean':13s}"
        f"  ratio_mean    ratio_std"
    )
    print(header)
    print("-" * len(header))

    all_a, all_b = [], []

    for stem in common:
        fa = _load(files_a[stem])
        fb = _load(files_b[stem])
        T = min(fa.shape[0], fb.shape[0])
        fa, fb = fa[:T], fb[:T]
        mask = (fa > floor) & (fb > floor)
        fa_m, fb_m = fa[mask], fb[mask]
        ratio = fa_m / fb_m
        all_a.append(fa_m)
        all_b.append(fb_m)
        T_a = _load(files_a[stem]).shape[0]  # original lengths for display
        # re-read would be wasteful; use the shapes we already have
        print(
            f"{stem:{col}s}"
            f"  {fa.shape[0]:6d}  {fb.shape[0]:6d}  {mask.sum():8d}"
            f"  {fa_m.mean():.3e}    {fb_m.mean():.3e}"
            f"    {ratio.mean():.4f}    {ratio.std():.4f}"
        )

    all_a = np.concatenate(all_a)
    all_b = np.concatenate(all_b)
    all_ratio = all_a / all_b

    print("-" * len(header))
    print(f"\nAggregate (masked, both > {floor:.0e}):")
    print(f"  {label_a:10s}  {_stats_str(all_a)}")
    print(f"  {label_b:10s}  {_stats_str(all_b)}")
    print(
        f"  {'ratio':10s}  {_stats_str(all_ratio)}"
        f"  median={np.median(all_ratio):.4e}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarise feature cache .npz files, optionally comparing two sets."
    )
    parser.add_argument(
        "globs",
        nargs="*",
        metavar="GLOB",
        help="Glob pattern(s) for single-set summary.",
    )
    parser.add_argument(
        "-d", "--diff",
        nargs=2,
        metavar=("GLOB_A", "GLOB_B"),
        help="Compare two sets of files matched by stem.",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=DEFAULT_FLOOR,
        help=f"Mask threshold for diff mode (default: {DEFAULT_FLOOR:.0e}).",
    )
    args = parser.parse_args()

    cwd = Path.cwd()

    if args.diff:
        glob_a, glob_b = args.diff
        files_a = {p.stem: p for p in sorted(cwd.glob(glob_a))}
        files_b = {p.stem: p for p in sorted(cwd.glob(glob_b))}
        if not files_a:
            print(f"[error] no files matched: {glob_a}", file=sys.stderr)
            sys.exit(1)
        if not files_b:
            print(f"[error] no files matched: {glob_b}", file=sys.stderr)
            sys.exit(1)
        run_diff(files_a, files_b, args.floor)
        return

    if not args.globs:
        parser.print_help()
        sys.exit(1)

    files: list[Path] = []
    for pattern in args.globs:
        matched = sorted(cwd.glob(pattern))
        if not matched:
            print(f"[warn] no files matched: {pattern}", file=sys.stderr)
        files.extend(matched)

    if not files:
        print("No files found. Exiting.", file=sys.stderr)
        sys.exit(1)

    run_single(files)


if __name__ == "__main__":
    main()
