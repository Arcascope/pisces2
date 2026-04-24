"""
feature_cache_plot.py

Plot spectrogram (or per-feature lines) + 4-stage PSG hypnogram for each
cached .npz feature file that matches the supplied glob patterns.

Usage:
    python feature_cache_plot.py "feature_cache/nufft/32.0Hz/walch_*.npz"
    python feature_cache_plot.py "feature_cache/nufft/32.0Hz/walch_*.npz" \
                                 "feature_cache/nufft/32.0Hz/Somerset_*.npz"

    # Diff mode – compare two feature sets matched by stem:
    python feature_cache_plot.py -d "feature_cache/nufft/*" "feature_cache/spectrogram/*"

Output:
    feature_cache/plots/<relative-path-from-feature_cache>/<stem>.png
    feature_cache/plots/diff/<stem_a>_vs_<stem_b>/<stem>.png  (diff mode)
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Stage display helpers  (mirrors live_plotting.py debug_plot style)
# ---------------------------------------------------------------------------

# Raw y values present in cached bundles before any stage remapping.
# 0=Wake, 1=N1, 2=N2, 3=N3/Deep, 4=N4/Deep, 5=REM
_STAGE_LABEL = {
    0: "Wake",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "N4",
    5: "REM",
    -2: "Masked",
}
_STAGE_COLOR = {
    0: "orange",
    1: "lightblue",
    2: "cornflowerblue",
    3: "steelblue",
    4: "steelblue",
    5: "mediumpurple",
    -2: "lightgray",
}
_STAGE_HEIGHT = {
    0: 1.2,   # Wake – tallest
    1: 0.80,  # N1 / Light
    2: 0.80,  # N2 / Light
    3: 0.55,  # N3 / Deep
    4: 0.55,  # N4 / Deep
    5: 0.40,  # REM – shortest
    -2: 0.20,
}


def _plot_hypnogram(ax, y: np.ndarray) -> None:
    """Plot 4-stage-style PSG hypnogram as coloured boxes with varying heights."""
    time_indices = np.arange(len(y))
    legend_added: set = set()

    for stage_val, label in _STAGE_LABEL.items():
        indices = np.where(y == stage_val)[0]
        if len(indices) == 0:
            continue
        color = _STAGE_COLOR[stage_val]
        height = _STAGE_HEIGHT[stage_val]
        gaps = np.where(np.diff(indices) > 1)[0]
        blocks = np.split(indices, gaps + 1)
        for block in blocks:
            lbl = label if label not in legend_added else None
            if lbl:
                legend_added.add(label)
            ax.axvspan(
                xmin=time_indices[block[0]],
                xmax=time_indices[block[-1]],
                ymin=0,
                ymax=height / 1.5,
                color=color,
                label=lbl,
                alpha=0.8,
            )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("PSG Stage")
    ax.legend(loc="upper right", fontsize=7, ncol=3)


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def plot_bundle(cache_path: Path, out_path: Path) -> None:
    """Load a single .npz bundle and save the diagnostic plot."""
    from pisces2.model_io import ModelIOBundle

    bundle = ModelIOBundle.from_npz(cache_path)
    n_subjects = bundle.X.shape[0]

    for subj_idx in range(n_subjects):
        features = bundle.X[subj_idx]   # (T, F)
        y = bundle.y[subj_idx]           # (T,)
        subject_id = bundle.subject_ids[subj_idx] if bundle.subject_ids is not None else str(subj_idx)
        dataset = bundle.datasets[subj_idx] if bundle.datasets is not None else ""

        T, F = features.shape
        time_indices = np.arange(T)

        is_spectrogram = F >= 5
        if is_spectrogram:
            # Row 0: spectrogram via imshow, Row 1: PSG
            n_rows = 2
            height_ratios = [3, 1]
        else:
            # One row per feature, then PSG
            n_rows = F + 1
            height_ratios = [1] * F + [1]

        fig, axes = plt.subplots(
            n_rows, 1,
            figsize=(18, 2.5 * n_rows),
            sharex=True,
            gridspec_kw={"height_ratios": height_ratios},
        )
        if n_rows == 1:
            axes = [axes]

        title = f"{dataset}  |  {subject_id}  |  {cache_path.name}"
        fig.suptitle(title, fontsize=10)

        if is_spectrogram:
            spec = features.T.copy()  # (F, T)
            spec -= spec.min()
            spec_max = spec.max()
            if spec_max > 0:
                spec /= spec_max
            spec += 1e-8
            log_spec = 10 * np.log10(10 * spec)
            axes[0].imshow(
                log_spec,
                aspect="auto",
                origin="lower",
                interpolation="none",
                extent=[0, T, 0, F],
            )
            axes[0].set_ylabel("Frequency Bin")
            axes[0].set_title("Spectrogram (log power)")
            psg_ax = axes[1]
        else:
            feature_names = [
                "Frequency Sum", "Heart Rate", "HR STD",
                "Breathing Rate", "BR STD",
            ]
            feature_colors = ["black", "red", "blue", "orange", "purple"]
            for f in range(F):
                name = feature_names[f] if f < len(feature_names) else f"Feature {f}"
                color = feature_colors[f] if f < len(feature_colors) else "gray"
                axes[f].plot(time_indices, features[:, f], color=color, linewidth=0.8)
                axes[f].set_ylabel(name, fontsize=8)
            psg_ax = axes[F]

        _plot_hypnogram(psg_ax, y)
        psg_ax.set_xlabel("Time step (epochs)")

        fig.tight_layout()

        # Determine save path
        if n_subjects > 1:
            stem = f"{out_path.stem}_{subj_idx}"
            save_path = out_path.with_name(stem + ".png")
        else:
            save_path = out_path.with_suffix(".png")

        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"  saved → {save_path}")


# ---------------------------------------------------------------------------
# Diff plot
# ---------------------------------------------------------------------------

def _to_log_power(features: np.ndarray) -> np.ndarray:
    """Convert (T, F) feature array to log-power (F, T), normalised per-array."""
    spec = features.T.copy()  # (F, T)
    spec = np.clip(spec, 0, None)
    spec_max = spec.max()
    if spec_max > 0:
        spec /= spec_max
    spec += 1e-8
    return 10 * np.log10(10 * spec)  # (F, T)


def _plot_spectrogram_row(ax, features: np.ndarray, title: str) -> np.ndarray:
    """Render a (T, F) array as a log-power spectrogram on ax.
    Returns the (F, T) log-power array used for plotting."""
    T, F = features.shape
    log_spec = _to_log_power(features)
    ax.imshow(
        log_spec,
        aspect="auto",
        origin="lower",
        interpolation="none",
        extent=[0, T, 0, F],
    )
    ax.set_ylabel("Freq Bin")
    ax.set_title(title, fontsize=9)
    return log_spec


def _plot_diff_row(ax, log_a: np.ndarray, log_b: np.ndarray, title: str) -> None:
    """Render the difference of two (F, T) log-power arrays as a diverging imshow."""
    diff = log_a - log_b
    T = diff.shape[1]
    F = diff.shape[0]
    vmax = np.nanmax(np.abs(diff))
    ax.imshow(
        diff,
        aspect="auto",
        origin="lower",
        interpolation="none",
        extent=[0, T, 0, F],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_ylabel("Freq Bin")
    ax.set_title(title, fontsize=9)


def plot_diff(path_a: Path, path_b: Path, out_dir: Path) -> None:
    """Load two bundles matched by stem, plot diff for each common subject."""
    from pisces2.model_io import ModelIOBundle

    bundle_a = ModelIOBundle.from_npz(path_a)
    bundle_b = ModelIOBundle.from_npz(path_b)

    n_a = bundle_a.X.shape[0]
    n_b = bundle_b.X.shape[0]
    if n_a != n_b:
        print(
            f"  [warn] subject count mismatch: {path_a.name} has {n_a}, "
            f"{path_b.name} has {n_b}. Using min.",
            file=sys.stderr,
        )
    n_subjects = min(n_a, n_b)

    label_a = path_a.parent.name  # e.g. "nufft"
    label_b = path_b.parent.name  # e.g. "spectrogram"

    for subj_idx in range(n_subjects):
        feat_a = bundle_a.X[subj_idx]   # (T, F)
        feat_b = bundle_b.X[subj_idx]   # (T, F)
        y = bundle_a.y[subj_idx]

        subject_id = (
            bundle_a.subject_ids[subj_idx]
            if bundle_a.subject_ids is not None
            else str(subj_idx)
        )
        dataset = bundle_a.datasets[subj_idx] if bundle_a.datasets is not None else ""

        if feat_a.shape != feat_b.shape:
            T_max = max(feat_a.shape[0], feat_b.shape[0])
            F = feat_a.shape[1]  # already verified freq axes match
            print(
                f"  [info] time mismatch for {subject_id}: "
                f"{feat_a.shape} vs {feat_b.shape} — padding shorter to T={T_max}",
            )
            if feat_a.shape[0] < T_max:
                pad = np.zeros((T_max - feat_a.shape[0], F), dtype=feat_a.dtype)
                feat_a = np.concatenate([feat_a, pad], axis=0)
            if feat_b.shape[0] < T_max:
                pad = np.zeros((T_max - feat_b.shape[0], F), dtype=feat_b.dtype)
                feat_b = np.concatenate([feat_b, pad], axis=0)
            if y.shape[0] < T_max:
                y_pad = np.full(T_max - y.shape[0], -2, dtype=y.dtype)
                y = np.concatenate([y, y_pad])

        height_ratios = [3, 2, 3, 1]
        fig, axes = plt.subplots(
            4, 1,
            figsize=(18, 3 * 4),
            sharex=True,
            gridspec_kw={"height_ratios": height_ratios},
        )

        title = f"{dataset}  |  {subject_id}  |  {label_a} vs {label_b}"
        fig.suptitle(title, fontsize=10)

        log_a = _plot_spectrogram_row(axes[0], feat_a, f"{label_a}  (first)")
        log_b = _plot_spectrogram_row(axes[2], feat_b, f"{label_b}  (second)")
        _plot_diff_row(axes[1], log_a, log_b, f"log-power diff: {label_a} − {label_b}")
        _plot_hypnogram(axes[3], y)
        axes[3].set_xlabel("Time step (epochs)")

        fig.tight_layout()

        stem = path_a.stem
        if n_subjects > 1:
            stem = f"{stem}_{subj_idx}"
        save_path = out_dir / f"{stem}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"  saved → {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot feature cache files (spectrogram + PSG hypnogram)."
    )
    parser.add_argument(
        "globs",
        nargs="*",
        metavar="GLOB",
        help="Glob pattern(s) matching .npz feature cache files.",
    )
    parser.add_argument(
        "-d", "--diff",
        nargs=2,
        metavar=("GLOB_A", "GLOB_B"),
        help=(
            "Diff mode: provide exactly two glob patterns. Files are matched "
            "by stem and a difference plot is produced for each pair."
        ),
    )
    args = parser.parse_args()

    cwd = Path.cwd()
    cache_root = cwd / "feature_cache"

    # ---- diff mode ----
    if args.diff:
        glob_a, glob_b = args.diff
        files_a = {p.stem: p for p in sorted(cwd.glob(glob_a))}
        files_b = {p.stem: p for p in sorted(cwd.glob(glob_b))}

        if not files_a:
            print(f"[error] no files matched first glob: {glob_a}", file=sys.stderr)
            sys.exit(1)
        if not files_b:
            print(f"[error] no files matched second glob: {glob_b}", file=sys.stderr)
            sys.exit(1)

        common_stems = sorted(set(files_a) & set(files_b))
        if not common_stems:
            print(
                "[error] no overlapping stems between the two globs.",
                file=sys.stderr,
            )
            sys.exit(1)

        # Output dir: feature_cache/plots/diff/<labelA>_vs_<labelB>/
        label_a = Path(glob_a).parts[1] if len(Path(glob_a).parts) > 1 else "a"
        label_b = Path(glob_b).parts[1] if len(Path(glob_b).parts) > 1 else "b"
        # Derive a readable label from the glob path
        path_a_sample = next(iter(files_a.values()))
        path_b_sample = next(iter(files_b.values()))
        try:
            label_a = path_a_sample.relative_to(cache_root).parts[0]
        except ValueError:
            label_a = path_a_sample.parent.name
        try:
            label_b = path_b_sample.relative_to(cache_root).parts[0]
        except ValueError:
            label_b = path_b_sample.parent.name

        out_dir = cache_root / "plots" / "diff" / f"{label_a}_vs_{label_b}"
        print(f"Diff mode: {len(common_stems)} matched stem(s). Output → {out_dir}")

        only_a = set(files_a) - set(files_b)
        only_b = set(files_b) - set(files_a)
        if only_a:
            print(f"  [info] {len(only_a)} stem(s) only in first glob (skipped)")
        if only_b:
            print(f"  [info] {len(only_b)} stem(s) only in second glob (skipped)")

        for stem in common_stems:
            print(f"Processing {stem} …")
            try:
                plot_diff(files_a[stem], files_b[stem], out_dir)
            except Exception as exc:
                print(f"  [error] {exc}", file=sys.stderr)
        return

    # ---- normal mode ----
    if not args.globs:
        parser.print_help()
        sys.exit(1)

    all_files: list[Path] = []
    for pattern in args.globs:
        matched = sorted(cwd.glob(pattern))
        if not matched:
            print(f"[warn] no files matched: {pattern}", file=sys.stderr)
        all_files.extend(matched)

    if not all_files:
        print("No files found. Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(all_files)} file(s).")

    for cache_path in all_files:
        try:
            rel = cache_path.relative_to(cache_root)
        except ValueError:
            rel = cache_path.name

        out_path = cache_root / "plots" / rel
        print(f"Processing {cache_path.name} …")
        try:
            plot_bundle(cache_path, out_path)
        except Exception as exc:
            print(f"  [error] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
