"""
feature_cache_plot.py

Plot spectrogram (or per-feature lines) + 4-stage PSG hypnogram for each
cached .npz feature file that matches the supplied glob patterns.

Usage:
    python feature_cache_plot.py "feature_cache/nufft/32.0Hz/walch_*.npz"
    python feature_cache_plot.py "feature_cache/nufft/32.0Hz/walch_*.npz" \
                                 "feature_cache/nufft/32.0Hz/Somerset_*.npz"

Output:
    feature_cache/plots/<relative-path-from-feature_cache>/<stem>.png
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
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot feature cache files (spectrogram + PSG hypnogram)."
    )
    parser.add_argument(
        "globs",
        nargs="+",
        metavar="GLOB",
        help="Glob pattern(s) matching .npz feature cache files.",
    )
    args = parser.parse_args()

    # Resolve globs relative to cwd
    cwd = Path.cwd()
    cache_root = cwd / "feature_cache"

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
        # Build output path: feature_cache/plots/<rel-from-feature_cache>/stem.png
        try:
            rel = cache_path.relative_to(cache_root)
        except ValueError:
            # File is outside feature_cache/ – use just the filename
            rel = cache_path.name

        out_path = cache_root / "plots" / rel
        print(f"Processing {cache_path.name} …")
        try:
            plot_bundle(cache_path, out_path)
        except Exception as exc:
            print(f"  [error] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
