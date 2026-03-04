"""Progressive model analysis visualizations for PCAForestModel.

Generates two types of plots after each LOO fold:
  1. Tree structure diagrams (SVG via graphviz, or text fallback)
  2. PCA component visualizations (heatmap or 1D line, depending on feature count)

All output goes to <experiment_dir>/model_analysis/.
An aggregate stability plot is updated after every fold.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt

import pisces2.plotting as plotting
from pisces2.models.model_analyzer import ModelAnalyzer

logger = logging.getLogger(__name__)

# Map n_classes → short class label strings for tree leaf annotations
_CLASS_LABELS: dict[int, list[str]] = {
    2: ["W", "S"],
    3: ["W", "N", "R"],
    4: ["W", "L", "D", "R"],
    5: ["W", "N1", "N2", "N3", "R"],
}


class PCAForestAnalyzer(ModelAnalyzer):
    """Progressive analysis visualizations for a trained PCAForestModel.

    Called once per LOO fold (via CrossValidationScorer) with the trained model.
    Saves per-fold and aggregate plots to <output_dir>/model_analysis/.

    Output structure::

        model_analysis/
        ├── fold_000/
        │   ├── trees.svg            # or trees.txt if graphviz unavailable
        │   └── pca_components.png
        ├── fold_001/
        │   └── ...
        └── pca_components_aggregate.png   (updated after each fold)
    """

    #: Number of trees to sample for visualization per fold
    N_SAMPLE_TREES: int = 3
    #: Maximum tree depth to render (deeper nodes shown as "...")
    MAX_DISPLAY_DEPTH: int = 5
    #: Feature-count threshold: >= this → 2D spectrogram heatmap; < this → 1D lines
    SPECTROGRAM_THRESHOLD: int = 4

    def __init__(
        self,
        output_dir: Path,
        n_features_per_step: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
    ):
        """
        Args:
            output_dir: Experiment root. Plots go to output_dir/model_analysis/.
            n_features_per_step: Raw feature count per time step. If None,
                inferred at analysis time from forest.n_features_in_ // window.
            feature_names: Human-readable labels for each feature dimension.
                Defaults to ["F0", "F1", ...] when not provided.
        """
        super().__init__(output_dir)
        self.n_features_per_step = n_features_per_step
        self.feature_names = feature_names

        # Accumulates (fold_label, pc1_2d_array) for the aggregate stability plot
        self._fold_pc1_snapshots: list[tuple[str, np.ndarray]] = []

        self._graphviz_available = self._check_graphviz()

    # ---------------------------------------------------------------------- #
    # Public interface                                                         #
    # ---------------------------------------------------------------------- #

    def analyze_fold(self, model, fold_index: int, fold_label: str = "") -> None:
        """Run all analyses for one completed LOO fold.

        Args:
            model: Trained PCAForestModel instance.
            fold_index: Zero-based fold counter (used for directory naming).
            fold_label: Human-readable label, typically the test subject ID.
        """
        # Import here to avoid circular imports at module load time
        from pisces2.models.pca_forest import PCAForestModel

        if not isinstance(model, PCAForestModel) or model.forest is None:
            logger.warning(
                "PCAForestAnalyzer.analyze_fold: model is not a trained "
                "PCAForestModel; skipping."
            )
            return

        fold_dir = self.analysis_dir / f"fold_{fold_index:03d}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        forest = model.forest
        trees = forest.trees
        n_features_in = forest.n_features_in_
        n_classes = forest.n_classes_
        window = model.config.window

        # Infer n_features_per_step if not supplied at construction
        n_fps = self.n_features_per_step
        if n_fps is None:
            if window > 0 and n_features_in % window == 0:
                n_fps = n_features_in // window
            else:
                n_fps = 1

        class_labels = _CLASS_LABELS.get(
            n_classes, [str(c) for c in range(n_classes)]
        )
        sample_indices = self._sample_tree_indices(len(trees))
        sampled_trees = [trees[i] for i in sample_indices]
        label = fold_label or f"fold_{fold_index:03d}"

        self._save_tree_diagram(sampled_trees, sample_indices, class_labels, fold_dir)
        self._save_pca_components(
            sampled_trees, sample_indices, n_features_in, n_fps, window, fold_dir, label
        )
        self._update_aggregate_plot(trees[0], n_features_in, n_fps, window, label)

    # ---------------------------------------------------------------------- #
    # Private helpers                                                          #
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _check_graphviz() -> bool:
        try:
            import graphviz
            # Also verify the system binary is callable
            graphviz.version()
            return True
        except Exception:
            logger.warning(
                "graphviz not available (install with: pip install graphviz && "
                "apt/brew install graphviz). Tree diagrams will be saved as "
                "text summaries instead."
            )
            return False

    def _sample_tree_indices(self, n_trees: int) -> list[int]:
        """Return N_SAMPLE_TREES evenly-spaced indices across the tree list."""
        if n_trees <= self.N_SAMPLE_TREES:
            return list(range(n_trees))
        step = n_trees / self.N_SAMPLE_TREES
        return [int(i * step) for i in range(self.N_SAMPLE_TREES)]

    def _project_component_to_full_space(
        self,
        node,
        pc_index: int,
        n_features_in: int,
        n_fps: int,
        window: int,
    ) -> np.ndarray:
        """Project one PC from a node back to the full (window, n_fps) space.

        Non-selected features are zero, so the heatmap shows *where* in the
        (time_window × feature_dim) space this split pays attention.

        Returns array of shape (window, n_fps).
        """
        full_vec = np.zeros(n_features_in, dtype=np.float64)
        if node.pca_components is not None and node.feature_indices is not None:
            n_avail = node.pca_components.shape[0]
            if pc_index < n_avail:
                full_vec[node.feature_indices] = node.pca_components[pc_index]
        return full_vec.reshape(window, n_fps)

    # ------------------------------------------------------------------ #
    # Tree diagrams                                                        #
    # ------------------------------------------------------------------ #

    def _save_tree_diagram(
        self,
        trees: list,
        tree_indices: list[int],
        class_labels: list[str],
        fold_dir: Path,
    ) -> None:
        if self._graphviz_available:
            self._save_tree_diagram_graphviz(trees, tree_indices, class_labels, fold_dir)
        else:
            self._save_tree_diagram_text(trees, tree_indices, class_labels, fold_dir)

    def _save_tree_diagram_graphviz(
        self,
        trees: list,
        tree_indices: list[int],
        class_labels: list[str],
        fold_dir: Path,
    ) -> None:
        import graphviz

        dot = graphviz.Digraph(
            name="pca_trees",
            graph_attr={
                "rankdir": "TB",
                "fontname": "Helvetica",
                "splines": "ortho",
                "nodesep": "0.3",
                "ranksep": "0.4",
            },
            node_attr={
                "shape": "box",
                "style": "rounded,filled",
                "fontname": "Helvetica",
                "fontsize": "10",
            },
            edge_attr={"fontname": "Helvetica", "fontsize": "9"},
        )

        for tree_pos, (tree, tree_idx) in enumerate(zip(trees, tree_indices)):
            prefix = f"t{tree_pos}_"
            with dot.subgraph(name=f"cluster_{tree_pos}") as sub:
                sub.attr(label=f"Tree {tree_idx}", style="dashed", color="gray50")
                self._add_node_to_graph(
                    graph=sub,
                    node=tree.root,
                    node_id=f"{prefix}root",
                    depth=0,
                    prefix=prefix,
                    class_labels=class_labels,
                )

        out_path = fold_dir / "trees"
        dot.render(filename=str(out_path), format="svg", cleanup=True)
        print(f"Saved tree diagram: {out_path}.svg")

    def _add_node_to_graph(
        self,
        graph,
        node,
        node_id: str,
        depth: int,
        prefix: str,
        class_labels: list[str],
    ) -> None:
        """Recursively add a _PCANode and its children to the graphviz graph.

        Node attributes confirmed from pca_forest.py:
          node.is_leaf, node.split_pc, node.split_threshold,
          node.feature_indices, node.class_probs, node.left, node.right
        """
        if node is None:
            return

        if node.is_leaf:
            if node.class_probs is not None:
                probs_str = " ".join(
                    f"{lbl}:{p:.0%}"
                    for lbl, p in zip(class_labels, node.class_probs)
                )
            else:
                probs_str = "unknown"
            graph.node(node_id, label=f"LEAF\n{probs_str}", fillcolor="#d4edda")
            return

        n_feat = (
            len(node.feature_indices) if node.feature_indices is not None else "?"
        )
        label = f"PC{node.split_pc + 1} ≤ {node.split_threshold:.3f}\nn_feat={n_feat}"
        graph.node(node_id, label=label, fillcolor="#cce5ff")

        if depth >= self.MAX_DISPLAY_DEPTH:
            trunc_id = f"{node_id}_trunc"
            graph.node(trunc_id, label="...", fillcolor="#f8f9fa")
            graph.edge(node_id, trunc_id)
            return

        if node.left is not None:
            left_id = f"{node_id}_L"
            graph.edge(node_id, left_id, label="≤")
            self._add_node_to_graph(graph, node.left, left_id, depth + 1, prefix, class_labels)

        if node.right is not None:
            right_id = f"{node_id}_R"
            graph.edge(node_id, right_id, label=">")
            self._add_node_to_graph(graph, node.right, right_id, depth + 1, prefix, class_labels)

    def _save_tree_diagram_text(
        self,
        trees: list,
        tree_indices: list[int],
        class_labels: list[str],
        fold_dir: Path,
    ) -> None:
        lines = []
        for tree, tree_idx in zip(trees, tree_indices):
            lines.append(f"\n=== Tree {tree_idx} ===")
            lines.extend(self._tree_to_text(tree.root, depth=0, class_labels=class_labels))
        out_path = fold_dir / "trees.txt"
        out_path.write_text("\n".join(lines))
        print(f"Saved tree text summary: {out_path}")

    def _tree_to_text(self, node, depth: int, class_labels: list[str]) -> list[str]:
        if node is None:
            return []
        indent = "  " * depth
        if node.is_leaf:
            if node.class_probs is not None:
                probs_str = " ".join(
                    f"{lbl}:{p:.0%}" for lbl, p in zip(class_labels, node.class_probs)
                )
            else:
                probs_str = "unknown"
            return [f"{indent}LEAF: {probs_str}"]
        if depth >= self.MAX_DISPLAY_DEPTH:
            return [f"{indent}..."]
        n_feat = len(node.feature_indices) if node.feature_indices is not None else "?"
        lines = [f"{indent}PC{node.split_pc + 1} <= {node.split_threshold:.3f}  (n_feat={n_feat})"]
        lines.extend(self._tree_to_text(node.left, depth + 1, class_labels))
        lines.extend(self._tree_to_text(node.right, depth + 1, class_labels))
        return lines

    # ------------------------------------------------------------------ #
    # PCA component visualizations                                         #
    # ------------------------------------------------------------------ #

    def _save_pca_components(
        self,
        trees: list,
        tree_indices: list[int],
        n_features_in: int,
        n_fps: int,
        window: int,
        fold_dir: Path,
        fold_label: str,
    ) -> None:
        """Save a grid of PCA component plots for the root nodes of sampled trees.

        Layout: rows = sampled trees, cols = PC components.
        Spectrogram mode (n_fps >= SPECTROGRAM_THRESHOLD): 2D RdBu heatmap.
        Line mode (n_fps < SPECTROGRAM_THRESHOLD): overlaid 1D lines per feature dim.
        """
        # Determine how many PC columns to show from the root nodes
        n_cols_list = []
        for tree in trees:
            root = tree.root
            if not root.is_leaf and root.pca_components is not None:
                n_cols_list.append(root.pca_components.shape[0])
        if not n_cols_list:
            logger.warning("No internal root nodes found; skipping pca_components plot.")
            return

        n_cols = max(n_cols_list)
        n_rows = len(trees)
        spectrogram_mode = n_fps >= self.SPECTROGRAM_THRESHOLD
        feat_names = self.feature_names or [f"F{i}" for i in range(n_fps)]

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(4 * n_cols, 3 * n_rows),
            squeeze=False,
        )

        for row_idx, (tree, tree_idx) in enumerate(zip(trees, tree_indices)):
            root = tree.root
            for col_idx in range(n_cols):
                ax = axes[row_idx, col_idx]

                if root.is_leaf or root.pca_components is None:
                    ax.set_visible(False)
                    continue

                if col_idx >= root.pca_components.shape[0]:
                    ax.set_visible(False)
                    continue

                component_2d = self._project_component_to_full_space(
                    root, col_idx, n_features_in, n_fps, window
                )  # shape (window, n_fps)

                if spectrogram_mode:
                    vmax = float(np.abs(component_2d).max())
                    vmax = vmax if vmax > 1e-12 else 1.0
                    im = ax.imshow(
                        component_2d.T,
                        aspect="auto",
                        origin="lower",
                        cmap="RdBu",
                        vmin=-vmax,
                        vmax=vmax,
                    )
                    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
                    ax.set_xlabel("Window (time steps)", fontsize=9)
                    ax.set_ylabel("Feature dim", fontsize=9)
                    if n_fps <= 10:
                        ax.set_yticks(range(n_fps))
                        ax.set_yticklabels(feat_names[:n_fps], fontsize=8)
                else:
                    time_steps = np.arange(window)
                    for feat_dim in range(n_fps):
                        name = feat_names[feat_dim] if feat_dim < len(feat_names) else f"F{feat_dim}"
                        ax.plot(time_steps, component_2d[:, feat_dim], label=name)
                    ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
                    ax.set_xlabel("Window (time steps)", fontsize=9)
                    ax.set_ylabel("Component weight", fontsize=9)
                    ax.legend(fontsize=7)

                ax.set_title(f"Tree {tree_idx} | PC{col_idx + 1}", fontsize=9)
                plotting.make_plot_pretty(ax, fontsize_labels=9, fontsize_ticks=8)

        fig.suptitle(
            f"PCA Root Node Components — {fold_label}",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        out_path = fold_dir / "pca_components.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved PCA components plot: {out_path}")

    def _update_aggregate_plot(
        self,
        tree0,
        n_features_in: int,
        n_fps: int,
        window: int,
        fold_label: str,
    ) -> None:
        """Update the aggregate PC1 stability plot after each fold.

        Shows PC1 from tree[0]'s root node as a row per fold, so you can
        visually inspect component stability as the training set changes.
        """
        root = tree0.root
        if root.is_leaf or root.pca_components is None:
            logger.warning(
                "Tree 0 root is a leaf or has no PCA components; "
                "skipping aggregate update."
            )
            return

        component_2d = self._project_component_to_full_space(
            root, 0, n_features_in, n_fps, window
        )  # shape (window, n_fps)
        self._fold_pc1_snapshots.append((fold_label, component_2d))

        n_folds = len(self._fold_pc1_snapshots)
        spectrogram_mode = n_fps >= self.SPECTROGRAM_THRESHOLD

        if spectrogram_mode:
            # Stack fold snapshots as rows: shape (n_folds, window * n_fps)
            stack = np.array(
                [snap.reshape(-1) for _, snap in self._fold_pc1_snapshots]
            )
            vmax = float(np.abs(stack).max())
            vmax = vmax if vmax > 1e-12 else 1.0

            fig_width = min(max(10, window // 5), 20)
            fig, ax = plt.subplots(figsize=(fig_width, max(3, n_folds * 0.5 + 1)))
            im = ax.imshow(
                stack,
                aspect="auto",
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                origin="upper",
            )
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            ax.set_yticks(range(n_folds))
            ax.set_yticklabels(
                [lbl for lbl, _ in self._fold_pc1_snapshots], fontsize=8
            )
            ax.set_xlabel("Flattened feature index (time × feature dim)")
            ax.set_ylabel("Fold")
            ax.set_title("PC1 Stability Across Folds (Tree 0 Root)")
        else:
            fig, ax = plt.subplots(figsize=(10, 4))
            time_steps = np.arange(window)
            cmap_fn = plt.get_cmap("viridis")
            for fold_idx, (lbl, snap) in enumerate(self._fold_pc1_snapshots):
                line = snap.mean(axis=1) if n_fps > 1 else snap[:, 0]
                color = cmap_fn(fold_idx / max(n_folds - 1, 1))
                ax.plot(time_steps, line, label=lbl, color=color, alpha=0.8)
            ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
            ax.set_xlabel("Window (time steps)")
            ax.set_ylabel("PC1 weight (mean over feature dims)")
            ax.set_title("PC1 Stability Across Folds (Tree 0 Root)")
            if n_folds <= 20:
                ax.legend(fontsize=7, loc="upper right")

        plotting.make_plot_pretty(ax)
        fig.tight_layout()
        out_path = self.analysis_dir / "pca_components_aggregate.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Updated aggregate stability plot: {out_path}")
