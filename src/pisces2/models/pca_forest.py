"""PCA Forest: a random forest whose nodes split in a PCA-projected subspace.

At each node, a random subset of features is selected and PCA is fitted on the
samples reaching that node. Samples are projected into the k-dimensional PC
subspace, and the best axis-aligned threshold across all k PC axes is chosen by
weighted Gini impurity. The resulting splits are oblique in the original feature
space — each internal node splits along a direction of maximum local variance.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import pickle
from pathlib import Path
from typing import ClassVar, Dict, Optional, Union

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from pisces2 import constants
from pisces2.configuration.model_configuration import ModelConfig
from pisces2.models.cv_model import CVModel
from pisces2.utils import pad_or_truncate


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PCAForestConfig(ModelConfig):
    """Configuration for the PCA Forest model.

    Inherits ``num_classes``, ``x_length``, ``y_length`` from ``ModelConfig``.
    """

    # Feature extraction (mirrors RandomForestConfig)
    x_length: int = constants.MAX_INPUT_LEN // 2
    y_length: int = constants.MAX_INPUT_LEN // 2
    window: int = 39

    # Forest hyperparameters
    num_trees: int = 100
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    bootstrap: bool = True

    # PCA-specific parameters
    n_components: int = 3
    """Number of principal components retained at each node."""

    max_features: Union[int, float, str] = "sqrt"
    """Feature subset size per node.
    Accepts: an int, a float in (0, 1], or the strings ``"sqrt"`` / ``"log2"``.
    """

    # Approximate PCA (sklearn randomized SVD)
    use_approximate_pca: bool = True
    pca_n_iter: int = 4
    """Power-iteration rounds for the randomized SVD solver."""

    # Threshold search budget
    max_thresholds: int = 256
    """Maximum number of split-threshold candidates evaluated per PC axis."""

    # Parallelism
    n_jobs: int = -1

    # Output type
    returns_logits: bool = False

    # ------------------------------------------------------------------ #
    # Serialization                                                        #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, filepath: str | Path) -> None:
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "PCAForestConfig":
        return cls(**data)

    @classmethod
    def from_json(cls, filepath: str | Path) -> "PCAForestConfig":
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def make_model(self) -> "PCAForestModel":
        return PCAForestModel(config=self)


# ---------------------------------------------------------------------------
# Tree node
# ---------------------------------------------------------------------------

@dataclass
class _PCANode:
    """A node in a PCA decision tree.

    Leaf nodes have ``is_leaf=True`` and store ``class_probs``.
    Internal nodes store the PCA projection parameters and the split rule.
    """

    is_leaf: bool = False

    # Leaf-only
    class_probs: Optional[np.ndarray] = None   # shape (num_classes,)

    # Internal-node-only
    feature_indices: Optional[np.ndarray] = None   # shape (k_features,)
    pca_mean: Optional[np.ndarray] = None          # shape (k_features,)
    pca_components: Optional[np.ndarray] = None    # shape (n_components, k_features)
    split_pc: int = 0
    split_threshold: float = 0.0
    left: Optional["_PCANode"] = None    # projection <= threshold
    right: Optional["_PCANode"] = None   # projection >  threshold


# ---------------------------------------------------------------------------
# Single tree
# ---------------------------------------------------------------------------

class PCADecisionTree:
    """A single PCA-based decision tree.

    All randomness is supplied externally via a ``numpy.random.Generator``
    so that forests can manage reproducibility across trees.
    """

    def __init__(self, config: PCAForestConfig) -> None:
        self.config = config
        self.root: Optional[_PCANode] = None
        self.n_features_in_: int = 0
        self.n_classes_: int = 0

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        rng: np.random.Generator,
    ) -> "PCADecisionTree":
        """Build the tree.

        Args:
            X: ``(n_samples, n_features)`` float64 feature matrix.
            y: ``(n_samples,)`` integer class labels.
            sample_weight: ``(n_samples,)`` non-negative weights. Zero means masked.
            rng: numpy random generator for reproducible randomness.
        """
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = self.config.num_classes
        self.root = self._build_node(X, y, sample_weight, depth=0, rng=rng)
        return self

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.config.max_features
        if isinstance(mf, str):
            if mf == "sqrt":
                return max(1, int(np.sqrt(n_features)))
            elif mf == "log2":
                return max(1, int(np.log2(n_features)))
            else:
                raise ValueError(f"Unknown max_features string: {mf!r}")
        elif isinstance(mf, float):
            return max(1, int(mf * n_features))
        elif isinstance(mf, int):
            return max(1, min(mf, n_features))
        raise TypeError(f"max_features must be int, float, or str; got {type(mf)}")

    def _build_node(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> _PCANode:
        total_weight = sample_weight.sum()

        # Weighted class probability for this node (used for leaf probs)
        class_counts = np.zeros(self.n_classes_, dtype=np.float64)
        for c in range(self.n_classes_):
            class_counts[c] = sample_weight[y == c].sum()
        if total_weight < 1e-12:
            class_probs = np.ones(self.n_classes_, dtype=np.float64) / self.n_classes_
        else:
            class_probs = class_counts / total_weight

        # Stopping criteria
        max_depth_reached = (
            self.config.max_depth is not None and depth >= self.config.max_depth
        )
        too_few_samples = X.shape[0] < 2 * self.config.min_samples_leaf
        pure_node = (class_counts > 0).sum() <= 1

        if max_depth_reached or too_few_samples or pure_node:
            return _PCANode(is_leaf=True, class_probs=class_probs)

        split = self._best_split(X, y, sample_weight, rng)
        if split is None:
            return _PCANode(is_leaf=True, class_probs=class_probs)

        feat_idx, pca_mean, pca_comps, best_pc, best_thr, left_mask = split

        # Guard minimum leaf size (weight-based check already done inside
        # _find_best_threshold, but sample-count check is done here)
        if left_mask.sum() < self.config.min_samples_leaf or (
            (~left_mask).sum() < self.config.min_samples_leaf
        ):
            return _PCANode(is_leaf=True, class_probs=class_probs)

        node = _PCANode(
            is_leaf=False,
            feature_indices=feat_idx,
            pca_mean=pca_mean,
            pca_components=pca_comps,
            split_pc=best_pc,
            split_threshold=best_thr,
        )
        node.left = self._build_node(
            X[left_mask], y[left_mask], sample_weight[left_mask], depth + 1, rng
        )
        node.right = self._build_node(
            X[~left_mask], y[~left_mask], sample_weight[~left_mask], depth + 1, rng
        )
        return node

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        rng: np.random.Generator,
    ):
        """Find the best PCA-based split for this node.

        Returns a tuple ``(feature_indices, pca_mean, pca_components,
        best_pc, best_threshold, left_mask)`` or ``None`` if no valid
        split exists.
        """
        n_samples, n_features = X.shape
        k_features = self._resolve_max_features(n_features)
        n_components = min(self.config.n_components, k_features, n_samples - 1)

        if n_components < 1:
            return None

        # 1. Random feature subset
        feature_indices = rng.choice(n_features, size=k_features, replace=False)
        X_sub = X[:, feature_indices]   # (n_samples, k_features)

        # 2. PCA on this node's samples
        svd_solver = "randomized" if self.config.use_approximate_pca else "full"
        try:
            pca = PCA(
                n_components=n_components,
                svd_solver=svd_solver,
                iterated_power=self.config.pca_n_iter,
                random_state=int(rng.integers(0, 2**31)),
            )
            pca.fit(X_sub)
        except Exception:
            return None

        # 3. Project to PC space: (n_samples, n_components)
        Z = pca.transform(X_sub)

        # 4. Search each PC axis for the best threshold
        best_score = np.inf
        best_pc = -1
        best_threshold = 0.0
        best_left_mask = None

        for pc_idx in range(n_components):
            threshold, score, left_mask = self._find_best_threshold(
                Z[:, pc_idx], y, sample_weight
            )
            if threshold is not None and score < best_score:
                best_score = score
                best_pc = pc_idx
                best_threshold = threshold
                best_left_mask = left_mask

        if best_pc < 0:
            return None

        return (
            feature_indices,
            pca.mean_,          # shape (k_features,)
            pca.components_,    # shape (n_components, k_features)
            best_pc,
            best_threshold,
            best_left_mask,
        )

    def _find_best_threshold(
        self,
        z: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
    ):
        """Find the best split threshold on a single PC axis by weighted Gini.

        Uses a vectorized cumulative-sum approach: build the full class-weight
        cumsum once, then evaluate all candidate thresholds simultaneously with
        numpy array operations.

        Returns:
            ``(threshold, weighted_gini, left_mask)`` or ``(None, inf, None)``
            if no valid split exists.
        """
        n_samples = len(z)
        K = self.n_classes_

        # Sort by the projected value
        sort_idx = np.argsort(z, kind="stable")
        z_sorted = z[sort_idx]
        y_sorted = y[sort_idx]
        w_sorted = sample_weight[sort_idx]

        # Candidate split positions: indices where z value first changes.
        # A "break" at position bp means left child gets indices [0, bp)
        # and right child gets [bp, n_samples).
        unique_vals, first_occ = np.unique(z_sorted, return_index=True)
        if len(unique_vals) < 2:
            return None, np.inf, None

        # break_positions[i] = first index with value unique_vals[i+1]
        break_positions = first_occ[1:]   # shape (n_unique - 1,)

        # Subsample threshold candidates if too many
        if len(break_positions) > self.config.max_thresholds:
            chosen = np.round(
                np.linspace(0, len(break_positions) - 1, self.config.max_thresholds)
            ).astype(int)
            break_positions = break_positions[chosen]

        # Build class-weight matrix (n_samples, K): entry [i, c] = w[i] if y[i]==c else 0
        W_class = np.zeros((n_samples, K), dtype=np.float64)
        for c in range(K):
            mask_c = y_sorted == c
            W_class[mask_c, c] = w_sorted[mask_c]

        # Cumulative class weights from the left: shape (n_samples+1, K)
        cumW = np.zeros((n_samples + 1, K), dtype=np.float64)
        cumW[1:] = np.cumsum(W_class, axis=0)

        total_weight_per_class = cumW[-1]   # (K,)
        total_W = total_weight_per_class.sum()

        if total_W < 1e-12:
            return None, np.inf, None

        # Evaluate all candidates at once
        left_counts = cumW[break_positions]                          # (m, K)
        right_counts = total_weight_per_class[None, :] - left_counts  # (m, K)

        left_W = left_counts.sum(axis=1)    # (m,)
        right_W = right_counts.sum(axis=1)  # (m,)

        eps = 1e-12
        left_p = left_counts / (left_W[:, None] + eps)    # (m, K)
        right_p = right_counts / (right_W[:, None] + eps)  # (m, K)

        gini_left = 1.0 - (left_p ** 2).sum(axis=1)    # (m,)
        gini_right = 1.0 - (right_p ** 2).sum(axis=1)  # (m,)

        weighted_gini = (left_W * gini_left + right_W * gini_right) / total_W  # (m,)

        # Mask candidates that violate minimum leaf size (by weight)
        min_w = self.config.min_samples_leaf
        invalid = (left_W < min_w) | (right_W < min_w)
        weighted_gini[invalid] = np.inf

        best_idx = int(np.argmin(weighted_gini))
        if weighted_gini[best_idx] == np.inf:
            return None, np.inf, None

        bp = break_positions[best_idx]
        threshold = 0.5 * (z_sorted[bp - 1] + z_sorted[bp])

        # Map left membership back to original (unsorted) order
        left_mask_sorted = np.arange(n_samples) < bp
        left_mask = np.empty(n_samples, dtype=bool)
        left_mask[sort_idx] = left_mask_sorted

        return threshold, weighted_gini[best_idx], left_mask

    # ------------------------------------------------------------------ #
    # Prediction                                                           #
    # ------------------------------------------------------------------ #

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Uses a BFS queue to batch-route samples through the tree — all samples
        arriving at the same node at the same time are processed together,
        avoiding a Python-level loop per sample.

        Args:
            X: ``(n_samples, n_features)``
        Returns:
            ``(n_samples, n_classes)``
        """
        n_samples = X.shape[0]
        proba = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        # Queue of (node, sample_indices_in_X)
        queue = deque([(self.root, np.arange(n_samples))])

        while queue:
            node, indices = queue.popleft()

            if node.is_leaf:
                proba[indices] = node.class_probs
                continue

            X_sub = X[np.ix_(indices, node.feature_indices)]   # (|idx|, k_features)
            # Project: (|idx|, n_components) = (X_sub - mean) @ components.T
            Z = (X_sub - node.pca_mean) @ node.pca_components.T
            goes_left = Z[:, node.split_pc] <= node.split_threshold

            left_indices = indices[goes_left]
            right_indices = indices[~goes_left]

            if len(left_indices):
                queue.append((node.left, left_indices))
            if len(right_indices):
                queue.append((node.right, right_indices))

        return proba


# ---------------------------------------------------------------------------
# Forest ensemble
# ---------------------------------------------------------------------------

class PCARandomForest:
    """Ensemble of PCADecisionTrees with bootstrap bagging."""

    def __init__(self, config: PCAForestConfig) -> None:
        self.config = config
        self.trees: list[PCADecisionTree] = []
        self.n_classes_: int = 0
        self.n_features_in_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        random_state: Optional[int] = None,
    ) -> "PCARandomForest":
        """Fit all trees in the forest.

        Args:
            X: ``(n_samples, n_features)``
            y: ``(n_samples,)`` integer class labels
            sample_weight: ``(n_samples,)`` non-negative sample weights
            random_state: master seed for reproducibility
        """
        n_samples = X.shape[0]
        self.n_classes_ = self.config.num_classes
        self.n_features_in_ = X.shape[1]

        master_rng = np.random.default_rng(random_state)
        tree_seeds = master_rng.integers(0, 2**31, size=self.config.num_trees)

        def _fit_one(tree_seed: int) -> PCADecisionTree:
            rng = np.random.default_rng(int(tree_seed))
            if self.config.bootstrap:
                boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
                X_b = X[boot_idx]
                y_b = y[boot_idx]
                w_b = sample_weight[boot_idx]
            else:
                X_b, y_b, w_b = X, y, sample_weight

            tree = PCADecisionTree(config=self.config)
            tree.fit(X_b, y_b, w_b, rng=rng)
            return tree

        self.trees = Parallel(n_jobs=self.config.n_jobs, prefer="threads")(
            delayed(_fit_one)(seed) for seed in tree_seeds
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average class probabilities across all trees.

        Args:
            X: ``(n_samples, n_features)``
        Returns:
            ``(n_samples, n_classes)`` averaged probabilities
        """
        all_proba = np.stack(
            [tree.predict_proba(X) for tree in self.trees], axis=0
        )   # (n_trees, n_samples, n_classes)
        return all_proba.mean(axis=0)


# ---------------------------------------------------------------------------
# CVModel wrapper
# ---------------------------------------------------------------------------

class PCAForestModel(CVModel):
    """CVModel wrapper for PCARandomForest.

    Follows the same interface as ``RandomForest``: sliding-window feature
    extraction, pickle-based serialization, and no Keras dependency.
    """

    config_class: ClassVar = PCAForestConfig
    backend: ClassVar[str] = "pca_forest"

    def __init__(self, config: PCAForestConfig) -> None:
        super().__init__(config=config)
        self.config: PCAForestConfig
        self.forest: Optional[PCARandomForest] = None

    def returns_logits(self) -> bool:
        return False

    @property
    def is_trained(self) -> bool:
        return self.forest is not None

    # ------------------------------------------------------------------ #
    # Serialization                                                        #
    # ------------------------------------------------------------------ #

    def save_weights_to_directory(self, weights_dir: Path) -> None:
        if self.forest is None:
            return
        with open(weights_dir / "model.pkl", "wb") as f:
            pickle.dump(self.forest, f)

    def load_weights_from_directory(self, weights_dir: Path) -> None:
        pkl_path = weights_dir / "model.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                self.forest = pickle.load(f)

    # ------------------------------------------------------------------ #
    # CVModel interface properties                                         #
    # ------------------------------------------------------------------ #

    @property
    def label_name(self) -> str:
        return "psg"

    @property
    def input_name(self) -> str:
        return "input"

    @property
    def mask_name(self) -> str:
        return "sample_weights"

    @property
    def y_len(self) -> int:
        return self.config.y_length

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def train_with_callbacks(
        self,
        train_x,
        train_y,
        val_x,
        val_y,
        initial_lr,
        weight_decay,
        epochs,
        batch_size,
        callbacks,
        checkpoint_path,
        train_verbose=1,
        fit_seed=None,
    ):
        training_input = self.make_input(train_x, train_y)
        self.forest = PCARandomForest(config=self.config)
        self.forest.fit(
            X=training_input[self.input_name],
            y=training_input[self.label_name],
            sample_weight=training_input[self.mask_name],
            random_state=fit_seed,
        )

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #

    def infer(self, input_x: np.ndarray) -> np.ndarray:
        x_b = input_x.shape[0]
        x_2d = self._unbatch_x(input_x)

        pred = self.forest.predict_proba(x_2d)   # (n_samples, n_classes)
        pred_b = pred.reshape(x_b, self.y_len, -1)

        if self.config.window > 1:
            pred_b = pad_or_truncate(
                pred_b, target_length=self.config.y_length, axis=1, mode="sym"
            )
        return pred_b

    # ------------------------------------------------------------------ #
    # Feature extraction (mirrors RandomForest exactly)                   #
    # ------------------------------------------------------------------ #

    def _pad_x(self, input_x: np.ndarray) -> np.ndarray:
        return pad_or_truncate(
            input_x,
            target_length=self.config.x_length + self.config.window - 1,
            axis=1,
            mode="sym",
        )

    def _unbatch_x(self, x: np.ndarray) -> np.ndarray:
        x_pad = self._pad_x(x)
        x_rolling = np.lib.stride_tricks.sliding_window_view(
            x=x_pad, window_shape=self.config.window, axis=1
        )[:, :: self.config.x_length // self.config.y_length]
        x_b = x_rolling.shape[0]
        x_t = x_rolling.shape[1]
        return x_rolling.reshape(x_b * x_t, -1)

    def _unbatch_y(self, y: np.ndarray) -> np.ndarray:
        return y.reshape(-1)

    def make_input(self, x, y) -> Dict[str, np.ndarray]:
        x_2d = self._unbatch_x(x)
        y_1d = self._unbatch_y(y)
        mask = np.where(y_1d < 0, 0.0, 1.0)
        y_1d = np.where(y_1d < 0, 0, y_1d).astype(int)
        return {
            self.input_name: x_2d,
            self.label_name: y_1d,
            self.mask_name: mask,
        }

    def _build_model(self, input_shape):
        # Not a Keras model; no-op to satisfy CVModel interface.
        pass
