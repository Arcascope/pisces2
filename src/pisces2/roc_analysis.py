"""ROC curve computation and aggregation for cross-validation experiments."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, List

import sklearn
import numpy as np
from pisces2.utils import StoreDictKeyPair
import scipy


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-a",
        dest="tags",  # The name of the attribute in the returned Namespace
        action=StoreDictKeyPair,
        nargs=2,  # Tells argparse to expect exactly 2 arguments
        metavar=("KEY", "VALUE"),
        help="Add a tag and its value",
    )

    return parser.parse_args()


@dataclass
class ROCResult:
    """Per-subject one-vs-rest ROC curve data (FPR, TPR, thresholds, and AUROC)."""

    unique_id: str
    test_id: str
    test_data_set: str
    train_data_set: str
    legend_key: str
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auroc: float

    @staticmethod
    def from_predictions_ovr(
        y_true,
        y_proba,
        class_idx: int,
        unique_id: str,
        test_id: str,
        test_data_set: str,
        train_data_set: str,
        legend_key: str,
    ) -> "ROCResult":
        """Compute 1-vs-rest ROC curve for a single class."""
        y_true_flat = np.asarray(y_true).flatten()
        mask = y_true_flat >= 0  # exclude masked (-1) values
        y_true_filtered = y_true_flat[mask]

        n_classes = y_proba.shape[-1]
        y_score = y_proba.reshape(-1, n_classes)[mask, class_idx]

        y_true_ovr = (y_true_filtered == class_idx).astype(int)
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(
            y_true=y_true_ovr,
            y_score=y_score,
            pos_label=1,
        )
        auroc = float(scipy.integrate.trapezoid(y=tpr, x=fpr))

        return ROCResult(
            unique_id=unique_id,
            test_id=test_id,
            test_data_set=test_data_set,
            train_data_set=train_data_set,
            legend_key=legend_key,
            fpr=fpr,
            tpr=tpr,
            thresholds=thresholds,
            auroc=auroc,
        )

    @staticmethod
    def from_predictions(
        y_true,
        y_proba,
        unique_id: str,
        test_id: str,
        test_data_set: str,
        train_data_set: str,
        legend_key: str,
        wake_class: int = 0,
    ) -> "ROCResult":
        y_score_select = y_true >= wake_class
        y_score = y_true[y_score_select]
        y_pred_score = y_proba[y_score_select]

        sleep_proba = 1 - y_pred_score[..., wake_class]
        y_score_flat = y_score.flatten()
        sleep_proba_flat = sleep_proba.flatten()
        # note: pos_label = always 1, here!!
        # since y_true = (... != wake_class) so you get 1/True for sleep
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(
            y_true=(y_score_flat != wake_class).astype(int),
            y_score=sleep_proba_flat,
            pos_label=1,
        )

        return ROCResult(
            unique_id=unique_id,
            test_id=test_id,
            test_data_set=test_data_set,
            train_data_set=train_data_set,
            legend_key=legend_key,
            fpr=fpr,
            tpr=tpr,
            thresholds=thresholds,
            auroc=scipy.integrate.trapezoid(x=fpr, y=tpr),
        )


class ROCResultCollection:
    """Collection of ``ROCResult`` objects for computing aggregate ROC statistics."""

    def __init__(self, roc_list: List[ROCResult]):
        self.roc_list = roc_list

    def filter(self, filter_function: Callable[[ROCResult], bool]):
        self.roc_list = [r for r in self.roc_list if filter_function(r)]

    def where(self, filter_function: Callable[[ROCResult], bool]):
        return self.filter(filter_function)

    def to_npz(self, saveto: Path | str):
        saveto = Path(saveto)

        np.savez(saveto, roc_list=self.roc_list)

    @staticmethod
    def from_npz(npz_path: Path | str) -> "ROCResultCollection":
        dataz = np.load(npz_path, allow_pickle=True)

        if "roc_list" in dataz:
            return ROCResultCollection(dataz["roc_list"])
        raise KeyError("Saved ROC data must have an 'roc_list' key.")

    def add(self, result: ROCResult):
        self.roc_list.append(result)

    def __len__(self):
        return len(self.roc_list)


def stages_roc_to_npz(
    stages_roc: dict,  # Dict[int, ROCResultCollection]
    saveto: "Path | str",
) -> None:
    """Save a per-class ROC dict to a single .npz file.

    Each class is stored under the key ``class_<idx>``.
    """
    saveto = Path(saveto)
    data = {
        f"class_{class_idx}": collection.roc_list
        for class_idx, collection in stages_roc.items()
    }
    np.savez(saveto, **data)


def stages_roc_from_npz(
    path: "Path | str",
) -> dict:  # Dict[int, ROCResultCollection]
    """Load a per-class ROC dict previously saved with ``stages_roc_to_npz``."""
    path = Path(path)
    dataz = np.load(path, allow_pickle=True)
    result = {}
    for key in dataz.files:
        if key.startswith("class_"):
            class_idx = int(key.split("_", 1)[1])
            result[class_idx] = ROCResultCollection(list(dataz[key]))
    return result


def load_roc(result_dirs: List[Path]) -> ROCResultCollection:
    roc_list = []

    for result_dir in result_dirs:
        # Try to load ROC curves
        roc_path = result_dir / "roc_curves.npz"
        roc_collection: ROCResultCollection = None
        if roc_path.exists():
            try:
                roc_collection = ROCResultCollection.from_npz(roc_path)
                print(
                    f"Loaded {len(roc_collection.roc_list)} ROC curves from {roc_path}"
                )
                roc_list.extend(roc_collection.roc_list)
            except Exception as e:
                print(f"Error loading ROC curves from {roc_path}: {e}")
        else:
            print(f"ROC curves not found: {roc_path}")
    return ROCResultCollection(roc_list)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Modify ROC result collections from cross-validation results"
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=False,
        default=None,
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
        "--attr",
        "-a",
        dest="tags",  # The name of the attribute in the returned Namespace
        action=StoreDictKeyPair,
        nargs=2,  # Tells argparse to expect exactly 2 arguments
        metavar=("KEY", "VALUE"),
        help="Attribute of ROC to edit, by name. The next argument should be the new value.",
    )

    return parser.parse_args()


def main():
    """Main entry point for command-line execution."""
    # CLI tool for editing ROC result collections saved in NPZ.
    args = parse_args()

    roc_coll = load_roc(args.result_dirs)

    for a, v in args.tags.items():
        for roc_res in roc_coll.roc_list:
            if not hasattr(roc_res, a):
                raise RuntimeError(f"Attribute {a} not found for ROC result class.")
            setattr(roc_res, a, v)

    if args.output_dir is None:
        assert (
            len(args.result_dirs) == 1
        ), "If no output dir is provided, you must provide exactly one input dir with `-d` which will be re-used."
        args.output_dir = args.result_dirs[0]
    os.makedirs(args.output_dir, exist_ok=True)
    roc_coll.to_npz(args.output_dir / "roc_curves.npz")


if __name__ == "__main__":
    main()
