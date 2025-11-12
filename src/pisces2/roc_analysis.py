from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import sklearn
import numpy as np
import scipy


@dataclass
class ROCResult:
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
    def from_npz(self, npz_path: Path | str) -> "ROCResultCollection":
        dataz = np.load(npz_path, allow_pickle=True)

        if "roc_list" in dataz:
            return ROCResultCollection(dataz["roc_list"])
        raise KeyError("Saved ROC data must have an 'roc_list' key.")

    def add(self, result: ROCResult):
        self.roc_list.append(result)
