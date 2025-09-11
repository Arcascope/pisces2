"""
We have a 1 figure budget to communicate the impact of the training data on the outcome on the testing set, but we can have multiple sub-figures.

This produces this single figure, with 4 sub-figures arranged in a (2, 2) array.

The format is violin plots, for showing quartiles and distribution without multiple overlapping histograms, which can be difficult to interpret precisely.
---------------------------------
| LOO Wake Acc  | L3O Wake Acc  |
---------------------------------
| LOO Sleep Acc | LOO Wake by diagnosis     |
---------------------------------
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import pisces2.plotting as plotting
pisces_root = Path(__file__).parent.parent
results_dir = pisces_root / "paper_results"
clinical_data_dir = pisces_root / "data" / "hf_raw" 
loo_outputs_dir = results_dir / "LOO-ATTN-opt"


@dataclass
class CSVBundle:
    loo: pd.DataFrame
    l3o: pd.DataFrame
    clinical_diagnoses: pd.DataFrame


@dataclass
class ROCBundle:
    curve: dict


def load_rocs() -> Dict[str, ROCBundle]:
    roc_csv = loo_outputs_dir / "roc_curves.npz"
    # dict 
    roc_data = np.load(roc_csv, allow_pickle=True)['arr_0'].item()
    return {
        k: ROCBundle(curve=roc_data[k])
        for k in roc_data
    }

def load_csvs() -> CSVBundle:
    loo_csv = results_dir / "cv_results_4_stages.csv"
    l3o_csv = results_dir / "lko_add_n_results_4_stages.csv"
    diagnosis_csv = clinical_data_dir / "HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

    loo_df = pd.read_csv(loo_csv)
    l3o_df = pd.read_csv(l3o_csv)
    diagnosis = pd.read_csv(diagnosis_csv)
    diagnosis['Subject'] = diagnosis['Subject'].str.replace("AWS", "AWS0")

    return CSVBundle(
        loo=loo_df,
        l3o=l3o_df,
        clinical_diagnoses=diagnosis
    )

def enrich_csvs(bundle: CSVBundle) -> CSVBundle:
    bundle.loo = bundle.loo.merge(
        bundle.clinical_diagnoses,
        left_on="test_ids",
        right_on="Subject",
        how="left"
    )

    bundle.l3o['N added'] = bundle.l3o['roc_legend_key'].str.split(" ").map(lambda e: e[-1])

    return bundle


def make_figure_1():
    loo_wake = 'loo-wake' 
    loo_sleep = 'loo-sleep'
    loo_roc = 'loo-roc'
    l3o_wake = 'l3o-wake'
    loo_diagnosis = 'loo-diagnosis'
    fig, ax = plt.subplot_mosaic(
        mosaic=[
            [loo_wake, loo_sleep]
            [loo_diagnosis, loo_roc],
            [l3o_wake, l3o_wake]
        ],
        sharex=False,
        sharey=True,
        figsize=(25, 20)
    )

    df_bundle = load_csvs()
    df_bundle = enrich_csvs(df_bundle)

    #MARK: loo wake
    sns.violinplot(
        data=df_bundle.loo,
        x="train_dataset",
        y="wake_accuracy",
        hue="test_dataset",
        ax=ax[loo_wake],
        cut=0,
        fill=False
    ) 

    #MARK: loo sleep
    sns.violinplot(
        data=df_bundle.loo,
        x="train_dataset",
        y="sleep_accuracy",
        hue="test_dataset",
        ax=ax[loo_sleep],
        cut=0,
        fill=False
    )
    ax[loo_sleep].axhline(y=0.95, ls=":", c="black")

    #MARK: l3o wake
    sns.violinplot(
        data=df_bundle.l3o,
        x="N added",
        y="wake_accuracy",
        ax=ax[l3o_wake],
        cut=0,
        fill=False
    )

    #MARK: loo vs diagnosis
    just_clinicals = df_bundle.loo[df_bundle.loo['test_dataset'] == "hf_raw"]
    ndiag_str = "No Diagnosis"
    sns.violinplot(
        data=just_clinicals.fillna(ndiag_str),
        x="OSA status",
        y="wake_accuracy",
        hue="train_dataset",
        ax=ax[loo_diagnosis],
        cut=0,
        fill=False,
        order=[ndiag_str, "mildosa", "modosa", "sevosa"],
    )

    #MARK: LOO ROC
    sns.lineplot(
        data=df_bundle.loo,
        x="false_positive_rate",
        y="true_positive_rate",
        hue="test_dataset",
        ax=ax[loo_roc],
        palette="tab10"
    )

    fig.tight_layout()
    for k in ax:
        ax[k].grid(True)
    ax[loo_wake].set_ylabel("Wake Accuracy")
    ax[loo_sleep].set_ylabel("Sleep Accuracy")
    ax[l3o_wake].set_ylabel("Wake Accuracy")

    fig.savefig(results_dir / "figure_1.png", dpi=300)

if __name__ == "__main__":
    make_figure_1()
    