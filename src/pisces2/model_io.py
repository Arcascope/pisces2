from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np


@dataclass
class ModelIOBundle:
    X: np.ndarray
    y: np.ndarray
    time: np.ndarray
    datasets: np.ndarray
    subject_ids: np.ndarray

    @classmethod
    def from_npz(cls, npz_path: Path) -> "ModelIOBundle":
        input_bundle = np.load(npz_path, allow_pickle=True)
        X, y, time, datasets, subids = (
            input_bundle["X"],
            input_bundle["y"],
            input_bundle["time"],
            input_bundle["datasets"],
            input_bundle["subject_ids"],
        )
        return cls(X=X, y=y, time=time, datasets=datasets, subject_ids=subids)

    def save_npz(self, npz_path: Path):
        np.savez_compressed(
            npz_path,
            X=self.X,
            y=self.y,
            time=self.time,
            datasets=self.datasets,
            subject_ids=self.subject_ids,
        )

    @classmethod
    def combine(cls, bundles: List["ModelIOBundle"]) -> "ModelIOBundle":
        if len(bundles) == 0:
            raise ValueError("No bundles to combine")
        # concatenate each array along axis 0, except time which should be the same for all
        X = np.concatenate([b.X for b in bundles], axis=0)
        y = np.concatenate([b.y for b in bundles], axis=0)
        time = bundles[0].time
        datasets = np.concatenate([b.datasets for b in bundles], axis=0)
        subject_ids = np.concatenate([b.subject_ids for b in bundles], axis=0)
        return cls(X=X, y=y, time=time, datasets=datasets, subject_ids=subject_ids)
    
    def plot(self, index: int, saveto: Path, spectrogram: bool = False):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        if spectrogram:
            im = ax[0].imshow(
                self.X[index, :, :].T,
                aspect="auto",
                origin="lower",
                extent=[self.time[0], self.time[-1], 0, self.X.shape[2]],
            )
            ax[0].set_title(f"Spectrogram for subject {self.subject_ids[index]}")
            ax[0].set_ylabel("Frequency Bin")
            fig.colorbar(im, ax=ax[0], label="Amplitude")
        else:
            for i in range(self.X.shape[2]):
                ax[0].plot(self.X[index, :, i] / np.max(self.X[index, :, i]), label=f"Feature {i}")
        ax[0].set_title(f"Features for subject {self.subject_ids[index]}")
        ax[0].set_xlim(0, self.X.shape[1])
        ax[0].legend()
        ax[1].plot(self.y[index, :], label="Labels", color="orange")
        ax[1].set_xlim(0, self.y.shape[1])
        ax[1].set_title(f"Labels for subject {self.subject_ids[index]}")
        ax[1].legend()
        plt.xlabel("Time")
        plt.tight_layout()
        plt.savefig(saveto)
        plt.close(fig)
