import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np

from pisces2 import utils
from pisces2.constants import PSG_MAPPING_WLDR, PSG_MAPPING_WNR, PSG_MAPPING_WS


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
            input_bundle["subject_ids"]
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
    
    @staticmethod
    def _ensure_batch(input: np.ndarray, expected_ndim: int) -> np.ndarray:
        input = np.array(input)
        if input.ndim > expected_ndim:
            raise ValueError(f"You are trying to put an {input.ndim}-D array into {expected_ndim}. Array has shape {input.shape}.")
        while input.ndim < expected_ndim:
            input = input[np.newaxis, ...]
        return input

    
    def __getitem__(self, key) -> 'ModelIOBundle':
        return ModelIOBundle(
            time=self.time,
            X=self._ensure_batch(self.X[key], self.X.ndim),
            y=self._ensure_batch(self.y[key], self.y.ndim),
            datasets=self._ensure_batch(self.datasets[key], self.datasets.ndim),
            subject_ids=self._ensure_batch(self.subject_ids[key], self.subject_ids.ndim),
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
    
    def y_for_n_classes(self, num_classes: int) -> np.ndarray:
        """Return self.y remapped to num_classes sleep stages.

        Args:
            num_classes: 2 (Wake/Sleep), 3 (Wake/NREM/REM), or 4 (Wake/Light/Deep/REM).

        Returns:
            np.ndarray of same shape as self.y with remapped stage labels.
        """
        mapping = {2: PSG_MAPPING_WS, 3: PSG_MAPPING_WNR, 4: PSG_MAPPING_WLDR}.get(
            num_classes, {}
        )
        if not mapping:
            return self.y
        return np.vectorize(lambda x: mapping.get(x, x))(self.y)

    @classmethod
    def combine_and_normalize(cls,
                              bundles: List["ModelIOBundle"],
                              feature_index: int,
                              normalize_below: float,
                              target_X_length: int,
                              target_y_length: int,
                              y_padding_value: int = -2,
                              nan_to: float = 0.0,
                              stats_path: Path | None = None,
                              normalization_mode: str = "znorm_axis0",
                              ) -> "ModelIOBundle":
        """Combines a list of bundles after normalizing the bundles[i].bundle.X[j] that all come from the same data set to be centered and have unit variance, based on times where the features on the given channel are below the given threshold.

        We apply standard normalization, but only to the indices where:
        ```
        .X[:, feature_channel_to_check] < normalize_below
        ```

        Args:
            normalization_mode: One of:
                - "znorm_axis0" (default): Per-dataset Z-norm using the normalization region (axis=0).
                - "original_norm": Same as "znorm_axis0" but std is computed as np.mean (replicates a historical bug).
                - "znorm_axis1": Per-sample (per-time-step) normalization; each time step is
                  normalized by its own mean and std over the feature dimension. Does not use
                  the normalization region.
                - "znorm_global": Z-norm using global stats computed across all datasets combined.
        """
        warnings.warn(
            "combine_and_normalize is deprecated. Use ProcessingConfig.fit_transform() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if len(bundles) == 0:
            raise ValueError("No bundles to combine")

        unique_data_sets = np.unique(np.concatenate([b.datasets for b in bundles]))

        data_by_data_set: Dict[str, List[ModelIOBundle]] = defaultdict(list)
        for bundle in bundles:
            for dataset_name in unique_data_sets:
                bundle_from_data_set = bundle.datasets == dataset_name
                if np.any(bundle_from_data_set):
                    data_by_data_set[dataset_name].append(bundle[bundle_from_data_set])

        set_stats = []
        x_padding = np.zeros_like(bundles[0].X[0, 0])
        x_padding[feature_index] = normalize_below

        normalized_bundles: List[ModelIOBundle] = []

        if normalization_mode == "znorm_global":
            # Replace NaNs first so global stats are computed on clean data
            for set_bundles in data_by_data_set.values():
                for b in set_bundles:
                    b.X[np.isnan(b.X)] = nan_to

            all_unbatched_X = np.concatenate(
                [b._unbatched_X()
                 for set_bundles in data_by_data_set.values()
                 for b in set_bundles],
                axis=0,
            )
            normalization_region = all_unbatched_X[:, feature_index] < normalize_below
            global_mean = np.mean(all_unbatched_X[normalization_region], axis=0)
            global_std = np.std(all_unbatched_X[normalization_region], axis=0)

            for set_bundles in data_by_data_set.values():
                for bundle in set_bundles:
                    cls._apply_znorm(bundle, global_mean, global_std, nan_to)
                    cls._pad_bundle(bundle, target_X_length, x_padding, target_y_length, y_padding_value)
                    normalized_bundles.append(bundle)
                set_stats.append({"name": set_bundles[0].datasets[0], "mean": global_mean, "std": global_std})

        elif normalization_mode == "znorm_axis1":
            # Per-sample normalization: each time step normalized by its own
            # mean and std over the feature dimension (axis=2 on bundle.X).
            # When F==1 (e.g. frequency_sum), the feature axis is a single value
            # so its std is always 0. In that case we fall back to normalizing
            # across the time axis (axis=1) instead, giving each recording
            # zero mean and unit variance across time.
            for set_bundles in data_by_data_set.values():
                set_mean = 0.0
                set_std = 0.0
                for bundle in set_bundles:
                    bundle.X[np.isnan(bundle.X)] = nan_to
                    # bundle.X shape: (B, T, F)
                    norm_axis = 1 if bundle.X.shape[2] == 1 else 2
                    sample_mean = np.mean(bundle.X, axis=norm_axis, keepdims=True)
                    sample_std = np.std(bundle.X, axis=norm_axis, keepdims=True)
                    bundle.X = (bundle.X - sample_mean) / (sample_std + 1e-7)
                    cls._pad_bundle(bundle, target_X_length, x_padding, target_y_length, y_padding_value)
                    normalized_bundles.append(bundle)
                    set_mean += np.mean(sample_mean)
                    set_std += np.mean(sample_std)
                set_mean /= len(set_bundles)
                set_std /= len(set_bundles)
                set_stats.append({"name": set_bundles[0].datasets[0], "mean": set_mean, "std": set_std})

        else:
            # Per-dataset normalization using the normalization region (znorm_axis0 or original_norm)
            for name, set_bundles in data_by_data_set.items():
                # unbatch each set bundle,
                # (B_i, T_i, F_0, F_1, ....)
                #   => (B_i * T_i, F_0, F_1, ...)
                unbatched_X = np.concatenate(
                    [b._unbatched_X() for b in set_bundles], axis=0)
                unbatched_X[np.isnan(unbatched_X)] = nan_to

                normalization_region = unbatched_X[:, feature_index] < normalize_below
                features_mean = np.mean(unbatched_X[normalization_region], axis=0)
                if normalization_mode == "original_norm":
                    features_std = np.mean(unbatched_X[normalization_region], axis=0)
                else:  # znorm_axis0
                    features_std = np.std(unbatched_X[normalization_region], axis=0)
                set_stats.append({"name": name, "mean": features_mean, "std": features_std})

                for bundle in set_bundles:
                    cls._apply_znorm(bundle, features_mean, features_std, nan_to)
                    cls._pad_bundle(bundle, target_X_length, x_padding, target_y_length, y_padding_value)
                    normalized_bundles.append(bundle)

        if stats_path is not None:
            import csv
            with open(stats_path, "w") as f:
                csvw = csv.DictWriter(f, fieldnames=["name", "mean", "std"])
                csvw.writeheader()
                csvw.writerows(set_stats)
                print(f"Per-dataset statistics written to {stats_path.absolute()}")

        return ModelIOBundle.combine(normalized_bundles)

    def _unbatched_X(self) -> np.ndarray:
        shapeX = self.X.shape
        reshaped = self.X.reshape(shapeX[0] * shapeX[1], *shapeX[2:])

        return reshaped

    @staticmethod
    def _apply_znorm(bundle: 'ModelIOBundle', mean: np.ndarray, std: np.ndarray, nan_to: float) -> None:
        bundle.X[np.isnan(bundle.X)] = nan_to
        bundle.X -= mean
        bundle.X /= std + 1e-7

    @staticmethod
    def _pad_bundle(bundle: 'ModelIOBundle', target_X_length: int, x_padding: np.ndarray,
                    target_y_length: int, y_padding_value: int) -> None:
        bundle.X = utils.pad_or_truncate(bundle.X, target_length=target_X_length, pad_value=x_padding, axis=1)
        bundle.y = utils.pad_or_truncate(bundle.y, target_length=target_y_length, pad_value=y_padding_value, axis=1)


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
                ax[0].plot(self.X[index, :, i], label=f"Feature {i}")
        ax[0].set_title(f"Features for subject {self.subject_ids[index]}")
        ax[0].set_xlim(0, self.X.shape[1])
        ax[0].legend()
        ax[1].plot(self.y[index, :], label="Labels", color="orange")
        ax[1].set_xlim(0, self.y.shape[1])
        ax[1].set_title(f"Labels for subject {self.subject_ids[index]}")
        ax[1].legend()
        plt.xlabel("Time")
        plt.savefig(saveto)
        plt.close(fig)

    # def normalize_by_feature(self, 
    #                          feature_index: int,
    #                          normalize_below: float):
    #     unique_data_sets = np.unique(self.datasets)

    #     for dataset_name in unique_data_sets :
    #         select = self.datasets == dataset_name
    #         # Stack all sequences for this dataset
    #         dataset_X = self.X[select]
    #         if self.feature_mask is not None:
    #             dataset_not_padded = self.feature_mask[select]
    #             dataset_X = dataset_X[dataset_not_padded]
                
    #         # 2 is the freq sum axis
    #         dataset_to_normalize = dataset_to_normalize.reshape(-1, dataset_X.shape[-1])
    #         inactive_sel = dataset_to_normalize[..., feature_index] < normalize_below
    #         mean_value = np.mean(dataset_to_normalize[inactive_sel], axis=0)
    #         std_value = np.std(dataset_to_normalize[inactive_sel], axis=0)
    #         dataset_X = (dataset_X - mean_value) / (std_value + 1e-7)
    #         dataset_X[~dataset_not_padded] = 0.0  # zero out padding
    #         dataset_X[~big_X_channel_0_select[select]] = 
    #         big_X_inputs[select] = dataset_X

