"""Provides a set of preprocessing functions for use with models defined here. Users can combine these to form (pre)processing pipelines of their own design."""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
from keras import layers, Model
from sklearn.pipeline import Pipeline


from pisces2.model_io import ModelIOBundle
import pisces2.features as pf
import pisces2.data_sets as pds
import pisces2.utils as utils
import pisces2.constants as constants
import senpy


class ProcessingStep:
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ProcessingStep":
        raise NotImplementedError("Override fit method in subclass")

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Override transform method in subclass")


class Resampling(ProcessingStep):
    def __init__(
        self,
        target_hz: float,
    ):
        self.target_hz = target_hz

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Resampling":
        return self

    def transform(self, X: np.ndarray) -> senpy.AccelerometerData:
        accel_resampled = senpy.resample_accelerometer(
            timestamps=X[..., 0],
            x=X[..., 1],
            y=X[..., 2],
            z=X[..., 3],
            target_fs=self.target_hz,
        )
        return accel_resampled


class ComputeJerk(ProcessingStep):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ComputeJerk":
        return self

    def transform(self, accel: senpy.AccelerometerData) -> senpy.JerkData:
        jerk = senpy.compute_jerk(
            timestamps=accel.timestamps_us,
            x=accel.x,
            y=accel.y,
            z=accel.z,
        )

        return jerk


class ComputeSpectrogram(ProcessingStep):
    def __init__(
        self,
        sample_rate_hz: float,
        n_fft: int = 256,
        hop_length: int = 128,
    ):
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_length = hop_length

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ComputeSpectrogram":
        return self

    def transform(self, jerk: senpy.JerkData) -> senpy.SpectrogramResult:
        spectrogram = senpy.compute_spectrogram(
            signal=jerk.jerk,
            fs=self.sample_rate_hz,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
        )
        return spectrogram


class GetFeatures(ProcessingStep):
    def __init__(
        self,
        features: list[str | pf.SpectrogramCallable],
    ):
        feature_fns: list[pf.FrequencyFeature] = []
        for feat in features:
            fn: pf.FrequencyFeature
            if isinstance(feat, str):
                fn = pf.get_feature_by_name(name=feat)
            else:
                fn = feat
            feature_fns.append(fn)

        self.feature_fns = feature_fns

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FeatureExtraction":
        return self

    def transform(self, spectrogram: senpy.SpectrogramResult) -> np.ndarray:
        features = [fn.compute(spectrogram) for fn in self.feature_fns]
        features_stacked = np.stack(features, axis=-1)
        return features_stacked


def get_features_cache_name(data_set_name: str, subject_id: str | None, steps_name: str) -> str:
    base_name = f"{steps_name}_{data_set_name}"
    if subject_id is not None:
        base_name += f"_subject_{subject_id}"

    return f"{base_name}_features.npz"


def get_resampled_cache_name(data_set_name: str, subject_id: str) -> str:
    return f"{data_set_name}_subject_{subject_id}_resampled.npz"


@dataclass
class NamedDF:
    subject_id: str
    data_set_name: str
    accel_df: pd.DataFrame
    psg_df: pd.DataFrame


def load_data(
    data_sets: List[pds.DataSetObject],
) -> List[NamedDF]:
    """Load raw accelerometer and PSG data for given data sets.

    Args:
        data_sets: List of DataSetObject instances to load data from
    Returns:
        List of tuples containing (accel_df, psg_df) for each subject in the data sets
    """
    loaded_data = []
    for data_set in data_sets:
        for subject_id in data_set.ids:
            accel_df, psg_df = pds.get_subject_data(data_set, subject_id)
            if accel_df is None or psg_df is None:
                print(
                    f"Skipping {data_set.name} subject {subject_id} due to missing data."
                )
                continue
            # Handle dataset-specific preprocessing
            # TODO: there should be a data set config for this
            if "dreamt" in data_set.name:
                psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_DREAMT)
            if "hf" in data_set.name:
                psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_NO_N4)
            loaded_data.append(
                NamedDF(subject_id=subject_id, data_set_name=data_set.name,
                        accel_df=accel_df, psg_df=psg_df)
            )
    return loaded_data

def align_and_mask(named_dfs: NamedDF) -> NamedDF:
    accel_df, psg_df = named_dfs.accel_df, named_dfs.psg_df
    accel_df_aligned, psg_df_aligned = pds.align_trim(accel_df, psg_df)
    psg_df_aligned_masked = pds.mask_data(accel_df_aligned, psg_df_aligned)

    return NamedDF(
        subject_id=named_dfs.subject_id,
        data_set_name=named_dfs.data_set_name,
        accel_df=accel_df_aligned,
        psg_df=psg_df_aligned_masked
    )

def prepare_io_spectrogram(
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
    fs = 32.0,  # Target resampling frequency
    window_seconds = 32,
    window_step_seconds = 15,
) -> ModelIOBundle:
    """Prepare spectrograms from raw accelerometer data.

    This implementation extracts motion features using spectrograms
    as the input representation for sleep staging.

    Args:
        data_sets: List[DataSetObject] instances to process
        feature_cache_dir: Optional directory for caching preprocessed features
    Returns:
        ModelIOBundle containing spectrogram features and labels
    """
    overlap_seconds = window_seconds - window_step_seconds
    window_length = int(fs * window_seconds)
    overlap = int(fs * overlap_seconds)
    use_caching = feature_cache_dir is not None
    if use_caching:
        feature_cache_dir.mkdir(parents=True, exist_ok=True)
    model_ios = []
    for named_df in data_tuples:
        subject_id = named_df.subject_id
        data_set_name = named_df.data_set_name
        feature_cache_name = get_features_cache_name(
            data_set_name, subject_id, "spectrogram")
        single_subject_io_path = (
            feature_cache_dir / feature_cache_name
            if use_caching
            else None
        )
        if use_caching and single_subject_io_path.exists():
            print(
                f"Loading cached features for {data_set_name} subject {subject_id} from {single_subject_io_path}"
            )
            this_io = ModelIOBundle.from_npz(single_subject_io_path)
            model_ios.append(this_io)
            continue
        # MARK: resample + jerk + spectrogram
        resampler = Resampling(target_hz=fs)
        jerk_computer = ComputeJerk()
        spectrogram_computer = ComputeSpectrogram(
            sample_rate_hz=fs,
            n_fft=window_length,
            hop_length=window_length - overlap,
        )
        
        #MARK: begin processing
        accel_df_aligned, psg_df_aligned = align_and_mask(named_df)
        accel_np = accel_df_aligned.to_numpy()
        accel_resampled = resampler.transform(accel_np)
        jerk_result = jerk_computer.transform(accel_resampled)
        spectrogram_result = spectrogram_computer.transform(jerk_result)
        features = spectrogram_result.Sxx

        labels = psg_df_aligned[pds.PSG_COL].to_numpy()

        # pad to fixed length
        features = utils.pad_with_reflection(
            features, target_length=constants.MAX_INPUT_LEN
        )
        labels = utils.pad_with_reflection(
            labels, target_length=constants.MAX_INPUT_LEN // 2
        )

        # cache
        this_io = ModelIOBundle(
            X=features[None, ...],
            y=labels[None, ...],
            time=spectrogram_result.times,
            datasets=np.array([data_set_name]),
            subject_ids=np.array([subject_id]),
        )
        if use_caching:
            this_io.save_npz(single_subject_io_path)
            print(
                f"Saved cached features for {data_set_name} subject {subject_id} to {single_subject_io_path}"
            )
        if plots:
            this_io.plot(
                0,
                saveto=feature_cache_dir
                / f"{data_set_name}_subject_{subject_id}_features.png",
                spectrogram=True,
            )
        model_ios.append(this_io)
    combined_ios = ModelIOBundle.combine(model_ios)
    return combined_ios

def prepare_io_standard(
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
    fs = 32.0,  # Target resampling frequency
    window_seconds = 32,
    window_step_seconds = 15
) -> ModelIOBundle:
    """Prepare spectrograms from raw accelerometer data.

    This implementation extracts motion features using spectrograms
    as the input representation for sleep staging.

    Args:
        data_sets: List[DataSetObject] instances to process
        feature_cache_dir: Optional directory for caching preprocessed features

    Returns:
        ModelIOBundle containing spectrogram features and labels
    """
    overlap_seconds = window_seconds - window_step_seconds
    window_length = int(fs * window_seconds)
    overlap = int(fs * overlap_seconds)
    use_caching = feature_cache_dir is not None
    if use_caching:
        feature_cache_dir.mkdir(parents=True, exist_ok=True)
    model_ios = []
    for named_df in data_tuples:
        subject_id = named_df.subject_id
        data_set_name = named_df.data_set_name
        feature_cache_name = get_features_cache_name(data_set_name, subject_id, "standard")
        single_subject_io_path = (
            feature_cache_dir / feature_cache_name
            if use_caching
            else None
        )
        if use_caching and single_subject_io_path.exists():
            print(
                f"Loading cached features for {data_set_name} subject {subject_id} from {single_subject_io_path}"
            )
            this_io = ModelIOBundle.from_npz(single_subject_io_path)
            model_ios.append(this_io)
            continue
        # MARK: resample + jerk + spectrogram + features
        resampler = Resampling(target_hz=fs)
        jerk_computer = ComputeJerk()
        spectrogram_computer = ComputeSpectrogram(
            sample_rate_hz=fs,
            n_fft=window_length,
            hop_length=window_length - overlap,
        )
        feature_extractor = GetFeatures(
            features=[
                "frequency_sum",
                "heart_rate",
            ]
        )

        #MARK: begin processing
        accel_df_aligned, psg_df_aligned = align_and_mask(named_df)
        accel_np = accel_df_aligned.to_numpy()
        accel_resampled = resampler.transform(accel_np)
        jerk_result = jerk_computer.transform(accel_resampled)
        spectrogram_result = spectrogram_computer.transform(jerk_result)
        features = feature_extractor.transform(spectrogram_result)
        labels = psg_df_aligned[pds.PSG_COL].to_numpy()

        # std normalize features
        unmasked_y = labels >= 0
        inactive_threshold = 4.0
        unmasked_times = np.repeat(unmasked_y, 2)[: len(features)]
        norm_select = (features[:, 0] < inactive_threshold) & unmasked_times
        heart_rate_unnormed = features[:, 1]
        features_mean = np.mean(features[norm_select], axis=0)
        features_std = np.std(features[norm_select], axis=0)
        features[~unmasked_times] = features_mean
        features = (features - features_mean) / (features_std + 1e-7)
        # pad to fixed length
        features_padded = utils.pad_or_truncate(
            features, target_length=constants.MAX_INPUT_LEN,
            pad_value=[inactive_threshold, 0.0]

        )
        labels_padded = utils.pad_or_truncate(
            labels, target_length=constants.MAX_INPUT_LEN // 2,
            pad_value=-2
        )

        # records the regions we padded, for precise later selection
        # an array of False (NOT padded) 
        # expanded to match features_padded.shape with True
        feature_mask = utils.pad_or_truncate(
            np.zeros_like(features, dtype=bool), target_length=constants.MAX_INPUT_LEN,
            pad_value=True
        )

        # cache
        this_io = ModelIOBundle(
            X=features_padded[None, ...],
            y=labels_padded[None, ...],
            time=spectrogram_result.times,
            datasets=np.array([data_set_name]),
            subject_ids=np.array([subject_id]),
            feature_mask=feature_mask
        )
        if use_caching:
            this_io.save_npz(single_subject_io_path)
            print(
                f"Saved cached features for {data_set_name} subject {subject_id} to {single_subject_io_path}"
            )
        if plots:
            this_io.plot(
                0,
                saveto=feature_cache_dir
                / f"{data_set_name}_subject_{subject_id}_features.png",
            )
            import matplotlib.pyplot as plt

            hr_min = 0.5
            hr_max = 2.0
            freq_mask = (spectrogram_result.frequencies >= hr_min) & (
                spectrogram_result.frequencies <= hr_max
            )
            freq_plot = spectrogram_result.frequencies[freq_mask]
            sxx_plot = spectrogram_result.Sxx[:, freq_mask]

            plt.figure(figsize=(30, 6))
            plt.imshow(
                10 * np.log10(sxx_plot.T + 1e-10),
                aspect="auto",
                origin="lower",
                extent=[
                    spectrogram_result.times[0],
                    spectrogram_result.times[-1],
                    freq_plot[0],
                    freq_plot[-1],
                ],
            )
            # use frequencies as y-axis so it lines up with features

            # plot the heart rate on top of the spectrogram
            feature_times = np.linspace(
                spectrogram_result.times[0],
                spectrogram_result.times[-1],
                features.shape[0],
            )
            plt.plot(
                feature_times,
                utils.pad_with_reflection(
                    heart_rate_unnormed / 60.0, target_length=len(feature_times)
                ),
                color="red",
                label="Heart Rate (Hz)",
                alpha=0.6,
            )
            plt.savefig(
                feature_cache_dir / f"{data_set_name}_subject_{subject_id}_spec.png"
            )
            plt.close()

        model_ios.append(this_io)
    combined_ios = ModelIOBundle.combine(model_ios)
    return combined_ios

def normalize_by_data_set(model_io: ModelIOBundle) -> ModelIOBundle:
    # TODO: pull this over from paper monolith
    pass


# def prepare_io(
#     data_sets: List[pds.DataSetObject],
#     feature_cache_dir: Optional[Path] = None,
# ) -> ModelIOBundle:
#     """Prepare spectrograms from raw accelerometer data.

#     This implementation extracts motion features using spectrograms
#     as the input representation for sleep staging.

#     Args:
#         data_sets: List[DataSetObject] instances to process
#         feature_cache_dir: Optional directory for caching preprocessed features

#     Returns:
#         ModelIOBundle containing spectrogram features and labels
#     """
#     fs = 32.0  # Target resampling frequency
#     window_seconds = 32
#     window_step_seconds = 15
#     overlap_seconds = window_seconds - window_step_seconds
#     window_length = int(fs * window_seconds)
#     overlap = int(fs * overlap_seconds)
#     use_caching = feature_cache_dir is not None
#     if use_caching:
#         feature_cache_dir.mkdir(parents=True, exist_ok=True)
#     model_ios = []
#     for data_set in data_sets:
#         for subject_id in data_set.ids:
#             single_subject_io_path = (
#                 feature_cache_dir
#                 / self.get_features_cache_name(data_set.name, subject_id)
#                 if use_caching
#                 else None
#             )
#             if use_caching and single_subject_io_path.exists():
#                 print(
#                     f"Loading cached features for {data_set.name} subject {subject_id} from {single_subject_io_path}"
#                 )
#                 this_io = ModelIOBundle.from_npz(single_subject_io_path)
#                 model_ios.append(this_io)
#                 continue
#             accel_df, psg_df = pds.get_subject_data(data_set, subject_id)
#             if accel_df is None or psg_df is None:
#                 print(
#                     f"Skipping {data_set.name} subject {subject_id} due to missing data."
#                 )
#                 continue
#             # Handle dataset-specific preprocessing
#             # TODO: there should be a data set config for this
#             if "dreamt" in data_set.name:
#                 psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_DREAMT)
#             if "hf" in data_set.name:
#                 psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_NO_N4)
#             accel_df_aligned, psg_df_aligned = pds.align_trim(accel_df, psg_df)
#             psg_df = pds.mask_data(accel_df_aligned, psg_df_aligned)

#             accel_np = accel_df_aligned.to_numpy()

#             accel_resampled = senpy.resample_accelerometer(
#                 timestamps=accel_np[:, 0],
#                 x=accel_np[:, 1],
#                 y=accel_np[:, 2],
#                 z=accel_np[:, 3],
#                 target_fs=fs,
#                 ts_unit="s",
#             )

#             jerk_result = senpy.compute_jerk(
#                 timestamps=accel_resampled.timestamps_us,
#                 x=accel_resampled.x,
#                 y=accel_resampled.y,
#                 z=accel_resampled.z,
#             )

#             motion_result = senpy.compute_motion_features(
#                 jerk_signal=jerk_result.jerk,
#                 fs=fs,
#                 window_size=window_length,
#                 overlap=overlap,
#             )
#             # (time, features)
#             features = np.stack(
#                 [
#                     motion_result.frequency_sum,
#                     motion_result.heart_rate,
#                     motion_result.heart_rate_std,
#                     motion_result.breathing_rate,
#                     motion_result.breathing_rate_std,
#                 ],
#                 axis=1,
#             )

#             # pad to fixed length
#             features = utils.pad_or_truncate(
#                 features, target_length=constants.MAX_INPUT_LEN, pad_value=4.0
#             )
#             labels = psg_df_aligned[pds.PSG_COL].to_numpy()
#             labels = utils.pad_or_truncate(
#                 labels, target_length=constants.MAX_INPUT_LEN // 2, pad_value=-2
#             )

#             # cache
#             this_io = ModelIOBundle(
#                 X=features[None, ...],
#                 y=labels[None, ...],
#                 time=motion_result.spectrogram.times,
#                 datasets=np.array([data_set.name]),
#                 subject_ids=np.array([subject_id]),
#             )
#             if use_caching:
#                 this_io.save_npz(single_subject_io_path)
#                 print(
#                     f"Saved cached features for {data_set.name} subject {subject_id} to {single_subject_io_path}"
#                 )

#             model_ios.append(this_io)
#     combined_ios = ModelIOBundle.combine(model_ios)
#     if feature_cache_dir is not None:
#         feature_cache_dir.mkdir(parents=True, exist_ok=True)
#         cache_path = feature_cache_dir / f"{self.__class__.__name__}_features.npz"
#         combined_ios.save_npz(cache_path)

#         print(f"Saved cached features to {cache_path}")
#     return combined_ios
