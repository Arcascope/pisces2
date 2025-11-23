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
    @property
    def name(self) -> str:
        return "ProcessingStep"

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Override transform method in subclass")

    def plot_transform(self, X: np.ndarray, saveto: Path) -> np.ndarray:
        """Override this if you want this step to be plottable.
        The definition of what it means to plot this step is defined here in subclasses. By default, it is identical to transform and ignores the plot_* part.
        """
        return self.transform(X)


class Resampling(ProcessingStep):
    def __init__(
        self,
        target_hz: float,
    ):
        self.target_hz = target_hz

    @property
    def name(self) -> str:
        return f"resampling@{self.target_hz}Hz"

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
    @property
    def name(self) -> str:
        return "jerk"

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

    @property
    def name(self) -> str:
        return f"spectrogram({self.n_fft}+{self.hop_length})@{self.sample_rate_hz}"

    def transform(self, jerk: senpy.JerkData) -> senpy.SpectrogramResult:
        spectrogram = senpy.compute_spectrogram(
            signal=jerk.jerk,
            fs=self.sample_rate_hz,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
        )
        return spectrogram

    def plot_transform(self, X, saveto):
        output = self.transform(X)
        pf.plot_output(output, freq_min=0.0, freq_max=None, saveto=saveto)
        return output


class CompositeStep(ProcessingStep):
    def __init__(
        self,
        substeps: List[ProcessingStep],
    ):
        self.substeps = substeps

    @property
    def name(self) -> str:
        return "+".join([f"({s.name})" for s in self.substeps])

    def transform(self, X):
        x_out = X
        for step in self.substeps:
            x_out = step.transform(x_out)
        return x_out

    def plot_transform(self, X, saveto):
        x_out = X
        for step in self.substeps:
            x_out = step.plot_transform(x_out, saveto=saveto)
        return x_out


def make_resampled_jerk_spectrogram(
    target_hz: float, n_fft: int, hop_length: int
) -> CompositeStep:
    resampler = Resampling(target_hz=target_hz)
    cjerk = ComputeJerk()
    cspec = ComputeSpectrogram(
        sample_rate_hz=target_hz, n_fft=n_fft, hop_length=hop_length
    )

    return CompositeStep(substeps=[resampler, cjerk, cspec])


def spectrogram_based_features(
    target_hz: float,
    n_fft: int,
    hop_length: int,
    features: List[str],
    feature_kwargs: dict = {},
) -> CompositeStep:
    jerk_spec = make_resampled_jerk_spectrogram(
        target_hz=target_hz, n_fft=n_fft, hop_length=hop_length
    )
    spec_feat = GetFeatures(features=features, feature_kwargs=feature_kwargs)

    return CompositeStep(substeps=[jerk_spec, spec_feat])


def spectrogram_features(
    target_hz: float, n_fft: int, hop_length: int
) -> CompositeStep:
    return spectrogram_based_features(
        target_hz=target_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        features=["spectrogram"],
    )


def activity_and_heart_rate_features(
    target_hz: float, n_fft: int, hop_length: int
) -> CompositeStep:
    return spectrogram_based_features(
        target_hz=target_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        features=["frequency_sum", "heart_rate"],
    )


class GetFeatures(ProcessingStep):
    def __init__(
        self, features: list[str | pf.SpectrogramCallable], feature_kwargs: dict = {}
    ):
        feature_fns: list[pf.FrequencyFeature] = []
        for feat in features:
            fn: pf.FrequencyFeature
            if isinstance(feat, str):
                fn = pf.get_feature_by_name(name=feat, **feature_kwargs)
            else:
                fn = feat
            feature_fns.append(fn)

        self.feature_fns = feature_fns

    def transform(self, spectrogram: senpy.SpectrogramResult) -> np.ndarray:
        features = [fn.compute(spectrogram) for fn in self.feature_fns]
        features_stacked = self._collect_features(feature_list=features)
        return features_stacked

    def plot_transform(self, spectrogram: senpy.SpectrogramResult, saveto: Path):
        features = []
        for fn in self.feature_fns:
            saveto_extn = saveto.name.split(".")[-1]
            feature_extn = (
                saveto.parent
                / f"{saveto.name.removesuffix(f".{saveto_extn}")}_{fn.name}.{saveto_extn}"
            )

            feature_computed = fn.plot_compute(spectrogram, saveto=feature_extn)
            features.append(feature_computed)

        features_stacked = self._collect_features(feature_list=features)
        return features_stacked

    def _collect_features(self, feature_list: List[np.ndarray]):
        features_stacked = np.stack(feature_list, axis=-1)

        if features_stacked.ndim > 2:
            # reshape (T, F0, )
            features_shape = features_stacked.shape
            features_product = 1
            for i in range(1, len(features_shape)):
                features_product *= features_shape[i]
            features_shape_new = [features_shape[0], features_product]

            features_stacked = features_stacked.reshape(features_shape_new)
        return features_stacked


def get_features_cache_name(data_set_name: str, subject_id: str | None) -> str:
    base_name = f"{data_set_name}"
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
    cache_dir: Path | None = None,
    steps_name: str | None = None,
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
            if cache_dir is not None:
                cache_name = cache_dir / get_features_cache_name(data_set, subject_id)
                if cache_name.exists():
                    print("Cached features found at:", str(cache_name.resolve()))
                    loaded_data.append(
                        NamedDF(
                            subject_id=subject_id,
                            data_set_name=data_set,
                            accel_df=None,
                            psg_df=None,
                        )
                    )
                    continue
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
                NamedDF(
                    subject_id=subject_id,
                    data_set_name=data_set.name,
                    accel_df=accel_df,
                    psg_df=psg_df,
                )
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
        psg_df=psg_df_aligned_masked,
    )


def tuple_processing_with_caching(
    data_tuples: List[NamedDF],
    feature_cache_dir: Path | None,
    steps_and_features: CompositeStep,
    plots: bool = True,
    target_x_length: int = constants.MAX_INPUT_LEN,
    target_y_length: int | None = None,
) -> ModelIOBundle:
    use_caching = feature_cache_dir is not None
    if use_caching:
        feature_cache_dir.mkdir(parents=True, exist_ok=True)
    model_ios = []
    for named_df in data_tuples:
        subject_id = named_df.subject_id
        data_set_name = named_df.data_set_name
        if use_caching:
            feature_cache_name = get_features_cache_name(data_set_name, subject_id)
            single_subject_io_path = feature_cache_dir / feature_cache_name
            if single_subject_io_path.exists():
                print(
                    f"Loading cached features for {data_set_name} subject {subject_id} from {single_subject_io_path}"
                )
                this_io = ModelIOBundle.from_npz(single_subject_io_path)
                model_ios.append(this_io)
                continue

        aligned_dfs = align_and_mask(named_df)
        accel_df_aligned, psg_df_aligned = aligned_dfs.accel_df, aligned_dfs.psg_df
        accel_np = accel_df_aligned.to_numpy()
        features = (
            steps_and_features.transform(accel_np)
            if (not plots) or (not use_caching)
            else steps_and_features.plot_transform(
                accel_np,
                feature_cache_dir / f"{data_set_name}_subject_{subject_id}_spec.png",
            )
        )
        labels = psg_df_aligned[pds.PSG_COL].to_numpy()
        # cache
        this_io = ModelIOBundle(
            X=features[None, ...],
            y=labels[None, ...],
            time=None,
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
                )

        model_ios.append(this_io)
    if target_x_length is None:
        target_x_length = np.max([io.X.shape[1] for io in model_ios])
        target_y_length = np.max([io.y.shape[1] for io in model_ios])
    elif target_y_length is None:
        target_y_length = target_x_length // 2
    combined_ios = ModelIOBundle.combine_and_normalize(
        model_ios,
        feature_index=0,
        normalize_below=4.0,
        target_X_length=target_x_length,
        target_y_length=target_y_length,
    )
    return combined_ios


def prepare_io(
    processing_type: str,
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
    fs=32.0,  # Target resampling frequency
    window_seconds=32,
    window_step_seconds=15,
    target_x_length: int = constants.MAX_INPUT_LEN,
    target_y_length: int | None = None,
    processing_kwargs: dict = {},
) -> ModelIOBundle:
    overlap_seconds = window_seconds - window_step_seconds
    window_length = int(fs * window_seconds)
    window_hop = int(fs * window_step_seconds)
    steps: CompositeStep = spectrogram_based_features(
        target_hz=fs,
        n_fft=window_length,
        hop_length=window_hop,
        features=processing_type.split(","),
        feature_kwargs=processing_kwargs,
    )

    io_bundle = tuple_processing_with_caching(
        data_tuples=data_tuples,
        feature_cache_dir=feature_cache_dir,
        steps_and_features=steps,
        plots=plots,
        target_x_length=target_x_length,
        target_y_length=target_y_length,
    )

    return io_bundle


def prepare_io_standard(
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
    fs=32.0,  # Target resampling frequency
    window_seconds=32,
    window_step_seconds=15,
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
        feature_cache_name = get_features_cache_name(data_set_name, subject_id)
        single_subject_io_path = (
            feature_cache_dir / feature_cache_name if use_caching else None
        )
        if use_caching and single_subject_io_path.exists():
            print(
                f"Loading cached features for {data_set_name} subject {subject_id} from {single_subject_io_path}"
            )
            this_io = ModelIOBundle.from_npz(single_subject_io_path)
            model_ios.append(this_io)
            continue
        # MARK: resample + jerk + spectrogram + features
        jerk_spec = make_resampled_jerk_spectrogram(
            target_hz=fs, n_fft=window_length, hop_length=window_length - overlap
        )
        feature_extractor = GetFeatures(
            features=[
                "frequency_sum",
                "heart_rate",
            ]
        )

        # MARK: begin processing
        aligned_dfs = align_and_mask(named_df)
        accel_df_aligned, psg_df_aligned = aligned_dfs.accel_df, aligned_dfs.psg_df
        accel_np = accel_df_aligned.to_numpy()
        spectrogram_result = jerk_spec.transform(accel_np)
        features = feature_extractor.transform(spectrogram_result)
        labels = psg_df_aligned[pds.PSG_COL].to_numpy()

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
                    features[:, 1] / 60.0, target_length=len(feature_times)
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
    combined_ios = ModelIOBundle.combine_and_normalize(
        model_ios,
        feature_index=0,
        normalize_below=4.0,
        target_X_length=constants.MAX_INPUT_LEN,
        target_y_length=constants.MAX_INPUT_LEN // 2,
    )
    return combined_ios
