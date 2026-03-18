"""Provides a set of preprocessing functions for use with models defined here. Users can combine these to form (pre)processing pipelines of their own design."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
from keras import layers, Model
from sklearn.pipeline import Pipeline


from pisces2.model_io import ModelIOBundle
from pisces2.configuration.processing_configuration import ProcessingConfig
import pisces2.features as pf
import pisces2.data_sets as pds
import pisces2.utils as utils
import pisces2.constants as constants
import senpy

from typing import TypeVar, Generic
from pathlib import Path
import numpy as np

# Assuming these exist based on your snippet
import senpy
import pisces2.features as pf

# 1. Define your Type Variables
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

# 2. Inherit from Generic[InputT, OutputT]
class ProcessingStep(Generic[InputT, OutputT]):
    @property
    def name(self) -> str:
        return "ProcessingStep"

    # 3. Use the TypeVars in the method signature
    def transform(self, X: InputT) -> OutputT:
        raise NotImplementedError("Override transform method in subclass")

    def plot_transform(self, X: InputT, saveto: Path) -> OutputT:
        """
        Since plot_transform returns the result of transform,
        it shares the same return type.
        """
        return self.transform(X)


# 4. Subclass with concrete types

# Input: np.ndarray, Output: senpy.AccelerometerData
class Resampling(ProcessingStep[np.ndarray, senpy.AccelerometerData]):
    def __init__(self, target_hz: float):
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


# Input: senpy.AccelerometerData, Output: senpy.JerkData
class ComputeJerk(ProcessingStep[senpy.AccelerometerData, senpy.JerkData]):
    @property
    def name(self) -> str:
        return "jerk"

    def transform(self, accel: senpy.AccelerometerData) -> senpy.JerkData:
        jerk = senpy.compute_jerk(
            timestamps=accel.timestamps_us,
            x=accel.x,
            y=accel.y,
            z=accel.z,
            ts_unit='us'
        )
        return jerk


# Input: senpy.JerkData, Output: senpy.SpectrogramResult
class ComputeSpectrogram(ProcessingStep[senpy.JerkData, senpy.SpectrogramResult]):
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

    def plot_transform(self, X: senpy.JerkData, saveto: Path) -> senpy.SpectrogramResult:
        output = self.transform(X)
        pf.plot_output(output, freq_min=0.0, freq_max=None, saveto=saveto)
        return output


# Input: np.ndarray (raw accel), Output: senpy.JerkData (non-uniform timestamps)
class ComputeJerkNUFFT(ProcessingStep[np.ndarray, senpy.JerkData]):
    """Compute jerk from raw (N,4) accel array without resampling.

    Input: numpy (N,4) with timestamps in microseconds (col 0), x/y/z (cols 1-3)
    Output: JerkData — non-uniform jerk timestamps preserved
    """
    @property
    def name(self) -> str:
        return "jerk_nufft"

    def transform(self, X: np.ndarray) -> senpy.JerkData:
        return senpy.compute_jerk(
            # np.ascontiguousarray(X[..., 0]),
            # np.ascontiguousarray(X[..., 1]),
            # np.ascontiguousarray(X[..., 2]),
            # np.ascontiguousarray(X[..., 3]),
            X[..., 0],
            X[..., 1],
            X[..., 2],
            X[..., 3],
            ts_unit="ms" if X[0, 0] > 1e9 else "s"
        )


# Input: senpy.JerkData (non-uniform), Output: senpy.SpectrogramResult
class ComputeSpectrogramNUFFT(ProcessingStep[senpy.JerkData, senpy.SpectrogramResult]):
    """Compute spectrogram using NUFFT directly on non-uniform timestamps.

    This bypasses resampling entirely, avoiding spectral artifacts that
    interpolation introduces in the 0–10 Hz band.
    """
    def __init__(self, secperseg: float, secoverlap: float, target_fs: float = 0.0):
        self.secperseg = secperseg
        self.secoverlap = secoverlap
        self.target_fs = target_fs

    @property
    def name(self) -> str:
        return f"nufft_spectrogram({self.secperseg}s,overlap={self.secoverlap}s)"

    def transform(self, jerk: senpy.JerkData) -> senpy.SpectrogramResult:
        return senpy.compute_spectrogram_nufft(
            timestamps=jerk.timestamps_s,
            signal=jerk.jerk,
            secperseg=self.secperseg,
            secoverlap=self.secoverlap,
            target_fs=self.target_fs,
        )

    def plot_transform(self, X: senpy.JerkData, saveto: Path) -> senpy.SpectrogramResult:
        output = self.transform(X)
        pf.plot_output(output, freq_min=0.0, freq_max=None, saveto=saveto)
        return output


# Input: senpy.SpectrogramResult (sparse), Output: senpy.SpectrogramResult (dense uniform grid)
class RegulariseNUFFTGrid(ProcessingStep[senpy.SpectrogramResult, senpy.SpectrogramResult]):
    """Map sparse NUFFT spectrogram output onto a dense uniform time grid.

    The NUFFT backend skips any window with fewer than 4 samples, so recordings
    with gaps produce a sparse, shorter-than-expected time axis. This step
    reconstructs the expected uniform grid (0, hop, 2*hop, …, t_end) and fills
    positions that have no nearby NUFFT window with zero-power rows.

    This makes the NUFFT output shape-compatible with the standard spectrogram
    path (which always produces a full uniform grid because it resamples first).
    Gap positions get zero power, which is consistent with the PSG masking that
    already marks those epochs as -2.
    """

    def __init__(self, hop_seconds: float):
        self.hop_seconds = hop_seconds

    @property
    def name(self) -> str:
        return "regularise_nufft_grid"

    def transform(self, result: senpy.SpectrogramResult) -> senpy.SpectrogramResult:
        times = result.times   # sparse, relative to recording start
        Sxx = result.Sxx       # (T_sparse, F)

        if len(times) == 0:
            return result

        n_freqs = Sxx.shape[1]
        t_end = times[-1]
        hop = self.hop_seconds
        tol = hop / 2.0

        # Build the expected uniform grid
        expected_times = np.arange(0.0, t_end + tol, hop)

        # For each expected slot, find the nearest actual window
        dense_Sxx = np.zeros((len(expected_times), n_freqs), dtype=Sxx.dtype)
        for i, t_exp in enumerate(expected_times):
            dists = np.abs(times - t_exp)
            j = int(np.argmin(dists))
            if dists[j] <= tol:
                dense_Sxx[i] = Sxx[j]
            # else: gap — leave as zeros

        return senpy.SpectrogramResult(
            frequencies=result.frequencies,
            times=expected_times,
            Sxx=dense_Sxx,
        )


class AddSinusoidalNoise(ProcessingStep[senpy.AccelerometerData, Dict[tuple, senpy.AccelerometerData]]):
    def __init__(
        self, 
        noise_hz: List[float], 
        noise_amp: List[float], 
        noise_slope: List[float] = [0.1]
    ):
        self.noise_hz = noise_hz
        self.noise_amp = noise_amp
        self.noise_slope = noise_slope

    @property
    def name(self) -> str:
        return f"AddNoise(hz={self.noise_hz}, amp={self.noise_amp})"

    def transform(self, accel: senpy.AccelerometerData) -> Dict[tuple, senpy.AccelerometerData]:
        values = {}
        for freq in self.noise_hz:
            # Create orthogonal motion to combat frequency banding
            cos_time = 2 * np.pi * freq * accel.timestamps_s
            for amp in self.noise_amp:
                for slope in self.noise_slope:
                    accel_x = accel.x.copy() + (amp * np.cos(cos_time)) + (slope * accel.timestamps_s)
                    accel_y = accel.y.copy() + (amp * np.sin(cos_time)) + (slope * accel.timestamps_s)
                    
                    values[(freq, amp, slope)] = senpy.AccelerometerData(
                        timestamps_us=accel.timestamps_us,
                        x=accel_x,
                        y=accel_y,
                        z=accel.z
                    )
        return values


class DictWrapperStep(ProcessingStep[Dict[any, any], Dict[any, any]]):
    """
    Applies a wrapped ProcessingStep to every value in a dictionary.
    """
    def __init__(self, step: ProcessingStep):
        self.step = step

    @property
    def name(self) -> str:
        return f"DictMap({self.step.name})"

    def transform(self, X: Dict) -> Dict:
        return {k: self.step.transform(v) for k, v in X.items()}

    def plot_transform(self, X: Dict, saveto: Path) -> Dict:
        results = {}
        for k, v in X.items():
            # Generate a unique filename suffix based on the dict key (e.g., freq/amp params)
            suffix = "_".join(map(str, k))
            # Insert suffix before file extension: "plot.png" -> "plot_0.5_0.1.png"
            new_name = f"{saveto.stem}_{suffix}{saveto.suffix}"
            new_path = saveto.parent / new_name
            
            results[k] = self.step.plot_transform(v, saveto=new_path)
        return results

class FlattenDictStep(ProcessingStep[Dict[any, np.ndarray], np.ndarray]):
    def __init__(self, axis: int = -1):
        """
        Stacks values from a dictionary into a single numpy array.
        
        Args:
            axis: The axis in the result array along which the input arrays are stacked. 
                  -1 (default) creates a new last axis (Channels Last).
        """
        self.axis = axis

    @property
    def name(self) -> str:
        return f"FlattenDict(axis={self.axis})"

    def transform(self, X: Dict[any, np.ndarray], sort_key: None = None) -> np.ndarray:
        if not X:
            raise ValueError("Cannot flatten an empty dictionary.")

        # Sort keys to ensure deterministic channel ordering. 
        # (e.g. so (0.5, ...) always comes before (1.0, ...))
        sorted_keys = sorted(X.keys(), key=sort_key)
        arrays_to_stack = [X[k] for k in sorted_keys]

        # np.stack creates a new axis at the specified position.
        # If inputs are (A, B) and axis=-1, result is (A, B, M)
        return np.stack(arrays_to_stack, axis=self.axis)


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
    
    def flatten(self, inplace: bool = True) -> 'CompositeStep':
        flattened_steps = []
        for step in self.substeps:
            if isinstance(step, CompositeStep):
                flattened_steps.extend(step.flatten().substeps)
            else:
                flattened_steps.append(step)
        if inplace:
            self.substeps = flattened_steps
        flattened_obj = CompositeStep(substeps=flattened_steps)
        return flattened_obj
        

def make_jerk_spectrogram_features(
    sample_rate_hz: float,
    n_fft: int,
    hop_length: int,
    features: List[str],
    feature_kwargs: dict = {},
) -> CompositeStep:
    """Creates the chain: Jerk -> Spectrogram -> GetFeatures (No Resampling)"""
    cjerk = ComputeJerk()
    cspec = ComputeSpectrogram(
        sample_rate_hz=sample_rate_hz, n_fft=n_fft, hop_length=hop_length
    )
    spec_feat = GetFeatures(features=features, feature_kwargs=feature_kwargs)
    
    return CompositeStep(substeps=[cjerk, cspec, spec_feat])


def spectrogram_based_features(
    target_hz: float,
    n_fft: int,
    hop_length: int,
    features: List[str],
    feature_kwargs: dict = {},
) -> CompositeStep:
    """Standard pipeline: Resampling -> Jerk -> Spectrogram -> Features"""
    resampler = Resampling(target_hz=target_hz)

    # Reuse the new helper for the rest of the chain
    rest_of_pipeline = make_jerk_spectrogram_features(
        sample_rate_hz=target_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        features=features,
        feature_kwargs=feature_kwargs
    )

    return CompositeStep(substeps=[resampler, rest_of_pipeline])


def nufft_based_features(
    secperseg: float,
    secoverlap: float,
    features: List[str],
    target_fs: float = 0.0,
    feature_kwargs: dict = {},
) -> CompositeStep:
    """NUFFT pipeline: raw (N,4) → JerkNUFFT → NUFFTSpectrogram → Features.

    No resampling step — computes jerk directly on non-uniform timestamps
    and uses NUFFT to avoid spectral artifacts from interpolation.

    Args:
        secperseg: Window duration in seconds
        secoverlap: Overlap duration in seconds
        features: List of feature names to compute
        target_fs: Target sampling rate for frequency grid resampling (0 = no resampling)
        feature_kwargs: Additional kwargs for feature computation
    """
    cjerk = ComputeJerkNUFFT()
    cspec = ComputeSpectrogramNUFFT(secperseg=secperseg, secoverlap=secoverlap, target_fs=target_fs)
    regularise = RegulariseNUFFTGrid(hop_seconds=secperseg - secoverlap)
    spec_feat = GetFeatures(features=features, feature_kwargs=feature_kwargs)
    return CompositeStep(substeps=[cjerk, cspec, regularise, spec_feat])


def noise_augmented_features(
    target_hz: float,
    n_fft: int,
    hop_length: int,
    noise_kwargs: dict,
) -> CompositeStep:
    """
    Noise Pipeline: 
    Resampling -> AddNoise -> DictWrapper(Jerk -> Spectrogram -> Features)
    """
    # 1. Resampling (First, as usual)
    resampler = Resampling(target_hz=target_hz)

    # 2. Parse Noise Kwargs
    # Map JSON keys to class init args
    cnoise = AddSinusoidalNoise(
        noise_hz=noise_kwargs["frequencies_hz"],
        noise_amp=noise_kwargs["amplitudes"],
        noise_slope=noise_kwargs.get("noise_slope", [0.1])
    )

    # 3. Build the inner pipeline (Jerk -> Spec -> Features)
    # We extract the subconfig to determine which features to calculate
    subconfig = noise_kwargs.get("subconfig", {})
    sub_type = subconfig.get("type", "spectrogram") # e.g. "spectrogram"
    sub_kwargs = subconfig.get("kwargs", {})        # e.g. fmin, fmax

    # Note: If 'type' is 'spectrogram', we usually calculate 'spectrogram' feature.
    # If your subconfig strings differ from feature names, you might need a map here.
    feature_names = [sub_type] if isinstance(sub_type, str) else sub_type

    inner_pipeline = make_jerk_spectrogram_features(
        sample_rate_hz=target_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        features=feature_names,
        feature_kwargs=sub_kwargs
    )

    # 4. Wrap the inner pipeline so it applies to every noise variation
    wrapped_inner = DictWrapperStep(inner_pipeline)

    # 5. Flatten the dictionary into a single tensor (A, B, M)
    flatten_step = FlattenDictStep(axis=-1)

    return CompositeStep(substeps=[resampler, cnoise, wrapped_inner, flatten_step]).flatten()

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
                cache_name = cache_dir / get_features_cache_name(data_set.name, subject_id)
                if cache_name.exists():
                    print(f"[load_data] cache HIT: {cache_name}")
                    loaded_data.append(
                        NamedDF(
                            subject_id=subject_id,
                            data_set_name=data_set.name,
                            accel_df=None,
                            psg_df=None,
                        )
                    )
                    continue
            if cache_dir is not None:
                print(f"[load_data] cache MISS: {cache_name}")
            accel_df, psg_df = pds.get_subject_data(data_set, subject_id)
            id_str = f"{data_set.name} subject {subject_id}"
            if accel_df is None:
                print(
                    f"Skipping {id_str} due to missing accelerometer. PSG is {"also" if psg_df is None else "not"} missing."
                )
                continue
            elif  psg_df is None:
                print(
                    f"Skipping {id_str} due to missing PSG."
                )
                continue
            else:
                print(f"Data all loaded for {id_str}")
            
            # Handle dataset-specific preprocessing
            # TODO: there should be a data set config for this
            if "dreamt" in data_set.name:
                psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_DREAMT)
                accel_df.iloc[:, 1:] /= 64.0
            if ("hf" in data_set.name
                or "SURF" in data_set.name 
                or "Somerset" in data_set.name):
                psg_df = pds.psg_map(psg_df, mapping_dict=pds.PSG_MAPPING_NO_N4)
            if "weaver" in data_set.name:
                psg_df = pds.psg_map(psg_df, pds.PSG_MAPPING_WEAVER)
                if "L" in psg_df['PSG'].unique():
                    print("L remains")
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


def prepare_io(
    processing_config: ProcessingConfig,
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
) -> ModelIOBundle:
    """Extract features for all subjects, normalize, and combine into a ModelIOBundle.

    Per-subject unnormalized feature arrays are cached as NPZ files under
    ``feature_cache_dir / {fs}Hz /``. Normalization stats are computed across
    the full set of subjects via ``processing_config.fit_transform()``, so
    they match the training-set statistics exactly.

    Args:
        processing_config: Defines feature extraction, normalization, and padding.
            ``target_X_length`` must be set; ``target_Y_length`` defaults to
            ``target_X_length // 2`` when not set.
        data_tuples: Pre-loaded subject data (from ``load_data``). Subjects
            whose NPZ cache already exists have ``accel_df=None``; the cache
            is used directly for those subjects.
        feature_cache_dir: Base cache directory. The Hz-aware subdirectory
            (``{fs}Hz/``) is appended internally.
        plots: If True, save feature plots alongside cache files.
    """
    if feature_cache_dir is not None:
        feature_cache_dir = feature_cache_dir / f"{processing_config.fs}Hz"
        feature_cache_dir.mkdir(parents=True, exist_ok=True)

    all_features: List[Tuple[np.ndarray, str]] = []
    all_y: List[np.ndarray] = []
    all_datasets: List[str] = []
    all_subject_ids: List[str] = []

    for named_df in data_tuples:
        subject_id = named_df.subject_id
        dataset_name = named_df.data_set_name

        cache_path = None
        if feature_cache_dir is not None:
            cache_path = feature_cache_dir / get_features_cache_name(dataset_name, subject_id)

        if cache_path is not None and cache_path.exists():
            print(f"Loading cached features for {dataset_name} subject {subject_id}")
            bundle = ModelIOBundle.from_npz(cache_path)
            features = bundle.X[0]  # (T, F)
            y = bundle.y[0]         # (T,)
        else:
            aligned = align_and_mask(named_df)
            accel_np = aligned.accel_df.to_numpy()
            features = processing_config(accel_np, normalize=False, padding=False)
            y = aligned.psg_df[pds.PSG_COL].to_numpy()
            bundle = ModelIOBundle(
                X=features[None],
                y=y[None],
                time=None,
                datasets=np.array([dataset_name]),
                subject_ids=np.array([subject_id]),
            )
            if cache_path is not None:
                bundle.save_npz(cache_path)
                print(f"Cached features for {dataset_name} subject {subject_id}")
                if plots:
                    bundle.plot(
                        0,
                        saveto=cache_path.parent
                        / f"{dataset_name}_subject_{subject_id}_features.png",
                    )

        all_features.append((features, dataset_name))
        all_y.append(y)
        all_datasets.append(dataset_name)
        all_subject_ids.append(subject_id)

    # fit_transform: fits per-dataset norm stats, normalizes, pads → (B, target_X_length, F)
    X = processing_config.fit_transform(all_features)

    target_y = processing_config.target_Y_length
    if target_y is None:
        target_y = (
            processing_config.target_X_length // 2
            if processing_config.target_X_length
            else max(yi.shape[0] for yi in all_y)
        )
    y_padded = np.stack([
        utils.pad_or_truncate(yi, target_length=target_y, pad_value=-2, axis=0)
        for yi in all_y
    ])

    return ModelIOBundle(
        X=X,
        y=y_padded,
        time=None,
        datasets=np.array(all_datasets),
        subject_ids=np.array(all_subject_ids),
    )


def resolve_feature_cache_dir(
    processing_config: ProcessingConfig,
    feature_cache_dir: Path | None,
) -> Path | None:
    """Return the fully-resolved (type + Hz) feature cache directory.

    ``prepare_io`` appends ``{fs}Hz/`` itself, so pass the type-level
    directory here. Use this to tell ``load_data`` where to check for
    already-cached subjects before loading CSVs.
    """
    if feature_cache_dir is None:
        return None
    return feature_cache_dir / processing_config.type / f"{processing_config.fs}Hz"


def load_and_prepare(
    data_sets: List[pds.DataSetObject],
    processing_config: ProcessingConfig,
    feature_cache_dir: Path | None,
    plots: bool = True,
) -> ModelIOBundle:
    """Load raw data and prepare features in one call.

    Resolves the Hz-aware cache directory for ``load_data`` so already-cached
    subjects skip CSV loading, then delegates to ``prepare_io``.
    """
    load_cache_dir = resolve_feature_cache_dir(processing_config, feature_cache_dir)
    typed_cache_dir = (
        feature_cache_dir / processing_config.type
        if feature_cache_dir is not None
        else None
    )
    print(f"[load_and_prepare] cache_dir={load_cache_dir}")
    loaded_sets = load_data(data_sets, cache_dir=load_cache_dir)
    return prepare_io(
        processing_config=processing_config,
        data_tuples=loaded_sets,
        feature_cache_dir=typed_cache_dir,
        plots=plots,
    )
