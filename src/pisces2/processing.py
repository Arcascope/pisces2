"""Provides a set of preprocessing functions for use with models defined here. Users can combine these to form (pre)processing pipelines of their own design."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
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


def tuple_processing_with_caching(
    data_tuples: List[NamedDF],
    feature_cache_dir: Path | None,
    steps_and_features: CompositeStep,
    plots: bool = True,
    target_x_length: int = constants.MAX_INPUT_LEN,
    target_y_length: int | None = None,
    normalization_mode: str = "original_norm",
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
        normalization_mode=normalization_mode,
    )
    return combined_ios


def prepare_io(
    processing_type: str,
    data_tuples: List[NamedDF],
    feature_cache_dir: Optional[Path] = None,
    plots: bool = True,
    fs=32.0,
    window_seconds=32,
    window_step_seconds=15,
    target_x_length: int = constants.MAX_INPUT_LEN,
    target_y_length: int | None = None,
    processing_kwargs: dict = {},
) -> ModelIOBundle:
    if (kwarg_fs := processing_kwargs.get("fs")) is not None:
        print(f"!!! Overriding fs to {kwarg_fs}")
        fs = kwarg_fs

    # Include fs in the cache subdirectory so runs at different sampling
    # frequencies never share cached feature files.
    if feature_cache_dir is not None:
        feature_cache_dir = feature_cache_dir / f"{fs}Hz"

    overlap_seconds = window_seconds - window_step_seconds
    window_length = int(fs * window_seconds)
    window_hop = int(fs * window_step_seconds)

    # Logic to choose the pipeline
    if processing_type == "noise_added":
        steps = noise_augmented_features(
            target_hz=fs,
            n_fft=window_length,
            hop_length=window_hop,
            noise_kwargs=processing_kwargs
        )
    else:
        # Standard behavior (comma separated feature list)
        steps = spectrogram_based_features(
            target_hz=fs,
            n_fft=window_length,
            hop_length=window_hop,
            features=processing_type.split(","),
            feature_kwargs=processing_kwargs,
        )

    # Note: logic for tuple_processing_with_caching remains untouched as requested.
    # Warning: If steps returns a Dict (from noise_added), the current 
    # tuple_processing_with_caching will fail when creating ModelIOBundle
    # because it expects a numpy array. You will likely need to handle 
    # the Dict output (flattening it) inside tuple_processing_with_caching 
    # or add a FlattenDictStep to the end of the pipeline.

    normalization_mode = processing_kwargs.get("normalization_mode", "original_norm")
    io_bundle = tuple_processing_with_caching(
        data_tuples=data_tuples,
        feature_cache_dir=feature_cache_dir,
        steps_and_features=steps,
        plots=plots,
        target_x_length=target_x_length,
        target_y_length=target_y_length,
        normalization_mode=normalization_mode,
    )

    return io_bundle


def resolve_feature_cache_dir(
    processing_type: str,
    feature_cache_dir: Path | None,
    processing_kwargs: dict = {},
) -> Path | None:
    """Return the Hz-aware feature cache directory.

    Both ``load_data`` and ``prepare_io`` need to agree on where cached
    feature files live.  ``prepare_io`` appends ``{fs}Hz/`` internally,
    so callers that want to pass the resolved path to ``load_data`` (to
    skip raw-data loading for already-cached subjects) should use this
    helper.
    """
    if feature_cache_dir is None:
        return None
    fs = processing_kwargs.get("fs", 32.0)
    return feature_cache_dir / processing_type / f"{fs}Hz"


def load_and_prepare(
    data_sets: List[pds.DataSetObject],
    processing_type: str,
    processing_kwargs: dict,
    feature_cache_dir: Path | None,
    target_x_length: int = constants.MAX_INPUT_LEN,
    target_y_length: int | None = None,
    plots: bool = True,
) -> ModelIOBundle:
    """Load raw data and prepare features in one call.

    Correctly resolves the Hz-aware cache directory for both the raw-data
    loading step (``load_data``) and the feature-computation step
    (``prepare_io``), so cached features are always found.
    """
    # Prefix with processing_type to match CVOrchestrator.feature_cache_dir
    typed_cache_dir = (
        feature_cache_dir / processing_type
        if feature_cache_dir is not None
        else None
    )
    load_cache_dir = resolve_feature_cache_dir(
        processing_type=processing_type,
        feature_cache_dir=feature_cache_dir,
        processing_kwargs=processing_kwargs,
    )
    print(f"[load_and_prepare] load_cache_dir={load_cache_dir}")
    loaded_sets = load_data(data_sets, cache_dir=load_cache_dir)
    return prepare_io(
        processing_type=processing_type,
        processing_kwargs=processing_kwargs,
        data_tuples=loaded_sets,
        feature_cache_dir=typed_cache_dir,
        target_x_length=target_x_length,
        target_y_length=target_y_length,
        plots=plots,
    )
