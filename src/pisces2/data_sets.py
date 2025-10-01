import os
import re
import warnings
import logging

from .constants import *
from pathlib import Path
from dataclasses import dataclass
from scipy import signal, ndimage
from collections import defaultdict
from pisces2.arcana import IdExtractor
from typing import DefaultDict, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import numpy as np


def determine_header_rows_and_delimiter(
    filename: Path | str,
) -> Tuple[Optional[int], Optional[str]]:
    """
    Given a filename pointing at a CSV files, decides:
     * how many header lines there are (based on first line starting with a digit)
     * the delimiter-- right now tries whitespace and comma

    Returns one of:
     - (number of header rows, column delimiter),
     - (number of header rows, None) if the delimiter could not be inferred,
     - (None, None) if CSV has no numerical rows,

    :param filename: CSV Path or filepath literal
    :return: header and delimiter information, if possible.
    """
    MAX_ROWS = 100  # if you don't have data within first 100 lines, exit.
    header_row_count = 0
    with open(filename) as f:
        header_found = False
        line = ""  # modified in while below

        # Search over lines until we find one starting with a digit
        while not header_found:
            line = f.readline()
            if line == "":  # last line of file reached
                return None, None
            line = line.strip()
            try:
                # handle negative start times
                int(line[0]) if line[0] != "-" else int(line[:2])
                header_found = True
            except ValueError:
                header_row_count += 1
            except IndexError:
                header_row_count += 1

            # guard against infinite loop
            if header_row_count >= MAX_ROWS:
                return None, None

        # Now try splitting that first line of data
        delim_guesses = [" ", ",", ", "]

        for guess in delim_guesses:
            try:
                comps = line.split(guess)  # whitespace separated?
                float(comps[0])
                return header_row_count, guess
            except ValueError:
                continue
        return header_row_count, None


class DataSetObject:
    FEATURE_PREFIX = "cleaned_"

    # Set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(LOG_LEVEL)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    def __init__(self, name: str, path: Path):
        self.name = name
        self.path = path
        self.ids: List[str] = []

        # keeps track of the files for each feature and user
        # eg:
        # {
        #     'psg': {
        #         '001': '001_psg.csv',
        #         '002': '002_psg.csv',
        #     },
        #     'eeg': {
        #         '001': '001_eeg.csv',
        #         '002': '002_eeg.csv',
        #     }
        # }
        self._feature_map: DefaultDict[str, Dict[str, str]] = defaultdict(dict)
        # mirrors the structure of _feature_map, but stores the dataframes instead of file names
        self._feature_cache: DefaultDict[str, Dict[str, pd.DataFrame]] = defaultdict(
            dict
        )

    @property
    def features(self) -> List[str]:
        # unique union of features cache and map, since sometimes these get out of sync.
        # eg when making a new data set in code, assigning dataframes.
        return list(
            set(list(self._feature_cache.keys()) + list(self._feature_map.keys()))
        )

    def __str__(self):
        return f"{self.name}: {self.path}"

    def drop_feature_data(self, feature: str, id: str):
        if feature not in self.features:
            warnings.warn(f"Feature {feature} not found in {self.name}.")
        self._feature_cache[feature].pop(id, None)

    def get_feature_data(
        self,
        feature: str,
        id: str,
        keep_in_memory: bool = True,  # should the data be kept in memory? Setting to False is useful when processing large datasets, so the data is discarded once loaded for processing.
    ) -> pd.DataFrame | None:
        if feature not in self.features:
            warnings.warn(
                f"Feature {feature} not found in {self.name}. Returning None."
            )
            return None
        if id not in self.ids:
            warnings.warn(f"ID {id} not found in {self.name}")
            return None
        if (df := self._feature_cache[feature].get(id)) is None:
            file = self.get_filename(feature, id)
            if not file:
                return None
            self.logger.debug(f"Loading {file}")
            try:
                n_rows, delimiter = determine_header_rows_and_delimiter(file)
                df = pd.read_csv(
                    file,
                    header=0 if n_rows > 0 else None,
                    skiprows=max(n_rows - 1, 0),
                    sep=delimiter,
                )
            except Exception as e:
                warnings.warn(f"Error reading {file}:\n{e}")
                return None
            # sort by time when loading
            df = df.sort_values(by=df.columns[0])
            if keep_in_memory:
                self._feature_cache[feature][id] = df
        return df

    def get_filename(self, feature: str, id: str) -> Path | None:
        feature_ids = self._feature_map.get(feature)
        if feature_ids is None:
            # raise ValueError(f"Feature {feature_ids} not found in {self.name}")
            print(f"Feature {feature_ids} not found in {self.name}")
            return None
        file = feature_ids.get(id)
        if file is None:
            # raise ValueError
            print(f"ID {id} not found in {self.name}")
            return None
        return self.get_feature_path(feature).joinpath(file)

    def get_feature_path(self, feature: str) -> Path:
        return self.path.joinpath(self.FEATURE_PREFIX + feature)

    def _extract_ids(
        self, files: List[str], id_template: str | None, id_symbol: str
    ) -> List[str]:
        return IdExtractor().extract_ids(files, id_template, id_symbol)

    def add_feature_files(
        self,
        feature: str,
        files: Iterable[str],
        id_template: str | None,
        id_symbol: str,
    ):
        if feature not in self.features:
            self.logger.debug(f"Adding feature {feature} to {self.name}")
            self._feature_map[feature] = {}
        # use a set for automatic deduping
        deduped_ids = set(self.ids)
        extracted_ids = sorted(self._extract_ids(files, id_template, id_symbol))
        files = sorted(list(files))
        # print('# extracted_ids:', len(extracted_ids))
        for id, file in zip(extracted_ids, files):
            # print('adding data for id:', id, 'file:', file)
            self._feature_map[feature][id] = file
            # set.add only adds the value if it's not already in the set
            deduped_ids.add(id)
        self.ids = sorted(list(deduped_ids))

    def get_feature_files(self, feature: str) -> Dict[str, str]:
        return {k: v for k, v in self._feature_map[feature].items()}

    def get_id_files(self, id: str) -> Dict[str, str]:
        return {k: v[id] for k, v in self._feature_map.items()}

    def load_feature_data(
        self, feature: str | None, id: str | None
    ) -> Dict[str, np.ndarray]:
        if feature not in self.features:
            raise ValueError(f"Feature {feature} not found in {self.name}")

    @classmethod
    def find_data_sets(
        cls, root: str | Path, try_parse: bool = True
    ) -> Dict[str, "DataSetObject"]:
        root = str(root).replace("\\", "/")  # Use consistent separators

        feature_dir_regex = rf".*/(.+)/{cls.FEATURE_PREFIX}(.+)/?"

        data_sets: Dict[str, DataSetObject] = {}
        for root_dir, dirs, files in os.walk(root, followlinks=True):
            normalized_root_dir = root_dir.replace("\\", "/")
            if root_match := re.match(feature_dir_regex, normalized_root_dir):
                data_set_name = root_match.group(1)
                feature_name = root_match.group(2)
                if (data_set := data_sets.get(data_set_name)) is None:
                    data_set = DataSetObject(data_set_name, Path(root_dir).parent)
                    data_set._feature_map[feature_name] = {}
                    data_sets[data_set.name] = data_set
                else:
                    data_sets[data_set_name]._feature_map[feature_name] = {}
        if try_parse:
            for data_set in data_sets.values():
                data_set.parse_data()
        return data_sets

    def parse_data(
        self,
        ignore_startswith: List = ["."],  # Ignore files starting with these strings
        ignore_endswith: List = [".tmp"],  # Ignore files ending with these strings
        id_templates: (
            Dict[str, str] | str | None
        ) = None,  # The template for extracting IDs from the file names. A template per feature can be provided as a dictionary
        id_symbol: str = "<<ID>>",
    ):
        """Analyzes the files found within a data set and extracts the IDs and file names for each feature. If your data set appears to have no data or `.ids` is empty, you probably need to call this function on the set."""
        for feature in self.features:
            feature_path = self.get_feature_path(feature)
            if not feature_path.exists():
                warnings.warn(f"Feature path {feature_path} not found.")
                continue
            files = [f.name for f in feature_path.iterdir() if f.is_file()]
            relevant_files = []
            for f in files:
                ignore_start = any(f.startswith(prefix) for prefix in ignore_startswith)
                ignore_end = any(f.endswith(suffix) for suffix in ignore_endswith)
                if ignore_start or ignore_end:
                    continue
                relevant_files.append(f)
            if isinstance(id_templates, dict):
                id_template = id_templates[feature]
            else:
                id_template = id_templates
            self.add_feature_files(feature, relevant_files, id_template, id_symbol)

    def set_feature_data(self, feature: str, id: str, data: pd.DataFrame):
        self._feature_cache[feature][id] = data

    def save_feature_data(self, feature: str, id: str, path: Path):
        data = self.get_feature_data(feature, id)
        if data is None:
            warnings.warn(f"No data found for {feature} and {id}")
            return
        data.write_csv(path)

    def save_set(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        for feature in self.features:
            feature_path = path.joinpath(self.FEATURE_PREFIX + feature)
            feature_path.mkdir(parents=True, exist_ok=True)
            for id in self.ids:
                data = self.get_feature_data(feature, id)
                if data is None:
                    warnings.warn(f"No data found for {feature} and {id}")
                    continue
                data.write_csv(feature_path.joinpath(f"{id}.csv"))


def check_duplicate_timestamps(
    df: pd.DataFrame, timestamp_col: str = TIMESTAMP_COL
) -> pd.DataFrame:
    """
    Returns a DataFrame of timestamp values that are duplicated in the input.
    Useful for diagnosing issues with interpolation or resampling.
    """
    return df[df[timestamp_col].duplicated()]


def get_subject_data(data: DataSetObject, subject_id: str):
    accelerometer_data = data.get_feature_data("accelerometer", subject_id)
    if accelerometer_data is not None:
        accelerometer_data.columns = [TIMESTAMP_COL, X_COL, Y_COL, Z_COL]
    psg_data = data.get_feature_data("psg", subject_id)
    if psg_data is not None:
        psg_data.columns = [TIMESTAMP_COL, PSG_COL]

    return accelerometer_data, psg_data


def resample_accelerometer_data(
    acc_raw: pd.DataFrame,
    every_ms: float,
    start_timestamp: Optional[float] = None,
    end_timestamp: Optional[float] = None,
    timestamp_col: str = TIMESTAMP_COL,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
    acc_g_factor: float = 1.0,
) -> pd.DataFrame:
    """
    Resample accelerometer data to a fixed frequency, interpolating missing values.
    This function assumes the input DataFrame has columns for timestamps, x, y, and z accelerometer data.
    Timestamps should be in seconds, and the output will also have timestamps in seconds.
    """
    x = np.nan_to_num(acc_raw[x_col].values)
    y = np.nan_to_num(acc_raw[y_col].values)
    z = np.nan_to_num(acc_raw[z_col].values)
    t = acc_raw[timestamp_col].values

    if start_timestamp is None:
        start_timestamp = min(t)
    if end_timestamp is None:
        end_timestamp = max(t)

    # end = 18990.0, start = 0.0
    print("start: ", start_timestamp, " end: ", end_timestamp)
    # 18990 * 1000 / (31.25) = 607_680
    print("every_ms: ", every_ms)
    num_samples = int((end_timestamp - start_timestamp) * 1000 / every_ms)
    t_new = np.linspace(start_timestamp, end_timestamp, num_samples)

    x = np.interp(t_new, t, x)
    y = np.interp(t_new, t, y)
    z = np.interp(t_new, t, z)
    t = t_new

    return pd.DataFrame(
        {
            timestamp_col: t,
            x_col: x * acc_g_factor,
            y_col: y * acc_g_factor,
            z_col: z * acc_g_factor,
        }
    )


def resample_psg_data(
    psg_raw: pd.DataFrame,
    every_ms: int,
    start_timestamp: Optional[float] = None,
    end_timestamp: Optional[float] = None,
    timestamp_col: str = TIMESTAMP_COL,
) -> pd.DataFrame:
    """
    Resample PSG data to a fixed frequency, interpolating missing values.
    This function assumes the input DataFrame has a column for timestamps and a column for PSG data.
    Timestamps should be in seconds, and the output will also have timestamps in seconds.
    """
    psg = np.nan_to_num(psg_raw[PSG_COL].values)
    t = psg_raw[timestamp_col].values

    if start_timestamp is None:
        start_timestamp = min(t)
    if end_timestamp is None:
        end_timestamp = max(t)

    num_samples = int((end_timestamp - start_timestamp) * 1000 / every_ms)
    t_new = np.linspace(start_timestamp, end_timestamp, num_samples)

    psg = np.interp(t_new, t, psg)
    t = t_new

    return pd.DataFrame(
        {
            timestamp_col: t,
            PSG_COL: psg,
        }
    )


def calculate_norm(
    accelerometer_data: pd.DataFrame,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
) -> pd.DataFrame:
    """
    Calculate the norm of the accelerometer data.
    """
    return np.sqrt(
        accelerometer_data[x_col] ** 2
        + accelerometer_data[y_col] ** 2
        + accelerometer_data[z_col] ** 2
    )


def calculate_jerk(
    accelerometer_data: pd.DataFrame,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    z_col: str = Z_COL,
) -> pd.DataFrame:
    """
    Calculate the jerk of the accelerometer data.
    Jerk is the derivative of acceleration.
    """
    diff_x = accelerometer_data[x_col].diff().fillna(0)
    diff_y = accelerometer_data[y_col].diff().fillna(0)
    diff_z = accelerometer_data[z_col].diff().fillna(0)
    return np.sqrt(diff_x**2 + diff_y**2 + diff_z**2)


def calculate_spectrogram(
    data: np.ndarray,
    data_sampling_frequency: float,
    samples_per_segment: int,
    samples_overlap: int,
    window: str = "hann",
    return_onesided: bool = True,
    mode: str = "magnitude",
    scaling: str = "density",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the spectrogram of the accelerometer data.
    """
    f, t, Sxx = signal.spectrogram(
        data,
        fs=data_sampling_frequency,
        nperseg=samples_per_segment,
        noverlap=samples_overlap,
        window=window,
        return_onesided=return_onesided,
        mode=mode,
        scaling=scaling,
    )
    return f, t, Sxx


def rescale_spectrogram(
    Sxx: np.ndarray,
    axis=0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """
    Rescale the spectrogram
    """
    return Sxx / np.maximum(Sxx.max(axis=axis, keepdims=True), epsilon)


def find_spectrogram_peaks(
    power_spectrum: np.ndarray,
    n_timepoints: int,
    prominence_threshold: float = 0.2,
) -> np.ndarray:

    peak_idx = np.zeros(n_timepoints, dtype=int)
    for i in range(n_timepoints):
        peaks, _ = signal.find_peaks(
            power_spectrum[:, i], prominence=prominence_threshold
        )
        if len(peaks) > 0:
            peak_idx[i] = peaks[np.argmax(power_spectrum[:, i][peaks])]
        else:
            peak_idx[i] = 0
    return peak_idx


def smooth_spectrogram_peaks(
    spectrogram_peaks: np.ndarray,
    sampling_rate: float,
    max_change_per_sec: float = 10.0,
    filter_sigma: float = 2.0,
) -> np.ndarray:
    """
    Smooth the spectrogram peaks using a Gaussian filter,
    then enforce a maximum allowable rate of change per second.

    Parameters:
        spectrogram_peaks: array of peak values (e.g., heart rate in BPM)
        max_change_per_sec: maximum allowed delta in BPM per second
        sampling_rate: frequency at which spectrogram peaks are sampled (Hz)
        filter_sigma: standard deviation for Gaussian filter

    Returns:
        np.ndarray: smoothed peak signal
    """
    # Smooth using Gaussian filter
    smoothed = ndimage.gaussian_filter1d(spectrogram_peaks, sigma=filter_sigma)

    # Apply maximum change constraint (clamp derivative)
    max_delta = max_change_per_sec / sampling_rate
    constrained = smoothed.copy()
    for i in range(1, len(smoothed)):
        delta = constrained[i] - constrained[i - 1]
        if np.abs(delta) > max_delta:
            constrained[i] = constrained[i - 1] + np.sign(delta) * max_delta
    return constrained


def align_trim(
    accelerometer_data: pd.DataFrame,
    psg_data: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align and trim accelerometer and PSG data based on their timestamps.
    This function finds the overlapping time section between the two datasets and trims them accordingly.
    """
    # Sort both datasets by timestamp
    accelerometer_data = accelerometer_data.sort_values(by=timestamp_col)
    psg_data = psg_data.sort_values(by=timestamp_col)
    # Trim data to common time range
    start_time = max(
        PSG_DT * round(accelerometer_data[timestamp_col].iloc[0] / PSG_DT),
        psg_data[timestamp_col].iloc[0],
    )
    end_time = min(
        PSG_DT * round(accelerometer_data[timestamp_col].iloc[-1] / PSG_DT),
        psg_data[timestamp_col].iloc[-1],
    )
    print(f"Trimming data to common time range: {start_time} to {end_time}")
    print(
        f"Accelerometer range: {accelerometer_data[timestamp_col].iloc[0]} to {accelerometer_data[timestamp_col].iloc[-1]}"
    )
    print(
        f"PSG range: {psg_data[timestamp_col].iloc[0]} to {psg_data[timestamp_col].iloc[-1]}"
    )
    psg_data = psg_data[
        (psg_data[timestamp_col] >= start_time) & (psg_data[timestamp_col] <= end_time)
    ]
    psg_start_time = psg_data[timestamp_col].iloc[0]
    psg_end_time = psg_data[timestamp_col].iloc[-1]

    accelerometer_data = accelerometer_data[
        (accelerometer_data[timestamp_col] >= start_time)
        & (accelerometer_data[timestamp_col] <= end_time)
    ]

    print(
        "UPdated accelerometer range: ",
        accelerometer_data[timestamp_col].iloc[0],
        " to ",
        accelerometer_data[timestamp_col].iloc[-1],
    )
    print(
        "Updated PSG range: ",
        psg_data[timestamp_col].iloc[0],
        " to ",
        psg_data[timestamp_col].iloc[-1],
    )

    return accelerometer_data, psg_data


def mask_data(
    accelerometer_data: pd.DataFrame,
    psg_data: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
    psg_dt: int = PSG_DT,  # seconds, the duration of each PSG sample
    minimum_accel_samples_per_psg: int = MINIMUM_ACCEL_SAMPLES_PER_PSG,
    psg_col: str = PSG_COL,  # column in psg_data to mask
) -> pd.DataFrame:
    """
    Mask accelerometer data based on PSG data.
    Assumes that PSG and accelerometer data have been aligned and trimmed.
    """
    masks_added = 0
    for tidx, psg_time in enumerate(psg_data[timestamp_col]):
        accel_window = accelerometer_data[
            (accelerometer_data[timestamp_col] >= psg_time)
            & (accelerometer_data[timestamp_col] < psg_time + psg_dt)
        ]
        if len(accel_window) < minimum_accel_samples_per_psg:
            extra_mask_minutes = 1.5
            extra_mask_idx = extra_mask_minutes * 60 // psg_dt
            start = max(0, tidx - extra_mask_idx)
            end = min(len(psg_data) - 1, tidx + extra_mask_idx)
            psg_data.loc[start:end, psg_col] = PSG_MASK
            masks_added += 1
    print(f"Added {masks_added} masks to PSG data.")
    return psg_data


def psg_map(
    psg_data: pd.DataFrame,
    mapping_dict: Dict[str, int],
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
) -> pd.DataFrame:
    """
    Convert PSG data to Wake Light Deep REM labels.
    - Wake => Wake
    - (1, 2) N1, N2 => Light
    - (3) N3 => Deep
    - (5) REM => REM
    - PSG_MASK => PSG_MASK (masked data)
    Assumes that PSG data has been masked.
    """
    psg_data[psg_col] = psg_data[psg_col].map(mapping_dict).fillna(psg_mask).astype(int)
    return psg_data


def psg_to_wnr(
    psg_data: pd.DataFrame,
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
    mapping_dict: Dict[str, int] = PSG_MAPPING_WNR,
) -> pd.DataFrame:
    """
    Convert PSG data to Wake Light Deep REM labels.
    - Wake => Wake
    - (1, 2) N1, N2 => Light
    - (3) N3 => Deep
    - (5) REM => REM
    - PSG_MASK => PSG_MASK (masked data)
    Assumes that PSG data has been masked.
    """
    return psg_map(
        psg_data,
        mapping_dict=mapping_dict,
        psg_col=psg_col,
        psg_mask=psg_mask,
    )


def psg_to_wldr(
    psg_data: pd.DataFrame,
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
    mapping_dict: Dict[str, int] = PSG_MAPPING_WLDR,
) -> pd.DataFrame:
    """
    Convert PSG data to Wake Light Deep REM labels.
    - Wake => Wake
    - (1, 2) N1, N2 => Light
    - (3) N3 => Deep
    - (5) REM => REM
    - PSG_MASK => PSG_MASK (masked data)
    Assumes that PSG data has been masked.
    """
    return psg_map(
        psg_data,
        mapping_dict=mapping_dict,
        psg_col=psg_col,
        psg_mask=psg_mask,
    )


def psg_to_sleep_wake(
    psg_data: pd.DataFrame,
    psg_col: str = PSG_COL,  # column in psg_data to mask
    psg_mask: int = PSG_MASK,  # value used to mask PSG data
    sleep_class_label: int = SLEEP_CLASS_LABEL,  # class label for sleep
    wake_class_label: int = WAKE_CLASS_LABEL,  # class label for wake
) -> pd.DataFrame:
    """
    Convert PSG data to sleep/wake labels.
    Assumes that PSG data has been masked.
    """
    # any value larger or equal than 1 is sleep, if 0 is wake, if psg_mask then value stays
    psg_data_copy = psg_data.copy()
    psg_data_copy[psg_col] = np.where(
        psg_data[psg_col] >= 1,
        sleep_class_label,
        np.where(psg_data[psg_col] == 0, wake_class_label, psg_mask),
    )
    return psg_data_copy


def map_psg_to_numeric_dreamt(
    psg_raw: pd.DataFrame,
    psg_col: str = PSG_COL,
    psg_mask: int = PSG_MASK,
    mapping_dict: Dict[str, int] = PSG_MAPPING_DREAMT,
) -> pd.DataFrame:
    """
    Map the PSG data to numeric values.
    """
    return psg_map(
        psg_raw,
        mapping_dict=mapping_dict,
        psg_col=psg_col,
        psg_mask=psg_mask,
    )


def map_psg_to_numeric_hf_disordered(
    psg_raw: pd.DataFrame,
    psg_col: str = PSG_COL,
    psg_mask: int = PSG_MASK,
    mapping_dict: Dict[str, int] = PSG_MAPPING_NO_N4,
) -> pd.DataFrame:
    """
    Map the PSG data to numeric values.
    """
    return psg_map(
        psg_raw,
        mapping_dict=mapping_dict,
        psg_col=psg_col,
        psg_mask=psg_mask,
    )


def compute_motion_rates(
    accelerometer_data: pd.DataFrame,
    data_sampling_frequency: float,
    nfft: int = None,
    noverlap: int = None,
    seconds_per_fft_window: float = 30.0,
    seconds_per_overlap: float = 15.0,
    freq_sum_smoothing: float = 1.0,
    spectrogram_smoothing: list[float, float] = (1.0, 2.0),
    breathing_range=(9 / 60, 25 / 60),  # Hz
    hr_range=(30 / 60, 120 / 60),  # Hz
    hr_max_change_per_second_smoothing=15,
    br_max_change_per_second_smoothing=7.5,
    smooth_HR_spectrogram: bool = True,
    smooth_BR_spectrogram: bool = False,
    x_col=X_COL,
    y_col=Y_COL,
    z_col=Z_COL,
):
    jerk = calculate_jerk(
        accelerometer_data,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
    )

    samples_per_segment = (
        nfft
        if nfft is not None
        else int(seconds_per_fft_window * data_sampling_frequency)
    )
    samples_overlap: int = (
        noverlap
        if noverlap is not None
        else int(seconds_per_overlap * data_sampling_frequency)
    )

    time_resolution = (
        nfft / data_sampling_frequency if nfft is not None else seconds_per_fft_window
    )

    f_full, t_spec, Sxx_full = calculate_spectrogram(
        jerk,
        data_sampling_frequency=data_sampling_frequency,
        samples_per_segment=samples_per_segment,
        samples_overlap=samples_overlap,
    )
    print(
        f"NFFT: {samples_per_segment} OVERLAP: {samples_overlap} DT: {t_spec[1] - t_spec[0]}"
    )
    p_full = Sxx_full

    freq_sum = np.sum(Sxx_full, axis=0)
    freq_sum -= np.median(freq_sum)
    freq_sum[freq_sum < 0] = 0  # Ensure non-negative
    freq_sum[freq_sum < np.percentile(freq_sum, 10)] = 0  # Remove low values

    breathing_mask = (f_full >= breathing_range[0]) & (f_full <= breathing_range[1])
    hr_mask = (f_full >= hr_range[0]) & (f_full <= hr_range[1])

    # Process heart rate
    f_hr = f_full[hr_mask]
    Sxx_hr = Sxx_full[hr_mask, :]
    p_hr = rescale_spectrogram(Sxx_hr)
    if smooth_HR_spectrogram:
        p_hr = ndimage.gaussian_filter(p_hr, sigma=spectrogram_smoothing)

    HR_prominence_threshold = (p_hr.max() - p_hr.min()) * 0.1
    HR_idx = find_spectrogram_peaks(
        p_hr, len(t_spec), prominence_threshold=HR_prominence_threshold
    )
    HR = 60 * f_hr[HR_idx]
    HR_smooth = smooth_spectrogram_peaks(
        HR,
        max_change_per_sec=hr_max_change_per_second_smoothing,
        sampling_rate=1 / time_resolution,
    )

    # Process breathing rate
    f_breathing = f_full[breathing_mask]
    Sxx_breathing = Sxx_full[breathing_mask, :]
    p_breathing = rescale_spectrogram(Sxx_breathing)
    if smooth_BR_spectrogram:
        p_breathing = ndimage.gaussian_filter(p_breathing, sigma=spectrogram_smoothing)

    BR_prominence_threshold = (p_breathing.max() - p_breathing.min()) * 0.1
    BR_idx = find_spectrogram_peaks(
        p_breathing, len(t_spec), prominence_threshold=BR_prominence_threshold
    )
    BR = 60 * f_breathing[BR_idx]
    BR_smooth = smooth_spectrogram_peaks(
        BR,
        max_change_per_sec=br_max_change_per_second_smoothing,
        sampling_rate=1 / time_resolution,
    )

    return {
        "t_spec": t_spec,
        "f_full": f_full,
        "p_full": p_full,
        "f_hr": f_hr,
        "p_hr": p_hr,
        "f_breathing": f_breathing,
        "p_breathing": p_breathing,
        "freq_sum": freq_sum,
        "BR_smooth": BR_smooth,
        "HR_smooth": HR_smooth,
        "breathing_range": breathing_range,
        "hr_range": hr_range,
        "fs": data_sampling_frequency,
    }


def calculate_motion_std(
    HR: np.ndarray,
    BR: np.ndarray,
    window_minutes: float = 5.0,
    seconds_per_window: float = 30.0,
) -> Dict[str, np.ndarray]:
    """
    Calculate the standard deviation of heart rate and breathing rate.
    """
    window_idx = int(window_minutes * 60 / seconds_per_window)
    BR_std = np.array(
        [np.std(BR[max(0, i - window_idx) : i + window_idx]) for i in range(len(BR))]
    )
    HR_std = np.array(
        [np.std(HR[max(0, i - window_idx) : i + window_idx]) for i in range(len(HR))]
    )
    return {"HR_std": HR_std, "BR_std": BR_std}


def align_labels(
    num_class_resolved_psg: pd.DataFrame,
    t_spec: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    aligned_labels = []
    psg_times = num_class_resolved_psg[TIMESTAMP_COL].to_numpy()
    mapped_labels = num_class_resolved_psg[PSG_COL].to_numpy()

    return mapped_labels

    non_masked_labels = mapped_labels != PSG_MASK
    psg_dt = psg_times[1] - psg_times[0]
    psg_times -= psg_times[0]  # Normalize to start at 0
    t_spec -= t_spec[0]  # Normalize feature times to start at 0
    t_spec_dt = t_spec[1] - t_spec[0]
    aligned_labels = np.full_like(t_spec, fill_value=PSG_MASK, dtype=int)
    if psg_dt % t_spec_dt == 0:
        n_repeat = psg_dt // t_spec_dt
        print(
            f"PSG dt {psg_dt}={n_repeat} * {t_spec_dt}, aligning labels by repeating {n_repeat}x"
        )
        aligned_labels = np.repeat(mapped_labels, n_repeat)
        aligned_labels = aligned_labels[
            : len(t_spec)
        ]  # Trim to match feature length, repeat might not be exactly divisible
    else:
        for idx, ft in enumerate(t_spec):
            # See how many PSG labels are between the current feature time and the next one, if idx is < end
            if idx < len(t_spec) - 1:
                next_ft = t_spec[idx + 1]
                # Find the indices of PSG labels that fall within this range
                mask = (psg_times >= ft) & (psg_times < next_ft)
                if np.any(mask):
                    # If there are any labels, take the most common one
                    label_counts = np.bincount(
                        mapped_labels[mask & non_masked_labels], minlength=num_classes
                    )
                    aligned_labels[idx] = np.argmax(label_counts)
                elif (
                    insert_time := np.searchsorted(psg_times, ft, side="right")
                ) < len(psg_times):
                    # If no labels, take the label at the next time point
                    next_label = mapped_labels[insert_time]
                    aligned_labels[idx] = next_label
            else:
                # For the last feature time, take the tail
                mask = psg_times >= ft
                if np.any(mask):
                    label_counts = np.bincount(
                        mapped_labels[mask & non_masked_labels], minlength=num_classes
                    )
                    aligned_labels[idx] = np.argmax(label_counts)
                elif (
                    insert_time := np.searchsorted(psg_times, ft, side="right")
                ) < len(psg_times):
                    next_label = mapped_labels[insert_time]
                    aligned_labels[idx] = next_label
    return aligned_labels


@dataclass
class MotionExtraction:
    features: np.ndarray
    labels: np.ndarray
    feature_time: np.ndarray
    psg_df: pd.DataFrame
    accel_df: pd.DataFrame
    jerk_spectrogram: np.ndarray | None = None
    spectrogram_time: np.ndarray | None = None


def extract_motion(
    raw_accelerometer_data: pd.DataFrame,
    raw_psg_data: pd.DataFrame,
    acc_g_factor: float = 1.0,
    mask_psg: bool = True,
    resampling_frequency: float = 50.0,
    seconds_per_window: float = 30,
    nfft: Optional[int] = None,
    noverlap: Optional[int] = None,
    sleep_class_label: int = SLEEP_CLASS_LABEL,
    num_classes: int = 2,
    return_specgram: bool = False,
) -> MotionExtraction:
    sleep_class = (
        sleep_class_label if sleep_class_label is not None else SLEEP_CLASS_LABEL
    )
    wake_class = 1 - sleep_class
    # Align, trim, and resample accelerometer and PSG data
    trimmed_accelerometer_data, trimmed_psg_data = align_trim(
        raw_accelerometer_data,
        raw_psg_data,
    )
    start_resampling = trimmed_psg_data[TIMESTAMP_COL].min()
    end_resampling = trimmed_psg_data[TIMESTAMP_COL].max()
    print(f"Resampling data from {start_resampling} to {end_resampling} seconds")
    resampled_accelerometer_data = resample_accelerometer_data(
        trimmed_accelerometer_data,
        every_ms=1000 * 1 / resampling_frequency,
        acc_g_factor=acc_g_factor,
        start_timestamp=start_resampling,
        end_timestamp=end_resampling,
    )
    trimmed_psg_data = trimmed_psg_data
    print(
        "Resampled accelerometer data time span: ",
        resampled_accelerometer_data[TIMESTAMP_COL].iloc[0],
        " to ",
        resampled_accelerometer_data[TIMESTAMP_COL].iloc[-1],
    )
    print("N points:", len(resampled_accelerometer_data))
    print(
        "N 30 second epochs:",
        len(resampled_accelerometer_data) / (30 * resampling_frequency),
    )
    # Mask PSG data and convert to class labels
    masked_psg_data = (
        mask_data(
            raw_accelerometer_data,
            trimmed_psg_data,
        )
        if mask_psg
        else trimmed_psg_data
    )

    num_class_resolved_psg: np.ndarray
    if num_classes == 2:
        # repeat the cast here, since we un-mask pre and post sleep wake above
        num_class_resolved_psg = psg_to_sleep_wake(
            masked_psg_data,
            sleep_class_label=sleep_class,
            wake_class_label=wake_class,
        )
    elif num_classes == 3:
        num_class_resolved_psg = psg_to_wnr(masked_psg_data)
    elif num_classes == 4:
        num_class_resolved_psg = psg_to_wldr(masked_psg_data)
    else:
        raise ValueError(
            f"Unsupported number of classes: {num_classes}. "
            "Supported values are 2 (Sleep/Wake), 3 (Wake/Non-REM/REM), and 4 (Wake/Light/Deep/REM)."
        )

    results = compute_motion_rates(
        resampled_accelerometer_data,
        data_sampling_frequency=resampling_frequency,
        nfft=nfft,
        noverlap=noverlap,
    )
    std_dict = calculate_motion_std(
        results["HR_smooth"],
        results["BR_smooth"],
    )
    features = np.column_stack(
        (
            results["freq_sum"],
            # Random noise for breathing rate-- propose this is irrelevant/harmful for generalization
            np.random.normal(size=results["BR_smooth"].shape),
            np.random.normal(size=results["BR_smooth"].shape),
            results["HR_smooth"],
            std_dict["HR_std"],
        )
    )
    features = np.nan_to_num(features, nan=0.0)
    aligned_labels = align_labels(
        num_class_resolved_psg,
        results["t_spec"],
        num_classes=num_classes,
    )
    # missing last 2 PSG epochs, due to 1024 NFFT = 32 seconds, specgram skips non-full windows
    aligned_labels = aligned_labels[:-2]

    x_len = features.shape[0]
    y_len = 2 * aligned_labels.shape[0]
    print(
        "PSG TIME ends like:\t",
        np.repeat(num_class_resolved_psg[TIMESTAMP_COL].iloc[-5:].to_numpy(), 2),
    )
    print("Feature time ends like:\t", results["t_spec"][-(9 + (x_len - y_len)) :])

    print(">>>>>> X features shape:", features.shape)
    print(">>>>>> y labels shape:", aligned_labels.shape)

    return MotionExtraction(
        **{
            "features": features,
            "labels": aligned_labels,
            "feature_time": results["t_spec"],
            "psg_df": num_class_resolved_psg,
            "accel_df": resampled_accelerometer_data,
            "jerk_spectrogram": results["p_full"] if return_specgram else None,
            "spectrogram_time": results["t_spec"] if return_specgram else None,
        }
    )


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
