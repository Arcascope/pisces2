"""DataSetObject class for managing multi-feature datasets."""

import os
import re
import warnings
import logging
from pathlib import Path
from collections import defaultdict
from typing import DefaultDict, Dict, Iterable, List

import pandas as pd

from pisces2.arcana import IdExtractor
from pisces2.constants import LOG_LEVEL, PSG_COL, TIMESTAMP_COL, X_COL, Y_COL, Z_COL
from .data_loading import determine_header_rows_and_delimiter


class DataSetObject:
    """
    Manager for multi-feature sleep study datasets with standardized directory structure.
    
    This class handles datasets organized with a specific directory structure where each
    feature type (e.g., 'accelerometer', 'psg', 'eeg') has its own subdirectory prefixed
    with 'cleaned_'. It provides methods to load, cache, and manipulate data for multiple
    subjects across multiple features.
    
    Directory Structure:
        dataset_name/
            cleaned_accelerometer/
                subject_001.csv
                subject_002.csv
            cleaned_psg/
                subject_001.csv
                subject_002.csv
    
    Attributes:
        name: Name of the dataset
        path: Root path to the dataset directory
        ids: List of subject IDs found across all features
        features: List of available feature types (e.g., ['accelerometer', 'psg'])
        FEATURE_PREFIX: Prefix for feature directories (default: 'cleaned_')
    
    Example:
        >>> dataset = DataSetObject.find_data_sets('/path/to/data')
        >>> accel_data = dataset['walch_et_al'].get_feature_data('accelerometer', '001')
        >>> psg_data = dataset['walch_et_al'].get_feature_data('psg', '001')
    """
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
        """
        Initialize a DataSetObject.
        
        Args:
            name: Name identifier for this dataset
            path: Root directory path containing the dataset
        """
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
        """
        Get list of all available feature types in this dataset.
        
        Returns union of features from both file map and memory cache to handle
        cases where features are programmatically added without files.
        
        Returns:
            List of feature type names (e.g., ['accelerometer', 'psg', 'eeg'])
        """
        # unique union of features cache and map, since sometimes these get out of sync.
        # eg when making a new data set in code, assigning dataframes.
        return list(
            set(list(self._feature_cache.keys()) + list(self._feature_map.keys()))
        )

    def __str__(self):
        return f"{self.name}: {self.path}"

    def drop_feature_data(self, feature: str, id: str):
        """
        Remove cached feature data for a specific subject from memory.
        
        This doesn't delete the underlying file, only removes it from the in-memory cache.
        
        Args:
            feature: Feature type (e.g., 'accelerometer')
            id: Subject ID
        
        Warns:
            If the feature doesn't exist in the dataset
        """
        if feature not in self.features:
            warnings.warn(f"Feature {feature} not found in {self.name}.")
        self._feature_cache[feature].pop(id, None)

    def get_feature_data(
        self,
        feature: str,
        id: str,
        keep_in_memory: bool = True,  # should the data be kept in memory? Setting to False is useful when processing large datasets, so the data is discarded once loaded for processing.
    ) -> pd.DataFrame | None:
        """
        Load and return feature data for a specific subject.
        
        Data is loaded from CSV file on first access and optionally cached in memory
        for subsequent accesses. The CSV format is automatically detected.
        
        Args:
            feature: Feature type to load (e.g., 'accelerometer', 'psg')
            id: Subject identifier
            keep_in_memory: If True, cache loaded data in memory for faster subsequent access.
                          If False, data is loaded each time (useful for large datasets)
        
        Returns:
            DataFrame containing the feature data, sorted by timestamp (first column).
            Returns None if feature/ID not found or if there's an error reading the file.
        
        Warns:
            If feature or ID not found, or if file cannot be read
        
        Example:
            >>> accel = dataset.get_feature_data('accelerometer', '001')
            >>> psg = dataset.get_feature_data('psg', '001', keep_in_memory=False)
        """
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
        """
        Get the full file path for a specific feature and subject ID.
        
        Args:
            feature: Feature type
            id: Subject ID
        
        Returns:
            Path to the data file, or None if feature/ID not found
        """
        feature_ids = self._feature_map.get(feature)
        if feature_ids is None:
            # raise ValueError(f"Feature {feature_ids} not found in {self.name}")
            print(f"Feature {feature_ids} not found in {self.name}")
            return None
        file = feature_ids.get(id)
        if file is None:
            # raise ValueError
            print(f"No {feature} file found for {id} not found in {self.name}")
            return None
        return self.get_feature_path(feature).joinpath(file)

    def get_feature_path(self, feature: str) -> Path:
        """
        Get the directory path for a specific feature type.
        
        Args:
            feature: Feature type (e.g., 'accelerometer')
        
        Returns:
            Path to the feature directory (e.g., 'path/cleaned_accelerometer/')
        """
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
        """
        Register a set of files for a feature type and extract subject IDs.
        
        This method maps filenames to subject IDs using an optional template pattern.
        The extracted IDs are added to the dataset's subject list.
        
        Args:
            feature: Feature type name (e.g., 'accelerometer')
            files: Iterable of filenames (not full paths)
            id_template: Template for extracting IDs from filenames (e.g., 'subject_<<ID>>.csv').
                        If None, entire filename is used as ID.
            id_symbol: Symbol marking the ID position in the template (default: '<<ID>>')
        
        Example:
            >>> dataset.add_feature_files(
            ...     'accelerometer',
            ...     ['subject_001.csv', 'subject_002.csv'],
            ...     'subject_<<ID>>.csv',
            ...     '<<ID>>'
            ... )
        """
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
    ) -> Dict[str, pd.DataFrame]:
        if feature not in self.features:
            raise ValueError(f"Feature {feature} not found in {self.name}")

    @classmethod
    def find_data_sets(
        cls, root: str | Path, try_parse: bool = True
    ) -> Dict[str, "DataSetObject"]:
        """
        Discover and load all datasets in a directory tree.
        
        Walks through the directory structure looking for folders matching the
        pattern 'cleaned_<feature>/' and creates DataSetObject instances for each
        unique dataset found.
        
        Args:
            root: Root directory to search for datasets
            try_parse: If True, automatically parse files and extract subject IDs
                      for each discovered dataset (default: True)
        
        Returns:
            Dictionary mapping dataset names to DataSetObject instances
        
        Example:
            >>> datasets = DataSetObject.find_data_sets('/data/sleep_studies')
            >>> print(datasets.keys())  # ['walch_et_al', 'dreamt', 'hf_cleaned']
            >>> walch_data = datasets['walch_et_al']
        """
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
        """
        Store feature data in memory cache for a subject.
        
        This allows programmatically adding or modifying feature data without
        writing to disk.
        
        Args:
            feature: Feature type
            id: Subject ID  
            data: DataFrame to cache
        """
        self._feature_cache[feature][id] = data

    def save_feature_data(self, feature: str, id: str, path: Path):
        data = self.get_feature_data(feature, id)
        if data is None:
            warnings.warn(f"No data found for {feature} and {id}")
            return
        data.write_csv(path)

    def save_set(self, path: Path):
        """
        Save the entire dataset to disk with standard directory structure.
        
        Creates 'cleaned_<feature>/' subdirectories and writes all cached data
        as CSV files named '<id>.csv'.
        
        Args:
            path: Root directory where dataset should be saved
        
        Warns:
            If any subject's data is missing from cache
        
        Example:
            >>> dataset.save_set(Path('/output/my_dataset'))
            # Creates: /output/my_dataset/cleaned_accelerometer/001.csv, etc.
        """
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

def get_subject_data(data: DataSetObject, subject_id: str):
    """
    Get accelerometer and PSG data for a specific subject from a DataSetObject.
    
    Args:
        data: DataSetObject instance
        subject_id: Subject identifier
        
    Returns:
        Tuple of (accelerometer_data, psg_data) DataFrames with standardized column names
    """
    accelerometer_data = data.get_feature_data("accelerometer", subject_id)
    if accelerometer_data is not None:
        accelerometer_data.columns = [TIMESTAMP_COL, X_COL, Y_COL, Z_COL]
    psg_data = data.get_feature_data("psg", subject_id)
    if psg_data is not None:
        psg_data.columns = [TIMESTAMP_COL, PSG_COL]

    return accelerometer_data, psg_data