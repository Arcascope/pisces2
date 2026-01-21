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
from pisces2.constants import LOG_LEVEL
from .data_loading import determine_header_rows_and_delimiter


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
    ) -> Dict[str, pd.DataFrame]:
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
