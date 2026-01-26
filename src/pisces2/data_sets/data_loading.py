"""Data loading utilities for pisces2 data sets."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from pisces2.constants import TIMESTAMP_COL, X_COL, Y_COL, Z_COL, PSG_COL


def determine_header_rows_and_delimiter(
    filename: Path | str,
) -> Tuple[Optional[int], Optional[str]]:
    """
    Given a filename pointing at a CSV files, decides:
     * how many header lines there are (based on first line starting with a digit or negative number)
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

        # Search over lines until we find one starting with a digit or negative number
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


def load_weaver(
    accel_df: pd.DataFrame, psg_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load accelerometer and PSG data Weaver et al's CSV files.

    These come with the columns:
        Accelerometer, from apple:
            appleTime,applex,appley,applez,applemagnitude,appleenmo,timestamp
        PSG:
            psgtime,psgstg,labels,timestamp,Time

    We will return accelerometer data with columns:
        timestamp->TIMESTAMP_COL,
        x->X_COL,
        y->Y_COL,
        z->Z_COL
    And PSG data with columns:
        timestamp->TIMESTAMP_COL,
        psg->PSG_COL
    """

    accel_cols_keep = ["timestamp", "applex", "appley", "applez"]
    psg_cols_keep = ["timestamp", "psgstg"]

    accel_df = accel_df[accel_cols_keep]
    psg_df = psg_df[psg_cols_keep]
    accel_df.columns = [TIMESTAMP_COL, X_COL, Y_COL, Z_COL]
    psg_df.columns = [TIMESTAMP_COL, PSG_COL]
    return accel_df, psg_df


def get_subject_data(data, subject_id: str):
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
