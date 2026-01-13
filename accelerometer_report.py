import argparse
import glob
import os
import pandas as pd
import numpy as np
import sys
import tqdm


def main():
    parser = argparse.ArgumentParser(description="Generate accelerometer stats report.")
    parser.add_argument(
        "-x",
        "--extension",
        default=".csv",
        help="File extension to look for (default: .csv)",
    )
    args = parser.parse_args()

    # Construct glob pattern
    # Pattern: ./data/*/cleaned_accelerometer/*{ext}
    search_pattern = os.path.join(
        ".", "data", "*", "cleaned_accelerometer", f"*{args.extension}"
    )
    files = sorted(glob.glob(search_pattern))

    print(f"Looking for files matching: {search_pattern}")
    print(f"Found {len(files)} files.")

    results = []

    files_tqdm = tqdm.tqdm(enumerate(files))

    for i, file_path in files_tqdm:
        try:
            # Progress indicator
            files_tqdm.display(f"Processing file {i+1}/{len(files)}...")

            # Extract metadata
            # expected path structure: .../data/<dataset>/cleaned_accelerometer/<filename>.<ext>
            # We locate 'cleaned_accelerometer' to find the dataset name
            abs_path = os.path.abspath(file_path)
            parts = abs_path.split(os.sep)

            try:
                # Find the index of the folder 'cleaned_accelerometer'
                # If it appears multiple times, we take the last one that allows a parent for dataset
                # However, typically it should be unique in the structure provided.
                # We search from right to left to find the immediate parent.
                idx = len(parts) - 1 - parts[::-1].index("cleaned_accelerometer")
                data_set = parts[idx - 1]
            except ValueError:
                # Fallback if structure is unexpected
                data_set = "unknown"

            filename = os.path.basename(file_path)
            subject_id = os.path.splitext(filename)[0]

            # Detect header
            # Strategy: Read first row. If first element is not a float, assume header exists.
            try:
                first_chunk = pd.read_csv(file_path, header=None, nrows=1)
                if first_chunk.empty:
                    print(f"Skipping empty file: {file_path}")
                    continue

                first_val = first_chunk.iloc[0, 0]
                try:
                    float(first_val)
                    has_header = False
                except ValueError:
                    has_header = True
            except Exception as e:
                print(f"Error reading header for {file_path}: {e}")
                continue

            if has_header:
                df = pd.read_csv(file_path)
            else:
                df = pd.read_csv(file_path, header=None)

            if df.empty or len(df.columns) < 1:
                print(f"Skipping empty or invalid file: {file_path}")
                continue

            # Assume time is the first column (index 0)
            # If headers exist, the column name might be anything, but positionally it's 0.
            time_col = df.iloc[:, 0]

            # Coerce to numeric, dropping errors (e.g. if a header was missed or malformed line)
            time_col = pd.to_numeric(time_col, errors="coerce").dropna()

            if len(time_col) < 2:
                print(f"Skipping {file_path}: Not enough numeric time data.")
                continue

            # Statistics
            n_rows = len(time_col)
            total_duration = time_col.iloc[-1] - time_col.iloc[0]

            diffs = time_col.diff().dropna()

            mean_dt = diffs.mean()
            min_dt = diffs.min()
            quantiles = diffs.quantile([0.25, 0.5, 0.75])
            q25_dt = quantiles[0.25]
            q50_dt = quantiles[0.5]
            q75_dt = quantiles[0.75]
            max_dt = diffs.max()

            mean_Hz = 1.0 / mean_dt if mean_dt != 0 and not np.isnan(mean_dt) else 0.0

            results.append(
                {
                    "csv_path": file_path,
                    "data_set": data_set,
                    "subject_id": subject_id,
                    "mean_dt": mean_dt,
                    "min_dt": min_dt,
                    "25_dt": q25_dt,
                    "50_dt": q50_dt,
                    "75_dt": q75_dt,
                    "max_dt": max_dt,
                    "mean_Hz": mean_Hz,
                    "n_rows": n_rows,
                    "total_duration": total_duration,
                }
            )

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # Create DataFrame and save
    if not results:
        print("No results to save.")
        return

    results_df = pd.DataFrame(
        results,
        columns=[
            "csv_path",
            "data_set",
            "subject_id",
            "mean_dt",
            "min_dt",
            "25_dt",
            "50_dt",
            "75_dt",
            "max_dt",
            "mean_Hz",
            "n_rows",
            "total_duration",
        ],
    )

    output_path = "accelerometer_stats.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Successfully processed {len(results)} files.")
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
