#!/usr/bin/env python3
"""Split weaver CSV files and convert timestamps to fractional Unix seconds in parallel."""

import pandas as pd
import pytz
from pathlib import Path
from multiprocessing import Pool, Manager, cpu_count
from rich.console import Console
from rich.live import Live
from rich.table import Table

WEAVER_BASE_PATH = Path(__file__).parent.parent / "data" / "weaver"
TZ = pytz.timezone("America/New_York")

# Column mappings for each device
DEVICE_CONFIGS = {
    "actigraph": {
        "time_col": "actigraphtime",
        "x_col": "actigraphx",
        "y_col": "actigraphy",
        "z_col": "actigraphz",
    },
    "apple": {
        "time_col": "appletime",
        "x_col": "applex",
        "y_col": "appley",
        "z_col": "applez",
    },
    "fitbit": {
        "time_col": "fitbittime",
        "x_col": "fitbitx",
        "y_col": "fitbity",
        "z_col": "fitbitz",
    },
}

PSG_RAW_COLS = ["psgtime", "psgepoch", "psgbp", "psgstg"]

# Standardized output column names
TIMESTAMP_COL = "TIMESTAMP"
X_COL = "ACC_X"
Y_COL = "ACC_Y"
Z_COL = "ACC_Z"


def to_fractional_unix(series: pd.Series) -> pd.Series:
    """Convert datetime series to fractional Unix seconds."""
    dt = pd.to_datetime(series)
    dt_localized = dt.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    return dt_localized.astype("int64") / 1e9


def process_single_file(args: tuple) -> dict:
    """Process a single weaver CSV file: split into devices and convert timestamps."""
    csv_path, progress_dict, worker_id = args
    csv_path = Path(csv_path)

    progress_dict[worker_id] = {"file": csv_path.name, "status": "reading"}

    try:
        df = pd.read_csv(csv_path, low_memory=False)
        outputs = []

        # Process each accelerometer device
        for device, cols in DEVICE_CONFIGS.items():
            raw_cols = [cols["time_col"], cols["x_col"], cols["y_col"], cols["z_col"]]
            if not all(col in df.columns for col in raw_cols):
                continue

            progress_dict[worker_id] = {"file": csv_path.name, "status": f"{device}"}

            device_df = df[raw_cols].dropna(subset=[cols["time_col"]])
            device_df = device_df.rename(columns={
                cols["time_col"]: TIMESTAMP_COL,
                cols["x_col"]: X_COL,
                cols["y_col"]: Y_COL,
                cols["z_col"]: Z_COL,
            })
            # Convert to fractional Unix seconds
            device_df[TIMESTAMP_COL] = to_fractional_unix(device_df[TIMESTAMP_COL])

            out_dir = WEAVER_BASE_PATH / f"cleaned_{device}"
            out_dir.mkdir(exist_ok=True)
            device_df.to_csv(out_dir / f"{csv_path.stem}.csv", index=False)
            outputs.append(device)

        # Process PSG
        psg_available = [col for col in PSG_RAW_COLS if col in df.columns]
        if "psgtime" in df.columns:
            progress_dict[worker_id] = {"file": csv_path.name, "status": "psg"}
            psg_df = df[psg_available].dropna(subset=["psgtime"])
            psg_df["psgtime"] = to_fractional_unix(psg_df["psgtime"])

            out_dir = WEAVER_BASE_PATH / "cleaned_psg"
            out_dir.mkdir(exist_ok=True)
            psg_df.to_csv(out_dir / f"{csv_path.stem}.csv", index=False)
            outputs.append("psg")

        progress_dict[worker_id] = {"file": csv_path.name, "status": "done"}
        return {"path": str(csv_path), "status": "success", "outputs": outputs}

    except Exception as e:
        progress_dict[worker_id] = {"file": csv_path.name, "status": "error"}
        return {"path": str(csv_path), "status": "error", "reason": str(e)}


def make_progress_table(progress_dict: dict, completed: int, total: int) -> Table:
    """Create a rich table showing worker status."""
    pct = 100 * completed // total if total else 0
    table = Table(title=f"Overall Progress: {completed}/{total} files ({pct}%)")
    table.add_column("Worker", style="cyan", width=8)
    table.add_column("File", style="white", width=20)
    table.add_column("Status", style="green", width=12)

    status_colors = {
        "reading": "[yellow]reading[/yellow]",
        "actigraph": "[blue]actigraph[/blue]",
        "apple": "[magenta]apple[/magenta]",
        "fitbit": "[cyan]fitbit[/cyan]",
        "psg": "[green]psg[/green]",
        "done": "[green]done[/green]",
        "error": "[red]error[/red]",
        "idle": "[dim]idle[/dim]",
    }

    for worker_id in sorted(progress_dict.keys()):
        info = progress_dict.get(worker_id, {"file": "-", "status": "idle"})
        status = status_colors.get(info["status"], f"[blue]{info['status']}[/blue]")
        table.add_row(f"#{worker_id}", info["file"][:18], status)

    return table


def main():
    console = Console()

    # Collect original weaver CSV files (not cleaned_*)
    all_csv_files = [str(p) for p in WEAVER_BASE_PATH.glob("*.csv")]

    if not all_csv_files:
        console.print("[red]No CSV files found in weaver directory[/red]")
        return

    num_workers = cpu_count()
    console.print(f"[bold]Processing {len(all_csv_files)} files with {num_workers} workers[/bold]\n")

    # Create shared dict for progress tracking
    manager = Manager()
    progress_dict = manager.dict()

    # Initialize worker status
    for i in range(num_workers):
        progress_dict[i] = {"file": "-", "status": "idle"}

    # Prepare args with worker IDs (round-robin assignment)
    args_list = [(path, progress_dict, i % num_workers) for i, path in enumerate(all_csv_files)]

    completed = 0
    results = []

    with Live(make_progress_table(progress_dict, 0, len(all_csv_files)), refresh_per_second=10, console=console) as live:
        with Pool(num_workers) as pool:
            for result in pool.imap_unordered(process_single_file, args_list):
                results.append(result)
                completed += 1
                live.update(make_progress_table(progress_dict, completed, len(all_csv_files)))

    # Summary
    console.print("\n[bold]Summary:[/bold]")
    success = [r for r in results if r["status"] == "success"]
    errors = [r for r in results if r["status"] == "error"]

    console.print(f"  [green]✓ Success:[/green] {len(success)}")
    console.print(f"  [red]✗ Errors:[/red] {len(errors)}")

    if errors:
        console.print("\n[red]Errors:[/red]")
        for e in errors:
            console.print(f"  {e['path']}: {e['reason']}")


if __name__ == "__main__":
    main()
