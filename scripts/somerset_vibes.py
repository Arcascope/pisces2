"""From the Somerset data, we see jerk spectrogram banding around the 0.5 Hz region.

This script loads the accel CSV files in the given directory, adds this kind of noise, and saves it. It also takes a spectrogram before and after to check the interference has been added and looks good.
"""
import os
from pathlib import Path
from typing import Tuple
import pandas as pd
import numpy as np
import senpy

import pisces2.constants as consts
import pisces2.processing as pproc

THIS_DIR = Path(__file__).parent

dir = THIS_DIR / "walch_et_al"
new_dir = THIS_DIR / "buzz_walch_et_al"
accel_extn = "cleaned_accelerometer"
psg_extn = "cleaned_psg"

accel_dir = Path(dir) / accel_extn
psg_dir = Path(dir) / psg_extn

new_accel_dir = Path(new_dir) / accel_extn
new_psg_dir = Path(new_dir) / psg_extn
new_plots_dir = new_dir / "plots"

os.makedirs(new_accel_dir, exist_ok=True)
os.makedirs(new_psg_dir, exist_ok=True)
os.makedirs(new_plots_dir, exist_ok=True)

def apply_processing_optional_noise(
        acc_txyz: np.ndarray,
        saveto: Path,
        noise_hz: float | None = 0.5) -> Tuple[senpy.SpectrogramResult, senpy.AccelerometerData]:
    FS = 32
    FFT_SEC = 32
    FFT_STEP = 15
    resampler = pproc.Resampling(FS)
    compute_jerk = pproc.ComputeJerk()
    make_spec = pproc.ComputeSpectrogram(
        FS, n_fft=FFT_SEC * FS, hop_length=(FFT_SEC - FFT_STEP) * FS

    )

    acc_rs = resampler.transform(acc_txyz)


    # spec_res = spec_feat.plot_transform(acc_np, new_dir / f"{idno}_original.png")


    if noise_hz is not None:
        # L2 norm doubles this in the spectrogram, so if we want noise at 0.5 Hz we need to add it here at 0.25 Hz
        injection_hz = noise_hz / 2

        cos_time = 2 * np.pi * injection_hz * acc_rs.timestamps_s
        # add orthogonal motion (circular) to combat frequency banding. (?)
        amplitude = 0.5
        slope = 0.1
        acc_rs.x += amplitude * np.cos(cos_time) + slope * acc_rs.timestamps_s
        acc_rs.y += amplitude * np.sin(cos_time) + slope * acc_rs.timestamps_s

    jerk_np = compute_jerk.transform(
        acc_rs
    )

    spec_with_noise_maybe = make_spec.plot_transform(jerk_np, saveto=saveto)

    return spec_with_noise_maybe, acc_rs



for acc_csv in accel_dir.glob("*.out"):
    idno = acc_csv.name.split("_")[0]

    matching_psg = list(psg_dir.glob(f"{idno}*.out"))
    if not matching_psg:
        print(f"No matching PSG for {idno}")
        continue
    psg_csv = matching_psg[0]
    
    acc_df = pd.read_csv(acc_csv, sep=" ", header=None)
    acc_np = acc_df.to_numpy()
    psg_df = pd.read_csv(psg_csv, sep=" ", header=None)

    _ = apply_processing_optional_noise(
        acc_txyz=acc_np,
        saveto=new_plots_dir / f"{idno}_clean.png",
        noise_hz=None
    )
    _, acc_with_noise = apply_processing_optional_noise(
        acc_txyz=acc_np,
        saveto=new_plots_dir / f"{idno}_noise.png",
        noise_hz=0.5
    )

    np.savetxt(new_accel_dir / acc_csv.name, acc_with_noise.to_txyz_array())
    np.savetxt(new_psg_dir / psg_csv.name, psg_df.to_numpy())
