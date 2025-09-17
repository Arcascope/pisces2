#!/bin/bash

python single_recording_inference.py --accel_path ./accel_files/601_interval2_cropped_accel.txt --psg_path psg_files/601_interval2_cropped_hypnogram.txt --model_spec model_specs/default.json --output_plot ./601_interval_2.png
