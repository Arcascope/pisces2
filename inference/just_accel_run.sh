#!/bin/bash

python single_recording_inference.py \
	--accel_path "$1" \
	--model_spec model_specs/default.json \
	--output_plot "$2" \
	--format "${3:-'walch'}"
