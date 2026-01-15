#!/bin/bash

PISCES_ROOT=${1:-PWD}

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/EasyToClassify_healthy.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/EasyToClassify_clinical.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/EasyToClassify_hc.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/src/pisces2/live_plotting.py \
	-d "$PISCES_ROOT"/new_results/ETC-wake-healthy \
	-d "$PISCES_ROOT"/new_results/ETC-wake-clinical \
	-d "$PISCES_ROOT"/new_results/ETC-wake-hc \
	-o "$PISCES_ROOT"/new_results/ETC-combined \
	--title-tag "Easy to Classify Wake" \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv" \
	-3 # make triplots
