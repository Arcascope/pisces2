#!/bin/bash

PISCES_ROOT=${1:-PWD}

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/LogReg_train_healthy_test_hc.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/LogReg_train_clinical_test_hc.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/run_config.py \
	-j "$PISCES_ROOT"/example_configs/LogReg_train_hc_test_hc.json \
	-o "$PISCES_ROOT"/new_results \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv"

python "$PISCES_ROOT"/src/pisces2/live_plotting.py \
	-d "$PISCES_ROOT"/new_results/LogReg-tr-healthy \
	-d "$PISCES_ROOT"/new_results/LogReg-tr-clinical \
	-d "$PISCES_ROOT"/new_results/LogReg-tr-hc \
	-o "$PISCES_ROOT"/new_results/LogReg-combined \
	--title-tag "Logistic Regression, width = 101" \
	--diagnosis-csv "$PISCES_ROOT"/"data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv" \
	-3 # make triplots
