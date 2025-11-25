#!/bin/bash

python run_config.py -j example_configs/LSTM_train_clinical_test_hc.json \
  --output-dir new_results \
  --diagnosis-csv 'data/hf_cleaned/HF Disordered Sleepers Population - Diagnoses - Sheet1.csv'