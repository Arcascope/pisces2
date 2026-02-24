#!/bin/bash

# LSTM
python scripts/runpod_submit.py \
    -pc config/processing/spectrogram.json \
    -mc config/models/lstm.json \
    -cvc config/cv/tr_h_test_hcdw_mc3.json \
    -tc config/training/lstm.json \
    -extn LSTM-tr-healthy
python scripts/runpod_submit.py \
    -pc config/processing/spectrogram.json \
    -mc config/models/lstm.json \
    -cvc config/cv/tr_c_test_hcdw_mc3.json \
    -tc config/training/lstm.json \
    -extn LSTM-tr-clinical
