#!/bin/bash

python run_config.py \
    -pc config/processing/spectrogram.json \
    -mc config/models/lstm.json \
    -cvc config/cv/tr_h_test_cdw_mc3.json \
    -tc config/training/lstm.json \
    -extn LSTM-tr-healthy