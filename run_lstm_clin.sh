#!/bin/bash

python run_config.py \
    -pc config/processing/spectrogram.json \
    -mc config/models/lstm.json \
    -cvc config/cv/tr_c_test_hdw_mc3.json \
    -tc config/training/lstm.json \
    -extn LSTM-tr-clinical