#!/bin/bash

# MakaraNet — improved sleep stage classifier
# Named after the Hindu/Buddhist sea beast Makara ("mako" hidden within)
python run_config.py \
    -pc config/processing/spectrogram_50Hz_fmax10.json \
    -mc config/models/makara.json \
    -cvc config/cv/tr_h_test_h_kfold3.json \
    -tc config/training/makara.json \
    -extn Makara-tr-healthy-kfold3
