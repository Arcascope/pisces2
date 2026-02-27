#!/bin/bash

# 1. Easy to Classify Wake. Used as a baseline model.
#    This provides CSV rows with train set = test set, for comparison later.
#    It also provides AUROC baselines
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/etc_model.json \
    -cvc config/cv/tr_h_test_h.json \
    -tc config/training/etc.json \
    -extn ETC-wake
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/etc_model.json \
    -cvc config/cv/tr_c_test_c.json \
    -tc config/training/etc.json \
    -extn ETC-wake
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/etc_model.json \
    -cvc config/cv/tr_d_test_d.json \
    -tc config/training/etc.json \
    -extn ETC-wake
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/etc_model.json \
    -cvc config/cv/tr_w_test_w.json \
    -tc config/training/etc.json \
    -extn ETC-wake

# train-test config files
CVC_H="config/cv/tr_h_test_cdw_mc3.json"
CVC_C="config/cv/tr_c_test_hdw_mc3.json"

# 3. Logistic Regression
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc $CVC_H \
    -tc config/training/default.json \
    -extn sk-LogReg-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc $CVC_C \
    -tc config/training/default.json \
    -extn sk-LogReg-tr-clinical

# 2. Random Forest
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/sk_random_forest.json \
    -cvc $CVC_H \
    -tc config/training/default.json \
    -extn RandomForest-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/sk_random_forest.json \
    -cvc $CVC_C \
    -tc config/training/default.json \
    -extn RandomForest-tr-clinical