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

# 2. Random Forest
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_h_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_c_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-tr-clinical
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_h_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-HR-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_c_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-HR-tr-clinical
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_hcd_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-tr-hcd
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/random_forest.json \
    -cvc config/cv/tr_hcd_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn RandomForest-FS-HR-tr-hcd

# 3. Logistic Regression
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_h_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_c_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-tr-clinical
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_h_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-HR-tr-healthy
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_c_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-HR-tr-clinical
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_hcd_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-tr-hcd
python run_config.py \
    -pc config/processing/frequency_sum_heart_rate.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_hcd_test_hcdw_mc3.json \
    -tc config/training/default.json \
    -extn sk-LogReg-HR-tr-hcd
