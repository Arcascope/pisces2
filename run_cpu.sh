#!/bin/bash

# 1. Easy to Classify Wake. Used as a baseline model.
#    This provides CSV rows with train set = test set, for comparison later.
#    It also provides AUROC baselines
python run_config.py -j example_configs/EasyToClassify_healthy.json
python run_config.py -j example_configs/EasyToClassify_clinical.json
python run_config.py -j example_configs/EasyToClassify_dreamt.json

# 2. Decision Tree/Random forest
python run_config.py -j example_configs/RandomForest_healthy.json
python run_config.py -j example_configs/RandomForest_clinical.json
python run_config.py -j example_configs/RandomForest_freq_sum_healthy.json
python run_config.py -j example_configs/RandomForest_freq_sum_clinical.json
python run_config.py -j example_configs/RandomForest_hr_freq_sum_healthy.json
python run_config.py -j example_configs/RandomForest_hr_freq_sum_clinical.json

# 3. Logistic Regression.
python run_config.py -j example_configs/LogReg_train_healthy_test_hc.json
python run_config.py -j example_configs/LogReg_train_clinical_test_hc.json
python run_config.py -j example_configs/LogReg_HR_train_healthy_test_hc.json
python run_config.py -j example_configs/LogReg_HR_train_clinical_test_hc.json

