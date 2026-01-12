#!/bin/zsh

# 1. Easy to Classify Wake. Used as a baseline model.
#    Only 2 here; this model is not trained so we just get evaluations.
#    But this provides CSV rows with train set = test set, for comparison later.
python run_config.py -j example_configs/EasyToClassify_healthy.json
python run_config.py -j example_configs/EasyToClassify_clinical.json

# 2. Logistic Regression.
python run_config.py -j example_configs/LogReg_train_healthy_test_hc.json
python run_config.py -j example_configs/LogReg_train_clinical_test_hc.json
python run_config.py -j example_configs/LogReg_train_hc_test_hc.json

# 3. Decision Tree/Random forest
python run_config.py -j example_configs/DecisionTree_healthy.json
python run_config.py -j example_configs/DecisionTree_clinical.json
python run_config.py -j example_configs/DecisionTree_hc.json
python run_config.py -j example_configs/RandomForest_healthy.json
python run_config.py -j example_configs/RandomForest_clinical.json
python run_config.py -j example_configs/RandomForest_hc.json

# K-means + LR
python run_config.py -j example_configs/KMeansLR_train_healthy_test_hc.json
python run_config.py -j example_configs/KMeansLR_train_clinical_test_hc.json
python run_config.py -j example_configs/KMeansLR_train_hc_test_hc.json
