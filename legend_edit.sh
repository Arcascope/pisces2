#!/bin/bash

python ./src/pisces2/roc_analysis.py \
    -d ./results/ETC-wake \
    -o ./results/ETC-combined \
    -a legend_key "ETC"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LogReg-tr-clinical \
    -d ./results/LogReg-tr-healthy \
    -o ./results/LogReg-combined \
    -a legend_key "Logistic Regression"
python ./src/pisces2/roc_analysis.py \
    -d ./results/RandomForest-clinical \
    -d ./results/RandomForest-healthy \
    -o ./results/RandomForest-combined \
    -a legend_key "Random Forest"
python ./src/pisces2/roc_analysis.py \
    -d ./results/DecisionTree-clinical \
    -d ./results/DecisionTree-healthy \
    -o ./results/DecisionTree-combined \
    -a legend_key "Decision Tree"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-clinical-124 \
    -d ./results/LSTM-tr-healthy-124 \
    -o ./results/LSTM-combined \
    -a legend_key "LSTM"
 
python lp.py \
    --grid-only \
    -d ./results/LSTM-combined \
    -d ./results/LogReg-combined \
    -d ./results/ETC-combined \
    -d ./results/RandomForest-combined \
    -d ./results/DecisionTree-combined \
    -o ./results/CV-grid