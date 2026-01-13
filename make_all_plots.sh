#!/bin/zsh
# This script assumes you already have run the experiments below,
# and the training artifacts are stored in pisces2/results subdirectories:
# - Easy to Classify Wake   ... results/ETC-wake
# - Logistic Regression     ... results/LogReg-tr-*
# - Random Forest           ... results/RandomForest-*
# - LSTM                    ... results/LSTM-tr-*
# where * is each of ['healthy', 'clinical']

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
    -d ./results/RandomForest-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -o ./results/RandomForest-combined \
    -a legend_key "Random Forest"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LSTM-tr-healthy \
    -o ./results/LSTM-combined \
    -a legend_key "LSTM"
 
## Make ROC grid, saved in
# results/CV-grid/roc_grid.png
python lp.py \
    --grid-only \
    -d ./results/LSTM-combined \
    -d ./results/LogReg-combined \
    -d ./results/RandomForest-combined \
    -e ./results/ETC-combined \
    -o ./results/CV-grid

# Make ETC wake AUROC plot etc saved in 
# results/CV-etc
# NB! there's also results/CV-etc/roc_grid.png
#   This is for a different grouping of the data.
#   We use the one in CV-grid for the paper.
python lp.py \
    -d ./results/LSTM-tr-healthy \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LogReg-tr-healthy \
    -d ./results/LogReg-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -d ./results/RandomForest-tr-clinical \
    -e ./results/ETC-wake \
    -o ./results/CV-etc
