#!/bin/zsh
# This script assumes you already have run the experiments below,
# and the training artifacts are stored in pisces2/results subdirectories:
# Usage: ./make_all_plots.sh [--reset]
#   --reset: delete all existing PNG files in final_figures/ before generating

if [[ "$1" == "--reset" ]]; then
    rm -f final_figures/*.png
    rm -f final_figures/*/*.png
fi
# - Easy to Classify Wake   ... results/ETC-wake
# - Logistic Regression     ... results/LogReg-tr-*
# - Random Forest           ... results/RandomForest-*
# - LSTM                    ... results/LSTM-tr-*
# where * is each of ['healthy', 'clinical']

python ./src/pisces2/roc_analysis.py \
    -d ./results/ETC-wake \
    -o ./results/ETC-combined \
    -a legend_key "0. ETC"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LogReg-tr-clinical \
    -d ./results/LogReg-tr-healthy \
    -o ./results/LogReg-combined \
    -a legend_key "A. Log Reg"
python ./src/pisces2/roc_analysis.py \
    -d ./results/RandomForest-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -o ./results/RandomForest-combined \
    -a legend_key "B. Random Forest"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LSTM-tr-healthy \
    -o ./results/LSTM-combined \
    -a legend_key "C. LSTM"
 
## Make ROC grid, saved in
# results/CV-grid/roc_grid.png
python lp.py \
    --grid-only \
    -d ./results/LogReg-combined \
    -d ./results/RandomForest-combined \
    -d ./results/LSTM-combined \
    -e ./results/ETC-combined \
    -o ./final_figures

# Make ETC wake AUROC plot and so on.
python lp.py \
    -ng \
    -d ./results/LogReg-tr-healthy \
    -d ./results/LogReg-tr-clinical \
    -d ./results/RandomForest-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LSTM-tr-healthy \
    -e ./results/ETC-wake \
    -o ./final_figures

python mape_plots.py \
    --minimum-waso-minutes 5 \
    -d ./results/LogReg-tr-healthy \
    -d ./results/LogReg-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -d ./results/RandomForest-tr-clinical \
    -d ./results/LSTM-tr-healthy \
    -d ./results/LSTM-tr-clinical \
    -n "LogReg (Healthy)" -n "LogReg (Clinical)" \
    -n "RF (Healthy)" -n "RF (Clinical)" \
    -n "LSTM (Healthy)" -n "LSTM (Clinical)" \
    -o ./final_figures

# This creates a figure that shows a DREAMT subject with high AUROC for ETC wake model.
# And it colors the true wake/sleep states and the predicted wake/sleep states (at validation set 95% threshold).
python final_figures/high_etc_example.py
python final_figures/etc_demo.py
