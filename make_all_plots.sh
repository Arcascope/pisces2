#!/bin/bash
# This script assumes you already have run the experiments below,
# and the training artifacts are stored in pisces2/results subdirectories:
# Usage: ./make_all_plots.sh [--reset]
#   --reset: delete all existing PNG files in final_figures/ before generating
RESULTS_DIR="./results"
FIGURES_DIR="./final_figures"

# - Easy to Classify Wake   ... results/ETC-wake
# - Logistic Regression     ... results/LogReg-tr-*
# - Random Forest           ... results/RandomForest-*
# - LSTM                    ... results/LSTM-tr-*
# where * is each of ['healthy', 'clinical']

if [[ "$1" == "--reset" ]]; then
    rm -f "$FIGURES_DIR"/*.png
    rm -f "$FIGURES_DIR"/*/*.png
fi


python ./src/pisces2/roc_analysis.py \
    -d "$RESULTS_DIR"/ETC-wake \
    -o "$RESULTS_DIR"/ETC-combined \
    -a legend_key "0. ETC"
python ./src/pisces2/roc_analysis.py \
    -d "$RESULTS_DIR"/LogReg-tr-clinical \
    -d "$RESULTS_DIR"/LogReg-tr-healthy \
    -o "$RESULTS_DIR"/LogReg-combined \
    -a legend_key "A. Log Reg"
python ./src/pisces2/roc_analysis.py \
    -d "$RESULTS_DIR"/RandomForest-tr-clinical \
    -d "$RESULTS_DIR"/RandomForest-tr-healthy \
    -o "$RESULTS_DIR"/RandomForest-combined \
    -a legend_key "B. Random Forest"
python ./src/pisces2/roc_analysis.py \
    -d "$RESULTS_DIR"/LSTM-tr-clinical \
    -d "$RESULTS_DIR"/LSTM-tr-healthy \
    -o "$RESULTS_DIR"/LSTM-combined \
    -a legend_key "C. LSTM"
 
## Make ROC grid, saved in
# results/CV-grid/roc_grid.png
python lp.py \
    --grid-only \
    -d "$RESULTS_DIR"/LogReg-combined \
    -d "$RESULTS_DIR"/RandomForest-combined \
    -d "$RESULTS_DIR"/LSTM-combined \
    -e "$RESULTS_DIR"/ETC-combined \
    -o "$FIGURES_DIR"

# Make ETC wake AUROC plot and so on.
python lp.py \
    -ng \
    -d "$RESULTS_DIR"/LogReg-tr-healthy \
    -d "$RESULTS_DIR"/LogReg-tr-clinical \
    -d "$RESULTS_DIR"/RandomForest-tr-clinical \
    -d "$RESULTS_DIR"/RandomForest-tr-healthy \
    -d "$RESULTS_DIR"/LSTM-tr-clinical \
    -d "$RESULTS_DIR"/LSTM-tr-healthy \
    -e "$RESULTS_DIR"/ETC-wake \
    -o "$FIGURES_DIR"

python scripts/mape_plots.py \
    --minimum-waso-minutes 5 \
    --absolute \
    --extra-data ./final_figures/weaver_reference.json \
    -d "$RESULTS_DIR"/LogReg-tr-healthy \
    -d "$RESULTS_DIR"/LogReg-tr-clinical \
    -d "$RESULTS_DIR"/RandomForest-tr-healthy \
    -d "$RESULTS_DIR"/RandomForest-tr-clinical \
    -d "$RESULTS_DIR"/LSTM-tr-healthy \
    -d "$RESULTS_DIR"/LSTM-tr-clinical \
    -n "LogReg (Healthy)" -n "LogReg (Clinical)" \
    -n "RF (Healthy)" -n "RF (Clinical)" \
    -n "LSTM (Healthy)" -n "LSTM (Clinical)" \
    -o "$FIGURES_DIR"

# This creates a figure that shows a DREAMT subject with high AUROC for ETC wake model.
# And it colors the true wake/sleep states and the predicted wake/sleep states (at validation set 95% threshold).
python final_figures/high_etc_example.py
python final_figures/etc_demo.py
