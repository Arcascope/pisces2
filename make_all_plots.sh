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
    -a legend_key "A. Log Reg (Activity Proxy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/HR/LogReg-tr-clinical \
    -d ./results/HR/LogReg-tr-healthy \
    -o ./results/LogReg-HR-combined \
    -a legend_key "B. Log Reg (Activity+HR Proxy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/RandomForest-FS-tr-clinical \
    -d ./results/RandomForest-FS-tr-healthy \
    -o ./results/RandomForest-FS-combined \
    -a legend_key "C. Random Forest (Activity Proxy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/RandomForest-FS-HR-tr-clinical \
    -d ./results/RandomForest-FS-HR-tr-healthy \
    -o ./results/RandomForest-FS-HR-combined \
    -a legend_key "D. Random Forest (Activity+HR Proxy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/RandomForest-tr-clinical \
    -d ./results/RandomForest-tr-healthy \
    -o ./results/RandomForest-spec-combined \
    -a legend_key "E. Random Forest (Spectrogram)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LSTM-tr-healthy \
    -o ./results/LSTM-combined \
    -a legend_key "F. LSTM (Spectrogram)"
 
## Make ROC grid, saved in
# results/CV-grid/roc_grid.png
python lp.py \
    --grid-only \
    -d ./results/LogReg-combined \
    -d ./results/LogReg-HR-combined \
    -d ./results/RandomForest-spec-combined \
    -d ./results/RandomForest-FS-combined \
    -d ./results/RandomForest-FS-HR-combined \
    -d ./results/LSTM-combined \
    -e ./results/ETC-combined \
    -o ./final_figures

# Make ETC wake AUROC plot and so on.
python lp.py \
    -ng \
    -d ./results/LSTM-tr-healthy \
    -d ./results/LSTM-tr-clinical \
    -d ./results/LogReg-tr-healthy \
    -d ./results/LogReg-tr-clinical \
    -e ./results/ETC-wake \
    -o ./final_figures

# This creates a figure that shows a DREAMT subject with high AUROC for ETC wake model.
# And it colors the true wake/sleep states and the predicted wake/sleep states (at validation set 95% threshold).
python final_figures/high_etc_example.py
python final_figures/etc_demo.py
