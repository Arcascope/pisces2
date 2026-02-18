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
    -d ./results/sk-LogReg-tr-healthy \
    -o ./results/combined/LogReg-h \
    -a legend_key "A. Log Reg (tr: Healthy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-clinical \
    -o ./results/combined/LogReg-c \
    -a legend_key "B. Log Reg (tr: Clinical)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-healthy_and_clinical \
    -o ./results/combined/LogReg-hc \
    -a legend_key "C. Log Reg (tr: Healthy+Clinical)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-healthy_and_dreamt \
    -o ./results/combined/LogReg-hd \
    -a legend_key "D. Log Reg (tr: Healthy+Dreamt)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-clinical_and_dreamt \
    -o ./results/combined/LogReg-cd \
    -a legend_key "E. Log Reg (tr: Clinical+Dreamt)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-hcd \
    -o ./results/combined/LogReg-hcd \
    -a legend_key "F. Log Reg (tr: Healthy+Clinical+Dreamt)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/sk-LogReg-tr-weaver \
    -o ./results/combined/LogReg-w \
    -a legend_key "G. Log Reg (tr: Weaver)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-healthy \
    -o ./results/combined/LSTM-h \
    -a legend_key "H. LSTM (tr: Healthy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LSTM-tr-clinical \
    -o ./results/combined/LSTM-c \
    -a legend_key "I. LSTM (tr: Clinical)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/SpectralUNetTransformer-train-healthy \
    -o ./results/combined/TrUNet-h \
    -a legend_key "J. TrUNet (tr: Healthy)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/SpectralUNetTransformer-train-healthy-dreamt \
    -d ./results/SpectralUNetTransformer-train-healthy-dreamt-test-clinical \
    -o ./results/combined/TrUNet-hd \
    -a legend_key "K. TrUNet (tr: Healthy+Dreamt)"


## Make ROC grid, saved in
python lp.py \
    --grid-only \
    -d ./results/combined/LSTM-h \
    -d ./results/combined/LSTM-c \
    -d ./results/combined/LogReg-h \
    -d ./results/combined/LogReg-c \
    -d ./results/combined/LogReg-hc \
    -d ./results/combined/LogReg-hd \
    -d ./results/combined/LogReg-cd \
    -d ./results/combined/LogReg-hcd \
    -d ./results/combined/LogReg-w \
    -d ./results/combined/TrUNet-hd \
    -d ./results/combined/TrUNet-h \
    -e ./results/ETC-combined \
    -o ./results/combined/

# Make ETC wake AUROC plot and so on.
python lp.py \
    -ng \
    -d ./results/sk-LogReg-tr-clinical \
    -d ./results/sk-LogReg-tr-clinical_and_dreamt \
    -d ./results/sk-LogReg-tr-hcd \
    -d ./results/sk-LogReg-tr-healthy \
    -d ./results/sk-LogReg-tr-healthy_and_clinical \
    -d ./results/sk-LogReg-tr-healthy_and_dreamt \
    -d ./results/sk-LogReg-tr-weaver \
    -d ./results/LSTM-tr-healthy \
    -d ./results/LSTM-tr-clinical\
    -d ./results/SpectralUNetTransformer-train-healthy \
    -d ./results/SpectralUNetTransformer-train-healthy-dreamt \
    -d ./results/SpectralUNetTransformer-train-healthy-dreamt-test-clinical \
    -e ./results/ETC-wake \
    -o ./results/combined/
