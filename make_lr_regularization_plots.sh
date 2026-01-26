
python ./src/pisces2/roc_analysis.py \
    -d ./results/ETC-wake \
    -o ./results/ETC-combined \
    -a legend_key "ETC"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LogReg-tr-clinical \
    -d ./results/LogReg-tr-healthy \
    -o ./results/LogReg-combined \
    -a legend_key "A. Log Reg (L1reg 3e-5)"
python ./src/pisces2/roc_analysis.py \
    -d ./results/LogReg-tr-healthy-l1reg-1e-3-tv-1e-5-fft-0.0 \
    -d ./results/LogReg-tr-clinical-l1reg-1e-3-tv-1e-5-fft-0.0 \
    -o ./results/LogReg-combined-reg \
    -a legend_key "B. Log Reg (L1reg 1e-3, TV 1e-5)"

python lp.py \
    --grid-only \
    -d ./results/LogReg-combined \
    -d ./results/LogReg-combined-reg \
    -e ./results/ETC-combined \
    -o ./final_figures-2
