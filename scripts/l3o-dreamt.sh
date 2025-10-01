#!/bin/bash

count=${1:-30}
for ((i=1; i<=count; i++)); do
    ../warning_grep.sh python paper_run_config.py \
        --json json-config/with-dreamt/l3o_train_with_dreamt_hpo-auc.json
done