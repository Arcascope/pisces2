#!/bin/bash

json_config="json-config/no-dreamt/l3o_train_with_hf.json" # "json-config/with-dreamt/l3o_train_with_dreamt.json"

count=${1:-30}
for ((i=1; i<=count; i++)); do
    ../warning_grep.sh python paper_run_config.py \
        --json "$json_config"
done