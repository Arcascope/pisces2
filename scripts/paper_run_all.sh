#!/bin/bash

# if any command fails, end
set -e

# figure out the directory this script is in
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# change to that directory, which also contains the LOO/L3O JSON config running script + files
cd $DIR/../scripts

# if the first argument is "clean", then clean up all previous results
if [ "$1" == "clean" ]; then
    echo "Cleaning up previous results..."
    rm -rf ../paper_results/*
fi


echo "Running all experiments for the paper..."
echo "----------------------------------------"
echo "LOO, train on healthy, evaluate on healthy + HF clinical (HFC) + DREAMT..."
../warning_grep.sh python paper_run_config.py --json json-config/with-dreamt/tr_healthy.json && echo "Done tr_healthy!"

echo "LOO, train on healthy + HFC..."
../warning_grep.sh python paper_run_config.py --json json-config/with-dreamt/tr_hf.json && echo "Done tr_hf!"

echo "LOO, train on mix of healthy + HF clinical, evaluate on healthy + HFC..."
../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/tr_healthy_hf_mix.json && echo "Done tr_healthy_hf_mix!"

echo "LOO, training on DREAMT, evaluate on all..."
../warning_grep.sh python paper_run_config.py --json json-config/with-dreamt/tr_dreamt.json && echo "Done tr_dreamt!"

# echo "LOO, training on DREAMT + HF, evaluate on all..."
# ../warning_grep.sh python paper_run_config.py --json json-config/with-dreamt/tr_dreamt_hf.json && echo "Done tr_dreamt_hf!"

# echo "LOO all data..."
# ../warning_grep.sh python paper_run_config.py --json json-config/with-dreamt/tr_all.json && echo "Done tr_all!"

# ./l3o.sh

python make_all_figures_training_set_section.py
