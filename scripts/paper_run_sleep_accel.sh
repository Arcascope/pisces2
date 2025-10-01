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
echo "LOO, train on healthy + clinical..."
# ../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/tr_healthy_clinical_mix.json && echo "Done training on healthy + clinical!"

echo "LOO, train on clinical..."
../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/tr_clinical.json && echo "Done training on clinical!"

echo "LOO, train on healthy, evaluate on healthy + clinical..."
../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/tr_healthy.json && echo "Done training on healthy!"

# ./l3o.sh

python make_all_figures_training_set_section.py
