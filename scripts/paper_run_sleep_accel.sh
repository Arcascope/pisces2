#!/bin/bash

# if any command fails, end
set -e

# figure out the directory this script is in
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# change to that directory, which also contains the LOO/L3O JSON config running script + files
cd $DIR/../scripts

# Parse command line arguments
EXPERIMENTS_TO_RUN=()
CLEAN_MODE=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        clean)
            CLEAN_MODE=true
            shift
            ;;
        -t)
            shift
            # Collect all following numeric arguments
            while [[ $# -gt 0 && $1 =~ ^[0-9]+$ ]]; do
                EXPERIMENTS_TO_RUN+=("$1")
                shift
            done
            ;;
        [0-9]*)
            EXPERIMENTS_TO_RUN+=("$1")
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [clean] [-t] [experiment_numbers...]"
            echo "Example: $0 -t 1 2"
            echo "Example: $0 1 2 3"
            echo "Example: $0 clean -t 1"
            exit 1
            ;;
    esac
done

# If no experiments specified, run all
if [ ${#EXPERIMENTS_TO_RUN[@]} -eq 0 ]; then
    EXPERIMENTS_TO_RUN=(1 2 3)
fi

# Clean up if requested
if [ "$CLEAN_MODE" = true ]; then
    echo "Cleaning up previous results..."
    rm -rf ../paper_results/*
fi

echo "Running experiments: ${EXPERIMENTS_TO_RUN[*]}"
echo "----------------------------------------"


# run L3O first in the background
# echo "L3O, train on healthy + clinical, evaluate on healthy + clinical..."
# ./l3o.sh &

# run LOO experiments, one by one because they all bin into the same output directory
for exp in "${EXPERIMENTS_TO_RUN[@]}"; do
    case $exp in
        1)
            echo "LOO, train on healthy, evaluate on healthy + clinical..."
            ../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/01_tr_healthy.json && echo "Done training on healthy!"
            ;;
        2)
            echo "LOO, train on clinical..."
            ../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/02_tr_clinical.json && echo "Done training on clinical!"
            ;;
        3)
            echo "LOO, train on healthy + clinical..."
            ../warning_grep.sh python paper_run_config.py --json json-config/no-dreamt/03_tr_healthy_clinical_mix.json && echo "Done training on healthy + clinical!"
            ;;
        *)
            echo "Warning: Unknown experiment number $exp, skipping..."
            ;;
    esac
done

python make_all_figures_training_set_section.py
