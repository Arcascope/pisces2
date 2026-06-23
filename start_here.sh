#!/bin/bash

set -e

# Deletes everything.
./hard_reset.sh

# Runs all the models that don't benefit from GPU
./run_cpu.sh

# Optionally, run the GPU models
if [[ "$1" == "-gpu" || "$1" == "--gpu" ]]; then
    ./run_lstm.sh
fi

./make_all_plots.sh --reset