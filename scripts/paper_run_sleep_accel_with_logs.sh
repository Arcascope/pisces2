#!/bin/bash

# get current run time in unix epoch
START_TIME=$(date +%s)

# run the main paper running script, logging all output (stdout + stderr) to a file with the start time in its name
# This script is in the same dir as the one you're reading, so we want a relative path here
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

# pass all args ($@) to the called script
"${SCRIPT_DIR}/paper_run_sleep_accel.sh" "$@" 2>&1 | tee "${SCRIPT_DIR}/../paper_results/paper_run_sleep_accel_log_${START_TIME}.txt"