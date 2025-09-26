#!/bin/bash

# get current run time in unix epoch
START_TIME=$(date +%s)

./paper_run_all.sh 2>&1 | tee "../paper_results/paper_run_all_log_${START_TIME}.txt"