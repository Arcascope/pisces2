#!/bin/bash

count=${1:-30}
for ((i=1; i<=count; i++)); do
    ../warning_grep.sh python paper_run_all.py --json json-config/dreamt_l3o_long.json
done