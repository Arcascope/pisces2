#!/bin/bash

# figure out the directory this script is in
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# change to that directory, which also contains the LOO/L3O JSON config running script + files
cd $DIR/../scripts

../warning_grep.sh python paper_run_all.py --json json-config/with-dreamt/tr_healthy.json
../warning_grep.sh python paper_run_all.py --json json-config/with-dreamt/tr_hf.json
../warning_grep.sh python paper_run_all.py --json json-config/no-dreamt/tr_healthy_hf_mix.json

../warning_grep.sh python paper_run_all.py --json json-config/with-dreamt/tr_dreamt.json
../warning_grep.sh python paper_run_all.py --json json-config/with-dreamt/tr_dreamt_hf.json
../warning_grep.sh python paper_run_all.py --json json-config/with-dreamt/tr_all.json

./l3o.sh
