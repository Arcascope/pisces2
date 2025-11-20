#!/bin/bash

SET_DIR=${1}

python src/pisces2/live_plotting.py -d new_results/"$SET_DIR"-loox-hybrid -o new_results/"$SET_DIR"-loox-hybrid -3 --title-tag "$SET_DIR"
