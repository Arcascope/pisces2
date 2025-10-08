#!/bin/bash
#

TARGET_DIR=${1:-$PWD}
sudo chown -R $(whoami):$(whoami) "$TARGET_DIR"
