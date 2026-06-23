#!/bin/bash
################
# Runs the pisces2 container with current src/ changes visible. 
# This requires 1 argument: where the data/ directory is on your machine.
# Without this, the Docker won't have access to the data sets.
#
# Example: My data is stored in ~/data. No matter where I have this script located, I can run:
#   ./local_docker.sh ~/data

# set the pisces data dir
if [ -z "$1" ]; then
  echo "Usage: $0 <host_pisces_data_dir>" >&2
  exit 1
fi

HOST_PISCES_DATA_DIR=$1

docker run -it --gpus all --ipc=host --security-opt label=disable \
  --rm \
  -e PISCES_DATA_DIR=/home/ubuntu/data \
  -v "$PWD":/home/ubuntu/workspace \
  -v "$HOST_PISCES_DATA_DIR":/home/ubuntu/data \
  --name pisces2scripts \
  -w /home/ubuntu/workspace \
  pisces2:latest
