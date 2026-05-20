#!/bin/bash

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
