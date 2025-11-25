#!/bin/bash
docker run -it --gpus all --ipc=host --security-opt label=disable \
  --rm \
  -v "$PWD":/home/ubuntu/workspace \
  -v "$HOME"/Engineering/Work/pisces2/data:/home/ubuntu/workspace/data \
  --name pisces2scripts \
  -w /home/ubuntu/workspace \
  pisces2:latest
