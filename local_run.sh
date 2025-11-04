#!/bin/bash
docker run -it --gpus all --ipc=host --security-opt label=disable \
  --rm \
  -v "$PWD":/home/pisces2/workspace \
  -v "$HOME"/Engineering/Work/pisces2/data:/home/pisces2/workspace/data \
  --name pisces2scripts \
  -w /home/pisces2/workspace \
  pisces2:latest
