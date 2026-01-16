#!/bin/bash


export PROJECT_ID=$(gcloud config get-value project)
export USERNAME=$(whoami)

docker run -it --gpus all   --ipc=host   \
    --ulimit memlock=-1 --ulimit stack=67108864   \
    --security-opt label=disable   \
    -v $PWD/workspace/data:/home/pisces/workspace/data   \
    -v $PWD/workspace/example_configs:/home/pisces/workspace/example_configs  \
    -v $PWD/workspace/results:/home/pisces/workspace/results   \
    --name pisces2-instance   \
    us-central1-docker.pkg.dev/$PROJECT_ID/pisces-containers/pisces2:latest   \
    /bin/bash