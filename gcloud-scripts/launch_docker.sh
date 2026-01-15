#!/bin/bash

docker run -it --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864  \
    -v $PWD:/home/pisces/workspace \
    pisces2:latest \
    /bin/bash