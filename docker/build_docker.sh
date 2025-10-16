#!/bin/bash

docker buildx build --no-cache -t pisces2:v0.5 -f ./docker/Dockerfile "$PWD"
