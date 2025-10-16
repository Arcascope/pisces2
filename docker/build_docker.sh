#!/bin/bash

docker buildx build --no-cache -t pisces2:"${1:-latest}" -f ./docker/Dockerfile "$PWD"
