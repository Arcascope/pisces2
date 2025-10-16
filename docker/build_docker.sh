#!/bin/bash

docker buildx build -t pisces2:"${1:-latest}" -f ./docker/Dockerfile "$PWD"
