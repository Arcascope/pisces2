#!/bin/bash

set -e

NO_CACHE=${NO_CACHE:-false}

# add --no-cache if NO_CACHE is false
if [ "$NO_CACHE" = true ] ; then
    echo "Building without cache..."
    CACHE_ARG="--no-cache"
else
    CACHE_ARG=""
fi

docker buildx build \
    $CACHE_ARG \
    -t pisces2-jax:"${1:-latest}" \
    -f ./Dockerfile.jax \
    "$PWD"