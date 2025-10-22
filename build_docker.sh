#!/bin/bash

set -e

USE_CACHE=${USE_CACHE:-false}

# add --no-cache if USE_CACHE is false
if [ "$USE_CACHE" = false ] ; then
    echo "Building without cache..."
    CACHE_ARG="--no-cache"
else
    CACHE_ARG=""
fi

docker buildx build \
    $CACHE_ARG \
    -t pisces2:"${1:-latest}" \
    -f ./Dockerfile \
    "$PWD"
