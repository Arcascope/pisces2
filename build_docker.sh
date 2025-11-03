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

# Create a temporary file for the token
TOKEN_FILE=$(mktemp)
trap "rm -f $TOKEN_FILE" EXIT

# Write the token to the temporary file
gh auth token > "$TOKEN_FILE"

docker buildx build \
    --secret id=github_token,src="$TOKEN_FILE" \
    $CACHE_ARG \
    -t pisces2:"${1:-latest}" \
    -f ./Dockerfile \
    "$PWD"