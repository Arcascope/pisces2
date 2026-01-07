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

# Create a temporary file for the token
TOKEN_FILE=$(mktemp)
trap "rm -f $TOKEN_FILE" EXIT

# Write the token to the temporary file
gh auth token > "$TOKEN_FILE"

docker buildx build \
    --secret id=github_token,src="$TOKEN_FILE" \
    --build-arg USERNAME=pisces \
    --build-arg USER_ID=1001 \
    --build-arg GROUP_ID=1002 \
    $CACHE_ARG \
    -t pisces2:"${1:-latest}" \
    -f ./Dockerfile \
    "$PWD"