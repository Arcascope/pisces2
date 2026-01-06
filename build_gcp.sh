#!/bin/zsh

#If you haven't run this before, run it 1x
#echo -n "$(gh auth token)" | gcloud secrets create github_token --data-file=-

# 1. Get the current branch name (replace slashes with dashes for Docker compatibility)
BRANCH_NAME=$(git rev-parse --abbrev-ref HEAD | sed 's/\//-/g')

# 2. Get the first 6 characters of the commit hash
COMMIT_SHA=$(git rev-parse --short=6 HEAD)

# 3. Combine them into a unique tag
UNIQUE_TAG="${BRANCH_NAME}-${COMMIT_SHA}"

echo "Building image with tag: ${UNIQUE_TAG}"

# 4. Run the cloud build
gcloud builds submit . \
    --config=cloudbuild.yaml \
    --substitutions=_IMAGE_TAG="${UNIQUE_TAG}"
