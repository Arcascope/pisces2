#!/bin/bash
# Build, push, and deploy the pisces2 Lambda function via AWS SAM.
#
# Usage:
#   ./aws-scripts/deploy.sh [--guided] [extra sam deploy args...]
#
# On first run, pass --guided to walk through all settings interactively
# (SAM will save your choices to samconfig.toml for future runs).
# After that, just run ./aws-scripts/deploy.sh with no arguments.
#
# The only parameter this script always injects is ECRImageUri, because it is
# computed fresh from the newly pushed image.  Everything else (S3Bucket,
# FunctionName, MemorySize, etc.) lives in samconfig.toml so you only have to
# set it once.
#
# Optional environment variables:
#   AWS_REGION      Defaults to aws configure get region
#   AWS_ACCOUNT_ID  Defaults to sts get-caller-identity
#   ECR_REPO        ECR repository name (default: pisces2-lambda)
#   IMAGE_TAG       Docker image tag (default: latest)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TAG="${IMAGE_TAG:-latest}"
ECR_REPO="${ECR_REPO:-pisces2-lambda}"
AWS_REGION="${AWS_REGION:-$(aws configure get region)}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:${TAG}"

echo "=== Step 1: Build and push container image ==="
"$SCRIPT_DIR/ecr-push.sh" "$TAG"

echo ""
echo "=== Step 2: SAM deploy ==="

# Pull parameter_overrides out of samconfig.toml so they aren't wiped out when
# we pass --parameter-overrides on the CLI (SAM replaces, not merges).
SAMCONFIG="${SCRIPT_DIR}/../samconfig.toml"
TOML_PARAMS=""
if [ -f "$SAMCONFIG" ]; then
    TOML_PARAMS=$(awk '/parameter_overrides/,/\]/' "$SAMCONFIG" | grep -oP '"[^"]+"' | tr -d '"' | xargs)
fi

# ECRImageUri appended last so it wins over any stale value in the toml.
PARAM_OVERRIDES="${TOML_PARAMS:+${TOML_PARAMS} }ECRImageUri=${ECR_URI}"

sam deploy \
    --template-file template.yaml \
    --capabilities CAPABILITY_NAMED_IAM \
    --parameter-overrides $PARAM_OVERRIDES \
    --image-repository "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}" \
    "$@"

echo ""
echo "=== Deployment complete ==="
