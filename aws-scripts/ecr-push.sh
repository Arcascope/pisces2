#!/bin/bash
# Build the pisces2 Lambda container image and push it to ECR.
#
# Usage:
#   ./aws-scripts/ecr-push.sh [TAG]
#
# Environment variables (all optional — auto-detected from AWS CLI):
#   AWS_REGION        e.g. us-east-1
#   AWS_ACCOUNT_ID    e.g. 123456789012
#   ECR_REPO          ECR repository name (default: pisces2-lambda)
#   NO_CACHE          Set to "true" to build without Docker layer cache

set -euo pipefail

TAG="${1:-latest}"
AWS_REGION="${AWS_REGION:-$(aws configure get region)}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
ECR_REPO="${ECR_REPO:-pisces2-lambda}"
ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}"

CACHE_ARG=""
if [ "${NO_CACHE:-false}" = "true" ]; then
    echo "Building without Docker cache..."
    CACHE_ARG="--no-cache"
fi

# Provide GitHub token for pip to install private git deps (senpy)
TOKEN_FILE=$(mktemp)
trap "rm -f '$TOKEN_FILE'" EXIT
gh auth token > "$TOKEN_FILE"

echo "=== Creating ECR repository (if not exists) ==="
aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" \
    > /dev/null 2>&1 \
    || aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION" \
        --image-scanning-configuration scanOnPush=true \
        > /dev/null

echo "=== Authenticating Docker to ECR ==="
aws ecr get-login-password --region "$AWS_REGION" \
    | docker login --username AWS --password-stdin \
        "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

echo "=== Building Lambda image (tag: ${ECR_REPO}:${TAG}) ==="
docker buildx build \
    --platform linux/amd64 \
    --secret id=github_token,src="$TOKEN_FILE" \
    $CACHE_ARG \
    -t "${ECR_REPO}:${TAG}" \
    -f Dockerfile.lambda \
    "$PWD"

echo "=== Tagging and pushing to ECR ==="
docker tag "${ECR_REPO}:${TAG}" "${ECR_URI}:${TAG}"
docker push "${ECR_URI}:${TAG}"

echo ""
echo "Pushed: ${ECR_URI}:${TAG}"
echo ""
echo "ECR_IMAGE_URI=${ECR_URI}:${TAG}"
