#!/bin/bash
# Download pisces2 results from S3 to a local directory.
#
# Usage:
#   ./aws-scripts/sync-results.sh <run_extn> [local_dir]
#
# Examples:
#   ./aws-scripts/sync-results.sh CV_4_classes_1714000000
#   ./aws-scripts/sync-results.sh CV_4_classes_1714000000 ./results/my_run
#
# After syncing, run combine_shards.py if the run used sharding:
#   python combine_shards.py results/my_run
#
# Environment variables:
#   S3_BUCKET     S3 bucket containing results (required)
#   AWS_REGION    Defaults to aws configure get region

set -euo pipefail

RUN_EXTN="${1:?Usage: $0 <run_extn> [local_dir]}"
LOCAL_DIR="${2:-results/${RUN_EXTN}}"

S3_BUCKET="${S3_BUCKET:?S3_BUCKET env var is required}"
AWS_REGION="${AWS_REGION:-$(aws configure get region)}"

S3_PATH="s3://${S3_BUCKET}/pisces2-results/${RUN_EXTN}/"

echo "=== Syncing results ==="
echo "From: ${S3_PATH}"
echo "To:   ${LOCAL_DIR}"
echo ""

mkdir -p "$LOCAL_DIR"
aws s3 sync "$S3_PATH" "$LOCAL_DIR" --region "$AWS_REGION"

echo ""
echo "Sync complete: ${LOCAL_DIR}"

# Detect shards and suggest combine step
SHARDS_DIR="${LOCAL_DIR}/shards"
if [ -d "$SHARDS_DIR" ]; then
    N_SHARDS=$(ls -1 "$SHARDS_DIR" | wc -l | tr -d ' ')
    echo ""
    echo "Found ${N_SHARDS} shard(s) in ${SHARDS_DIR}."
    echo "Run the following to combine them:"
    echo ""
    echo "  python combine_shards.py '${LOCAL_DIR}'"
    echo ""
fi
