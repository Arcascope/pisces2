#!/bin/bash
# Invoke the pisces2 Lambda function with a JSON config payload.
#
# Usage:
#   ./aws-scripts/invoke.sh <config.json>          # synchronous (waits for result)
#   ./aws-scripts/invoke.sh <config.json> --async  # asynchronous (fire-and-forget)
#
# Environment variables:
#   FUNCTION_NAME   Lambda function name (default: pisces2-lambda)
#   AWS_REGION      Defaults to aws configure get region

set -euo pipefail

PAYLOAD_FILE="${1:?Usage: $0 <config.json> [--async]}"
ASYNC="${2:-}"

FUNCTION_NAME="${FUNCTION_NAME:-pisces2-lambda}"
AWS_REGION="${AWS_REGION:-$(aws configure get region)}"

if [ "$ASYNC" = "--async" ]; then
    INVOCATION_TYPE="Event"
    echo "=== Async invoke (fire-and-forget) ==="
else
    INVOCATION_TYPE="RequestResponse"
    echo "=== Sync invoke (waiting for result, up to 15 min) ==="
fi

echo "Function:  ${FUNCTION_NAME}"
echo "Payload:   ${PAYLOAD_FILE}"
echo "Region:    ${AWS_REGION}"
echo ""

RESPONSE_FILE=$(mktemp /tmp/lambda-response-XXXX.json)
trap "rm -f '$RESPONSE_FILE'" EXIT

aws lambda invoke \
    --function-name "$FUNCTION_NAME" \
    --invocation-type "$INVOCATION_TYPE" \
    --payload "file://${PAYLOAD_FILE}" \
    --cli-binary-format raw-in-base64-out \
    --region "$AWS_REGION" \
    "$RESPONSE_FILE"

echo ""
echo "=== Response ==="
python3 -m json.tool "$RESPONSE_FILE" 2>/dev/null || cat "$RESPONSE_FILE"
echo ""
