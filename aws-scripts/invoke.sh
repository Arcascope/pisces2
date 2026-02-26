#!/bin/bash
# Invoke the pisces2 Lambda function with a JSON config payload.
#
# Usage — single combined config file (same format run_config.py --json expects):
#   ./aws-scripts/invoke.sh --json config.json
#
# Usage — separate config files (mirrors run_config.py CLI flags):
#   ./aws-scripts/invoke.sh -mc model.json -cvc cv.json -tc training.json [-pc processing.json]
#
# Optional flags (can be combined with either form above):
#   --async / -a          Fire-and-forget (default: synchronous, waits up to 15 min)
#   --shard-mod N         Fan-out: spawn N async Lambda workers (-mod alias)
#   --shard-residue R     Worker mode: this shard's residue index (-res alias)
#   --run-extn NAME       Override cv_config.run_extn (output directory name)
#   --enable-plotting / --no-enable-plotting
#   --dry-run             Print the assembled payload without invoking
#
# Environment variables:
#   FUNCTION_NAME   Lambda function name (default: pisces2-lambda)
#   AWS_REGION      Defaults to aws configure get region

set -euo pipefail

FUNCTION_NAME="${FUNCTION_NAME:-pisces2-lambda}"
AWS_REGION="${AWS_REGION:-$(aws configure get region)}"

# ── Argument parsing ──────────────────────────────────────────────────────────
JSON_FILE=""
MC_FILE=""
CVC_FILE=""
TC_FILE=""
PC_FILE=""
ASYNC=""
SHARD_MOD=""
SHARD_RESIDUE=""
RUN_EXTN=""
ENABLE_PLOTTING=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --json|-j)          JSON_FILE="$2";       shift 2 ;;
        --model-config|-mc) MC_FILE="$2";         shift 2 ;;
        --cv-config|-cvc)   CVC_FILE="$2";        shift 2 ;;
        --training-config|-tc) TC_FILE="$2";      shift 2 ;;
        --processing-config|-pc) PC_FILE="$2";    shift 2 ;;
        --async|-a)         ASYNC="--async";       shift   ;;
        --shard-mod|-mod)   SHARD_MOD="$2";       shift 2 ;;
        --shard-residue|-res) SHARD_RESIDUE="$2"; shift 2 ;;
        --run-extn)         RUN_EXTN="$2";         shift 2 ;;
        --enable-plotting)  ENABLE_PLOTTING="true"; shift  ;;
        --no-enable-plotting) ENABLE_PLOTTING="false"; shift ;;
        --dry-run)          DRY_RUN=true;          shift   ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Run with no args to see usage." >&2
            exit 1
            ;;
    esac
done

# ── Validate inputs ───────────────────────────────────────────────────────────
if [[ -z "$JSON_FILE" && -z "$MC_FILE" && -z "$CVC_FILE" && -z "$TC_FILE" ]]; then
    cat >&2 <<'EOF'
Usage:
  Single file:    ./aws-scripts/invoke.sh --json config.json [options]
  Separate files: ./aws-scripts/invoke.sh -mc model.json -cvc cv.json -tc training.json [-pc proc.json] [options]

Options:
  --async / -a            Fire-and-forget invocation
  --shard-mod N / -mod N  Fan-out: invoke N async Lambda workers
  --shard-residue R / -res R  Worker mode: this shard index
  --run-extn NAME         Override output directory name
  --enable-plotting / --no-enable-plotting
  --dry-run               Print payload without invoking
EOF
    exit 1
fi

# ── Assemble payload with Python ──────────────────────────────────────────────
# Build a Python one-liner that merges however many config files were supplied
# and applies any CLI overrides, then writes JSON to a temp file.
PAYLOAD_FILE=$(mktemp /tmp/lambda-payload-XXXX.json)
trap "rm -f '$PAYLOAD_FILE'" EXIT

python3 - <<PYEOF
import json, sys

payload = {}

# Single combined file
json_file = ${JSON_FILE:+"'$JSON_FILE'"} or None
if json_file:
    with open(json_file) as f:
        payload = json.load(f)

# Separate config files
for key, path_str in [
    ("model_config",    ${MC_FILE:+"'$MC_FILE'"}  or None),
    ("cv_config",       ${CVC_FILE:+"'$CVC_FILE'"} or None),
    ("training_config", ${TC_FILE:+"'$TC_FILE'"}  or None),
    ("processing_config", ${PC_FILE:+"'$PC_FILE'"} or None),
]:
    if path_str:
        with open(path_str) as f:
            payload[key] = json.load(f)

# CLI overrides
shard_mod  = ${SHARD_MOD:+"$SHARD_MOD"}  if "${SHARD_MOD}"  else None
shard_res  = ${SHARD_RESIDUE:+"$SHARD_RESIDUE"} if "${SHARD_RESIDUE}" else None
run_extn   = "${RUN_EXTN}"   or None
plotting   = "${ENABLE_PLOTTING}" or None

if shard_mod  is not None: payload["shard_mod"]      = int(shard_mod)
if shard_res  is not None: payload["shard_residue"]  = int(shard_res)
if run_extn:
    payload.setdefault("cv_config", {})["run_extn"] = run_extn
if plotting is not None:
    payload["enable_plotting"] = plotting == "true"

with open("$PAYLOAD_FILE", "w") as f:
    json.dump(payload, f, indent=2)

print(json.dumps(payload, indent=2))
PYEOF

# ── Dry run ───────────────────────────────────────────────────────────────────
if $DRY_RUN; then
    echo ""
    echo "=== Dry run — payload above, no Lambda invocation ==="
    exit 0
fi

# ── Determine invocation type ─────────────────────────────────────────────────
# Fan-out (shard_mod without shard_residue) is always async;
# otherwise respect the --async flag.
if [[ -n "$SHARD_MOD" && -z "$SHARD_RESIDUE" ]]; then
    INVOCATION_TYPE="RequestResponse"   # sync so we wait for the fan-out ack
    echo "=== Fan-out invoke (shard_mod=${SHARD_MOD}, waiting for orchestrator ack) ==="
elif [[ "$ASYNC" == "--async" ]]; then
    INVOCATION_TYPE="Event"
    echo "=== Async invoke (fire-and-forget) ==="
else
    INVOCATION_TYPE="RequestResponse"
    echo "=== Sync invoke (waiting for result, up to 15 min) ==="
fi

echo "Function:  ${FUNCTION_NAME}"
echo "Region:    ${AWS_REGION}"
echo ""

# ── Invoke ────────────────────────────────────────────────────────────────────
RESPONSE_FILE=$(mktemp /tmp/lambda-response-XXXX.json)
trap "rm -f '$PAYLOAD_FILE' '$RESPONSE_FILE'" EXIT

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
