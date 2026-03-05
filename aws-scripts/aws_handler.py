"""AWS Lambda handler for pisces2 training experiments.

Event format — same JSON config as example_configs/*.json, with optional
shard parameters for parallelised LOO cross-validation:

    {
        "model_config":    { ... },
        "cv_config":       { ... },
        "training_config": { ... },
        "processing_config": { ... },   # optional
        "shard_mod":      5,            # optional: total number of shards
        "shard_residue":  2,            # optional: this worker's shard index (0-based)
        "data_s3_bucket":               "pisces2-data",  # optional: override DATA_S3_BUCKET env var
        "data_s3_prefix":               "data",          # optional: override DATA_S3_PREFIX env var
        "data_s3_feature_cache_prefix": "feature_cache", # optional: override DATA_S3_FEATURE_CACHE_PREFIX env var
    }

Sklearn RF HPO mode — add "sklearn_hpo_config" to the event:

    {
        "model_config":       { "name": "random_forest", ... },
        "cv_config":          { ... },
        "training_config":    { ... },
        "processing_config":  { ... },   # optional
        "sklearn_hpo_config": {
            "param_grid": {
                "num_trees":                      [100, 200, 300],
                "max_depth":                      [null, 5, 10],
                "min_examples":                   [1, 5],
                "num_candidate_attributes_ratio": [0.5, 1.0]
            },
            "search_type": "grid",
            "cv_folds":    5,
            "scoring":     "roc_auc_ovr",
            "n_jobs":      1
        },
        "shard_mod":      4,            # optional: split param grid across 4 workers
        "shard_residue":  0,            # optional: this worker handles combos i%4==0
        "data_s3_bucket": "pisces2-data",
        "data_s3_prefix": "data",
    }

Modes
-----
Normal (no shard keys):
    Runs all LOO folds, uploads results to S3.

Fan-out (shard_mod present, shard_residue absent):
    Asynchronously invokes N copies of this Lambda function — each with a
    distinct shard_residue — and returns immediately.  Requires the function
    to have lambda:InvokeFunction permission on itself.
    The target function name defaults to context.function_name; override with
    the LAMBDA_FUNCTION_NAME env var.

Worker (both shard_mod and shard_residue present):
    Runs only the LOO folds where  i % shard_mod == shard_residue.
    Results land in  /tmp/results/<run_extn>/shards/<R>_of_<N>/
    and are uploaded to  s3://<S3_BUCKET>/pisces2-results/<run_extn>/
    preserving the shards/ subdirectory structure so that combine_shards.py
    can be run directly on a local sync of that S3 prefix.

Environment variables
---------------------
S3_BUCKET                        Results bucket; uploads go to s3://<S3_BUCKET>/<run_extn>/.
DATA_S3_BUCKET                   Source bucket for data + feature cache downloads.
DATA_S3_PREFIX                   Key prefix for training data (default: "data").
DATA_S3_FEATURE_CACHE_PREFIX     Key prefix for feature cache (default: "feature_cache").
LAMBDA_FUNCTION_NAME             Override the target function name for fan-out invocations.
RESULTS_AWS_ACCESS_KEY_ID        Separate AWS credentials for result uploads (optional).
RESULTS_AWS_SECRET_ACCESS_KEY
RESULTS_AWS_DEFAULT_REGION
"""

import json
import os
import subprocess
import traceback
from pathlib import Path

# Must be set before any matplotlib import
os.environ["MPLBACKEND"] = "agg"

import boto3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download_data_from_s3(s3_bucket: str, s3_prefix: str, local_dir: Path) -> None:
    """Sync a dataset prefix from S3 to a local /tmp directory."""
    local_dir.mkdir(parents=True, exist_ok=True)
    s3_uri = f"s3://{s3_bucket}/{s3_prefix.strip('/')}/"
    print(f"Downloading data: {s3_uri} -> {local_dir}")
    result = subprocess.run(
        ["aws", "s3", "sync", s3_uri, str(local_dir), "--quiet"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"S3 data download failed (rc={result.returncode}): "
            f"{result.stderr or result.stdout or '(no output)'}"
        )


def upload_to_s3(local_dir: Path, s3_path: str) -> None:
    """Upload a local directory to S3, optionally using results-specific credentials.

    Uses RESULTS_AWS_ACCESS_KEY_ID / RESULTS_AWS_SECRET_ACCESS_KEY env vars
    so that results uploads use real AWS credentials, independent of any
    S3-compatible credentials used by the Lambda execution role.
    """
    env = os.environ.copy()
    if os.environ.get("RESULTS_AWS_ACCESS_KEY_ID"):
        env["AWS_ACCESS_KEY_ID"] = os.environ["RESULTS_AWS_ACCESS_KEY_ID"]
        env["AWS_SECRET_ACCESS_KEY"] = os.environ["RESULTS_AWS_SECRET_ACCESS_KEY"]
    if os.environ.get("RESULTS_AWS_DEFAULT_REGION"):
        env["AWS_DEFAULT_REGION"] = os.environ["RESULTS_AWS_DEFAULT_REGION"]

    result = subprocess.run(
        ["aws", "s3", "sync", str(local_dir), s3_path, "--quiet"],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"S3 upload failed (rc={result.returncode}): "
            f"{result.stderr or result.stdout or '(no output)'}"
        )


def invoke_shard_workers(
    function_name: str, event: dict, shard_mod: int
) -> list[dict]:
    """Asynchronously invoke N copies of this Lambda, one per shard_residue.

    Uses InvocationType='Event' (async fire-and-forget).  Each worker uploads
    its own results to S3 independently; use combine_shards.py afterward.

    Returns a list of dicts with shard_residue, status_code, and request_id.
    """
    client = boto3.client("lambda")
    responses = []
    for r in range(shard_mod):
        shard_event = {**event, "shard_residue": r, "shard_mod": shard_mod}
        print(f"  Invoking shard {r}/{shard_mod} on {function_name}")
        resp = client.invoke(
            FunctionName=function_name,
            InvocationType="Event",  # async — returns immediately
            Payload=json.dumps(shard_event).encode(),
        )
        responses.append(
            {
                "shard_residue": r,
                "status_code": resp["StatusCode"],
                "request_id": resp["ResponseMetadata"]["RequestId"],
            }
        )
    return responses


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def handler(event, context):
    """AWS Lambda entry point for pisces2 CV experiments.

    Supports three modes — see module docstring for details.
    """
    try:
        shard_mod = event.get("shard_mod")
        shard_residue = event.get("shard_residue")

        # ── Fan-out mode ───────────────────────────────────────────────────
        if shard_mod is not None and shard_residue is None:
            function_name = os.environ.get("LAMBDA_FUNCTION_NAME", context.function_name)
            print(f"Fan-out mode: spawning {shard_mod} shard workers on {function_name}")
            workers = invoke_shard_workers(function_name, event, shard_mod)
            print(f"Fan-out complete: {shard_mod} async invocations dispatched")
            return {
                "status": "fanned_out",
                "shard_mod": shard_mod,
                "function_name": function_name,
                "workers": workers,
            }

        # ── Normal / worker mode ───────────────────────────────────────────
        import run_config

        # Optionally download dataset files and feature cache from S3 to /tmp.
        # Both live in the same data bucket under separate prefixes:
        #   s3://<DATA_S3_BUCKET>/data/          -> /tmp/data/
        #   s3://<DATA_S3_BUCKET>/feature_cache/ -> /tmp/feature_cache/
        data_s3_bucket = event.get("data_s3_bucket") or os.environ.get("DATA_S3_BUCKET")
        if data_s3_bucket:
            data_s3_prefix = event.get("data_s3_prefix") or os.environ.get(
                "DATA_S3_PREFIX", "data"
            )
            download_data_from_s3(
                s3_bucket=data_s3_bucket,
                s3_prefix=data_s3_prefix,
                local_dir=Path(run_config.DATA_BASE_DIR),
            )
            feature_cache_prefix = event.get("data_s3_feature_cache_prefix") or os.environ.get(
                "DATA_S3_FEATURE_CACHE_PREFIX", "feature_cache"
            )
            download_data_from_s3(
                s3_bucket=data_s3_bucket,
                s3_prefix=feature_cache_prefix,
                local_dir=Path(run_config.FEATURE_CACHE_DIR),
            )

        # Run the experiment
        sklearn_hpo_cfg = event.get("sklearn_hpo_config")
        cv_config_dict = event.get("cv_config", {})

        if sklearn_hpo_cfg is not None:
            # Sklearn RF HPO mode
            results_df = run_config.run_sklearn_rf_hpo_from_json(
                json_dict=event,
                hpo_config_dict=sklearn_hpo_cfg,
                shard_residue=shard_residue,
                shard_mod=shard_mod,
            )
        else:
            # Standard CV mode — shard_mod / shard_residue already in event dict
            results_df = run_config.run_from_json(event)

        # Resolve the output directory
        run_extn = cv_config_dict.get("run_extn")
        if run_extn is None:
            import time as _time
            run_time = event.get("run_time", int(_time.time()))
            num_classes = event.get("model_config", {}).get("num_classes", 4)
            if sklearn_hpo_cfg is not None:
                run_extn = f"RF_HPO_{num_classes}_classes_{run_time}"
            else:
                run_extn = f"CV_{num_classes}_classes_{run_time}"

        results_dir = run_config.RESULTS_BASE_DIR / run_extn

        # Upload results to S3.
        # Results go to s3://<S3_BUCKET>/<run_extn>/, preserving the
        # shards/<R>_of_<N>/ subdirectory structure so that combine_shards.py
        # works directly on a local sync of that prefix.
        s3_bucket = os.environ.get("S3_BUCKET")
        s3_path = None
        if s3_bucket and results_dir.exists():
            s3_path = f"s3://{s3_bucket}/{run_extn}/"
            print(f"Uploading results to {s3_path}")
            upload_to_s3(results_dir, s3_path)
            print("Upload complete.")

        # Build summary metrics
        summary_metrics = {}
        if results_df is not None and len(results_df) > 0:
            for metric in [
                "wake_accuracy_val_threshold",
                "sleep_accuracy_val_threshold",
                "wake_accuracy_test_threshold",
                "sleep_accuracy_test_threshold",
                "overall_accuracy",
            ]:
                if metric in results_df.columns:
                    summary_metrics[metric] = {
                        "mean": float(results_df[metric].mean()),
                        "std": float(results_df[metric].std()),
                    }

        return {
            "status": "completed",
            "shard_residue": shard_residue,
            "shard_mod": shard_mod,
            "s3_path": s3_path,
            "summary_metrics": summary_metrics,
        }

    except BaseException:
        # BaseException catches SystemExit / sys.exit() in addition to Exception,
        # which is important because sys.exit() bypasses 'except Exception' and
        # shows up in CloudWatch as Runtime.ExitError with no traceback.
        traceback.print_exc()
        raise
