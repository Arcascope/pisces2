"""RunPod serverless handler for pisces2 training experiments."""

import os
import sys
import traceback

# Set matplotlib backend before any imports that might pull in matplotlib
os.environ["MPLBACKEND"] = "agg"

import subprocess
from pathlib import Path

import runpod

# Defer heavy imports to handler call so startup errors are caught and reported
# as job failures rather than silent exit code 1.


def upload_to_s3(local_dir: str, s3_path: str):
    """Upload a local directory to S3, preserving structure.

    Uses RESULTS_AWS_ACCESS_KEY_ID / RESULTS_AWS_SECRET_ACCESS_KEY env vars
    so that results uploads use real AWS credentials, independent of any
    S3-compatible credentials used by RunPod network storage.
    """
    env = os.environ.copy()
    # Override with results-specific AWS credentials if set
    if os.environ.get("RESULTS_AWS_ACCESS_KEY_ID"):
        env["AWS_ACCESS_KEY_ID"] = os.environ["RESULTS_AWS_ACCESS_KEY_ID"]
        env["AWS_SECRET_ACCESS_KEY"] = os.environ["RESULTS_AWS_SECRET_ACCESS_KEY"]
    if os.environ.get("RESULTS_AWS_DEFAULT_REGION"):
        env["AWS_DEFAULT_REGION"] = os.environ["RESULTS_AWS_DEFAULT_REGION"]

    cmd = ["aws", "s3", "sync", local_dir, s3_path, "--quiet"]
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        error_detail = result.stderr or result.stdout or "(no output)"
        raise RuntimeError(f"S3 upload failed (rc={result.returncode}): {error_detail}")


def handler(job):
    """RunPod serverless handler.

    Receives a JSON config (same format as example_configs/*.json),
    runs the training experiment, uploads results to S3, and returns
    status + summary metrics.
    """
    try:
        import run_config

        job_input = job["input"]

        # Run the experiment
        results_df = run_config.run_from_json(job_input)

        # Determine the output directory from the CV config
        cv_config = job_input.get("cv_config", {})
        run_extn = cv_config.get("run_extn")
        if run_extn is None:
            import time
            run_time = job_input.get("run_time", int(time.time()))
            num_classes = job_input.get("model_config", {}).get("num_classes", 4)
            run_extn = f"CV_{num_classes}_classes_{run_time}"

        results_dir = run_config.RESULTS_BASE_DIR / run_extn

        # Upload results to S3
        s3_bucket = os.environ.get("S3_BUCKET")
        s3_path = None
        if s3_bucket and results_dir.exists():
            from datetime import datetime
            s3_path = f"s3://{s3_bucket}/pisces2-results/{run_extn}-{datetime.now().isoformat(sep='__')}/"
            print(f"Uploading results to {s3_path}")
            upload_to_s3(str(results_dir), s3_path)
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
            "s3_path": s3_path,
            "summary_metrics": summary_metrics,
        }

    except Exception as e:
        traceback.print_exc()
        raise


runpod.serverless.start({"handler": handler})
