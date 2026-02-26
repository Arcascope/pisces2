"""CLI tool for submitting pisces2 training jobs to RunPod Serverless.

Usage:
    # Single JSON config
    python scripts/runpod_submit.py --json example_configs/my_config.json
    python scripts/runpod_submit.py --json example_configs/my_config.json --poll

    # Separate spec files (mirrors run_config.py -mc/-cvc/-tc/-pc)
    python scripts/runpod_submit.py -pc config/processing/spectrogram.json \\
        -mc config/models/lstm.json \\
        -cvc config/cv/tr_h_test_hcdw_mc3.json \\
        -tc config/training/lstm.json \\
        -extn LSTM-tr-healthy

    # Check job status
    python scripts/runpod_submit.py --status <job_id>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("requests is required: pip install requests")
    sys.exit(1)


def load_env():
    """Load RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID from env or .env file."""
    # Try loading from .env file if vars aren't already set
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip("\"'")
                if key not in os.environ:
                    os.environ[key] = value

    api_key = os.environ.get("RUNPOD_API_KEY")
    gpu_endpoint_id = os.environ.get("GPU_RUNPOD_ENDPOINT_ID")
    cpu_endpoint_id = os.environ.get("CPU_RUNPOD_ENDPOINT_ID")

    if not api_key:
        print(f"Error: RUNPOD_API_KEY not set (env var or {str(env_file.absolute)} file)")
        sys.exit(1)
    if not gpu_endpoint_id:
        print(f"Error: GPU_RUNPOD_ENDPOINT_ID not set (env var or {str(env_file.absolute)} file)")
        sys.exit(1)
    if not cpu_endpoint_id:
        print(f"Error: CPU_RUNPOD_ENDPOINT_ID not set (env var or {str(env_file.absolute)} file)")
        sys.exit(1)

    return api_key, gpu_endpoint_id, cpu_endpoint_id


def submit_job(api_key: str, endpoint_id: str, config: dict) -> str:
    """Submit a job to RunPod and return the job ID."""
    url = f"https://api.runpod.ai/v2/{endpoint_id}/run"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"input": config}

    resp = requests.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()
    job_id = data["id"]
    print(f"Job submitted: {job_id}")
    print(f"Status: {data.get('status', 'UNKNOWN')}")
    return job_id


def check_status(api_key: str, endpoint_id: str, job_id: str) -> dict:
    """Check status of a RunPod job."""
    url = f"https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}"
    headers = {"Authorization": f"Bearer {api_key}"}

    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    return resp.json()


def poll_job(api_key: str, endpoint_id: str, job_id: str, interval: int = 30):
    """Poll a job until completion, printing status updates."""
    print(f"Polling job {job_id} every {interval}s...")
    while True:
        data = check_status(api_key, endpoint_id, job_id)
        status = data.get("status", "UNKNOWN")
        print(f"  [{time.strftime('%H:%M:%S')}] Status: {status}")

        if status == "COMPLETED":
            output = data.get("output", {})
            print(f"\nJob completed!")
            if output.get("s3_path"):
                print(f"S3 path: {output['s3_path']}")
            if output.get("summary_metrics"):
                print("Summary metrics:")
                for metric, vals in output["summary_metrics"].items():
                    print(f"  {metric}: {vals['mean']:.4f} +/- {vals['std']:.4f}")
            return data

        if status == "FAILED":
            print(f"\nJob failed!")
            if "error" in data:
                print(f"Error: {data['error']}")
            return data

        if status == "CANCELLED":
            print(f"\nJob was cancelled.")
            return data

        time.sleep(interval)


def load_json_file(path_str: str, label: str) -> dict:
    """Load a JSON file, exiting with an error message on failure."""
    p = Path(path_str)
    if not p.exists():
        print(f"Error: {label} file not found: {p}")
        sys.exit(1)
    with open(p) as f:
        return json.load(f)


def build_config_from_specs(args) -> dict:
    """Merge separate spec files into a single config dict (mirrors run_config.py -mc/-cvc/-tc/-pc logic)."""
    config = {}
    for key, path_str in [
        ("processing_config", args.processing_config),
        ("model_config", args.model_config),
        ("cv_config", args.cv_config),
        ("training_config", args.training_config),
    ]:
        if path_str:
            print(f"Loading {key} from: {path_str}")
            config[key] = load_json_file(path_str, key)

    if args.run_extn:
        config.setdefault("cv_config", {})["run_extn"] = args.run_extn

    return config


def main():
    parser = argparse.ArgumentParser(description="Submit pisces2 jobs to RunPod Serverless")
    parser.add_argument("--json", "-j", type=str, help="Path to JSON config file to submit")
    parser.add_argument("--poll", action="store_true", help="Poll until job completes")
    parser.add_argument("--status", type=str, metavar="JOB_ID", help="Check status of an existing job")
    parser.add_argument("--interval", type=int, default=30, help="Poll interval in seconds (default: 30)")

    # Separate spec file args (mirrors run_config.py)
    parser.add_argument("--processing-config", "-pc", type=str, metavar="JSON_FILE",
                        help="Path to processing config JSON file")
    parser.add_argument("--model-config", "-mc", type=str, metavar="JSON_FILE",
                        help="Path to model config JSON file")
    parser.add_argument("--cv-config", "-cvc", type=str, metavar="JSON_FILE",
                        help="Path to CV config JSON file")
    parser.add_argument("--training-config", "-tc", type=str, metavar="JSON_FILE",
                        help="Path to training config JSON file")
    parser.add_argument("--run-extn", "-extn", type=str,
                        help="Override cv_config run_extn (output directory name)")
    parser.add_argument("--cpu", type="store_true", help="Use a CPU-based worker.")

    args = parser.parse_args()

    has_specs = any([args.processing_config, args.model_config, args.cv_config, args.training_config])

    if not args.json and not args.status and not has_specs:
        parser.print_help()
        print("\nError: Must specify --json, --status, or separate config files (-mc, -cvc, -tc [-pc])")
        sys.exit(1)

    api_key, gpu_endpoint_id, cpu_endpoint_id = load_env()

    endpoint_id = cpu_endpoint_id if args.cpu else gpu_endpoint_id

    if args.status:
        data = check_status(api_key, endpoint_id, args.status)
        print(json.dumps(data, indent=2))
        return

    # Build config from either a single JSON or merged spec files
    if args.json:
        config = load_json_file(args.json, "config")
        if args.run_extn:
            config.setdefault("cv_config", {})["run_extn"] = args.run_extn
    else:
        config = build_config_from_specs(args)

    job_id = submit_job(api_key, endpoint_id, config)

    if args.poll:
        poll_job(api_key, endpoint_id, job_id, interval=args.interval)


if __name__ == "__main__":
    main()
