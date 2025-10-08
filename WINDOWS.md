# Windows (PowerShell) quickstart

This file contains step-by-step instructions for running the experiments and generating figures on Windows using PowerShell. It's written for users with little or no PowerShell experience.

Prerequisites
- Windows 10/11
- Python 3.12 installed and on PATH
- The repository checked out locally (this folder should contain this README and the `scripts/` directory)

1) Open PowerShell or Windows Terminal
- Press the Windows key, type "PowerShell" or "Windows Terminal", then press Enter.

2) Change to the repository folder

```powershell
cd C:\path\to\pisces2
```

3) Verify Python

```powershell
python --version
```

4) Create and activate a virtual environment (recommended)

```powershell
python -m venv .venv
# Allow local script execution for this session, then activate
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5) Install the package

```powershell
pip install -e .
```

6) Run the main runner

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\paper_run_all.ps1
```

Options and examples
- Clean previous results before running:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\paper_run_all.ps1 clean
```

- Run a short L3O loop for testing, picking 3 at random 5 times over (with replacement):

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\paper_run_all.ps1 -L3OCount 5
```

Troubleshooting
- If activation is blocked by your system's execution policy, the `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` command above temporarily relaxes it for the current session only.
- To run without activating the venv, call the venv's python directly:

```powershell
.\.venv\Scripts\python.exe .\scripts\paper_run_all.ps1
```

- If `python` is called `python3` on your system, replace `python` with `python3` in the examples.
- If you prefer Bash-like tooling on Windows, run `scripts/paper_run_all.sh` from WSL or Git Bash instead.

Logging output to a file
- To capture all output (stdout + stderr) into a single file:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\paper_run_all.ps1 *> paper_run_all_log.txt
```

---
Last updated: September 26, 2025
