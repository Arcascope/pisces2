<#
PowerShell equivalent of scripts/paper_run_all.sh
- Exit on any error
- Optional `clean` argument removes ../paper_results/*
- Runs the same python commands and prints a "Done ..." on success
- Filters stderr lines that match '+ptx85' or '.cc' or '.h' (behaves like warning_grep.sh)
- Implements the behavior of l3o.sh inline (30 runs by default)
#>

param(
    [string]$Action,
    [int]$L3OCount = 30
)

# Stop on first error
$ErrorActionPreference = 'Stop'

# Directory this script lives in
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location -Path $ScriptDir

function Invoke-FilteredProcess {
    param(
        [Parameter(Mandatory=$true)][string]$Exe,
        [Parameter(Mandatory=$false)][string]$Args = ""
    )

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = $Args
    $psi.WorkingDirectory = $ScriptDir
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    $proc.Start() | Out-Null

    $stdOut = $proc.StandardOutput.ReadToEnd()
    $stdErr = $proc.StandardError.ReadToEnd()

    $proc.WaitForExit()
    $exitCode = $proc.ExitCode

    if ($stdOut) {
        # Preserve original newlines
        Write-Host $stdOut
    }

    if ($stdErr) {
        # Split into lines and filter out patterns (like warning_grep.sh does)
        $lines = $stdErr -split "`n" | ForEach-Object { $_.TrimEnd("`r") }
        $filtered = $lines | Where-Object { -not ($_ -match '\+ptx85|\\.cc|\\.h') }
        foreach ($line in $filtered) {
            if ($line -ne '') { Write-Error $line }
        }
    }

    return $exitCode
}

function Run-OrFail([string]$exe, [string]$args, [string]$successMsg) {
    $code = Invoke-FilteredProcess -Exe $exe -Args $args
    if ($code -ne 0) {
        Write-Host "Command failed with exit code $code. Exiting." -ForegroundColor Red
        exit $code
    }
    if ($successMsg) { Write-Host $successMsg }
}

# Handle clean
if ($Action -eq 'clean') {
    Write-Host "Cleaning up previous results..."
    $resultsPath = Join-Path $ScriptDir '..' 'paper_results'
    $resolved = Resolve-Path -LiteralPath $resultsPath -ErrorAction SilentlyContinue
    if ($resolved) {
        Get-ChildItem -Path $resolved -Force | Remove-Item -Recurse -Force
    }
}

Write-Host "Running all experiments for the paper..."
Write-Host "----------------------------------------"
Write-Host "LOO, train on healthy, evaluate on healthy + HF clinical (HFC) + DREAMT..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/tr_healthy.json' -successMsg 'Done tr_healthy!'

Write-Host "LOO, train on healthy + HFC..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/tr_hf.json' -successMsg 'Done tr_hf!'

Write-Host "LOO, train on mix of healthy + HF clinical, evaluate on healthy + HFC..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/no-dreamt/tr_healthy_hf_mix.json' -successMsg 'Done tr_healthy_hf_mix!'

Write-Host "LOO, training on DREAMT, evaluate on all..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/tr_dreamt.json' -successMsg 'Done tr_dreamt!'

Write-Host "LOO, training on DREAMT + HF, evaluate on all..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/tr_dreamt_hf.json' -successMsg 'Done tr_dreamt_hf!'

Write-Host "LOO all data..."
Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/tr_all.json' -successMsg 'Done tr_all!'

# Recreate l3o.sh behavior: run the l3o training many times
Write-Host "Running L3O loop (30 iterations by default)..."
$count = $L3OCount
for ($i = 1; $i -le $count; $i++) {
    Write-Host "L3O iteration $i/$count"
    Run-OrFail -exe 'python' -args 'paper_run_config.py --json json-config/with-dreamt/l3o_train_with_hf_hpo-auc.json' -successMsg "L3O iteration $i done"
}

# Run make_all_figures_training_set_section.py
Write-Host "Generating figures: make_all_figures_training_set_section.py"
Run-OrFail -exe 'python' -args 'make_all_figures_training_set_section.py' -successMsg 'Figures generation finished.'

Write-Host "All done."
exit 0
