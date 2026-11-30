# ---------------------------------------------------------------------------
# MVC - Learning Generative AI in 30 Sessions : Windows setup
#
# What it does:
#   1. checks that Python 3.10+ is installed
#   2. creates a private Python environment in the folder ".venv"
#   3. installs the course packages into it
#   4. creates your ".env" file (where your API keys go)
#
# How to run (in PowerShell, inside the "3_Python_Programs" folder):
#   powershell -ExecutionPolicy Bypass -File setup.ps1          (basic install, a few minutes)
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Full    (everything, 10-20 minutes)
# ---------------------------------------------------------------------------
param([switch]$Full)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot                      # always work inside the 3_Python_Programs folder

function Stop-Setup($message) {
    Write-Host "`n[PROBLEM] $message" -ForegroundColor Red
    Write-Host "See GETTING_STARTED.md, section 'Common problems'." -ForegroundColor Yellow
    exit 1
}

# ---- 1. find Python ---------------------------------------------------------
Write-Host "Step 1/4: looking for Python..." -ForegroundColor Cyan
$python = $null
foreach ($candidate in @("py -3", "python")) {
    try {
        $version = & cmd /c "$candidate -c ""import sys; print('%d.%d' % sys.version_info[:2])""" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version -match '^3\.(\d+)$' -and [int]$Matches[1] -ge 10) {
            $python = $candidate; break
        }
    } catch { }
}
if (-not $python) {
    Stop-Setup ("Python 3.10 or newer was not found.`n  Install Python 3.12 from https://www.python.org/downloads/ " +
                "and TICK 'Add python.exe to PATH' on the first installer screen. Then open a NEW PowerShell window and run this again.")
}
Write-Host "  Found Python $version ($python)" -ForegroundColor Green

# ---- 2. create the virtual environment --------------------------------------
Write-Host "Step 2/4: creating the course environment (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & cmd /c "$python -m venv .venv"
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Could not create the .venv folder." }
}
$venvPython = ".\.venv\Scripts\python.exe"

# ---- 3. install packages ----------------------------------------------------
$reqs = if ($Full) { "requirements.txt" } else { "requirements-basic.txt" }
Write-Host "Step 3/4: installing packages from $reqs (please wait)..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip --quiet
& $venvPython -m pip install -r $reqs
if ($LASTEXITCODE -ne 0) { Stop-Setup "Package installation failed. Check your internet connection and run setup again." }

# ---- 4. create the .env file ------------------------------------------------
Write-Host "Step 4/4: preparing your .env file..." -ForegroundColor Cyan
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "  Created .env - open it and paste your API keys (see GETTING_STARTED.md, step 5)." -ForegroundColor Yellow
} else {
    Write-Host "  .env already exists - kept your keys." -ForegroundColor Green
}

Write-Host "`nSetup finished!" -ForegroundColor Green
Write-Host "Next:"
Write-Host "  1. Activate the environment:   .\.venv\Scripts\Activate.ps1"
Write-Host "  2. Check everything:           python check_setup.py"
if (-not $Full) { Write-Host "  (Later sessions: run setup again with -Full)" }
