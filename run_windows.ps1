<#
.SYNOPSIS
    Veritas AI — One-Click Windows CPU Launcher (Application Control Safe).
    Always uses `python -m pip` and `python -m uvicorn` (no unsigned pip.exe / uvicorn.exe shims).
#>

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$VenvDir = Join-Path $BackendDir "venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "==========================================================" -ForegroundColor Yellow
Write-Host "  VERITAS AI — Multi-Modal Deepfake & Voice Forensics" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Yellow

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/3] Creating Python 3.11 virtual environment..." -ForegroundColor Cyan
    try {
        py -3.11 -m venv $VenvDir
    } catch {
        Write-Host "py -3.11 not found; falling back to default python..." -ForegroundColor DarkYellow
        python -m venv $VenvDir
    }
}

Write-Host "[2/3] Installing CPU-compatible backend dependencies via python -m pip..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $BackendDir "requirements.txt")

Write-Host "[3/3] Starting Veritas AI server at http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"
Set-Location $BackendDir
& $VenvPython -m uvicorn main:app --host 127.0.0.1 --port 8000
