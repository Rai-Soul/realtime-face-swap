# FaceMorph Live - PowerShell Launcher
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "         FaceMorph Live - Real-Time AI Face Swapper    " -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

if (Test-Path ".\.venv\Scripts\python.exe") {
    Write-Host "[INFO] Using virtual environment (.venv)..." -ForegroundColor Green
    & ".\.venv\Scripts\python.exe" main.py
} else {
    Write-Host "[INFO] Virtual environment not found, falling back to system python..." -ForegroundColor Yellow
    python main.py
}
