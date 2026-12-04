# FaceMorph Live - PowerShell Launcher
Set-Location -Path $PSScriptRoot

Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "         FaceMorph Live - Real-Time AI Face Swapper    " -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path ".\.venv\.installed")) {
    Write-Host "[INFO] First run - starting setup..." -ForegroundColor Yellow
    & cmd /c install.bat
    if (-not (Test-Path ".\.venv\.installed")) { exit 1 }
}

& ".\.venv\Scripts\python.exe" main.py
