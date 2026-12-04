@echo off
title FaceMorph Live - Real-Time Face Swapping
cd /d "%~dp0"

echo ======================================================
echo          FaceMorph Live - Real-Time AI Face Swapper
echo ======================================================
echo.

if not exist ".venv\.installed" (
    echo [INFO] First run - starting setup...
    call install.bat
    if not exist ".venv\.installed" exit /b 1
)

".venv\Scripts\python.exe" main.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Application closed with error code %ERRORLEVEL%.
    echo         If packages are broken, delete the .venv folder and run again.
    pause
)
