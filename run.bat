@echo off
title FaceMorph Live - Real-Time Face Swapping
cd /d "%~dp0"

echo ======================================================
echo          FaceMorph Live - Real-Time AI Face Swapper
echo ======================================================
echo.

if exist ".venv\Scripts\python.exe" goto :use_venv
goto :use_system

:use_venv
echo [INFO] Using virtual environment: .venv
".venv\Scripts\python.exe" main.py
goto :check_error

:use_system
echo [INFO] Virtual environment not found, falling back to system python...
python main.py
goto :check_error

:check_error
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Application closed with error code %ERRORLEVEL%.
    pause
)
