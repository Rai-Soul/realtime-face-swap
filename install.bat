@echo off
setlocal EnableDelayedExpansion
title FaceMorph Live - Installer
cd /d "%~dp0"

echo ======================================================
echo          FaceMorph Live - One-time Setup
echo ======================================================
echo.

REM ---- 1. Find a supported Python (3.10 - 3.12) ----
set "PY="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.10, 3.11 or 3.12 was not found.
    echo         Install Python 3.12 from https://www.python.org/downloads/
    echo         and tick "Add python.exe to PATH" during setup.
    echo         Or run:  winget install Python.Python.3.12
    pause
    exit /b 1
)
echo [OK] Using: !PY!

REM ---- 2. Create virtual environment ----
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating virtual environment .venv ...
    !PY! -m venv .venv || (echo [ERROR] Could not create .venv & pause & exit /b 1)
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip wheel setuptools

REM ---- 3. Install packages ----
echo [INFO] Installing packages (first time can take several minutes)...
"%VPY%" -m pip install --prefer-binary -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package install failed.
    echo         Most often this is "insightface", which needs Microsoft C++ Build Tools on Windows.
    echo         Install them free with:
    echo            winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    echo         or from https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo         then run install.bat again.
    pause
    exit /b 1
)

REM ---- 4. Pick the right ONNX Runtime for this PC ----
"%VPY%" -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml >nul 2>&1
nvidia-smi >nul 2>&1
if not errorlevel 1 (
    echo [INFO] NVIDIA GPU detected - installing onnxruntime-gpu
    "%VPY%" -m pip install onnxruntime-gpu
) else (
    echo [INFO] No NVIDIA GPU - installing onnxruntime-directml (works with AMD / Intel GPUs)
    "%VPY%" -m pip install onnxruntime-directml
)
if errorlevel 1 (
    echo [WARN] GPU runtime failed, installing CPU runtime instead.
    "%VPY%" -m pip install onnxruntime
)

REM ---- 5. Optional extras (ignore failures) ----
"%VPY%" -m pip install --prefer-binary mediapipe pyvirtualcam >nul 2>&1

REM ---- 6. FFmpeg check ----
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [WARN] FFmpeg not found - exported videos will have no audio.
    echo        Install with:  winget install Gyan.FFmpeg
)

echo done> .venv\.installed
echo.
echo [DONE] Setup complete. Start the app with run.bat
echo        (AI models ~600 MB download automatically on first launch.)
pause
