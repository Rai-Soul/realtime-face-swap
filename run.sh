#!/usr/bin/env bash
# FaceMorph Live - Unix / macOS Launcher

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"

echo "======================================================"
echo "         FaceMorph Live - Real-Time AI Face Swapper"
echo "======================================================"
echo ""

if [ -f ".venv/bin/python" ]; then
    echo "[INFO] Using virtual environment (.venv)..."
    .venv/bin/python main.py
else
    echo "[INFO] Virtual environment not found, falling back to python3..."
    python3 main.py
fi
