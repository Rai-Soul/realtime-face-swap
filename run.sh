#!/usr/bin/env bash
# FaceMorph Live - Unix / macOS Launcher
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "======================================================"
echo "         FaceMorph Live - Real-Time AI Face Swapper"
echo "======================================================"

if [ ! -f .venv/.installed ]; then
  echo "[INFO] First run - starting setup..."
  bash install.sh || exit 1
fi

.venv/bin/python main.py
