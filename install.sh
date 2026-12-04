#!/usr/bin/env bash
# FaceMorph Live - One-time setup for macOS / Linux
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "======================================================"
echo "         FaceMorph Live - One-time Setup"
echo "======================================================"

# 1. Find Python 3.10 - 3.12
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && \
     "$c" -c 'import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[ERROR] Python 3.10, 3.11 or 3.12 not found."
  echo "        macOS:  brew install python@3.12"
  echo "        Ubuntu: sudo apt install python3.12 python3.12-venv"
  exit 1
fi
echo "[OK] Using: $PY"

# 2. Virtual environment
[ -x .venv/bin/python ] || "$PY" -m venv .venv
VPY=.venv/bin/python
"$VPY" -m pip install --upgrade pip wheel setuptools

# 3. Packages
echo "[INFO] Installing packages (first time can take several minutes)..."
if ! "$VPY" -m pip install --prefer-binary -r requirements.txt; then
  echo "[ERROR] Package install failed."
  echo "        Linux: sudo apt install build-essential python3-dev   then run again."
  echo "        macOS: xcode-select --install                          then run again."
  exit 1
fi

# 4. ONNX Runtime for this machine
"$VPY" -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-silicon >/dev/null 2>&1 || true
if [ "$(uname)" != "Darwin" ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "[INFO] NVIDIA GPU detected - installing onnxruntime-gpu"
  "$VPY" -m pip install onnxruntime-gpu || "$VPY" -m pip install onnxruntime
else
  echo "[INFO] Installing onnxruntime (CoreML on Apple Silicon, CPU elsewhere)"
  "$VPY" -m pip install onnxruntime
fi

# 5. Optional extras
"$VPY" -m pip install --prefer-binary mediapipe pyvirtualcam >/dev/null 2>&1 || true

# 6. FFmpeg check
command -v ffmpeg >/dev/null 2>&1 || \
  echo "[WARN] FFmpeg not found - exported videos will have no audio. (brew install ffmpeg / sudo apt install ffmpeg)"

touch .venv/.installed
echo "[DONE] Setup complete. Start with ./run.sh"
