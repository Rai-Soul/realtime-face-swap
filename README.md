# 🎭 FaceMorph Live — Real-Time Face Swapper

A high-performance, real-time face-swapping desktop application built in Python and PyQt6. Works with live webcams as well as pre-recorded video files, featuring multi-person swapping, natural mouth preservation for realistic talking, and native GPU hardware acceleration on **NVIDIA GPUs (CUDA / TensorRT)** and **Apple Silicon Macs (CoreML Neural Engine)**.

---

## ✨ Features

- **⚡ Real-Time Live Webcam Face Swapping**: Swap your face on live camera feed at high frame rates (up to 30+ FPS on modern GPUs).
- **👥 Multi-Person Swapping**: Detects and swaps all faces simultaneously in real time, or toggle to swap only the primary face.
- **👄 Keep Original Mouth**: Preserves your real mouth, lips, teeth, and tongue over the swapped face using 106-point facial landmark contours with smooth feathered blending. Makes talking and singing look natural and realistic!
- **🎬 Video File Processing & Audio Sync**: Load pre-recorded video files (`.mp4`, `.mov`, `.mkv`, `.avi`), preview them in real time, or export the full face-swapped video to disk with synced original audio via FFmpeg.
- **🚀 GPU Hardware Acceleration**:
  - **NVIDIA on Windows / Linux**: Direct CUDA & TensorRT acceleration via ONNX Runtime (`CUDAExecutionProvider`).
  - **Apple Silicon on macOS (M1/M2/M3/M4)**: Direct Apple Neural Engine & GPU acceleration via `CoreMLExecutionProvider`.
  - **Fallback**: DirectML or universal multi-threaded CPU.
- **🌓 Interactive View Modes**:
  - *Swapped Face (Hero View)*
  - *Side-by-Side (Split View)*
  - *Original Raw Feed*
- **📸 Live Snapshots**: Capture and save instant high-res PNG snapshots to disk with a single click.
- **🎛️ Performance Presets**: Toggle between Fast (320px), Balanced (480px), and High Quality (640px) detection resolutions on the fly.

---

## 🛠️ Architecture

```
realtime-face-swap/
├── core/
│   ├── hardware.py          # Provider selection (CUDA, CoreML, DirectML, CPU) & DLL path loader
│   ├── face_engine.py       # Detection (buffalo_l), ArcFace embedding, 106-landmark mouth mask & INSwapper
│   └── video_processor.py   # Offline video processing loop & FFmpeg audio muxing
├── gui/
│   ├── styles.py            # Modern dark slate theme CSS
│   ├── stream_worker.py     # Background QThread for non-blocking camera & video playback
│   ├── export_dialog.py     # Modal dialog for video rendering with progress bar & ETA
│   └── main_window.py       # Full PyQt6 user interface with HUD overlay
├── models/
│   └── inswapper_128.onnx   # ONNX face swapper model (auto-downloaded if missing)
├── samples/                 # Sample test images and video clip
├── main.py                  # Application bootstrap & entry point
├── requirements.txt         # Package dependencies
├── run.bat                  # One-click launcher for Windows
└── run.sh                   # One-click launcher for macOS / Linux
```

---

## 🚀 Getting Started

### 1. Requirements

- Python 3.10 – 3.12 (Recommended)
- **For NVIDIA GPU (Windows/Linux)**: NVIDIA driver + CUDA Toolkit / cuDNN (or PyTorch with CUDA installed).
- **For Apple Silicon (macOS)**: macOS 12+ on M1/M2/M3/M4 chip.

### 2. Quick Run (auto-setup)
The first launch installs everything automatically (Python packages + the right ONNX Runtime for your GPU). Later launches start straight away.

#### On Windows:
Double-click `run.bat` (first run calls `install.bat`).

If install fails on `insightface`, install the free Microsoft C++ Build Tools, then run again:
```cmd
winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

#### On macOS / Linux:
```bash
chmod +x run.sh install.sh
./run.sh
```

**Notes**
- Needs Python 3.10 – 3.12 and internet on first launch (~600 MB of AI models download automatically).
- No NVIDIA GPU? It still runs (DirectML on Windows, CoreML on Apple Silicon, or CPU) — just at a lower FPS.
- Install FFmpeg to keep audio in exported videos (`winget install Gyan.FFmpeg`, `brew install ffmpeg`, `sudo apt install ffmpeg`).
- To re-install from scratch, delete the `.venv` folder.

📖 How to Use the App

1. **Upload Source Face**:
   - Click **"📁 Upload Face..."** and select any photo with a clear human face (JPG, PNG, WEBP).
   - Alternatively, choose a sample face from the quick dropdown.
   - The thumbnail preview will confirm that the face embedding has been successfully extracted.
2. **Choose Stream Source**:
   - **Webcam**: Select your camera from the dropdown and pick your preferred resolution (e.g. 640x480 for 30+ FPS).
   - **Video File**: Select any video file on your computer to preview or export.
3. **Configure Features**:
   - `☑ Swap All People (Multi-Person)`: Keep checked to swap everyone in the scene, or uncheck to only swap the primary person.
   - `☑ Keep Original Mouth`: Check to preserve your natural speaking mouth and expressions. Adjust the **Mouth Feather** slider for seamless edge blending.
4. **Hit "START LIVE FEED"**:
   - The camera will start streaming instantly with real-time face swapping!
   - View real-time FPS, latency (ms), and face count in the HUD overlay.
5. **Export Video Files**:
   - If in Video File mode, click **"💾 Export Full Swapped Video..."** to render the entire video to a new MP4 file with synchronous audio.
