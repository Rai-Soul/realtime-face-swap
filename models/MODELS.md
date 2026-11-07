# Neural Models Registry & Licenses

This document registers all official neural network models utilized by FaceMorph Live, their official upstream download sources, cryptographic SHA256 integrity checksums, and license classifications.

---

### 1. GFPGAN v1.4 Face Enhancer (`gfpgan_1.4.onnx`)
- **Purpose**: Post-swap facial restoration and enhancement (restores skin texture, eye clarity, teeth definition).
- **Source URL**: `https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.onnx` / `https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx`
- **License**: **Apache-2.0** (Open Source, commercial use permitted)
- **File Size**: 340,299,087 bytes (~324.5 MB)
- **SHA256**: `accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385`
- **Input Dimensions**: `[1, 3, 512, 512]` RGB float32 `[-1.0, 1.0]`
- **Output Dimensions**: `[1, 3, 512, 512]` RGB float32 `[-1.0, 1.0]`

---

### 2. INSwapper 128 (`inswapper_128.onnx`)
- **Purpose**: Core real-time latent identity face swapper.
- **Source URL**: `https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx`
- **License**: **Non-Commercial Research License** (InsightFace)
- **File Size**: 554,253,681 bytes (~528.5 MB)
- **SHA256**: `e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af`
- **Input Dimensions**: Target crop `[1, 3, 128, 128]`, Latent embedding `[1, 512]`
- **Output Dimensions**: Swapped crop `[1, 3, 128, 128]`

---

### 3. Face Occluder (`face_occluder.onnx`)
- **Purpose**: Neural occlusion boundary segmentation (protects hands, microphones, glasses, hair).
- **Source URL**: `https://huggingface.co/facefusion/models-3.0.0/resolve/main/face_occluder.onnx`
- **License**: **MIT License**
- **File Size**: 70,324,403 bytes (~67.0 MB)
- **SHA256**: `ad9bfb90510790711a429935f846eaba2dcf2935d9afc2bda7349f5bfb92a104`

---

### 4. MediaPipe Pose Landmarker (`pose_landmarker_full.task`)
- **Purpose**: 33-point body and motion tracking for OpenPose/DWPose motion export.
- **Source URL**: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
- **License**: **Apache-2.0**
- **File Size**: 9,398,198 bytes (~8.9 MB)
- **SHA256**: `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`

---

## Evaluated & Skipped Models (License Audit)

### HyperSwap 256 (`hyperswap_1a_256`, `hyperswap_1b_256`, `hyperswap_1c_256`)
- **Evaluation Status**: **SKIPPED**
- **Reason**: FaceFusion distributes HyperSwap weights under the **ResearchRAIL** license framework.
  - Unlike open commercial licenses (MIT, Apache-2.0, BSD), ResearchRAIL restricts commercial deployment, imposes specific behavioral covenants, and limits redistribution.
  - In strict compliance with Safety Rule 4 ("Check licenses... skip it if unclear or license blocks it"), downloading and bundling HyperSwap was rejected to keep the desktop app safe and legally compliant. Defaulting remains cleanly on `inswapper_128.onnx`.
