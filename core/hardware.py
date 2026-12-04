"""
Hardware acceleration detector and provider manager for NVIDIA CUDA and Apple Silicon CoreML.
"""

import os
import sys
import platform
import subprocess
import logging

logger = logging.getLogger("FaceSwap.Hardware")


def setup_cuda_dlls():
    """
    On Windows, ensure CUDA and cuDNN DLL directories are added so that
    ONNX Runtime can dynamically load cublasLt, cudart, and cudnn.
    """
    if platform.system() != "Windows":
        return

    candidate_dirs = [
        # Standard CUDA installation paths
        os.path.expandvars(r"%CUDA_PATH%\bin"),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin",
        r"C:\tools\cuda\bin",
    ]

    # Also check if torch is installed in the current environment
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        candidate_dirs.insert(0, torch_lib)
    except Exception:
        pass

    # Optional extra folder with CUDA/cuDNN DLLs (e.g. a ComfyUI torch\lib folder)
    extra = os.environ.get("FACESWAP_CUDA_DLL_DIR", "").strip()
    if extra:
        candidate_dirs.insert(0, extra)

    added = []
    for directory in candidate_dirs:
        if os.path.isdir(directory):
            try:
                os.add_dll_directory(directory)
                os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
                added.append(directory)
            except Exception as e:
                logger.debug(f"Could not add DLL dir {directory}: {e}")

    if added:
        logger.info(f"Added CUDA/cuDNN DLL search paths: {added}")


# Run DLL setup on import
setup_cuda_dlls()

import onnxruntime as ort


def get_available_providers():
    """Return list of providers supported by the installed ONNX Runtime."""
    return ort.get_available_providers()


def is_tensorrt_available() -> bool:
    """
    Check if TensorRT is supported by ONNX Runtime AND the underlying
    TensorRT runtime libraries (nvinfer_10.dll / nvinfer.dll) are accessible.
    Prevents noisy C++ stderr warnings when TensorRT DLLs are absent.
    """
    if "TensorrtExecutionProvider" not in get_available_providers():
        return False
    if platform.system() == "Windows":
        import ctypes.util
        if ctypes.util.find_library("nvinfer_10") or ctypes.util.find_library("nvinfer"):
            return True
        for p in os.environ.get("PATH", "").split(os.pathsep):
            if p and os.path.isdir(p):
                if os.path.isfile(os.path.join(p, "nvinfer_10.dll")) or os.path.isfile(os.path.join(p, "nvinfer.dll")):
                    return True
        return False
    return True


_trt_verified = None

def get_provider_chain():
    """
    Returns the optimal provider chain for ONNX Runtime sessions.
    If TensorRT is available, verified, and not disabled by FACESWAP_DISABLE_TRT=1:
        [("TensorrtExecutionProvider", {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "models/trt_cache"
        }), "CUDAExecutionProvider", "CPUExecutionProvider"]
    Otherwise falls back to the existing CUDA -> DirectML -> CPU logic.
    """
    global _trt_verified
    disable_trt = os.environ.get("FACESWAP_DISABLE_TRT", "").strip() == "1"

    if not disable_trt and is_tensorrt_available():
        if _trt_verified is None:
            cache_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "trt_cache"
            )
            os.makedirs(cache_path, exist_ok=True)
            trt_spec = (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_path,
                }
            )
            _trt_verified = _verify_provider(trt_spec)

        if _trt_verified:
            cache_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "trt_cache"
            )
            trt_spec = (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_path,
                }
            )
            logger.info("TensorRT FP16 provider chain activated.")
            return [trt_spec, "CUDAExecutionProvider", "CPUExecutionProvider"]

    best = get_best_provider()
    if best == "CUDAExecutionProvider":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif best == "CoreMLExecutionProvider":
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif best == "DirectMLExecutionProvider":
        return ["DirectMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def get_best_provider():
    """
    Automatically select the optimal Execution Provider for the current OS and hardware.
    Prioritizes:
    - Apple Silicon macOS -> CoreMLExecutionProvider
    - NVIDIA GPU (Windows / Linux) -> CUDAExecutionProvider
    - Windows Fallback -> DirectMLExecutionProvider
    - Universal -> CPUExecutionProvider
    """
    system = platform.system()
    available = get_available_providers()

    if system == "Darwin":
        # macOS (Apple Silicon M1/M2/M3/M4)
        if "CoreMLExecutionProvider" in available:
            return "CoreMLExecutionProvider"
        return "CPUExecutionProvider"

    # Windows or Linux
    if "CUDAExecutionProvider" in available:
        # Verify CUDA actually loads without missing DLL errors
        if _verify_provider("CUDAExecutionProvider"):
            return "CUDAExecutionProvider"

    if "DirectMLExecutionProvider" in available:
        if _verify_provider("DirectMLExecutionProvider"):
            return "DirectMLExecutionProvider"

    return "CPUExecutionProvider"


def _verify_provider(provider_name) -> bool:
    """Test if provider initializes cleanly on dummy graph."""
    try:
        from onnx import helper, TensorProto
        X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 1])
        Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 1])
        node = helper.make_node('Identity', ['X'], ['Y'])
        graph = helper.make_graph([node], 'test', [X], [Y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)], ir_version=7)
        sess = ort.InferenceSession(model.SerializeToString(), providers=[provider_name])
        p_name = provider_name[0] if isinstance(provider_name, tuple) else provider_name
        return p_name in sess.get_providers()
    except Exception as e:
        logger.warning(f"Verification of {provider_name} failed: {e}")
        return False


def get_hardware_info():
    """
    Returns a dictionary of hardware metadata for GUI display.
    """
    chain = get_provider_chain()
    primary = chain[0][0] if isinstance(chain[0], tuple) else chain[0]
    best_provider = get_best_provider()
    system = platform.system()
    gpu_name = None

    if system == "Darwin":
        gpu_name = f"Apple Silicon ({platform.processor() or 'ARM64'})"
    elif system == "Windows":
        # Try nvidia-smi
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_name = res.stdout.strip().split("\n")[0].strip()
        except Exception:
            pass

        if not gpu_name:
            # Fallback to wmic
            try:
                res = subprocess.run(
                    ["powershell", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2
                )
                if res.returncode == 0 and res.stdout.strip():
                    names = [n.strip() for n in res.stdout.strip().split("\n") if n.strip()]
                    # Prefer NVIDIA or AMD or Intel
                    for n in names:
                        if "nvidia" in n.lower() or "rtx" in n.lower() or "geforce" in n.lower():
                            gpu_name = n
                            break
                    if not gpu_name and names:
                        gpu_name = names[0]
            except Exception:
                pass

    if not gpu_name:
        gpu_name = platform.processor() or "Generic CPU"

    # Friendly badge
    provider_labels = {
        "TensorrtExecutionProvider": "NVIDIA TensorRT FP16 (Engine Cache)",
        "CUDAExecutionProvider": "NVIDIA CUDA (RTX Acceleration)",
        "CoreMLExecutionProvider": "Apple Silicon (CoreML Neural Engine)",
        "DirectMLExecutionProvider": "DirectX DirectML (GPU)",
        "CPUExecutionProvider": "CPU (Universal Fallback)",
    }

    badge = f"{gpu_name} • {provider_labels.get(primary, primary)}"

    return {
        "device_name": gpu_name,
        "active_provider": primary,
        "fallback_provider": best_provider,
        "provider_chain": chain,
        "friendly_label": provider_labels.get(primary, primary),
        "badge": badge,
        "is_gpu_accelerated": primary in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider", "DirectMLExecutionProvider"),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    info = get_hardware_info()
    print("Detected Hardware Info:")
    for k, v in info.items():
        print(f"  {k}: {v}")
