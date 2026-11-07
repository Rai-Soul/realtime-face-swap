"""
FaceEnhancer: Post-swap neural face restoration using GFPGAN v1.4 ONNX.
Sharpens eyes, skin, and teeth on the swapped crop before paste-back.
"""

import os
import logging
import cv2
import numpy as np
import onnxruntime as ort

from core.hardware import get_provider_chain, setup_cuda_dlls

setup_cuda_dlls()

logger = logging.getLogger("FaceSwap.Enhancer")

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
GFPGAN_FILENAME = "gfpgan_1.4.onnx"


class FaceEnhancer:
    """
    Executes GFPGAN v1.4 neural restoration on cropped face regions.
    """
    def __init__(self, model_path: str = None, providers: list = None):
        if model_path is None:
            self.model_path = os.path.join(DEFAULT_MODEL_DIR, GFPGAN_FILENAME)
        else:
            self.model_path = model_path

        self.providers = providers if providers is not None else get_provider_chain()
        self.session = None
        self.input_name = None
        self.output_name = None
        self._load_model()

    def _load_model(self):
        """Initialize ONNX Runtime session with GPU acceleration."""
        if not os.path.isfile(self.model_path):
            logger.warning(f"GFPGAN model not found at {self.model_path}. Face enhancement will be bypassed.")
            return

        try:
            # Session options for optimal throughput
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self.session = ort.InferenceSession(self.model_path, sess_options=opts, providers=self.providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            active_p = self.session.get_providers()
            logger.info(f"GFPGAN v1.4 loaded successfully on: {active_p}")
        except Exception as e:
            logger.warning(f"Failed to load GFPGAN session ({e}). Bypassing enhancer.")
            self.session = None

    def is_available(self) -> bool:
        """Return True if model is loaded and ready for inference."""
        return self.session is not None

    def enhance(self, face_bgr: np.ndarray, blend: float = 0.8) -> np.ndarray:
        """
        Enhance a face crop image.

        Args:
            face_bgr: BGR face crop image (e.g. 128x128 from swapper).
            blend: Float between 0.0 (original) and 1.0 (fully enhanced).

        Returns:
            Enhanced BGR image matching the input dimensions.
        """
        if self.session is None or blend <= 0.001 or face_bgr is None or face_bgr.size == 0:
            return face_bgr

        try:
            orig_h, orig_w = face_bgr.shape[:2]

            # 1. Resize to 512x512 expected by GFPGAN v1.4
            resized = cv2.resize(face_bgr, (512, 512), interpolation=cv2.INTER_LANCZOS4)

            # 2. Convert BGR to RGB and normalize to [-1.0, 1.0]
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
            normed = (rgb / 255.0 - 0.5) / 0.5
            tensor = np.transpose(normed, (2, 0, 1))[np.newaxis, ...]

            # 3. Neural inference
            output = self.session.run([self.output_name], {self.input_name: tensor})[0]

            # 4. Denormalize from [-1.0, 1.0] to [0, 255]
            out_img = (output[0].transpose(1, 2, 0) + 1.0) * 0.5 * 255.0
            out_img = np.clip(out_img, 0, 255).astype(np.uint8)
            enhanced_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

            # 5. Resize back to original crop resolution
            if (orig_w, orig_h) != (512, 512):
                enhanced_bgr = cv2.resize(enhanced_bgr, (orig_w, orig_h), interpolation=cv2.INTER_AREA)

            # 6. Linear blend with original swapped crop
            blend_val = max(0.0, min(1.0, float(blend)))
            if blend_val >= 0.999:
                return enhanced_bgr
            else:
                return cv2.addWeighted(enhanced_bgr, blend_val, face_bgr, 1.0 - blend_val, 0)

        except Exception as e:
            logger.warning(f"GFPGAN enhancement failed: {e}. Returning original crop.")
            return face_bgr
