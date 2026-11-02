"""
BodyMotionTracker: High-performance 33-point full-body skeletal motion tracking
and pose estimation using MediaPipe PoseLandmarker.
"""

import os
import urllib.request
import logging
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

logger = logging.getLogger("FaceSwap.MotionTracker")

POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
POSE_MODEL_NAME = "pose_landmarker_full.task"

# Standard 33-point skeletal connections
SKELETON_CONNECTIONS = [
    # Head & Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Shoulders & Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left Arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right Arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left Leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right Leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)
]


class BodyMotionTracker:
    def __init__(self, models_dir: Optional[str] = None):
        if models_dir is None:
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
            )
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.model_path = os.path.join(self.models_dir, POSE_MODEL_NAME)
        self.detector = None
        self._ensure_model_exists()
        self._init_detector()

    def _ensure_model_exists(self):
        """Auto-download pose_landmarker_full.task if missing."""
        if not os.path.exists(self.model_path) or os.path.getsize(self.model_path) < 5_000_000:
            logger.info(f"Downloading pose motion model from {POSE_MODEL_URL}...")
            urllib.request.urlretrieve(POSE_MODEL_URL, self.model_path)
            logger.info("Pose motion model downloaded successfully.")

    def _init_detector(self):
        """Initialize the MediaPipe PoseLandmarker vision task."""
        if not MEDIAPIPE_AVAILABLE:
            logger.warning("MediaPipe is not installed.")
            return

        try:
            base_options = python.BaseOptions(model_asset_path=self.model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                output_segmentation_masks=True,
                num_poses=2,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.PoseLandmarker.create_from_options(options)
            logger.info("BodyMotionTracker initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize BodyMotionTracker: {e}")
            self.detector = None

    def track_frame(self, bgr_frame: np.ndarray) -> Tuple[Optional[List], Optional[np.ndarray]]:
        """
        Extract 33 skeletal landmarks and segmentation mask from a BGR frame.

        Returns:
            (landmarks_list, segmentation_mask)
        """
        if self.detector is None or bgr_frame is None:
            return None, None

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self.detector.detect(mp_image)
            landmarks = result.pose_landmarks if result.pose_landmarks else None
            mask = None
            if result.segmentation_masks:
                mask = result.segmentation_masks[0].numpy_view()
                # Normalize mask to 0..255 uint8
                mask = (mask * 255.0).clip(0, 255).astype(np.uint8)
            return landmarks, mask
        except Exception as e:
            logger.warning(f"Error during body motion tracking: {e}")
            return None, None

    def draw_skeleton(
        self,
        canvas: np.ndarray,
        landmarks_list: List,
        draw_joints: bool = True,
        bone_color: Tuple[int, int, int] = (56, 189, 248),  # Sky blue
        joint_color: Tuple[int, int, int] = (16, 185, 129), # Emerald green
        thickness: int = 3
    ) -> np.ndarray:
        """
        Renders a glowing skeletal motion tracking overlay on top of canvas.
        """
        if not landmarks_list or canvas is None:
            return canvas

        h, w = canvas.shape[:2]
        out = canvas.copy()

        for landmarks in landmarks_list:
            # Draw bones
            for p1, p2 in SKELETON_CONNECTIONS:
                if p1 < len(landmarks) and p2 < len(landmarks):
                    lm1 = landmarks[p1]
                    lm2 = landmarks[p2]
                    if lm1.visibility > 0.4 and lm2.visibility > 0.4:
                        pt1 = (int(lm1.x * w), int(lm1.y * h))
                        pt2 = (int(lm2.x * w), int(lm2.y * h))
                        cv2.line(out, pt1, pt2, bone_color, thickness, cv2.LINE_AA)

            # Draw joints
            if draw_joints:
                for lm in landmarks:
                    if lm.visibility > 0.4:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(out, (cx, cy), max(3, thickness + 1), joint_color, -1, cv2.LINE_AA)
                        cv2.circle(out, (cx, cy), max(1, thickness - 1), (255, 255, 255), -1, cv2.LINE_AA)

        return out

    def generate_openpose_canvas(
        self,
        width: int,
        height: int,
        landmarks_list: List
    ) -> np.ndarray:
        """
        Generates a standard black-background skeletal bone map for pose-driven
        diffusion models (MimicMotion / ControlNet OpenPose / AnimateAnyone).
        """
        black_bg = np.zeros((height, width, 3), dtype=np.uint8)
        return self.draw_skeleton(
            black_bg,
            landmarks_list,
            draw_joints=True,
            bone_color=(255, 128, 0),
            joint_color=(0, 255, 255),
            thickness=4
        )
