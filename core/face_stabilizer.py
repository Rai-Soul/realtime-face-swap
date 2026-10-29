"""
FaceStabilizer: Advanced temporal smoothing and anti-occlusion motion tracking.
- Anchors facial geometry to the rigid eye axis so fingers touching cheeks, lips, or chins cannot tilt or twitch the face.
- Extrapolates face position during obstacle occlusions with up to 10 frames of drop-out grace memory.
- Caches pristine, unoccluded canonical face crops to feed the generator during hand-on-face interactions.
"""

import copy
import logging
import numpy as np

logger = logging.getLogger("FaceSwap.Stabilizer")


class FaceStabilizer:
    def __init__(self, base_alpha: float = 0.65, max_drop_frames: int = 10):
        """
        :param base_alpha: EMA smoothing weight for normal motion (0 = static, 1 = raw).
        :param max_drop_frames: Number of consecutive lost frames to tolerate (e.g. 10 frames ~ 330ms).
        """
        self.base_alpha = base_alpha
        self.max_drop_frames = max_drop_frames
        self.tracked_faces = []

    def reset(self):
        """Reset all face tracking states (e.g. on stream start/stop)."""
        self.tracked_faces.clear()

    def get_clean_crop(self, face_idx: int = 0):
        """Retrieve the cached clean canonical face crop if available."""
        if face_idx < len(self.tracked_faces):
            return self.tracked_faces[face_idx].get("clean_crop", None)
        return None

    def set_clean_crop(self, face_idx: int, crop: np.ndarray):
        """Cache a verified clean canonical face crop."""
        if face_idx < len(self.tracked_faces):
            self.tracked_faces[face_idx]["clean_crop"] = crop.copy()

    def update(self, detected_faces):
        """
        Takes detected faces from current frame, matches them with tracked faces,
        smooths keypoints/landmarks, rejects obstacle-induced jitter, and extrapolates
        across temporary occlusions.
        """
        if not detected_faces:
            # Handle temporary occlusion (e.g. hand sweeping over face, book, mug)
            surviving = []
            for tf in self.tracked_faces:
                tf["miss_count"] += 1
                if tf["miss_count"] <= self.max_drop_frames:
                    # Extrapolate motion using last velocity
                    vel = tf.get("velocity", np.zeros((5, 2), dtype=np.float32))
                    tf["kps"] = tf["kps"] + vel * 0.5  # damped inertia
                    tf["face"].kps = tf["kps"].copy()
                    if tf.get("bbox") is not None:
                        bbox_vel = np.array([vel[2][0], vel[2][1], vel[2][0], vel[2][1]], dtype=np.float32)
                        tf["bbox"] = tf["bbox"] + bbox_vel * 0.5
                        tf["face"].bbox = tf["bbox"].copy()
                    surviving.append(tf)
            self.tracked_faces = surviving
            return [tf["face"] for tf in self.tracked_faces]

        updated_tracked = []
        unmatched_detections = list(detected_faces)

        for tf in self.tracked_faces:
            prev_kps = tf["kps"]
            prev_center = np.mean(prev_kps, axis=0)

            # Match to closest detection in current frame
            best_dist = float("inf")
            best_idx = -1

            for idx, det in enumerate(unmatched_detections):
                curr_center = np.mean(det.kps, axis=0)
                dist = float(np.linalg.norm(curr_center - prev_center))
                if dist < best_dist and dist < 160.0:  # Same person threshold in pixels
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0:
                det = unmatched_detections.pop(best_idx)
                curr_kps = det.kps.copy()

                # --- RIGID EYE-ANCHORING & OUTLIER REJECTION ---
                # Keypoint 0: Left Eye, Keypoint 1: Right Eye
                # If someone touches their cheek/chin/nose, eye movement remains pure.
                eye_shift = float(np.mean(np.linalg.norm(curr_kps[:2] - prev_kps[:2], axis=1)))

                # Clamp outlier jumps on nose (2) and mouth corners (3, 4) caused by fingers
                for kp_i in (2, 3, 4):
                    kp_shift = float(np.linalg.norm(curr_kps[kp_i] - prev_kps[kp_i]))
                    # If lower face landmark jumps much faster than eyes, it is obstacle interference
                    if kp_shift > max(12.0, eye_shift * 2.5):
                        # Anchor to eye translation vector
                        eye_trans = np.mean(curr_kps[:2] - prev_kps[:2], axis=0)
                        curr_kps[kp_i] = prev_kps[kp_i] + eye_trans

                # Dynamic adaptive alpha based on head velocity
                shift = float(np.mean(np.linalg.norm(curr_kps - prev_kps, axis=1)))
                if shift < 2.0:
                    # Micro-tremor / camera noise: strong smoothing
                    effective_alpha = 0.20
                elif shift > 70.0:
                    # Fast head movement / scene cut: quick response
                    effective_alpha = 0.92
                else:
                    # Natural head motion
                    effective_alpha = self.base_alpha

                smooth_kps = effective_alpha * curr_kps + (1.0 - effective_alpha) * prev_kps
                det.kps = smooth_kps.astype(curr_kps.dtype)

                # Velocity calculation for inertial dead-reckoning
                velocity = (smooth_kps - prev_kps) * effective_alpha

                # Also smooth 106 landmarks if available
                if hasattr(det, "landmark_2d_106") and det.landmark_2d_106 is not None:
                    if "lmk106" in tf and tf["lmk106"] is not None:
                        prev_lmk = tf["lmk106"]
                        smooth_lmk = effective_alpha * det.landmark_2d_106 + (1.0 - effective_alpha) * prev_lmk
                        det.landmark_2d_106 = smooth_lmk.astype(det.landmark_2d_106.dtype)
                    tf["lmk106"] = det.landmark_2d_106.copy()

                # Smooth bounding box
                if hasattr(det, "bbox") and det.bbox is not None:
                    if "bbox" in tf and tf["bbox"] is not None:
                        smooth_bbox = effective_alpha * det.bbox + (1.0 - effective_alpha) * tf["bbox"]
                        det.bbox = smooth_bbox.astype(det.bbox.dtype)
                    tf["bbox"] = det.bbox.copy()

                updated_tracked.append({
                    "kps": smooth_kps,
                    "bbox": det.bbox.copy() if hasattr(det, "bbox") else None,
                    "lmk106": det.landmark_2d_106.copy() if hasattr(det, "landmark_2d_106") else None,
                    "velocity": velocity,
                    "clean_crop": tf.get("clean_crop", None),
                    "face": det,
                    "miss_count": 0
                })
            else:
                tf["miss_count"] += 1
                if tf["miss_count"] <= self.max_drop_frames:
                    updated_tracked.append(tf)

        # Handle new faces entering frame
        for new_det in unmatched_detections:
            updated_tracked.append({
                "kps": new_det.kps.copy(),
                "bbox": new_det.bbox.copy() if hasattr(new_det, "bbox") else None,
                "lmk106": new_det.landmark_2d_106.copy() if hasattr(new_det, "landmark_2d_106") else None,
                "velocity": np.zeros((5, 2), dtype=np.float32),
                "clean_crop": None,
                "face": new_det,
                "miss_count": 0
            })

        self.tracked_faces = updated_tracked
        return [tf["face"] for tf in self.tracked_faces]
