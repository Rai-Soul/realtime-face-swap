"""
core/morph_3d_engine.py
=======================
3D Face Morph & 360° Multi-Angle Pose Engine.
Estimates 3D Head Pose (Yaw, Pitch, Roll) using 3D Anthropometric Model + solvePnP,
manages a 360° multi-angle source face bank, and performs 3D perspective-guided
embedding morphing and spatial wireframe overlays.
"""

import os
import math
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger("FaceMorphLive.3DMorph")

# 3D Anthropometric Facial Model Points (in millimeters, origin at nose tip)
STANDARD_MODEL_POINTS_6 = np.array([
    [0.0, 0.0, 0.0],          # 0: Nose tip
    [0.0, -330.0, -65.0],     # 1: Chin tip
    [-225.0, 170.0, -135.0],  # 2: Left eye outer corner
    [225.0, 170.0, -135.0],   # 3: Right eye outer corner
    [-150.0, -150.0, -125.0], # 4: Left mouth corner
    [150.0, -150.0, -125.0]   # 5: Right mouth corner
], dtype=np.float64)

# 3D Coordinate Axes Points for spatial projection (length 180mm)
AXES_3D_POINTS = np.array([
    [180.0, 0.0, 0.0],  # X - Pitch/Roll plane (Red)
    [0.0, -180.0, 0.0], # Y - Up/Down axis (Green)
    [0.0, 0.0, 180.0]   # Z - Direct face gaze depth vector (Cyan)
], dtype=np.float64)

# 3D Head Bounding Wireframe Cube (in mm)
CUBE_3D_POINTS = np.array([
    [-180,  180, -120],
    [ 180,  180, -120],
    [ 180, -220, -120],
    [-180, -220, -120],
    [-180,  180,  180],
    [ 180,  180,  180],
    [ 180, -220,  180],
    [-180, -220,  180]
], dtype=np.float64)


@dataclass
class FaceAngleEntry:
    """Represents a single registered angle in the 360° Face Bank."""
    label: str                  # 'front', 'left', 'right', 'tilt_up', 'tilt_down'
    face_obj: Any               # InsightFace Face object with .normed_embedding
    yaw: float                  # Estimated Yaw angle in degrees (-90 to +90)
    pitch: float                # Estimated Pitch angle in degrees (-45 to +45)
    roll: float                 # Estimated Roll angle in degrees
    thumbnail: np.ndarray       # Cropped preview thumbnail (120x120)
    image_path: Optional[str] = None


class Morph3DEngine:
    """
    3D Face Morphing and 360° Angle Bank Management.
    """

    def __init__(self, face_analyzer=None):
        self.analyzer = face_analyzer
        self.angle_bank: List[FaceAngleEntry] = []
        self._prev_rvec = None
        self._prev_tvec = None

    def set_analyzer(self, analyzer):
        self.analyzer = analyzer

    def estimate_head_pose(
        self,
        face,
        frame_shape: Tuple[int, int]
    ) -> Tuple[bool, float, float, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Estimates 3D Head Pose (Yaw, Pitch, Roll) using 3D Anthropometric model and solvePnP.

        Returns:
            (success, yaw_deg, pitch_deg, roll_deg, rvec, tvec)
        """
        h, w = frame_shape[:2]

        # Extract 2D image points from landmarks
        image_points = None
        if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
            lmk = face.landmark_2d_106
            image_points = np.array([
                lmk[86],  # Nose tip
                lmk[16],  # Chin tip
                lmk[89],  # Left eye outer corner
                lmk[99],  # Right eye outer corner
                lmk[52],  # Left mouth corner
                lmk[61]   # Right mouth corner
            ], dtype=np.float64)
        elif hasattr(face, "kps") and face.kps is not None and len(face.kps) >= 5:
            kps = face.kps
            # 5 keypoints: [left_eye, right_eye, nose, left_mouth, right_mouth]
            # Synthesize chin estimate from mouth and nose
            mouth_center = (kps[3] + kps[4]) * 0.5
            nose_to_mouth = mouth_center - kps[2]
            chin_estimate = mouth_center + nose_to_mouth * 0.9

            image_points = np.array([
                kps[2],          # Nose
                chin_estimate,   # Estimated chin
                kps[0],          # Left eye
                kps[1],          # Right eye
                kps[3],          # Left mouth
                kps[4]           # Right mouth
            ], dtype=np.float64)

        if image_points is None:
            return False, 0.0, 0.0, 0.0, None, None

        # Camera calibration matrix approximation
        focal_length = float(w)
        center = (float(w) / 2.0, float(h) / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Solve Perspective-n-Point
        try:
            success, rvec, tvec = cv2.solvePnP(
                STANDARD_MODEL_POINTS_6,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not success:
                return False, 0.0, 0.0, 0.0, None, None

            # Temporal smoothing of 3D pose vectors
            if self._prev_rvec is not None:
                rvec = 0.80 * rvec + 0.20 * self._prev_rvec
                tvec = 0.80 * tvec + 0.20 * self._prev_tvec
            self._prev_rvec = rvec.copy()
            self._prev_tvec = tvec.copy()

            # Convert rotation vector to 3x3 rotation matrix
            rmat, _ = cv2.Rodrigues(rvec)

            # Compute Euler angles
            sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
            if sy > 1e-6:
                pitch = math.atan2(rmat[2, 1], rmat[2, 2])
                yaw = math.atan2(-rmat[2, 0], sy)
                roll = math.atan2(rmat[1, 0], rmat[0, 0])
            else:
                pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
                yaw = math.atan2(-rmat[2, 0], sy)
                roll = 0.0

            yaw_deg = float(math.degrees(yaw))
            pitch_deg = float(math.degrees(pitch))
            roll_deg = float(math.degrees(roll))

            return True, yaw_deg, pitch_deg, roll_deg, rvec, tvec
        except Exception as e:
            logger.debug(f"Pose solvePnP error: {e}")
            return False, 0.0, 0.0, 0.0, None, None

    def draw_3d_pose_overlay(
        self,
        frame: np.ndarray,
        face,
        yaw: float,
        pitch: float,
        roll: float,
        rvec: np.ndarray,
        tvec: np.ndarray,
        draw_axes: bool = True,
        draw_cube: bool = True,
        draw_hud: bool = True
    ) -> np.ndarray:
        """
        Draws 3D spatial coordinate axes, bounding wireframe cube, and real-time Euler HUD.
        """
        h, w = frame.shape[:2]
        focal_length = float(w)
        center = (float(w) / 2.0, float(h) / 2.0)
        camera_matrix = np.array([
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        out = frame.copy()

        # 1. Project 3D Nose Origin
        origin_pt, _ = cv2.projectPoints(
            np.array([[0.0, 0.0, 0.0]]), rvec, tvec, camera_matrix, dist_coeffs
        )
        ox, oy = int(origin_pt[0][0][0]), int(origin_pt[0][0][1])

        # 2. Draw 3D Axes
        if draw_axes:
            axes_2d, _ = cv2.projectPoints(AXES_3D_POINTS, rvec, tvec, camera_matrix, dist_coeffs)
            pt_x = (int(axes_2d[0][0][0]), int(axes_2d[0][0][1]))
            pt_y = (int(axes_2d[1][0][0]), int(axes_2d[1][0][1]))
            pt_z = (int(axes_2d[2][0][0]), int(axes_2d[2][0][1]))

            # Red: X (Pitch/Roll plane), Green: Y (Head vertical), Cyan: Z (Face outward normal)
            cv2.line(out, (ox, oy), pt_x, (0, 0, 255), 3, cv2.LINE_AA)       # X - Red
            cv2.line(out, (ox, oy), pt_y, (0, 255, 0), 3, cv2.LINE_AA)       # Y - Green
            cv2.line(out, (ox, oy), pt_z, (255, 255, 0), 3, cv2.LINE_AA)     # Z - Cyan

            cv2.circle(out, (ox, oy), 4, (0, 255, 255), -1, cv2.LINE_AA)

        # 3. Draw 3D Bounding Cube
        if draw_cube:
            cube_2d, _ = cv2.projectPoints(CUBE_3D_POINTS, rvec, tvec, camera_matrix, dist_coeffs)
            pts = cube_2d.reshape(-1, 2).astype(int)

            # Rear face (darker blue)
            for i in range(4):
                cv2.line(out, tuple(pts[i]), tuple(pts[(i + 1) % 4]), (200, 120, 40), 1, cv2.LINE_AA)
            # Front face (cyan)
            for i in range(4, 8):
                cv2.line(out, tuple(pts[i]), tuple(pts[4 + (i + 1) % 4]), (255, 200, 0), 2, cv2.LINE_AA)
            # Connecting pillars
            for i in range(4):
                cv2.line(out, tuple(pts[i]), tuple(pts[i + 4]), (220, 160, 20), 1, cv2.LINE_AA)

        # 4. Draw Real-Time Euler Angle HUD
        if draw_hud:
            bbox = face.bbox.astype(int)
            bx, by = max(10, bbox[0]), max(25, bbox[1] - 12)

            hud_text = f"3D POSE: Yaw: {yaw:+.1f} | Pitch: {pitch:+.1f} | Roll: {roll:+.1f}"
            (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)

            # Background pill
            cv2.rectangle(out, (bx - 4, by - th - 4), (bx + tw + 6, by + 4), (15, 23, 42), -1)
            cv2.rectangle(out, (bx - 4, by - th - 4), (bx + tw + 6, by + 4), (56, 189, 248), 1)
            cv2.putText(out, hud_text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return out

    def add_source_face(
        self,
        image_input,
        label: Optional[str] = None
    ) -> Tuple[bool, str, Optional[FaceAngleEntry]]:
        """
        Analyzes a face, estimates its 3D angle, and registers it into the 360° Angle Bank.
        """
        if self.analyzer is None:
            return False, "Analyzer not configured.", None

        if isinstance(image_input, str):
            if not os.path.isfile(image_input):
                return False, f"File not found: {image_input}", None
            img = cv2.imread(image_input)
            if img is None:
                return False, "Could not decode image.", None
            path_str = image_input
        else:
            img = image_input
            path_str = None

        faces = self.analyzer.get(img)
        if not faces:
            # Fallback border pad
            h, w = img.shape[:2]
            pad = int(max(h, w) * 0.35)
            padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[128, 128, 128])
            faces = self.analyzer.get(padded)

        if not faces:
            return False, "No face detected in this image.", None

        # Pick largest face
        faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        face = faces[0]

        # Estimate 3D head pose for this source angle
        ok, yaw, pitch, roll, _, _ = self.estimate_head_pose(face, img.shape)
        if not ok:
            yaw, pitch, roll = 0.0, 0.0, 0.0

        # Auto-classify label if not explicitly given
        if not label:
            if abs(yaw) < 18.0 and abs(pitch) < 18.0:
                label = "Frontal"
            elif yaw < -18.0:
                label = "Left Profile"
            elif yaw > 18.0:
                label = "Right Profile"
            elif pitch > 18.0:
                label = "Tilt Up"
            else:
                label = "Tilt Down"

        # Create thumbnail
        bbox = face.bbox.astype(int)
        h, w = img.shape[:2]
        x1 = max(0, bbox[0])
        y1 = max(0, bbox[1])
        x2 = min(w, bbox[2])
        y2 = min(h, bbox[3])
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            thumb = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_AREA)
        else:
            thumb = cv2.resize(img, (120, 120), interpolation=cv2.INTER_AREA)

        entry = FaceAngleEntry(
            label=label,
            face_obj=face,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            thumbnail=thumb,
            image_path=path_str
        )

        # Remove duplicate of same label if exists
        self.angle_bank = [e for e in self.angle_bank if e.label != label]
        self.angle_bank.append(entry)

        logger.info(f"Registered 3D face angle: '{label}' (Yaw: {yaw:+.1f}°, Pitch: {pitch:+.1f}°)")
        return True, f"Loaded '{label}' (Yaw: {yaw:+.1f}°, Pitch: {pitch:+.1f}°)", entry

    def load_bank_from_folder(self, folder_path: str) -> int:
        """
        Scans a folder for angle photos (e.g. front.jpg, left.jpg, right.jpg) and loads them.
        """
        if not os.path.isdir(folder_path):
            return 0

        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        files = [
            os.path.join(folder_path, f)
            for f in sorted(os.listdir(folder_path))
            if os.path.splitext(f)[1].lower() in valid_exts
        ]

        loaded_count = 0
        for fpath in files:
            ok, _, _ = self.add_source_face(fpath)
            if ok:
                loaded_count += 1
        return loaded_count

    def load_bank_from_video(self, video_path: str, max_frames: int = 120) -> int:
        """
        Samples a 360° video selfie clip where user turns their head,
        automatically registering the sharpest frame for each 3D sector.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // max_frames) if total > max_frames else 1

        candidates = {
            "Frontal": (None, 999.0),
            "Left Profile": (None, 0.0),
            "Right Profile": (None, 0.0),
            "Tilt Up": (None, 0.0)
        }

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame_idx > total:
                break

            if frame_idx % step == 0 and self.analyzer is not None:
                faces = self.analyzer.get(frame)
                if faces:
                    face = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)[0]
                    ok, yaw, pitch, _, _, _ = self.estimate_head_pose(face, frame.shape)
                    if ok:
                        # Frontal: closest to (0,0)
                        dist_0 = math.sqrt(yaw**2 + pitch**2)
                        if dist_0 < candidates["Frontal"][1]:
                            candidates["Frontal"] = (frame.copy(), dist_0)

                        # Left profile: most negative yaw
                        if yaw < candidates["Left Profile"][1]:
                            candidates["Left Profile"] = (frame.copy(), yaw)

                        # Right profile: most positive yaw
                        if yaw > candidates["Right Profile"][1]:
                            candidates["Right Profile"] = (frame.copy(), yaw)

                        # Tilt Up: most positive pitch
                        if pitch > candidates["Tilt Up"][1]:
                            candidates["Tilt Up"] = (frame.copy(), pitch)

            frame_idx += 1
        cap.release()

        count = 0
        for label, (img_mat, score) in candidates.items():
            if img_mat is not None:
                ok, _, _ = self.add_source_face(img_mat, label=label)
                if ok:
                    count += 1
        return count

    def get_best_source_face(
        self,
        target_yaw: float,
        target_pitch: float,
        fallback_face=None,
        blend: bool = True
    ) -> Tuple[Any, str]:
        """
        Finds the best matching source face from the 360° bank for the target head orientation.
        If blend is True and multiple angles exist, smoothly interpolates their embeddings!
        """
        if not self.angle_bank:
            return fallback_face, "Default Single Face"

        if len(self.angle_bank) == 1:
            return self.angle_bank[0].face_obj, self.angle_bank[0].label

        # Compute angular distance to each registered entry
        distances = []
        for entry in self.angle_bank:
            # 2D Euclidean distance on Yaw-Pitch sphere (degrees)
            dy = target_yaw - entry.yaw
            dp = target_pitch - entry.pitch
            dist = math.sqrt(dy * dy + dp * dp)
            distances.append((dist, entry))

        distances.sort(key=lambda x: x[0])
        best_dist, best_entry = distances[0]

        if not blend or len(self.angle_bank) < 2:
            return best_entry.face_obj, f"{best_entry.label} (Δ{best_dist:.0f}°)"

        # Spherical / Softmax blend between closest 2 entries
        e1 = distances[0][1]
        e2 = distances[1][1]
        d1 = max(1.0, distances[0][0])
        d2 = max(1.0, distances[1][0])

        w1 = 1.0 / (d1 ** 1.5)
        w2 = 1.0 / (d2 ** 1.5)
        total_w = w1 + w2
        w1 /= total_w
        w2 /= total_w

        emb1 = e1.face_obj.normed_embedding
        emb2 = e2.face_obj.normed_embedding
        blended_emb = w1 * emb1 + w2 * emb2
        norm = np.linalg.norm(blended_emb)
        if norm > 1e-6:
            blended_emb /= norm

        # Create a lightweight proxy face object containing the blended embedding
        class BlendedProxyFace:
            def __init__(self, base_face, emb):
                self.__dict__.update(base_face.__dict__)
                self.normed_embedding = emb
                self.embedding = emb

        proxy = BlendedProxyFace(best_entry.face_obj, blended_emb)
        label_desc = f"{e1.label} ({int(w1*100)}%) + {e2.label} ({int(w2*100)}%)"
        return proxy, label_desc

    def get_coverage_summary(self) -> Dict[str, Any]:
        """Returns coverage of sectors in the 360° bank."""
        labels = {e.label for e in self.angle_bank}
        return {
            "Frontal": "Frontal" in labels,
            "Left Profile": "Left Profile" in labels,
            "Right Profile": "Right Profile" in labels,
            "Tilt Up": "Tilt Up" in labels,
            "Tilt Down": "Tilt Down" in labels,
            "Total": len(self.angle_bank)
        }

    def clear(self):
        self.angle_bank.clear()
        self._prev_rvec = None
        self._prev_tvec = None
