"""
FaceEngine: Handles face detection, ArcFace embedding extraction,
landmark-based mouth masking, and INSwapper inference with GPU acceleration.
"""

import os
import time
import logging
import urllib.request
import cv2
import numpy as np
import onnxruntime as ort

from core.hardware import get_best_provider, get_provider_chain, setup_cuda_dlls

setup_cuda_dlls()

import insightface
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from core.face_stabilizer import FaceStabilizer

logger = logging.getLogger("FaceSwap.Engine")

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
INSWAPPER_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
INSWAPPER_FILENAME = "inswapper_128.onnx"


class FaceEngine:
    def __init__(self, provider = None, providers: list = None, models_dir: str = None, det_size: tuple = (320, 320)):
        self.models_dir = models_dir or DEFAULT_MODEL_DIR
        os.makedirs(self.models_dir, exist_ok=True)
        self.inswapper_path = os.path.join(self.models_dir, INSWAPPER_FILENAME)

        # Provider selection
        if providers is not None:
            self.providers = providers
        elif provider is not None:
            self.providers = [provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else ["CPUExecutionProvider"]
        else:
            self.providers = get_provider_chain()

        first_p = self.providers[0]
        self.provider = first_p[0] if isinstance(first_p, tuple) else first_p
        self.is_tensorrt = (self.provider == "TensorrtExecutionProvider")

        logger.info(f"Initializing FaceEngine with providers: {self.providers}")

        self.det_size = det_size
        self._ensure_models_exist()

        # Face stabilizer for temporal smoothing and anti-glitch
        self.stabilizer = FaceStabilizer(base_alpha=0.65, max_drop_frames=2)

        # Source analyzer: runs full recognition to extract 512-d ArcFace embedding with low threshold for crops
        logger.info("Loading source face analyzer (buffalo_l)...")
        self.source_analyzer = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=self.providers
        )
        self.source_analyzer.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.15)

        # Target analyzer: optimized for real-time detection and 106 landmarks with dim-light sensitivity
        logger.info(f"Loading target stream analyzer (det_size={self.det_size})...")
        self.target_analyzer = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "landmark_2d_106"],
            providers=self.providers
        )
        self.target_analyzer.prepare(ctx_id=0, det_size=self.det_size, det_thresh=0.25)

        # Swapper model
        logger.info(f"Loading INSwapper model from {self.inswapper_path}...")
        self.swapper = insightface.model_zoo.get_model(
            self.inswapper_path,
            providers=self.providers
        )

        self.source_face = None
        self.source_thumbnail = None

        # 3D Morph & 360° Multi-Angle Pose Engine
        from core.morph_3d_engine import Morph3DEngine
        self.morph_3d = Morph3DEngine(face_analyzer=self.source_analyzer)

        # GFPGAN Face Enhancer (lazy / optional)
        from core.enhancer import FaceEnhancer
        self.enhancer = FaceEnhancer(providers=self.providers)

        # Temporal smoothing caches
        self.prev_M = {}
        self.prev_lab_mean = {}
        self.prev_lab_std = {}

        logger.info("FaceEngine initialization complete.")

    def reset_stabilizer(self):
        """Reset temporal landmark stabilizer state and smoothing caches."""
        self.stabilizer.reset()
        self.prev_M.clear()
        self.prev_lab_mean.clear()
        self.prev_lab_std.clear()

    def _ensure_models_exist(self):
        """Auto-download inswapper_128.onnx if not present."""
        if not os.path.exists(self.inswapper_path) or os.path.getsize(self.inswapper_path) < 500_000_000:
            logger.info(f"Downloading {INSWAPPER_FILENAME} from {INSWAPPER_URL}...")
            urllib.request.urlretrieve(INSWAPPER_URL, self.inswapper_path)
            logger.info("INSwapper model downloaded successfully.")

    def set_det_size(self, size: tuple):
        """Update detection resolution on the fly (e.g. 320x320 for speed, 640x640 for accuracy)."""
        self.det_size = size
        self.target_analyzer.prepare(ctx_id=0, det_size=self.det_size)
        logger.info(f"Updated target analyzer det_size to {self.det_size}")

    def load_source_face(self, image_input):
        """
        Load and extract ArcFace embedding from a source face image.
        Uses multi-pass fallback (direct, border-padded, upscaled) to ensure
        cropped photos, selfies, or small avatars are reliably detected.
        """
        if isinstance(image_input, str):
            if not os.path.isfile(image_input):
                return False, 0, None, f"File does not exist: {image_input}"
            img = cv2.imread(image_input)
            if img is None:
                return False, 0, None, "Could not decode image file."
        else:
            img = image_input

        # Multi-pass detection:
        # Pass 1: Direct detection with low threshold
        faces = self.source_analyzer.get(img)

        # Pass 2: If tight crop or border touch, pad borders with neutral color
        if not faces:
            h, w = img.shape[:2]
            pad = int(max(h, w) * 0.35)
            padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[128, 128, 128])
            faces = self.source_analyzer.get(padded)

        # Pass 3: If still not detected and image is small, upscale to 512x512
        if not faces:
            h, w = img.shape[:2]
            scaled = cv2.resize(img, (max(512, w * 3), max(512, h * 3)), interpolation=cv2.INTER_CUBIC)
            faces = self.source_analyzer.get(scaled)

        if not faces:
            self.source_face = None
            self.source_thumbnail = None
            return False, 0, None, "No face could be detected. Please try another image with a visible face."

        # Pick the largest face in the source image
        faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        self.source_face = faces[0]

        # Generate a high-contrast, clean cropped thumbnail
        try:
            bbox = self.source_face.bbox.astype(int)
            h, w = img.shape[:2]
            x1 = max(0, min(bbox[0], w - 1))
            y1 = max(0, min(bbox[1], h - 1))
            x2 = max(x1 + 1, min(bbox[2], w))
            y2 = max(y1 + 1, min(bbox[3], h))
            bw, bh = x2 - x1, y2 - y1
            cx, cy = x1 + bw // 2, y1 + bh // 2
            side = int(max(bw, bh) * 1.3)
            tx1 = max(0, cx - side // 2)
            ty1 = max(0, cy - side // 2)
            tx2 = min(w, tx1 + side)
            ty2 = min(h, ty1 + side)
            crop = img[ty1:ty2, tx1:tx2]
            if crop.size > 0:
                self.source_thumbnail = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
            else:
                self.source_thumbnail = cv2.resize(img, (180, 180), interpolation=cv2.INTER_AREA)
        except Exception:
            self.source_thumbnail = cv2.resize(img, (180, 180), interpolation=cv2.INTER_AREA)

        return True, len(faces), self.source_thumbnail, f"Custom face loaded! ({len(faces)} face(s) found)"

    def load_source_faces(self, image_inputs: list):
        """
        Load multiple source face photos and average their L2-normalized
        ArcFace embeddings to construct a robust multi-photo identity vector.
        Cancels out single-photo lighting, shadow, and angle bias.
        """
        if not image_inputs:
            return False, 0, None, "No images provided."

        if not isinstance(image_inputs, (list, tuple)):
            image_inputs = [image_inputs]

        embeddings = []
        base_face = None
        base_img = None

        for item in image_inputs:
            if isinstance(item, str):
                if not os.path.isfile(item):
                    continue
                img = cv2.imread(item)
                if img is None:
                    continue
            else:
                img = item

            # Multi-pass detection
            faces = self.source_analyzer.get(img)
            if not faces:
                h, w = img.shape[:2]
                pad = int(max(h, w) * 0.35)
                padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[128, 128, 128])
                faces = self.source_analyzer.get(padded)
            if not faces:
                h, w = img.shape[:2]
                scaled = cv2.resize(img, (max(512, w * 3), max(512, h * 3)), interpolation=cv2.INTER_CUBIC)
                faces = self.source_analyzer.get(scaled)

            if faces:
                faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
                largest = faces[0]
                if hasattr(largest, "normed_embedding") and largest.normed_embedding is not None:
                    embeddings.append(largest.normed_embedding)
                    if base_face is None:
                        from insightface.app.common import Face
                        base_face = Face(largest)
                        base_img = img

        if not embeddings or base_face is None:
            self.source_face = None
            self.source_thumbnail = None
            return False, 0, None, f"No face could be detected in any of the {len(image_inputs)} image(s)."

        # Compute average of normalized embeddings and re-normalize onto unit hypersphere
        avg_emb = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(avg_emb)
        if norm > 1e-6:
            avg_normed = (avg_emb / norm).astype(np.float32)
        else:
            avg_normed = embeddings[0].astype(np.float32)

        base_face.embedding = avg_normed
        base_face.num_averaged = len(embeddings)
        self.source_face = base_face

        # Generate thumbnail from base_img
        try:
            bbox = self.source_face.bbox.astype(int)
            h, w = base_img.shape[:2]
            x1 = max(0, min(bbox[0], w - 1))
            y1 = max(0, min(bbox[1], h - 1))
            x2 = max(x1 + 1, min(bbox[2], w))
            y2 = max(y1 + 1, min(bbox[3], h))
            bw, bh = x2 - x1, y2 - y1
            cx, cy = x1 + bw // 2, y1 + bh // 2
            side = int(max(bw, bh) * 1.3)
            tx1 = max(0, cx - side // 2)
            ty1 = max(0, cy - side // 2)
            tx2 = min(w, tx1 + side)
            ty2 = min(h, ty1 + side)
            crop = base_img[ty1:ty2, tx1:tx2]
            if crop.size > 0:
                self.source_thumbnail = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
            else:
                self.source_thumbnail = cv2.resize(base_img, (180, 180), interpolation=cv2.INTER_AREA)
        except Exception:
            self.source_thumbnail = cv2.resize(base_img, (180, 180), interpolation=cv2.INTER_AREA)

        msg = f"Identity built from {len(embeddings)} photos"
        logger.info(msg)
        return True, len(embeddings), self.source_thumbnail, msg

    def has_source_face(self) -> bool:
        return self.source_face is not None

    def _suppress_overlapping_faces(
        self,
        faces: list,
        iou_thresh: float = 0.35,
        ioa_thresh: float = 0.40
    ) -> list:
        """
        Suppresses false-positive overlapping and nested face detections.
        Prevents duplicate artifacts (e.g. phantom miniature faces detected
        on foreheads, hair bangs, or hands resting on the face).

        Args:
            faces: list of detected face objects with .bbox and optional .det_score
            iou_thresh: maximum intersection-over-union before suppressing lower-confidence face
            ioa_thresh: maximum intersection-over-area (containment) before suppressing nested face

        Returns:
            Deduplicated list of face objects.
        """
        if len(faces) <= 1:
            return faces

        # Sort candidate faces by confidence score descending
        faces_sorted = sorted(faces, key=lambda f: getattr(f, 'det_score', 0.0), reverse=True)
        kept_faces = []

        for candidate in faces_sorted:
            c_box = candidate.bbox
            cx1, cy1, cx2, cy2 = float(c_box[0]), float(c_box[1]), float(c_box[2]), float(c_box[3])
            c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            if c_area <= 0:
                continue

            discard = False
            for accepted in kept_faces:
                a_box = accepted.bbox
                ax1, ay1, ax2, ay2 = float(a_box[0]), float(a_box[1]), float(a_box[2]), float(a_box[3])
                a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
                if a_area <= 0:
                    continue

                # Intersection rectangle
                ix1 = max(cx1, ax1)
                iy1 = max(cy1, ay1)
                ix2 = min(cx2, ax2)
                iy2 = min(cy2, ay2)
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter_area = iw * ih

                if inter_area <= 0:
                    continue

                union_area = c_area + a_area - inter_area
                iou = inter_area / union_area if union_area > 0 else 0.0
                ioa_candidate = inter_area / c_area
                ioa_accepted = inter_area / a_area

                # If candidate overlaps significantly or is heavily nested inside accepted face, discard it
                if iou >= iou_thresh or ioa_candidate >= ioa_thresh or ioa_accepted >= ioa_thresh:
                    logger.debug(
                        f"Suppressed overlapping face: score={getattr(candidate, 'det_score', 0.0):.2f}, "
                        f"IoU={iou:.2f}, IoA={ioa_candidate:.2f}"
                    )
                    discard = True
                    break

            if not discard:
                kept_faces.append(candidate)

        return kept_faces

    def process_frame(
        self,
        frame: np.ndarray,
        swap_all: bool = True,
        keep_mouth: bool = False,
        mouth_feather: int = 15,
        face_feather: int = 10,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True,
        stabilize_face: bool = True,
        det_thresh: float = 0.45,
        enable_3d_morph: bool = False,
        draw_3d_axes: bool = False,
        draw_3d_cube: bool = False,
        enable_enhancer: bool = False,
        enhancer_blend: float = 0.8
    ):
        """
        Process a single target frame (from camera or video).
        Swaps face(s) with the loaded source face using superior anatomical chin coverage,
        crisp HD details, temporal landmark stabilization, and optional 3D perspective morphing.
        """
        t0 = time.perf_counter()

        if self.source_face is None and not self.morph_3d.angle_bank:
            latency = (time.perf_counter() - t0) * 1000
            return frame, 0, latency

        # Detect faces in target frame
        raw_faces = self.target_analyzer.get(frame)

        # Apply temporal stabilization (eliminates jitter and twitching)
        if stabilize_face and self.stabilizer is not None:
            target_faces = self.stabilizer.update(raw_faces)
        else:
            target_faces = raw_faces

        if not target_faces:
            latency = (time.perf_counter() - t0) * 1000
            return frame, 0, latency

        # Filter by confidence
        target_faces = [f for f in target_faces if getattr(f, 'det_score', 1.0) >= det_thresh]
        if not target_faces:
            latency = (time.perf_counter() - t0) * 1000
            return frame, 0, latency

        # Suppress overlapping / nested duplicate face detections (e.g. phantom forehead/bangs faces)
        target_faces = self._suppress_overlapping_faces(target_faces, iou_thresh=0.35, ioa_thresh=0.40)

        # Sort largest face first
        target_faces = sorted(
            target_faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True
        )

        faces_to_swap = target_faces if swap_all else [target_faces[0]]

        orig_frame = frame.copy()
        output = frame.copy()

        # Sequential swap of each detected face
        for idx, face in enumerate(faces_to_swap):
            try:
                # 3D Head Pose Estimation & Multi-Angle Source Selection
                active_source = self.source_face
                pose_ok = False
                yaw, pitch, roll, rvec, tvec = 0.0, 0.0, 0.0, None, None

                if enable_3d_morph or draw_3d_axes or draw_3d_cube:
                    pose_ok, yaw, pitch, roll, rvec, tvec = self.morph_3d.estimate_head_pose(face, frame.shape)
                    if enable_3d_morph and pose_ok:
                        active_source, _ = self.morph_3d.get_best_source_face(
                            yaw, pitch, fallback_face=self.source_face, blend=True
                        )

                if active_source is None:
                    continue

                # 1. Swapper inference (direct neural swap with perspective-matched 3D face)
                bgr_fake, M = self.swapper.get(output, face, active_source, paste_back=False)

                # 1b. Optional GFPGAN neural face enhancement
                if enable_enhancer and self.enhancer is not None and self.enhancer.is_available():
                    bgr_fake = self.enhancer.enhance(bgr_fake, blend=enhancer_blend)

                # 2. Smooth affine transform M temporally to eliminate micro-jitter when finger touches face
                if idx in self.prev_M:
                    M = 0.75 * M + 0.25 * self.prev_M[idx]
                self.prev_M[idx] = M.copy()

                # 3. Superior paste-back with chin coverage, LAB color match & HD enhancement
                output = self._superior_paste_back(
                    output, face, bgr_fake, M,
                    chin_coverage=chin_coverage,
                    face_sharpness=face_sharpness,
                    color_match=color_match
                )

                # 4. Optional: keep original mouth
                if keep_mouth and "landmark_2d_106" in face:
                    output = self._blend_original_mouth(orig_frame, output, face, feather=mouth_feather)

                # 5. Optional: 3D Spatial Wireframe & Coordinate Axes Overlay
                if pose_ok and (draw_3d_axes or draw_3d_cube):
                    output = self.morph_3d.draw_3d_pose_overlay(
                        output, face, yaw, pitch, roll, rvec, tvec,
                        draw_axes=draw_3d_axes, draw_cube=draw_3d_cube, draw_hud=True
                    )
            except Exception as e:
                logger.warning(f"Failed to swap face: {e}")

        latency = (time.perf_counter() - t0) * 1000
        return output, len(target_faces), latency

    def _superior_paste_back(
        self,
        target_img: np.ndarray,
        target_face,
        bgr_fake: np.ndarray,
        M: np.ndarray,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True
    ) -> np.ndarray:
        """
        Superior anatomically-aligned paste-back (Image 2 quality):
        - Preserves and extends chin tip & jawline coverage without eroding away the chin.
        - Color-matches ambient room lighting (LAB transfer).
        - HD sharpness enhancement for crisp details.
        """
        IM = cv2.invertAffineTransform(M)
        h, w = target_img.shape[:2]

        # 1. Color harmonization with ambient room light
        if color_match:
            aimg = cv2.warpAffine(target_img, M, (128, 128), borderValue=0.0)
            lab_fake = cv2.cvtColor(bgr_fake, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_target = cv2.cvtColor(aimg, cv2.COLOR_BGR2LAB).astype(np.float32)

            for ch in range(3):
                m_src, s_src = float(lab_fake[:, :, ch].mean()), float(lab_fake[:, :, ch].std())
                m_tar, s_tar = float(lab_target[:, :, ch].mean()), float(lab_target[:, :, ch].std())
                if s_src > 0.001:
                    lab_fake[:, :, ch] = ((lab_fake[:, :, ch] - m_src) / s_src) * (s_tar * 0.7 + s_src * 0.3) + (m_tar * 0.7 + m_src * 0.3)

            lab_fake = np.clip(lab_fake, 0, 255).astype(np.uint8)
            processed_fake = cv2.cvtColor(lab_fake, cv2.COLOR_LAB2BGR)
        else:
            processed_fake = bgr_fake

        # 2. HD Face Sharpening
        if face_sharpness > 0.05:
            strength = float(face_sharpness) * 0.9
            blurred = cv2.GaussianBlur(processed_fake, (0, 0), 2.0)
            processed_fake = cv2.addWeighted(processed_fake, 1.0 + strength, blurred, -strength, 0)

        # 3. Precision anatomical mask
        # Dynamic landmark-guided mask in target image space prevents the mask from overflowing
        # into hair, curtains, or background when a person tilts their head back, pitches up, or turns sideways.
        has_landmarks = hasattr(target_face, "landmark_2d_106") and target_face.landmark_2d_106 is not None
        if has_landmarks:
            lmk = target_face.landmark_2d_106
            jaw = lmk[0:33]
            eb_left = lmk[33:43]
            eb_right = lmk[43:52]

            # Vector from mouth center to eye center (points upward along face axis)
            eye_center = (lmk[87:97].mean(axis=0) + lmk[97:106].mean(axis=0)) * 0.5
            mouth_center = lmk[52:72].mean(axis=0)
            up_vec = eye_center - mouth_center
            up_len = np.linalg.norm(up_vec)
            up_unit = up_vec / up_len if up_len > 1e-4 else np.array([0.0, -1.0])

            # Dynamic forehead height: proportional to eye-to-mouth distance and perspective foreshortening
            # When the head tilts backward (pitch up), up_len naturally foreshortens, preventing
            # the mask from ever overflowing the forehead into hair, curtains, or background!
            forehead_h = up_len * 0.52

            all_eyebrows = np.vstack([eb_left, eb_right])
            forehead_pts = all_eyebrows + up_unit * forehead_h

            # Chin coverage adjustment
            if chin_coverage > 0:
                down_unit = -up_unit
                chin_pts = lmk[12:21] + down_unit * (chin_coverage * 0.25)
                all_face_pts = np.vstack([lmk[0:12], chin_pts, lmk[21:33], forehead_pts[::-1]])
            else:
                all_face_pts = np.vstack([jaw, forehead_pts[::-1]])

            hull = cv2.convexHull(all_face_pts.astype(np.int32))

            warped_mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillConvexPoly(warped_mask, hull, 1.0)

            # Erode slightly from boundary for smooth blending, then feather with Gaussian blur
            k_erode = max(3, int(min(h, w) * 0.012))
            if k_erode % 2 == 0:
                k_erode += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode))
            warped_mask = cv2.erode(warped_mask, kernel, iterations=1)

            k_blur = max(9, int(min(h, w) * 0.035))
            if k_blur % 2 == 0:
                k_blur += 1
            warped_mask = cv2.GaussianBlur(warped_mask, (k_blur, k_blur), k_blur / 3.0)
            warped_mask = np.clip(warped_mask, 0.0, 1.0)[:, :, None]
        else:
            # Fallback for faces without 106 landmarks: warped ellipse in 128x128 space
            mask_128 = np.zeros((128, 128), dtype=np.float32)
            cy = min(66, 62 + int(chin_coverage * 0.12))
            v_rad = min(52, 48 + int(chin_coverage * 0.14))
            cv2.ellipse(mask_128, (64, cy), (50, v_rad), 0, 0, 360, 1.0, -1)

            fade = 8
            for i in range(fade):
                factor = 0.5 * (1.0 - np.cos(np.pi * i / fade))
                mask_128[i, :] *= factor
                mask_128[127 - i, :] *= factor
                mask_128[:, i] *= factor
                mask_128[:, 127 - i] *= factor

            mask_128 = cv2.GaussianBlur(mask_128, (11, 11), 4)
            mask_128[:2, :] = 0.0
            mask_128[-2:, :] = 0.0
            mask_128[:, :2] = 0.0
            mask_128[:, -2:] = 0.0

            warped_mask = cv2.warpAffine(mask_128, IM, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            warped_mask = np.clip(warped_mask, 0.0, 1.0)[:, :, None]

        # Warp fake face with BORDER_REPLICATE (never clamps to black border)
        warped_fake = cv2.warpAffine(processed_fake, IM, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # Alpha composite
        blended = (warped_fake * warped_mask + target_img * (1.0 - warped_mask)).astype(np.uint8)
        return blended

    def _blend_original_mouth(self, orig_frame: np.ndarray, swapped_frame: np.ndarray, face, feather: int = 15):
        """
        Extract the original mouth and tongue region from orig_frame using 106-point facial landmarks
        and composite it onto swapped_frame with a smooth feathered edge.
        If mouth is open or tongue is sticking out, dynamically extends downward to reveal the full tongue.
        """
        try:
            lmk = face.landmark_2d_106
            mouth_pts = lmk[52:72].astype(np.int32)

            # Check mouth openness (tongue out detection)
            p_top = lmk[67]   # upper lip center
            p_bot = lmk[56]   # lower lip center
            p_left = lmk[52]  # mouth left corner
            p_right = lmk[61] # mouth right corner

            m_width = float(np.linalg.norm(p_right - p_left))
            m_height = float(np.linalg.norm(p_bot - p_top))
            open_ratio = m_height / max(1.0, m_width)

            extended_pts = mouth_pts.copy()
            # If mouth is open or tongue sticking out (open_ratio > 0.38)
            if open_ratio > 0.38:
                down_vec = (p_bot - p_top)
                norm_down = down_vec / max(1.0, np.linalg.norm(down_vec))
                extra_drop = min(32.0, (open_ratio - 0.35) * m_height * 0.50)

                tongue_tip = p_bot + norm_down * extra_drop
                tongue_left = lmk[55] + norm_down * (extra_drop * 0.7)
                tongue_right = lmk[59] + norm_down * (extra_drop * 0.7)

                extra_poly = np.array([tongue_left, tongue_tip, tongue_right], dtype=np.int32)
                extended_pts = np.vstack([extended_pts, extra_poly])

            hull = cv2.convexHull(extended_pts)

            # Create binary mask
            h, w = orig_frame.shape[:2]
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillConvexPoly(mask, hull, 1.0)

            # Morphological slight dilation to cover lips fully
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.dilate(mask, kernel, iterations=1)

            # Feathering via Gaussian Blur
            if feather > 0:
                k = max(3, (feather // 2) * 2 + 1)
                sigma = k / 3.0
                mask = cv2.GaussianBlur(mask, (k, k), sigma)

            mask_3c = mask[:, :, None]

            # Alpha blend original mouth over swapped face
            blended = orig_frame.astype(np.float32) * mask_3c + swapped_frame.astype(np.float32) * (1.0 - mask_3c)
            return np.clip(blended, 0, 255).astype(np.uint8)
        except Exception as e:
            logger.warning(f"Error in _blend_original_mouth: {e}")
            return swapped_frame
