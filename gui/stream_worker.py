"""
StreamWorker: Background QThread for real-time webcam and video file processing.
"""

import time
import logging
import platform
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

try:
    import pyvirtualcam
    PYVIRTUALCAM_AVAILABLE = True
except ImportError:
    PYVIRTUALCAM_AVAILABLE = False

from core.face_engine import FaceEngine

logger = logging.getLogger("FaceSwap.StreamWorker")


def cv_mat_to_qimage(mat: np.ndarray) -> QImage:
    """Converts a BGR or RGB OpenCV image to a QImage."""
    if mat is None:
        return QImage()
    h, w, ch = mat.shape
    bytes_per_line = ch * w
    # Convert BGR to RGB for Qt display
    rgb = cv2.cvtColor(mat, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return qimg.copy()


class StreamWorker(QThread):
    # Signals emitted to UI
    frame_ready = pyqtSignal(QImage, QImage, dict)  # (orig_qimg, swapped_qimg, stats)
    stream_started = pyqtSignal(dict)
    stream_stopped = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, face_engine: FaceEngine):
        super().__init__()
        self.engine = face_engine

        # Stream configuration
        self.mode = "webcam"  # 'webcam' or 'video'
        self.camera_index = 0
        self.video_path = ""
        self.resolution = (640, 480)
        self.loop_video = True

        # Face swap live parameters
        self.swap_all = True
        self.keep_mouth = False
        self.mouth_feather = 15
        self.face_feather = 10
        self.chin_coverage = 15
        self.face_sharpness = 0.5
        self.color_match = True
        self.broadcast_vcam = True
        self.stabilize_face = True
        self.track_body = False
        self.body_tracker = None
        self.enable_enhancer = False
        self.enhancer_blend = 0.8

        self._running = False
        self._cap = None
        self._vcam = None

    def configure(
        self,
        mode: str,
        camera_index: int = 0,
        video_path: str = "",
        resolution: tuple = (640, 480),
        loop_video: bool = True,
        swap_all: bool = True,
        keep_mouth: bool = False,
        mouth_feather: int = 15,
        face_feather: int = 10,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True,
        broadcast_vcam: bool = True,
        stabilize_face: bool = True,
        track_body: bool = False,
        body_tracker = None,
        enable_3d_morph: bool = False,
        draw_3d_axes: bool = False,
        draw_3d_cube: bool = False,
        enable_enhancer: bool = False,
        enhancer_blend: float = 0.8
    ):
        self.mode = mode
        self.camera_index = camera_index
        self.video_path = video_path
        self.resolution = resolution
        self.loop_video = loop_video
        self.swap_all = swap_all
        self.keep_mouth = keep_mouth
        self.mouth_feather = mouth_feather
        self.face_feather = face_feather
        self.chin_coverage = chin_coverage
        self.face_sharpness = face_sharpness
        self.color_match = color_match
        self.broadcast_vcam = broadcast_vcam
        self.stabilize_face = stabilize_face
        self.track_body = track_body
        self.enable_3d_morph = enable_3d_morph
        self.draw_3d_axes = draw_3d_axes
        self.draw_3d_cube = draw_3d_cube
        self.enable_enhancer = enable_enhancer
        self.enhancer_blend = enhancer_blend
        if body_tracker is not None:
            self.body_tracker = body_tracker

    def update_params(
        self,
        swap_all: bool,
        keep_mouth: bool,
        mouth_feather: int,
        face_feather: int,
        chin_coverage: int = None,
        face_sharpness: float = None,
        color_match: bool = None,
        broadcast_vcam: bool = None,
        stabilize_face: bool = None,
        track_body: bool = None,
        enable_3d_morph: bool = None,
        draw_3d_axes: bool = None,
        draw_3d_cube: bool = None,
        enable_enhancer: bool = None,
        enhancer_blend: float = None
    ):
        """Update live swapping parameters without interrupting the stream."""
        self.swap_all = swap_all
        self.keep_mouth = keep_mouth
        self.mouth_feather = mouth_feather
        self.face_feather = face_feather
        if chin_coverage is not None:
            self.chin_coverage = chin_coverage
        if face_sharpness is not None:
            self.face_sharpness = face_sharpness
        if color_match is not None:
            self.color_match = color_match
        if broadcast_vcam is not None:
            self.broadcast_vcam = broadcast_vcam
        if stabilize_face is not None:
            self.stabilize_face = stabilize_face
        if track_body is not None:
            self.track_body = track_body
        if enable_3d_morph is not None:
            self.enable_3d_morph = enable_3d_morph
        if draw_3d_axes is not None:
            self.draw_3d_axes = draw_3d_axes
        if draw_3d_cube is not None:
            self.draw_3d_cube = draw_3d_cube
        if enable_enhancer is not None:
            self.enable_enhancer = enable_enhancer
        if enhancer_blend is not None:
            self.enhancer_blend = enhancer_blend
        if broadcast_vcam is not None:
            self.broadcast_vcam = broadcast_vcam
        if stabilize_face is not None:
            self.stabilize_face = stabilize_face
        if track_body is not None:
            self.track_body = track_body
        if enable_3d_morph is not None:
            self.enable_3d_morph = enable_3d_morph
        if draw_3d_axes is not None:
            self.draw_3d_axes = draw_3d_axes
        if draw_3d_cube is not None:
            self.draw_3d_cube = draw_3d_cube
        self.mouth_feather = mouth_feather
        self.face_feather = face_feather
        if chin_coverage is not None:
            self.chin_coverage = chin_coverage
        if face_sharpness is not None:
            self.face_sharpness = face_sharpness
        if color_match is not None:
            self.color_match = color_match
        if broadcast_vcam is not None:
            self.broadcast_vcam = broadcast_vcam
        if stabilize_face is not None:
            self.stabilize_face = stabilize_face

    def stop(self):
        """Gracefully request thread termination."""
        self._running = False
        self.wait(2000)

    def run(self):
        self._running = True

        if self.mode == "webcam":
            self._run_webcam()
        elif self.mode == "video":
            self._run_video_file()
        else:
            self.error_occurred.emit(f"Unknown stream mode: {self.mode}")

        self._running = False
        self.stream_stopped.emit()

    def _run_webcam(
        self):
        logger.info(f"Opening webcam index {self.camera_index}...")
        self.engine.reset_stabilizer()

        # Open camera (prioritize default DirectShow / MSMF backend)
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened() and platform.system() == "Windows":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            self.error_occurred.emit(f"Could not open camera {self.camera_index}. Please verify device is connected.")
            return

        self._cap = cap

        # Request resolution
        w, h = self.resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.stream_started.emit({"width": actual_w, "height": actual_h, "mode": "webcam"})

        fps_counter = 0.0
        fps_start = time.perf_counter()
        fps_display = 0.0

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Process face swap
                swapped, num_faces, latency = self.engine.process_frame(
                    frame,
                    swap_all=self.swap_all,
                    keep_mouth=self.keep_mouth,
                    mouth_feather=self.mouth_feather,
                    face_feather=self.face_feather,
                    chin_coverage=self.chin_coverage,
                    face_sharpness=self.face_sharpness,
                    color_match=self.color_match,
                    stabilize_face=self.stabilize_face,
                    enable_3d_morph=getattr(self, "enable_3d_morph", False),
                    draw_3d_axes=getattr(self, "draw_3d_axes", False),
                    draw_3d_cube=getattr(self, "draw_3d_cube", False),
                    enable_enhancer=getattr(self, "enable_enhancer", False),
                    enhancer_blend=getattr(self, "enhancer_blend", 0.8)
                )

                if self.track_body and self.body_tracker is not None:
                    lmks, _ = self.body_tracker.track_frame(swapped)
                    swapped = self.body_tracker.draw_skeleton(swapped, lmks)

                if self.track_body and self.body_tracker is not None:
                    lmks, _ = self.body_tracker.track_frame(swapped)
                    swapped = self.body_tracker.draw_skeleton(swapped, lmks)

                # FPS calculation
                fps_counter += 1
                now = time.perf_counter()
                elapsed = now - fps_start
                if elapsed >= 0.5:
                    fps_display = fps_counter / elapsed
                    fps_counter = 0
                    fps_start = now

                stats = {
                    "fps": fps_display,
                    "latency_ms": latency,
                    "faces": num_faces,
                    "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    "mode": "Live Camera",
                }

                orig_qimg = cv_mat_to_qimage(frame)
                swapped_qimg = cv_mat_to_qimage(swapped)
                self.frame_ready.emit(orig_qimg, swapped_qimg, stats)

                # Send live swapped frame to virtual webcam
                self._send_to_vcam(swapped)

        finally:
            self._close_vcam()
            cap.release()
            self._cap = None
            logger.info("Webcam released.")

    def _run_video_file(self):
        logger.info(f"Opening video file: {self.video_path}")
        self.engine.reset_stabilizer()
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_occurred.emit(f"Could not open video file: {self.video_path}")
            return

        self._cap = cap
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = 1.0 / max(10.0, min(video_fps, 60.0))

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.stream_started.emit({"width": actual_w, "height": actual_h, "total_frames": total_frames, "mode": "video"})

        fps_counter = 0.0
        fps_start = time.perf_counter()
        fps_display = 0.0

        try:
            while self._running:
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if self.loop_video and self._running:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        break

                swapped, num_faces, latency = self.engine.process_frame(
                    frame,
                    swap_all=self.swap_all,
                    keep_mouth=self.keep_mouth,
                    mouth_feather=self.mouth_feather,
                    face_feather=self.face_feather,
                    chin_coverage=self.chin_coverage,
                    face_sharpness=self.face_sharpness,
                    color_match=self.color_match,
                    stabilize_face=self.stabilize_face,
                    enable_3d_morph=getattr(self, "enable_3d_morph", False),
                    draw_3d_axes=getattr(self, "draw_3d_axes", False),
                    draw_3d_cube=getattr(self, "draw_3d_cube", False),
                    enable_enhancer=getattr(self, "enable_enhancer", False),
                    enhancer_blend=getattr(self, "enhancer_blend", 0.8)
                )

                if self.track_body and self.body_tracker is not None:
                    lmks, _ = self.body_tracker.track_frame(swapped)
                    swapped = self.body_tracker.draw_skeleton(swapped, lmks)

                fps_counter += 1
                now = time.perf_counter()
                elapsed = now - fps_start
                if elapsed >= 0.5:
                    fps_display = fps_counter / elapsed
                    fps_counter = 0
                    fps_start = now

                stats = {
                    "fps": fps_display,
                    "latency_ms": latency,
                    "faces": num_faces,
                    "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    "mode": "Video File",
                }

                orig_qimg = cv_mat_to_qimage(frame)
                swapped_qimg = cv_mat_to_qimage(swapped)
                self.frame_ready.emit(orig_qimg, swapped_qimg, stats)

                # Send frame to virtual webcam
                self._send_to_vcam(swapped)

                # Pace playback to video FPS if processing was faster
                proc_time = time.perf_counter() - t0
                sleep_time = frame_interval - proc_time
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            self._close_vcam()
            cap.release()
            self._cap = None
            logger.info("Video file stream finished.")

    def _send_to_vcam(self, frame: np.ndarray):
        if not self.broadcast_vcam or not PYVIRTUALCAM_AVAILABLE or frame is None:
            return
        try:
            fh, fw = frame.shape[:2]
            if self._vcam is None or self._vcam.width != fw or self._vcam.height != fh:
                if self._vcam is not None:
                    self._vcam.close()
                self._vcam = pyvirtualcam.Camera(
                    width=fw, height=fh, fps=30,
                    fmt=pyvirtualcam.PixelFormat.BGR
                )
                logger.info(f"Broadcast virtual camera opened ({fw}x{fh}): {self._vcam.device}")
            self._vcam.send(frame)
        except Exception as e:
            logger.warning(f"Failed to stream to virtual camera: {e}")

    def _close_vcam(self):
        if self._vcam is not None:
            try:
                self._vcam.close()
            except Exception:
                pass
            self._vcam = None
            logger.info("Virtual camera closed.")
