"""
VideoProcessor: Handles offline video processing with progress reporting and audio track preservation.
"""

import os
import time
import shutil
import subprocess
import logging
import cv2
from typing import Callable, Optional

from core.face_engine import FaceEngine

logger = logging.getLogger("FaceSwap.VideoProcessor")


class VideoProcessor:
    def __init__(self, face_engine: FaceEngine):
        self.engine = face_engine
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def process_video_file(
        self,
        input_path: str,
        output_path: str,
        swap_all: bool = True,
        keep_mouth: bool = True,
        mouth_feather: int = 15,
        face_feather: int = 10,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True,
        stabilize_face: bool = True,
        enable_3d_morph: bool = False,
        draw_3d_axes: bool = False,
        draw_3d_cube: bool = False,
        enable_enhancer: bool = False,
        enhancer_blend: float = 0.8,
        progress_callback: Optional[Callable[[int, int, float, float], None]] = None
    ) -> bool:
        """
        Process every frame of a video file and save the output.

        Args:
            input_path: Path to source video file.
            output_path: Path for output video file (.mp4).
            swap_all: Whether to swap all faces or only the primary one.
            keep_mouth: Whether to keep original mouths.
            mouth_feather: Feather radius for mouth mask.
            face_feather: Feather radius for face boundary.
            chin_coverage: Extra coverage for chin/jawline stubble hiding.
            face_sharpness: HD unsharp-mask strength.
            color_match: Harmonize skin tone with ambient room lighting.
            stabilize_face: Temporal landmark EMA smoothing.
            progress_callback: callback(current_frame, total_frames, current_fps, eta_seconds).

        Returns:
            True if completed successfully, False otherwise.
        """
        self._cancelled = False

        if not os.path.isfile(input_path):
            logger.error(f"Input video file not found: {input_path}")
            return False

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error("Failed to open input video with cv2.VideoCapture.")
            return False

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Processing video: {input_path} ({width}x{height} @ {fps:.2f}fps, {total_frames} frames)")
        self.engine.reset_stabilizer()

        # Prepare intermediate output video (without audio)
        temp_dir = os.path.dirname(output_path) or "."
        os.makedirs(temp_dir, exist_ok=True)
        temp_video_path = os.path.join(temp_dir, f"_temp_swap_{int(time.time())}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

        if not out_writer.isOpened():
            logger.error("Failed to initialize cv2.VideoWriter.")
            cap.release()
            return False

        frame_idx = 0
        start_time = time.time()
        rolling_fps = fps

        try:
            while cap.isOpened() and not self._cancelled:
                ret, frame = cap.read()
                if not ret:
                    break

                # Face swap with full settings
                swapped, _, _ = self.engine.process_frame(
                    frame,
                    swap_all=swap_all,
                    keep_mouth=keep_mouth,
                    mouth_feather=mouth_feather,
                    face_feather=face_feather,
                    chin_coverage=chin_coverage,
                    face_sharpness=face_sharpness,
                    color_match=color_match,
                    stabilize_face=stabilize_face,
                    enable_3d_morph=enable_3d_morph,
                    draw_3d_axes=draw_3d_axes,
                    draw_3d_cube=draw_3d_cube,
                    enable_enhancer=enable_enhancer,
                    enhancer_blend=enhancer_blend
                )

                out_writer.write(swapped)
                frame_idx += 1

                # Calculate progress and ETA
                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    elapsed = time.time() - start_time
                    rolling_fps = frame_idx / max(elapsed, 0.001)
                    remaining_frames = max(0, total_frames - frame_idx)
                    eta = remaining_frames / max(rolling_fps, 0.001)

                    if progress_callback:
                        progress_callback(frame_idx, total_frames, rolling_fps, eta)

        finally:
            cap.release()
            out_writer.release()

        if self._cancelled:
            logger.info("Video processing was cancelled by user.")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            return False

        # Attempt to encode and mux audio track from original video using ffmpeg
        mux_success = self._mux_audio_with_ffmpeg(input_path, temp_video_path, output_path)

        # If ffmpeg is not available or muxing fails, simply rename temp_video_path to output_path
        if not mux_success:
            if os.path.exists(output_path):
                os.remove(output_path)
            shutil.move(temp_video_path, output_path)
        else:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

        logger.info(f"Video export complete: {output_path}")
        return True

    def _mux_audio_with_ffmpeg(self, input_video: str, swapped_video: str, final_output: str) -> bool:
        """Use ffmpeg to encode swapped video with GPU NVENC (or libx264) and mux original audio."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return False

        # 1. Try GPU hardware accelerated encoding with h264_nvenc
        try:
            cmd = [
                ffmpeg_bin, "-y",
                "-i", swapped_video,
                "-i", input_video,
                "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18",
                "-c:a", "aac", "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                final_output
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if res.returncode == 0 and os.path.exists(final_output) and os.path.getsize(final_output) > 0:
                return True
        except Exception as e:
            logger.warning(f"NVENC muxing failed ({e}), trying libx264...")

        # 2. Fallback to CPU libx264 high quality
        try:
            cmd = [
                ffmpeg_bin, "-y",
                "-i", swapped_video,
                "-i", input_video,
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                final_output
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if res.returncode == 0 and os.path.exists(final_output) and os.path.getsize(final_output) > 0:
                return True
        except Exception as e:
            logger.warning(f"libx264 muxing failed ({e}), trying stream copy...")

        # 3. Fallback to stream copy
        try:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i", swapped_video,
                "-i", input_video,
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                final_output
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
            return res.returncode == 0 and os.path.exists(final_output) and os.path.getsize(final_output) > 0
        except Exception as e:
            logger.warning(f"FFmpeg copy muxing failed: {e}")
            return False

    def export_motion_tracking_video(
        self,
        input_path: str,
        output_path: str,
        motion_tracker,
        openpose_black_bg: bool = True,
        progress_callback: Optional[Callable[[int, int, float, float], None]] = None
    ) -> bool:
        """
        Processes every frame of a video file with 33-joint full body motion tracking,
        rendering a motion skeleton video (for MimicMotion / ControlNet OpenPose).
        """
        self._cancelled = False

        if not os.path.isfile(input_path):
            logger.error(f"Input video file not found: {input_path}")
            return False

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error("Failed to open input video.")
            return False

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Extracting full-body motion: {input_path} ({width}x{height} @ {fps:.2f}fps)")

        temp_dir = os.path.dirname(output_path) or "."
        os.makedirs(temp_dir, exist_ok=True)
        temp_video_path = os.path.join(temp_dir, f"_temp_motion_{int(time.time())}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

        if not out_writer.isOpened():
            cap.release()
            return False

        frame_idx = 0
        start_time = time.time()

        try:
            while cap.isOpened() and not self._cancelled:
                ret, frame = cap.read()
                if not ret:
                    break

                lmks, _ = motion_tracker.track_frame(frame)

                if openpose_black_bg:
                    rendered = motion_tracker.generate_openpose_canvas(width, height, lmks)
                else:
                    rendered = motion_tracker.draw_skeleton(frame, lmks)

                out_writer.write(rendered)
                frame_idx += 1

                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    elapsed = time.time() - start_time
                    rolling_fps = frame_idx / max(elapsed, 0.001)
                    remaining_frames = max(0, total_frames - frame_idx)
                    eta = remaining_frames / max(rolling_fps, 0.001)

                    if progress_callback:
                        progress_callback(frame_idx, total_frames, rolling_fps, eta)
        finally:
            cap.release()
            out_writer.release()

        if self._cancelled:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            return False

        # Encode with NVENC or libx264
        self._mux_audio_with_ffmpeg(input_path, temp_video_path, output_path)
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

        logger.info(f"Motion tracking video exported to: {output_path}")
        return True
