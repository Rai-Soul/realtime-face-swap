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

                # Face swap
                swapped, _, _ = self.engine.process_frame(
                    frame,
                    swap_all=swap_all,
                    keep_mouth=keep_mouth,
                    mouth_feather=mouth_feather,
                    face_feather=face_feather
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

        # Attempt to copy / mux audio track from original video using ffmpeg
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
        """Use ffmpeg to mux original audio into the new swapped video."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return False

        try:
            # cmd: ffmpeg -y -i swapped_video -i input_video -c:v copy -c:a aac -map 0:v:0 -map 1:a:0? -shortest final_output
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
            logger.warning(f"FFmpeg audio muxing failed ({e}), falling back to video-only stream.")
            return False
