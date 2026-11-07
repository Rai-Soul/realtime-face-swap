"""
ExportDialog: Modal dialog showing progress when processing and rendering video files to disk.
"""

import os
import time
import subprocess
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QMessageBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from core.video_processor import VideoProcessor


class ExportWorker(QThread):
    progress_updated = pyqtSignal(int, int, float, float)  # frame, total, fps, eta
    finished_success = pyqtSignal(str)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        processor: VideoProcessor,
        input_path: str,
        output_path: str,
        swap_all: bool,
        keep_mouth: bool,
        mouth_feather: int,
        face_feather: int,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True,
        stabilize_face: bool = True,
        enable_3d_morph: bool = False,
        draw_3d_axes: bool = False,
        draw_3d_cube: bool = False,
        enable_enhancer: bool = False,
        enhancer_blend: float = 0.8
    ):
        super().__init__()
        self.processor = processor
        self.input_path = input_path
        self.output_path = output_path
        self.swap_all = swap_all
        self.keep_mouth = keep_mouth
        self.mouth_feather = mouth_feather
        self.face_feather = face_feather
        self.chin_coverage = chin_coverage
        self.face_sharpness = face_sharpness
        self.color_match = color_match
        self.stabilize_face = stabilize_face
        self.enable_3d_morph = enable_3d_morph
        self.draw_3d_axes = draw_3d_axes
        self.draw_3d_cube = draw_3d_cube
        self.enable_enhancer = enable_enhancer
        self.enhancer_blend = enhancer_blend

    def run(self):
        def cb(curr, total, fps, eta):
            self.progress_updated.emit(curr, total, fps, eta)

        success = self.processor.process_video_file(
            input_path=self.input_path,
            output_path=self.output_path,
            swap_all=self.swap_all,
            keep_mouth=self.keep_mouth,
            mouth_feather=self.mouth_feather,
            face_feather=self.face_feather,
            chin_coverage=self.chin_coverage,
            face_sharpness=self.face_sharpness,
            color_match=self.color_match,
            stabilize_face=self.stabilize_face,
            enable_3d_morph=self.enable_3d_morph,
            draw_3d_axes=self.draw_3d_axes,
            draw_3d_cube=self.draw_3d_cube,
            enable_enhancer=self.enable_enhancer,
            enhancer_blend=self.enhancer_blend,
            progress_callback=cb
        )

        if success:
            self.finished_success.emit(self.output_path)
        else:
            self.finished_error.emit("Video export failed or was cancelled.")


class ExportDialog(QDialog):
    def __init__(
        self,
        parent,
        processor: VideoProcessor,
        input_path: str,
        output_path: str,
        swap_all: bool,
        keep_mouth: bool,
        mouth_feather: int,
        face_feather: int,
        chin_coverage: int = 15,
        face_sharpness: float = 0.5,
        color_match: bool = True,
        stabilize_face: bool = True,
        enable_3d_morph: bool = False,
        draw_3d_axes: bool = False,
        draw_3d_cube: bool = False,
        enable_enhancer: bool = False,
        enhancer_blend: float = 0.8
    ):
        super().__init__(parent)
        self.processor = processor
        self.output_path = output_path
        self.setWindowTitle("Exporting 3D Swapped Video" if enable_3d_morph else "Exporting Swapped Video")
        self.setFixedSize(480, 220)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(20, 20, 20, 20)

        self.lbl_title = QLabel(f"Exporting: {os.path.basename(input_path)}")
        self.lbl_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #38BDF8;")
        layout.addWidget(self.lbl_title)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #1F242D;
                border: 1px solid #333a48;
                border-radius: 6px;
                text-align: center;
                height: 22px;
                color: #FFFFFF;
                font-weight: 600;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #38BDF8);
                border-radius: 5px;
            }
        """)
        layout.addWidget(self.progress_bar)

        self.lbl_stats = QLabel("Initializing video pipeline...")
        self.lbl_stats.setStyleSheet("color: #94A3B8; font-size: 12px;")
        layout.addWidget(self.lbl_stats)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_open_folder = QPushButton("Open Output Folder")
        self.btn_open_folder.setVisible(False)
        self.btn_open_folder.clicked.connect(self._open_output_folder)
        btn_layout.addWidget(self.btn_open_folder)

        self.btn_cancel = QPushButton("Cancel Export")
        self.btn_cancel.clicked.connect(self._cancel_export)
        btn_layout.addWidget(self.btn_cancel)

        layout.addLayout(btn_layout)

        # Start worker thread
        self.worker = ExportWorker(
            processor, input_path, output_path,
            swap_all, keep_mouth, mouth_feather, face_feather,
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
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.finished_success.connect(self._on_success)
        self.worker.finished_error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, curr: int, total: int, fps: float, eta: float):
        pct = int((curr / max(1, total)) * 100)
        self.progress_bar.setValue(pct)
        eta_m, eta_s = divmod(int(eta), 60)
        self.lbl_stats.setText(
            f"Frame: {curr}/{total} ({pct}%) • Speed: {fps:.1f} FPS • ETA: {eta_m:02d}:{eta_s:02d}"
        )

    def _on_success(self, out_path: str):
        self.progress_bar.setValue(100)
        self.lbl_stats.setText("✓ Video exported and audio synced successfully!")
        self.lbl_stats.setStyleSheet("color: #10B981; font-weight: 600;")
        self.btn_cancel.setText("Close")
        self.btn_open_folder.setVisible(True)

    def _on_error(self, err_msg: str):
        self.lbl_stats.setText(f"Export stopped: {err_msg}")
        self.lbl_stats.setStyleSheet("color: #EF4444;")
        self.btn_cancel.setText("Close")

    def _cancel_export(self):
        if self.worker.isRunning():
            self.processor.cancel()
            self.lbl_stats.setText("Cancelling export...")
            self.btn_cancel.setEnabled(False)
        else:
            self.accept()

    def _open_output_folder(self):
        folder = os.path.dirname(os.path.abspath(self.output_path))
        if os.name == "nt":
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.run(["open", folder])
        else:
            subprocess.run(["xdg-open", folder])
