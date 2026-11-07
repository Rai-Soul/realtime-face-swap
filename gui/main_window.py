"""
MainWindow: The primary GUI application window for FaceMorph Live.
"""

import os
import sys
import subprocess
import time
import platform
import logging
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QCheckBox, QSlider, QTabWidget,
    QFileDialog, QGroupBox, QStatusBar, QMessageBox, QFrame,
    QSplitter, QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QPixmap, QImage, QIcon, QPainter, QColor, QFont

from core.face_engine import FaceEngine
from core.video_processor import VideoProcessor
from core.body_motion_tracker import BodyMotionTracker
from core.hardware import get_hardware_info
from gui.stream_worker import StreamWorker
from gui.export_dialog import ExportDialog
from gui.styles import DARK_THEME_QSS

logger = logging.getLogger("FaceSwap.MainWindow")


class VideoViewport(QLabel):
    """Custom video display label supporting Aspect-Ratio preservation and HUD overlay."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background-color: #0d0f13; border: 1px solid #1f242d; border-radius: 8px;")

        self.current_pixmap = None
        self.hud_stats = {}
        self.view_mode = "swapped"  # 'swapped', 'split', 'original'

    def update_frame(self, orig_qimg: QImage, swapped_qimg: QImage, stats: dict):
        self.hud_stats = stats

        if self.view_mode == "original":
            self.current_pixmap = QPixmap.fromImage(orig_qimg)
        elif self.view_mode == "split":
            # Combine side by side
            w = orig_qimg.width() + swapped_qimg.width()
            h = max(orig_qimg.height(), swapped_qimg.height())
            combined = QImage(w, h, QImage.Format.Format_RGB888)
            combined.fill(Qt.GlobalColor.black)
            painter = QPainter(combined)
            painter.drawImage(0, 0, orig_qimg)
            painter.drawImage(orig_qimg.width(), 0, swapped_qimg)
            painter.end()
            self.current_pixmap = QPixmap.fromImage(combined)
        else:  # 'swapped'
            self.current_pixmap = QPixmap.fromImage(swapped_qimg)

        self.update()

    def clear_view(self):
        self.current_pixmap = None
        self.hud_stats = {}
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.current_pixmap and not self.current_pixmap.isNull():
            # Scale pixmap preserving aspect ratio
            scaled = self.current_pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

            # Draw HUD Overlay at top-left
            self._draw_hud(painter, x + 16, y + 16)
        else:
            # Draw placeholder message
            self._draw_placeholder(painter)

        painter.end()

    def _draw_hud(self, painter: QPainter, x: int, y: int):
        fps = self.hud_stats.get("fps", 0.0)
        lat = self.hud_stats.get("latency_ms", 0.0)
        faces = self.hud_stats.get("faces", 0)
        mode = self.hud_stats.get("mode", "Live")
        res = self.hud_stats.get("resolution", "")

        hud_text = f"🟢 {fps:.1f} FPS  |  ⏱ {lat:.0f} ms  |  👥 {faces} Face{'s' if faces != 1 else ''}  |  📡 Virtual Cam"

        # HUD pill background
        font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(hud_text)
        text_h = metrics.height()

        painter.setBrush(QColor(15, 23, 42, 200))
        painter.setPen(QColor(56, 189, 248, 180))
        painter.drawRoundedRect(x, y, text_w + 24, text_h + 12, 6, 6)

        painter.setPen(QColor(241, 245, 249))
        painter.drawText(x + 12, y + text_h + 2, hud_text)

    def _draw_placeholder(self, painter: QPainter):
        painter.setPen(QColor(148, 163, 184))
        font = QFont("Segoe UI", 14, QFont.Weight.Medium)
        painter.setFont(font)
        text = "Select a source face and click 'START LIVE' or 'PLAY VIDEO'"
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)


class MainWindow(QMainWindow):
    def __init__(self, face_engine: FaceEngine):
        super().__init__()
        self.engine = face_engine
        self.video_processor = VideoProcessor(self.engine)
        self.body_tracker = BodyMotionTracker()
        self.stream_worker = StreamWorker(self.engine)

        self.hardware_info = get_hardware_info()
        self.active_video_path = ""
        self.active_3d_video_path = ""
        self.active_image_path = ""
        self.active_image_mat = None
        self.last_swapped_mat = None

        self.setWindowTitle("FaceMorph Live — Real-Time Face Swapping")
        self.setMinimumSize(1120, 740)
        self.setStyleSheet(DARK_THEME_QSS)

        self._setup_ui()
        self._connect_signals()
        self._load_default_sample()

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(12)

        # 1. Top Header Bar
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 4)
        header.setSpacing(10)

        # Application Logo Image
        logo_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "assets", "logo.png"
        )
        if os.path.exists(logo_path):
            self.setWindowIcon(QIcon(logo_path))
            lbl_icon = QLabel()
            pix = QPixmap(logo_path).scaled(34, 34, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_icon.setPixmap(pix)
            header.addWidget(lbl_icon)

        lbl_logo = QLabel("FaceMorph Live")
        lbl_logo.setObjectName("header_title")
        lbl_sub = QLabel("Real-Time AI Face Swapper & 360° 3D Morph")
        lbl_sub.setStyleSheet("color: #64748B; font-size: 13px; margin-left: 6px;")
        header.addWidget(lbl_logo)
        header.addWidget(lbl_sub)
        header.addStretch()

        # Hardware acceleration badge
        lbl_badge = QLabel(f"⚡ {self.hardware_info['badge']}")
        lbl_badge.setObjectName("badge_gpu")
        header.addWidget(lbl_badge)

        # Quick Restart Button
        self.btn_restart = QPushButton("🔄 Restart")
        self.btn_restart.setToolTip("Quick Restart: Refresh GPU memory and reload application without closing terminal")
        self.btn_restart.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #38bdf8;
                border: 1px solid #0284c7;
                border-radius: 6px;
                padding: 5px 12px;
                font-weight: 600;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #0284c7;
                color: #ffffff;
            }
        """)
        self.btn_restart.clicked.connect(self._on_restart_app_clicked)
        header.addWidget(self.btn_restart)

        # Help / About Button
        self.btn_help = QPushButton("❓ Help")
        self.btn_help.setToolTip("Open User Guide, Neural Architecture Specs, and About Information")
        self.btn_help.setStyleSheet("""
            QPushButton {
                background-color: #1e293b;
                color: #a5b4fc;
                border: 1px solid #6366f1;
                border-radius: 6px;
                padding: 5px 12px;
                font-weight: 600;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #6366f1;
                color: #ffffff;
            }
        """)
        self.btn_help.clicked.connect(self._on_show_help_about_clicked)
        header.addWidget(self.btn_help)

        main_layout.addLayout(header)

        # 2. Main Body: Left Sidebar (Controls) + Right Area (Video Viewport)
        body_splitter = QSplitter(Qt.Orientation.Horizontal)
        body_splitter.setHandleWidth(8)

        # --- LEFT SIDEBAR (Width 360px) ---
        sidebar = QWidget()
        sidebar.setFixedWidth(360)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 8, 0)
        sidebar_layout.setSpacing(12)

        # Group 1: Source Face
        grp_source = QGroupBox("1. Source Face (Identity to Swap)")
        grp_src_layout = QVBoxLayout(grp_source)
        grp_src_layout.setSpacing(10)

        thumb_row = QHBoxLayout()
        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(110, 110)
        self.lbl_thumb.setStyleSheet("background-color: #12151B; border: 2px dashed #333a48; border-radius: 8px;")
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setText("No Face")
        thumb_row.addWidget(self.lbl_thumb)

        src_btn_col = QVBoxLayout()
        self.btn_upload_face = QPushButton("📁 Upload Face(s)...")
        self.btn_upload_face.setToolTip("Upload one or multiple photos to build an averaged multi-photo identity")
        self.btn_upload_face.clicked.connect(self._on_upload_face_clicked)
        src_btn_col.addWidget(self.btn_upload_face)

        self.combo_sample_faces = QComboBox()
        self.combo_sample_faces.addItems(["Pick Face...", "✨ My Custom Uploaded Face", "Sample: Lena", "Sample: Person"])
        self.combo_sample_faces.currentIndexChanged.connect(self._on_sample_face_selected)
        src_btn_col.addWidget(self.combo_sample_faces)

        self.lbl_face_status = QLabel("No face loaded")
        self.lbl_face_status.setStyleSheet("color: #94A3B8; font-size: 11px;")
        src_btn_col.addWidget(self.lbl_face_status)
        thumb_row.addLayout(src_btn_col)
        grp_src_layout.addLayout(thumb_row)
        sidebar_layout.addWidget(grp_source)

        # Group 2: Input Feed Source (Webcam vs Video File)
        grp_feed = QGroupBox("2. Stream Input Source")
        grp_feed_layout = QVBoxLayout(grp_feed)

        self.tab_input = QTabWidget()

        # Tab: Webcam
        tab_cam = QWidget()
        cam_layout = QVBoxLayout(tab_cam)
        cam_layout.setSpacing(8)

        cam_select_row = QHBoxLayout()
        cam_select_row.addWidget(QLabel("Camera:"))
        self.combo_cameras = QComboBox()
        self._populate_cameras()
        cam_select_row.addWidget(self.combo_cameras, 1)

        btn_rescan_cams = QPushButton("🔄")
        btn_rescan_cams.setToolTip("Rescan connected cameras")
        btn_rescan_cams.setFixedWidth(36)
        btn_rescan_cams.clicked.connect(self._populate_cameras)
        cam_select_row.addWidget(btn_rescan_cams)
        cam_layout.addLayout(cam_select_row)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Resolution:"))
        self.combo_resolution = QComboBox()
        self.combo_resolution.addItems(["640 x 480 (Recommended 30+ FPS)", "1280 x 720 (HD)", "1920 x 1080 (FHD)"])
        res_row.addWidget(self.combo_resolution, 1)
        cam_layout.addLayout(res_row)

        self.tab_input.addTab(tab_cam, "📹 Webcam")

        # Tab: Video File
        tab_vid = QWidget()
        vid_layout = QVBoxLayout(tab_vid)
        vid_layout.setSpacing(8)

        vid_btn_row = QHBoxLayout()
        self.btn_select_video = QPushButton("🎬 Browse Video File...")
        self.btn_select_video.clicked.connect(self._on_select_video_clicked)
        vid_btn_row.addWidget(self.btn_select_video)
        vid_layout.addLayout(vid_btn_row)

        self.lbl_video_name = QLabel("No video selected")
        self.lbl_video_name.setStyleSheet("color: #94A3B8; font-size: 11px;")
        vid_layout.addWidget(self.lbl_video_name)

        self.chk_loop_video = QCheckBox("Loop Video Playback")
        self.chk_loop_video.setChecked(True)
        vid_layout.addWidget(self.chk_loop_video)

        self.btn_export_video = QPushButton("💾 Export Full Swapped Video...")
        self.btn_export_video.setStyleSheet("background-color: #1e3a5f; color: #38bdf8; border-color: #0284c7;")
        self.btn_export_video.clicked.connect(self._on_export_video_clicked)
        vid_layout.addWidget(self.btn_export_video)

        self.btn_export_motion = QPushButton("🦴 Export Motion Skeleton (DWPose/OpenPose)...")
        self.btn_export_motion.setStyleSheet("background-color: #312e81; color: #a5b4fc; border-color: #6366f1;")
        self.btn_export_motion.clicked.connect(self._on_export_motion_clicked)
        vid_layout.addWidget(self.btn_export_motion)

        self.tab_input.addTab(tab_vid, "🎬 Video File")

        # Tab: 3D Morph (360° Multi-Angle Face Modeling & Morphing)
        tab_3d = QWidget()
        layout_3d = QVBoxLayout(tab_3d)
        layout_3d.setSpacing(8)

        # 1. 360° Angle Bank
        box_bank = QGroupBox("1. 360° Source Face Bank")
        bank_layout = QVBoxLayout(box_bank)
        bank_layout.setSpacing(6)

        btn_bank_row = QHBoxLayout()
        self.btn_load_angle_photos = QPushButton("📂 Load Angle Photos...")
        self.btn_load_angle_photos.setToolTip("Select photos of your face at different angles (Front, Profiles, Tilt Up)")
        self.btn_load_angle_photos.clicked.connect(self._on_load_angle_photos_clicked)
        btn_bank_row.addWidget(self.btn_load_angle_photos)

        self.btn_load_360_video = QPushButton("🎥 Load 360° Video...")
        self.btn_load_360_video.setToolTip("Select a short 360° video selfie clip turning your head")
        self.btn_load_360_video.clicked.connect(self._on_load_360_video_clicked)
        btn_bank_row.addWidget(self.btn_load_360_video)
        bank_layout.addLayout(btn_bank_row)

        self.lbl_angle_status = QLabel("Bank: Front: ❌ | Left: ❌ | Right: ❌ | Up: ❌")
        self.lbl_angle_status.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: 600;")
        bank_layout.addWidget(self.lbl_angle_status)
        layout_3d.addWidget(box_bank)

        # 2. Target Driving Video
        box_3d_target = QGroupBox("2. Target Driving Video")
        target_3d_layout = QVBoxLayout(box_3d_target)
        target_3d_layout.setSpacing(6)

        btn_target_row = QHBoxLayout()
        self.btn_select_3d_video = QPushButton("🎬 Browse Driving Video...")
        self.btn_select_3d_video.clicked.connect(self._on_select_3d_video_clicked)
        btn_target_row.addWidget(self.btn_select_3d_video)
        target_3d_layout.addLayout(btn_target_row)

        self.lbl_3d_video_name = QLabel("No video selected (uses camera stream)")
        self.lbl_3d_video_name.setStyleSheet("color: #94A3B8; font-size: 11px;")
        target_3d_layout.addWidget(self.lbl_3d_video_name)
        layout_3d.addWidget(box_3d_target)

        # 3. 3D Spatial & Overlay Options
        box_3d_opts = QGroupBox("3. 3D Morph Controls")
        opts_3d_layout = QVBoxLayout(box_3d_opts)
        opts_3d_layout.setSpacing(6)

        self.chk_3d_dynamic_morph = QCheckBox("🔄 Dynamic 3D Angle Morphing")
        self.chk_3d_dynamic_morph.setChecked(True)
        self.chk_3d_dynamic_morph.setToolTip("Smoothly blends source face angles based on target head yaw & pitch.")
        self.chk_3d_dynamic_morph.toggled.connect(self._on_params_changed)
        opts_3d_layout.addWidget(self.chk_3d_dynamic_morph)

        self.chk_3d_draw_axes = QCheckBox("📐 3D Coordinate Axes (X, Y, Z)")
        self.chk_3d_draw_axes.setChecked(True)
        self.chk_3d_draw_axes.setToolTip("Renders 3D coordinate axes (Red=X, Green=Y, Cyan=Z depth) on the face.")
        self.chk_3d_draw_axes.toggled.connect(self._on_params_changed)
        opts_3d_layout.addWidget(self.chk_3d_draw_axes)

        self.chk_3d_draw_cube = QCheckBox("📦 3D Bounding Wireframe Box")
        self.chk_3d_draw_cube.setChecked(False)
        self.chk_3d_draw_cube.setToolTip("Renders a 3D bounding wireframe box showing head orientation.")
        self.chk_3d_draw_cube.toggled.connect(self._on_params_changed)
        opts_3d_layout.addWidget(self.chk_3d_draw_cube)
        layout_3d.addWidget(box_3d_opts)

        # 4. Actions
        self.btn_export_3d_video = QPushButton("💾 Export 3D Morphed Video...")
        self.btn_export_3d_video.setStyleSheet("background-color: #312e81; color: #a5b4fc; border-color: #6366f1; font-weight: 600;")
        self.btn_export_3d_video.clicked.connect(self._on_export_3d_video_clicked)
        layout_3d.addWidget(self.btn_export_3d_video)

        self.tab_input.addTab(tab_3d, "🎭 3D Morph")

        # Tab: Target Photo / Image
        tab_img = QWidget()
        img_layout = QVBoxLayout(tab_img)
        img_layout.setSpacing(8)

        img_btn_row = QHBoxLayout()
        self.btn_select_image = QPushButton("🖼️ Browse Target Photo...")
        self.btn_select_image.clicked.connect(self._on_select_image_clicked)
        img_btn_row.addWidget(self.btn_select_image)
        img_layout.addLayout(img_btn_row)

        self.lbl_image_name = QLabel("No image selected")
        self.lbl_image_name.setStyleSheet("color: #94A3B8; font-size: 11px;")
        img_layout.addWidget(self.lbl_image_name)

        self.btn_swap_image = QPushButton("✨ Swap Face on Image")
        self.btn_swap_image.setStyleSheet("background-color: #065f46; color: #34d399; border-color: #059669; font-weight: 600;")
        self.btn_swap_image.clicked.connect(self._on_swap_image_clicked)
        img_layout.addWidget(self.btn_swap_image)

        self.btn_save_image = QPushButton("💾 Save Swapped Photo...")
        self.btn_save_image.setStyleSheet("background-color: #1e3a5f; color: #38bdf8; border-color: #0284c7;")
        self.btn_save_image.clicked.connect(self._on_save_image_clicked)
        self.btn_save_image.setEnabled(False)
        img_layout.addWidget(self.btn_save_image)

        self.tab_input.addTab(tab_img, "🖼️ Photo / Image")
        self.tab_input.currentChanged.connect(self._on_tab_changed)
        grp_feed_layout.addWidget(self.tab_input)
        sidebar_layout.addWidget(grp_feed)

        # Group 3: Face Swapping Options & Features
        grp_features = QGroupBox("3. Swapping Features & Realism")
        feat_layout = QVBoxLayout(grp_features)
        feat_layout.setSpacing(10)

        # Full-Body Motion Tracking
        self.chk_track_body = QCheckBox("🦴 Full-Body Motion Tracking (33 Joints)")
        self.chk_track_body.setChecked(False)
        self.chk_track_body.setToolTip("Tracks 33 full-body joints and displays cyberpunk skeletal motion tracking on videos and photos.")
        self.chk_track_body.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_track_body)

        # Multi-person toggle
        self.chk_swap_all = QCheckBox("👥 Swap All People (Multi-Person)")
        self.chk_swap_all.setChecked(True)
        self.chk_swap_all.setToolTip("Swaps every face detected in frame simultaneously.")
        self.chk_swap_all.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_swap_all)

        # Keep original mouth toggle
        self.chk_keep_mouth = QCheckBox("👄 Keep Original Mouth (Tongue & Natural Speech)")
        self.chk_keep_mouth.setChecked(False)
        self.chk_keep_mouth.setToolTip("When UNCHECKED: swaps full face including custom face's lips and teeth.\nWhen CHECKED: preserves your real mouth, natural speech, and tongue expressions.")
        self.chk_keep_mouth.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_keep_mouth)

        # Virtual Camera Broadcast toggle
        self.chk_vcam = QCheckBox("📡 Output to Virtual Camera (Discord/Zoom)")
        self.chk_vcam.setChecked(True)
        self.chk_vcam.setToolTip("Broadcasts swapped video to 'OBS Virtual Camera'.\nSelect 'OBS Virtual Camera' in Discord, Zoom, or Google Meet.")
        self.chk_vcam.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_vcam)

        lbl_vcam_hint = QLabel("👉 In Discord / Video Call: select 'OBS Virtual Camera'")
        lbl_vcam_hint.setStyleSheet("color: #38BDF8; font-size: 11px; margin-left: 20px; font-weight: 500;")
        feat_layout.addWidget(lbl_vcam_hint)

        # Anti-Jitter Landmark Stabilizer (Eye-Anchored)
        self.chk_stabilize = QCheckBox("🎯 Anti-Jitter Landmark Stabilizer (Eye-Anchored)")
        self.chk_stabilize.setChecked(True)
        self.chk_stabilize.setToolTip("Anchors face tracking to eye vector and camera motion so touching lips/chin/cheek never twitches or glitches the face.")
        self.chk_stabilize.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_stabilize)

        # Mouth Feather Slider
        mouth_feather_row = QHBoxLayout()
        mouth_feather_row.addWidget(QLabel("Mouth Feather:"))
        self.lbl_mouth_val = QLabel("15 px")
        self.lbl_mouth_val.setStyleSheet("color: #38BDF8; font-weight: 600;")
        mouth_feather_row.addWidget(self.lbl_mouth_val)
        feat_layout.addLayout(mouth_feather_row)

        self.slider_mouth_feather = QSlider(Qt.Orientation.Horizontal)
        self.slider_mouth_feather.setRange(3, 35)
        self.slider_mouth_feather.setValue(15)
        self.slider_mouth_feather.valueChanged.connect(self._on_mouth_slider_changed)
        feat_layout.addWidget(self.slider_mouth_feather)

        # Chin & Jaw Coverage Slider (Superior Chin Matching)
        chin_row = QHBoxLayout()
        chin_row.addWidget(QLabel("📐 Chin & Jaw Coverage:"))
        self.lbl_chin_val = QLabel("+15 px")
        self.lbl_chin_val.setStyleSheet("color: #38BDF8; font-weight: 600;")
        chin_row.addWidget(self.lbl_chin_val)
        feat_layout.addLayout(chin_row)

        self.slider_chin = QSlider(Qt.Orientation.Horizontal)
        self.slider_chin.setRange(0, 30)
        self.slider_chin.setValue(15)
        self.slider_chin.setToolTip("Expands chin coverage downward to completely hide male stubble and jawlines.")
        self.slider_chin.valueChanged.connect(self._on_chin_slider_changed)
        feat_layout.addWidget(self.slider_chin)

        # HD Sharpness Slider
        sharp_row = QHBoxLayout()
        sharp_row.addWidget(QLabel("✨ HD Detail Sharpness:"))
        self.lbl_sharp_val = QLabel("50%")
        self.lbl_sharp_val.setStyleSheet("color: #38BDF8; font-weight: 600;")
        sharp_row.addWidget(self.lbl_sharp_val)
        feat_layout.addLayout(sharp_row)

        self.slider_sharp = QSlider(Qt.Orientation.Horizontal)
        self.slider_sharp.setRange(0, 100)
        self.slider_sharp.setValue(50)
        self.slider_sharp.setToolTip("Enhances eye, eyelash, lip, and skin sharpness.")
        self.slider_sharp.valueChanged.connect(self._on_sharp_slider_changed)
        feat_layout.addWidget(self.slider_sharp)

        # Ambient Color & Lighting Match
        self.chk_color_match = QCheckBox("🎨 Ambient Lighting Match (Room Light)")
        self.chk_color_match.setChecked(True)
        self.chk_color_match.setToolTip("Harmonizes skin tone to match warm, dark, or ambient room lighting.")
        self.chk_color_match.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_color_match)

        # GFPGAN Face Enhancer (Task 3)
        self.chk_enhance = QCheckBox("✨ Enhance face (slower)")
        self.chk_enhance.setChecked(False)
        self.chk_enhance.setToolTip("Runs GFPGAN v1.4 neural restoration to sharpen skin, eyes, and teeth on the swapped face.")
        self.chk_enhance.toggled.connect(self._on_params_changed)
        feat_layout.addWidget(self.chk_enhance)

        enhance_row = QHBoxLayout()
        self.lbl_enhance_blend = QLabel("Enhancer Blend:")
        self.lbl_enhance_blend_val = QLabel("80%")
        self.lbl_enhance_blend_val.setStyleSheet("color: #38BDF8; font-weight: 600;")
        enhance_row.addWidget(self.lbl_enhance_blend)
        enhance_row.addWidget(self.lbl_enhance_blend_val)
        feat_layout.addLayout(enhance_row)

        self.slider_enhance_blend = QSlider(Qt.Orientation.Horizontal)
        self.slider_enhance_blend.setRange(0, 100)
        self.slider_enhance_blend.setValue(80)
        self.slider_enhance_blend.setToolTip("Blend intensity between original swapped face and GFPGAN enhanced face.")
        self.slider_enhance_blend.valueChanged.connect(self._on_enhance_blend_changed)
        feat_layout.addWidget(self.slider_enhance_blend)

        # Performance Mode
        perf_row = QHBoxLayout()
        perf_row.addWidget(QLabel("Speed Mode:"))
        self.combo_perf = QComboBox()
        self.combo_perf.addItems(["⚡ Fast (320px) — 30+ FPS", "⚖️ Balanced (480px)", "💎 High Quality (640px)"])
        self.combo_perf.currentIndexChanged.connect(self._on_perf_mode_changed)
        perf_row.addWidget(self.combo_perf, 1)
        feat_layout.addLayout(perf_row)

        sidebar_layout.addWidget(grp_features)

        # Group 4: Live Controls
        grp_actions = QGroupBox("4. Live Stream Controls")
        act_layout = QVBoxLayout(grp_actions)
        act_layout.setSpacing(8)

        self.btn_live = QPushButton("▶ START LIVE FEED")
        self.btn_live.setObjectName("btn_live_start")
        self.btn_live.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.clicked.connect(self._toggle_live_stream)
        act_layout.addWidget(self.btn_live)

        btn_row = QHBoxLayout()
        self.btn_snapshot = QPushButton("📸 Snapshot")
        self.btn_snapshot.clicked.connect(self._take_snapshot)
        btn_row.addWidget(self.btn_snapshot)
        act_layout.addLayout(btn_row)

        sidebar_layout.addWidget(grp_actions)
        sidebar_layout.addStretch()

        body_splitter.addWidget(sidebar)

        # --- RIGHT AREA (Main Viewport) ---
        viewport_container = QWidget()
        vp_layout = QVBoxLayout(viewport_container)
        vp_layout.setContentsMargins(4, 0, 0, 0)
        vp_layout.setSpacing(8)

        # Viewport toolbar
        tb_layout = QHBoxLayout()
        tb_layout.addWidget(QLabel("View Mode:"))

        self.combo_view_mode = QComboBox()
        self.combo_view_mode.addItems(["🎭 Swapped Face (Hero View)", "🌓 Side-by-Side (Split)", "📷 Original Raw Feed"])
        self.combo_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        tb_layout.addWidget(self.combo_view_mode)
        tb_layout.addStretch()

        vp_layout.addLayout(tb_layout)

        # The actual Video Viewport
        self.viewport = VideoViewport()
        vp_layout.addWidget(self.viewport, 1)

        body_splitter.addWidget(viewport_container)
        body_splitter.setStretchFactor(1, 4)

        main_layout.addWidget(body_splitter, 1)

        # 3. Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        if getattr(self.engine, "is_tensorrt", False):
            cache_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "trt_cache"
            )
            if not os.path.exists(cache_dir) or not os.listdir(cache_dir):
                self.status_bar.showMessage("Building TensorRT engine (first run only)…")
            else:
                self.status_bar.showMessage("⚡ TensorRT FP16 Engine Active with Cache.")
        else:
            self.status_bar.showMessage("Ready. Load a source face image and hit 'START LIVE FEED'.")

    def _connect_signals(self):
        self.stream_worker.frame_ready.connect(self._on_frame_ready)
        self.stream_worker.stream_started.connect(self._on_stream_started)
        self.stream_worker.stream_stopped.connect(self._on_stream_stopped)
        self.stream_worker.error_occurred.connect(self._on_stream_error)

    def _populate_cameras(self):
        """Scan available camera indices."""
        self.combo_cameras.clear()
        available = []
        for idx in range(3):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(idx)
                cap.release()

        if available:
            for idx in available:
                label = f"Camera {idx}"
                if idx == 0:
                    label += " (Camo / Phone Webcam)"
                self.combo_cameras.addItem(label, idx)
        else:
            self.combo_cameras.addItem("Camera 0 (Camo / Default)", 0)
            self.combo_cameras.addItem("Camera 1", 1)

    def _load_default_sample(self):
        """Auto-load custom face if available, otherwise sample face."""
        samples_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples"
        )
        custom_path = os.path.join(samples_dir, "custom_face.png")
        if os.path.exists(custom_path):
            self._load_face_from_path(custom_path)
            self.combo_sample_faces.setCurrentIndex(1)
        else:
            sample_path = os.path.join(samples_dir, "person1.jpg")
            if os.path.exists(sample_path):
                self._load_face_from_path(sample_path)

    def _on_upload_face_clicked(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Face Image(s)", "",
            "Image Files (*.jpg *.jpeg *.png *.webp *.bmp)"
        )
        if paths:
            if len(paths) == 1:
                self._load_face_from_path(paths[0])
            else:
                self._load_faces_from_paths(paths)

    def _load_faces_from_paths(self, paths: list):
        self.lbl_face_status.setText(f"Analyzing {len(paths)} photos...")
        self.lbl_face_status.setStyleSheet("color: #E2E8F0;")
        ok, count, thumb, msg = self.engine.load_source_faces(paths)
        if ok and thumb is not None:
            rgb_thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_thumb.shape
            qimg = QImage(rgb_thumb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(110, 110, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.lbl_thumb.setPixmap(pix)
            self.lbl_face_status.setText(f"✓ {msg}")
            self.lbl_face_status.setStyleSheet("color: #10B981; font-weight: 600;")
            self.status_bar.showMessage(f"Identity built from {count} photos")
        else:
            self.lbl_face_status.setText(f"❌ {msg}")
            self.lbl_face_status.setStyleSheet("color: #EF4444;")
            QMessageBox.warning(self, "Face Detection Failed", msg)

    def _on_sample_face_selected(self, index: int):
        if index <= 0:
            return
        samples_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
        if index == 1:
            p = os.path.join(samples_dir, "custom_face.png")
        elif index == 2:
            p = os.path.join(samples_dir, "person2.jpg")
        else:
            p = os.path.join(samples_dir, "person1.jpg")

        if os.path.exists(p):
            self._load_face_from_path(p)

    def _load_face_from_path(self, path: str):
        self.lbl_face_status.setText("Analyzing face...")
        self.lbl_face_status.setStyleSheet("color: #E2E8F0;")
        ok, count, thumb, msg = self.engine.load_source_face(path)
        if ok and thumb is not None:
            # Display thumbnail
            rgb_thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_thumb.shape
            qimg = QImage(rgb_thumb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(110, 110, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.lbl_thumb.setPixmap(pix)
            self.lbl_face_status.setText(f"✓ {msg}")
            self.lbl_face_status.setStyleSheet("color: #10B981; font-weight: 600;")
            self.status_bar.showMessage(f"Source face loaded: {os.path.basename(path)}")
        else:
            self.lbl_face_status.setText(f"❌ {msg}")
            self.lbl_face_status.setStyleSheet("color: #EF4444;")
            QMessageBox.warning(self, "Face Detection Failed", msg)

    def _on_select_video_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "",
            "Video Files (*.mp4 *.mkv *.avi *.mov *.webm)"
        )
        if path:
            self.active_video_path = path
            self.lbl_video_name.setText(os.path.basename(path))
            self.status_bar.showMessage(f"Video selected: {path}")

    def _on_mouth_slider_changed(self, val: int):
        self.lbl_mouth_val.setText(f"{val} px")
        self._on_params_changed()

    def _on_chin_slider_changed(self, val: int):
        self.lbl_chin_val.setText(f"+{val} px")
        self._on_params_changed()

    def _on_sharp_slider_changed(self, val: int):
        self.lbl_sharp_val.setText(f"{val}%")
        self._on_params_changed()

    def _on_enhance_blend_changed(self, value: int):
        if hasattr(self, "lbl_enhance_blend_val"):
            self.lbl_enhance_blend_val.setText(f"{value}%")
        self._on_params_changed()

    def _on_params_changed(self):
        swap_all = self.chk_swap_all.isChecked()
        keep_mouth = self.chk_keep_mouth.isChecked()
        mouth_feather = self.slider_mouth_feather.value()
        chin_cov = getattr(self, "slider_chin", None) and self.slider_chin.value() or 15
        sharp = getattr(self, "slider_sharp", None) and (self.slider_sharp.value() / 100.0) or 0.5
        c_match = getattr(self, "chk_color_match", None) is not None and self.chk_color_match.isChecked()
        broadcast_vcam = getattr(self, "chk_vcam", None) is not None and self.chk_vcam.isChecked()
        stabilize_face = getattr(self, "chk_stabilize", None) is not None and self.chk_stabilize.isChecked()
        track_body = getattr(self, "chk_track_body", None) is not None and self.chk_track_body.isChecked()
        enable_3d = (hasattr(self, "tab_input") and self.tab_input.currentIndex() == 2 and hasattr(self, "chk_3d_dynamic_morph") and self.chk_3d_dynamic_morph.isChecked())
        draw_axes = (hasattr(self, "chk_3d_draw_axes") and self.chk_3d_draw_axes.isChecked())
        draw_cube = (hasattr(self, "chk_3d_draw_cube") and self.chk_3d_draw_cube.isChecked())
        enable_enh = getattr(self, "chk_enhance", None) is not None and self.chk_enhance.isChecked()
        enh_blend = getattr(self, "slider_enhance_blend", None) and (self.slider_enhance_blend.value() / 100.0) or 0.8

        self.stream_worker.update_params(
            swap_all=swap_all,
            keep_mouth=keep_mouth,
            mouth_feather=mouth_feather,
            face_feather=10,
            chin_coverage=chin_cov,
            face_sharpness=sharp,
            color_match=c_match,
            broadcast_vcam=broadcast_vcam,
            stabilize_face=stabilize_face,
            track_body=track_body,
            enable_3d_morph=enable_3d,
            draw_3d_axes=draw_axes,
            draw_3d_cube=draw_cube,
            enable_enhancer=enable_enh,
            enhancer_blend=enh_blend
        )

        # If currently viewing Image Swap tab and an image is loaded, re-render immediately
        if hasattr(self, "tab_input") and self.tab_input.currentIndex() == 3 and getattr(self, "active_image_mat", None) is not None:
            self._swap_current_image()

    def _on_perf_mode_changed(self, index: int):
        presets = [(320, 320), (480, 480), (640, 640)]
        self.engine.set_det_size(presets[index])
        self.status_bar.showMessage(f"Performance det_size set to {presets[index]}")

    def _on_view_mode_changed(self, index: int):
        modes = ["swapped", "split", "original"]
        self.viewport.view_mode = modes[index]
        # If in photo tab, refresh viewport immediately
        if hasattr(self, "tab_input") and self.tab_input.currentIndex() == 3 and getattr(self, "active_image_mat", None) is not None and getattr(self, "last_swapped_mat", None) is not None:
            from gui.stream_worker import cv_mat_to_qimage
            orig_qimg = cv_mat_to_qimage(self.active_image_mat)
            swapped_qimg = cv_mat_to_qimage(self.last_swapped_mat)
            self.viewport.update_frame(orig_qimg, swapped_qimg, self.viewport.hud_stats)

    def _on_tab_changed(self, index: int):
        if index == 0:  # Webcam
            if not self.stream_worker.isRunning():
                self.btn_live.setText("▶ START LIVE FEED")
                self.btn_live.setObjectName("btn_live_start")
                self.btn_live.setStyle(self.btn_live.style())
            self.status_bar.showMessage("Webcam mode: Select camera and hit START LIVE FEED.")
        elif index == 1:  # Video File
            if not self.stream_worker.isRunning():
                self.btn_live.setText("▶ PLAY VIDEO STREAM")
                self.btn_live.setObjectName("btn_live_start")
                self.btn_live.setStyle(self.btn_live.style())
            self.status_bar.showMessage("Video file mode: Browse a video file to play or export.")
        elif index == 2:  # 3D Morph
            if not self.stream_worker.isRunning():
                self.btn_live.setText("▶ PLAY 3D MORPH STREAM")
                self.btn_live.setObjectName("btn_live_start")
                self.btn_live.setStyle(self.btn_live.style())
            self.status_bar.showMessage("3D Morph mode: 360° multi-angle face modeling and perspective-guided morphing.")
        elif index == 3:  # Photo / Image
            if self.stream_worker.isRunning():
                self._stop_stream()
            self.btn_live.setText("✨ SWAP PHOTO NOW")
            self.btn_live.setObjectName("btn_live_start")
            self.btn_live.setStyle(self.btn_live.style())
            self.status_bar.showMessage("Photo mode: Browse a target photo and hit 'Swap Face on Image'.")
            if getattr(self, "active_image_mat", None) is not None:
                self._swap_current_image()

    def _toggle_live_stream(self):
        if self.tab_input.currentIndex() == 3:
            self._swap_current_image()
            return

        if self.stream_worker.isRunning():
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        if not self.engine.has_source_face() and not self.engine.morph_3d.angle_bank:
            QMessageBox.warning(
                self, "No Source Face",
                "Please upload a source face picture or load 3D angle photos first before starting the live stream."
            )
            return

        tab_idx = self.tab_input.currentIndex()
        chin_cov = getattr(self, "slider_chin", None) and self.slider_chin.value() or 15
        sharp = getattr(self, "slider_sharp", None) and (self.slider_sharp.value() / 100.0) or 0.5
        c_match = getattr(self, "chk_color_match", None) is not None and self.chk_color_match.isChecked()
        stabilize_face = getattr(self, "chk_stabilize", None) is not None and self.chk_stabilize.isChecked()
        track_body = getattr(self, "chk_track_body", None) is not None and self.chk_track_body.isChecked()

        enable_3d = (tab_idx == 2 and getattr(self, "chk_3d_dynamic_morph", None) is not None and self.chk_3d_dynamic_morph.isChecked())
        draw_axes = getattr(self, "chk_3d_draw_axes", None) is not None and self.chk_3d_draw_axes.isChecked()
        draw_cube = getattr(self, "chk_3d_draw_cube", None) is not None and self.chk_3d_draw_cube.isChecked()
        enable_enh = getattr(self, "chk_enhance", None) is not None and self.chk_enhance.isChecked()
        enh_blend = getattr(self, "slider_enhance_blend", None) and (self.slider_enhance_blend.value() / 100.0) or 0.8

        if tab_idx == 0:  # Webcam
            cam_idx = self.combo_cameras.currentData()
            if cam_idx is None:
                cam_idx = 0

            res_idx = self.combo_resolution.currentIndex()
            resolutions = [(640, 480), (1280, 720), (1920, 1080)]
            res = resolutions[res_idx]

            self.stream_worker.configure(
                mode="webcam",
                camera_index=cam_idx,
                resolution=res,
                swap_all=self.chk_swap_all.isChecked(),
                keep_mouth=self.chk_keep_mouth.isChecked(),
                mouth_feather=self.slider_mouth_feather.value(),
                chin_coverage=chin_cov,
                face_sharpness=sharp,
                color_match=c_match,
                broadcast_vcam=self.chk_vcam.isChecked(),
                stabilize_face=stabilize_face,
                track_body=track_body,
                body_tracker=self.body_tracker,
                enable_3d_morph=False,
                draw_3d_axes=False,
                draw_3d_cube=False,
                enable_enhancer=enable_enh,
                enhancer_blend=enh_blend
            )
        elif tab_idx == 1:  # Video File
            if not self.active_video_path or not os.path.exists(self.active_video_path):
                sample_vid = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "samples", "sample_video.mp4"
                )
                if os.path.exists(sample_vid):
                    self.active_video_path = sample_vid
                    self.lbl_video_name.setText("sample_video.mp4")
                else:
                    QMessageBox.warning(self, "No Video File", "Please select a video file first.")
                    return

            self.stream_worker.configure(
                mode="video",
                video_path=self.active_video_path,
                loop_video=self.chk_loop_video.isChecked(),
                swap_all=self.chk_swap_all.isChecked(),
                keep_mouth=self.chk_keep_mouth.isChecked(),
                mouth_feather=self.slider_mouth_feather.value(),
                chin_coverage=chin_cov,
                face_sharpness=sharp,
                color_match=c_match,
                broadcast_vcam=self.chk_vcam.isChecked(),
                stabilize_face=stabilize_face,
                track_body=track_body,
                body_tracker=self.body_tracker,
                enable_3d_morph=False,
                draw_3d_axes=False,
                draw_3d_cube=False,
                enable_enhancer=enable_enh,
                enhancer_blend=enh_blend
            )
        elif tab_idx == 2:  # 3D Morph Tab
            target_vid = self.active_3d_video_path or self.active_video_path
            if target_vid and os.path.exists(target_vid):
                self.stream_worker.configure(
                    mode="video",
                    video_path=target_vid,
                    loop_video=True,
                    swap_all=self.chk_swap_all.isChecked(),
                    keep_mouth=self.chk_keep_mouth.isChecked(),
                    mouth_feather=self.slider_mouth_feather.value(),
                    chin_coverage=chin_cov,
                    face_sharpness=sharp,
                    color_match=c_match,
                    broadcast_vcam=self.chk_vcam.isChecked(),
                    stabilize_face=stabilize_face,
                    track_body=track_body,
                    body_tracker=self.body_tracker,
                    enable_3d_morph=enable_3d,
                    draw_3d_axes=draw_axes,
                    draw_3d_cube=draw_cube,
                    enable_enhancer=enable_enh,
                    enhancer_blend=enh_blend
                )
            else:
                # Live webcam with 3D Morph
                cam_idx = self.combo_cameras.currentData() or 0
                res = (640, 480)
                self.stream_worker.configure(
                    mode="webcam",
                    camera_index=cam_idx,
                    resolution=res,
                    swap_all=self.chk_swap_all.isChecked(),
                    keep_mouth=self.chk_keep_mouth.isChecked(),
                    mouth_feather=self.slider_mouth_feather.value(),
                    chin_coverage=chin_cov,
                    face_sharpness=sharp,
                    color_match=c_match,
                    broadcast_vcam=self.chk_vcam.isChecked(),
                    stabilize_face=stabilize_face,
                    track_body=track_body,
                    body_tracker=self.body_tracker,
                    enable_3d_morph=enable_3d,
                    draw_3d_axes=draw_axes,
                    draw_3d_cube=draw_cube,
                    enable_enhancer=enable_enh,
                    enhancer_blend=enh_blend
                )

        self.btn_live.setText("⏹ STOP STREAM")
        self.btn_live.setObjectName("btn_live_stop")
        self.btn_live.setStyle(self.btn_live.style())
        self.status_bar.showMessage("Starting 3D stream..." if tab_idx == 2 else "Starting stream...")
        self.stream_worker.start()

    def _stop_stream(self):
        self.btn_live.setText("⏳ Stopping...")
        self.btn_live.setEnabled(False)
        self.stream_worker.stop()

    def _on_stream_started(self, info: dict):
        self.status_bar.showMessage(f"Stream active: {info.get('width')}x{info.get('height')}")

    def _on_stream_stopped(self):
        self.btn_live.setText("▶ START LIVE FEED")
        self.btn_live.setObjectName("btn_live_start")
        self.btn_live.setStyle(self.btn_live.style())
        self.btn_live.setEnabled(True)
        self.viewport.clear_view()
        self.status_bar.showMessage("Stream stopped.")

    def _on_stream_error(self, err_msg: str):
        QMessageBox.critical(self, "Stream Error", err_msg)
        self._on_stream_stopped()

    def _on_frame_ready(self, orig_qimg: QImage, swapped_qimg: QImage, stats: dict):
        self.viewport.update_frame(orig_qimg, swapped_qimg, stats)

    def _take_snapshot(self):
        if self.viewport.current_pixmap and not self.viewport.current_pixmap.isNull():
            shots_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
            os.makedirs(shots_dir, exist_ok=True)
            filename = f"faceswap_{time.strftime('%Y%m%d_%H%M%S')}.png"
            full_path = os.path.join(shots_dir, filename)
            self.viewport.current_pixmap.save(full_path, "PNG")
            self.status_bar.showMessage(f"✓ Snapshot saved: {filename}")
        else:
            self.status_bar.showMessage("No active frame to snapshot.")

    def _on_select_image_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Target Photo", "",
            "Image Files (*.jpg *.jpeg *.png *.webp *.bmp)"
        )
        if path:
            self.active_image_path = path
            self.lbl_image_name.setText(os.path.basename(path))
            mat = cv2.imread(path)
            if mat is None:
                QMessageBox.warning(self, "Invalid Image", "Could not load image file.")
                return
            self.active_image_mat = mat
            self.status_bar.showMessage(f"Loaded target image: {os.path.basename(path)}")
            self._swap_current_image()

    def _on_swap_image_clicked(self):
        self._swap_current_image()

    def _swap_current_image(self):
        if not self.engine.has_source_face():
            QMessageBox.warning(
                self, "No Source Face",
                "Please upload a source face picture first before swapping."
            )
            return

        if self.active_image_mat is None:
            # Check if sample image exists
            sample_img = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "samples", "person1.jpg"
            )
            if os.path.exists(sample_img):
                self.active_image_path = sample_img
                self.lbl_image_name.setText("person1.jpg (Sample)")
                self.active_image_mat = cv2.imread(sample_img)
            else:
                QMessageBox.warning(self, "No Image Selected", "Please select a target photo first.")
                return

        # Gather settings
        swap_all = self.chk_swap_all.isChecked()
        keep_mouth = self.chk_keep_mouth.isChecked()
        mouth_feather = self.slider_mouth_feather.value()
        chin_cov = self.slider_chin.value() if hasattr(self, "slider_chin") else 15
        sharp = (self.slider_sharp.value() / 100.0) if hasattr(self, "slider_sharp") else 0.5
        c_match = self.chk_color_match.isChecked() if hasattr(self, "chk_color_match") else True

        # Process frame using the engine
        enable_enh = getattr(self, "chk_enhance", None) is not None and self.chk_enhance.isChecked()
        enh_blend = getattr(self, "slider_enhance_blend", None) and (self.slider_enhance_blend.value() / 100.0) or 0.8

        swapped, n_faces, lat = self.engine.process_frame(
            self.active_image_mat.copy(),
            swap_all=swap_all,
            keep_mouth=keep_mouth,
            mouth_feather=mouth_feather,
            face_feather=10,
            chin_coverage=chin_cov,
            face_sharpness=sharp,
            color_match=c_match,
            stabilize_face=False,
            enable_enhancer=enable_enh,
            enhancer_blend=enh_blend
        )

        # Full-Body Motion Tracking Skeleton Overlay
        if getattr(self, "chk_track_body", None) is not None and self.chk_track_body.isChecked():
            lmks, _ = self.body_tracker.track_frame(swapped)
            if lmks:
                swapped = self.body_tracker.draw_skeleton(swapped, lmks)

        self.last_swapped_mat = swapped.copy()
        self.btn_save_image.setEnabled(True)

        from gui.stream_worker import cv_mat_to_qimage
        orig_qimg = cv_mat_to_qimage(self.active_image_mat)
        swapped_qimg = cv_mat_to_qimage(swapped)

        stats = {
            "fps": 1000.0 / max(1.0, lat),
            "latency_ms": lat,
            "faces": n_faces,
            "mode": "Image",
            "resolution": f"{swapped.shape[1]}x{swapped.shape[0]}"
        }

        self.viewport.update_frame(orig_qimg, swapped_qimg, stats)
        self.status_bar.showMessage(f"✓ Photo swapped: {n_faces} face(s) processed in {lat:.0f} ms.")

    def _on_save_image_clicked(self):
        if self.last_swapped_mat is None:
            QMessageBox.warning(self, "No Swapped Image", "Please swap a photo first before saving.")
            return

        default_name = "swapped_photo.png"
        if self.active_image_path:
            base = os.path.splitext(os.path.basename(self.active_image_path))[0]
            default_name = f"swapped_{base}.png"

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Swapped Photo", default_name,
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;WebP Image (*.webp)"
        )
        if path:
            cv2.imwrite(path, self.last_swapped_mat)
            self.status_bar.showMessage(f"✓ Swapped photo saved to: {path}")
            QMessageBox.information(self, "Saved", f"Swapped image saved successfully to:\n{path}")

    def _on_export_video_clicked(self):
        if not self.engine.has_source_face():
            QMessageBox.warning(self, "No Source Face", "Please load a source face image first.")
            return

        if not self.active_video_path or not os.path.isfile(self.active_video_path):
            QMessageBox.warning(self, "No Video File", "Please select a valid input video file first.")
            return

        # Choose destination
        default_out = os.path.join(
            os.path.dirname(self.active_video_path),
            f"swapped_{os.path.basename(self.active_video_path)}"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Swapped Video", default_out,
            "MP4 Video (*.mp4)"
        )
        if not out_path:
            return

        # Pause live stream if currently running
        if self.stream_worker.isRunning():
            self._stop_stream()

        chin_cov = getattr(self, "slider_chin", None) and self.slider_chin.value() or 15
        sharp = getattr(self, "slider_sharp", None) and (self.slider_sharp.value() / 100.0) or 0.5
        c_match = getattr(self, "chk_color_match", None) is not None and self.chk_color_match.isChecked()
        stabilize = getattr(self, "chk_stabilize", None) is not None and self.chk_stabilize.isChecked()
        enable_enh = getattr(self, "chk_enhance", None) is not None and self.chk_enhance.isChecked()
        enh_blend = getattr(self, "slider_enhance_blend", None) and (self.slider_enhance_blend.value() / 100.0) or 0.8

        dialog = ExportDialog(
            parent=self,
            processor=self.video_processor,
            input_path=self.active_video_path,
            output_path=out_path,
            swap_all=self.chk_swap_all.isChecked(),
            keep_mouth=self.chk_keep_mouth.isChecked(),
            mouth_feather=self.slider_mouth_feather.value(),
            face_feather=10,
            chin_coverage=chin_cov,
            face_sharpness=sharp,
            color_match=c_match,
            stabilize_face=stabilize,
            enable_enhancer=enable_enh,
            enhancer_blend=enh_blend
        )
        dialog.exec()

    def _on_export_motion_clicked(self):
        if not self.active_video_path or not os.path.isfile(self.active_video_path):
            sample_vid = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "samples", "sample_video.mp4"
            )
            if os.path.exists(sample_vid):
                self.active_video_path = sample_vid
                self.lbl_video_name.setText("sample_video.mp4")
            else:
                QMessageBox.warning(self, "No Video File", "Please select a valid video file first.")
                return

        default_out = os.path.join(
            os.path.dirname(self.active_video_path),
            f"motion_skeleton_{os.path.basename(self.active_video_path)}"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Motion Skeleton Video (DWPose/OpenPose)", default_out,
            "MP4 Video (*.mp4)"
        )
        if not out_path:
            return

        if self.stream_worker.isRunning():
            self._stop_stream()

        self.status_bar.showMessage("Extracting 33-joint full-body motion sequence...")
        QMessageBox.information(
            self, "Extracting Motion",
            "Full-body motion tracking is starting!\n\n"
            "This will extract 33 skeletal joints across every frame of your video "
            "and render an OpenPose/DWPose motion video ready for AI body-swapping diffusion models."
        )

        def cb(curr, total, fps, eta):
            pct = int((curr / max(1, total)) * 100)
            self.status_bar.showMessage(f"Tracking motion: {pct}% ({curr}/{total} frames) @ {fps:.1f} FPS, ETA: {eta:.0f}s")

        ok = self.video_processor.export_motion_tracking_video(
            input_path=self.active_video_path,
            output_path=out_path,
            motion_tracker=self.body_tracker,
            openpose_black_bg=True,
            progress_callback=cb
        )

        if ok:
            self.status_bar.showMessage(f"✓ Motion tracking video exported: {os.path.basename(out_path)}")
            QMessageBox.information(self, "Export Complete", f"Motion skeleton video exported successfully to:\n{out_path}")
        else:
            self.status_bar.showMessage("❌ Motion export failed or was cancelled.")
            QMessageBox.critical(self, "Export Failed", "Could not export motion tracking video.")

    # --- 3D Morph Tab Handlers ---

    def _on_load_angle_photos_clicked(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select 3D Source Face Angle Photos", "",
            "Image Files (*.jpg *.jpeg *.png *.webp);;All Files (*)"
        )
        if not files:
            return

        loaded_count = 0
        for fpath in files:
            ok, msg, entry = self.engine.morph_3d.add_source_face(fpath)
            if ok:
                loaded_count += 1
                # If primary source face is empty, set it
                if self.engine.source_face is None:
                    self.engine.source_face = entry.face_obj
                    self.engine.source_thumbnail = entry.thumbnail
                    self._update_source_face_ui(entry.thumbnail, f"3D Bank Face ({entry.label})")

        self._update_3d_bank_status_label()
        self.status_bar.showMessage(f"Loaded {loaded_count} angle(s) into 360° Source Face Bank.")
        QMessageBox.information(
            self, "3D Angle Bank Updated",
            f"Successfully registered {loaded_count} face angle(s) into the 3D Face Bank!"
        )

    def _on_load_360_video_clicked(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select 360° Selfie Video Clip", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if not fpath:
            return

        self.status_bar.showMessage("Sampling 360° video for key angles...")
        count = self.engine.morph_3d.load_bank_from_video(fpath, max_frames=120)

        if count > 0 and self.engine.source_face is None and self.engine.morph_3d.angle_bank:
            first_entry = self.engine.morph_3d.angle_bank[0]
            self.engine.source_face = first_entry.face_obj
            self.engine.source_thumbnail = first_entry.thumbnail
            self._update_source_face_ui(first_entry.thumbnail, "3D Bank Primary Face")

        self._update_3d_bank_status_label()
        self.status_bar.showMessage(f"Extracted {count} key 3D angle(s) from selfie video.")
        QMessageBox.information(
            self, "360° Video Processed",
            f"Extracted {count} key 3D angles (Front, Left, Right, Tilt Up) from your video!"
        )

    def _on_select_3d_video_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Driving Video for 3D Morph", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if not path:
            return

        self.active_3d_video_path = path
        self.lbl_3d_video_name.setText(os.path.basename(path))
        self.status_bar.showMessage(f"Selected driving video: {os.path.basename(path)}")

    def _on_export_3d_video_clicked(self):
        if not self.engine.has_source_face() and not self.engine.morph_3d.angle_bank:
            QMessageBox.warning(self, "No Source Face", "Please load source angle photo(s) first.")
            return

        target_vid = self.active_3d_video_path or self.active_video_path
        if not target_vid or not os.path.isfile(target_vid):
            sample_vid = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "samples", "sample_video.mp4"
            )
            if os.path.exists(sample_vid):
                target_vid = sample_vid
            else:
                QMessageBox.warning(self, "No Video File", "Please select a driving video for 3D Morph first.")
                return

        default_out = os.path.join(
            os.path.dirname(target_vid),
            f"3d_morphed_{os.path.basename(target_vid)}"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save 3D Morphed Video", default_out,
            "MP4 Video (*.mp4)"
        )
        if not out_path:
            return

        if self.stream_worker.isRunning():
            self._stop_stream()

        chin_cov = getattr(self, "slider_chin", None) and self.slider_chin.value() or 15
        sharp = getattr(self, "slider_sharp", None) and (self.slider_sharp.value() / 100.0) or 0.5
        c_match = getattr(self, "chk_color_match", None) is not None and self.chk_color_match.isChecked()
        stabilize = getattr(self, "chk_stabilize", None) is not None and self.chk_stabilize.isChecked()

        dialog = ExportDialog(
            parent=self,
            processor=self.video_processor,
            input_path=target_vid,
            output_path=out_path,
            swap_all=self.chk_swap_all.isChecked(),
            keep_mouth=self.chk_keep_mouth.isChecked(),
            mouth_feather=self.slider_mouth_feather.value(),
            face_feather=10,
            chin_coverage=chin_cov,
            face_sharpness=sharp,
            color_match=c_match,
            stabilize_face=stabilize,
            enable_3d_morph=self.chk_3d_dynamic_morph.isChecked(),
            draw_3d_axes=self.chk_3d_draw_axes.isChecked(),
            draw_3d_cube=self.chk_3d_draw_cube.isChecked()
        )
        dialog.exec()

    def _update_3d_bank_status_label(self):
        summary = self.engine.morph_3d.get_coverage_summary()
        f_icon = "✅" if summary["Frontal"] else "❌"
        l_icon = "✅" if summary["Left Profile"] else "❌"
        r_icon = "✅" if summary["Right Profile"] else "❌"
        u_icon = "✅" if summary["Tilt Up"] else "❌"
        total = summary["Total"]

        self.lbl_angle_status.setText(
            f"Bank: Front: {f_icon} | Left: {l_icon} | Right: {r_icon} | Up: {u_icon} ({total} angle{'s' if total != 1 else ''})"
        )

    def _on_restart_app_clicked(self):
        """Cleanly restart the FaceMorph Live application."""
        reply = QMessageBox.question(
            self, "Restart FaceMorph Live",
            "Are you sure you want to restart FaceMorph Live?\n\nThis will refresh GPU memory, reload code updates, and restart cleanly.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Stop background streaming worker
        if self.stream_worker.isRunning():
            self.stream_worker.stop()
            self.stream_worker.wait(1000)

        # Launch fresh instance
        python_exe = sys.executable
        main_py = os.path.abspath(sys.argv[0])
        subprocess.Popen([python_exe, main_py], cwd=os.path.dirname(main_py))

        # Exit current instance
        from PyQt6.QtWidgets import QApplication
        QApplication.quit()

    def _on_show_help_about_clicked(self):
        """Display the About & Help modal dialog."""
        from gui.about_dialog import AboutHelpDialog
        dialog = AboutHelpDialog(parent=self, hardware_info=self.hardware_info)
        dialog.exec()

    def closeEvent(self, event):
        """Clean shutdown of background threads."""
        if self.stream_worker.isRunning():
            self.stream_worker.stop()
        event.accept()
