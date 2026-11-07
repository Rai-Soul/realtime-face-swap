"""
gui/about_dialog.py
===================
About & Help Modal Dialog for FaceMorph Live.
Provides application architecture specifications, model information,
user guides for all tabs, and quick troubleshooting tips.
"""

import os
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QWidget, QTextBrowser
)
from PyQt6.QtGui import QPixmap, QFont, QIcon
from PyQt6.QtCore import Qt


class AboutHelpDialog(QDialog):
    def __init__(self, parent=None, hardware_info: dict = None):
        super().__init__(parent)
        self.hardware_info = hardware_info or {}
        self.setWindowTitle("About & Help — FaceMorph Live")
        self.setFixedSize(580, 520)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)
        self.setStyleSheet("""
            QDialog {
                background-color: #0F172A;
                color: #F8FAFC;
                font-family: 'Segoe UI', system-ui, sans-serif;
            }
            QTabWidget::pane {
                border: 1px solid #1E293B;
                background-color: #0F172A;
                border-radius: 8px;
            }
            QTabBar::tab {
                background-color: #1E293B;
                color: #94A3B8;
                padding: 8px 18px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background-color: #0284C7;
                color: #FFFFFF;
            }
            QTextBrowser {
                background-color: #090D16;
                color: #CBD5E1;
                border: 1px solid #1E293B;
                border-radius: 6px;
                padding: 12px;
                font-size: 13px;
                line-height: 1.5;
            }
            QPushButton#btn_close_help {
                background-color: #1E293B;
                color: #38BDF8;
                border: 1px solid #0284C7;
                border-radius: 6px;
                padding: 8px 24px;
                font-weight: 600;
            }
            QPushButton#btn_close_help:hover {
                background-color: #0284C7;
                color: #FFFFFF;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(18, 18, 18, 18)

        # Header with Logo & Title
        header_row = QHBoxLayout()
        header_row.setSpacing(14)

        logo_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "assets", "logo.png"
        )
        lbl_logo = QLabel()
        if os.path.exists(logo_path):
            pix = QPixmap(logo_path).scaled(54, 54, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_logo.setPixmap(pix)
            self.setWindowIcon(QIcon(logo_path))
        else:
            lbl_logo.setText("🎭")
            lbl_logo.setStyleSheet("font-size: 38px;")
        header_row.addWidget(lbl_logo)

        title_box = QVBoxLayout()
        lbl_title = QLabel("FaceMorph Live")
        lbl_title.setStyleSheet("font-size: 20px; font-weight: 800; color: #38BDF8;")
        lbl_sub = QLabel("Real-Time Neural Face Swapper & 360° 3D Morph Engine • v2.2")
        lbl_sub.setStyleSheet("font-size: 12px; color: #94A3B8;")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        header_row.addLayout(title_box, 1)

        layout.addLayout(header_row)

        # Tabs: About vs User Guide
        tabs = QTabWidget()

        # Tab 1: About & Specs
        tb_about = QTextBrowser()
        tb_about.setOpenExternalLinks(True)
        gpu_badge = self.hardware_info.get("badge", "CUDA Acceleration Active")
        provider_name = self.hardware_info.get("provider", "CUDAExecutionProvider")

        tb_about.setHtml(f"""
        <h3 style="color: #38BDF8; margin-top:0;">⚡ System & Neural Architecture</h3>
        <p><b>FaceMorph Live</b> is a production-grade real-time AI computer vision suite designed for high-frame-rate facial replacement, 360° perspective morphing, and motion tracking.</p>
        
        <table style="width:100%; border-collapse: collapse; font-size:12px;">
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>Hardware Acceleration:</b></td>
                <td style="padding: 4px 0; color: #34D399;">{gpu_badge} ({provider_name})</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>Neural Swapper:</b></td>
                <td style="padding: 4px 0; color: #F1F5F9;">INSwapper 128 (InsightFace ONNX Engine)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>Face Detection:</b></td>
                <td style="padding: 4px 0; color: #F1F5F9;">RetinaFace Buffalo_L (106 Dense Landmarks)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>3D Morph Engine:</b></td>
                <td style="padding: 4px 0; color: #F1F5F9;">360° Anthropometric 3DMM + solvePnP Pose Solver</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>Motion Tracking:</b></td>
                <td style="padding: 4px 0; color: #F1F5F9;">MediaPipe 33-Joint PoseLandmarker</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 4px 0; color: #94A3B8;"><b>Video Encoder:</b></td>
                <td style="padding: 4px 0; color: #F1F5F9;">Hardware NVENC (h264_nvenc) GPU Passthrough</td>
            </tr>
            <tr>
                <td style="padding: 4px 0; color: #94A3B8;"><b>Repository:</b></td>
                <td style="padding: 4px 0; color: #38BDF8;"><a href="https://github.com/Rai-Soul/realtime-face-swap" style="color: #38BDF8;">Rai-Soul/realtime-face-swap</a></td>
            </tr>
        </table>
        """)
        tabs.addTab(tb_about, "ℹ️ About & System")

        # Tab 2: User Guide
        tb_guide = QTextBrowser()
        tb_guide.setHtml("""
        <h3 style="color: #38BDF8; margin-top:0;">📖 Quick User Guide</h3>

        <h4 style="color: #F1F5F9; margin-bottom: 4px;">1. Loading a Source Face</h4>
        <p style="margin-top:0; color:#94A3B8;">In the left sidebar, click <b>'Browse Source Face...'</b> or select a pre-loaded sample face. A cropped thumbnail will confirm successful loading.</p>

        <h4 style="color: #F1F5F9; margin-bottom: 4px;">2. Tab Modes</h4>
        <ul>
            <li><b>📹 Webcam:</b> Select your camera, pick resolution, and click <b>START LIVE FEED</b>. Real-time swapping broadcasts directly to screen and virtual cam.</li>
            <li><b>🎬 Video File:</b> Browse any MP4/MKV video to preview or click <b>Export Full Swapped Video</b> for GPU hardware-accelerated rendering.</li>
            <li><b>🎭 3D Morph (360°):</b>
                <ul>
                    <li>Click <i>Load Angle Photos...</i> (Front, Left, Right, Tilt Up) or <i>Load 360° Video...</i></li>
                    <li>As the video character turns or tilts their head, the engine automatically routes the matching 3D angle embedding!</li>
                    <li>Toggle 3D coordinate axes (X, Y, Z) and wireframe box to inspect spatial depth.</li>
                </ul>
            </li>
            <li><b>🖼️ Photo / Image:</b> Browse any photo and click <b>Swap Face on Image</b> for instant high-definition photo swapping.</li>
        </ul>

        <h4 style="color: #F1F5F9; margin-bottom: 4px;">3. Instant Restart</h4>
        <p style="margin-top:0; color:#94A3B8;">Click the <b>'🔄 Restart'</b> button on the top-right header at any time to clean GPU memory and reload the app without touching the console.</p>
        """)
        tabs.addTab(tb_guide, "📖 User Guide & Tips")

        layout.addWidget(tabs, 1)

        # Footer Button
        btn_box = QHBoxLayout()
        btn_box.addStretch()
        btn_close = QPushButton("Close")
        btn_close.setObjectName("btn_close_help")
        btn_close.clicked.connect(self.accept)
        btn_box.addWidget(btn_close)
        layout.addLayout(btn_box)
