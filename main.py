"""
FaceMorph Live — Main Application Entry Point
"""

import os
import sys
import logging

# Ensure project root is in Python sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Setup CUDA DLL paths before any other imports
from core.hardware import setup_cuda_dlls
setup_cuda_dlls()

from PyQt6.QtWidgets import QApplication, QSplashScreen
from PyQt6.QtGui import QPixmap, QColor, QPainter, QFont
from PyQt6.QtCore import Qt

from core.face_engine import FaceEngine
from gui.main_window import MainWindow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("FaceSwap.App")


def create_splash_pixmap() -> QPixmap:
    """Create a sleek programmatic splash screen."""
    pix = QPixmap(420, 240)
    pix.fill(QColor("#111317"))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Border
    painter.setPen(QColor("#282E3A"))
    painter.drawRoundedRect(1, 1, 418, 238, 8, 8)

    # Title
    painter.setPen(QColor("#38BDF8"))
    painter.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
    painter.drawText(24, 70, "🎭 FaceMorph Live")

    # Subtitle
    painter.setPen(QColor("#94A3B8"))
    painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Medium))
    painter.drawText(24, 100, "Real-Time AI Face Swapper • GPU Accelerated")

    # Status
    painter.setPen(QColor("#38BDF8"))
    painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Normal))
    painter.drawText(24, 180, "⚡ Initializing Neural Networks & CUDA/CoreML...")

    painter.end()
    return pix


def main():
    logger.info("Starting FaceMorph Live application...")
    app = QApplication(sys.argv)
    app.setApplicationName("FaceMorph Live")

    # Display splash screen
    splash = QSplashScreen(create_splash_pixmap(), Qt.WindowType.WindowStaysOnTopHint)
    splash.show()
    app.processEvents()

    # Initialize Engine (loads models onto GPU/CoreML)
    splash.showMessage("Loading models into GPU...", Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft, QColor("#38BDF8"))
    app.processEvents()

    try:
        engine = FaceEngine()
    except Exception as e:
        logger.exception("Failed to initialize FaceEngine")
        splash.close()
        raise e

    # Build and show main window
    window = MainWindow(face_engine=engine)
    window.show()

    splash.finish(window)
    logger.info("Application started successfully.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
