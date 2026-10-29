"""
Dark theme styling for FaceMorph Live PyQt6 application.
"""

DARK_THEME_QSS = """
/* Global Window Style */
QMainWindow, QDialog, QWidget {
    background-color: #111317;
    color: #E2E8F0;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    font-size: 13px;
}

/* ScrollBars */
QScrollBar:vertical {
    background: #181b20;
    width: 8px;
    margin: 0px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #333a46;
    min-height: 20px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #4a5568;
}

/* Sidebar / Group Box Panels */
QGroupBox {
    background-color: #181b22;
    border: 1px solid #282e3a;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 18px;
    font-weight: 600;
    color: #94A3B8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 4px;
    padding: 0 6px;
    background-color: #181b22;
    color: #38BDF8;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Buttons */
QPushButton {
    background-color: #212631;
    color: #F1F5F9;
    border: 1px solid #333a48;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2d3443;
    border-color: #38BDF8;
}
QPushButton:pressed {
    background-color: #1a1e27;
}
QPushButton:disabled {
    background-color: #16181d;
    color: #4b5563;
    border-color: #22262e;
}

/* Primary Action Button (Green Live) */
QPushButton#btn_live_start {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #10B981);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    padding: 12px 18px;
}
QPushButton#btn_live_start:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10B981, stop:1 #34D399);
}

/* Live Stop Button (Red Stop) */
QPushButton#btn_live_stop {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #DC2626, stop:1 #EF4444);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    padding: 12px 18px;
}
QPushButton#btn_live_stop:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #EF4444, stop:1 #F87171);
}

/* ComboBoxes */
QComboBox {
    background-color: #1F242D;
    color: #F8FAFC;
    border: 1px solid #333a48;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
}
QComboBox:hover {
    border-color: #38BDF8;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left-width: 0px;
}
QComboBox QAbstractItemView {
    background-color: #1c212a;
    color: #F8FAFC;
    selection-background-color: #0284C7;
    border: 1px solid #333a48;
    border-radius: 4px;
    padding: 4px;
}

/* Checkboxes */
QCheckBox {
    spacing: 8px;
    color: #CBD5E1;
    font-weight: 500;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #1E232B;
}
QCheckBox::indicator:hover {
    border-color: #38BDF8;
}
QCheckBox::indicator:checked {
    background-color: #0EA5E9;
    border-color: #38BDF8;
}

/* Sliders */
QSlider::groove:horizontal {
    height: 6px;
    background: #252b36;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0EA5E9;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #0EA5E9;
    width: 16px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #38BDF8;
}

/* Labels */
QLabel {
    color: #E2E8F0;
}
QLabel#badge_gpu {
    background-color: #0B293C;
    color: #38BDF8;
    border: 1px solid #0284C7;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#header_title {
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
}

/* Tab Widget */
QTabWidget::pane {
    border: 1px solid #282e3a;
    border-radius: 8px;
    background-color: #181b22;
    top: -1px;
}
QTabBar::tab {
    background-color: #14171d;
    color: #94A3B8;
    border: 1px solid #282e3a;
    padding: 8px 16px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #181b22;
    color: #38BDF8;
    border-bottom-color: #181b22;
}
QTabBar::tab:hover:!selected {
    background-color: #1a1e27;
    color: #E2E8F0;
}

/* Status Bar */
QStatusBar {
    background-color: #0E1014;
    color: #94A3B8;
    border-top: 1px solid #1E232B;
    font-size: 12px;
}
"""
