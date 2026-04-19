"""
Floating transparent desktop overlay (Cluely-style) using PyQt6.

Always-on-top, frameless, frosted-glass panel showing real-time
eye tracking status, gaze direction, vital stats, risk bars, and
alert banners. Draggable, minimizable, and toggled via keyboard
shortcut. Receives BiomarkerReport updates from a background
QThread via Qt signals.
"""

import platform
import sys
from typing import Optional

from PyQt6.QtCore import (
    QPoint, QPropertyAnimation, QRect, QSize, Qt, QTimer,
    pyqtSignal, QObject, QThread, QEasingCurve,
)
from PyQt6.QtGui import (
    QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen,
    QShortcut, QBrush, QLinearGradient,
)
from PyQt6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QVBoxLayout, QWidget, QGraphicsOpacityEffect,
)

from biomarkers import BiomarkerReport
from config import CONFIG


class WorkerSignals(QObject):
    """Signals for passing data from tracker thread to overlay."""
    report = pyqtSignal(object)       # BiomarkerReport
    eye_frame = pyqtSignal(object)    # EyeFrame
    fps = pyqtSignal(float)
    protocol_done = pyqtSignal(str)   # path to report PDF


class _RiskBar(QWidget):
    """Single thin risk progress bar with label and value."""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self._value = 0.0
        self._display_value = 0.0
        self.setFixedHeight(22)
        self.setMinimumWidth(220)

    def set_value(self, v: float):
        self._value = max(0.0, min(1.0, v))

    def paintEvent(self, event):
        # Smooth animation toward target
        self._display_value += (self._value - self._display_value) * 0.15

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Label
        p.setPen(QColor(180, 180, 180))
        p.setFont(QFont("Helvetica", 9))
        p.drawText(0, 0, 90, h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._label)

        # Bar background
        bar_x, bar_w, bar_h = 92, w - 135, 3
        bar_y = h // 2 - 1
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 12))
        p.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 1, 1)

        # Bar fill
        fill_w = int(self._display_value * bar_w)
        if self._display_value < 0.25:
            color = QColor(80, 220, 140, 200)
        elif self._display_value < 0.5:
            color = QColor(255, 190, 60, 200)
        else:
            color = QColor(255, 80, 80, 200)
        p.setBrush(color)
        p.drawRoundedRect(bar_x, bar_y, fill_w, bar_h, 1, 1)

        # Value text
        p.setPen(color)
        p.setFont(QFont("Courier New", 9))
        p.drawText(bar_x + bar_w + 6, 0, 40, h,
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   f"{self._display_value:.2f}")
        p.end()


class _StatPill(QWidget):
    """Small rounded stat pill: label above, monospace value."""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self._value = "—"
        self.setFixedSize(68, 38)

    def set_value(self, v: str):
        self._value = v

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Background pill
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawRoundedRect(0, 0, w, h, 6, 6)

        # Label
        p.setPen(QColor(140, 140, 140))
        p.setFont(QFont("Helvetica", 7))
        p.drawText(0, 2, w, 16, Qt.AlignmentFlag.AlignCenter, self._label)

        # Value
        p.setPen(QColor(230, 230, 230))
        p.setFont(QFont("Courier New", 11))
        p.drawText(0, 16, w, 20, Qt.AlignmentFlag.AlignCenter, self._value)
        p.end()


class OverlayPanel(QWidget):
    """
    Floating, frameless, always-on-top transparent overlay panel.

    Displays real-time eye tracking status, gaze direction, vital
    stats, risk bars, and alert banners. Draggable and minimizable.
    """

    protocol_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._minimized = False
        self._drag_pos: Optional[QPoint] = None
        self._alert_opacity = 0.15
        self._alert_rising = True
        self._face_detected = True
        self._gaze_direction = "CENTER"
        self._current_report: Optional[BiomarkerReport] = None
        self._fps = 0.0

        self._setup_window()
        self._build_ui()
        self._setup_timers()
        self._setup_shortcuts()

    def _setup_window(self):
        """Configure frameless, always-on-top, transparent window."""
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool  # No taskbar icon
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(260)

        # Position top-right
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.move(geo.width() - 280, 20)

    def _build_ui(self):
        """Construct the overlay layout."""
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(0)

        # Container widget for painting background
        self._container = QWidget()
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(14, 10, 14, 10)
        self._container_layout.setSpacing(6)

        # ── Header ──────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(6)

        self._status_dot = QLabel("●")
        self._status_dot.setFont(QFont("Helvetica", 8))
        self._status_dot.setStyleSheet("color: #50dc8c;")
        self._status_dot.setFixedWidth(14)
        header.addWidget(self._status_dot)

        title = QLabel("EYE TRACKER")
        title.setFont(QFont("Helvetica", 8))
        title.setStyleSheet("color: rgba(255,255,255,0.5); letter-spacing: 2px;")
        header.addWidget(title)

        header.addStretch()

        self._minimize_btn = QPushButton("─")
        self._minimize_btn.setFixedSize(20, 20)
        self._minimize_btn.setStyleSheet("""
            QPushButton {
                color: rgba(255,255,255,0.4);
                background: transparent;
                border: none;
                font-size: 12px;
            }
            QPushButton:hover {
                color: rgba(255,255,255,0.8);
            }
        """)
        self._minimize_btn.clicked.connect(self._toggle_minimize)
        header.addWidget(self._minimize_btn)

        self._container_layout.addLayout(header)

        # ── Body (collapsible) ──────────────────────────────────────
        self._body = QWidget()
        body_layout = QVBoxLayout(self._body)
        body_layout.setContentsMargins(0, 4, 0, 0)
        body_layout.setSpacing(8)

        # Gaze direction
        self._gaze_label = QLabel("CENTER")
        self._gaze_label.setFont(QFont("Courier New", 22, QFont.Weight.Bold))
        self._gaze_label.setStyleSheet("color: white;")
        self._gaze_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body_layout.addWidget(self._gaze_label)

        # Vitals row
        vitals_row = QHBoxLayout()
        vitals_row.setSpacing(6)
        self._pill_ear = _StatPill("EAR")
        self._pill_bpm = _StatPill("BPM")
        self._pill_sacc = _StatPill("SACC")
        vitals_row.addWidget(self._pill_ear)
        vitals_row.addWidget(self._pill_bpm)
        vitals_row.addWidget(self._pill_sacc)
        body_layout.addLayout(vitals_row)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: rgba(255,255,255,0.06);")
        body_layout.addWidget(sep)

        # Risk bars
        self._risk_parkinsons = _RiskBar("Parkinson's")
        self._risk_concussion = _RiskBar("Concussion")
        self._risk_ms = _RiskBar("MS")
        self._risk_cognitive = _RiskBar("Cognitive")
        body_layout.addWidget(self._risk_parkinsons)
        body_layout.addWidget(self._risk_concussion)
        body_layout.addWidget(self._risk_ms)
        body_layout.addWidget(self._risk_cognitive)

        # Alert banner (hidden by default)
        self._alert_banner = QLabel("ELEVATED RISK DETECTED")
        self._alert_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._alert_banner.setFont(QFont("Helvetica", 9))
        self._alert_banner.setFixedHeight(26)
        self._alert_banner.setStyleSheet(
            "color: #ff5050; background: rgba(255,80,80,0.15); border-radius: 4px;"
        )
        self._alert_banner.hide()
        body_layout.addWidget(self._alert_banner)

        # Footer
        footer = QHBoxLayout()
        footer.setSpacing(4)

        disclaimer = QLabel("Research prototype only")
        disclaimer.setFont(QFont("Helvetica", 7))
        disclaimer.setStyleSheet("color: rgba(255,255,255,0.25);")
        footer.addWidget(disclaimer)

        footer.addStretch()

        self._protocol_btn = QPushButton("RUN PROTOCOL")
        self._protocol_btn.setFixedHeight(22)
        self._protocol_btn.setStyleSheet("""
            QPushButton {
                color: rgba(255,255,255,0.5);
                background: transparent;
                border: 1px solid rgba(255,255,255,0.15);
                border-radius: 4px;
                font-size: 8px;
                padding: 2px 8px;
                letter-spacing: 1px;
            }
            QPushButton:hover {
                background: rgba(255,255,255,0.08);
                color: rgba(255,255,255,0.8);
            }
        """)
        self._protocol_btn.clicked.connect(self.protocol_requested.emit)
        footer.addWidget(self._protocol_btn)

        body_layout.addLayout(footer)

        # FPS / status footer
        self._fps_label = QLabel("")
        self._fps_label.setFont(QFont("Helvetica", 7))
        self._fps_label.setStyleSheet("color: rgba(255,255,255,0.2);")
        body_layout.addWidget(self._fps_label)

        self._container_layout.addWidget(self._body)
        self._main_layout.addWidget(self._container)

    def _setup_timers(self):
        """Set up refresh and alert pulse timers."""
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh)
        self._refresh_timer.start(100)  # 10Hz UI refresh

        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._pulse_alert)
        self._pulse_timer.start(50)

    def _setup_shortcuts(self):
        """Register global keyboard shortcut to toggle visibility."""
        is_mac = platform.system() == "Darwin"
        key = "Meta+Shift+E" if is_mac else "Ctrl+Shift+E"
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.activated.connect(self._toggle_visibility)

    # ── Public update slots ─────────────────────────────────────────

    def update_report(self, report: BiomarkerReport):
        """Receive a new BiomarkerReport from the worker thread."""
        self._current_report = report

    def update_eye_frame(self, ef):
        """Receive a new EyeFrame from the worker thread."""
        self._face_detected = ef.face_detected
        if ef.face_detected:
            self._gaze_direction = ef.gaze_direction
            avg_ear = (ef.left_ear + ef.right_ear) / 2.0
            self._pill_ear.set_value(f"{avg_ear:.2f}")

    def update_fps(self, fps: float):
        self._fps = fps

    def show_protocol_done(self, path: str):
        self._fps_label.setText(f"Report saved: {path}")
        self._fps_label.setStyleSheet("color: rgba(80,220,140,0.6);")

    # ── Internal ────────────────────────────────────────────────────

    def _refresh(self):
        """Periodic UI refresh from latest data."""
        # Status dot
        if self._face_detected:
            self._status_dot.setStyleSheet("color: #50dc8c;")
        else:
            self._status_dot.setStyleSheet("color: #ff5050;")

        # Gaze
        self._gaze_label.setText(self._gaze_direction)
        if self._gaze_direction == "CENTER":
            self._gaze_label.setStyleSheet("color: white;")
        else:
            self._gaze_label.setStyleSheet("color: #ffbe3c;")

        # Report data
        if self._current_report:
            r = self._current_report
            bpm = r.scores.get("blink_rate", 0)
            self._pill_bpm.set_value(f"{bpm:.0f}")

            vel = r.scores.get("saccade_velocity", 0)
            self._pill_sacc.set_value(f"{vel:.0f}")

            self._risk_parkinsons.set_value(r.risk.get("parkinsons", 0))
            self._risk_concussion.set_value(r.risk.get("concussion", 0))
            self._risk_ms.set_value(r.risk.get("ms", 0))
            self._risk_cognitive.set_value(r.risk.get("cognitive", 0))

            if r.overall_alert:
                self._alert_banner.show()
            else:
                self._alert_banner.hide()

        # FPS
        if self._fps > 0:
            color = "rgba(255,255,255,0.2)"
            suffix = ""
            if self._fps < CONFIG["LOW_FPS_WARN"]:
                color = "rgba(255,100,100,0.5)"
                suffix = " (LOW)"
            self._fps_label.setText(f"{self._fps:.0f} FPS{suffix}")
            self._fps_label.setStyleSheet(f"color: {color};")

        self.update()  # trigger repaint

    def _pulse_alert(self):
        """Animate alert banner opacity."""
        if self._alert_rising:
            self._alert_opacity += 0.005
            if self._alert_opacity >= 0.3:
                self._alert_rising = False
        else:
            self._alert_opacity -= 0.005
            if self._alert_opacity <= 0.15:
                self._alert_rising = True

        if self._alert_banner.isVisible():
            alpha = int(self._alert_opacity * 255)
            self._alert_banner.setStyleSheet(
                f"color: #ff5050; background: rgba(255,80,80,{alpha}); border-radius: 4px;"
            )

    def _toggle_minimize(self):
        """Collapse/expand the body section."""
        self._minimized = not self._minimized
        self._body.setVisible(not self._minimized)
        self._minimize_btn.setText("□" if self._minimized else "─")
        self.adjustSize()

    def _toggle_visibility(self):
        """Toggle overlay show/hide."""
        self.setVisible(not self.isVisible())

    # ── Painting ────────────────────────────────────────────────────

    def paintEvent(self, event):
        """Draw frosted glass background with rounded corners."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        path = QPainterPath()
        path.addRoundedRect(0.0, 0.0, float(self.width()), float(self.height()), 16.0, 16.0)

        # Background fill
        p.fillPath(path, QColor(10, 10, 10, 140))

        # Border
        p.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
        p.drawPath(path)
        p.end()

    # ── Dragging ────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event):
        if self._drag_pos and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def mouseDoubleClickEvent(self, event):
        self._toggle_visibility()
