"""
Live OpenCV dashboard for real-time eye tracking visualization.

Draws camera feed with overlaid metrics: EAR values, gaze direction,
blink/saccade counts, 4 risk category bars, a mini iris-X waveform,
alert borders, and a disclaimer footer.
"""

from collections import deque
from typing import Optional

import cv2
import numpy as np

from biomarkers import BiomarkerReport
from config import CONFIG
from tracker import EyeFrame


def _color_for_risk(value: float):
    """Return BGR color based on risk level."""
    if value < 0.25:
        return (140, 220, 80)   # green
    elif value < 0.5:
        return (60, 190, 255)   # amber (BGR)
    else:
        return (80, 80, 255)    # red


class LiveDashboard:
    """
    OpenCV window showing camera feed with real-time neurological overlays.

    Top-left: EAR, gaze, blink/saccade counts.
    Top-right: 4 risk category bars.
    Bottom: Mini iris_x waveform with event markers.
    Alert: Flashing amber border on elevated risk.
    Footer: Research disclaimer.
    """

    WINDOW_NAME = "Neuro Eye Tracker — Dashboard"

    def __init__(self):
        self._iris_graph: deque = deque(maxlen=CONFIG["GRAPH_MAXLEN"])
        self._blink_markers: deque = deque(maxlen=CONFIG["GRAPH_MAXLEN"])
        self._saccade_markers: deque = deque(maxlen=CONFIG["GRAPH_MAXLEN"])
        self._frame_count = 0
        self._alert_phase = 0.0

    def update(
        self,
        frame: np.ndarray,
        ef: EyeFrame,
        report: Optional[BiomarkerReport],
        fps: float,
        blink_total: int,
        saccade_total: int,
    ) -> np.ndarray:
        """
        Draw all overlays onto the camera frame.

        Args:
            frame: BGR camera frame (will be modified in-place).
            ef: Current EyeFrame.
            report: Latest BiomarkerReport (may be None).
            fps: Current processing FPS.
            blink_total: Total blinks detected.
            saccade_total: Total saccades detected.

        Returns:
            Annotated BGR frame ready for imshow.
        """
        h, w = frame.shape[:2]
        self._frame_count += 1

        # Track iris for mini graph
        self._iris_graph.append(ef.iris_x if ef.face_detected else 0.5)
        self._blink_markers.append(ef.blink)
        self._saccade_markers.append(ef.saccade)

        # ── No face warning ─────────────────────────────────────────
        if not ef.face_detected:
            cv2.putText(
                frame, "NO FACE DETECTED", (w // 2 - 180, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3,
            )
            return frame

        # ── Top-left: vitals ────────────────────────────────────────
        y0 = 30
        metrics = [
            f"EAR L: {ef.left_ear:.2f}  R: {ef.right_ear:.2f}",
            f"Gaze: {ef.gaze_direction}",
            f"Blinks: {blink_total}   Saccades: {saccade_total}",
            f"FPS: {fps:.0f}",
        ]
        for i, text in enumerate(metrics):
            color = (200, 200, 200)
            if i == 3 and fps < CONFIG["LOW_FPS_WARN"]:
                color = (0, 100, 255)
                text += "  (LOW)"
            cv2.putText(
                frame, text, (15, y0 + i * 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
            )

        # ── Top-right: risk bars ────────────────────────────────────
        if report:
            bar_x = w - 230
            bar_y = 25
            categories = [
                ("Parkinson's", report.risk.get("parkinsons", 0)),
                ("Concussion", report.risk.get("concussion", 0)),
                ("MS", report.risk.get("ms", 0)),
                ("Cognitive", report.risk.get("cognitive", 0)),
            ]
            for label, value in categories:
                # Label
                cv2.putText(
                    frame, f"{label}", (bar_x, bar_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA,
                )
                # Bar background
                bx = bar_x + 100
                bw = 100
                cv2.rectangle(frame, (bx, bar_y - 10), (bx + bw, bar_y - 2), (50, 50, 50), -1)
                # Bar fill
                fill_w = int(value * bw)
                color = _color_for_risk(value)
                cv2.rectangle(frame, (bx, bar_y - 10), (bx + fill_w, bar_y - 2), color, -1)
                # Value
                cv2.putText(
                    frame, f"{value:.2f}", (bx + bw + 5, bar_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
                )
                bar_y += 28

        # ── Bottom: mini iris_x graph ───────────────────────────────
        graph_h = 60
        graph_y = h - graph_h - 35
        graph_w = min(w - 30, CONFIG["GRAPH_MAXLEN"])

        # Background
        cv2.rectangle(
            frame, (15, graph_y), (15 + graph_w, graph_y + graph_h),
            (25, 25, 25), -1,
        )

        # Waveform
        data = list(self._iris_graph)
        if len(data) > 1:
            for i in range(1, len(data)):
                x1 = 15 + int((i - 1) / CONFIG["GRAPH_MAXLEN"] * graph_w)
                x2 = 15 + int(i / CONFIG["GRAPH_MAXLEN"] * graph_w)
                y1 = graph_y + graph_h - int(data[i - 1] * graph_h)
                y2 = graph_y + graph_h - int(data[i] * graph_h)
                cv2.line(frame, (x1, y1), (x2, y2), (80, 220, 140), 1, cv2.LINE_AA)

            # Blink markers (red ticks)
            blinks = list(self._blink_markers)
            for i, b in enumerate(blinks):
                if b:
                    x = 15 + int(i / CONFIG["GRAPH_MAXLEN"] * graph_w)
                    cv2.line(
                        frame, (x, graph_y), (x, graph_y + graph_h),
                        (80, 80, 255), 1,
                    )

            # Saccade markers (yellow ticks)
            saccades = list(self._saccade_markers)
            for i, s in enumerate(saccades):
                if s:
                    x = 15 + int(i / CONFIG["GRAPH_MAXLEN"] * graph_w)
                    cv2.line(
                        frame, (x, graph_y + graph_h - 5), (x, graph_y + graph_h),
                        (60, 200, 255), 1,
                    )

        # Graph label
        cv2.putText(
            frame, "iris_x", (18, graph_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA,
        )

        # ── Alert: flashing amber border ────────────────────────────
        if report and report.overall_alert:
            self._alert_phase += 0.08
            alpha = int(100 + 80 * abs(np.sin(self._alert_phase)))
            border_color = (30, 160, 255)  # amber BGR
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 4)

        # ── Footer: disclaimer ──────────────────────────────────────
        cv2.putText(
            frame, CONFIG["DISCLAIMER"], (15, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 100), 1, cv2.LINE_AA,
        )

        return frame

    def show(self, frame: np.ndarray) -> bool:
        """
        Display the frame. Returns False if user pressed Q.
        """
        cv2.imshow(self.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        return key != ord("q")

    def close(self):
        """Destroy the dashboard window."""
        cv2.destroyWindow(self.WINDOW_NAME)
