"""
9-point gaze calibration module.

Maps normalized iris positions to degrees of visual angle using a
9-point calibration grid. The user fixates on each calibration point
while the system records the corresponding iris position. A polynomial
mapping function is then fitted to convert raw iris coordinates into
calibrated gaze angles in degrees.
"""

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import CONFIG


@dataclass
class CalibrationPoint:
    """A single calibration target with recorded iris positions."""
    screen_x: float  # normalized screen position 0-1
    screen_y: float
    iris_samples_x: List[float] = field(default_factory=list)
    iris_samples_y: List[float] = field(default_factory=list)

    @property
    def mean_iris_x(self) -> float:
        return float(np.mean(self.iris_samples_x)) if self.iris_samples_x else 0.0

    @property
    def mean_iris_y(self) -> float:
        return float(np.mean(self.iris_samples_y)) if self.iris_samples_y else 0.0


@dataclass
class CalibrationResult:
    """Completed calibration data with mapping coefficients."""
    points: List[CalibrationPoint] = field(default_factory=list)
    # Polynomial coefficients for mapping iris → degrees
    coeff_x: Optional[np.ndarray] = None  # maps iris_x → horizontal degrees
    coeff_y: Optional[np.ndarray] = None  # maps iris_y → vertical degrees
    pixels_per_degree_h: float = 0.0
    pixels_per_degree_v: float = 0.0
    screen_distance_cm: float = 60.0
    screen_width_cm: float = 34.0
    screen_height_cm: float = 19.0
    calibration_quality: float = 0.0  # 0-1, residual-based
    completed: bool = False
    timestamp: float = 0.0


# 9-point grid positions (normalized 0-1)
_GRID_POINTS = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),   # top row
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),   # middle row
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),   # bottom row
]

_DWELL_TIME = 2.0       # seconds to hold each point
_SETTLE_TIME = 0.5      # seconds to wait before recording
_SAMPLES_PER_POINT = 45 # ~1.5s of samples at 30fps


class CalibrationRunner:
    """
    Runs a 9-point calibration procedure.

    Displays calibration targets sequentially, records iris positions,
    and computes a polynomial mapping from normalized iris coordinates
    to degrees of visual angle.
    """

    def __init__(
        self,
        screen_distance_cm: float = 60.0,
        screen_width_cm: float = 34.0,
        screen_height_cm: float = 19.0,
    ):
        self._distance = screen_distance_cm
        self._screen_w = screen_width_cm
        self._screen_h = screen_height_cm
        self._current_point = 0
        self._point_start_time = 0.0
        self._active = False
        self._result = CalibrationResult(
            screen_distance_cm=screen_distance_cm,
            screen_width_cm=screen_width_cm,
            screen_height_cm=screen_height_cm,
        )
        # Create calibration points
        for sx, sy in _GRID_POINTS:
            self._result.points.append(CalibrationPoint(screen_x=sx, screen_y=sy))

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_complete(self) -> bool:
        return self._result.completed

    @property
    def result(self) -> CalibrationResult:
        return self._result

    @property
    def progress(self) -> float:
        return self._current_point / len(_GRID_POINTS)

    def start(self):
        """Begin the calibration procedure."""
        self._active = True
        self._current_point = 0
        self._point_start_time = time.time()

    def update(self, frame: np.ndarray, iris_x: float, iris_y: float, face_detected: bool) -> np.ndarray:
        """
        Process one frame during calibration.

        Args:
            frame: BGR camera frame.
            iris_x: Current normalized iris X position.
            iris_y: Current normalized iris Y position.
            face_detected: Whether a face is currently tracked.

        Returns:
            Annotated frame with calibration overlay.
        """
        if not self._active or self._result.completed:
            return frame

        now = time.time()
        h, w = frame.shape[:2]
        elapsed = now - self._point_start_time

        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (15, 15, 15), -1)
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

        pt = self._result.points[self._current_point]

        # Draw target
        tx = int(pt.screen_x * w)
        ty = int(pt.screen_y * h)

        # Animated shrinking circle
        if elapsed < _SETTLE_TIME:
            radius = int(20 - 8 * (elapsed / _SETTLE_TIME))
            color = (100, 100, 100)  # gray during settle
        else:
            radius = 12
            color = (255, 255, 255)  # white during recording
            # Flash green briefly when recording starts
            if elapsed < _SETTLE_TIME + 0.2:
                color = (80, 220, 140)

        cv2.circle(frame, (tx, ty), radius, color, -1)
        cv2.circle(frame, (tx, ty), radius + 4, (80, 80, 80), 1)

        # Record samples after settle time
        if elapsed >= _SETTLE_TIME and face_detected:
            pt.iris_samples_x.append(iris_x)
            pt.iris_samples_y.append(iris_y)

        # Advance to next point
        if elapsed >= _DWELL_TIME:
            self._current_point += 1
            self._point_start_time = now
            if self._current_point >= len(_GRID_POINTS):
                self._finalize()
                return frame

        # HUD
        label = f"Calibration  {self._current_point + 1}/{len(_GRID_POINTS)}"
        cv2.putText(frame, label, (w // 2 - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        if not face_detected:
            cv2.putText(frame, "LOOK AT THE DOT", (w // 2 - 120, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
        else:
            cv2.putText(frame, "Hold your gaze...", (w // 2 - 90, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # Progress dots
        for i, (sx, sy) in enumerate(_GRID_POINTS):
            px, py = int(sx * w), int(sy * h)
            if i < self._current_point:
                cv2.circle(frame, (px, py), 4, (80, 220, 140), -1)  # done = green
            elif i == self._current_point:
                pass  # current = drawn above
            else:
                cv2.circle(frame, (px, py), 4, (60, 60, 60), -1)  # pending = dim

        return frame

    def _finalize(self):
        """Compute the iris → degree mapping from collected samples."""
        self._active = False
        self._result.timestamp = time.time()

        # Compute visual angle for each screen point
        # Horizontal FOV and vertical FOV
        half_w = self._screen_w / 2.0
        half_h = self._screen_h / 2.0
        max_angle_h = math.degrees(math.atan(half_w / self._distance))
        max_angle_v = math.degrees(math.atan(half_h / self._distance))

        screen_xs = []
        screen_ys = []
        iris_xs = []
        iris_ys = []
        angle_xs = []
        angle_ys = []

        for pt in self._result.points:
            if len(pt.iris_samples_x) < 5:
                continue
            # Screen position → degrees from center
            angle_h = (pt.screen_x - 0.5) * 2.0 * max_angle_h
            angle_v = (pt.screen_y - 0.5) * 2.0 * max_angle_v

            screen_xs.append(pt.screen_x)
            screen_ys.append(pt.screen_y)
            iris_xs.append(pt.mean_iris_x)
            iris_ys.append(pt.mean_iris_y)
            angle_xs.append(angle_h)
            angle_ys.append(angle_v)

        if len(iris_xs) >= 5:
            # Fit 2nd-degree polynomial: iris_coord → degrees
            self._result.coeff_x = np.polyfit(iris_xs, angle_xs, 2)
            self._result.coeff_y = np.polyfit(iris_ys, angle_ys, 2)

            # Compute calibration quality (R² of fit)
            pred_x = np.polyval(self._result.coeff_x, iris_xs)
            pred_y = np.polyval(self._result.coeff_y, iris_ys)

            ss_res_x = np.sum((np.array(angle_xs) - pred_x) ** 2)
            ss_tot_x = np.sum((np.array(angle_xs) - np.mean(angle_xs)) ** 2)
            ss_res_y = np.sum((np.array(angle_ys) - pred_y) ** 2)
            ss_tot_y = np.sum((np.array(angle_ys) - np.mean(angle_ys)) ** 2)

            r2_x = 1.0 - (ss_res_x / max(ss_tot_x, 1e-8))
            r2_y = 1.0 - (ss_res_y / max(ss_tot_y, 1e-8))
            self._result.calibration_quality = float(np.clip((r2_x + r2_y) / 2.0, 0.0, 1.0))

            # Pixels per degree approximation
            iris_range_x = max(iris_xs) - min(iris_xs)
            angle_range_x = max(angle_xs) - min(angle_xs)
            if iris_range_x > 0 and angle_range_x > 0:
                self._result.pixels_per_degree_h = iris_range_x / angle_range_x

            iris_range_y = max(iris_ys) - min(iris_ys)
            angle_range_y = max(angle_ys) - min(angle_ys)
            if iris_range_y > 0 and angle_range_y > 0:
                self._result.pixels_per_degree_v = iris_range_y / angle_range_y

        self._result.completed = True
        print(f"Calibration complete — quality: {self._result.calibration_quality:.2f}")


def iris_to_degrees(
    iris_x: float, iris_y: float, cal: CalibrationResult
) -> Tuple[float, float]:
    """
    Convert normalized iris position to degrees of visual angle.

    Args:
        iris_x: Normalized iris X (0-1).
        iris_y: Normalized iris Y (0-1).
        cal: Completed CalibrationResult with polynomial coefficients.

    Returns:
        (horizontal_degrees, vertical_degrees) from center.
    """
    if cal.coeff_x is not None and cal.coeff_y is not None:
        deg_x = float(np.polyval(cal.coeff_x, iris_x))
        deg_y = float(np.polyval(cal.coeff_y, iris_y))
        return deg_x, deg_y
    else:
        # Fallback: rough estimate
        return (iris_x - 0.5) * 30.0, (iris_y - 0.5) * 20.0
