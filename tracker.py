"""
Core eye tracking module using MediaPipe FaceLandmarker (Tasks API).

Processes webcam frames to extract iris positions, eye aspect ratios,
blink detection, saccade detection, and gaze direction. Returns an
EyeFrame dataclass per processed frame and maintains a rolling history
buffer for time-series analysis by downstream biomarker engines.
"""

import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import CONFIG

# ── MediaPipe Tasks API imports ─────────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


@dataclass
class EyeFrame:
    """Single frame of tracked eye data."""
    timestamp: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    left_iris_x: float = 0.0
    left_iris_y: float = 0.0
    right_iris_x: float = 0.0
    right_iris_y: float = 0.0
    iris_x: float = 0.0
    iris_y: float = 0.0
    blink: bool = False
    saccade: bool = False
    saccade_velocity: float = 0.0
    gaze_direction: str = "CENTER"
    face_detected: bool = False


# MediaPipe FaceMesh landmark indices (478 with iris refinement)
_LEFT_EYE = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
_LEFT_IRIS = [468, 469, 470, 471, 472]
_RIGHT_IRIS = [473, 474, 475, 476, 477]

# Path to the downloaded face landmarker model
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def _ear(landmarks, indices):
    """
    Compute Eye Aspect Ratio for a set of 6 landmark indices.

    Uses normalized coordinates directly from the FaceLandmarker result.
    """
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in indices])
    # vertical distances
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    # horizontal distance
    horiz = np.linalg.norm(pts[0] - pts[3])
    if horiz < 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * horiz)


def _iris_center(landmarks, indices):
    """Average position of iris landmarks, normalized 0-1."""
    xs = [landmarks[i].x for i in indices]
    ys = [landmarks[i].y for i in indices]
    return float(np.mean(xs)), float(np.mean(ys))


class EyeTracker:
    """
    Real-time eye tracker using MediaPipe FaceLandmarker (Tasks API).

    Processes BGR frames from a webcam, extracts iris positions and
    eye aspect ratios, detects blinks and saccades, and determines
    gaze direction. Maintains a rolling deque of EyeFrame history.
    """

    def __init__(self):
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Face landmarker model not found at {_MODEL_PATH}. "
                "Download it with:\n"
                "curl -L -o face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self.history: deque = deque(maxlen=CONFIG["HISTORY_MAXLEN"])
        self._prev_iris_x: Optional[float] = None
        self._prev_time: Optional[float] = None
        self._blink_counter = 0
        self._saccade_counter = 0
        self._was_blink = False
        self._frame_ts_ms = 0  # monotonic timestamp for MediaPipe VIDEO mode

    @property
    def blink_count(self) -> int:
        return self._blink_counter

    @property
    def saccade_count(self) -> int:
        return self._saccade_counter

    def process(self, frame: np.ndarray) -> EyeFrame:
        """
        Process a single BGR frame and return an EyeFrame.

        Args:
            frame: BGR numpy array from cv2.VideoCapture.

        Returns:
            EyeFrame with all tracked values populated.
        """
        now = time.time()
        self._frame_ts_ms += 33  # ~30fps increment in ms

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect face landmarks
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        ef = EyeFrame(timestamp=now)

        if not result.face_landmarks or len(result.face_landmarks) == 0:
            ef.face_detected = False
            self.history.append(ef)
            return ef

        ef.face_detected = True
        lm = result.face_landmarks[0]  # first face

        # Check if we have enough landmarks for iris tracking (need 478)
        has_iris = len(lm) >= 478

        # ── EAR ─────────────────────────────────────────────────────
        ef.left_ear = _ear(lm, _LEFT_EYE)
        ef.right_ear = _ear(lm, _RIGHT_EYE)
        avg_ear = (ef.left_ear + ef.right_ear) / 2.0

        # ── Blink detection ─────────────────────────────────────────
        is_closed = avg_ear < CONFIG["BLINK_EAR_THRESHOLD"]
        if is_closed and not self._was_blink:
            ef.blink = True
            self._blink_counter += 1
        self._was_blink = is_closed

        # ── Iris positions ──────────────────────────────────────────
        if has_iris:
            ef.left_iris_x, ef.left_iris_y = _iris_center(lm, _LEFT_IRIS)
            ef.right_iris_x, ef.right_iris_y = _iris_center(lm, _RIGHT_IRIS)
        else:
            # Fallback: use eye center landmarks
            ef.left_iris_x = (lm[_LEFT_EYE[0]].x + lm[_LEFT_EYE[3]].x) / 2.0
            ef.left_iris_y = (lm[_LEFT_EYE[1]].y + lm[_LEFT_EYE[5]].y) / 2.0
            ef.right_iris_x = (lm[_RIGHT_EYE[0]].x + lm[_RIGHT_EYE[3]].x) / 2.0
            ef.right_iris_y = (lm[_RIGHT_EYE[1]].y + lm[_RIGHT_EYE[5]].y) / 2.0

        ef.iris_x = (ef.left_iris_x + ef.right_iris_x) / 2.0
        ef.iris_y = (ef.left_iris_y + ef.right_iris_y) / 2.0

        # ── Saccade detection ───────────────────────────────────────
        if self._prev_iris_x is not None and self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 0:
                dx = ef.iris_x - self._prev_iris_x
                velocity = abs(dx) / dt  # normalized units/s
                # Convert to approximate deg/s (rough: 1 norm ≈ 30°)
                ef.saccade_velocity = velocity * 30.0 * (180.0 / math.pi)
                if ef.saccade_velocity > CONFIG["SACCADE_VELOCITY_MIN"] * 0.5:
                    ef.saccade = True
                    self._saccade_counter += 1

        self._prev_iris_x = ef.iris_x
        self._prev_time = now

        # ── Gaze direction ──────────────────────────────────────────
        left_outer = lm[_LEFT_EYE[0]]
        left_inner = lm[_LEFT_EYE[3]]
        eye_width = abs(left_inner.x - left_outer.x)
        if eye_width > 1e-6:
            ratio_x = (ef.left_iris_x - left_outer.x) / eye_width
        else:
            ratio_x = 0.5

        top_lid = lm[_LEFT_EYE[1]]
        bot_lid = lm[_LEFT_EYE[5]]
        eye_height = abs(top_lid.y - bot_lid.y)
        if eye_height > 1e-6:
            ratio_y = (ef.left_iris_y - top_lid.y) / eye_height
        else:
            ratio_y = 0.5

        if ratio_x < 0.35:
            ef.gaze_direction = "LEFT"
        elif ratio_x > 0.65:
            ef.gaze_direction = "RIGHT"
        elif ratio_y < 0.3:
            ef.gaze_direction = "UP"
        elif ratio_y > 0.7:
            ef.gaze_direction = "DOWN"
        else:
            ef.gaze_direction = "CENTER"

        self.history.append(ef)
        return ef

    def release(self):
        """Release MediaPipe resources."""
        self._landmarker.close()
