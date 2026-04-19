"""
Structured 90-second clinical test protocol.

Renders a sequence of visual targets as OpenCV overlays on the camera feed,
guiding the user through calibration, smooth pursuit, saccades, fixation,
convergence, antisaccade, and blink baseline steps. Collects per-step
data for downstream biomarker and report generation.
"""

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import CONFIG
from tracker import EyeFrame


class ProtocolStep(Enum):
    """Individual steps in the clinical protocol."""
    CALIBRATION = "Calibration"
    PURSUIT = "Smooth Pursuit"
    SACCADE = "Horizontal Saccades"
    FIXATION = "Fixation"
    CONVERGENCE = "Convergence"
    ANTISACCADE = "Antisaccade"
    BLINK = "Blink Baseline"


@dataclass
class ProtocolResults:
    """Collected data from a completed protocol run."""
    step_data: Dict[str, List[EyeFrame]] = field(default_factory=dict)
    pursuit_targets: List[float] = field(default_factory=list)
    antisaccade_cues: List[Tuple[float, float]] = field(default_factory=list)  # (time, x)
    antisaccade_responses: List[Tuple[float, float]] = field(default_factory=list)  # (time, x)
    convergence_radii: List[float] = field(default_factory=list)
    completed: bool = False
    start_time: float = 0.0
    end_time: float = 0.0


# Step durations in order
_STEPS = [
    (ProtocolStep.CALIBRATION, CONFIG["PROTOCOL_CALIBRATION"]),
    (ProtocolStep.PURSUIT, CONFIG["PROTOCOL_PURSUIT"]),
    (ProtocolStep.SACCADE, CONFIG["PROTOCOL_SACCADE"]),
    (ProtocolStep.FIXATION, CONFIG["PROTOCOL_FIXATION"]),
    (ProtocolStep.CONVERGENCE, CONFIG["PROTOCOL_CONVERGENCE"]),
    (ProtocolStep.ANTISACCADE, CONFIG["PROTOCOL_ANTISACCADE"]),
    (ProtocolStep.BLINK, CONFIG["PROTOCOL_BLINK"]),
]


class ProtocolRunner:
    """
    Runs a 90-second structured clinical eye tracking protocol.

    Renders visual targets on each camera frame and records EyeFrame
    data per step. The protocol advances through 7 steps automatically.
    Call update() each frame with the current EyeFrame and frame image.
    """

    def __init__(self):
        self.results = ProtocolResults()
        self._start_time: Optional[float] = None
        self._current_step_idx = 0
        self._step_start_time = 0.0
        self._active = False
        self._antisaccade_trial_idx = 0
        self._antisaccade_cue_time: Optional[float] = None
        self._antisaccade_cue_x = 0.5
        self._total_duration = sum(d for _, d in _STEPS)

        for step, _ in _STEPS:
            self.results.step_data[step.value] = []

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_complete(self) -> bool:
        return self.results.completed

    @property
    def current_step(self) -> Optional[ProtocolStep]:
        if 0 <= self._current_step_idx < len(_STEPS):
            return _STEPS[self._current_step_idx][0]
        return None

    @property
    def elapsed(self) -> float:
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time

    @property
    def progress(self) -> float:
        """Overall progress 0-1."""
        return min(self.elapsed / self._total_duration, 1.0)

    def start(self):
        """Begin the protocol."""
        self._start_time = time.time()
        self._step_start_time = self._start_time
        self._current_step_idx = 0
        self._active = True
        self.results.start_time = self._start_time

    def update(self, frame: np.ndarray, eye_frame: EyeFrame) -> Tuple[np.ndarray, Optional[float]]:
        """
        Process one frame during the protocol.

        Args:
            frame: BGR camera frame to draw overlays on.
            eye_frame: Current EyeFrame from tracker.

        Returns:
            Tuple of (annotated frame, target_x or None for pursuit).
        """
        if not self._active or self.results.completed:
            return frame, None

        now = time.time()
        h, w = frame.shape[:2]

        # Check if current step is done
        step, duration = _STEPS[self._current_step_idx]
        step_elapsed = now - self._step_start_time

        if step_elapsed >= duration:
            self._current_step_idx += 1
            self._step_start_time = now
            step_elapsed = 0.0
            if self._current_step_idx >= len(_STEPS):
                self.results.completed = True
                self.results.end_time = now
                self._active = False
                return frame, None
            step, duration = _STEPS[self._current_step_idx]

        # Record frame data
        self.results.step_data[step.value].append(eye_frame)

        # Draw semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

        target_x = None

        # ── Render step-specific targets ────────────────────────────
        if step == ProtocolStep.CALIBRATION:
            # Center dot
            cx, cy = w // 2, h // 2
            cv2.circle(frame, (cx, cy), 12, (255, 255, 255), -1)

        elif step == ProtocolStep.PURSUIT:
            # Sine wave horizontal, 0.3Hz
            freq = 0.3
            norm_x = 0.5 + 0.35 * math.sin(2 * math.pi * freq * step_elapsed)
            px = int(norm_x * w)
            py = h // 2
            cv2.circle(frame, (px, py), 12, (255, 255, 255), -1)
            target_x = norm_x
            self.results.pursuit_targets.append(norm_x)

        elif step == ProtocolStep.SACCADE:
            # Dot jumps L/R every 1.5s
            cycle = int(step_elapsed / 1.5)
            norm_x = 0.2 if cycle % 2 == 0 else 0.8
            px = int(norm_x * w)
            py = h // 2
            cv2.circle(frame, (px, py), 12, (255, 255, 255), -1)

        elif step == ProtocolStep.FIXATION:
            # Center dot
            cx, cy = w // 2, h // 2
            cv2.circle(frame, (cx, cy), 12, (255, 255, 255), -1)

        elif step == ProtocolStep.CONVERGENCE:
            # Dot at center, shrinking radius 30 → 6
            progress = step_elapsed / duration
            radius = int(30 - 24 * progress)
            cx, cy = w // 2, h // 2
            cv2.circle(frame, (cx, cy), max(radius, 6), (255, 255, 255), -1)
            self.results.convergence_radii.append(radius)

            # Record iris divergence
            if eye_frame.face_detected:
                divergence = abs(eye_frame.left_iris_x - eye_frame.right_iris_x)
                # Will be picked up by biomarkers engine

        elif step == ProtocolStep.ANTISACCADE:
            # 10 trials over 20s = one every 2s
            trial_idx = min(int(step_elapsed / 2.0), 9)
            trial_phase = (step_elapsed % 2.0)

            if trial_phase < 0.3:
                # Flash cue on one side
                cue_x = 0.15 if trial_idx % 2 == 0 else 0.85
                px = int(cue_x * w)
                py = h // 2
                cv2.circle(frame, (px, py), 14, (0, 200, 255), -1)
                cv2.circle(frame, (px, py), 18, (0, 200, 255), 2)

                if trial_idx != self._antisaccade_trial_idx:
                    self._antisaccade_trial_idx = trial_idx
                    self._antisaccade_cue_x = cue_x
                    self._antisaccade_cue_time = now
                    self.results.antisaccade_cues.append((now, cue_x))
            elif trial_phase < 1.0:
                # Response window — record gaze
                if eye_frame.face_detected and self._antisaccade_cue_time is not None:
                    self.results.antisaccade_responses.append((now, eye_frame.iris_x))

            # Show instruction
            cv2.putText(
                frame, "LOOK OPPOSITE", (w // 2 - 100, h // 2 - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2,
            )

        elif step == ProtocolStep.BLINK:
            # Center dot + instruction
            cx, cy = w // 2, h // 2
            cv2.circle(frame, (cx, cy), 12, (255, 255, 255), -1)
            cv2.putText(
                frame, "BLINK NORMALLY", (w // 2 - 110, h // 2 - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2,
            )

        # ── HUD: step name + countdown ──────────────────────────────
        remaining = max(0, duration - step_elapsed)
        label = f"{step.value}  {remaining:.0f}s"
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        tx = (w - text_size[0]) // 2
        cv2.putText(frame, label, (tx, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # ── Progress bar at bottom ──────────────────────────────────
        bar_y = h - 20
        bar_w = int(self.progress * w)
        cv2.rectangle(frame, (0, bar_y), (w, h), (30, 30, 30), -1)
        cv2.rectangle(frame, (0, bar_y), (bar_w, h), (80, 220, 140), -1)

        return frame, target_x
