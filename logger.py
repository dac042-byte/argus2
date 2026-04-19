"""
CSV data logging module.

Logs every EyeFrame and BiomarkerReport to a timestamped CSV file
for offline analysis. Handles file creation, header writing, and
clean shutdown flushing.
"""

import csv
import os
from typing import Optional

from biomarkers import BiomarkerReport
from tracker import EyeFrame


_HEADERS = [
    "timestamp",
    "left_ear", "right_ear",
    "left_iris_x", "left_iris_y",
    "right_iris_x", "right_iris_y",
    "iris_x", "iris_y",
    "blink", "saccade", "saccade_velocity",
    "gaze_direction",
    # Biomarker scores
    "bk_saccade_velocity", "bk_hypometria", "bk_sqwave_jerks", "bk_blink_rate",
    "bk_pursuit_quality", "bk_saccade_latency", "bk_ino_asymmetry",
    "bk_nystagmus", "bk_antisaccade_error", "bk_fixation_rms",
    # Risk composites
    "risk_parkinsons", "risk_concussion", "risk_ms", "risk_cognitive",
]


class DataLogger:
    """
    Logs eye tracking and biomarker data to CSV.

    Opens a CSV writer on init and appends one row per frame.
    Call flush() or close() to ensure all data is written to disk.
    """

    def __init__(self, path: str = "eye_data.csv"):
        self._path = path
        self._file = open(path, "w", newline="", buffering=1)
        self._writer = csv.writer(self._file)
        self._writer.writerow(_HEADERS)

    def log(self, ef: EyeFrame, report: Optional[BiomarkerReport] = None):
        """
        Append one row combining EyeFrame and BiomarkerReport data.

        Args:
            ef: Current EyeFrame from tracker.
            report: Latest BiomarkerReport (may be None early on).
        """
        scores = report.scores if report else {}
        risk = report.risk if report else {}

        row = [
            f"{ef.timestamp:.4f}",
            f"{ef.left_ear:.4f}", f"{ef.right_ear:.4f}",
            f"{ef.left_iris_x:.6f}", f"{ef.left_iris_y:.6f}",
            f"{ef.right_iris_x:.6f}", f"{ef.right_iris_y:.6f}",
            f"{ef.iris_x:.6f}", f"{ef.iris_y:.6f}",
            int(ef.blink), int(ef.saccade),
            f"{ef.saccade_velocity:.2f}",
            ef.gaze_direction,
            # Biomarkers
            f"{scores.get('saccade_velocity', 0):.2f}",
            f"{scores.get('hypometria', 0):.4f}",
            f"{scores.get('sqwave_jerks', 0):.2f}",
            f"{scores.get('blink_rate', 0):.2f}",
            f"{scores.get('pursuit_quality', 0):.4f}",
            f"{scores.get('saccade_latency', 0):.4f}",
            f"{scores.get('ino_asymmetry', 0):.4f}",
            f"{scores.get('nystagmus', 0):.4f}",
            f"{scores.get('antisaccade_error', 0):.4f}",
            f"{scores.get('fixation_rms', 0):.6f}",
            # Risk
            f"{risk.get('parkinsons', 0):.4f}",
            f"{risk.get('concussion', 0):.4f}",
            f"{risk.get('ms', 0):.4f}",
            f"{risk.get('cognitive', 0):.4f}",
        ]
        self._writer.writerow(row)

    def flush(self):
        """Flush buffered data to disk."""
        self._file.flush()

    def close(self):
        """Flush and close the CSV file."""
        self._file.flush()
        self._file.close()
