"""
Neurological biomarker detection engine.

Analyzes rolling EyeFrame history to compute 11 clinical biomarkers
associated with Parkinson's disease, concussion, multiple sclerosis,
and cognitive impairment. Produces a BiomarkerReport with per-biomarker
scores, flags, severity ratings, z-scores against age-matched norms,
confidence intervals, and composite risk scores.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats

from config import CONFIG, NORMATIVE_DATA, get_norm, get_age_group
from tracker import EyeFrame


@dataclass
class BiomarkerReport:
    """Complete biomarker analysis result with clinical normative comparison."""
    scores: Dict[str, float] = field(default_factory=dict)
    flags: Dict[str, bool] = field(default_factory=dict)
    severity: Dict[str, str] = field(default_factory=dict)
    risk: Dict[str, float] = field(default_factory=lambda: {
        "parkinsons": 0.0,
        "concussion": 0.0,
        "ms": 0.0,
        "cognitive": 0.0,
    })
    overall_alert: bool = False
    # ── Clinical normative comparison ─────────────────────────────
    z_scores: Dict[str, float] = field(default_factory=dict)
    percentiles: Dict[str, float] = field(default_factory=dict)
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    age_group: str = ""
    patient_age: int = 0
    patient_gender: str = ""


def _severity_label(value: float, threshold: float, invert: bool = False) -> str:
    """
    Map a normalized deviation from threshold into severity.

    Args:
        value: measured value
        threshold: clinical threshold
        invert: if True, flag when value is BELOW threshold
    """
    if invert:
        ratio = (threshold - value) / max(threshold, 1e-6) if value < threshold else 0.0
    else:
        ratio = (value - threshold) / max(threshold, 1e-6) if value > threshold else 0.0
    ratio = max(0.0, ratio)
    if ratio <= 0.0:
        return "normal"
    elif ratio < 0.3:
        return "mild"
    elif ratio < 0.7:
        return "moderate"
    else:
        return "severe"


class BiomarkerEngine:
    """
    Computes neurological biomarkers from a stream of EyeFrame data.

    Maintains internal state for antisaccade trials, pursuit targets,
    and convergence tests. Supports age/gender-stratified z-score
    normalization against published clinical norms.

    Call compute() with the current EyeFrame history deque to get
    a fresh BiomarkerReport with normative comparison.
    """

    def __init__(self, patient_age: int = 30, patient_gender: str = "unknown"):
        self._pursuit_target_xs: deque = deque(maxlen=CONFIG["HISTORY_MAXLEN"])
        self._antisaccade_trials: List[bool] = []  # True = correct
        self._antisaccade_cue_positions: List[float] = []
        self._convergence_data: List[float] = []
        self._patient_age = patient_age
        self._patient_gender = patient_gender
        self._age_group = get_age_group(patient_age)

    def set_pursuit_target(self, x: float):
        """Record a pursuit target x-position for correlation analysis."""
        self._pursuit_target_xs.append(x)

    def record_antisaccade_trial(self, cue_x: float, gaze_x: float):
        """Record one antisaccade trial: correct if gaze went opposite to cue."""
        if cue_x > 0.5:
            correct = gaze_x < 0.5
        else:
            correct = gaze_x > 0.5
        self._antisaccade_trials.append(correct)

    def record_convergence(self, divergence: float):
        """Record iris divergence during convergence test."""
        self._convergence_data.append(divergence)

    def compute(self, history: deque) -> BiomarkerReport:
        """
        Compute all 11 biomarkers from the current frame history.

        Args:
            history: deque of EyeFrame objects from EyeTracker.

        Returns:
            BiomarkerReport with all scores, flags, severity, and risk.
        """
        report = BiomarkerReport()
        frames = list(history)
        if len(frames) < 10:
            return report

        face_frames = [f for f in frames if f.face_detected]
        if len(face_frames) < 5:
            return report

        # ── 1. Saccade Velocity (Parkinson's) ───────────────────────
        saccade_vels = [f.saccade_velocity for f in face_frames if f.saccade and f.saccade_velocity > 0]
        mean_vel = float(np.mean(saccade_vels)) if saccade_vels else CONFIG["SACCADE_VELOCITY_MIN"]
        report.scores["saccade_velocity"] = mean_vel
        report.flags["saccade_velocity"] = mean_vel < CONFIG["SACCADE_VELOCITY_MIN"]
        report.severity["saccade_velocity"] = _severity_label(
            mean_vel, CONFIG["SACCADE_VELOCITY_MIN"], invert=True
        )

        # ── 2. Hypometria (Parkinson's) ─────────────────────────────
        hypo_ratio = self._compute_hypometria(face_frames)
        report.scores["hypometria"] = hypo_ratio
        report.flags["hypometria"] = hypo_ratio > CONFIG["HYPOMETRIA_RATIO_MAX"]
        report.severity["hypometria"] = _severity_label(
            hypo_ratio, CONFIG["HYPOMETRIA_RATIO_MAX"]
        )

        # ── 3. Square Wave Jerks (Parkinson's) ──────────────────────
        swj_rate = self._compute_square_wave_jerks(face_frames)
        report.scores["sqwave_jerks"] = swj_rate
        report.flags["sqwave_jerks"] = swj_rate > CONFIG["SQUARE_WAVE_JERKS_MAX"]
        report.severity["sqwave_jerks"] = _severity_label(
            swj_rate, CONFIG["SQUARE_WAVE_JERKS_MAX"]
        )

        # ── 4. Blink Rate (Parkinson's) ─────────────────────────────
        blink_rate = self._compute_blink_rate(face_frames)
        report.scores["blink_rate"] = blink_rate
        report.flags["blink_rate"] = (
            blink_rate < CONFIG["BLINK_RATE_MIN"] or blink_rate > CONFIG["BLINK_RATE_MAX"]
        )
        if blink_rate < CONFIG["BLINK_RATE_MIN"]:
            report.severity["blink_rate"] = _severity_label(
                blink_rate, CONFIG["BLINK_RATE_MIN"], invert=True
            )
        elif blink_rate > CONFIG["BLINK_RATE_MAX"]:
            report.severity["blink_rate"] = _severity_label(
                blink_rate, CONFIG["BLINK_RATE_MAX"]
            )
        else:
            report.severity["blink_rate"] = "normal"

        # ── 5. Smooth Pursuit Quality (Concussion) ──────────────────
        pursuit_q = self._compute_pursuit_quality(face_frames)
        report.scores["pursuit_quality"] = pursuit_q
        report.flags["pursuit_quality"] = pursuit_q < CONFIG["PURSUIT_QUALITY_MIN"]
        report.severity["pursuit_quality"] = _severity_label(
            pursuit_q, CONFIG["PURSUIT_QUALITY_MIN"], invert=True
        )

        # ── 6. Convergence (Concussion) ─────────────────────────────
        conv_score = self._compute_convergence()
        report.scores["convergence"] = conv_score
        report.flags["convergence"] = conv_score < CONFIG["PURSUIT_QUALITY_MIN"]
        report.severity["convergence"] = _severity_label(
            conv_score, CONFIG["PURSUIT_QUALITY_MIN"], invert=True
        )

        # ── 7. Saccade Latency (Concussion) ─────────────────────────
        sacc_latency = self._compute_saccade_latency(face_frames)
        report.scores["saccade_latency"] = sacc_latency
        report.flags["saccade_latency"] = sacc_latency > CONFIG["SACCADE_LATENCY_MAX"]
        report.severity["saccade_latency"] = _severity_label(
            sacc_latency, CONFIG["SACCADE_LATENCY_MAX"]
        )

        # ── 8. INO Asymmetry (MS) ───────────────────────────────────
        ino = self._compute_ino_asymmetry(face_frames)
        report.scores["ino_asymmetry"] = ino
        report.flags["ino_asymmetry"] = ino > CONFIG["INO_ASYMMETRY_MAX"]
        report.severity["ino_asymmetry"] = _severity_label(
            ino, CONFIG["INO_ASYMMETRY_MAX"]
        )

        # ── 9. Nystagmus (MS) ───────────────────────────────────────
        nyst_score = self._compute_nystagmus(face_frames)
        report.scores["nystagmus"] = nyst_score
        report.flags["nystagmus"] = nyst_score > 0.0
        report.severity["nystagmus"] = (
            "normal" if nyst_score == 0.0
            else "mild" if nyst_score < 0.3
            else "moderate" if nyst_score < 0.6
            else "severe"
        )

        # ── 10. Antisaccade Error Rate (Cognitive) ──────────────────
        anti_err = self._compute_antisaccade_error()
        report.scores["antisaccade_error"] = anti_err
        report.flags["antisaccade_error"] = anti_err > CONFIG["ANTISACCADE_ERROR_MAX"]
        report.severity["antisaccade_error"] = _severity_label(
            anti_err, CONFIG["ANTISACCADE_ERROR_MAX"]
        )

        # ── 11. Fixation Stability (Cognitive) ──────────────────────
        fix_rms = self._compute_fixation_rms(face_frames)
        report.scores["fixation_rms"] = fix_rms
        report.flags["fixation_rms"] = fix_rms > CONFIG["FIXATION_RMS_MAX"]
        report.severity["fixation_rms"] = _severity_label(
            fix_rms, CONFIG["FIXATION_RMS_MAX"]
        )

        # ── Composite Risk Scores ───────────────────────────────────
        report.risk["parkinsons"] = self._composite(
            report, ["saccade_velocity", "hypometria", "sqwave_jerks", "blink_rate"]
        )
        report.risk["concussion"] = self._composite(
            report, ["pursuit_quality", "convergence", "saccade_latency"]
        )
        report.risk["ms"] = self._composite(
            report, ["ino_asymmetry", "nystagmus"]
        )
        report.risk["cognitive"] = self._composite(
            report, ["antisaccade_error", "fixation_rms"]
        )

        report.overall_alert = any(v > 0.5 for v in report.risk.values())

        # ── Z-Scores & Percentiles against age-matched norms ────────
        report.patient_age = self._patient_age
        report.patient_gender = self._patient_gender
        report.age_group = self._age_group
        self._compute_normative_stats(report)

        return report

    # ── Private computation methods ─────────────────────────────────

    def _composite(self, report: BiomarkerReport, keys: List[str]) -> float:
        """Average severity-weighted score for a risk category, 0-1."""
        weights = {"normal": 0.0, "mild": 0.33, "moderate": 0.66, "severe": 1.0}
        vals = [weights.get(report.severity.get(k, "normal"), 0.0) for k in keys]
        return float(np.clip(np.mean(vals), 0.0, 1.0)) if vals else 0.0

    def _compute_normative_stats(self, report: BiomarkerReport):
        """
        Compute z-scores, percentiles, and 95% confidence intervals
        for each biomarker against age-matched normative data.
        """
        # Biomarkers where LOWER = worse (invert z-score direction)
        invert_keys = {"saccade_velocity", "pursuit_quality", "convergence"}

        for key, value in report.scores.items():
            norm = get_norm(key, self._patient_age)
            if norm["n"] == 0 or norm["std"] <= 0:
                continue

            mean, std, n = norm["mean"], norm["std"], norm["n"]

            # Z-score: how many SDs from the age-matched mean
            z = (value - mean) / std
            if key in invert_keys:
                z = -z  # flip so positive z = worse for all biomarkers
            report.z_scores[key] = float(z)

            # Percentile (where this patient falls in the norm distribution)
            # For inverted metrics, use 1 - CDF
            if key in invert_keys:
                percentile = scipy_stats.norm.cdf(value, loc=mean, scale=std) * 100
            else:
                percentile = (1 - scipy_stats.norm.cdf(value, loc=mean, scale=std)) * 100
            report.percentiles[key] = float(np.clip(percentile, 0.1, 99.9))

            # 95% confidence interval of the patient's score
            # Using SEM = std / sqrt(sample_count) for the norm,
            # and the measurement uncertainty
            se = std / max(np.sqrt(n), 1)
            ci_low = value - 1.96 * se
            ci_high = value + 1.96 * se
            report.confidence_intervals[key] = (float(ci_low), float(ci_high))

    def _compute_hypometria(self, frames: List[EyeFrame]) -> float:
        """Ratio of saccades followed by corrective micro-saccade within 200ms."""
        saccade_indices = [i for i, f in enumerate(frames) if f.saccade]
        if len(saccade_indices) < 2:
            return 0.0
        corrections = 0
        for idx in saccade_indices:
            for j in range(idx + 1, min(idx + 7, len(frames))):  # ~200ms at 30fps
                dt = frames[j].timestamp - frames[idx].timestamp
                if dt > 0.2:
                    break
                if frames[j].saccade and frames[j].saccade_velocity < frames[idx].saccade_velocity * 0.5:
                    corrections += 1
                    break
        return corrections / max(len(saccade_indices), 1)

    def _compute_square_wave_jerks(self, frames: List[EyeFrame]) -> float:
        """Count square wave jerks per minute during fixation periods."""
        if len(frames) < 30:
            return 0.0

        # Look at non-saccade frames (fixation)
        fixation_frames = [f for f in frames if not f.saccade and f.face_detected]
        if len(fixation_frames) < 15:
            return 0.0

        jerks = 0
        threshold = CONFIG["FIXATION_RMS_MAX"]
        i = 0
        while i < len(fixation_frames) - 15:
            dx = abs(fixation_frames[i + 1].iris_x - fixation_frames[i].iris_x)
            if dx > threshold:
                # Check for return within 500ms (~15 frames at 30fps)
                for j in range(i + 2, min(i + 16, len(fixation_frames))):
                    dt = fixation_frames[j].timestamp - fixation_frames[i].timestamp
                    if dt > 0.5:
                        break
                    return_dx = abs(fixation_frames[j].iris_x - fixation_frames[i].iris_x)
                    if return_dx < threshold * 0.5:
                        jerks += 1
                        i = j
                        break
            i += 1

        # Normalize to per minute
        if len(fixation_frames) >= 2:
            duration = fixation_frames[-1].timestamp - fixation_frames[0].timestamp
            if duration > 0:
                return jerks * (60.0 / duration)
        return 0.0

    def _compute_blink_rate(self, frames: List[EyeFrame]) -> float:
        """Blinks per minute over rolling 60-second window."""
        if len(frames) < 2:
            return 0.0
        # Use last 60 seconds of frames
        cutoff = frames[-1].timestamp - 60.0
        recent = [f for f in frames if f.timestamp >= cutoff]
        blinks = sum(1 for f in recent if f.blink)
        duration = recent[-1].timestamp - recent[0].timestamp if len(recent) >= 2 else 1.0
        if duration <= 0:
            return 0.0
        return blinks * (60.0 / duration)

    def _compute_pursuit_quality(self, frames: List[EyeFrame]) -> float:
        """Cross-correlation of iris_x vs pursuit target_x."""
        target_xs = list(self._pursuit_target_xs)
        if len(target_xs) < 30:
            return 1.0  # No pursuit data yet — assume normal

        gaze_xs = [f.iris_x for f in frames[-len(target_xs):]]
        min_len = min(len(gaze_xs), len(target_xs))
        if min_len < 10:
            return 1.0

        g = np.array(gaze_xs[:min_len])
        t = np.array(target_xs[:min_len])

        # Normalize
        g = (g - np.mean(g))
        t = (t - np.mean(t))
        g_std = np.std(g)
        t_std = np.std(t)
        if g_std < 1e-6 or t_std < 1e-6:
            return 1.0

        corr = np.correlate(g / g_std, t / t_std, mode="full")
        corr /= min_len
        return float(np.clip(np.max(corr), 0.0, 1.0))

    def _compute_convergence(self) -> float:
        """Score convergence ability from recorded divergence data."""
        if len(self._convergence_data) < 5:
            return 1.0  # No data — assume normal
        # Lower divergence values at end = better convergence
        arr = np.array(self._convergence_data)
        # Ideal: divergence should decrease monotonically
        decreasing = np.sum(np.diff(arr) < 0) / max(len(arr) - 1, 1)
        return float(np.clip(decreasing, 0.0, 1.0))

    def _compute_saccade_latency(self, frames: List[EyeFrame]) -> float:
        """Mean time from velocity change to saccade onset."""
        saccade_frames = [f for f in frames if f.saccade]
        if len(saccade_frames) < 2:
            return 0.0

        # Estimate latency from inter-saccade intervals
        latencies = []
        for i in range(1, len(saccade_frames)):
            dt = saccade_frames[i].timestamp - saccade_frames[i - 1].timestamp
            if 0.1 < dt < 2.0:  # Reasonable saccade interval
                latencies.append(dt)

        if not latencies:
            return 0.0
        return float(np.mean(latencies))

    def _compute_ino_asymmetry(self, frames: List[EyeFrame]) -> float:
        """Velocity ratio asymmetry between left and right eye during saccades."""
        if len(frames) < 20:
            return 0.0

        asymmetries = []
        for i in range(1, len(frames)):
            f = frames[i]
            fp = frames[i - 1]
            if not (f.face_detected and fp.face_detected):
                continue
            dt = f.timestamp - fp.timestamp
            if dt <= 0:
                continue

            left_vel = abs(f.left_iris_x - fp.left_iris_x) / dt
            right_vel = abs(f.right_iris_x - fp.right_iris_x) / dt
            max_vel = max(left_vel, right_vel)
            if max_vel > 0.01:  # Only during movement
                ratio = abs(left_vel - right_vel) / max_vel
                asymmetries.append(ratio)

        if not asymmetries:
            return 0.0

        # Flag if > 60% of saccades show high asymmetry
        high_asym = sum(1 for a in asymmetries if a > CONFIG["INO_ASYMMETRY_MAX"])
        proportion = high_asym / len(asymmetries)
        return float(proportion) if proportion > 0.6 else float(np.mean(asymmetries))

    def _compute_nystagmus(self, frames: List[EyeFrame]) -> float:
        """FFT-based nystagmus detection over last ~3 seconds of iris_x."""
        recent = frames[-90:]  # ~3s at 30fps
        if len(recent) < 30:
            return 0.0

        xs = np.array([f.iris_x for f in recent if f.face_detected])
        if len(xs) < 30:
            return 0.0

        # Estimate sample rate
        times = [f.timestamp for f in recent if f.face_detected]
        if len(times) < 2:
            return 0.0
        dt_mean = np.mean(np.diff(times))
        if dt_mean <= 0:
            return 0.0
        fs = 1.0 / dt_mean

        # Detrend and FFT
        xs = xs - np.mean(xs)
        freqs = np.fft.rfftfreq(len(xs), d=1.0 / fs)
        fft_mag = np.abs(np.fft.rfft(xs))

        # Find dominant frequency in nystagmus band
        mask = (freqs >= CONFIG["NYSTAGMUS_FREQ_MIN"]) & (freqs <= CONFIG["NYSTAGMUS_FREQ_MAX"])
        if not np.any(mask):
            return 0.0

        band_mag = fft_mag[mask]
        band_freqs = freqs[mask]
        peak_idx = np.argmax(band_mag)
        peak_amp = band_mag[peak_idx] / len(xs)

        if peak_amp > CONFIG["NYSTAGMUS_AMP_MIN"]:
            # Score based on amplitude relative to threshold
            return float(np.clip(peak_amp / (CONFIG["NYSTAGMUS_AMP_MIN"] * 5), 0.0, 1.0))
        return 0.0

    def _compute_antisaccade_error(self) -> float:
        """Error rate from recorded antisaccade trials."""
        if not self._antisaccade_trials:
            return 0.0
        errors = sum(1 for t in self._antisaccade_trials if not t)
        return errors / len(self._antisaccade_trials)

    def _compute_fixation_rms(self, frames: List[EyeFrame]) -> float:
        """RMS deviation of iris position during fixation periods."""
        fixation = [f for f in frames if not f.saccade and not f.blink and f.face_detected]
        if len(fixation) < 10:
            return 0.0

        xs = np.array([f.iris_x for f in fixation])
        ys = np.array([f.iris_y for f in fixation])
        rms_x = np.sqrt(np.mean((xs - np.mean(xs)) ** 2))
        rms_y = np.sqrt(np.mean((ys - np.mean(ys)) ** 2))
        return float((rms_x + rms_y) / 2.0)
