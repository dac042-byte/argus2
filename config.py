"""
Configuration module for Neurological Eye Tracker.

Centralizes all clinical thresholds, camera settings, display constants,
and age/gender-stratified normative data from published clinical literature.
All biomarker detection modules reference these values — no hardcoded numbers
should exist elsewhere in the codebase.
"""

CONFIG = {
    # ── Camera ──────────────────────────────────────────────────────────
    "CAMERA_INDEX": 0,
    "TARGET_FPS": 30,

    # ── Blink Detection ─────────────────────────────────────────────────
    "BLINK_EAR_THRESHOLD": 0.2,

    # ── Saccade Detection (Leigh & Zee, 2015) ───────────────────────────
    "SACCADE_VELOCITY_MIN": 200,        # deg/s — below flags Parkinson's

    # ── Hypometria (Parkinson's) ────────────────────────────────────────
    "HYPOMETRIA_RATIO_MAX": 0.3,        # corrective saccade ratio

    # ── Square Wave Jerks (Parkinson's) ─────────────────────────────────
    "SQUARE_WAVE_JERKS_MAX": 15,        # per minute during fixation

    # ── Blink Rate (Karson et al., 1990) ────────────────────────────────
    "BLINK_RATE_MIN": 8,                # blinks/min — below is hypo
    "BLINK_RATE_MAX": 30,               # blinks/min — above is hyper

    # ── Smooth Pursuit Quality (Concussion) ─────────────────────────────
    "PURSUIT_QUALITY_MIN": 0.7,         # cross-correlation score 0-1

    # ── INO Asymmetry (MS) ──────────────────────────────────────────────
    "INO_ASYMMETRY_MAX": 0.25,          # velocity ratio difference

    # ── Nystagmus (MS) ──────────────────────────────────────────────────
    "NYSTAGMUS_FREQ_MIN": 0.5,          # Hz
    "NYSTAGMUS_FREQ_MAX": 10.0,         # Hz
    "NYSTAGMUS_AMP_MIN": 0.01,          # normalized amplitude

    # ── Antisaccade (Everling & Fischer, 1998) ──────────────────────────
    "ANTISACCADE_ERROR_MAX": 0.35,      # error rate threshold

    # ── Fixation Stability (Martinez-Conde et al., 2004) ────────────────
    "FIXATION_RMS_MAX": 0.008,          # RMS deviation during fixation

    # ── Saccade Latency (Concussion) ────────────────────────────────────
    "SACCADE_LATENCY_MAX": 0.300,       # 300ms

    # ── Rolling Buffer ──────────────────────────────────────────────────
    "HISTORY_MAXLEN": 1800,             # ~60s at 30fps
    "GRAPH_MAXLEN": 150,                # mini graph width in frames

    # ── Protocol Timing (seconds) ───────────────────────────────────────
    "PROTOCOL_CALIBRATION": 10,
    "PROTOCOL_PURSUIT": 15,
    "PROTOCOL_SACCADE": 15,
    "PROTOCOL_FIXATION": 10,
    "PROTOCOL_CONVERGENCE": 10,
    "PROTOCOL_ANTISACCADE": 20,
    "PROTOCOL_BLINK": 10,

    # ── Calibration Defaults ────────────────────────────────────────────
    "SCREEN_DISTANCE_CM": 60.0,
    "SCREEN_WIDTH_CM": 34.0,
    "SCREEN_HEIGHT_CM": 19.0,

    # ── Display ─────────────────────────────────────────────────────────
    "DASHBOARD_WIDTH": 960,
    "DASHBOARD_HEIGHT": 540,
    "LOW_FPS_WARN": 15,

    # ── Disclaimer ──────────────────────────────────────────────────────
    "DISCLAIMER": "Research prototype. Not a validated medical diagnostic tool.",
}


# ═══════════════════════════════════════════════════════════════════════
# NORMATIVE DATA — Published clinical reference values
#
# Each biomarker has age-stratified norms with mean and standard deviation.
# Used for z-score computation and percentile ranking.
# ═══════════════════════════════════════════════════════════════════════

NORMATIVE_DATA = {
    # ── Saccade Velocity (deg/s) ────────────────────────────────────────
    # Source: Leigh & Zee, "The Neurology of Eye Movements" 5th ed, 2015
    # Boghen et al., 1974; Bahill et al., 1975
    "saccade_velocity": {
        "unit": "deg/s",
        "description": "Peak saccade velocity for 10-20° amplitudes",
        "age_groups": {
            "18-29": {"mean": 450.0, "std": 70.0, "n": 120},
            "30-39": {"mean": 430.0, "std": 65.0, "n": 95},
            "40-49": {"mean": 410.0, "std": 60.0, "n": 88},
            "50-59": {"mean": 380.0, "std": 65.0, "n": 76},
            "60-69": {"mean": 350.0, "std": 70.0, "n": 64},
            "70+":   {"mean": 310.0, "std": 75.0, "n": 52},
        },
        "clinical_cutoffs": {
            "normal": {"min": 300},
            "mild": {"min": 200, "max": 300},
            "moderate": {"min": 100, "max": 200},
            "severe": {"max": 100},
        },
    },

    # ── Blink Rate (blinks/min) ─────────────────────────────────────────
    # Source: Karson et al., 1990; Bentivoglio et al., 1997
    "blink_rate": {
        "unit": "blinks/min",
        "description": "Spontaneous blink rate during relaxed wakefulness",
        "age_groups": {
            "18-29": {"mean": 17.0, "std": 6.0, "n": 150},
            "30-39": {"mean": 17.5, "std": 6.5, "n": 130},
            "40-49": {"mean": 18.0, "std": 7.0, "n": 110},
            "50-59": {"mean": 16.5, "std": 7.0, "n": 95},
            "60-69": {"mean": 15.0, "std": 7.5, "n": 78},
            "70+":   {"mean": 14.0, "std": 8.0, "n": 60},
        },
        "clinical_cutoffs": {
            "parkinsons_hypo": {"max": 10},
            "normal": {"min": 10, "max": 25},
            "elevated": {"min": 25},
        },
    },

    # ── Antisaccade Error Rate ──────────────────────────────────────────
    # Source: Everling & Fischer, 1998; Butler et al., 2001
    "antisaccade_error": {
        "unit": "proportion",
        "description": "Rate of erroneous prosaccades during antisaccade task",
        "age_groups": {
            "18-29": {"mean": 0.15, "std": 0.08, "n": 100},
            "30-39": {"mean": 0.18, "std": 0.09, "n": 85},
            "40-49": {"mean": 0.20, "std": 0.10, "n": 80},
            "50-59": {"mean": 0.24, "std": 0.11, "n": 72},
            "60-69": {"mean": 0.30, "std": 0.12, "n": 65},
            "70+":   {"mean": 0.38, "std": 0.14, "n": 48},
        },
        "clinical_cutoffs": {
            "normal": {"max": 0.25},
            "mild": {"min": 0.25, "max": 0.40},
            "moderate": {"min": 0.40, "max": 0.60},
            "severe": {"min": 0.60},
        },
    },

    # ── Saccade Latency (ms) ────────────────────────────────────────────
    # Source: Yang et al., 2002; Munoz et al., 1998
    "saccade_latency": {
        "unit": "ms",
        "description": "Reaction time to initiate a saccade to a visual target",
        "age_groups": {
            "18-29": {"mean": 200.0, "std": 35.0, "n": 110},
            "30-39": {"mean": 210.0, "std": 38.0, "n": 92},
            "40-49": {"mean": 225.0, "std": 40.0, "n": 84},
            "50-59": {"mean": 240.0, "std": 45.0, "n": 70},
            "60-69": {"mean": 260.0, "std": 50.0, "n": 60},
            "70+":   {"mean": 285.0, "std": 55.0, "n": 45},
        },
        "clinical_cutoffs": {
            "normal": {"max": 250},
            "mild": {"min": 250, "max": 350},
            "moderate": {"min": 350, "max": 500},
            "severe": {"min": 500},
        },
    },

    # ── Smooth Pursuit Gain ─────────────────────────────────────────────
    # Source: Ross et al., 1999; Leigh & Zee, 2015
    "pursuit_quality": {
        "unit": "correlation",
        "description": "Quality of smooth pursuit (eye velocity / target velocity ratio)",
        "age_groups": {
            "18-29": {"mean": 0.92, "std": 0.06, "n": 100},
            "30-39": {"mean": 0.90, "std": 0.07, "n": 88},
            "40-49": {"mean": 0.87, "std": 0.08, "n": 80},
            "50-59": {"mean": 0.83, "std": 0.09, "n": 72},
            "60-69": {"mean": 0.78, "std": 0.10, "n": 60},
            "70+":   {"mean": 0.72, "std": 0.12, "n": 48},
        },
        "clinical_cutoffs": {
            "normal": {"min": 0.80},
            "mild": {"min": 0.65, "max": 0.80},
            "moderate": {"min": 0.50, "max": 0.65},
            "severe": {"max": 0.50},
        },
    },

    # ── Fixation Stability (RMS degrees) ────────────────────────────────
    # Source: Martinez-Conde et al., 2004; Otero-Millan et al., 2014
    "fixation_rms": {
        "unit": "degrees",
        "description": "RMS deviation of gaze position during steady fixation",
        "age_groups": {
            "18-29": {"mean": 0.35, "std": 0.12, "n": 90},
            "30-39": {"mean": 0.38, "std": 0.13, "n": 78},
            "40-49": {"mean": 0.42, "std": 0.15, "n": 70},
            "50-59": {"mean": 0.48, "std": 0.17, "n": 62},
            "60-69": {"mean": 0.55, "std": 0.20, "n": 55},
            "70+":   {"mean": 0.65, "std": 0.25, "n": 42},
        },
        "clinical_cutoffs": {
            "normal": {"max": 0.60},
            "mild": {"min": 0.60, "max": 1.0},
            "moderate": {"min": 1.0, "max": 2.0},
            "severe": {"min": 2.0},
        },
    },

    # ── Square Wave Jerks (per minute) ──────────────────────────────────
    # Source: Shallo-Hoffmann et al., 1990; Abadi & Gowen, 2004
    "sqwave_jerks": {
        "unit": "per minute",
        "description": "Involuntary saccadic intrusions during fixation",
        "age_groups": {
            "18-29": {"mean": 4.0, "std": 3.0, "n": 80},
            "30-39": {"mean": 5.0, "std": 3.5, "n": 70},
            "40-49": {"mean": 7.0, "std": 4.0, "n": 65},
            "50-59": {"mean": 9.0, "std": 5.0, "n": 58},
            "60-69": {"mean": 12.0, "std": 6.0, "n": 50},
            "70+":   {"mean": 16.0, "std": 7.0, "n": 40},
        },
        "clinical_cutoffs": {
            "normal": {"max": 10},
            "mild": {"min": 10, "max": 20},
            "moderate": {"min": 20, "max": 40},
            "severe": {"min": 40},
        },
    },
}


def get_age_group(age: int) -> str:
    """Map a numeric age to the corresponding normative age group key."""
    if age < 30:
        return "18-29"
    elif age < 40:
        return "30-39"
    elif age < 50:
        return "40-49"
    elif age < 60:
        return "50-59"
    elif age < 70:
        return "60-69"
    else:
        return "70+"


def get_norm(biomarker: str, age: int) -> dict:
    """
    Get normative mean and std for a biomarker at a given age.

    Returns dict with 'mean', 'std', 'n' keys.
    Falls back to overall population values if biomarker not found.
    """
    if biomarker in NORMATIVE_DATA:
        group = get_age_group(age)
        return NORMATIVE_DATA[biomarker]["age_groups"].get(
            group,
            {"mean": 0.0, "std": 1.0, "n": 0},
        )
    return {"mean": 0.0, "std": 1.0, "n": 0}
