"""
PDF report generator for clinical protocol results.

Produces a multi-page PDF using matplotlib PdfPages with:
  Page 1 – Summary: risk gauges, biomarker table, date/time
  Page 2 – Normative Comparison: z-scores, percentiles, confidence intervals
  Page 3 – Smooth Pursuit: iris_x vs target_x line chart
  Page 4 – Saccade Analysis: latency scatter + velocity histogram
  Page 5 – Fixation & Nystagmus: time series + FFT spectrum
  Page 6 – Antisaccade: trial-by-trial correct/error bar chart
  Page 7 – Raw EAR: full session with blink markers
"""

import datetime
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from biomarkers import BiomarkerReport
from config import CONFIG
from protocol import ProtocolResults
from tracker import EyeFrame


def _add_footer(fig):
    """Add disclaimer footer to a figure."""
    fig.text(
        0.5, 0.01, CONFIG["DISCLAIMER"],
        ha="center", fontsize=7, color="#888888",
    )


def _risk_color(value: float) -> str:
    if value < 0.25:
        return "#50dc8c"
    elif value < 0.5:
        return "#ffbe3c"
    else:
        return "#ff5050"


class ReportGenerator:
    """
    Generates a multi-page PDF report from protocol results and biomarker data.

    Call generate() with ProtocolResults, a BiomarkerReport, and an output
    path to produce the PDF.
    """

    def generate(
        self,
        protocol: ProtocolResults,
        report: BiomarkerReport,
        all_frames: List[EyeFrame],
        path: str = "protocol_report.pdf",
    ):
        """
        Generate the full clinical report PDF.

        Args:
            protocol: ProtocolResults from a completed clinical test.
            report: Final BiomarkerReport.
            all_frames: Complete list of EyeFrame from the session.
            path: Output file path for the PDF.
        """
        with PdfPages(path) as pdf:
            self._page_summary(pdf, report)
            self._page_normative(pdf, report)
            self._page_pursuit(pdf, protocol)
            self._page_saccades(pdf, protocol, report)
            self._page_fixation_nystagmus(pdf, protocol, report, all_frames)
            self._page_antisaccade(pdf, protocol, report)
            self._page_raw_ear(pdf, all_frames)

    def _page_summary(self, pdf: PdfPages, report: BiomarkerReport):
        """Page 1: Summary with risk gauges and biomarker table."""
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 11), gridspec_kw={"height_ratios": [1, 2]})
        fig.suptitle("Neurological Eye Tracker — Clinical Report", fontsize=16, fontweight="bold", y=0.97)

        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        patient_info = f"Generated: {now}"
        if report.patient_age > 0:
            patient_info += f"  |  Age: {report.patient_age} ({report.age_group})"
        if report.patient_gender and report.patient_gender != "unknown":
            patient_info += f"  |  Gender: {report.patient_gender.title()}"
        fig.text(0.5, 0.93, patient_info, ha="center", fontsize=9, color="#666")

        # Risk gauges (horizontal bars)
        ax = axes[0]
        categories = ["Parkinson's", "Concussion", "MS", "Cognitive"]
        values = [
            report.risk.get("parkinsons", 0),
            report.risk.get("concussion", 0),
            report.risk.get("ms", 0),
            report.risk.get("cognitive", 0),
        ]
        colors = [_risk_color(v) for v in values]
        y_pos = np.arange(len(categories))
        ax.barh(y_pos, values, color=colors, height=0.5, edgecolor="none")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(categories, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Risk Score", fontsize=10)
        ax.set_title("Risk Assessment", fontsize=13, fontweight="bold", pad=10)
        ax.axvline(x=0.5, color="#ff5050", linestyle="--", alpha=0.5, label="Alert threshold")
        ax.legend(fontsize=8)
        for i, v in enumerate(values):
            ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

        # Biomarker table
        ax2 = axes[1]
        ax2.axis("off")
        table_data = []
        for key in sorted(report.scores.keys()):
            z = report.z_scores.get(key, 0.0)
            pct = report.percentiles.get(key, 50.0)
            table_data.append([
                key.replace("_", " ").title(),
                f"{report.scores[key]:.3f}",
                f"{z:+.1f}" if z != 0 else "—",
                f"{pct:.0f}%" if pct != 50.0 else "—",
                "⚠" if report.flags.get(key, False) else "✓",
                report.severity.get(key, "normal").title(),
            ])

        table = ax2.table(
            cellText=table_data,
            colLabels=["Biomarker", "Score", "Z-Score", "Percentile", "Status", "Severity"],
            cellLoc="center",
            loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.4)

        # Color severity cells
        for i, row in enumerate(table_data):
            severity = row[5].lower()
            if severity == "severe":
                table[i + 1, 5].set_facecolor("#ff5050")
                table[i + 1, 5].set_text_props(color="white")
            elif severity == "moderate":
                table[i + 1, 5].set_facecolor("#ffbe3c")
            elif severity == "mild":
                table[i + 1, 5].set_facecolor("#fff3cd")

            # Color z-score cells
            try:
                z_val = float(row[2].replace("+", ""))
                if abs(z_val) >= 2.0:
                    table[i + 1, 2].set_facecolor("#ff5050")
                    table[i + 1, 2].set_text_props(color="white")
                elif abs(z_val) >= 1.5:
                    table[i + 1, 2].set_facecolor("#ffbe3c")
            except ValueError:
                pass

        fig.tight_layout(rect=[0, 0.03, 1, 0.91])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_normative(self, pdf: PdfPages, report: BiomarkerReport):
        """Page 2: Normative comparison — z-score horizontal bar chart with CI."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 6),
                                        gridspec_kw={"width_ratios": [2, 1]})
        fig.suptitle(
            f"Normative Comparison — Age Group: {report.age_group}",
            fontsize=14, fontweight="bold",
        )

        # Z-score horizontal bar chart
        keys = sorted([k for k in report.z_scores.keys()])
        if keys:
            labels = [k.replace('_', ' ').title() for k in keys]
            z_vals = [report.z_scores[k] for k in keys]
            colors = []
            for z in z_vals:
                if abs(z) < 1.0:
                    colors.append("#50dc8c")
                elif abs(z) < 2.0:
                    colors.append("#ffbe3c")
                else:
                    colors.append("#ff5050")

            y_pos = np.arange(len(keys))
            ax1.barh(y_pos, z_vals, color=colors, height=0.5, edgecolor="none")
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(labels, fontsize=9)
            ax1.axvline(x=0, color="#888", linewidth=0.5)
            ax1.axvline(x=-2, color="#ff5050", linestyle="--", alpha=0.3, label="±2 SD")
            ax1.axvline(x=2, color="#ff5050", linestyle="--", alpha=0.3)
            ax1.axvline(x=-1, color="#ffbe3c", linestyle=":", alpha=0.3, label="±1 SD")
            ax1.axvline(x=1, color="#ffbe3c", linestyle=":", alpha=0.3)
            ax1.set_xlabel("Z-Score (SDs from age-matched mean)")
            ax1.set_title("Z-Score Profile", fontsize=12, fontweight="bold")
            ax1.legend(fontsize=7, loc="lower right")
            ax1.spines[["top", "right"]].set_visible(False)

            # Annotate values
            for i, (z, pct) in enumerate(zip(z_vals, [report.percentiles.get(k, 50) for k in keys])):
                ax1.text(z + 0.1 if z >= 0 else z - 0.1, i,
                         f"{z:+.1f} ({pct:.0f}%ile)",
                         va="center", ha="left" if z >= 0 else "right",
                         fontsize=7, fontweight="bold")
        else:
            ax1.text(0.5, 0.5, "No normative data available",
                     ha="center", va="center", fontsize=12, color="#888")

        # Confidence interval table
        ax2.axis("off")
        ci_data = []
        ci_keys = sorted(report.confidence_intervals.keys())
        for k in ci_keys:
            lo, hi = report.confidence_intervals[k]
            ci_data.append([
                k.replace('_', ' ').title(),
                f"{report.scores[k]:.2f}",
                f"[{lo:.2f}, {hi:.2f}]",
            ])

        if ci_data:
            ci_table = ax2.table(
                cellText=ci_data,
                colLabels=["Biomarker", "Value", "95% CI"],
                cellLoc="center",
                loc="upper center",
            )
            ci_table.auto_set_font_size(False)
            ci_table.set_fontsize(8)
            ci_table.scale(1.0, 1.3)
            ax2.set_title("95% Confidence Intervals", fontsize=11, fontweight="bold", pad=15)

        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_pursuit(self, pdf: PdfPages, protocol: ProtocolResults):
        """Page 2: Smooth Pursuit — iris_x vs target_x."""
        fig, ax = plt.subplots(figsize=(8.5, 5))
        fig.suptitle("Smooth Pursuit Analysis", fontsize=14, fontweight="bold")

        pursuit_frames = protocol.step_data.get("Smooth Pursuit", [])
        targets = protocol.pursuit_targets

        if pursuit_frames and targets:
            min_len = min(len(pursuit_frames), len(targets))
            times = np.arange(min_len) / CONFIG["TARGET_FPS"]
            iris_xs = [f.iris_x for f in pursuit_frames[:min_len]]

            ax.plot(times, targets[:min_len], label="Target", color="#50dc8c", linewidth=2)
            ax.plot(times, iris_xs, label="Iris X", color="#5c9aff", linewidth=1.5, alpha=0.8)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Horizontal Position (normalized)")
            ax.legend()
            ax.spines[["top", "right"]].set_visible(False)
        else:
            ax.text(0.5, 0.5, "No pursuit data collected", ha="center", va="center", fontsize=14, color="#888")

        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_saccades(self, pdf: PdfPages, protocol: ProtocolResults, report: BiomarkerReport):
        """Page 3: Saccade Analysis — velocity histogram + latency."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 5))
        fig.suptitle("Saccade Analysis", fontsize=14, fontweight="bold")

        saccade_frames = protocol.step_data.get("Horizontal Saccades", [])
        velocities = [f.saccade_velocity for f in saccade_frames if f.saccade and f.saccade_velocity > 0]

        # Velocity histogram
        if velocities:
            ax1.hist(velocities, bins=20, color="#5c9aff", edgecolor="#333", alpha=0.8)
            ax1.axvline(
                x=CONFIG["SACCADE_VELOCITY_MIN"], color="#ff5050", linestyle="--",
                label=f"Threshold ({CONFIG['SACCADE_VELOCITY_MIN']}°/s)",
            )
            ax1.set_xlabel("Peak Velocity (°/s)")
            ax1.set_ylabel("Count")
            ax1.set_title("Saccade Velocity Distribution")
            ax1.legend(fontsize=8)
        else:
            ax1.text(0.5, 0.5, "No saccade data", ha="center", va="center", fontsize=12, color="#888")
        ax1.spines[["top", "right"]].set_visible(False)

        # Latency scatter
        saccade_times = [f.timestamp for f in saccade_frames if f.saccade]
        if len(saccade_times) > 1:
            latencies = np.diff(saccade_times)
            latencies = latencies[latencies < 3.0]  # filter outliers
            ax2.scatter(
                range(len(latencies)), latencies * 1000,
                c="#ffbe3c", s=20, alpha=0.7, edgecolors="none",
            )
            ax2.axhline(y=300, color="#ff5050", linestyle="--", label="300ms threshold")
            ax2.set_xlabel("Saccade #")
            ax2.set_ylabel("Inter-saccade Interval (ms)")
            ax2.set_title("Saccade Timing")
            ax2.legend(fontsize=8)
        else:
            ax2.text(0.5, 0.5, "Insufficient data", ha="center", va="center", fontsize=12, color="#888")
        ax2.spines[["top", "right"]].set_visible(False)

        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_fixation_nystagmus(
        self, pdf: PdfPages, protocol: ProtocolResults,
        report: BiomarkerReport, all_frames: List[EyeFrame],
    ):
        """Page 4: Fixation time series + FFT spectrum."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 7))
        fig.suptitle("Fixation & Nystagmus Analysis", fontsize=14, fontweight="bold")

        fix_frames = protocol.step_data.get("Fixation", [])

        # Fixation time series
        if fix_frames:
            times = [(f.timestamp - fix_frames[0].timestamp) for f in fix_frames if f.face_detected]
            xs = [f.iris_x for f in fix_frames if f.face_detected]
            ys = [f.iris_y for f in fix_frames if f.face_detected]
            min_len = min(len(times), len(xs))
            ax1.plot(times[:min_len], xs[:min_len], label="Iris X", color="#5c9aff", linewidth=1)
            ax1.plot(times[:min_len], ys[:min_len], label="Iris Y", color="#50dc8c", linewidth=1, alpha=0.7)
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("Position (normalized)")
            ax1.set_title("Fixation Stability")
            ax1.legend(fontsize=8)
        else:
            ax1.text(0.5, 0.5, "No fixation data", ha="center", va="center", fontsize=12, color="#888")
        ax1.spines[["top", "right"]].set_visible(False)

        # FFT spectrum
        recent = [f for f in all_frames[-90:] if f.face_detected]
        if len(recent) >= 30:
            xs = np.array([f.iris_x for f in recent])
            times_r = [f.timestamp for f in recent]
            dt = np.mean(np.diff(times_r))
            if dt > 0:
                fs = 1.0 / dt
                xs = xs - np.mean(xs)
                freqs = np.fft.rfftfreq(len(xs), d=1.0 / fs)
                magnitude = np.abs(np.fft.rfft(xs)) / len(xs)

                ax2.plot(freqs, magnitude, color="#ffbe3c", linewidth=1.5)
                ax2.axvspan(
                    CONFIG["NYSTAGMUS_FREQ_MIN"], CONFIG["NYSTAGMUS_FREQ_MAX"],
                    alpha=0.1, color="#ff5050", label="Nystagmus band",
                )
                ax2.set_xlabel("Frequency (Hz)")
                ax2.set_ylabel("Amplitude")
                ax2.set_title("FFT Spectrum (last 3s)")
                ax2.set_xlim(0, 15)
                ax2.legend(fontsize=8)
            else:
                ax2.text(0.5, 0.5, "Invalid timing data", ha="center", va="center", fontsize=12, color="#888")
        else:
            ax2.text(0.5, 0.5, "Insufficient data for FFT", ha="center", va="center", fontsize=12, color="#888")
        ax2.spines[["top", "right"]].set_visible(False)

        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_antisaccade(self, pdf: PdfPages, protocol: ProtocolResults, report: BiomarkerReport):
        """Page 5: Antisaccade trial-by-trial results."""
        fig, ax = plt.subplots(figsize=(8.5, 5))
        fig.suptitle("Antisaccade Performance", fontsize=14, fontweight="bold")

        cues = protocol.antisaccade_cues
        responses = protocol.antisaccade_responses

        if cues and responses:
            # Group responses by trial
            n_trials = len(cues)
            results = []
            for i, (cue_t, cue_x) in enumerate(cues):
                next_t = cues[i + 1][0] if i + 1 < n_trials else cue_t + 2.0
                trial_responses = [r for t, r in responses if cue_t <= t < next_t]
                if trial_responses:
                    mean_gaze = np.mean(trial_responses)
                    # Correct if looked opposite
                    correct = (cue_x > 0.5 and mean_gaze < 0.5) or (cue_x < 0.5 and mean_gaze > 0.5)
                    results.append(1 if correct else 0)
                else:
                    results.append(0)  # No response = error

            colors = ["#50dc8c" if r else "#ff5050" for r in results]
            ax.bar(range(len(results)), [1] * len(results), color=colors, edgecolor="#333")
            ax.set_xlabel("Trial #")
            ax.set_ylabel("Result")
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Error", "Correct"])
            ax.set_title(f"Antisaccade Trials — Error Rate: {report.scores.get('antisaccade_error', 0):.1%}")

            # Legend
            from matplotlib.patches import Patch
            ax.legend(
                handles=[Patch(color="#50dc8c", label="Correct"), Patch(color="#ff5050", label="Error")],
                fontsize=9,
            )
        else:
            ax.text(0.5, 0.5, "No antisaccade data", ha="center", va="center", fontsize=14, color="#888")
        ax.spines[["top", "right"]].set_visible(False)

        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    def _page_raw_ear(self, pdf: PdfPages, frames: List[EyeFrame]):
        """Page 6: Full session EAR with blink markers."""
        fig, ax = plt.subplots(figsize=(8.5, 5))
        fig.suptitle("Eye Aspect Ratio — Full Session", fontsize=14, fontweight="bold")

        face_frames = [f for f in frames if f.face_detected]
        if face_frames:
            t0 = face_frames[0].timestamp
            times = [f.timestamp - t0 for f in face_frames]
            left_ear = [f.left_ear for f in face_frames]
            right_ear = [f.right_ear for f in face_frames]

            ax.plot(times, left_ear, label="Left EAR", color="#5c9aff", linewidth=0.8, alpha=0.7)
            ax.plot(times, right_ear, label="Right EAR", color="#50dc8c", linewidth=0.8, alpha=0.7)

            # Blink markers
            blink_times = [f.timestamp - t0 for f in face_frames if f.blink]
            blink_ears = [
                (f.left_ear + f.right_ear) / 2.0 for f in face_frames if f.blink
            ]
            ax.scatter(
                blink_times, blink_ears,
                color="#ff5050", s=15, zorder=5, label="Blinks", marker="v",
            )

            ax.axhline(
                y=CONFIG["BLINK_EAR_THRESHOLD"], color="#ffbe3c",
                linestyle="--", alpha=0.5, label=f"Blink threshold ({CONFIG['BLINK_EAR_THRESHOLD']})",
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("EAR")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No face data recorded", ha="center", va="center", fontsize=14, color="#888")
        ax.spines[["top", "right"]].set_visible(False)

        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)
