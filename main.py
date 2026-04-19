"""
Neurological Eye Tracker — Entry Point.

Runs the eye tracking application with two modes:
  - Default: overlay + dashboard with real-time tracking
  - Protocol: launches a 90-second clinical test, then generates a PDF report

Uses a QThread worker to run the tracker and biomarker engine in the
background, streaming results to the PyQt6 overlay. OpenCV dashboard
display runs on the main thread via QTimer (required on macOS).
"""

import argparse
import os
import signal
import sys
import time
import threading

import cv2
import numpy as np
from PyQt6.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication

from biomarkers import BiomarkerEngine, BiomarkerReport
from config import CONFIG
from dashboard import LiveDashboard
from logger import DataLogger
from overlay import OverlayPanel, WorkerSignals
from protocol import ProtocolRunner
from report import ReportGenerator
from tracker import EyeTracker, EyeFrame


class TrackerWorker(QThread):
    """
    Background worker thread running eye tracker + biomarker engine.

    Captures frames from the webcam, processes them through EyeTracker
    and BiomarkerEngine, logs data to CSV, draws dashboard overlays,
    and emits Qt signals for the overlay and dashboard display.

    OpenCV imshow is NOT called here — frames are emitted to the main
    thread for display (macOS requires GUI calls on main thread).
    """

    # Signal to send rendered dashboard frames to the main thread
    frame_ready = pyqtSignal(object)

    def __init__(
        self,
        signals: WorkerSignals,
        camera_index: int,
        csv_path: str,
        show_dashboard: bool,
        run_protocol: bool,
        patient_age: int = 30,
        patient_gender: str = "unknown",
        run_calibration: bool = False,
    ):
        super().__init__()
        self.signals = signals
        self._camera_index = camera_index
        self._csv_path = csv_path
        self._show_dashboard = show_dashboard
        self._run_protocol = run_protocol
        self._patient_age = patient_age
        self._patient_gender = patient_gender
        self._run_calibration = run_calibration
        self._running = True
        self._protocol_runner = None
        self._protocol_launched = False
        self._dashboard_active = show_dashboard

    def request_protocol(self):
        """External request to start the protocol (from overlay button)."""
        self._run_protocol = True

    def close_dashboard(self):
        """Signal that the dashboard was closed by user."""
        self._dashboard_active = False

    def stop(self):
        """Signal the worker to stop."""
        self._running = False

    def run(self):
        """Main worker loop: capture → track → analyze → draw → emit → log."""
        tracker = EyeTracker()
        engine = BiomarkerEngine(
            patient_age=self._patient_age,
            patient_gender=self._patient_gender,
        )
        logger = DataLogger(self._csv_path)
        dashboard = LiveDashboard() if self._show_dashboard else None
        report_gen = ReportGenerator()

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            print(f"ERROR: Cannot open camera {self._camera_index}")
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["DASHBOARD_WIDTH"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["DASHBOARD_HEIGHT"])

        fps_counter = 0
        fps_timer = time.time()
        current_fps = 0.0
        start_time = time.time()
        report = BiomarkerReport()
        last_report_time = 0.0

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # ── Mirror horizontally (so LEFT/RIGHT match user) ──
                frame = cv2.flip(frame, 1)

                # ── Track ───────────────────────────────────────────
                ef = tracker.process(frame)

                # ── Biomarkers (compute every ~100ms) ───────────────
                now = time.time()
                if now - last_report_time >= 0.1:
                    report = engine.compute(tracker.history)
                    last_report_time = now
                    self.signals.report.emit(report)

                # ── Emit eye frame ──────────────────────────────────
                self.signals.eye_frame.emit(ef)

                # ── Protocol ────────────────────────────────────────
                target_x = None
                if self._run_protocol and not self._protocol_launched:
                    elapsed = now - start_time
                    if elapsed >= 10.0 or not self._show_dashboard:
                        self._protocol_runner = ProtocolRunner()
                        self._protocol_runner.start()
                        self._protocol_launched = True

                if self._protocol_runner and self._protocol_runner.is_active:
                    frame, target_x = self._protocol_runner.update(frame, ef)
                    if target_x is not None:
                        engine.set_pursuit_target(target_x)

                    # Record convergence data
                    if ef.face_detected:
                        step = self._protocol_runner.current_step
                        if step and step.value == "Convergence":
                            div = abs(ef.left_iris_x - ef.right_iris_x)
                            engine.record_convergence(div)

                if (
                    self._protocol_runner
                    and self._protocol_runner.is_complete
                    and not hasattr(self, "_report_generated")
                ):
                    # Process antisaccade trials
                    pr = self._protocol_runner.results
                    for i, (ct, cx) in enumerate(pr.antisaccade_cues):
                        resps = [rx for rt, rx in pr.antisaccade_responses if rt >= ct and rt < ct + 2.0]
                        if resps:
                            engine.record_antisaccade_trial(cx, np.mean(resps))

                    # Recompute final report
                    final_report = engine.compute(tracker.history)

                    # Generate PDF
                    pdf_path = os.path.join(os.path.dirname(self._csv_path) or ".", "protocol_report.pdf")
                    report_gen.generate(
                        pr, final_report, list(tracker.history), pdf_path,
                    )
                    self.signals.protocol_done.emit(pdf_path)
                    print(f"Report saved: {pdf_path}")
                    self._report_generated = True

                # ── Log ─────────────────────────────────────────────
                logger.log(ef, report)

                # ── Dashboard frame (draw overlays, emit to main thread)
                if dashboard and self._dashboard_active:
                    display_frame = dashboard.update(
                        frame, ef, report, current_fps,
                        tracker.blink_count, tracker.saccade_count,
                    )
                    # Emit frame for main-thread display
                    self.frame_ready.emit(display_frame.copy())

                # ── FPS ─────────────────────────────────────────────
                fps_counter += 1
                elapsed_fps = time.time() - fps_timer
                if elapsed_fps >= 1.0:
                    current_fps = fps_counter / elapsed_fps
                    fps_counter = 0
                    fps_timer = time.time()
                    self.signals.fps.emit(current_fps)

        finally:
            logger.flush()
            logger.close()
            cap.release()
            tracker.release()


class DashboardDisplay:
    """
    Handles OpenCV imshow on the main thread.

    Receives frames from the worker thread and displays them.
    Must be called from the main thread on macOS.
    """

    WINDOW_NAME = "Neuro Eye Tracker — Dashboard"

    def __init__(self):
        self._latest_frame = None
        self._lock = threading.Lock()
        self._active = True

    def receive_frame(self, frame):
        """Receive a rendered frame from the worker (called via signal)."""
        with self._lock:
            self._latest_frame = frame

    def display_tick(self):
        """Called on main thread via QTimer to show the latest frame."""
        if not self._active:
            return

        with self._lock:
            frame = self._latest_frame

        if frame is not None:
            cv2.imshow(self.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.close()

    def close(self):
        """Close the OpenCV window."""
        self._active = False
        try:
            cv2.destroyWindow(self.WINDOW_NAME)
        except Exception:
            pass

    @property
    def is_active(self):
        return self._active


def main():
    """Entry point for the Neurological Eye Tracker."""
    parser = argparse.ArgumentParser(description="Neurological Eye Tracker")
    parser.add_argument("--camera", type=int, default=CONFIG["CAMERA_INDEX"], help="Camera index")
    parser.add_argument("--output", type=str, default="eye_data.csv", help="CSV output path")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip OpenCV window")
    parser.add_argument("--protocol", action="store_true", help="Run clinical protocol")
    parser.add_argument("--age", type=int, default=30, help="Patient age for normative comparison")
    parser.add_argument("--gender", type=str, default="unknown", choices=["male", "female", "unknown"],
                        help="Patient gender for normative comparison")
    parser.add_argument("--calibrate", action="store_true", help="Run 9-point gaze calibration first")
    args = parser.parse_args()

    from config import get_age_group
    age_grp = get_age_group(args.age)

    print("=" * 50)
    print("  Neurological Eye Tracker")
    print("=" * 50)
    print(f"  Patient:    age {args.age} ({age_grp}), {args.gender}")
    print(f"  Overlay:    always-on-top panel")
    print(f"  Dashboard:  OpenCV window (Q to close)")
    print(f"  Protocol:   python main.py --protocol")
    print(f"  Calibrate:  python main.py --calibrate")
    print(f"  Quit:       Ctrl+C")
    print(f"  Toggle:     Cmd+Shift+E (Mac) / Ctrl+Shift+E")
    print("=" * 50)
    print(f"  Norms:      {age_grp} age group")
    print(f"  {CONFIG['DISCLAIMER']}")
    print("=" * 50)
    print()

    # ── Qt Application ──────────────────────────────────────────────
    app = QApplication(sys.argv)

    # ── Signals ─────────────────────────────────────────────────────
    signals = WorkerSignals()

    # ── Overlay ─────────────────────────────────────────────────────
    overlay = OverlayPanel()
    signals.report.connect(overlay.update_report)
    signals.eye_frame.connect(overlay.update_eye_frame)
    signals.fps.connect(overlay.update_fps)
    signals.protocol_done.connect(overlay.show_protocol_done)

    # ── Worker ──────────────────────────────────────────────────────
    worker = TrackerWorker(
        signals=signals,
        camera_index=args.camera,
        csv_path=args.output,
        show_dashboard=not args.no_dashboard,
        run_protocol=args.protocol,
        patient_age=args.age,
        patient_gender=args.gender,
        run_calibration=args.calibrate,
    )

    # Protocol button → worker
    overlay.protocol_requested.connect(worker.request_protocol)

    # ── Dashboard (main-thread OpenCV display) ──────────────────────
    dashboard_display = None
    if not args.no_dashboard:
        dashboard_display = DashboardDisplay()
        worker.frame_ready.connect(dashboard_display.receive_frame)

        # QTimer drives cv2.imshow on the main thread (~30fps)
        cv_timer = QTimer()
        cv_timer.timeout.connect(dashboard_display.display_tick)
        cv_timer.start(33)  # ~30 FPS

    # ── Clean shutdown ──────────────────────────────────────────────
    def shutdown():
        print("\nShutting down...")
        worker.stop()
        worker.wait(5000)
        if dashboard_display:
            dashboard_display.close()
        cv2.destroyAllWindows()
        app.quit()

    # Handle Ctrl+C
    signal.signal(signal.SIGINT, lambda *_: shutdown())

    # Also quit when overlay is closed
    app.aboutToQuit.connect(lambda: worker.stop())

    # Timer to allow Python signal handling in Qt event loop
    sig_timer = QTimer()
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start(100)

    # ── Launch ──────────────────────────────────────────────────────
    worker.start()
    overlay.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
