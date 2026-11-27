"""Drift analysis, Gaussian Brownian comparison, and optional correction dialog."""
import os

import numpy as np
import matplotlib.pyplot as plt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame,
    QWidget, QCheckBox, QFileDialog, QMessageBox, QProgressBar, QSpinBox,
)
from PySide6.QtCore import Qt
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg


class DriftDialog(QDialog):
    """Preview drift first; only write a corrected file after explicit user choice."""

    def __init__(self, orchestrator, parent=None):
        super().__init__(parent)
        self._orc = orchestrator
        self._preview_canvas = None
        self._result_canvas = None
        self._preview_ready = False
        self._correction_ready = False
        # Raw per-frame arrays stored after analyze_drift completes so that
        # _recompute_preview can re-apply windowing without re-reading the file.
        self._sum_dx_arr = None
        self._sum_dy_arr = None
        self._count_arr  = None
        self._mean_dx_arr = None
        self._mean_dy_arr = None
        self._active_fig = None   # track current preview figure for cleanup
        self.setModal(True)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; }")
        self.setWindowTitle("Drift analysis and correction")
        self.resize(1100, 790)
        self._build()
        self._connect_signals()
        self._set_busy(True, "Calculating observed drift and simulating Brownian motion…")
        self._orc.analyze_drift()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)
        title = QLabel("Drift analysis and Brownian comparison")
        title.setStyleSheet("font-size: 20px; font-weight: 700; color: #212529;")
        root.addWidget(title)
        self._description = QLabel(
            "The preview uses consecutive observations of the same particle. The null model uses "
            "zero-mean Gaussian displacement increments with the measured single-particle standard "
            "deviations and the average number of valid particles per frame."
        )
        self._description.setWordWrap(True)
        self._description.setStyleSheet("color: #495057;")
        root.addWidget(self._description)

        self._status = QLabel("Preparing drift analysis…")
        self._status.setStyleSheet("color: #495057; padding: 5px;")
        root.addWidget(self._status)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        root.addWidget(self._progress)

        self._plot_holder = QWidget()
        self._plot_layout = QVBoxLayout(self._plot_holder)
        self._plot_layout.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._plot_holder, 1)

        self._summary = QLabel("Summary will appear after analysis.")
        self._summary.setWordWrap(True)
        self._summary.setStyleSheet("background: #F8F9FA; border: 1px solid #DEE2E6; border-radius: 6px; padding: 10px;")
        root.addWidget(self._summary)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Apply correction to:"))
        self._x_check = QCheckBox("X coordinate")
        self._y_check = QCheckBox("Y coordinate")
        self._x_check.setChecked(True)
        self._y_check.setChecked(True)
        controls.addWidget(self._x_check)
        controls.addWidget(self._y_check)
        controls.addStretch(1)
        controls.addWidget(QLabel("Window size (frames):"))
        self._window_spin = QSpinBox()
        self._window_spin.setRange(1, 1_000_000)
        self._window_spin.setValue(500)
        self._window_spin.setToolTip("Number of frames per drift-correction window")
        controls.addWidget(self._window_spin)
        self._update_graphs_btn = QPushButton("Update graphs")
        self._update_graphs_btn.setEnabled(False)
        self._update_graphs_btn.setToolTip("Re-draw preview using the current window size")
        self._update_graphs_btn.clicked.connect(self._recompute_preview)
        controls.addWidget(self._update_graphs_btn)
        root.addLayout(controls)

        note = QLabel(
            "Correction is optional. The original dataset is never overwritten. If you continue "
            "without correction, metric analysis uses the original file. The Gaussian comparison is "
            "a reference model, not proof that observed drift is instrument drift."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #1C4E80; background: #E7F5FF; padding: 8px; border-radius: 5px;")
        root.addWidget(note)

        buttons = QHBoxLayout()
        self._original_btn = QPushButton("Continue with original data")
        self._original_btn.clicked.connect(self._continue_original)
        self._correct_btn = QPushButton("Correct selected axes and save…")
        self._correct_btn.setEnabled(False)
        self._correct_btn.clicked.connect(self._start_correction)
        self._continue_btn = QPushButton("Use corrected file for metric analysis →")
        self._continue_btn.setEnabled(False)
        self._continue_btn.clicked.connect(self._continue_with_corrected)
        buttons.addWidget(self._original_btn)
        buttons.addStretch(1)
        buttons.addWidget(self._correct_btn)
        buttons.addWidget(self._continue_btn)
        root.addLayout(buttons)

    def _connect_signals(self):
        self._orc.drift_preview_ready.connect(self._on_preview_ready)
        self._orc.drift_done.connect(self._on_correction_done)
        self._orc.progress_update.connect(self._on_progress)
        self._orc.drift_error.connect(self._on_error)

    def _set_busy(self, busy, message=None):
        if message:
            self._status.setText(message)
        self._progress.setVisible(busy)
        self._original_btn.setEnabled(not busy)
        self._correct_btn.setEnabled((not busy) and self._preview_ready and not self._correction_ready)
        self._continue_btn.setEnabled((not busy) and self._correction_ready)
        self._update_graphs_btn.setEnabled((not busy) and self._preview_ready)

    def _on_progress(self, pct, message):
        self._progress.setValue(max(0, min(100, int(pct))))
        self._status.setText(message)

    def _on_preview_ready(self, result):
        fig = result.get("preview_figure")
        if fig is not None:
            self._preview_canvas = FigureCanvasQTAgg(fig)
            self._plot_layout.addWidget(self._preview_canvas)
            self._active_fig = fig
        self._preview_ready = True
        # Store raw per-frame arrays so _recompute_preview can re-apply
        # any window size instantly without re-reading the parquet file.
        self._sum_dx_arr  = result.get("sum_dx_arr")
        self._sum_dy_arr  = result.get("sum_dy_arr")
        self._count_arr   = result.get("count_arr")
        self._mean_dx_arr = result.get("mean_dx_arr")
        self._mean_dy_arr = result.get("mean_dy_arr")
        self._summary.setText(
            f"Valid consecutive transitions: {result.get('valid_transitions', 0):,}    |    "
            f"Frames: {result.get('frame_count', 0):,}    |    "
            f"Average valid particles per transition frame: {result.get('average_particles_per_frame', 0):,}\n"
            f"Final observed cumulative drift: X={result.get('final_cumulative_dx', 0):.4g} px, "
            f"Y={result.get('final_cumulative_dy', 0):.4g} px\n"
            f"Final cumulative Z vs Gaussian null (descriptive): "
            f"X={result.get('brownian_final_z_x', 0):.2f}, Y={result.get('brownian_final_z_y', 0):.2f} "
            f"({result.get('n_simulations', 100)} simulations)"
        )
        self._set_busy(False, "Preview ready. Choose whether to correct X, Y, both, or neither.")
        self._correct_btn.setEnabled(True)

    def _recompute_preview(self):
        """Re-draw the preview plot using the current window size (pure numpy, no file I/O)."""
        if self._sum_dx_arr is None:
            return

        sum_dx  = self._sum_dx_arr
        sum_dy  = self._sum_dy_arr
        counts  = self._count_arr
        mean_dx = self._mean_dx_arr
        mean_dy = self._mean_dy_arr
        n_frames = len(mean_dx)
        frames   = np.arange(n_frames)

        # Apply windowed smoothing with the chosen window size
        w = max(1, self._window_spin.value())
        smoothed_dx = np.empty_like(mean_dx)
        smoothed_dy = np.empty_like(mean_dy)
        for win_start in range(0, n_frames, w):
            win_end = min(win_start + w, n_frames)
            total   = int(counts[win_start:win_end].sum())
            if total > 0:
                smoothed_dx[win_start:win_end] = float(sum_dx[win_start:win_end].sum()) / total
                smoothed_dy[win_start:win_end] = float(sum_dy[win_start:win_end].sum()) / total
            else:
                smoothed_dx[win_start:win_end] = 0.0
                smoothed_dy[win_start:win_end] = 0.0

        obs_cum_x = np.cumsum(mean_dx)
        obs_cum_y = np.cumsum(mean_dy)
        win_cum_x = np.cumsum(smoothed_dx)
        win_cum_y = np.cumsum(smoothed_dy)

        # Build new figure
        if self._active_fig is not None:
            plt.close(self._active_fig)
        fig, axes = plt.subplots(2, 2, figsize=(10, 5), constrained_layout=True)
        axes[0, 0].plot(frames, mean_dx, lw=0.7, color="#1C7ED6")
        axes[0, 0].set_title("Mean Δx per frame", fontsize=9)
        axes[0, 0].set_ylabel("Δx (px/frame)", fontsize=8)
        axes[0, 1].plot(frames, mean_dy, lw=0.7, color="#E8590C")
        axes[0, 1].set_title("Mean Δy per frame", fontsize=9)
        axes[0, 1].set_ylabel("Δy (px/frame)", fontsize=8)
        axes[1, 0].plot(frames, obs_cum_x, lw=0.9, color="#1C7ED6", label="Observed")
        axes[1, 0].plot(frames, win_cum_x, lw=1.2, color="#0A4B8C", ls="--", label=f"Windowed (w={w})")
        axes[1, 0].set_title("Cumulative X drift", fontsize=9)
        axes[1, 0].set_ylabel("Cumul. X (px)", fontsize=8)
        axes[1, 0].legend(fontsize=7, loc="best")
        axes[1, 1].plot(frames, obs_cum_y, lw=0.9, color="#E8590C", label="Observed")
        axes[1, 1].plot(frames, win_cum_y, lw=1.2, color="#A0300A", ls="--", label=f"Windowed (w={w})")
        axes[1, 1].set_title("Cumulative Y drift", fontsize=9)
        axes[1, 1].set_ylabel("Cumul. Y (px)", fontsize=8)
        axes[1, 1].legend(fontsize=7, loc="best")
        for ax in axes.flat:
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            ax.set_xlabel("Frame", fontsize=8)
            ax.tick_params(labelsize=7)
        fig.suptitle(f"Drift preview — window size: {w} frames", fontsize=10)
        self._active_fig = fig

        # Swap canvas
        while self._plot_layout.count():
            item = self._plot_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._preview_canvas = FigureCanvasQTAgg(fig)
        self._plot_layout.addWidget(self._preview_canvas)

    def _start_correction(self):
        if not self._x_check.isChecked() and not self._y_check.isChecked():
            QMessageBox.information(self, "Choose an axis", "Select X and/or Y, or use 'Continue with original data'.")
            return
        source = self._orc.current_filepath
        base, ext = os.path.splitext(source)
        suggested = base + "_drift_corrected" + (ext or ".parquet")
        output, _ = QFileDialog.getSaveFileName(self, "Save corrected Parquet file", suggested, "Parquet files (*.parquet)")
        if not output:
            return
        if not output.lower().endswith(".parquet"):
            output += ".parquet"
        if os.path.abspath(output) == os.path.abspath(source):
            QMessageBox.warning(self, "Choose a new file", "The corrected data must be saved to a new file.")
            return
        self._set_busy(True, "Applying drift correction and writing a new Parquet file…")
        self._orc.apply_drift_correction(
            output, frames_per_window=self._window_spin.value(),
            correct_x=self._x_check.isChecked(), correct_y=self._y_check.isChecked(),
        )

    def _on_correction_done(self, result):
        # Replace whatever is in the plot area with the before/after figures
        # produced by the correction run — these reflect the actual window size
        # used, so the user can see how their chosen window affected the result.
        self._correction_ready = True
        self._progress.setVisible(False)

        # Clear existing plot widgets
        while self._plot_layout.count():
            item = self._plot_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        fig_before = result.get("before_figure")
        fig_after  = result.get("after_figure")
        if fig_before is not None:
            self._plot_layout.addWidget(FigureCanvasQTAgg(fig_before))
        if fig_after is not None:
            self._plot_layout.addWidget(FigureCanvasQTAgg(fig_after))

        dv = result.get("drift_vector", (0.0, 0.0))
        w  = self._window_spin.value()
        axes_str = (
            ("X and Y" if result.get("correct_x") and result.get("correct_y")
             else ("X only" if result.get("correct_x") else "Y only"))
        )
        self._status.setText(
            "Corrected file saved. Choose whether metric analysis should use it or the original data."
        )
        self._summary.setText(
            f"Saved: {result.get('output_file', self._orc.corrected_filepath)}\n"
            f"Rows written: {result.get('n_observations', 0):,}    |    "
            f"Axes corrected: {axes_str}    |    Window size: {w} frames\n"
            f"Mean drift vector removed — X: {dv[0]:.4g} px/frame,  Y: {dv[1]:.4g} px/frame"
        )
        self._original_btn.setEnabled(True)
        self._correct_btn.setEnabled(False)
        self._continue_btn.setEnabled(True)

    def _on_error(self, message):
        self._set_busy(False, "Drift operation failed. The original data has not been intentionally overwritten.")
        QMessageBox.critical(self, "Drift analysis/correction failed", message)

    def _continue_original(self):
        self._orc.corrected_filepath = ""
        self._orc.use_corrected_for_analysis = False
        self.reject()

    def _continue_with_corrected(self):
        self._orc.use_corrected_for_analysis = True
        self.accept()
