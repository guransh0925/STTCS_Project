"""
ui/dialogs/run_details_dialog.py
Modal dialog displaying comprehensive metadata, dataset parameters,
drift correction status, and analysis configuration for the active project.
"""

import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QTextEdit, QApplication
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from core import metadata_store


class RunDetailsDialog(QDialog):
    """
    Clean modal dialog presenting full analysis session details and metadata.
    Provides a copy-to-clipboard action for easy export to lab notebooks.
    """

    def __init__(self, orchestrator, viz_page=None, parent=None):
        super().__init__(parent)
        self._orc = orchestrator
        self._viz = viz_page

        self.setWindowTitle("Run Details & Configuration")
        self.setMinimumSize(660, 560)
        self.resize(720, 620)

        self.setStyleSheet(
            "QDialog { background-color: #FFFFFF; font-family: 'Inter', 'Segoe UI', sans-serif; } "
            "QLabel { background-color: transparent; } "
            "QFrame { background-color: #FFFFFF; }"
        )

        self._build_ui()
        self._populate_details()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(16)

        # ── Header ────────────────────────────────────────────
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(4)

        title = QLabel("Run Details & Configuration")
        title.setFont(QFont("Inter", 18, QFont.Bold))
        title.setStyleSheet("color: #111827;")

        subtitle = QLabel("Complete session metadata, dataset properties, and analysis configuration.")
        subtitle.setStyleSheet("color: #6B7280; font-size: 13px;")

        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col)
        header.addStretch()

        close_x = QPushButton("✕")
        close_x.setFixedSize(32, 32)
        close_x.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 16px; color: #6B7280; font-size: 13px; }"
            "QPushButton:hover { background: #F3F4F6; }"
        )
        close_x.clicked.connect(self.accept)
        header.addWidget(close_x)
        layout.addLayout(header)

        # ── Details Display Area ──────────────────────────────
        self._details_view = QTextEdit()
        self._details_view.setReadOnly(True)
        self._details_view.setStyleSheet(
            "QTextEdit { background-color: #FFFFFF; color: #1E293B; "
            "border: 1px solid #E5E7EB; border-radius: 8px; padding: 16px; "
            "font-family: 'Consolas', 'Courier New', monospace; font-size: 13px; line-height: 1.5; }"
        )
        layout.addWidget(self._details_view, 1)

        # ── Action Buttons ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._btn_copy = QPushButton("📋 Copy to Clipboard")
        self._btn_copy.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 6px; padding: 8px 16px; color: #374151; font-size: 13px; font-weight: 500; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_copy.clicked.connect(self._copy_to_clipboard)
        btn_row.addWidget(self._btn_copy)

        self._copy_status = QLabel("")
        self._copy_status.setStyleSheet("color: #16A34A; font-weight: 500; font-size: 12px;")
        btn_row.addWidget(self._copy_status)
        btn_row.addStretch()

        btn_close = QPushButton("Close")
        btn_close.setStyleSheet(
            "QPushButton { background: #3B5BDB; border: none; border-radius: 6px; padding: 8px 24px; color: white; font-weight: 600; font-size: 13px; }"
            "QPushButton:hover { background: #2F4AC7; }"
        )
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)

        layout.addLayout(btn_row)

    def _populate_details(self):
        lines = []

        # 1. Project Info
        project_name = "Untitled Session"
        project_desc = ""
        project_loc = ""
        if self._orc.current_project_id is not None:
            projects = metadata_store.get_recent_projects(50)
            proj = next((p for p in projects if p.get("id") == self._orc.current_project_id), None)
            if proj:
                project_name = proj.get("name", project_name)
                project_desc = proj.get("description", "")
                project_loc = proj.get("save_location", "")

        lines.append("=================================================================")
        lines.append(f"PROJECT: {project_name}")
        if project_desc:
            lines.append(f"Description: {project_desc}")
        if project_loc:
            lines.append(f"Save Location: {project_loc}")
        lines.append("=================================================================\n")

        # 2. Dataset Information
        raw_path = self._orc.current_filepath or "None"
        raw_name = os.path.basename(raw_path) if raw_path != "None" else "None"
        lines.append("[DATASET]")
        lines.append(f"  File Name:        {raw_name}")
        lines.append(f"  File Path:        {raw_path}")
        if os.path.exists(raw_path):
            size_mb = os.path.getsize(raw_path) / (1024 * 1024)
            lines.append(f"  File Size:        {size_mb:.2f} MB")

        drift_applied = bool(self._orc.use_corrected_for_analysis and self._orc.corrected_filepath)
        lines.append(f"  Drift Correction: {'Applied' if drift_applied else 'Not applied (Raw)'}")
        if drift_applied:
            lines.append(f"  Corrected File:   {self._orc.corrected_filepath}")
        lines.append("")

        # 3. Column Mapping
        col_map = self._orc.column_map or {}
        lines.append("[COLUMN MAPPING]")
        lines.append(f"  Particle ID:      {col_map.get('particle_id', 'particle')}")
        lines.append(f"  Frame Number:     {col_map.get('frame', 'frame')}")
        lines.append(f"  X Coordinate:     {col_map.get('x', 'x')}")
        lines.append(f"  Y Coordinate:     {col_map.get('y', 'y')}")
        lines.append("")

        # 4. Acquisition & Physical Parameters
        params = self._orc.params or {}
        fps = params.get("frame_rate")
        scale = params.get("pixel_scale")
        unit = params.get("spatial_unit", "Micrometers (μm)")
        coord = params.get("coord_system", "Cartesian (X, Y)")

        lines.append("[ACQUISITION PARAMETERS]")
        lines.append(f"  Frame Rate:       {fps} fps" if fps else "  Frame Rate:       Not specified")
        if fps:
            try:
                dt0 = 1.0 / float(fps)
                lines.append(f"  Frame Interval:   {dt0:.4f} s (Δt)")
            except (ValueError, ZeroDivisionError):
                pass
        lines.append(f"  Pixel Scale:      {scale} μm/pixel" if scale else "  Pixel Scale:      Not specified")
        lines.append(f"  Spatial Unit:     {unit}")
        lines.append(f"  Coordinate System:{coord}")
        lines.append("")

        # 5. Active Analysis State
        if self._viz:
            active_metric = self._viz._analysis_combo.currentText()
            lines.append("[ACTIVE ANALYSIS METRIC]")
            lines.append(f"  Selected Metric:  {active_metric}")
            if hasattr(self._viz, "_stat_combo") and self._viz._stat_combo:
                lines.append(f"  Statistic:        {self._viz._stat_combo.currentText()}")
            if hasattr(self._viz, "_subset_combo") and self._viz._subset_combo:
                lines.append(f"  Trajectory Subset:{self._viz._subset_combo.currentText()}")

            result = self._viz._current_result
            if result:
                counts = result.metadata.get("trajectory_counts", {})
                if counts:
                    lines.append(f"  Total Valid:      {counts.get('all', '—'):,}")
                    lines.append(f"  Long (≥9 frames): {counts.get('long', '—'):,}")
                fit_p = result.fit_params
                if fit_p and "alpha" in fit_p:
                    alpha_str = f"{fit_p['alpha']:.3f}"
                    if fit_p.get("alpha_stderr"):
                        alpha_str += f" ± {fit_p['alpha_stderr']:.3f}"
                    lines.append(f"  Fitted Exponent α:{alpha_str}")
                    if fit_p.get("r_squared") is not None:
                        lines.append(f"  Fit R²:           {fit_p['r_squared']:.4f}")
                    if "fit_min" in fit_p and "fit_max" in fit_p:
                        lines.append(f"  Fit Range Δt (s): [{fit_p['fit_min']:.3f}, {fit_p['fit_max']:.3f}]")

        self._details_view.setPlainText("\n".join(lines))

    def _copy_to_clipboard(self):
        text = self._details_view.toPlainText()
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        self._copy_status.setText("✓ Copied to clipboard!")
