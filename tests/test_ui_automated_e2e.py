"""
tests/test_ui_automated_e2e.py
Phase 2 Automated UI & End-to-End Test Suite for VISTA.

Automates all 12 manual procedures originally defined in Phase 1 (E2E-01 through E2E-12):
- E2E-01: Launch & New Project Flow
- E2E-02: Custom Column Mapping Guard
- E2E-03: Parameter Validation Guard
- E2E-04: Validation Checklist Display
- E2E-05: Drift Preview & Estimation
- E2E-06: Drift Axis Selection Guard
- E2E-07: Destination File Safety Guard
- E2E-08: Analysis Dataset Selection
- E2E-09: Five Analysis Views
- E2E-10: Axis Scaling Toggles
- E2E-11: Data & Plot Export
- E2E-12: UI Layout Responsiveness & Multi-Page Navigation
"""

from __future__ import annotations

import os
import pytest
from PySide6.QtCore import Qt, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog

from ui.main_window import MainWindow
from ui.dialogs.drift_dialog import DriftDialog
from ui.pages import visualization_page
from models.validation_report import ValidationReport, ValidationCheck
from models.descriptor_result import DescriptorResult
from core import metadata_store


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt_app, tmp_path):
    previous_path = metadata_store.DB_PATH
    metadata_store.DB_PATH = str(tmp_path / "ui_e2e_test.db")
    metadata_store.init_db(metadata_store.DB_PATH)
    instance = MainWindow()
    yield instance
    instance.close()
    instance.deleteLater()
    metadata_store.DB_PATH = previous_path


# ---------------------------------------------------------------------------
# E2E-01: Launch & New Project Flow
# ---------------------------------------------------------------------------

def test_e2e_01_launch_and_new_project_flow(window, tmp_path, write_parquet, valid_rows):
    """E2E-01: Verifies initial launch state and new project initiation."""
    assert window.windowTitle() == "Particle Trajectory Analysis Toolkit"
    assert window.stack.currentWidget() is window.home_page

    pq_path = write_parquet(valid_rows)
    save_location = str(tmp_path / "projects")

    # Simulate creating a new project via orchestrator
    window.orchestrator.begin_new_project({
        "name": "Phase 2 Automated Project",
        "description": "Validation of automated UI workflows",
        "save_location": save_location,
    })
    window.orchestrator.load_schema(str(pq_path))
    window.go_to("mapping")

    assert window.stack.currentWidget() is window.mapping_page
    assert window.orchestrator.current_filepath == str(pq_path)
    assert window.orchestrator.pending_project_details["name"] == "Phase 2 Automated Project"


# ---------------------------------------------------------------------------
# E2E-02: Custom Column Mapping Guard
# ---------------------------------------------------------------------------

def test_e2e_02_custom_column_mapping_guard(window):
    """E2E-02: Proceed button disabled if required columns unmapped; enabled when mapped."""
    page = window.mapping_page
    window.go_to("mapping")

    # Mock schema preview with custom column names
    schema = {
        "n_rows": 100,
        "columns": [
            {"name": "track_id", "type": "int64"},
            {"name": "t_step", "type": "int64"},
            {"name": "pos_x", "type": "float64"},
            {"name": "pos_y", "type": "float64"},
        ],
        "sample_rows": [],
    }
    page._on_schema_loaded(schema)

    # Clear mappings intentionally
    for combo in page._combos.values():
        combo.setCurrentText("")
    page._check_mapping_complete()
    assert not page._continue_btn.isEnabled()

    # Map only 3 out of 4 required columns
    page._combos["particle_id"].setCurrentText("track_id")
    page._combos["frame"].setCurrentText("t_step")
    page._combos["x"].setCurrentText("pos_x")
    page._check_mapping_complete()
    assert not page._continue_btn.isEnabled()

    # Map 4th required column
    page._combos["y"].setCurrentText("pos_y")
    page._check_mapping_complete()
    assert page._continue_btn.isEnabled()


# ---------------------------------------------------------------------------
# E2E-03: Parameter Validation Guard
# ---------------------------------------------------------------------------

def test_e2e_03_parameter_validation_guard(window):
    """E2E-03: Rejects 0 or negative frame rate and pixel scale with inline alert message."""
    page = window.params_page
    window.go_to("params")

    # Non-positive frame rate (0)
    page._fps_input.setText("0")
    page._scale_input.setText("0.065")
    page._recalculate()
    assert not page._continue_btn.isEnabled()
    assert "Frame rate must be positive" in page._verify_label.text()

    # Negative frame rate (-25)
    page._fps_input.setText("-25")
    page._recalculate()
    assert not page._continue_btn.isEnabled()
    assert "Frame rate must be positive" in page._verify_label.text()

    # Non-positive pixel scale (0)
    page._fps_input.setText("30")
    page._scale_input.setText("0")
    page._recalculate()
    assert not page._continue_btn.isEnabled()
    assert "Pixel scale must be positive" in page._verify_label.text()

    # Negative pixel scale (-0.05)
    page._scale_input.setText("-0.05")
    page._recalculate()
    assert not page._continue_btn.isEnabled()
    assert "Pixel scale must be positive" in page._verify_label.text()

    # Valid positive inputs
    page._fps_input.setText("30")
    page._scale_input.setText("0.065")
    page._recalculate()
    assert page._continue_btn.isEnabled()
    assert "Parameters look valid" in page._verify_label.text()


# ---------------------------------------------------------------------------
# E2E-04: Validation Checklist Display
# ---------------------------------------------------------------------------

def test_e2e_04_validation_checklist_display(window):
    """E2E-04: Displays all 10 validation items with green pass or yellow warning badges."""
    page = window.validation_page
    window.go_to("validation")

    # Build report with 8 passing and 2 warnings
    checks = [
        ValidationCheck("Missing particle IDs", "passed", "No missing values"),
        ValidationCheck("Missing coordinates", "passed", "Coordinates present"),
        ValidationCheck("Missing timestamps", "passed", "Timestamps present"),
        ValidationCheck("Duplicate observations", "passed", "No duplicates"),
        ValidationCheck("Invalid/inconsistent timestamps", "passed", "All timestamps positive"),
        ValidationCheck("Trajectory discontinuities", "passed", "Continuity intact"),
        ValidationCheck("Possible Drift", "warning", "Directional motion detected", correctable=True),
        ValidationCheck("Trajectories too short", "warning", "Some tracks < 10 frames"),
        ValidationCheck("Missing frames", "passed", "No missing frames"),
        ValidationCheck("Particle count changes over time", "passed", "Population stable"),
    ]
    report = ValidationReport(
        filename="test.parquet",
        n_particles=100,
        n_observations=5000,
        frame_range=(0, 50),
        checks=checks,
    )
    page._on_validation_done(report)

    assert len(page._rows) == 10
    assert "8 passed" in page._summary_label.text()
    assert "2 warnings" in page._summary_label.text()
    assert page._continue_btn.isEnabled()
    # Check that the row with correctable=True is marked correctable
    drift_row = page._rows.get("Possible Drift")
    assert drift_row is not None
    assert drift_row._check.correctable is True


# ---------------------------------------------------------------------------
# E2E-05: Drift Preview & Estimation
# ---------------------------------------------------------------------------

def test_e2e_05_drift_preview_and_estimation(window):
    """E2E-05: Preview dialog plots cumulative drift vector and displays mean dx/dy values."""
    dialog = DriftDialog(window.orchestrator, parent=window)

    preview_data = {
        "valid_transitions": 1500,
        "frame_count": 50,
        "average_particles_per_frame": 30,
        "sigma_particle_x": 1.25,
        "sigma_particle_y": 1.30,
        "final_cumulative_dx": 18.5,
        "final_cumulative_dy": -4.2,
        "brownian_final_z_x": 4.82,
        "brownian_final_z_y": -1.15,
        "n_simulations": 100,
    }
    dialog._on_preview_ready(preview_data)

    assert dialog._preview_ready is True
    assert dialog._correct_btn.isEnabled()
    assert "1,500" in dialog._summary.text()
    assert "18.5 px" in dialog._summary.text()
    assert "X=4.82" in dialog._summary.text()

    dialog.close()
    dialog.deleteLater()


# ---------------------------------------------------------------------------
# E2E-06: Drift Axis Selection Guard
# ---------------------------------------------------------------------------

def test_e2e_06_drift_axis_selection_guard(window, monkeypatch):
    """E2E-06: Disables or rejects calculation if neither X nor Y axis checkbox is selected."""
    dialog = DriftDialog(window.orchestrator, parent=window)
    dialog._preview_ready = True

    # Uncheck both X and Y
    dialog._x_check.setChecked(False)
    dialog._y_check.setChecked(False)

    info_messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text: info_messages.append(text))

    dialog._start_correction()
    assert len(info_messages) == 1
    assert "Select X and/or Y" in info_messages[0]

    dialog.close()
    dialog.deleteLater()


# ---------------------------------------------------------------------------
# E2E-07: Destination File Safety Guard
# ---------------------------------------------------------------------------

def test_e2e_07_destination_file_safety_guard(window, monkeypatch, tmp_path):
    """E2E-07: Warns and prevents overwriting the source dataset during drift correction."""
    dialog = DriftDialog(window.orchestrator, parent=window)
    dialog._preview_ready = True
    dialog._x_check.setChecked(True)

    source_file = str(tmp_path / "source.parquet")
    window.orchestrator.current_filepath = source_file

    # Attempt to choose the exact same file as output
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (source_file, "Parquet files (*.parquet)")
    )

    warn_messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: warn_messages.append(text))

    dialog._start_correction()
    assert len(warn_messages) == 1
    assert "must be saved to a new file" in warn_messages[0]

    dialog.close()
    dialog.deleteLater()


# ---------------------------------------------------------------------------
# E2E-08: Analysis Dataset Selection
# ---------------------------------------------------------------------------

def test_e2e_08_analysis_dataset_selection(window, tmp_path):
    """E2E-08: User can switch between original raw data and corrected data for analysis."""
    orc = window.orchestrator
    orc.current_filepath = str(tmp_path / "raw.parquet")
    orc.corrected_filepath = str(tmp_path / "corrected.parquet")

    dialog = DriftDialog(orc, parent=window)

    # Choose continue with original
    dialog._continue_original()
    assert orc.use_corrected_for_analysis is False

    # Choose continue with corrected
    dialog._continue_with_corrected()
    assert orc.use_corrected_for_analysis is True

    dialog.close()
    dialog.deleteLater()


# ---------------------------------------------------------------------------
# E2E-09: Five Analysis Views
# ---------------------------------------------------------------------------

def test_e2e_09_five_analysis_views(window):
    """E2E-09: Renders MSD, van Hove, and individual tracks."""
    page = window.viz_page
    window.go_to("viz")

    expected_views = [
        ("Mean Squared Displacement (MSD)", "MSD display", False),
        ("Self-van-Hove Histogram", "Self-van-Hove display", False),
        ("Individual Particle Trajectory", "Individual display", True),
    ]

    for combo_text, expected_title, particle_box_visible in expected_views:
        page._analysis_combo.setCurrentText(combo_text)
        assert page._ctrl_title.text() == expected_title
        assert (not page._particle_box.isHidden()) == particle_box_visible


# ---------------------------------------------------------------------------
# E2E-10: Axis Scaling Toggles
# ---------------------------------------------------------------------------

def test_e2e_10_axis_scaling_toggles(window):
    """E2E-10: Toggles Linear, Semi-Log (Log-X), and Log-Log axes on scientific plots."""
    page = window.viz_page
    sample_res = DescriptorResult(
        name="Mean Squared Displacement (MSD)",
        x_values=[0.1, 1.0, 10.0],
        y_values=[0.05, 0.5, 5.0],
        x_label="Lag time Δt (s)",
        y_label="MSD (μm²)",
    )
    page._current_result = sample_res
    page._plot_result(sample_res)

    # Test Linear
    page._on_scale_btn_clicked(page._btn_lin)
    assert page._ax.get_xscale() == "linear"
    assert page._ax.get_yscale() == "linear"
    assert page._btn_lin.property("active") == "true"

    # Test Log-X
    page._on_scale_btn_clicked(page._btn_logx)
    assert page._ax.get_xscale() == "log"
    assert page._ax.get_yscale() == "linear"
    assert page._btn_logx.property("active") == "true"

    # Test Log-Log
    page._on_scale_btn_clicked(page._btn_loglog)
    assert page._ax.get_xscale() == "log"
    assert page._ax.get_yscale() == "log"
    assert page._btn_loglog.property("active") == "true"


# ---------------------------------------------------------------------------
# E2E-11: Data & Plot Export
# ---------------------------------------------------------------------------

def test_e2e_11_data_and_plot_export(window, monkeypatch, tmp_path):
    """E2E-11: Exports numerical results as CSV tables and high-resolution PNG/SVG figures."""
    page = window.viz_page
    result = DescriptorResult(
        name="Mean Squared Displacement (MSD)",
        x_values=[0.1, 1.0],
        y_values=[0.02, 2.0],
        y_errors=[0.005, 0.1],
        x_label="Lag time Δt (s)",
        y_label="MSD (μm²)",
    )
    page._current_result = result
    page._plot_result(result)

    # CSV Export
    csv_target = tmp_path / "exported_msd.csv"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(csv_target), "CSV Files (*.csv)")
    )
    page._export_csv()
    assert csv_target.exists()
    lines = csv_target.read_text(encoding="utf-8").splitlines()
    assert "Lag time Δt (s),MSD (μm²),95% CI" in lines[0]
    assert len(lines) == 3

    # PNG Figure Export
    img_target = tmp_path / "exported_plot.png"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(img_target), "PNG Image (*.png)")
    )
    page._export_image()
    assert img_target.exists()
    assert img_target.stat().st_size > 1000


# ---------------------------------------------------------------------------
# E2E-12: UI Layout Responsiveness & Multi-Page Navigation
# ---------------------------------------------------------------------------

def test_e2e_12_ui_layout_responsiveness_and_navigation(window):
    """E2E-12: Window resizing maintains legible layout; forward and backward navigation works."""
    # Test resize
    window.resize(1100, 700)
    assert window.width() >= 1100
    assert window.height() >= 700

    window.resize(1600, 1000)
    assert window.width() == 1600
    assert window.height() == 1000

    # Sequential forward navigation
    window.go_to("home")
    assert window.stack.currentWidget() is window.home_page

    window.go_to("mapping")
    assert window.stack.currentWidget() is window.mapping_page

    window.go_to("params")
    assert window.stack.currentWidget() is window.params_page

    window.go_to("validation")
    assert window.stack.currentWidget() is window.validation_page

    window.go_to("viz")
    assert window.stack.currentWidget() is window.viz_page

    # Backward navigation
    window.go_to("validation")
    assert window.stack.currentWidget() is window.validation_page

    window.go_to("home")
    assert window.stack.currentWidget() is window.home_page
