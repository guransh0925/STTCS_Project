"""
tests/test_orchestrator.py
Phase 2 Orchestrator Test Suite for VISTA.

Tests the asynchronous bridge between UI and core analytical routines:
- Session lifecycle and project manifest persistence
- Asynchronous worker dispatch and Qt signal emissions
- Background drift analysis and progress updates
- Analytical metric runs with spatial unit conversions (μm, nm, px)
- Streaming particle ID extraction and single-particle trajectory isolation
- Error handling and exception routing to Qt signals
"""

from __future__ import annotations

import os
import json
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from orchestrator import Orchestrator
from core import metadata_store
from models.validation_report import ValidationReport
from models.descriptor_result import DescriptorResult


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def isolated_orchestrator(qt_app, tmp_path):
    previous_path = metadata_store.DB_PATH
    metadata_store.DB_PATH = str(tmp_path / "orchestrator_test.db")
    metadata_store.init_db(metadata_store.DB_PATH)
    orc = Orchestrator()
    yield orc
    orc._executor.shutdown(wait=False)
    metadata_store.DB_PATH = previous_path


def _wait_for_signal(signal, trigger_fn=None, timeout_ms=15000):
    """Wait for a Qt signal to be emitted, connecting prior to triggering."""
    loop = QEventLoop()
    received = []

    def _handler(*args):
        received.append(args if len(args) > 1 else (args[0] if args else True))
        loop.quit()

    signal.connect(_handler)
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(timeout_ms)

    if trigger_fn is not None:
        trigger_fn()

    loop.exec()
    assert len(received) > 0, f"Signal {signal} timed out after {timeout_ms}ms"
    return received[0]


# ---------------------------------------------------------------------------
# 1. Session State and Project Management
# ---------------------------------------------------------------------------

def test_orchestrator_initial_state(isolated_orchestrator):
    """Orchestrator starts with empty session state and clean defaults."""
    orc = isolated_orchestrator
    assert orc.current_filepath == ""
    assert orc.column_map == {}
    assert orc.params == {}
    assert orc.current_project_id is None
    assert orc.validation_report is None
    assert orc.corrected_filepath == ""
    assert orc.use_corrected_for_analysis is False
    assert orc.pending_project_details is None


def test_orchestrator_project_lifecycle(isolated_orchestrator):
    """begin_new_project registers pending details; cancel_pending_project resets cleanly."""
    orc = isolated_orchestrator
    details = {"name": "Test Run", "description": "Microscopy trial", "save_location": "D:/data"}
    orc.begin_new_project(details)
    assert orc.pending_project_details == details

    orc.cancel_pending_project()
    assert orc.pending_project_details is None
    assert orc.current_filepath == ""


def test_orchestrator_save_session_project(isolated_orchestrator, tmp_path, write_parquet, valid_rows):
    """Saving session project generates SQLite record and vista_project.json manifest."""
    orc = isolated_orchestrator
    pq_path = write_parquet(valid_rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    save_dir = tmp_path / "projects"
    save_dir.mkdir()
    orc.begin_new_project({
        "name": "Colloid Physics",
        "description": "2D colloidal diffusion",
        "save_location": str(save_dir),
    })

    saved_received = []
    orc.project_saved.connect(lambda: saved_received.append(True))

    params = {"frame_rate": 20.0, "pixel_scale": 0.05, "spatial_unit": "Micrometers (μm)"}
    orc.save_session_project(params)

    assert len(saved_received) == 1
    assert orc.current_project_id is not None

    # Check manifest file
    project_folder = save_dir / "Colloid Physics"
    manifest_file = project_folder / "vista_project.json"
    assert manifest_file.exists()

    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["name"] == "Colloid Physics"
    assert data["dataset_path"] == str(pq_path)
    assert data["params"]["frame_rate"] == 20.0


# ---------------------------------------------------------------------------
# 2. Asynchronous Ingestion & Validation
# ---------------------------------------------------------------------------

def test_orchestrator_load_schema_signal(isolated_orchestrator, write_parquet, valid_rows):
    """load_schema asynchronously parses Parquet file and emits schema_ready."""
    orc = isolated_orchestrator
    pq_path = write_parquet(valid_rows)

    schema = _wait_for_signal(
        orc.schema_ready,
        trigger_fn=lambda: orc.load_schema(str(pq_path)),
    )

    assert schema["n_rows"] == len(valid_rows)
    assert "columns" in schema
    col_names = [c["name"] for c in schema["columns"]]
    assert "particle" in col_names
    assert "frame" in col_names


def test_orchestrator_load_stats_signal(isolated_orchestrator, write_parquet, valid_rows):
    """load_stats asynchronously computes summary metrics and emits stats_ready."""
    orc = isolated_orchestrator
    pq_path = write_parquet(valid_rows)
    orc.current_filepath = str(pq_path)

    stats = _wait_for_signal(
        orc.stats_ready,
        trigger_fn=lambda: orc.load_stats({"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}),
    )

    assert stats["n_particles"] == 3
    assert stats["n_observations"] == len(valid_rows)
    assert stats["frame_min"] == 0
    assert stats["frame_max"] == 9


def test_orchestrator_run_validation_signal(isolated_orchestrator, write_parquet, valid_rows, params):
    """run_validation executes all checks on background thread and stores report."""
    orc = isolated_orchestrator
    pq_path = write_parquet(valid_rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    report = _wait_for_signal(
        orc.validation_done,
        trigger_fn=lambda: orc.run_validation(params),
    )

    assert isinstance(report, ValidationReport)
    assert orc.validation_report is report
    assert len(report.checks) == 10
    assert report.error_count == 0


# ---------------------------------------------------------------------------
# 3. Drift Analysis and Correction
# ---------------------------------------------------------------------------

def test_orchestrator_analyze_drift_and_progress(isolated_orchestrator, write_parquet):
    """analyze_drift executes Brownian simulation, emitting progress and preview."""
    orc = isolated_orchestrator
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 1.0, "y": 0.5},
        {"particle": 0, "frame": 2, "x": 2.0, "y": 1.0},
    ]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    progress_ticks = []
    orc.progress_update.connect(lambda pct, msg: progress_ticks.append((pct, msg)))

    preview = _wait_for_signal(
        orc.drift_preview_ready,
        trigger_fn=orc.analyze_drift,
    )

    assert preview["frame_count"] == 3
    assert preview["valid_transitions"] == 2
    assert pytest.approx(preview["final_cumulative_dx"], rel=1e-3) == 2.0
    assert len(progress_ticks) > 0


def test_orchestrator_apply_drift_correction(isolated_orchestrator, write_parquet, tmp_path):
    """apply_drift_correction writes corrected Parquet and updates corrected_filepath."""
    orc = isolated_orchestrator
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 2.0, "y": 1.0},
        {"particle": 0, "frame": 2, "x": 4.0, "y": 2.0},
    ]
    source_path = write_parquet(rows)
    out_path = tmp_path / "corrected.parquet"
    orc.current_filepath = str(source_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    result = _wait_for_signal(
        orc.drift_done,
        trigger_fn=lambda: orc.apply_drift_correction(
            str(out_path), frames_per_window=500, correct_x=True, correct_y=False
        ),
    )

    assert result["n_observations"] == 3
    assert orc.corrected_filepath == str(out_path)
    assert out_path.exists()


# ---------------------------------------------------------------------------
# 4. Descriptor Analysis Runs & Unit Scaling
# ---------------------------------------------------------------------------

def test_orchestrator_run_analysis_msd_micrometers(isolated_orchestrator, write_parquet):
    """run_analysis for MSD produces DescriptorResult with micrometers unit."""
    orc = isolated_orchestrator
    rows = [
        {"particle": 0, "frame": f, "x": float(f), "y": float(f)}
        for f in range(20)
    ]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    orc.params = {"frame_rate": 10.0, "pixel_scale": 0.1, "spatial_unit": "Micrometers (μm)"}

    res = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Mean Squared Displacement (MSD)"),
    )

    assert isinstance(res, DescriptorResult)
    assert res.name == "Mean Squared Displacement (MSD)"
    assert "μm²" in res.y_label
    assert len(res.x_values) > 0
    assert len(res.y_values) > 0


def test_orchestrator_run_analysis_msd_nanometers_scaling(isolated_orchestrator, write_parquet):
    """Nanometers unit selection scales MSD values by 1,000,000 (1000^2)."""
    orc = isolated_orchestrator
    rows = [{"particle": 0, "frame": f, "x": float(f), "y": float(f)} for f in range(20)]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    # Base run in micrometers
    orc.params = {"frame_rate": 10.0, "pixel_scale": 0.1, "spatial_unit": "Micrometers (μm)"}
    res_um = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Mean Squared Displacement (MSD)"),
    )

    # Run in nanometers
    orc.params = {"frame_rate": 10.0, "pixel_scale": 0.1, "spatial_unit": "Nanometers (nm)"}
    res_nm = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Mean Squared Displacement (MSD)"),
    )

    assert "nm²" in res_nm.y_label
    assert pytest.approx(res_nm.y_values[0] / res_um.y_values[0], rel=1e-4) == 1e6


def test_orchestrator_run_analysis_msd_pixels_scaling(isolated_orchestrator, write_parquet):
    """Pixels unit selection scales MSD values by (1 / pixel_scale)^2."""
    orc = isolated_orchestrator
    rows = [{"particle": 0, "frame": f, "x": float(f), "y": float(f)} for f in range(20)]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    scale = 0.05

    orc.params = {"frame_rate": 10.0, "pixel_scale": scale, "spatial_unit": "Pixels (px)"}
    res_px = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Mean Squared Displacement (MSD)"),
    )

    assert "px²" in res_px.y_label
    assert pytest.approx(res_px.y_values[0], rel=1e-4) == 2.0


def test_orchestrator_run_analysis_ngp_and_van_hove(isolated_orchestrator, write_parquet):
    """run_analysis for NGP and van-Hove formats outputs properly."""
    orc = isolated_orchestrator
    rows = [{"particle": 0, "frame": f, "x": float(f), "y": float(f)} for f in range(20)]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    orc.params = {"frame_rate": 10.0, "pixel_scale": 0.1, "spatial_unit": "Micrometers (μm)"}

    # NGP
    res_ngp = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Non-Gaussian Parameter (NGP)"),
    )
    assert res_ngp.y_label == "2D Non-Gaussian Parameter"

    # van-Hove
    res_vh = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_analysis("Self-van-Hove Histogram"),
    )
    assert "G_s(r,t)" in res_vh.y_label


# ---------------------------------------------------------------------------
# 5. Particle IDs and Individual Trajectories
# ---------------------------------------------------------------------------

def test_orchestrator_load_particle_ids(isolated_orchestrator, write_parquet, valid_rows):
    """load_particle_ids streams unique particle IDs in sorted order."""
    orc = isolated_orchestrator
    pq_path = write_parquet(valid_rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    res = _wait_for_signal(
        orc.particle_ids_ready,
        trigger_fn=orc.load_particle_ids,
    )

    assert res["filepath"] == str(pq_path)
    assert res["particle_ids"] == [0, 1, 2]


def test_orchestrator_run_particle_trajectory(isolated_orchestrator, write_parquet):
    """run_particle_trajectory extracts a single particle's coordinates in frame order."""
    orc = isolated_orchestrator
    rows = [
        {"particle": 5, "frame": 2, "x": 20.0, "y": 20.0},
        {"particle": 5, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 5, "frame": 1, "x": 10.0, "y": 10.0},
        {"particle": 9, "frame": 0, "x": 99.0, "y": 99.0},
    ]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    res = _wait_for_signal(
        orc.analysis_done,
        trigger_fn=lambda: orc.run_particle_trajectory(particle_id=5),
    )

    assert res.name == "Individual Particle Trajectory"
    assert res.metadata["particle_id"] == 5
    assert res.metadata["trajectory_frames"] == [0, 1, 2]
    assert res.x_values == [0.0, 10.0, 20.0]
    assert res.y_values == [0.0, 10.0, 20.0]


def test_orchestrator_run_particle_trajectory_missing_particle(isolated_orchestrator, write_parquet):
    """Requesting an unobserved particle ID emits error_occurred cleanly."""
    orc = isolated_orchestrator
    rows = [{"particle": 1, "frame": 0, "x": 0.0, "y": 0.0}]
    pq_path = write_parquet(rows)
    orc.current_filepath = str(pq_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    err = _wait_for_signal(
        orc.error_occurred,
        trigger_fn=lambda: orc.run_particle_trajectory(particle_id=999),
    )

    assert "No observations found for particle 999" in err


def test_orchestrator_error_signal_routing(isolated_orchestrator, tmp_path):
    """Unreadable file or schema failure routes cleanly to error_occurred signal."""
    orc = isolated_orchestrator
    bogus_path = str(tmp_path / "non_existent.parquet")

    err = _wait_for_signal(
        orc.error_occurred,
        trigger_fn=lambda: orc.load_schema(bogus_path),
    )

    assert len(err) > 0
