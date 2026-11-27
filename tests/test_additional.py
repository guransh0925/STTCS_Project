import os
import pytest
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from core import data_manager, validator, preprocessor, metadata_store, analysis_engine_wrapper, trajectory_stream

# ---------------------------------------------------
# Basic data manager test
# ---------------------------------------------------

def test_data_manager_inspect_schema_empty(tmp_path):
    """inspect_schema should handle an empty Parquet file gracefully."""
    empty_path = tmp_path / "empty.parquet"
    df = pd.DataFrame(columns=["particle", "frame", "x", "y", "mass"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), empty_path)
    result = data_manager.inspect_schema(str(empty_path))
    assert result["n_rows"] == 0
    assert result["sample_rows"] == []

# ---------------------------------------------------
# Preprocessor drift analysis
# ---------------------------------------------------

def test_preprocessor_analyze_drift_basic(write_parquet):
    """A simple linear drift should be detected correctly."""
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 1.0, "y": 1.0},
        {"particle": 0, "frame": 2, "x": 2.0, "y": 2.0},
    ]
    path = write_parquet(rows)
    column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    drift = preprocessor.analyze_drift(str(path), column_map)
    # After two consecutive transitions the cumulative drift should be 2.0 on each axis
    assert pytest.approx(drift["final_cumulative_dx"], rel=1e-3) == 2.0
    assert pytest.approx(drift["final_cumulative_dy"], rel=1e-3) == 2.0

# ---------------------------------------------------
# Preprocessor drift correction (error case)
# ---------------------------------------------------

def test_preprocessor_apply_drift_correction_invalid(write_parquet, tmp_path):
    """Applying drift correction with non‑consecutive frames raises ValueError."""
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 2, "x": 2.0, "y": 2.0},
    ]
    path = write_parquet(rows)
    out_path = tmp_path / "out.parquet"
    column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    with pytest.raises(ValueError):
        preprocessor.apply_drift_correction(str(path), str(out_path), column_map)

# ---------------------------------------------------
# MetadataStore persistence test
# ---------------------------------------------------

def test_metadata_store_save_and_retrieve(tmp_path):
    """Create a temporary DB, save a project, and retrieve it via find_project_by_location."""
    db_path = tmp_path / "test.db"
    metadata_store.init_db(str(db_path))
    project_id = metadata_store.save_project(name="demo", description="demo desc", save_location=str(db_path))
    assert isinstance(project_id, int) and project_id > 0
    proj = metadata_store.find_project_by_location(str(db_path))
    assert proj is not None
    assert proj["name"] == "demo"

# ---------------------------------------------------
# TrajectoryStream gap handling (using PrevRowTracker directly)
# ---------------------------------------------------

def test_trajectory_stream_gap_handling(write_parquet):
    rows = [
        {"particle": 1, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 1, "frame": 2, "x": 2.0, "y": 2.0},
    ]
    path = write_parquet(rows)
    pf = pq.ParquetFile(str(path))
    ids = trajectory_stream.collect_particle_ids(pf, "particle")
    tracker = trajectory_stream.PrevRowTracker(ids)
    p_arr = np.array([1, 1])
    f_arr = np.array([0, 2])
    x_arr = np.array([0.0, 2.0])
    y_arr = np.array([0.0, 2.0])
    _, _, _, gaps, _, _ = tracker.update(p_arr, f_arr, x_arr, y_arr)
    # The second row references the first, gap should be 2 frames
    assert gaps[0] == 2

# ---------------------------------------------------
# Validator duplicate‑track detection
# ---------------------------------------------------

def test_validator_duplicate_tracks(write_parquet, column_map, params):
    rows = [
        {"particle": 5, "frame": 1, "x": 0.0, "y": 0.0},
        {"particle": 5, "frame": 1, "x": 1.0, "y": 1.0},
    ]
    path = write_parquet(rows)
    report = validator.run_validation(str(path), column_map, params)
    # Look for any check whose name mentions duplicate observations and is not passed
    duplicate_checks = [c for c in report.checks if 'duplicate' in c.name.lower()]
    assert any(c.status != 'passed' for c in duplicate_checks)

# Duplicate‑track block already covered above – no further checks needed

# ---------------------------------------------------
# End‑to‑end mini workflow test
# ---------------------------------------------------

def test_workflow_integration(write_parquet, column_map, params):
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 1.0, "y": 1.0},
    ]
    path = write_parquet(rows)
    stats = data_manager.get_dataset_stats(str(path), column_map)
    vreport = validator.run_validation(str(path), column_map, params)
    assert vreport.error_count == 0
    summary = analysis_engine_wrapper.run_analysis(str(path), params)
    # Verify that analysis produced a summary dictionary with expected keys
    assert isinstance(summary, dict)
    # Verify that the summary contains expected high‑level results
    assert isinstance(summary, dict)
    # The analysis currently returns trajectory counts and a statistic description
    assert 'trajectory_counts' in summary
    assert isinstance(summary['trajectory_counts'], dict)
    assert 'all' in summary['trajectory_counts']
    # Initialize a temporary file-based SQLite DB for metadata operations
    import tempfile, os
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    metadata_store.init_db(db_path)
    # Save a project record and verify retrieval
    proj_id = metadata_store.save_project(name='tmp', description='tmp project', save_location=str(path))
    proj = metadata_store.find_project_by_location(str(path))
    assert proj is not None
    assert proj['id'] == proj_id

# ---------------------------------------------------
# UI smoke import test
# ---------------------------------------------------

def test_ui_smoke_import():
    from ui.main_window import MainWindow  # noqa: F401
