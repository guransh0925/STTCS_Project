# tests for preprocessor edge cases and progress callbacks
import pytest
import numpy as np
import pandas as pd

import pandas as pd
from core import preprocessor

# Helper progress collector
class Collector:
    def __init__(self):
        self.calls = []
    def __call__(self, percent, message):
        self.calls.append((percent, message))

# ---------------------------------------------------
# 1️⃣ Negative / non‑integer frame values raise ValueError
# ---------------------------------------------------
def test_analyze_drift_negative_frame(write_parquet):
    rows = [
        {"particle": 0, "frame": -1, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 0, "x": 1.0, "y": 1.0},
    ]
    path = write_parquet(rows)
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    with pytest.raises(ValueError, match="Frame values must be non-negative"):
        preprocessor.analyze_drift(str(path), col_map)

# ---------------------------------------------------
# 2️⃣ Progress callback is invoked on empty batches (rows filtered out)
# ---------------------------------------------------
def test_analyze_drift_progress_on_empty_batch(write_parquet, tmp_path):
    # All rows contain NaNs → they will be filtered out, triggering the empty‑batch branch
    rows = [
        {"particle": np.nan, "frame": np.nan, "x": np.nan, "y": np.nan},
        {"particle": np.nan, "frame": np.nan, "x": np.nan, "y": np.nan},
    ]
    path = write_parquet(rows)
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    collector = Collector()
    # The function will raise because no valid transitions are found, but we still get the progress calls
    with pytest.raises(ValueError):
        preprocessor.analyze_drift(str(path), col_map, progress_callback=collector)
    # At least one call should be made before the error is raised (the empty‑batch branch)
    assert collector.calls, "Progress callback should have been called at least once"


# ---------------------------------------------------
# 3️⃣ Non‑chronological rows raise ValueError (gap < 0)
# ---------------------------------------------------
def test_analyze_drift_non_chronological(write_parquet):
    rows = [
        {"particle": 0, "frame": 5, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 3, "x": 1.0, "y": 1.0},  # goes backwards
    ]
    path = write_parquet(rows)
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    with pytest.raises(ValueError, match="not chronological"):
        preprocessor.analyze_drift(str(path), col_map)

# ---------------------------------------------------
# 4️⃣ Sigma is zero when there is only a single transition (lines 281‑283)
# ---------------------------------------------------
def test_analyze_drift_single_transition_sigma_zero(write_parquet):
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 1.0, "y": 1.0},
    ]
    path = write_parquet(rows)
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    drift = preprocessor.analyze_drift(str(path), col_map)
    # With a single transition the per‑frame sigma should be reported as 0.0
    assert drift["sigma_particle_x"] == 0.0
    assert drift["sigma_particle_y"] == 0.0

# ---------------------------------------------------
# 5️⃣ Progress callbacks in apply_drift_correction (lines 300, 310, 345‑346, 352)
# ---------------------------------------------------
def test_apply_drift_correction_progress_callbacks(write_parquet, tmp_path):
    rows = [
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1, "x": 1.0, "y": 1.0},
    ]
    path = write_parquet(rows)
    out_path = tmp_path / "out.parquet"
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    collector = Collector()
    result = preprocessor.apply_drift_correction(
        str(path), str(out_path), col_map, progress_callback=collector
    )
    # Verify that the expected progress percentages appear (rough checks)
    percentages = [p for p, _ in collector.calls]
    assert any(p >= 30 and p <= 60 for p in percentages)  # pass‑1 completion range
    assert any(p >= 90 for p in percentages)          # final generation range
    # Basic sanity on the result dict
    assert "mean_dx" in result and "mean_dy" in result
    assert result["output_file"] == str(out_path)

# ---------------------------------------------------
# 6️⃣ Edge case: input with a single row – pass‑1 will set max_frame to 0 and still succeed
# ---------------------------------------------------
def test_analyze_drift_single_row_handled_gracefully(write_parquet):
    rows = [{"particle": 0, "frame": 0, "x": 0.0, "y": 0.0}]
    path = write_parquet(rows)
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    # Should raise because no valid consecutive‑frame transition exists
    with pytest.raises(ValueError, match="No valid consecutive-frame"):
        preprocessor.analyze_drift(str(path), col_map)
