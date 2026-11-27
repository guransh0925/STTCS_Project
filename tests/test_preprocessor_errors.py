import pytest

from core.preprocessor import analyze_drift, apply_drift_correction


def test_drift_preview_rejects_non_integer_frames(write_parquet, column_map):
    source = write_parquet([
        {"particle": 0, "frame": 0.0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 1.5, "x": 1.0, "y": 0.0},
    ])

    with pytest.raises(ValueError, match="non-negative integers"):
        analyze_drift(str(source), column_map, n_simulations=2)


def test_drift_preview_rejects_nonchronological_particle_rows(write_parquet, column_map):
    source = write_parquet([
        {"particle": 0, "frame": 1, "x": 1.0, "y": 0.0},
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
    ])

    with pytest.raises(ValueError, match="not chronological"):
        analyze_drift(str(source), column_map, n_simulations=2)


def test_drift_correction_rejects_when_no_consecutive_observations(write_parquet, column_map, tmp_path):
    source = write_parquet([
        {"particle": 0, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 0, "frame": 2, "x": 2.0, "y": 0.0},
    ])

    with pytest.raises(ValueError, match="No valid consecutive"):
        apply_drift_correction(str(source), str(tmp_path / "corrected.parquet"), column_map)
