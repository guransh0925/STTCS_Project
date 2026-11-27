import pandas as pd
import pyarrow.parquet as pq

from core.data_manager import get_dataset_stats, inspect_schema
from core.preprocessor import analyze_drift, apply_drift_correction
from core.validator import run_validation


def _check_statuses(report):
    return {check.name: check.status for check in report.checks}


def test_import_mapping_statistics_and_validation_workflow(write_parquet, column_map, params):
    rows = [
        {"particle": particle, "frame": frame, "x": float(particle), "y": float(particle), "mass": 1.0}
        for particle in range(3)
        for frame in range(10)
    ]
    source = write_parquet(rows)

    schema = inspect_schema(str(source))
    stats = get_dataset_stats(str(source), column_map)
    report = run_validation(str(source), column_map, params)

    assert schema["n_rows"] == stats["n_observations"] == report.n_observations == 30
    assert stats["n_particles"] == report.n_particles == 3
    assert all(status == "passed" for status in _check_statuses(report).values())


def test_drift_preview_correction_and_revalidation_workflow(write_parquet, column_map, params, tmp_path):
    rows = [
        {"particle": particle, "frame": frame, "x": float(10 * particle + frame),
         "y": float(20 * particle - 0.5 * frame), "mass": float(particle)}
        for particle in range(3)
        for frame in range(10)
    ]
    source = write_parquet(rows)
    corrected = tmp_path / "corrected.parquet"

    source_checks = _check_statuses(run_validation(str(source), column_map, params))
    preview = analyze_drift(str(source), column_map, n_simulations=5)
    result = apply_drift_correction(str(source), str(corrected), column_map)
    corrected_checks = _check_statuses(run_validation(str(corrected), column_map, params))
    corrected_data = pq.read_table(corrected).to_pandas()

    assert source_checks["Possible Drift"] == "warning"
    assert preview["final_cumulative_dx"] == 9.0
    assert preview["final_cumulative_dy"] == -4.5
    assert result["n_observations"] == len(rows)
    assert corrected_checks["Possible Drift"] == "passed"
    assert list(corrected_data.columns) == ["particle", "frame", "x", "y", "mass"]
    pd.testing.assert_series_equal(corrected_data["mass"], pd.DataFrame(rows)["mass"], check_names=False)
