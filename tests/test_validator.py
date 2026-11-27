from core.validator import run_validation


def _statuses(report):
    return {check.name: check for check in report.checks}


def _stationary_rows(particles=3, frames=10):
    return [
        {"particle": particle, "frame": frame, "x": float(particle), "y": float(particle), "mass": 1.0}
        for particle in range(particles)
        for frame in range(frames)
    ]


def test_validation_clean_stationary_data_passes_all_checks(write_parquet, column_map, params):
    report = run_validation(str(write_parquet(_stationary_rows())), column_map, params)

    assert report.n_particles == 3
    assert report.n_observations == 30
    assert report.passed_count == 10
    assert report.warning_count == 0


def test_validation_reports_missing_required_values(write_parquet, column_map, params):
    rows = _stationary_rows()
    rows[0]["particle"] = None
    rows[1]["x"] = None
    rows[2]["y"] = None
    rows[3]["frame"] = None

    checks = _statuses(run_validation(str(write_parquet(rows)), column_map, params))

    assert checks["Missing particle IDs"].status == "warning"
    assert "1 missing" in checks["Missing particle IDs"].detail
    assert checks["Missing coordinates"].status == "warning"
    assert "1 missing X, 1 missing Y" in checks["Missing coordinates"].detail
    assert checks["Missing timestamps"].status == "warning"


def test_validation_reports_duplicate_negative_and_discontinuous_tracks(write_parquet, column_map, params):
    rows = _stationary_rows(particles=1)
    rows.append({"particle": 0, "frame": 9, "x": 0.0, "y": 0.0, "mass": 1.0})
    rows.append({"particle": 1, "frame": -1, "x": 1.0, "y": 1.0, "mass": 1.0})
    rows.append({"particle": 1, "frame": 1, "x": 1.0, "y": 1.0, "mass": 1.0})

    checks = _statuses(run_validation(str(write_parquet(rows)), column_map, params))

    assert checks["Duplicate observations"].status == "warning"
    assert checks["Invalid/inconsistent timestamps"].status == "warning"
    assert checks["Trajectory discontinuities"].status == "warning"


def test_validation_reports_drift_and_marks_it_correctable(write_parquet, column_map, params):
    rows = [
        {"particle": particle, "frame": frame, "x": float(10 * particle + frame), "y": float(particle)}
        for particle in range(3)
        for frame in range(10)
    ]

    checks = _statuses(run_validation(str(write_parquet(rows)), column_map, params))

    drift = checks["Possible Drift"]
    assert drift.status == "warning"
    assert drift.correctable is True
    assert "Estimated drift vector: (1.0, 0.0)" in drift.detail


def test_validation_reports_short_tracks_missing_frames_and_population_variation(write_parquet, column_map, params):
    rows = [
        {"particle": 0, "frame": frame, "x": 0.0, "y": 0.0}
        for frame in range(10)
        if frame != 5
    ]
    rows.extend([
        {"particle": 1, "frame": 0, "x": 1.0, "y": 1.0},
        {"particle": 1, "frame": 1, "x": 1.0, "y": 1.0},
    ])

    checks = _statuses(run_validation(str(write_parquet(rows)), column_map, params))

    assert checks["Trajectories too short"].status == "warning"
    assert checks["Missing frames"].status == "warning"
    assert checks["Particle count changes over time"].status == "warning"
