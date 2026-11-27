import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core import analysis_engine_wrapper as wrapper


def test_run_analysis_rejects_non_positive_experimental_parameters(tmp_path, column_map):
    with pytest.raises(ValueError, match="must be positive"):
        wrapper.run_analysis("unused.parquet", {"frame_rate": 0, "pixel_scale": 0.065}, column_map, output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="must be positive"):
        wrapper.run_analysis("unused.parquet", {"frame_rate": 30, "pixel_scale": -1}, column_map, output_dir=str(tmp_path))


def test_run_analysis_sets_engine_configuration_and_returns_summary(monkeypatch, tmp_path):
    captured = {}

    def fake_lag_metrics(statistic, subset):
        captured["statistic"] = statistic
        captured["subset"] = subset
        return {"trajectory_counts": {"all": 3, "long": 2}}

    monkeypatch.setattr(wrapper._engine, "calculate_lag_metrics", fake_lag_metrics)

    result = wrapper.run_analysis(
        "example.parquet",
        {"frame_rate": 20, "pixel_scale": 0.5, "coord_system": "Image coordinates"},
        {"particle_id": "id", "frame": "t", "x": "x_pos", "y": "y_pos"},
        statistic="Raw Trajectories",
        particle_subset="Long trajectories",
        output_dir=str(tmp_path / "analysis"),
        descriptor_name="MSD",
    )

    assert result == {"trajectory_counts": {"all": 3, "long": 2}}
    assert captured == {"statistic": "Raw Trajectories", "subset": "Long trajectories"}
    assert wrapper._engine.FILE == "example.parquet"
    assert wrapper._engine.FRAME_RATE_HZ == 20.0
    assert wrapper._engine.PIXELS_PER_MICRON == 2.0
    assert wrapper._engine.COLUMN_MAP["particle_id"] == "id"
    assert (tmp_path / "analysis").is_dir()


def test_plot_functions_are_restored_when_analysis_raises(monkeypatch, tmp_path, column_map):
    original_show = plt.show
    original_savefig = plt.savefig

    def fail(*_args, **_kwargs):
        raise RuntimeError("controlled analysis failure")

    monkeypatch.setattr(wrapper._engine, "calculate_lag_metrics", fail)

    with pytest.raises(RuntimeError, match="controlled analysis failure"):
        wrapper.run_analysis("unused.parquet", {"frame_rate": 30, "pixel_scale": 0.065}, column_map, output_dir=str(tmp_path))

    assert plt.show is original_show
    assert plt.savefig is original_savefig


def test_actual_lag_analysis_writes_numerically_correct_msd_outputs(monkeypatch, tmp_path, column_map):
    source = tmp_path / "known_motion.parquet"
    rows = [
        {"particle": particle, "frame": frame, "x": float(20 * particle + 2 * frame), "y": 0.0}
        for particle in range(3)
        for frame in range(5)
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), source)
    output_dir = tmp_path / "analysis_output"

    monkeypatch.setattr(wrapper._engine, "LAGS_FRAMES", [1, 2])
    monkeypatch.setattr(wrapper._engine, "VAN_HOVE_R_MAX_UM", 5.0)
    monkeypatch.setattr(wrapper._engine, "VAN_HOVE_DR_UM", 0.25)

    summary = wrapper.run_analysis(
        str(source), {"frame_rate": 10, "pixel_scale": 0.5}, column_map,
        output_dir=str(output_dir), descriptor_name="MSD",
    )
    msd = np.loadtxt(output_dir / "msd.csv", delimiter=",", skiprows=1)

    assert summary["trajectory_counts"]["all"] == 3
    assert (output_dir / "ngp.csv").is_file()
    assert (output_dir / "van_hove_lag_1.csv").is_file()
    np.testing.assert_allclose(msd[:, 0], [1.0, 2.0])
    np.testing.assert_allclose(msd[:, 1], [0.1, 0.2])
    np.testing.assert_allclose(msd[:, 3], [1.0, 4.0])
