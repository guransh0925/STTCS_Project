from core.data_manager import get_dataset_stats, inspect_schema


def test_inspect_schema_reports_metadata_and_preview(write_parquet, valid_rows):
    path = write_parquet(valid_rows)

    result = inspect_schema(str(path))

    assert result["n_rows"] == 30
    assert result["filename"] == "trajectory.parquet"
    assert [column["name"] for column in result["columns"]] == ["particle", "frame", "x", "y", "mass"]
    assert len(result["sample_rows"]) == 5
    assert result["sample_rows"][0]["particle"] == 0


def test_inspect_schema_handles_fewer_than_five_rows(write_parquet):
    path = write_parquet([
        {"particle": 7, "frame": 0, "x": 1.0, "y": 2.0},
        {"particle": 7, "frame": 1, "x": 2.0, "y": 3.0},
    ])

    assert len(inspect_schema(str(path))["sample_rows"]) == 2


def test_dataset_stats_counts_particles_frames_and_missing_values(write_parquet, column_map):
    path = write_parquet([
        {"particle": 1, "frame": 0, "x": 0.0, "y": 0.0},
        {"particle": 1, "frame": 1, "x": None, "y": 1.0},
        {"particle": 2, "frame": 2, "x": 2.0, "y": None},
        {"particle": None, "frame": None, "x": 3.0, "y": 3.0},
    ])

    stats = get_dataset_stats(str(path), column_map)

    assert stats["n_particles"] == 2
    assert stats["n_observations"] == 4
    assert (stats["frame_min"], stats["frame_max"]) == (0, 2)
    assert stats["missing"] == {"particle_id": 1, "frame": 1, "x": 1, "y": 1}


def test_dataset_stats_accepts_custom_column_mapping(write_parquet):
    path = write_parquet([
        {"id": 11, "time": 2, "pos_x": 1.2, "pos_y": 3.4},
        {"id": 12, "time": 4, "pos_x": 5.6, "pos_y": 7.8},
    ])

    stats = get_dataset_stats(str(path), {"particle_id": "id", "frame": "time", "x": "pos_x", "y": "pos_y"})

    assert stats["n_particles"] == 2
    assert stats["frame_range"] == "2 – 4"
