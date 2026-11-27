from core import metadata_store


def test_project_and_analysis_run_round_trip(tmp_path):
    db_path = tmp_path / "test_app_data.db"
    metadata_store.init_db(str(db_path))
    metadata_store.init_db(str(db_path))

    project_id = metadata_store.save_project("Test project", "Synthetic test", str(tmp_path / "project"))
    metadata_store.update_project_dataset(
        project_id, "/tmp/trajectory.parquet", {"particle_id": "particle"}, {"frame_rate": 30.0}
    )
    run_id = metadata_store.save_analysis_run(project_id, "MSD", {"frame_rate": 30.0})

    projects = metadata_store.get_recent_projects()
    runs = metadata_store.get_analysis_runs(project_id)

    assert project_id > 0 and run_id > 0
    assert projects[0]["id"] == project_id
    assert projects[0]["column_map"] == {"particle_id": "particle"}
    assert runs[0]["descriptor_name"] == "MSD"
    assert metadata_store.get_project_count() == 1
    assert metadata_store.get_dataset_count() == 1
