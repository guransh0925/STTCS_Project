from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


DEFAULT_MAP = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
DEFAULT_PARAMS = {"frame_rate": 30.0, "pixel_scale": 0.065}


@pytest.fixture
def column_map():
    return dict(DEFAULT_MAP)


@pytest.fixture
def params():
    return dict(DEFAULT_PARAMS)


@pytest.fixture
def write_parquet(tmp_path):
    def _write(rows, name="trajectory.parquet"):
        path = tmp_path / name
        frame = pd.DataFrame(rows)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        return path

    return _write


@pytest.fixture
def valid_rows():
    return [
        {"particle": particle, "frame": frame, "x": float(10 * particle + frame),
         "y": float(20 * particle - frame), "mass": float(particle + 1)}
        for particle in range(3)
        for frame in range(10)
    ]
