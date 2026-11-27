import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core.preprocessor import apply_drift_correction


@pytest.mark.parametrize("seed", [7, 19, 41, 73, 101])
def test_full_drift_correction_preserves_within_frame_particle_geometry(seed, tmp_path, column_map):
    rng = np.random.default_rng(seed)
    rows = []
    for particle in range(4):
        x, y = rng.normal(size=2)
        for frame in range(12):
            # Each particle moves independently, while all particles share a
            # fixed camera drift. Correction may remove the estimated common
            # component, but must preserve relative geometry within a frame.
            x += rng.normal() + 0.3
            y += rng.normal() - 0.2
            rows.append({"particle": particle, "frame": frame, "x": x, "y": y, "mass": particle + 1})

    source = tmp_path / "source.parquet"
    corrected = tmp_path / "corrected.parquet"
    original = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(original, preserve_index=False), source)

    apply_drift_correction(str(source), str(corrected), column_map)
    result = pq.read_table(corrected).to_pandas()

    for frame in range(12):
        before = original.loc[original["frame"] == frame].sort_values("particle")
        after = result.loc[result["frame"] == frame].sort_values("particle")
        np.testing.assert_allclose(
            before["x"].to_numpy() - before["x"].to_numpy()[0],
            after["x"].to_numpy() - after["x"].to_numpy()[0],
        )
        np.testing.assert_allclose(
            before["y"].to_numpy() - before["y"].to_numpy()[0],
            after["y"].to_numpy() - after["y"].to_numpy()[0],
        )
    pd.testing.assert_series_equal(result["mass"], original["mass"], check_names=False)
