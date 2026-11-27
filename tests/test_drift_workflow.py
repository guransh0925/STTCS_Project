"""Regression tests for drift preview and selected-axis correction."""
import os
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core.preprocessor import analyze_drift, apply_drift_correction


def test_drift_preview_and_x_only_correction():
    # Four particles observed in ten consecutive frames. The shared drift is
    # exactly +1 px/frame in X and -0.5 px/frame in Y.
    rows = []
    for particle in range(4):
        for frame in range(10):
            rows.append({
                "particle": particle,
                "frame": frame,
                "x": 10.0 * particle + frame,
                "y": 20.0 * particle - 0.5 * frame,
                "mass": 1.0 + particle,
            })
    source_df = pd.DataFrame(rows)
    column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "synthetic.parquet")
        output = os.path.join(tmp, "synthetic_x_corrected.parquet")
        pq.write_table(pa.Table.from_pandas(source_df, preserve_index=False), source)

        preview = analyze_drift(source, column_map, n_simulations=100)
        assert preview["valid_transitions"] == 4 * 9, preview
        assert preview["average_particles_per_frame"] == 4, preview
        assert abs(preview["final_cumulative_dx"] - 9.0) < 1e-9, preview
        assert abs(preview["final_cumulative_dy"] + 4.5) < 1e-9, preview
        assert os.path.exists(source) and not os.path.exists(output)

        result = apply_drift_correction(
            source, output, column_map, correct_x=True, correct_y=False
        )
        assert os.path.exists(source) and os.path.exists(output)
        corrected = pq.read_table(output).to_pandas()
        assert len(corrected) == len(source_df)
        assert list(corrected.columns) == list(source_df.columns)
        # X drift removed; Y and all non-coordinate columns preserved exactly.
        for _, group in corrected.groupby("particle"):
            assert np.ptp(group["x"].to_numpy()) < 1e-9, group
        np.testing.assert_allclose(corrected["y"], source_df["y"])
        np.testing.assert_allclose(corrected["mass"], source_df["mass"])
        assert result["correct_x"] is True and result["correct_y"] is False
