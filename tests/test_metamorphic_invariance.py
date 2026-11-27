"""
tests/test_metamorphic_invariance.py
Phase 2 Metamorphic & Scientific Invariance Test Suite for VISTA.

Covers:
- Translation invariance (MSD, NGP, van-Hove, pair correlation)
- Rotation invariance (MSD, pair correlation)
- Spatial scale invariance / homogeneity (MSD, pair correlation)
- Theoretical diffusion models (Brownian Einstein relation, ballistic scaling)
- Physical limits (static particles zero-displacement, caged motion saturation)
- Temporal shift invariance
- Drift correction coordinate orthogonality
"""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core import analysis_engine_wrapper, preprocessor


def _run_engine(parquet_path: str, params: dict, descriptor: str, out_dir: str, col_map=None):
    return analysis_engine_wrapper.run_analysis(
        filepath=parquet_path,
        params=params,
        column_map=col_map or {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"},
        statistic="Ensemble mean ± 95% CI",
        particle_subset="All valid trajectories",
        output_dir=out_dir,
        descriptor_name=descriptor,
    )


def _read_csv_column(csv_path: str, col_index: int):
    values = []
    if not os.path.exists(csv_path):
        return np.array([])
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) > col_index:
            try:
                values.append(float(parts[col_index]))
            except ValueError:
                pass
    return np.array(values)


# ---------------------------------------------------------------------------
# 1. Translation Invariance Tests
# ---------------------------------------------------------------------------

def test_mr_translation_invariance_msd(tmp_path, params):
    """
    MR-1: Spatial translation of all trajectories by constant vector (dx0, dy0)
    must produce mathematically identical MSD values across all lag times.
    """
    np.random.seed(101)
    base_rows = []
    shifted_rows = []
    dx0, dy0 = 175.5, -243.2

    for p in range(4):
        x, y = 50.0 + p * 20.0, 50.0 + p * 20.0
        for f in range(25):
            base_rows.append({"particle": p, "frame": f, "x": x, "y": y})
            shifted_rows.append({"particle": p, "frame": f, "x": x + dx0, "y": y + dy0})
            x += np.random.normal(0, 1.2)
            y += np.random.normal(0, 1.2)

    dir_base = tmp_path / "base"
    dir_shifted = tmp_path / "shifted"
    dir_base.mkdir()
    dir_shifted.mkdir()

    p_base = dir_base / "base.parquet"
    p_shifted = dir_shifted / "shifted.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(shifted_rows)), str(p_shifted))

    _run_engine(str(p_base), params, "Mean Squared Displacement (MSD)", str(dir_base))
    _run_engine(str(p_shifted), params, "Mean Squared Displacement (MSD)", str(dir_shifted))

    msd_base = _read_csv_column(str(dir_base / "msd.csv"), 3)
    msd_shifted = _read_csv_column(str(dir_shifted / "msd.csv"), 3)

    valid_mask = np.isfinite(msd_base) & np.isfinite(msd_shifted)
    assert np.count_nonzero(valid_mask) > 0
    np.testing.assert_allclose(msd_base[valid_mask], msd_shifted[valid_mask], rtol=1e-5)


def test_mr_translation_invariance_ngp(tmp_path, params):
    """
    MR-2: Spatial translation preserves 2D Non-Gaussian Parameter (NGP) identically.
    """
    np.random.seed(102)
    base_rows = []
    shifted_rows = []
    dx0, dy0 = -88.0, 142.0

    for p in range(4):
        x, y = 60.0 + p * 15.0, 60.0 + p * 15.0
        for f in range(25):
            base_rows.append({"particle": p, "frame": f, "x": x, "y": y})
            shifted_rows.append({"particle": p, "frame": f, "x": x + dx0, "y": y + dy0})
            x += np.random.normal(0, 1.0)
            y += np.random.normal(0, 1.0)

    dir_base = tmp_path / "ngp_base"
    dir_shifted = tmp_path / "ngp_shifted"
    dir_base.mkdir()
    dir_shifted.mkdir()

    p_base = dir_base / "base.parquet"
    p_shifted = dir_shifted / "shifted.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(shifted_rows)), str(p_shifted))

    _run_engine(str(p_base), params, "Non-Gaussian Parameter (NGP)", str(dir_base))
    _run_engine(str(p_shifted), params, "Non-Gaussian Parameter (NGP)", str(dir_shifted))

    ngp_base = _read_csv_column(str(dir_base / "ngp.csv"), 3)
    ngp_shifted = _read_csv_column(str(dir_shifted / "ngp.csv"), 3)

    valid_mask = np.isfinite(ngp_base) & np.isfinite(ngp_shifted)
    assert np.count_nonzero(valid_mask) > 0
    np.testing.assert_allclose(ngp_base[valid_mask], ngp_shifted[valid_mask], rtol=1e-5)


def test_mr_translation_invariance_van_hove(tmp_path, params):
    """
    MR-3: Self-van Hove displacement distribution G_s(r,t) is invariant under global translation.
    """
    np.random.seed(103)
    base_rows = []
    shifted_rows = []
    dx0, dy0 = 50.0, 50.0

    for p in range(5):
        x, y = 100.0 + p * 10.0, 100.0 + p * 10.0
        for f in range(20):
            base_rows.append({"particle": p, "frame": f, "x": x, "y": y})
            shifted_rows.append({"particle": p, "frame": f, "x": x + dx0, "y": y + dy0})
            x += np.random.normal(0, 0.8)
            y += np.random.normal(0, 0.8)

    dir_base = tmp_path / "vh_base"
    dir_shifted = tmp_path / "vh_shifted"
    dir_base.mkdir()
    dir_shifted.mkdir()

    p_base = dir_base / "base.parquet"
    p_shifted = dir_shifted / "shifted.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(shifted_rows)), str(p_shifted))

    _run_engine(str(p_base), params, "Self-van-Hove Histogram", str(dir_base))
    _run_engine(str(p_shifted), params, "Self-van-Hove Histogram", str(dir_shifted))

    vh_base = _read_csv_column(str(dir_base / "van_hove_lag_1.csv"), 2)
    vh_shifted = _read_csv_column(str(dir_shifted / "van_hove_lag_1.csv"), 2)

    valid_mask = np.isfinite(vh_base) & np.isfinite(vh_shifted)
    assert np.count_nonzero(valid_mask) > 0
    np.testing.assert_allclose(vh_base[valid_mask], vh_shifted[valid_mask], rtol=1e-5)


def test_mr_translation_invariance_pair_correlation(tmp_path, params):
    """
    MR-4: Global translation inside the ROI preserves pairwise distances rij,
    yielding invariant pair correlation g(r).
    """
    base_rows = []
    shifted_rows = []
    dx0, dy0 = 15.0, 15.0

    # 40 particles well inside ROI (x ~ 500, y ~ 500)
    for p in range(40):
        bx = 450.0 + (p % 8) * 12.37 + np.sin(p) * 0.5
        by = 450.0 + (p // 8) * 12.37 + np.cos(p) * 0.5
        base_rows.append({"particle": p, "frame": 0, "x": bx, "y": by})
        shifted_rows.append({"particle": p, "frame": 0, "x": bx + dx0, "y": by + dy0})

    dir_base = tmp_path / "gr_base"
    dir_shifted = tmp_path / "gr_shifted"
    dir_base.mkdir()
    dir_shifted.mkdir()

    p_base = dir_base / "base.parquet"
    p_shifted = dir_shifted / "shifted.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(shifted_rows)), str(p_shifted))

    _run_engine(str(p_base), params, "Pair Correlation Function", str(dir_base))
    _run_engine(str(p_shifted), params, "Pair Correlation Function", str(dir_shifted))

    gr_base = _read_csv_column(str(dir_base / "pair_correlation.csv"), 1)
    gr_shifted = _read_csv_column(str(dir_shifted / "pair_correlation.csv"), 1)

    assert len(gr_base) > 0
    np.testing.assert_allclose(gr_base, gr_shifted, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Rotation Invariance Tests
# ---------------------------------------------------------------------------

def test_mr_rotation_invariance_msd(tmp_path, params):
    """
    MR-5: Rigid rotation of coordinates by angle θ preserves displacement magnitude
    dr^2 = dx^2 + dy^2, leaving MSD invariant.
    """
    np.random.seed(105)
    theta = np.pi / 4.0  # 45 degrees
    c, s = np.cos(theta), np.sin(theta)

    base_rows = []
    rotated_rows = []
    for p in range(3):
        x, y = 100.0, 100.0
        for f in range(25):
            base_rows.append({"particle": p, "frame": f, "x": x, "y": y})
            rx = c * x - s * y
            ry = s * x + c * y
            rotated_rows.append({"particle": p, "frame": f, "x": rx, "y": ry})
            x += np.random.normal(0, 1.5)
            y += np.random.normal(0, 1.5)

    dir_base = tmp_path / "rot_base"
    dir_rotated = tmp_path / "rot_rotated"
    dir_base.mkdir()
    dir_rotated.mkdir()

    p_base = dir_base / "base.parquet"
    p_rot = dir_rotated / "rotated.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rotated_rows)), str(p_rot))

    _run_engine(str(p_base), params, "Mean Squared Displacement (MSD)", str(dir_base))
    _run_engine(str(p_rot), params, "Mean Squared Displacement (MSD)", str(dir_rotated))

    msd_base = _read_csv_column(str(dir_base / "msd.csv"), 3)
    msd_rot = _read_csv_column(str(dir_rotated / "msd.csv"), 3)

    valid_mask = np.isfinite(msd_base) & np.isfinite(msd_rot)
    assert np.count_nonzero(valid_mask) > 0
    np.testing.assert_allclose(msd_base[valid_mask], msd_rot[valid_mask], rtol=1e-5)


def test_mr_rotation_invariance_pair_correlation(tmp_path, params):
    """
    MR-6: Rigid 90-degree rotation around center preserves pairwise Euclidean distances,
    leaving pair correlation g(r) invariant.
    """
    theta = np.pi / 2.0  # 90 degrees
    c, s = np.cos(theta), np.sin(theta)
    cx, cy = 500.0, 500.0

    base_rows = []
    rotated_rows = []
    for p in range(36):
        x = 470.0 + (p % 6) * 10.0
        y = 470.0 + (p // 6) * 10.0
        base_rows.append({"particle": p, "frame": 0, "x": x, "y": y})
        # Rotate around (cx, cy)
        rx = cx + c * (x - cx) - s * (y - cy)
        ry = cy + s * (x - cx) + c * (y - cy)
        rotated_rows.append({"particle": p, "frame": 0, "x": rx, "y": ry})

    dir_base = tmp_path / "rot_gr_base"
    dir_rotated = tmp_path / "rot_gr_rot"
    dir_base.mkdir()
    dir_rotated.mkdir()

    p_base = dir_base / "base.parquet"
    p_rot = dir_rotated / "rotated.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rotated_rows)), str(p_rot))

    _run_engine(str(p_base), params, "Pair Correlation Function", str(dir_base))
    _run_engine(str(p_rot), params, "Pair Correlation Function", str(dir_rotated))

    gr_base = _read_csv_column(str(dir_base / "pair_correlation.csv"), 1)
    gr_rot = _read_csv_column(str(dir_rotated / "pair_correlation.csv"), 1)

    assert len(gr_base) > 0
    np.testing.assert_allclose(gr_base, gr_rot, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Spatial Scale Invariance / Homogeneity
# ---------------------------------------------------------------------------

def test_mr_spatial_scale_invariance_msd(tmp_path, params):
    """
    MR-7: If coordinates are scaled by factor λ, MSD must scale strictly by λ^2:
    MSD(λ * T) = λ^2 * MSD(T).
    """
    scale_factor = 2.5
    base_rows = []
    scaled_rows = []

    for f in range(20):
        base_rows.append({"particle": 0, "frame": f, "x": float(f), "y": float(2 * f)})
        scaled_rows.append({
            "particle": 0, "frame": f,
            "x": float(f) * scale_factor,
            "y": float(2 * f) * scale_factor,
        })

    dir_base = tmp_path / "scale_base"
    dir_scaled = tmp_path / "scale_scaled"
    dir_base.mkdir()
    dir_scaled.mkdir()

    p_base = dir_base / "base.parquet"
    p_scaled = dir_scaled / "scaled.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(scaled_rows)), str(p_scaled))

    _run_engine(str(p_base), params, "Mean Squared Displacement (MSD)", str(dir_base))
    _run_engine(str(p_scaled), params, "Mean Squared Displacement (MSD)", str(dir_scaled))

    msd_base = _read_csv_column(str(dir_base / "msd.csv"), 3)
    msd_scaled = _read_csv_column(str(dir_scaled / "msd.csv"), 3)

    valid_mask = np.isfinite(msd_base) & np.isfinite(msd_scaled)
    assert np.count_nonzero(valid_mask) > 0
    ratio = msd_scaled[valid_mask] / msd_base[valid_mask]
    np.testing.assert_allclose(ratio, scale_factor ** 2, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Temporal Shift Invariance
# ---------------------------------------------------------------------------

def test_mr_temporal_shift_invariance(tmp_path, params):
    """
    MR-8: Shifting frame numbers by constant offset t0 does not affect lag-time metrics.
    """
    np.random.seed(108)
    t0 = 500
    base_rows = []
    shifted_rows = []

    for p in range(2):
        x, y = 50.0, 50.0
        for f in range(25):
            base_rows.append({"particle": p, "frame": f, "x": x, "y": y})
            shifted_rows.append({"particle": p, "frame": f + t0, "x": x, "y": y})
            x += np.random.normal(0, 1.0)
            y += np.random.normal(0, 1.0)

    dir_base = tmp_path / "t_base"
    dir_shifted = tmp_path / "t_shifted"
    dir_base.mkdir()
    dir_shifted.mkdir()

    p_base = dir_base / "base.parquet"
    p_shifted = dir_shifted / "shifted.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(base_rows)), str(p_base))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(shifted_rows)), str(p_shifted))

    _run_engine(str(p_base), params, "Mean Squared Displacement (MSD)", str(dir_base))
    _run_engine(str(p_shifted), params, "Mean Squared Displacement (MSD)", str(dir_shifted))

    msd_base = _read_csv_column(str(dir_base / "msd.csv"), 3)
    msd_shifted = _read_csv_column(str(dir_shifted / "msd.csv"), 3)

    valid_mask = np.isfinite(msd_base) & np.isfinite(msd_shifted)
    assert np.count_nonzero(valid_mask) > 0
    np.testing.assert_allclose(msd_base[valid_mask], msd_shifted[valid_mask], rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. Theoretical Physics Limits & Analytical Diffusion Relations
# ---------------------------------------------------------------------------

def test_mr_brownian_einstein_relation(tmp_path):
    """
    MR-9: Simulated 2D Brownian motion with known single-step variance σ^2
    satisfies the Einstein diffusion equation: MSD(τ) = 4 * D * τ.
    """
    np.random.seed(42)
    fps = 10.0
    dt = 1.0 / fps
    sigma_px = 2.0  # px per step
    pixel_scale = 0.1  # um per px
    sigma_um = sigma_px * pixel_scale

    # Theoretical 2D diffusion coefficient D = <dx^2> / (2 * dt)
    D_theoretical = (sigma_um ** 2) / (2.0 * dt)

    n_particles = 100
    n_frames = 200
    rows = []
    for p in range(n_particles):
        x, y = 500.0, 500.0
        for f in range(n_frames):
            rows.append({"particle": p, "frame": f, "x": x, "y": y})
            x += np.random.normal(0, sigma_px)
            y += np.random.normal(0, sigma_px)

    dir_path = tmp_path / "brownian"
    dir_path.mkdir()
    p_file = dir_path / "brownian.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(p_file))

    engine_params = {"frame_rate": fps, "pixel_scale": pixel_scale}
    _run_engine(str(p_file), engine_params, "Mean Squared Displacement (MSD)", str(dir_path))

    lags = _read_csv_column(str(dir_path / "msd.csv"), 1)  # time_sec
    msds = _read_csv_column(str(dir_path / "msd.csv"), 3)  # MSD_um2

    # Check lag 1: τ = 0.1s
    expected_msd_1 = 4.0 * D_theoretical * lags[0]
    # Check lag 10: τ = 1.0s
    expected_msd_10 = 4.0 * D_theoretical * lags[1]

    # With 100 ensemble particles, empirical MSD matches theoretical within 15%
    assert pytest.approx(expected_msd_1, rel=0.15) == msds[0]
    assert pytest.approx(expected_msd_10, rel=0.15) == msds[1]


def test_mr_brownian_ngp_zero_limit(tmp_path):
    """
    MR-10: For ideal Gaussian Brownian diffusion, displacement increments are normally
    distributed, so the 2D Non-Gaussian Parameter α2(τ) approaches zero.
    """
    np.random.seed(42)
    rows = []
    for p in range(80):
        x, y = 500.0, 500.0
        for f in range(150):
            rows.append({"particle": p, "frame": f, "x": x, "y": y})
            x += np.random.normal(0, 1.5)
            y += np.random.normal(0, 1.5)

    dir_path = tmp_path / "ngp_limit"
    dir_path.mkdir()
    p_file = dir_path / "gaussian.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(p_file))

    engine_params = {"frame_rate": 10.0, "pixel_scale": 0.065}
    _run_engine(str(p_file), engine_params, "Non-Gaussian Parameter (NGP)", str(dir_path))

    ngp_vals = _read_csv_column(str(dir_path / "ngp.csv"), 3)
    valid_ngp = ngp_vals[np.isfinite(ngp_vals)]
    assert len(valid_ngp) >= 2
    # In pure Gaussian random walk, α2(τ) must be strictly near 0 (|α2| < 0.25)
    for val in valid_ngp[:2]:
        assert abs(val) < 0.25


def test_mr_ballistic_superdiffusive_scaling(tmp_path):
    """
    MR-11: Directed/ballistic motion (constant velocity vx, vy) exhibits exact
    quadratic MSD scaling: MSD(τ) ∝ τ^2.
    """
    vx, vy = 2.0, 3.0  # px / frame
    fps = 10.0
    scale = 0.1
    rows = []
    for p in range(5):
        for f in range(30):
            rows.append({
                "particle": p, "frame": f,
                "x": 100.0 + p * 20.0 + vx * f,
                "y": 100.0 + p * 20.0 + vy * f,
            })

    dir_path = tmp_path / "ballistic"
    dir_path.mkdir()
    p_file = dir_path / "ballistic.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(p_file))

    _run_engine(str(p_file), {"frame_rate": fps, "pixel_scale": scale}, "Mean Squared Displacement (MSD)", str(dir_path))

    lags = _read_csv_column(str(dir_path / "msd.csv"), 1)  # time_sec: [0.1, 1.0, ...]
    msds = _read_csv_column(str(dir_path / "msd.csv"), 3)

    # In ballistic motion: MSD(1.0s) / MSD(0.1s) = (1.0 / 0.1)^2 = 100.0
    assert pytest.approx(msds[1] / msds[0], rel=1e-5) == 100.0


def test_mr_static_particles_zero_msd(tmp_path, params):
    """
    MR-12: Stationary particles with zero displacement have MSD identically zero.
    """
    rows = [
        {"particle": p, "frame": f, "x": float(10 * p), "y": float(20 * p)}
        for p in range(5)
        for f in range(25)
    ]
    dir_path = tmp_path / "static"
    dir_path.mkdir()
    p_file = dir_path / "static.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(p_file))

    _run_engine(str(p_file), params, "Mean Squared Displacement (MSD)", str(dir_path))

    msds = _read_csv_column(str(dir_path / "msd.csv"), 3)
    valid_msds = msds[np.isfinite(msds)]
    assert len(valid_msds) >= 2
    for msd in valid_msds:
        assert msd == 0.0


# ---------------------------------------------------------------------------
# 6. Drift Removal Orthogonality
# ---------------------------------------------------------------------------

def test_mr_drift_removal_orthogonality(tmp_path, column_map):
    """
    MR-13: Pure X-axis drift correction must remove X drift while leaving Y coordinates
    strictly unchanged, and pure Y correction leaves X coordinates strictly unchanged.
    """
    # 5 particles over 10 frames with pure X drift: x += 3.0 * frame
    rows = []
    for p in range(5):
        for f in range(10):
            rows.append({
                "particle": p, "frame": f,
                "x": float(p * 50 + 3.0 * f),
                "y": float(p * 50 + 7.5),  # Y is static
            })

    source_path = tmp_path / "source_drift.parquet"
    out_x_path = tmp_path / "corrected_x.parquet"
    out_y_path = tmp_path / "corrected_y.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(source_path))

    # Apply X-only correction
    res_x = preprocessor.apply_drift_correction(
        filepath=str(source_path),
        output_filepath=str(out_x_path),
        column_map=column_map,
        correct_x=True,
        correct_y=False,
    )
    df_x = pd.read_parquet(str(out_x_path))
    # Y coordinates must be completely unchanged
    np.testing.assert_allclose(df_x["y"].to_numpy(), [p * 50 + 7.5 for p in range(5) for _ in range(10)], rtol=1e-6)
    # X drift must be eliminated (particle x should remain constant per particle)
    for p in range(5):
        p_x = df_x[df_x["particle"] == p]["x"].to_numpy()
        np.testing.assert_allclose(p_x, p_x[0], atol=1e-5)

    # Apply Y-only correction
    res_y = preprocessor.apply_drift_correction(
        filepath=str(source_path),
        output_filepath=str(out_y_path),
        column_map=column_map,
        correct_x=False,
        correct_y=True,
    )
    df_y = pd.read_parquet(str(out_y_path))
    # X coordinates must be completely untouched
    orig_df = pd.DataFrame(rows)
    np.testing.assert_allclose(df_y["x"].to_numpy(), orig_df["x"].to_numpy(), rtol=1e-6)


def test_mr_geometric_confinement_msd_saturation(tmp_path, params):
    """
    MR-14: Confinement / caged motion within box radius R saturates at large lag times:
    MSD(τ) <= 2 * (2R)^2 = 8 R^2.
    """
    np.random.seed(114)
    r_box = 10.0  # px
    rows = []
    for p in range(10):
        cx, cy = 100.0 * p, 100.0 * p
        for f in range(40):
            # Uniformly sampled within box [-r_box, +r_box]
            x = cx + np.random.uniform(-r_box, r_box)
            y = cy + np.random.uniform(-r_box, r_box)
            rows.append({"particle": p, "frame": f, "x": x, "y": y})

    dir_path = tmp_path / "caged"
    dir_path.mkdir()
    p_file = dir_path / "caged.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows)), str(p_file))

    _run_engine(str(p_file), params, "Mean Squared Displacement (MSD)", str(dir_path))

    msds = _read_csv_column(str(dir_path / "msd.csv"), 3)
    valid_msds = msds[np.isfinite(msds)]
    scale_um = params["pixel_scale"]
    max_theoretical_msd_um2 = 2.0 * ((2.0 * r_box * scale_um) ** 2)

    for val in valid_msds:
        assert val <= max_theoretical_msd_um2
