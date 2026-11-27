"""
core/validator.py
Runs all 10 validation checks shown in the UI screenshot.
Wraps logic from explore_data.py and drift_analysis.py.
Math: UNTOUCHED — same algorithms, just return ValidationReport instead of printing.
"""

import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from collections import Counter

from core.trajectory_stream import collect_particle_ids, PrevRowTracker
from models.validation_report import ValidationReport, ValidationCheck


def run_validation(filepath: str, column_map: dict, params: dict) -> ValidationReport:
    """
    Runs all 10 validation checks matching the UI screenshot.

    column_map: {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    params:     {"frame_rate": 30.0, "pixel_scale": 0.065, ...}

    Returns: ValidationReport
    """
    particle_col = column_map.get("particle_id", "particle")
    frame_col    = column_map.get("frame",       "frame")
    x_col        = column_map.get("x",           "x")
    y_col        = column_map.get("y",           "y")
    required     = [particle_col, frame_col, x_col, y_col]

    pf = pyarrow.parquet.ParquetFile(filepath) if False else pq.ParquetFile(filepath)

    # ----------------------------------------------------------------
    # Single streaming pass, fully vectorised.
    # Per-particle / per-frame state is kept in numpy arrays instead of
    # Python dicts and lists (no per-row Python loop, and memory is
    # O(#particles + #frames) instead of O(#rows)).
    # Assumes each particle's rows appear in increasing frame order
    # (true for linked tracker output).
    # ----------------------------------------------------------------
    BATCH = 1_000_000

    ids     = collect_particle_ids(pf, particle_col, BATCH, cache_path=filepath)
    tracker = PrevRowTracker(ids)

    obs_per_particle = np.zeros(len(ids), dtype=np.int64)
    has_gap          = np.zeros(len(ids), dtype=bool)

    total_rows       = 0
    missing_particle = 0
    missing_x        = 0
    missing_y        = 0
    missing_frame    = 0
    duplicate_count  = 0
    invalid_ts_count = 0

    fc_vals, fc_cnts = [], []                 # frame -> observation count
    d_frames, d_dx, d_dy, d_dx_sq, d_dy_sq, d_cnt = [], [], [], [], [], []

    for batch in pf.iter_batches(batch_size=BATCH, columns=required):
        df = batch.to_pandas()
        total_rows += len(df)

        # --- checks 1-3: missing values ---
        missing_particle += int(df[particle_col].isna().sum())
        missing_x        += int(df[x_col].isna().sum())
        missing_y        += int(df[y_col].isna().sum())
        missing_frame    += int(df[frame_col].isna().sum())

        df_clean = df.dropna(subset=required)
        if df_clean.empty:
            continue

        p_arr = df_clean[particle_col].to_numpy()
        f_arr = df_clean[frame_col].to_numpy()
        x_arr = df_clean[x_col].to_numpy()
        y_arr = df_clean[y_col].to_numpy()

        # --- check 5: invalid timestamps ---
        invalid_ts_count += int((f_arr < 0).sum())

        vals, cnts = np.unique(f_arr, return_counts=True)
        fc_vals.append(vals)
        fc_cnts.append(cnts)

        pidx_all, pidx, frame, gap, dx, dy = tracker.update(p_arr, f_arr, x_arr, y_arr)
        obs_per_particle += np.bincount(pidx_all, minlength=len(ids))

        # --- check 4: duplicate (particle, frame) -> same frame as previous row
        #     of that particle (now also catches pairs split across batches) ---
        duplicate_count += int((gap == 0).sum())

        # --- check 6: trajectory discontinuities ---
        has_gap[pidx[gap > 1]] = True

        # --- check 7 input: per-frame drift sums over consecutive pairs ---
        consec = gap == 1
        if consec.any():
            uf, inv = np.unique(frame[consec], return_inverse=True)
            d_frames.append(uf)
            d_dx.append(np.bincount(inv, weights=dx[consec]))
            d_dy.append(np.bincount(inv, weights=dy[consec]))
            d_dx_sq.append(np.bincount(inv, weights=dx[consec] ** 2))
            d_dy_sq.append(np.bincount(inv, weights=dy[consec] ** 2))
            d_cnt.append(np.bincount(inv).astype(np.float64))

    # ----------------------------------------------------------------
    # Post-processing checks
    # ----------------------------------------------------------------
    n_particles    = int(np.count_nonzero(obs_per_particle))
    n_observations = total_rows

    if fc_vals:
        all_v = np.concatenate(fc_vals)
        all_c = np.concatenate(fc_cnts)
        frame_vals, inv = np.unique(all_v, return_inverse=True)
        frame_cnts = np.bincount(inv, weights=all_c).astype(np.int64)
    else:
        frame_vals = np.array([])
        frame_cnts = np.array([], dtype=np.int64)

    frame_min = int(frame_vals[0])  if len(frame_vals) else 0
    frame_max = int(frame_vals[-1]) if len(frame_vals) else 0

    # --- check 6: trajectory discontinuities ---
    discontinuous_particles = int(has_gap.sum())

    # --- check 7: possible drift ---
    drift_detected = False
    drift_vector   = (0.0, 0.0)
    if d_frames:
        uf, inv = np.unique(np.concatenate(d_frames), return_inverse=True)
        sum_dx_f = np.bincount(inv, weights=np.concatenate(d_dx))
        sum_dy_f = np.bincount(inv, weights=np.concatenate(d_dy))
        sum_dx_sq_f = np.bincount(inv, weights=np.concatenate(d_dx_sq))
        sum_dy_sq_f = np.bincount(inv, weights=np.concatenate(d_dy_sq))
        cnt_f    = np.bincount(inv, weights=np.concatenate(d_cnt))
        mean_dx_f = sum_dx_f / cnt_f
        mean_dy_f = sum_dy_f / cnt_f
        global_mean_dx = float(np.mean(mean_dx_f))
        global_mean_dy = float(np.mean(mean_dy_f))

        # A fixed per-frame cutoff misses small but persistent drift. Compare
        # the cumulative mean displacement with the zero-mean Gaussian range,
        # using the observed single-particle variance and particle count at
        # each transition frame, as the drift preview does.
        n_transitions = float(np.sum(cnt_f))
        particle_mean_dx = float(np.sum(sum_dx_f) / n_transitions)
        particle_mean_dy = float(np.sum(sum_dy_f) / n_transitions)
        sigma_sq_x = max(0.0, float(np.sum(sum_dx_sq_f) / n_transitions - particle_mean_dx**2))
        sigma_sq_y = max(0.0, float(np.sum(sum_dy_sq_f) / n_transitions - particle_mean_dy**2))
        cumulative_x = np.cumsum(mean_dx_f)
        cumulative_y = np.cumsum(mean_dy_f)
        null_sd_x = np.sqrt(np.cumsum(sigma_sq_x / cnt_f))
        null_sd_y = np.sqrt(np.cumsum(sigma_sq_y / cnt_f))
        z_x = np.divide(np.abs(cumulative_x), null_sd_x, out=np.zeros_like(cumulative_x), where=null_sd_x > 0)
        z_y = np.divide(np.abs(cumulative_y), null_sd_y, out=np.zeros_like(cumulative_y), where=null_sd_y > 0)
        z_x[(null_sd_x == 0) & (np.abs(cumulative_x) > 0.01)] = np.inf
        z_y[(null_sd_y == 0) & (np.abs(cumulative_y) > 0.01)] = np.inf
        drift_detected = bool(np.any(z_x > 1.96) or np.any(z_y > 1.96))
        drift_vector    = (round(global_mean_dx, 4), round(global_mean_dy, 4))

    # --- check 8: trajectories too short ---
    short_threshold  = 10  # frames
    short_count      = int(np.count_nonzero(
        (obs_per_particle > 0) & (obs_per_particle < short_threshold)
    ))

    # --- check 9: missing frames in sequence ---
    missing_frames_n = len(np.setdiff1d(np.arange(frame_min, frame_max + 1), frame_vals))

    # --- check 10: particle count changes over time ---
    counts_per_frame = frame_cnts
    count_std        = float(np.std(counts_per_frame)) if len(counts_per_frame) > 1 else 0.0
    count_changes    = count_std > (0.1 * float(np.mean(counts_per_frame)))

    # ----------------------------------------------------------------
    # Build ValidationReport
    # ----------------------------------------------------------------
    checks = [
        ValidationCheck(
            name="Missing particle IDs",
            status="passed" if missing_particle == 0 else "warning",
            detail=f"{missing_particle} missing particle ID records" if missing_particle else "",
        ),
        ValidationCheck(
            name="Missing coordinates",
            status="passed" if (missing_x + missing_y) == 0 else "warning",
            detail=f"{missing_x} missing X, {missing_y} missing Y" if (missing_x + missing_y) else "",
        ),
        ValidationCheck(
            name="Missing timestamps",
            status="passed" if missing_frame == 0 else "warning",
            detail=f"{missing_frame} missing frame values" if missing_frame else "",
        ),
        ValidationCheck(
            name="Duplicate observations",
            status="passed" if duplicate_count == 0 else "warning",
            detail=f"{duplicate_count} duplicate (particle, frame) pairs found",
        ),
        ValidationCheck(
            name="Invalid/inconsistent timestamps",
            status="passed" if invalid_ts_count == 0 else "warning",
            detail=f"{invalid_ts_count} negative or invalid frame values" if invalid_ts_count else "",
        ),
        ValidationCheck(
            name="Trajectory discontinuities",
            status="passed" if discontinuous_particles == 0 else "warning",
            detail=f"{discontinuous_particles} particles have frame gaps in their trajectory",
        ),
        ValidationCheck(
            name="Possible Drift",
            status="warning" if drift_detected else "passed",
            detail=(
                f"Particles show a possible trend in a certain direction. "
                f"Estimated drift vector: {drift_vector} px/frame"
            ) if drift_detected else "",
            correctable=drift_detected,
        ),
        ValidationCheck(
            name="Trajectories too short",
            status="passed" if short_count == 0 else "warning",
            detail=f"{short_count} particles have fewer than {short_threshold} frames",
        ),
        ValidationCheck(
            name="Missing frames",
            status="passed" if missing_frames_n == 0 else "warning",
            detail=f"{missing_frames_n} frame numbers missing from the sequence",
        ),
        ValidationCheck(
            name="Particle count changes over time",
            status="passed" if not count_changes else "warning",
            detail=f"Particle count std={count_std:.1f} suggests significant variation" if count_changes else "",
        ),
    ]

    return ValidationReport(
        filename=filepath.split("/")[-1].split("\\")[-1],
        n_particles=n_particles,
        n_observations=n_observations,
        frame_range=(frame_min, frame_max),
        checks=checks,
    )
