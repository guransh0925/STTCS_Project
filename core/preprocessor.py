"""
core/preprocessor.py
Wraps shift_correction.py into a callable function.
Math: UNTOUCHED — same two-pass drift correction algorithm.
Only changes: parameters passed in, plt.show() removed, figures returned.
"""

import os
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no pop-up windows
import matplotlib.pyplot as plt

from core.trajectory_stream import collect_particle_ids, PrevRowTracker



def analyze_drift(filepath: str, column_map: dict, progress_callback=None, n_simulations: int = 100) -> dict:
    """Analyse observed per-frame drift and compare it with a Gaussian Brownian null.

    This function is preview-only: it never writes or modifies the input dataset.
    Consecutive displacements are calculated for each particle in file order; a
    transition contributes only when its frame gap is exactly one.
    """
    particle_col = column_map.get("particle_id", "particle")
    frame_col = column_map.get("frame", "frame")
    x_col = column_map.get("x", "x")
    y_col = column_map.get("y", "y")
    batch_size = 500_000
    pf = pq.ParquetFile(filepath)
    total_rows = pf.metadata.num_rows
    ids = collect_particle_ids(pf, particle_col, batch_size, cache_path=filepath)
    tracker = PrevRowTracker(ids)
    max_frame = -1
    sum_dx = np.zeros(0, dtype=np.float64)
    sum_dy = np.zeros(0, dtype=np.float64)
    counts = np.zeros(0, dtype=np.int64)
    all_dx_sum = all_dy_sum = all_dx_sq = all_dy_sq = 0.0
    n_transitions = 0
    n_batches = max(1, (total_rows + batch_size - 1) // batch_size)

    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_size, columns=[particle_col, frame_col, x_col, y_col]), 1):
        particles = batch.column(particle_col).to_numpy(zero_copy_only=False)
        frames = batch.column(frame_col).to_numpy(zero_copy_only=False)
        xs = batch.column(x_col).to_numpy(zero_copy_only=False)
        ys = batch.column(y_col).to_numpy(zero_copy_only=False)
        ok_rows = (~pd.isna(particles) & np.isfinite(frames) & np.isfinite(xs) & np.isfinite(ys))
        particles, frames, xs, ys = particles[ok_rows], frames[ok_rows], xs[ok_rows], ys[ok_rows]
        if len(frames):
            if np.any(frames < 0) or np.any(frames != np.floor(frames)):
                raise ValueError("Frame values must be non-negative integers for drift analysis.")
            batch_max = int(np.max(frames))
            if batch_max > max_frame:
                add = batch_max + 1 - len(sum_dx)
                sum_dx = np.pad(sum_dx, (0, add))
                sum_dy = np.pad(sum_dy, (0, add))
                counts = np.pad(counts, (0, add))
                max_frame = batch_max
            _, _, fr, gap, dx, dy = tracker.update(particles, frames, xs, ys)
            if np.any(gap < 0):
                raise ValueError("Rows for at least one particle are not chronological. Sort each particle's observations by frame and retry.")
            use = (gap == 1) & np.isfinite(dx) & np.isfinite(dy)
            if np.any(use):
                fi = fr[use].astype(np.int64)
                dxv, dyv = dx[use], dy[use]
                sum_dx += np.bincount(fi, weights=dxv, minlength=len(sum_dx))
                sum_dy += np.bincount(fi, weights=dyv, minlength=len(sum_dy))
                counts += np.bincount(fi, minlength=len(counts))
                all_dx_sum += float(dxv.sum()); all_dy_sum += float(dyv.sum())
                all_dx_sq += float(np.dot(dxv, dxv)); all_dy_sq += float(np.dot(dyv, dyv))
                n_transitions += len(dxv)
        if progress_callback:
            progress_callback(min(90, int(90 * bi / n_batches)), f"Analysing particle displacements: batch {bi}/{n_batches}")

    if max_frame < 0 or n_transitions == 0:
        raise ValueError("No valid consecutive-frame particle displacements were found.")
    valid = counts > 0
    mean_dx = np.divide(sum_dx, counts, out=np.zeros_like(sum_dx), where=valid)
    mean_dy = np.divide(sum_dy, counts, out=np.zeros_like(sum_dy), where=valid)
    cumulative_x = np.cumsum(mean_dx)
    cumulative_y = np.cumsum(mean_dy)
    avg_particles = max(1, int(round(float(np.mean(counts[valid])))))
    mu_x, mu_y = all_dx_sum / n_transitions, all_dy_sum / n_transitions
    sigma_x = float(np.sqrt(max(0.0, all_dx_sq / n_transitions - mu_x * mu_x)))
    sigma_y = float(np.sqrt(max(0.0, all_dy_sq / n_transitions - mu_y * mu_y)))
    # Gaussian null: mean displacement of N particles per frame, with zero mean
    # and the empirical single-particle displacement SD from the input data.
    rng = np.random.default_rng(42)
    n_frames = len(counts)
    sim_step_x = rng.normal(0.0, sigma_x / np.sqrt(avg_particles), size=(n_simulations, n_frames))
    sim_step_y = rng.normal(0.0, sigma_y / np.sqrt(avg_particles), size=(n_simulations, n_frames))
    sim_cum_x = np.cumsum(sim_step_x, axis=1)
    sim_cum_y = np.cumsum(sim_step_y, axis=1)
    x_low, x_high = np.percentile(sim_cum_x, [2.5, 97.5], axis=0)
    y_low, y_high = np.percentile(sim_cum_y, [2.5, 97.5], axis=0)
    z_x = float(cumulative_x[-1] / np.std(sim_cum_x[:, -1], ddof=1)) if n_simulations > 1 and np.std(sim_cum_x[:, -1], ddof=1) > 0 else 0.0
    z_y = float(cumulative_y[-1] / np.std(sim_cum_y[:, -1], ddof=1)) if n_simulations > 1 and np.std(sim_cum_y[:, -1], ddof=1) > 0 else 0.0

    frames = np.arange(n_frames)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, constrained_layout=True)
    axes[0, 0].plot(frames, mean_dx, linewidth=0.7, color="#1C7ED6")
    axes[0, 0].set_title("Mean Δx per frame", fontsize=9)
    axes[0, 0].set_ylabel("Δx (px/frame)", fontsize=8)
    axes[0, 1].plot(frames, mean_dy, linewidth=0.7, color="#E8590C")
    axes[0, 1].set_title("Mean Δy per frame", fontsize=9)
    axes[0, 1].set_ylabel("Δy (px/frame)", fontsize=8)
    axes[1, 0].fill_between(frames, x_low, x_high, alpha=0.22, color="#1C7ED6", label="95% Gaussian band")
    axes[1, 0].plot(frames, cumulative_x, linewidth=0.9, color="#1C7ED6", label="Observed")
    axes[1, 0].set_title("Cumulative X drift", fontsize=9)
    axes[1, 0].set_ylabel("Cumul. X (px)", fontsize=8)
    axes[1, 1].fill_between(frames, y_low, y_high, alpha=0.22, color="#E8590C", label="95% Gaussian band")
    axes[1, 1].plot(frames, cumulative_y, linewidth=0.9, color="#E8590C", label="Observed")
    axes[1, 1].set_title("Cumulative Y drift", fontsize=9)
    axes[1, 1].set_ylabel("Cumul. Y (px)", fontsize=8)
    for ax in axes.flat:
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_xlabel("Frame", fontsize=8)
        ax.legend(fontsize=7, loc="best")
        ax.tick_params(labelsize=7)
    fig.suptitle("Drift analysis — Gaussian Brownian comparison", fontsize=10)
    if progress_callback:
        progress_callback(100, "Drift analysis preview ready")
    return {
        "preview_figure": fig, "frame_count": n_frames, "valid_transitions": n_transitions,
        "average_particles_per_frame": avg_particles, "sigma_particle_x": sigma_x, "sigma_particle_y": sigma_y,
        "final_cumulative_dx": float(cumulative_x[-1]), "final_cumulative_dy": float(cumulative_y[-1]),
        "brownian_final_z_x": z_x, "brownian_final_z_y": z_y, "n_simulations": n_simulations,
        # Raw per-frame arrays so the dialog can recompute windowed correction instantly
        "sum_dx_arr": sum_dx.copy(), "sum_dy_arr": sum_dy.copy(), "count_arr": counts.copy(),
        "mean_dx_arr": mean_dx.copy(), "mean_dy_arr": mean_dy.copy(),
    }

def apply_drift_correction(
    filepath: str,
    output_filepath: str,
    column_map: dict,
    frames_per_window: int = 500,
    progress_callback=None,
    correct_x: bool = True,
    correct_y: bool = True,
) -> dict:
    """
    Runs the exact same shift correction algorithm from shift_correction.py.
    Math is untouched — only wrapped into a callable function.

    Args:
        filepath:          path to input parquet
        output_filepath:   path to write corrected parquet
        column_map:        {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
        frames_per_window: number of frames per drift-estimation window.
                           Within each window the per-frame drift rate is
                           estimated as the count-weighted mean displacement
                           across all transitions in that window and applied
                           uniformly to every frame in the window.
                           1 → per-frame correction (most detail, most noise).
                           Large values → smoother, slower-varying correction.
        progress_callback: optional fn(percent: int, message: str)
        correct_x: subtract estimated drift from X only when True
        correct_y: subtract estimated drift from Y only when True

    Returns: {
        "mean_dx": float,
        "mean_dy": float,
        "output_file": str,
        "before_figure": matplotlib.figure.Figure,
        "after_figure":  matplotlib.figure.Figure,
        "drift_vector":  (float, float),
        "n_observations": int,
    }
    """
    particle_col = column_map.get("particle_id", "particle")
    frame_col    = column_map.get("frame",       "frame")
    x_col        = column_map.get("x",           "x")
    y_col        = column_map.get("y",           "y")

    row_batch_size = 1_000_000

    pf = pq.ParquetFile(filepath)
    total_rows = pf.metadata.num_rows

    # ----------------------------------------------------------------
    # PASS 1 — same algorithm as shift_correction.py
    # Calculate frame-to-frame drift
    # ----------------------------------------------------------------
    max_frame = -1
    sum_dx    = np.zeros(0, dtype=np.float64)
    sum_dy    = np.zeros(0, dtype=np.float64)
    count_arr = np.zeros(0, dtype=np.int64)
    sum_sq_dx = 0.0
    sum_sq_dy = 0.0
    n_valid_transitions = 0

    # Vectorised: previous row of the same particle is found with numpy
    # (same semantics as the old per-row dict, no Python loop over rows).
    pf = pq.ParquetFile(filepath)
    tracker = PrevRowTracker(
        collect_particle_ids(pf, particle_col, row_batch_size, cache_path=filepath)
    )

    for batch_num, batch in enumerate(
        pf.iter_batches(batch_size=row_batch_size, columns=[particle_col, frame_col, x_col, y_col]),
        start=1
    ):
        particles = batch.column(particle_col).to_numpy(zero_copy_only=False)
        frames = batch.column(frame_col).to_numpy(zero_copy_only=False)
        x_values = batch.column(x_col).to_numpy(zero_copy_only=False)
        y_values = batch.column(y_col).to_numpy(zero_copy_only=False)

        # Skip rows with missing IDs/frames/coordinates; they cannot define a
        # valid displacement and must not poison the tracker state.
        row_ok = (~pd.isna(particles) & np.isfinite(frames)
                  & np.isfinite(x_values) & np.isfinite(y_values))
        if not row_ok.any():
            if progress_callback:
                pct = 5 + int(35 * batch_num / max(1, total_rows // row_batch_size))
                progress_callback(min(pct, 40), f"Pass 1: batch {batch_num}...")
            continue
        particles = particles[row_ok]
        frames = frames[row_ok]
        x_values = x_values[row_ok]
        y_values = y_values[row_ok]

        batch_max = int(np.max(frames))
        if batch_max > max_frame:
            new_size = batch_max + 1
            sum_dx = np.pad(sum_dx, (0, new_size - len(sum_dx)))
            sum_dy = np.pad(sum_dy, (0, new_size - len(sum_dy)))
            count_arr = np.pad(count_arr, (0, new_size - len(count_arr)))
            max_frame = batch_max

        _, _, fr, gap, dx, dy = tracker.update(
            particles, frames, x_values, y_values,
        )
        # The streaming tracker pairs rows in file order. Fail rather than
        # silently produce incorrect drift if a particle's rows go backwards.
        if np.any(gap < 0):
            raise ValueError(
                "The input Parquet rows are not chronological for each particle. "
                "Sort by frame (and particle ID within frame) and retry."
            )
        ok = gap == 1
        if ok.any():
            fi = fr[ok].astype(np.int64)
            dx_ok = dx[ok]
            dy_ok = dy[ok]
            finite = np.isfinite(dx_ok) & np.isfinite(dy_ok)
            fi = fi[finite]
            dx_ok = dx_ok[finite]
            dy_ok = dy_ok[finite]
            n_bins = len(sum_dx)
            if len(fi):
                sum_dx += np.bincount(fi, weights=dx_ok, minlength=n_bins)
                sum_dy += np.bincount(fi, weights=dy_ok, minlength=n_bins)
                count_arr += np.bincount(fi, minlength=n_bins)
                sum_sq_dx += float(np.dot(dx_ok, dx_ok))
                sum_sq_dy += float(np.dot(dy_ok, dy_ok))
                n_valid_transitions += len(dx_ok)

        if progress_callback:
            pct = 5 + int(35 * batch_num / max(1, total_rows // row_batch_size))
            progress_callback(min(pct, 40), f"Pass 1: batch {batch_num}...")

    if max_frame < 0:
        max_frame = 0
        sum_dx = np.zeros(1, dtype=np.float64)
        sum_dy = np.zeros(1, dtype=np.float64)
        count_arr = np.zeros(1, dtype=np.int64)

    valid       = count_arr > 0
    mean_dx     = np.where(valid, sum_dx / np.maximum(count_arr, 1), 0.0)
    mean_dy     = np.where(valid, sum_dy / np.maximum(count_arr, 1), 0.0)
    if not np.any(valid):
        raise ValueError("No valid consecutive-frame particle displacements were found.")
    global_mean_dx = float(np.mean(mean_dx[valid]))
    global_mean_dy = float(np.mean(mean_dy[valid]))

    # Null model: independent zero-mean Gaussian particle displacements.
    if n_valid_transitions > 1:
        sigma_particle_x = float(np.sqrt(max(0.0, sum_sq_dx / n_valid_transitions
                                               - (sum_dx.sum() / n_valid_transitions) ** 2)))
        sigma_particle_y = float(np.sqrt(max(0.0, sum_sq_dy / n_valid_transitions
                                               - (sum_dy.sum() / n_valid_transitions) ** 2)))
    else:
        sigma_particle_x = sigma_particle_y = 0.0
    frame_se_x = np.divide(sigma_particle_x, np.sqrt(count_arr),
                           out=np.zeros_like(mean_dx), where=count_arr > 0)
    frame_se_y = np.divide(sigma_particle_y, np.sqrt(count_arr),
                           out=np.zeros_like(mean_dy), where=count_arr > 0)
    observed_cum_x = np.cumsum(mean_dx)
    observed_cum_y = np.cumsum(mean_dy)
    rng = np.random.default_rng(42)
    n_simulations = 100
    sim_cum_x = np.cumsum(rng.normal(0.0, frame_se_x, size=(n_simulations, len(frame_se_x))), axis=1)
    sim_cum_y = np.cumsum(rng.normal(0.0, frame_se_y, size=(n_simulations, len(frame_se_y))), axis=1)
    null_x_low, null_x_high = np.percentile(sim_cum_x, [2.5, 97.5], axis=0)
    null_y_low, null_y_high = np.percentile(sim_cum_y, [2.5, 97.5], axis=0)
    final_null_sd_x = float(np.std(sim_cum_x[:, -1], ddof=1)) if len(frame_se_x) else 0.0
    final_null_sd_y = float(np.std(sim_cum_y[:, -1], ddof=1)) if len(frame_se_y) else 0.0
    final_z_x = float(observed_cum_x[-1] / final_null_sd_x) if final_null_sd_x > 0 else 0.0
    final_z_y = float(observed_cum_y[-1] / final_null_sd_y) if final_null_sd_y > 0 else 0.0

    if progress_callback:
        progress_callback(40, "Pass 1 complete. Building cumulative drift correction...")

    # ----------------------------------------------------------------
    # Windowed smoothing of per-frame drift estimates.
    #
    # Frames are grouped into non-overlapping windows of `frames_per_window`.
    # Within each window the best per-frame drift estimate is the total
    # displacement summed over all particle transitions in the window divided
    # by the total transition count — i.e. a count-weighted average that uses
    # every particle observation, not just the per-frame means.  This single
    # rate is then applied uniformly to every frame in the window, producing a
    # piecewise-constant smoothed drift signal.
    #
    # Special cases:
    #   frames_per_window == 1  → identical to the original per-frame correction.
    #   frames_per_window >= total frames → single global drift rate (most smoothing).
    # ----------------------------------------------------------------
    n_frames_total = len(mean_dx)
    smoothed_dx = np.empty_like(mean_dx)
    smoothed_dy = np.empty_like(mean_dy)
    w = max(1, int(frames_per_window))
    for win_start in range(0, n_frames_total, w):
        win_end = min(win_start + w, n_frames_total)
        win_counts = count_arr[win_start:win_end]
        total_win_count = int(win_counts.sum())
        if total_win_count > 0:
            win_dx = float(sum_dx[win_start:win_end].sum()) / total_win_count
            win_dy = float(sum_dy[win_start:win_end].sum()) / total_win_count
        else:
            win_dx = 0.0
            win_dy = 0.0
        smoothed_dx[win_start:win_end] = win_dx
        smoothed_dy[win_start:win_end] = win_dy

    frame_ids = np.arange(max_frame + 1)
    local_cum_dx = np.cumsum(smoothed_dx)
    local_cum_dy = np.cumsum(smoothed_dy)

    if progress_callback:
        progress_callback(50, "Cumulative drift computed. Applying correction...")

    # ----------------------------------------------------------------
    # PASS 2 — apply correction, write output parquet
    # ----------------------------------------------------------------
    pf         = pq.ParquetFile(filepath)
    schema     = pf.schema_arrow
    writer     = None
    rows_written = 0

    for batch_num, batch in enumerate(
        pf.iter_batches(batch_size=row_batch_size),
        start=1
    ):
        df = batch.to_pandas()

        frames_arr = df[frame_col].to_numpy(dtype=np.int64)
        cum_dx_arr = local_cum_dx[frames_arr]
        cum_dy_arr = local_cum_dy[frames_arr]

        # Leave an unselected coordinate unchanged.
        if correct_x:
            df[x_col] = df[x_col] - cum_dx_arr
        if correct_y:
            df[y_col] = df[y_col] - cum_dy_arr

        corrected_batch = pa.RecordBatch.from_pandas(df, schema=schema)

        if writer is None:
            writer = pq.ParquetWriter(output_filepath, schema)
        writer.write_batch(corrected_batch)

        rows_written += len(df)

        if progress_callback:
            pct = 50 + int(45 * rows_written / max(1, total_rows))
            progress_callback(pct, f"Pass 2: writing corrected data...")

    if writer:
        writer.close()

    if progress_callback:
        progress_callback(95, "Generating comparison plots...")

    # ----------------------------------------------------------------
    # Generate before/after figures for the Drift Dialog
    # (same plots as shift_correction.py, returned as Figure objects)
    # ----------------------------------------------------------------
    fig_before, axes_before = plt.subplots(2, 2, figsize=(7, 5), sharex="col", constrained_layout=True)
    axes_before[0, 0].plot(frame_ids, mean_dx, linewidth=0.65, color="#1C7ED6")
    axes_before[0, 1].plot(frame_ids, mean_dy, linewidth=0.65, color="#E8590C")
    axes_before[1, 0].fill_between(frame_ids, null_x_low, null_x_high, alpha=0.22,
                                   color="#1C7ED6", label="95% null band")
    axes_before[1, 0].plot(frame_ids, observed_cum_x, linewidth=0.9,
                           color="#1C7ED6", label="Observed")
    axes_before[1, 0].plot(frame_ids, local_cum_dx, linewidth=1.1, color="#0A4B8C",
                           linestyle="--", label=f"Windowed (w={w})")
    axes_before[1, 1].fill_between(frame_ids, null_y_low, null_y_high, alpha=0.22,
                                   color="#E8590C", label="95% null band")
    axes_before[1, 1].plot(frame_ids, observed_cum_y, linewidth=0.9,
                           color="#E8590C", label="Observed")
    axes_before[1, 1].plot(frame_ids, local_cum_dy, linewidth=1.1, color="#A0300A",
                           linestyle="--", label=f"Windowed (w={w})")
    axes_before[0, 0].set_title("Mean Δx per frame", fontsize=8)
    axes_before[0, 1].set_title("Mean Δy per frame", fontsize=8)
    axes_before[1, 0].set_title("Cumulative X drift", fontsize=8)
    axes_before[1, 1].set_title("Cumulative Y drift", fontsize=8)
    for ax in axes_before.flat:
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.tick_params(labelsize=7)
    axes_before[0, 0].set_ylabel("Δx (px/frame)", fontsize=7)
    axes_before[0, 1].set_ylabel("Δy (px/frame)", fontsize=7)
    axes_before[1, 0].set_ylabel("Cumul. X (px)", fontsize=7)
    axes_before[1, 1].set_ylabel("Cumul. Y (px)", fontsize=7)
    axes_before[1, 0].set_xlabel("Frame", fontsize=7)
    axes_before[1, 1].set_xlabel("Frame", fontsize=7)
    axes_before[1, 0].legend(fontsize=6, loc="best")
    axes_before[1, 1].legend(fontsize=6, loc="best")
    fig_before.suptitle("Drift analysis — Gaussian Brownian comparison", fontsize=10)

    correction_step_x = np.diff(local_cum_dx, prepend=0.0)
    correction_step_y = np.diff(local_cum_dy, prepend=0.0)
    residual_cum_x = np.cumsum(mean_dx - correction_step_x) if correct_x else observed_cum_x
    residual_cum_y = np.cumsum(mean_dy - correction_step_y) if correct_y else observed_cum_y
    fig_after, axes_after = plt.subplots(2, 1, figsize=(6, 4), sharex=True, constrained_layout=True)
    axes_after[0].plot(frame_ids, residual_cum_x, linewidth=0.9, color="#1C7ED6")
    axes_after[1].plot(frame_ids, residual_cum_y, linewidth=0.9, color="#E8590C")
    axes_after[0].axhline(0, color="gray", linestyle="--", linewidth=0.5)
    axes_after[1].axhline(0, color="gray", linestyle="--", linewidth=0.5)
    axes_after[0].set_ylabel("Residual X (px)", fontsize=8)
    axes_after[1].set_ylabel("Residual Y (px)", fontsize=8)
    axes_after[1].set_xlabel("Frame", fontsize=8)
    fig_after.suptitle(
        f"Residual after correction — X={'yes' if correct_x else 'no'}, "
        f"Y={'yes' if correct_y else 'no'}", fontsize=9
    )
    for ax in axes_after:
        ax.tick_params(labelsize=7)

    if progress_callback:
        progress_callback(100, "Done.")

    return {
        "mean_dx":       global_mean_dx,
        "mean_dy":       global_mean_dy,
        "drift_vector":  (round(global_mean_dx, 4), round(global_mean_dy, 4)),
        "output_file":   output_filepath,
        "n_observations": rows_written,
        "correct_x": bool(correct_x),
        "correct_y": bool(correct_y),
        "final_cumulative_dx": float(np.sum(mean_dx)),
        "final_cumulative_dy": float(np.sum(mean_dy)),
        "brownian_simulations": n_simulations,
        "brownian_final_z_x": final_z_x,
        "brownian_final_z_y": final_z_y,
        "brownian_sigma_particle_x": sigma_particle_x,
        "brownian_sigma_particle_y": sigma_particle_y,
        "before_figure": fig_before,
        "after_figure":  fig_after,
    }
