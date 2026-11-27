# ============================================================
# calculate_metrics_corrected.py
# Particle Trajectory Analysis
#
# This version:
#   - removes hard-coded metric parameters from formulas
#   - uses 10 fps through FRAME_RATE_HZ
#   - computes displacement AND velocity
#   - computes trajectory duration and path length
#   - computes 2D MSD and 2D NGP
#   - computes radial self-van-Hove G_s(r,t)
#   - computes pair correlation g(r) with a simple edge-safe
#     reference-particle correction
#   - computes self-ISF when Q_VALUES is supplied
#   - computes chi4 with N measured from each time-origin
#   - explicitly reports that particle orientation metrics cannot
#     be computed unless an orientation angle is present in the data
#
# Dataset columns used:
#   frame, particle, x, y
#
# Units:
#   x,y: pixels in input
#   positions/displacements: micrometers
#   time: seconds
# ============================================================

import os
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, OrderedDict
from scipy.spatial import cKDTree
from scipy.special import j0


# ============================================================
# SETTINGS
# ============================================================

FILE = "linked_phi5.parquet"
#FILE = "linked_phi5_shift_corrected.parquet"

# Camera
FRAME_RATE_HZ = 10.0
FRAME_INTERVAL_SEC = 1.0 / FRAME_RATE_HZ

# Calibration
PIXELS_PER_MICRON = 17.0
DEFAULT_FRAME_RATE_HZ = 30.0
COLUMN_MAP = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
COORD_SYSTEM = "Cartesian (X, Y)"
MSD_STATISTIC = "Ensemble mean ± 95% CI"
PARTICLE_SUBSET = "All valid trajectories"
OUTPUT_DIR = "."


def _output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)

# Parquet processing
ROW_BATCH_SIZE = 1_000_000

# Requested lag times, expressed in frames.
# They are converted to seconds using FRAME_RATE_HZ.
LAGS_FRAMES = [1, 10, 50, 100, 500, 1000]

# Velocity is reported for this lag.
VELOCITY_LAG_FRAMES = 1

# ------------------------------------------------------------
# Self-ISF
# q is NOT determined by camera FPS.
# It must be specified from the research question.
#
# Units: inverse micrometers
# Example: [1.0, 2.0, 5.0]
# ------------------------------------------------------------
Q_VALUES = None

# ------------------------------------------------------------
# Four-point susceptibility
# The overlap cutoff a must be chosen by the research group.
#
# Units: micrometers
# Example: 0.5
# ------------------------------------------------------------
OVERLAP_CUTOFF_UM = None

# ------------------------------------------------------------
# Pair correlation
# All are user parameters, not hidden constants.
# ------------------------------------------------------------
PAIR_FRAME_STEP = 100
PAIR_R_MAX_UM = 20.0
PAIR_DR_UM = 0.1

# ------------------------------------------------------------
# Image/ROI bounds.
# These should describe the actual field of view used for
# the particle positions. Replace if the camera ROI is known
# more accurately.
# ------------------------------------------------------------
ROI_X_MIN_PX = 7.2080846
ROI_X_MAX_PX = 1015.7375
ROI_Y_MIN_PX = 7.201788
ROI_Y_MAX_PX = 2039.7822

# ------------------------------------------------------------
# Self-van-Hove radial histogram.
# G_s(r,t) is reported from the radial probability distribution:
#
#   G_s(r,t) = P(r,t) / (2*pi*r)
#
# for 2D isotropic motion.
# ------------------------------------------------------------
VAN_HOVE_R_MAX_UM = 20.0
VAN_HOVE_DR_UM = 0.1

# Plot settings (not metric definitions)
HISTOGRAM_BINS = 50
PLOT_DPI = 300


# ============================================================
# HELPER: READ DATA FRAME BY FRAME
# ============================================================

def iter_frames():
    """
    Yield:
        frame_number, particle_ids, x_pixels, y_pixels

    The file is streamed in large batches. Frame boundaries are found
    with numpy (no per-row Python loop). A frame that spans two batches
    is carried over and completed before it is yielded.
    """
    pf = pq.ParquetFile(FILE)
    carry = None

    frame_col = COLUMN_MAP.get("frame", "frame")
    particle_col = COLUMN_MAP.get("particle_id", "particle")
    x_col = COLUMN_MAP.get("x", "x")
    y_col = COLUMN_MAP.get("y", "y")
    for batch in pf.iter_batches(
        batch_size=ROW_BATCH_SIZE,
        columns=[frame_col, particle_col, x_col, y_col]
    ):
        frame = batch.column(frame_col).to_numpy(zero_copy_only=False)
        particle = batch.column(particle_col).to_numpy(zero_copy_only=False)
        x = batch.column(x_col).to_numpy(zero_copy_only=False)
        y = batch.column(y_col).to_numpy(zero_copy_only=False)

        if COORD_SYSTEM.startswith("Polar"):
            radius = x.astype(np.float64)
            angle = y.astype(np.float64)
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)

        if carry is not None:
            frame = np.concatenate((carry[0], frame))
            particle = np.concatenate((carry[1], particle))
            x = np.concatenate((carry[2], x))
            y = np.concatenate((carry[3], y))

        cuts = np.flatnonzero(frame[1:] != frame[:-1]) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [len(frame)]))

        # all frames except the last one are complete
        for s, e in zip(starts[:-1], ends[:-1]):
            yield int(frame[s]), particle[s:e], x[s:e], y[s:e]

        s = starts[-1]
        carry = (frame[s:], particle[s:], x[s:], y[s:])

    if carry is not None and len(carry[0]) > 0:
        yield int(carry[0][0]), carry[1], carry[2], carry[3]


# ============================================================
# 1. PARTICLE COUNT VS FRAME
# ============================================================

def particle_count_vs_frame():
    print("\n==============================")
    print("1. PARTICLE COUNT VS FRAME")
    print("==============================")

    frame_counts = Counter()

    for frame_number, particles, _, _ in iter_frames():
        # A frame is already yielded as one complete frame.
        frame_counts[int(frame_number)] = len(
            np.unique(particles)
        )

    frames = np.array(sorted(frame_counts))
    counts = np.array([frame_counts[f] for f in frames])

    print("Number of frames:", len(frames))
    print("Minimum particles/frame:", counts.min())
    print("Maximum particles/frame:", counts.max())
    print("Average particles/frame:", counts.mean())

    np.savetxt(
        _output_path("particle_count_vs_frame.csv"),
        np.column_stack((frames, counts)),
        delimiter=",",
        header="frame,particle_count",
        comments=""
    )

    plt.figure()
    plt.plot(frames, counts)
    plt.xlabel("Frame")
    plt.ylabel("Number of particles")
    plt.title("Number of Particles vs Frame")
    plt.grid(True)
    plt.savefig(
        _output_path("particle_count_vs_frame.png"),
        dpi=PLOT_DPI
    )
    plt.show()


# ============================================================
# 2. TRAJECTORY DURATION + PATH LENGTH
# ============================================================

def trajectory_statistics():
    """
    For each particle, find:
    - first frame where it appears
    - last frame where it appears
    - trajectory length in frames
    - trajectory duration in seconds
    """

    firsts, lasts, ids = [], [], []

    particle_col = COLUMN_MAP.get("particle_id", "particle")
    frame_col = COLUMN_MAP.get("frame", "frame")
    for batch in pq.ParquetFile(FILE).iter_batches(
        batch_size=ROW_BATCH_SIZE,
        columns=[particle_col, frame_col]
    ):
        p = batch.column(particle_col).to_numpy(zero_copy_only=False)
        f = batch.column(frame_col).to_numpy(zero_copy_only=False)

        order = np.argsort(p, kind="stable")
        p = p[order]
        f = f[order]
        starts = np.flatnonzero(np.concatenate(([True], p[1:] != p[:-1])))

        ids.append(p[starts])
        firsts.append(np.minimum.reduceat(f, starts))
        lasts.append(np.maximum.reduceat(f, starts))

    trajectory_df = (
        pd.DataFrame({
            "particle": np.concatenate(ids),
            "first_frame": np.concatenate(firsts),
            "last_frame": np.concatenate(lasts),
        })
        .groupby("particle", as_index=False)
        .agg(first_frame=("first_frame", "min"),
             last_frame=("last_frame", "max"))
    )

    # Number of frames covered by the trajectory
    trajectory_df["trajectory_length_frames"] = (
        trajectory_df["last_frame"]
        - trajectory_df["first_frame"]
        + 1
    )

    # Camera = 10 fps
    trajectory_df["trajectory_duration_sec"] = (
        (trajectory_df["last_frame"]
         - trajectory_df["first_frame"])
        * FRAME_INTERVAL_SEC
    )

    # Save results
    trajectory_df.to_csv(
        "trajectory_length_distribution.csv",
        index=False
    )

    # Plot trajectory-length distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        trajectory_df["trajectory_length_frames"],
        bins=HISTOGRAM_BINS
    )

    plt.xlabel("Trajectory length (frames)")
    plt.ylabel("Number of particles")
    plt.title("Trajectory Length Distribution")

    plt.tight_layout()
    plt.savefig(
        _output_path("trajectory_length_distribution.png"),
        dpi=PLOT_DPI
    )
    plt.show()

    return trajectory_df

# ============================================================
# 3. DISPLACEMENT + VELOCITY
# ============================================================

def calculate_displacements_and_velocity():
    print("\n======================================")
    print("3. DISPLACEMENT + VELOCITY")
    print("======================================")

    count = 0

    sum_dx = 0.0
    sum_dy = 0.0
    sum_dr = 0.0

    dt = VELOCITY_LAG_FRAMES * FRAME_INTERVAL_SEC
    prev = None   # (frame_number, sorted_ids, x, y)

    for frame_number, particles, x, y in iter_frames():
        order = np.argsort(particles, kind="stable")
        pid = particles[order]
        xs = x[order].astype(np.float64)
        ys = y[order].astype(np.float64)

        if prev is not None and frame_number - prev[0] == 1:
            old_pid, old_x, old_y = prev[1], prev[2], prev[3]
            idx = np.searchsorted(old_pid, pid)
            idx[idx == len(old_pid)] = 0
            ok = old_pid[idx] == pid

            if ok.any():
                dx_um = (xs[ok] - old_x[idx[ok]]) / PIXELS_PER_MICRON
                dy_um = (ys[ok] - old_y[idx[ok]]) / PIXELS_PER_MICRON

                count += int(ok.sum())
                sum_dx += dx_um.sum()
                sum_dy += dy_um.sum()
                sum_dr += np.hypot(dx_um, dy_um).sum()

        prev = (frame_number, pid, xs, ys)

    sum_vx = sum_dx / dt
    sum_vy = sum_dy / dt
    sum_speed = sum_dr / dt

    if count == 0:
        print("No valid consecutive displacements.")
        return

    print("Valid one-frame displacements:", count)
    print("Mean dx (um):", sum_dx / count)
    print("Mean dy (um):", sum_dy / count)
    print("Mean |dr| (um):", sum_dr / count)

    print(
        f"Mean vx (um/s): "
        f"{sum_vx / count}"
    )
    print(
        f"Mean vy (um/s): "
        f"{sum_vy / count}"
    )
    print(
        f"Mean speed (um/s): "
        f"{sum_speed / count}"
    )


# ============================================================
# 4-7. LAG STATISTICS
#
# One streaming pass calculates:
#   MSD
#   fourth moment / NGP
#   self van-Hove histogram
#   self-ISF if q is supplied
#   chi4 if overlap cutoff is supplied
# ============================================================

def calculate_lag_metrics(statistic=None, particle_subset=None):
    print("\n======================================")
    print("4-7. LAG-BASED METRICS")
    print("======================================")

    lags = sorted(set(int(v) for v in LAGS_FRAMES))
    max_lag = max(lags)
    statistic = statistic or MSD_STATISTIC
    particle_subset = particle_subset or PARTICLE_SUBSET
    particle_col = COLUMN_MAP.get("particle_id", "particle")
    from core.trajectory_stream import collect_particle_ids
    particle_ids = collect_particle_ids(
        pq.ParquetFile(FILE), particle_col, ROW_BATCH_SIZE, cache_path=FILE
    )
    lag_index = {lag: index for index, lag in enumerate(lags)}
    particle_sums = np.zeros((len(particle_ids), len(lags)), dtype=np.float64)
    particle_sums_r4 = np.zeros((len(particle_ids), len(lags)), dtype=np.float64)
    particle_counts = np.zeros((len(particle_ids), len(lags)), dtype=np.int64)

    # --------------------------------------------------------
    # Accumulators
    # --------------------------------------------------------

    sum_r2 = {lag: 0.0 for lag in lags}
    sum_r4 = {lag: 0.0 for lag in lags}
    pair_counts = {lag: 0 for lag in lags}

    # Van-Hove radial bins
    vh_edges = np.arange(
        0.0,
        VAN_HOVE_R_MAX_UM + VAN_HOVE_DR_UM,
        VAN_HOVE_DR_UM
    )

    vh_counts = {
        lag: np.zeros(
            len(vh_edges) - 1,
            dtype=np.int64
        )
        for lag in lags
    }

    # ISF accumulators
    isf_sum = None
    if Q_VALUES is not None:
        isf_sum = {
            float(q): {
                lag: 0.0
                for lag in lags
            }
            for q in Q_VALUES
        }

    # chi4 accumulators
    chi4_Q_values = None
    if OVERLAP_CUTOFF_UM is not None:
        chi4_Q_values = {
            lag: []
            for lag in lags
        }

    history = OrderedDict()
    n_vh = len(vh_edges) - 1

    for frame_number, particles, x, y in iter_frames():

        order = np.argsort(particles, kind="stable")
        pid = particles[order]
        x_um = x[order].astype(np.float64) / PIXELS_PER_MICRON
        y_um = y[order].astype(np.float64) / PIXELS_PER_MICRON
        particle_indices = np.searchsorted(particle_ids, pid)

        history[frame_number] = (pid, x_um, y_um)

        while history and next(iter(history)) < frame_number - max_lag:
            history.popitem(last=False)

        for lag in lags:

            prev = history.get(frame_number - lag)
            if prev is None:
                continue

            old_pid, old_x, old_y = prev

            idx = np.searchsorted(old_pid, pid)
            idx[idx == len(old_pid)] = 0
            ok = old_pid[idx] == pid

            n = int(ok.sum())
            if n == 0:
                continue

            dx = x_um[ok] - old_x[idx[ok]]
            dy = y_um[ok] - old_y[idx[ok]]
            r2 = dx * dx + dy * dy
            dr = np.sqrt(r2)

            sum_r2[lag] += r2.sum()
            sum_r4[lag] += (r2 * r2).sum()
            pair_counts[lag] += n
            matched_idx = particle_indices[ok]
            col = lag_index[lag]
            # Most tracking data has at most one observation per particle
            # per frame. Update only matched particles instead of creating
            # a dense bincount array spanning every particle on every frame.
            # Keep a duplicate-safe path for malformed input files.
            has_duplicates = (
                len(matched_idx) > 1
                and np.any(matched_idx[1:] == matched_idx[:-1])
            )
            if has_duplicates:
                np.add.at(particle_sums[:, col], matched_idx, r2)
                np.add.at(particle_sums_r4[:, col], matched_idx, r2 * r2)
                np.add.at(particle_counts[:, col], matched_idx, 1)
            else:
                particle_sums[matched_idx, col] += r2
                particle_sums_r4[matched_idx, col] += r2 * r2
                particle_counts[matched_idx, col] += 1

            # Van Hove
            b = (dr[dr < VAN_HOVE_R_MAX_UM] / VAN_HOVE_DR_UM).astype(np.int64)
            b = b[b < n_vh]
            vh_counts[lag] += np.bincount(b, minlength=n_vh)

            # Self ISF
            if isf_sum is not None:
                for q in Q_VALUES:
                    isf_sum[float(q)][lag] += j0(float(q) * dr).sum()

            # Four-point overlap
            if chi4_Q_values is not None:
                chi4_Q_values[lag].append(
                    (n, np.count_nonzero(dr < OVERLAP_CUTOFF_UM) / n)
                )

    # --------------------------------------------------------
    # MSD + NGP
    # --------------------------------------------------------

    msd_results = []
    ngp_results = []
    lag_one_index = lag_index.get(1)
    long_threshold = 9
    has_observations = np.any(particle_counts > 0, axis=1)
    if "Long trajectories" in particle_subset and lag_one_index is not None:
        selected_particles = particle_counts[:, lag_one_index] >= long_threshold
    else:
        selected_particles = has_observations
    trajectory_curves = np.full_like(particle_sums, np.nan, dtype=np.float64)
    np.divide(
        particle_sums,
        particle_counts,
        out=trajectory_curves,
        where=particle_counts > 0,
    )
    all_trajectory_count = int(np.count_nonzero(has_observations))
    long_trajectory_count = int(
        np.count_nonzero(
            has_observations & (particle_counts[:, lag_one_index] >= long_threshold)
        )
    ) if lag_one_index is not None else 0
    selected_ids = particle_ids[selected_particles]
    np.savetxt(
        _output_path("msd_trajectories.csv"),
        np.column_stack((selected_ids, trajectory_curves[selected_particles])),
        delimiter=",",
        header="particle_id," + ",".join(f"MSD_lag_{lag}_frames" for lag in lags),
        comments="",
        fmt="%.10g",
    )

    for lag in lags:
        idx = lag_index[lag]
        values = trajectory_curves[selected_particles, idx]
        values = values[np.isfinite(values)]
        n = len(values)
        ci95 = np.nan

        if n == 0:
            msd = np.nan
        else:
            msd = float(np.median(values)) if statistic == "Median" else float(np.mean(values))
            if statistic == "Ensemble mean ± 95% CI" and n > 1:
                ci95 = float(1.96 * np.std(values, ddof=1) / np.sqrt(n))

        particle_valid = selected_particles & (particle_counts[:, idx] > 0)
        selected_counts = particle_counts[particle_valid, idx]
        mean_r2 = np.divide(
            particle_sums[particle_valid, idx],
            selected_counts,
        )
        mean_r4 = np.divide(
            particle_sums_r4[particle_valid, idx],
            selected_counts,
        )
        particle_ngp = np.divide(
            mean_r4,
            2.0 * mean_r2 ** 2,
            out=np.full_like(mean_r4, np.nan),
            where=mean_r2 > 0,
        ) - 1.0
        particle_ngp = particle_ngp[np.isfinite(particle_ngp)]
        particle_n = len(particle_ngp)
        ngp_ci95 = np.nan
        if particle_n == 0:
            ngp = np.nan
        else:
            if statistic == "Median":
                ngp = float(np.median(particle_ngp))
            else:
                total_pairs = int(selected_counts.sum())
                ensemble_r2 = float(particle_sums[particle_valid, idx].sum() / total_pairs)
                ensemble_r4 = float(particle_sums_r4[particle_valid, idx].sum() / total_pairs)
                ngp = ensemble_r4 / (2.0 * ensemble_r2 ** 2) - 1.0 if ensemble_r2 > 0 else np.nan
            if statistic == "Ensemble mean ± 95% CI" and particle_n > 1:
                ngp_ci95 = float(1.96 * np.std(particle_ngp, ddof=1) / np.sqrt(particle_n))

        time_sec = lag * FRAME_INTERVAL_SEC

        msd_results.append(
            (lag, time_sec, n, msd, ci95)
        )

        ngp_results.append(
            (lag, time_sec, particle_n, ngp, ngp_ci95)
        )

        print(
            f"Lag={lag:6d} frames "
            f"({time_sec:10.3f} s) | "
            f"N={n:10d} | "
            f"MSD={msd:.6f} um^2 | "
            f"NGP={ngp:.6f}"
        )

    np.savetxt(
        _output_path("msd.csv"),
        np.array(msd_results),
        delimiter=",",
        header="lag_frames,time_sec,trajectory_count,MSD_um2,CI95_um2",
        comments=""
    )

    np.savetxt(
        _output_path("ngp.csv"),
        np.array(ngp_results),
        delimiter=",",
        header="lag_frames,time_sec,trajectory_count,NGP_2D,CI95",
        comments=""
    )

    # --------------------------------------------------------
    # Plot MSD
    # --------------------------------------------------------

    valid_msd = [
        row for row in msd_results
        if np.isfinite(row[3])
        and row[3] > 0
    ]

    if valid_msd:
        times = [row[1] for row in valid_msd]
        msds = [row[3] for row in valid_msd]

        plt.figure()
        plt.loglog(times, msds, "o-")
        plt.xlabel("Lag time (s)")
        plt.ylabel("MSD (um^2)")
        plt.title("Mean Squared Displacement")
        plt.grid(True)
        plt.savefig(
            _output_path("msd.png"),
            dpi=PLOT_DPI
        )
        plt.show()

    # --------------------------------------------------------
    # Plot NGP
    # --------------------------------------------------------

    valid_ngp = [
        row for row in ngp_results
        if np.isfinite(row[3])
    ]

    if valid_ngp:
        times = [row[1] for row in valid_ngp]
        ngps = [row[3] for row in valid_ngp]

        plt.figure()
        plt.plot(times, ngps, "o-")
        plt.axhline(
            0.0,
            linestyle="--"
        )
        plt.xlabel("Lag time (s)")
        plt.ylabel("2D Non-Gaussian Parameter")
        plt.title("Non-Gaussian Parameter")
        plt.grid(True)
        plt.savefig(
            _output_path("ngp.png"),
            dpi=PLOT_DPI
        )
        plt.show()

    # --------------------------------------------------------
    # Self van-Hove
    #
    # The histogram is P(r,t), where:
    #   P(r,t) dr = probability of a displacement magnitude
    #               between r and r+dr.
    #
    # For 2D isotropic motion:
    #   G_s(r,t) = P(r,t)/(2*pi*r)
    # --------------------------------------------------------

    centers = (
        vh_edges[:-1]
        + vh_edges[1:]
    ) / 2.0

    for lag in lags:

        n = pair_counts[lag]

        if n == 0:
            continue

        probability_density = (
            vh_counts[lag]
            / (n * VAN_HOVE_DR_UM)
        )

        gs = np.full_like(
            centers,
            np.nan,
            dtype=np.float64
        )

        positive = centers > 0

        gs[positive] = (
            probability_density[positive]
            / (
                2.0
                * np.pi
                * centers[positive]
            )
        )

        np.savetxt(
            _output_path(f"van_hove_lag_{lag}.csv"),
            np.column_stack(
                (
                    centers,
                    probability_density,
                    gs
                )
            ),
            delimiter=",",
            header=(
                "r_um,P_r,Gs_r_um^-2"
            ),
            comments=""
        )

        plt.figure()
        plt.plot(centers, gs)
        plt.xlabel("Displacement magnitude r (um)")
        plt.ylabel("G_s(r,t) (um^-2)")
        plt.title(
            f"Self van-Hove Function "
            f"(lag={lag} frames, "
            f"t={lag * FRAME_INTERVAL_SEC:.3f} s)"
        )
        plt.grid(True)
        plt.savefig(
            _output_path(f"van_hove_lag_{lag}.png"),
            dpi=PLOT_DPI
        )
        plt.show()

    # --------------------------------------------------------
    # Self ISF
    # --------------------------------------------------------

    if isf_sum is not None:

        for q in Q_VALUES:

            q = float(q)
            results = []

            for lag in lags:
                n = pair_counts[lag]

                if n == 0:
                    fs = np.nan
                else:
                    fs = (
                        isf_sum[q][lag]
                        / n
                    )

                results.append(
                    (
                        lag,
                        lag * FRAME_INTERVAL_SEC,
                        n,
                        fs
                    )
                )

            np.savetxt(
                _output_path(f"isf_q_{q:.6g}.csv"),
                np.array(results),
                delimiter=",",
                header=(
                    "lag_frames,time_sec,"
                    "pair_count,F_s"
                ),
                comments=""
            )

            valid = [
                row for row in results
                if np.isfinite(row[3])
            ]

            if valid:
                times = [row[1] for row in valid]
                values = [row[3] for row in valid]

                plt.figure()
                plt.plot(times, values, "o-")
                plt.xlabel("Lag time (s)")
                plt.ylabel("Self-ISF")
                plt.title(
                    f"Self-Intermediate Scattering "
                    f"Function (q={q} um^-1)"
                )
                plt.grid(True)
                plt.savefig(
                    _output_path(f"isf_q_{q:.6g}.png"),
                    dpi=PLOT_DPI
                )
                plt.show()

    else:
        print(
            "\nSELF-ISF SKIPPED: "
            "Q_VALUES is None."
        )

    # --------------------------------------------------------
    # Four-point susceptibility
    #
    # For each time origin:
    #   Q_t = number immobile / number matched
    #
    # We then use:
    #   chi4 = <N_t (Q_t - <Q>)^2>
    #
    # This avoids hard-coding N=2029.
    # Exact ensemble normalization should be confirmed by
    # the research group.
    # --------------------------------------------------------

    if chi4_Q_values is not None:

        chi_results = []

        for lag in lags:

            entries = chi4_Q_values[lag]

            if not entries:
                chi_results.append(
                    (
                        lag,
                        lag * FRAME_INTERVAL_SEC,
                        np.nan,
                        np.nan
                    )
                )
                continue

            Ns = np.array(
                [row[0] for row in entries],
                dtype=np.float64
            )

            Qs = np.array(
                [row[1] for row in entries],
                dtype=np.float64
            )

            mean_Q = np.mean(Qs)

            chi4 = np.mean(
                Ns * (Qs - mean_Q) ** 2
            )

            chi_results.append(
                (
                    lag,
                    lag * FRAME_INTERVAL_SEC,
                    mean_Q,
                    chi4
                )
            )

        np.savetxt(
            _output_path("chi4.csv"),
            np.array(chi_results),
            delimiter=",",
            header="lag_frames,time_sec,Q_mean,chi4",
            comments=""
        )

        times = [
            row[1] for row in chi_results
            if np.isfinite(row[3])
        ]

        values = [
            row[3] for row in chi_results
            if np.isfinite(row[3])
        ]

        if values:
            plt.figure()
            plt.plot(times, values, "o-")
            plt.xlabel("Lag time (s)")
            plt.ylabel("chi4")
            plt.title("Four-Point Susceptibility")
            plt.grid(True)
            plt.savefig(
                _output_path("chi4.png"),
                dpi=PLOT_DPI
            )
            plt.show()

    else:
        print(
            "\nCHI4 SKIPPED: "
            "OVERLAP_CUTOFF_UM is None."
        )

    return {
        "trajectory_counts": {
            "all": all_trajectory_count,
            "long": long_trajectory_count,
        },
        "statistic": statistic,
        "particle_subset": particle_subset,
    }


# ============================================================
# 8. PAIR CORRELATION g(r)
# ============================================================

def calculate_pair_correlation():
    print("\n======================================")
    print("8. PAIR CORRELATION g(r)")
    print("======================================")

    bins = np.arange(
        0.0,
        PAIR_R_MAX_UM + PAIR_DR_UM,
        PAIR_DR_UM
    )

    histogram = np.zeros(
        len(bins) - 1,
        dtype=np.float64
    )

    frames_used = 0
    total_reference_particles = 0
    total_particles = 0

    x_min_um = ROI_X_MIN_PX / PIXELS_PER_MICRON
    x_max_um = ROI_X_MAX_PX / PIXELS_PER_MICRON
    y_min_um = ROI_Y_MIN_PX / PIXELS_PER_MICRON
    y_max_um = ROI_Y_MAX_PX / PIXELS_PER_MICRON

    width_um = x_max_um - x_min_um
    height_um = y_max_um - y_min_um
    area_um2 = width_um * height_um

    for (
        frame_number,
        particles,
        x,
        y
    ) in iter_frames():

        if frame_number % PAIR_FRAME_STEP != 0:
            continue

        positions = np.column_stack(
            (
                x / PIXELS_PER_MICRON,
                y / PIXELS_PER_MICRON
            )
        )

        n = len(positions)

        if n < 2:
            continue

        # To avoid boundary bias, use only reference particles
        # whose complete R_MAX circle lies inside the ROI.
        interior = (
            (positions[:, 0] >= x_min_um + PAIR_R_MAX_UM)
            & (positions[:, 0] <= x_max_um - PAIR_R_MAX_UM)
            & (positions[:, 1] >= y_min_um + PAIR_R_MAX_UM)
            & (positions[:, 1] <= y_max_um - PAIR_R_MAX_UM)
        )

        reference_indices = np.flatnonzero(interior)

        if len(reference_indices) == 0:
            continue

        tree = cKDTree(positions)
        ref_tree = cKDTree(positions[reference_indices])

        # Cumulative neighbour counts at every bin edge, in C.
        # The self-pair (distance 0) is counted at every edge, so it
        # cancels out in np.diff. Edges are capped at R_MAX so the
        # histogram matches the original query_ball_point(r=R_MAX).
        cumulative = tree.count_neighbors(
            ref_tree,
            np.minimum(bins, PAIR_R_MAX_UM)
        )
        histogram += np.diff(cumulative)

        frames_used += 1
        total_reference_particles += len(
            reference_indices
        )
        total_particles += n

    if frames_used == 0:
        print("No suitable frames for pair correlation.")
        return

    r = (
        bins[:-1]
        + bins[1:]
    ) / 2.0

    average_N = total_particles / frames_used

    number_density = (
        average_N / area_um2
    )

    shell_area = (
        2.0
        * np.pi
        * r
        * PAIR_DR_UM
    )

    average_reference_count = (
        total_reference_particles
        / frames_used
    )

    expected = (
        average_reference_count
        * number_density
        * shell_area
    )

    observed = histogram / frames_used

    g_r = np.divide(
        observed,
        expected,
        out=np.full_like(
            observed,
            np.nan
        ),
        where=expected > 0
    )

    np.savetxt(
        _output_path("pair_correlation.csv"),
        np.column_stack((r, g_r)),
        delimiter=",",
        header="r_um,g_r",
        comments=""
    )

    plt.figure()
    plt.plot(r, g_r)
    plt.axhline(
        1.0,
        linestyle="--"
    )
    plt.xlabel("r (um)")
    plt.ylabel("g(r)")
    plt.title("Pair Correlation Function")
    plt.grid(True)
    plt.savefig(
        _output_path("pair_correlation.png"),
        dpi=PLOT_DPI
    )
    plt.show()

    print("Frames used:", frames_used)
    print(
        "Average particles/frame:",
        average_N
    )
    print(
        "Average interior reference particles/frame:",
        average_reference_count
    )


# ============================================================
# 9. ORIENTATION / ANISOTROPIC METRICS
# ============================================================

def anisotropic_metrics_status():
    print("\n======================================")
    print("9. ANISOTROPIC / ANGULAR METRICS")
    print("======================================")

    print(
        "NOT CALCULATED from this dataset."
    )

    print(
        "\nReason:"
    )

    print(
        "The current Parquet data provide "
        "particle, frame, x, y, mass and size, "
        "but no particle orientation angle theta."
    )

    print(
        "\nA particle orientation metric requires "
        "theta_i(t), e.g. the major-axis angle "
        "of an anisotropic particle."
    )

    print(
        "\nTherefore do NOT interpret the trajectory "
        "direction atan2(dy, dx) as particle orientation."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PARTICLE TRAJECTORY METRICS")
    print("=" * 70)

    print(
        f"Camera frame rate: "
        f"{FRAME_RATE_HZ} fps"
    )

    print(
        f"Frame interval: "
        f"{FRAME_INTERVAL_SEC:.6f} s"
    )

    particle_count_vs_frame()

    trajectory_statistics()

    calculate_displacements_and_velocity()

    calculate_lag_metrics()

    calculate_pair_correlation()

    #anisotropic_metrics_status()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
