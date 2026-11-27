"""
core/trajectory_stream.py
Vectorised helpers shared by validator.py and preprocessor.py.

Replaces the per-row Python loops (dict of "previous position per particle")
with numpy operations, while keeping the same semantics: rows are processed
in file order and each row is compared with the previous row of the same
particle, even when that row came from an earlier batch.
"""

import numpy as np
import os
import threading


_PARTICLE_ID_CACHE_LOCK = threading.Lock()
_PARTICLE_ID_CACHE_KEY = None
_PARTICLE_ID_CACHE = None


def collect_particle_ids(parquet_file, particle_col, batch_size=1_000_000, cache_path=None):
    """Sorted array of all distinct particle ids (null / NaN ignored)."""
    global _PARTICLE_ID_CACHE_KEY, _PARTICLE_ID_CACHE

    cache_key = None
    if cache_path:
        try:
            stat = os.stat(cache_path)
            cache_key = (os.path.abspath(cache_path), stat.st_size, stat.st_mtime_ns, particle_col)
            with _PARTICLE_ID_CACHE_LOCK:
                if cache_key == _PARTICLE_ID_CACHE_KEY:
                    return _PARTICLE_ID_CACHE
        except OSError:
            cache_key = None

    chunks = []
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=[particle_col]):
        a = batch.column(0).to_numpy(zero_copy_only=False)
        if a.dtype.kind == "f":
            a = a[~np.isnan(a)]
        chunks.append(np.unique(a))
    result = np.unique(np.concatenate(chunks)) if chunks else np.array([], dtype=np.int64)
    if cache_key is not None:
        with _PARTICLE_ID_CACHE_LOCK:
            _PARTICLE_ID_CACHE_KEY = cache_key
            _PARTICLE_ID_CACHE = result
    return result


class PrevRowTracker:
    """
    Streaming "previous row of the same particle" lookup.

    update(p, f, x, y) takes one batch (arrays, file order) and returns
        pidx_all : index of every row's particle in `ids`
        pidx     : particle index, only for rows that have a previous row
        frame    : frame of those rows
        gap      : frame - previous_frame (1 = consecutive, 0 = duplicate)
        dx, dy   : x - previous_x, y - previous_y
    """

    def __init__(self, ids):
        self.ids = ids
        n = len(ids)
        self.seen = np.zeros(n, dtype=bool)
        self.last_f = np.zeros(n, dtype=np.float64)
        self.last_x = np.zeros(n, dtype=np.float64)
        self.last_y = np.zeros(n, dtype=np.float64)

    def update(self, p, f, x, y):
        empty = np.empty(0)
        pidx_all = np.searchsorted(self.ids, p)
        if len(pidx_all) == 0:
            return pidx_all, empty.astype(np.int64), empty, empty, empty, empty

        # group rows by particle, keeping file order inside each group
        order = np.argsort(pidx_all, kind="stable")
        ps = pidx_all[order]
        fs = f[order].astype(np.float64)
        xs = x[order].astype(np.float64)
        ys = y[order].astype(np.float64)
        n = len(ps)

        prev_f = np.empty(n); prev_x = np.empty(n); prev_y = np.empty(n)
        prev_f[1:] = fs[:-1]; prev_x[1:] = xs[:-1]; prev_y[1:] = ys[:-1]
        has_prev = np.ones(n, dtype=bool)

        # first row of each particle in this batch -> look in carried state
        gi = np.flatnonzero(np.concatenate(([True], ps[1:] != ps[:-1])))
        gp = ps[gi]
        prev_f[gi] = self.last_f[gp]
        prev_x[gi] = self.last_x[gp]
        prev_y[gi] = self.last_y[gp]
        has_prev[gi] = self.seen[gp]

        # last row of each particle in this batch -> new carried state
        li = np.flatnonzero(np.concatenate((ps[1:] != ps[:-1], [True])))
        lp = ps[li]
        self.seen[lp] = True
        self.last_f[lp] = fs[li]
        self.last_x[lp] = xs[li]
        self.last_y[lp] = ys[li]

        m = has_prev
        return (pidx_all, ps[m], fs[m], fs[m] - prev_f[m],
                xs[m] - prev_x[m], ys[m] - prev_y[m])
