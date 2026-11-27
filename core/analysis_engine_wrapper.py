"""
core/analysis_engine_wrapper.py
Wraps analysis_engine.py so it can be called from the UI without blocking
or popping up matplotlib windows.
"""

import sys
import os
import threading
import matplotlib

# Force non-interactive backend to prevent plt.show() from opening windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# We must ensure the sttcse_project directory is in the path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import analysis_engine as _engine

_ENGINE_RUN_LOCK = threading.Lock()


def disable_plots(func):
    """Decorator to temporarily disable plt.show and plt.savefig during execution."""
    def wrapper(*args, **kwargs):
        with _ENGINE_RUN_LOCK:
            original_show = plt.show
            original_savefig = plt.savefig
            plt.show = lambda *a, **kw: None
            plt.savefig = lambda *a, **kw: None
            try:
                return func(*args, **kwargs)
            finally:
                plt.show = original_show
                plt.savefig = original_savefig
                plt.close("all")
            
    return wrapper


@disable_plots
def run_analysis(
    filepath: str,
    params: dict,
    column_map: dict = None,
    statistic: str = "Ensemble mean ± 95% CI",
    particle_subset: str = "All valid trajectories",
    output_dir: str = ".",
    descriptor_name: str = "",
):
    """
    Runs the lag metrics computation from analysis_engine.py.
    Overrides module constants with user parameters.
    """
    _engine.FILE = filepath
    _engine.FRAME_RATE_HZ = float(params.get("frame_rate", _engine.DEFAULT_FRAME_RATE_HZ))
    micrometers_per_pixel = float(params.get("pixel_scale", 0.065))
    if micrometers_per_pixel <= 0 or _engine.FRAME_RATE_HZ <= 0:
        raise ValueError("Frame rate and pixel scale must be positive.")
    _engine.PIXELS_PER_MICRON = 1.0 / micrometers_per_pixel
    _engine.FRAME_INTERVAL_SEC = 1.0 / _engine.FRAME_RATE_HZ
    _engine.COLUMN_MAP = column_map or {
        "particle_id": "particle", "frame": "frame", "x": "x", "y": "y"
    }
    _engine.COORD_SYSTEM = params.get("coord_system", "Cartesian (X, Y)")
    _engine.MSD_STATISTIC = statistic
    _engine.PARTICLE_SUBSET = particle_subset
    _engine.OUTPUT_DIR = output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Run the lag metrics (this computes MSD, NGP, Van Hove and writes CSVs)
    summary = _engine.calculate_lag_metrics(statistic, particle_subset)
    
    # Pair correlation requires another full file pass. Compute it only
    # when that descriptor is requested.
    if "pair correlation" in descriptor_name.lower():
        _engine.calculate_pair_correlation()
    return summary
