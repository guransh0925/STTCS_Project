"""
core/custom_metrics_manager.py
Manages user-defined custom metrics and visualization functions.
Provides persistent storage in the local copy of the app under custom_metrics/,
dynamic loading, code validation, and a standardized execution interface.
"""

import ast
import importlib.util
import inspect
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

def get_custom_metrics_dir() -> str:
    """Return persistent user custom metrics directory (AppData/Local/VISTA/custom_metrics when packaged)."""
    if getattr(sys, "frozen", False):
        path = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "VISTA", "custom_metrics")
        os.makedirs(path, exist_ok=True)
        return path
    app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(app_root, "custom_metrics")


CUSTOM_METRICS_DIR = get_custom_metrics_dir()

# Ensure the custom_metrics directory exists permanently
os.makedirs(CUSTOM_METRICS_DIR, exist_ok=True)
_init_file = os.path.join(CUSTOM_METRICS_DIR, "__init__.py")
if not os.path.exists(_init_file):
    with open(_init_file, "w", encoding="utf-8") as f:
        f.write("# Package marker for user-defined custom metrics\n")


DEFAULT_TEMPLATE_CODE = '''"""
================================================================================
CUSTOM ANALYSIS FUNCTION TEMPLATE
================================================================================
Follow the 3 easy steps below to create your custom analysis metric.
When saved, this function will permanently appear in your Metric dropdown!
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# STEP 1: DEFINE YOUR FUNCTION NAME & DESCRIPTION
# ==============================================================================
# Enter the name of your function below (this appears in the dropdown menu):
FUNCTION_NAME = "Velocity Autocorrelation Function (VACF)"

# Enter a short description of what your metric calculates:
DESCRIPTION = "Computes velocity autocorrelation C(Δt) = ⟨v(t) · v(t+Δt)⟩ over lag times."


# ==============================================================================
# STEP 2: CONFIGURE YOUR SIDEBAR PARAMETERS (OPTIONAL)
# ==============================================================================
# Controls defined here will automatically appear in the right-hand Parameters
# Sidebar. You can adjust them interactively while viewing the plot!
#
# Supported control types:
#   - "spinbox"       : Integer number input (min, max, step, default)
#   - "double_spinbox": Decimal number input (min, max, step, default, decimals)
#   - "slider"        : Horizontal slider bar (min, max, default)
#   - "combobox"      : Dropdown list of choices (options, default)
#   - "checkbox"      : On/off toggle (default: True or False)
#   - "text"          : Single-line text input (default)
#
# If your function does not need sidebar controls, simply set: PARAMETERS = []
# ------------------------------------------------------------------------------
PARAMETERS = [
    {
        "id": "max_lag",                     # Parameter ID (used in code below)
        "label": "Max Lag (frames)",         # Label shown on sidebar
        "type": "spinbox",                   # Control type
        "min": 1,
        "max": 100,
        "step": 1,
        "default": 25,                       # Initial value
    },
    {
        "id": "plot_color",
        "label": "Line Color",
        "type": "combobox",
        "options": ["#3B5BDB (Blue)", "#E03131 (Red)", "#2F9E44 (Green)", "#7950F2 (Purple)", "#1F2937 (Black)"],
        "default": "#3B5BDB (Blue)",
    },
    {
        "id": "normalize",
        "label": "Normalize (C(0) = 1)",
        "type": "checkbox",
        "default": True,
    },
    {
        "id": "show_grid",
        "label": "Show Grid Lines",
        "type": "checkbox",
        "default": True,
    },
    {
        "id": "log_scale",
        "label": "Log-Log Scale",
        "type": "checkbox",
        "default": False,
    },
]


# ==============================================================================
# STEP 3: WRITE YOUR CALCULATION & PLOTTING CODE
# ==============================================================================
def plot_visualization(ax, context, params):
    """
    Renders the metric plot on the Visualisation Screen canvas.
    This function runs automatically whenever this metric is selected or
    when any sidebar parameter is changed.

    Parameters available to you:
    ----------------------------
    ax : matplotlib.axes.Axes
        The Matplotlib canvas on the Visualisation Screen. Draw your plot directly onto 'ax'!

    context : dict
        Access to the current dataset and project configuration:
        - context['load_dataframe']() : Loads trajectories into a pandas DataFrame
                                        with standard columns: ['particle_id', 'frame', 'x', 'y']
                                        (Coordinates x and y are scaled to physical units e.g. μm).
        - context['project_params']   : Dict with project settings e.g. 'frame_rate', 'pixel_scale'.
        - context['filepath']         : File path of the current dataset.

    params : dict
        Current parameter values from the sidebar controls defined in STEP 2.
        Example: params['max_lag'], params['plot_color'], params['normalize']

    Returns (Optional):
    -------------------
    dict or None :
        Return a dictionary to enable the bottom "Export CSV" feature:
        {
            "x_values": list or np.ndarray,
            "y_values": list or np.ndarray,
            "x_label": str,
            "y_label": str,
        }
    """
    # --------------------------------------------------------------------------
    # 3.1. LOAD TRAJECTORY DATA
    # --------------------------------------------------------------------------
    df = context['load_dataframe']()
    if df is None or df.empty:
        ax.text(0.5, 0.5, "No trajectory data available in the current dataset.",
                ha="center", va="center", color="#6B7280", fontsize=12)
        return None

    # --------------------------------------------------------------------------
    # 3.2. RETRIEVE SIDEBAR PARAMETER VALUES
    # --------------------------------------------------------------------------
    max_lag = int(params.get("max_lag", 25))
    color_choice = params.get("plot_color", "#3B5BDB")
    color_hex = color_choice.split()[0] if " " in color_choice else color_choice
    normalize = bool(params.get("normalize", True))
    show_grid = bool(params.get("show_grid", True))
    log_scale = bool(params.get("log_scale", False))

    fps = float(context['project_params'].get('frame_rate', 30.0))
    dt = 1.0 / fps if fps > 0 else 1.0

    # --------------------------------------------------------------------------
    # 3.3. COMPUTE YOUR CUSTOM METRIC (FULLY VECTORIZED - NO PARTICLE LOOPS)
    # --------------------------------------------------------------------------
    # Sort trajectories by particle and frame to guarantee order
    df_sorted = df.sort_values(["particle_id", "frame"]).reset_index(drop=True)

    # Vectorized step check: verify adjacent rows belong to same particle & consecutive frame
    valid_step = (
        (df_sorted["particle_id"] == df_sorted["particle_id"].shift(-1))
        & ((df_sorted["frame"].shift(-1) - df_sorted["frame"]) == 1)
    )

    # Compute instantaneous velocities using vectorized shift
    df_sorted["vx"] = np.where(valid_step, (df_sorted["x"].shift(-1) - df_sorted["x"]) / dt, np.nan)
    df_sorted["vy"] = np.where(valid_step, (df_sorted["y"].shift(-1) - df_sorted["y"]) / dt, np.nan)

    # Filter to valid velocities and index by [particle_id, frame]
    v_df = df_sorted.dropna(subset=["vx", "vy"])[["particle_id", "frame", "vx", "vy"]].set_index(["particle_id", "frame"])

    if v_df.empty:
        ax.text(0.5, 0.5, "Insufficient trajectory frames for velocity calculation.",
                ha="center", va="center", color="#6B7280", fontsize=12)
        return None

    # Compute VACF across all particles simultaneously using MultiIndex joins
    c0 = float((v_df["vx"] ** 2 + v_df["vy"] ** 2).mean())
    vacf_values = [c0]
    lags = [0]

    for lag in range(1, max_lag + 1):
        # Shift the frame index back by 'lag' to pair v(t) with v(t + lag) for the same particle
        shifted = v_df.copy()
        shifted.index = pd.MultiIndex.from_arrays([
            shifted.index.get_level_values(0),
            shifted.index.get_level_values(1) - lag
        ])
        paired = v_df.join(shifted, rsuffix="_lag", how="inner")
        if not paired.empty:
            c_lag = float((paired["vx"] * paired["vx_lag"] + paired["vy"] * paired["vy_lag"]).mean())
        else:
            c_lag = 0.0
        vacf_values.append(c_lag if np.isfinite(c_lag) else 0.0)
        lags.append(lag)

    vacf_arr = np.array(vacf_values)
    lag_times = np.array(lags) * dt
    c0 = vacf_arr[0] if len(vacf_arr) > 0 and vacf_arr[0] != 0 else 1.0

    if normalize and c0 != 0:
        plot_y = vacf_arr / c0
        y_label = "Normalized VACF  C(Δt) / C(0)"
    else:
        plot_y = vacf_arr
        y_label = "VACF  C(Δt) (μm²/s²)"

    # --------------------------------------------------------------------------
    # 3.4. DRAW YOUR PLOT ON THE CANVAS (ax)
    # --------------------------------------------------------------------------
    ax.plot(lag_times, plot_y, 'o-', color=color_hex, linewidth=2, markersize=4, label="VACF")
    if normalize:
        ax.axhline(0, color="#9CA3AF", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_title(FUNCTION_NAME, fontsize=12, fontweight="bold", color="#1F2937")
    ax.set_xlabel("Lag time Δt (s)", fontsize=11, color="#374151")
    ax.set_ylabel(y_label, fontsize=11, color="#374151")

    if log_scale:
        valid = (lag_times > 0) & (plot_y > 0)
        if np.any(valid):
            ax.set_xscale("log")
            ax.set_yscale("log")
    else:
        ax.set_xscale("linear")
        ax.set_yscale("linear")

    if show_grid:
        ax.grid(True, which="major", ls="-", color="#E5E7EB")

    ax.legend(frameon=False, fontsize=10)

    # --------------------------------------------------------------------------
    # 3.5. (OPTIONAL) RETURN DATA FOR THE BOTTOM CSV EXPORT BUTTON
    # --------------------------------------------------------------------------
    return {
        "x_values": lag_times.tolist(),
        "y_values": plot_y.tolist(),
        "x_label": "Lag time Δt (s)",
        "y_label": y_label,
    }
'''


def sanitize_function_id(name: str) -> str:
    """Convert human-friendly name to safe Python module name."""
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = s.strip("_")
    if not s or s[0].isdigit():
        s = f"custom_{s}" if s else "custom_metric"
    return s


def validate_code(code: str) -> Tuple[bool, str]:
    """
    Validate Python syntax and ensure required plotting function is defined.
    Returns (is_valid, error_message).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax Error on line {e.lineno}: {e.msg}"
    except Exception as e:
        return False, f"Code parsing error: {str(e)}"

    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    supported_hooks = {"plot_visualization", "compute_and_plot", "plot_metric", "plot"}
    if not (func_names & supported_hooks):
        return False, (
            "Code must define a plotting function for the Visualisation Screen:\n"
            "'def plot_visualization(ax, context, params):'"
        )

    return True, "Code syntax and structure are valid."


def save_custom_metric(name: str, code: str, metric_id: Optional[str] = None) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Save custom metric code permanently to custom_metrics/<metric_id>.py.
    Returns (success, error_or_id, metric_info).
    """
    clean_name = name.strip()
    if not clean_name:
        return False, "Function name cannot be empty.", None

    is_valid, msg = validate_code(code)
    if not is_valid:
        return False, msg, None

    if not metric_id:
        metric_id = sanitize_function_id(clean_name)

    filename = f"{metric_id}.py"
    filepath = os.path.join(CUSTOM_METRICS_DIR, filename)

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)
    except OSError as e:
        return False, f"Failed to write file to {filepath}: {str(e)}", None

    # Verify and load the module
    metric_info = _load_metric_from_file(filepath)
    if metric_info is None:
        return False, "Failed to load saved metric module.", None

    return True, metric_id, metric_info


def delete_custom_metric(metric_id: str) -> bool:
    """Delete a custom metric permanently from disk."""
    filename = f"{metric_id}.py" if not metric_id.endswith(".py") else metric_id
    filepath = os.path.join(CUSTOM_METRICS_DIR, filename)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
            # Remove from sys.modules if cached
            mod_name = f"custom_metrics.{os.path.splitext(filename)[0]}"
            sys.modules.pop(mod_name, None)
            return True
        except OSError:
            return False
    return False


def _load_metric_from_file(filepath: str) -> Optional[Dict[str, Any]]:
    """Dynamically load a metric python file and extract metadata."""
    filename = os.path.basename(filepath)
    if filename == "__init__.py" or filename.startswith((".", "_")) or not filename.endswith(".py"):
        return None

    metric_id = os.path.splitext(filename)[0]
    module_name = f"custom_metrics_{metric_id}"

    try:
        spec = importlib.util.spec_from_file_location(module_name, filepath)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)

        # Inject standard scientific libraries as safe conveniences
        import numpy as _np
        import pandas as _pd
        import matplotlib.pyplot as _plt
        module.__dict__.setdefault("np", _np)
        module.__dict__.setdefault("pd", _pd)
        module.__dict__.setdefault("plt", _plt)

        spec.loader.exec_module(module)

        # Ensure they remain present even after exec
        module.__dict__.setdefault("np", _np)
        module.__dict__.setdefault("pd", _pd)
        module.__dict__.setdefault("plt", _plt)

        name = getattr(module, "FUNCTION_NAME", getattr(module, "NAME", metric_id.replace("_", " ").title()))
        description = getattr(module, "DESCRIPTION", getattr(module, "__doc__", "") or "")
        parameters = getattr(module, "PARAMETERS", [])

        # Find plot function
        plot_func = None
        for hook in ("plot_visualization", "compute_and_plot", "plot_metric", "plot"):
            if hasattr(module, hook) and callable(getattr(module, hook)):
                plot_func = getattr(module, hook)
                break

        if plot_func is None:
            return None

        with open(filepath, "r", encoding="utf-8") as f:
            code = f.read()

        return {
            "id": metric_id,
            "filename": filename,
            "filepath": filepath,
            "name": name,
            "description": description.strip(),
            "parameters": parameters,
            "plot_func": plot_func,
            "build_sidebar_ui": getattr(module, "build_sidebar_ui", None),
            "code": code,
        }
    except Exception as e:
        print(f"[CustomMetricsManager] Warning: Failed to load {filepath}: {e}")
        return None


def list_custom_metrics() -> List[Dict[str, Any]]:
    """List all permanently saved custom metrics in custom_metrics/."""
    metrics = []
    if not os.path.exists(CUSTOM_METRICS_DIR):
        return metrics

    for filename in sorted(os.listdir(CUSTOM_METRICS_DIR)):
        if filename == "__init__.py" or filename.startswith((".", "_")) or not filename.endswith(".py"):
            continue
        filepath = os.path.join(CUSTOM_METRICS_DIR, filename)
        metric_info = _load_metric_from_file(filepath)
        if metric_info:
            metrics.append(metric_info)

    return metrics


def get_custom_metric(metric_id: str) -> Optional[Dict[str, Any]]:
    """Get a specific custom metric by id."""
    filename = f"{metric_id}.py" if not metric_id.endswith(".py") else metric_id
    filepath = os.path.join(CUSTOM_METRICS_DIR, filename)
    if os.path.exists(filepath):
        return _load_metric_from_file(filepath)
    return None


def load_dataframe(
    filepath: str,
    column_map: Dict[str, str],
    params: Optional[Dict[str, Any]] = None,
    columns: Optional[List[str]] = None,
    max_rows: Optional[int] = 500_000,
) -> "pd.DataFrame":
    """
    Convenience loader for user custom metrics.
    Normalizes column names to ['particle_id', 'frame', 'x', 'y'] and applies
    pixel_scale coordinate scaling.

    By default, limits loading to max_rows=500,000 to keep interactive visualization
    fast and prevent memory exhaustion on multi-gigabyte datasets (e.g. 70M+ rows).
    Pass max_rows=None, 'all', or -1 to load all rows without restriction.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    if not filepath or not os.path.exists(filepath):
        return pd.DataFrame()

    limit = None
    if max_rows not in ("all", "ALL", None, -1):
        try:
            limit = int(max_rows)
            if limit <= 0:
                limit = None
        except (ValueError, TypeError):
            limit = 500_000

    p_col = column_map.get("particle_id", "particle")
    f_col = column_map.get("frame", "frame")
    x_col = column_map.get("x", "x")
    y_col = column_map.get("y", "y")

    req_cols = [p_col, f_col, x_col, y_col]
    if columns:
        req_cols.extend([c for c in columns if c not in req_cols])

    pf = pq.ParquetFile(filepath)
    available_cols = set(pf.schema_arrow.names)
    cols_to_read = [c for c in req_cols if c in available_cols]

    batches = []
    total = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=cols_to_read):
        df_batch = batch.to_pandas()
        batches.append(df_batch)
        total += len(df_batch)
        if limit and total >= limit:
            break

    if not batches:
        return pd.DataFrame()

    df = pd.concat(batches, ignore_index=True)
    if limit and len(df) > limit:
        df = df.iloc[:limit]

    # Normalize column names
    rename_map = {}
    if p_col in df.columns:
        rename_map[p_col] = "particle_id"
    if f_col in df.columns:
        rename_map[f_col] = "frame"
    if x_col in df.columns:
        rename_map[x_col] = "x"
    if y_col in df.columns:
        rename_map[y_col] = "y"
    df = df.rename(columns=rename_map)

    # Convert coordinates if pixel_scale is provided
    if params:
        pixel_scale = float(params.get("pixel_scale", 1.0))
        if "x" in df.columns:
            df["x_px"] = df["x"]
            df["x"] = df["x"] * pixel_scale
        if "y" in df.columns:
            df["y_px"] = df["y"]
            df["y"] = df["y"] * pixel_scale

    return df


def execute_custom_metric(
    metric_info: Dict[str, Any],
    ax: Any,
    context: Dict[str, Any],
    custom_params: Dict[str, Any],
) -> Any:
    """
    Safely executes the plotting function of a custom metric.
    Inspects signature to pass appropriate arguments.
    """
    plot_func = metric_info.get("plot_func")
    if not plot_func or not callable(plot_func):
        raise ValueError(f"No callable plot function found in metric '{metric_info.get('name')}'.")

    sig = inspect.signature(plot_func)
    num_params = len(sig.parameters)

    if num_params >= 3:
        return plot_func(ax, context, custom_params)
    elif num_params == 2:
        return plot_func(ax, context)
    else:
        return plot_func(ax)
