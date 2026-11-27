# Custom Metrics Directory

This directory permanently stores user-defined analysis functions and metrics created via the **"add your own function"** feature in the Visualisation Screen.

## File Format & Structure

Each file in this directory is a standalone Python module (e.g. `velocity_autocorrelation.py`) defining:

1. **Function Metadata**:
   - `FUNCTION_NAME` (str): Name displayed in the Analysis Metric dropdown.
   - `DESCRIPTION` (str): Brief description of what the metric computes.

2. **Parameters Sidebar Configuration**:
   - `PARAMETERS` (list[dict]): Specifications for interactive controls automatically injected into the right-hand Parameters Sidebar. Supported types:
     - `"spinbox"`: Integer input (`min`, `max`, `step`, `default`)
     - `"double_spinbox"`: Float input (`min`, `max`, `step`, `default`, `decimals`)
     - `"slider"`: Integer slider (`min`, `max`, `default`)
     - `"combobox"`: Dropdown menu (`options`, `default`)
     - `"checkbox"`: Boolean toggle (`default`)
     - `"text"`: Text string (`default`)
   - Alternatively: `def build_sidebar_ui(layout, on_change_callback): ...` for custom PySide6 layouts.

3. **Visualisation Screen & Computation**:
   - `def plot_visualization(ax, context, params):`
     - `ax`: The Matplotlib `Axes` on the visualization canvas.
     - `context`: Access to dataset, column mappings, and `load_dataframe()`.
     - `params`: Current values of sidebar widgets.
     - Returns (optional) a dict `{"x_values": [...], "y_values": [...], "x_label": "...", "y_label": "..."}` for CSV / image export.
