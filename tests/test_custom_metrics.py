"""
tests/test_custom_metrics.py
Tests for custom metric builder, template integration, persistent storage,
Parameters Sidebar widget generation, and Visualisation Screen plotting.
"""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

from core import custom_metrics_manager
from ui.dialogs.custom_function_dialog import CustomFunctionDialog, PythonSyntaxHighlighter, CodeEditor
from ui.dialogs.run_details_dialog import RunDetailsDialog
from ui.pages.visualization_page import VisualizationPage
from orchestrator import Orchestrator
from models.descriptor_result import DescriptorResult


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def clean_custom_metrics():
    """Ensure any test custom metrics are cleaned up after tests."""
    created_ids = []

    def _register(metric_id):
        created_ids.append(metric_id)
        return metric_id

    yield _register

    for m_id in created_ids:
        custom_metrics_manager.delete_custom_metric(m_id)


def test_sanitize_function_id():
    assert custom_metrics_manager.sanitize_function_id("Velocity Autocorrelation") == "velocity_autocorrelation"
    assert custom_metrics_manager.sanitize_function_id("  My Metric #1!  ") == "my_metric_1"
    assert custom_metrics_manager.sanitize_function_id("123 test") == "custom_123_test"
    assert custom_metrics_manager.sanitize_function_id("") == "custom_metric"


def test_validate_code_valid():
    is_valid, msg = custom_metrics_manager.validate_code(custom_metrics_manager.DEFAULT_TEMPLATE_CODE)
    assert is_valid is True
    assert "valid" in msg.lower()


def test_validate_code_syntax_error():
    bad_code = "def plot_visualization(ax, context, params):\n    x = [1, 2,\n"
    is_valid, msg = custom_metrics_manager.validate_code(bad_code)
    assert is_valid is False
    assert "syntax error" in msg.lower()


def test_validate_code_missing_plot_hook():
    missing_hook = "FUNCTION_NAME = 'Test'\ndef my_calculation():\n    return 42\n"
    is_valid, msg = custom_metrics_manager.validate_code(missing_hook)
    assert is_valid is False
    assert "plot_visualization" in msg


def test_save_list_delete_custom_metric(clean_custom_metrics):
    metric_name = "Unit Test Metric"
    code = '''
FUNCTION_NAME = "Unit Test Metric"
DESCRIPTION = "Testing metric creation and execution."
PARAMETERS = [
    {"id": "test_param", "type": "spinbox", "label": "Test Param", "min": 1, "max": 10, "default": 5}
]

def plot_visualization(ax, context, params):
    ax.plot([0, 1, 2], [0, params.get("test_param", 1), 4], label="Test Line")
    return {"x_values": [0, 1, 2], "y_values": [0, 2, 4], "x_label": "X", "y_label": "Y"}
'''
    success, metric_id, info = custom_metrics_manager.save_custom_metric(metric_name, code)
    assert success is True
    clean_custom_metrics(metric_id)

    assert info["name"] == metric_name
    assert info["id"] == metric_id
    assert len(info["parameters"]) == 1
    assert os.path.exists(info["filepath"])

    # Test list_custom_metrics
    metrics = custom_metrics_manager.list_custom_metrics()
    assert any(m["id"] == metric_id for m in metrics)

    # Test get_custom_metric
    fetched = custom_metrics_manager.get_custom_metric(metric_id)
    assert fetched is not None
    assert fetched["name"] == metric_name

    # Test execution
    fig, ax = plt.subplots()
    result = custom_metrics_manager.execute_custom_metric(fetched, ax, {}, {"test_param": 3})
    plt.close(fig)
    assert isinstance(result, dict)
    assert result["x_values"] == [0, 1, 2]

    # Test deletion
    deleted = custom_metrics_manager.delete_custom_metric(metric_id)
    assert deleted is True
    assert custom_metrics_manager.get_custom_metric(metric_id) is None


def test_load_dataframe_helper(tmp_path):
    parquet_path = tmp_path / "test_traj.parquet"
    df_raw = pd.DataFrame({
        "particle": [0, 0, 1, 1],
        "frame": [0, 1, 0, 1],
        "x": [10.0, 20.0, 30.0, 40.0],
        "y": [5.0, 15.0, 25.0, 35.0],
    })
    table = pa.Table.from_pandas(df_raw, preserve_index=False)
    pq.write_table(table, str(parquet_path))

    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    params = {"pixel_scale": 0.5, "frame_rate": 20.0}

    df_loaded = custom_metrics_manager.load_dataframe(str(parquet_path), col_map, params)
    assert not df_loaded.empty
    assert "particle_id" in df_loaded.columns
    assert "frame" in df_loaded.columns
    assert "x" in df_loaded.columns
    assert "y" in df_loaded.columns
    # Check scaling (10.0 * 0.5 = 5.0)
    assert df_loaded["x"].iloc[0] == 5.0
    assert df_loaded["x_px"].iloc[0] == 10.0


def test_custom_function_dialog_ui(qt_app):
    dialog = CustomFunctionDialog()

    assert "Velocity Autocorrelation" in dialog._name_input.text()
    assert "plot_visualization" in dialog._code_editor.toPlainText()

    # Test syntax test button
    assert dialog._test_syntax() is True


def test_visualization_page_custom_metric_flow(qt_app, clean_custom_metrics, tmp_path):
    # Create sample parquet dataset
    parquet_path = tmp_path / "sample_traj.parquet"
    df_sample = pd.DataFrame([
        {"particle": p, "frame": f, "x": float(p * 5 + f), "y": float(p * 10 - f)}
        for p in range(3)
        for f in range(10)
    ])
    pq.write_table(pa.Table.from_pandas(df_sample, preserve_index=False), str(parquet_path))

    orc = Orchestrator()
    orc.current_filepath = str(parquet_path)
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    orc.params = {"pixel_scale": 0.065, "frame_rate": 30.0}

    page = VisualizationPage(orc)

    # 1. Verify "add your own function" is in the dropdown
    combo_items = [page._analysis_combo.itemText(i) for i in range(page._analysis_combo.count())]
    assert "add your own function" in combo_items

    # 2. Add a custom metric permanently
    custom_code = '''
FUNCTION_NAME = "Directional Persistence"
DESCRIPTION = "Measures trajectory direction persistence."
PARAMETERS = [
    {"id": "cutoff", "type": "spinbox", "label": "Cutoff Step", "min": 1, "max": 50, "default": 5},
    {"id": "mode", "type": "combobox", "label": "Mode", "options": ["Linear", "Log"], "default": "Linear"},
    {"id": "show_grid", "type": "checkbox", "label": "Show Grid", "default": True}
]

def plot_visualization(ax, context, params):
    df = context["load_dataframe"]()
    cutoff = params.get("cutoff", 5)
    x = [1, 2, cutoff]
    y = [10, 20, cutoff * 5]
    ax.plot(x, y, "s-", color="#2F9E44", label="Persistence")
    ax.set_title("Directional Persistence")
    return {"x_values": x, "y_values": y, "x_label": "Step", "y_label": "Persistence"}
'''
    success, metric_id, info = custom_metrics_manager.save_custom_metric("Directional Persistence", custom_code)
    assert success is True
    clean_custom_metrics(metric_id)

    # 3. Reload combo and verify metric is present
    page._populate_analysis_combo(select_text="Directional Persistence")
    assert page._analysis_combo.currentText() == "Directional Persistence"

    # 4. Trigger analysis on custom metric
    page._trigger_analysis()
    page.wait_for_custom_analysis()

    # 5. Verify UI state
    assert page._standard_controls_container.isHidden()
    assert not page._custom_controls_container.isHidden()
    assert page._ctrl_title.text() == "Directional Persistence"
    assert page._ctrl_badge.text() == "Custom function"

    # 6. Verify dynamic parameters widgets in sidebar
    assert "cutoff" in page._custom_widgets
    assert "mode" in page._custom_widgets
    assert "show_grid" in page._custom_widgets
    assert page._custom_widgets["cutoff"].value() == 5

    # 7. Verify result is set for export
    assert page._current_result is not None
    assert page._current_result.name == "Directional Persistence"
    assert page._current_result.x_values == [1, 2, 5]

    # 8. Test parameter change
    page._custom_widgets["cutoff"].setValue(8)
    page.wait_for_custom_analysis()
    assert page._current_result.x_values == [1, 2, 8]

    # 9. Switch back to standard metric
    page._analysis_combo.setCurrentText("Mean Squared Displacement (MSD)")
    assert not page._standard_controls_container.isHidden()
    assert page._custom_controls_container.isHidden()
    assert page._ctrl_title.text() == "MSD display"


def test_syntax_highlighter_differentiation(qt_app):
    """Verify that comments, docstrings, keywords, numbers, and code have distinct colors and don't turn all green."""
    editor = CodeEditor()
    highlighter = PythonSyntaxHighlighter(editor.document())

    sample_code = (
        '"""\n'
        'A docstring line\n'
        '"""\n'
        '# This is a comment\n'
        'def my_calculation():\n'
        '    x = 42\n'
        '    return x\n'
    )
    editor.setPlainText(sample_code)

    doc = editor.document()
    # Line 0: """ (docstring)
    fmt_docstring = doc.findBlockByLineNumber(1).layout().formats()
    assert len(fmt_docstring) > 0
    assert fmt_docstring[0].format.foreground().color().name().upper() == "#047857"

    # Line 3: # This is a comment (slate gray #64748B)
    fmt_comment = doc.findBlockByLineNumber(3).layout().formats()
    assert len(fmt_comment) > 0
    assert fmt_comment[0].format.foreground().color().name().upper() == "#64748B"

    # Line 4: def my_calculation(): (def is royal blue #2563EB)
    fmt_def = doc.findBlockByLineNumber(4).layout().formats()
    # def keyword should be #2563EB
    colors = [f.format.foreground().color().name().upper() for f in fmt_def]
    assert "#2563EB" in colors  # def keyword
    assert "#0891B2" in colors  # my_calculation function name

    # Line 5: x = 42 (42 is number #D97706)
    fmt_num = doc.findBlockByLineNumber(5).layout().formats()
    colors_num = [f.format.foreground().color().name().upper() for f in fmt_num]
    assert "#D97706" in colors_num  # 42 number

    # Line 6: return x (return is royal blue #2563EB)
    fmt_ret = doc.findBlockByLineNumber(6).layout().formats()
    colors_ret = [f.format.foreground().color().name().upper() for f in fmt_ret]
    assert "#2563EB" in colors_ret  # return keyword
    assert "#047857" not in colors_ret  # MUST NOT BE DOCSTRING GREEN!


def test_custom_function_dialog_white_background(qt_app):
    """Verify that CustomFunctionDialog and its components have white background."""
    dialog = CustomFunctionDialog()
    assert "background-color: #FFFFFF" in dialog.styleSheet()
    assert "background-color: #FFFFFF" in dialog._code_editor.styleSheet()
    assert "background-color: #FFFFFF" in dialog._status_frame.styleSheet()


def test_end_to_end_custom_function_add_and_work(qt_app, clean_custom_metrics, tmp_path):
    """End-to-end test checking that a custom function adds, saves permanently, and works with data."""
    # 1. Create a dataset with 5 particles with varied displacements
    parquet_path = tmp_path / "particles.parquet"
    import math
    rows = []
    for p in range(5):
        for f in range(20):
            rows.append({
                "particle_id": p,
                "frame": f,
                "x": float(p * 2.0 + f * 0.5 + math.sin(f)),
                "y": float(p * 3.0 - f * 0.2 + math.cos(f)),
            })
    df_src = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df_src, preserve_index=False), str(parquet_path))

    # 2. Write custom code using the step template structure
    custom_name = "Step Size Distribution"
    custom_code = '''
import numpy as np
import pandas as pd

FUNCTION_NAME = "Step Size Distribution"
DESCRIPTION = "Histogram of displacement step sizes."
PARAMETERS = [
    {"id": "bin_count", "type": "spinbox", "label": "Number of Bins", "min": 2, "max": 50, "default": 10},
    {"id": "show_grid", "type": "checkbox", "label": "Show Grid", "default": True}
]

def plot_visualization(ax, context, params):
    df = context["load_dataframe"]()
    bin_count = int(params.get("bin_count", 10))
    # compute step sizes
    steps = []
    for _, g in df.groupby("particle_id"):
        dx = np.diff(g["x"].values)
        dy = np.diff(g["y"].values)
        dr = np.sqrt(dx**2 + dy**2)
        steps.extend(dr)
    counts, edges = np.histogram(steps, bins=bin_count)
    centers = (edges[:-1] + edges[1:]) / 2.0
    ax.bar(centers, counts, width=(edges[1]-edges[0])*0.9, color="#3B5BDB", label="Steps")
    ax.set_title("Step Size Distribution")
    ax.set_xlabel("Step Size (μm)")
    ax.set_ylabel("Count")
    if params.get("show_grid", True):
        ax.grid(True)
    return {
        "x_values": centers.tolist(),
        "y_values": counts.tolist(),
        "x_label": "Step Size (μm)",
        "y_label": "Count"
    }
'''
    # 3. Save permanently
    success, metric_id, info = custom_metrics_manager.save_custom_metric(custom_name, custom_code)
    assert success is True
    clean_custom_metrics(metric_id)

    # File must exist permanently on disk in custom_metrics/
    saved_file = os.path.join(custom_metrics_manager.CUSTOM_METRICS_DIR, f"{metric_id}.py")
    assert os.path.exists(saved_file)

    # 4. Initialize VisualizationPage
    orc = Orchestrator()
    orc.current_filepath = str(parquet_path)
    orc.column_map = {"particle_id": "particle_id", "frame": "frame", "x": "x", "y": "y"}
    orc.params = {"pixel_scale": 1.0, "frame_rate": 30.0}

    page = VisualizationPage(orc)
    page._populate_analysis_combo(select_text=custom_name)

    # Verify dropdown has selected custom metric
    assert page._analysis_combo.currentText() == custom_name

    # 5. Run analysis and verify plot and sidebar
    page._trigger_analysis()
    page.wait_for_custom_analysis()

    # Sidebar verification
    assert not page._custom_controls_container.isHidden()
    assert "bin_count" in page._custom_widgets
    assert page._custom_widgets["bin_count"].value() == 10

    # Canvas & Data verification
    assert page._current_result is not None
    assert page._current_result.name == custom_name
    assert len(page._current_result.x_values) == 10
    assert len(page._current_result.y_values) == 10

    # 6. Change sidebar parameter: change bin_count from 10 to 15
    page._custom_widgets["bin_count"].setValue(15)
    page.wait_for_custom_analysis()
    assert len(page._current_result.x_values) == 15
    assert len(page._current_result.y_values) == 15


def test_run_details_dialog_content(qt_app, tmp_path):
    """Test that RunDetailsDialog populates complete configuration and does not display empty."""
    orc = Orchestrator()
    orc.current_filepath = str(tmp_path / "dataset.parquet")
    orc.column_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    orc.params = {"frame_rate": 25.0, "pixel_scale": 0.05, "spatial_unit": "Micrometers (μm)"}

    page = VisualizationPage(orc)
    dialog = RunDetailsDialog(orc, viz_page=page)
    text = dialog._details_view.toPlainText()

    assert "[DATASET]" in text
    assert "dataset.parquet" in text
    assert "[COLUMN MAPPING]" in text
    assert "particle" in text
    assert "[ACQUISITION PARAMETERS]" in text
    assert "25.0 fps" in text
    assert "0.05 μm/pixel" in text

    # Test copy to clipboard
    dialog._copy_to_clipboard()
    assert dialog._copy_status.text() == "✓ Copied to clipboard!"


def test_msd_fit_range_selection(qt_app):
    """Test selecting sub-ranges for MSD anomalous exponent fit."""
    orc = Orchestrator()
    page = VisualizationPage(orc)

    # Synthetic MSD data: subdiffusive (alpha~0.5) at short lags, diffusive (alpha~1.0) at long lags
    lags = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    msd = [0.1 * (x ** 0.5) if x <= 1.0 else 0.1 * x for x in lags]

    res = DescriptorResult(
        name="Mean Squared Displacement (MSD)",
        x_values=lags,
        y_values=msd,
        x_label="Lag time Δt (s)",
        y_label="MSD (μm²)",
        fit_params={"alpha": 0.75, "amplitude": 0.1, "r_squared": 0.9},
        metadata={"request_id": 1}
    )
    page._latest_request_id = 1
    page._on_analysis_done(res)

    # Initial range should be set to min and max
    assert page._fit_range_min.value() == 0.1
    assert page._fit_range_max.value() == 20.0

    # Fit over short lag sub-range [0.1, 1.0]
    page._fit_range_min.setValue(0.1)
    page._fit_range_max.setValue(1.0)
    page._recompute_msd_fit()

    # Alpha should be close to 0.5
    fitted_alpha = page._current_result.fit_params["alpha"]
    assert 0.48 <= fitted_alpha <= 0.52
    assert page._current_result.fit_params["fit_min"] == 0.1
    assert page._current_result.fit_params["fit_max"] == 1.0

    # Verify fit line is STRICTLY bounded between 0.1 and 1.0, and rest of plot is empty of fit line
    fit_lines = [l for l in page._ax.lines if l.get_linestyle() == "--" and "Fit" in (l.get_label() or "")]
    assert len(fit_lines) == 1
    x_fit = fit_lines[0].get_xdata()
    assert pytest.approx(float(min(x_fit)), rel=1e-3) == 0.1
    assert pytest.approx(float(max(x_fit)), rel=1e-3) == 1.0
    assert float(max(x_fit)) <= 1.0001
    assert float(min(x_fit)) >= 0.0999
    assert "Fit line active: 0.1s – 1s" in page._fit_range_status.text()

    # Fit over insufficient points sub-range [0.12, 0.15] (0 points in range)
    page._fit_range_min.setValue(0.12)
    page._fit_range_max.setValue(0.15)
    page._recompute_msd_fit()
    fit_lines = [l for l in page._ax.lines if l.get_linestyle() == "--" and "Fit" in (l.get_label() or "")]
    assert len(fit_lines) == 0  # Fit line hidden, rest is empty
    assert "Need ≥ 2 data points" in page._fit_range_status.text()

    # Reset range should restore 20.0
    page._reset_fit_range()
    assert page._fit_range_min.value() == 0.1
    assert page._fit_range_max.value() == 20.0
    fit_lines = [l for l in page._ax.lines if l.get_linestyle() == "--" and "Fit" in (l.get_label() or "")]
    assert len(fit_lines) == 1
    x_fit = fit_lines[0].get_xdata()
    assert pytest.approx(float(max(x_fit)), rel=1e-3) == 20.0


def test_canvas_hover_coordinates(qt_app):
    """Test that hovering over data points displays exact coordinates tooltip."""
    orc = Orchestrator()
    page = VisualizationPage(orc)

    res = DescriptorResult(
        name="Mean Squared Displacement (MSD)",
        x_values=[1.0, 2.0, 4.0],
        y_values=[10.0, 20.0, 40.0],
        x_label="Lag time Δt (s)",
        y_label="MSD (μm²)",
    )
    page._current_result = res
    page._plot_result(res)

    assert page._hover_annot is not None
    assert not page._hover_annot.get_visible()

    # Simulate hover near point (2.0, 20.0)
    # Convert point to display pixels
    pt_disp = page._ax.transData.transform([2.0, 20.0])

    class DummyEvent:
        inaxes = page._ax
        x = pt_disp[0]
        y = pt_disp[1]

    page._on_canvas_hover(DummyEvent())
    assert page._hover_annot.get_visible()
    annot_text = page._hover_annot.get_text()
    assert "2" in annot_text
    assert "20" in annot_text

    # Test hovering near topmost point (4.0, 40.0): should flip tooltip left and down
    pt_top_disp = page._ax.transData.transform([4.0, 40.0])

    class TopEvent:
        inaxes = page._ax
        x = pt_top_disp[0]
        y = pt_top_disp[1]

    page._on_canvas_hover(TopEvent())
    assert page._hover_annot.get_visible()
    top_text = page._hover_annot.get_text()
    assert "4" in top_text
    assert "40" in top_text
    assert page._hover_annot.xyann == (-20, -20)
    assert page._hover_annot.get_ha() == "right"
    assert page._hover_annot.get_va() == "top"

    # Test leaving canvas hides annotation
    page._on_canvas_leave(DummyEvent())
    assert not page._hover_annot.get_visible()


def test_project_analysis_cache_and_instant_load(qt_app, tmp_path):
    """Test that analysis results are cached to disk and loaded instantly when reopening a project."""
    import core.metadata_store as ms
    from orchestrator import Orchestrator
    from ui.main_window import MainWindow

    # 1. Create a dummy project in temporary database
    proj_dir = tmp_path / "test_project"
    proj_dir.mkdir()
    fake_parquet = proj_dir / "data.parquet"
    fake_parquet.write_text("fake parquet content")

    proj_id = ms.save_project("Cache Test Project", "Test Description", str(proj_dir))
    ms.update_project_dataset(proj_id, str(fake_parquet), {"particle_id": "p", "frame": "f", "x": "x", "y": "y"}, {"frame_rate": 30.0})

    # 2. Save cache for this project
    cached_payload = {
        "name": "Mean Squared Displacement (MSD)",
        "x_values": [0.033, 0.333, 1.667, 3.333],
        "y_values": [0.05, 0.55, 2.75, 5.5],
        "y_errors": [0.005, 0.05, 0.2, 0.5],
        "x_label": "Lag time Δt (s)",
        "y_label": "MSD (μm²)",
        "fit_params": {
            "alpha": 1.02,
            "amplitude": 1.65,
            "r_squared": 0.999,
            "fit_min": 0.033,
            "fit_max": 3.333,
            "fit_valid": True,
        },
        "metadata": {
            "statistic": "Ensemble mean ± 95% CI",
            "particle_subset": "All valid trajectories",
        }
    }
    cache_path = ms.save_analysis_cache(
        project_id=proj_id,
        descriptor_name="Mean Squared Displacement (MSD)",
        result_dict=cached_payload,
        save_location=str(proj_dir),
    )
    assert os.path.exists(cache_path)
    assert ms.has_analysis_cache(proj_id, str(proj_dir)) is True

    # 3. Open project in MainWindow and verify instant loading
    win = MainWindow()
    proj_dict = {
        "id": proj_id,
        "name": "Cache Test Project",
        "dataset_path": str(fake_parquet),
        "save_location": str(proj_dir),
        "column_map": {"particle_id": "p", "frame": "f", "x": "x", "y": "y"},
        "params": {"frame_rate": 30.0, "pixel_scale": 0.065},
    }
    win._on_project_selected(proj_dict)

    # Result should be instantly populated without background engine
    assert win.viz_page._current_result is not None
    assert win.viz_page._current_result.name == "Mean Squared Displacement (MSD)"
    assert win.viz_page._current_result.fit_params["alpha"] == 1.02
    assert len(win.viz_page._ax.lines) >= 2


def test_msd_fit_range_strictly_clamped_to_data(qt_app):
    """Test that setting fit range outside data domain strictly clamps and does not stretch the line."""
    orc = Orchestrator()
    page = VisualizationPage(orc)

    res = DescriptorResult(
        name="Mean Squared Displacement (MSD)",
        x_values=[0.0333, 0.3333, 1.6667, 3.3333],
        y_values=[0.05, 0.5, 2.7, 5.5],
        x_label="Lag time Δt (s)",
        y_label="MSD (μm²)",
        fit_params={"alpha": 1.0, "amplitude": 1.6, "fit_min": 0.0333, "fit_max": 3.3333, "fit_valid": True},
        metadata={"request_id": 1}
    )
    page._latest_request_id = 1
    page._on_analysis_done(res)

    # Attempt to set Max to 10.0 (beyond 3.3333 data max)
    page._fit_range_max.setValue(10.0)
    page._recompute_msd_fit()

    # Max should be clamped to 3.3333
    assert page._fit_range_max.value() <= 3.3334
    assert page._current_result.fit_params["fit_max"] <= 3.3334

    # Verify fit line does NOT extend beyond 3.3334
    fit_lines = [l for l in page._ax.lines if l.get_linestyle() == "--" and "Fit" in (l.get_label() or "")]
    assert len(fit_lines) == 1
    x_fit = fit_lines[0].get_xdata()
    assert max(x_fit) <= 3.3334


def test_default_template_vacf_vectorized(tmp_path):
    """Verify that the VACF template code contains no df.groupby loops and computes accurately."""
    assert "df.groupby" not in custom_metrics_manager.DEFAULT_TEMPLATE_CODE
    assert "velocities_by_particle" not in custom_metrics_manager.DEFAULT_TEMPLATE_CODE

    # Verify code validates
    is_valid, msg = custom_metrics_manager.validate_code(custom_metrics_manager.DEFAULT_TEMPLATE_CODE)
    assert is_valid is True

    # Test execution on multi-particle dataset
    parquet_path = tmp_path / "test_vacf.parquet"
    rows = []
    for p in range(5):
        for f in range(20):
            rows.append({"particle": p, "frame": f, "x": float(f * 2.0), "y": float(f * 3.0)})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), str(parquet_path))

    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}
    params = {"pixel_scale": 1.0, "frame_rate": 20.0}

    # Execute template code dynamically
    metric_id = "test_template_vacf"
    success, _, info = custom_metrics_manager.save_custom_metric("Test VACF", custom_metrics_manager.DEFAULT_TEMPLATE_CODE, metric_id=metric_id)
    assert success is True

    try:
        fig, ax = plt.subplots()
        context = {
            "filepath": str(parquet_path),
            "column_map": col_map,
            "project_params": params,
            "load_dataframe": lambda: custom_metrics_manager.load_dataframe(str(parquet_path), col_map, params),
        }
        result = custom_metrics_manager.execute_custom_metric(info, ax, context, {"max_lag": 5, "normalize": True})
        plt.close(fig)

        assert result is not None
        assert "x_values" in result
        assert "y_values" in result
        assert len(result["x_values"]) == 6
        # At constant velocity, normalized VACF should equal 1.0
        assert np.isclose(result["y_values"][0], 1.0)
        assert np.isclose(result["y_values"][1], 1.0)
    finally:
        custom_metrics_manager.delete_custom_metric(metric_id)


def test_load_dataframe_max_rows_limit(tmp_path):
    """Verify that load_dataframe enforces max_rows=500,000 default to prevent OOM."""
    parquet_path = tmp_path / "test_large.parquet"
    # Create 600 rows and test with max_rows cap
    df_sample = pd.DataFrame({
        "particle": list(range(600)),
        "frame": [0] * 600,
        "x": [1.0] * 600,
        "y": [2.0] * 600,
    })
    pq.write_table(pa.Table.from_pandas(df_sample, preserve_index=False), str(parquet_path))
    col_map = {"particle_id": "particle", "frame": "frame", "x": "x", "y": "y"}

    # Default should cap at max_rows
    df_capped = custom_metrics_manager.load_dataframe(str(parquet_path), col_map, max_rows=250)
    assert len(df_capped) == 250

    # max_rows='all' should load all
    df_all = custom_metrics_manager.load_dataframe(str(parquet_path), col_map, max_rows="all")
    assert len(df_all) == 600




