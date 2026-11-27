import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from core import metadata_store
from models.descriptor_result import DescriptorResult
from ui.main_window import MainWindow
from ui.pages import visualization_page


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt_app, tmp_path):
    previous_path = metadata_store.DB_PATH
    metadata_store.DB_PATH = str(tmp_path / "ui_test.db")
    instance = MainWindow()
    yield instance
    instance.close()
    instance.deleteLater()
    metadata_store.DB_PATH = previous_path


def test_main_window_builds_and_navigates_between_pages(window):
    assert window.windowTitle() == "Particle Trajectory Analysis Toolkit"
    assert window.minimumWidth() == 1100
    assert window.minimumHeight() == 700

    window.go_to("mapping")
    assert window.stack.currentWidget() is window.mapping_page
    window.go_to("params")
    assert window.stack.currentWidget() is window.params_page
    window.go_to("validation")
    assert window.stack.currentWidget() is window.validation_page
    window.go_to("viz")
    assert window.stack.currentWidget() is window.viz_page


def test_visualization_plot_scales_and_exports_individual_trajectory(window, monkeypatch, tmp_path):
    page = window.viz_page
    result = DescriptorResult(
        name="Individual Particle Trajectory",
        x_values=[1.0, 2.0, 4.0],
        y_values=[2.0, 4.0, 8.0],
        x_label="X position (px)",
        y_label="Y position (px)",
        metadata={
            "metric_type": "individual_particle_trajectory",
            "particle_id": 7,
            "trajectory_frames": [10, 11, 12],
        },
    )
    page._current_result = result
    page._plot_result(result)

    page._on_scale_btn_clicked(page._btn_loglog)
    assert page._ax.get_xscale() == "log"
    assert page._ax.get_yscale() == "log"
    page._on_scale_btn_clicked(page._btn_lin)
    assert page._ax.get_xscale() == "linear"
    assert page._ax.get_yscale() == "linear"

    output = tmp_path / "particle_7.csv"
    monkeypatch.setattr(visualization_page.QFileDialog, "getSaveFileName", lambda *_args: (str(output), "CSV Files (*.csv)"))
    page._export_csv()

    assert output.read_text(encoding="utf-8").splitlines() == [
        "frame,X position (px),Y position (px)",
        "10,1.0,2.0",
        "11,2.0,4.0",
        "12,4.0,8.0",
    ]
