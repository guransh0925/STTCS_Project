"""
ui/main_window.py
QMainWindow: sidebar + stacked content area.
Handles page navigation and global state.
"""

import os
import sys
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QStackedWidget, QApplication
)
from PySide6.QtCore import Qt

from ui.widgets.sidebar import Sidebar
from ui.pages.home_page import HomePage
from ui.pages.data_mapping_page import DataMappingPage
from ui.pages.parameters_page import ParametersPage
from ui.pages.validation_page import ValidationPage
from ui.pages.visualization_page import VisualizationPage

from orchestrator import Orchestrator
from core import metadata_store


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Particle Trajectory Analysis Toolkit")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 780)

        # Init DB
        metadata_store.init_db()

        # Orchestrator (shared across all pages)
        self.orchestrator = Orchestrator(self)

        self._build_ui()
        self.params_page._coord_combo.currentTextChanged.connect(
            self.mapping_page.set_coordinate_system
        )
        self._connect_signals()
        self._refresh_sidebar()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        self.sidebar = Sidebar()
        root.addWidget(self.sidebar)

        # Stacked pages
        self.stack = QStackedWidget()
        self.stack.setObjectName("content_area")
        self.stack.setAttribute(Qt.WA_StyledBackground, True)
        root.addWidget(self.stack, 1)

        # Create pages
        self.home_page       = HomePage(self.orchestrator)
        self.mapping_page    = DataMappingPage(self.orchestrator)
        self.params_page     = ParametersPage(self.orchestrator)
        self.validation_page = ValidationPage(self.orchestrator)
        self.viz_page        = VisualizationPage(self.orchestrator)

        self.stack.addWidget(self.home_page)
        self.stack.addWidget(self.mapping_page)
        self.stack.addWidget(self.params_page)
        self.stack.addWidget(self.validation_page)
        self.stack.addWidget(self.viz_page)

    def _connect_signals(self):
        # Navigation signals from pages
        self.home_page.navigate_to_mapping.connect(lambda: self.go_to("mapping"))
        self.home_page.project_created.connect(self._refresh_sidebar)
        self.mapping_page.navigate_to_params.connect(lambda: self.go_to("params"))
        self.params_page.navigate_to_validation.connect(lambda: self.go_to("validation"))
        self.validation_page.navigate_to_viz.connect(self._complete_project_setup)
        self.viz_page.navigate_home.connect(lambda: self.go_to("home"))

        # Back navigation
        self.mapping_page.navigate_back.connect(self._on_mapping_back)
        self.params_page.navigate_back.connect(lambda: self.go_to("mapping"))
        self.validation_page.navigate_back.connect(lambda: self.go_to("params"))

        # Sidebar project click → jump to visualization
        self.sidebar.project_selected.connect(self._on_project_selected)
        self.home_page.project_opened.connect(self._on_project_selected)

        # Global error handling
        self.orchestrator.error_occurred.connect(self._show_error)
        self.orchestrator.project_saved.connect(self._refresh_sidebar)

    def _show_error(self, err_msg: str):
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Error", f"An error occurred in the background:\n\n{err_msg}")

    def go_to(self, page: str):
        pages = {
            "home":       self.home_page,
            "mapping":    self.mapping_page,
            "params":     self.params_page,
            "validation": self.validation_page,
            "viz":        self.viz_page,
        }
        if page in pages:
            self.stack.setCurrentWidget(pages[page])

    def _on_mapping_back(self):
        self.orchestrator.cancel_pending_project()
        self.sidebar.set_current_project(None)
        self.go_to("home")

    def _complete_project_setup(self):
        self.orchestrator.save_session_project(self.orchestrator.params)
        self.go_to("viz")

    def _on_project_selected(self, project: dict):
        """Clicking a sidebar project jumps to visualization with that project's data."""
        dataset_path = project.get("dataset_path", "")
        project_id = project.get("id")
        save_location = project.get("save_location", "")

        has_dataset = bool(dataset_path and os.path.exists(dataset_path))
        has_cache = bool(project_id and metadata_store.has_analysis_cache(project_id, save_location))

        if not has_dataset and not has_cache:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Dataset Not Found",
                f"Could not open project '{project.get('name', 'Unknown')}'.\n\n"
                f"The trajectory dataset was not found at:\n{dataset_path}"
            )
            self.sidebar.set_current_project(None)
            self.go_to("home")
            return

        self.orchestrator.current_filepath = dataset_path if has_dataset else ""
        self.orchestrator.current_project_id = project_id
        self.orchestrator.pending_project_details = None
        self.orchestrator.column_map = project.get("column_map") or {}
        self.orchestrator.params = project.get("params") or {
            "frame_rate": 30.0,
            "pixel_scale": 0.065,
            "spatial_unit": "Micrometers (μm)",
            "coord_system": "Cartesian (X, Y)",
        }
        self.orchestrator.corrected_filepath = ""
        self.orchestrator.use_corrected_for_analysis = False
        self.mapping_page.set_saved_mapping(self.orchestrator.column_map)
        self.params_page.set_params(self.orchestrator.params)
        self.sidebar.set_current_project(project_id)

        if self.orchestrator.column_map or has_cache:
            self.go_to("viz")
            self.viz_page.refresh_for_project()
        else:
            self.orchestrator.load_schema(dataset_path)
            self.go_to("mapping")

    def _refresh_sidebar(self):
        projects = metadata_store.get_recent_projects()
        self.sidebar.populate_projects(projects)
        self.sidebar.set_current_project(self.orchestrator.current_project_id)

    def load_stylesheet(self):
        base_dir = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(__file__)))
        qss_path = os.path.join(base_dir, "ui", "style", "theme.qss")
        if not os.path.exists(qss_path):
            qss_path = os.path.join(os.path.dirname(__file__), "style", "theme.qss")
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                QApplication.instance().setStyleSheet(f.read())
