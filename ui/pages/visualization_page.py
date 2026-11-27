"""
ui/pages/visualization_page.py
Screen 9: Final Visualization Page with MSD plots, context controls, and custom function extensibility.
"""

import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QFrame, QSlider, QSizePolicy, QFileDialog,
    QSpinBox, QDoubleSpinBox, QCheckBox, QLineEdit, QMessageBox
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from models.descriptor_result import DescriptorResult
from core import custom_metrics_manager
from ui.dialogs.custom_function_dialog import CustomFunctionDialog
from ui.dialogs.run_details_dialog import RunDetailsDialog


class VisualizationPage(QWidget):
    navigate_home = Signal()
    _custom_analysis_done = Signal(object, object, int, dict)
    _custom_analysis_error = Signal(str, int, dict)

    STANDARD_METRICS = [
        "Mean Squared Displacement (MSD)",
        "Self-van-Hove Histogram",
        "Individual Particle Trajectory",
    ]

    def __init__(self, orchestrator, parent=None):
        super().__init__(parent)
        self.setObjectName("page_root")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("#page_root { background-color: #FFFFFF; }")
        self._orc = orchestrator
        self._current_result = None
        self._scale_mode = "loglog"
        self._particle_ids_filepath = ""
        self._last_selected_metric_index = 0
        self._active_custom_metric_id = None
        self._custom_widgets = {}
        self._hover_annot = None
        self._fit_range_min = None
        self._fit_range_max = None
        self._custom_request_id = 0
        self._custom_worker_future = None

        self._build()
        self._connect_signals()
        self._custom_analysis_done.connect(self._on_custom_analysis_done)
        self._custom_analysis_error.connect(self._on_custom_analysis_error)

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Top Bar ───────────────────────────────────────────
        top_bar = QFrame()
        top_bar.setObjectName("viz_top_bar")
        top_bar.setStyleSheet("#viz_top_bar { background-color: #FFFFFF; border-bottom: 1px solid #E5E7EB; }")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(24, 16, 24, 16)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title = QLabel("Visualization")
        title.setObjectName("viz_title")
        title_col.addWidget(title)

        self._run_meta = QLabel("Analysis completed")
        self._run_meta.setStyleSheet("color: #6B7280; font-size: 12px;")
        title_col.addWidget(self._run_meta)

        top_layout.addLayout(title_col)
        top_layout.addStretch()
        self._btn_new_project = QPushButton("Start New Analysis")
        self._btn_new_project.setStyleSheet(
            "QPushButton { background: #3B5BDB; border: none; "
            "border-radius: 6px; padding: 6px 16px; color: white; font-weight: 600; font-size: 13px; }"
            "QPushButton:hover { background: #2F4AC7; }"
        )
        self._btn_new_project.clicked.connect(self.navigate_home.emit)

        self._btn_run_details = QPushButton("Open run details")
        self._btn_run_details.setStyleSheet(
            "QPushButton { background: white; border: 1px solid #D1D5DB; "
            "border-radius: 6px; padding: 6px 12px; color: #374151; font-size: 13px; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_run_details.clicked.connect(self._show_run_details)

        top_layout.addWidget(self._btn_run_details)
        top_layout.addSpacing(8)
        top_layout.addWidget(self._btn_new_project)

        layout.addWidget(top_bar)

        # ── Main Content Area (Plot + Controls) ───────────────
        main_area = QHBoxLayout()
        main_area.setSpacing(0)

        # Plot Container
        plot_container = QVBoxLayout()
        plot_container.setContentsMargins(24, 24, 24, 24)

        # Analysis Selector
        selector_row = QHBoxLayout()
        selector_lbl = QLabel("Analysis Metric")
        selector_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #374151;")

        self._analysis_combo = QComboBox()
        self._analysis_combo.setFixedWidth(380)
        self._populate_analysis_combo()

        selector_row.addWidget(selector_lbl)
        selector_row.addWidget(self._analysis_combo)
        selector_row.addStretch()

        plot_container.addLayout(selector_row)
        plot_container.addSpacing(20)

        # Matplotlib Canvas
        self._figure = Figure(figsize=(6, 4), dpi=100, facecolor="#FFFFFF")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setStyleSheet("background-color: #FFFFFF;")
        self._ax = self._figure.add_subplot(111)
        self._ax.set_facecolor("#FFFFFF")

        plot_container.addWidget(self._canvas, 1)

        main_area.addLayout(plot_container, 1)

        # Right Controls Panel
        controls_panel = QFrame()
        controls_panel.setObjectName("controls_panel")
        controls_panel.setStyleSheet(
            "#controls_panel { background-color: #FFFFFF; border-left: 1px solid #E5E7EB; }"
        )
        ctrl_layout = QVBoxLayout(controls_panel)
        ctrl_layout.setContentsMargins(16, 20, 16, 20)
        ctrl_layout.setSpacing(18)

        # Header
        ctrl_header = QHBoxLayout()
        self._ctrl_title = QLabel("MSD display")
        self._ctrl_title.setObjectName("controls_panel_title")
        self._ctrl_badge = QLabel("Context controls")
        self._ctrl_badge.setStyleSheet(
            "background: #E5E7EB; color: #4B5563; font-size: 10px; font-weight: 600; padding: 2px 6px; border-radius: 4px;"
        )
        ctrl_header.addWidget(self._ctrl_title)
        ctrl_header.addStretch()
        ctrl_header.addWidget(self._ctrl_badge)
        ctrl_layout.addLayout(ctrl_header)

        # ── STANDARD CONTROLS CONTAINER ───────────────────────
        self._standard_controls_container = QWidget()
        std_layout = QVBoxLayout(self._standard_controls_container)
        std_layout.setContentsMargins(0, 0, 0, 0)
        std_layout.setSpacing(18)

        # Axis Scale
        scale_box = QVBoxLayout()
        scale_box.setSpacing(8)
        scale_lbl = QLabel("Axis scale")
        scale_lbl.setStyleSheet("font-size: 12px; font-weight: 500; color: #374151;")
        scale_box.addWidget(scale_lbl)

        scale_btns = QHBoxLayout()
        self._btn_lin = QPushButton("Linear")
        self._btn_lin.setObjectName("axis_btn")
        self._btn_logx = QPushButton("Log X")
        self._btn_logx.setObjectName("axis_btn")
        self._btn_loglog = QPushButton("Log-log")
        self._btn_loglog.setObjectName("axis_btn")
        self._btn_loglog.setProperty("active", "true")

        for btn in (self._btn_lin, self._btn_logx, self._btn_loglog):
            btn.clicked.connect(
                lambda checked=False, button=btn: self._on_scale_btn_clicked(button)
            )
            scale_btns.addWidget(btn)

        self._style_scale_buttons(self._btn_loglog)
        scale_box.addLayout(scale_btns)
        std_layout.addLayout(scale_box)

        # Combo boxes (Statistic, Particle subset)
        self._stat_combo = None
        self._subset_combo = None
        self._stat_box = None
        self._subset_box = None
        for lbl_text, items in [
            ("Statistic", ["Ensemble mean ± 95% CI", "Median", "Raw Trajectories"]),
            ("Particle subset", ["All valid trajectories", "Long trajectories (≥9 adjacent-frame steps)"])
        ]:
            box_widget = QWidget()
            box = QVBoxLayout(box_widget)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            lbl = QLabel(lbl_text)
            lbl.setStyleSheet("font-size: 12px; font-weight: 500; color: #374151;")
            cb = QComboBox()
            cb.addItems(items)
            cb.currentIndexChanged.connect(self._trigger_analysis)
            if lbl_text == "Statistic":
                self._stat_combo = cb
                self._stat_box = box_widget
            else:
                self._subset_combo = cb
                self._subset_box = box_widget
            box.addWidget(lbl)
            box.addWidget(cb)
            std_layout.addWidget(box_widget)

        self._particle_box = QWidget()
        particle_layout = QVBoxLayout(self._particle_box)
        particle_layout.setContentsMargins(0, 0, 0, 0)
        particle_layout.setSpacing(4)
        particle_layout.addWidget(QLabel("Particle ID"))
        self._particle_combo = QComboBox()
        self._particle_combo.setPlaceholderText("Select a particle")
        self._particle_combo.currentIndexChanged.connect(self._trigger_analysis)
        particle_layout.addWidget(self._particle_combo)
        self._particle_box.hide()
        std_layout.addWidget(self._particle_box)

        # Divider
        div = QFrame()
        div.setFrameShape(QFrame.HLine)
        div.setStyleSheet("color: #E5E7EB;")
        std_layout.addWidget(div)

        # Fit section
        self._fit_widget = QWidget()
        fit_box = QVBoxLayout(self._fit_widget)
        fit_box.setContentsMargins(0, 0, 0, 0)
        fit_box.setSpacing(8)

        fit_lbl = QLabel("Fit anomalous exponent (α)")
        fit_lbl.setStyleSheet("font-size: 12px; font-weight: 500; color: #374151;")
        fit_box.addWidget(fit_lbl)

        # Range controls for fitting
        range_lbl = QLabel("Fitting range: Δt (s)")
        range_lbl.setStyleSheet("font-size: 11px; font-weight: 500; color: #4B5563;")
        fit_box.addWidget(range_lbl)

        range_inputs = QHBoxLayout()
        range_inputs.setSpacing(6)

        self._fit_range_min = QDoubleSpinBox()
        self._fit_range_min.setDecimals(4)
        self._fit_range_min.setRange(0.0, 100000.0)
        self._fit_range_min.setSingleStep(0.01)
        self._fit_range_min.setPrefix("Min: ")
        self._fit_range_min.setStyleSheet("QDoubleSpinBox { font-size: 11px; padding: 3px 6px; }")

        self._fit_range_max = QDoubleSpinBox()
        self._fit_range_max.setDecimals(4)
        self._fit_range_max.setRange(0.0, 100000.0)
        self._fit_range_max.setSingleStep(0.1)
        self._fit_range_max.setPrefix("Max: ")
        self._fit_range_max.setStyleSheet("QDoubleSpinBox { font-size: 11px; padding: 3px 6px; }")

        self._fit_range_min.valueChanged.connect(lambda _: self._recompute_msd_fit())
        self._fit_range_max.valueChanged.connect(lambda _: self._recompute_msd_fit())

        range_inputs.addWidget(self._fit_range_min)
        range_inputs.addWidget(self._fit_range_max)
        fit_box.addLayout(range_inputs)

        range_btn_row = QHBoxLayout()
        self._btn_apply_fit_range = QPushButton("Apply Range")
        self._btn_apply_fit_range.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 4px; "
            "padding: 4px 8px; font-size: 11px; color: #374151; font-weight: 500; }"
            "QPushButton:hover { background: #F3F4F6; }"
        )
        self._btn_apply_fit_range.clicked.connect(self._recompute_msd_fit)

        self._btn_reset_fit_range = QPushButton("Reset Range")
        self._btn_reset_fit_range.setStyleSheet(
            "QPushButton { background: #FFFFFF; border: 1px solid #D1D5DB; border-radius: 4px; "
            "padding: 4px 8px; font-size: 11px; color: #6B7280; }"
            "QPushButton:hover { background: #F3F4F6; }"
        )
        self._btn_reset_fit_range.clicked.connect(self._reset_fit_range)

        range_btn_row.addWidget(self._btn_apply_fit_range)
        range_btn_row.addWidget(self._btn_reset_fit_range)
        fit_box.addLayout(range_btn_row)

        self._fit_range_status = QLabel("")
        self._fit_range_status.setStyleSheet("font-size: 11px; color: #6B7280;")
        self._fit_range_status.setWordWrap(True)
        fit_box.addWidget(self._fit_range_status)

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setRange(10, 200)  # corresponds to alpha 0.1 to 2.0
        self._slider.setValue(100)
        self._slider.setEnabled(False)
        self._slider.valueChanged.connect(self._on_slider_changed)
        fit_box.addWidget(self._slider)

        exp_row = QHBoxLayout()
        self._alpha_val = QLabel("α = —")
        self._alpha_val.setObjectName("exponent_label")
        self._r2_val = QLabel("R² = —")
        self._r2_val.setObjectName("exponent_sub")
        exp_row.addWidget(self._alpha_val)
        exp_row.addStretch()
        exp_row.addWidget(self._r2_val)

        fit_box.addLayout(exp_row)
        std_layout.addWidget(self._fit_widget)
        std_layout.addStretch()

        ctrl_layout.addWidget(self._standard_controls_container)

        # ── CUSTOM METRIC CONTROLS CONTAINER ───────────────────
        self._custom_controls_container = QWidget()
        custom_layout = QVBoxLayout(self._custom_controls_container)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        custom_layout.setSpacing(14)

        self._custom_desc_lbl = QLabel("")
        self._custom_desc_lbl.setStyleSheet("color: #6B7280; font-size: 12px;")
        self._custom_desc_lbl.setWordWrap(True)
        custom_layout.addWidget(self._custom_desc_lbl)

        # Dynamic parameter controls injected here
        self._custom_params_container = QWidget()
        self._custom_params_layout = QVBoxLayout(self._custom_params_container)
        self._custom_params_layout.setContentsMargins(0, 0, 0, 0)
        self._custom_params_layout.setSpacing(12)
        custom_layout.addWidget(self._custom_params_container)

        custom_div = QFrame()
        custom_div.setFrameShape(QFrame.HLine)
        custom_div.setStyleSheet("color: #E5E7EB;")
        custom_layout.addWidget(custom_div)

        # Action buttons for custom function
        self._btn_custom_update = QPushButton("Update Plot")
        self._btn_custom_update.setStyleSheet(
            "QPushButton { background: #3B5BDB; color: white; border: none; "
            "border-radius: 6px; padding: 7px 14px; font-weight: 600; font-size: 13px; }"
            "QPushButton:hover { background: #2F4AC7; }"
        )
        self._btn_custom_update.clicked.connect(self._trigger_analysis)
        custom_layout.addWidget(self._btn_custom_update)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        self._btn_custom_edit = QPushButton("Edit Code")
        self._btn_custom_edit.setStyleSheet(
            "QPushButton { background: white; border: 1px solid #D1D5DB; "
            "border-radius: 6px; padding: 6px 10px; color: #374151; font-size: 12px; }"
            "QPushButton:hover { background: #F9FAFB; }"
        )
        self._btn_custom_edit.clicked.connect(self._edit_current_custom_function)

        self._btn_custom_delete = QPushButton("Delete")
        self._btn_custom_delete.setStyleSheet(
            "QPushButton { background: #FEF2F2; border: 1px solid #FECACA; "
            "border-radius: 6px; padding: 6px 10px; color: #DC2626; font-size: 12px; }"
            "QPushButton:hover { background: #FEE2E2; }"
        )
        self._btn_custom_delete.clicked.connect(self._delete_current_custom_function)

        actions_row.addWidget(self._btn_custom_edit)
        actions_row.addWidget(self._btn_custom_delete)
        custom_layout.addLayout(actions_row)

        custom_layout.addStretch()
        self._custom_controls_container.hide()
        ctrl_layout.addWidget(self._custom_controls_container)

        main_area.addWidget(controls_panel)
        layout.addLayout(main_area, 1)

        # ── Export Bar ────────────────────────────────────────
        export_bar = QFrame()
        export_bar.setObjectName("export_bar")
        export_bar.setStyleSheet("#export_bar { background-color: #FFFFFF; border-top: 1px solid #E5E7EB; }")
        exp_layout = QHBoxLayout(export_bar)

        exp_text = QVBoxLayout()
        exp_text.addWidget(QLabel("Export options", objectName="export_label"))
        exp_text.addWidget(QLabel("Save plots for publications or download raw data for external analysis.", objectName="export_sub"))

        btn_img = QPushButton("Image · SVG/PNG")
        btn_img.setObjectName("btn_export")
        btn_img.clicked.connect(self._export_image)

        btn_csv = QPushButton("Underlying data · CSV")
        btn_csv.setObjectName("btn_export")
        btn_csv.clicked.connect(self._export_csv)

        exp_layout.addLayout(exp_text)
        exp_layout.addStretch()
        exp_layout.addWidget(btn_img)
        exp_layout.addWidget(btn_csv)

        layout.addWidget(export_bar)

    def _populate_analysis_combo(self, select_text=None):
        """Populate the Analysis Metric combobox with standard, custom, and 'add your own function' options."""
        current_text = select_text or (self._analysis_combo.currentText() if self._analysis_combo.count() else "")
        self._analysis_combo.blockSignals(True)
        self._analysis_combo.clear()

        # 1. Standard metrics
        for item in self.STANDARD_METRICS:
            self._analysis_combo.addItem(item, {"type": "standard", "name": item})

        # 2. Custom user-defined metrics permanently saved
        custom_list = custom_metrics_manager.list_custom_metrics()
        for metric in custom_list:
            display_name = metric["name"]
            self._analysis_combo.addItem(display_name, {"type": "custom", "metric": metric})

        # 3. Add your own function option
        self._analysis_combo.addItem("add your own function", {"type": "add_custom"})

        # Select requested or restore previous item
        found_idx = -1
        if current_text:
            found_idx = self._analysis_combo.findText(current_text)

        if found_idx >= 0 and found_idx != self._analysis_combo.count() - 1:
            self._analysis_combo.setCurrentIndex(found_idx)
            self._last_selected_metric_index = found_idx
        else:
            self._analysis_combo.setCurrentIndex(0)
            self._last_selected_metric_index = 0

        self._analysis_combo.blockSignals(False)

    def _connect_signals(self):
        self._orc.analysis_done.connect(self._on_analysis_done)
        self._orc.particle_ids_ready.connect(self._on_particle_ids_ready)
        self._analysis_combo.currentIndexChanged.connect(self._on_metric_changed)
        self._canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)
        self._canvas.mpl_connect("axes_leave_event", self._on_canvas_leave)

    def _on_metric_changed(self):
        text = self._analysis_combo.currentText().strip()
        data = self._analysis_combo.currentData()

        # Detect selection of 'add your own function'
        is_add = (
            (isinstance(data, dict) and data.get("type") == "add_custom")
            or text.lower() == "add your own function"
        )
        if is_add:
            dialog = CustomFunctionDialog(parent=self)
            if dialog.exec():
                saved_name = dialog.saved_metric_name
                self._populate_analysis_combo(select_text=saved_name)
                self._trigger_analysis()
            else:
                # User cancelled dialog, revert to previous metric index
                self._analysis_combo.blockSignals(True)
                self._analysis_combo.setCurrentIndex(self._last_selected_metric_index)
                self._analysis_combo.blockSignals(False)
            return

        self._last_selected_metric_index = self._analysis_combo.currentIndex()
        if text == "Individual Particle Trajectory":
            self._scale_mode = "linear"
            self._style_scale_buttons(self._btn_lin)
        self._trigger_analysis()

    def refresh_for_project(self):
        """Discard the previous project's plot and run using the newly selected project state."""
        self._current_result = None
        self._particle_ids_filepath = ""
        self._particle_combo.clear()
        self._trigger_analysis()

    def _on_particle_ids_ready(self, result):
        if result.get("filepath") != self._orc.current_filepath:
            return
        self._particle_ids_filepath = result["filepath"]
        self._particle_combo.blockSignals(True)
        self._particle_combo.clear()
        for particle_id in result.get("particle_ids", []):
            self._particle_combo.addItem(str(particle_id), particle_id)
        particle_zero_index = self._particle_combo.findData(0)
        if particle_zero_index >= 0:
            self._particle_combo.setCurrentIndex(particle_zero_index)
        self._particle_combo.blockSignals(False)
        if self._analysis_combo.currentText() == "Individual Particle Trajectory":
            self._trigger_analysis()

    def _trigger_analysis(self):
        data = self._analysis_combo.currentData()
        is_custom = isinstance(data, dict) and data.get("type") == "custom"

        if is_custom:
            self._standard_controls_container.hide()
            self._custom_controls_container.show()
            self._ctrl_badge.setText("Custom function")
            metric_info = data["metric"]
            self._ctrl_title.setText(metric_info["name"])
            self._setup_custom_sidebar(metric_info)
            self._run_custom_analysis(metric_info)
            return

        # Standard metric flow
        self._custom_controls_container.hide()
        self._standard_controls_container.show()
        self._ctrl_badge.setText("Context controls")

        descriptor_name = self._analysis_combo.currentText()
        individual_trajectory = descriptor_name == "Individual Particle Trajectory"
        self._stat_box.setVisible(not individual_trajectory)
        self._subset_box.setVisible(not individual_trajectory)
        self._particle_box.setVisible(individual_trajectory)

        # Update RHS title and toggle fit section
        abbr = descriptor_name.split("(")[-1].strip(")") if "(" in descriptor_name else descriptor_name.split()[0]
        self._ctrl_title.setText(f"{abbr} display")
        self._fit_widget.setVisible("MSD" in descriptor_name)

        if not individual_trajectory:
            # Check if we have cached results for this project & metric to display instantly
            cached_result = self._orc.get_cached_analysis(
                descriptor_name,
                self._stat_combo.currentText(),
                self._subset_combo.currentText(),
            )
            if cached_result is not None:
                self._latest_request_id = cached_result.metadata.get("request_id", self._orc._analysis_request_id)
                self._on_analysis_done(cached_result)
                return

        # Show loading state on canvas
        self._ax.clear()
        self._ax.set_facecolor("#FFFFFF")
        self._ax.text(
            0.5, 0.5,
            f"Computing {descriptor_name}...\nThis may take a minute.",
            horizontalalignment="center", verticalalignment="center",
            transform=self._ax.transAxes, color="#6B7280", fontsize=12
        )
        self._ax.set_xticks([])
        self._ax.set_yticks([])
        self._canvas.draw()

        if individual_trajectory:
            if self._particle_ids_filepath != self._orc.current_filepath:
                self._particle_combo.blockSignals(True)
                self._particle_combo.clear()
                self._particle_combo.addItem("Loading particle IDs…")
                self._particle_combo.setEnabled(False)
                self._particle_combo.blockSignals(False)
                self._particle_ids_filepath = ""
                self._orc.load_particle_ids()
                return
            self._particle_combo.setEnabled(True)
            particle_id = self._particle_combo.currentData()
            if particle_id is None:
                self._ax.text(
                    0.5, 0.5, "No particle IDs available.", ha="center", va="center",
                    transform=self._ax.transAxes, color="#6B7280", fontsize=12
                )
                self._canvas.draw()
                return
            self._latest_request_id = self._orc.run_particle_trajectory(particle_id)
        else:
            self._latest_request_id = self._orc.run_analysis(
                descriptor_name,
                self._stat_combo.currentText(),
                self._subset_combo.currentText(),
            )

    # ── Custom Metric Execution & Sidebar ─────────────────────────────

    def _setup_custom_sidebar(self, metric_info):
        """Construct interactive sidebar controls based on the metric's PARAMETERS definition."""
        if self._active_custom_metric_id == metric_info["id"]:
            return
        self._active_custom_metric_id = metric_info["id"]

        self._custom_desc_lbl.setText(metric_info.get("description", ""))

        # Clear existing dynamic widgets
        while self._custom_params_layout.count():
            item = self._custom_params_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        self._custom_widgets = {}

        # If user defined custom PySide6 UI hook: build_sidebar_ui
        custom_builder = metric_info.get("build_sidebar_ui")
        if custom_builder and callable(custom_builder):
            try:
                custom_builder(self._custom_params_layout, self._on_custom_param_changed)
                return
            except Exception as e:
                print(f"[Custom Metric Sidebar Builder Error]: {e}")

        # Otherwise build from declarative PARAMETERS list
        param_defs = metric_info.get("parameters", [])
        if not param_defs:
            no_params = QLabel("No customizable parameters defined.")
            no_params.setStyleSheet("color: #6B7280; font-size: 12px; font-style: italic;")
            self._custom_params_layout.addWidget(no_params)
            return

        for p in param_defs:
            p_id = p.get("id")
            if not p_id:
                continue
            p_type = p.get("type", "text").lower()
            p_label = p.get("label", p_id)
            default = p.get("default")

            box = QWidget()
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(0, 0, 0, 0)
            box_layout.setSpacing(4)

            lbl = QLabel(p_label)
            lbl.setStyleSheet("font-size: 12px; font-weight: 500; color: #374151;")
            box_layout.addWidget(lbl)

            if p_type == "spinbox":
                sb = QSpinBox()
                sb.setRange(int(p.get("min", 0)), int(p.get("max", 10000)))
                sb.setSingleStep(int(p.get("step", 1)))
                if default is not None:
                    sb.setValue(int(default))
                sb.valueChanged.connect(self._on_custom_param_changed)
                box_layout.addWidget(sb)
                self._custom_widgets[p_id] = sb

            elif p_type == "double_spinbox":
                dsb = QDoubleSpinBox()
                dsb.setRange(float(p.get("min", 0.0)), float(p.get("max", 100000.0)))
                dsb.setDecimals(int(p.get("decimals", 2)))
                dsb.setSingleStep(float(p.get("step", 0.1)))
                if default is not None:
                    dsb.setValue(float(default))
                dsb.valueChanged.connect(self._on_custom_param_changed)
                box_layout.addWidget(dsb)
                self._custom_widgets[p_id] = dsb

            elif p_type == "slider":
                s_row = QHBoxLayout()
                sl = QSlider(Qt.Horizontal)
                sl.setRange(int(p.get("min", 0)), int(p.get("max", 100)))
                if default is not None:
                    sl.setValue(int(default))
                val_lbl = QLabel(str(sl.value()))
                val_lbl.setStyleSheet("font-size: 12px; color: #4B5563; min-width: 30px;")
                sl.valueChanged.connect(lambda v, l=val_lbl: l.setText(str(v)))
                sl.valueChanged.connect(self._on_custom_param_changed)
                s_row.addWidget(sl)
                s_row.addWidget(val_lbl)
                box_layout.addLayout(s_row)
                self._custom_widgets[p_id] = sl

            elif p_type == "combobox":
                cb = QComboBox()
                cb.addItems(p.get("options", []))
                if default is not None:
                    cb.setCurrentText(str(default))
                cb.currentTextChanged.connect(self._on_custom_param_changed)
                box_layout.addWidget(cb)
                self._custom_widgets[p_id] = cb

            elif p_type == "checkbox":
                chk = QCheckBox(p_label)
                lbl.hide()
                if default is not None:
                    chk.setChecked(bool(default))
                chk.stateChanged.connect(self._on_custom_param_changed)
                box_layout.addWidget(chk)
                self._custom_widgets[p_id] = chk

            else:
                le = QLineEdit()
                if default is not None:
                    le.setText(str(default))
                le.editingFinished.connect(self._on_custom_param_changed)
                box_layout.addWidget(le)
                self._custom_widgets[p_id] = le

            self._custom_params_layout.addWidget(box)

    def _get_custom_param_values(self):
        values = {}
        for p_id, widget in self._custom_widgets.items():
            if isinstance(widget, (QSpinBox, QDoubleSpinBox, QSlider)):
                values[p_id] = widget.value()
            elif isinstance(widget, QComboBox):
                values[p_id] = widget.currentText()
            elif isinstance(widget, QCheckBox):
                values[p_id] = widget.isChecked()
            elif isinstance(widget, QLineEdit):
                values[p_id] = widget.text()
        return values

    def _on_custom_param_changed(self, *args):
        data = self._analysis_combo.currentData()
        if isinstance(data, dict) and data.get("type") == "custom":
            self._run_custom_analysis(data["metric"])

    def _run_custom_analysis(self, metric_info, sync: bool = False):
        """Execute custom metric on background thread and update canvas & export result."""
        custom_params = self._get_custom_param_values()
        self._custom_request_id += 1
        req_id = self._custom_request_id

        # Canvas loading state
        self._ax.clear()
        self._ax.set_facecolor("#FFFFFF")
        self._ax.text(
            0.5, 0.5,
            f"Computing {metric_info['name']}...\nPlease wait.",
            horizontalalignment="center", verticalalignment="center",
            transform=self._ax.transAxes, color="#6B7280", fontsize=12
        )
        self._canvas.draw()

        filepath = (
            self._orc.corrected_filepath
            if self._orc.use_corrected_for_analysis and self._orc.corrected_filepath
            else self._orc.current_filepath
        )

        context = {
            "filepath": filepath,
            "column_map": dict(self._orc.column_map),
            "params": dict(self._orc.params),
            "project_params": dict(self._orc.params),
            "load_dataframe": lambda columns=None, max_rows=500_000: custom_metrics_manager.load_dataframe(
                filepath, self._orc.column_map, self._orc.params, columns=columns, max_rows=max_rows
            ),
        }

        def _worker():
            try:
                headless_fig = Figure(figsize=(6, 4), dpi=100)
                headless_ax = headless_fig.add_subplot(111)
                result_data = custom_metrics_manager.execute_custom_metric(
                    metric_info, headless_ax, context, custom_params
                )
                self._custom_analysis_done.emit(headless_ax, result_data, req_id, metric_info)
            except Exception as e:
                import traceback
                print(f"[Custom Metric Execution Error]\n{traceback.format_exc()}")
                self._custom_analysis_error.emit(str(e), req_id, metric_info)

        if sync or not hasattr(self._orc, "_executor") or self._orc._executor is None:
            _worker()
        else:
            self._custom_worker_future = self._orc._executor.submit(_worker)

    def wait_for_custom_analysis(self, timeout: float = 10.0):
        """Wait for the active background custom metric computation to finish (for tests/sync callers)."""
        if hasattr(self, "_custom_worker_future") and self._custom_worker_future is not None:
            try:
                self._custom_worker_future.result(timeout=timeout)
            except Exception:
                pass
            from PySide6.QtWidgets import QApplication
            app = QApplication.instance()
            if app:
                app.processEvents()

    def _on_custom_analysis_done(self, headless_ax, result_data, req_id: int, metric_info: dict):
        if req_id != self._custom_request_id:
            return

        try:
            self._ax.clear()
            self._ax.set_facecolor(headless_ax.get_facecolor())

            # 1. Transfer Line2D artists
            for line in headless_ax.lines:
                self._ax.plot(
                    line.get_xdata(),
                    line.get_ydata(),
                    color=line.get_color(),
                    linestyle=line.get_linestyle(),
                    linewidth=line.get_linewidth(),
                    marker=line.get_marker(),
                    markersize=line.get_markersize(),
                    label=line.get_label(),
                    alpha=line.get_alpha(),
                )

            # 2. Transfer Patches (e.g. histograms, bars)
            import copy
            for patch in headless_ax.patches:
                try:
                    p = copy.copy(patch)
                    p.axes = None
                    self._ax.add_patch(p)
                except Exception:
                    pass

            # 3. Transfer Collections (scatter plots, fill_between)
            for coll in headless_ax.collections:
                try:
                    c = copy.copy(coll)
                    c.axes = None
                    self._ax.add_collection(c)
                except Exception:
                    pass

            # 4. Transfer Texts (e.g. annotations, warning texts)
            for t in headless_ax.texts:
                try:
                    is_axes_coords = (t.get_transform() == headless_ax.transAxes)
                    self._ax.text(
                        t.get_position()[0],
                        t.get_position()[1],
                        t.get_text(),
                        color=t.get_color(),
                        fontsize=t.get_fontsize(),
                        ha=t.get_ha(),
                        va=t.get_va(),
                        transform=self._ax.transAxes if is_axes_coords else self._ax.transData,
                    )
                except Exception:
                    pass

            # 5. Titles, Labels, Limits, Scales
            title_text = headless_ax.get_title()
            if title_text:
                self._ax.set_title(title_text, fontsize=12, fontweight="bold", color="#1F2937")
            x_label = headless_ax.get_xlabel()
            if x_label:
                self._ax.set_xlabel(x_label, fontsize=11, color="#374151")
            y_label = headless_ax.get_ylabel()
            if y_label:
                self._ax.set_ylabel(y_label, fontsize=11, color="#374151")

            self._ax.set_xscale(headless_ax.get_xscale())
            self._ax.set_yscale(headless_ax.get_yscale())

            try:
                self._ax.relim()
                self._ax.autoscale_view()
            except Exception:
                pass

            # 6. Grid
            if any(line.get_visible() for line in headless_ax.get_xgridlines()):
                self._ax.grid(True, which="major", ls="-", color="#E5E7EB")

            # 7. Legend
            leg = headless_ax.get_legend()
            if leg and leg.get_visible():
                self._ax.legend(frameon=False, fontsize=10)

            self._figure.tight_layout()
            self._canvas.draw()
            self._ensure_hover_annot()

            # Store result for CSV export
            if isinstance(result_data, dict) and "x_values" in result_data and "y_values" in result_data:
                self._current_result = DescriptorResult(
                    name=metric_info["name"],
                    x_values=list(result_data.get("x_values", [])),
                    y_values=list(result_data.get("y_values", [])),
                    y_errors=list(result_data.get("y_errors", [])),
                    x_label=result_data.get("x_label", "X"),
                    y_label=result_data.get("y_label", "Y"),
                    metadata={"metric_type": "custom", "custom_id": metric_info["id"]}
                )
            else:
                self._current_result = None

        except Exception as e:
            import traceback
            print(f"[Custom Metric Transfer Error]\n{traceback.format_exc()}")
            self._on_custom_analysis_error(str(e), req_id, metric_info)

    def _on_custom_analysis_error(self, error_msg: str, req_id: int, metric_info: dict):
        if req_id != self._custom_request_id:
            return
        self._ax.clear()
        self._ax.set_facecolor("#FEF2F2")
        self._ax.text(
            0.5, 0.5,
            f"Error in {metric_info['name']}:\n\n{error_msg}",
            horizontalalignment="center", verticalalignment="center",
            transform=self._ax.transAxes, color="#DC2626", fontsize=11, wrap=True
        )
        self._canvas.draw()
        self._current_result = None

    def _edit_current_custom_function(self):
        data = self._analysis_combo.currentData()
        if not (isinstance(data, dict) and data.get("type") == "custom"):
            return
        metric_info = data["metric"]
        dialog = CustomFunctionDialog(metric_id=metric_info["id"], parent=self)
        if dialog.exec():
            self._active_custom_metric_id = None
            self._populate_analysis_combo(select_text=dialog.saved_metric_name)
            self._trigger_analysis()

    def _delete_current_custom_function(self):
        data = self._analysis_combo.currentData()
        if not (isinstance(data, dict) and data.get("type") == "custom"):
            return
        metric_info = data["metric"]
        reply = QMessageBox.question(
            self,
            "Delete Custom Function",
            f"Are you sure you want to permanently delete '{metric_info['name']}' from your app?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            custom_metrics_manager.delete_custom_metric(metric_info["id"])
            self._active_custom_metric_id = None
            self._populate_analysis_combo()
            self._trigger_analysis()

    # ── Standard Result Handling & Plotting ───────────────────────────

    def _on_analysis_done(self, result: DescriptorResult):
        if result.metadata.get("request_id") != self._latest_request_id:
            return
        self._current_result = result
        counts = result.metadata.get("trajectory_counts", {})
        if counts:
            self._subset_combo.blockSignals(True)
            self._subset_combo.setItemText(0, f"All valid trajectories · n={counts.get('all', 0):,}")
            self._subset_combo.setItemText(1, f"Long trajectories (≥9 adjacent-frame steps) · n={counts.get('long', 0):,}")
            self._subset_combo.blockSignals(False)

        if "MSD" in result.name and hasattr(self, "_fit_range_min") and self._fit_range_min is not None:
            x_vals = [float(x) for x in result.x_values if float(x) > 0]
            if x_vals:
                min_x = min(x_vals)
                max_x = max(x_vals)
                self._fit_range_min.blockSignals(True)
                self._fit_range_max.blockSignals(True)
                self._fit_range_min.setRange(min_x, max_x)
                self._fit_range_max.setRange(min_x, max_x)
                fit_min = result.fit_params.get("fit_min", min_x)
                fit_max = result.fit_params.get("fit_max", max_x)
                result.fit_params["fit_min"] = fit_min
                result.fit_params["fit_max"] = fit_max
                result.fit_params["fit_valid"] = True
                self._fit_range_min.setValue(fit_min)
                self._fit_range_max.setValue(fit_max)
                self._fit_range_min.blockSignals(False)
                self._fit_range_max.blockSignals(False)
                if hasattr(self, "_fit_range_status"):
                    tol = max(1e-4, (fit_max - fit_min) * 0.001)
                    n_pts = len([x for x in x_vals if fit_min - tol <= x <= fit_max + tol])
                    self._fit_range_status.setText(f"Fit line active: {fit_min:.3g}s – {fit_max:.3g}s ({n_pts} points)")
                    self._fit_range_status.setStyleSheet("font-size: 11px; color: #059669; font-weight: 500;")

        if result.fit_params.get("alpha") is not None:
            self._slider.setEnabled(True)
            self._slider.blockSignals(True)
            self._slider.setValue(round(float(result.fit_params["alpha"]) * 100))
            self._slider.blockSignals(False)
        else:
            self._slider.setEnabled(False)
        self._plot_result(result)

    def _plot_result(self, result: DescriptorResult):
        import numpy as np

        self._ax.clear()
        self._ax.set_facecolor("#FFFFFF")

        x_values = np.asarray(result.x_values, dtype=float)
        y_values = np.asarray(result.y_values, dtype=float)
        valid = np.isfinite(x_values) & np.isfinite(y_values)
        if self._scale_mode in ("logx", "loglog"):
            valid &= x_values > 0
        if self._scale_mode == "loglog":
            valid &= y_values > 0

        x_plot = x_values[valid]
        y_plot = y_values[valid]

        if not len(x_plot):
            self._ax.text(0.5, 0.5, "No data available for this metric.",
                          horizontalalignment='center', verticalalignment='center',
                          transform=self._ax.transAxes, color="#EF4444", fontsize=12)
        else:
            statistic = result.metadata.get("statistic")
            trajectory_curves = result.metadata.get("trajectory_curves", [])
            if statistic == "Raw Trajectories" and trajectory_curves:
                from matplotlib.collections import LineCollection
                segments = []
                for _, curve in trajectory_curves:
                    curve = np.asarray(curve, dtype=float)
                    curve_valid = np.isfinite(x_values) & np.isfinite(curve)
                    if self._scale_mode in ("logx", "loglog"):
                        curve_valid &= x_values > 0
                    if self._scale_mode == "loglog":
                        curve_valid &= curve > 0
                    if np.count_nonzero(curve_valid) > 1:
                        segments.append(np.column_stack((x_values[curve_valid], curve[curve_valid])))
                if segments:
                    self._ax.add_collection(LineCollection(segments, colors="#3B5BDB", linewidths=0.45, alpha=0.08, label="Individual trajectories"))
            elif result.metadata.get("metric_type") == "individual_particle_trajectory":
                self._ax.plot(x_plot, y_plot, color="#3B5BDB", linewidth=1.5, marker=".", markersize=3)
                self._ax.set_title(f"Particle {result.metadata.get('particle_id')} trajectory")
            elif "Histogram" in self._analysis_combo.currentText():
                self._ax.plot(x_plot, y_plot, color="#3B5BDB", linewidth=2, label="Data", drawstyle="steps-mid")
                self._ax.fill_between(x_plot, y_plot, step="mid", alpha=0.2, color="#3B5BDB")
            else:
                self._ax.plot(x_plot, y_plot, 'o-', color="#3B5BDB", linewidth=2, markersize=4, label="Data")

            # If there's an MSD fit
            if result.fit_params and "alpha" in result.fit_params and result.fit_params.get("fit_valid", True):
                alpha = float(result.fit_params["alpha"])
                amplitude = result.fit_params.get("amplitude")
                if amplitude is not None and np.isfinite(amplitude) and amplitude > 0:
                    data_min_x = float(x_plot[0])
                    data_max_x = float(x_plot[-1])
                    # Ensure fit line is strictly clipped within the actual data domain
                    fit_min = max(float(result.fit_params.get("fit_min", data_min_x)), data_min_x)
                    fit_max = min(float(result.fit_params.get("fit_max", data_max_x)), data_max_x)
                    if fit_min > 0 and fit_max > fit_min:
                        # Draw fit line ONLY between fit_min and fit_max ("rest should be empty")
                        if self._scale_mode in ("logx", "loglog"):
                            x_fit_line = np.geomspace(fit_min, fit_max, 100)
                        else:
                            x_fit_line = np.linspace(fit_min, fit_max, 100)
                        y_fit = amplitude * (x_fit_line ** alpha)
                        fit_label = f"Fit [Δt: {fit_min:.3g}–{fit_max:.3g}s] (α={alpha:.2f})"
                        self._ax.plot(x_fit_line, y_fit, '--', color="#E03131", linewidth=2.5, label=fit_label, zorder=5)
                stderr = result.fit_params.get("alpha_stderr")
                alpha_label = f"α = {alpha:.2f}"
                if stderr is not None:
                    alpha_label += f" ± {stderr:.2f}"
                self._alpha_val.setText(alpha_label)
                r2 = result.fit_params.get("r_squared")
                self._r2_val.setText(f"R² = {r2:.3f}" if r2 is not None else "R² = —")
            elif result.fit_params and not result.fit_params.get("fit_valid", True):
                self._alpha_val.setText("α = —")
                self._r2_val.setText("R² = —")

            if result.y_errors and len(result.y_errors) == len(valid):
                err = np.asarray(result.y_errors, dtype=float)[valid]
                finite_err = np.isfinite(err)
                self._ax.fill_between(x_plot[finite_err], y_plot[finite_err]-err[finite_err], y_plot[finite_err]+err[finite_err], color="#3B5BDB", alpha=0.2)

            self._ax.set_xlabel(result.x_label, fontsize=11, color="#374151")
            self._ax.set_ylabel(result.y_label, fontsize=11, color="#374151")
            self._ax.grid(True, which="major", ls="-", color="#E5E7EB")

            has_valid_fit = bool(result.fit_params and result.fit_params.get("fit_valid", True) and "alpha" in result.fit_params)
            if has_valid_fit or (result.fit_params and "alpha" not in result.fit_params):
                self._ax.legend(frameon=False, fontsize=10)
            elif self._ax.get_legend():
                self._ax.get_legend().remove()

        self._ax.set_xscale("log" if self._scale_mode in ("logx", "loglog") else "linear")
        self._ax.set_yscale("log" if self._scale_mode == "loglog" else "linear")
        if self._scale_mode == "linear":
            self._ax.margins(x=0.04, y=0.08)
        self._ax.relim()
        if result.metadata.get("statistic") == "Raw Trajectories" and 'segments' in locals() and segments:
            self._ax.update_datalim(np.concatenate(segments, axis=0))
        self._ax.autoscale_view()
        if self._scale_mode == "linear" and "Histogram" not in self._analysis_combo.currentText() and "MSD" in result.name:
            self._ax.set_ylim(bottom=0)

        self._figure.tight_layout()
        self._canvas.draw()
        self._ensure_hover_annot()

    def _on_slider_changed(self, value):
        alpha = value / 100.0
        self._alpha_val.setText(f"α = {alpha:.2f}")

        if hasattr(self, '_current_result') and self._current_result:
            import numpy as np
            x = np.asarray(self._current_result.x_values, dtype=float)
            y = np.asarray(self._current_result.y_values, dtype=float)
            valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            min_dt = float(x[0]) if len(x) else 0.0
            max_dt = float(x[-1]) if len(x) else 1.0
            if hasattr(self, "_fit_range_min") and self._fit_range_min is not None:
                min_dt = self._fit_range_min.value()
                max_dt = self._fit_range_max.value()
                if min_dt < max_dt:
                    tol = max(1e-4, (max_dt - min_dt) * 0.001)
                    valid &= (x >= min_dt - tol) & (x <= max_dt + tol)
            if np.count_nonzero(valid) >= 1:
                lx, ly = np.log(x[valid]), np.log(y[valid])
                intercept = float(np.mean(ly - alpha * lx))
                predicted = intercept + alpha * lx
                ss_res = float(np.sum((ly - predicted) ** 2))
                ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
                self._current_result.fit_params.update({
                    "alpha": alpha,
                    "amplitude": float(np.exp(intercept)),
                    "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
                    "fit_min": min_dt,
                    "fit_max": max_dt,
                    "fit_valid": True,
                })
                self._current_result.fit_params.pop("alpha_stderr", None)

            xlim = self._ax.get_xlim()
            ylim = self._ax.get_ylim()

            self._plot_result(self._current_result)

            self._ax.set_xlim(xlim)
            self._ax.set_ylim(ylim)
            self._canvas.draw()

    def _on_scale_btn_clicked(self, active_btn):
        if active_btn == self._btn_lin:
            self._scale_mode = "linear"
        elif active_btn == self._btn_logx:
            self._scale_mode = "logx"
        else:
            self._scale_mode = "loglog"

        self._style_scale_buttons(active_btn)
        if self._current_result:
            self._plot_result(self._current_result)
        else:
            self._ax.set_xscale("log" if self._scale_mode in ("logx", "loglog") else "linear")
            self._ax.set_yscale("log" if self._scale_mode == "loglog" else "linear")
            self._canvas.draw()

    def _style_scale_buttons(self, active_btn):
        for btn in (self._btn_lin, self._btn_logx, self._btn_loglog):
            is_active = btn == active_btn
            btn.setProperty("active", "true" if is_active else "false")
            if is_active:
                btn.setStyleSheet(
                    "QPushButton { background: #000000; color: #FFFFFF; "
                    "border: 1px solid #000000; border-radius: 6px; padding: 6px 14px; }"
                    "QPushButton:hover { background: #1A1D2E; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background: #FFFFFF; color: #374151; "
                    "border: 1px solid #D1D5DB; border-radius: 6px; padding: 6px 14px; }"
                    "QPushButton:hover { background: #F3F4F6; }"
                )

    def _export_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Plot", "", "PNG Image (*.png);;SVG Vector (*.svg)")
        if path:
            self._figure.savefig(path, dpi=300, bbox_inches='tight')

    def _export_csv(self):
        if not self._current_result:
            return
        import numpy as np
        result = self._current_result
        if result.metadata.get("metric_type") == "individual_particle_trajectory":
            particle_id = str(result.metadata.get("particle_id", "unknown"))
            for char in '<>:"/\\|?*':
                particle_id = particle_id.replace(char, "_")
            default_name = f"particle_{particle_id}_trajectory.csv"
        elif result.metadata.get("metric_type") == "custom":
            name_slug = result.name.lower().replace(" ", "_")
            for char in '<>:"/\\|?*':
                name_slug = name_slug.replace(char, "_")
            default_name = f"{name_slug}.csv"
        else:
            default_name = "analysis_data.csv"

        path, _ = QFileDialog.getSaveFileName(self, "Export Data", default_name, "CSV Files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        import csv
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                curves = result.metadata.get("trajectory_curves", [])
                if result.metadata.get("metric_type") == "individual_particle_trajectory":
                    writer.writerow(["frame", result.x_label, result.y_label])
                    frames = result.metadata.get("trajectory_frames", [])
                    for frame, x_value, y_value in zip(frames, result.x_values, result.y_values):
                        writer.writerow([frame, x_value, y_value])
                elif result.metadata.get("statistic") == "Raw Trajectories" and curves:
                    writer.writerow(["particle_id", result.x_label, result.y_label])
                    for particle_id, values in curves:
                        for x_value, y_value in zip(result.x_values, values):
                            if np.isfinite(y_value):
                                writer.writerow([particle_id, x_value, y_value])
                else:
                    has_errors = bool(result.y_errors and len(result.y_errors) == len(result.x_values))
                    header = [result.x_label, result.y_label]
                    if has_errors:
                        header.append("95% CI")
                    writer.writerow(header)
                    for i, (x_value, y_value) in enumerate(zip(result.x_values, result.y_values)):
                        row = [x_value, y_value]
                        if has_errors:
                            row.append(result.y_errors[i])
                        writer.writerow(row)
        except OSError as error:
            QMessageBox.critical(self, "Export Failed", str(error))

    def _recompute_msd_fit(self):
        if not self._current_result or "MSD" not in self._analysis_combo.currentText():
            return
        if not hasattr(self, "_fit_range_min") or self._fit_range_min is None:
            return
        import numpy as np
        from scipy.stats import linregress

        x_arr = np.asarray(self._current_result.x_values, dtype=float)
        y_arr = np.asarray(self._current_result.y_values, dtype=float)
        valid = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0) & (y_arr > 0)

        min_dt = self._fit_range_min.value()
        max_dt = self._fit_range_max.value()

        x_valid = x_arr[valid]
        if len(x_valid):
            data_min = float(x_valid[0])
            data_max = float(x_valid[-1])
            if max_dt > data_max:
                max_dt = data_max
                self._fit_range_max.blockSignals(True)
                self._fit_range_max.setValue(max_dt)
                self._fit_range_max.blockSignals(False)
            if min_dt < data_min:
                min_dt = data_min
                self._fit_range_min.blockSignals(True)
                self._fit_range_min.setValue(min_dt)
                self._fit_range_min.blockSignals(False)

        if min_dt >= max_dt:
            if hasattr(self, "_fit_range_status"):
                self._fit_range_status.setText("⚠️ Min Δt must be strictly less than Max Δt")
                self._fit_range_status.setStyleSheet("font-size: 11px; color: #DC2626;")
            self._current_result.fit_params["fit_valid"] = False
            self._slider.setEnabled(False)
            self._alpha_val.setText("α = —")
            self._r2_val.setText("R² = —")
            self._plot_result(self._current_result)
            return

        tol = max(1e-4, (max_dt - min_dt) * 0.001)
        fit_mask = valid & (x_arr >= min_dt - tol) & (x_arr <= max_dt + tol)
        n_pts = int(np.count_nonzero(fit_mask))
        if n_pts >= 2:
            fit = linregress(np.log(x_arr[fit_mask]), np.log(y_arr[fit_mask]))
            alpha = float(fit.slope)
            r2 = float(fit.rvalue ** 2)
            amplitude = float(np.exp(fit.intercept))
            stderr = float(fit.stderr) if fit.stderr is not None else None

            self._current_result.fit_params.update({
                "alpha": alpha,
                "alpha_stderr": stderr,
                "r_squared": r2,
                "amplitude": amplitude,
                "fit_min": min_dt,
                "fit_max": max_dt,
                "fit_valid": True,
            })

            self._slider.setEnabled(True)
            self._slider.blockSignals(True)
            self._slider.setValue(round(alpha * 100))
            self._slider.blockSignals(False)

            alpha_label = f"α = {alpha:.2f}"
            if stderr is not None:
                alpha_label += f" ± {stderr:.2f}"
            self._alpha_val.setText(alpha_label)
            self._r2_val.setText(f"R² = {r2:.3f}")

            if hasattr(self, "_fit_range_status"):
                self._fit_range_status.setText(f"Fit line active: {min_dt:.3g}s – {max_dt:.3g}s ({n_pts} points)")
                self._fit_range_status.setStyleSheet("font-size: 11px; color: #059669; font-weight: 500;")

            self._plot_result(self._current_result)
        else:
            if hasattr(self, "_fit_range_status"):
                self._fit_range_status.setText(f"⚠️ Need ≥ 2 data points in range (found {n_pts}). Fit line hidden.")
                self._fit_range_status.setStyleSheet("font-size: 11px; color: #DC2626;")
            self._current_result.fit_params["fit_valid"] = False
            self._slider.setEnabled(False)
            self._alpha_val.setText("α = —")
            self._r2_val.setText("R² = —")
            self._plot_result(self._current_result)

    def _reset_fit_range(self):
        if not self._current_result or not hasattr(self, "_fit_range_min") or self._fit_range_min is None:
            return
        x_vals = [float(x) for x in self._current_result.x_values if float(x) > 0]
        if x_vals:
            min_x = min(x_vals)
            max_x = max(x_vals)
            self._fit_range_min.blockSignals(True)
            self._fit_range_max.blockSignals(True)
            self._fit_range_min.setRange(min_x, max_x)
            self._fit_range_max.setRange(min_x, max_x)
            self._fit_range_min.setValue(min_x)
            self._fit_range_max.setValue(max_x)
            self._fit_range_min.blockSignals(False)
            self._fit_range_max.blockSignals(False)
            self._recompute_msd_fit()

    def _ensure_hover_annot(self):
        if self._hover_annot is None or getattr(self._hover_annot, "axes", None) != self._ax:
            self._hover_annot = self._ax.annotate(
                "",
                xy=(0, 0),
                xytext=(15, 15),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.5", fc="#1F2937", ec="#374151", lw=1, alpha=0.92),
                color="#FFFFFF",
                fontsize=10,
                fontweight="500",
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0", color="#4B5563", lw=1),
                zorder=100,
                clip_on=False,
            )
            self._hover_annot.set_visible(False)

    def _on_canvas_hover(self, event):
        if event.inaxes != self._ax or not hasattr(self, "_ax"):
            self._hide_hover_annot()
            return

        import numpy as np
        self._ensure_hover_annot()
        mouse_xy = np.array([event.x, event.y])
        closest_dist = float("inf")
        closest_pt = None

        # 1. Search line plots
        for line in self._ax.lines:
            if line.get_linestyle() == "--" and "fit" in (line.get_label() or "").lower():
                continue
            x_data = line.get_xdata()
            y_data = line.get_ydata()
            if x_data is None or len(x_data) == 0:
                continue

            x_arr = np.asarray(x_data, dtype=float)
            y_arr = np.asarray(y_data, dtype=float)
            valid = np.isfinite(x_arr) & np.isfinite(y_arr)
            if self._scale_mode in ("logx", "loglog"):
                valid &= x_arr > 0
            if self._scale_mode == "loglog":
                valid &= y_arr > 0

            if not np.any(valid):
                continue

            x_val = x_arr[valid]
            y_val = y_arr[valid]

            pts_disp = self._ax.transData.transform(np.column_stack((x_val, y_val)))
            dists = np.hypot(pts_disp[:, 0] - mouse_xy[0], pts_disp[:, 1] - mouse_xy[1])
            min_idx = int(np.argmin(dists))
            if dists[min_idx] < closest_dist:
                closest_dist = dists[min_idx]
                closest_pt = (x_val[min_idx], y_val[min_idx])

        # 2. Search histogram bars / patches
        for patch in self._ax.patches:
            cont, _ = patch.contains(event)
            if cont:
                closest_dist = 0
                closest_pt = (patch.get_x() + patch.get_width() / 2.0, patch.get_height())
                break

        if closest_pt is not None and closest_dist <= 22:
            x_coord, y_coord = closest_pt

            def _fmt(v):
                if v == 0:
                    return "0"
                elif abs(v) < 0.001 or abs(v) >= 10000:
                    return f"{v:.4e}"
                else:
                    return f"{v:.4f}".rstrip("0").rstrip(".")

            x_lbl = self._ax.get_xlabel() or "X"
            y_lbl = self._ax.get_ylabel() or "Y"
            text = f"{x_lbl}: {_fmt(x_coord)}\n{y_lbl}: {_fmt(y_coord)}"

            # Dynamically position tooltip to avoid clipping near borders (top/right flip inward)
            bbox = self._ax.bbox
            x_rel = (event.x - bbox.x0) / bbox.width if bbox.width else 0.5
            y_rel = (event.y - bbox.y0) / bbox.height if bbox.height else 0.5

            offset_x = -20 if x_rel > 0.60 else 20
            offset_y = -20 if y_rel > 0.60 else 20
            ha = "right" if x_rel > 0.60 else "left"
            va = "top" if y_rel > 0.60 else "bottom"

            self._hover_annot.xy = (x_coord, y_coord)
            self._hover_annot.xyann = (offset_x, offset_y)
            self._hover_annot.set_ha(ha)
            self._hover_annot.set_va(va)
            self._hover_annot.set_text(text)
            self._hover_annot.set_visible(True)
            self._canvas.draw_idle()
        else:
            self._hide_hover_annot()

    def _hide_hover_annot(self):
        if self._hover_annot is not None and self._hover_annot.get_visible():
            self._hover_annot.set_visible(False)
            self._canvas.draw_idle()

    def _on_canvas_leave(self, event):
        self._hide_hover_annot()

    def _show_run_details(self):
        dialog = RunDetailsDialog(self._orc, viz_page=self, parent=self)
        dialog.exec()

    def showEvent(self, event):
        self._trigger_analysis()
        super().showEvent(event)
