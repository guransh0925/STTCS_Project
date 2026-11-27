"""
orchestrator.py
Bridges UI signals ↔ core backend.
Runs all heavy tasks on a background thread — GUI never blocks.
"""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, Future

from PySide6.QtCore import QObject, QThread, Signal

from core import data_manager, validator, preprocessor, metadata_store
from models.validation_report import ValidationReport
from models.descriptor_result import DescriptorResult


class _FutureWatcher(QThread):
    """Thin QThread that blocks on a Future and emits a signal when done."""

    _result_ready = Signal(object)
    _error_ready  = Signal(str)

    def __init__(self, future: Future, done_signal: Signal, error_signal: Signal, parent=None):
        super().__init__(parent)
        self._future       = future
        self._done_signal  = done_signal
        self._error_signal = error_signal

    def run(self):
        try:
            result = self._future.result()
            self._done_signal.emit(result)
        except Exception as e:
            self._error_signal.emit(str(e))


class Orchestrator(QObject):
    """
    Central coordinator between the UI and all backend modules.
    All signals are emitted on the main Qt thread (safe for UI updates).
    """

    # ── Signals out to UI ──────────────────────────────────────────
    schema_ready        = Signal(dict)          # from inspect_schema
    stats_ready         = Signal(dict)          # from get_dataset_stats
    validation_done     = Signal(object)        # ValidationReport
    particle_ids_ready  = Signal(dict)           # filepath + sorted particle ids
    drift_preview_ready = Signal(dict)          # before/after figures + metadata
    drift_done          = Signal(dict)          # correction result
    drift_error         = Signal(str)           # drift-specific failure
    analysis_done       = Signal(object)        # DescriptorResult
    progress_update     = Signal(int, str)      # (percent 0-100, message)
    error_occurred      = Signal(str)           # any exception message
    project_saved       = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._executor     = ThreadPoolExecutor(max_workers=2)
        self._watchers     = []   # keep references alive

        # Session state — flows through the pipeline
        self.current_filepath  = ""
        self.column_map        = {}
        self.params            = {}
        self.current_project_id = None
        self.validation_report: ValidationReport | None = None
        self.corrected_filepath = ""
        self.use_corrected_for_analysis = False
        self.pending_project_details = None
        self._analysis_request_id = 0

    def begin_new_project(self, details: dict):
        self.current_project_id = None
        self.pending_project_details = dict(details)
        self.column_map = {}
        self.params = {}
        self.corrected_filepath = ""
        self.use_corrected_for_analysis = False
        self.validation_report = None

    def cancel_pending_project(self):
        if self.pending_project_details is not None:
            self.pending_project_details = None
            self.current_filepath = ""
            self.column_map = {}
            self.params = {}
            self.corrected_filepath = ""
            self.use_corrected_for_analysis = False
            self.validation_report = None

    def save_session_project(self, params: dict):
        self.params = dict(params)
        if self.pending_project_details:
            details = self.pending_project_details
            root = os.path.expanduser(details.get("save_location", "").strip())
            if not root:
                root = os.path.expanduser("~/Documents/TrajectoryAnalysis/Projects")
            root = os.path.abspath(root)
            os.makedirs(root, exist_ok=True)
            safe_name = "".join(
                ch if ch not in '<>:\"/\\|?*' else "_"
                for ch in details["name"]
            ).strip(" .") or "VISTA Project"
            project_dir = os.path.join(root, safe_name)
            suffix = 2
            while os.path.exists(project_dir):
                project_dir = os.path.join(root, f"{safe_name} ({suffix})")
                suffix += 1
            os.makedirs(project_dir)
            self.current_project_id = metadata_store.save_project(
                details["name"], details["description"], project_dir
            )
            self.pending_project_details = None
        if self.current_project_id is not None:
            metadata_store.update_project_dataset(
                self.current_project_id, self.current_filepath,
                self.column_map, self.params,
            )
            project = next(
                (p for p in metadata_store.get_recent_projects(1000)
                 if p["id"] == self.current_project_id),
                None,
            )
            if project:
                project_dir = project.get("save_location")
                if project_dir:
                    os.makedirs(project_dir, exist_ok=True)
                    with open(os.path.join(project_dir, "vista_project.json"), "w", encoding="utf-8") as f:
                        import json
                        json.dump({
                            "name": project["name"],
                            "description": project["description"],
                            "save_location": project_dir,
                            "dataset_path": self.current_filepath,
                            "column_map": self.column_map,
                            "params": self.params,
                        }, f, indent=2)
            self.project_saved.emit()

    # ── Public API (called by UI) ──────────────────────────────────

    def load_schema(self, filepath: str):
        """Inspect parquet schema — fast, non-blocking."""
        self.current_filepath = filepath
        self._submit(
            fn=data_manager.inspect_schema,
            args=(filepath,),
            done_signal=self.schema_ready,
        )

    def load_stats(self, column_map: dict):
        """Compute dataset stats with the given column mapping."""
        self.column_map = column_map
        self._submit(
            fn=data_manager.get_dataset_stats,
            args=(self.current_filepath, column_map),
            done_signal=self.stats_ready,
        )

    def run_validation(self, params: dict):
        """Run all 10 validation checks. Returns ValidationReport via signal."""
        self.params = params
        self.use_corrected_for_analysis = False
        # Validation describes the imported source data. A prior correction
        # remains the input for metric analysis, but must not hide source drift.
        filepath = self.current_filepath

        def _validate():
            report = validator.run_validation(filepath, self.column_map, params)
            self.validation_report = report
            return report

        self._submit(fn=_validate, args=(), done_signal=self.validation_done)

    def analyze_drift(self):
        """Compute a read-only drift/Brownian preview before the user decides."""
        def _analyse():
            def _progress(pct, msg):
                self.progress_update.emit(pct, msg)
            return preprocessor.analyze_drift(
                filepath=self.current_filepath,
                column_map=self.column_map,
                progress_callback=_progress,
                n_simulations=100,
            )
        self._submit(fn=_analyse, args=(), done_signal=self.drift_preview_ready,
                     error_signal=self.drift_error)

    def apply_drift_correction(
        self, output_filepath: str, frames_per_window: int = 500,
        correct_x: bool = True, correct_y: bool = True,
    ):
        """Apply drift correction with independently selectable coordinates."""
        def _correct():
            def _progress(pct, msg):
                self.progress_update.emit(pct, msg)

            result = preprocessor.apply_drift_correction(
                filepath=self.current_filepath,
                output_filepath=output_filepath,
                column_map=self.column_map,
                frames_per_window=frames_per_window,
                progress_callback=_progress,
                correct_x=correct_x,
                correct_y=correct_y,
            )
            self.corrected_filepath = output_filepath
            return result

        self._submit(fn=_correct, args=(), done_signal=self.drift_done, error_signal=self.drift_error)

    def run_analysis(
        self,
        descriptor_name: str,
        statistic: str = "Ensemble mean ± 95% CI",
        particle_subset: str = "All valid trajectories",
    ):
        """Run the backend analysis engine and load the result."""
        import csv
        import numpy as np
        from core import analysis_engine_wrapper

        self._analysis_request_id += 1
        request_id = self._analysis_request_id
        project_id = self.current_project_id
        filepath = (
            self.corrected_filepath
            if self.use_corrected_for_analysis and self.corrected_filepath
            else self.current_filepath
        )
        params = dict(self.params)
        column_map = dict(self.column_map)

        def _run():
            # Run the heavy analysis
            with tempfile.TemporaryDirectory(prefix="vista-analysis-") as output_dir:
                summary = analysis_engine_wrapper.run_analysis(
                    filepath, params, column_map, statistic, particle_subset,
                    output_dir, descriptor_name
                )

                if "MSD" in descriptor_name:
                    csv_name, x_col, y_col = "msd.csv", 1, 3
                    x_lbl, y_lbl = "Lag time Δt (s)", "MSD (μm²)"
                elif "NGP" in descriptor_name:
                    csv_name, x_col, y_col = "ngp.csv", 1, 3
                    x_lbl, y_lbl = "Lag time Δt (s)", "2D Non-Gaussian Parameter"
                elif "van-Hove" in descriptor_name:
                    csv_name, x_col, y_col = "van_hove_lag_10.csv", 0, 2
                    x_lbl, y_lbl = "Displacement magnitude r (μm)", "G_s(r,t) (μm⁻²)"
                else:
                    csv_name, x_col, y_col = "pair_correlation.csv", 0, 1
                    x_lbl, y_lbl = "r (μm)", "g(r)"

                x_vals, y_vals, y_errors = [], [], []
                with open(os.path.join(output_dir, csv_name), newline="") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        if len(row) > max(x_col, y_col):
                            try:
                                x_vals.append(float(row[x_col]))
                                y_vals.append(float(row[y_col]))
                                if "MSD" in descriptor_name and len(row) > 4:
                                    y_errors.append(float(row[4]))
                            except ValueError:
                                continue

                fit_params = {}
                if "MSD" in descriptor_name and statistic != "Raw Trajectories":
                    import numpy as np
                    from scipy.stats import linregress
                    x_fit = np.asarray(x_vals, dtype=float)
                    y_fit = np.asarray(y_vals, dtype=float)
                    fit_mask = np.isfinite(x_fit) & np.isfinite(y_fit) & (x_fit > 0) & (y_fit > 0)
                    if np.count_nonzero(fit_mask) >= 2:
                        fit = linregress(np.log(x_fit[fit_mask]), np.log(y_fit[fit_mask]))
                        fit_params = {
                            "alpha": float(fit.slope),
                            "alpha_stderr": float(fit.stderr) if fit.stderr is not None else None,
                            "r_squared": float(fit.rvalue ** 2),
                            "amplitude": float(np.exp(fit.intercept)),
                        }

                trajectory_curves = []
                if "MSD" in descriptor_name and statistic == "Raw Trajectories":
                    with open(os.path.join(output_dir, "msd_trajectories.csv"), newline="") as f:
                        reader = csv.reader(f)
                        next(reader, None)
                        for row in reader:
                            try:
                                trajectory_curves.append((int(float(row[0])), [float(v) for v in row[1:]]))
                            except (ValueError, IndexError):
                                continue

                unit = params.get("spatial_unit", "Micrometers (μm)")
                scale = float(params.get("pixel_scale", 0.065))
                unit_factor = 1000.0 if unit.startswith("Nanometers") else (1.0 / scale if unit.startswith("Pixels") else 1.0)
                if "MSD" in descriptor_name:
                    y_vals = [y * unit_factor ** 2 for y in y_vals]
                    y_errors = [e * unit_factor ** 2 for e in y_errors]
                    y_lbl = f"MSD ({'nm' if unit.startswith('Nanometers') else 'px' if unit.startswith('Pixels') else 'μm'}²)"
                    if fit_params:
                        fit_params["amplitude"] *= unit_factor ** 2
                    trajectory_curves = [(pid, [v * unit_factor ** 2 for v in curve]) for pid, curve in trajectory_curves]
                elif "van-Hove" in descriptor_name:
                    x_vals = [x * unit_factor for x in x_vals]
                    y_vals = [y / unit_factor ** 2 for y in y_vals]
                    suffix = "nm" if unit.startswith("Nanometers") else "px" if unit.startswith("Pixels") else "μm"
                    x_lbl, y_lbl = f"Displacement magnitude r ({suffix})", f"G_s(r,t) ({suffix}⁻²)"
                elif "pair correlation" in descriptor_name.lower():
                    x_vals = [x * unit_factor for x in x_vals]
                    suffix = "nm" if unit.startswith("Nanometers") else "px" if unit.startswith("Pixels") else "μm"
                    x_lbl = f"r ({suffix})"

                if project_id is not None:
                    save_location = ""
                    try:
                        con = metadata_store._connect()
                        cur = con.cursor()
                        cur.execute("SELECT save_location FROM projects WHERE id=?", (project_id,))
                        row = cur.fetchone()
                        con.close()
                        save_location = row[0] if row else ""
                    except Exception:
                        save_location = ""

                    result_payload = {
                        "name": descriptor_name,
                        "x_values": x_vals,
                        "y_values": y_vals,
                        "y_errors": y_errors,
                        "x_label": x_lbl,
                        "y_label": y_lbl,
                        "fit_params": fit_params,
                        "metadata": {
                            "statistic": statistic,
                            "particle_subset": particle_subset,
                            "trajectory_counts": (summary or {}).get("trajectory_counts", {}),
                            "trajectory_curves": trajectory_curves,
                        },
                    }
                    metadata_store.save_analysis_cache(
                        project_id=project_id,
                        descriptor_name=descriptor_name,
                        result_dict=result_payload,
                        save_location=save_location,
                        params=params,
                        statistic=statistic,
                        particle_subset=particle_subset,
                    )

                return DescriptorResult(
                    name=descriptor_name,
                    x_values=x_vals,
                    y_values=y_vals,
                    y_errors=y_errors,
                    x_label=x_lbl,
                    y_label=y_lbl,
                    fit_params=fit_params,
                    metadata={
                        "request_id": request_id,
                        "statistic": statistic,
                        "particle_subset": particle_subset,
                        "trajectory_counts": (summary or {}).get("trajectory_counts", {}),
                        "trajectory_curves": trajectory_curves,
                    },
                )

        self._submit(fn=_run, args=(), done_signal=self.analysis_done)
        return request_id

    def load_particle_ids(self):
        """Load the unique particle IDs for the imported analysis dataset."""
        filepath = self.current_filepath
        particle_col = self.column_map.get("particle_id", "particle")

        def _load():
            import pyarrow.parquet as pq
            import pandas as pd

            ids = set()
            parquet_file = pq.ParquetFile(filepath)
            for batch in parquet_file.iter_batches(batch_size=1_000_000, columns=[particle_col]):
                for value in batch.column(0).to_pylist():
                    if value is not None and not pd.isna(value):
                        ids.add(value)
            return {"filepath": filepath, "particle_ids": sorted(ids)}

        self._submit(fn=_load, args=(), done_signal=self.particle_ids_ready)

    def run_particle_trajectory(self, particle_id):
        """Load one particle's positions and return them as a trajectory result."""
        import numpy as np
        import pandas as pd
        import pyarrow.parquet as pq

        self._analysis_request_id += 1
        request_id = self._analysis_request_id
        project_id = self.current_project_id
        filepath = (
            self.corrected_filepath
            if self.use_corrected_for_analysis and self.corrected_filepath
            else self.current_filepath
        )
        column_map = dict(self.column_map)
        particle_col = column_map.get("particle_id", "particle")
        frame_col = column_map.get("frame", "frame")
        x_col = column_map.get("x", "x")
        y_col = column_map.get("y", "y")

        def _run():
            chunks = []
            parquet_file = pq.ParquetFile(filepath)
            for batch in parquet_file.iter_batches(
                batch_size=1_000_000,
                columns=[particle_col, frame_col, x_col, y_col],
            ):
                df = batch.to_pandas()
                selected = df.loc[df[particle_col] == particle_id, [frame_col, x_col, y_col]]
                if not selected.empty:
                    chunks.append(selected)
            if not chunks:
                raise ValueError(f"No observations found for particle {particle_id}.")

            trajectory = pd.concat(chunks, ignore_index=True)
            trajectory = trajectory.dropna(subset=[frame_col, x_col, y_col])
            trajectory = trajectory.sort_values(frame_col, kind="stable")
            x_values = trajectory[x_col].to_numpy(dtype=float)
            y_values = trajectory[y_col].to_numpy(dtype=float)
            valid = np.isfinite(x_values) & np.isfinite(y_values)
            frame_values = trajectory.loc[valid, frame_col].tolist()
            x_values, y_values = x_values[valid], y_values[valid]
            if not len(x_values):
                raise ValueError(f"Particle {particle_id} has no finite coordinate observations.")

            if project_id is not None:
                metadata_store.save_analysis_run(project_id, "Individual Particle Trajectory", self.params)

            return DescriptorResult(
                name="Individual Particle Trajectory",
                x_values=x_values.tolist(),
                y_values=y_values.tolist(),
                x_label="X position (px)",
                y_label="Y position (px)",
                fit_params={},
                metadata={
                    "request_id": request_id,
                    "metric_type": "individual_particle_trajectory",
                    "particle_id": particle_id,
                    "trajectory_frames": frame_values,
                    "trajectory_counts": {},
                },
            )

        self._submit(fn=_run, args=(), done_signal=self.analysis_done)
        return request_id

    def create_project(self, name: str, description: str, save_location: str) -> int:
        """Save project to SQLite synchronously (fast — no thread needed)."""
        project_id = metadata_store.save_project(name, description, save_location)
        self.current_project_id = project_id
        return project_id

    def get_recent_projects(self) -> list:
        return metadata_store.get_recent_projects()

    def get_cached_analysis(self, descriptor_name: str, statistic: str = "", particle_subset: str = "") -> object:
        """Return cached DescriptorResult for current project and metric, or None."""
        project_id = self.current_project_id
        if not project_id:
            return None
        save_location = ""
        try:
            con = metadata_store._connect()
            cur = con.cursor()
            cur.execute("SELECT save_location FROM projects WHERE id=?", (project_id,))
            row = cur.fetchone()
            con.close()
            save_location = row[0] if row else ""
        except Exception:
            pass

        data = metadata_store.load_analysis_cache(
            project_id=project_id,
            descriptor_name=descriptor_name,
            save_location=save_location,
            statistic=statistic,
            particle_subset=particle_subset,
        )
        if not data:
            return None

        from models.descriptor_result import DescriptorResult
        meta = dict(data.get("metadata", {}))
        meta["request_id"] = self._analysis_request_id
        return DescriptorResult(
            name=data["name"],
            x_values=data["x_values"],
            y_values=data["y_values"],
            y_errors=data.get("y_errors", []),
            x_label=data.get("x_label", "Lag time Δt (s)"),
            y_label=data.get("y_label", "MSD (μm²)"),
            units=data.get("units", ""),
            fit_params=data.get("fit_params", {}),
            metadata=meta,
        )

    # ── Internal ──────────────────────────────────────────────────

    def _submit(self, fn, args, done_signal, error_signal=None):
        future = self._executor.submit(fn, *args)
        watcher = _FutureWatcher(
            future, done_signal, error_signal if error_signal is not None else self.error_occurred, self
        )
        watcher.finished.connect(lambda: self._watchers.remove(watcher) if watcher in self._watchers else None)
        self._watchers.append(watcher)
        watcher.start()
