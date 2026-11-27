"""
core/metadata_store.py
SQLite-based project and analysis run management.
Plain Python — no Qt dependency.
"""

import sqlite3
import json
import os
import sys
from pathlib import Path
from datetime import datetime


def get_app_data_dir() -> str:
    """Return persistent user application directory (AppData/Local/VISTA when packaged)."""
    if getattr(sys, "frozen", False):
        path = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "VISTA")
        os.makedirs(path, exist_ok=True)
        return path
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DB_PATH = os.path.join(get_app_data_dir(), "app_data.db")


def _connect():
    return sqlite3.connect(DB_PATH)


def init_db(db_path: str = None):
    """Create tables on first run. Safe to call multiple times."""
    global DB_PATH
    path = db_path or DB_PATH
    DB_PATH = path

    con = sqlite3.connect(path)
    cur = con.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS projects (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT NOT NULL,
            description     TEXT DEFAULT '',
            save_location   TEXT DEFAULT '',
            dataset_path    TEXT DEFAULT '',
            column_map      TEXT DEFAULT '{}',
            params          TEXT DEFAULT '{}',
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS analysis_runs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id      INTEGER NOT NULL REFERENCES projects(id),
            descriptor_name TEXT NOT NULL,
            params_json     TEXT DEFAULT '{}',
            result_path     TEXT DEFAULT '',
            created_at      TEXT NOT NULL
        );
    """)

    con.commit()
    con.close()


def save_project(name: str, description: str = "", save_location: str = "") -> int:
    """Insert a new project. Returns the new project ID."""
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "INSERT INTO projects (name, description, save_location, created_at) VALUES (?, ?, ?, ?)",
        (name, description, save_location, datetime.now().isoformat())
    )
    project_id = cur.lastrowid
    con.commit()
    con.close()
    return project_id


def update_project_dataset(project_id: int, dataset_path: str, column_map: dict, params: dict):
    """Update a project with dataset path, column map and params after import/mapping."""
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "UPDATE projects SET dataset_path=?, column_map=?, params=? WHERE id=?",
        (dataset_path, json.dumps(column_map), json.dumps(params), project_id)
    )
    con.commit()
    con.close()


def get_recent_projects(n: int = 10) -> list:
    """Return list of recent projects, most recent first."""
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT id, name, description, save_location, dataset_path, created_at, column_map, params "
        "FROM projects WHERE dataset_path <> '' "
        "AND NOT (column_map = '{}' AND params = '{}') "
        "ORDER BY created_at DESC LIMIT ?",
        (n,)
    )
    rows = cur.fetchall()
    con.close()

    return [
        {
            "id":           row[0],
            "name":         row[1],
            "description":  row[2],
            "save_location": row[3],
            "dataset_path": row[4],
            "created_at":   row[5],
            "column_map":   json.loads(row[6] or "{}"),
            "params":       json.loads(row[7] or "{}"),
        }
        for row in rows
    ]


def get_project_count() -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM projects WHERE dataset_path <> '' "
        "AND column_map <> '{}' AND params <> '{}'"
    )
    count = cur.fetchone()[0]
    con.close()
    return count


def get_dataset_count() -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute("SELECT COUNT(DISTINCT dataset_path) FROM projects WHERE dataset_path <> ''")
    count = cur.fetchone()[0]
    con.close()
    return count


def get_last_simulation_run() -> str:
    con = _connect()
    cur = con.cursor()
    cur.execute("SELECT created_at FROM analysis_runs ORDER BY created_at DESC LIMIT 1")
    row = cur.fetchone()
    con.close()
    return row[0] if row else ""


def find_project_by_location(save_location: str):
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT id, name, description, save_location, dataset_path, created_at, column_map, params "
        "FROM projects WHERE save_location=? ORDER BY id DESC LIMIT 1",
        (str(Path(save_location).resolve()),),
    )
    row = cur.fetchone()
    con.close()
    if not row:
        return None
    return {
        "id": row[0], "name": row[1], "description": row[2],
        "save_location": row[3], "dataset_path": row[4], "created_at": row[5],
        "column_map": json.loads(row[6] or "{}"), "params": json.loads(row[7] or "{}"),
    }


def save_analysis_run(project_id: int, descriptor_name: str, params: dict, result_path: str = "") -> int:
    """Log an analysis run. Returns the run ID."""
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "INSERT INTO analysis_runs (project_id, descriptor_name, params_json, result_path, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (project_id, descriptor_name, json.dumps(params), result_path, datetime.now().isoformat())
    )
    run_id = cur.lastrowid
    con.commit()
    con.close()
    return run_id


def get_analysis_runs(project_id: int) -> list:
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT id, descriptor_name, params_json, result_path, created_at "
        "FROM analysis_runs WHERE project_id=? ORDER BY created_at DESC",
        (project_id,)
    )
    rows = cur.fetchall()
    con.close()
    return [
        {
            "id": row[0],
            "descriptor_name": row[1],
            "params": json.loads(row[2]),
            "result_path": row[3],
            "created_at": row[4],
        }
        for row in rows
    ]



def _slugify(text: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in str(text).lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "data"


def get_cache_directories(project_id: int, save_location: str = "") -> list:
    """Return prioritized directories where cached analysis results can be stored/read."""
    dirs = []
    if save_location:
        loc = os.path.abspath(save_location)
        dirs.append(os.path.join(loc, "analysis_cache"))
        dirs.append(loc)
    app_cache = os.path.join(os.path.dirname(DB_PATH), "cache", str(project_id))
    dirs.append(app_cache)
    return dirs


def save_analysis_cache(
    project_id: int,
    descriptor_name: str,
    result_dict: dict,
    save_location: str = "",
    params: dict = None,
    statistic: str = "",
    particle_subset: str = ""
) -> str:
    """Persist calculated descriptor results to disk so past projects load their plots instantly."""
    suffix = _slugify(descriptor_name)
    if statistic:
        suffix += f"_{_slugify(statistic)}"
    if particle_subset and particle_subset != "All valid trajectories":
        suffix += f"_{_slugify(particle_subset)}"
    filename = f"result_{suffix}.json"

    dirs = get_cache_directories(project_id, save_location)
    primary_dir = dirs[0]
    os.makedirs(primary_dir, exist_ok=True)
    target_path = os.path.join(primary_dir, filename)

    def _json_default(obj):
        if hasattr(obj, "item"):
            return obj.item()
        if hasattr(obj, "tolist"):
            return obj.tolist()
        return str(obj)

    try:
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2, default=_json_default)
    except OSError:
        pass

    save_analysis_run(project_id, descriptor_name, params or {}, result_path=target_path)
    return target_path


def load_analysis_cache(
    project_id: int,
    descriptor_name: str,
    save_location: str = "",
    statistic: str = "",
    particle_subset: str = ""
) -> dict | None:
    """Retrieve previously calculated descriptor result from disk if available."""
    suffix = _slugify(descriptor_name)
    candidates = []
    if statistic and particle_subset and particle_subset != "All valid trajectories":
        candidates.append(f"result_{suffix}_{_slugify(statistic)}_{_slugify(particle_subset)}.json")
    if statistic:
        candidates.append(f"result_{suffix}_{_slugify(statistic)}.json")
    candidates.append(f"result_{suffix}.json")

    dirs = get_cache_directories(project_id, save_location)
    for d in dirs:
        for c in candidates:
            p = os.path.join(d, c)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        return json.load(f)
                except (json.JSONDecodeError, OSError):
                    continue

    # Also check analysis_runs table for recorded result_path
    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT result_path FROM analysis_runs WHERE project_id=? AND descriptor_name=? AND result_path <> '' "
        "ORDER BY id DESC LIMIT 1",
        (project_id, descriptor_name)
    )
    row = cur.fetchone()
    con.close()
    if row and row[0] and os.path.exists(row[0]):
        try:
            with open(row[0], "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    return None


def has_analysis_cache(project_id: int, save_location: str = "") -> bool:
    """Return True if any analysis result is cached for this project."""
    dirs = get_cache_directories(project_id, save_location)
    for d in dirs:
        if os.path.isdir(d):
            files = [f for f in os.listdir(d) if f.startswith("result_") and f.endswith(".json")]
            if files:
                return True

    con = _connect()
    cur = con.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM analysis_runs WHERE project_id=? AND result_path <> ''",
        (project_id,)
    )
    count = cur.fetchone()[0]
    con.close()
    return count > 0
