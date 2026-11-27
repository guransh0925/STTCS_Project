# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller specification file for VISTA (Particle Trajectory Analysis Toolkit).
Compiles the application into a standalone Windows executable.
"""

import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

project_dir = os.path.abspath(SPECPATH)

datas = [
    (os.path.join(project_dir, 'assets'), 'assets'),
    (os.path.join(project_dir, 'ui', 'style'), os.path.join('ui', 'style')),
    (os.path.join(project_dir, 'custom_metrics', '__init__.py'), 'custom_metrics'),
]

# Collect matplotlib data (fonts, style sheets)
datas += collect_data_files('matplotlib')

hidden_imports = [
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'matplotlib',
    'matplotlib.backends.backend_qtagg',
    'matplotlib.figure',
    'scipy',
    'scipy.stats',
    'scipy.optimize',
    'scipy.spatial',
    'scipy.special',
    'pyarrow',
    'pyarrow.parquet',
    'pandas',
    'numpy',
    'importlib',
    'importlib.util',
]
hidden_imports += collect_submodules('models')
hidden_imports += collect_submodules('core')
hidden_imports += collect_submodules('ui')

a = Analysis(
    ['main.py'],
    pathex=[project_dir],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'IPython', 'notebook', 'pytest'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VISTA',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(project_dir, 'assets', 'app_logo.ico'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VISTA',
)
