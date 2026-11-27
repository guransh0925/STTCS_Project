"""
build_installer.py
One-step automated packaging and installer generation script for VISTA.

Steps performed:
  1. Generates assets/app_logo.ico from app_logo.png if needed.
  2. Compiles standalone application with PyInstaller (vista.spec).
  3. Compiles Windows setup wizard (dist_installer/VISTA_setup_v2.exe) with Inno Setup.
  4. Generates a standalone portable zip (dist_installer/VISTA_v2.0_Portable.zip).
"""

import os
import sys
import shutil
import subprocess
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DIST_DIR = PROJECT_ROOT / "dist"
APP_DIR = DIST_DIR / "VISTA"
OUTPUT_DIR = PROJECT_ROOT / "dist_installer"
SPEC_FILE = PROJECT_ROOT / "vista.spec"
ISS_FILE = PROJECT_ROOT / "installer.iss"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PNG = ASSETS_DIR / "app_logo.png"
LOGO_ICO = ASSETS_DIR / "app_logo.ico"


def ensure_icon():
    """Ensure Windows .ico file exists."""
    if LOGO_ICO.exists():
        return
    print("--> Generating assets/app_logo.ico...")
    try:
        from PIL import Image
        img = Image.open(LOGO_PNG)
        img.save(
            LOGO_ICO,
            format="ICO",
            sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
        )
        print("    [✓] Generated assets/app_logo.ico")
    except Exception as e:
        print(f"    [!] Warning: Could not generate .ico: {e}")


def find_iscc() -> Path:
    """Find Inno Setup Compiler executable."""
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path("C:/Program Files/Inno Setup 6/ISCC.exe"),
        Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    # Try PATH
    iscc_path = shutil.which("ISCC.exe") or shutil.which("iscc")
    if iscc_path:
        return Path(iscc_path)
    return None


def run_pyinstaller():
    """Run PyInstaller with vista.spec."""
    print("\n=======================================================")
    print("STEP 1: Compiling standalone executable with PyInstaller")
    print("=======================================================")
    python_exe = sys.executable
    cmd = [python_exe, "-m", "PyInstaller", "--noconfirm", str(SPEC_FILE)]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n[ERROR] PyInstaller failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print("    [✓] PyInstaller build completed successfully.")


def create_portable_zip():
    """Create portable zip package for instant distribution."""
    print("\n=======================================================")
    print("STEP 2: Creating Portable ZIP Package")
    print("=======================================================")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUTPUT_DIR / "VISTA_v2.0_Portable.zip"
    if zip_path.exists():
        zip_path.unlink()

    print(f"Archiving {APP_DIR} -> {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(APP_DIR):
            for file in files:
                abs_file = Path(root) / file
                rel_file = abs_file.relative_to(DIST_DIR)
                zf.write(abs_file, rel_file)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"    [✓] Created {zip_path.name} ({size_mb:.1f} MB)")
    return zip_path


def run_inno_setup(iscc_exe: Path):
    """Run Inno Setup Compiler."""
    print("\n=======================================================")
    print("STEP 3: Compiling Setup Wizard Installer (.exe)")
    print("=======================================================")
    cmd = [str(iscc_exe), str(ISS_FILE)]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n[ERROR] Inno Setup compiler failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    installer_exe = OUTPUT_DIR / "VISTA_setup_v2.exe"
    if installer_exe.exists():
        size_mb = installer_exe.stat().st_size / (1024 * 1024)
        print(f"    [✓] Generated Installer: {installer_exe.name} ({size_mb:.1f} MB)")
        return installer_exe
    return None


def main():
    print("=======================================================")
    print("         VISTA Application Installer Builder           ")
    print("=======================================================")
    ensure_icon()

    # Step 1: PyInstaller
    run_pyinstaller()

    # Step 2: Portable ZIP
    zip_path = create_portable_zip()

    # Step 3: Inno Setup
    iscc = find_iscc()
    installer_exe = None
    if iscc:
        installer_exe = run_inno_setup(iscc)
    else:
        print("\n[!] Inno Setup compiler (ISCC.exe) not detected. Skipped .exe installer generation.")
        print("    You can install Inno Setup 6 or share the Portable ZIP package.")

    print("\n=======================================================")
    print("                 BUILD COMPLETE! 🎉                    ")
    print("=======================================================")
    print("Files ready to share with your lab members:")
    if installer_exe and installer_exe.exists():
        print(f"  1. Windows Setup Installer: {installer_exe}")
        print(f"     Size: {installer_exe.stat().st_size / (1024*1024):.1f} MB")
        print("     -> Lab members simply double-click VISTA_setup_v2.exe to install!")
    print(f"  2. Portable ZIP (Zero-install): {zip_path}")
    print(f"     Size: {zip_path.stat().st_size / (1024*1024):.1f} MB")
    print("     -> Lab members can simply extract and double-click VISTA.exe")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
