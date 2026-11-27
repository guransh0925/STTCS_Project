import sys
import os
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon

from ui.main_window import MainWindow


def main():
    # Make sure we can import from core, models, ui, etc.
    base_dir = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    # Windows taskbar icon grouping
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("IITGN.VISTA.Toolkit.1.0")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("VISTA")
    app.setOrganizationName("IITGN")

    # Set application window icon
    icon_path = os.path.join(base_dir, "assets", "app_logo.ico")
    if not os.path.exists(icon_path):
        icon_path = os.path.join(base_dir, "assets", "app_logo.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    
    # Initialize the main window
    window = MainWindow()
    if os.path.exists(icon_path):
        window.setWindowIcon(QIcon(icon_path))
    
    # Load stylesheet
    window.load_stylesheet()
    
    # Show window
    window.show()
    
    # Start event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
