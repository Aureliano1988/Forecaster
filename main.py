"""Displacement Forecaster — application entry point."""

import argparse
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from src.ui.main_window import MainWindow
from src.version import APP_VERSION, RESOURCE_ROOT


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Displacement Forecaster")
    parser.add_argument("--project", help="Open a saved .fcst project")
    parser.add_argument("--version", action="version", version=APP_VERSION)
    return parser.parse_args(argv)


def configure_application(app: QApplication) -> None:
    """Apply consistent window/taskbar branding in source and frozen builds."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        try:
            set_app_id = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
            set_app_id.argtypes = [wintypes.LPCWSTR]
            set_app_id.restype = ctypes.c_long
            set_app_id("Forecaster.Desktop")
        except (AttributeError, OSError):
            pass  # Branding must not prevent startup on restricted Windows systems.
    app.setOrganizationName("Forecaster")
    app.setApplicationName("Displacement Forecaster")
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(QIcon(str(RESOURCE_ROOT / "logo.png")))
    from src.ui.theme import get_theme_manager
    get_theme_manager(app)
    from src.ui.tooltip_preferences import get_tooltip_preferences
    get_tooltip_preferences(app)


def main() -> None:
    arguments = parse_arguments()
    app = QApplication(sys.argv)
    configure_application(app)
    window = MainWindow()
    window.show()
    if arguments.project:
        QTimer.singleShot(0, lambda: window._open_project(arguments.project))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
