"""Suppress tooltip presentation without erasing help/accessibility text."""

from PySide6.QtCore import QEvent, QObject, QSettings, Signal, Slot
from PySide6.QtWidgets import QApplication, QToolTip


class TooltipPreferences(QObject):
    changed = Signal(bool)

    def __init__(self, app, settings=None):
        super().__init__(app)
        self.settings = settings if settings is not None else QSettings("Forecaster", "Displacement Forecaster")
        self.enabled = self.settings.value("ui/tooltips_enabled", True, type=bool)
        app.installEventFilter(self)

    @Slot(bool)
    def set_enabled(self, enabled, *, persist=True):
        enabled = bool(enabled)
        if persist:
            self.settings.setValue("ui/tooltips_enabled", enabled)
            self.settings.sync()
        changed = self.enabled != enabled
        self.enabled = enabled
        if not enabled:
            QToolTip.hideText()
        if changed:
            self.changed.emit(enabled)

    def eventFilter(self, watched, event):
        if not self.enabled and event.type() == QEvent.Type.ToolTip:
            QToolTip.hideText()
            event.accept()
            return True
        return False


def get_tooltip_preferences(app=None):
    app = app or QApplication.instance()
    if app is None:
        return None
    preferences = getattr(app, "_forecaster_tooltips", None)
    if preferences is None:
        preferences = TooltipPreferences(app)
        app._forecaster_tooltips = preferences
    return preferences
