"""Application-wide corporate palette, theme preference, and restrained elevation."""

from __future__ import annotations

from weakref import WeakSet

from PySide6.QtCore import QEvent, QObject, QSettings, Qt, Signal
from PySide6.QtGui import QActionGroup, QColor, QPalette
from PySide6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QGroupBox

ACCENT = "#00AD87"
COLORS = {
    "light": {
        "window": "#edf0f2", "surface": "#ffffff", "input": "#f7f9fa",
        "text": "#202529", "muted": "#5d6870", "border": "#cbd2d6",
        "button": "#ffffff", "button_low": "#e5e9ec", "hover": "#e0f4ee",
        "plot": "#ffffff", "figure": "#f4f6f7", "grid": "#d5dce0",
        "disabled": "#899299", "shadow": "#aab4ba",
    },
    "dark": {
        "window": "#191c1f", "surface": "#272c30", "input": "#202428",
        "text": "#edf2f3", "muted": "#b3bdc3", "border": "#454d53",
        "button": "#3b4349", "button_low": "#2c3237", "hover": "#344c46",
        "plot": "#30363b", "figure": "#272c30", "grid": "#586168",
        "disabled": "#7c878e", "shadow": "#101214",
    },
}


def resolve_theme(mode: str, scheme: Qt.ColorScheme) -> str:
    if mode in ("light", "dark"):
        return mode
    return "dark" if scheme == Qt.ColorScheme.Dark else "light"


def stylesheet(c: dict) -> str:
    return f"""
        QWidget {{ color: {c['text']}; font-family: "Segoe UI"; font-size: 9pt; }}
        QMainWindow, QDialog, QMessageBox {{ background: {c['window']}; }}
        QWidget[panel="true"], QFrame[card="true"], QGroupBox {{
            background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 9px;
        }}
        QGroupBox {{ margin-top: 12px; padding: 10px 7px 7px 7px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 5px; color: {c['muted']}; }}
        QLabel {{ background: transparent; border: none; }}
        QLabel[muted="true"] {{ color: {c['muted']}; }}
        QLabel[metric="true"] {{ font-size: 17px; font-weight: 600; color: {ACCENT}; }}
        QPushButton {{
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {c['button']},stop:1 {c['button_low']});
            border: 1px solid {c['border']}; border-bottom: 3px solid {c['shadow']};
            border-radius: 6px; padding: 4px 8px; min-height: 17px;
        }}
        QPushButton:hover {{ border-color: {ACCENT}; background: {c['hover']}; }}
        QPushButton:pressed {{ border-bottom-width: 1px; padding-top: 6px; }}
        QPushButton:checked {{ background: {c['hover']}; border-color: {ACCENT}; }}
        QPushButton[role="primary"] {{
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #14bd96,stop:1 {ACCENT});
            color: #062c22; font-weight: 600; border-color: #008b6c; border-bottom-color: #006b53;
        }}
        QPushButton:disabled, QToolButton:disabled {{ color: {c['disabled']}; border-color: {c['border']}; }}
        QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox,
        QAbstractItemView {{
            background: {c['input']}; color: {c['text']}; border: 1px solid {c['border']};
            border-radius: 5px; padding: 3px; selection-background-color: {ACCENT};
            selection-color: #062c22;
        }}
        QLineEdit:focus, QTextEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{
            border-color: {ACCENT};
        }}
        QAbstractItemView::item {{ padding: 3px; }}
        QAbstractItemView::item:selected {{ background: {ACCENT}; color: #062c22; }}
        QHeaderView::section {{ background: {c['surface']}; color: {c['muted']};
            border: 1px solid {c['border']}; padding: 5px; }}
        QMenuBar, QMenu, QToolBar, QStatusBar {{ background: {c['surface']}; color: {c['text']}; }}
        QMenuBar {{ border-bottom: 1px solid {c['border']}; }}
        QMenuBar::item, QMenu::item {{ padding: 5px 12px; background: transparent; }}
        QMenuBar::item:selected, QMenu::item:selected {{ background: {c['hover']}; color: {c['text']}; }}
        QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 8px; }}
        QToolButton {{ border: 1px solid transparent; border-radius: 4px; padding: 3px; }}
        QToolButton:hover, QToolButton:checked {{ background: {c['hover']}; border-color: {c['border']}; }}
        QTabWidget::pane {{ border: 1px solid {c['border']}; background: {c['surface']}; border-radius: 6px; }}
        QTabBar::tab {{ background: {c['button_low']}; border: 1px solid {c['border']}; padding: 6px 12px; }}
        QTabBar::tab:selected {{ background: {c['surface']}; border-bottom: 2px solid {ACCENT}; }}
        QScrollArea {{ background: transparent; border: none; }}
        QSplitter::handle {{ background: {c['window']}; width: 7px; height: 7px; }}
        QScrollBar:vertical {{ background: {c['window']}; width: 11px; margin: 0; }}
        QScrollBar::handle:vertical {{ background: {c['border']}; border-radius: 5px; min-height: 24px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QToolTip {{ background: {c['surface']}; color: {c['text']}; border: 1px solid {ACCENT}; padding: 5px; }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: 5px; background: {c['input']}; text-align: center; }}
        QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
    """


class ThemeManager(QObject):
    changed = Signal(str)

    def __init__(self, app: QApplication, settings=None):
        super().__init__(app)
        self.app = app
        self.settings = settings if settings is not None else QSettings("Forecaster", "Displacement Forecaster")
        self.mode = str(self.settings.value("appearance/theme", "system"))
        if self.mode not in ("light", "dark", "system"):
            self.mode = "system"
        self.canvases = WeakSet()
        self.app.setStyle("Fusion")
        self.app.styleHints().colorSchemeChanged.connect(self._system_changed)
        self.app.installEventFilter(self)
        self.apply()

    @property
    def effective(self):
        return resolve_theme(self.mode, self.app.styleHints().colorScheme())

    @property
    def colors(self):
        return COLORS[self.effective]

    def set_mode(self, mode, *, persist=True):
        if mode not in ("light", "dark", "system"):
            raise ValueError(f"Unknown theme: {mode}")
        self.mode = mode
        if persist:
            self.settings.setValue("appearance/theme", mode)
            self.settings.sync()
        self.apply()

    def _system_changed(self, _scheme):
        if self.mode == "system":
            self.apply()

    def apply(self):
        c = self.colors
        palette = QPalette()
        roles = {
            QPalette.Window: c["window"], QPalette.WindowText: c["text"],
            QPalette.Base: c["input"], QPalette.AlternateBase: c["surface"],
            QPalette.Text: c["text"], QPalette.Button: c["button_low"],
            QPalette.ButtonText: c["text"], QPalette.ToolTipBase: c["surface"],
            QPalette.ToolTipText: c["text"], QPalette.Highlight: ACCENT,
            QPalette.HighlightedText: "#062c22", QPalette.Link: ACCENT,
            QPalette.Light: c["button"], QPalette.Mid: c["border"],
            QPalette.Dark: c["shadow"], QPalette.PlaceholderText: c["muted"],
        }
        for role, value in roles.items():
            palette.setColor(role, QColor(value))
        for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
            palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["disabled"]))
        self.app.setPalette(palette)
        self.app.setStyleSheet(stylesheet(c))
        for widget in self.app.allWidgets():
            self._elevate(widget)
        for canvas in list(self.canvases):
            try:
                canvas.draw_idle()
            except RuntimeError:
                self.canvases.discard(canvas)  # A Qt parent may already have destroyed it.
        self.changed.emit(self.mode)

    def add_menu(self, settings_menu):
        menu = settings_menu.addMenu("Тема")
        group = QActionGroup(menu)
        group.setExclusive(True)
        actions = {}
        for mode, title in (("light", "Светлая"), ("dark", "Тёмная"), ("system", "Системная")):
            action = menu.addAction(title)
            action.setCheckable(True)
            group.addAction(action)
            action.setChecked(mode == self.mode)
            action.triggered.connect(lambda checked, value=mode: self.set_mode(value))
            actions[mode] = action

        def sync(mode):
            actions[mode].setChecked(True)
        self.changed.connect(sync)
        menu.destroyed.connect(lambda: self.changed.disconnect(sync))
        return menu

    def _elevate(self, widget):
        if not (isinstance(widget, QGroupBox) or widget.property("card")):
            return
        effect = widget.graphicsEffect()
        if effect is None:
            effect = QGraphicsDropShadowEffect(widget)
            effect.setBlurRadius(14)
            effect.setOffset(0, 3)
            widget.setGraphicsEffect(effect)
        if isinstance(effect, QGraphicsDropShadowEffect):
            effect.setColor(QColor(0, 0, 0, 90 if self.effective == "dark" else 32))

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Polish:
            self._elevate(watched)
        return False


def get_theme_manager(app=None) -> ThemeManager | None:
    app = app or QApplication.instance()
    if app is None:
        return None
    manager = getattr(app, "_forecaster_theme", None)
    if manager is None:
        manager = ThemeManager(app)
        app._forecaster_theme = manager
    return manager
