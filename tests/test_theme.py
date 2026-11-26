import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib import colors as mcolors
from matplotlib.figure import Figure
from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QGroupBox, QMenu

from src.ui.theme import ACCENT, COLORS, get_theme_manager, resolve_theme
from src.ui.themed_plot import FigureCanvasQTAgg, NavigationToolbar2QT


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.manager = get_theme_manager(cls.app)

    def setUp(self):
        self.original_mode = self.manager.mode
        self.original_settings = self.manager.settings
        self.temporary = tempfile.TemporaryDirectory()
        self.manager.settings = QSettings(
            str(Path(self.temporary.name) / "appearance.ini"), QSettings.Format.IniFormat,
        )

    def tearDown(self):
        self.manager.set_mode(self.original_mode, persist=False)
        self.manager.settings = self.original_settings
        self.app.processEvents()
        self.temporary.cleanup()

    def canvas(self):
        figure = Figure()
        canvas = FigureCanvasQTAgg(figure)
        self.addCleanup(canvas.deleteLater)
        return figure, canvas

    def test_system_resolution_and_live_system_signal(self):
        self.assertEqual(resolve_theme("system", Qt.ColorScheme.Dark), "dark")
        self.assertEqual(resolve_theme("system", Qt.ColorScheme.Light), "light")
        self.assertEqual(resolve_theme("light", Qt.ColorScheme.Dark), "light")
        self.manager.set_mode("system", persist=False)
        with patch.object(self.manager, "apply") as apply:
            self.manager._system_changed(Qt.ColorScheme.Dark)
            apply.assert_called_once()
        self.manager.set_mode("dark", persist=False)
        with patch.object(self.manager, "apply") as apply:
            self.manager._system_changed(Qt.ColorScheme.Light)
            apply.assert_not_called()

    def test_preference_persists_and_palette_matches(self):
        for mode in ("dark", "light", "system"):
            self.manager.set_mode(mode)
            self.assertEqual(self.manager.settings.value("appearance/theme"), mode)
            c = self.manager.colors
            self.assertEqual(self.app.palette().color(QPalette.Window).name(), c["window"])
            self.assertEqual(self.app.palette().color(QPalette.Highlight).name(), ACCENT.lower())

    def test_menu_selection_applies_immediately_and_is_exclusive(self):
        root = QMenu()
        menu = self.manager.add_menu(root)
        self.addCleanup(root.deleteLater)
        actions = menu.actions()
        actions[1].trigger()
        self.assertEqual(self.manager.mode, "dark")
        self.assertEqual([action.isChecked() for action in actions], [False, True, False])
        actions[0].trigger()
        self.assertEqual(self.manager.mode, "light")
        self.assertEqual(self.manager.settings.value("appearance/theme"), "light")

    def test_dark_new_and_cleared_axes_and_live_switch(self):
        self.manager.set_mode("dark", persist=False)
        figure, canvas = self.canvas()
        ax = figure.add_subplot()
        ax.plot([0, 1], [2, 3], color="red", label="Oil")
        neutral, = ax.plot([0, 1], [1, 2], color="#222222", label="P50")
        ax.set_title("Monthly production")
        ax.set_xlabel("Month")
        ax.legend()
        ax.twinx().set_ylabel("Wells")
        canvas.draw()
        for axis in figure.axes:
            self.assertEqual(mcolors.to_hex(axis.get_facecolor()), COLORS["dark"]["plot"])
        self.assertEqual(mcolors.to_hex(ax.title.get_color()), COLORS["dark"]["text"])
        self.assertEqual(ax.lines[0].get_color(), "red")
        self.assertEqual(neutral.get_color(), COLORS["dark"]["text"])
        self.assertEqual(mcolors.to_hex(ax.get_legend().get_frame().get_facecolor()), COLORS["dark"]["surface"])
        self.manager.set_mode("light", persist=False)
        canvas.draw()
        self.assertEqual(mcolors.to_hex(ax.get_facecolor()), COLORS["light"]["plot"])
        self.assertEqual(mcolors.to_hex(ax.title.get_color()), COLORS["light"]["text"])
        figure.clear()
        figure.add_subplot().set_title("New axes")
        self.manager.set_mode("dark", persist=False)
        canvas.draw()
        self.assertEqual(mcolors.to_hex(figure.axes[0].get_facecolor()), COLORS["dark"]["plot"])

    def test_dark_export_and_tooltip_surfaces(self):
        self.manager.set_mode("dark", persist=False)
        figure, canvas = self.canvas()
        ax = figure.add_subplot()
        label = ax.annotate("Series", (0.5, 0.5), bbox={"facecolor": "wheat"})
        ax.set_title("Dark export")
        stream = io.BytesIO()
        figure.savefig(stream, format="png")
        image = Image.open(stream).convert("RGB")
        expected = tuple(round(value * 255) for value in mcolors.to_rgb(COLORS["dark"]["figure"]))
        self.assertEqual(image.getpixel((0, 0)), expected)
        self.assertEqual(mcolors.to_hex(label.get_bbox_patch().get_facecolor()), COLORS["dark"]["surface"])

    def test_panel_elevation_and_toolbar_survive_theme_switch(self):
        box = QGroupBox("Parameters")
        self.addCleanup(box.deleteLater)
        box.ensurePolished()
        self.assertIsNotNone(box.graphicsEffect())
        figure, canvas = self.canvas()
        toolbar = NavigationToolbar2QT(canvas, None)
        self.addCleanup(toolbar.deleteLater)
        for mode in ("dark", "light"):
            self.manager.set_mode(mode, persist=False)
            self.app.processEvents()
            self.assertTrue(all(not action.icon().isNull() for action in toolbar._actions.values() if action.iconText()))
