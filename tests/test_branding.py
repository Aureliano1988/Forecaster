import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialog

from main import configure_application
from src.version import APP_VERSION, RESOURCE_ROOT


class BrandingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_logo_loads_and_dialogs_inherit_it(self):
        original = self.app.windowIcon()
        self.addCleanup(self.app.setWindowIcon, original)
        configure_application(self.app)
        self.assertFalse(QImage(str(RESOURCE_ROOT / "logo.png")).isNull())
        self.assertFalse(self.app.windowIcon().isNull())
        self.assertEqual(self.app.applicationVersion(), APP_VERSION)
        dialog = QDialog()
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.windowIcon().isNull())
        self.assertEqual(dialog.windowIcon().cacheKey(), self.app.windowIcon().cacheKey())
