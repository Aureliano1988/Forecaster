import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QMessageBox, QTextEdit

from main import parse_arguments
from src.data.models import ForecastScenario, WellAnalysisScenario
from src.export.exporter import load_fcst_file
from src.ui.main_window import MainWindow
from src.ui.update_controller import UpdateDialog
from src.updating import DEFAULT_UPDATE_ROOT, Release


class UpdateUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)
        cls.settings_dir = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.settings_dir.cleanup()

    def setUp(self):
        # The explicit organization/application constructor uses native settings,
        # irrespective of setDefaultFormat. Never read or modify user preferences.
        settings = QSettings(str(Path(self.settings_dir.name) / "updates.ini"), QSettings.Format.IniFormat)
        settings.clear()
        settings_patch = patch("src.ui.update_controller.QSettings", return_value=settings)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)
        environment_patch = patch.dict(os.environ, {"FORECASTER_UPDATE_ROOT": ""})
        environment_patch.start()
        self.addCleanup(environment_patch.stop)
        self.window = MainWindow()
        self.updater = self.window._updater
        self.updater.startup.stop()
        self.updater.timer.stop()

    def tearDown(self):
        self.updater.stop()
        self.window._saved_project_snapshot = self.window._project_snapshot()
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def dirty(self):
        self.window._scenarios = [ForecastScenario(name="Тест")]

    def test_settings_defaults_and_timer(self):
        self.assertEqual(self.updater.root, DEFAULT_UPDATE_ROOT)
        self.assertEqual(self.updater.timer.interval(), 3600000)

    def test_button_color_and_notes_plaintext(self):
        release = Release("1.0.1", Path("."), "f" * 64, 1, "<b>Not markup</b>")
        self.updater._set_release(release)
        self.assertIn("#00AD87", self.updater.button.styleSheet())
        dialog = UpdateDialog(release)
        self.assertEqual(dialog.findChild(QTextEdit).toPlainText(), release.notes)
        self.assertFalse(dialog.findChildren(QCheckBox))
        self.assertTrue(any("Приложение обновлено" in label.text() for label in dialog.findChildren(QLabel)))
        self.updater._set_release(None)
        self.assertEqual(self.updater.button.styleSheet(), "")

    def test_unchanged_project_never_prompts(self):
        with patch.object(QMessageBox, "question") as question:
            self.assertTrue(self.window._confirm_save_changes())
            question.assert_not_called()

    def test_update_dialog_has_no_project_reopening_option(self):
        release = Release("1.0.2", Path("."), "a" * 64, 1, "Changes")
        dialog = UpdateDialog(release)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.findChildren(QCheckBox), [])
        self.assertFalse(hasattr(dialog, "restart"))
        self.assertTrue(any("Автоматический запуск и открытие проекта отключены" in label.text()
                            for label in dialog.findChildren(QLabel)))

    def test_save_discard_cancel(self):
        self.dirty()
        for button, result in ((QMessageBox.Cancel, False), (QMessageBox.Discard, True)):
            with patch.object(QMessageBox, "question", return_value=button):
                self.assertEqual(self.window._confirm_save_changes(), result)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Save), \
                patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=("", "")):
            self.assertFalse(self.window._confirm_save_changes())

    def test_failed_save_cancels_close(self):
        self.dirty()
        self.window._current_save_path = "test.fcst"
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Save), \
                patch.object(self.window, "_do_save", return_value=False):
            event = QCloseEvent()
            self.window.closeEvent(event)
            self.assertFalse(event.isAccepted())
            self.assertFalse(self.updater._stopped)

    def test_saved_snapshot_and_changed_fields(self):
        self.dirty()
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "Проект с пробелами.fcst")
            self.assertTrue(self.window._do_save(path))
            baseline = self.window._saved_project_snapshot
            self.assertEqual(self.window._project_snapshot(), baseline)
            self.window._stoiip = 42
            self.assertNotEqual(self.window._project_snapshot(), baseline)
            self.window._stoiip = 0
            self.window._scenarios[0].name = "Другой"
            self.assertNotEqual(self.window._project_snapshot(), baseline)
            self.window._scenarios[0].name = "Тест"
            self.window._well_analysis_scenarios = [WellAnalysisScenario(name="Анализ")]
            self.assertNotEqual(self.window._project_snapshot(), baseline)
            data = json.loads(Path(path).read_text("utf-8"))
            self.assertEqual(data["version"], "2.0")
            self.assertIn("created", data)
            self.assertEqual(load_fcst_file(path)["scenarios"][0].name, "Тест")

    def test_successful_guard_save_records_path(self):
        self.dirty()
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "new.fcst")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Save), \
                    patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(path, "")):
                self.assertTrue(self.window._confirm_save_changes())
            self.assertEqual(self.window._current_save_path, path)
            with patch.object(QMessageBox, "question") as question:
                self.assertTrue(self.window._confirm_save_changes())
                question.assert_not_called()

    def test_cli_and_project_reopen(self):
        self.dirty()
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "Проект.fcst")
            self.assertTrue(self.window._do_save(path))
            self.window._on_close_project()
            self.assertEqual(self.window._current_save_path, "")
            self.window._open_project(parse_arguments(["--project", path]).project)
            self.assertEqual(self.window._current_save_path, path)
            self.assertEqual(self.window._project_snapshot(), self.window._saved_project_snapshot)

    def test_approved_update_writes_commit_without_second_prompt(self):
        self.dirty()
        with tempfile.TemporaryDirectory() as temporary:
            self.window._update_staging = Path(temporary)
            with patch.object(QMessageBox, "question") as question:
                event = QCloseEvent()
                self.window.closeEvent(event)
                self.assertTrue(event.isAccepted())
                question.assert_not_called()
            self.assertTrue((Path(temporary) / "commit").exists())
            self.window._update_staging = None

    def test_cancelled_update_does_not_launch_helper(self):
        self.dirty()
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary) / "staging"
            stage.mkdir()
            with patch.object(self.window, "_confirm_save_changes", return_value=False), \
                    patch("src.ui.update_controller.subprocess.Popen") as launch:
                self.updater._begin_shutdown(stage)
                launch.assert_not_called()
            self.assertFalse(stage.exists())

    def test_approved_handoff_has_completion_message_not_relaunch_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            with patch.object(self.window, "_confirm_save_changes", return_value=True), \
                    patch("src.ui.update_controller.subprocess.Popen") as launch:
                self.updater._begin_shutdown(stage)
                launch.assert_called_once()
            request = json.loads((stage / "handoff.json").read_text("utf-8"))
            self.assertEqual(request["pid"], os.getpid())
            self.assertNotIn("restart", request)
            self.assertNotIn("project", request)
            self.assertIn("Приложение обновлено", request["success_message"])
            self.updater._helper = None
            self.updater._progress.close()
            self.updater._progress = None

    def test_background_check_does_not_block_gui_or_duplicate(self):
        waiting = threading.Event()
        self.addCleanup(waiting.set)
        release = Release("1.0.1", Path("."), "a" * 64, 1, "Notes")
        def slow_discover(*args):
            waiting.wait(5)
            return release
        with patch("src.ui.update_controller.discover", side_effect=slow_discover) as search:
            start = time.monotonic()
            self.updater.check()
            self.updater.check()
            self.assertLess(time.monotonic() - start, 0.5)
            self.app.processEvents()
            self.assertTrue(self.updater._busy)
            waiting.set()
            deadline = time.monotonic() + 5
            while self.updater._busy and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertFalse(self.updater._busy)
            self.assertEqual(search.call_count, 1)
            self.assertEqual(self.updater.release, release)

    def test_stale_check_does_not_update_button(self):
        old = Release("9.0.0", Path("."), "a" * 64, 1, "")
        self.updater._generation = 1
        self.updater._results.put(("check", 0, old, None))
        with patch.object(self.updater, "check") as check:
            self.updater._drain()
            check.assert_called_once()
        self.assertIsNone(self.updater.release)

    def test_share_failure_keeps_available_indicator(self):
        release = Release("1.0.1", Path("."), "a" * 64, 1, "")
        self.updater._set_release(release)
        self.updater._results.put(("check", 0, None, "Share unavailable"))
        self.updater._drain()
        self.assertEqual(self.updater.release, release)
        self.assertIn("#00AD87", self.updater.button.styleSheet())
