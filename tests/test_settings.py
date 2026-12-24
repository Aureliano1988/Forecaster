import ctypes
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QPoint, QSettings
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from src.support_mail import (
    ComposeResult, MAPI_DIALOG, MAPI_FORCE_UNICODE, MapiMessageW,
    SUPPORT_ADDRESS, compose_with_log, find_support_log, support_body, support_mailto,
)
from src.ui.hover_tooltip import install_hover_tooltip
from src.ui.help_support import show_help
from src.ui.main_window import MainWindow
from src.ui.themed_plot import FigureCanvasQTAgg
from src.ui.tooltip_preferences import TooltipPreferences, get_tooltip_preferences


class SupportMailTests(unittest.TestCase):
    def test_mailto_fields_are_exact_and_unicode_body_is_encoded_once(self):
        body = support_body("1.0.3")
        url = support_mailto(body)
        parsed = urlsplit(url)
        self.assertEqual(parsed.scheme, "mailto")
        self.assertEqual(parsed.path, "support@advantage-en.com")
        fields = parse_qs(parsed.query)
        self.assertEqual(fields["subject"], ["Forecaster"])
        self.assertEqual(fields["body"], [body])
        self.assertIn("опишите проблему", body)
        self.assertIn("1.0.3", body)
        self.assertNotIn("attach", fields)
        self.assertIn("%0D%0A", url)
        self.assertTrue(url.isascii())

    def test_log_discovery_is_limited_to_existing_nonempty_app_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertIsNone(find_support_log(root))
            (root / "Forecaster").mkdir()
            (root / "Forecaster/project.fcst").write_text("never attach")
            log = root / "Forecaster/update.log"
            log.touch()
            self.assertIsNone(find_support_log(root))
            log.write_text("update completed", encoding="utf-8")
            self.assertEqual(find_support_log(root), log.absolute())

    def test_mapi_uses_review_dialog_and_correct_recipient_subject_attachment(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "Журнал обновления.log"
            log.write_text("test", encoding="utf-8")
            body = support_body("1.0.3")

            def inspect_call(session, parent, message_ptr, flags, reserved):
                message = ctypes.cast(message_ptr, ctypes.POINTER(MapiMessageW)).contents
                self.assertEqual(session, 0)
                self.assertEqual(parent, 1234)
                self.assertEqual(reserved, 0)
                self.assertTrue(flags & MAPI_DIALOG, "must never send silently")
                self.assertTrue(flags & MAPI_FORCE_UNICODE)
                self.assertEqual(message.lpszSubject, "Forecaster")
                self.assertEqual(message.lpszNoteText, body)
                self.assertEqual(message.nRecipCount, 1)
                self.assertEqual(message.lpRecips[0].lpszAddress, "SMTP:" + SUPPORT_ADDRESS)
                self.assertEqual(message.lpRecips[0].ulRecipClass, 1)
                self.assertEqual(message.nFileCount, 1)
                self.assertEqual(message.lpFiles[0].lpszPathName, str(log.absolute()))
                self.assertEqual(message.lpFiles[0].lpszFileName, log.name)
                self.assertEqual(message.lpFiles[0].nPosition, 0xFFFFFFFF)
                return 0

            with patch("src.support_mail._mapi_send", return_value=inspect_call):
                self.assertEqual(compose_with_log(body, log, 1234), ComposeResult.COMPLETED)

    def test_mapi_cancellation_is_not_a_failure_and_unsupported_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "update.log"
            log.write_text("test")
            with patch("src.support_mail._mapi_send", return_value=lambda *args: 1):
                self.assertEqual(compose_with_log("body", log), ComposeResult.CANCELLED)
            for code in (2, 3, 26, 27):
                with self.subTest(code=code), patch("src.support_mail._mapi_send", return_value=lambda *args: code):
                    self.assertEqual(compose_with_log("body", log), ComposeResult.UNAVAILABLE)
            with patch("src.support_mail._mapi_send", side_effect=OSError("no provider")):
                self.assertEqual(compose_with_log("body", log), ComposeResult.UNAVAILABLE)

    def test_missing_attachment_never_calls_native_mail_client(self):
        with patch("src.support_mail._mapi_send") as send:
            self.assertEqual(compose_with_log("body", Path("missing-support-log.file")), ComposeResult.UNAVAILABLE)
            send.assert_not_called()

    def test_mapi_structures_use_windows_field_and_pointer_sizes(self):
        self.assertEqual(ctypes.sizeof(MapiMessageW._fields_[0][1]), 4)
        self.assertEqual(ctypes.sizeof(MapiMessageW), 96 if ctypes.sizeof(ctypes.c_void_p) == 8 else 48)


class SettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.preferences = get_tooltip_preferences()
        self.original_enabled = self.preferences.enabled
        self.original_settings = self.preferences.settings
        self.preferences.settings = QSettings(
            str(Path(self.temporary.name) / "preferences.ini"), QSettings.Format.IniFormat,
        )
        self.preferences.set_enabled(True, persist=False)
        self.main = None

    def tearDown(self):
        if self.main:
            self.main._updater.stop()
            self.main.hide()
            self.main.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.preferences.set_enabled(self.original_enabled, persist=False)
        self.preferences.settings = self.original_settings
        self.temporary.cleanup()

    def window(self):
        self.main = MainWindow()
        self.main._updater.stop()
        return self.main

    def test_default_and_persisted_false_are_read_as_booleans(self):
        settings = self.preferences.settings
        fresh = TooltipPreferences(self.app, settings)
        try:
            self.assertTrue(fresh.enabled)
            fresh.set_enabled(False)
            self.assertFalse(settings.value("ui/tooltips_enabled", type=bool))
            reloaded = TooltipPreferences(self.app, settings)
            try:
                self.assertIs(reloaded.enabled, False)
            finally:
                self.app.removeEventFilter(reloaded)
                reloaded.deleteLater()
        finally:
            self.app.removeEventFilter(fresh)
            fresh.deleteLater()

    def test_toggle_suppresses_events_without_removing_help_text(self):
        class Probe(QPushButton):
            count = 0

            def event(self, event):
                if event.type() == QEvent.Type.ToolTip:
                    self.count += 1
                    return True
                return super().event(event)

        button = Probe("Control")
        button.setToolTip("Explanation")
        button.setAccessibleDescription("Description")
        try:
            self.app.sendEvent(button, QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1)))
            self.assertEqual(button.count, 1)
            self.preferences.set_enabled(False, persist=False)
            self.app.sendEvent(button, QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1)))
            self.assertEqual(button.count, 1)
            self.assertEqual(button.toolTip(), "Explanation")
            self.assertEqual(button.accessibleDescription(), "Description")
            later = Probe("Created while disabled")
            try:
                self.app.sendEvent(later, QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1)))
                self.assertEqual(later.count, 0)
            finally:
                later.deleteLater()
            self.preferences.set_enabled(True, persist=False)
            self.app.sendEvent(button, QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1)))
            self.assertEqual(button.count, 2)
        finally:
            button.deleteLater()

    def test_plot_hover_is_hidden_immediately_and_can_be_reenabled(self):
        figure = Figure()
        canvas = FigureCanvasQTAgg(figure)
        try:
            ax = figure.add_subplot()
            ax.plot([0, 1], [0, 1], label="Production")
            install_hover_tooltip(canvas, figure)
            canvas.draw()
            x, y = ax.transData.transform((0.5, 0.5))
            move = MouseEvent("motion_notify_event", canvas, x, y)
            canvas.callbacks.process("motion_notify_event", move)
            annotation = next(text for text in ax.texts if text.get_text() == "Production")
            self.assertTrue(annotation.get_visible())
            self.preferences.set_enabled(False, persist=False)
            self.assertFalse(annotation.get_visible())
            canvas.callbacks.process("motion_notify_event", move)
            self.assertFalse(annotation.get_visible())
            self.preferences.set_enabled(True, persist=False)
            canvas.callbacks.process("motion_notify_event", move)
            self.assertTrue(annotation.get_visible())
        finally:
            canvas.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.preferences.set_enabled(False, persist=False)  # deleted receiver is disconnected

    def test_settings_action_is_checked_persisted_and_synchronised(self):
        window = self.window()
        action = window._settings_actions.tooltip_action
        self.assertTrue(action.isChecked())
        action.trigger()
        self.assertFalse(self.preferences.enabled)
        self.assertFalse(self.preferences.settings.value("ui/tooltips_enabled", type=bool))
        self.preferences.set_enabled(True, persist=False)
        self.assertTrue(action.isChecked())
        # Synchronising the QAction must not turn persist=False into a disk write.
        self.assertFalse(self.preferences.settings.value("ui/tooltips_enabled", type=bool))

    def test_no_log_opens_default_mailto_with_requested_fields(self):
        window = self.window()
        with patch("src.ui.application_settings.find_support_log", return_value=None), \
                patch("src.ui.application_settings.QDesktopServices.openUrl", return_value=True) as launch, \
                patch.object(QMessageBox, "question") as question:
            window._settings_actions.support_action.trigger()
            question.assert_not_called()
        url = launch.call_args.args[0].toEncoded().data().decode("ascii")
        parsed = urlsplit(url)
        self.assertEqual(parsed.path, SUPPORT_ADDRESS)
        self.assertEqual(parse_qs(parsed.query)["subject"], ["Forecaster"])
        self.assertIn("опишите проблему", parse_qs(parsed.query)["body"][0])

    def test_help_remains_available_while_tooltips_are_disabled(self):
        window = self.window()
        self.preferences.set_enabled(False, persist=False)
        help_window = show_help(window, "settings")
        try:
            self.assertIn("support@advantage-en.com", help_window.browser.toPlainText())
            self.assertTrue(help_window.isVisible())
            self.assertTrue(window.method_panel.btn_build.toolTip())
        finally:
            help_window.close()

    def test_log_consent_and_native_client_cancellation_do_not_open_second_draft(self):
        window = self.window()
        log = Path(self.temporary.name) / "update.log"
        for result in (ComposeResult.COMPLETED, ComposeResult.CANCELLED):
            with self.subTest(result=result), \
                    patch("src.ui.application_settings.find_support_log", return_value=log), \
                    patch.object(QMessageBox, "question", return_value=QMessageBox.Yes), \
                    patch("src.ui.application_settings.compose_with_log", return_value=result) as compose, \
                    patch("src.ui.application_settings.QDesktopServices.openUrl") as launch:
                window._settings_actions.contact_support()
                self.assertEqual(compose.call_args.args[1], log)
                launch.assert_not_called()

    def test_cancel_before_contact_never_opens_client(self):
        window = self.window()
        with patch("src.ui.application_settings.find_support_log", return_value=Path("update.log")), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel), \
                patch("src.ui.application_settings.compose_with_log") as compose, \
                patch("src.ui.application_settings.QDesktopServices.openUrl") as launch:
            window._settings_actions.contact_support()
            compose.assert_not_called()
            launch.assert_not_called()

    def test_declining_log_uses_mailto_without_attachment_attempt(self):
        window = self.window()
        with patch("src.ui.application_settings.find_support_log", return_value=Path("update.log")), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.No), \
                patch("src.ui.application_settings.compose_with_log") as compose, \
                patch("src.ui.application_settings.QDesktopServices.openUrl", return_value=True) as launch:
            window._settings_actions.contact_support()
            compose.assert_not_called()
            launch.assert_called_once()

    def test_unsupported_attachment_warns_and_falls_back_to_mailto(self):
        window = self.window()
        log = Path(self.temporary.name) / "update.log"
        with patch("src.ui.application_settings.find_support_log", return_value=log), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.Yes), \
                patch("src.ui.application_settings.compose_with_log", return_value=ComposeResult.UNAVAILABLE), \
                patch.object(QMessageBox, "information") as information, \
                patch("src.ui.application_settings.QDesktopServices.openUrl", return_value=True) as launch:
            window._settings_actions.contact_support()
            self.assertIn("НЕ будет прикреплён", information.call_args.args[2])
            self.assertIn(str(log), information.call_args.args[2])
            launch.assert_called_once()

    def test_missing_mailto_handler_reports_error(self):
        window = self.window()
        with patch("src.ui.application_settings.find_support_log", return_value=None), \
                patch("src.ui.application_settings.QDesktopServices.openUrl", return_value=False), \
                patch.object(QMessageBox, "warning") as warning:
            window._settings_actions.contact_support()
            self.assertIn(SUPPORT_ADDRESS, warning.call_args.args[2])
