"""Non-update settings actions: tooltip visibility and composing support email."""

from PySide6.QtCore import QObject, QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from src.support_mail import (
    ComposeResult, SUPPORT_ADDRESS, compose_with_log, find_support_log,
    support_body, support_mailto,
)
from src.ui.help_support import set_tip
from src.ui.tooltip_preferences import get_tooltip_preferences
from src.version import APP_VERSION


class ApplicationSettings(QObject):
    def __init__(self, window, menu):
        super().__init__(window)
        self.window = window
        self.preferences = get_tooltip_preferences()
        menu.addSeparator()
        self.tooltip_action = menu.addAction("Показывать подсказки")
        self.tooltip_action.setCheckable(True)
        self.tooltip_action.setChecked(self.preferences.enabled)
        set_tip(self.tooltip_action, "Включить / отключить всплывающие подсказки и названия серий при наведении. Справка F1 остаётся доступной.")
        self.tooltip_action.toggled.connect(self.preferences.set_enabled)
        self.preferences.changed.connect(self._sync_tooltips)
        menu.addSeparator()
        self.support_action = menu.addAction("Связаться с поддержкой…")
        set_tip(self.support_action, f"Открыть письмо на {SUPPORT_ADDRESS} в почтовом клиенте. Отправку подтверждаете вы.")
        self.support_action.triggered.connect(self.contact_support)

    @Slot(bool)
    def _sync_tooltips(self, enabled):
        blocked = self.tooltip_action.blockSignals(True)
        try:
            self.tooltip_action.setChecked(enabled)
        finally:
            self.tooltip_action.blockSignals(blocked)

    @Slot()
    def contact_support(self):
        body = support_body(APP_VERSION)
        log = find_support_log()
        if log:
            reply = QMessageBox.question(
                self.window, "Связаться с поддержкой",
                f"Открыть письмо на {SUPPORT_ADDRESS} и прикрепить журнал?\n\n"
                f"{log}\n\n"
                "Журнал может содержать локальные пути и сведения об ошибках.\n"
                "Да — прикрепить журнал; Нет — письмо без журнала; Отмена — не открывать письмо.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            if reply == QMessageBox.StandardButton.Yes:
                result = compose_with_log(body, log, int(self.window.winId()))
                if result in (ComposeResult.COMPLETED, ComposeResult.CANCELLED):
                    return
                QMessageBox.information(
                    self.window, "Вложение журнала",
                    "Не удалось автоматически прикрепить журнал через Windows MAPI.\n"
                    "Письмо будет открыто через mailto, но журнал НЕ будет прикреплён.\n\n"
                    f"Прикрепите его вручную при необходимости:\n{log}",
                )
        if not QDesktopServices.openUrl(QUrl(support_mailto(body))):
            QMessageBox.warning(
                self.window, "Не удалось открыть почтовый клиент",
                "Настройте приложение по умолчанию для mailto или создайте письмо вручную:\n"
                f"{SUPPORT_ADDRESS}\nТема: Forecaster",
            )
