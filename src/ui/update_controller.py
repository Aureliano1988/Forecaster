"""Qt update UI with daemon workers: unavailable network shares never block exit."""

from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import threading
import time

from PySide6.QtCore import QObject, QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog,
    QLabel, QMessageBox, QProgressDialog, QPushButton, QTextEdit, QVBoxLayout,
)

from src.updating import (
    DEFAULT_UPDATE_ROOT, Release, can_self_update, discover, install_directory, stage_update,
)
from src.version import APP_VERSION


class UpdateDialog(QDialog):
    def __init__(self, release: Release, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обновление Forecaster")
        self.resize(600, 430)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Установлено: {APP_VERSION} → Доступно: {release.version}"))
        location = QLabel(f"Установка для текущего пользователя: {install_directory()}\n"
                          "Исходный переносимый EXE и папка выпусков не удаляются.")
        location.setWordWrap(True)
        layout.addWidget(location)
        notes = QTextEdit()
        notes.setReadOnly(True)
        notes.setPlainText(release.notes)
        layout.addWidget(notes)
        completion = QLabel(
            "Автоматический запуск и открытие проекта отключены.\n"
            "После установки появится сообщение «Приложение обновлено».\n"
            "Запустите Forecaster с рабочего стола или из меню «Пуск»."
        )
        completion.setWordWrap(True)
        layout.addWidget(completion)
        buttons = QDialogButtonBox()
        buttons.addButton("Установить", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Отмена", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        from src.ui.help_support import install_help
        install_help(self, "settings")


class UpdateController(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.settings = QSettings("Forecaster", "Displacement Forecaster")
        self.override = os.environ.get("FORECASTER_UPDATE_ROOT") if not can_self_update() else None
        self.root = self.override or str(self.settings.value("updates/folder", DEFAULT_UPDATE_ROOT))
        self.release = None
        self._busy = False
        self._manual = False
        self._pending = False
        self._stopped = False
        self._generation = 0
        self._results = Queue()
        self._progress = None
        self._helper = None
        self._staging = None
        self.button = QPushButton("Обновить")
        self.button.setToolTip(f"Forecaster {APP_VERSION}. Проверить обновления")
        self.button.clicked.connect(lambda: self.check(manual=True))
        window.menuBar().setCornerWidget(self.button, Qt.Corner.TopRightCorner)
        settings_menu = window.menuBar().addMenu("Настройки")
        self.settings_menu = settings_menu
        self._settings_menu_action = settings_menu.menuAction()
        settings_menu.addAction("Папка обновлений…", self.choose_folder)
        from src.ui.theme import get_theme_manager
        self.theme_menu = get_theme_manager().add_menu(settings_menu)
        self.timer = QTimer(self)
        self.timer.setInterval(60 * 60 * 1000)
        self.timer.timeout.connect(self.check)
        self.timer.start()
        self.poll = QTimer(self)
        self.poll.setInterval(100)
        self.poll.timeout.connect(self._drain)
        self.poll.start()
        self.startup = QTimer(self)
        self.startup.setSingleShot(True)
        self.startup.timeout.connect(self.check)
        self.startup.start(2000)

    def stop(self):
        self._stopped = True
        self.timer.stop()
        self.poll.stop()
        self.startup.stop()

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self.window, "Доверенная папка обновлений", self.root)
        if not folder:
            return
        answer = QMessageBox.question(
            self.window, "Папка обновлений",
            "Устанавливайте обновления только из доверенной папки.\n"
            f"Использовать папку?\n{folder}",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.settings.setValue("updates/folder", folder)
        self.settings.sync()
        self.override = None
        self.root = folder
        self._generation += 1
        self._set_release(None)
        self.check(manual=True)

    def _set_release(self, release):
        self.release = release
        self.button.setStyleSheet(
            "QPushButton { background-color: #00AD87; color: #ffffff; padding: 4px 12px; }"
            if release else ""
        )
        self.button.setToolTip(
            f"Доступна версия {release.version}" if release
            else f"Forecaster {APP_VERSION}. Проверить обновления"
        )

    def _work(self, kind, function):
        generation = self._generation
        results = self._results

        def run():
            try:
                results.put((kind, generation, function(), None))
            except Exception as exc:
                results.put((kind, generation, None, str(exc)))
        threading.Thread(target=run, name=f"Forecaster-{kind}", daemon=True).start()

    def check(self, manual=False):
        if self._stopped:
            return
        if self._busy:
            self._pending = self._pending or bool(manual)
            return
        self._busy = True
        self._manual = bool(manual)
        self.button.setEnabled(False)
        root = self.root
        self._work("check", lambda: discover(root, APP_VERSION))

    def _drain(self):
        if self._helper is not None:
            self._wait_ready()
            return
        try:
            kind, generation, result, error = self._results.get_nowait()
        except Empty:
            return
        self._busy = False
        self.button.setEnabled(True)
        if generation != self._generation:
            if kind == "stage" and result:
                shutil.rmtree(result, ignore_errors=True)
            self.check(manual=self._pending)
            self._pending = False
            return
        if kind == "stage":
            cancelled = self._progress.wasCanceled()
            self._progress.close()
            self._progress = None
            if error:
                QMessageBox.warning(self.window, "Обновление", error)
            elif cancelled:
                shutil.rmtree(result, ignore_errors=True)
            else:
                self._begin_shutdown(result)
            return
        manual = self._manual or self._pending
        self._pending = False
        if error:
            self.window.status.showMessage(f"Проверка обновлений недоступна: {error}", 10000)
            self.button.setToolTip(f"Не удалось проверить: {error}")
            if manual:
                QMessageBox.warning(self.window, "Проверка обновлений", error)
            return
        self._set_release(result)
        if manual:
            if result:
                self._offer(result)
            else:
                QMessageBox.information(self.window, "Обновления", f"Установлена актуальная версия {APP_VERSION}")

    def _offer(self, release):
        dialog = UpdateDialog(release, self.window)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if not can_self_update():
            QMessageBox.information(
                self.window, "Режим разработки",
                "Замена EXE доступна только в собранном приложении.\n"
                "Для установки запустите install.cmd из папки выпуска.",
            )
            return
        self._busy = True
        self.button.setEnabled(False)
        self._progress = QProgressDialog("Копирование и проверка обновления…", "Отмена", 0, 0, self.window)
        self._progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._progress.setMinimumDuration(0)
        self._progress.show()
        self._work("stage", lambda: stage_update(release))

    def _begin_shutdown(self, staging: Path):
        try:
            if not self.window._confirm_save_changes("Установка обновления"):
                shutil.rmtree(staging, ignore_errors=True)
                return
            (staging / "handoff.json").write_text(
                json.dumps({
                    "pid": os.getpid(),
                    "success_message": "Приложение обновлено.\n\n"
                                       "Ярлыки рабочего стола и меню «Пуск» обновлены.\n"
                                       "Запустите Forecaster через любой из этих ярлыков.",
                }), encoding="utf-8",
            )
            powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            self._helper = subprocess.Popen(
                [str(powershell), "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass",
                 "-File", str(staging / "update-helper.ps1"), "-Handoff", str(staging / "handoff.json")],
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self._staging = staging
            self._deadline = time.monotonic() + 30
            self._busy = True
            self.button.setEnabled(False)
            self._progress = QProgressDialog(
                f"Подготовка установки в {install_directory()}…", "", 0, 0, self.window,
            )
            self._progress.setCancelButton(None)
            self._progress.setWindowModality(Qt.WindowModality.ApplicationModal)
            self._progress.show()
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            self._busy = False
            self.button.setEnabled(True)
            QMessageBox.warning(self.window, "Обновление", str(exc))

    def _wait_ready(self):
        if (self._staging / "ready").is_file():
            self._progress.close()
            self._progress = None
            self.window._update_staging = self._staging
            if self.window.close():
                QApplication.instance().quit()
            else:
                self.window._update_staging = None
                # No commit marker was written; helper must never replace the EXE.
                self._helper = None
                self._busy = False
                self.button.setEnabled(True)
        elif self._helper.poll() is not None or time.monotonic() >= self._deadline:
            # Only this locally launched helper can be terminated; never kill Forecaster.
            if self._helper.poll() is None:
                self._helper.terminate()
                # Windows TerminateProcess is asynchronous; avoid deleting its script here.
            self._helper = None
            self._busy = False
            self._progress.close()
            self._progress = None
            self.button.setEnabled(True)
            QMessageBox.warning(
                self.window, "Обновление",
                "Не удалось запустить установщик. Приложение не закрыто.\n"
                "Проверьте политику PowerShell и антивирус.",
            )
