"""Opt-in tests against a real release; never use real install/shortcut locations."""

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from src.updating import digest
from src.version import RESOURCE_ROOT


@unittest.skipUnless(sys.platform == "win32" and os.environ.get("FORECASTER_TEST_RELEASE"),
                     "Set FORECASTER_TEST_RELEASE to test a built Windows release")
class WindowsInstallerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="forecaster-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.release = Path(os.environ["FORECASTER_TEST_RELEASE"]).resolve()
        self.install = self.root / "Программа с пробелами"
        self.shortcuts = self.root / "shortcuts"
        self.powershell = str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe")

    def run_installer(self, *extra, release=None):
        return subprocess.run(
            [self.powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str((release or self.release) / "install.ps1"), "-InstallDir", str(self.install),
             "-ShortcutRoot", str(self.shortcuts), *extra],
            capture_output=True, text=True, timeout=90,
        )

    def test_install_reinstall_and_shortcuts(self):
        for _ in range(2):
            result = self.run_installer()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(digest(self.install / "Forecaster.exe"), digest(self.release / "Forecaster.exe"))
            self.assertTrue((self.shortcuts / "Desktop/Forecaster.lnk").exists())
            self.assertTrue((self.shortcuts / "Programs/Forecaster/Forecaster.lnk").exists())
            self.assertFalse(list(self.install.glob("*.bak")))
            self.assertFalse(list(self.install.glob("*.new")))
        # Verify actual shortcut targets, not only the presence of .lnk files.
        shortcut_path = str(self.shortcuts / "Desktop/Forecaster.lnk").replace("'", "''")
        command = (
            "[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false); "
            "$shell = New-Object -ComObject WScript.Shell; "
            f"[Console]::Write($shell.CreateShortcut('{shortcut_path}').TargetPath)"
        )
        result = subprocess.run(
            [self.powershell, "-NoProfile", "-Command", command],
            capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.decode("utf-8")), self.install / "Forecaster.exe")

    def test_rollback_on_shortcut_failure_preserves_old_exe(self):
        self.install.mkdir()
        old = self.install / "Forecaster.exe"
        old.write_bytes(b"previous installation")
        self.shortcuts.write_text("not a directory", encoding="utf-8")
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(old.read_bytes(), b"previous installation")
        self.assertFalse(list(self.install.glob("*.bak")))
        self.assertFalse(list(self.install.glob("*.new")))

    def test_corrupt_source_refused_before_touching_old_install(self):
        release = self.root / "release"
        release.mkdir()
        for name in ("install.ps1", "release.json"):
            shutil.copyfile(self.release / name, release / name)
        (release / "Forecaster.exe").write_bytes(b"corrupt")
        self.install.mkdir()
        old = self.install / "Forecaster.exe"
        old.write_bytes(b"previous installation")
        result = self.run_installer(release=release)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(old.read_bytes(), b"previous installation")

    def test_locked_exe_timeout_does_not_delete_it(self):
        self.assertEqual(self.run_installer("-NoShortcuts").returncode, 0)
        target = self.install / "Forecaster.exe"
        original_hash = digest(target)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(str(target), 0x80000000, 0, None, 3, 0x80, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        try:
            result = self.run_installer("-NoShortcuts", "-LockTimeoutSeconds", "0")
            self.assertNotEqual(result.returncode, 0)
        finally:
            kernel.CloseHandle(handle)
        self.assertEqual(digest(target), original_hash)
        self.assertFalse(list(self.install.glob("*.new")))

    def test_local_helper_waits_for_exit_and_commit_then_installs(self):
        # Override LOCALAPPDATA only for subprocesses. The test copy redirects
        # shell shortcuts too, so the real Desktop and Start menu are untouched.
        local = self.root / "local"
        stage = local / "Forecaster/Updates/update-test"
        stage.mkdir(parents=True)
        for name in ("Forecaster.exe", "release.json"):
            shutil.copyfile(self.release / name, stage / name)
        for name in ("install.ps1", "update-helper.ps1"):
            shutil.copyfile(RESOURCE_ROOT / "scripts" / name, stage / name)
        # Redirect shortcut creation in this test copy only.
        installer = stage / "install.ps1"
        text = installer.read_text()
        text = text.replace('[string]$ShortcutRoot = ""',
                            '[string]$ShortcutRoot = (Join-Path $env:LOCALAPPDATA "shortcuts")')
        text = text.replace('if ($Launch) {', 'if ($Launch) { throw "Updater must never relaunch";')
        installer.write_text(text)
        parent = subprocess.Popen(
            [sys.executable, "-c",
             "import sys,time; from pathlib import Path; p=Path(sys.argv[1]); "
             "deadline=time.monotonic()+30\n"
             "while not p.exists() and time.monotonic()<deadline: time.sleep(.05)",
             str(stage / "exit-parent")],
        )
        self.addCleanup(lambda: parent.poll() is None and parent.terminate())
        (stage / "handoff.json").write_text(
            # Legacy requests must not accidentally re-enable relaunch.
            json.dumps({"pid": parent.pid, "restart": True, "project": "should-not-open.fcst",
                        "success_message": "Приложение обновлено."}), encoding="utf-8",
        )
        helper = subprocess.Popen(
            [self.powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(stage / "update-helper.ps1"), "-Handoff", str(stage / "handoff.json"), "-NoErrorDialog"],
            env=dict(os.environ, LOCALAPPDATA=str(local)),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.addCleanup(lambda: helper.poll() is None and helper.terminate())
        deadline = time.monotonic() + 20
        while not (stage / "ready").exists() and time.monotonic() < deadline:
            if helper.poll() is not None:
                self.fail(str(helper.communicate()))
            time.sleep(0.05)
        self.assertTrue((stage / "ready").exists())
        target = local / "Programs/Forecaster/Forecaster.exe"
        self.assertFalse(target.exists())
        (stage / "commit").write_text("approved")
        time.sleep(0.2)
        self.assertFalse(target.exists(), "must wait for parent process exit")
        (stage / "exit-parent").write_text("exit")
        parent.wait(timeout=10)
        # Inspect and dismiss only this test helper's real Windows success popup.
        user = ctypes.WinDLL("user32", use_last_error=True)
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        user.EnumChildWindows.argtypes = [wintypes.HWND, callback_type, wintypes.LPARAM]
        user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        popup_text = []

        @callback_type
        def child_callback(hwnd, _):
            text = ctypes.create_unicode_buffer(2048)
            user.GetWindowTextW(hwnd, text, len(text))
            popup_text.append(text.value)
            return True

        @callback_type
        def window_callback(hwnd, _):
            pid = wintypes.DWORD()
            user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == helper.pid:
                title = ctypes.create_unicode_buffer(256)
                user.GetWindowTextW(hwnd, title, len(title))
                if title.value == "Forecaster":
                    user.EnumChildWindows(hwnd, child_callback, 0)
                    user.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE on our helper's popup only.
            return True

        deadline = time.monotonic() + 60
        while helper.poll() is None and time.monotonic() < deadline:
            user.EnumWindows(window_callback, 0)
            time.sleep(0.05)
        if helper.poll() is None:
            log = local / "Forecaster/update.log"
            self.fail(f"Helper did not exit; popup text={popup_text!r}; log="
                      f"{log.read_text('utf-8-sig') if log.exists() else 'not created'}")
        output, error = helper.communicate(timeout=60)
        self.assertEqual(helper.returncode, 0, repr((output, error)))
        self.assertIn("Приложение обновлено.", "\n".join(popup_text))
        self.assertTrue(target.exists(), (local / "Forecaster/update.log").read_text("utf-8-sig"))
        self.assertEqual(digest(target), digest(self.release / "Forecaster.exe"))
        self.assertFalse(stage.exists())
        self.assertTrue((local / "shortcuts/Desktop/Forecaster.lnk").exists())
        self.assertTrue((local / "shortcuts/Programs/Forecaster/Forecaster.lnk").exists())
        self.assertIn("Приложение обновлено.", (local / "Forecaster/update.log").read_text("utf-8-sig"))

    def test_packaged_app_opens_saved_project_and_closes_cleanly(self):
        from src.data.models import ForecastScenario
        from src.export.exporter import save_fcst_file
        project = self.root / "Проект с пробелами.fcst"
        save_fcst_file(project, [ForecastScenario(name="Тест")], project_name="RELEASE_SMOKE_TEST")
        environment = dict(os.environ)
        environment.pop("QT_QPA_PLATFORM", None)
        process = subprocess.Popen([str(self.release / "Forecaster.exe"), "--project", str(project)],
                                   env=environment)
        user = ctypes.WinDLL("user32", use_last_error=True)
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        matches = []

        @callback_type
        def callback(hwnd, _):
            title = ctypes.create_unicode_buffer(1024)
            user.GetWindowTextW(hwnd, title, len(title))
            if "RELEASE_SMOKE_TEST" in title.value:
                matches.append(hwnd)
            return True

        try:
            deadline = time.monotonic() + 45
            while not matches and process.poll() is None and time.monotonic() < deadline:
                user.EnumWindows(callback, 0)
                time.sleep(0.1)
            self.assertTrue(matches, "Packaged app failed to open the named project")
            for hwnd in matches:
                user.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE, normal save-safe close.
            self.assertEqual(process.wait(timeout=30), 0)
        finally:
            if process.poll() is None:
                # Terminate only our test EXE's process tree if the smoke test fails.
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)

    def test_helper_without_shutdown_commit_never_installs(self):
        local = self.root / "local"
        stage = local / "Forecaster/Updates/update-cancel"
        stage.mkdir(parents=True)
        shutil.copyfile(RESOURCE_ROOT / "scripts/update-helper.ps1", stage / "update-helper.ps1")
        (stage / "handoff.json").write_text(
            json.dumps({"pid": os.getpid(), "restart": False, "project": ""}), encoding="utf-8",
        )
        result = subprocess.run(
            [self.powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(stage / "update-helper.ps1"), "-Handoff", str(stage / "handoff.json"),
             "-ApprovalTimeoutSeconds", "1", "-NoErrorDialog"],
            env=dict(os.environ, LOCALAPPDATA=str(local)), capture_output=True, timeout=20,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((local / "Programs/Forecaster/Forecaster.exe").exists())
        self.assertIn("not approved", (local / "Forecaster/update.log").read_text("utf-8-sig"))

    def test_upgrade_from_previous_release_and_refuse_downgrade(self):
        previous = self.release.parent / "1.0.0"
        if previous == self.release or not (previous / "release.json").exists():
            self.skipTest("Previous 1.0.0 release is required")
        result = self.run_installer("-NoShortcuts", release=previous)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        target = self.install / "Forecaster.exe"
        self.assertEqual(digest(target), digest(previous / "Forecaster.exe"))
        result = self.run_installer("-NoShortcuts")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        current_hash = digest(self.release / "Forecaster.exe")
        self.assertEqual(digest(target), current_hash)
        self.assertFalse(list(self.install.glob("*.bak")))
        result = self.run_installer("-NoShortcuts", release=previous)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(digest(target), current_hash)

    def test_reinstall_clears_stale_targets_icons_and_arguments_on_both_shortcuts(self):
        self.assertEqual(self.run_installer().returncode, 0)
        paths = [self.shortcuts / "Desktop/Forecaster.lnk",
                 self.shortcuts / "Programs/Forecaster/Forecaster.lnk"]
        quoted = ",".join("'" + str(path).replace("'", "''") + "'" for path in paths)
        stale = (
            "$shell = New-Object -ComObject WScript.Shell; "
            f"foreach ($path in @({quoted})) {{ "
            "$link=$shell.CreateShortcut($path); "
            "$link.TargetPath='C:\\obsolete\\Forecaster.exe'; "
            "$link.Arguments='--project C:\\obsolete.fcst'; "
            "$link.WorkingDirectory='C:\\obsolete'; $link.IconLocation='C:\\obsolete\\old.exe,0'; $link.Save() }"
        )
        result = subprocess.run([self.powershell, "-NoProfile", "-Command", stale],
                                capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        command = (
            "[Console]::OutputEncoding=New-Object Text.UTF8Encoding($false); "
            "$shell=New-Object -ComObject WScript.Shell; "
            f"$links=@(foreach($path in @({quoted})) {{ "
            "$link=$shell.CreateShortcut($path); "
            "[PSCustomObject]@{target=$link.TargetPath; arguments=$link.Arguments; "
            "directory=$link.WorkingDirectory; icon=$link.IconLocation; description=$link.Description} }); "
            "[Console]::Write((ConvertTo-Json -InputObject $links -Compress))"
        )
        result = subprocess.run([self.powershell, "-NoProfile", "-Command", command],
                                capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        for link in json.loads(result.stdout.decode("utf-8")):
            self.assertEqual(Path(link["target"]), self.install / "Forecaster.exe")
            self.assertEqual(link["arguments"], "")
            self.assertEqual(Path(link["directory"]), self.install)
            self.assertEqual(link["icon"], str(self.install / "Forecaster.exe") + ",0")
            version = json.loads((self.release / "release.json").read_text())["version"]
            self.assertIn(version, link["description"])
        self.assertFalse(list(self.install.glob("*.bak")))
