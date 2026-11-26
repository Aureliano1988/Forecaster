import json
import os
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

from src.updating import (
    DEFAULT_UPDATE_ROOT, Release, can_self_update, digest, discover,
    release_notes, stage_update, validate_release, version_key,
)


def make_release(root, version, payload=b"fake executable"):
    directory = root / version
    directory.mkdir()
    (directory / "Forecaster.exe").write_bytes(payload)
    for filename in ("install.cmd", "install.ps1"):
        (directory / filename).write_text("untrusted share script", encoding="utf-8")
    notes = f"## {version} | 2026-11-26\nChanges {version}\n"
    (directory / "version.txt").write_text(notes, encoding="utf-8")
    with (root / "version.txt").open("a", encoding="utf-8") as stream:
        stream.write(notes + "\n")
    metadata = {
        "version": version, "platform": "windows", "architecture": platform.machine().lower(),
        "executable": "Forecaster.exe", "size": len(payload),
        "sha256": digest(directory / "Forecaster.exe"),
    }
    (directory / "release.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_numeric_order(self):
        self.assertGreater(version_key("1.0.10"), version_key("1.0.9"))
        for invalid in ("01.0.0", "1.0", "../1.0.0", "1.0.0-beta", "１.0.0", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                version_key(invalid)

    def test_select_latest_and_all_intermediate_notes(self):
        for version in ("1.0.9", "1.0.10", "1.0.11"):
            make_release(self.root, version)
        result = discover(self.root, "1.0.9")
        self.assertEqual(result.version, "1.0.11")
        self.assertLess(result.notes.index("1.0.11"), result.notes.index("1.0.10"))
        self.assertNotIn("1.0.9", result.notes)
        self.assertIsNone(discover(self.root, "1.0.11"))
        self.assertIsNone(discover(self.root, "2.0.0"))

    def test_incomplete_and_unpublished_releases_ignored(self):
        make_release(self.root, "1.0.1")
        make_release(self.root, "1.0.2")
        (self.root / "1.0.2" / "install.cmd").unlink()
        make_release(self.root, "1.0.3")
        (self.root / "version.txt").write_text("## 1.0.1 | 2026-11-26\nReady\n", encoding="utf-8")
        (self.root / ".publishing-1.0.4").mkdir()
        self.assertEqual(discover(self.root, "1.0.0").version, "1.0.1")

    def test_manifest_fixed_filename_and_platform(self):
        directory = make_release(self.root, "1.0.1")
        metadata_path = directory / "release.json"
        original = json.loads(metadata_path.read_text())
        for field, value in (
            ("executable", "../other.exe"), ("version", "1.0.2"),
            ("platform", "linux"), ("architecture", "invalid"), ("size", -1),
            ("sha256", "oops"),
        ):
            with self.subTest(field=field):
                metadata_path.write_text(json.dumps(dict(original, **{field: value})))
                with self.assertRaises(ValueError):
                    validate_release(directory)

    def test_corrupt_payload_cannot_stage(self):
        directory = make_release(self.root, "1.0.1")
        result = discover(self.root, "1.0.0")
        (directory / "Forecaster.exe").write_bytes(b"x" * result.size)
        with self.assertRaises(ValueError):
            stage_update(result)

    def test_stage_uses_bundled_helpers_not_network_scripts(self):
        make_release(self.root, "1.0.1")
        result = discover(self.root, "1.0.0")
        with patch.dict(os.environ, {"LOCALAPPDATA": str(self.root / "local")}):
            stage = stage_update(result)
        self.assertEqual(digest(stage / "Forecaster.exe"), result.sha256)
        self.assertIn("Assert-Payload", (stage / "install.ps1").read_text())
        self.assertTrue((stage / "update-helper.ps1").exists())
        self.assertTrue(stage.is_relative_to(self.root / "local"))

    def test_release_changed_after_detection(self):
        directory = make_release(self.root, "1.0.1")
        result = discover(self.root, "1.0.0")
        exe = directory / "Forecaster.exe"
        exe.write_bytes(b"different")
        manifest = json.loads((directory / "release.json").read_text())
        manifest.update(size=exe.stat().st_size, sha256=digest(exe))
        (directory / "release.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            stage_update(result)

    def test_notes_unicode_crlf_and_duplicate_rejection(self):
        text = "## 1.0.2 | 2026-11-26\r\nИсправления\r\n\r\n## 1.0.1 | 2026-11-25\r\nПервый\r\n"
        self.assertIn("Исправления", release_notes(text)["1.0.2"])
        with self.assertRaises(ValueError):
            release_notes(text + text)

    def test_missing_share_raises_and_source_mode_is_safe(self):
        with self.assertRaises(OSError):
            discover(self.root / "unavailable", "1.0.0")
        self.assertFalse(can_self_update())
        self.assertEqual(DEFAULT_UPDATE_ROOT, r"M:\Library\MANUALS\Forecaster")


class BuilderTests(unittest.TestCase):
    def test_publish_prepend_and_duplicate(self):
        from scripts.build_release import build
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def fake_build(command, **kwargs):
                destination = Path(command[command.index("--distpath") + 1])
                destination.mkdir()
                (destination / "Forecaster.exe").write_bytes(b"built executable")

            with patch("scripts.build_release.subprocess.run", side_effect=fake_build):
                build("1.0.0", "Initial release", root)
                build("1.0.1", "Обновление", root)
                with self.assertRaises(ValueError):
                    build("1.0.1", "Duplicate", root)
                with self.assertRaises(ValueError):
                    build("0.9.0", "Downgrade", root)
            text = (root / "version.txt").read_text("utf-8")
            self.assertLess(text.index("1.0.1"), text.index("1.0.0"))
            self.assertEqual(validate_release(root / "1.0.1", verify_payload=True)["version"], "1.0.1")
            self.assertFalse((root / ".publish.lock").exists())
            self.assertFalse(list(root.glob(".publishing-*")))

    def test_failed_build_does_not_publish_or_change_changelog(self):
        from scripts.build_release import build
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("scripts.build_release.subprocess.run", side_effect=RuntimeError("failed")):
                with self.assertRaises(RuntimeError):
                    build("1.0.0", "Initial", root)
            self.assertEqual(list(root.iterdir()), [])
