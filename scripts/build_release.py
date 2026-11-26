"""Build once, publish a complete release, then commit the root changelog."""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.updating import digest, release_notes, version_key  # noqa: E402


def build(version: str, notes: str, output: Path) -> Path:
    key = version_key(version)
    if any(n > 65535 for n in key):
        raise ValueError("Windows file version components must be <= 65535")
    if not notes.strip() or "\n## " in "\n" + notes:
        raise ValueError("Supply nonempty notes without release headings")
    if sys.platform != "win32":
        raise RuntimeError("Build Windows releases on Windows")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # One publisher per destination, including shared/network destinations.
    lock = output / ".publish.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    stage = None
    changelog_tmp = None
    published = False
    final = output / version
    try:
        os.close(descriptor)
        changelog = output / "version.txt"
        old_text = changelog.read_text("utf-8-sig") if changelog.exists() else ""
        old_notes = release_notes(old_text)
        if final.exists() or version in old_notes:
            raise ValueError(f"Release {version} already exists")
        if old_notes and key <= max(map(version_key, old_notes)):
            raise ValueError("New releases must be newer than published releases")
        stage = Path(tempfile.mkdtemp(prefix=".publishing-", dir=output))
        with tempfile.TemporaryDirectory(prefix="forecaster-build-") as work:
            work = Path(work)
            metadata = work / "app_version.json"
            metadata.write_text(json.dumps({"version": version}), encoding="utf-8")
            environment = dict(os.environ, FORECASTER_BUILD_METADATA=str(metadata))
            subprocess.run(
                [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
                 "--distpath", str(work / "dist"), "--workpath", str(work / "build"),
                 str(ROOT / "main.spec")],
                cwd=ROOT, env=environment, check=True,
            )
            shutil.copyfile(work / "dist" / "Forecaster.exe", stage / "Forecaster.exe")
        for filename in ("install.ps1", "install.cmd"):
            shutil.copyfile(ROOT / "scripts" / filename, stage / filename)
        old_notes[version] = f"## {version} | {date.today().isoformat()}\n{notes.strip()}"
        text = "\n\n".join(old_notes[v] for v in sorted(old_notes, key=version_key, reverse=True)) + "\n"
        (stage / "version.txt").write_text(text, encoding="utf-8")
        manifest = {
            "version": version, "platform": "windows",
            "architecture": platform.machine().lower(), "executable": "Forecaster.exe",
            "size": (stage / "Forecaster.exe").stat().st_size,
            "sha256": digest(stage / "Forecaster.exe"),
        }
        (stage / "release.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        with tempfile.NamedTemporaryFile(dir=output, prefix=".notes-", delete=False) as stream:
            changelog_tmp = Path(stream.name)
            stream.write(text.encode("utf-8"))
        stage.rename(final)
        published = True
        try:
            os.replace(changelog_tmp, changelog)
        except Exception:
            # Withdraw the uncommitted release so publication can be retried safely.
            final.rename(stage)
            published = False
            raise
        return final
    finally:
        if stage and stage.exists() and not published:
            shutil.rmtree(stage)
        if changelog_tmp and changelog_tmp.exists():
            changelog_tmp.unlink()
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--notes-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "releases")
    args = parser.parse_args()
    print(build(args.version, args.notes_file.read_text("utf-8-sig"), args.output_root))


if __name__ == "__main__":
    main()
