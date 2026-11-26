"""Filesystem release protocol. No Qt dependencies or network work on the UI thread."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.version import RESOURCE_ROOT

DEFAULT_UPDATE_ROOT = r"M:\Library\MANUALS\Forecaster"
VERSION_RE = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", re.ASCII)
NOTES_RE = re.compile(r"^## (\d+\.\d+\.\d+) \| (\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE)


def version_key(value: str) -> tuple[int, int, int]:
    if not isinstance(value, str) or not VERSION_RE.fullmatch(value):
        raise ValueError(f"Некорректная версия: {value!r}")
    return tuple(map(int, value.split(".")))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def release_notes(text: str) -> dict[str, str]:
    headings = list(NOTES_RE.finditer(text))
    if text.strip() and (not headings or text[:headings[0].start()].strip()):
        raise ValueError("Некорректный формат version.txt")
    notes = {}
    for index, heading in enumerate(headings):
        version = heading[1]
        version_key(version)
        if version in notes:
            raise ValueError(f"Повтор версии в version.txt: {version}")
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        notes[version] = text[heading.start():end].strip()
    return notes


@dataclass(frozen=True)
class Release:
    version: str
    directory: Path
    sha256: str
    size: int
    notes: str


def validate_release(directory: Path, *, verify_payload: bool = False) -> dict:
    """Require a complete, same-platform release with a fixed payload filename."""
    directory = directory.resolve()
    metadata = json.loads((directory / "release.json").read_text("utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError("Некорректный манифест выпуска")
    version_key(metadata["version"])
    if metadata["version"] != directory.name:
        raise ValueError("Версия папки не совпадает с release.json")
    if metadata.get("platform") != "windows" or metadata.get("architecture") != platform.machine().lower():
        raise ValueError("Несовместимая платформа выпуска")
    if metadata.get("executable") != "Forecaster.exe":
        raise ValueError("Некорректное имя EXE")
    if type(metadata.get("size")) is not int or metadata["size"] <= 0:
        raise ValueError("Некорректный размер EXE")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata.get("sha256", "")):
        raise ValueError("Некорректная контрольная сумма")
    for name in ("Forecaster.exe", "install.ps1", "install.cmd", "version.txt"):
        path = directory / name
        if path.is_symlink() or path.resolve().parent != directory or not path.is_file():
            raise ValueError(f"Отсутствует файл выпуска: {name}")
    exe = directory / "Forecaster.exe"
    if exe.stat().st_size != metadata["size"]:
        raise ValueError("Размер EXE не совпадает с манифестом")
    if verify_payload and digest(exe) != metadata["sha256"]:
        raise ValueError("Контрольная сумма EXE не совпадает")
    return metadata


def discover(root: str | Path, current: str) -> Release | None:
    """Inspect metadata only; hash the executable when staging an approved update."""
    current_key = version_key(current)
    root = Path(root)
    notes = release_notes((root / "version.txt").read_text("utf-8-sig"))
    candidates = []
    for directory in root.iterdir():
        if not VERSION_RE.fullmatch(directory.name) or directory.is_symlink() or directory.is_junction():
            continue
        if version_key(directory.name) <= current_key:
            continue
        try:
            metadata = validate_release(directory)
            if directory.name not in notes:
                continue  # Publication is not committed until the root changelog exists.
            candidates.append((version_key(directory.name), directory.resolve(), metadata))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not candidates:
        return None
    key, directory, metadata = max(candidates, key=lambda item: item[0])
    changes = "\n\n".join(
        notes[v] for v in sorted(notes, key=version_key, reverse=True)
        if current_key < version_key(v) <= key
    )
    return Release(metadata["version"], directory, metadata["sha256"], metadata["size"], changes)


def install_directory() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Forecaster"


def stage_update(release: Release) -> Path:
    """Copy everything needed locally; never run helper scripts from the release share."""
    metadata = validate_release(release.directory, verify_payload=True)
    if metadata["sha256"] != release.sha256 or metadata["size"] != release.size:
        raise ValueError("Выпуск изменён после проверки; повторите поиск обновлений")
    parent = Path(os.environ["LOCALAPPDATA"]) / "Forecaster" / "Updates"
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="update-", dir=parent))
    try:
        shutil.copyfile(release.directory / "Forecaster.exe", staging / "Forecaster.exe")
        if digest(staging / "Forecaster.exe") != release.sha256:
            raise ValueError("Ошибка проверки скопированного EXE")
        for name in ("install.ps1", "update-helper.ps1"):
            shutil.copyfile(RESOURCE_ROOT / "scripts" / name, staging / name)
        # The installer validates this manifest again immediately before replacement.
        (staging / "release.json").write_text(json.dumps(metadata), encoding="utf-8")
        return staging
    except Exception:
        shutil.rmtree(staging)
        raise


def can_self_update() -> bool:
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"
