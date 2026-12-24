"""Reservoir map contracts, independent of Qt and production calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os

import numpy as np


def source_key(kind: str, path: str, object_id=None) -> str:
    return json.dumps([kind, os.path.normcase(os.path.abspath(path)), object_id], ensure_ascii=False)


def normalise_map_context(context):
    if not isinstance(context, dict):
        return {}
    projects = context.get("projects", {})
    return {
        "source_key": context.get("source_key", "") if isinstance(context.get("source_key", ""), str) else "",
        "projects": {key: value for key, value in projects.items() if isinstance(key, str)}
        if isinstance(projects, dict) else {},
    }


@dataclass
class MapSource:
    label: str
    kind: str = "db"
    path: str = ""
    object_id: int | None = None
    objects: list[dict] = field(default_factory=list)
    aliases: dict[str, str] | None = None
    mapping: dict = field(default_factory=dict)
    delimiters: dict = field(default_factory=dict)
    coordinates: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def key(self):
        return source_key(self.kind, self.path, self.object_id)

    @property
    def signature(self):
        return json.dumps(self.__dict__, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class WellTop:
    well_id: int | str
    name: str
    x: float
    y: float
    object_id: int | None = None


@dataclass(frozen=True)
class ContourPart:
    points: np.ndarray
    closed: bool = False


@dataclass(frozen=True)
class ReservoirContour:
    line_id: int
    name: str
    kind: int | None
    parts: tuple[ContourPart, ...]


@dataclass(frozen=True)
class MapProject:
    project_id: int
    name: str
    date: str = ""


@dataclass(frozen=True)
class ReservoirMap:
    source_key: str
    wells: tuple[WellTop, ...] = ()
    contours: tuple[ReservoirContour, ...] = ()
    projects: tuple[MapProject, ...] = ()
    project_id: int | None = None
    warnings: tuple[str, ...] = ()

    @property
    def estimated_bytes(self):
        return len(self.wells) * 256 + sum(part.points.nbytes for line in self.contours for part in line.parts)


def build_map_sources(sqlite_sources, file_path="", mapping=None, delimiters=None):
    sources = []
    seen = set()
    for entry in sqlite_sources:
        for obj in entry.get("objects", []):
            source = MapSource(
                label=f"{obj.get('oilfield_name', '')} / {obj.get('object_name', obj['object_id'])}",
                path=entry["db_path"], object_id=int(obj["object_id"]),
                objects=entry["objects"], aliases=entry.get("well_aliases"),
            )
            if source.key not in seen:
                seen.add(source.key)
                sources.append(source)
    if file_path:
        sources.append(MapSource("Файл координат", kind="file", path=file_path,
                                 mapping=mapping or {}, delimiters=delimiters or {}))
    return sources


def relocate_map_context(context, old_path, new_path):
    """Remap optional saved source keys when the user locates a moved database."""
    context = normalise_map_context(context)
    def remap(key):
        try:
            kind, path, object_id = json.loads(key)
            if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(old_path)):
                return source_key(kind, new_path, object_id)
        except (ValueError, TypeError):
            pass
        return key
    return {
        "source_key": remap(context.get("source_key", "")),
        "projects": {remap(key): value for key, value in context.get("projects", {}).items()},
    }
