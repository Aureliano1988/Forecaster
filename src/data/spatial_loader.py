"""Read reservoir welltops and project contours without touching source data."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime
import math
import sqlite3

import numpy as np
import pandas as pd

from src.data.spatial import ContourPart, MapProject, ReservoirContour, ReservoirMap, WellTop
from src.data.sqlite_loader import open_connection, _resolve_well_name_conflicts

MAX_CONTOUR_BYTES = 32_000_000


def decode_contour(blob, bits):
    """COORDS = little-endian float64 XY pairs; BIT_ORD partitions the array."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or not blob or len(blob) % 16:
        raise ValueError("Некорректная длина COORDS")
    if len(blob) > MAX_CONTOUR_BYTES:
        raise ValueError("Слишком большой контур")
    counts = []
    for bit in bits:
        count = bit["NCOUNT"]
        if count is None or int(count) != count or count <= 0:
            raise ValueError("Некорректный NCOUNT")
        if bit["BCLOSED"] not in (None, 0, 1):
            raise ValueError("Некорректный BCLOSED")
        counts.append(int(count))
    if not counts or sum(counts) * 16 != len(blob):
        raise ValueError("NCOUNT не соответствует COORDS")
    points = np.frombuffer(blob, dtype="<f8").reshape(-1, 2).copy()
    if not np.isfinite(points).all():
        raise ValueError("Нечисловые координаты контура")
    points.setflags(write=False)
    parts, offset = [], 0
    for bit, count in zip(bits, counts):
        parts.append(ContourPart(points[offset:offset + count], bool(bit["BCLOSED"])))
        offset += count
    return tuple(parts)


def _revision_date(value):
    text = str(value or "").strip().replace("/", "-")
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        return datetime.min


def _aliases(conn, source):
    if source.aliases is not None:
        return source.aliases
    # Legacy projects do not carry the original import's conflict aliases.
    # Fetch identities/first dates only, not production volumes or monthly frames.
    chunks = []
    for spec in source.objects:
        rows = conn.execute("""
            SELECT r.WELL_ID AS WellId, COALESCE(w.WELL_NAME, 'Well_' || r.WELL_ID) AS Well
            FROM DW_MTH_OP_RAP r LEFT JOIN DW_WELLS w ON w.WELL_ID=r.WELL_ID
            WHERE r.OBJECT_ID=? GROUP BY r.WELL_ID
            ORDER BY MIN(r.DT), Well, r.WELL_ID
        """, (spec["object_id"],)).fetchall()
        if rows:
            frame = pd.DataFrame([dict(row) for row in rows])
            frame["_object_name"] = spec["object_name"]
            chunks.append(frame)
    if not chunks:
        return {}
    raw = pd.concat(chunks, ignore_index=True)
    raw["_orig_order"] = range(len(raw))
    conflicts, _ = _resolve_well_name_conflicts(raw)
    return {str(item["well_id"]): item["new_name"] for item in conflicts}


def load_reservoir_map(source, project_id=None, cancelled=lambda: False):
    if cancelled():
        raise InterruptedError("Загрузка отменена")
    warnings = []
    with closing(open_connection(source.path)) as conn:
        try:
            conn.row_factory = sqlite3.Row
            conn.set_progress_handler(lambda: int(cancelled()), 5000)
            try:
                aliases = _aliases(conn, source)
            except sqlite3.Error as exc:
                aliases = source.aliases or {}
                warnings.append(f"Не удалось проверить имена импорта: {exc}")
            wells = {}
            try:
                rows = conn.execute("""
                    SELECT c.WELL_ID, c.X, c.Y, c.NO, c.UPSERTED_ON,
                           COALESCE(w.WELL_NAME, 'Well_' || c.WELL_ID) AS NAME
                    FROM DW_WELL_COORDS c LEFT JOIN DW_WELLS w ON w.WELL_ID=c.WELL_ID
                    WHERE c.OBJECT_ID=?
                """, (source.object_id,)).fetchall()
                invalid = 0
                for row in sorted(rows, key=lambda row: (_revision_date(row["UPSERTED_ON"]), row["NO"]), reverse=True):
                    try:
                        x, y = float(row["X"]), float(row["Y"])
                        if not (math.isfinite(x) and math.isfinite(y)) or (x == 0 and y == 0):
                            raise ValueError
                    except (TypeError, ValueError, OverflowError):
                        invalid += 1
                        continue
                    well_id = row["WELL_ID"]
                    if well_id not in wells:
                        wells[well_id] = WellTop(well_id, aliases.get(str(well_id), row["NAME"]), x, y, source.object_id)
                if invalid:
                    warnings.append(f"Пропущено некорректных координат: {invalid}")
            except sqlite3.Error as exc:
                warnings.append(f"Координаты вскрытия пласта DW_WELL_COORDS недоступны: {exc}")
            if not wells:
                warnings.append("Для выбранного пласта нет допустимых координат вскрытия.")
            duplicates = [name for name, count in Counter(well.name for well in wells.values()).items() if count > 1]
            if duplicates:
                warnings.append("Неоднозначные имена не доступны для выбора: " + ", ".join(duplicates[:10]))
            projects = []
            try:
                ids = conn.execute("SELECT DISTINCT PROJECT_ID FROM DW_PR_LINE WHERE OBJECT_ID=? ORDER BY PROJECT_ID",
                                   (source.object_id,)).fetchall()
                for row in ids:
                    pid = row["PROJECT_ID"]
                    try:
                        details = conn.execute("SELECT PROJECT_NAME, PROJECT_DATE FROM DW_PROJECT WHERE PROJECT_ID=?",
                                               (pid,)).fetchone()
                    except sqlite3.Error:
                        details = None
                    projects.append(MapProject(pid, details[0] if details else f"Проект {pid}",
                                               str(details[1] or "") if details else ""))
            except sqlite3.Error as exc:
                warnings.append(f"Контуры DW_PR_LINE недоступны: {exc}")
            if project_id is None and len(projects) == 1:
                project_id = projects[0].project_id
            if project_id is not None and project_id not in {p.project_id for p in projects}:
                warnings.append("Сохранённый проект контуров недоступен; выберите проект.")
                project_id = None
            contours = []
            if project_id is not None:
                try:
                    rows = conn.execute("""
                        SELECT LINE_ID, LINE_NAME, LINE_KIND, length(COORDS) AS SIZE,
                               CASE WHEN length(COORDS)<=? THEN COORDS ELSE NULL END AS COORDS
                        FROM DW_PR_LINE WHERE OBJECT_ID=? AND PROJECT_ID=? ORDER BY LINE_ID
                    """, (MAX_CONTOUR_BYTES, source.object_id, project_id)).fetchall()
                    bits = conn.execute("""
                        SELECT b.LINE_ID, b.BIT_ID, b.BIT_ORD, b.NCOUNT, b.BCLOSED
                        FROM DW_PR_LINE_BIT b JOIN DW_PR_LINE l ON l.LINE_ID=b.LINE_ID
                        WHERE l.OBJECT_ID=? AND l.PROJECT_ID=? AND b.PROJECT_ID=l.PROJECT_ID
                        ORDER BY b.LINE_ID, b.BIT_ORD, b.BIT_ID
                    """, (source.object_id, project_id)).fetchall()
                    grouped = {}
                    for bit in bits:
                        grouped.setdefault(bit["LINE_ID"], []).append(bit)
                    for row in rows:
                        if cancelled():
                            raise InterruptedError("Загрузка отменена")
                        try:
                            line_bits = grouped.get(row["LINE_ID"], [])
                            if any(bit["BIT_ORD"] is None for bit in line_bits):
                                raise ValueError("Не задан порядок частей BIT_ORD")
                            parts = decode_contour(row["COORDS"], line_bits)
                            contours.append(ReservoirContour(row["LINE_ID"], row["LINE_NAME"] or f"Контур {row['LINE_ID']}",
                                                             row["LINE_KIND"], parts))
                        except (ValueError, TypeError, OverflowError) as exc:
                            warnings.append(f"Контур {row['LINE_ID']} пропущен: {exc}")
                except sqlite3.Error as exc:
                    warnings.append(f"Не удалось прочитать контуры: {exc}")
            elif projects:
                warnings.append("Выберите проект контуров: исторические проекты не объединяются.")
            else:
                warnings.append("Для выбранного пласта нет проектов контуров.")
            if cancelled():
                raise InterruptedError("Загрузка отменена")
            return ReservoirMap(source.key, tuple(wells.values()), tuple(contours), tuple(projects), project_id,
                                tuple(warnings))
        finally:
            conn.set_progress_handler(None, 0)
