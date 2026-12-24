"""Thread-safe bounded session cache; all file/database work runs in the caller's worker."""

from collections import OrderedDict
import math
from pathlib import Path
import threading

from src.data.spatial import ReservoirMap, WellTop
from src.data.spatial_loader import load_reservoir_map


class SpatialService:
    def __init__(self, max_entries=8, max_bytes=64 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self._generation = 0

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._generation += 1

    def invalidate(self, source):
        with self._lock:
            self._generation += 1
            for key in list(self._cache):
                if key[0] == source.key:
                    del self._cache[key]

    def _stamp(self, source):
        if source.kind == "memory":
            return ()
        path = Path(source.path)
        info = path.stat()
        stamp = [info.st_size, info.st_mtime_ns]
        if source.kind == "db":
            try:
                wal = Path(str(path) + "-wal").stat()
                stamp.extend([wal.st_size, wal.st_mtime_ns])
            except FileNotFoundError:
                pass
        return tuple(stamp)

    def load(self, source, project_id=None, cancelled=lambda: False):
        if cancelled():
            raise InterruptedError("Загрузка отменена")
        stamp = self._stamp(source)
        key = (source.key, source.signature, stamp, project_id)
        with self._lock:
            generation = self._generation
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        if source.kind == "db":
            result = load_reservoir_map(source, project_id, cancelled)
        else:
            if source.kind == "file":
                from src.ui.well_coords_dialog import resolve_file_well_coords
                coords = resolve_file_well_coords(source.path, source.mapping, source.delimiters)
            else:
                coords = source.coordinates
            wells, invalid = [], 0
            for name, pair in coords.items():
                try:
                    x, y = map(float, pair)
                    if not (math.isfinite(x) and math.isfinite(y)) or (x == 0 and y == 0):
                        raise ValueError
                    wells.append(WellTop(str(name), str(name), x, y))
                except (TypeError, ValueError, OverflowError):
                    invalid += 1
            warnings = (f"Пропущено некорректных координат: {invalid}",) if invalid else ()
            if not wells and source.kind == "file":
                warnings += ("В файле нет допустимых координат. Проверьте столбцы и разделители.",)
            result = ReservoirMap(source.key, tuple(wells), warnings=warnings)
        if cancelled():
            raise InterruptedError("Загрузка отменена")
        if result.estimated_bytes <= self.max_bytes and self._stamp(source) == stamp:
            with self._lock:
                if generation == self._generation:
                    self._cache[key] = result
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.max_entries or sum(r.estimated_bytes for r in self._cache.values()) > self.max_bytes:
                        self._cache.popitem(last=False)
        return result
