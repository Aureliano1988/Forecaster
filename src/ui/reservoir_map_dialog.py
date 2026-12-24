"""Reservoir-aware map built on the existing point-map export/selection tools."""

from collections import Counter
import copy
from queue import Empty, Queue
import threading

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton

from src.data.spatial import MapSource, ReservoirMap, normalise_map_context
from src.data.spatial_service import SpatialService
from src.ui.help_support import set_tip
from src.ui.well_location_dialog import WellLocationDialog


class ReservoirMapDialog(WellLocationDialog):
    context_changed = Signal(dict)

    def __init__(self, coords=None, parent=None, selection_mode=False, initial_selection=None,
                 *, sources=None, map_context=None, service=None, eligible_wells=None):
        self._sources = list(sources or [])
        if not self._sources and coords is not None:
            self._sources = [MapSource("Координаты", kind="memory", coordinates=coords)]
        self._context = copy.deepcopy(normalise_map_context(map_context))
        self._context.setdefault("projects", {})
        self._service = service or SpatialService()
        self._eligible = None if eligible_wells is None else set(eligible_wells)
        self._data = None
        self._loading = False
        self._ticket = 0
        self._results = Queue()
        self._cancel = threading.Event()
        self._closed = threading.Event()
        super().__init__({}, parent, selection_mode, initial_selection)
        if self._eligible is not None:
            self._selected.intersection_update(self._eligible)
            self._update_selection_label()
        self.finished.connect(self._shutdown)
        self.destroyed.connect(self._closed.set)
        self.setWindowTitle("Карта пласта — координаты вскрытия и контуры")

    def _build_ui(self):
        super()._build_ui()
        row = QHBoxLayout()
        row.addWidget(QLabel("Источник / пласт:"))
        self._cmb_source = QComboBox()
        if len(self._sources) != 1:
            self._cmb_source.addItem("Выберите источник / пласт…", None)
        for source in self._sources:
            self._cmb_source.addItem(source.label, source.key)
            self._cmb_source.setItemData(self._cmb_source.count() - 1,
                                         f"{source.path}\nПласт ID: {source.object_id}", Qt.ItemDataRole.ToolTipRole)
        saved = self._cmb_source.findData(self._context.get("source_key"))
        if saved >= 0:
            self._cmb_source.setCurrentIndex(saved)
        row.addWidget(self._cmb_source, 1)
        row.addWidget(QLabel("Проект контуров:"))
        self._cmb_project = QComboBox()
        self._cmb_project.setMinimumWidth(200)
        row.addWidget(self._cmb_project, 1)
        self._btn_refresh = QPushButton("Обновить")
        row.addWidget(self._btn_refresh)
        self.layout().insertLayout(0, row)
        layers = QHBoxLayout()
        self._chk_wells = QCheckBox("Скважины")
        self._chk_contours = QCheckBox("Контуры")
        self._chk_labels = QCheckBox("Подписи скважин")
        for control in (self._chk_wells, self._chk_contours, self._chk_labels):
            control.setChecked(True)
            layers.addWidget(control)
            control.toggled.connect(lambda checked: self._draw(keep_view=True))
        layers.addStretch()
        self.layout().insertLayout(1, layers)
        self._lbl_info.setWordWrap(True)
        self._selection_ok = None
        if self._selection_mode:
            self._selection_ok = self.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        set_tip(self._cmb_source, "Показывать геометрию только выбранного пласта / источника.")
        set_tip(self._cmb_project, "Выберите один проект контуров. Исторические проекты не объединяются.")
        set_tip(self._btn_refresh, "Перечитать координаты и контуры из источника, сбросив его кэш.")
        set_tip(self._chk_wells, "Показать точки вскрытия выбранного пласта, не устьевые координаты.")
        set_tip(self._chk_contours, "Показать контуры выбранного проекта с сохранением отдельных частей.")
        set_tip(self._chk_labels, "Показать имена скважин; неоднозначные имена дополнены ID.")
        self._cmb_source.currentIndexChanged.connect(self._source_changed)
        self._cmb_project.currentIndexChanged.connect(self._project_changed)
        self._btn_refresh.clicked.connect(self._refresh)
        self._poll = QTimer(self)
        self._poll.setInterval(80)
        self._poll.timeout.connect(self._drain)
        self._poll.start()

    def _load_and_draw(self):
        self._draw()
        self._source_changed()

    def _source(self):
        key = self._cmb_source.currentData()
        return next((source for source in self._sources if source.key == key), None)

    def _remember(self, source, project_id):
        self._context["source_key"] = source.key
        if project_id is None:
            self._context["projects"].pop(source.key, None)
        else:
            self._context["projects"][source.key] = project_id
        self.context_changed.emit(copy.deepcopy(self._context))

    def map_context(self):
        return copy.deepcopy(self._context)

    def _source_changed(self, _index=None):
        source = self._source()
        self._cmb_project.blockSignals(True)
        self._cmb_project.clear()
        self._cmb_project.setEnabled(False)
        self._cmb_project.blockSignals(False)
        if source:
            project = self._context["projects"].get(source.key)
            self._remember(source, project)
            self._request(source, project)
        else:
            self._cancel.set()
            self._ticket += 1
            self._loading = False
            self._data = None
            self._lbl_info.setText("Выберите источник и пласт для загрузки карты.")
            self._draw()

    def _project_changed(self, _index=None):
        source = self._source()
        if source:
            project = self._cmb_project.currentData()
            self._remember(source, project)
            self._request(source, project)

    def _refresh(self):
        source = self._source()
        if source:
            self._request(source, self._context["projects"].get(source.key), refresh=True)

    def _request(self, source, project, refresh=False):
        if self._closed.is_set():
            return
        self._cancel.set()
        self._cancel = threading.Event()
        self._ticket += 1
        self._loading = True
        self._data = None
        self._lbl_info.setText(f"Загрузка: {source.label}\n{source.path}")
        self._draw()
        ticket, results, service = self._ticket, self._results, self._service
        cancel, closed = self._cancel, self._closed

        def work():
            try:
                if refresh:
                    service.invalidate(source)
                data = service.load(source, project, lambda: cancel.is_set() or closed.is_set())
                results.put((ticket, data, None))
            except Exception as exc:
                results.put((ticket, None, str(exc)))
        if source.kind == "memory":
            work()
            self._drain()
        else:
            threading.Thread(target=work, daemon=True, name="Forecaster-map").start()

    def _drain(self):
        if self._closed.is_set():
            return
        while True:
            try:
                ticket, data, error = self._results.get_nowait()
            except Empty:
                return
            if ticket != self._ticket:
                continue
            self._loading = False
            if error:
                self._data = None
                self._lbl_info.setText(f"Не удалось загрузить карту:\n{error}")
                self._draw()
                continue
            self._apply_data(data)

    def _apply_data(self, data):
        self._data = data
        source = self._source()
        self._cmb_project.blockSignals(True)
        self._cmb_project.clear()
        self._cmb_project.addItem("Выберите проект…" if data.projects else "Нет контуров", None)
        for project in data.projects:
            self._cmb_project.addItem(f"{project.name} [ID {project.project_id}]", project.project_id)
            self._cmb_project.setItemData(self._cmb_project.count() - 1, project.date, Qt.ItemDataRole.ToolTipRole)
        self._cmb_project.setCurrentIndex(max(0, self._cmb_project.findData(data.project_id)))
        self._cmb_project.setEnabled(bool(data.projects))
        self._cmb_project.blockSignals(False)
        if source:
            self._remember(source, data.project_id)
        warning = "\n".join(data.warnings[:6])
        if len(data.warnings) > 6:
            warning += f"\nЕщё предупреждений: {len(data.warnings) - 6}"
        self._lbl_info.setText(
            f"{source.label if source else ''} — скважин: {len(data.wells)}, контуров: {len(data.contours)}\n"
            f"{source.path if source else ''}" + (f"\n{warning}" if warning else "")
        )
        self._lbl_info.setToolTip("\n".join(data.warnings))
        self._draw()

    def _draw(self, keep_view=False):
        old = self._fig.axes[0] if self._fig.axes else None
        limits = (old.get_xlim(), old.get_ylim()) if old and keep_view else None
        self._fig.clear()
        ax = self._fig.add_subplot(111)
        self._names, self._xs, self._ys = [], [], []
        data = self._data or ReservoirMap("")
        palette = ("#00ad87", "#8aa0ad", "#b89576", "#9b8fc2")
        if self._chk_contours.isChecked():
            kinds = sorted({line.kind for line in data.contours}, key=str)
            for line in data.contours:
                paths = []
                for part in line.parts:
                    points = part.points
                    if part.closed and len(points) > 1 and not np.array_equal(points[0], points[-1]):
                        points = np.vstack([points, points[0]])
                    if len(points) > 1:
                        paths.append(points)
                ax.add_collection(LineCollection(paths, colors=palette[kinds.index(line.kind) % len(palette)],
                                                 linewidths=1, alpha=0.85, label=line.name, zorder=1))
        counts = Counter(well.name for well in data.wells)
        if self._chk_wells.isChecked():
            for well in data.wells:
                eligible = counts[well.name] == 1 and (self._eligible is None or well.name in self._eligible)
                if eligible:
                    self._names.append(well.name)
                    self._xs.append(well.x)
                    self._ys.append(well.y)
                selected = eligible and self._selection_mode and well.name in self._selected
                color = "#00ad87" if selected else ("C0" if eligible else "#8b9299")
                label = well.name if counts[well.name] == 1 else f"{well.name} [ID {well.well_id}]"
                ax.scatter([well.x], [well.y], s=28 if eligible else 16, color=color, label=label, zorder=3)
                if self._chk_labels.isChecked():
                    ax.annotate(label, (well.x, well.y), xytext=(4, 4), textcoords="offset points",
                                fontsize=7, fontweight="bold" if selected else "normal")
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title("Загрузка карты…" if self._loading else "Координаты вскрытия пласта и контуры")
        ax.grid(True, alpha=0.25)
        if limits:
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
        if data.contours and self._chk_contours.isChecked():
            ax.legend(handles=[Line2D([], [], color="#00ad87", label="Контуры")], loc="best")
        self._canvas.draw_idle()
        self._update_selection_label()
        if self._selection_mode:
            self._detach_lasso()
            self._btn_lasso.setEnabled(bool(self._names) and not self._loading)
            if self._btn_lasso.isChecked() and self._names:
                self._attach_lasso()

    def _update_selection_label(self):
        if self._selection_mode:
            self._lbl_selected.setText(f"Выбрано: {len(self._selected)}; доступно на карте: {len(self._names)}")
            if self._selection_ok:
                self._selection_ok.setEnabled(bool(self._names) and not self._loading)

    def _shutdown(self, _result=None):
        self._closed.set()
        self._cancel.set()
        self._poll.stop()

    def closeEvent(self, event):
        self._shutdown()
        super().closeEvent(event)
