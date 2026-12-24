"""Right-side panel: choose forecasting method family, variant, and controls."""

from __future__ import annotations

from PySide6.QtCore import Signal, QDate
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.forecasting.dca import DCA_METHODS
from src.forecasting.displacement import DISPLACEMENT_METHODS
from src.forecasting.fractional import FRACTIONAL_METHODS

# Family name → list of method classes
_FAMILIES: dict[str, list] = {
    "Характеристики вытеснения": DISPLACEMENT_METHODS,
    "Кривые падения добычи (DCA)": DCA_METHODS,
    "Фракционный поток": FRACTIONAL_METHODS,
}

# For gas phase or no-water datasets: only DCA is applicable
_DCA_ONLY: dict[str, list] = {
    "Кривые падения добычи (DCA)": DCA_METHODS,
}


class MethodPanel(QWidget):
    """Panel to select and run a forecasting method."""

    build_requested = Signal()
    discard_requested = Signal()
    eraser_toggled = Signal(bool)   # True = eraser on
    edit_toggled   = Signal(bool)   # True = enter trend-edit mode
    autofit_requested = Signal()    # single-method autofit
    autofit_all_requested = Signal()  # autofit all methods

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumWidth(220)
        self.setMaximumWidth(320)

        self._phase: str = "oil"  # current phase: "oil" | "gas"
        self._has_water: bool = True  # False when dataset has no water column

        layout = QVBoxLayout(self)

        # ── Family selector ──────────────────────────────────────────────────
        grp = QGroupBox("Метод прогноза")
        grp_layout = QVBoxLayout(grp)

        grp_layout.addWidget(QLabel("Семейство:"))
        self.cmb_family = QComboBox()
        self.cmb_family.addItems(list(_FAMILIES.keys()))
        grp_layout.addWidget(self.cmb_family)

        grp_layout.addWidget(QLabel("Метод:"))
        self.cmb_method = QComboBox()
        grp_layout.addWidget(self.cmb_method)

        layout.addWidget(grp)

        # ── Forecast horizon ─────────────────────────────────────────────────
        grp2 = QGroupBox("Параметры прогноза")
        grp2_layout = QVBoxLayout(grp2)
        grp2_layout.addWidget(QLabel("Горизонт прогноза (мес.):"))
        self.spn_horizon = QSpinBox()
        self.spn_horizon.setRange(1, 2400)
        self.spn_horizon.setValue(1200)
        grp2_layout.addWidget(self.spn_horizon)

        self._lbl_wor = QLabel("Предел ВНФ (WOR):")
        grp2_layout.addWidget(self._lbl_wor)
        self.spn_wor_limit = QSpinBox()
        self.spn_wor_limit.setRange(1, 999)
        self.spn_wor_limit.setValue(99)
        grp2_layout.addWidget(self.spn_wor_limit)

        self._lbl_min_fluid = QLabel("Мин. добыча нефти, т/мес:")
        grp2_layout.addWidget(self._lbl_min_fluid)
        self.spn_min_oil = QSpinBox()
        self.spn_min_oil.setRange(0, 99999)
        self.spn_min_oil.setValue(30)
        grp2_layout.addWidget(self.spn_min_oil)

        grp2_layout.addWidget(QLabel("Осреднение на прогноз (мес.):"))
        self.spn_n_avg = QSpinBox()
        self.spn_n_avg.setRange(1, 120)
        self.spn_n_avg.setValue(1)
        self.spn_n_avg.setToolTip(
            "1 — используется последний месяц (default).\n"
            "N > 1 — прогноз стартует со средней добычи за последние N месяцев."
        )
        grp2_layout.addWidget(self.spn_n_avg)

        # DCA mode selector (visible only for DCA family)
        self._lbl_dca_mode = QLabel("Режим DCA:")
        grp2_layout.addWidget(self._lbl_dca_mode)
        self.cmb_dca_mode = QComboBox()
        self.cmb_dca_mode.addItem("Добыча", "production")
        self.cmb_dca_mode.addItem("Дебит", "rate")
        self.cmb_dca_mode.setToolTip(
            "Добыча — падение месячной добычи (т/мес или м³/мес).\n"
            "Дебит — падение суточного дебита (т/сут или м³/сут);\n"
            "для прогноза используется КЭ (коэфф. эксплуатации)."
        )
        grp2_layout.addWidget(self.cmb_dca_mode)

        # Forecast start date
        grp2_layout.addWidget(QLabel("Дата начала прогноза:"))
        self.date_forecast = QDateEdit()
        self.date_forecast.setCalendarPopup(True)
        self.date_forecast.setDisplayFormat("dd.MM.yyyy")
        self.date_forecast.setDate(QDate.currentDate())
        self.date_forecast.setCorrectionMode(
            QDateEdit.CorrectionMode.CorrectToNearestValue
        )
        self.date_forecast.setToolTip(
            "Дата, с которой начинается прогноз.\n"
            "По умолчанию — последняя дата добычи.\n"
            "Вводите дату в формате дд.мм.гггг или выберите в календаре."
        )
        grp2_layout.addWidget(self.date_forecast)

        # Overlap mode
        grp2_layout.addWidget(QLabel("Пересечение с историей:"))
        self._rb_overlap_hist = QRadioButton("История")
        self._rb_overlap_fc   = QRadioButton("Прогноз")
        self._rb_overlap_hist.setChecked(True)
        self._rb_overlap_hist.setToolTip("В зоне пересечения использовать исторические данные.")
        self._rb_overlap_fc.setToolTip("В зоне пересечения использовать прогнозные данные.")
        overlap_row = QHBoxLayout()
        overlap_row.addWidget(self._rb_overlap_hist)
        overlap_row.addWidget(self._rb_overlap_fc)
        overlap_row.addStretch()
        grp2_layout.addLayout(overlap_row)

        layout.addWidget(grp2)

        # ── Action buttons ───────────────────────────────────────────────────
        self.btn_build = QPushButton("Построить прогноз")
        self.btn_build.setProperty("role", "primary")
        self.btn_edit  = QPushButton("Редактировать тренд")
        self.btn_edit.setCheckable(True)
        self.btn_edit.setEnabled(False)   # enabled after a trend is built
        self.btn_autofit = QPushButton("Автоподбор")
        self.btn_autofit_all = QPushButton("Автоподбор всех")
        self.btn_discard = QPushButton("Сбросить")
        self.btn_eraser = QPushButton("Ластик (исключить данные)")
        self.btn_eraser.setCheckable(True)
        layout.addWidget(self.btn_build)
        layout.addWidget(self.btn_edit)
        autofit_row = QHBoxLayout()
        autofit_row.addWidget(self.btn_autofit)
        autofit_row.addWidget(self.btn_autofit_all)
        layout.addLayout(autofit_row)
        layout.addWidget(self.btn_discard)
        layout.addWidget(self.btn_eraser)

        # ── Result display ───────────────────────────────────────────────────
        grp3 = QGroupBox("Результаты")
        grp3_layout = QVBoxLayout(grp3)
        self.txt_result = QTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setMinimumHeight(128)
        grp3_layout.addWidget(self.txt_result)
        layout.addWidget(grp3)

        layout.addStretch()

        # ── Connections ──────────────────────────────────────────────────────
        self.cmb_family.currentIndexChanged.connect(self._update_methods)
        self.btn_build.clicked.connect(self.build_requested.emit)
        self.btn_edit.toggled.connect(self.edit_toggled.emit)
        self.btn_autofit.clicked.connect(self.autofit_requested.emit)
        self.btn_autofit_all.clicked.connect(self.autofit_all_requested.emit)
        self.btn_discard.clicked.connect(self.discard_requested.emit)
        self.btn_eraser.toggled.connect(self.eraser_toggled.emit)

        # Initial population
        self._update_methods()
        self._update_dca_mode_visibility()

        from src.ui.help_support import set_control_tips
        self.setProperty("helpChapter", "forecasting")
        set_control_tips(self, {
            "cmb_family": "Выбрать тип модели: вытеснение, DCA или фракционный поток. F1 — порядок расчёта.",
            "cmb_method": "Выбрать метод внутри семейства. Подписи осей графика зависят от метода.",
            "spn_horizon": "Максимальное число месяцев прогноза; ограничения могут остановить его раньше.",
            "spn_wor_limit": "Порог остановки по воде / нефти (ВНФ, WOR). Это не доля обводнённости.",
            "spn_min_oil": "Порог остановки по месячной добыче нефти / газа, не по суточному дебиту.",
            "spn_n_avg": "Число последних месяцев для начальных условий прогноза.",
            "cmb_dca_mode": "Месячная добыча или суточный дебит для DCA.",
            "date_forecast": "Дата, относительно которой задаётся начало прогноза.",
            "_rb_overlap_hist": "Сохранять историю в зоне пересечения.",
            "_rb_overlap_fc": "Использовать прогноз в зоне пересечения.",
            "btn_build": "Подобрать тренд по выделенным точкам и построить прогноз для текущего метода.",
            "btn_edit": "После построения менять тренд маркерами или численно. Не поддерживается для логистической модели.",
            "btn_autofit": "Автоматически подобрать окно в конце истории и построить текущий метод.",
            "btn_autofit_all": "Рассчитать методы автоматически для текущей выборки. Результаты требуют проверки.",
            "btn_discard": "Сбросить результат текущего метода, тренд и контуры, не удаляя исходную историю.",
            "btn_eraser": "Обвести точки, исключаемые из подбора тренда. Исходные строки не удаляются.",
            "txt_result": "Параметры тренда, качество подбора и показатели текущего результата.",
        })

    # ── Public ───────────────────────────────────────────────────────────────

    def get_family_name(self) -> str:
        return self.cmb_family.currentText()

    def _active_families(self) -> dict[str, list]:
        """Return the family dict applicable for the current phase + water state."""
        if self._phase == "gas" or not self._has_water:
            return _DCA_ONLY
        return _FAMILIES

    def get_method_class(self):
        """Return the selected ForecastMethod *class*."""
        families = self._active_families()
        family = families.get(self.get_family_name(), [])
        idx = self.cmb_method.currentIndex()
        if 0 <= idx < len(family):
            return family[idx]
        return None

    def get_horizon(self) -> int:
        return self.spn_horizon.value()

    def get_wor_limit(self) -> float:
        return float(self.spn_wor_limit.value())

    def get_min_oil(self) -> float:
        return float(self.spn_min_oil.value())

    def get_n_avg(self) -> int:
        """Number of last months to average for forecast starting conditions.

        Always returns a value in [1, 120]; the spinbox enforces this range
        but this method clamps defensively in case of any unexpected state.
        """
        return max(1, min(120, int(self.spn_n_avg.value())))

    def get_forecast_date(self) -> QDate:
        """Return the selected forecast start date."""
        return self.date_forecast.date()

    def set_forecast_date(self, date: QDate) -> None:
        """Set the forecast start date without emitting signals."""
        self.date_forecast.blockSignals(True)
        self.date_forecast.setDate(date)
        self.date_forecast.blockSignals(False)

    def get_overlap_mode(self) -> str:
        """Return 'history' or 'forecast'."""
        return "forecast" if self._rb_overlap_fc.isChecked() else "history"

    def show_result(self, text: str) -> None:
        self.txt_result.setPlainText(text)

    def set_edit_enabled(self, enabled: bool) -> None:
        """Enable or disable the trend-edit button; uncheck it when disabling."""
        self.btn_edit.setEnabled(enabled)
        if not enabled:
            self.btn_edit.blockSignals(True)
            self.btn_edit.setChecked(False)
            self.btn_edit.blockSignals(False)

    def set_phase(self, phase: str) -> None:
        """Switch visible method families based on the forecasting phase.

        "gas" → only DCA families shown; other families hidden.
        "oil" → all families shown.
        """
        if phase == self._phase:
            return
        self._phase = phase
        families = self._active_families()
        current_family = self.cmb_family.currentText()
        self.cmb_family.blockSignals(True)
        self.cmb_family.clear()
        self.cmb_family.addItems(list(families.keys()))
        # Restore previous selection when still valid
        idx = self.cmb_family.findText(current_family)
        self.cmb_family.setCurrentIndex(max(0, idx))
        self.cmb_family.blockSignals(False)
        self._update_methods()
        # Update labels
        if phase == "gas":
            self._lbl_min_fluid.setText("Мин. добыча газа, м\u00b3/мес:")
            self._lbl_wor.setText("Предел ВНФ (WOR):")
            self._lbl_wor.setVisible(False)
            self.spn_wor_limit.setVisible(False)
        else:
            self._lbl_min_fluid.setText("Мин. добыча нефти, т/мес:")
            self._lbl_wor.setText("Предел ВНФ (WOR):")
            self._lbl_wor.setVisible(True)
            self.spn_wor_limit.setVisible(True)

    def get_phase(self) -> str:
        """Return the currently active phase."""
        return self._phase

    def set_has_water(self, has_water: bool) -> None:
        """Restrict to DCA-only when the dataset has no water column."""
        if has_water == self._has_water:
            return
        self._has_water = has_water
        families = self._active_families()
        current_family = self.cmb_family.currentText()
        self.cmb_family.blockSignals(True)
        self.cmb_family.clear()
        self.cmb_family.addItems(list(families.keys()))
        idx = self.cmb_family.findText(current_family)
        self.cmb_family.setCurrentIndex(max(0, idx))
        self.cmb_family.blockSignals(False)
        self._update_methods()

    def get_dca_mode(self) -> str:
        """Return 'production' or 'rate'."""
        return self.cmb_dca_mode.currentData() or "production"

    def set_dca_mode(self, mode: str) -> None:
        """Set the DCA mode combobox without emitting signals."""
        idx = self.cmb_dca_mode.findData(mode)
        if idx >= 0:
            self.cmb_dca_mode.blockSignals(True)
            self.cmb_dca_mode.setCurrentIndex(idx)
            self.cmb_dca_mode.blockSignals(False)

    # ── Slots ────────────────────────────────────────────────────────────────

    def _update_methods(self) -> None:
        self.cmb_method.clear()
        families = self._active_families()
        family = families.get(self.get_family_name(), [])
        for cls in family:
            self.cmb_method.addItem(cls().get_name())
        self._update_dca_mode_visibility()

    def _update_dca_mode_visibility(self) -> None:
        is_dca = self.get_family_name() == "Кривые падения добычи (DCA)"
        self._lbl_dca_mode.setVisible(is_dca)
        self.cmb_dca_mode.setVisible(is_dca)
