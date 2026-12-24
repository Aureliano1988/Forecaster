"""Explicit per-window help entry points and shared control explanations."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton

from src.ui.help_content import CHAPTER_BY_KEY

COMMON_BUTTON_TIPS = {
    "Все": "Выбрать все элементы в соответствующем списке.",
    "Снять": "Очистить выделение в соответствующем списке.",
    "Закрыть": "Закрыть это окно и вернуться к предыдущему.",
    "Список из файла…": "Выбрать скважины по текстовому файлу: одно имя на строку.",
    "Список…": "Выбрать скважины по текстовому списку имён.",
    "Выбрать по критерию…": "Отобрать скважины по показателям истории добычи.",
    "Копировать график": "Скопировать изображение текущего графика в буфер обмена.",
    "Сохранить картинку…": "Сохранить график текущего окна в выбранном формате.",
    "Скопировать данные": "Скопировать данные этого окна в табличном виде для вставки в Excel.",
    "Скопировать добычу": "Скопировать месячную добычу по годовым группам и суммарную добычу.",
    "Скопировать список": "Скопировать имена выбранных скважин и годы начала добычи.",
    "Копировать в буфер": "Скопировать таблицу с заголовками для вставки в Excel.",
}

MAIN_ACTION_TIPS = {
    "_on_load": "Загрузить историю из одного или нескольких CSV / Excel с назначением столбцов.",
    "_on_load_sqlite": "Открыть SQLite и выбрать месторождения и объекты для загрузки истории.",
    "_on_load_project": "Открыть проект .fcst и перечитать его исходные файлы / базу.",
    "_on_save": "Сохранить сценарии, результаты и ссылки на источники в текущий .fcst.",
    "_on_save_as": "Сохранить проект в другом файле .fcst.",
    "_on_close_project": "Закрыть текущий проект с запросом сохранения изменений.",
    "_on_project_info": "Показать сведения о текущем проекте и источниках данных.",
    "_on_export_plot": "Сохранить центральный график в PNG или SVG.",
    "_on_export_forecast": "Выгрузить результат текущего метода в выбранный табличный файл.",
    "close": "Выйти из приложения с проверкой несохранённых изменений.",
    "_on_forecast_inspector": "Создать, активировать и организовать сценарии прогнозов.",
    "_on_enter_reservoir_data": "Задать STOIIP / HCPV проекта и сценариев для КИН и HCPVI.",
    "_on_forecast_summary": "Сравнить рассчитанные методы в сводной таблице.",
    "_on_forecast_plots": "Сравнить методы или сценарии на графиках с выбором осей и показателей.",
    "_on_object_info": "Открыть историю и основные показатели выбранных скважин.",
    "_on_export_data": "Собрать сводную таблицу по сценариям и скопировать её в Excel.",
    "_on_well_alignment": "Совместить профили скважин по началу добычи и рассчитать P10/P50/P90.",
    "_on_well_vintage": "Показать месячную добычу по годовым группам начала и число скважин по годам.",
    "_on_prod_distribution": "Построить гистограмму показателя по скважинам.",
    "_on_chan_plot": "Показать ВНФ и производную во времени на диагностическом графике Чена.",
    "_on_load_well_coords": "Выбрать файл координат, разделители и столбцы скважина / X / Y.",
    "_on_show_wells": "Показать расположение скважин по доступным координатам.",
}


def set_tip(control, text):
    control.setToolTip(text)
    control.setStatusTip(text)
    control.setWhatsThis(text)
    if hasattr(control, "setAccessibleDescription"):
        control.setAccessibleDescription(text)


def set_control_tips(owner, tips):
    """Missing attributes are errors, so renamed controls cannot silently lose help."""
    for name, text in tips.items():
        control = getattr(owner, name)
        set_tip(control, control.toolTip() or text)


def show_help(window, chapter=None):
    if chapter is None:
        chapter = getattr(window, "_help_chapter", "quickstart")
        focus = QApplication.focusWidget()
        while focus is not None and focus.window() is window:
            if focus.property("helpChapter"):
                chapter = focus.property("helpChapter")
                break
            focus = focus.parentWidget()
    if chapter not in CHAPTER_BY_KEY:
        raise ValueError(f"Unknown help chapter: {chapter}")
    from src.ui.help_dialog import HelpDialog
    dialog = getattr(window, "_help_dialog", None)
    if dialog is None:
        dialog = HelpDialog(chapter, parent=window)
        window._help_dialog = dialog
    else:
        dialog.show_chapter(chapter)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def install_help(window, chapter, *, add_button=True):
    if chapter not in CHAPTER_BY_KEY:
        raise ValueError(f"Unknown help chapter: {chapter}")
    if hasattr(window, "_help_shortcut"):
        return
    window._help_chapter = chapter
    window._help_shortcut = QShortcut(QKeySequence("F1"), window)
    window._help_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    window._help_shortcut.activated.connect(lambda: show_help(window))
    for button in window.findChildren(QPushButton):
        if not button.toolTip() and button.text() in COMMON_BUTTON_TIPS:
            set_tip(button, COMMON_BUTTON_TIPS[button.text()])
    if add_button:
        row = QHBoxLayout()
        row.addStretch()
        window._help_button = QPushButton("Справка")
        window._help_button.setAutoDefault(False)
        set_tip(window._help_button, f"Открыть главу «{CHAPTER_BY_KEY[chapter].title}». F1.")
        window._help_button.clicked.connect(lambda: show_help(window, chapter))
        row.addWidget(window._help_button)
        window.layout().addLayout(row)
