"""Themed Matplotlib canvas shared by every embedded plot and image export."""

from __future__ import annotations

from weakref import WeakKeyDictionary

from matplotlib import colors as mcolors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as _Canvas, NavigationToolbar2QT as _Toolbar
from matplotlib.text import Text
from matplotlib.lines import Line2D
from PySide6.QtCore import QEvent

from src.ui.theme import COLORS, get_theme_manager

_TEXT_COLORS = WeakKeyDictionary()
_LINE_COLORS = WeakKeyDictionary()


def style_figure(figure, colors):
    figure.set_facecolor(colors["figure"])
    for ax in figure.axes:
        ax.set_facecolor(colors["plot"])
        ax.tick_params(which="both", colors=colors["muted"])
        for spine in ax.spines.values():
            spine.set_edgecolor(colors["border"])
        for grid in (*ax.get_xgridlines(), *ax.get_ygridlines()):
            grid.set_color(colors["grid"])
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(colors["surface"])
            legend.get_frame().set_edgecolor(colors["border"])
    for text in figure.findobj(match=Text):
        # Adapt neutral labels while retaining explicit semantic series colors.
        color = text.get_color()
        previous = _TEXT_COLORS.get(text)
        if previous and color == previous[1]:
            original = previous[0]
        else:
            original = color
        try:
            rgb = mcolors.to_rgb(original)
        except ValueError:
            continue
        if max(rgb) - min(rgb) < 0.12:
            text.set_color(colors["text"])
            _TEXT_COLORS[text] = (original, colors["text"])
        box = text.get_bbox_patch()
        if box is not None:
            box.set_facecolor(colors["surface"])
            box.set_edgecolor(colors["border"])
    # Black P50/trend lines and their legend handles otherwise disappear on grey.
    for line in figure.findobj(match=Line2D):
        color = line.get_color()
        previous = _LINE_COLORS.get(line)
        original = previous[0] if previous and color == previous[1] else color
        try:
            rgb = mcolors.to_rgb(original)
        except ValueError:
            continue
        if max(rgb) - min(rgb) < 0.06 and max(rgb) < 0.35:
            line.set_color(colors["text"])
            _LINE_COLORS[line] = (original, colors["text"])


class FigureCanvasQTAgg(_Canvas):
    def __init__(self, figure):
        super().__init__(figure)
        self._theme = get_theme_manager()
        if self._theme:
            self._theme.canvases.add(self)
        self._apply_theme()

    def _apply_theme(self):
        style_figure(self.figure, self._theme.colors if self._theme else COLORS["light"])

    def draw(self):
        self._apply_theme()
        return super().draw()

    def print_figure(self, *args, **kwargs):
        self._apply_theme()
        return super().print_figure(*args, **kwargs)


class NavigationToolbar2QT(_Toolbar):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from src.ui.help_support import set_tip
        for name, text in {
            "home": "Вернуть исходный вид графика.",
            "back": "Вернуться к предыдущему масштабу / положению.",
            "forward": "Повторить переход к следующему виду.",
            "pan": "Перемещать график мышью. Отключите перед рисованием контуров.",
            "zoom": "Увеличить выбранный прямоугольник. Отключите перед рисованием контуров.",
            "configure_subplots": "Настроить поля и расположение областей графика.",
            "edit_parameters": "Настроить оси, подписи и отображение серий.",
            "save_figure": "Сохранить изображение текущего графика.",
        }.items():
            if name in self._actions:
                set_tip(self._actions[name], text)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "_actions"):
            for _, _, image, callback in self.toolitems:
                if image and callback in self._actions:
                    self._actions[callback].setIcon(self._icon(image + ".png"))
