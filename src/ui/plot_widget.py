"""Matplotlib canvas widget with interactive lasso selection."""

from __future__ import annotations

from src.ui.themed_plot import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import LassoSelector
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.ui.hover_tooltip import install_hover_tooltip
from src.ui.legend_helper import fit_legend


class PlotWidget(QWidget):
    """Embeds a Matplotlib figure inside a Qt widget.

    Provides:
    - ``ax`` — main axes for plotting.
    - ``enable_lasso_selector(callback)`` — free-draw polygon point selection.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 5), tight_layout=True)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        self._lasso: LassoSelector | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        install_hover_tooltip(self.canvas, self.figure)
        self.setProperty("helpChapter", "plotting")
        self.canvas.setToolTip("Обведите точки левой кнопкой для подбора тренда. Отключите Pan / Zoom перед выделением. F1 — справка.")

    # ── Public API ───────────────────────────────────────────────────────────────────

    def clear(self) -> None:
        # Disconnect stale lasso before wiping axes so it can't fire on dead axes
        if self._lasso is not None:
            try:
                self._lasso.set_active(False)
            except Exception:
                pass
            self._lasso = None
        # Clear the whole figure (removes primary axis + any twinx axes) then
        # recreate the primary axis so self.ax is always a fresh subplot.
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.canvas.draw_idle()

    def redraw(self) -> None:
        fit_legend(self.ax)
        self.canvas.draw_idle()

    def enable_lasso_selector(self, callback) -> None:
        """Activate freehand lasso selector.

        *callback(vertices)* is called when the user finishes drawing;
        *vertices* is a list of ``(x, y)`` coordinate pairs forming the polygon.
        """
        self._lasso = LassoSelector(
            self.ax,
            callback,
            useblit=True,
            props=dict(color="tab:blue", linewidth=1.5, linestyle="--"),
        )

    def disable_lasso_selector(self) -> None:
        if self._lasso is not None:
            self._lasso.set_active(False)
            self._lasso = None
