import os
import re
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from src.data.loader import recompute_derived
from src.data.models import (
    COL_DATE, COL_GAS, COL_HOURS_WORK, COL_OIL, COL_WATER, COL_WELL,
    ForecastScenario,
)
from src.ui.help_content import CHAPTERS, CHAPTER_BY_KEY
from src.ui.help_dialog import HelpDialog
from src.ui.help_support import install_help, set_control_tips, show_help
from src.ui.main_window import MainWindow
from src.ui.theme import get_theme_manager


def sample_data():
    return recompute_derived(pd.DataFrame([
        {COL_WELL: well, COL_DATE: date, COL_OIL: 100.0, COL_WATER: 20.0,
         COL_GAS: 1000.0, COL_HOURS_WORK: 600.0}
        for well in ("A", "B", "C")
        for date in pd.date_range("2023-01-01", periods=6, freq="MS")
    ]))


class HelpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def widget(self, widget):
        def dispose():
            widget.hide()
            widget.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.addCleanup(dispose)
        return widget

    def main_window(self):
        main = self.widget(MainWindow())
        main._updater.stop()
        return main

    def activate(self, widget, focus=None):
        widget.show()
        widget.activateWindow()
        if focus:
            focus.setFocus()
        self.app.processEvents()
        QTest.qWait(30)

    def test_chapters_have_unique_keys_and_valid_internal_links(self):
        self.assertGreaterEqual(len(CHAPTERS), 18)
        self.assertEqual(len(CHAPTERS), len(CHAPTER_BY_KEY))
        for chapter in CHAPTERS:
            self.assertGreater(len(chapter.search_text), 200)
            for target in re.findall(r'href="help:([^"]+)"', chapter.html):
                self.assertIn(target, CHAPTER_BY_KEY)

    def test_navigation_and_internal_links(self):
        help_window = self.widget(HelpDialog("forecasting"))
        self.assertEqual(help_window.current_chapter, "forecasting")
        self.assertIn("Построение прогноза", help_window.browser.toPlainText())
        help_window._follow_link(QUrl("help:scenarios"))
        self.assertEqual(help_window.current_chapter, "scenarios")
        self.assertIn("По скважинам", help_window.browser.toPlainText())
        help_window._follow_link(QUrl("https://example.com"))
        help_window._follow_link(QUrl("file:///C:/unrelated.txt"))
        help_window._follow_link(QUrl("help:missing"))
        self.assertEqual(help_window.current_chapter, "scenarios")
        self.assertFalse(help_window.browser.openExternalLinks())

    def test_search_matches_body_and_ignores_case_and_yo(self):
        help_window = self.widget(HelpDialog())
        help_window.search.setText("искусственные нули")
        self.assertFalse(help_window._items["vintage"].isHidden())
        self.assertTrue(help_window._items["chan"].isHidden())
        help_window.search.setText("помесячная")
        self.assertFalse(help_window._items["vintage"].isHidden())
        help_window.search.setText("ПРИВЕДЕННАЯ")
        self.assertFalse(help_window._items["alignment"].isHidden())
        help_window.search.clear()
        self.assertTrue(all(not item.isHidden() for item in help_window._items.values()))

    def test_no_results_and_opening_filtered_out_chapter(self):
        help_window = self.widget(HelpDialog())
        help_window.search.setText("nonexistent-zqxv")
        self.assertIsNone(help_window.current_chapter)
        self.assertIn("Ничего не найдено", help_window.browser.toPlainText())
        help_window.show_chapter("vintage")
        self.assertEqual(help_window.current_chapter, "vintage")
        self.assertEqual(help_window.search.text(), "")
        self.assertFalse(help_window._items["vintage"].isHidden())

    def test_main_menu_opens_chapter_and_reuses_help_without_dirtying_project(self):
        main = self.main_window()
        baseline = main._project_snapshot()
        menu = next(action.menu() for action in main.menuBar().actions() if action.text() == "Справка")
        menu.actions()[2].trigger()
        dialog = main._help_dialog
        self.assertEqual(dialog.current_chapter, "scenarios")
        dialog.close()
        menu.actions()[4].trigger()
        self.assertIs(main._help_dialog, dialog)
        self.assertEqual(dialog.current_chapter, "vintage")
        self.assertEqual(main._project_snapshot(), baseline)
        dialog.close()

    def test_f1_uses_main_panel_focus(self):
        main = self.main_window()
        self.activate(main, main.method_panel.cmb_method)
        QTest.keyClick(main.method_panel.cmb_method, Qt.Key.Key_F1)
        self.app.processEvents()
        self.assertEqual(main._help_dialog.current_chapter, "forecasting")
        main._help_dialog.close()
        self.activate(main, main.data_panel.well_list)
        QTest.keyClick(main.data_panel.well_list, Qt.Key.Key_F1)
        self.app.processEvents()
        self.assertEqual(main._help_dialog.current_chapter, "selection")
        main._help_dialog.close()

    def test_f1_in_child_dialog_does_not_open_main_window_help(self):
        from src.ui.well_vintage_dialog import WellVintageDialog
        main = self.main_window()
        self.activate(main)
        vintage = self.widget(WellVintageDialog(sample_data(), parent=main))
        self.activate(vintage, vintage._lst)
        QTest.keyClick(vintage._lst, Qt.Key.Key_F1)
        self.app.processEvents()
        self.assertEqual(vintage._help_dialog.current_chapter, "vintage")
        self.assertFalse(hasattr(main, "_help_dialog"))
        vintage._help_dialog.close()

    def test_modal_dialog_can_open_and_search_its_help(self):
        from src.ui.reservoir_data_dialog import ReservoirDataDialog
        main = self.main_window()
        modal = self.widget(ReservoirDataDialog([ForecastScenario(name="Test")], parent=main))
        modal.setModal(True)
        self.activate(modal)
        modal._help_button.click()
        self.app.processEvents()
        help_window = modal._help_dialog
        self.assertEqual(help_window.current_chapter, "reservoir")
        self.activate(help_window, help_window.browser)
        QTest.keyClick(help_window.browser, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
        self.app.processEvents()
        self.assertTrue(help_window.search.hasFocus())
        QTest.keyClick(help_window.search, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(help_window.isVisible())
        self.assertTrue(modal.isVisible())

    def test_main_controls_and_toolbar_have_explanatory_tips(self):
        main = self.main_window()
        for panel in (main.data_panel, main.method_panel):
            for button in panel.findChildren(QPushButton):
                self.assertTrue(button.toolTip(), button.text())
            for name in ("cmb_method", "spn_horizon", "spn_wor_limit", "spn_min_oil"):
                if hasattr(panel, name):
                    self.assertTrue(getattr(panel, name).toolTip(), name)
        for name in ("home", "pan", "zoom", "save_figure"):
            self.assertTrue(main.plot_widget.toolbar._actions[name].statusTip())
        old_tip = main.method_panel.spn_n_avg.toolTip()
        set_control_tips(main.method_panel, {"spn_n_avg": "Replacement"})
        self.assertEqual(main.method_panel.spn_n_avg.toolTip(), old_tip)

    def test_help_installation_is_idempotent_and_invalid_chapters_fail(self):
        from src.ui.summary_dialog import ForecastSummaryDialog
        dialog = self.widget(ForecastSummaryDialog({}))
        count = len(dialog.findChildren(QPushButton))
        install_help(dialog, "comparison")
        self.assertEqual(len(dialog.findChildren(QPushButton)), count)
        with self.assertRaises(ValueError):
            show_help(dialog, "missing")

    def test_help_renders_in_both_themes(self):
        help_window = self.widget(HelpDialog("alignment"))
        manager = get_theme_manager()
        original = manager.mode
        try:
            for theme in ("dark", "light"):
                manager.set_mode(theme, persist=False)
                self.activate(help_window)
                self.assertEqual(help_window.current_chapter, "alignment")
                self.assertIn("P10", help_window.browser.toPlainText())
                self.assertFalse(help_window.grab().isNull())
        finally:
            manager.set_mode(original, persist=False)

    def test_all_analysis_windows_have_correct_contextual_chapters(self):
        from src.ui.chan_plot_dialog import ChanPlotDialog
        from src.ui.data_import_dialog import DataImportDialog
        from src.ui.export_data_dialog import ExportDataDialog
        from src.ui.forecast_inspector_dialog import ForecastInspectorDialog
        from src.ui.forecast_plots_dialog import ForecastPlotsDialog
        from src.ui.object_info_dialog import ObjectInfoDialog
        from src.ui.production_distribution_dialog import ProductionDistributionDialog
        from src.ui.sqlite_import_dialog import SQLiteImportDialog
        from src.ui.well_alignment_dialog import WellAlignmentDialog
        from src.ui.well_analysis_scenario_dialog import WellAnalysisScenarioDialog
        from src.ui.well_coords_dialog import WellCoordsDialog
        from src.ui.well_criteria_dialog import WellCriteriaDialog
        from src.ui.well_location_dialog import WellLocationDialog
        from src.ui.well_vintage_dialog import WellVintageDialog
        data = sample_data()
        scenarios = [ForecastScenario(name="Test")]
        factories = [
            (lambda: WellAlignmentDialog(data), "alignment"),
            (lambda: WellVintageDialog(data), "vintage"),
            (lambda: ForecastInspectorDialog(scenarios, 0), "scenarios"),
            (lambda: WellAnalysisScenarioDialog([], 0), "analysis_scenarios"),
            (lambda: ChanPlotDialog(data), "chan"),
            (lambda: ProductionDistributionDialog(data), "distribution"),
            (lambda: WellLocationDialog({}), "maps"),
            (lambda: WellCoordsDialog(), "maps"),
            (lambda: WellCriteriaDialog(data), "selection"),
            (lambda: ObjectInfoDialog(data, ["A"]), "dashboard"),
            (lambda: ForecastPlotsDialog({}), "comparison"),
            (lambda: ExportDataDialog(scenarios), "export"),
            (lambda: SQLiteImportDialog(), "import"),
            (lambda: DataImportDialog(data), "import"),
        ]
        for factory, chapter in factories:
            with self.subTest(chapter=chapter, factory=factory):
                dialog = self.widget(factory())
                self.assertEqual(dialog._help_chapter, chapter)
                dialog._help_button.click()
                self.assertEqual(dialog._help_dialog.current_chapter, chapter)
                dialog._help_dialog.close()
