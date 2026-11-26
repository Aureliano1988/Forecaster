import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.path import Path
from PySide6.QtWidgets import QApplication

from src.data.models import (
    COL_DATE, COL_GAS, COL_OIL, COL_WATER, COL_WELL, COL_WORK_TYPE, WORK_TYPE_OIL,
)
from src.ui.well_vintage_dialog import WellVintageDialog


class WellVintageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, rows):
        frame = pd.DataFrame(rows, columns=[COL_WELL, COL_DATE, COL_OIL, COL_GAS, COL_WATER])
        frame[COL_DATE] = pd.to_datetime(frame[COL_DATE])
        frame[COL_WORK_TYPE] = WORK_TYPE_OIL
        dialog = WellVintageDialog(frame)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_report_days_in_same_month_do_not_fragment_the_stack(self):
        dialog = self.dialog([
            ("A", "2020-12-31", 100, 1000, 20),
            ("A", "2021-01-01", 80, 800, 40),
            ("A", "2021-01-31", 20, 200, 10),
            ("B", "2021-01-15", 200, 2000, 100),
            ("A", "2021-02-01", 90, 900, 45),
            ("B", "2021-02-28", 180, 1800, 90),
        ])
        dates, layers = dialog._build_vintage_data(["A", "B"])
        self.assertEqual(dates, list(pd.date_range("2020-12-01", "2021-02-01", freq="MS")))
        np.testing.assert_array_equal(layers[2020], [100, 100, 90])
        np.testing.assert_array_equal(layers[2021], [0, 200, 180])
        np.testing.assert_array_equal(sum(layers.values()), [100, 300, 270])

    def test_unreported_months_do_not_introduce_artificial_zeros(self):
        dialog = self.dialog([
            ("A", "2021-01-01", 100, 1000, 10),
            ("A", "2021-03-31", 80, 800, 20),
        ])
        dates, layers = dialog._build_vintage_data(["A"])
        self.assertEqual(dates, [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-03-01")])
        np.testing.assert_array_equal(layers[2021], [100, 80])

    def test_annual_observations_form_connected_stacked_areas(self):
        dialog = self.dialog([
            ("A", "2020-01-01", 100, 1000, 20),
            ("A", "2021-01-01", 80, 800, 40),
            ("B", "2021-01-01", 200, 2000, 100),
            ("A", "2022-01-01", 60, 600, 60),
            ("B", "2022-01-01", 150, 1500, 120),
        ])
        dates, layers = dialog._build_vintage_data(["A", "B"])
        self.assertEqual(dates, list(pd.date_range("2020-01-01", "2022-01-01", freq="YS")))
        np.testing.assert_array_equal(layers[2020], [100, 80, 60])
        np.testing.assert_array_equal(layers[2021], [0, 200, 150])
        dialog._lst.selectAll()
        polygons = dialog._fig.axes[0].collections
        self.assertEqual(len(polygons), 2)
        for polygon in polygons:
            paths = polygon.get_paths()
            self.assertEqual(len(paths), 1)
            self.assertEqual(np.count_nonzero(paths[0].codes == Path.MOVETO), 1)
            np.testing.assert_array_equal(
                np.unique(paths[0].vertices[:, 0]), mdates.date2num(dates),
            )
        # A point between annual observations must lie inside the top layer:
        # this distinguishes a connected filled area from isolated yearly spikes.
        midpoint = mdates.date2num(pd.Timestamp("2021-07-01"))
        self.assertTrue(polygons[1].get_paths()[0].contains_point((midpoint, 150)))
        dialog._copy_data()
        self.assertEqual(len(self.app.clipboard().text().splitlines()), 4)

    def test_explicit_zero_production_is_preserved(self):
        dialog = self.dialog([
            ("A", "2021-01-01", 100, 1000, 10),
            ("A", "2021-02-01", 0, 0, 0),
            ("A", "2021-03-01", 80, 800, 20),
        ])
        dates, layers = dialog._build_vintage_data(["A"])
        self.assertEqual(len(dates), 3)
        np.testing.assert_array_equal(layers[2021], [100, 0, 80])

    def test_single_month_has_visible_area(self):
        dialog = self.dialog([("A", "2021-01-15", 100, 1000, 20)])
        ax = dialog._fig.axes[0]
        dialog._draw_production(ax, ["A"])
        vertices = ax.collections[0].get_paths()[0].vertices
        self.assertGreater(np.ptp(vertices[:, 0]), 0)
        self.assertEqual(np.max(vertices[:, 1]), 100)

    def test_gas_phase_uses_monthly_dates_and_gas_vintage(self):
        dialog = self.dialog([
            ("A", "2020-12-15", 100, 0, 10),
            ("A", "2021-01-10", 90, 1000, 20),
            ("B", "2021-01-31", 0, 2000, 10),
        ])
        dialog._cmb_phase.setCurrentIndex(1)
        dates, layers = dialog._build_vintage_data(["A", "B"])
        self.assertEqual(set(layers), {2021})
        np.testing.assert_array_equal(layers[2021], [0, 3000])
        self.assertTrue(all(date.day == 1 for date in dates))

    def test_clipboard_exports_the_same_monthly_totals(self):
        dialog = self.dialog([
            ("A", "2021-01-01", 100, 1000, 10),
            ("B", "2021-01-31", 200, 2000, 20),
        ])
        dialog._lst.selectAll()
        dialog._copy_data()
        lines = self.app.clipboard().text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1], "2021-01-01\t300\t300")
        self.assertEqual(len(dialog._fig.axes[0].collections), 1)

    def test_qo_wor_aggregates_report_days_before_computing_ratio(self):
        dialog = self.dialog([
            ("A", "2021-01-01", 100, 1000, 100),
            ("B", "2021-01-31", 200, 2000, 400),
            ("A", "2021-02-01", 90, 900, 90),
            ("B", "2021-02-28", 180, 1800, 360),
        ])
        ax = dialog._fig.axes[0]
        dialog._draw_qo_wor(ax, ["A", "B"])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [300, 570])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [500 / 300, 450 / 270])

    def test_chronological_order_selection_and_work_type_filter(self):
        dialog = self.dialog([
            ("A", "2022-02-28", 80, 800, 20),
            ("A", "2022-01-15", 100, 1000, 10),
            ("B", "2020-01-01", 200, 2000, 40),
        ])
        dates, layers = dialog._build_vintage_data(["A"])
        self.assertEqual(list(layers), [2022])
        np.testing.assert_array_equal(layers[2022], [100, 80])
        self.assertLess(dates[0], dates[1])
        dialog._df.loc[dialog._df[COL_WELL] == "B", COL_WORK_TYPE] = "НАГ"
        dialog._build_cache()
        self.assertNotIn("B", dialog._vintage_cache)
        self.assertIsNone(dialog._build_vintage_data([]))

    def test_imported_months_stay_monthly_but_well_counts_are_annual(self):
        from src.data.loader import apply_manual_mapping
        rows = [
            {"Date": f"2023-{month:02d}-01", "Well": "A", "Oil": month}
            for month in range(1, 13)
        ] + [
            {"Date": f"2024-{month:02d}-01", "Well": well, "Oil": month * 10}
            for month in range(1, 13) for well in ("A", "B", "C")
        ]
        frame = apply_manual_mapping(
            pd.DataFrame(rows), {"Date": COL_DATE, "Well": COL_WELL, "Oil": COL_OIL},
        )
        dialog = WellVintageDialog(frame)
        self.addCleanup(dialog.deleteLater)
        dates, layers = dialog._build_vintage_data(["A", "B", "C"])
        self.assertEqual(len(dates), 24)
        self.assertEqual(set(layers), {2023, 2024})
        np.testing.assert_array_equal(layers[2023][:12], np.arange(1, 13))
        np.testing.assert_array_equal(layers[2024][12:], np.arange(1, 13) * 20)
        dialog._lst.selectAll()
        dialog._canvas.draw()
        self.assertEqual(dialog._fig.axes[0].get_xlabel(), "Месяц добычи")
        self.assertTrue(any("." in label.get_text() for label in dialog._fig.axes[0].get_xticklabels()))
        dialog._copy_data()
        self.assertEqual(len(self.app.clipboard().text().splitlines()), 25)
        dialog._rb_well_count.setChecked(True)
        ax = dialog._fig.axes[0]
        self.assertEqual([bar.get_height() for bar in ax.patches], [1, 2])
        self.assertEqual([label.get_text() for label in ax.get_xticklabels()], ["2023", "2024"])
