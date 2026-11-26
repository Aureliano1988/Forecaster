import unittest
import warnings
import sqlite3
from contextlib import closing

import pandas as pd

from src.data.loader import _parse_dates, apply_manual_mapping
from src.data.models import COL_DATE, COL_OIL, COL_WELL


class DateParsingTests(unittest.TestCase):
    def test_iso_months_are_not_reinterpreted_as_january_days(self):
        values = [f"2023-{month:02d}-01" for month in range(1, 13)]
        result = _parse_dates(pd.DataFrame({COL_DATE: values}))[COL_DATE]
        self.assertEqual(result.dt.month.tolist(), list(range(1, 13)))
        self.assertEqual(result.dt.day.tolist(), [1] * 12)

    def test_russian_dates_remain_day_first(self):
        result = _parse_dates(pd.DataFrame({COL_DATE: ["01.02.2023", "15.03.2023"]}))[COL_DATE]
        self.assertEqual(result.tolist(), [pd.Timestamp("2023-02-01"), pd.Timestamp("2023-03-15")])

    def test_mixed_iso_russian_and_invalid_dates(self):
        values = ["2023-02-01", "01.03.2023", "2023/04/01", None, "not a date", "2023-02-30"]
        result = _parse_dates(pd.DataFrame({COL_DATE: values}))[COL_DATE]
        self.assertEqual(result.iloc[:3].dt.month.tolist(), [2, 3, 4])
        self.assertTrue(result.iloc[3:].isna().all())

    def test_us_dates_with_unambiguous_month_first_values(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = _parse_dates(pd.DataFrame({COL_DATE: ["11/25/2023", "12/26/2023"]}))[COL_DATE]
        self.assertEqual(result.dt.month.tolist(), [11, 12])
        self.assertEqual(result.dt.day.tolist(), [25, 26])

    def test_datetime_series_are_preserved(self):
        values = pd.date_range("2023-01-01", periods=12, freq="MS")
        result = _parse_dates(pd.DataFrame({COL_DATE: values}))[COL_DATE]
        self.assertEqual(result.tolist(), list(values))

    def test_sqlite_style_mapping_keeps_all_twelve_months(self):
        raw = pd.DataFrame({
            "Date": [f"2023-{month:02d}-01" for month in range(1, 13)],
            "Well": ["A"] * 12, "Oil_T": list(range(1, 13)),
        })
        frame = apply_manual_mapping(raw, {"Date": COL_DATE, "Well": COL_WELL, "Oil_T": COL_OIL})
        self.assertEqual(frame[COL_DATE].dt.month.tolist(), list(range(1, 13)))

    def test_real_sqlite_query_keeps_all_twelve_production_months(self):
        from src.data.sqlite_loader import build_dataframe_for_objects
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.executescript("""
                CREATE TABLE DW_WELLS (WELL_ID INTEGER, WELL_NAME TEXT);
                INSERT INTO DW_WELLS VALUES (1, 'A');
                CREATE TABLE DW_MTH_OP_RAP (
                    DT TEXT, WELL_ID INTEGER, OBJECT_ID INTEGER, OIL_T REAL,
                    WAT_LIQ_INJ_T REAL, WAT_LIQ_INJ_M3 REAL,
                    GAS_NAT_M3 REAL, GAS_COND_T REAL, WORKTIME REAL
                );
            """)
            connection.executemany(
                "INSERT INTO DW_MTH_OP_RAP VALUES (?, 1, 1, 100, 50, 0, 1000, 0, 600)",
                [(f"2023-{month:02d}-01",) for month in range(1, 13)],
            )
            frame, _, _ = build_dataframe_for_objects(
                connection, [{"object_id": 1, "object_name": "Test", "oilfield_name": "Field"}],
                include_coords=False,
            )
        self.assertEqual(frame[COL_DATE].dt.month.tolist(), list(range(1, 13)))
