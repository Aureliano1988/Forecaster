from contextlib import closing
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib.collections import LineCollection
import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication, QDialog, QListWidgetItem, QMessageBox

from src.data.models import COL_WELL, ForecastScenario
from src.data.spatial import (
    ContourPart, MapProject, MapSource, ReservoirContour, ReservoirMap, WellTop,
    build_map_sources, relocate_map_context,
)
from src.data.spatial_loader import decode_contour, load_reservoir_map
from src.data.spatial_service import SpatialService
from src.data.sqlite_loader import SQLiteLoaderError, build_dataframe_for_objects, open_connection
from src.export.exporter import load_fcst_file, save_fcst_file
from src.ui.main_window import MainWindow
from src.ui.reservoir_map_dialog import ReservoirMapDialog


OBJECTS = [
    {"object_id": 1, "object_name": "R1", "oilfield_id": 1, "oilfield_name": "Field"},
    {"object_id": 2, "object_name": "R2", "oilfield_id": 1, "oilfield_name": "Field"},
]


def make_database(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE DW_WELLS (WELL_ID INTEGER PRIMARY KEY, WELL_NAME TEXT);
            INSERT INTO DW_WELLS VALUES (1,'A'),(2,'A'),(3,'C'),(4,'Bad');
            CREATE TABLE DW_WELL_COORDS (
                OBJECT_ID INTEGER, WELL_ID INTEGER, NO INTEGER PRIMARY KEY, X REAL, Y REAL, UPSERTED_ON TEXT
            );
            INSERT INTO DW_WELL_COORDS VALUES
                (1,1,1,1,2,'2024/01/01'),(1,1,2,3,4,'2025/01/01'),
                (1,1,3,99,99,'invalid'),(2,2,4,8,9,'2025/01/01'),
                (1,3,5,0,7,'2025/01/01'),(1,4,6,0,0,'2025/01/01'),
                (1,4,7,NULL,10,'2025/01/01');
            CREATE TABLE DW_PR_COORDS (PROJECT_ID INTEGER, OBJECT_ID INTEGER, WELL_ID INTEGER,
                                       NO INTEGER, X REAL, Y REAL, UPSERTED_ON TEXT);
            CREATE TABLE DW_WELL_HEAD_COORDS (WELL_ID INTEGER, X0 REAL, Y0 REAL);
            INSERT INTO DW_WELL_HEAD_COORDS VALUES (4,100,200);
            CREATE TABLE DW_PROJECT (PROJECT_ID INTEGER PRIMARY KEY, PROJECT_NAME TEXT, PROJECT_DATE TEXT);
            INSERT INTO DW_PROJECT VALUES (10,'Project A','2024/01/01'),(20,'Project B','2020/01/01');
            CREATE TABLE DW_PR_LINE (LINE_ID INTEGER PRIMARY KEY, OBJECT_ID INTEGER, PROJECT_ID INTEGER,
                                    LINE_NAME TEXT, LINE_KIND INTEGER, COORDS BLOB);
            CREATE TABLE DW_PR_LINE_BIT (PROJECT_ID INTEGER, LINE_ID INTEGER, BIT_ID INTEGER PRIMARY KEY,
                                        BIT_ORD INTEGER, NCOUNT INTEGER, BCLOSED INTEGER);
            CREATE TABLE DW_MTH_OP_RAP (DT TEXT, WELL_ID INTEGER, OBJECT_ID INTEGER, OIL_T REAL,
                WAT_LIQ_INJ_T REAL, WAT_LIQ_INJ_M3 REAL, GAS_NAT_M3 REAL, GAS_COND_T REAL, WORKTIME REAL);
            INSERT INTO DW_MTH_OP_RAP VALUES
                ('2024-01-01',1,1,100,20,0,1000,0,600),
                ('2024-02-01',1,1,90,30,0,900,0,600),
                ('2024-01-01',2,2,200,40,0,2000,0,600);
        """)
        points = np.array([[100, 100], [110, 100], [100, 110], [200, 200], [210, 210]], dtype="<f8")
        for line_id, oid, pid in ((100, 1, 10), (200, 1, 20), (300, 2, 10)):
            db.execute("INSERT INTO DW_PR_LINE VALUES (?,?,?,?,?,?)",
                       (line_id, oid, pid, f"Line {line_id}", 2, points.tobytes()))
            # Insert out of order to prove BIT_ORD, not row order, determines partitioning.
            db.execute("INSERT INTO DW_PR_LINE_BIT VALUES (?,?,?,?,?,?)", (pid, line_id, line_id + 1, 1, 2, 0))
            db.execute("INSERT INTO DW_PR_LINE_BIT VALUES (?,?,?,?,?,?)", (pid, line_id, line_id, 0, 3, 1))
        db.commit()


class SpatialLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "Spatial test.db"
        make_database(self.path)
        self.source = MapSource("R1", path=str(self.path), object_id=1, objects=OBJECTS)

    def test_welltops_not_project_or_head_coordinates_and_valid_revisions(self):
        data = load_reservoir_map(self.source)
        self.assertEqual({well.well_id for well in data.wells}, {1, 3})
        well = next(w for w in data.wells if w.well_id == 1)
        self.assertEqual((well.x, well.y), (3, 4))
        self.assertEqual(next(w for w in data.wells if w.well_id == 3).x, 0)
        self.assertEqual(len(data.projects), 2)
        self.assertFalse(data.contours)
        self.assertTrue(any("Выберите проект" in warning for warning in data.warnings))

    def test_exact_reservoir_project_and_separate_closed_open_parts(self):
        data = load_reservoir_map(self.source, 10)
        self.assertEqual([line.line_id for line in data.contours], [100])
        first, second = data.contours[0].parts
        self.assertTrue(first.closed)
        self.assertFalse(second.closed)
        self.assertEqual(first.points.shape, (3, 2))
        np.testing.assert_array_equal(second.points, [[200, 200], [210, 210]])
        self.assertFalse(first.points.flags.writeable)

    def test_aliases_match_full_multiobject_import_even_when_mapping_second_reservoir(self):
        source = MapSource("R2", path=str(self.path), object_id=2, objects=OBJECTS)
        data = load_reservoir_map(source)
        self.assertEqual(data.wells[0].name, "A [R2]")
        self.assertEqual(data.project_id, 10)  # only one available project
        self.assertEqual([line.line_id for line in data.contours], [300])
        source.aliases = {"2": "Exact imported alias"}
        self.assertEqual(load_reservoir_map(source).wells[0].name, "Exact imported alias")

    def test_missing_spatial_tables_do_not_block_production(self):
        with closing(sqlite3.connect(self.path)) as db:
            for name in ("DW_WELL_COORDS", "DW_PR_LINE", "DW_PR_LINE_BIT", "DW_PR_COORDS"):
                db.execute("DROP TABLE " + name)
            db.commit()
        frame, _, _ = build_dataframe_for_objects(str(self.path), OBJECTS, include_coords=False)
        self.assertEqual(len(frame), 3)
        data = load_reservoir_map(self.source)
        self.assertFalse(data.wells)
        self.assertFalse(data.contours)
        self.assertTrue(any("DW_WELL_COORDS" in warning for warning in data.warnings))

    def test_invalid_contour_does_not_hide_other_lines_or_wells(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO DW_PR_LINE VALUES (101,1,10,'Bad line',2,?)", (b"broken",))
            db.commit()
        data = load_reservoir_map(self.source, 10)
        self.assertEqual(len(data.contours), 1)
        self.assertEqual(len(data.wells), 2)
        self.assertTrue(any("101" in warning for warning in data.warnings))

    def test_decode_rejects_bad_bytes_counts_and_nonfinite_values(self):
        good = np.array([[1, 2], [3, 4]], dtype="<f8").tobytes()
        for blob, bits in (
            (b"x", [{"NCOUNT": 2, "BCLOSED": 0}]),
            (good, []),
            (good, [{"NCOUNT": 1, "BCLOSED": 0}]),
            (good, [{"NCOUNT": -2, "BCLOSED": 0}]),
            (good, [{"NCOUNT": 2, "BCLOSED": 5}]),
            (np.array([[np.inf, 2]], dtype="<f8").tobytes(), [{"NCOUNT": 1, "BCLOSED": 0}]),
        ):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                decode_contour(blob, bits)

    def test_read_only_connection_and_nonexistent_path(self):
        with closing(open_connection(str(self.path))) as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("CREATE TABLE forbidden (x)")
        absent = self.path.parent / "absent.db"
        with self.assertRaises(SQLiteLoaderError):
            open_connection(str(absent))
        self.assertFalse(absent.exists())

    def test_cache_bounds_refresh_and_database_change_detection(self):
        service = SpatialService(max_entries=1)
        first = service.load(self.source, 10)
        self.assertIs(service.load(self.source, 10), first)
        service.load(self.source, 20)
        self.assertEqual(len(service._cache), 1)
        service.invalidate(self.source)
        self.assertFalse(service._cache)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE DW_WELL_COORDS SET X=42 WHERE NO=2")
            db.commit()
        changed = service.load(self.source, 10)
        self.assertEqual(next(w.x for w in changed.wells if w.well_id == 1), 42)

    def test_optional_context_roundtrip_and_relocation(self):
        context = {"source_key": self.source.key, "projects": {self.source.key: 20}}
        path = self.path.parent / "project.fcst"
        save_fcst_file(path, [ForecastScenario(name="Test")], map_context=context)
        self.assertEqual(load_fcst_file(path)["map_context"], context)
        relocated = relocate_map_context(context, self.source.path, str(self.path.parent / "moved.db"))
        self.assertNotEqual(relocated["source_key"], context["source_key"])
        self.assertEqual(list(relocated["projects"].values()), [20])
        legacy = json.loads(path.read_text("utf-8"))
        del legacy["map_context"]
        path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assertEqual(load_fcst_file(path)["map_context"], {})


class ReservoirMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def dialog(self, **kwargs):
        dialog = ReservoirMapDialog(**kwargs)
        def cleanup():
            dialog.close()
            dialog.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.addCleanup(cleanup)
        return dialog

    def data(self, source):
        contour = ReservoirContour(1, "Boundary", 2, (
            ContourPart(np.array([[100, 100], [110, 100], [100, 110]]), True),
            ContourPart(np.array([[200, 200], [210, 210]]), False),
        ))
        return ReservoirMap(source.key, (WellTop(1, "A", 1, 2), WellTop(2, "B", 3, 4)),
                            (contour,), (MapProject(10, "P1"), MapProject(20, "P2")))

    def test_combined_extents_no_segment_bridges_and_eligible_lasso_only(self):
        source = MapSource("Memory", kind="memory")
        data = self.data(source)
        service = Mock()
        service.load.return_value = data
        dialog = self.dialog(sources=[source], service=service, selection_mode=True, eligible_wells={"A"})
        dialog._canvas.draw()
        collection = next(c for c in dialog._fig.axes[0].collections if isinstance(c, LineCollection))
        segments = collection.get_segments()
        self.assertEqual([len(s) for s in segments], [4, 2])
        self.assertEqual(dialog._names, ["A"])
        bounds = dialog._fig.axes[0].dataLim
        self.assertLessEqual(bounds.x0, 1)
        self.assertGreaterEqual(bounds.x1, 210)
        dialog._on_lasso_finished([(-5, -5), (220, -5), (220, 220), (-5, 220)])
        self.assertEqual(dialog.result_selected_wells(), ["A"])
        image = io.BytesIO()
        dialog._fig.savefig(image, format="png")
        self.assertGreater(len(image.getvalue()), 1000)

    def test_contours_only_map_remains_visible_but_selection_is_disabled(self):
        source = MapSource("Memory", kind="memory")
        data = self.data(source)
        service = Mock()
        service.load.return_value = ReservoirMap(source.key, contours=data.contours)
        dialog = self.dialog(sources=[source], service=service, selection_mode=True, eligible_wells=set())
        self.assertFalse(dialog._selection_ok.isEnabled())
        self.assertFalse(dialog._btn_lasso.isEnabled())
        self.assertTrue(any(isinstance(c, LineCollection) for c in dialog._fig.axes[0].collections))
        dialog._chk_contours.setChecked(False)
        self.assertFalse(dialog._fig.axes[0].collections)

    def test_layer_visibility_and_duplicate_names_cannot_leak_into_selection(self):
        source = MapSource("Memory", kind="memory")
        data = self.data(source)
        service = Mock()
        service.load.return_value = replace(data, wells=(WellTop(1, "A", 1, 2), WellTop(2, "A", 3, 4)))
        dialog = self.dialog(sources=[source], service=service, selection_mode=True, eligible_wells={"A"})
        self.assertEqual(dialog._names, [])
        self.assertFalse(dialog._selection_ok.isEnabled())
        self.assertEqual(len(dialog._data.wells), 2)
        dialog._chk_labels.setChecked(False)
        self.assertFalse(dialog._fig.axes[0].texts)
        dialog._chk_wells.setChecked(False)
        self.assertTrue(any(isinstance(c, LineCollection) for c in dialog._fig.axes[0].collections))
        dialog._chk_contours.setChecked(False)
        self.assertIsNone(dialog._fig.axes[0].get_legend())

    def test_multiple_sources_require_choice_and_context_restores_project(self):
        first = MapSource("R1", kind="memory", path="one")
        second = MapSource("R2", kind="memory", path="two")
        service = Mock()
        service.load.side_effect = lambda source, project, *args: replace(self.data(source), project_id=project)
        dialog = self.dialog(sources=[first, second], service=service)
        service.load.assert_not_called()
        dialog._cmb_source.setCurrentIndex(2)
        self.assertEqual(dialog.map_context()["source_key"], second.key)
        dialog._cmb_project.setCurrentIndex(2)
        self.assertEqual(dialog.map_context()["projects"][second.key], 20)
        restored = self.dialog(sources=[first, second], service=service, map_context=dialog.map_context())
        self.assertEqual(restored._source().key, second.key)
        self.assertEqual(service.load.call_args.args[1], 20)

    def test_stale_worker_result_is_ignored_and_close_cancels(self):
        release = threading.Event()
        self.addCleanup(release.set)
        first = MapSource("R1", path="one", object_id=1)
        second = MapSource("R2", path="two", object_id=2)
        service = Mock()
        def load(source, *args):
            if source is first:
                release.wait(3)
            return self.data(source)
        service.load.side_effect = load
        dialog = self.dialog(sources=[first, second], service=service)
        dialog._cmb_source.setCurrentIndex(1)
        dialog._cmb_source.setCurrentIndex(2)
        deadline = time.monotonic() + 3
        while dialog._loading and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertEqual(dialog._data.source_key, second.key)
        release.set()
        time.sleep(0.05)
        dialog._drain()
        self.assertEqual(dialog._data.source_key, second.key)
        dialog.close()
        self.assertTrue(dialog._closed.is_set())
        self.assertFalse(dialog._poll.isActive())


class SpatialIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "geometry.db"
        make_database(self.path)
        self.main = MainWindow()
        self.main._updater.stop()
        self.main.df, _, _ = build_dataframe_for_objects(str(self.path), OBJECTS, include_coords=False)
        self.main._sqlite_sources = [{
            "db_path": str(self.path), "objects": OBJECTS, "well_aliases": {"2": "A [R2]"},
            "preserved_metadata": "keep",
        }]
        self.main._scenarios = [ForecastScenario(name="Test")]
        self.main.data_panel.populate_wells(sorted(self.main.df[COL_WELL].unique()))
        self.main._saved_project_snapshot = self.main._project_snapshot()

    def tearDown(self):
        self.main._close_map_dialog()
        self.main.hide()
        self.main.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temporary.cleanup()

    def wait_map(self, dialog):
        deadline = time.monotonic() + 5
        while dialog._loading and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertFalse(dialog._loading)
        self.assertIsNotNone(dialog._data, dialog._lbl_info.text())

    def test_map_factory_loads_off_gui_thread_and_persists_only_context(self):
        self.main._sqlite_sources[0]["objects"] = [OBJECTS[0]]
        thread_ids = []
        actual = self.main._spatial_service.load
        def load(*args):
            thread_ids.append(threading.get_ident())
            return actual(*args)
        with patch.object(self.main._spatial_service, "load", side_effect=load):
            dialog = self.main._create_map_dialog()
            self.main._well_location_dlg = dialog
            self.wait_map(dialog)
        self.assertTrue(all(ident != threading.get_ident() for ident in thread_ids))
        self.assertEqual(len(dialog._data.wells), 2)
        dialog._cmb_project.setCurrentIndex(dialog._cmb_project.findData(10))
        self.wait_map(dialog)
        self.assertEqual(len(dialog._data.contours), 1)
        self.assertEqual(self.main._map_context["projects"][dialog._source().key], 10)
        baseline = self.main._project_snapshot()
        self.main._spatial_service.load(dialog._source(), 10)
        self.assertEqual(self.main._project_snapshot(), baseline)
        saved = Path(self.temporary.name) / "project.fcst"
        self.assertTrue(self.main._do_save(str(saved)))
        raw = json.loads(saved.read_text("utf-8"))
        self.assertIn("map_context", raw)
        self.assertNotIn("contours", raw)
        self.main._on_close_project()
        self.main._open_project(str(saved))
        self.assertEqual(self.main._map_context, raw["map_context"])
        self.assertEqual(self.main._sqlite_sources[0]["preserved_metadata"], "keep")

    def test_relocated_database_keeps_project_choice_and_aliases(self):
        source = build_map_sources(self.main._sqlite_sources)[0]
        self.main._map_context = {"source_key": source.key, "projects": {source.key: 20}}
        saved = Path(self.temporary.name) / "project.fcst"
        self.assertTrue(self.main._do_save(str(saved)))
        self.main._on_close_project()
        moved = self.path.with_name("moved.db")
        self.path.rename(moved)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes), \
                patch("PySide6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(moved), "")):
            self.main._open_project(str(saved))
        source = build_map_sources(self.main._sqlite_sources)[0]
        self.assertEqual(self.main._map_context["source_key"], source.key)
        self.assertEqual(self.main._map_context["projects"][source.key], 20)
        self.assertEqual(self.main._sqlite_sources[0]["well_aliases"], {"2": "A [R2]"})

    def test_database_import_accepts_production_without_any_spatial_tables(self):
        from src.ui.sqlite_import_dialog import SQLiteImportDialog
        with closing(sqlite3.connect(self.path)) as db:
            for name in ("DW_WELL_COORDS", "DW_PR_LINE", "DW_PR_LINE_BIT", "DW_PR_COORDS"):
                db.execute("DROP TABLE " + name)
            db.commit()
        dialog = SQLiteImportDialog()
        try:
            dialog._conn = open_connection(str(self.path))
            for spec in OBJECTS:
                item = QListWidgetItem(spec["object_name"])
                item.setData(Qt.ItemDataRole.UserRole, spec)
                dialog._lst_objects.addItem(item)
                item.setSelected(True)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "critical") as error:
                dialog._on_accept()
                error.assert_not_called()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(len(dialog.result_dataframe()), 3)
            self.assertEqual(dialog.result_well_aliases(), {"2": "A [R2]"})
        finally:
            dialog.close()
            dialog.deleteLater()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_file_coordinates_are_a_separate_source_not_a_silent_override(self):
        path = Path(self.temporary.name) / "coordinates.txt"
        path.write_text("A\t9999\t8888\n", encoding="utf-8")
        sources = build_map_sources(self.main._sqlite_sources, str(path),
                                    {"well": 0, "x": 1, "y": 2}, {"tab": True})
        self.assertEqual([source.kind for source in sources], ["db", "db", "file"])
        service = SpatialService()
        self.assertEqual(service.load(sources[-1]).wells[0].x, 9999)
        self.assertEqual(next(w.x for w in service.load(sources[0]).wells if w.well_id == 1), 3)

    def test_all_selection_callers_pass_their_eligible_well_lists(self):
        from src.ui.well_alignment_dialog import WellAlignmentDialog
        from src.ui.production_distribution_dialog import ProductionDistributionDialog
        fake = Mock()
        fake.exec.return_value = QDialog.DialogCode.Accepted
        fake.DialogCode.Accepted = QDialog.DialogCode.Accepted
        fake.result_selected_wells.return_value = ["A"]
        with patch.object(self.main, "_create_map_dialog", return_value=fake) as factory, \
                patch.object(self.main.data_panel, "apply_well_filter") as apply:
            self.main._on_select_wells_on_map()
            self.assertEqual(set(factory.call_args.kwargs["eligible_wells"]), {"A", "A [R2]"})
            apply.assert_called_once_with(["A"])
        for kind in (WellAlignmentDialog, ProductionDistributionDialog):
            factory = Mock(return_value=fake)
            dialog = kind(self.main.df, map_dialog_factory=factory)
            try:
                with patch.object(dialog, "_apply_well_selection") as apply:
                    dialog._on_select_on_map()
                    self.assertEqual(set(factory.call_args.kwargs["eligible_wells"]), {"A", "A [R2]"})
                    apply.assert_called_once_with(["A"])
            finally:
                dialog.hide()
                dialog.deleteLater()
                self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_main_analysis_menu_passes_shared_factory_without_prefetching_geometry(self):
        with patch("src.ui.production_distribution_dialog.ProductionDistributionDialog") as distribution:
            self.main._on_prod_distribution()
            self.assertEqual(distribution.call_args.kwargs["map_dialog_factory"], self.main._create_map_dialog)
        with patch("src.ui.well_alignment_dialog.WellAlignmentDialog") as alignment:
            self.main._on_well_alignment()
            self.assertEqual(alignment.call_args.kwargs["map_dialog_factory"], self.main._create_map_dialog)
        self.assertFalse(self.main._spatial_service._cache)

    def test_closed_browsing_map_is_disposed(self):
        from shiboken6 import isValid
        self.main._on_show_wells()
        dialog = self.main._well_location_dlg
        dialog.close()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(self.main._well_location_dlg)
        self.assertFalse(isValid(dialog))


@unittest.skipUnless(os.environ.get("FORECASTER_TEST_SPATIAL_DB"), "Set FORECASTER_TEST_SPATIAL_DB for read-only integration")
class RealSpatialDatabaseTests(unittest.TestCase):
    def test_reservoir_welltops_and_project_scoped_contours(self):
        path = os.environ["FORECASTER_TEST_SPATIAL_DB"]
        for object_id in (4, 3274):
            with self.subTest(object_id=object_id):
                source = MapSource(str(object_id), path=path, object_id=object_id, aliases={})
                with closing(open_connection(path)) as db:
                    expected = db.execute("""
                        SELECT COUNT(DISTINCT WELL_ID) FROM DW_WELL_COORDS
                        WHERE OBJECT_ID=? AND X IS NOT NULL AND Y IS NOT NULL AND NOT (X=0 AND Y=0)
                    """, (object_id,)).fetchone()[0]
                catalog = load_reservoir_map(source)
                self.assertEqual(len(catalog.wells), expected)
                self.assertTrue(catalog.projects)
                if len(catalog.projects) > 1:
                    self.assertFalse(catalog.contours)
                project_id = catalog.projects[0].project_id
                data = load_reservoir_map(source, project_id)
                with closing(open_connection(path)) as db:
                    expected_lines = db.execute("SELECT COUNT(*) FROM DW_PR_LINE WHERE OBJECT_ID=? AND PROJECT_ID=?",
                                                (object_id, project_id)).fetchone()[0]
                self.assertEqual(len(data.contours), expected_lines)
                self.assertFalse(data.warnings)
