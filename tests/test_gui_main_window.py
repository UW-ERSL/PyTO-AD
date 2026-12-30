"""The real main window, offscreen: typing forces, loading and replacing parts, and asking before quitting."""
import contextlib
import io
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
from PyQt5 import QtCore, QtGui                       # noqa: E402
from PyQt5.QtTest import QTest                        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANTILEVER = os.path.join(ROOT, "Models", "Cantilever", "Cantilever.STL")


@pytest.fixture()
def win(monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import pyto.gui.PyTOGUI as G
    asked = []                                         # message boxes record their title instead of blocking
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: asked.append(a[1]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[1]) or QtWidgets.QMessageBox.No)
    with contextlib.redirect_stdout(io.StringIO()):
        w = G.MainWindow()
    yield w, asked
    w.unsaved = False                                  # quit without the question
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.mark.parametrize("typed, value", [("1e3", 1000.0), ("2.5e-4", 2.5e-4), ("0.04", 0.04),
                                          ("-250.75", -250.75), ("1.5E6", 1.5e6)])
def test_force_box_takes_exponents_and_keeps_decimals(typed, value):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import pyto.gui.PyTOGUI as G
    box = G.ScientificDoubleSpinBox()
    box.setRange(-1e12, 1e12)
    box.lineEdit().selectAll()
    QTest.keyClicks(box, typed)
    QTest.keyClick(box, QtCore.Qt.Key_Return)
    assert box.value() == pytest.approx(value, rel=1e-12)
    assert box.validate("nan", 0)[0] == QtGui.QValidator.Invalid
    assert box.validate("2.5e-", 0)[0] == QtGui.QValidator.Intermediate


def test_load_stl_refuses_a_non_stl_file_and_keeps_the_part(win, tmp_path):
    win, asked = win
    assert win.load_stl(CANTILEVER)
    assert win.stl_geom and win.LivVar["geometry_loaded"] and "Cantilever" in win.windowTitle()
    bad = tmp_path / "notes.STL"
    bad.write_text("not a mesh\n")
    with contextlib.redirect_stdout(io.StringIO()):
        assert not win.load_stl(str(bad))
    assert asked == ["Cannot load the STL"]
    assert win.stl_geom.file_path == CANTILEVER and win.plotter.actors      # the part is still drawn


def test_loading_a_new_part_clears_the_old_one(win):
    win, asked = win
    assert win.load_stl(CANTILEVER)
    win.hex_mesh, win.force_data, win.topopt_results = object(), [{"type": "force"}], {"objective": 1.0}
    win.update_LivVar("mesh_generated", True)
    assert win.load_stl(CANTILEVER)
    assert win.hex_mesh is None and not getattr(win, "force_data", None)
    assert not getattr(win, "topopt_results", None) and not win.LivVar.get("mesh_generated")
    assert win.LivVar["geometry_loaded"]


def test_quit_asks_only_with_unsaved_changes(win):
    win, asked = win
    event = QtGui.QCloseEvent()
    win.closeEvent(event)                              # nothing loaded: quits without asking
    assert event.isAccepted() and asked == []
    assert win.load_stl(CANTILEVER)                    # loading marks the session unsaved
    event = QtGui.QCloseEvent()
    win.closeEvent(event)
    assert not event.isAccepted() and asked == ["Quit PyTO-AD"]


def test_sidebar_steps_open_once_their_prerequisite_is_done(win):
    win, asked = win
    buttons = win.sidebar_buttons
    enabled = lambda: {name for name, b in buttons.items() if b.isEnabled()}
    always = {"Units", "Geometry", "Display Options", "TopOpt Postprocess", "Projects", "Help"}
    assert enabled() == always
    assert buttons["Material"].toolTip().startswith("Load a geometry")
    assert win.load_stl(CANTILEVER)
    assert enabled() == always | {"Material"}
    win.update_LivVar("material_defined", True)
    assert {"Structural Loads", "Thermal Loads", "Body force"} <= enabled() and "Analysis" not in enabled()
    assert buttons["Analysis"].toolTip().startswith("Apply structural loads")
    assert win.load_stl(CANTILEVER)                    # a new part starts over
    assert enabled() == always | {"Material"}


def test_window_size_and_last_folder_are_kept_for_the_next_session(win, monkeypatch):
    win, asked = win
    import pyto.gui.PyTOGUI as G
    win.resize(900, 640)
    win.close()                                        # nothing loaded: quits without asking, saves the size
    with contextlib.redirect_stdout(io.StringIO()):
        again = G.MainWindow()
    assert (again.width(), again.height()) == (900, 640)
    again.close()
    starts = []
    def pick(parent, title, start, *a, **k):
        starts.append(start)
        return CANTILEVER, ""
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", pick)
    assert G.file_dialog(None, "Select STL File", "STL Files (*.stl)") == CANTILEVER
    G.file_dialog(None, "Select STL File", "STL Files (*.stl)")
    assert os.path.normpath(starts[1]) == os.path.dirname(CANTILEVER)


def test_results_stay_in_a_temporary_folder_until_the_project_is_saved(win, tmp_path, monkeypatch):
    win, asked = win
    import pyto.gui.PyTOGUI as G
    part = tmp_path / "Cantilever.STL"
    part.write_bytes(open(CANTILEVER, "rb").read())
    assert win.load_stl(str(part))
    design = G.result_file(win, ".vtu")                 # a run's design, before any project exists
    assert not design.startswith(str(tmp_path))         # nothing next to the STL
    os.makedirs(os.path.dirname(design), exist_ok=True)
    open(design, "w").write("design")
    temporary = win.session_results
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "project" / "Bracket.pyto"), ""))
    (tmp_path / "project").mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        G.ProjectsWindow(win).save_project()
    saved = tmp_path / "project" / "results" / "Bracket.vtu"
    assert saved.read_text() == "design" and G.result_file(win, ".vtu") == str(saved)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Cantilever.STL", "project"]
    assert win.load_stl(CANTILEVER) and G.result_file(win, ".vtu").startswith(temporary)   # a new part: no project
    win.unsaved = False
    win.close()
    assert not os.path.exists(temporary)                # deleted on quit
