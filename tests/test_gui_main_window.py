"""The real main window, offscreen: typing forces, loading and replacing parts, and asking before quitting."""
import contextlib
import io
import os
import types

import numpy as np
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
    win.hex_mesh, win.force_data = types.SimpleNamespace(num_elems=1000), [{"type": "force"}]
    win.topopt_results = {"objective": 1.0}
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
    always = {"Units", "Geometry", "Display Options", "Projects", "Help"}
    assert enabled() == always
    assert buttons["Material"].toolTip().startswith("Load a geometry")
    assert win.load_stl(CANTILEVER)
    assert enabled() == always | {"Material"}
    win.update_LivVar("material_defined", True)
    assert {"Structural Loads", "Thermal Loads"} <= enabled() and "Analysis" not in enabled()
    assert "Body force" not in buttons                 # an Acceleration on the Whole body, in Structural Loads
    assert buttons["Analysis"].toolTip().startswith("Apply structural loads")
    assert win.load_stl(CANTILEVER)                    # a new part starts over
    assert enabled() == always | {"Material"}


def test_sidebar_states_and_info_bar_follow_the_workflow(win, tmp_path):
    """The sidebar shows the step to do next, what incomplete loads need, a run's result, and that the result is out
    of date once a load changes; the info bar above the 3D view shows the part and the run."""
    win, asked = win
    import pyto.gui.PyTOGUI as G
    state = lambda name: win.sidebar_states()[name][0]
    step = win.sidebar_buttons
    assert state("Geometry") == "next" and step["Geometry"].subtitle.text() == "Load an STL file"
    assert state("Material") == "lock" and win.info_bar.isHidden()
    assert win.load_stl(CANTILEVER)
    assert state("Geometry") == "done" and step["Material"].subtitle.text() == "Choose a material"
    assert win.info_labels["Model"].text() == "Cantilever.STL" and win.info_labels["Material"].text() == "not set"
    assert not win.info_bar.isHidden() and win.info_chip.isHidden()
    win.applied_material = {"name": "Steel"}
    win.update_LivVar("material_defined", True)
    assert (state("Structural Loads"), state("Thermal Loads")) == ("next", "opt")

    loads = G.StructuralLoadsWindow(win)
    win.structural_loads_window = loads
    centres = win.stl_geom.mesh.vectors.mean(axis=1)
    win.stl_geom.tri_highlight[:] = np.abs(centres[:, 0] - centres[:, 0].min()) < 1e-9     # the x = 0 face
    loads.load_type.setCurrentText("Fixed XYZ")
    loads.on_apply_clicked()
    assert state("Structural Loads") == "need" and win.section_notes["Loads"].text() == "! needs a load"
    loads.selection_combo.setCurrentText("Whole body")
    loads.acceleration_spinboxes["Y"].setValue(-9.81)
    loads.on_apply_clicked()
    assert win.sidebar_states()["Structural Loads"] == ("done", "2 sets", "")
    assert state("Thermal Loads") == "unused" and win.section_notes["Loads"].text() == "✓ done"
    assert state("Analysis") == "next" and state("TopOpt Options") == "opt"          # TopOpt Options are optional
    assert state("TopOpt Execute") == "lock" and step["TopOpt Execute"].toolTip() == "Generate the mesh first (Analysis)."
    win.hex_mesh = types.SimpleNamespace(num_elems=2304)
    win.update_LivVar("mesh_generated", True)
    win.update_LivVar("analysis.performed", True)
    assert win.sidebar_states()["Analysis"] == ("done", "2\u2009304 elements", "")
    assert state("TopOpt Execute") == "next" and step["TopOpt Execute"].subtitle.text() == "Run the optimization"

    win.optimization_spec = G.default_spec()
    win.topopt_results = {"iterations": 13, "success": True, "spec": win.optimization_spec.to_dict(),
                          "history": {"status": {"stop_reason": "converged", "iterations": 12}}}
    win.update_LivVar("topopt.structural_performed", True)
    assert win.sidebar_states()["TopOpt Execute"] == ("done", "12 iter.", "")
    assert state("TopOpt Postprocess") == "next" and win.info_chip.text() == "Converged · 12 iterations"
    win.optimization_spec.method.max_iterations += 1            # the formulation changed after the run
    assert win.sidebar_states()["TopOpt Execute"] == ("stale", "", "Out of date · formulation changed")
    win.optimization_spec.method.max_iterations -= 1
    assert state("TopOpt Execute") == "done"
    loads.acceleration_spinboxes["Y"].setValue(-1.0)
    loads.on_apply_clicked()                           # a load changed after the run
    assert state("TopOpt Execute") == "stale" and state("TopOpt Postprocess") == "stale"
    assert win.info_chip.text() == "Out of date · loads changed"
    assert win.sidebar_states()["Analysis"] == ("stale", "out of date", "Results out of date · loads changed")
    assert step["Analysis"].toolTip() == "Results out of date · loads changed" and not step["Analysis"].subtitle.text()

    run = win.structural_topopt_window = types.SimpleNamespace(optimization_running=True, isVisible=lambda: False)
    win.run_started()
    assert state("TopOpt Execute") == "run"
    loads.acceleration_spinboxes["Y"].setValue(-2.0)
    loads.on_apply_clicked()                           # a load changed during the run
    run.optimization_running = False
    win.update_LivVar("topopt.structural_performed", True)
    assert win.info_chip.text() == "Out of date · loads changed"
    run.optimization_running = True
    win.run_started()
    run.optimization_running = False
    win.update_LivVar("topopt.structural_performed", True)     # a run with no change during it
    assert state("TopOpt Execute") == "done"
    win.update_LivVar("analysis.performed", True)
    assert state("Analysis") == "done"


def test_a_new_length_unit_offers_to_read_the_part_again(win, monkeypatch):
    win, asked = win
    import pyto.gui.PyTOGUI as G
    assert win.load_stl(CANTILEVER) and win.stl_unit == "m"
    size = np.array(win.stl_geom.get_bounding_box())
    units = G.UnitsWindow(win, win.settings)
    units.unit_combo.setCurrentText("mmKS")
    units.apply_settings()                             # No: the part stays as it was read
    assert asked == ["Read the part again?"] and win.stl_unit == "m"
    win.update_LivVar("material_defined", True)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    units.read_part_again()
    assert win.stl_unit == "mm" and not win.LivVar["material_defined"]
    np.testing.assert_allclose(win.stl_geom.get_bounding_box(), size * 1e-3)


def test_a_saved_project_brings_back_its_optimized_design(win, tmp_path, monkeypatch):
    """The project saves the requested element count and the run's outcome; loading it makes the same mesh, solves
    the saved design once, and shows it as the TopOpt result again, out of date if it was."""
    win, asked = win
    import json
    import pyto.gui.PyTOGUI as G
    from pyto.topopt.spec import MethodSpec, OptimizationSpec
    part = tmp_path / "Cantilever.STL"
    part.write_bytes(open(CANTILEVER, "rb").read())
    assert win.load_stl(str(part))
    win.applied_material = {"name": "Steel", "properties": {
        "Young's Modulus": 2.1e11, "Poisson's Ratio": 0.3, "Density": 7850, "Thermal Conductivity": 50.0,
        "Specific Heat Capacity": 460.0, "Thermal Expansion": 12e-6, "Price": 1.0, "Yield Strength": 2.5e8}}
    win.update_LivVar("material_defined", True)
    loads = win.structural_loads_window = G.StructuralLoadsWindow(win)
    centres = win.stl_geom.mesh.vectors.mean(axis=1)
    win.stl_geom.tri_highlight[:] = np.abs(centres[:, 0] - centres[:, 0].min()) < 1e-9     # the x = 0 face
    loads.load_type.setCurrentText("Fixed XYZ")
    loads.on_apply_clicked()
    loads.selection_combo.setCurrentText("Whole body")
    loads.acceleration_spinboxes["Y"].setValue(-9.81)
    loads.on_apply_clicked()
    with contextlib.redirect_stdout(io.StringIO()):
        analysis = G.AnalysisWindow(win)
        analysis.elements_spin.setValue(1500)
        analysis.solver_combo.setCurrentText("SPSOLVE")
        analysis.generate_mesh()
        run = win.structural_topopt_window = G.StructuralTopOptWindow(win)
        run.formulation.set_spec(OptimizationSpec(method=MethodSpec("MMA", 3)))
        plan, fe, physics, spec = run._plan()
        assert fe.solver.name == "SPSOLVE"                # the solver chosen in the Analysis window
        run.spec, run.physics = spec, physics
        done = {}
        run.optimization_done.disconnect()
        run.optimization_done.connect(lambda ok, msg, h, u, fe: done.update(ok=ok, msg=msg, h=h))
        run.run_optimization(plan, fe, spec)
        run.optimization_completed(done["ok"], done["msg"], done["h"], None, fe)
    run.close()
    first = dict(win.topopt_results["design_summary"], chip=win.info_chip.text(), n=win.hex_mesh.num_elems)
    assert win.sidebar_states()["TopOpt Execute"] == ("done", "3 iter.", "")

    project = tmp_path / "Gravity.pyto"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(project), ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(project), ""))
    with contextlib.redirect_stdout(io.StringIO()):
        G.ProjectsWindow(win).save_project()
        data = json.load(open(project))
        assert data["analysis_settings"] == {"n_elements": 1500, "solver_type": "SPSOLVE"}
        assert data["optimized_design"]["stop_reason"] == "iteration limit"
        assert (tmp_path / "results" / "Gravity.vtu").exists()
        assert win.load_stl(CANTILEVER) and not getattr(win, "topopt_results", None)
        G.ProjectsWindow(win).load_project()
    assert win.hex_mesh.num_elems == first["n"] and win.info_chip.text() == first["chip"]
    analysis = G.AnalysisWindow(win)                   # starts from the project's mesh size and solver
    assert (analysis.elements_spin.value(), analysis.solver_combo.currentText()) == (1500, "SPSOLVE")
    analysis.deleteLater()
    assert win.sidebar_states()["TopOpt Execute"] == ("done", "3 iter.", "")
    assert win.topopt_results["design_summary"]["max_displacement"] == pytest.approx(first["max_displacement"])
    assert G.topopt_fields_available(win.topopt_results) == ["Density", "Deformation", "Von Mises stress"]
    assert not win.unsaved

    loads = win.structural_loads_window
    loads.selection_combo.setCurrentText("Whole body")
    loads.acceleration_spinboxes["Y"].setValue(-1.0)
    loads.on_apply_clicked()                           # out of date when saved: out of date when loaded
    assert win.info_chip.text() == "Out of date · loads changed"
    with contextlib.redirect_stdout(io.StringIO()):
        G.ProjectsWindow(win).save_project()
        G.ProjectsWindow(win).load_project()
    assert win.info_chip.text() == "Out of date · loads changed" and asked == []
    win.project_path = None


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


def test_a_sidebar_step_is_never_shorter_than_its_badge(win):
    """On macOS a point is one pixel, so a step's text can be shorter than its 18 px badge: the step stays 6 + 18 px
    tall instead of cutting the badge and its own border off."""
    import pyto.gui.PyTOGUI as G
    step = G.SidebarStep("Units")
    font = step.title.font()
    font.setPointSizeF(6)
    step.title.setFont(font)
    step.show_state("done")
    assert step.height() == 6 + 18


def test_the_interface_size_is_kept_and_applied_at_the_next_start(win, monkeypatch):
    win, asked = win
    import pyto.gui.PyTOGUI as G
    dialog = G.DisplayOptionsWindow(win)
    assert dialog.interface_size_combo.currentText() == "100 %"
    dialog.interface_size_combo.setCurrentText("125 %")
    assert "Interface size 125 %" in win.message_text.toPlainText()
    monkeypatch.delenv("QT_SCALE_FACTOR", raising=False)
    G.apply_interface_size()                           # main() calls it before it makes the QApplication
    assert os.environ["QT_SCALE_FACTOR"] == "1.25"
    monkeypatch.setenv("QT_SCALE_FACTOR", "2")         # one set by the user wins
    G.apply_interface_size()
    assert os.environ["QT_SCALE_FACTOR"] == "2"
    dialog.interface_size_combo.setCurrentText("100 %")
    monkeypatch.delenv("QT_SCALE_FACTOR")
    G.apply_interface_size()
    assert "QT_SCALE_FACTOR" not in os.environ


def test_generate_tetmesh_meshes_the_optimized_stl_and_logs_its_counts(win):
    """TopOpt Postprocess -> Generate TetMesh used to fail with "QtInteractor has no attribute 'add_title'": the tet
    mesh plot titled the GUI's 3D view. A box stands in for the optimized STL."""
    win, asked = win
    pytest.importorskip("tetgen")
    pytest.importorskip("trimesh")
    import pyvista as pv
    import pyto.gui.PyTOGUI as G
    with contextlib.redirect_stdout(io.StringIO()):
        win.load_stl(CANTILEVER)
    pv.Box(bounds=(0, 2, 0, 1, 0, 0.1)).triangulate().save(G.result_file(win, "_optimized.stl"))
    post = G.TopOptResultsWindow(win)
    post.tet_elem_spin.setValue(500)
    with contextlib.redirect_stdout(io.StringIO()):
        post.generate_tetmesh()
    assert win.tetmesh.num_elems > 0 and asked == []
    assert (f"Tet mesh: {win.tetmesh.num_nodes} nodes, {win.tetmesh.num_elems} elements."
            in win.message_text.toPlainText())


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


def test_a_support_and_gravity_complete_the_loads_and_survive_the_project(win, tmp_path, monkeypatch):
    """Self-weight only (a support and a whole-body acceleration, no force) unlocks Analysis and TopOpt Options, and
    a saved project restores the acceleration: its arrow, its Applied row and the unlocked steps."""
    win, asked = win
    import pyto.gui.PyTOGUI as G
    part = tmp_path / "Cantilever.STL"
    part.write_bytes(open(CANTILEVER, "rb").read())
    assert win.load_stl(str(part))
    win.applied_material = {"name": "Steel"}
    win.update_LivVar("material_defined", True)
    loads = G.StructuralLoadsWindow(win)
    win.structural_loads_window = loads
    centres = win.stl_geom.mesh.vectors.mean(axis=1)
    win.stl_geom.tri_highlight[:] = np.abs(centres[:, 0] - centres[:, 0].min()) < 1e-9     # the x = 0 face
    loads.load_type.setCurrentText("Fixed XYZ")
    loads.on_apply_clicked()
    assert not win.sidebar_buttons["Analysis"].isEnabled()           # a support alone
    loads.selection_combo.setCurrentText("Whole body")
    loads.acceleration_spinboxes["Y"].setValue(-9.81)
    loads.on_apply_clicked()
    assert win.sidebar_buttons["Analysis"].isEnabled() and win.sidebar_buttons["TopOpt Options"].isEnabled()

    project = tmp_path / "Gravity.pyto"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(project), ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(project), ""))
    with contextlib.redirect_stdout(io.StringIO()):
        G.ProjectsWindow(win).save_project()
        assert win.load_stl(CANTILEVER)                               # another part: the loads are gone
        assert not win.sidebar_buttons["Analysis"].isEnabled()
        G.ProjectsWindow(win).load_project()
    assert win.body_force == {"X": 0.0, "Y": -9.81, "Z": 0.0} and "body_force_arrow" in win.plotter.actors
    rows = win.structural_loads_window.applied_rows()
    assert rows[-1][0] == "Acceleration: whole body, 9.81 m/s² in -Y"
    assert win.sidebar_buttons["Analysis"].isEnabled() and win.sidebar_buttons["TopOpt Options"].isEnabled()
    win.project_path = None


def test_units_read_the_stl_and_convert_what_is_typed_and_saved(win, tmp_path, monkeypatch):
    """With Units mmKS and Celsius, an STL in mm is read in mm (and kept in metres) and a typed 100 °C is kept as
    373.15 K. The project saves the STL unit and the temperature in °C, and loading it brings both back."""
    win, asked = win
    import json
    import pyto.gui.PyTOGUI as G
    from stl import mesh as stl_mesh
    reference = G.STLGeom(CANTILEVER).get_bounding_box()
    part = stl_mesh.Mesh.from_file(CANTILEVER)
    part.vectors *= 1000
    part.save(str(tmp_path / "part_mm.stl"))
    win.settings.update_settings("mmKS", "Celsius", "Degree")
    assert win.load_stl(str(tmp_path / "part_mm.stl")) and win.stl_unit == "mm"
    np.testing.assert_allclose(win.stl_geom.get_bounding_box(), reference, rtol=1e-6, atol=1e-9)
    thermal = G.ThermalLoadsWindow(win)
    win.thermal_loads_window = thermal
    centres = win.stl_geom.mesh.vectors.mean(axis=1)
    win.stl_geom.tri_highlight[:] = np.abs(centres[:, 0] - centres[:, 0].min()) < 1e-9     # the x = 0 face
    thermal.thermal_type.setCurrentText("Temperature")
    thermal.temp_value_spin.setValue(100.0)
    thermal.on_apply_clicked()
    assert thermal.thermal_loads["fixed_temps"][0]["temperature"] == pytest.approx(373.15)
    assert thermal.applied_list.item(0).text().startswith("FixedTemp1: Temperature 100 °C")

    project = tmp_path / "Units.pyto"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(project), ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(project), ""))
    with contextlib.redirect_stdout(io.StringIO()):
        G.ProjectsWindow(win).save_project()
        data = json.load(open(project))
        assert data["stl_unit"] == "mm" and data["thermalBC"]["fixed_temps"][0]["temperature"] == pytest.approx(100.0)
        win.settings.update_settings("MKS", "Kelvin", "Degree")       # the project brings its own Units back
        G.ProjectsWindow(win).load_project()
    assert win.stl_unit == "mm" and win.settings.temperature_unit == "Celsius"
    np.testing.assert_allclose(win.stl_geom.get_bounding_box(), reference, rtol=1e-6, atol=1e-9)
    assert win.thermal_loads_window.thermal_loads["fixed_temps"][0]["temperature"] == pytest.approx(373.15)
    win.project_path = None
