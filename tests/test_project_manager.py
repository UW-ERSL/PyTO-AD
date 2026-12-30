"""Headless project runner (pyto.io.project_manager) and the selection keys (pyto.core.selections)."""
import copy
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from pyto.core.hex_mesher import HexMesher
from pyto.core.selections import node_set, outward_face_nodes
from pyto import agent
from pyto.io import project_manager as pm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(REPO, "docs", "examples", "box_cantilever.pyto")


def _grid(nel=(4, 3, 2)):
    mesh = HexMesher()
    mesh.grid_mesh(num_elems=nel, elem_size=(1.0, 1.0, 1.0))
    return mesh


def _nodes(mesh, entry):
    b = mesh.get_boundary_nodes()
    return node_set(entry, mesh, b, mesh.node_xyz[b], 0.8)


def _write(tmp_path, data, name="p.pyto"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def test_box_and_normal_select_the_expected_nodes():
    mesh = _grid()                                                        # 4 x 3 x 2 unit cubes
    assert len(_nodes(mesh, {"normal": [-1, 0, 0]})) == 4 * 3             # the x = 0 face
    assert len(_nodes(mesh, {"box": [[0, 0, 0], [0, 3, 2]]})) == 4 * 3    # the same face as a flat box
    assert len(_nodes(mesh, {"normal": [1, 1, 0]})) == 12 + 15 - 3        # x = 4 and y = 3 faces, shared edge once
    # a box narrows a normal: the y = 0 face, only its nodes on the x = 0 face (one edge)
    assert len(_nodes(mesh, {"box": [[0, 0, 0], [4, 0, 2]], "normal": [-1, 0, 0]})) == 3
    assert np.all(mesh.node_xyz[_nodes(mesh, {"normal": [0, 0, 1]}), 2] == 2.0)


def test_normal_finds_reentrant_faces():
    full = _grid((2, 2, 1))                                               # drop element (1, 1): an L shape
    l_shape = SimpleNamespace(elemArray=full.elemArray[:3], node_xyz=full.node_xyz, elem_size=full.elem_size)
    nodes = outward_face_nodes(l_shape, [1, 0, 0])
    xy = {tuple(p) for p in full.node_xyz[nodes][:, :2]}
    assert xy == {(2, 0), (2, 1), (1, 1), (1, 2)} and len(nodes) == 8     # outer face at x = 2, inner one at x = 1


def test_supports_loads_and_errors(tmp_path):
    data = {"geometry": {"box": {"size": [4, 3, 2], "elements": [4, 3, 2]}},
            "selections": {"Left": {"normal": [-1, 0, 0]}, "Corner": {"points": [[4, 3, 2]]}},
            "structuralBC": {"supports": [{"selection": "Left", "type": "Fixed XYZ"},
                                          {"box": [[4, 0, 0], [4, 3, 0]], "type": "Fixed Z"}],
                             "loads": [{"selection": "Corner", "force": [0, -10, 0]},
                                       {"box": [[4, 0, 2], [4, 3, 2]], "force": [3, 0, 0]}]}}
    mesh, stl = pm.build_mesh(data, str(tmp_path / "p.pyto"))
    sel, supports, loads, fixed_temps, heat = pm.boundary_conditions(data, mesh, stl)
    assert [len(sel[k]["nodes"]) for k in ("Left", "Corner", "Support1", "Support2", "Load1", "Load2")] == [12, 1, 12, 4, 1, 4]
    bc = pm.structural_bc(mesh, supports, loads)
    assert len(bc.fixed_dofs) == 3 * 12 + 4
    assert np.allclose(bc.force.reshape(-1, 3).sum(axis=0), [3, -10, 0])  # totals are kept
    assert not fixed_temps and not heat

    bad = copy.deepcopy(data)
    bad["structuralBC"]["loads"][0]["selection"] = "Tip"
    with pytest.raises(ValueError, match="Unknown selection"):
        pm.boundary_conditions(bad, mesh, stl)
    bad = copy.deepcopy(data)
    bad["selections"]["Left"] = {"box": [[10, 10, 10], [11, 11, 11]]}
    with pytest.raises(ValueError, match="selects no surface node"):
        pm.boundary_conditions(bad, mesh, stl)
    bad = copy.deepcopy(data)
    bad["units"] = "IPS"
    with pytest.raises(ValueError, match="SI values only"):
        pm.run_project(_write(tmp_path, bad))


def test_box_example_runs_analysis_and_optimization(tmp_path):
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [12, 6, 1]
    data["optimization"]["method"]["max_iterations"] = 5
    data["optimization"]["constraints"].append({"expression": "MaxStress()", "op": "<=", "bound": 1e9})
    out = tmp_path / "out"
    res = pm.run_project(_write(tmp_path, data), str(out))
    assert res["units"]["force"] == "N" and res["elements"] == 72
    assert res["selections"]["Left"] == 7 * 2 and res["selections"]["Tip"] > 0
    assert res["structural"]["max_displacement"] > 0
    opt = res["optimization"]
    assert opt["formulation"]["physics"] == "structural" and 1 <= opt["iterations"] <= 5
    c = opt["constraints"][0]
    assert c["expression"] == "VolumeFraction()" and c["op"] == "<=" and c["limit"] == 0.5
    assert set(c) >= {"last_iterate", "final_design", "met"} and set(opt["objective"]) == {"last_iterate", "final_design"}
    assert opt["stress_peak"]["limit"] == 1e9 and 0 < opt["stress_peak"]["ratio"] < 1
    assert isinstance(opt["final_design_is_binary"], bool) and opt["stop_reason"] in ("converged", "iteration limit")
    assert (out / "design.vtu").exists()
    assert json.load(open(out / "results.json")) == json.loads(json.dumps(res))


def test_thermal_box_optimization(tmp_path):
    data = {"units": "SI", "geometry": {"box": {"size": [0.1, 0.1, 0.01], "elements": [10, 10, 1]}},
            "material_data": {"thermal_conductivity": 50.0},
            "selections": {"Sink": {"box": [[0, 0.04, 0], [0, 0.06, 0.01]]}, "Top": {"normal": [0, 0, 1]}},
            "thermalBC": {"fixed_temps": [{"selection": "Sink", "temperature": 300.0}],
                          "total_heat_sources": [{"selection": "Top", "total_heat": 10.0}]},
            "optimization": {"objective": {"expression": "Compliance()"},
                             "constraints": [{"expression": "VolumeFraction()", "op": "<=", "bound": 0.4}],
                             "method": {"name": "MMA", "max_iterations": 3}}}
    res = pm.run_project(_write(tmp_path, data), str(tmp_path / "out"))
    assert "structural" not in res and res["thermal"]["max_temperature"] > 300.0
    assert res["thermal"]["min_temperature"] == pytest.approx(300.0)
    assert res["optimization"]["formulation"]["physics"] == "thermal"


def test_gui_saved_project_analysis(tmp_path):
    """A project saved by the GUI (STL faces as triangle indices) still runs."""
    src = os.path.join(REPO, "Models", "Cantilever", "CantileverMidLoad.pyto")
    data = json.load(open(src))
    data["stl_file_path"] = os.path.join(os.path.dirname(src), data["stl_file_path"])
    data["analysis_settings"]["n_elements"] = 2000
    res = pm.run_project(_write(tmp_path, data), str(tmp_path / "out"))
    assert res["selections"]["Support1"] > 0 and res["selections"]["Load1"] > 0
    assert res["structural"]["max_displacement"] > 0 and "optimization" not in res


def test_aggregates_are_stated():
    assert pm.aggregates("Displacement(Tip, y) / 1e-3 + Temperature(All, pnorm)") == \
        {"Displacement(Tip, y)": "mean", "Temperature(All, pnorm)": "pnorm"}
    assert pm.aggregates("Displacement(Tip, magnitude, aggregate=sum)") == {"Displacement(Tip, magnitude, aggregate=sum)": "sum"}
    assert pm.aggregates("Compliance()") == {}


def test_agent_cli(tmp_path, capsys):
    """stdout holds only the JSON reply; exit 0 done, 1 error, 2 optimization not successful; calls are logged."""
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [12, 6, 1]
    data["optimization"]["method"]["max_iterations"] = 5
    data["optimization"]["constraints"].append({"expression": "Displacement(Tip, y)", "op": "<=", "bound": 1.0})
    out = tmp_path / "out"

    assert agent.main(["validate", _write(tmp_path, data), "--output", str(out)]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["ok"] and reply["result"]["analyses"] == ["structural"]
    assert reply["result"]["formulation"]["aggregates"] == {"Displacement(Tip, y)": "mean"}
    assert not (out / "results.json").exists()                           # validate solves and writes nothing

    data["optimization"]["constraints"].append({"expression": "VolumeFraction()", "op": ">=", "bound": 0.6})
    assert agent.main(["optimize", _write(tmp_path, data), "--output", str(out)]) == 2      # infeasible
    reply = json.loads(capsys.readouterr().out)
    assert reply["ok"] and not reply["result"]["optimization"]["success"]
    assert "not met" in reply["result"]["optimization"]["message"]

    del data["optimization"]
    assert agent.main(["optimize", _write(tmp_path, data), "--output", str(out)]) == 1
    reply = json.loads(capsys.readouterr().out)
    assert not reply["ok"] and "no 'optimization'" in reply["error"]
    calls = [json.loads(l) for l in open(out / "agent_calls.jsonl")]
    assert [c["command"] for c in calls] == ["validate", "optimize", "optimize"] and calls[-1]["traceback"]


def test_agent_check_gradient_evaluate_export(tmp_path, capsys):
    """check_gradient, then evaluate and export the design that optimize wrote; each writes its own JSON file."""
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [12, 6, 2]
    data["optimization"]["method"]["max_iterations"] = 10
    out = tmp_path / "out"
    project = _write(tmp_path, data)

    def call(*args):
        code = agent.main([*args, "--output", str(out)])
        return code, json.loads(capsys.readouterr().out)

    code, reply = call("check_gradient", project)
    assert code == 0 and reply["result"]["gradient_check"]["passed"]
    assert {f["name"] for f in reply["result"]["gradient_check"]["functions"]} == {"objective", "constraint 1"}
    code, reply = call("evaluate", project)
    assert code == 1 and "design.vtu" in reply["error"]                   # nothing optimized yet

    _, opt = call("optimize", project)
    opt = opt["result"]["optimization"]
    code, reply = call("evaluate", project)
    ev = reply["result"]["evaluation"]
    assert code == 0 and ev["constraints_met"] == opt["constraints"][0]["met"]
    assert ev["objective"] == pytest.approx(opt["objective"]["final_design"], rel=1e-6)
    assert ev["constraints"][0]["value"] == pytest.approx(opt["constraints"][0]["final_design"], rel=1e-6)

    data["structuralBC"]["loads"][0]["force"] = [0.0, -2000.0, 0.0]      # the same design under twice the load
    _, reply = call("evaluate", _write(tmp_path, data, "twice.pyto"), "--design", str(out / "design.vtu"))
    assert reply["result"]["evaluation"]["structural"]["compliance"] == pytest.approx(4 * ev["structural"]["compliance"])
    data["geometry"]["box"]["elements"] = [24, 12, 2]
    code, reply = call("evaluate", _write(tmp_path, data, "fine.pyto"), "--design", str(out / "design.vtu"))
    assert code == 1 and "is not this project's mesh" in reply["error"]

    code, reply = call("export", project, "--smoothing", "gaussian")
    exp = reply["result"]["export"]
    assert code == 0 and exp["watertight"] and exp["volume_check_ok"] and (out / "design.stl").exists()
    assert json.load(open(out / "results.json"))["optimization"] == opt   # not overwritten by the other commands
    assert all((out / f).exists() for f in ("gradient_check.json", "evaluation.json", "export.json"))


def test_without_pardiso_scipy_solves_and_is_reported(tmp_path, monkeypatch):
    """Where PARDISO isn't installed (macOS), a project asking for it is solved by SciPy's SuperLU, and says so."""
    from pyto.autodiff import sparse_solve
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [12, 6, 1]
    del data["optimization"]
    with_pardiso = pm.run_project(_write(tmp_path, data), str(tmp_path / "a"), mode="analyze")
    monkeypatch.setattr(sparse_solve, "pypardiso", None)
    res = pm.run_project(_write(tmp_path, data), str(tmp_path / "b"), mode="analyze")
    assert with_pardiso["solver"] == "PARDISO" and res["solver"].startswith("SPSOLVE (SciPy")
    assert res["structural"]["max_displacement"] == pytest.approx(with_pardiso["structural"]["max_displacement"], rel=1e-8)
    data["analysis_settings"]["solver_type"] = "SPSOLVE"                  # any other request is kept as it is
    assert pm.run_project(_write(tmp_path, data), str(tmp_path / "c"), mode="validate")["solver"] == "SPSOLVE"
