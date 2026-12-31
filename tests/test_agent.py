"""The agent package: the project runner (pyto.agent.project), the CLI, jobs and the MCP server; selection keys (pyto.core.selections)."""
import copy
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from pyto.core.hex_mesher import HexMesher
from pyto.core.selections import node_set, outward_face_nodes
from pyto.agent import cli as agent
from pyto.agent import project as pm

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
    from stl import mesh as stl_mesh                    # the same part in mm, with stl_unit "mm": the same results
    part = stl_mesh.Mesh.from_file(data["stl_file_path"])
    part.vectors *= 1000
    part.save(str(tmp_path / "part_mm.stl"))
    in_mm = dict(data, stl_file_path=str(tmp_path / "part_mm.stl"), stl_unit="mm")
    res_mm = pm.run_project(_write(tmp_path, in_mm, "mm.pyto"), str(tmp_path / "out_mm"))
    for key in ("max_displacement", "max_von_mises"):
        assert res_mm["structural"][key] == pytest.approx(res["structural"][key], rel=1e-4)


def test_a_displacement_far_too_large_for_the_part_is_a_warning(tmp_path):
    """Young's modulus typed in MPa (210000 for steel) makes the part 1e6 times too soft: analyze still runs, and
    its reply warns that the displacement is many times the part's size. Steel in Pa gives no warning."""
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [20, 10, 1]
    steel = pm.run_project(_write(tmp_path, data), str(tmp_path / "pa"), mode="analyze")
    assert steel["warnings"] == [] and steel["structural"]["max_displacement"] < 1e-3 * 0.2
    data["material_data"]["young_modulus"] = 2.1e5
    in_mpa = pm.run_project(_write(tmp_path, data, "mpa.pyto"), str(tmp_path / "mpa"), mode="analyze")
    assert len(in_mpa["warnings"]) == 1 and "Young's modulus in Pa" in in_mpa["warnings"][0]
    assert in_mpa["structural"]["max_displacement"] == pytest.approx(1e6 * steel["structural"]["max_displacement"],
                                                                     rel=1e-6)
    # a finished design (evaluate) can also move that much because a support or a load is on void elements
    part = SimpleNamespace(node_xyz=[[0, 0, 0], [0.2, 0.1, 0.01]])
    assert "void" not in pm.displacement_warning(0.05, part) and "void" in pm.displacement_warning(0.05, part, True)
    assert pm.displacement_warning(0.01, part, True) is None


def test_only_the_reply_reaches_stdout_without_pyvistaqt_and_pyqt5(tmp_path):
    """A headless install (no pyvistaqt, no PyQt5): the library prints nothing while it loads, so stdout holds only
    the JSON reply, which the MCP server and background jobs parse. Stub packages that fail to import stand in for
    the missing ones; a new process is needed, since this one has loaded the real ones."""
    import subprocess
    import sys
    blocked = tmp_path / "blocked"
    (blocked / "PyQt5").mkdir(parents=True)
    for stub in (blocked / "pyvistaqt.py", blocked / "PyQt5" / "__init__.py"):
        stub.write_text("raise ImportError('not installed (test stub)')\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(blocked), os.path.join(REPO, "src")]),
           "MPLBACKEND": "Agg"}
    run = lambda *args: subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env,
                                       cwd=str(tmp_path), timeout=600)
    loading = run("-c", "import pyto.physics.structural.hex_structural_fea, pyto.gui.hex_plotter as p; "
                        "assert p.BackgroundPlotter is None and p.QApplication is None")
    assert loading.returncode == 0 and loading.stdout == "", loading.stderr          # the library alone
    reply = run("-m", "pyto.agent", "validate", EXAMPLE, "--output", str(tmp_path / "out"))
    assert reply.returncode == 0, reply.stderr
    assert json.loads(reply.stdout)["ok"]                                             # nothing else on stdout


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
    pytest.importorskip("pypardiso")                                     # compares with a PARDISO run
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


def _wait(job, states=("done", "cancelled", "died"), timeout=300):
    from pyto.agent import jobs
    end = time.time() + timeout
    while (info := jobs.status(job))["state"] not in states:
        assert time.time() < end, info
        time.sleep(0.5)
    return info


def test_background_jobs_run_one_at_a_time_and_cancel(tmp_path, monkeypatch, capsys):
    """--background returns a job id at once; jobs take turns; job reports the reply; cancel stops queued and running jobs."""
    from pyto.agent import jobs
    monkeypatch.setenv("PYTO_AGENT_HOME", str(tmp_path / "home"))
    data = json.load(open(EXAMPLE))
    data["geometry"]["box"]["elements"] = [12, 6, 1]
    data["optimization"]["method"]["max_iterations"] = 5
    project = _write(tmp_path, data)

    ids = []
    for out in ("a", "b"):
        assert agent.main(["optimize", project, "--output", str(tmp_path / out), "--background"]) == 0
        reply = json.loads(capsys.readouterr().out)
        assert reply["ok"] and reply["result"]["state"] in ("queued", "running")
        ids.append(reply["result"]["job"])
    a, b = (_wait(j) for j in ids)
    assert a["state"] == b["state"] == "done" and a["exit_code"] in (0, 2)
    assert a["reply"]["ok"] and "success" in a["reply"]["result"]["optimization"]
    assert a["reply"]["output"] == str(tmp_path / "a") and (tmp_path / "b" / "design.vtu").exists()
    assert a["ended"] <= b["started"] or b["ended"] <= a["started"]        # one at a time
    assert agent.main(["job"]) == 0
    assert [j["job"] for j in json.loads(capsys.readouterr().out)["result"]["jobs"]] == ids

    import fcntl
    data["geometry"]["box"]["elements"] = [40, 20, 2]                        # runs for some seconds
    data["optimization"]["method"]["max_iterations"] = 500
    long_project = _write(tmp_path, data, "long.pyto")
    with open(tmp_path / "home" / "jobs" / "lock", "a") as lock:              # another job holds the lock
        fcntl.flock(lock, fcntl.LOCK_EX)
        queued = jobs.submit(["optimize", long_project, "--output", str(tmp_path / "c")], str(tmp_path / "c"))["job"]
        while "pid" not in jobs._read(queued):
            time.sleep(0.2)
        time.sleep(2)
        assert jobs.status(queued)["state"] == "queued"
        assert agent.main(["cancel", queued]) == 0
        assert json.loads(capsys.readouterr().out)["result"]["state"] == "cancelled"
    running = jobs.submit(["optimize", long_project, "--output", str(tmp_path / "d")], str(tmp_path / "d"))["job"]
    _wait(running, states=("running",))
    assert jobs.cancel(running)["state"] == "cancelled"
    time.sleep(1)
    assert not any(jobs._alive(jobs._read(j)["pid"]) for j in (running, queued))
    assert jobs.cancel(ids[0])["state"] == "done"                             # a finished job stays done
    assert agent.main(["job", "nosuchjob"]) == 1 and "No job" in json.loads(capsys.readouterr().out)["error"]


def test_mcp_server(tmp_path):
    """The MCP server over stdio: initialize, the tool list, a tool call with the project inline, optimize as a job."""
    import subprocess
    import sys
    env = {**os.environ, "PYTO_AGENT_HOME": str(tmp_path / "home")}
    server = subprocess.Popen([sys.executable, "-m", "pyto.agent.mcp_server"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env=env)

    def rpc(method, params=None, id=1):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}}) + "\n")
        server.stdin.flush()
        reply = json.loads(server.stdout.readline())
        assert reply["id"] == id
        return reply

    def tool(name, **arguments):
        result = rpc("tools/call", {"name": name, "arguments": arguments})["result"]
        return result["isError"], json.loads(result["content"][0]["text"])

    try:
        init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "test", "version": "0"}})["result"]
        assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        tools = {t["name"] for t in rpc("tools/list", id=2)["result"]["tools"]}
        assert tools == {"validate", "analyze", "check_gradient", "optimize", "evaluate", "export", "job", "cancel"}

        data = json.load(open(EXAMPLE))
        data["geometry"]["box"]["elements"] = [12, 6, 1]
        data["optimization"]["method"]["max_iterations"] = 5
        error, reply = tool("validate", project=data)                         # the project itself, not a path
        assert not error and reply["result"]["selections"]["Left"] == 14
        error, reply = tool("optimize", project=_write(tmp_path, data))
        assert not error and reply["result"]["state"] in ("queued", "running")
        job = reply["result"]["job"]
        for _ in range(300):
            error, reply = tool("job", job_id=job)
            if reply["result"]["state"] != "queued" and reply["result"]["state"] != "running":
                break
            time.sleep(0.5)
        assert reply["result"]["state"] == "done" and reply["result"]["reply"]["result"]["optimization"]["iterations"] <= 5
        error, reply = tool("evaluate", project=_write(tmp_path, data))
        assert not error and reply["result"]["evaluation"]["constraints_met"] in (True, False)
        assert rpc("tools/call", {"name": "nope", "arguments": {}}, id=3)["error"]["code"] == -32602
        assert rpc("resources/list", id=4)["error"]["code"] == -32601
    finally:
        server.stdin.close()
        server.wait(timeout=30)
