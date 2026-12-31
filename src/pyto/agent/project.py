"""Run a .pyto project without the GUI: the FE analysis of the full design and, when the project has an
'optimization' entry, the topology optimization (MMA). Writes results.json, and design.vtu after an optimization,
to the output directory (default: results/ next to the project). The other modes check the gradients
(gradient_check.json), re-analyze a design.vtu under the project's loads (evaluation.json), or turn it into an STL
(design.stl, export.json).

Every value is SI (m, N, Pa, kg/m^3, K, W, m/s^2), as are the results, except three, as the GUI saves them: the STL is
read in stl_unit (default m), fixed temperatures are in settings.temperature_unit (default Kelvin), and heat fluxes in
W per square length unit of settings.unit_system. The keys are described in docs/gui/projects.md.

    python -m pyto.agent.project project.pyto [--output DIR]
"""
import argparse
import json
import os
import time

import numpy as np

import pyto.core.bc as bound_cond
import pyto.core.mat_lib as mat_lib
import pyto.core.units as units
import pyto.physics.structural.hex_structural_fea as fea
import pyto.physics.thermal.hex_thermal_fea as hex_thermal_fea
import pyto.solve.numpy_backend as lin_solv
from pyto.autodiff import sparse_solve
from pyto.core.hex_mesher import HexMesher
from pyto.core.selections import heat_flux_total, node_set

SI_UNITS = {"length": "m", "force": "N", "stress": "Pa", "mass_density": "kg/m^3", "temperature": "K",
            "heat": "W", "acceleration": "m/s^2"}
SUPPORT_DOFS = {"Fixed XYZ": (0, 1, 2), "Fixed X": (0,), "Fixed Y": (1,), "Fixed Z": (2,)}
LARGE_DISPLACEMENT = 0.1      # largest displacement / the part's largest side above which a reply warns
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def find_stl(stl_file, project_file):
    """The project's STL: next to the project, or in Models/<project folder>/ of this repository."""
    project_dir = os.path.dirname(os.path.abspath(project_file))
    model = os.path.basename(project_dir)
    candidates = [os.path.join(project_dir, stl_file), os.path.join(REPO_ROOT, "Models", model, stl_file)] \
        if stl_file else []
    for path in candidates + [os.path.join(REPO_ROOT, "Models", model, f"{model}.STL")]:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"STL file not found: {stl_file!r} (looked next to the project and in Models/{model}/)")


def build_mesh(data, project_file):
    """(mesh, stl_geom): a box from geometry.box {size, elements}, else the voxelized STL (stl_geom None for a box).
    Without 'elements', the box gets about analysis_settings.n_elements cubic-ish elements."""
    n_elements = (data.get("analysis_settings") or {}).get("n_elements", 10000)
    mesh = HexMesher()
    box = (data.get("geometry") or {}).get("box")
    if box:
        size = np.asarray(box["size"], dtype=float)
        nel = box.get("elements") or [max(1, round(v * (n_elements / np.prod(size)) ** (1 / 3))) for v in size]
        mesh.grid_mesh(num_elems=tuple(int(v) for v in nel), elem_size=tuple(float(v) for v in size / np.asarray(nel)))
        return mesh, None
    mesh.createMeshFromSTLFile(find_stl(data.get("stl_file_path", ""), project_file), nElemsDesired=n_elements,
                               scale=units.METRES_PER_STL_UNIT[data.get("stl_unit", "m")])
    return mesh, mesh.stlGeom


def material(mat_data):
    """Material from material_data: flat keys (young_modulus, poisson_ratio, density, ...; as the GUI saves) or a
    'properties' dict with the GUI's labels."""
    if not mat_data:
        raise ValueError("The project has no material_data.")
    p = mat_data.get("properties")
    get = (lambda label, key, default: p.get(label, default)) if p else (lambda label, key, default: mat_data.get(key, default))
    return mat_lib.Material(
        name=mat_data.get("name", "Applied_Material"),
        youngs_modulus=get("Young's Modulus", "young_modulus", 210e9),
        poissons_ratio=get("Poisson's Ratio", "poisson_ratio", 0.3),
        mass_density=get("Density", "density", 7800.0),
        thermal_conductivity=get("Thermal Conductivity", "thermal_conductivity", 50.0),
        specific_heat=get("Specific Heat Capacity", "specific_heat", 450.0),
        thermal_expansion_coefficient=get("Thermal Expansion", "thermal_expansion", 12e-6),
        cost=get("Price", "price", 1.0),
        yield_strength=get("Yield Strength", "yield_strength", 250e6))


def boundary_conditions(data, mesh, stl_geom):
    """(selections, supports, loads, fixed_temps, heat) of a project.

    selections: {name: {'nodes' or 'elements': array}} for the optimization expressions: the project's named
    selections plus SupportN, Supports, LoadN, Loads, FixedTempN, HeatSourceN and FixedFaces, as in the GUI.
    supports: [(type, nodes)]; loads: [(nodes, total force)]; fixed_temps: [(nodes, T)]; heat: [(nodes, total W)].
    An entry gives its nodes with 'selection' (a name) or with the keys of pyto.core.selections."""
    boundary_nodes = mesh.get_boundary_nodes()
    boundary_points = np.asarray(mesh.node_xyz)[boundary_nodes]
    tol = 0.8 * min(mesh.elem_size)                                      # as the GUI maps picked faces

    def nodes_of(entry, label):
        nodes = selections[entry["selection"]]["nodes"] if "selection" in entry else \
            node_set(entry, mesh, boundary_nodes, boundary_points, tol, stl_geom)
        if len(nodes) == 0:
            raise ValueError(f"{label} selects no surface node of the mesh.")
        return nodes

    selections = {}
    for name, entry in (data.get("selections") or {}).items():
        if "selection" in entry:
            raise ValueError(f"selection {name!r} refers to another selection; give its nodes directly.")
        selections[name] = {"nodes": nodes_of(entry, f"selection {name!r}")}
    unknown = [e["selection"] for e in _entries(data) if "selection" in e and e["selection"] not in selections]
    if unknown:
        raise ValueError(f"Unknown selection(s) {sorted(set(unknown))}; defined: {sorted(selections)}.")

    bc = data.get("structuralBC") or {}
    support_entries = ([{"type": "Fixed XYZ", "triangles": bc["fixed_faces_indices"]}] if bc.get("fixed_faces_indices")
                       else []) + list(bc.get("point_supports") or []) + list(bc.get("supports") or [])
    load_entries = [{"triangles": t, "force": f} for t, f in zip(bc.get("load_faces_indices") or [],
                                                                bc.get("load_forces") or [])] \
        + list(bc.get("point_loads") or []) + list(bc.get("loads") or [])
    supports, loads = [], []
    for i, e in enumerate(support_entries, 1):
        if e.get("type", "Fixed XYZ") not in SUPPORT_DOFS:
            raise ValueError(f"support {i}: type {e.get('type')!r} is not one of {list(SUPPORT_DOFS)}.")
        supports.append((e.get("type", "Fixed XYZ"), nodes_of(e, f"support {i}")))
        selections[f"Support{i}"] = {"nodes": supports[-1][1]}
    for i, e in enumerate(load_entries, 1):
        if e.get("force") is None:
            raise ValueError(f"load {i} has no 'force' [Fx, Fy, Fz] (N, the total over its nodes).")
        loads.append((nodes_of(e, f"load {i}"), np.asarray(e["force"], dtype=float)))
        selections[f"Load{i}"] = {"nodes": loads[-1][0]}
    if supports:
        selections["Supports"] = {"nodes": np.unique(np.concatenate([n for _, n in supports]))}
    if loads:
        selections["Loads"] = {"nodes": np.unique(np.concatenate([n for n, _ in loads]))}

    tbc = data.get("thermalBC") or {}
    settings = data.get("settings") or {}
    units_per_m = units.UNITS["length"][settings.get("unit_system", "MKS")][0]
    temperature_unit = settings.get("temperature_unit", "Kelvin")
    fixed_temps, heat = [], []
    for i, e in enumerate(tbc.get("fixed_temps") or [], 1):
        fixed_temps.append((nodes_of(e, f"fixed temperature {i}"),
                            units.to_kelvin(float(e["temperature"]), temperature_unit)))
        selections[f"FixedTemp{i}"] = {"nodes": fixed_temps[-1][0]}
    sources = [(e, True) for e in tbc.get("heat_sources") or []] + [(e, False) for e in tbc.get("total_heat_sources") or []]
    for i, (e, is_flux) in enumerate(sources, 1):
        nodes = nodes_of(e, f"heat source {i}")
        if is_flux and (stl_geom is None or not e.get("triangles")):
            raise ValueError(f"heat source {i}: a heat_flux needs STL triangles (their area); "
                             "use total_heat_sources (W) for other selections.")
        q = heat_flux_total(e["heat_flux"], np.asarray(stl_geom.tri_areas)[np.asarray(e["triangles"])], units_per_m) \
            if is_flux else float(e["total_heat"])
        heat.append((nodes, q))
        selections[f"HeatSource{i}"] = {"nodes": nodes}

    if ((data.get("topopt_options") or {}).get("other") or {}).get("keep_fixed_faces") and supports:
        touching = np.isin(np.asarray(mesh.elemArray)[:, :8], selections["Supports"]["nodes"]).any(axis=1)
        boundary = np.zeros(mesh.num_elems, dtype=bool)
        boundary[mesh.get_boundary_elements()] = True
        selections["FixedFaces"] = {"elements": np.flatnonzero(touching & boundary)}
    return selections, supports, loads, fixed_temps, heat


def _entries(data):
    bc, tbc = data.get("structuralBC") or {}, data.get("thermalBC") or {}
    return [e for key in ("point_supports", "supports", "point_loads", "loads") for e in bc.get(key) or []] + \
        [e for key in ("fixed_temps", "heat_sources", "total_heat_sources") for e in tbc.get(key) or []]


def structural_bc(mesh, supports, loads):
    """Fixed DOFs of the supports; each load's total force shared equally by its nodes."""
    fixed = np.unique(np.concatenate([(3 * n[:, None] + np.array(SUPPORT_DOFS[t])).ravel() for t, n in supports])) \
        if supports else np.array([], dtype=int)
    force = np.zeros(3 * mesh.num_nodes)
    for nodes, f in loads:
        force.reshape(-1, 3)[nodes] += f / len(nodes)
    return bound_cond.BC(force=force, fixed_dofs=fixed.astype(int), dirichlet_values=np.zeros(len(fixed)))


def thermal_bc(mesh, fixed_temps, heat):
    """Fixed temperatures (a later entry wins on shared nodes); each source's heat shared equally by its nodes."""
    q = np.zeros(mesh.num_nodes)
    for nodes, w in heat:
        q[nodes] += w / len(nodes)
    fixed = {}
    for nodes, T in fixed_temps:
        fixed.update(dict.fromkeys(nodes.tolist(), T))
    return bound_cond.BC(force=q, fixed_dofs=np.array(list(fixed), dtype=int),
                         dirichlet_values=np.array(list(fixed.values()), dtype=float))


def displacement_warning(max_displacement, mesh, design=False):
    """A warning when the largest displacement is more than LARGE_DISPLACEMENT times the part's largest side, else
    None. Linear analysis assumes small displacements; such a value is usually a unit mistake (Young's modulus in MPa
    is 1e6 times too soft) or, for a finished design (design=True, evaluate), supports or loads on void elements."""
    size = float(np.ptp(np.asarray(mesh.node_xyz), axis=0).max())
    if not size > 0 or not max_displacement > LARGE_DISPLACEMENT * size:
        return None
    return (f"The largest displacement, {max_displacement:.3g} m, is {max_displacement / size:.3g} times the part's "
            f"largest side ({size:.3g} m). Linear analysis assumes small displacements: check the units (Young's "
            "modulus in Pa, forces in N, densities in kg/m^3, accelerations in m/s^2, and stl_unit for the STL)"
            + (", and that the design joins the loads to the supports (a support or a load on void elements holds or "
               "carries almost nothing)" if design else "") + ".")


def _warn(results, warning):
    if warning:
        results["warnings"].append(warning)
        print(f"Warning: {warning}")              # in the log as well (a background job's log.txt)


def make_solver(physics, mesh, mat, bcs, solver, body_force):
    if physics == "structural":
        return fea.HexStructuralFEA(mesh=mesh, mat_prop=mat, bc=bcs[0], solver=solver, rtol=1e-8,
                                    elem_body_force=body_force)
    return hex_thermal_fea.HexThermalFEA(mesh=mesh, mat_prop=mat, bc=bcs[1], solver=solver, rtol=1e-8)


def aggregates(expression):
    """How each Displacement / Temperature call of an expression combines its nodes: {call: mean | sum | pnorm}
    (mean when the call does not say). Stress responses are always p-norms."""
    import ast
    from pyto.topopt.expressions import POSITIONAL
    out = {}
    for node in ast.walk(ast.parse(expression.strip(), mode="eval")):
        order = POSITIONAL.get(getattr(node.func, "id", None), ()) if isinstance(node, ast.Call) else ()
        if "aggregate_by" in order:
            i = order.index("aggregate_by")
            given = [kw.value for kw in node.keywords if kw.arg in ("aggregate", "aggregate_by")] + node.args[i:i + 1]
            out[ast.unparse(node)] = given[0].id if given else "mean"
    return out


def formulation(data, physics, mesh, mat, bcs, solver, body_force, selections):
    """(spec, plan, fe_solver, summary) of the project's 'optimization' entry; raises on an error in it. The summary
    states every choice: the whole spec, the aggregate of each node quantity, the gradient and the warnings."""
    from pyto.gui.optimization_setup import manufacturing_from_topopt_options, prepare_run
    from pyto.topopt.spec import OptimizationSpec
    if physics == "thermo-structural":
        raise ValueError("A thermo-structural optimization is not available in the project runner yet.")
    spec = OptimizationSpec.from_dict(data["optimization"])
    if data.get("topopt_options"):                     # the GUI's TopOpt Options window, as the GUI applies it
        spec.manufacturing = manufacturing_from_topopt_options(data["topopt_options"])
    if spec.method.name != "MMA":
        raise ValueError(f"Method {spec.method.name} is not available in the project runner (MMA only).")
    fe_solver = make_solver(physics, mesh, mat, bcs, solver, body_force)
    plan = prepare_run(spec, physics, selections, body_force=body_force is not None, fe_solver=fe_solver)
    if plan.errors:
        raise ValueError("Optimization formulation: " + "; ".join(str(i) for i in plan.errors))
    texts = [spec.objective.expression] + [c.expression for c in spec.active_constraints]
    summary = {"physics": physics, "spec": spec.to_dict(),
               "aggregates": {call: how for t in texts for call, how in aggregates(t).items()},
               "gradient": plan.gradient, "cost": plan.cost, "warnings": [str(i) for i in plan.issues]}
    return spec, plan, fe_solver, summary


def optimize(data, physics, mesh, mat, bcs, solver, body_force, selections, output_dir):
    """MMA topology optimization of the project's 'optimization' spec (Python-file expressions are refused).
    Values are given for the last continuous (grey) iterate and for the final design, which is 0/1 unless the
    0/1 design was much worse (then final_design_is_binary is false and the message says so)."""
    from pyto.gui.optimization_setup import display_objective
    from pyto.topopt.drivers.mma import _constraint_report, topopt_mma
    spec, plan, fe_solver, summary = formulation(data, physics, mesh, mat, bcs, solver, body_force, selections)
    start = time.time()
    _, history, success, message, n_iter = topopt_mma(
        fe_solver, to_params=plan.to_params, maxMMAIterations=plan.to_params.MaxIterations,
        move_limit=spec.method.move_limit, print_progress=True)
    density = np.asarray(mesh.elemPseudoDensity, dtype=float)
    mesh.export_vtu_mesh(density, file_name=os.path.join(output_dir, "design.vtu"))
    last = -2 if len(history["volfrac"]) > 1 else -1
    objective = display_objective(spec, [history["objective"][last], history["objective"][-1]])
    status = history["status"]
    grey = _constraint_report(plan.to_params, [float(history[f"constraint_{i + 1}"][last])
                                               for i in range(len(status["constraints"]))])
    return {"success": bool(success), "message": message, "stop_reason": status["stop_reason"],
            "iterations": int(n_iter), "time": time.time() - start, "formulation": summary,
            "objective": {"last_iterate": objective[0], "final_design": objective[1]},
            "volume_fraction": {"last_iterate": float(history["volfrac"][last]),
                                "final_design": float(history["volfrac"][-1])},
            "constraints": [{"expression": c["name"], "op": c["op"], "limit": c["limit"], "last_iterate": float(g[1]),
                             "final_design": c["value"], "met": c["met"]}
                            for c, g in zip(status["constraints"], grey)],
            "stress_peak": status["stress_peak"],
            "final_design_is_binary": bool(np.all((density == 0) | (density == 1))),
            "design": "design.vtu"}


def gradient_check(data, physics, mesh, mat, bcs, solver, body_force, selections):
    """(summary, check) of the project's formulation: its gradients (autograd, or the analytical ones) against central
    finite differences on 5 elements of a random grey design, through the density filter (capabilities.check_gradient)."""
    from pyto.topopt.capabilities import check_gradient
    _spec, plan, fe_solver, summary = formulation(data, physics, mesh, mat, bcs, solver, body_force, selections)
    checks = check_gradient(plan.to_params, fe_solver, n_elements=5, tol=1e-3)
    return summary, {"passed": all(c.ok for c in checks), "elements": 5, "tolerance": 1e-3,
                     "functions": [{"name": c.name, "max_rel_error": c.max_rel_error, "ok": c.ok} for c in checks]}


def evaluate(data, physics, mesh, mat, bcs, solver, body_force, selections, analyses, design):
    """A finished design (the design.vtu of an earlier run, on the same mesh) under this project's supports and loads:
    the analyses with the optimizer's material law (solid region: density > 0.5), and the objective and constraints of
    the project's 'optimization' entry if it has one. Stress constraints are evaluated at the design's peak: the
    optimizer's adaptive p-norm scaling is set to peak / p-norm."""
    import pyvista as pv
    import torch
    from pyto.autodiff.material_model import MaterialModel
    from pyto.gui.optimization_setup import display_objective, final_design_summary
    vtu = pv.read(design)
    if "density" not in vtu.cell_data:
        raise ValueError(f"{design} has no element densities (cell data 'density'); write it with optimize again.")
    x = np.asarray(vtu.cell_data["density"], dtype=float)
    centres = np.asarray(mesh.node_xyz)[np.asarray(mesh.elemArray)[:, :8]].mean(axis=1)
    if len(x) != mesh.num_elems or not np.allclose(vtu.cell_centers().points, centres,
                                                   atol=1e-6 * float(np.ptp(centres, axis=0).max())):
        raise ValueError(f"The design's mesh ({len(x)} elements) is not this project's mesh ({mesh.num_elems}): "
                         "keep the geometry and the elements, change only supports, loads or the formulation.")
    xt, mm = torch.tensor(x), MaterialModel.SIMP
    mesh.elemPseudoDensity = x
    out = {"design": os.path.abspath(design), "volume_fraction": float(x.mean())}
    for kind in analyses:
        fe = make_solver(kind, mesh, mat, bcs, solver, body_force)
        sol = fe.solve(xt, mm)
        summary = final_design_summary(fe, kind)
        if kind == "structural":
            u = np.asarray(sol.detach() if hasattr(sol, "detach") else sol, dtype=float).ravel()
            load_nodes = np.flatnonzero(np.abs(bcs[0].force.reshape(-1, 3)).sum(axis=1))
            solid_nodes = np.unique(np.asarray(mesh.elemArray)[x > 0.5][:, :8])
            out["structural"] = {"compliance": float(bcs[0].force @ u),
                                 "max_displacement": summary["max_displacement"],
                                 "max_von_mises": summary["max_von_mises"], "yield_ratio": summary["yield_ratio"],
                                 "load_nodes_on_solid": f"{np.isin(load_nodes, solid_nodes).sum()}/{len(load_nodes)}"}
        else:
            T = np.asarray(fe.sol.detach() if hasattr(fe.sol, "detach") else fe.sol, dtype=float)
            out["thermal"] = {"min_temperature": float(T.min()), "max_temperature": summary["max_temperature"]}
    if data.get("optimization"):
        from pyto.autodiff.qoi import compute_constraint_and_gradient, compute_objective_and_gradient
        from pyto.autodiff.qoi.stress import compute_pnorm_stress_autograd
        from pyto.topopt.common import TO_QOI
        from pyto.topopt.drivers._shared import compute_element_stiffness
        from pyto.topopt.drivers.mma import _constraint_report
        spec, plan, fe_solver, summary = formulation(data, physics, mesh, mat, bcs, solver, body_force, selections)
        tp = plan.to_params
        with torch.no_grad():
            sol = fe_solver.solve(xt, mm)
            stress = (TO_QOI.MAX_VONMISES_STRESS, TO_QOI.STRESS_FAILURE_FACTOR)
            if tp.Objective[0] in stress or any(c[0] in stress for c in tp.Constraints):
                pnorm, peak = compute_pnorm_stress_autograd(sol, xt, fe_solver)
                tp.stress_scaling = float(peak / pnorm)
            KE = torch.tensor(compute_element_stiffness(fe_solver))
            obj = compute_objective_and_gradient(tp, sol, xt, fe_solver, KE, mm)
            g = np.asarray(compute_constraint_and_gradient(tp, sol, xt, fe_solver, KE, mm)[0], dtype=float).ravel()
        out["formulation"] = summary
        out["objective"] = display_objective(spec, [obj.detach().numpy()])[0]
        out["constraints"] = [{"expression": name, "op": op, "limit": rhs, "value": value, "met": bool(gi <= 0.01)}
                              for (name, value, op, rhs), gi in zip(_constraint_report(tp, g), g)]
        out["constraints_met"] = all(c["met"] for c in out["constraints"])
    return out


def export_stl(data, project_file, design, output_dir, smoothing=None):
    """design.stl from a design.vtu, as the GUI's STL recovery makes it: the density is smoothed ('cnn' or
    'gaussian'), and its void isosurface at 0.5 is subtracted from the design domain (the project's STL, or its box).
    The part's volume is checked against the voxel design's (elements with density >= 0.5)."""
    import pyvista as pv
    from pyto.io.topopt_stl_recovery import (DEFAULT_SMOOTHING, extract_isosurface, recovered_volume_check,
                                             subtract_voids_from_stl, to_trimesh)
    vtu = pv.read(design)
    smoothing = smoothing or DEFAULT_SMOOTHING
    scale = 1.0 if (data.get("geometry") or {}).get("box") else units.METRES_PER_STL_UNIT[data.get("stl_unit", "m")]
    domain = pv.Box(bounds=vtu.bounds).triangulate().clean() if (data.get("geometry") or {}).get("box") else \
        pv.read(find_stl(data.get("stl_file_path", ""), project_file)).scale(scale).clean().triangulate().compute_normals()
    part = subtract_voids_from_stl(domain, extract_isosurface(vtu, isovalue=0.5, method=smoothing))
    density = np.asarray(vtu.cell_data["density"] if "density" in vtu.cell_data else
                         vtu.point_data_to_cell_data().cell_data["density"], dtype=float)
    ok, ratio = recovered_volume_check(part, float(vtu.compute_cell_sizes()["Volume"][density >= 0.5].sum()))
    os.makedirs(output_dir, exist_ok=True)
    part.scale(1 / scale).save(os.path.join(output_dir, "design.stl"))       # in the unit of the project's STL
    return {"stl": "design.stl", "smoothing": smoothing, "triangles": int(part.n_cells),
            "watertight": bool(to_trimesh(part).is_watertight), "volume_ratio": float(ratio),
            "volume_check_ok": bool(ok)}


MODES = ("run", "validate", "analyze", "optimize", "check_gradient", "evaluate", "export")
RESULT_FILES = {"check_gradient": "gradient_check.json", "evaluate": "evaluation.json", "export": "export.json"}


def run_project(project_file, output_dir=None, mode="run", design=None, smoothing=None):
    """A project's analysis and optimization; returns the results, also written to <output_dir>/results.json.

    mode: 'run' (the analysis, then the optimization if the project has one), 'analyze' (the analysis only),
    'optimize' (both; the project must have an optimization), 'validate' (mesh, selections and formulation checked;
    nothing solved or written), 'check_gradient' (the formulation's gradients against finite differences),
    'evaluate' (a finished design under this project's loads), 'export' (the design as an STL surface).
    The last three write gradient_check.json, evaluation.json or export.json (+ design.stl) instead of results.json.
    design: the design.vtu that evaluate and export read (default: <output_dir>/design.vtu).
    smoothing: export's density smoothing, 'cnn' (the GUI's default) or 'gaussian'."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}.")
    start = time.time()
    with open(project_file) as f:
        data = json.load(f)
    declared = str(data.get("units", "SI"))
    if declared.upper() not in ("SI", "MKS"):
        raise ValueError(f"units {declared!r}: the project runner reads SI values only "
                         f"({', '.join(SI_UNITS.values())}).")
    with_optimization = mode != "analyze" and bool(data.get("optimization"))
    if mode in ("optimize", "check_gradient") and not with_optimization:
        raise ValueError("The project has no 'optimization' entry.")
    output_dir = output_dir or os.path.join(os.path.dirname(os.path.abspath(project_file)), "results")
    design = design or os.path.join(output_dir, "design.vtu")
    if mode in ("evaluate", "export") and not os.path.isfile(design):
        raise FileNotFoundError(f"Design file not found: {design} (run optimize first, or give --design).")
    if mode == "export":
        return _save({"project": os.path.abspath(project_file), "units": SI_UNITS,
                      "export": export_stl(data, project_file, design, output_dir, smoothing)},
                     output_dir, RESULT_FILES[mode], start)

    mesh, stl_geom = build_mesh(data, project_file)
    selections, supports, loads, fixed_temps, heat = boundary_conditions(data, mesh, stl_geom)
    mat = material(data.get("material_data"))
    solver = getattr(lin_solv.Solvers, (data.get("analysis_settings") or {}).get("solver_type", "PARDISO"),
                     lin_solv.Solvers.PARDISO)
    solver_used = solver.name
    if solver == lin_solv.Solvers.PARDISO and sparse_solve.pypardiso is None:          # e.g. macOS
        solver, solver_used = lin_solv.Solvers.SPSOLVE, "SPSOLVE (SciPy's SuperLU; PARDISO is not installed)"
    acceleration = [float((data.get("body_force") or {}).get(k, 0.0)) for k in "XYZ"]
    body_force = bound_cond.elem_body_force_from_acceleration(mesh, mat.mass_density, acceleration)
    bcs = (structural_bc(mesh, supports, loads), thermal_bc(mesh, fixed_temps, heat))
    results = {"project": os.path.abspath(project_file), "units": SI_UNITS,
               "elements": int(mesh.num_elems),
               "nodes": int(mesh.num_nodes),
               "solver": solver_used,
               "warnings": [],
               "selections": {name: len(next(iter(s.values()))) for name, s in selections.items()}}

    has_thermal = bool(fixed_temps or heat)
    has_struct = bool(supports) and bool(loads or body_force is not None or has_thermal)   # as the GUI decides
    physics = "thermo-structural" if has_thermal and has_struct else "thermal" if has_thermal else "structural"
    analyses = (["structural"] if supports and (loads or body_force is not None) else []) \
        + (["thermal"] if has_thermal else [])
    if not analyses:
        raise ValueError("Nothing to solve: the project needs supports and a load (or body force), or thermal loads.")
    if mode == "validate":
        results["analyses"] = analyses
        if with_optimization:
            results["formulation"] = formulation(data, physics, mesh, mat, bcs, solver, body_force, selections)[3]
        results["time"] = time.time() - start
        return results
    if mode == "check_gradient":
        results["formulation"], results["gradient_check"] = gradient_check(
            data, physics, mesh, mat, bcs, solver, body_force, selections)
        return _save(results, output_dir, RESULT_FILES[mode], start)
    if mode == "evaluate":
        results["evaluation"] = evaluate(data, physics, mesh, mat, bcs, solver, body_force, selections, analyses,
                                         design)
        if "structural" in results["evaluation"]:
            _warn(results, displacement_warning(results["evaluation"]["structural"]["max_displacement"], mesh,
                                                design=True))
        return _save(results, output_dir, RESULT_FILES[mode], start)

    os.makedirs(output_dir, exist_ok=True)
    if "structural" in analyses:
        fe = make_solver("structural", mesh, mat, bcs, solver, body_force)
        t = time.time()
        fe.solve()
        results["structural"] = {"solve_time": time.time() - t}
        fe.postprocess()
        results["structural"].update(max_displacement=float(fe.max_deformation),
                                     max_von_mises=float(np.max(np.asarray(fe.vonMisesStress))))
        print(f"Structural: max displacement {fe.max_deformation:.4e} m, "
              f"max von Mises {results['structural']['max_von_mises']:.4e} Pa")
        _warn(results, displacement_warning(results["structural"]["max_displacement"], mesh))
    if "thermal" in analyses:
        fe = make_solver("thermal", mesh, mat, bcs, solver, body_force)
        t = time.time()
        T = np.asarray(fe.solve())
        results["thermal"] = {"solve_time": time.time() - t, "min_temperature": float(T.min()),
                              "max_temperature": float(T.max())}
        print(f"Thermal: temperature {T.min():.2f} to {T.max():.2f} K")
    if with_optimization:
        results["optimization"] = optimize(data, physics, mesh, mat, bcs, solver, body_force, selections, output_dir)
        print(f"Optimization: {'success' if results['optimization']['success'] else 'not successful'}"
              + (f" ({results['optimization']['message']})" if results["optimization"]["message"] else ""))
    return _save(results, output_dir, "results.json", start)


def _save(results, output_dir, name, start):
    results["time"] = time.time() - start
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, name), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a .pyto project: the analysis, then its optimization if any.")
    parser.add_argument("project", help="path to the .pyto project file")
    parser.add_argument("--output", help="output directory (default: results/ next to the project)")
    args = parser.parse_args()
    run_project(args.project, args.output)
