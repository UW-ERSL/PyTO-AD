# AGENTS.md

How an AI agent (or a script) sets up and runs a PyTO-AD topology optimization for a user.

## Commands
The package must be importable (`pip install -e .` in this checkout).
```
python -m pyto.agent validate PROJECT.pyto [--output DIR]   # mesh, selections, formulation checked; nothing solved
python -m pyto.agent analyze  PROJECT.pyto [--output DIR]   # FE analysis of the full (solid) design
python -m pyto.agent optimize PROJECT.pyto [--output DIR]   # analysis, then the optimization (MMA)
```
- **stdout** holds one JSON object: `{"ok": true, "command": ..., "result": {...}}` or `{"ok": false, "command": ..., "error": "..."}`. Progress and library messages go to stderr.
- **Exit code:** 0 done; 1 error; 2 the optimization finished, but it was not successful (a constraint is not met, or a NaN).
- **Files in DIR** (default `results/` next to the project): `results.json` (the same result), `design.vtu` (final density, for ParaView), `agent_calls.jsonl` (one line per call, with the traceback of a failed call).
- A run of 10³–10⁴ elements takes seconds; 10⁵–10⁶ elements take minutes to hours. Run one optimization at a time per machine: each run uses all cores.

## The project file
A `.pyto` file is JSON. The keys are described in `docs/gui/projects.md`; start from `docs/examples/box_cantilever.pyto`.
- **Geometry:** `geometry.box` (`size`, `elements`), or `stl_file_path`.
- **Selections:** by `box` (position) and/or `normal` (outward direction of the faces). Supports and loads refer to them by name. The selection names can be used in the formulation.
- **Formulation:** `optimization` holds the objective, the constraints, the method, the filter and the manufacturing options. Expressions are listed in `docs/code/formulation-with-spec.md`.

## Units
SI only: m, N, Pa, kg/m³, W, m/s². Temperatures are used as given, in kelvin unless `settings.temperature_unit` says otherwise. STL coordinates are read as metres. Convert mm, MPa or kN before writing the file. A load's `force` is the **total** force, shared equally by the nodes of its selection.

## Workflow
1. **Write the project** from the user's description.
2. **Run `validate`.** Check `result.selections`: each support and load must have the number of nodes you expect. For example, a face of an nx × ny element grid has (nx+1)(ny+1) nodes. A selection with no nodes is an error. Read `formulation.warnings`.
3. **State the choices below to the user,** and get agreement before a long run.
4. **Optionally run `analyze`.** The full design's displacement and stress help to choose sensible limits.
5. **Run `optimize`.**
6. **Report the outcome.**
   - Report `optimization.success`, not `ok`. `ok` only means the call ran.
   - Give each constraint's `final_design` value against its `limit`.
   - Give the `stop_reason` and any warning in `message`.
   - With a `MaxStress()` or `StressFailureFactor()` constraint, give `stress_peak.ratio`: the true peak von Mises stress of the final design over the limit. `success` doesn't include it. Above 1, say the design is overstressed at some point. On a voxel mesh that point may be a staircase corner, which a finer mesh or a smoothed (STL) design would show.
   - Say whether `final_design_is_binary` is true (a 0/1 design) or false (the grey design was kept, and the message says why).

## Choices to state to the user
- **Loads and supports:** where they are (with the node counts), their magnitudes, and the units.
- **The objective and every constraint,** with its limit.
- **The aggregate** of each displacement or temperature (`formulation.aggregates`). `mean` averages over the nodes; `pnorm` approximates the maximum. They can give quite different designs and volumes. An expression that names no aggregate uses `mean`.
- **Stress constraints** use a p-norm estimate of the peak stress, and `success` follows that estimate. The true peak is reported separately (`stress_peak`). On voxel meshes, single-element peaks at re-entrant corners grow as the mesh is refined, so treat these peaks with care.
- **The settings:** the mesh size (`elements`), the iteration limit, the move limit and the filter radius (`regularization.filter_radius`, in elements).
- **Grey and 0/1 values:** each value is reported twice. `last_iterate` belongs to the last continuous (grey) design; `final_design` belongs to the delivered, thresholded design.

## Rules
- Formulations that call Python files (`python:` expressions) are refused. Don't work around this.
- Don't edit the library to make a run pass. Report the error to the user.
- Not available here:
  - thermo-structural optimization;
  - methods other than MMA;
  - torque loads;
  - a `heat_flux` on a box or normal selection (use `total_heat_sources`, in W).
