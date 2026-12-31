# AGENTS.md

How an AI agent (or a script) sets up and runs a PyTO-AD topology optimization for a user.

## Commands
The package must be importable (`pip install -e .` in this checkout).
```
python -m pyto.agent validate       PROJECT.pyto [--output DIR]   # mesh, selections, formulation checked; nothing solved
python -m pyto.agent analyze        PROJECT.pyto [--output DIR]   # FE analysis of the full (solid) design
python -m pyto.agent check_gradient PROJECT.pyto [--output DIR]   # gradients against finite differences (5 elements)
python -m pyto.agent optimize       PROJECT.pyto [--output DIR]   # analysis, then the optimization (MMA)
python -m pyto.agent evaluate       PROJECT.pyto [--output DIR] [--design VTU]   # re-analyze an optimized design
python -m pyto.agent export         PROJECT.pyto [--output DIR] [--design VTU] [--smoothing cnn|gaussian]   # design as STL
python -m pyto.agent optimize       PROJECT.pyto --background   # any command: returns a job id at once
python -m pyto.agent job            [JOB]                       # a job's state and, once done, its reply; no JOB: all jobs
python -m pyto.agent cancel         JOB                         # stop a queued or running job
```
- **stdout** holds one JSON object: `{"ok": true, "command": ..., "output": DIR, "result": {...}}` or `{"ok": false, "command": ..., "error": "..."}`. Progress and library messages go to stderr.
- **Exit code:** 0 done; 1 error; 2 the command finished, but its check failed: `optimize` not successful (a constraint is not met, or a NaN), `check_gradient` not passed, `evaluate` with a constraint not met, `export` whose STL volume is far from the design's.
- **Files in DIR** (default `results/` next to the project):
  - `results.json` (analyze, optimize), `gradient_check.json`, `evaluation.json`, `export.json`: the result of each command; one command doesn't overwrite another's file.
  - `design.vtu`: the final design of `optimize`, with the density of each element (and averaged to the nodes), for ParaView. `evaluate` and `export` read it (or `--design`).
  - `design.stl`: the design from `export`.
  - `agent_calls.jsonl`: one line per call, with the traceback of a failed call.
- A run of 10³–10⁴ elements takes seconds; 10⁵–10⁶ elements take minutes to hours. Run one optimization at a time per machine: each run uses all cores.
- **Jobs** (`--background`): the command runs in its own process and the reply holds its `job` id. Jobs wait for each other, so one runs at a time. `job JOB` gives the `state` (`queued`, `running`, `done`, `cancelled`, or `died`: ended without recording its end, see its `log`); once `done`, it adds the `exit_code` and the command's `reply`. Jobs are kept in `$PYTO_AGENT_HOME/jobs` (default `~/.pyto/agent/jobs`); on a shared machine, set `PYTO_AGENT_HOME` for all users to one folder they can all write to, so their jobs share one queue.

## MCP server
`python -m pyto.agent.mcp_server` offers the same commands as MCP tools over stdio: `validate`, `analyze`, `check_gradient`, `optimize` (always a job), `evaluate`, `export`, `job` and `cancel`. Register it with the Python environment that has PyTO-AD, for example
```
claude mcp add pyto -- pyto-mcp                                 # pyto-mcp = python -m pyto.agent.mcp_server
claude mcp add pyto -- ssh labserver /path/to/env/bin/pyto-mcp    # PyTO-AD on another machine
```
`pyto-mcp` is installed with the package (`pip install -e .`); without it, use `/path/to/python -m pyto.agent.mcp_server`.
A tool's `project` is a path on the server's machine, or the project itself as a JSON object (saved under `$PYTO_AGENT_HOME/projects`, with its results next to it). Each tool returns the command's JSON reply.

## The project file
A `.pyto` file is JSON. The keys are described in `docs/gui/projects.md`; start from `docs/examples/box_cantilever.pyto`.
- **Geometry:** `geometry.box` (`size`, `elements`), or `stl_file_path`.
- **Selections:** by `box` (position) and/or `normal` (outward direction of the faces). Supports and loads refer to them by name. The selection names can be used in the formulation.
- **Formulation:** `optimization` holds the objective, the constraints, the method, the filter and the manufacturing options. Expressions are listed in `docs/code/formulation-with-spec.md`.

## Units
SI only: m, N, Pa, kg/m³, W, m/s². Three exceptions, as the GUI saves them: STL coordinates are read in `stl_unit` (`m` by default, or `mm` or `in`), fixed temperatures are in `settings.temperature_unit` (kelvin by default), and a heat flux is in W per square length unit of `settings.unit_system`. Results are SI, with temperatures in kelvin. Convert mm, MPa or kN in every other value before writing the file. A load's `force` is the **total** force, shared equally by the nodes of its selection.

## Workflow
1. **Write the project** from the user's description.
2. **Run `validate`.** Check `result.selections`: each support and load must have the number of nodes you expect. For example, a face of an nx × ny element grid has (nx+1)(ny+1) nodes. A selection with no nodes is an error. Read `formulation.warnings`.
3. **State the choices below to the user,** and get agreement before a long run.
4. **Optionally run `analyze`.** The full design's displacement and stress help to choose sensible limits. Its `warnings` catch unit mistakes before a long run: a displacement above a tenth of the part's largest side usually means a value in the wrong unit, such as Young's modulus in MPa.
5. **Optionally run `check_gradient`** before a long run, or after writing a new formulation. Each function's `max_rel_error` should be below the `tolerance`.
6. **Run `optimize`** (with `--background` for a long run; then poll `job`).
7. **Report the outcome.**
   - Report `optimization.success`, not `ok`. `ok` only means the call ran.
   - Give each constraint's `final_design` value against its `limit`.
   - Give the `stop_reason` and any warning in `message`, and every entry of `warnings` (analyze, optimize, evaluate).
   - With a `MaxStress()` or `StressFailureFactor()` constraint, give `stress_peak.ratio`: the true peak von Mises stress of the final design over the limit. `success` doesn't include it. Above 1, say the design is overstressed at some point. On a voxel mesh that point may be a staircase corner, which a finer mesh or a smoothed (STL) design would show.
   - Say whether `final_design_is_binary` is true (a 0/1 design) or false (the grey design was kept, and the message says why).
   - If `solver` is not the one the project asks for (`SPSOLVE ...: PARDISO is not installed`, e.g. on macOS), say so: the results are the same, large runs are slower.
8. **Optionally run `evaluate`** to check the design under other supports, loads or limits: copy the project, change only those (keep `geometry` and `elements`), and pass `--design` with the first run's `design.vtu`. It reports the compliance, the maxima, the objective and each constraint of the 0/1 design, and `load_nodes_on_solid` (a load on void nodes carries nothing).
9. **Optionally run `export`** for a printable STL. Report `watertight` and `volume_check_ok`; `cnn` smoothing (the default) is the GUI's, `gaussian` is deterministic.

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
