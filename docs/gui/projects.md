# Projects

This page explains saving and loading GUI work as project files. It is for GUI users who want to come back to a setup, or share one.

## Save and load
Open **Projects** in the sidebar:
- **Save Project** writes a `.pyto` file. The default name is the STL's name, next to it.
- **Load Project** opens a `.pyto` file and restores the setup; the sidebar shows the restored steps as done.

Examples: `Models/Cantilever/CantileverMidLoad.pyto` and others in `Models/`.

## What a project holds
A `.pyto` file is JSON:

| Key | Content |
|---|---|
| `version` | project format version |
| `stl_file_path` | the STL, **relative** to the project file where possible; keep them together when you move them |
| `stl_unit` | the length unit the STL is read in: `m` (the default, for older projects), `mm` or `in` |
| `settings` | unit system, temperature and angle units |
| `material_data` | material properties (SI) and the chosen name |
| `structuralBC`, `thermalBC` | loads and supports: the picked STL triangles, picked node positions, box regions and their values |
| `body_force` | the whole-body acceleration in m/s² (X, Y, Z), if any |
| `topopt_options` | TopOpt Options (symmetry, extrusion, cyclic symmetry, keep fixed faces) |
| `optimization` | the formulation from TopOpt Execute, as an `OptimizationSpec` (objective, constraints, method, gradient, filter, Heaviside) |
| `analysis_settings` | the element count asked for in Analysis (the mesher's count differs a little) and the solver |
| `optimized_design` | the outcome of the last optimization (iterations, stop reason, success, objective, volume fraction, formulation, whether it was out of date or exported), if there is one; its design is `results/<project>.vtu` |

The mesh and the analysis results are **not** stored. The optimized design is kept separately, as a VTU (and an STL after post-processing) in the `results/` folder next to the project. Loading a project with an optimized design meshes the part again with the same element count, solves the design once and shows it, as after the run: the sidebar, the info bar, the result fields and TopOpt Postprocess work as before. The iteration history isn't kept. Without one, click **Generate Mesh** after loading, then analyse or optimize. Results from before the first save are kept in a temporary folder and copied there when you save; unsaved results are deleted when the GUI closes (it asks first).

**Older projects** (before the TopOpt Execute tabs) load fine. Their performance limits become constraint rows, switched off, so you can review them before use.

## Run a project without the GUI
```
python -m pyto.agent.project project.pyto [--output DIR]
```
This meshes the part, solves the full design, and runs the topology optimization if the project has an `optimization` entry (MMA only). It writes `results.json` to `DIR` (default: `results/` next to the project): units, mesh size, the linear solver that ran (`solver`: SciPy's `SPSOLVE` where PARDISO isn't installed, e.g. on macOS), the number of nodes in each selection, the analysis maxima, and `warnings` (for example a largest displacement above a tenth of the part's largest side, which usually means a value in the wrong unit, such as Young's modulus in MPa). For an optimization it also holds the success flag, message and stop reason, the formulation with the aggregate (mean or p-norm) of each displacement or temperature, and the objective, volume fraction and each constraint (with its limit) for both the last iterate (grey) and the final (0/1) design, and with a `MaxStress()` or `StressFailureFactor()` constraint the true peak stress against its limit (`stress_peak`). The final density is written to `design.vtu`, per element (and averaged to the nodes); `evaluate` and `export` read it. Python-function formulations are refused. Thermo-structural optimization isn't available here yet.

**Units.** Every value is SI (m, N, Pa, kg/m³, K, W, m/s²), except three that are saved as the GUI shows them: the STL is read in `stl_unit` (metres by default), fixed temperatures are in `settings.temperature_unit` (kelvin by default), and a heat flux is in W per square length unit of `settings.unit_system`. The results are SI, with temperatures in kelvin; `design.vtu` is in metres and `design.stl` in the STL's unit. The optional key `"units": "SI"` states this; any other value is an error.

A project can also be written by hand, without an STL:

| Key | Content |
|---|---|
| `geometry` | `{"box": {"size": [Lx, Ly, Lz], "elements": [nx, ny, nz]}}` instead of `stl_file_path`; without `elements`, about `analysis_settings.n_elements` elements |
| `selections` | named node sets, e.g. `{"Left": {"normal": [-1, 0, 0]}, "Tip": {"box": [[0.2, 0, 0], [0.2, 0.01, 0.01]]}}`; usable in the formulation, e.g. `Displacement(Tip, y, mean)` |
| `structuralBC.supports` | `[{"selection": "Left", "type": "Fixed XYZ"}]`; type `Fixed XYZ`, `Fixed X`, `Fixed Y` or `Fixed Z` |
| `structuralBC.loads` | `[{"selection": "Tip", "force": [0, -1000, 0]}]`; the total force, shared equally by the nodes |
| `thermalBC` | `fixed_temps` (`temperature`), `total_heat_sources` (`total_heat`, W), `heat_sources` (`heat_flux`, STL triangles only) |

A selection, support, load or thermal entry gives its nodes by `selection` (a name), or with these keys. The keys are combined, and the nodes are always surface nodes of the mesh:
- `box`: `[[xmin, ymin, zmin], [xmax, ymax, zmax]]`, widened by 0.8 of the smallest element size. A face is a flat box.
- `normal`: `[nx, ny, nz]`, the faces whose outward normal is within 60° of it. Used alone, it selects all such faces. With other keys, it keeps only their nodes on such faces.
- `triangles`, `points`, `regions`: STL triangles, picked positions and box regions, as the GUI saves them.

The runner also names the nodes `Support1`, `Supports`, `Load1`, `Loads`, `FixedTemp1` and `HeatSource1`, as the GUI does. With **Keep fixed faces** on, `FixedFaces` holds the surface elements that touch a support. A selection with no node is an error.

For scripts and agents, `python -m pyto.agent validate|analyze|check_gradient|optimize|evaluate|export project.pyto` prints one JSON reply on stdout and logs each call; with `--background` it returns a job id at once. `python -m pyto.agent.mcp_server` offers the same commands to an MCP client. `check_gradient` compares the gradients with finite differences, `evaluate` re-analyzes an optimized `design.vtu` under the project's supports, loads and formulation (same geometry and elements), and `export` writes the design as `design.stl`; see `AGENTS.md` in the repository root.

Example: `docs/examples/box_cantilever.pyto` (a cantilever beam with compliance minimized at volume fraction 0.5). The GUI can't open box projects.

## Safety
A formulation that uses **Python function...** stores only the file path and function name. Loading the project doesn't run it; running the optimization asks for confirmation first, because that executes the file.

---
Next: [From the GUI to code](gui-to-code.md) · [Back to contents](../README.md)
