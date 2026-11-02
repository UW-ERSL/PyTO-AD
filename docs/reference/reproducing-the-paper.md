# Reproducing the paper

Every number, table and figure of the PyTO-AD paper comes from a script in this repository. This page lists them: where the script is on GitHub, the command to run it, and the folder it writes to.

Results are not part of the repository. Every script writes to a folder under `Results/` (or `docs/paper/figures/generated/` for figures), and those folders are git-ignored. Run the scripts in the order of this page when you start from an empty `Results/`: some figures read the output of earlier runs.

## Environment

Clone the repository and install the package in a fresh environment, or use the conda environment of [Installation](../getting-started/installation.md):

```bash
git clone https://github.com/UW-ERSL/PyTO-AD
pip install -e PyTO-AD                # or: conda activate PyToLib
```

Every command on this page runs from the repository root (the `PyTO-AD` folder of the clone). No command needs a `cd` into a subfolder: the scripts in `docs/paper/` find the repository, the STL models and their caches from their own location. Set once per shell:

```bash
export PYTHONPATH=src MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true
```

## Machine notes

- Run one heavy job at a time. Do not start a second benchmark, test run or figure render while a timing run is going.
- Timing runs need an idle machine. `gradient_comparison` waits before each run until other programs use less than 5 % of the CPUs, and flags runs that started on a busy machine.
- PyTorch uses all cores by default. The paper's runs used 12 threads on a 12-core (20-thread) workstation with 78 GB of RAM.
- PARDISO factorizes symmetric stiffness and conductivity matrices by Cholesky, and uses LU when a matrix is not symmetric or not positive definite. On a CPU with performance and efficiency cores it runs on the performance cores only. Setting `OMP_NUM_THREADS`, `MKL_NUM_THREADS` or `MKL_DOMAIN_NUM_THREADS` overrides this.
- Large runs can use tens of GB. Start them in their own memory cgroup, so a run that runs out of memory is stopped without taking the desktop down:

  ```bash
  systemd-run --user --scope -p MemoryMax=55G -p MemorySwapMax=0 python -m <module> <arguments>
  ```

- Long runs can be stopped and continued: `gradient_comparison` and `solver_scaling` skip runs already recorded under the same `--tag`.
- To keep a run going after the terminal closes, start it with `nohup ... > run.log 2>&1 &`.

## Benchmark sweep

The benchmark tables, the design galleries and the sweep cost come from the full sweep of the benchmark problems (MMA, AD gradients).

Code: [`src/pyto/examples_benchmarks/topopt_run_benchmarks.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/topopt_run_benchmarks.py)

| What | Command | Output |
|---|---|---|
| Full sweep, every problem in its own process (about 30 min) | `python -m pyto.examples_benchmarks.topopt_run_benchmarks` | `Results/Results_<date>/<category>/<method>/` |
| One problem, or a few | `main.ipynb`, or `run_all_benchmarks_isolated(problems=...)` | same |

See [Benchmarks from code](../code/benchmarks-from-code.md) and [Quick start: notebook](../getting-started/quickstart-notebook.md).

## AD against analytical gradients: time and memory

`gradient_comparison` runs every benchmark problem that has an analytical gradient twice, once with AD and once with the analytical gradient, and compares time per iteration, peak memory and the final objective. Each run is its own process. Use a different `--tag` for each session; the tags below are examples.

Code: [`src/pyto/examples_benchmarks/gradient_comparison.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/gradient_comparison.py); the per-iteration measurement is in [`src/pyto/examples_benchmarks/_instrument.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/_instrument.py).

| What | Command | Output |
|---|---|---|
| Time per iteration, session 1 (no instrumentation; about 2 h) | `python -m pyto.examples_benchmarks.gradient_comparison --plain --repeats 3 --tag plain_s1` | `Results/GradientComparison_plain_s1/` |
| Time per iteration, session 2 (start it hours after session 1; about 2 h) | `python -m pyto.examples_benchmarks.gradient_comparison --plain --repeats 3 --tag plain_s2` | `Results/GradientComparison_plain_s2/` |
| Per-phase times, AD graph size, peak memory (instrumented; about 35 min) | `python -m pyto.examples_benchmarks.gradient_comparison --repeats 1 --tag instr` | `Results/GradientComparison_instr/` |
| Memory over 10 iterations (about 15 min) | `python -m pyto.examples_benchmarks.gradient_comparison --repeats 1 --max-iters 10 --tag memory` | `Results/GradientComparison_memory/` |
| One-thread runs, bit-identical repeats (about 10 min) | `OMP_NUM_THREADS=1 python -m pyto.examples_benchmarks.gradient_comparison --problems LBracketTopLoad_Stress_Vol --repeats 3 --tag 1thread` | `Results/GradientComparison_1thread/` |

Notes:

- `--problems` and `--max-iters` give short trial runs.
- The script has no thread option. PyTorch and PARDISO read `OMP_NUM_THREADS` when they start, and every run process inherits it. The report header shows the thread count used (`torch threads`).
- OC instead of MMA: add `--methods OC`.
- Each output folder holds `runs.csv`, `pairs.csv`, a Markdown report and one folder per run.

Two small analyses explain details of these runs:

| What | Code | Command | Output |
|---|---|---|---|
| Threshold tie on ThreeHoleBracketThick (two 0/1 designs from one continuous design) | [`docs/paper/analysis/tie_check.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/docs/paper/analysis/tie_check.py) | `python docs/paper/analysis/tie_check.py` | `Results/BinarizationTie/` |
| Every step of an iteration timed separately (where the time goes; about 5 min) | [`docs/paper/analysis/phase_check.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/docs/paper/analysis/phase_check.py) | `PHASE_TAG=_mytag python docs/paper/analysis/phase_check.py` | `Results/C2_phase_check/phase_check_mytag.json` |

`PHASE_TAG` is optional; it keeps the output of an earlier run from being overwritten.

## Solver scaling

`solver_scaling` refines the mesh of EdgeCantilever step by step and, at each size, runs 10 MMA iterations with each linear solver (PARDISO, DPCG, DPCG on the GPU) and each gradient method. It feeds the time-per-iteration figure, its crossover line between the direct and the iterative solver, and the scaling table.

Code: [`src/pyto/examples_benchmarks/solver_scaling.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/solver_scaling.py)

The paper's ladder, 25k to 1M DOF (about 2 h):

```bash
systemd-run --user --scope -p MemoryMax=55G -p MemorySwapMax=0 \
    python -m pyto.examples_benchmarks.solver_scaling --dofs 25000 50000 100000 200000 250000 500000 1000000 --tag scaling
```

The full optimization at 1M DOF, every solver to convergence (up to 150 MMA iterations, AD gradients; PARDISO alone takes about 5 h and tens of GB):

```bash
systemd-run --user --scope -p MemoryMax=60G -p MemorySwapMax=0 \
    python -m pyto.examples_benchmarks.solver_scaling --solvers DPCG_GPU DPCG PARDISO --gradients AUTODIFF \
    --dofs 1000000 --max-iters 0 --tag full
```

`--max-iters 0` runs each problem to its own iteration limit. Short trial:

```bash
python -m pyto.examples_benchmarks.solver_scaling --dofs 25000 50000 --max-iters 3 --tag trial
```

Output: `Results/SolverScaling_<tag>/` (summary CSV, checks CSV, report, plots, one folder per run).

## Finite-difference step check

AD gradients against central finite differences over nine decades of step, for compliance, displacement p-norm, p-norm stress and the inverter output.

Code: [`src/pyto/examples_benchmarks/gradient_fd_check.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/gradient_fd_check.py)

```bash
python -m pyto.examples_benchmarks.gradient_fd_check
```

Output: `Results/GradientFD/fd_vs_step.csv`. The figure is drawn by `make_paper_figures`.

## Review designs

0/1 designs of thermo-elastic BiClamp at 4 and 10 K and of the stress-constrained L-brackets (with and without projection).

Code: [`src/pyto/examples_benchmarks/review_designs.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/review_designs.py)

```bash
python -m pyto.examples_benchmarks.review_designs --tag review
python -m pyto.examples_benchmarks.review_designs --cases BiClampDT4 BiClampDT10 --tag review    # BiClamp only, under a minute
```

Output: `Results/ReviewDesigns_<tag>/<case>/` and `summary.csv`.

## AD showcase

One L-bracket with four objective strings (compliance, p-norm stress, displacement, mass with a compliance limit), plus the inverter and EdgeCantilever. It feeds the formulations figure and two cases of the body-fitted re-analysis.

Code: [`src/pyto/examples_benchmarks/ad_showcase.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/ad_showcase.py)

```bash
python -m pyto.examples_benchmarks.ad_showcase run        # optimizations, about 35 min
python -m pyto.examples_benchmarks.ad_showcase render     # GIFs and PNGs from the saved runs
```

Output: `Results/AD_Showcase/` (another folder: set `PYTO_AD_SHOWCASE_OUT`).

## Body-fitted re-analysis

`body_fitted_study` turns optimized voxel designs into smooth STL parts, meshes them with tetrahedra and analyses them again. It needs the AD showcase (L-bracket and EdgeCantilever) and the GUI session (see below) first.

Code: [`src/pyto/examples_benchmarks/body_fitted_study.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/body_fitted_study.py)

```bash
python -m pyto.examples_benchmarks.body_fitted_study all          # optimize, recover, analyze, images
python -m pyto.examples_benchmarks.body_fitted_study voxeltet     # like-for-like check
python -m pyto.examples_benchmarks.body_fitted_study table        # prints the paper's table
```

Stages can be run one at a time (`optimize`, `recover`, `analyze`, `voxeltet`, `images`, `table`), for all cases or for the cases named after the stage. Output: `Results/BodyFitted/<case>/` (another folder: set `PYTO_BODY_FITTED_OUT`).

## Data figures

`make_paper_figures` draws the time, memory, scaling and finite-difference plots from the recorded results. It runs no optimization. The result folders it reads are named at the top of the script; change them there to use your own runs.

Code: [`src/pyto/examples_benchmarks/make_paper_figures.py`](https://github.com/UW-ERSL/PyTO-AD/blob/main/src/pyto/examples_benchmarks/make_paper_figures.py)

```bash
python -m pyto.examples_benchmarks.make_paper_figures
```

Output: `Results/PaperFigures/fig_*.pdf` and `.png`, and `figures_manifest.csv` (figure, data source, notes).

## Figure scripts in `docs/paper/fig_gen`

The diagrams, renders and design figures are drawn by the scripts in [`docs/paper/fig_gen`](https://github.com/UW-ERSL/PyTO-AD/tree/main/docs/paper/fig_gen). Run them from the repository root like any other script:

```bash
python docs/paper/fig_gen/fig01_graphical_abstract.py
```

Each script writes a PDF and a PNG to `docs/paper/figures/generated/` (git-ignored; set `PYTO_PAPER_FIGURES` to write elsewhere). Optimization runs are cached in `docs/paper/fig_gen/_cache/` (git-ignored). A script reruns an optimization only when its cache file is missing; delete a cache file to rerun it. The shared style is in `_style.py` and `_render.py`, and the figure conventions are in [`FIGURE_GUIDE.md`](https://github.com/UW-ERSL/PyTO-AD/blob/main/docs/paper/fig_gen/FIGURE_GUIDE.md).

| Command | Figure | Inputs |
|---|---|---|
| `python docs/paper/fig_gen/run_round2_designs.py threehole ge` | none (runs the fine-mesh designs; the GE bracket alone, `ge`, takes about 15 min) | writes `_cache/round2_threehole.npz` and `_cache/round2_ge.npz` |
| `python docs/paper/fig_gen/fig01_graphical_abstract.py` | graphical abstract: STL, stress, design, recovered part | `_cache/round2_threehole.npz` |
| `python docs/paper/fig_gen/fig_intro_gegrabcad.py` | GE bracket in the introduction | `_cache/round2_ge.npz` |
| `python docs/paper/fig_gen/fig02_quickstart.py` | the two quick-start designs | runs `docs/examples/quickstart.py` and `quickstart_stress.py` at a finer mesh; cached in `_cache/quickstart_*.npz` |
| `python docs/paper/fig_gen/fig_stl_recovery.py` | STL recovery step by step (Sec. 6.2) | `_cache/quickstart_compliance_80000.npz` (from `fig02_quickstart.py`) |
| `QT_SCALE_FACTOR=2 python docs/paper/fig_gen/gui_session_threehole.py` | none (records the GUI session) | writes `Results/GUISession_ThreeHole/` |
| `python docs/paper/fig_gen/fig04_05_gui.py` | GUI formulation and STL recovery | `Results/GUISession_ThreeHole/raw/` |
| `python docs/paper/fig_gen/fig06_teaching_grid.py` | MBB beam, filter radius against SIMP exponent | 9 runs, cached in `_cache/teaching_*.npz` |
| `python docs/paper/fig_gen/fig13_formulations.py` | one L-bracket, four objectives | `Results/AD_Showcase/` |
| `python docs/paper/fig_gen/fig_sweep_galleries.py` | design galleries and thermo-structural designs | the benchmark sweep and the review designs (folders named at the top of the script) |
| `python docs/paper/fig_gen/fig17_casestudy.py` | body-fitted re-analysis of recovered parts | `Results/BodyFitted/` |

The GUI session drives the real GUI on the screen for a few minutes. It needs a display (`DISPLAY` set, so leave out `PYVISTA_OFF_SCREEN`) and runs at double scale:

```bash
QT_SCALE_FACTOR=2 PYTHONPATH=src python docs/paper/fig_gen/gui_session_threehole.py
```

`--keep-recovered` records the screen captures again but keeps the recovered STL, project and logs of the earlier session.

## Quick-start listings

The listings of the paper are the tested scripts in [`docs/examples/`](https://github.com/UW-ERSL/PyTO-AD/tree/main/docs/examples). Each takes under a minute at the listings' 20k DOF and saves its design image in the folder it is started from:

```bash
python docs/examples/quickstart.py                 # compliance, three-hole bracket -> quickstart_topology.png
python docs/examples/quickstart_stress.py          # the same with a stress objective (Listing 2, Fig. 3b)
python docs/examples/quickstart_displacement.py    # the same with a displacement objective
```

They are part of the test suite ([Testing](testing.md)).
