# Figure guide (PyTO-AD paper)

These rules apply to every figure made in this repository: the paper's figures and the README images. The figure scripts read the shared values from `docs/paper/fig_gen/_style.py` (diagrams and renders) and from `PAPER_RC` in `src/pyto/examples_benchmarks/make_paper_figures.py` (data plots). Change a rule here, and in those two places, never in a single script.

## Rules

1. **Journal conventions (Springer artwork guidelines).**
   - Figure parts are labelled with lowercase letters in parentheses: (a), (b), (c), and so on; no digits, even for steps in a sequence.
   - Inside a figure, a part carries only its label "(a)". What the part shows goes in the LaTeX caption, as "(a)~…, (b)~…".
   - No titles inside figures. Axis labels, colour-bar labels, legends, row and column headers of a parameter grid, and data values written on a tile are allowed, because they are labels, not titles.
2. **Font.**
   - Use Helvetica-class sans serif: `["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]`. The first one installed is used; Liberation Sans has Arial's metrics.
   - Math text uses the same sans face (`mathtext.fontset = "custom"`, `rm/it/bf = sans`).
   - Code strings (formulas, function names) are set in monospace.
   - Use 8 pt for labels and 7 pt for tick labels, never below 6 pt at final size.
3. **Size.**
   - The `fig_gen` figures are drawn at the full text width, 5.15 in (`\linewidth` of the Springer `sn-jnl` class).
   - The data plots of `make_paper_figures.py` are drawn at 4.38 in (0.85\linewidth) or 4.12 in (0.80\linewidth) (`FINAL_WIDTH`); the other data plots at 3.5 in.
4. **Colours.**
   - **Topology:** designs, voxel meshes, recovered STL parts and their tetrahedral meshes, and sweep galleries use PyTO-AD's own look, as `plot_mesh` in `src/pyto/physics/structural/hex_structural_fea.py` draws it: `lightgreen` (#90EE90) elements, black edges and dark-red (#B00000) load arrows. These renders are never recoloured.
   - Supports are blue (#0072B2).
   - An undesigned domain is pale green (#D4F2D4).
   - Continuous density runs from white (0) to green #3E8E3E (1).
   - Field plots (von Mises stress, temperature) use a perceptual colour map (viridis), with a colour bar that has a label and a unit.
   - Data plots use the Okabe-Ito colours of `make_paper_figures.py`: one colour per solver, AD solid with filled markers, analytical dashed with open markers.
5. **Output.**
   - Each script writes a vector PDF (for LaTeX) and a 600 dpi PNG (preview).
   - `fig_gen` scripts write to `docs/paper/figures/generated/` (git-ignored; set `PYTO_PAPER_FIGURES` to write elsewhere).
   - `make_paper_figures.py` writes to `Results/PaperFigures/`.
6. **Captions.**
   - The caption states what each part shows, using the texts in the table below, plus the numbers that make the figure checkable (DOF, iterations, objective values).
   - Keep the caption and this table in step.

## Figures and their part captions

Rows are keyed by the LaTeX `\label`, in the order of the paper.

| Label | File | Script | Parts |
|---|---|---|---|
| `fig:intro_gegrabcad` | `generated/fig_intro_gegrabcad` | `fig_gen/fig_intro_gegrabcad.py` (after `run_round2_designs.py ge`) | GEGrabCAD at 326,691 DOF: (a) input STL with the supports (blue) and load (red), load arrow; (b) material iso-surface of the design after Gaussian smoothing (σ = 1 grid spacing), without the Boolean step (the GE STL has two non-manifold edges) |
| `fig:graphical_abstract` | `generated/fig01_graphical_abstract` | `fig_gen/fig01_graphical_abstract.py` (after `run_round2_designs.py threehole`) | 2×2, ThreeHoleBracketThick at 211,410 DOF, one camera and one scale: (a) STL with supports and load; (b) von Mises stress of the solid domain, colour bar 0–36 MPa (99.5th percentile); (c) optimized design (density > 0.5); (d) recovered smooth STL |
| `fig:quickstart` | `generated/fig02_quickstart` | `fig_gen/fig02_quickstart.py` | ThreeHoleBracketThick, the two quick-start scripts at `nDOFDesired=80000`, the recovered STL of each design: (a) `Compliance()` (`docs/examples/quickstart.py`); (b) `StressPNorm()` (`docs/examples/quickstart_stress.py`). Legend below |
| `fig:gui_formulation` | `generated/fig04_gui_formulation` | `fig_gen/gui_session_threehole.py` (records the GUI session), then `fig_gen/fig04_05_gui.py` | (a) input STL with the supports and the 10 kN load, geometry semi-transparent; (b) Objective tab, `Compliance()`; (c) Constraints tab, `VolumeFraction() <= 0.25`; (d) gradient check before the run; (e) live objective and constraint plot up to iteration 15; (f) density in the 3D view at iteration 15; (g) recovered smooth STL. GUI text at ≥ 6 pt in print (checked by the script) |
| `fig:stlrecovery` | `generated/fig_stl_recovery` | `fig_gen/fig_stl_recovery.py` | STL recovery of the quick-start compliance design, after Aher's thesis: (a) voxel design; (b) void elements; (c) CNN-smoothed void iso-surface; (d) recovered part; (e) close-up of the loaded hole on the recovered part. CNN seeded (0) |
| `fig:teaching` | `generated/fig06_teaching_grid` | `fig_gen/fig06_teaching_grid.py` | MBB beam grid: rows filter radius r = 1.1, 1.5, 3 elements; columns SIMP exponent p = 1, 3, 5; tile labels c₀/₁ and gray fraction (0.1 < x < 0.9) |
| `fig:sweep_gallery` | `generated/fig_sweep_gallery_compliance` | `fig_gen/fig_sweep_galleries.py` | compliance designs of the benchmark sweep: (a) Table; (b) LBracketThickMidLoad; (c) LBracketThickTopLoad; (d) Multiload; (e) EdgeCantilever; (f) ThreeHoleBracket; (g) TorquePlate; (h) Mitchell |
| `fig:formulations` | `generated/fig13_formulations` | `fig_gen/fig13_formulations.py` | one L-bracket: (a) `Compliance()`; (b) `StressPNorm() / YieldStrength`; (c) `Displacement(FootEnd, magnitude, pnorm)`; (d) `Mass()` subject to `Compliance() <= 0.536` |
| `fig:gallery_nhg` | `generated/fig14_gallery_no_handwritten_gradient` | `fig_gen/fig_sweep_galleries.py` | 1×4: (a) Inverter; (b) CentrifugalPlate; (c) GravityPlate; (d) LBracketTopLoad_Vol_Stress |
| `fig:thermostructural` | `generated/fig15_thermostructural` | `fig_gen/fig_sweep_galleries.py` | (a) BiClamp, ΔT = 0 K; (b) BiClamp, ΔT = 1 K; (c) half MBB beam (Ooms et al. set-up) without heating; (d) the same with the hot lower edge. Each pair at one scale; compliance on each tile |
| `fig:casestudy_stl` | `generated/fig17_casestudy` | `fig_gen/fig17_casestudy.py` | ThreeHoleBracketThick: (a) voxel design; (b) recovered STL; (c) tetrahedral mesh. Stress-designed L-bracket, von Mises on one scale capped at 4 MPa: (d) voxel design; (e) recovered part |
| `fig:scaling` | `solver_scaling/fig_scaling_time_per_iteration_vs_dofs` | `make_paper_figures.py` | single plot: time per MMA iteration against DOF; dashed line where PARDISO-AD becomes slower than DPCG-AD on the CPU |
| `fig:adtime` | `ad_vs_analytical/fig_ad_vs_analytical_time_per_iteration_mma` | `make_paper_figures.py` | single plot: median time per iteration, AD and analytical, and AD's extra time, per problem |
| `fig:admemory` | `solver_scaling/fig_scaling_ad_graph_memory_vs_elements` | `make_paper_figures.py` | single plot: bytes autograd saves per iteration against the number of elements |

## Regenerating

From the repository root, with the PyToLib environment:

```bash
export PYTHONPATH=src MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true
for f in fig01_graphical_abstract fig02_quickstart fig_stl_recovery fig06_teaching_grid \
         fig13_formulations fig_sweep_galleries fig_intro_gegrabcad fig17_casestudy fig04_05_gui; do
    python docs/paper/fig_gen/$f.py; done
python -m pyto.examples_benchmarks.make_paper_figures      # the data plots
```

The GUI figure needs the recorded session first: `QT_SCALE_FACTOR=2 PYTHONPATH=src python docs/paper/fig_gen/gui_session_threehole.py` drives the real GUI on the display for a few minutes and writes its captures to `Results/GUISession_ThreeHole/`; `fig04_05_gui.py` only crops and places them, without editing them.

Optimization runs of the `fig_gen` scripts are cached in `docs/paper/fig_gen/_cache/` (git-ignored); delete a cache file to rerun it. The command and inputs of every figure are listed in [Reproducing the paper](../../reference/reproducing-the-paper.md).
