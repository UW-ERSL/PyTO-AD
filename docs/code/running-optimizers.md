# Running the optimizers

This page describes PyTO's optimizer, MMA: what it can solve, how to call it, and what it returns. It is for anyone running optimizations from code.

## The method
| Method | Function | Solves | Gradient |
|---|---|---|---|
| **MMA** (Method of Moving Asymptotes) | `topopt_mma` in `pyto.topopt.drivers.mma` | any objective and any number of constraints, all physics | autograd, or [analytical](gradients.md) for compliance, p-norm stress and volume fraction |

`pyto.topopt.capabilities.method_support(spec, physics, body_force)` returns, for a formulation, which methods apply. The GUI uses it to fill its method list.

## MMA
```python
from pyto.topopt.drivers.mma import topopt_mma

u, history, success, message, n_fea = topopt_mma(
    fe_solver, to_params,
    maxMMAIterations=150,        # iteration limit
    timeLimitSecs=36000,         # wall-clock limit
    move_limit=None,             # max change of a density per iteration; None: to_params.MoveLimit (0.2)
    kkt_tol=1e-6, objective_tol=1e-4, constraint_tol=1e-4,   # convergence tests
    print_progress=True,         # print each iteration
    binarize_topology=True,      # round the final design to 0/1 (keeping its volume) and evaluate it
    feasibility_tol=0.01,        # constraint violation allowed for success (normalized: 0.01 = 1 % over the limit)
    progress_callback=None,      # fn(message: str): receives log messages instead of print
    iteration_callback=None)     # fn(history: dict): called after every iteration
```
- **Convergence:** it stops when the objective changes by less than `objective_tol` and the constraints hold within `constraint_tol`, when the KKT residual is below `kkt_tol`, or at the iteration or time limit. With Heaviside projection on, the objective test is off, so β can finish its continuation.
- **Final evaluation:** the returned design is evaluated once more with the filter turned off, because the design is already physical. With `binarize_topology=True` it is first thresholded to 0/1 at the level that keeps the volume. So the **last history entry is the delivered design**; the one before it is the last continuous iterate.
- **Safeguard:** if the 0/1 design is more than twice as bad as the last continuous iterate (thresholding cut a load or heat path), the continuous design is returned instead and `message` says so.
- **Feasibility:** `success` is `False` if a constraint of the returned design is violated by more than `feasibility_tol` (normalized, so 0.01 is 1 % over a `<=` limit or under a `>=` limit), or if the optimizer stopped on a NaN. `message` then names each violated constraint with its value, limit and violation.
- **Stress constraints:** with `MaxStress()` or `StressFailureFactor()`, `history["status"]["stress_peak"]` gives the true peak von Mises stress on the solid elements of the returned design, the limit in Pa, and their ratio; `message` warns when the peak is more than 1 % over. `success` still follows the constraint the optimizer was given (the p-norm estimate of the peak), because on voxel meshes part of the peak sits on staircase corners and grows as the mesh is refined. A met `StressPNorm() <= b` already bounds the peak of a 0/1 design, so it has no `stress_peak`.
- **Start:** a uniform density, `to_params.InitialDensity`; when it is `None`, the volume-fraction limit if there is one, else 0.5. For minimum-mass problems with stress limits, a solid start (1.0) with `to_params.MoveLimit = 0.1` avoids large stress swings (see the `LBracketTopLoad_Mass_StressFF` benchmark).
- **Output:** with `print_progress=False` and no `progress_callback`, `topopt_mma` prints nothing, not even the final summary.

## What comes back
| Return | Meaning |
|---|---|
| `u` | solution of the final design (numpy): displacements or temperatures |
| `history` | per-iteration values, below |
| `success` | `False` if a constraint of the returned design is violated (beyond `feasibility_tol`) or the run hit a NaN |
| `message` | `"No errors."`, or a warning or error |
| `n_fea` | number of FE solves |

| `history` key | Content |
|---|---|
| `objective` | objective per iteration, in physical units (for `maximize`, the minimized value, i.e. −f) |
| `volfrac` | mean physical density per iteration |
| `constraint_1`, `constraint_2`, ... | each constraint in its normalized form `g ≤ 0` (`value/limit − 1` for a `<=` constraint) |
| `status` | after the run: `stop_reason` (`converged`, `iteration limit`, `time limit` or `NaN`), `iterations`, and per constraint `name`, `value`, `op`, `limit`, `violation` (normalized `g`) and `met`; `stress_peak` (`max_von_mises`, `limit`, `ratio`) with a `MaxStress()` or `StressFailureFactor()` constraint, else `None` |

The design itself is on the mesh: `fe_solver.mesh.elemPseudoDensity`. For plots and evaluation, see [Part 3](../postprocessing/history-and-convergence.md).

## Callbacks: live monitoring
```python
def on_iteration(history):
    print(len(history["objective"]), history["objective"][-1])

topopt_mma(fe, to_params, iteration_callback=on_iteration, print_progress=False)
```
`iteration_callback` gets the whole history after every iteration; the GUI draws its live plot from it. `progress_callback` receives the text messages the driver would print.

## Performance
- **Mesh size** dominates. Start around 5 000–25 000 unknowns (`nDOFDesired`), then refine.
- **Solver:** PARDISO is several times faster than SPSOLVE. Its factorization is reused for the gradient's adjoint solve.
- **Solves per iteration:** one FE solve, plus one adjoint solve per objective or constraint that depends on the solution. Volume and mass need none. `pyto.topopt.capabilities.cost_estimate(spec)` states it for a formulation.
- **Analytical gradients** avoid building the autograd graph and are faster where available; see [Gradients](gradients.md).

---
Next: [Gradients](gradients.md) · [Back to contents](../README.md)
