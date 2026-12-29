"""DPCG_MF: deflated PCG with K never assembled (pyto.solve.matrix_free.DeflationProduct, after
Yadav & Suresh 2014).

Ke annihilates rigid motions (why elements inside one group are skipped); A W element by element against the assembled
product (supports, springs, near-void densities, an STL voxel mesh); solutions and CG iterations against assembled
DPCG with the same deflation space and against the direct solve; groups built when the FE solver has none; gradients
(compliance and objectives that are not self-adjoint) against the direct solve; thermal (one DOF per node, no
rigid-body deflation space: Jacobi PCG with the matrix-free operator); the analytical adjoint solve.
"""
import numpy as np
import pytest
import torch

import pyto.physics.structural.hex_structural_fea as hex_structural_fea
import pyto.physics.thermal.hex_thermal_fea as hex_thermal_fea
from pyto.autodiff.material_model import MaterialModel
from pyto.autodiff.qoi import responses
from pyto.examples_benchmarks.topopt_structural_benchmarks import StructuralTOExamples, getStructuralTOProblem
from pyto.examples_benchmarks.topopt_thermal_benchmarks import ThermalTOExamples, getThermalTOProblem
from pyto.solve import deflation
from pyto.solve.solvers import Solvers

NDOF = 12000


def _problem(physics, ndof=6000):
    if physics == "structural":
        return getStructuralTOProblem(StructuralTOExamples.ShortCantileverTipLoad, nDOFDesired=ndof)[:4]
    return getThermalTOProblem(ThermalTOExamples.HeatPlate, nDOFDesired=ndof)[:4]


def _named(name, ndof=NDOF):
    return getStructuralTOProblem(getattr(StructuralTOExamples, name), nDOFDesired=ndof)[:4]


def _with_springs(problem):
    mesh, _, bc, _ = problem
    loaded = np.flatnonzero(np.asarray(bc.force))[:3]
    mesh.externalSprings = [(1e3 * (i + 1), int(d)) for i, d in enumerate(loaded)]
    return problem


CASES = {"structural_springs": lambda: _with_springs(_problem("structural", NDOF)),
         "thermal": lambda: _problem("thermal", NDOF),
         "ThreeHoleBracketThick": lambda: _named("ThreeHoleBracketThick")}


def _fe(problem, solver, **kw):
    mesh, mat_prop, bc, body = problem
    cls = (hex_structural_fea.HexStructuralFEA if bc.num_dofs == 3 * mesh.num_nodes
           else hex_thermal_fea.HexThermalFEA)
    return cls(mesh=mesh, mat_prop=mat_prop, bc=bc, solver=solver, elem_body_force=body, **kw)


def _densities(n, seed=0):
    return torch.tensor(np.random.default_rng(seed).uniform(0.1, 1.0, n), dtype=torch.float64)


def _objectives(fe, u, x):
    """Objectives that are not self-adjoint (weighted sum, sum of squares) and the built-in responses."""
    c = torch.tensor(np.random.default_rng(2).standard_normal(u.numel()), dtype=u.dtype)
    out = {"linear": c @ u, "quadratic": (u ** 2).sum()}
    if fe.bc.num_dofs == 3 * fe.mesh.num_nodes:
        out.update(compliance=responses.compliance(u, x, fe), displacement=responses.displacement(u, x, fe),
                   stress_pnorm=responses.stress_pnorm(u, x, fe), reaction=responses.reaction_force(u, x, fe))
    else:
        out.update(temperature=responses.temperature(u, x, fe), compliance=responses.thermal_compliance(u, x, fe))
    return out


def _gradients(problem, solver, x0, **kw):
    fe = _fe(problem, solver, **kw)
    probe = torch.tensor(np.random.default_rng(1).standard_normal(x0.numel()), dtype=torch.float64)
    x = x0.clone().requires_grad_(True)
    u = fe.solve(x, MaterialModel.SIMP)
    out = {}
    for name, J in _objectives(fe, u, x).items():
        (g,) = torch.autograd.grad(J, x, retain_graph=True)
        out[name] = (float(J.detach()), float(g @ probe))
    return out


def _compare(ref, mf, tol=1e-6):
    for name in ref:
        (Jr, gr), (Jm, gm) = ref[name], mf[name]
        assert abs(Jm - Jr) <= tol * abs(Jr), f"{name}: J {Jr:.10e} vs {Jm:.10e}"
        assert abs(gm - gr) <= tol * abs(gr), f"{name}: gradient {gr:.10e} vs {gm:.10e}"

STRUCTURAL = ["structural_springs", "ThreeHoleBracketThick"]


def _dsolver(mesh):
    """The deflation space the benchmarks build (solver_scaling.run_one)."""
    ds = deflation.DeflationSolver()
    n = max(ds.minGroups, round(3 * mesh.num_nodes / ds.dofPerGroup))
    ds.create_deflation_groups(mesh, n)
    ds.create_deflation_matrix(mesh)
    return ds


def _near_void(n):
    x = _densities(n)
    x[::7] = 1e-3                                               # SIMP weight 1e-9
    return x


def test_element_stiffness_annihilates_rigid_motions():
    fe = _fe(_problem("structural"), Solvers.SPSOLVE)
    Ke = fe.elem_stiff_torch[0].numpy()
    nodes = np.asarray(fe.mesh.elemArray, dtype=np.int64).reshape(-1, 8)[0]
    r = fe.mesh.node_xyz[nodes] - np.array([0.3, -1.2, 2.0])   # rotations about an arbitrary centre
    R = np.zeros((8, 3, 6))
    R[:, :, :3] = np.eye(3)
    R[:, 0, 4], R[:, 0, 5] = r[:, 2], -r[:, 1]                  # the columns of deflation.create_deflation_matrix
    R[:, 1, 3], R[:, 1, 5] = -r[:, 2], r[:, 0]
    R[:, 2, 3], R[:, 2, 4] = r[:, 1], -r[:, 0]
    R = R.reshape(24, 6)
    assert np.linalg.norm(Ke @ R) <= 1e-12 * np.linalg.norm(Ke) * np.linalg.norm(R)


@pytest.mark.parametrize("case", STRUCTURAL)
def test_deflation_product_equals_assembled(case):
    problem = CASES[case]()
    ds = _dsolver(problem[0])
    fe = _fe(problem, Solvers.DPCG_MF, dsolver=ds)
    with torch.no_grad():
        fe.solve(_near_void(problem[0].num_elems), MaterialModel.SIMP)
    fac = fe._last_solve["factorization"]
    assert fe.stiff_mtrx is None and fac.skipped > 0             # nothing assembled; interior elements skipped
    AW_ref = (fac.A.assemble() @ ds.W).toarray()
    AW = fac.AW.toarray()
    assert np.abs(AW - AW_ref).max() <= 1e-12 * np.abs(AW_ref).max()


@pytest.mark.parametrize("case", STRUCTURAL)
def test_dpcg_mf_matches_assembled_dpcg(case):
    problem = CASES[case]()
    x = _near_void(problem[0].num_elems)
    ds = _dsolver(problem[0])
    asm, mf = _fe(problem, Solvers.DPCG, dsolver=ds, rtol=1e-10), _fe(problem, Solvers.DPCG_MF, dsolver=ds, rtol=1e-10)
    with torch.no_grad():
        u_asm = asm.solve(x, MaterialModel.SIMP)
        its_asm = ds.last_iterations
        u_mf = mf.solve(x, MaterialModel.SIMP)
        its_mf = mf._last_solve["factorization"].last_iterations
        u_direct = _fe(problem, Solvers.SPSOLVE).solve(x, MaterialModel.SIMP)
    assert torch.linalg.norm(u_mf - u_asm) <= 1e-8 * torch.linalg.norm(u_asm)
    assert torch.linalg.norm(u_mf - u_direct) <= 1e-7 * torch.linalg.norm(u_direct)
    assert its_asm > 5 and abs(its_mf - its_asm) <= 2, (its_asm, its_mf)


def _gpu_ok():
    try:
        import cupy
        return torch.cuda.is_available() and cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA from torch and CuPy")
@pytest.mark.parametrize("case", STRUCTURAL)
def test_dpcg_mf_gpu_matches_cpu(case):
    problem = CASES[case]()
    x = _near_void(problem[0].num_elems)
    ds = _dsolver(problem[0])
    us, its = [], []
    for gpu in (False, True):
        ds.use_gpu = gpu
        fe = _fe(problem, Solvers.DPCG_MF, dsolver=ds, rtol=1e-10)
        with torch.no_grad():
            us.append(fe.solve(x, MaterialModel.SIMP))
        its.append(fe._last_solve["factorization"].last_iterations)
    assert torch.linalg.norm(us[1] - us[0]) <= 1e-8 * torch.linalg.norm(us[0])
    assert its[0] > 5 and abs(its[1] - its[0]) <= 2, its


def test_dpcg_mf_builds_its_groups():
    problem = _problem("structural", NDOF)
    x = _densities(problem[0].num_elems)
    with torch.no_grad():
        u_mf = _fe(problem, Solvers.DPCG_MF).solve(x, MaterialModel.SIMP)
        u_direct = _fe(problem, Solvers.SPSOLVE).solve(x, MaterialModel.SIMP)
    assert torch.linalg.norm(u_mf - u_direct) <= 1e-7 * torch.linalg.norm(u_direct)


@pytest.mark.parametrize("case, rtol, tol", [("structural_springs", 1e-9, 1e-6), ("thermal", 1e-11, 1e-6),
                                             ("GravityPlate", 1e-9, 1e-4)])
def test_dpcg_mf_gradients_match_direct(case, rtol, tol):
    """Structural: rtol 1e-9, not 1e-11 as for thermal. DPCG (assembled or not) never corrects the coarse part W^T r
    of the residual, which stays at its starting round-off, and the iteration diverges once |r| reaches it. That floor
    is ~1e-11 |f| for structural_springs and 4e-10 |f| for GravityPlate (coarse matrix condition number 1.4e9), where
    the assembled DPCG diverges at rtol 1e-10 as well (and both at 5e-10). Thermal (Jacobi PCG, no deflation) has no
    such floor. GravityPlate, tol 1e-4: so close to its floor, the reaction-force gradient's error is round-off and
    varies with the groups, 2e-7 to 1.2e-5 (2026-12-29: 242 groups, 500 DOF each, 2.3e-7; 171 groups, 800 DOF each,
    the default, 1.2e-5; with no element skipped in DeflationProduct, 4.8e-6 and 7.4e-7)."""
    problem = _named(case) if case == "GravityPlate" else CASES[case]()
    x0 = _densities(problem[0].num_elems)
    _compare(_gradients(problem, Solvers.SPSOLVE, x0), _gradients(problem, Solvers.DPCG_MF, x0, rtol=rtol), tol)


def test_dpcg_mf_thermal_uses_jacobi_pcg():
    problem = _problem("thermal", NDOF)
    x = _densities(problem[0].num_elems)
    mf = _fe(problem, Solvers.DPCG_MF)
    with torch.no_grad():
        u_mf = mf.solve(x, MaterialModel.SIMP)
        u_direct = _fe(problem, Solvers.SPSOLVE).solve(x, MaterialModel.SIMP)
    assert mf.stiff_mtrx is None and mf._last_solve["factorization"].W is None
    assert torch.linalg.norm(u_mf - u_direct) <= 1e-7 * torch.linalg.norm(u_direct)


def test_dpcg_mf_adjoint_solve_for_analytical_sensitivities():
    problem = _problem("structural", NDOF)
    x = _densities(problem[0].num_elems)
    direct, mf = _fe(problem, Solvers.SPSOLVE), _fe(problem, Solvers.DPCG_MF, rtol=1e-9)
    rhs = np.random.default_rng(4).standard_normal(problem[2].num_dofs)
    lams = []
    for fe in (direct, mf):
        with torch.no_grad():
            fe.solve(x, MaterialModel.SIMP)
        lams.append(fe.adjoint_solve(rhs))
    assert np.linalg.norm(lams[1] - lams[0]) <= 1e-7 * np.linalg.norm(lams[0])
