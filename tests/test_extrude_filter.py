"""Extrude filters (src/pyto/topopt/filters.py, _createExtrudeFilter): each row averages the elements on its line along
the axis, as the per-axis loops did before 2026-12-15 (O(n^2) then, O(n) now; same matrix, checked against the old code
on EdgeCantilever and ThreeHoleBracketThick for X, Y and Z): weight 1/(len(line) + 1), with the line's first (lowest
index) element counted twice, so its own row sums to 2 and every other row to 1."""
import numpy as np
import pytest

from pyto.examples_benchmarks.topopt_structural_benchmarks import StructuralTOExamples, getStructuralTOProblem
from pyto.topopt import filters


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_extrude_filter_averages_each_line(axis):
    mesh = getStructuralTOProblem(StructuralTOExamples.EdgeCantilever, nDOFDesired=3000)[0]   # solid box
    A = filters._createExtrudeFilter(mesh, axis).tocsr()
    other = [a for a in range(3) if a != axis]
    _, line = np.unique(np.round(mesh.elem_centers[:, other] / np.asarray(mesh.elem_size)[other], 6), axis=0,
                        return_inverse=True)
    line = line.ravel()
    x = np.random.default_rng(1).random(mesh.num_elems)
    y = A @ x
    for l in range(line.max() + 1):
        L = np.flatnonzero(line == l)                      # ascending: L[0] is the line's first element
        for r in L:
            assert set(A[r].indices) == set(L)
        mean = (x[L].sum() + x[L[0]]) / (len(L) + 1)
        np.testing.assert_allclose(y[L[1:]], mean, rtol=1e-13)
        np.testing.assert_allclose(y[L[0]], 2 * mean, rtol=1e-13)


@pytest.mark.parametrize("extrude", ["ExtrudeX", "ExtrudeZ"])
def test_filter_chain_matches_multiplied_out_filter(extrude):
    """createFilters keeps the factors (FilterChain, 2026-12-15) instead of their product: same H x, H^T y, Hs, and
    the same torch filter (forward, transpose, autograd) as the multiplied-out matrix used before."""
    import types
    import torch
    from pyto.topopt.common import createFilters
    from pyto.topopt.drivers._shared import TorchDensityFilter
    mesh, _, _, _, tp = getStructuralTOProblem(StructuralTOExamples.EdgeCantilever, nDOFDesired=3000)
    setattr(tp, extrude, True)                               # EdgeCantilever also has ZSymmetry: three or four factors
    H, Hs = createFilters(types.SimpleNamespace(mesh=mesh), tp)
    assert isinstance(H, filters.FilterChain)
    assert tp.ZSymmetry and not (tp.XSymmetry or tp.YSymmetry or tp.ZAxisAngularSymmetry)
    M = (filters.createSmoothingFilter(mesh, tp.RelativeFilterRadius)[0] * filters.createZSymmetryFilter(mesh)
         * getattr(filters, f"create{extrude[-1]}ExtrudeFilter")(mesh)).tocsr()   # what createFilters returned before
    np.testing.assert_allclose(H.tocoo().toarray(), M.toarray(), rtol=1e-12, atol=1e-15)
    rng = np.random.default_rng(2)
    x, Y = rng.random(mesh.num_elems), rng.random((mesh.num_elems, 3))
    np.testing.assert_allclose(H @ x, M @ x, rtol=1e-12)
    np.testing.assert_allclose(H * Y, M @ Y, rtol=1e-12)
    np.testing.assert_allclose(H.T @ x, M.T @ x, rtol=1e-12)
    np.testing.assert_allclose(Hs, np.asarray(M.sum(1)).ravel(), rtol=1e-12)
    fc, fm = TorchDensityFilter(H, Hs), TorchDensityFilter(M, Hs)
    xt = torch.tensor(x, requires_grad=True)
    w = torch.tensor(rng.random(mesh.num_elems))
    (fc(xt) * w).sum().backward()
    g_chain = xt.grad.clone(); xt.grad = None
    (fm(xt) * w).sum().backward()
    np.testing.assert_allclose(fc(xt).detach(), fm(xt).detach(), rtol=1e-12)
    np.testing.assert_allclose(g_chain, xt.grad, rtol=1e-12)
    G = torch.tensor(rng.random((2, mesh.num_elems)))
    np.testing.assert_allclose(fc.transpose(G), fm.transpose(G), rtol=1e-12)
