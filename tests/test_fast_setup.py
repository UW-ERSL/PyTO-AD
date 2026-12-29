"""O(n) / bounded-memory setup paths (default since 2026-12-15) against plain reference versions of what they replaced:
find_connected_components (was O(n^2), now scipy csgraph), deflation small-group merge (was all pairs at once, now in
blocks), STL triangle -> node mapping (was all points per triangle, now KD-tree candidates). The extrude filter's set
membership is covered by tests/test_extrude_filter.py.
"""
import os
from collections import deque

import numpy as np
import pytest
import torch

from pyto.examples_benchmarks.topopt_structural_benchmarks import StructuralTOExamples, getStructuralTOProblem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def box_mesh():
    return getStructuralTOProblem(StructuralTOExamples.EdgeCantilever, 20000)[0]


def _components_bfs(mesh, threshold=0.01):
    """Reference: breadth-first search over elemNeighborsArray, components in order of their smallest element."""
    solid = np.asarray(mesh.elemPseudoDensity) > threshold
    seen, comps = np.zeros(mesh.num_elems, bool), []
    for e in np.flatnonzero(solid):
        if seen[e]:
            continue
        seen[e], queue, comp = True, deque([e]), []
        while queue:
            i = queue.popleft()
            comp.append(i)
            for j in mesh.elemNeighborsArray[i]:
                if j != -1 and solid[j] and not seen[j]:
                    seen[j] = True
                    queue.append(j)
        comps.append(np.sort(comp))
    return comps


@pytest.mark.parametrize("density", ["solid", "islands", "empty"])
def test_connected_components(box_mesh, density):
    n = box_mesh.num_elems
    rho = {"solid": np.ones(n), "islands": (np.random.default_rng(0).random(n) > 0.93).astype(float),
           "empty": np.zeros(n)}[density]
    box_mesh.setPseudoDensity(torch.tensor(rho))
    ref, got = _components_bfs(box_mesh), box_mesh.find_connected_components()
    assert len(ref) == len(got)
    if density == "islands":
        assert len(ref) > 10                       # the case has many components, of different sizes
    for a, b in zip(ref, got):                     # same components, same order (by smallest element)
        np.testing.assert_array_equal(a, b)


def test_nearest_valid_group_blocks():
    from pyto.solve.deflation import _nearest_valid_group
    g = np.stack(np.meshgrid(np.arange(30.), np.arange(20.), np.arange(4.), indexing="ij"), -1).reshape(-1, 3)
    rng = np.random.default_rng(1)
    small = rng.choice(len(g), 300, replace=False)
    valid = np.setdiff1d(np.arange(len(g)), small)
    g[small[:100], 0] += 0.5                       # midway between two grid points: ties, first index wins
    ref = np.argmin(np.linalg.norm(g[small][:, None, :] - g[valid][None, :, :], axis=2), axis=1)   # all at once
    np.testing.assert_array_equal(_nearest_valid_group(g, small, valid, block=3 * len(valid) * 7), ref)  # blocks of 7


def test_stl_points_near_each_triangle():
    from pyto.core.hex_mesher import HexMesher
    mesh = HexMesher()
    mesh.createMeshFromSTLFile(os.path.join(ROOT, "Models", "LBracketThick", "LBracketThick.STL"), nElemsDesired=7000)
    nodes = mesh.get_boundary_nodes()
    pts, tol = mesh.node_xyz[nodes], 0.707 * min(mesh.elem_size)
    tris = np.arange(mesh.stlGeom.stl_n_triangles)
    ref = [np.flatnonzero(mesh.stlGeom.find_points_triangle_distances_vectorized(pts, t) < tol) for t in tris]
    got = list(mesh.stlGeom.points_near_each_triangle(pts, tris, tol))
    assert sum(len(a) for a in ref) > 0
    for a, b in zip(ref, got, strict=True):
        np.testing.assert_array_equal(a, b)
    ref_nodes = np.unique(np.concatenate([nodes[ref[t]] for t in tris[::3]]))
    np.testing.assert_array_equal(np.sort(mesh.get_nodes_on_triangles(tris[::3])), ref_nodes)
