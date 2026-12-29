"""Node sets of supports, loads and named selections, without Qt (used by the GUI and the project runner).

A selection entry is a dict with any of these keys; the node set is the union of what they select, all among the
surface (boundary) nodes of the voxel mesh:
  triangles  STL triangle indices (nodes within tol of them; tol = 0.8 x the smallest element size, as in the GUI)
  points     coordinates; the nearest surface node of each
  regions    stored GUI box selections {'normals', 'origins'} (6 planes each)
  box        [[xmin, ymin, zmin], [xmax, ymax, zmax]]; surface nodes inside it, widened by tol
  normal     [nx, ny, nz]; keeps only nodes on voxel faces whose outward normal is within 60 degrees of it.
             Alone, it selects every such node (e.g. [-1, 0, 0]: the faces looking towards -x).
"""
import numpy as np


def nearest_surface_nodes(points, boundary_nodes, boundary_points):
    """Nearest surface (boundary) mesh node of each point: (node indices, distances).

    Node loads/supports are stored as coordinates (STL vertices the user clicked), not mesh node numbers, so they
    survive remeshing; they are mapped to the current mesh here."""
    from scipy.spatial import cKDTree
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.array([], dtype=int), np.array([])
    dist, idx = cKDTree(np.asarray(boundary_points)).query(pts)
    return np.asarray(boundary_nodes)[idx].astype(int), dist


def points_in_region(points, region):
    """Boolean mask of the points inside a stored box region: on the inner side of every plane (VTK convention:
    n . (x - o) <= 0 inside), i.e. inside the box through the whole depth."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = np.asarray(region["normals"], dtype=float)
    o = np.asarray(region["origins"], dtype=float)
    return np.all(np.einsum("pk,jk->pj", pts, n) - np.sum(n * o, axis=1)[None, :] <= 1e-12, axis=1)


def heat_flux_total(flux, triangle_areas_m2, length_units_per_m=1.0):
    """Total heat (W) of a heat flux entered per display area (W/unit^2) over STL triangles whose areas are in m^2
    (STL files are read as metres). length_units_per_m: display length units per metre (1 for MKS, 1000 for mmKS)."""
    return float(flux) * length_units_per_m ** 2 * float(np.sum(triangle_areas_m2))


def outward_face_nodes(mesh, normal):
    """Nodes on the boundary faces of the voxel mesh whose outward normal is within 60 degrees of `normal`."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    elems = np.asarray(mesh.elemArray)[:, :8]
    xyz = np.asarray(mesh.node_xyz, dtype=float)[elems]                # (elements, 8, 3)
    c = xyz.mean(axis=1)
    ijk = np.rint((c - c.min(axis=0)) / np.asarray(mesh.elem_size, dtype=float)).astype(np.int64) + 1
    m = int(ijk.max()) + 2
    key = lambda a: (a[:, 0] * m + a[:, 1]) * m + a[:, 2]
    cells = key(ijk)
    found = []
    for axis in range(3):
        for s in (-1, 1):
            if s * n[axis] <= 0.5:
                continue
            step = np.zeros(3, dtype=np.int64)
            step[axis] = s
            open_side = ~np.isin(key(ijk + step), cells)                # no element on that side
            on_face = s * (xyz[open_side, :, axis] - c[open_side, None, axis]) > 0
            found.append(elems[open_side][on_face])
    return np.unique(np.concatenate(found)) if found else np.array([], dtype=int)


def node_set(entry, mesh, boundary_nodes, boundary_points, tol, stl_geom=None):
    """Sorted surface nodes of a selection entry (see the module docstring for the keys)."""
    boundary_nodes, boundary_points = np.asarray(boundary_nodes), np.asarray(boundary_points)
    nodes = set()
    triangles = entry.get("triangles") or []
    if len(triangles):
        if stl_geom is None:
            raise ValueError("'triangles' needs an STL geometry; use 'box' or 'normal' for a box geometry.")
        n_tri = len(stl_geom.mesh.vectors)
        for idx in stl_geom.points_near_each_triangle(boundary_points, [t for t in triangles if t < n_tri], tol):
            nodes.update(boundary_nodes[idx].tolist())
    if len(entry.get("points") or []):
        nodes.update(nearest_surface_nodes(entry["points"], boundary_nodes, boundary_points)[0].tolist())
    for region in entry.get("regions") or []:
        nodes.update(boundary_nodes[points_in_region(boundary_points, region)].tolist())
    if entry.get("box") is not None:
        lo, hi = np.asarray(entry["box"], dtype=float)
        inside = np.all((boundary_points >= lo - tol) & (boundary_points <= hi + tol), axis=1)
        nodes.update(boundary_nodes[inside].tolist())
    if entry.get("normal") is not None:
        facing = outward_face_nodes(mesh, entry["normal"])
        other = entry.get("box") is not None or any(len(entry.get(k) or []) for k in ("triangles", "points", "regions"))
        nodes = nodes & set(facing.tolist()) if other else set(facing.tolist())
    return np.array(sorted(nodes), dtype=int)
