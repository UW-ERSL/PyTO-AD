"""Fig. (fig:stlrecovery): the STL recovery of Section 6.2, step by step, on the quick-start compliance design of Fig. 2a.

The workflow and the panel layout follow Aher's thesis (its Figs. 15 and 23), drawn here with PyTO-AD's own recovery
(pyto.io.topopt_stl_recovery): (a) the 0/1 voxel design; (b) its void elements inside the design domain; (c) the void
iso-surface after the CNN smoothing; (d) the recovered part, the input STL minus that void surface (Boolean step).
Close-ups of the loaded hole: (e) the smoothed material iso-surface without the Boolean step; (f) the recovered part.
The CNN fit is seeded here so that the figure is reproducible; (c), (d) and (f) come from the same void surface.

Needs _cache/quickstart_compliance_80000.npz (from fig02_quickstart.py). Run from the repository root:
    python docs/paper/fig_gen/fig_stl_recovery.py  ->  docs/paper/figures/generated/fig_stl_recovery.pdf
"""
import os

import numpy as np

from _render import (add_design, add_hole_arrow, add_surface, bc_faces, camera, hex_grid, panel_grid, plotter, shot,
                     smoothed_material_surface, transfer_roles)
from _style import CACHE, REPO, TEXT_WIDTH, save

STL = os.path.join(REPO, "Models", "ThreeHoleBracket", "ThreeHoleBracketThick.STL")
DESIGN = os.path.join(CACHE, "quickstart_compliance_80000.npz")
VOID = "#C8504A"                                  # void elements and the void surface (the thesis's red)
VIEW, UP = (0.55, 0.45, 1.0), (0, 1, 0)           # the view of Fig. 2
SEED = 0


def void_and_part(d):
    """The CNN-smoothed void surface and the part recovered from it, as pyto.io.topopt_stl_recovery does it."""
    import pyvista as pv
    import torch
    void_path, part_path = (os.path.join(CACHE, f"stlrecovery_{k}_seed{SEED}.vtp") for k in ("void", "part"))
    if not (os.path.exists(void_path) and os.path.exists(part_path)):
        from pyto.io.topopt_stl_recovery import extract_isosurface, subtract_voids_from_stl
        torch.manual_seed(SEED)
        vtu = hex_grid(d["node_xyz"], d["elems"])
        vtu.cell_data["density"] = (np.asarray(d["x"]) > 0.5).astype(float)
        void = extract_isosurface(vtu, 0.5, method="cnn")
        subtract_voids_from_stl(pv.read(STL), void).save(part_path)
        void.save(void_path)
    return pv.read(void_path), pv.read(part_path)


def main():
    import pyvista as pv
    import torch
    d = dict(np.load(DESIGN))
    xyz, elems, x = d["node_xyz"], d["elems"], d["x"]
    h = float(np.min([np.diff(np.unique(np.round(xyz[:, k], 9))).min() for k in range(3)]))
    lo, hi = xyz.min(0), xyz.max(0)
    void, part = void_and_part(d)
    torch.manual_seed(SEED)
    plain = smoothed_material_surface(d, os.path.join(CACHE, f"stlrecovery_plain_seed{SEED}.vtp"))
    ref = bc_faces(pv.read(STL), xyz, d["fixed"], d["force"], 1.0 * h, split=False, skip_axis=2)
    grid = hex_grid(xyz, elems)

    def view(add, zoom=None):
        p = plotter((2000, 1600))
        add(p)
        if zoom is None:
            camera(p, lo, hi, VIEW, UP)
        else:                                       # look at the centre from 4 radii away, no reset to the whole part
            centre, radius = zoom
            direction = np.asarray(VIEW, float) / np.linalg.norm(VIEW)
            p.camera_position = [tuple(centre + 4.0 * radius * direction), tuple(centre), UP]
            p.renderer.reset_camera_clipping_range()
        return shot(p, pad=12)

    loaded = np.nonzero(np.abs(np.asarray(d["force"]).reshape(-1, 3)).sum(1))[0]
    c = xyz[loaded].mean(0)
    c[2] = 0.5 * (lo[2] + hi[2])
    box = (c, 0.12 * np.linalg.norm(hi - lo))             # the loaded hole and the members joining it

    imgs = [
        view(lambda p: add_design(p, grid, x, elems)),
        view(lambda p: p.add_mesh(grid.extract_cells(np.nonzero(x <= 0.5)[0]), color=VOID, show_edges=True,
                                  edge_color="black", line_width=1, ambient=0.2, diffuse=0.85)),
        view(lambda p: p.add_mesh(void, color=VOID, smooth_shading=True, ambient=0.2, diffuse=0.85, specular=0.25)),
        view(lambda p: (add_surface(p, part, role=transfer_roles(part, ref, 1e-3 * h)),
                        add_hole_arrow(p, xyz, d["force"], 0.02, z_front=hi[2] + 0.002))),
        view(lambda p: add_surface(p, plain), zoom=box),
        view(lambda p: add_surface(p, part, role=transfer_roles(part, ref, 1e-3 * h)), zoom=box),
    ]
    print(f"void surface {void.n_cells} triangles; recovered part {part.n_cells} triangles, volume {part.volume:.4g}; "
          f"voxel volume {x.mean() * np.prod(hi - lo):.4g} (box estimate); plain iso-surface {plain.n_cells} triangles",
          flush=True)
    fig = panel_grid(imgs, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"], ncols=3, width=TEXT_WIDTH, gap=0.15)
    save(fig, "fig_stl_recovery")


if __name__ == "__main__":
    main()
