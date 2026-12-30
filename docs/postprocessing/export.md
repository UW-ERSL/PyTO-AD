# Export

This page shows how to get a result out of PyTO: as a VTU file for ParaView, as a smooth STL for CAD and printing, or as a tetrahedral mesh for re-analysis. It is for anyone passing designs to other tools.

The steps are taken from [`docs/examples/postprocess.py`](../examples/postprocess.py), which runs all of them in about 15 seconds.

## VTU (ParaView, VisIt)
```python
mesh.export_vtu_mesh(elem_field=mesh.elemPseudoDensity, density_field="density", file_name="design.vtu")
```
- Writes the hex mesh with the element field (and its node average) under the name `density_field`.
- Any per-element array can be exported the same way, e.g. `fe.vonMisesStress` with `density_field="von_mises"`.
- `mask_low_pseudodensity=True` keeps only elements with density > 0.5.
- In ParaView, use **Threshold** on `density` (e.g. ≥ 0.5) or **Contour** at 0.5 to see the part.

## Smooth STL
Voxel results have staircase surfaces. PyTO's STL recovery produces a smooth part that keeps the original STL's outer surfaces:
1. The voxel density is smoothed, then the **void** isosurface is extracted with marching cubes. Two smoothers:
   - `"cnn"` (default): a small 3D convolutional network is fitted to this density (up to 400 epochs); its reconstruction is the smoothed field. It starts from random weights, so two runs differ slightly (seed `torch` to repeat a run).
   - `"gaussian"`: a Gaussian filter of width `sigma` element sizes (default 0.5). Deterministic and nearly instant. Wider than about 0.5 erodes thin members.

   Comparison on two designs (the quick-start compliance design, 26,273 elements, and a GUI design of ThreeHoleBracketThick, 62,849 elements), made with `docs/paper/analysis/compare_smoothing.py`:
   - On the GUI design, the CNN and a Gaussian filter of width 0.5 give parts of about the same volume, 0.925-0.933 times that of the voxel design (elements with density 0.5 or more), and the same overlap with it: an intersection over union (IoU) of 0.90 at the element centers.
   - The CNN fit is not seeded. Over three seeds, the volume varies by at most 0.62 % of the voxel volume, and the parts of different seeds overlap with an IoU of at least 0.986.
   - The Gaussian filter is deterministic and about 40-50 times faster (0.04-0.08 s against 1.7-3.9 s for the CNN, which runs on the GPU when one is available). At width 0.5 on the quick-start design it gives 0.920 times the voxel volume and an IoU of 0.912, against 0.924-0.927 and 0.918-0.920 for the CNN. At width 1.0 it erodes the parts: IoU 0.88-0.89, against 0.90-0.92 for the CNN.
   - Both give similarly smooth surfaces: a mean angle of 14.0-15.3 degrees between adjacent triangle normals.
   - A closed surface is not always meshable: TetGen could not mesh the CNN part of one seed of the GUI design. The Gaussian part of width 0.5 was meshed and gives a corrected tetrahedral-to-hexahedral compliance ratio of 0.972, close to the 0.974 of the GUI's own CNN part (re-analysis table).
2. That void surface is **subtracted** from the original design-domain STL (a boolean operation with `trimesh` and `manifold3d`). Faces that were never optimized, like mounting faces, keep their exact CAD shape.

```python
import pyvista
from pyto.io.topopt_stl_recovery import extract_isosurface, subtract_voids_from_stl

voids = extract_isosurface(pyvista.read("design.vtu"), isovalue=0.5, method="cnn")   # or method="gaussian", sigma=0.5
part = subtract_voids_from_stl(mesh.stlMesh.triangulate().compute_normals(), voids)   # mesh made from an STL
part.save("design.stl")
```
- `mesh.stlMesh` is the STL the mesh was made from. For a box mesh (`grid_mesh`) there is none: build a box STL first, e.g. `pyvista.Box(bounds=...).triangulate()`.
- If the boolean subtraction cannot run or returns no part, recovery fails with an error instead of returning a part:
  - an input STL that is not a closed volume (e.g. non-watertight, or bodies touching along edges) raises `ValueError` ("Not all meshes are volumes!"); repair the STL, or export the voxels instead;
  - an empty result (the voids cover the whole domain) raises `RecoveryError`.
- Check the part against the design: `recovered_volume_check(part, voxel_volume)` returns `(ok, ratio)`, the part's volume over the voxel design's (elements with density at least 0.5), with `ok` false outside 1 ± 0.3.
- In the GUI: **TopOpt Postprocess → Apply Postprocess** does this and keeps `<name>_optimized.stl` with the project's results (`results/` next to the saved project; before the first save, a temporary folder). **Save STL as…** saves a copy where you choose. A failed recovery shows a warning and saves nothing; a volume ratio outside 1 ± 0.3 shows a warning and logs the ratio. Choose the smoother there (**Smoothing**: CNN or Gaussian filter, with its width).

## Tetrahedral mesh
For re-analysis in another FE program, or to check the smooth part:
```python
from pyto.core.tet_mesher import TetMesher

tet = TetMesher()
tet.createTetMeshFromSTLFile("design.stl", nElemsDesired=20000)      # uses tetgen
# tet.node_xyz (nodes, 3), tet.elems (elements, 4)
```
- The STL must be watertight; the GUI checks this first and reports non-manifold edges.
- In the GUI: **TopOpt Postprocess → Generate TetMesh**.
- PyTO's own FE analysis is hex-only. Tetrahedral FE analysis inside PyTO is not supported.

## Images
All `plot_*` methods take `save_path=`; see [Fields and plots](fields-and-plots.md). In the GUI, **Display Options → Save Image** saves the 3D view.

## Projects
The GUI's **Projects** window saves the whole setup: STL path, units, material, loads and supports, and the formulation. See [Projects](../gui/projects.md). From code, save the formulation with `spec.to_json()` ([Formulations with specs](../code/formulation-with-spec.md#save-and-load)).

---
Next: [Comparing results](comparing-results.md) · [Back to contents](../README.md)
