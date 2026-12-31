# GUI overview

This page introduces the PyTO desktop application: its layout, the order of work, and what each sidebar step does. It is for GUI users; the other GUI pages go into each step.

Start it with `python run_gui.py` from the repository folder; see [Installation](../getting-started/installation.md).

## Layout
- **Sidebar (right):** the steps, top to bottom, in five sections: Set up, Loads, Analysis, Optimization and Tools. Each step has a badge:

  | Badge | Meaning |
  |---|---|
  | green check | done; the tag at the right says what (the unit system, the material, the load sets, the elements, the iterations) |
  | blue arrow | ready to do. The first one is highlighted, with what to do under its name |
  | red ! | started but not complete: structural loads need a support, and a force or an acceleration |
  | blue arc | the optimization is running, with the iteration under its name |
  | amber dash | out of date: the material, the loads, the mesh, the TopOpt Options or the formulation in TopOpt Execute changed after the run (also during it). Run TopOpt Execute again. Analysis turns amber too when its results are older than a change; hover over it to see which |
  | hollow circle | optional (thermal loads next to structural ones, TopOpt Options); grey: not ready yet |
  | circle with a dash | not used (thermal loads once the structural loads are complete, or the other way round) |

  The Loads header says when the loads are done, or what they still need. Steps stay disabled (grey) until what they need exists: Material needs a geometry, loads need a material, TopOpt Execute needs the mesh (Analysis → Generate Mesh), and so on. Hover over a disabled step to see what it needs.
- **Info bar** (above the 3D view): the part's file, size, volume and material, in the Units. At the right, the optimization: the iteration during a run; then why it stopped and after how many iterations (green: the constraints are met; red: not met); or that the result is out of date. **Display Options → Show text** hides the bar.
- **3D view (left):** the part, the loads and supports, the mesh, and results. Rotate with the left mouse button, pan with the middle one, zoom with the wheel.
- **Message area:** progress and results of every action. Drag the bar above it to make it taller. The window size and this height are kept for the next session.
- **Status bar:** the PyTO-AD version. **Help** gives the version and links to this guide and the source.
- **Interface size:** **Display Options → Interface size** (100, 125 or 150 %) makes the text, the sidebar and the windows larger, for a large or full-screen window. It takes effect when PyTO-AD starts again.

Closing the window asks first while an optimization runs, or when the part has changes that aren't saved in a project. A long action (meshing, an analysis, a check) shows the busy cursor. An unexpected error opens a message box with the details instead of closing the GUI.

> TODO (screenshot): the main window with the sidebar and a loaded part.

## The steps
| Sidebar | Window | What you do there | Page |
|---|---|---|---|
| **Units** | Units | unit system (MKS, mmKS, IPS), temperature (Kelvin, Celsius, Fahrenheit), angle | [Geometry and materials](geometry-and-materials.md) |
| **Geometry** | Geometry | load an STL (or get one from SolidWorks) | [Geometry and materials](geometry-and-materials.md) |
| **Material** | Material | choose or define the material | [Geometry and materials](geometry-and-materials.md) |
| **Structural Loads** | Structural Loads | forces, torques and supports on faces or nodes; gravity on the whole body | [Loads and supports](loads-and-supports.md) |
| **Thermal Loads** | Thermal Loads | temperatures, heat flux, total heat | [Loads and supports](loads-and-supports.md#thermal-loads) |
| **Analysis** | Analysis | mesh, solver, analyses, results of the initial or optimized design | [Analysis](analysis.md) |
| **TopOpt Options** | TopOpt Options | symmetry, extrusion, cyclic symmetry, keep fixed faces | [Manufacturing options](manufacturing-options.md) |
| **TopOpt Execute** | TopOpt Execute | objective, constraints, method, gradient; validate; optimize | [Optimization setup](optimization-setup.md) |
| **TopOpt Postprocess** | TopOpt Postprocess | smooth STL of the result; tetrahedral mesh | [Export](../postprocessing/export.md) |
| **Display Options** | Display Options | what the 3D view shows; save an image; animate; the interface size | – |
| **Projects** | Projects | save and load everything | [Projects](projects.md) |
| **Help** | – | version and links to this guide and the source | – |

## Physics
The GUI works out the physics from the loads you apply:
- only structural loads and supports → **structural**;
- only thermal loads → **thermal**;
- both → **thermo-structural**.

The objective and constraint lists in TopOpt Execute adapt to the physics.

## Behind the GUI
The GUI builds the same objects you'd build in code: a mesh, `BC`s, an FE solver, and an `OptimizationSpec` for the formulation. It then calls the same drivers. [From the GUI to code](gui-to-code.md) shows how to reproduce a GUI setup in a script.

---
Next: [Geometry and materials](geometry-and-materials.md) · [Back to contents](../README.md)
