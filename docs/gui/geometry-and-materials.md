# Geometry and materials

This page covers the first three sidebar steps: units, geometry and material. It is for GUI users starting a new model.

## Units
**Units** sets the units that values are **entered and shown** in: the loads, the material, the labels in the 3D view, the messages and the colour bars of the results. Inside, every value is kept in SI, so changing Units later changes only what is shown.

| Setting | Options |
|---|---|
| **Unit System** | `MKS` (m, N, Pa), `mmKS` (mm, N, MPa), `IPS` (inch, lbf, psi) |
| **Temperature Unit** | Kelvin, Celsius, Fahrenheit |
| **Angle Unit** | Degree, Radian |

- **An STL is read in the length unit of Units** (m, mm or inches) when it is loaded, so choose the unit system first. The message area says which unit was used, and the part's size is shown in the bar above the 3D view. A project remembers the unit its STL was read in. Changing the length unit with a part loaded asks whether to read the part again in the new unit; that clears the material, the loads, the mesh and the results. Otherwise the part stays as it was read, and only the display changes.
- **Material:** in mmKS, the density is in kg/mm³ and the conductivity in W/(mm·K); in IPS, they are in lb/in³ and W/(in·K). The thermal expansion is in 1/K in every system.
- **Torque** is in N·m, N·mm or lbf·in; **Heat Flux** in W/m², W/mm² or W/in².
- **Bounds in TopOpt Execute** (constraints, formulas) are **always SI**, whatever the unit system; the window says so.
- **Files:** the optimized design (VTU) is in metres; the recovered STL (TopOpt Postprocess) is in the unit of the loaded STL.

## Geometry
**Load STL Geometry** opens an STL file and shows it. Examples are in `Models/`, one folder per part. The file dialogs start in the folder you used last.
- **Binary and ASCII** STL both work.
- **Multi-body STLs** (several closed shells) are meshed as one design domain with a component id per body.
- The STL should be **watertight** (closed, no holes). Open or self-intersecting surfaces give missing elements when meshing, and the message area says so. Repair the STL in your CAD tool or a mesh tool.
- **A new STL starts a new part:** the loads, material, mesh and results of the previous part are cleared. A file that can't be read as an STL is refused, and the current part stays.
- **Get STL from SolidWorks** (shown on Windows; needs SolidWorks and `pypiwin32`) saves the active part as an STL where you choose and loads it.

The mesh isn't made here; it is generated in **Analysis → Generate Mesh**, at a size you choose ([Analysis](analysis.md)).

## Material
Pick a material from the list: **Steel**, **Aluminum**, **Titanium**, or **Custom**. For **Custom**, the fields become editable:

| Field | Used for |
|---|---|
| Young's Modulus, Poisson's Ratio | structural stiffness |
| Yield Strength | stress failure factor, stress reports |
| Density | mass, self-weight |
| Thermal Conductivity | thermal analysis |
| Thermal Expansion | thermo-structural analysis |
| Spec. Heat Capacity, Price | stored; not used by the current analyses |

Click **Apply**. The **Do not optimize** checkbox is shown but not used yet. To keep regions solid, use **Keep Fixed Faces** in [Manufacturing options](manufacturing-options.md), or a keep-solid selection in code.

In code, materials are `pyto.core.mat_lib` objects; see [A problem from scratch](../code/problem-from-scratch.md#2-material).

---
Next: [Loads and supports](loads-and-supports.md) · [Back to contents](../README.md)
