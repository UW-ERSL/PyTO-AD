import numpy as np
import os
from pyto.core.tet_mesher import TetMesher
import pyto.core.mat_lib as mat_lib
import pyto.core.bc as bound_cond
import enum
script_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # points at src/, matching pre-Phase-6 location (this file moved from src/ to src/pyto/examples_benchmarks/)

class TetTransientThermalExamples(enum.Enum):
	ThickPlate = enum.auto()

def getTetTransientThermalProblem(problem: TetTransientThermalExamples, **kwargs):
  """
  """
  if problem == TetTransientThermalExamples.ThickPlate:
    return createThickPlateTransientThermalProblemTet(**kwargs)
  else:
    raise ValueError("Invalid tet transient thermal example name.")


def createThickPlateTransientThermalProblemTet(nDOFDesired: int = 10000, heat_load = 100000):
    """Creates a thermal problem setup for an L-bracket topology optimization.
    This function sets up a finite element mesh and boundary conditions for an L-bracket
    thermal problem from an STL file. The mesh is created with approximately the desired
    number of degrees of freedom. The problem includes fixed temperature boundary conditions
    on the top surface and a heat load on a portion of the right surface.

    Args:
        nDOFDesired (int, optional): Desired number of degrees of freedom for the mesh. 
                                    Defaults to 10000.
    Returns:
        tuple: A tuple containing:
            - mesh (Mesher): Mesh object with the L-bracket discretization
            - mat_prop (ThermalMaterial): Material properties object with thermal parameters
            - bc (BC): Boundary conditions object with heat loads and temperature constraints

    Notes:
        - The mesh is created from an STL file located at '../Models/LBracket/LBracket.STL'
        - Fixed temperature boundary condition (T=0) applied at y = yMax
        - Heat load is applied where y > 0.039 and x > 0.09
        - Total heat load is 1000 W distributed equally among loaded nodes
        - Material properties are set to k = 45 W/mK
	"""
	# Read the STL model, create a mesh of desired size, and a structural problem is posed on it.
    stl_file = os.path.join(script_dir, '../Models/ThickPlate/ThickPlate.STL')
    nElemsDesired = nDOFDesired*3	# estimate
    tetmesh = TetMesher()
	
    tetmesh.createTetMeshFromSTLFile(stl_file, nElemsDesired=nElemsDesired)
    print(f"Number of elements: {tetmesh.num_elems}")
    print(f"Number of nodes: {tetmesh.num_nodes}")

    fixed_nodes = np.where(tetmesh.node_xyz[:, 0] == np.min(tetmesh.node_xyz[:, 0]) )[0] # x = xMin plane
    fixed_dofs = np.array([fixed_nodes]).flatten().astype(int)
    dirichlet_values = 23*np.ones_like(fixed_dofs, dtype = float)
    load_nodes = np.where(tetmesh.node_xyz[:, 0] == np.max(tetmesh.node_xyz[:, 0]) )[0] # x = xMax plane
 
    force = np.zeros_like(tetmesh.node_xyz[:, 0])
    force[load_nodes] = heat_load/len(load_nodes)
    bc = bound_cond.BC(force = force,fixed_dofs = fixed_dofs,dirichlet_values = dirichlet_values) 

    mat_prop = mat_lib.get_material("Steel")
    initialTemperature = 23
    timeStep = 60
    totalTime = 6000
    def transientHeatFunction(timeIndex, timeStep, tetmesh):
        """Transient heat function for the problem."""
        # Example: Apply a time-dependent heat load
        currentTime = timeIndex * timeStep
        q = force*currentTime/totalTime 
        return q
    
    
    ptsOfInterest = np.array([[100,25,10],[50,50,10],[100,50,10],[100,75,10],[100,100,10]])
    return tetmesh, mat_prop, bc,initialTemperature,totalTime,timeStep,transientHeatFunction,ptsOfInterest

