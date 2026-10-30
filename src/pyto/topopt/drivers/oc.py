
from pyto.topopt.common import *
from pyto.autodiff.qoi.compliance import compliance_sign
from pyto.topopt.manual_sensitivities import manual_gradients
from pyto.autodiff.material_model import *
import pyto.autodiff.material_model as material_model_module
from pyto.autodiff.qoi import *
import time

from pyto.examples_benchmarks.topopt_structural_benchmarks import *
from pyto.examples_benchmarks.topopt_thermal_benchmarks import *
from pyto.examples_benchmarks.topopt_thermostructural_benchmarks import *
from pyto.topopt.drivers._shared import binarization_acceptable, setup_driver_state

def run_topopt_ocm(to_problem):
	"""Run topology optimization using Optimality Criteria method.

	Args:
		to_problem: A function that sets up the topology optimization problem.

	Returns: None
	"""
	if (to_problem in StructuralTOExamples):
		mesh, mat_prop, bc,elem_body_force, to_params = getStructuralTOProblem(to_problem)
	elif (to_problem in ThermalTOExamples):
		mesh, mat_prop, bc,elem_body_force, to_params = getThermalTOProblem(to_problem)

	print(f"Running {to_problem.name}...") 
	print("-" * 50)
	solver = lin_solv.Solvers.PARDISO # # Choose solver. Typically PARDISO, but DPCG for DOF > 200,000
	debug = False


	dsolver = deflation.DeflationSolver()
	if (to_params.nDOFDesired > DIRECT_SOLVER_DOF_CUTOFF):#  # Choose solver. Typically PARDISO, but DPCG for large DOF problems
		solver = lin_solv.Solvers.DPCG
		nGroups =  min(dsolver.maxGroups,max(dsolver.minGroups,round(3*mesh.num_nodes/dsolver.dofPerGroup)))
		dsolver.create_deflation_groups(mesh, nGroups)
		dsolver.create_deflation_matrix(mesh)

	if (to_problem in StructuralTOExamples):
		fe_solver = hex_structural_fea.HexStructuralFEA(mesh = mesh,
					mat_prop = mat_prop,
					bc = bc,
					solver = solver,
					dsolver = dsolver,
					rtol = 1e-8,
					elem_body_force = elem_body_force)
	elif (to_problem in ThermalTOExamples):
		fe_solver = hex_thermal_fea.HexThermalFEA(mesh = mesh,
					mat_prop = mat_prop,
					bc = bc,
					solver = solver,
					dsolver = dsolver,
					rtol = 1e-8,
					elem_body_force = elem_body_force)
	

	print('Solver: ', fe_solver.solver.name)
	print("nDof: ", 3*fe_solver.mesh.num_nodes)
	print("nElem: ", fe_solver.mesh.num_elems)	
	title = f'nDOF: {3*fe_solver.mesh.num_nodes}, nElem: {fe_solver.mesh.num_elems}'
	
	startTime = time.time()		
	
	print("OptimizationMethod: OC")
	sol, history, success,errorMsg,nFEAs = topopt_optimality_criteria(fe_solver = fe_solver,
											to_params = to_params,
											plot_progress = True,
											debug = debug)
	timeTaken = time.time() - startTime
	print(f"Time taken: {timeTaken:.0f} s")
	if not success:
		print(f"Error: {errorMsg}")

	title = f"OC: vol: {history['volfrac'][-1]:0.2f}, J: {history['objective'][-1]:.3g}, nFEA: {len(history['objective']):3d}, time: {timeTaken:.0f} s"

	
	# plot the optimized mesh
	fe_solver.plot_mesh(title = title, plot_bc = False, save_path = None)

	fig, ax1 = plt.subplots()

	# Plot compliance on left y-axis
	ax1.set_xlabel('Iterations')
	ax1.set_ylabel('objective', color='tab:blue')
	ax1.plot(history['objective'], color='tab:blue', label='objective')
	ax1.tick_params(axis='y', labelcolor='tab:blue')

	# Plot volume fraction on right y-axis with dotted line
	ax2 = ax1.twinx()
	ax2.set_ylabel('Volume Fraction', color='tab:orange')
	ax2.plot(history['volfrac'], color='tab:orange', linestyle=':', label='Volume Fraction')
	ax2.tick_params(axis='y', labelcolor='tab:orange')
	ax2.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))

	plt.title('OC: Volume and Compliance vs. Iterations')

	# Add legend
	lines1, labels1 = ax1.get_legend_handles_labels()
	lines2, labels2 = ax2.get_legend_handles_labels()
	ax1.legend(lines1 + lines2, labels1 + labels2)

	plt.grid(True)
	plt.show()

def topopt_optimality_criteria(
							fe_solver,
							to_params,
			  				maxIterations: int = 250,
							move: float = 0.2,
							move_tol: float = 0.05,
							rel_conv_tol: float = 1.e-4,
							print_progress: bool = True,
							plot_progress: bool = False,
							debug: bool = False,
							binarize_topology: bool = True,
							use_continuation: bool = False,
							progress_callback=None, 
							iteration_callback=None,
                            plotter=None  
							) -> tuple[np.ndarray, dict]:
	"""Optimality Criteria based topology optimization for minimum compliance.

	Args:
		fe_solver: The structural FEA solver object.
		maxIterations: Maximum number of iterations.
		volfrac: The target volume fraction.
		penal: The penalization factor for the SIMP method.
		move: The maximum change allowed for the design variables in each iteration.
		verbose: If True, prints the optimization progress.
	
	Returns: A tuple containing the displacement field of the optimized structure
		and a dictionary containing the optimization history.
	"""
	objectiveType = to_params.Objective[0]
	if objectiveType != TO_QOI.COMPLIANCE:
		raise ValueError(f"Unsupported objective type: {objectiveType}"
		                 " (a user-defined GFUNCTION objective/constraint, or any non-compliance objective, needs the MMA driver)")
    # Extract volume constraint
	constraintType = to_params.Constraints[0][0]
	if constraintType == TO_QOI.VOLUME_FRACTION:
		volFractionConstraint = to_params.Constraints[0][2]
	else:
		raise ValueError(f"Unsupported constraint type: {constraintType}"
		                 " (a user-defined GFUNCTION objective/constraint, or any non-compliance objective, needs the MMA driver)")

	def log_message(msg): # This is a helper function to log messages in GUI or console
		if progress_callback:
			progress_callback(str(msg))
		else:
			print(msg)   
	nDOFPerNode = 3 if isinstance(fe_solver, hex_structural_fea.HexStructuralFEA) else 1
	material_model = to_params.materialModel
	tStart = time.time()
	elem_body_force = fe_solver.elem_body_force


	num_elems = fe_solver.mesh.num_elems
	if (print_progress):
		log_message("Computing Filters ...")
	state = setup_driver_state(fe_solver, to_params, log_message if print_progress else None)
	H, Hs = state["H"], state["Hs"]
	elemsWithForces = state["elemsWithForces"]
	KE = torch.tensor(state["KE"])
	nodal_body_force = state["nodal_body_force"]

	# Initialize design variables
	constraintType = to_params.Constraints[0][0] # assume this is the first constraint
	if (constraintType == TO_QOI.VOLUME_FRACTION):
		volFractionConstraint = to_params.Constraints[0][2]
	else:
		raise ValueError(f"Unknown constraint type: {constraintType}")

	x = volFractionConstraint * np.ones(num_elems, dtype = float)
	xPhys = x.copy()

	# Initialize history
	history = {'objective': [], 'volfrac': [], 'change': []}
	# OC parameters
	xmin = 0.001  # Minimum density
	xmax = 1.0    # Maximum density

	success = True
	errorMsg = "No errors."
	# use_continuation mutates module-global SIMP penalty state in
	# pyto.autodiff.material_model (_SIMP_STRUCTURAL_PENALTY/
	# _SIMP_THERMAL_PENALTY) via initialize_SIMP_*/increment_SIMP_* below.
	# Save/restore around the whole call so this run's penalty ramping
	# (or a mid-run exception) can never leak into a later, unrelated
	# optimization/QOI call in the same process -- same category of bug
	# as stress_scaling before its Phase 4 fix, but this one is currently
	# dormant since no caller sets use_continuation=True.
	_saved_simp_structural_penalty = material_model_module._SIMP_STRUCTURAL_PENALTY
	_saved_simp_thermal_penalty = material_model_module._SIMP_THERMAL_PENALTY
	try:
		if (use_continuation):
			initialize_SIMP_STRUCTURAL_PENALTY(1)
		else:
			initialize_SIMP_STRUCTURAL_PENALTY(3)  
		for iteration in range(maxIterations):
			x = np.array(x)
			fe_solver.mesh.setPseudoDensity(torch.tensor(x))
			if progress_callback is not None:
				progress_callback()
	
			if (plot_progress):
				fe_solver.plot_pseudo_density_realtime(
	                   title=f"iteration {iteration}",
					   iteration = iteration,
	                   external_plotter=plotter  # Pass GUI plotter if available
	               )
        
			# x_raw (requires_grad) -> solve -> objective -> torch.autograd.grad,
			# the same pattern topopt_mma.py uses. Before Phase 5, x was passed
			# to fe_solver.solve() as a plain NumPy array; HexStructuralFEA/
			# HexThermalFEA.solve() require a torch tensor since the
			# torch-autodiff migration (Phase 0/4), so this raised
			# a TypeError on the very first iteration (see test_oc_structural_runs).
			manual = gradient_method(to_params.Gradient) is GRADIENT_METHOD.ANALYTICAL
			x_t = torch.tensor(x, dtype=torch.float64, requires_grad=not manual)
			with torch.set_grad_enabled(not manual):
				sol_t = fe_solver.solve(x_t, material_model)
				obj_t = compute_objective_and_gradient(to_params, sol_t, x_t, fe_solver, KE, material_model)
			if manual:  # manual dC/dx, same convention as autograd
				grad_obj_t = torch.as_tensor(manual_gradients(to_params, sol_t, x_t, fe_solver, material_model)[0])
			else:
				(grad_obj_t,) = torch.autograd.grad(obj_t, x_t)
			fe_solver.postprocess()

			obj = obj_t.item()
			grad_obj = compliance_sign(fe_solver) * grad_obj_t.detach().cpu().numpy()  # -1 only for prescribed-value problems
			sol = sol_t.detach().cpu().numpy()

			if (len(history['objective']) == 0):
				objScaling = abs(obj)
			obj = obj/objScaling # Scale the objective function to avoid numerical issues
			grad_obj /= objScaling

			
			# we apply sensitivity filter on the gradient in OCM
			grad_obj = (H *(x* grad_obj))/Hs/x # apply filter

			if (elemsWithForces.size > 0):
				grad_obj[elemsWithForces] = min(grad_obj) # retain elements that have nodes with external forces

			if (to_params.ElemsToKeep is not None):
				grad_obj[to_params.ElemsToKeep] = min(grad_obj) # also retain elements that are in the keep list

	
			volConstraint = np.mean(x) / volFractionConstraint - 1.0
			volConstraint_gradient = np.ones_like(x) / volFractionConstraint / x.size

			# Optimality criteria update
			xold = x.copy()
		
			# Calculate Lagrange multiplier bounds
			l1 = 0
			l2 = 1e12
			lmid = 0.5 * (l2 + l1)
			# Bisection loop for volume constraint
			while (l2 - l1)/((l1+l2)/2+1e-10) > 1e-7:
				lmid = 0.5 * (l2 + l1)
				D = -grad_obj / (volConstraint_gradient*lmid)	
				D = np.clip(D, 0.1,10) # 
				# OC update with damping and bounds
				xnew = np.maximum(xmin,np.maximum(x - move,np.minimum(xmax, np.minimum(x + move, x * np.sqrt(D)))))
				volConstraint = np.mean(xnew) / volFractionConstraint - 1.0
				if volConstraint > 0:
					l1 = lmid
				else:
					l2 = lmid	
			x = xnew.copy()
			xPhys = x.copy()
		
			# Calculate change and update densities
			change = np.max(np.abs(x - xold))

			fe_solver.mesh.setPseudoDensity(torch.tensor(np.asarray(xPhys)))
	
			history['objective'].append(obj*objScaling)
			history['volfrac'].append(np.mean(xPhys))
			history['change'].append(change)
			if iteration_callback is not None:  # e.g. the GUI's live objective plot
				iteration_callback(history)
			# Estimate the percentage of grey elements
			grey_elements = np.sum((x > 0.05) & (x < 0.95))
			fraction_grey = (grey_elements / num_elems) 

			if (print_progress):
				log_message(f"Iteration: {iteration:d}, obj.: {(obj*objScaling):.3g}, "
					  	f"vol.: {np.mean(xPhys):.3g}, grey: {fraction_grey:.3f}")
			if np.isnan(obj):
				log_message("Objective function became NaN. Exiting optimization.")
				errorMsg = "Objective is diverging"
				success = False
				break
		
			if (len(history['objective'])) >= 2:
				dJ = abs((history['objective'][-1] - history['objective'][-2]) / history['objective'][-2])
				# we need multiple checks else it will terminate too early 
				if (dJ < rel_conv_tol) and (volConstraint < rel_conv_tol) and (change < 0.2) and (fraction_grey < 0.1): # success
					log_message("OC optimization converged.")
					break

				# Also this check for stalling
				if (dJ < rel_conv_tol) and (volConstraint < rel_conv_tol) and (change < move_tol): # success
					log_message("OC optimization converged.")
					break
			if (use_continuation) and (iteration % 10 == 0):
				increment_SIMP_THERMAL_PENALTY(0.5)
				increment_SIMP_STRUCTURAL_PENALTY(0.5)
		if iteration == maxIterations - 1:
			errorMsg = "Maximum iterations reached"
			log_message(errorMsg)
			success = False
		totalTime = time.time() - tStart
		x_continuous = x.copy()
		if (binarize_topology):
			# extract binary topology while preserving volume fraction
			x_sorted = np.sort(x)
			threshold = x_sorted[int((1-np.mean(x))*len(x))]
			x = np.where(x < threshold, 0.0, 1.0)
		volfrac = np.mean(x)
		fe_solver.mesh.setPseudoDensity(torch.tensor(x))
		meshComponents = fe_solver.mesh.find_connected_components()
		if (len(meshComponents) > 1):
			if (print_progress):
				log_message("Disconnected topology detected. Removing hanging elements.")
			# Find the largest connected component and its size
			largest_component = max(meshComponents, key=len)
			# Set density to 1 for elements in largest component
			x[:] = 0.0
			x[list(largest_component)] = 1.0
			fe_solver.mesh.setPseudoDensity(torch.tensor(x.flatten()))
			volfrac = np.mean(x)
		x_t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
		sol_t = fe_solver.solve(x_t, material_model)
		obj_t = compute_objective_and_gradient(to_params, sol_t, x_t, fe_solver, KE, material_model)
		obj = obj_t.item()
		if binarize_topology and history['objective'] and not binarization_acceptable(
				obj, history['objective'][-1], compliance_sign(fe_solver)):
			# thresholding cut the design's load/heat paths: keep the continuous design (see binarization_acceptable)
			warning = (f"Warning: the 0/1 (binarized) design was much worse than the continuous one (objective "
			           f"{obj:.4g} vs {history['objective'][-1]:.4g}), so the continuous design is returned.")
			errorMsg = warning if errorMsg == "No errors." else f"{errorMsg} {warning}"
			x = x_continuous
			volfrac = np.mean(x)
			fe_solver.mesh.setPseudoDensity(torch.tensor(x))
			x_t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
			sol_t = fe_solver.solve(x_t, material_model)
			obj = compute_objective_and_gradient(to_params, sol_t, x_t, fe_solver, KE, material_model).item()
		sol = sol_t.detach().cpu().numpy()

		history['objective'].append(obj)
		history['volfrac'].append(volfrac)
		history['change'].append(change)

		if (volfrac > 1.1*volFractionConstraint):
			errorMsg =  f"vf {volFractionConstraint:0.3f} not reached"
			success = False

		nFEAs = iteration + 1
		log_message(f"Final objective: {obj:.4g}, vf: {np.mean(x):.3f}")
		log_message(f"Total Time: {totalTime:.2f} s")
		log_message(f"Error: {errorMsg}")
	finally:
		material_model_module._SIMP_STRUCTURAL_PENALTY = _saved_simp_structural_penalty
		material_model_module._SIMP_THERMAL_PENALTY = _saved_simp_thermal_penalty

	return sol, history, success, errorMsg, nFEAs

	 
if __name__ == "__main__":    
	from pyto.examples_benchmarks.topopt_structural_benchmarks import *
	from pyto.examples_benchmarks.topopt_thermal_benchmarks import *

	print("-" * 50)
	to_problem = StructuralTOExamples.TorquePlate # Choose the TO problem

	run_topopt_ocm(to_problem)
