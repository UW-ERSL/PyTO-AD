"""Matrix-free hex FE solves (Solvers.DPCG_MF).

K u = sum_e w_e L_e^T Ke L_e u is formed element by element, never assembled: a gather of each element's nodal
values, one batched product with Ke and a scatter (topax Sec. 3; Futtop's gather, since PyTorch has no fast float64
conv3d on the CPU), so no matrix of the fine mesh exists at any point. DPCG_MF runs the deflated CG of
pyto.solve.deflation with this operator; its coarse space needs K W, which DeflationProduct forms element by element
(Yadav & Suresh 2014, assembly-free deflated CG).

The solve is one autograd Function. It saves only the solution and the coarse space (no per-element tensors),
and its backward is the adjoint method for whatever objective sits downstream: one DPCG_MF solve K lam = dJ/du gives
dJ/dw_e = -lam_e^T Ke u_e for the element weights and dJ/df = lam for the load (so design-dependent loads such as
gravity or a thermal load keep their gradients). Fixed DOFs: identity rows and columns, prescribed values moved to
the right-hand side, as the assembled path does.
"""
from __future__ import annotations

import copy

import numpy as np
import scipy.sparse as sp
import torch


class ElementOperator:
    """A = D K D + (I - D) of a hex mesh with dofs_per_node DOFs per node (node-major order), K = sum_e w_e L_e^T Ke
    L_e + springs, D the free-DOF mask. Supports `A @ u`, `diagonal()`, `assemble()` and `stiffness_times(u)` (K u
    without the Dirichlet rows), on NumPy vectors.

    The products run in torch on views of the NumPy arrays (index_select, mm, index_add_): 14 ms per product at
    273k DOF against 22 ms for the CSR product and 27 ms for a NumPy gather/bincount (4 threads)."""

    def __init__(self, elem_nodes, dofs_per_node, Ke, w, free, springs=None):
        self.elem_nodes = np.asarray(elem_nodes, dtype=np.int64)       # (E, 8)
        self.d = int(dofs_per_node)
        self.Ke = np.asarray(Ke, dtype=np.float64)                     # (8d, 8d) or (E, 8d, 8d), symmetric
        self.w = np.asarray(w, dtype=np.float64).ravel()              # (E,)
        self.free = np.asarray(free, dtype=bool)
        self.mask = self.free.astype(np.float64)
        self.n_nodes = self.free.size // self.d
        self.shape = (self.free.size, self.free.size)
        self.springs = springs                                          # (dofs, k) or None
        self._nodes = torch.from_numpy(self.elem_nodes.ravel())
        self._edof = (self._nodes.view(-1, 8, 1) * self.d + torch.arange(self.d)).reshape(-1)
        self._Ke, self._w = torch.from_numpy(self.Ke), torch.from_numpy(self.w)
        self._free = torch.from_numpy(self.free)

    @property
    def T(self):                                                        # symmetric
        return self

    def _element_values(self, u: torch.Tensor) -> torch.Tensor:
        return u.view(-1, self.d).index_select(0, self._nodes).view(self.w.size, -1)

    def element_values(self, u: np.ndarray) -> np.ndarray:
        """(E, 8d) element vectors of the nodal field u, in the local order of Ke."""
        return self._element_values(torch.from_numpy(np.ascontiguousarray(u, dtype=np.float64))).numpy()

    def _scatter(self, fe: torch.Tensor) -> torch.Tensor:
        return fe.new_zeros(self.shape[0]).index_add_(0, self._edof, fe.reshape(-1))

    def _stiffness_times(self, u: torch.Tensor) -> torch.Tensor:
        ue = self._element_values(u)
        fe = ue @ self._Ke if self._Ke.dim() == 2 else torch.bmm(self._Ke, ue.unsqueeze(2)).squeeze(2)
        y = self._scatter(fe.mul_(self._w[:, None]))
        if self.springs is not None:
            dofs, k = (torch.from_numpy(a).to(u.device) for a in self.springs)
            y.index_add_(0, dofs, k * u[dofs])
        return y

    def stiffness_times(self, u: np.ndarray) -> np.ndarray:
        return self._stiffness_times(torch.from_numpy(np.ascontiguousarray(u, dtype=np.float64))).numpy()

    def _apply(self, u: torch.Tensor) -> torch.Tensor:
        y = self._stiffness_times(torch.where(self._free, u, 0.0))
        return torch.where(self._free, y, u)

    def __matmul__(self, u):
        if hasattr(u, "__cuda_array_interface__"):                     # a CuPy vector, for the copy from cuda()
            import cupy as cp
            return cp.from_dlpack(self._apply(torch.from_dlpack(u)))   # shared GPU memory, no copies
        return self._apply(torch.from_numpy(np.ascontiguousarray(u, dtype=np.float64))).numpy()

    def cuda(self) -> "ElementOperator":
        """A copy on the GPU whose `@` takes and returns CuPy vectors (deflatedPCG_GPU's loop). Only `@` runs there;
        diagonal(), element_values() and the rest stay on the CPU operator."""
        g = copy.copy(self)
        g._nodes, g._edof, g._Ke, g._w, g._free = (t.cuda() for t in (self._nodes, self._edof, self._Ke, self._w,
                                                                      self._free))
        return g

    def diagonal(self) -> np.ndarray:
        diag_e = torch.diagonal(self._Ke, dim1=-2, dim2=-1)            # (8d,) or (E, 8d)
        y = self._scatter(self._w[:, None] * diag_e).numpy()
        if self.springs is not None:
            np.add.at(y, self.springs[0], self.springs[1])
        return np.where(self.free, y, 1.0)

    def assemble(self) -> sp.csr_matrix:
        """The same matrix as CSR (for meshes too small to coarsen, and for tests)."""
        nd = 8 * self.d
        edof = (self.elem_nodes[:, :, None] * self.d + np.arange(self.d)).reshape(-1, nd)
        Ke = np.broadcast_to(self.Ke, (self.w.size, nd, nd)) * self.w[:, None, None]
        K = sp.coo_matrix((Ke.ravel(), (np.repeat(edof, nd, axis=1).ravel(), np.tile(edof, (1, nd)).ravel())),
                          shape=self.shape).tocsr()
        if self.springs is not None:
            K = K + sp.coo_matrix((self.springs[1], (self.springs[0], self.springs[0])), shape=self.shape).tocsr()
        D = sp.diags(self.mask)
        return (D @ K @ D + sp.diags(1.0 - self.mask)).tocsr()


class DeflationProduct:
    """A W element by element, for the deflation matrix W of pyto.solve.deflation (3 DOFs per node, 6 rigid-body modes
    per group): the coarse space of DPCG_MF without K (Yadav & Suresh 2014, eq. 4.7).

    A = D K D + (I - D), K = sum_e w_e L_e^T Ke L_e + springs S, so
        A W = D [sum_e w_e L_e^T Ke (L_e D W) + S D W] + (I - D) W.
    Element e adds w_e Ke[:, 3b:3b+3] (D_b W_b) to its 24 rows and the 6 columns of node b's group, for each of its
    nodes b (W_b: the node's 3 x 6 block of W). An element whose 8 nodes share a group and whose DOFs are all free
    adds nothing: D_b W_b = W_b is then a rigid motion of the element, which Ke maps to zero. Those are skipped (checked
    on a sample first; if Ke does not annihilate the rigid motions, every element is used).

    Built once per mesh, groups and supports: the CSR pattern of A W (row 3a+c holds the 6 columns of every group among
    the nodes of a's elements, "slots", in group order) and where each element entry lands in it. times_W(w) fills the
    values with one index_add_ per batch of elements; no matrix of the fine mesh is formed."""

    CHUNK = 20_000                                              # elements per batch: ~370 MB of values and positions

    def __init__(self, elem_nodes, Ke, W, node_group, free, springs=None):
        elem_nodes = np.asarray(elem_nodes, dtype=np.int64)
        node_group = np.asarray(node_group, dtype=np.int64)
        n_nodes, G = node_group.size, W.shape[1] // 6
        free = np.asarray(free, dtype=bool)
        if W.shape != (3 * n_nodes, 6 * G) or free.size != 3 * n_nodes:
            raise ValueError("DeflationProduct needs 3 DOFs per node and 6 deflation modes per group.")
        Wc = W.tocoo()                                          # the 3 x 6 block of every node, in its group's columns
        a, c = Wc.row // 3, Wc.row % 3
        m = Wc.col - 6 * node_group[a]
        if np.any((m < 0) | (m > 5)):
            raise ValueError("W has entries outside the columns of the node's own group.")
        Wn = np.zeros((n_nodes, 3, 6))
        np.add.at(Wn, (a, c, m), Wc.data)
        mask = free.reshape(n_nodes, 3).astype(np.float64)
        self.Wn, self.DWn, self.shape = Wn, Wn * mask[:, :, None], W.shape
        self.free = free.copy()
        self.spring_dofs = None if springs is None else np.asarray(springs[0], dtype=np.int64).copy()

        # elements that add something
        g = node_group[elem_nodes]
        interior = (g == g[:, :1]).all(axis=1) & (mask[elem_nodes] > 0).all(axis=(1, 2))
        if interior.any() and not self._rigid_ok(Ke, elem_nodes, np.flatnonzero(interior)[:64]):
            interior[:] = False
        self.elems = np.flatnonzero(~interior)
        self.skipped = int(interior.sum())
        en, ge = elem_nodes[self.elems], g[self.elems]

        # slots: the groups among the nodes of each node's contributing elements; fixed and spring nodes also get their
        # own group, where (I - D) W and S D W go
        fixed_nodes = np.flatnonzero(mask.min(axis=1) == 0)
        spring_nodes = np.zeros(0, dtype=np.int64) if springs is None else self.spring_dofs // 3
        own = np.concatenate([fixed_nodes, spring_nodes])
        pair_keys = (en[:, :, None] * G + ge[:, None, :]).ravel()            # (element, node a, node b)
        keys = np.unique(np.concatenate([pair_keys, own * G + node_group[own]]))
        slot_node = keys // G
        first = np.searchsorted(slot_node, np.arange(n_nodes))
        ns = np.bincount(slot_node, minlength=n_nodes)
        if ns.max(initial=0) > 127:
            raise ValueError("more than 127 deflation groups around one node")
        self.indptr = np.concatenate([[0], np.cumsum(np.repeat(6 * ns, 3))]).astype(np.int64)
        rank = np.arange(keys.size) - first[slot_node]
        pos = (self.indptr[3 * slot_node[:, None, None] + np.arange(3)[None, :, None]]
               + 6 * rank[:, None, None] + np.arange(6)[None, None, :])
        self.indices = np.empty(self.indptr[-1], dtype=np.int64)
        self.indices[pos] = (6 * (keys % G))[:, None, None] + np.arange(6)[None, None, :]
        self.en = en
        self.slot = (np.searchsorted(keys, pair_keys).reshape(-1, 8, 8) - first[en][:, :, None]).astype(np.int8)

        def own_pos(nodes, comps):                              # the 6 positions of (node, component) in its own group
            r = np.searchsorted(keys, nodes * G + node_group[nodes]) - first[nodes]
            return self.indptr[3 * nodes + comps][:, None] + 6 * r[:, None] + np.arange(6)

        fixed = np.flatnonzero(~free)
        self.fixed_rows = np.repeat(~free, np.diff(self.indptr))  # data positions in the rows of fixed DOFs
        self.fixed_pos = own_pos(fixed // 3, fixed % 3).ravel()
        self.fixed_vals = Wn[fixed // 3, fixed % 3].ravel()
        self.springs = None
        if springs is not None:
            dofs, k = self.spring_dofs, np.asarray(springs[1], dtype=np.float64)
            self.springs = (own_pos(dofs // 3, dofs % 3).ravel(), (k[:, None] * self.DWn[dofs // 3, dofs % 3]).ravel())

    def _rigid_ok(self, Ke, elem_nodes, sample):
        """Ke maps the W blocks of the sampled elements (rigid motions) to zero, to round-off."""
        Ke = np.asarray(Ke, dtype=np.float64)
        Wb = self.Wn[elem_nodes[sample]].reshape(len(sample), 24, 6)
        Ks = np.broadcast_to(Ke, (len(sample), 24, 24)) if Ke.ndim == 2 else Ke[sample]
        T = np.einsum("sij,sjm->sim", Ks, Wb)
        return np.abs(T).max() <= 1e-10 * np.abs(Ks).max() * np.abs(Wb).max()

    def matches(self, W, free, springs):
        """Built for this W, these free DOFs and these spring DOFs."""
        dofs = None if springs is None else np.asarray(springs[0], dtype=np.int64)
        return (W.shape == self.shape and np.array_equal(free, self.free)
                and (dofs is None) == (self.spring_dofs is None) and (dofs is None or np.array_equal(dofs, self.spring_dofs)))

    def times_W(self, Ke, w) -> sp.csr_matrix:
        """A W for the element weights w."""
        data = torch.zeros(int(self.indptr[-1]), dtype=torch.float64)
        Ke = torch.as_tensor(np.asarray(Ke, dtype=np.float64))
        Ke3 = Ke.reshape(*Ke.shape[:-1], 8, 3)                  # (24, 8, 3) or (E, 24, 8, 3): column 3b+c -> (b, c)
        w = torch.as_tensor(np.asarray(w, dtype=np.float64))
        DWn = torch.from_numpy(self.DWn)
        indptr = torch.from_numpy(self.indptr)
        a_of_row = torch.arange(24) // 3
        for s in range(0, self.elems.size, self.CHUNK):
            e = torch.from_numpy(self.elems[s:s + self.CHUNK])
            en = torch.from_numpy(self.en[s:s + self.CHUNK])
            DW = DWn[en]                                        # (C, 8, 3, 6)
            T = (torch.einsum("ibc,ebcm->eibm", Ke3, DW) if Ke3.dim() == 3
                 else torch.einsum("eibc,ebcm->eibm", Ke3[e], DW))
            T.mul_(w[e][:, None, None, None])                   # (C, 24 rows, 8 nodes b, 6 modes)
            rows = (3 * en[:, :, None] + torch.arange(3)).reshape(-1, 24)
            slot = torch.from_numpy(self.slot[s:s + self.CHUNK]).long()[:, a_of_row, :]   # (C, 24, 8)
            pos = (indptr[rows][:, :, None] + 6 * slot)[..., None] + torch.arange(6)
            data.index_add_(0, pos.reshape(-1), T.reshape(-1))
        data = data.numpy()
        if self.springs is not None:
            np.add.at(data, self.springs[0], self.springs[1])
        data[self.fixed_rows] = 0.0                             # D on the rows, then the rows of (I - D) W
        data[self.fixed_pos] = self.fixed_vals
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape)

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.indptr, self.indices, self.slot, self.en, self.elems, self.Wn, self.DWn,
                                          self.fixed_rows, self.fixed_pos, self.fixed_vals)))


class DeflatedFactorization:
    """What a DPCG_MF solve keeps (the FE solvers' keep["factorization"]): the operator, the Jacobi preconditioner and,
    when the mesh has a rigid-body deflation space (3 DOFs per node), W and the coarse space of this matrix (A W from
    DeflationProduct). Without one (thermal: 1 DOF per node) the solve is Jacobi PCG with the operator, as the
    assembled DPCG does. A is symmetric, so the adjoint solve is the same solve."""

    def __init__(self, op: ElementOperator, rtol: float, dsolver=None, AW=None):
        self.A, self.rtol, self.last_iterations = op, rtol, 0
        diag = op.diagonal()
        diag[np.abs(diag) < 1e-12] = 1.0                        # as sparse_solve._IterativeSolve
        self.M = sp.diags(1.0 / diag)
        self.dsolver = dsolver
        self.W = None if dsolver is None else dsolver.W
        self.coarse = None if dsolver is None else dsolver._coarse_space(None, self.W, KW=AW)
        self.A_gpu = None                                       # A.cuda(), made at the first GPU solve
        # ponytail: A_gpu lives as long as this factorization (keep["factorization"]), so the next design's can overlap
        # it: two on the GPU, ~0.36 GB each at 4.12M DOF. Drop it after the adjoint solve if 8M runs out of GPU memory.

    @property
    def AW(self):
        """A W (the transpose of the stored (A W)^T, no copy)."""
        return None if self.coarse is None else self.coarse[0].T

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64)
        if self.W is not None:
            A, run = self.A, self.dsolver.deflatedPCG_CPU
            if self.dsolver.use_gpu:                            # the CG loop on the GPU; setup and gradient stay on the CPU
                if self.A_gpu is None:
                    self.A_gpu = self.A.cuda()
                A, run = self.A_gpu, self.dsolver.deflatedPCG_GPU
            x = run(A, b, self.W, self.M, rtol=self.rtol, coarse=self.coarse)
            self.last_iterations = self.dsolver.last_iterations
            return x
        from scipy.sparse.linalg import LinearOperator, cg
        n = [0]
        x, info = cg(LinearOperator(self.A.shape, matvec=self.A.__matmul__, dtype=np.float64), b, M=self.M,
                     rtol=self.rtol, maxiter=10 * b.size, callback=lambda _x: n.__setitem__(0, n[0] + 1))
        if info != 0:
            import warnings
            warnings.warn(f"PCG did not converge (info={info}); the result may be inaccurate.", stacklevel=2)
        self.last_iterations = n[0]
        return x

    def solve_transpose(self, b):
        return self.solve(b)

    def nbytes(self) -> int:
        """The coarse space: (A W)^T and the sparse factors of E = W^T A W."""
        if self.coarse is None:
            return 0
        AWT, coarse_solve = self.coarse
        lu = getattr(coarse_solve, "__self__", None)
        if hasattr(lu, "L"):                                    # SuperLU
            lu_bytes = 12 * (lu.L.nnz + lu.U.nnz)
        elif hasattr(lu, "solver"):                             # PARDISO: iparm(15..17), kB
            ip = lu.solver.iparm
            lu_bytes = int(max(ip[14], ip[15] + ip[16])) * 1024
        else:
            lu_bytes = 0
        return int(AWT.data.nbytes + AWT.indices.nbytes + AWT.indptr.nbytes + lu_bytes)


def _deflation_space(fe):
    """The FE solver's deflation solver when its W fits (3 DOFs per node); otherwise one built as the benchmarks build
    it (kept on the FE solver); None for 1 DOF per node (no rigid-body modes, plain Jacobi PCG)."""
    n = fe.bc.num_dofs
    if n != 3 * fe.mesh.num_nodes:
        return None
    ds = getattr(fe, "dsolver", None)
    if getattr(ds, "W", None) is not None and ds.W.shape[0] == n:
        return ds
    ds = getattr(fe, "_dpcg_mf_dsolver", None)
    if ds is None:
        from pyto.solve.deflation import DeflationSolver
        ds = DeflationSolver(use_gpu=getattr(getattr(fe, "dsolver", None), "use_gpu", False))
        ds.create_deflation_groups(fe.mesh, max(ds.minGroups, round(n / ds.dofPerGroup)))
        ds.create_deflation_matrix(fe.mesh)
        fe._dpcg_mf_dsolver = ds
    return ds


def _deflated(fe, op, Ke, w, free, springs, rtol) -> DeflatedFactorization:
    """DPCG_MF: the coarse space of A(w) from A W element by element (the pattern is built once per FE solver)."""
    ds = _deflation_space(fe)
    if ds is None:
        return DeflatedFactorization(op, rtol)
    prod = getattr(fe, "_deflation_product", None)
    if prod is None or not prod.matches(ds.W, free, springs):
        prod = DeflationProduct(op.elem_nodes, Ke, ds.W, ds.ws_nodeGroupNumber, free, springs)
        fe._deflation_product = prod
    fac = DeflatedFactorization(op, rtol, ds, prod.times_W(Ke, w))
    fac.skipped = prod.skipped
    return fac


def _problem(fe):
    """The FE solver's mesh data for the matrix-free solve: element nodes, DOFs per node, Ke, free mask, prescribed
    values, springs."""
    mesh, bc = fe.mesh, fe.bc
    d = bc.num_dofs // mesh.num_nodes
    elem_nodes = np.asarray(mesh.elemArray, dtype=np.int64).reshape(-1, 8)
    Ke = fe.elem_stiff_torch.detach().cpu().numpy()
    Ke = Ke[0] if Ke.shape[0] == 1 else Ke
    fixed = np.asarray(bc.fixed_dofs, dtype=np.int64)
    free = np.ones(bc.num_dofs, dtype=bool)
    free[fixed] = False
    u_prescribed = np.zeros(bc.num_dofs)
    u_prescribed[fixed] = np.asarray(bc.dirichlet_values, dtype=np.float64)
    springs = None
    if getattr(mesh, "externalSprings", None):
        k, dofs = zip(*mesh.externalSprings)
        springs = (np.asarray(dofs, dtype=np.int64), np.asarray(k, dtype=np.float64))
    return elem_nodes, d, Ke, free, u_prescribed, springs


def setup(fe, w: np.ndarray):
    """Operator and preconditioner for the element weights w (one per design iteration): the Jacobi preconditioner and
    deflation coarse space (DPCG_MF)."""
    elem_nodes, d, Ke, free, u_prescribed, springs = _problem(fe)
    op = ElementOperator(elem_nodes, d, Ke, w, free, springs)
    fac = _deflated(fe, op, Ke, w, free, springs, float(fe.kwargs.get("rtol", 1e-8)))
    fac.u_prescribed = u_prescribed
    return fac


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, f, fe, keep):
        fac = setup(fe, w.detach().cpu().numpy().astype(np.float64))
        op, u_prescribed = fac.A, fac.u_prescribed
        b = op.mask * (f.detach().cpu().numpy() - op.stiffness_times(u_prescribed)) + (1.0 - op.mask) * u_prescribed
        u = fac.solve(b)
        u[~op.free] = u_prescribed[~op.free]
        ctx.fac, ctx.u = fac, u
        if keep is not None:
            keep["factorization"] = fac
        return torch.from_numpy(u).to(dtype=f.dtype)

    @staticmethod
    def backward(ctx, grad_u):
        fac, u = ctx.fac, ctx.u
        op = fac.A
        lam = fac.solve_transpose(grad_u.detach().cpu().numpy() * op.mask)     # the adjoint; zero on fixed DOFs
        lam[~op.free] = 0.0
        grad_w = grad_f = None
        if ctx.needs_input_grad[0]:
            lam_e, u_e = op.element_values(lam), op.element_values(u)
            Ku_e = u_e @ op.Ke if op.Ke.ndim == 2 else np.einsum("eij,ej->ei", op.Ke, u_e)
            grad_w = torch.from_numpy(-np.einsum("ei,ei->e", lam_e, Ku_e)).to(dtype=grad_u.dtype)
        if ctx.needs_input_grad[1]:
            grad_f = torch.from_numpy(lam).to(dtype=grad_u.dtype)
        return grad_w, grad_f, None, None


def solve(fe, w: torch.Tensor, f: torch.Tensor, keep: dict | None = None) -> torch.Tensor:
    """u with K(w) u = f on the free DOFs and the prescribed values on the fixed ones, differentiable in w (element
    weights, e.g. the SIMP scaling) and f. float64. DPCG_MF runs its CG loop on the GPU when the deflation solver has
    use_gpu."""
    return _Solve.apply(w, f, fe, keep)


def stiffness_times_torch(fe, u: torch.Tensor) -> torch.Tensor:
    """K(w) u of the last solve's weights, element by element and differentiable in w and u (for responses that need
    K u, e.g. reaction forces, when no matrix is assembled)."""
    elem_nodes, d, _, _, _, springs = _problem(fe)
    Ke = fe.elem_stiff_torch.to(dtype=u.dtype)
    Ke = Ke[0] if Ke.shape[0] == 1 else Ke
    nodes = torch.as_tensor(elem_nodes, device=u.device)
    ue = u.reshape(-1, d)[nodes].reshape(nodes.shape[0], -1)
    fe_ = (ue @ Ke if Ke.dim() == 2 else torch.einsum("eij,ej->ei", Ke, ue)) * fe._elem_scaling[:, None]
    edof = (nodes[:, :, None] * d + torch.arange(d, device=u.device)).reshape(nodes.shape[0], -1)
    y = torch.zeros_like(u).index_add(0, edof.reshape(-1), fe_.reshape(-1))
    if springs is not None:
        dofs = torch.as_tensor(springs[0], device=u.device)
        y = y.index_add(0, dofs, torch.as_tensor(springs[1], dtype=u.dtype, device=u.device) * u[dofs])
    return y
