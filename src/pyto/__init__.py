import os

try:
    import torch
    # PyTO assembles its sparse matrices itself and does not want per-tensor invariant checks (they cost time).
    # Saying so explicitly silences torch's "Sparse invariant checks are implicitly disabled" warning.
    torch.sparse.check_sparse_tensor_invariants.disable()
except ImportError:
    pass

# NumPy's and SciPy's OpenBLAS each start one thread per core next to torch's and MKL's threads, and their spinning
# threads slow the torch work that follows (up to 5x per MMA iteration on small problems). PyTO's NumPy work (MMA,
# analytical gradients) is small dense algebra, so OpenBLAS runs on one thread; torch, MKL and PARDISO keep theirs.
# An explicit OPENBLAS_NUM_THREADS is respected.
if "OPENBLAS_NUM_THREADS" not in os.environ:
    try:
        import scipy.linalg  # noqa: F401  (loads SciPy's OpenBLAS, so the limit below reaches it too)
        from threadpoolctl import ThreadpoolController
        ThreadpoolController().select(internal_api="openblas").limit(limits=1)
    except ImportError:
        pass
