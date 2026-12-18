"""Native SciPy timing adapters. Only the specialist benchmark imports SciPy."""

import numpy as np
import scipy
from scipy import linalg as la
from scipy import sparse as sp
from scipy.sparse import linalg as spla


def version():
    info = getattr(scipy.__config__, "CONFIG", {}).get("Build Dependencies", {})
    blas, lapack = info.get("blas", {}), info.get("lapack", {})
    return "+".join([scipy.__version__, blas.get("name", "unknown"),
                     blas.get("version", "unknown"), lapack.get("name", "unknown"),
                     lapack.get("version", "unknown"), "numpy", np.__version__])


def grid_matrix(size, shift):
    degree = np.full(size, 2.)
    degree[[0, -1]] = 1.
    links = -np.ones(size-1)
    path = sp.diags([links, degree, links], [-1, 0, 1], format="csc")
    grid = sp.kronsum(path, path, format="csc")
    grid.setdiag(grid.diagonal() + shift)
    grid.sort_indices()
    return grid


def scipy_kernel(case, rival, x, y):
    """Keep immutable inputs, including for LAPACK routines with optional overwrites."""
    if rival not in case.rivals:
        raise ValueError("unscheduled SciPy driver")
    op, driver = case.op, rival.removeprefix("scipy-")
    if op == "eigh":
        return lambda: la.eigh(x, lower=True, driver=driver)
    if op == "svd":
        return lambda: la.svd(x, full_matrices=False, lapack_driver=driver)
    if op == "lstsq":
        return lambda: la.lstsq(x, y, lapack_driver=driver)[0]
    if op == "cholesky":
        return lambda: la.cholesky(x, lower=True)
    if op == "cholrhs":
        factor = la.cho_factor(x, lower=True)
        out = np.empty_like(y, order="F")

        def prepared():
            np.copyto(out, y)
            return la.cho_solve(factor, out, overwrite_b=True)

        return prepared
    if op in ("hp", "hpreuse"):
        # The physical packet is lower-band data in three consecutive strips.
        ab = x.T
        if op == "hpreuse":
            factor = la.cholesky_banded(ab, lower=True)
            return lambda: la.cho_solve_banded((factor, True), y)

        def factor_and_solve():
            factor = la.cholesky_banded(ab, lower=True)
            return la.cho_solve_banded((factor, True), y)

        return factor_and_solve
    if op in ("gridcg", "griddirect"):
        a = grid_matrix(case.rows, x.item())
        if op == "griddirect":
            return lambda: spla.spsolve(a, y, use_umfpack=False)

        def pcg():
            inverse = 1./a.diagonal()
            jacobi = spla.LinearOperator(a.shape, matvec=lambda v: inverse*v, dtype=float)
            result, info = spla.cg(a, y, rtol=1.e-10, atol=0., maxiter=2000, M=jacobi)
            if info != 0:
                raise ValueError(f"SciPy CG did not converge, info={info}")
            return result

        return pcg
    if op == "lyapunov":
        j, i = np.triu_indices(case.cols, 1)

        def lyapunov():
            z = la.solve_discrete_lyapunov(x, y, method="bilinear")
            z[j, i] = z[i, j]
            return z

        return lyapunov
    raise ValueError(f"unhandled SciPy operation {op}")
