"""Binary64 fixtures, native NumPy operations and untimed output checks."""

import math
import numpy as np

if __package__:
    from .ecosystem_plan import BLAS, PITCHED, PREPARED
else:
    from ecosystem_plan import BLAS, PITCHED, PREPARED


def aligned_vector(n):
    # Match the Rust vector workers before any timer starts. The input
    # addresses otherwise depend on the preceding fixture allocations.
    raw = np.empty(n + 7, dtype=np.float64)
    start = (-raw.ctypes.data % 64) // raw.itemsize
    return raw[start:start+n]


def norm_scale(case):
    return 2.**(-300 if case.variant == "tiny pairs" else 300)


def walsh(m, n, lost):
    # Character columns of the binary group are orthogonal. Both replacements
    # use only retained columns and remove independent directions.
    a = np.array([[1. if (i & j).bit_count() % 2 == 0 else -1.
                   for j in range(n)] for i in range(m)], order="F")
    if lost >= 1:
        a[:, -2] = a[:, 2] - 3.*a[:, 5]
    if lost == 2:
        a[:, -1] = 2.*a[:, 1] + a[:, 6]
    return a


def fixture(case):
    m, n, op = case.rows, case.cols, case.op
    rng = np.random.Generator(np.random.PCG64(case.seed))
    if op in ("hp", "hpreuse"):
        # Three lower bands of I + lambda D.T @ D. D is a second difference.
        w = 1600.
        x = np.zeros((m, 3), order="F")
        for i, coeff in enumerate((1., 4., 1.)):
            x[i:i+m-2, 0] += w*coeff
        x[:, 0] += 1.
        x[:m-2, 1] -= 2.*w
        x[1:m-1, 1] -= 2.*w
        x[:m-2, 2] = w
        return x, rng.uniform(-1., 1., m)
    if op in ("gridcg", "gridcg_op", "griddirect", "spmv_csr"):
        # The single physical coefficient specifies a shift for a deterministic
        # undirected grid. Both workers build compressed columns before timing.
        return np.array([.05]), rng.uniform(-1., 1., m*m)
    if op == "spmm_csr":
        return np.array([.05]), np.ascontiguousarray(rng.uniform(-1., 1., size=(m*m, n)))
    if op == "lyapunov":
        q = rng.uniform(-1., 1., size=(n, n))
        a = np.diag(-.875*np.ones(n-1), -1)
        return np.asfortranarray(a), np.asfortranarray(q + q.T)
    if op == "sylvester":
        scale = 0.12 / math.sqrt(n)
        a = np.eye(n) * 0.30 + rng.uniform(-scale, scale, size=(n, n))
        b = np.eye(n) * 0.30 + rng.uniform(-scale, scale, size=(n, n))
        c = rng.uniform(-1., 1., size=(n, n))
        y = np.concatenate([np.asfortranarray(b).ravel(order="F"),
                            np.asfortranarray(c).ravel(order="F")])
        return np.asfortranarray(a), y
    if op == "gensymeig":
        a = rng.uniform(-1., 1., size=(n, n))
        a = (a + a.T) / (2 * math.sqrt(n))
        b = rng.uniform(-1., 1., size=(n, n))
        b = (b + b.T) / (4 * n)
        b.flat[::n + 1] += 1.
        return np.asfortranarray(a), np.asfortranarray(b)
    if op == "schur":
        return np.asfortranarray(rng.uniform(-1., 1., size=(n, n))), np.empty(0)
    if op == "toeplitz":
        return (0.85 ** np.arange(m)).reshape(m, 1), rng.uniform(-1., 1., m)
    if op == "durbin":
        return (0.85 ** np.arange(m + 1)).reshape(m + 1, 1), np.empty(0)
    if op == "nearest_psd":
        a = rng.uniform(-1., 1., size=(n, n))
        a = (a + a.T) / (2 * math.sqrt(n))
        return np.asfortranarray(a), np.empty(0)
    if op == "sqrt_psd":
        a = rng.uniform(-1., 1., size=(n, n))
        a = (a + a.T) / (4 * n)
        a.flat[::n + 1] += 1.
        return np.asfortranarray(a), np.empty(0)
    if op in ("dot", "norm"):
        x = aligned_vector(m).reshape(m, 1)
        if op == "norm":
            x.fill(0.)
            x[:4] = -3.*norm_scale(case)
            x[-4:] = 4.*norm_scale(case)
            return x, np.empty(0)
        y = aligned_vector(m)
        x[:] = rng.uniform(-1., 1., x.shape)
        y[:] = rng.uniform(-1., 1., y.shape)
        return x, y
    if op in PREPARED:
        x = np.asfortranarray(2.*np.eye(n) + 1.)
        y = np.empty(0)
        if op == "cholrhs":
            y = np.asfortranarray((np.arange(n) - (n-1)/2)[:, None] + np.arange(5) - 2.)
        return x, y
    if case.variant == "rank-one":
        signs = np.where(np.arange(max(m, n)) % 2 == 0, 1., -1.)
        return np.asfortranarray(np.outer(signs[:m], signs[:n])), np.empty(0)
    if case.variant.startswith("Walsh loss "):
        return walsh(m, n, int(case.variant[-1])), np.empty(0)
    if case.variant == "cutoff":
        spectrum = np.tile([0., 2.**-28, 1., .25], n//4)
        return np.asfortranarray(np.diag(spectrum)), np.empty(0)
    x = rng.uniform(-1., 1., size=(m, n))
    if case.variant in PITCHED:
        parent = np.full((m, 2*n), 77.)
        view = parent[:, :n] if case.variant == "skiprows" else parent[:, ::2]
        view[:] = x
        return view, np.empty(0)
    if case.variant == "packed":
        return x, np.empty(0)
    if op == "cholesky":
        x = (x + x.T) / (4 * n)
        x.flat[::n + 1] += 1.
    elif op == "eigh":
        x = (x + x.T) / (2 * math.sqrt(n))
    elif op == "solve":
        # A permutation prevents a diagonally dominant input from eliminating
        # almost all pivot swaps. The permutation is orthogonal.
        x /= 2 * n
        x.flat[::n + 1] += 1.
        x = x[rng.permutation(n)]
    elif op == "lstsq":
        x[:n].flat[::n + 1] += n + 1
    if op == "gemm":
        y = np.asfortranarray(rng.uniform(-1., 1., size=(n, n)))
    elif op == "syrk_diag":
        y = rng.uniform(0.0001, 0.0023, n)
    else:
        count = {"gemv": n, "weighted": m, "solve": m, "lstsq": m}.get(op, 0)
        y = rng.uniform(-1., 1., count)
    order = "C" if op in ("gemv", "syrk_diag") else "F"
    return np.asarray(x, order=order), y


def numpy_kernel(case, x, y):
    op, n = case.op, case.cols
    if op == "norm":
        a = x[:, 0]
        return lambda: np.linalg.norm(a)
    if op == "dot":
        a = x[:, 0]
        return lambda: np.dot(a, y)
    if op == "gemv":
        v = np.empty(case.rows)
        return lambda: np.matmul(x, y, out=v)
    if op in BLAS:
        out = np.empty((n, n), order="C" if op == "syrk_diag" else "F")
        if op == "gemm":
            return lambda: np.matmul(x, y, out=out)
        xt = x.T
        if op == "gram":
            if case.variant == "skipcols":
                # General-stride matmul can round opposite triangles
                # differently. Charge the required symmetric writeback.
                j, i = np.triu_indices(n, 1)

                def strided_gram():
                    np.matmul(xt, x, out=out)
                    out[j, i] = out[i, j]
                    return out

                return strided_gram
            return lambda: np.matmul(xt, x, out=out)
        if op == "weighted":
            wx = np.empty_like(x)
            weights = y[:, None]
            j, i = np.triu_indices(n, 1)

            def weighted():
                np.multiply(x, weights, out=wx)
                np.matmul(xt, wx, out=out)
                out[j, i] = out[i, j]
                return out

            return weighted
        scale = 1. / (case.rows - 1)
        diagonal = np.diag_indices(n)

        def syrk_diag():
            np.matmul(xt, x, out=out)
            np.multiply(out, scale, out=out)
            out[diagonal] += y
            return out

        return syrk_diag
    if op == "cholesky":
        return lambda: np.linalg.cholesky(x)
    if op == "solve":
        return lambda: np.linalg.solve(x, y)
    if op == "lstsq":
        return lambda: np.linalg.lstsq(x, y, rcond=None)[0]
    if op == "eigh":
        return lambda: np.linalg.eigh(x)
    if op == "svd":
        return lambda: np.linalg.svd(x, full_matrices=False)
    raise ValueError(f"unknown kernel {op}")


def packet_size(case):
    n = case.cols
    if case.op in ("gridcg", "gridcg_op", "griddirect", "spmv_csr"):
        return case.rows**2
    if case.op == "spmm_csr":
        return (case.rows**2) * n
    if case.op in ("hp", "hpreuse", "toeplitz", "durbin"):
        return case.rows
    k = min(case.rows, n)
    return {"dot": 1, "norm": 1, "gemv": case.rows, "solve": n, "lstsq": n,
            "cholrhs": n*5, "eigh": n + n*n, "gensymeig": n + n*n,
            "schur": 2*n*n, "svd": k*(1+case.rows+n)}.get(case.op, n*n)


def pack(case, result):
    if case.op == "svd":
        u, d, vt = result
        parts = (d, u, vt.T)
    elif case.op in ("eigh", "gensymeig", "schur"):
        parts = result
    else:
        parts = (result,)
    return b"".join(np.asarray(part, dtype="<f8").tobytes(order="F") for part in parts)


def unpack(case, packet):
    if packet.size != packet_size(case):
        raise ValueError(f"incorrect result size for {case.name}")
    if case.op in ("dot", "norm"):
        return packet[0]
    if case.op == "cholrhs":
        return packet.reshape(case.cols, 5, order="F")
    if case.op == "spmm_csr":
        return packet.reshape(case.rows**2, case.cols, order="F")
    if case.op in ("gemv", "solve", "lstsq", "hp", "hpreuse",
                   "griddirect", "gridcg", "gridcg_op", "spmv_csr", "toeplitz", "durbin"):
        return packet
    n = case.cols

    def square(values):
        return values.reshape(n, n, order="F")

    if case.op in ("eigh", "gensymeig"):
        return packet[:n], square(packet[n:])
    if case.op == "schur":
        return square(packet[:n*n]), square(packet[n*n:])
    if case.op == "svd":
        m, k = case.rows, min(case.rows, n)
        u = packet[k:k+m*k].reshape(m, k, order="F")
        v = packet[k+m*k:].reshape(n, k, order="F")
        return u, packet[:k], v.T
    return square(packet)


def apply_grid_2d(side, shift, vec):
    z = vec.reshape(side, side)
    applied = shift * z
    for axis in (0, 1):
        diff = np.diff(z, axis=axis)
        a = np.swapaxes(applied, 0, axis)
        a[:-1] -= np.swapaxes(diff, 0, axis)
        a[1:] += np.swapaxes(diff, 0, axis)
    return applied.ravel()


def check(case, x, y, result):
    """Report a normalized error, rejecting invalid outputs before any timing can vote."""
    op, n = case.op, case.cols
    parts = result if op in ("eigh", "gensymeig", "schur", "svd") else (result,)
    if any(not np.isfinite(part).all() for part in parts):
        raise ValueError(f"{case.name} non-finite output")
    norm = np.linalg.norm

    def relative(a, b):
        if np.shape(a) != np.shape(b):
            raise ValueError(f"{case.name} output shape mismatch")
        return norm(a-b) / max(norm(b), np.finfo(float).tiny)

    def orthogonal(q):
        k = q.shape[1]
        return norm(q.T @ q - np.eye(k)) / math.sqrt(k)

    if op in ("hp", "hpreuse"):
        # Independently apply D and D.T, without reading back the three bands.
        second = 1600.*np.diff(result, n=2)
        applied = result.copy()
        applied[:-2] += second
        applied[1:-1] -= 2.*second
        applied[2:] += second
        error = relative(applied, y)
    elif op in ("gridcg", "gridcg_op", "griddirect"):
        error = relative(apply_grid_2d(case.rows, x.item(), result), y)
    elif op == "spmv_csr":
        error = relative(result, apply_grid_2d(case.rows, x.item(), y))
    elif op == "spmm_csr":
        expected = np.column_stack([
            apply_grid_2d(case.rows, x.item(), y[:, k]) for k in range(n)
        ])
        error = relative(result, expected)
    elif op == "lyapunov":
        if not np.array_equal(result.view(np.uint64), result.T.view(np.uint64)):
            raise ValueError(f"{case.name} is not bitwise symmetric")
        # A is a nilpotent shift. Unroll the series one subdiagonal at a time.
        reference = y.copy()
        for i in range(1, n):
            reference[i, 1:] += .875**2 * reference[i-1, :-1]
        error = max(relative(result, reference), relative(result - x @ result @ x.T, y))
    elif op == "sylvester":
        b = y[:n*n].reshape(n, n, order="F")
        c = y[n*n:].reshape(n, n, order="F")
        error = relative(result - x @ result @ b, c)
    elif op == "gensymeig":
        d, v = result
        if d.shape != (n,) or v.shape != (n, n):
            raise ValueError("incorrect generalized eigensystem shapes")
        residual = relative(x @ v, (y @ v) * d)
        b_ortho = norm(v.T @ y @ v - np.eye(n)) / math.sqrt(n)
        error = max(residual, b_ortho)
    elif op == "schur":
        t, z = result
        if t.shape != (n, n) or z.shape != (n, n):
            raise ValueError("incorrect RealSchur shapes")
        if np.any(np.tril(t, -2) != 0):
            raise ValueError("RealSchur T is not quasi-upper-triangular")
        sub = np.diag(t, -1)
        if np.any((sub[:-1] != 0) & (sub[1:] != 0)):
            raise ValueError("RealSchur T has adjacent nonzero subdiagonals")
        error = max(relative(z @ t @ z.T, x), orthogonal(z))
    elif op == "toeplitz":
        c = x[:, 0]
        idx = np.abs(np.arange(case.rows)[:, None] - np.arange(case.rows)[None, :])
        error = relative(c[idx] @ result, y)
    elif op == "durbin":
        c = x[:, 0]
        idx = np.abs(np.arange(case.rows)[:, None] - np.arange(case.rows)[None, :])
        error = relative(c[idx] @ result, c[1:])
    elif op in ("nearest_psd", "sqrt_psd"):
        if not np.array_equal(result.view(np.uint64), result.T.view(np.uint64)):
            raise ValueError(f"{case.name} is not bitwise symmetric")
        if np.min(np.linalg.eigvalsh(result)) < -1e-12 * max(norm(x), 1.):
            raise ValueError(f"{case.name} output is not positive semidefinite")
        if op == "nearest_psd":
            w, q = np.linalg.eigh(x)
            ref = (q * np.maximum(w, 0.0)) @ q.T
            error = relative(result, ref)
        else:
            error = relative(result @ result, x)
    elif op == "norm":
        reference = 10.*norm_scale(case)
        error = abs(result-reference) / reference
    elif op == "dot":
        # fsum rounds only after combining the separately rounded products.
        reference = math.fsum(x[:, 0] * y)
        error = abs(result-reference) / math.fsum(np.abs(x[:, 0] * y))
    elif op == "gemv":
        reference = np.einsum("ij,j->i", x, y, optimize=False)
        error = relative(result, reference)
    elif op in ("gemm", "gram", "weighted", "syrk_diag"):
        if op == "gemm":
            reference = x @ y
        else:
            if not np.array_equal(result.view(np.uint64), result.T.view(np.uint64)):
                raise ValueError(f"{case.name} is not bitwise symmetric")
            right = x * y[:, None] if op == "weighted" else x
            reference = x.T @ right
            if op == "syrk_diag":
                reference /= (case.rows-1)
                reference.flat[::n+1] += y
        error = relative(result, reference)
        # Also evaluate independent row/column sums at block boundaries and
        # both corners. NumPy itself is one of the competitors.
        for i, j in {(0, 0), (n-1, n-1), (0, n-1), (min(15, n-1), min(17, n-1))}:
            products = x[i] * y[:, j] if op == "gemm" else x[:, i] * right[:, j]
            scale = 1. / (case.rows-1) if op == "syrk_diag" else 1.
            s = scale * math.fsum(products)
            if op == "syrk_diag" and i == j:
                s += y[i]
            error = max(error, abs(result[i, j]-s) / (1. + scale*math.fsum(np.abs(products))))
    elif op == "cholrhs":
        mean = np.mean(y, axis=0, keepdims=True)
        error = max(relative(x @ result, y),
                    relative(result, (y - mean)*.5 + mean/(n+2)))
    elif op == "cholinverse":
        if not np.array_equal(result.view(np.uint64), result.T.view(np.uint64)):
            raise ValueError(f"{case.name} is not bitwise symmetric")
        error = max(relative(x @ result, np.eye(n)),
                    relative(result, .5*(np.eye(n) - 1./(n+2))))
    elif op == "cholesky":
        if np.any(np.diag(result) <= 0) or np.any(np.triu(result, 1) != 0):
            raise ValueError("invalid Cholesky triangle")
        error = relative(result @ result.T, x)
    elif op == "solve":
        error = relative(x @ result, y)
    elif op == "lstsq":
        error = norm(x.T @ (x @ result - y)) / (norm(x)*(norm(x)*norm(result)+norm(y)))
    elif op == "eigh":
        d, q = result
        if d.shape != (n,) or q.shape != (n, n):
            raise ValueError("incorrect symmetric eigensystem shapes")
        reconstruction = relative((q*d) @ q.T, x)
        error = max(reconstruction, orthogonal(q))
        if case.variant == "cutoff":
            ratio = 2.**-28
            for value, rank in ((np.nextafter(ratio, 0.), 3*n//4),
                                (ratio, n//2), (np.nextafter(ratio, 1.), n//2)):
                if np.count_nonzero(d > value*np.max(d)) != rank:
                    raise ValueError("symmetric spectrum lost the rank boundary")
    elif op == "svd":
        u, d, vt = result
        k = min(case.rows, n)
        if u.shape != (case.rows, k) or d.shape != (k,) or vt.shape != (k, n):
            raise ValueError("incorrect thin SVD shapes")
        if np.any(d < 0):
            raise ValueError("negative singular value")
        error = max(relative((u*d) @ vt, x), orthogonal(u), orthogonal(vt.T))
        if case.variant == "rank-one" or case.variant.startswith("Walsh loss "):
            tol = max(case.rows, n) * np.finfo(float).eps * max(d)
            expected = 1 if case.variant == "rank-one" else n - int(case.variant[-1])
            if np.count_nonzero(d > tol) != expected:
                raise ValueError("singular values imply the wrong numerical rank")
            if expected == 1:
                error = max(error, abs(max(d)/math.sqrt(case.rows*n) - 1.))
    else:
        raise ValueError(f"unverified operation {op}")
    limit = {"hp": 1e-11, "hpreuse": 1e-11, "gridcg": 1e-10, "gridcg_op": 1e-10}.get(op, 1e-12)
    if not math.isfinite(error) or error > limit:
        raise ValueError(f"{case.name} normalized error {error:.3e}")
    return float(error)
