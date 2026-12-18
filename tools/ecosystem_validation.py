"""Binary64 fixtures, native NumPy operations and untimed output checks."""

import math
import numpy as np

if __package__:
    from .ecosystem_plan import BLAS
else:
    from ecosystem_plan import BLAS


def fixture(case):
    m, n, op = case.rows, case.cols, case.op
    rng = np.random.Generator(np.random.PCG64(case.seed))
    x = rng.uniform(-1., 1., size=(m, n))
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
    elif op == "risk":
        y = rng.uniform(0.0001, 0.0023, n)
    else:
        count = {"gemv": n, "dot": m, "weighted": m, "solve": m, "lstsq": m}.get(op, 0)
        y = rng.uniform(-1., 1., count)
    order = "C" if op in ("gemv", "risk") else "F"
    return np.asarray(x, order=order), y


def numpy_kernel(case, x, y):
    op, n = case.op, case.cols
    if op == "dot":
        a = x[:, 0]
        return lambda: np.dot(a, y)
    if op == "gemv":
        v = np.empty(case.rows)
        return lambda: np.matmul(x, y, out=v)
    if op in BLAS:
        out = np.empty((n, n), order="C" if op == "risk" else "F")
        if op == "gemm":
            return lambda: np.matmul(x, y, out=out)
        xt = x.T
        if op == "gram":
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

        def risk():
            np.matmul(xt, x, out=out)
            np.multiply(out, scale, out=out)
            out[diagonal] += y
            return out

        return risk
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
    return {"dot": 1, "gemv": case.rows, "solve": n, "lstsq": n,
            "eigh": n + n*n, "svd": n + 2*n*n}.get(case.op, n*n)


def pack(case, result):
    if case.op == "svd":
        u, d, vt = result
        parts = (d, u, vt.T)
    elif case.op == "eigh":
        parts = result
    else:
        parts = (result,)
    return b"".join(np.asarray(part, dtype="<f8").tobytes(order="F") for part in parts)


def unpack(case, packet):
    if packet.size != packet_size(case):
        raise ValueError(f"incorrect result size for {case.name}")
    if case.op == "dot":
        return packet[0]
    if case.op in ("gemv", "solve", "lstsq"):
        return packet
    n = case.cols

    def square(values):
        return values.reshape(n, n, order="F")

    if case.op == "eigh":
        return packet[:n], square(packet[n:])
    if case.op == "svd":
        return square(packet[n:n+n*n]), packet[:n], square(packet[n+n*n:]).T
    return square(packet)


def check(case, x, y, result):
    """Report a normalized error, rejecting invalid outputs before any timing can vote."""
    op, n = case.op, case.cols
    parts = result if op in ("eigh", "svd") else (result,)
    if any(not np.isfinite(part).all() for part in parts):
        raise ValueError(f"{case.name} non-finite output")
    norm = np.linalg.norm

    def relative(a, b):
        if np.shape(a) != np.shape(b):
            raise ValueError(f"{case.name} output shape mismatch")
        return norm(a-b) / max(norm(b), np.finfo(float).tiny)

    def orthogonal(q):
        return norm(q.T @ q - np.eye(n)) / math.sqrt(n)

    if op == "dot":
        # fsum rounds only after combining the separately rounded products.
        reference = math.fsum(x[:, 0] * y)
        error = abs(result-reference) / math.fsum(np.abs(x[:, 0] * y))
    elif op == "gemv":
        reference = np.einsum("ij,j->i", x, y, optimize=False)
        error = relative(result, reference)
    elif op in ("gemm", "gram", "weighted", "risk"):
        if op == "gemm":
            reference = x @ y
        else:
            if not np.array_equal(result.view(np.uint64), result.T.view(np.uint64)):
                raise ValueError(f"{case.name} is not bitwise symmetric")
            right = x * y[:, None] if op == "weighted" else x
            reference = x.T @ right
            if op == "risk":
                reference /= (case.rows-1)
                reference.flat[::n+1] += y
        error = relative(result, reference)
        # Also evaluate independent row/column sums at block boundaries and
        # both corners. NumPy itself is one of the competitors.
        for i, j in {(0, 0), (n-1, n-1), (0, n-1), (min(15, n-1), min(17, n-1))}:
            products = x[i] * y[:, j] if op == "gemm" else x[:, i] * right[:, j]
            scale = 1. / (case.rows-1) if op == "risk" else 1.
            s = scale * math.fsum(products)
            if op == "risk" and i == j:
                s += y[i]
            error = max(error, abs(result[i, j]-s) / (1. + scale*math.fsum(np.abs(products))))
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
        reconstruction = relative((q*d) @ q.T, x)
        error = max(reconstruction, orthogonal(q))
    elif op == "svd":
        u, d, vt = result
        if np.any(d < 0):
            raise ValueError("negative singular value")
        error = max(relative((u*d) @ vt, x), orthogonal(u), orthogonal(vt.T))
    else:
        raise ValueError(f"unverified operation {op}")
    if not math.isfinite(error) or error > 1e-12:
        raise ValueError(f"{case.name} normalized error {error:.3e}")
    return float(error)
