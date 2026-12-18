"""Read linearspan-bench --scipy binary fixtures on stdin and check LAPACK parity."""

import struct
import sys
from fractions import Fraction
from math import comb, log10

import numpy as np
import scipy
from scipy import linalg as la
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def read(rows, cols=1):
    stream = sys.stdin.buffer
    shape = struct.unpack("<QQ", stream.read(16))
    if shape != (rows, cols):
        raise ValueError(f"expected {(rows, cols)}, got {shape}")
    data = np.frombuffer(stream.read(8 * rows * cols), dtype="<f8")
    if data.size != rows * cols or not np.isfinite(data).all():
        raise ValueError(f"truncated or non-finite record of shape {shape}")
    return data if cols == 1 else data.reshape(shape)


def relative(actual, expected):
    if np.shape(actual) != np.shape(expected):
        raise ValueError(f"shape mismatch {np.shape(actual)} vs {np.shape(expected)}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("non-finite comparison")
    # Scale before squaring to preserve relative errors at 1e-200 and 1e200.
    scale = np.max(np.abs(expected))
    if scale == 0:
        return 0.0 if np.all(actual == 0) else np.inf
    return la.norm((actual - expected) / scale) / la.norm(expected / scale)


def dense():
    n = 24
    b = read(n)
    for scale in ("1e-200", "1", "1e200"):
        a, x, det = read(n, n), read(n), read(2)
        sign, logabs = np.linalg.slogdet(a)
        yield f"LU {scale}", 1e-12, dict(
            solve=relative(x, la.lu_solve(la.lu_factor(a), b)),
            sign=relative(det[0], sign),
            logabs=relative(det[1], logabs),
        )
        h, x, inverse, logdet = read(n, n), read(n), read(n, n), read(1)
        factor = la.cho_factor(h)
        yield f"Cholesky {scale}", 1e-12, dict(
            solve=relative(x, la.cho_solve(factor, b)),
            inverse=relative(inverse, la.cho_solve(factor, np.eye(n))),
            logdet=relative(logdet[0], np.linalg.slogdet(h)[1]),
        )

    for m, n in ((64, 48), (160, 140), (20, 31)):
        a, b = read(m, n), read(m)
        k = min(m, n)
        if m >= n:
            beta = la.lstsq(a, b, lapack_driver="gelsy")[0]
            yield f"ColPivQr {m}x{n}", 1e-12, dict(solve=relative(read(n), beta))
        s, u, v = read(k), read(m, k), read(n, k)
        yield f"ThinSvd {m}x{n}", 1e-12, dict(
            values=relative(s, la.svdvals(a)),
            reconstruction=relative((u * s) @ v.T, a),
            U=relative(u.T @ u, np.eye(k)),
            V=relative(v.T @ v, np.eye(k)),
            solve=relative(read(n), la.lstsq(a, b, lapack_driver="gelsd")[0]),
        )
        yield f"GEMM {n}x{m}x{n}", 1e-13, dict(gram=relative(read(n, n), a.T @ a))


def spectra():
    for n, generalized in ((64, False), (160, False), (64, True)):
        a = read(n, n)
        b = read(n, n) if generalized else np.eye(n)
        w, q = read(n), read(n, n)
        name = "GenSymEig" if generalized else "SymEig"
        yield f"{name} {n}", 1e-12, dict(
            values=relative(w, la.eigvalsh(a, b if generalized else None)),
            residual=relative(a @ q, (b @ q) * w),
            orthogonality=relative(q.T @ b @ q, np.eye(n)),
        )

    n = 48
    a, z, t = read(n, n), read(n, n), read(n, n)
    w = read(n) + 1j * read(n)
    ref = la.eigvals(a)
    # Conjugate pairs and real roots can appear in different orders.
    rows, cols = linear_sum_assignment(np.abs(w[:, None] - ref))
    yield "RealSchur 48", 1e-12, dict(
        values=relative(w[rows], ref[cols]),
        reconstruction=relative(z @ t @ z.T, a),
        orthogonality=relative(z.T @ z, np.eye(n)),
    )

    # Bases within repeated eigenspaces need not agree across implementations.
    n = 128
    for case in ("repeated", "clustered"):
        a, w, q = read(n, n), read(n), read(n, n)
        yield f"SymEig {case}", 1e-13, dict(
            values=relative(w, la.eigvalsh(a)),
            reconstruction=relative((q * w) @ q.T, a),
            orthogonality_abs=la.norm(q.T @ q - np.eye(n), "fro"),
        )
        s, u, v = read(n), read(n, n), read(n, n)
        yield f"ThinSvd {case}", 1e-13, dict(
            values=relative(s, la.svdvals(a)),
            reconstruction=relative((u * s) @ v.T, a),
            U_abs=la.norm(u.T @ u - np.eye(n), "fro"),
            V_abs=la.norm(v.T @ v - np.eye(n), "fro"),
        )


def matrix_equations():
    for n in (2, 64):
        a, q, x = read(n, n), read(n, n), read(n, n)
        errors = dict(
            solve=relative(x, la.solve_discrete_lyapunov(a, q)),
            residual=relative(x - a @ x @ a.T, q),
        )
        if n == 64:
            errors["bitwise_symmetry"] = float(not np.array_equal(x.view("u8"), x.T.view("u8")))
        yield f"Discrete Lyapunov {n}", 1e-12, errors

    for m, n in ((9, 5), (3, 4)):
        a, b, c, x = read(m, m), read(n, n), read(m, n), read(m, n)
        # vec(AXB) = (B^T ⊗ A) vec(X) for column-major vectorization.
        op = np.eye(m * n) - np.kron(b.T, a)
        ref = la.solve(op, c.ravel(order="F")).reshape((m, n), order="F")
        yield f"Discrete Sylvester {m}x{n}", 1e-12, dict(
            solve=relative(x, ref), residual=relative(x - a @ x @ b, c),
        )

    n, k = 17, 3
    a, u, c, v, x = read(n, n), read(n, k), read(k, k), read(k, n), read(n, n)
    updated = a + u @ c @ v
    yield "Woodbury 17 rank 3", 1e-12, dict(
        inverse=relative(x, la.solve(updated, np.eye(n))),
        residual=relative(updated @ x, np.eye(n)),
    )
    b = read(5, k)
    yield "Kronecker", 1e-13, dict(product=relative(read(k * 5, n * k), np.kron(v, b)))
    yield "Khatri-Rao", 1e-13, dict(product=relative(read(n * 5, k), la.khatri_rao(u, b)))


def read_symmetric_bands(n, width):
    a = np.diag(read(n))
    for k in range(1, width + 1):
        lower = np.diag(read(n - k), -k)
        a += lower + lower.T
    return a


def structured():
    n = 120
    bands = np.zeros((3, n))
    for k in range(3):
        bands[k, : n - k] = read(n - k)
    b, x, trace = read(n), read(n), read(1)
    yield "BandedCholesky 120", 1e-11, dict(
        solve=relative(x, la.solveh_banded(bands, b, lower=True)),
        trace=relative(trace[0], np.trace(la.solveh_banded(bands, np.eye(n), lower=True))),
    )
    n = 47
    for width in (1, 2, 3, 5):
        a = read_symmetric_bands(n, width)
        b = read_symmetric_bands(n, width)
        yield f"Takahashi width {width}", 1e-11, dict(
            trace=relative(read(1)[0], np.trace(la.solve(a, b, assume_a="pos"))),
        )

    n = 100
    a = csc_matrix(read(n * n).reshape(n, n))
    b = read(n)
    ref = spsolve(a, b)
    for name, tol in (("SparseCholesky", 1e-12), ("Jacobi-PCG", 1e-10)):
        x = read(n)
        yield f"{name} 100", tol, dict(solve=relative(x, ref), residual=relative(a @ x, b))


def exact_fit(x, y):
    """Solve over Fraction. Normal equations here incur no rounding."""
    cols = list(zip(*x, strict=True))

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True))

    work = [[dot(u, v) for v in cols] + [dot(u, y)] for u in cols]
    for i, row in enumerate(work):
        pivot = row[i]
        if pivot <= 0:
            raise ArithmeticError(f"non-positive normal equation pivot at {i}")
        row[:] = [a / pivot for a in row]
        for j, other in enumerate(work):
            if j != i:
                other[:] = [a - other[i] * b for a, b in zip(other, row, strict=True)]
    beta = [row[-1] for row in work]
    # Recompute X^T (X beta - y) from the input, independent of elimination.
    residual = [dot(row, beta) - yi for row, yi in zip(x, y, strict=True)]
    for i, col in enumerate(cols):
        if dot(col, residual) != 0:
            raise ArithmeticError(f"nonzero exact normal residual at {i}")
    return beta


def uncenter(beta, mean, sd):
    """Expand sum_j beta[j] ((x - mean) / sd)^j in ascending powers of x."""
    if sd <= 0:
        raise ValueError("non-positive Filip scale")
    return [
        sum(beta[j] * comb(j, k) * (-mean) ** (j - k) / sd**j
            for j in range(k, len(beta)))
        for k in range(len(beta))
    ]


def min_lre(beta, reference):
    # All Filip reference coefficients are nonzero. Round only for display.
    worst = max(abs((a - b) / b) for a, b in zip(beta, reference, strict=True))
    return -log10(worst) if worst else float("inf")


def filip():
    n = 11
    design = read(82, n).tolist()
    response = read(82).tolist()
    cert = list(map(Fraction, read(n).tolist()))
    qr, svd, faer = [list(map(Fraction, read(n).tolist())) for _ in range(3)]
    mean, sd = map(Fraction, read(2).tolist())
    centered = uncenter(list(map(Fraction, read(n).tolist())), mean, sd)

    # repr recovers this fixture's short decimal x,y, not arbitrary source text.
    def exact_powers(convert):
        x = [[convert(row[1]) ** j for j in range(n)] for row in design]
        return exact_fit(x, list(map(convert, response)))

    decimal = exact_powers(lambda v: Fraction(repr(v)))
    binary = exact_powers(Fraction)
    actual = exact_fit([list(map(Fraction, row)) for row in design],
                       list(map(Fraction, response)))
    print("=== Filip minimum coefficient LRE (raw powers, unclipped digits) ===")
    print(f"{'Fit':36} {'vs f64 cert':>14} {'vs exact Rust X':>17}")
    for name, beta in (
        ("decimal x,y / exact powers", decimal),
        ("binary64 x,y / exact powers", binary),
        ("Rust X,y / exact fit", actual),
        ("equilibrated QR", qr),
        ("equilibrated SVD", svd),
        ("faer raw CPQR", faer),
        ("centered QR / exact back-transform", centered),
    ):
        print(f"{name:36} {min_lre(beta, cert):14.9f} {min_lre(beta, actual):17.9f}")
    print(f"Input rounding (binary vs decimal): {min_lre(binary, decimal):.9f} d")
    print(f"Power rounding (Rust X vs binary): {min_lre(actual, binary):.9f} d")
    print("Certificate agreement is not a solver accuracy ceiling. "
          "Centered QR uses a different rounded design.")


def main():
    np.seterr(over="raise", invalid="raise", divide="raise")
    print(f"=== LinearSpan vs NumPy {np.__version__} / SciPy {scipy.__version__} ===")
    print(f"{'Case':24} {'State':5} {'Tolerance':>9}  Errors (relative unless marked _abs)")
    passed = total = 0
    for suite in (dense, spectra, matrix_equations, structured):
        for name, tol, errors in suite():
            ok = all(np.isfinite(e) and e <= tol for e in errors.values())
            details = ", ".join(f"{key}={e:.2e}" for key, e in errors.items())
            print(f"{name:24} {'PASS' if ok else 'FAIL':5} {tol:9.0e}  {details}")
            total += 1
            passed += int(ok)
    filip()
    if sys.stdin.buffer.read(1):
        raise ValueError("unexpected trailing fixture data")
    print(f"NumPy/SciPy passed {passed}/{total}")
    return int(total != passed)


if __name__ == "__main__":
    sys.exit(main())
