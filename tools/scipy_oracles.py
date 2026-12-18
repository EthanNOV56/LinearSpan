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
    header = stream.read(16)
    if len(header) != 16:
        raise ValueError(f"truncated header for {(rows, cols)}")
    shape = struct.unpack("<QQ", header)
    if shape != (rows, cols):
        raise ValueError(f"expected {(rows, cols)}, got {shape}")
    payload = stream.read(8 * rows * cols)
    if len(payload) != 8 * rows * cols:
        raise ValueError(f"truncated record of shape {shape}")
    data = np.frombuffer(payload, dtype="<f8")
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite record of shape {shape}")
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
        yield svd_spectrum(a, case)

    yield svd_spectrum(read(1024, 1024), "clustered 1024")


def svd_spectrum(a, case):
    n = len(a)
    s, u, v = read(n), read(n, n), read(n, n)
    return f"ThinSvd {case}", 1e-13, dict(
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
    # All NIST reference coefficients used here are nonzero. Round only for display.
    worst = max(abs((a - b) / b) for a, b in zip(beta, reference, strict=True))
    return -log10(worst) if worst else float("inf")


def require_digits(name, beta, reference, digits):
    for j, (a, b) in enumerate(zip(beta, reference, strict=True)):
        if abs(a-b) * 10**digits > abs(b):
            raise ArithmeticError(f"{name} coefficient {j} below {digits} digits")


def nist():
    """Check all coefficients and residuals with the actual binary64 design."""
    cases = (("Norris", 36, 2), ("Pontius", 40, 3), ("Longley", 16, 7),
             ("Wampler1", 21, 6), ("Wampler2", 21, 6), ("Filip", 82, 11))
    print("=== Exact least-squares fits of the binary64 inputs ===")
    print(f"{'Case':12} {'SVD digits':>12} {'Refined':>12} {'SSE change':>15}")
    for name, m, n in cases:
        design = read(m, n).tolist()
        response = read(m).tolist()
        cert, qr, svd, refined, faer = [
            list(map(Fraction, read(n).tolist())) for _ in range(5)]
        x = [list(map(Fraction, row)) for row in design]
        y = list(map(Fraction, response))
        actual = exact_fit(x, y)

        def sse(beta):
            return sum((sum(u*v for u, v in zip(row, beta, strict=True)) - b)**2
                       for row, b in zip(x, y, strict=True))

        change = sse(refined) - sse(svd)
        print(f"{name:12} {min_lre(svd, actual):12.6f} "
              f"{min_lre(refined, actual):12.6f} {float(change):+15.6e}")
        if change > 0:
            raise ArithmeticError(f"{name} refinement increased the exact squared residual")
        require_digits(f"{name} exact binary64 fit", refined, actual, 12)
        if name == "Wampler1" and (refined != [1]*n or sse(refined)):
            raise ArithmeticError("Wampler1 failed to recover the exact fit")
        if name == "Filip":
            filip(design, response, cert, qr, svd, refined, faer, actual)


def filip(design, response, cert, qr, svd, refined, faer, actual):
    n = len(cert)
    mean, sd = map(Fraction, read(2).tolist())
    centered = uncenter(list(map(Fraction, read(n).tolist())), mean, sd)
    original = list(map(Fraction, read(n).tolist()))
    require_digits("Filip Horner vs rational expansion", original, centered, 14)
    require_digits("Filip centered QR vs certificate", original, cert, 12)

    # repr recovers this fixture's short decimal x,y, not arbitrary source text.
    def exact_powers(convert):
        x = [[convert(row[1]) ** j for j in range(n)] for row in design]
        return exact_fit(x, list(map(convert, response)))

    decimal = exact_powers(lambda v: Fraction(repr(v)))
    binary = exact_powers(Fraction)
    print("=== Filip minimum coefficient LRE (raw powers, unclipped digits) ===")
    print(f"{'Fit':36} {'vs f64 cert':>14} {'vs exact Rust X':>17}")
    for name, beta in (
        ("decimal x,y / exact powers", decimal),
        ("binary64 x,y / exact powers", binary),
        ("Rust X,y / exact fit", actual),
        ("equilibrated QR", qr),
        ("equilibrated SVD", svd),
        ("refined equilibrated SVD", refined),
        ("faer raw CPQR", faer),
        ("centered QR / exact back-transform", centered),
        ("centered QR / Rust back-transform", original),
    ):
        print(f"{name:36} {min_lre(beta, cert):14.9f} {min_lre(beta, actual):17.9f}")
    print(f"Input rounding (binary vs decimal): {min_lre(binary, decimal):.9f} d")
    print(f"Power rounding (Rust X vs binary): {min_lre(actual, binary):.9f} d")
    print(f"Back-transform (Rust vs rational): {min_lre(original, centered):.9f} d")
    print("Certificate agreement is not a solver accuracy ceiling. "
          "Centered QR uses a different rounded design.")


def operand(expected):
    """Check the case order and the binary64 inputs before using a closed form."""
    expected = np.asarray(expected, dtype=float)
    actual = read(*expected.shape)
    if not np.array_equal(actual, expected):
        raise ValueError(f"expected operand {expected}, got {actual}")
    return actual


def root_error(ref):
    w = read(len(ref)) + 1j * read(len(ref))
    costs = np.abs(w[:, None] - ref) / np.abs(ref)
    return np.max(costs[linear_sum_assignment(costs)])


def analytic():
    for n in (2, 3):
        for p in (32, 600, 1023):
            # The trailing block squares to -4I. A small backward error
            # alone would allow both roots to vanish by deflation.
            block = np.array([[3, 1, -1], [0, 0, 2.0**p], [0, -2.0**(2 - p), 0]])
            a = operand(block[-n:, -n:])
            z, t = read(n, n), read(n, n)
            ref = np.array([3, 2j, -2j])[-n:]

            yield f"RealSchur {n} p={p}", 1e-12, dict(
                reconstruction=relative(z @ t @ z.T, a),
                orthogonality=relative(z.T @ z, np.eye(n)),
                schur_roots=root_error(ref),
                real_eigenvalues=root_error(ref),
            )

    for p in (27, 52):
        # Rounding a*b first would make this nonsingular equation singular.
        d = 2.0**-p
        a, b, c = (Fraction(operand([v]).item()) for v in (1 + d, 1 - d, 1))
        x = Fraction(read(1).item())
        gap = 1 - a * b
        yield f"Sylvester p={p}", 1e-12, dict(residual=float(abs(gap * x / c - 1)))

    for p in (54, 600, 1023):
        operand(np.eye(2))
        u = operand([2.0**p, 0])
        operand([1])
        operand([[1, 0]])
        x = read(2, 2)
        m = 1 + Fraction(u.item(0))
        # M = diag(m,1). Form both products before rounding. The relative
        # error in column zero scales *both* entries by m.
        a, b, c, d = map(Fraction, x.ravel().tolist())
        yield f"Woodbury p={p}", 1e-12, dict(
            col0=float(max(abs(m * a - 1), abs(m * c))),
            col1=float(max(abs(b), abs(d - 1))),
            left_abs=float(max(abs(m * a - 1), abs(m * b), abs(c), abs(d - 1))),
            right_abs=float(max(abs(m * a - 1), abs(b), abs(m * c), abs(d - 1))),
        )

    for step in (1, -1):
        panel = np.array([[1, 0], [2.0**-300, 2.0**600]])
        x = operand(panel[:, ::step])
        w = operand([1, 2.0**-800])
        gram = read(2, 2)
        # Round only the final sums. WX would lose a factor of 2^-1100.
        def entry(i, j):
            return float(sum(Fraction(weight) * Fraction(row[i]) * Fraction(row[j])
                             for row, weight in zip(x.tolist(), w.tolist(), strict=True)))

        ref = [[entry(i, j) for j in range(2)] for i in range(2)]
        yield f"Weighted Gram step={step}", 0, dict(
            mismatch=float(not np.array_equal(gram, ref)),
            asymmetry=float(not np.array_equal(gram.view("u8"), gram.T.view("u8"))),
        )

    for sign in (-1, 1):
        v = Fraction(operand([2.0**(600 * sign)]).item())
        m = Fraction(operand([2.0**(-800 * sign)]).item())
        q = Fraction(read(1).item())
        yield f"quad_form sign={sign}", 0, dict(relative=float(abs(q / (m * v * v) - 1)))

    # Use rational division on the actual binary64 inputs. A global
    # normwise check would be insensitive to losing the smaller entry.
    tiny = float.fromhex("0x0.0000000000001p-1022")
    high = sys.float_info.max
    for label, diag, rhs in (
        ("identity", [1, 1], [high, tiny]),
        ("endpoints", [tiny, high], [tiny, -high]),
        ("ascending", [1e-308, 1e308], [1, -1]),
        ("descending", [1e308, 1e-308], [-1, 1]),
    ):
        d, b = operand(diag).ravel(), operand(rhs).ravel()
        sigma, eig, x = (read(2).ravel() for _ in range(3))
        ref = np.array([float(Fraction(v) / Fraction(a)) for v, a in zip(b, d, strict=True)])
        # Consecutive positive binary64 numbers have consecutive bit patterns.
        def distance(actual, expected):
            return max(abs(int(u) - int(v)) for u, v in
                       zip(actual.view("u8"), expected.view("u8"), strict=True))

        metrics = dict(svd=distance(sigma, np.sort(d)[::-1]),
                       eigenvalues=distance(eig, np.sort(d)),
                       solution=distance(x, ref))
        if tiny not in d:
            inv = read(2, 2)
            ref_inv = np.diag([float(1 / Fraction(v)) for v in d])
            metrics["inverse"] = distance(inv.ravel(), ref_inv.ravel())
        yield f"Mixed exponents {label}", 0, metrics


def report(*suites):
    passed = total = 0
    for suite in suites:
        for name, tol, errors in suite():
            ok = all(np.isfinite(e) and e <= tol for e in errors.values())
            details = ", ".join(f"{key}={e:.2e}" for key, e in errors.items())
            print(f"{name:24} {'PASS' if ok else 'FAIL':5} {tol:9.0e}  {details}")
            total += 1
            passed += int(ok)
    return passed, total


def main():
    np.seterr(over="raise", invalid="raise", divide="raise")
    print(f"=== LinearSpan vs NumPy {np.__version__} / SciPy {scipy.__version__} ===")
    print(f"{'Case':24} {'State':5} {'Tolerance':>9}  Errors (relative unless marked _abs)")
    passed, total = report(dense, spectra, matrix_equations, structured)
    nist()
    print("=== Analytic and rational checks ===")
    exact_passed, exact_total = report(analytic)
    if sys.stdin.buffer.read(1):
        raise ValueError("unexpected trailing fixture data")
    print(f"NumPy/SciPy passed {passed}/{total}")
    print(f"Analytic passed {exact_passed}/{exact_total}")
    return int(total != passed or exact_total != exact_passed)


if __name__ == "__main__":
    sys.exit(main())
