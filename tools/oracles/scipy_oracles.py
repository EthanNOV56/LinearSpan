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


def v014_scipy():
    # 1. UnpivotedQr: tall, square, wide, and rank-deficient.
    for label, m, n, rank_def in (
        ("tall", 48, 20, False),
        ("square", 32, 32, False),
        ("wide", 18, 30, False),
        ("rank_def", 30, 12, True),
    ):
        k = min(m, n)
        s0 = k // 2
        a = read(m, n)
        rhs = read(m, 5)
        r = read(k, n)
        q_full = read(m, m)
        q_slice = read(m, m - s0)
        q_rhs = read(m, 5)
        qt_rhs = read(m, 5)
        q_ref, r_ref = la.qr(a, mode="economic", pivoting=False)
        metrics = dict(
            reconstruction=relative(q_full[:, :k] @ r, a),
            lower_zero=la.norm(np.tril(r, -1), "fro") / max(la.norm(a, "fro"), 1.0),
            orthogonality=relative(q_full.T @ q_full, np.eye(m)),
            q_slice=relative(q_slice, q_full[:, s0:m]),
            apply_q=relative(q_rhs, q_full @ rhs),
            apply_qt=relative(qt_rhs, q_full.T @ rhs),
            r_svals=relative(la.svdvals(r), la.svdvals(r_ref)),
        )
        if not rank_def:
            metrics["r_diag"] = relative(np.abs(np.diag(r)), np.abs(np.diag(r_ref)))
            if m >= n:
                metrics["projector"] = relative(
                    q_full[:, :k] @ q_full[:, :k].T, q_ref @ q_ref.T
                )
        yield f"UnpivotedQr {label}", 1e-12, metrics

    # 2. Packed lower Cholesky + triangular solves.
    for n in (1, 2, 17, 64):
        a = read(n, n).reshape(n, n)
        b = read(n)
        packed = read(n * (n + 1) // 2)
        y = read(n)
        x = read(n)
        l_ref = la.cholesky(a, lower=True)
        packed_ref = l_ref[np.tril_indices(n)]
        y_ref = la.solve_triangular(l_ref, b, lower=True)
        x_ref = la.solve_triangular(l_ref, y_ref, lower=True, trans="T")
        yield f"PackedCholesky {n}", 1e-12, dict(
            factor=relative(packed, packed_ref),
            trsv=relative(y, y_ref),
            trsv_t=relative(x, x_ref),
        )

    # 3. Symmetric Toeplitz Levinson & Durbin.
    for label, n, tol in (("well", 32, 1e-12), ("ill", 24, 1e-8)):
        first_col = read(n)
        rhs = read(n)
        x = read(n)
        x_into = read(n)
        y_durbin = read(n - 1)
        refl = read(n - 1)
        schur_res = read(1)[0]
        t_mat = la.toeplitz(first_col)
        x_ref = la.solve_toeplitz(first_col, rhs)
        durbin_ref = la.solve_toeplitz(first_col[:-1], first_col[1:])
        e_ref = float(first_col[0] - np.dot(first_col[1:], durbin_ref))
        e_prod = float(first_col[0] * np.prod(1.0 - refl**2))
        yield f"Toeplitz {label}", tol, dict(
            solve=relative(x, x_ref),
            solve_into=relative(x_into, x_ref),
            residual=relative(t_mat @ x, rhs),
            durbin=relative(y_durbin, durbin_ref),
            schur_res=relative(schur_res, e_ref),
            schur_prod=relative(schur_res, e_prod),
            refl_bound=float(np.max(np.abs(refl)) >= 1.0),
        )

    # 4. LowRankPlusDiag (vector diagonal and negative-alpha scalar diagonal).
    for label, k, n in (("diag", 8, 36), ("scalar_neg", 6, 24)):
        alpha = read(1)[0]
        b = read(k, n)
        d = read(n)
        v = read(n)
        mv = read(n)
        qf = read(1)[0]
        dense_op = alpha * (b.T @ b) + np.diag(d)
        mv_ref = dense_op @ v
        qf_ref = float(v @ mv_ref)
        yield f"LowRankPlusDiag {label}", 1e-12, dict(
            matvec=relative(mv, mv_ref),
            quad_form=relative(qf, qf_ref),
        )

    # 5. Blocked lower TRMM (left, t_right, lower; _into and _in_place).
    m, n = 72, 28
    l1 = read(m, m)
    l2 = read(m, m)
    z_left = read(m, n)
    z_right = read(n, m)
    out_left, ip_left = read(m, n), read(m, n)
    out_right, ip_right = read(n, m), read(n, m)
    out_ll, ip_ll = read(m, m), read(m, m)
    ref_left = la.blas.dtrmm(1.0, l1, z_left, side=0, lower=1, trans_a=0)
    ref_right = la.blas.dtrmm(1.0, l1, z_right, side=1, lower=1, trans_a=1)
    ref_ll = la.blas.dtrmm(1.0, l1, l2, side=0, lower=1, trans_a=0)
    yield "TRMM lower 72x28", 1e-13, dict(
        left_into=relative(out_left, ref_left),
        left_ip=relative(ip_left, ref_left),
        t_right_into=relative(out_right, ref_right),
        t_right_ip=relative(ip_right, ref_right),
        ll_into=relative(out_ll, ref_ll),
        ll_ip=relative(ip_ll, ref_ll),
        upper_zero_into=float(np.max(np.abs(np.triu(out_ll, 1)))),
        upper_zero_ip=float(np.max(np.abs(np.triu(ip_ll, 1)))),
    )

    # 6. Cholesky::row_quad_form_inv_into.
    m, n = 200, 32
    m_spd = read(n, n)
    x = read(m, n)
    diag = read(m)
    m_inv = la.cho_solve(la.cho_factor(m_spd), np.eye(n))
    ref = np.einsum("ij,jk,ik->i", x, m_inv, x)
    yield "Cholesky row_quad 200x32", 1e-12, dict(quad_form=relative(diag, ref))

    # 7. Matrix-free solve_spd_cg_op[_unpreconditioned]_into.
    n = 100
    a = csc_matrix(read(n * n).reshape(n, n))
    rhs = read(n)
    ref = spsolve(a, rhs)
    for label in ("precond", "unprecond"):
        x_cg = read(n)
        yield f"CG-Op {label} 100", 1e-10, dict(
            solve=relative(x_cg, ref),
            residual=relative(a @ x_cg, rhs),
        )

    # 8. SymEig::nearest_psd_with_rel_floor.
    n = 32
    for label in ("indef", "spd_floor", "spd_fast"):
        a = read(n, n)
        abs_floor, rel_floor = read(2).tolist()
        proj = read(n, n)
        w, q = la.eigh(a)
        tau = max(abs_floor, rel_floor * max(float(w[-1]), 0.0))
        w_clamped = np.maximum(w, tau)
        ref = (q * w_clamped) @ q.T
        yield f"nearest_psd {label}", 1e-12, dict(
            proj=relative(proj, ref),
            eigs=relative(la.eigvalsh(proj), w_clamped),
            bitwise_symmetry=float(not np.array_equal(proj.view("u8"), proj.T.view("u8"))),
        )

    # 9. WeightedMgsBasis::build_full_rank.
    m, k = 48, 12
    for label in ("moderate", "pow2"):
        x = read(m, k)
        w = read(m)
        y = read(m)
        q = read(m, k)
        resid = read(m)
        sw = np.sqrt(w)
        sw_q = sw[:, None] * q
        q_ref, _ = la.qr(sw[:, None] * x, mode="economic")
        sw_y = sw * y
        sw_resid_ref = sw_y - q_ref @ (q_ref.T @ sw_y)
        yield f"WeightedMgs {label}", 1e-12, dict(
            orthonormality=relative(sw_q.T @ sw_q, np.eye(k)),
            projector=relative(sw_q @ sw_q.T, q_ref @ q_ref.T),
            residual=relative(sw * resid, sw_resid_ref),
            orth_resid=la.norm(sw_q.T @ (sw * resid)) / la.norm(sw_y),
        )

    # 10. ColPivQr OLS inference helpers (full-rank and rank-deficient).
    m, p, nc = 48, 12, 4
    x = read(m, p)
    left = read(p)
    right = read(p)
    contrasts = read(p, nc)
    xtx_pinv = read(p, p)
    hat = read(m)
    bilin = read(1)[0]
    contrast = read(m)
    contrasts_out = read(m, nc)
    q_ref, r_ref = la.qr(x, mode="economic")
    r_inv = la.solve_triangular(r_ref, np.eye(p), lower=False)
    xtx_inv_ref = r_inv @ r_inv.T
    hat_ref = np.sum(q_ref**2, axis=1)
    yield "ColPivQr OLS full", 1e-12, dict(
        xtx_pinv=relative(xtx_pinv, xtx_inv_ref),
        bitwise_symmetry=float(
            not np.array_equal(xtx_pinv.view("u8"), xtx_pinv.T.view("u8"))
        ),
        hat=relative(hat, hat_ref),
        hat_bounds=float(np.any(hat < -1e-12) or np.any(hat > 1.0 + 1e-12)),
        bilinear=relative(bilin, float(left @ (xtx_inv_ref @ right))),
        contrast=relative(contrast, x @ (xtx_inv_ref @ left)),
        contrasts=relative(contrasts_out, x @ (xtx_inv_ref @ contrasts)),
    )

    m, p = 40, 10
    x_rd = read(m, p)
    xtx_pinv_rd = read(p, p)
    hat_rd = read(m)
    u_ref, _, _ = la.svd(x_rd, full_matrices=False)
    u_r = u_ref[:, :8]
    hat_rd_ref = np.sum(u_r**2, axis=1)
    gram = x_rd.T @ x_rd
    yield "ColPivQr OLS rank_def", 1e-12, dict(
        g1=relative(gram @ xtx_pinv_rd @ gram, gram),
        g2=relative(xtx_pinv_rd @ gram @ xtx_pinv_rd, xtx_pinv_rd),
        projector=relative(x_rd @ xtx_pinv_rd @ x_rd.T, u_r @ u_r.T),
        hat=relative(hat_rd, hat_rd_ref),
        hat_bounds=float(np.any(hat_rd < -1e-12) or np.any(hat_rd > 1.0 + 1e-12)),
        bitwise_symmetry=float(
            not np.array_equal(xtx_pinv_rd.view("u8"), xtx_pinv_rd.T.view("u8"))
        ),
    )


def extended_scipy():
    # 1. EquilibratedLu on a strongly row/col graded invertible matrix.
    n = 20
    a, rs, cs, x_unit, b, x, inv, det = (
        read(n, n), read(n), read(n), read(n), read(n), read(n), read(n, n), read(2)
    )
    a_unscaled = (a / rs[:, None]) / cs[None, :]
    sign, logabs = np.linalg.slogdet(a_unscaled)
    logabs += float(np.sum(np.log(rs)) + np.sum(np.log(cs)))
    inv_unscaled = (cs[:, None] * inv) * rs[None, :]
    yield "EquilibratedLu graded", 1e-12, dict(
        solve=relative(x * cs, x_unit),
        residual=relative((a @ x) / rs, b / rs),
        left_inv=relative(inv_unscaled @ a_unscaled, np.eye(n)),
        sign=relative(det[0], sign),
        logabs=relative(det[1], logabs),
    )

    # 2. GivensQrState streaming + merge least squares.
    m, p = 40, 8
    x_mat, y_vec, beta = read(m, p), read(m), read(p)
    beta_ref = la.lstsq(x_mat, y_vec, lapack_driver="gelsy")[0]
    yield "GivensQrState 40x8", 1e-12, dict(solve=relative(beta, beta_ref))

    # 3. SymEig::{inv_sqrt_psd, psd_pinv_with_rank} on rank-12 16x16 PSD.
    n = 16
    psd, inv_sqrt, pinv, rank_arr = read(n, n), read(n, n), read(n, n), read(1)
    w, q = la.eigh(psd)
    mask = w > 1e-10 * np.max(w)
    inv_sqrt_ref = (q[:, mask] * (1.0 / np.sqrt(w[mask]))) @ q[:, mask].T
    pinv_ref = (q[:, mask] * (1.0 / w[mask])) @ q[:, mask].T
    yield "SymEig PSD inv_sqrt/pinv", 1e-12, dict(
        inv_sqrt=relative(inv_sqrt, inv_sqrt_ref),
        pinv=relative(pinv, pinv_ref),
        rank=abs(rank_arr[0] - float(np.sum(mask))),
        bit_sym=float(
            not np.array_equal(inv_sqrt.view("u8"), inv_sqrt.T.view("u8"))
            or not np.array_equal(pinv.view("u8"), pinv.T.view("u8"))
        ),
    )

    # 4. BandedCholesky::solve_refined_into & log_det on stiff HP filter (lambda=14400).
    n = 80
    bands = np.zeros((3, n))
    for k in range(3):
        bands[k, : n - k] = read(n - k)
    rhs, x_ref, ld = read(n), read(n), read(1)
    full_hp = np.diag(bands[0]) + np.diag(bands[1, : n - 1], -1) + np.diag(bands[1, : n - 1], 1)
    full_hp += np.diag(bands[2, : n - 2], -2) + np.diag(bands[2, : n - 2], 2)
    sol_ref = la.solveh_banded(bands, rhs, lower=True)
    bwd = float(la.norm(full_hp @ x_ref - rhs) / (la.norm(full_hp, "fro") * la.norm(x_ref)))
    yield "BandedChol refined 80", 1e-11, dict(
        solve=relative(x_ref, sol_ref),
        bwd_err=bwd,
        logdet=relative(ld[0], np.linalg.slogdet(full_hp)[1]),
    )

    # 5. 3-phase SparseCholesky, multi-RHS solve_mat_into, and Takahashi SelInv (grid+arrow+disconn).
    n, k_rhs = 36, 11
    a_sp = read(n, n)
    rhs_sp = read(n, k_rhs)
    sol_mat = read(n, k_rhs)
    sol_mat_in = read(n, k_rhs)
    sel_dense = read(n, n)
    sel_mask = read(n, n)
    inv_diag = read(n)
    b_dense = read(n, n)
    meta = read(2)
    cf = la.cho_factor(a_sp, lower=True)
    sol_sp_ref = la.cho_solve(cf, rhs_sp)
    inv_sp_ref = la.cho_solve(cf, np.eye(n))
    ld_sp_ref = float(np.linalg.slogdet(a_sp)[1])
    tr_sp_ref = float(np.trace(inv_sp_ref @ b_dense))
    yield "SparseChol 3ph+SelInv", 1e-12, dict(
        solve_mat=relative(sol_mat, sol_sp_ref),
        solve_mat_in=relative(sol_mat_in, sol_sp_ref),
        logdet=relative(meta[0], ld_sp_ref),
        selinv=relative(sel_dense, inv_sp_ref * sel_mask),
        inv_diag=relative(inv_diag, np.diag(inv_sp_ref)),
        trace_ainv_b=relative(meta[1], tr_sp_ref),
        bit_sym=float(not np.array_equal(sel_dense.view("u8"), sel_dense.T.view("u8"))),
    )

    # 6. Fixed-tree TSQR UnpivotedQr (2100x20 full-rank & rank-deficient).
    for label, rank_def in (("full", False), ("rank_def", True)):
        m, n = 2100, 20
        a = read(m, n)
        rhs = read(m, 4)
        r = read(n, n)
        q_thin = read(m, n)
        q_null = read(m, 6)
        qt_a_top = read(n, n)
        roundtrip = read(m, 4)
        q_ref, r_ref = la.qr(a, mode="economic", pivoting=False)
        metrics = dict(
            recon=relative(q_thin @ r, a),
            lower_zero=la.norm(np.tril(r, -1), "fro") / max(la.norm(a, "fro"), 1.0),
            ortho_thin=la.norm(q_thin.T @ q_thin - np.eye(n), "fro"),
            ortho_null=la.norm(q_null.T @ q_null - np.eye(6), "fro"),
            nullspace=la.norm(a.T @ q_null, "fro") / max(la.norm(a, "fro"), 1.0),
            qt_a_top=relative(qt_a_top, r),
            roundtrip=relative(roundtrip, rhs),
            r_svals=relative(la.svdvals(r), la.svdvals(r_ref)),
        )
        if not rank_def:
            metrics["r_diag"] = relative(np.abs(np.diag(r)), np.abs(np.diag(r_ref)))
            metrics["projector"] = relative(q_thin @ q_thin.T, q_ref @ q_ref.T)
        yield f"TSQR 2100x20 {label}", 1e-12, metrics

    # 7. Blocked *tpqrt triangular QR merge & panel update (3x56 x 40).
    a_full = read(168, 40)
    r_tree = read(40, 40)
    r_stream = read(40, 40)
    _, r_mono = la.qr(a_full, mode="economic", pivoting=False)
    ata = a_full.T @ a_full
    yield "tpqrt merge/panel 168x40", 1e-12, dict(
        gram_tree=relative(r_tree.T @ r_tree, ata),
        gram_stream=relative(r_stream.T @ r_stream, ata),
        diag_tree=relative(np.abs(np.diag(r_tree)), np.abs(np.diag(r_mono))),
        diag_stream=relative(np.abs(np.diag(r_stream)), np.abs(np.diag(r_mono))),
        lower_tree=float(np.max(np.abs(np.tril(r_tree, -1)))),
        lower_stream=float(np.max(np.abs(np.tril(r_stream, -1)))),
    )

    # 8. ColPivQr compact-WY Q actions across tall, rank-deficient, wide, and equilibrated.
    for label, m, p, is_eq in (
        ("tall", 56, 20, False),
        ("rank_def", 48, 16, False),
        ("wide", 18, 30, False),
        ("equil", 52, 14, True),
    ):
        k = min(m, p)
        a = read(m, p)
        rhs = read(m, 5)
        perm = read(p).astype(int)
        scales = read(p)
        r = read(k, p)
        q_full = read(m, m)
        q_rhs = read(m, 5)
        qt_rhs = read(m, 5)
        a_work = (a / scales[None, :]) if is_eq else a
        a_piv = a_work[:, perm]
        yield f"ColPivQr WY {label}", 1e-12, dict(
            ap_qr=relative(q_full[:, :k] @ r, a_piv),
            lower_zero=la.norm(np.tril(r, -1), "fro") / max(la.norm(r, "fro"), 1.0),
            orthogonality=la.norm(q_full.T @ q_full - np.eye(m), "fro"),
            apply_q=relative(q_rhs, q_full @ rhs),
            apply_qt=relative(qt_rhs, q_full.T @ rhs),
        )

    # 9. Blocked triangular-output GEMMT (75x53x75, lower & upper).
    alpha, beta = read(2).tolist()
    a = read(75, 53)
    b = read(53, 75)
    c0 = read(75, 75)
    c_lo = read(75, 75)
    c_up = read(75, 75)
    full_ref = beta * c0 + alpha * (a @ b)
    yield "GEMMT 75x53", 1e-13, dict(
        lower=relative(c_lo, np.tril(full_ref)),
        upper=relative(c_up, np.triu(full_ref)),
        upper_zero=float(np.max(np.abs(np.triu(c_lo, 1)))),
        lower_zero=float(np.max(np.abs(np.tril(c_up, -1)))),
    )

    # 10. SymEig::eigenvalues_only (1-stage N=64, 2-stage SBR N=520, and 2^-900 / 2^900 scales).
    for label, n in (("1stage 64", 64), ("sbr 520", 520)):
        a = read(n, n)
        ev = read(n)
        yield f"SymEig vals {label}", 1e-12, dict(values=relative(ev, la.eigvalsh(a)))
    a_sym_ext = read(24, 24)
    ev_lo, ev_hi = read(24), read(24)
    ref_sym_ext = la.eigvalsh(a_sym_ext)
    yield "SymEig vals extreme", 1e-12, dict(
        scale_lo=relative(ev_lo, ref_sym_ext * (2.0**-900)),
        scale_hi=relative(ev_hi, ref_sym_ext * (2.0**900)),
    )

    # 11. ThinSvd::singular_values_only (1-stage 64x48, SBR 260x260, QR+SBR 420x260, extreme).
    for label, m, n in (
        ("1stage 64x48", 64, 48),
        ("sbr 260x260", 260, 260),
        ("qr+sbr 420x260", 420, 260),
    ):
        a = read(m, n)
        sv = read(min(m, n))
        yield f"ThinSvd vals {label}", 1e-12, dict(
            values=relative(sv, la.svd(a, compute_uv=False)),
        )
    a_svd_ext = read(24, 20)
    sv_lo, sv_hi = read(20), read(20)
    ref_svd_ext = la.svd(a_svd_ext, compute_uv=False)
    yield "ThinSvd vals extreme", 1e-12, dict(
        scale_lo=relative(sv_lo, ref_svd_ext * (2.0**-900)),
        scale_hi=relative(sv_hi, ref_svd_ext * (2.0**900)),
    )


def wave4_scipy():
    # 1. LowRankWoodbury::factor_low_rank_plus_diag (D + alpha * B^T * B).
    for label, n, r, k_rhs, tol in (
        ("cap 64x12", 64, 12, 5, 1e-12),
        ("qr 80x16 k1e8", 80, 16, 4, 1e-11),
        ("rank_def 48x10", 48, 10, 3, 1e-12),
        ("r_gt_n 6x10", 6, 10, 3, 1e-11),
    ):
        alpha = read(1)[0]
        diag = read(n)
        b = read(r, n)
        rhs = read(n)
        rhs_mat = read(n, k_rhs)
        sol = read(n)
        sol_ip = read(n)
        sol_mat = read(n, k_rhs)
        sol_mat_in = read(n, k_rhs)
        ld = read(1)[0]

        h_dense = np.diag(diag) + alpha * (b.T @ b)
        cf = la.cho_factor(h_dense, lower=True)
        sol_ref = la.cho_solve(cf, rhs)
        sol_mat_ref = la.cho_solve(cf, rhs_mat)
        ld_ref = float(np.linalg.slogdet(h_dense)[1])
        ld_err = abs(ld - ld_ref) / max(1.0, abs(ld_ref))
        yield f"Woodbury aB'B {label}", tol, dict(
            solve=relative(sol, sol_ref),
            solve_ip=relative(sol_ip, sol_ref),
            solve_mat=relative(sol_mat, sol_mat_ref),
            solve_mat_in=relative(sol_mat_in, sol_mat_ref),
            resid=relative(h_dense @ sol, rhs),
            resid_mat=relative(h_dense @ sol_mat, rhs_mat),
            logdet=ld_err,
        )

    # 2. LowRankWoodbury::factor_general (D + U * M * U^T) with det(M) != 1.
    for label, n, r, k_rhs, tol in (
        ("cap 64x10", 64, 10, 4, 1e-12),
        ("qr 80x14 k1e8", 80, 14, 4, 1e-11),
    ):
        diag = read(n)
        u = read(n, r)
        m = read(r, r)
        rhs = read(n)
        rhs_mat = read(n, k_rhs)
        sol = read(n)
        sol_ip = read(n)
        sol_mat = read(n, k_rhs)
        sol_mat_in = read(n, k_rhs)
        ld = read(1)[0]

        h_dense = np.diag(diag) + u @ m @ u.T
        cf = la.cho_factor(h_dense, lower=True)
        sol_ref = la.cho_solve(cf, rhs)
        sol_mat_ref = la.cho_solve(cf, rhs_mat)
        ld_ref = float(np.linalg.slogdet(h_dense)[1])
        ld_err = abs(ld - ld_ref) / max(1.0, abs(ld_ref))
        yield f"Woodbury UMU' {label}", tol, dict(
            solve=relative(sol, sol_ref),
            solve_ip=relative(sol_ip, sol_ref),
            solve_mat=relative(sol_mat, sol_mat_ref),
            solve_mat_in=relative(sol_mat_in, sol_mat_ref),
            resid=relative(h_dense @ sol, rhs),
            resid_mat=relative(h_dense @ sol_mat, rhs_mat),
            logdet=ld_err,
        )

    # 3. WeightedOrthogonalProjector vs dense expanded weighted SVD/QR on [E, X].
    for label, m, nb, k, k_rhs, kappa_x, tol in (
        ("None 72x10", 72, 0, 10, 4, 10.0, 1e-12),
        ("Const 72x10", 72, 1, 10, 4, 50.0, 1e-12),
        ("Part k1e8 96x26", 96, 16, 10, 5, 1e8, 1e-12),
        ("Part rank_def", 80, 12, 10, 3, 25.0, 1e-12),
        ("Part k0 60x10", 60, 10, 0, 4, 1.0, 1e-12),
    ):
        w = read(m)
        if nb > 0:
            e_mat = read(m, nb).reshape(m, nb)
        else:
            e_mat = np.zeros((m, 0))
        if k > 0:
            x_mat = read(m, k).reshape(m, k)
        else:
            x_mat = np.zeros((m, 0))
        y = read(m)
        y_mat = read(m, k_rhs).reshape(m, k_rhs)
        yp = read(m)
        yp_ip = read(m)
        ym = read(m, k_rhs).reshape(m, k_rhs)
        ym_in = read(m, k_rhs).reshape(m, k_rhs)
        ranks = read(4)

        sw = np.sqrt(w)
        e_active = (
            e_mat[:, np.sum(e_mat, axis=0) > 0] if nb > 0 else np.zeros((m, 0))
        )
        ind_rank_ref = int(e_active.shape[1])
        q_e = (
            la.qr(sw[:, None] * e_active, mode="economic")[0]
            if ind_rank_ref > 0
            else np.zeros((m, 0))
        )
        if k > 0:
            xw = sw[:, None] * x_mat
            xw_perp = xw - q_e @ (q_e.T @ xw) if ind_rank_ref > 0 else xw
            xnorms = np.sqrt(np.sum(xw_perp * xw_perp, axis=0))
            xw_keep = xw_perp[:, xnorms > 1e-12 * max(float(np.max(np.abs(xw))), 1e-300)]
            if xw_keep.shape[1] > 0:
                knorms = np.sqrt(np.sum(xw_keep * xw_keep, axis=0))
                u_x, s_x, _ = la.svd(xw_keep / knorms[None, :], full_matrices=False)
                u_x_act = u_x[:, s_x > 1e-11 * s_x[0]]
            else:
                u_x_act = np.zeros((m, 0))
        else:
            u_x_act = np.zeros((m, 0))
        u_act = np.hstack([q_e, u_x_act])
        rank_ref = int(u_act.shape[1])

        sw_y = sw * y
        yp_ref = (sw_y - u_act @ (u_act.T @ sw_y)) / sw
        sw_ym = sw[:, None] * y_mat
        ym_ref = (sw_ym - u_act @ (u_act.T @ sw_ym)) / sw[:, None]

        # On full-rank [E_active, X], also cross-check directly against single-call dense
        # LAPACK Householder QR on raw W^{1/2} [E_active, X].
        dense_qr_err = 0.0
        if rank_ref == ind_rank_ref + k and rank_ref > 0:
            ex_raw = sw[:, None] * np.hstack([e_active, x_mat])
            q_full, _ = la.qr(ex_raw, mode="economic")
            yp_qr = (sw_y - q_full @ (q_full.T @ sw_y)) / sw
            dense_qr_err = relative(la.norm(sw * yp), la.norm(sw * yp_qr))

        # Weighted orthogonality bounds:
        # |sum_{i in b} w_i y_perp_i| <= 1e-12 * (sum_{i in b} w_i) * ||y||_inf
        y_inf = max(float(np.max(np.abs(y))), 1e-300)
        e_orth = 0.0
        for b in range(nb):
            mask = e_mat[:, b] > 0.5
            if np.any(mask):
                sb = float(np.sum(w[mask]))
                bsum = abs(float(np.sum(w[mask] * yp[mask])))
                e_orth = max(e_orth, bsum / (sb * y_inf))
        # |<y_perp, x_j>_W| <= 1e-12 * ||y||_W * ||x_j||_W
        y_wn = float(np.sqrt(np.sum(w * y * y)))
        x_orth = 0.0
        for j in range(k):
            xj = x_mat[:, j]
            x_wn = float(np.sqrt(np.sum(w * xj * xj)))
            if y_wn * x_wn > 0:
                x_orth = max(x_orth, abs(float(np.sum(w * yp * xj))) / (y_wn * x_wn))

        vec_scale = max(kappa_x, 1.0)
        rss_err = relative(la.norm(sw * yp), la.norm(sw * yp_ref))
        rss_mat_err = relative(
            np.sqrt(np.sum((sw[:, None] * ym) ** 2, axis=0)),
            np.sqrt(np.sum((sw[:, None] * ym_ref) ** 2, axis=0)),
        )

        yield f"WOrthProj {label}", tol, dict(
            proj=relative(sw * yp, sw * yp_ref) / vec_scale,
            proj_ip=relative(yp_ip, yp),
            proj_mat=relative(sw[:, None] * ym, sw[:, None] * ym_ref) / vec_scale,
            proj_mat_in=relative(ym_in, ym),
            rss=rss_err / vec_scale,
            rss_mat=rss_mat_err / vec_scale,
            dense_qr=dense_qr_err / vec_scale,
            e_orth=e_orth,
            x_orth=x_orth,
            rank_err=abs(float(ranks[2]) - float(rank_ref))
            + abs(float(ranks[0]) - float(ind_rank_ref))
            + abs(float(ranks[0] + ranks[1] + ranks[3]) - float(m)),
        )


def det_reduce_scipy():
    # Deterministic Tree-16 BLAS-1 reductions and fused f32 -> f64 kernels (Issue #42).
    n = 1029
    x = read(n)
    xf32 = read(n)
    y0 = read(n)
    alpha, s, a, n2, n2_hi, n2_lo, sf32 = read(7).tolist()
    y_axpy = read(n)
    yield "BLAS-1 det_reduce 1029", 1e-13, dict(
        sum=relative(s, float(np.sum(x))),
        asum=relative(a, float(la.blas.dasum(x))),
        nrm2=relative(n2, float(la.blas.dnrm2(x))),
        nrm2_hi=relative(n2_hi, 13e200),
        nrm2_lo=relative(n2_lo, 13e-200),
        sum_f32_to_f64=relative(sf32, float(np.sum(xf32))),
        axpy_f32_to_f64=relative(y_axpy, y0 + alpha * xf32),
    )


def exact_solve(a, b):
    """Exact Gauss-Jordan solve of A x = b over Fraction with residual check."""
    n = len(b)
    if len(a) != n or any(len(row) != n for row in a):
        raise ValueError("exact_solve requires a square matrix matching b")
    work = [[Fraction(v) for v in row] + [Fraction(bi)] for row, bi in zip(a, b, strict=True)]
    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(work[r][i]))
        pivot = work[pivot_row][i]
        if pivot == 0:
            raise ArithmeticError(f"singular matrix in exact_solve at column {i}")
        if pivot_row != i:
            work[i], work[pivot_row] = work[pivot_row], work[i]
        row_i = [v / pivot for v in work[i]]
        work[i] = row_i
        for j in range(n):
            if j != i and work[j][i] != 0:
                factor = work[j][i]
                work[j] = [v - factor * u for v, u in zip(work[j], row_i, strict=True)]
    x = [row[-1] for row in work]
    for i in range(n):
        lhs = sum(Fraction(a[i][j]) * x[j] for j in range(n))
        if lhs != Fraction(b[i]):
            raise ArithmeticError(f"nonzero exact residual at row {i}")
    return x


def fraction_rel_error(actual, expected):
    """Max coordinatewise relative error against exact Fraction values."""
    worst = 0.0
    for got, want in zip(actual, expected, strict=True):
        diff = abs(Fraction(got) - want)
        if want == 0:
            err = float(diff)
        else:
            err = float(diff / abs(want))
        worst = max(worst, err)
    return worst


def v014_exact():
    # 11. Compensated dot and compensated GEMV / GEMV_T vs exact Fraction arithmetic.
    for label, length in (("k60", 8), ("k80", 6)):
        a = read(length).tolist()
        b = read(length).tolist()
        got = read(1).tolist()
        exact = [sum(Fraction(u) * Fraction(v) for u, v in zip(a, b, strict=True))]
        yield f"compensated_dot {label}", 1e-14, dict(
            exact_rel=fraction_rel_error(got, exact),
        )

    alpha, beta = map(Fraction, read(2).tolist())
    a = read(4, 6).tolist()
    x = read(6).tolist()
    y_init = read(4).tolist()
    y_gemv = read(4).tolist()
    a_t = read(6, 4).tolist()
    y_gemv_t = read(4).tolist()
    exact_gemv = [
        beta * Fraction(yi)
        + alpha * sum(Fraction(aij) * Fraction(xj) for aij, xj in zip(row, x, strict=True))
        for row, yi in zip(a, y_init, strict=True)
    ]
    exact_gemv_t = [
        beta * Fraction(y_init[j])
        + alpha * sum(Fraction(a_t[i][j]) * Fraction(x[i]) for i in range(6))
        for j in range(4)
    ]
    yield "compensated_gemv", 1e-14, dict(
        gemv=fraction_rel_error(y_gemv, exact_gemv),
        gemv_t=fraction_rel_error(y_gemv_t, exact_gemv_t),
    )

    # 12. Cholesky & EquilibratedCholesky solve_refined_into vs exact Fraction solve.
    for label in ("Cholesky H10", "EquilChol H10"):
        a = read(10, 10).tolist()
        b = read(10).tolist()
        x_unref = read(10).tolist()
        x_ref = read(10).tolist()
        x_exact = exact_solve(a, b)
        unref_err = fraction_rel_error(x_unref, x_exact)
        ref_err = fraction_rel_error(x_ref, x_exact)
        yield f"refine {label}", 1e-12, dict(
            refined=ref_err,
            improved=float(ref_err > unref_err),
        )


def wave3_exact():
    # Compensated symmetric-lower SYMV vs exact Fraction arithmetic across col/row layouts.
    alpha_s, beta_s = map(Fraction, read(2).tolist())
    sym_full = read(4, 4).tolist()
    x_sym = read(4).tolist()
    y_sym_init = read(4).tolist()
    y_sym_cm = read(4).tolist()
    y_sym_rm = read(4).tolist()
    exact_symv = [
        beta_s * Fraction(yi)
        + alpha_s * sum(Fraction(aij) * Fraction(xj) for aij, xj in zip(row, x_sym, strict=True))
        for row, yi in zip(sym_full, y_sym_init, strict=True)
    ]
    yield "compensated_symv_lower", 1e-14, dict(
        col_major=fraction_rel_error(y_sym_cm, exact_symv),
        row_major=fraction_rel_error(y_sym_rm, exact_symv),
    )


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
    passed, total = report(
        dense,
        spectra,
        matrix_equations,
        structured,
        v014_scipy,
        extended_scipy,
        wave4_scipy,
        det_reduce_scipy,
    )
    nist()
    print("=== Analytic and rational checks ===")
    exact_passed, exact_total = report(analytic, v014_exact, wave3_exact)
    if sys.stdin.buffer.read(1):
        raise ValueError("unexpected trailing fixture data")
    print(f"NumPy/SciPy passed {passed}/{total}")
    print(f"Analytic passed {exact_passed}/{exact_total}")
    return int(total != passed or exact_total != exact_passed)


if __name__ == "__main__":
    sys.exit(main())
