"""Run with the same Python environment as linearspan-bench --scipy."""

from fractions import Fraction
from importlib.util import find_spec
import io
from pathlib import Path
import struct
import sys
import unittest

if find_spec("numpy") is None or find_spec("scipy") is None:
    raise unittest.SkipTest("requires the --scipy oracle environment")

import numpy as np
from scipy import linalg as la
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

_ORACLES_DIR = str(Path(__file__).resolve().parents[1] / "oracles")
if _ORACLES_DIR not in sys.path:
    sys.path.insert(0, _ORACLES_DIR)

import scipy_oracles as oracle


class _FakeStdin:
    def __init__(self, payload: bytes):
        self.buffer = io.BytesIO(payload)


def _pack_vec(buf: bytearray, values) -> None:
    arr = np.asarray(values, dtype="<f8").ravel()
    buf.extend(struct.pack("<QQ", arr.size, 1))
    buf.extend(arr.tobytes())


def _pack_mat(buf: bytearray, values) -> None:
    arr = np.ascontiguousarray(values, dtype="<f8")
    if arr.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {arr.shape}")
    buf.extend(struct.pack("<QQ", arr.shape[0], arr.shape[1]))
    buf.extend(arr.tobytes())


def _run_suite_with_payload(suite, payload: bytes):
    saved = sys.stdin
    fake = _FakeStdin(payload)
    sys.stdin = fake
    try:
        results = list(suite())
        trailing = fake.buffer.read(1)
    finally:
        sys.stdin = saved
    return results, trailing


class FilipTests(unittest.TestCase):
    def test_coefficient_tolerance_uses_every_coordinate_and_exact_boundary(self):
        step = Fraction(1, 10**12)
        reference = [0, -1, Fraction(1, 1000)]
        oracle.require_digits("fit", [0, -1-step, (1-step)/1000], reference, 12)
        with self.assertRaisesRegex(ArithmeticError, "coefficient 2"):
            oracle.require_digits("fit", [0, -1, (1+step+step**2)/1000], reference, 12)
        with self.assertRaisesRegex(ArithmeticError, "coefficient 0"):
            oracle.require_digits("fit", [step, *reference[1:]], reference, 12)
        with self.assertRaises(ValueError):
            oracle.require_digits("fit", reference[:-1], reference, 12)

    def test_exact_fit_with_nonzero_residual(self):
        # [1, -2, 1] is orthogonal to both columns.
        x = [[Fraction(1), Fraction(i)] for i in range(3)]
        y = [Fraction(i, 3) + e for i, e in enumerate([1, -2, 1])]
        self.assertEqual(oracle.exact_fit(x, y), [0, Fraction(1, 3)])
        with self.assertRaises(ArithmeticError):
            oracle.exact_fit([x[0]] * 3, y)

    def test_centered_polynomial_identity(self):
        mean, sd = Fraction(-11, 2), Fraction(7, 4)
        beta = [Fraction(1, j + 1) for j in range(11)]
        raw = oracle.uncenter(beta, mean, sd)
        for x in range(-10, 1):
            z = (x - mean) / sd
            self.assertEqual(
                sum(c * x**j for j, c in enumerate(raw)),
                sum(c * z**j for j, c in enumerate(beta)),
            )
        with self.assertRaises(ValueError):
            oracle.uncenter(beta, mean, 0)

    def test_lre_uses_exact_differences(self):
        ref = [Fraction(1), Fraction(-3)]
        beta = [1 + Fraction(1, 10**20), -3 + Fraction(3, 10**18)]
        self.assertEqual(oracle.min_lre(beta, ref), 18)
        self.assertEqual(oracle.min_lre(ref, ref), float("inf"))


class V014OracleTests(unittest.TestCase):
    def test_exact_solve_and_fraction_rel_error(self):
        # Exact integer-scaled 5x5 Hilbert matrix: lcm(1..9) = 2520.
        scale = 2520.0
        a = [[scale / (i + j + 1) for j in range(5)] for i in range(5)]
        truth = [1.0, -2.0, 0.5, 3.0, -1.5]
        b = [sum(a[i][j] * truth[j] for j in range(5)) for i in range(5)]
        sol = oracle.exact_solve(a, b)
        self.assertEqual(sol, [Fraction(v) for v in truth])
        self.assertEqual(oracle.fraction_rel_error(truth, sol), 0.0)
        self.assertEqual(oracle.fraction_rel_error([0.0], [Fraction(0)]), 0.0)
        self.assertGreater(oracle.fraction_rel_error([1e-12], [Fraction(0)]), 0.0)

        with self.assertRaises(ArithmeticError):
            oracle.exact_solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            oracle.exact_solve([[1.0, 2.0]], [1.0])

    def test_v014_scipy_payload_protocol_and_checks(self):
        rng = np.random.default_rng(2026)
        buf = bytearray()

        # 1. UnpivotedQr (tall, square, wide, rank_def).
        for m, n, rank_def in ((48, 20, False), (32, 32, False), (18, 30, False), (30, 12, True)):
            a = rng.standard_normal((m, n))
            if rank_def:
                a[:, 10] = a[:, 0] + 2.0 * a[:, 1]
                a[:, 11] = -0.5 * a[:, 3]
            rhs = rng.standard_normal((m, 5))
            q_full, r_full = la.qr(a, mode="full", pivoting=False)
            k = min(m, n)
            s0 = k // 2
            r = np.triu(r_full[:k, :])
            _pack_mat(buf, a)
            _pack_mat(buf, rhs)
            _pack_mat(buf, r)
            _pack_mat(buf, q_full)
            _pack_mat(buf, q_full[:, s0:m])
            _pack_mat(buf, q_full @ rhs)
            _pack_mat(buf, q_full.T @ rhs)

        # 2. Packed lower Cholesky + trsv.
        for n in (1, 2, 17, 64):
            g = rng.standard_normal((n, n))
            a = g.T @ g + (n + 2.0) * np.eye(n)
            b = rng.standard_normal(n)
            l_mat = la.cholesky(a, lower=True)
            packed = l_mat[np.tril_indices(n)]
            y = la.solve_triangular(l_mat, b, lower=True)
            x = la.solve_triangular(l_mat, y, lower=True, trans="T")
            _pack_mat(buf, a)
            _pack_vec(buf, b)
            _pack_vec(buf, packed)
            _pack_vec(buf, y)
            _pack_vec(buf, x)

        # 3. Toeplitz Levinson & Durbin.
        well_col = np.array([0.7**k for k in range(32)], dtype=float)
        ill_col = np.array(
            [np.exp(-0.08 * k * k) + (1e-7 if k == 0 else 0.0) for k in range(24)],
            dtype=float,
        )
        for first_col in (well_col, ill_col):
            n = len(first_col)
            rhs = rng.standard_normal(n)
            x = la.solve_toeplitz(first_col, rhs)
            # Compute exact Levinson-Durbin reflection coefficients for synthetic fixture.
            p = n - 1
            y_d = np.zeros(p)
            refl = np.zeros(p)
            e = first_col[0]
            for m in range(1, p + 1):
                alpha = first_col[m] - np.dot(first_col[1:m], y_d[m - 2::-1]) if m > 1 else first_col[1]
                km = alpha / e
                refl[m - 1] = km
                if m > 1:
                    y_d[:m - 1] = y_d[:m - 1] - km * y_d[m - 2::-1]
                y_d[m - 1] = km
                e *= 1.0 - km * km
            _pack_vec(buf, first_col)
            _pack_vec(buf, rhs)
            _pack_vec(buf, x)
            _pack_vec(buf, x)
            _pack_vec(buf, y_d)
            _pack_vec(buf, refl)
            _pack_vec(buf, [e])

        # 4. LowRankPlusDiag.
        for alpha, k, n, d_val in ((1.75, 8, 36, None), (-0.5, 6, 24, 12.0)):
            b = rng.standard_normal((k, n))
            d = np.full(n, d_val) if d_val is not None else 1.5 + 0.1 * np.arange(n)
            v = rng.standard_normal(n)
            mv = (alpha * (b.T @ b) + np.diag(d)) @ v
            qf = float(v @ mv)
            _pack_vec(buf, [alpha])
            _pack_mat(buf, b)
            _pack_vec(buf, d)
            _pack_vec(buf, v)
            _pack_vec(buf, mv)
            _pack_vec(buf, [qf])

        # 5. TRMM lower.
        m, n = 72, 28
        l1 = np.tril(rng.standard_normal((m, m))) + 2.0 * np.eye(m)
        l2 = np.tril(rng.standard_normal((m, m))) + 2.0 * np.eye(m)
        z_left = rng.standard_normal((m, n))
        z_right = rng.standard_normal((n, m))
        out_left = l1 @ z_left
        out_right = z_right @ l1.T
        out_ll = np.tril(l1 @ l2)
        for mat in (l1, l2, z_left, z_right, out_left, out_left, out_right, out_right, out_ll, out_ll):
            _pack_mat(buf, mat)

        # 6. Cholesky::row_quad_form_inv_into.
        m, n = 200, 32
        g = rng.standard_normal((n, n))
        m_spd = g.T @ g + (n + 2.0) * np.eye(n)
        x = rng.standard_normal((m, n))
        m_inv = la.cho_solve(la.cho_factor(m_spd), np.eye(n))
        diag = np.einsum("ij,jk,ik->i", x, m_inv, x)
        _pack_mat(buf, m_spd)
        _pack_mat(buf, x)
        _pack_vec(buf, diag)

        # 7. Matrix-free CG-Op.
        n = 100
        a_dense = 4.05 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        rhs = rng.standard_normal(n)
        x_cg = spsolve(csc_matrix(a_dense), rhs)
        _pack_vec(buf, a_dense.ravel())
        _pack_vec(buf, rhs)
        _pack_vec(buf, x_cg)
        _pack_vec(buf, x_cg)

        # 8. SymEig::nearest_psd_with_rel_floor.
        n = 32
        s = rng.standard_normal((n, n))
        indef = 0.5 * (s + s.T)
        spd = s.T @ s + (n + 2.0) * np.eye(n)
        for a, abs_f, rel_f in ((indef, 1e-6, 1e-3), (spd, 1e-6, 0.25), (spd, 1e-6, 0.0)):
            w, q = la.eigh(a)
            tau = max(abs_f, rel_f * max(float(w[-1]), 0.0))
            proj = (q * np.maximum(w, tau)) @ q.T
            proj = 0.5 * (proj + proj.T)
            _pack_mat(buf, a)
            _pack_vec(buf, [abs_f, rel_f])
            _pack_mat(buf, proj)

        # 9. WeightedMgsBasis::build_full_rank.
        m, k = 48, 12
        for w in (0.1 + (np.arange(m) % 7) * 0.5, 2.0 ** (-12 + 2 * (np.arange(m) % 13))):
            x = rng.standard_normal((m, k))
            y = rng.standard_normal(m)
            sw = np.sqrt(w)
            q_ref, _ = la.qr(sw[:, None] * x, mode="economic")
            q = q_ref / sw[:, None]
            resid = y - q @ (q.T @ (w * y))
            _pack_mat(buf, x)
            _pack_vec(buf, w)
            _pack_vec(buf, y)
            _pack_mat(buf, q)
            _pack_vec(buf, resid)

        # 10. ColPivQr OLS inference helpers (full-rank and rank-deficient).
        m, p, nc = 48, 12, 4
        x = rng.standard_normal((m, p))
        left = rng.standard_normal(p)
        right = rng.standard_normal(p)
        contrasts = rng.standard_normal((p, nc))
        q_ref, r_ref = la.qr(x, mode="economic")
        r_inv = la.solve_triangular(r_ref, np.eye(p), lower=False)
        xtx_inv = r_inv @ r_inv.T
        xtx_inv = 0.5 * (xtx_inv + xtx_inv.T)
        _pack_mat(buf, x)
        _pack_vec(buf, left)
        _pack_vec(buf, right)
        _pack_mat(buf, contrasts)
        _pack_mat(buf, xtx_inv)
        _pack_vec(buf, np.sum(q_ref**2, axis=1))
        _pack_vec(buf, [float(left @ (xtx_inv @ right))])
        _pack_vec(buf, x @ (xtx_inv @ left))
        _pack_mat(buf, x @ (xtx_inv @ contrasts))

        m, p = 40, 10
        x_rd = rng.standard_normal((m, p))
        x_rd[:, 8] = 2.0 * x_rd[:, 0] - x_rd[:, 1]
        x_rd[:, 9] = x_rd[:, 2] + 0.5 * x_rd[:, 3]
        q_rd, r_rd = la.qr(x_rd[:, :8], mode="economic")
        r8_inv = la.solve_triangular(r_rd, np.eye(8), lower=False)
        g_rd = np.zeros((p, p))
        g_rd[:8, :8] = r8_inv @ r8_inv.T
        g_rd = 0.5 * (g_rd + g_rd.T)
        _pack_mat(buf, x_rd)
        _pack_mat(buf, g_rd)
        _pack_vec(buf, np.sum(q_rd**2, axis=1))

        results, trailing = _run_suite_with_payload(oracle.v014_scipy, bytes(buf))
        self.assertEqual(trailing, b"")
        self.assertEqual(len(results), 23)
        for name, tol, errors in results:
            for key, err in errors.items():
                self.assertLessEqual(err, tol, f"{name}: {key}={err:.3e} > {tol:.3e}")

    def test_v014_exact_payload_protocol_and_checks(self):
        buf = bytearray()

        # 11. Compensated dot and GEMV / GEMV_T.
        a1 = [2.0**60, 1.25, -(2.0**60), 2.0**58, -(2.0**58), 0.375, 2.0**-10, -(2.0**-12)]
        b1 = [1.0, 1.5, 1.0, 1.25, 1.25, -2.0, 1.0, 2.0]
        d1 = float(sum(Fraction(u) * Fraction(v) for u, v in zip(a1, b1, strict=True)))
        a2 = [2.0**80, 1.0, -(2.0**80), 2.0**40, 0.25, -(2.0**40)]
        b2 = [1.0, 3.0, 1.0, 1.0, 4.0, 1.0]
        d2 = float(sum(Fraction(u) * Fraction(v) for u, v in zip(a2, b2, strict=True)))
        for vec in (a1, b1, [d1], a2, b2, [d2]):
            _pack_vec(buf, vec)

        alpha, beta = 1.0, -1.0
        a = np.array([
            [2.0**60, 1.0, -(2.0**60), 2.0**40, 0.5, -(2.0**40)],
            [2.0**80, 0.0, 0.0, 0.0, 2.5, 0.0],
            [2.0**55, -(2.0**55), 2.0**-20, 1.0, -1.0, 3.25],
            [-(2.0**70), 2.0**70, 0.125, -0.25, 0.5, 1.0],
        ])
        x = [1.0] * 6
        y_init = [0.25, 2.0**80, 0.0, 0.375]
        y_exact = [
            float(
                Fraction(beta) * Fraction(yi)
                + Fraction(alpha)
                * sum(Fraction(aij) * Fraction(xj) for aij, xj in zip(row, x, strict=True))
            )
            for row, yi in zip(a.tolist(), y_init, strict=True)
        ]
        _pack_vec(buf, [alpha, beta])
        _pack_mat(buf, a)
        _pack_vec(buf, x)
        _pack_vec(buf, y_init)
        _pack_vec(buf, y_exact)
        _pack_mat(buf, a.T)
        _pack_vec(buf, y_exact)

        # 12. Cholesky & EquilibratedCholesky refinement on H_10.
        scale = 232_792_560.0
        a_h = np.array([[scale / (i + j + 1) for j in range(10)] for i in range(10)])
        x_true = np.array([1.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 0.5, -0.5, 1.0])
        b_h = a_h @ x_true
        _pack_mat(buf, a_h)
        _pack_vec(buf, b_h)
        _pack_vec(buf, x_true + 1e-6)
        _pack_vec(buf, x_true)

        exps = [-20, -16, -12, -8, -4, 0, 4, 8, 12, 16]
        d_scale = np.array([2.0**e for e in exps])
        a_eq = (d_scale[:, None] * a_h) * d_scale[None, :]
        b_eq = d_scale * b_h
        x_eq_true = x_true / d_scale
        _pack_mat(buf, a_eq)
        _pack_vec(buf, b_eq)
        _pack_vec(buf, x_eq_true * (1.0 + 1e-6))
        _pack_vec(buf, x_eq_true)

        results, trailing = _run_suite_with_payload(oracle.v014_exact, bytes(buf))
        self.assertEqual(trailing, b"")
        self.assertEqual(len(results), 5)
        for name, tol, errors in results:
            for key, err in errors.items():
                self.assertLessEqual(err, tol, f"{name}: {key}={err:.3e} > {tol:.3e}")

    def test_det_reduce_scipy_payload_protocol_and_checks(self):
        rng = np.random.default_rng(42)
        n = 1029
        x = rng.standard_normal(n)
        xf32 = x.astype(np.float32).astype(np.float64)
        y0 = rng.standard_normal(n)
        alpha = -1.75
        buf = bytearray()
        _pack_vec(buf, x)
        _pack_vec(buf, xf32)
        _pack_vec(buf, y0)
        _pack_vec(
            buf,
            [
                alpha,
                float(np.sum(x)),
                float(la.blas.dasum(x)),
                float(la.blas.dnrm2(x)),
                13e200,
                13e-200,
                float(np.sum(xf32)),
            ],
        )
        _pack_vec(buf, y0 + alpha * xf32)

        results, trailing = _run_suite_with_payload(oracle.det_reduce_scipy, bytes(buf))
        self.assertEqual(trailing, b"")
        self.assertEqual(len(results), 1)
        for name, tol, errors in results:
            for key, err in errors.items():
                self.assertLessEqual(err, tol, f"{name}: {key}={err:.3e} > {tol:.3e}")
