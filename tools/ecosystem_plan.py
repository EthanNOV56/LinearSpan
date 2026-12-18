"""Shared cases for the ecosystem timing driver and the independent TSV reader."""

from dataclasses import dataclass

BLAS = ("dot", "gemv", "gemm", "gram", "weighted", "risk")
SOLVERS = ("cholesky", "solve", "lstsq", "eigh", "svd")
NAMES = {
    "dot": "Dot",
    "gemv": "GEMV",
    "gemm": "GEMM",
    "gram": "Gram XtX",
    "weighted": "Gram XtWX",
    "risk": "Risk diag + scaled BtB",
    "cholesky": "Cholesky",
    "solve": "LU factor+solve",
    "lstsq": "Least squares",
    "eigh": "SymEig",
    "svd": "ThinSvd",
}


@dataclass(frozen=True)
class Case:
    op: str
    rows: int
    cols: int
    threads: int
    inner: int
    samples: int

    @property
    def name(self):
        order = "C" if self.op in ("gemv", "risk") else "F"
        if self.op == "dot":
            return f"Dot n={self.rows}"
        mode = "reuse" if self.op in BLAS else "owned"
        return f"{NAMES[self.op]} {self.rows}x{self.cols} {order} ({mode})"

    @property
    def seed(self):
        # Thread budgets and libraries change independently of the data.
        return 31_000_000 * (1 + (BLAS + SOLVERS).index(self.op)) + 4096 * self.rows + self.cols

    @property
    def rivals(self):
        if self.threads > 1:
            return ("faer", "numpy")
        if self.op in BLAS:
            return ("faer", "ndarray", "nalgebra", "numpy")
        return ("faer", "nalgebra", "numpy")

    def key(self, rival):
        return "7", str(self.threads), self.name, rival


def cases(threads):
    if threads == 1:
        for n, inner in ((4099, 256), (1_000_000, 4)):
            yield Case("dot", n, 1, threads, inner, 9)
        yield Case("gemv", 252, 1000, threads, 20, 9)
    for n, inner in ((8, 512), (32, 128), (128, 12), (256, 4), (512, 1), (1024, 1)):
        if threads == 1 or n >= 128:
            yield Case("gemm", n, n, threads, inner, 9 if n <= 256 else 5)
    for op in ("gram", "weighted"):
        yield Case(op, 50_000, 20, threads, 2, 7)
    yield Case("risk", 252, 1000, threads, 1, 7)
    for op in ("cholesky", "solve", "eigh", "svd"):
        for n in (32, 128, 256, 512, 1024):
            if threads == 1 or n >= 128:
                fast = op in ("cholesky", "solve")
                inner = (32 if fast else 4) if n == 32 else (4 if fast and n == 128 else 1)
                yield Case(op, n, n, threads, inner, 7 if n <= 128 else 5 if n <= 512 else 3)
    for m, n, inner in ((20, 5, 256), (32, 16, 64), (50_000, 20, 1)):
        if threads == 1 or m > 32:
            yield Case("lstsq", m, n, threads, inner, 7)


def manifest():
    return {case.key(rival): ("paired", "required")
            for t in (1, 4) for case in cases(t) for rival in case.rivals}


def sample_plans():
    return {case.key(rival): (2, case.inner, case.samples)
            for t in (1, 4) for case in cases(t) for rival in case.rivals}
