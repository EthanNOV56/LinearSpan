"""Shared cases for the ecosystem timing driver and the independent TSV reader."""

from dataclasses import dataclass, replace

BLAS = ("dot", "gemv", "gemm", "gram", "weighted", "syrk_diag")
SOLVERS = ("cholesky", "solve", "lstsq", "eigh", "svd")
# Freeze the seeds of the original random designs when adding new operations.
SEED_ORDER = BLAS + SOLVERS + (
    "norm", "cholrhs", "cholinverse",
    "hp", "hpreuse", "griddirect", "gridcg", "lyapunov",
    "gensymeig", "schur", "toeplitz", "durbin", "sylvester",
    "nearest_psd", "sqrt_psd", "spmv_csr", "spmm_csr", "gridcg_op",
)
BLAS += ("norm",)
PREPARED = ("cholrhs", "cholinverse")
PITCHED = ("skiprows", "skipcols")
NAMES = {
    "norm": "L2 norm",
    "cholrhs": "Cholesky solve 5 RHS",
    "cholinverse": "Cholesky inverse",
    "dot": "Dot",
    "gemv": "GEMV",
    "gemm": "GEMM",
    "gram": "Gram XtX",
    "weighted": "Gram XtWX",
    "syrk_diag": "SYRK diag + scaled BtB",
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
    variant: str = ""
    drivers: tuple[str, ...] = ()

    @property
    def wire_op(self):
        if self.variant in PITCHED or self.variant == "packed":
            return self.variant
        return self.op

    @property
    def name(self):
        if self.op in ("hp", "hpreuse"):
            stage = "factor+solve" if self.op == "hp" else "reused solve"
            return f"Banded SPD {stage} n={self.rows} b=2"
        if self.op in ("griddirect", "gridcg"):
            method = "direct SPD" if self.op == "griddirect" else "Jacobi-CG"
            return f"Grid {self.rows}x{self.rows} {method} (owned)"
        if self.op == "gridcg_op":
            return f"Grid {self.rows}x{self.rows} matrix-free Jacobi-CG (reuse)"
        if self.op == "spmv_csr":
            return f"Grid {self.rows}x{self.rows} spmv_csr (reuse)"
        if self.op == "spmm_csr":
            return f"Grid {self.rows}x{self.rows} spmm_csr K={self.cols} (reuse)"
        if self.op == "lyapunov":
            return f"Discrete Lyapunov nilpotent n={self.rows} F (owned)"
        if self.op == "sylvester":
            return f"Discrete Sylvester n={self.rows} F (owned)"
        if self.op == "gensymeig":
            return f"GenSymEig {self.rows}x{self.cols} F (owned)"
        if self.op == "schur":
            return f"RealSchur {self.rows}x{self.cols} F (owned)"
        if self.op == "toeplitz":
            return f"Symmetric Toeplitz solve n={self.rows} (reuse)"
        if self.op == "durbin":
            return f"Durbin Toeplitz n={self.rows} (reuse)"
        if self.op == "nearest_psd":
            return f"SymEig nearest_psd {self.rows}x{self.cols} F (owned)"
        if self.op == "sqrt_psd":
            return f"SymEig sqrt_psd {self.rows}x{self.cols} F (owned)"
        order = "C" if self.op in ("gemv", "syrk_diag") else "F"
        if self.op == "dot":
            return f"Dot n={self.rows}"
        if self.op == "norm":
            return f"L2 norm n={self.rows} ({self.variant})"
        if self.variant in PITCHED or self.variant == "packed":
            order = "C"
        mode = "reuse" if self.op in BLAS else "owned"
        if self.op in PREPARED:
            mode = "reused factor"
        suffix = f" [{self.variant}]" if self.variant else ""
        return f"{NAMES[self.op]} {self.rows}x{self.cols} {order} ({mode}){suffix}"

    @property
    def seed(self):
        # Thread budgets and libraries change independently of the data.
        op = {
            "hpreuse": "hp",
            "gridcg": "griddirect",
            "gridcg_op": "griddirect",
        }.get(self.op, self.op)
        return 31_000_000 * (1 + SEED_ORDER.index(op)) + 4096 * self.rows + self.cols

    @property
    def rivals(self):
        if self.drivers:
            return self.drivers
        if self.threads > 1:
            return ("faer", "numpy")
        if self.op in PREPARED:
            # Native solves and inverses from a retained Cholesky factor.
            return ("faer", "nalgebra")
        if self.variant == "skipcols":
            # No safe constructor for this stride pair in the pinned faer.
            return ("ndarray", "nalgebra", "numpy")
        if self.op in BLAS:
            return ("faer", "ndarray", "nalgebra", "numpy")
        return ("faer", "nalgebra", "numpy")

    def key(self, rival):
        regime = {"ndarray-linalg": "9", "eigen": "10", "cholmod": "10"}.get(rival)
        return regime or ("8" if rival.startswith("scipy-") else "7"), str(self.threads), self.name, rival


# Timed counts are even. Each side starts half the alternating rounds,
# or receives two independent process blocks of exactly equal length.
def regressions():
    """Time mathematical properties from upstream-regressions.md, rebuilt independently."""
    for m, scale, inner in ((17, "tiny pairs", 512), (4099, "large pairs", 64)):
        yield Case("norm", m, 1, 1, inner, 10, scale)
    for layout in ("packed", "skiprows", "skipcols"):
        yield Case("gram", 4099, 17, 1, 4, 8, layout)
    yield Case("cholrhs", 35, 35, 1, 64, 8, "2I+11T")
    yield Case("cholinverse", 35, 35, 1, 16, 8, "2I+11T")
    for m, n in ((27, 6), (6, 27)):
        yield Case("svd", m, n, 1, 16, 8, "rank-one")
    for lost in (0, 1, 2):
        yield Case("svd", 32, 9, 1, 16, 8, f"Walsh loss {lost}")
    yield Case("eigh", 32, 32, 1, 16, 8, "cutoff")


def cases(threads):
    if threads == 1:
        for n, inner in ((4099, 256), (1_000_000, 4)):
            yield Case("dot", n, 1, threads, inner, 10)
        yield Case("gemv", 252, 1000, threads, 20, 10)
    for n, inner in ((8, 512), (32, 128), (128, 12), (256, 4), (512, 1), (1024, 1)):
        if threads == 1 or n >= 128:
            yield Case("gemm", n, n, threads, inner, 10 if n <= 256 else 6)
    for op in ("gram", "weighted"):
        yield Case(op, 50_000, 20, threads, 2, 8)
    yield Case("syrk_diag", 252, 1000, threads, 1, 8)
    for op in ("cholesky", "solve", "eigh", "svd"):
        for n in (32, 128, 256, 512, 1024):
            if threads == 1 or n >= 128:
                fast = op in ("cholesky", "solve")
                inner = (32 if fast else 4) if n == 32 else (4 if fast and n == 128 else 1)
                yield Case(op, n, n, threads, inner, 8 if n <= 128 else 6 if n <= 512 else 4)
    for m, n, inner in ((20, 5, 256), (32, 16, 64), (50_000, 20, 1)):
        if threads == 1 or m > 32:
            yield Case("lstsq", m, n, threads, inner, 8)
    if threads == 1:
        yield from regressions()


def scipy_cases(threads):
    """Specialist comparisons, including driver choices within LAPACK."""
    for n in (128, 512):
        samples = 8 if n == 128 else 6
        yield Case("cholesky", n, n, threads, 4 if n == 128 else 1, samples,
                   drivers=("scipy-potrf",))
        yield Case("eigh", n, n, threads, 1, samples, drivers=("scipy-evr", "scipy-evd"))
        yield Case("svd", n, n, threads, 1, samples, drivers=("scipy-gesdd", "scipy-gesvd"))
    yield Case("lstsq", 50_000, 20, threads, 1, 8, drivers=("scipy-gelsy", "scipy-gelsd"))
    if threads == 1:
        yield Case("cholrhs", 35, 35, 1, 64, 8, "2I+11T", ("scipy-potrs",))
        yield Case("hp", 100_000, 3, 1, 1, 8, drivers=("scipy-pbtrf-pbtrs",))
        yield Case("hpreuse", 100_000, 3, 1, 1, 8, drivers=("scipy-pbtrs",))
        yield Case("griddirect", 50, 1, 1, 1, 8, drivers=("scipy-SuperLU",))
        yield Case("gridcg", 50, 1, 1, 1, 8, drivers=("scipy-cg",))
        yield Case("gridcg_op", 50, 1, 1, 1, 8, drivers=("scipy-cg",))
        yield Case("lyapunov", 32, 32, 1, 4, 8, drivers=("scipy-bilinear",))
        for n, inner, samples in ((32, 4, 8), (64, 2, 6)):
            yield Case("sylvester", n, n, 1, inner, samples, drivers=("scipy-sylvester",))
        for n, samples in ((128, 6), (256, 4)):
            yield Case("gensymeig", n, n, 1, 1, samples, drivers=("scipy-eigh-gen",))
        for n, samples in ((64, 6), (256, 4)):
            yield Case("schur", n, n, 1, 1, samples, drivers=("scipy-schur",))
            yield Case("nearest_psd", n, n, 1, 1, samples, drivers=("scipy-eigh-psd",))
            yield Case("sqrt_psd", n, n, 1, 1, samples, drivers=("scipy-eigh-sqrt",))
        for n, inner, samples in ((100, 8, 8), (300, 2, 6), (1000, 1, 4)):
            yield Case("toeplitz", n, 1, 1, inner, samples, drivers=("scipy-toeplitz",))
            yield Case("durbin", n, 1, 1, inner, samples, drivers=("scipy-toeplitz-durbin",))
        for side, inner_mv, samples_mv, inner_mm, samples_mm in (
            (50, 64, 10, 16, 8),
            (100, 16, 8, 4, 6),
        ):
            yield Case("spmv_csr", side, 1, 1, inner_mv, samples_mv, drivers=("scipy-spmv",))
            yield Case("spmm_csr", side, 16, 1, inner_mm, samples_mm, drivers=("scipy-spmm",))


def solver_cases(threads, engine):
    # Reuse the exact inputs, sample counts and layouts of the main catalog.
    for case in cases(threads):
        if case.op in SOLVERS and (case.rows in (128, 512, 50_000)
                                   or case.variant in ("rank-one", "cutoff")):
            yield replace(case, drivers=(engine,))


def ndarray_linalg_cases(threads):
    yield from solver_cases(threads, "ndarray-linalg")


def eigen_cases(threads):
    yield from solver_cases(threads, "eigen")
    for case in cases(threads):
        if (case.op == "gemm" and case.rows in (128, 512)) or (
            case.op == "gram" and not case.variant
        ) or case.op == "syrk_diag":
            yield replace(case, drivers=("eigen",))
    if threads == 1:
        for case in scipy_cases(1):
            if case.op == "griddirect":
                yield replace(case, drivers=("eigen", "cholmod"))
            elif case.op in ("gridcg", "gensymeig", "schur"):
                yield replace(case, drivers=("eigen",))


SCHEDULES = {"ecosystem": cases, "scipy": scipy_cases,
             "ndarray-linalg": ndarray_linalg_cases, "eigen": eigen_cases}


def manifest(schedule=cases):
    return {case.key(rival): ("paired", "required")
            for t in (1, 4) for case in schedule(t) for rival in case.rivals}


def sample_plans():
    return {case.key(rival): (2, case.inner, case.samples)
            for schedule in SCHEDULES.values() for t in (1, 4)
            for case in schedule(t) for rival in case.rivals}
