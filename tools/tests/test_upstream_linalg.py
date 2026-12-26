"""Offline fixtures for the static inventory. No upstream packages required."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import upstream_linalg as index


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "oss"
        self.out = Path(temp.name) / "report"

    def source(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_tokens_and_macro_templates(self):
        path = self.source("items.rs", r"""
/* /* */ #[test] fn ghost() { panic!() } */
mod inside {
    const MSG: &str = br##" "##;
    macro_rules! makers {
        ($id:ident) => {
            proptest! {
                #[test]
                fn $id(val in 1..3) { check(val, "}", ']', r#"/*"#); }
                fn helper() { unreachable!() }
            }
        }
    }
    makers!(a);
    makers!(b);
    quickcheck! { fn implicit(v: i32) -> bool { v == v } }
    // #[test] fn commented() { panic!() }
    #[test] fn empty() {}
    #[test] fn typed(_t: Thing) {}
}
""")
        tests = list(index.rust_tests(path))
        self.assertEqual([t["name"] for t in tests], ["$id", "implicit", "typed"])
        first = tests[0]
        self.assertEqual((first["line"], first["suite"], first["kind"], first["macro"]),
                         (9, "inside", "proptest", "makers"))

    def test_rust_identity(self):
        path = self.source("items.rs", """
#[test] fn a() { check("x"); }
#[test] pub(crate) fn b() { /* some text */ check ( "x" ); }
#[test] #[should_panic] fn c() { check("x"); }
#[test] fn d() { check("y"); }
#[test_case(2)] fn e() { check("x"); }
#[test_case(3)] fn f() { check("x"); }
#[suite::test] async fn g() { check("x"); }
""")
        keys = [t["sha256"] for t in index.rust_tests(path)]
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(len(set(keys)), 6)

    def test_pasted_test_names_count_once_per_body(self):
        path = self.source("templates.rs", """
macro_rules! check_svd {
    ($t:ty) => { paste::item! {
        #[test] fn [<svd_ $t>]() { solve::<$t>(); }
        #[test] fn [<svd_ $t _t>]() { solve_transposed::<$t>(); }
    } };
}
check_svd!(f32);
check_svd!(f64);
""")
        tests = list(index.rust_tests(path))
        self.assertEqual([t["name"] for t in tests], ["[<svd_$t>]", "[<svd_$t_t>]"])
        self.assertEqual({t["macro"] for t in tests}, {"check_svd"})
        self.assertEqual(len({t["sha256"] for t in tests}), 2)

    def test_python_templates(self):
        path = self.source("items.py", '''
raise RuntimeError("must never execute")
@lib.fixture(scope="module")
def test_data(): return 1
def test_skip(): ...
def helper():
    def test_local(): assert False
def test_a(x):
    """doc"""
    assert x
def test_b(x): assert x
@marks.parametrize("x", [2])
def test_c(x): assert x
@marks.parametrize("x", [3])
def test_d(x): assert x
@marks.slow
class Base:
    def test_e(x): assert x
    async def testF(x): assert x
''')
        tests = list(index.python_tests(path))
        self.assertEqual([t["name"] for t in tests],
                         ["test_a", "test_b", "test_c", "test_d", "test_e", "testF"])
        self.assertEqual(tests[-1]["suite"], "Base")
        self.assertEqual([t["macro"] for t in tests],
                         ["", "", "parametrize", "parametrize", "", ""])
        self.assertEqual(tests[0]["sha256"], tests[1]["sha256"])
        self.assertEqual(len({t["sha256"] for t in tests}), 5)

    def test_invalid_inputs(self):
        for text in ("/* broken", 'r##"open"#', '"open', "#[test] fn f() {]",
                     "#[test] fn f() {", "#[test] fn f();", "#[test] fn f<T>() {}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(index.rust_tests(self.source("broken.rs", text)))
        with self.assertRaises(SyntaxError):
            list(index.python_tests(self.source("broken.py", "def test_failed(")))
        with self.assertRaises(FileNotFoundError):
            index.write_inventory(self.root, self.out)
        self.assertFalse(self.out.exists())

    def make_repos(self):
        for i, repo in enumerate(index.REPOS):
            self.source(f"{repo}/.git/HEAD", str(i) * 40)
            if repo in ("numpy", "scipy"):
                self.source(f"{repo}/{repo}/linalg/test_math.py",
                            f"def test_ok(): assert answer() == {i}\n")
            elif repo == "ndarray-linalg":
                for k, folder in enumerate(("ndarray-linalg/src", "ndarray-linalg/tests", "lax/src")):
                    self.source(f"{repo}/{folder}/math.rs", f"#[test] fn check() {{ run({i},{k}); }}")
                for folder in ("target/linalg", "ndarray-linalg/benches", "ndarray-linalg/examples"):
                    self.source(f"{repo}/{folder}/ignore.rs", "broken(")
            else:
                self.source(f"{repo}/linalg/math.rs", f"#[test] fn check() {{ run({i}); }}")
        self.source("scipy/.git/HEAD", "ref: refs/heads/main")
        self.source("scipy/.git/packed-refs", "4" * 40 + " refs/heads/main\n")
        self.source("scipy/scipy/linalg/tests/_cython_examples/test_ignore.py", "broken(")
        self.source("numpy/numpy/not_linalg/test_ignore.py", "broken(")
        self.source("numpy/numpy/sparse/linalg/math_test.py", "def test_copy(): assert answer() == 3")

    def test_output_and_duplicates(self):
        self.make_repos()
        with self.assertRaises(ValueError):
            index.write_inventory(self.root, self.root / "numpy")
        report = json.loads(index.write_inventory(self.root, self.out))
        self.assertEqual(report["total"], dict(raw=9, unique=8, files=9))
        self.assertEqual(report["linalg"]["ndarray-linalg"], dict(raw=3, unique=3, files=3))
        self.assertEqual(report["revisions"]["scipy"], "4" * 40)
        before = {p: p.read_bytes() for p in self.out.iterdir()}
        index.write_inventory(self.root, self.out)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertNotIn(str(self.root).encode(), data)
        for name, count in [("all", 2), ("unique", 1)]:
            with (self.out / f"{name}.csv").open() as stream:
                group = [r for r in csv.DictReader(stream) if r["group_size"] == "2"]
            self.assertEqual(len(group), count)
            self.assertEqual({r["representative"] for r in group}, {"numpy/numpy/linalg/test_math.py:1"})
        self.source("ndarray/linalg/math.rs", "/*")
        with self.assertRaisesRegex(ValueError, "ndarray/linalg/math.rs"):
            index.write_inventory(self.root, self.out)
        self.assertEqual((self.out / "all.csv").read_bytes(), before[self.out / "all.csv"])

    def test_extended_scope_allowlists_vs_narrow_linalg_scope(self):
        self.make_repos()
        # Non-linalg high-value suites captured in extended scope, ignored in linalg scope.
        extended_rust = [
            "faer-rs/faer/src/operator/cg.rs",
            "faer-rs/faer/src/sparse/ops.rs",
            "faer-rs/faer/src/mat.rs",
            "faer-rs/faer/src/col.rs",
            "faer-rs/faer/src/row.rs",
            "faer-rs/faer/src/diag.rs",
            "faer-rs/faer/src/perm.rs",
            "faer-rs/faer/src/stats/cov.rs",
            "nalgebra/nalgebra-sparse/tests/unit.rs",
            "nalgebra/nalgebra-sparse/src/proptest.rs",
            "nalgebra/tests/core/blas.rs",
            "nalgebra/nalgebra-lapack/src/colpiv_qr/test.rs",
            "ndarray/crates/blas-tests/tests/blas.rs",
            "ndarray/crates/blas-mock-tests/tests/mock.rs",
            "ndarray/crates/numeric-tests/tests/accuracy.rs",
        ]
        for idx, rel in enumerate(extended_rust):
            self.source(rel, f"#[test] fn ext_{idx}() {{ verify({idx}); }}\n")

        extended_py = [
            "scipy/scipy/sparse/tests/test_base.py",
            "scipy/scipy/sparse/csgraph/tests/test_reordering.py",
            "numpy/numpy/_core/tests/test_einsum.py",
            "numpy/numpy/lib/tests/test_twodim_base.py",
            "numpy/numpy/lib/tests/test_shape_base.py",
        ]
        for idx, rel in enumerate(extended_py):
            self.source(rel, f"def test_ext_{idx}(): assert check({idx})\n")

        # Unrelated or benchmark/example files must stay excluded even in extended scope.
        for ignored in (
            "faer-rs/faer/src/unrelated/bad.rs",
            "faer-rs/faer/src/operator/benches/bad.rs",
            "nalgebra/nalgebra-sparse/benches/bad.rs",
            "ndarray/crates/blas-tests/examples/bad.rs",
            "numpy/numpy/_core/tests/test_unrelated.py",
            "scipy/scipy/sparse/benchmarks/test_bench.py",
        ):
            self.source(ignored, "broken(")

        narrow = json.loads(index.write_inventory(self.root, self.out, scope="linalg"))
        self.assertEqual(narrow["scope"], "linalg")
        self.assertEqual(narrow["total"], dict(raw=9, unique=8, files=9))

        extended = json.loads(index.write_inventory(self.root, self.out, scope="extended"))
        self.assertEqual(extended["scope"], "extended")
        expected_added = len(extended_rust) + len(extended_py)
        self.assertEqual(
            extended["total"],
            dict(raw=9 + expected_added, unique=8 + expected_added, files=9 + expected_added),
        )
        self.assertEqual(extended["linalg"]["faer-rs"]["files"], 1 + 8)
        self.assertEqual(extended["linalg"]["nalgebra"]["files"], 1 + 4)
        self.assertEqual(extended["linalg"]["ndarray"]["files"], 1 + 3)
        self.assertEqual(extended["linalg"]["scipy"]["files"], 1 + 2)
        self.assertEqual(extended["linalg"]["numpy"]["files"], 2 + 3)

        # Default scope is extended and deterministic across repeated runs.
        default_report = json.loads(index.write_inventory(self.root, self.out))
        self.assertEqual(default_report, extended)

    def test_extra_repos_and_cli_options(self):
        self.make_repos()
        extras = {
            "sprs": ("sprs/src/csmat.rs", "#[test] fn sprs_t() { check_sprs(); }\n"),
            "kryst": ("tests/spmv.rs", "#[test] fn kryst_t() { check_kryst(); }\n"),
            "scikit-sparse": ("sksparse/tests/test_cholmod.py", "def test_c(): assert 1\n"),
            "pyamg": ("pyamg/tests/test_amg.py", "def test_a(): assert 2\n"),
        }
        for idx, (repo, (rel, body)) in enumerate(extras.items(), start=6):
            self.source(f"{repo}/.git/HEAD", f"{idx:x}" * 40)
            self.source(f"{repo}/{rel}", body)
            self.source(f"{repo}/benchmarks/test_ignore.py", "broken(")
            self.source(f"{repo}/benches/ignore.rs", "broken(")

        report = json.loads(
            index.write_inventory(
                self.root,
                self.out,
                scope="linalg",
                extra_repos=("sprs", "kryst", "scikit-sparse", "pyamg", "sprs"),
            )
        )
        for repo in extras:
            self.assertEqual(report["linalg"][repo], dict(raw=1, unique=1, files=1))
        self.assertEqual(report["total"], dict(raw=13, unique=12, files=13))

        with self.assertRaisesRegex(ValueError, "unsupported scope"):
            index.inventory(self.root, scope="invalid")
        with self.assertRaisesRegex(ValueError, "unsupported extra repo"):
            index.inventory(self.root, extra_repos=("unknown-repo",))

        _, args = index.parse_args(
            ["--root", str(self.root), "--out", str(self.out),
             "--scope", "linalg", "--extra-repos", "sprs", "pyamg"]
        )
        self.assertEqual(args.scope, "linalg")
        self.assertEqual(args.extra_repos, ["sprs", "pyamg"])


if __name__ == "__main__":
    unittest.main()
