"""Offline fixtures for the static inventory. No upstream packages required."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import upstream_linalg as index
else:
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


if __name__ == "__main__":
    unittest.main()
