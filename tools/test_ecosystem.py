"""Validate catalog coverage, comparison rules and numerical failure modes."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from importlib.util import find_spec
from pathlib import Path
import hashlib
import json
import tempfile
import unittest

if __package__:
    from . import check_policy
    from . import benchmark_ecosystem as run, compare_benchmarks as compare, ecosystem_plan as plan
else:
    import check_policy
    import benchmark_ecosystem as run
    import compare_benchmarks as compare
    import ecosystem_plan as plan


class BenchmarkLicenseTests(unittest.TestCase):
    libraries = ("linearspan", "linearspan-core", "linearspan-blas",
                 "linearspan-dense", "linearspan-sparse")
    exceptions = {"option-ext@0.2.0": "MPL-2.0",
                  "webpki-roots@1.0.12": "CDLA-Permissive-2.0"}

    def test_only_exact_benchmark_exceptions(self):
        licenses = check_policy.load_config(check_policy.REPO_ROOT / "deny.toml")["licenses"]
        self.assertCountEqual(licenses["exceptions"], [
            {"crate": spec, "allow": [license_id]}
            for spec, license_id in self.exceptions.items()
        ])
        self.assertTrue(set(self.exceptions.values()).isdisjoint(licenses["allow"]))

    def check_tree(self, lines, status=0, *, omit=None, publish=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "deny.toml").write_bytes((check_policy.REPO_ROOT / "deny.toml").read_bytes())
            packages = [{"name": name, "manifest_path": str(root / name / "Cargo.toml")}
                        for name in (*self.libraries, "linearspan-bench") if name != omit]
            packages[-1]["publish"] = None if publish else []
            packages[-1]["dependencies"] = [{"name": spec.split("@")[0]} for spec in self.exceptions]
            metadata = SimpleNamespace(returncode=0, stdout=json.dumps({"packages": packages}))
            tree = SimpleNamespace(returncode=status, stdout="\n".join(lines), stderr="tree failed")
            with patch.object(check_policy, "run_cmd", side_effect=[metadata, tree]) as run_cmd:
                result = check_policy.check_arch(check_policy.load_config(), root)
            # Flat output loses edge kinds and target information. Check the query too.
            self.assertEqual(run_cmd.call_args.args[0], [
                "cargo", "tree", "--workspace", "--all-features", "--target", "all",
                "--edges", "normal,build,dev", "--prefix", "none", "--format", "{p}",
                "--exclude", "linearspan-bench",
            ])
            return result

    def test_benchmark_dependencies_stay_isolated(self):
        result = self.check_tree(self.libraries)
        self.assertTrue(result.passed, result.findings)
        for spec in self.exceptions:
            name, version = spec.split("@")
            with self.subTest(package=name):
                # Only the resolved tree reveals this transitive dependency.
                result = self.check_tree([*self.libraries, "helper v1.0.0", f"{name} v{version} (*)"])
                self.assertFalse(result.passed)
                self.assertIn(f"benchmark-only or forbidden package in publishable tree: {name}",
                              result.findings)

    def test_failed_or_incomplete_tree_is_rejected(self):
        self.assertFalse(self.check_tree(self.libraries, status=1).passed)
        self.assertFalse(self.check_tree(self.libraries, publish=True).passed)
        for missing in self.libraries:
            with self.subTest(missing=missing):
                names = [name for name in self.libraries if name != missing]
                result = self.check_tree(names)
                self.assertFalse(result.passed)
                self.assertIn(f"publishable crate missing from dependency tree: {missing}",
                              result.findings)
                result = self.check_tree(names, omit=missing)
                self.assertIn(f"workspace crate missing from cargo metadata: {missing}",
                              result.findings)


class ScheduleTests(unittest.TestCase):
    def test_pin_one_thread_before_worker_startup_only(self):
        def invoke(*flags):
            argv = ["benchmark_ecosystem.py", "--binary", __file__, *flags]
            with patch.object(run.sys, "argv", argv), redirect_stdout(StringIO()):
                return run.main()

        with (patch.object(run.os, "sched_getaffinity", return_value={0, 2}, create=True),
              patch.object(run.os, "sched_setaffinity", create=True) as pin,
              patch.object(run.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as child):
            self.assertEqual(invoke("--single-cpu", "0"), 0)
            one, four = [c.args[0] for c in child.call_args_list]
            self.assertEqual(one[one.index("--group") + 1], "1")
            self.assertEqual(one[one.index("--single-cpu") + 1], "0")
            self.assertNotIn("--single-cpu", four)
            pin.assert_not_called()

            with (patch.dict(run.os.environ, {key: "1" for key in run.THREAD_VARS}),
                  patch.object(run, "group", return_value=0) as group):
                self.assertEqual(invoke("--group", "1"), 0)
                pin.assert_not_called()
                group.side_effect = lambda _: pin.assert_called_once_with(0, {0})
                self.assertEqual(invoke("--group", "1", "--single-cpu", "0"), 0)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                invoke("--single-cpu", "1")
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(child.call_count, 2)

    def test_alternation_and_warmups(self):
        order = []

        class Side:
            def __init__(self, name):
                self.name = name

            def sample(self):
                order.append(self.name)
                return len(order)

        left, right = run.pair(Side("L"), Side("R"), 2, 3)
        self.assertEqual("".join(order), "LRRLLRRLLR")
        self.assertEqual((left, right), ([5, 8, 9], [6, 7, 10]))
        self.assertEqual(run.stats(left, 2), (4., 2.5))

    def test_all_timed_pairs_balance_batch_order(self):
        for schedule in plan.SCHEDULES.values():
            for threads in (1, 4):
                for case in schedule(threads):
                    n = case.samples
                    self.assertGreater(n, 0)
                    self.assertEqual(n % 2, 0, case)
                    if threads == 4:
                        self.assertEqual(list(run.blocks(n)),
                                         [(i, n // 2) for i in (0, 1, 1, 0)])

        for warm in (1, 2):
            history = []

            class Side:
                def __init__(self, key):
                    self.key = key

                def sample(self):
                    elapsed = 1 if history and history[-1] == self.key else 3
                    history.append(self.key)
                    return elapsed

            left, right = run.pair(Side("L"), Side("R"), warm, 10)
            self.assertEqual((left.count(1), right.count(1)), (5, 5))
            self.assertEqual(run.stats(left, 1), run.stats(right, 1))

        for threads in (1, 4):
            case = replace(next(plan.cases(threads)), samples=9)
            with self.assertRaisesRegex(ValueError, "even sample count"):
                run.measure(SimpleNamespace(smoke=False), case, "faer", None, None, None)

    def test_only_the_active_runtime_receives_the_thread_budget(self):
        for engine in ("linearspan", "faer", "ndarray-linalg", "numpy", "scipy-evd"):
            self.assertEqual(set(run.thread_budget(engine, 1).values()), {"1"})
            env = run.thread_budget(engine, 4)
            rayon = engine in ("linearspan", "faer")
            self.assertEqual(env.pop("RAYON_NUM_THREADS"), "4" if rayon else "1")
            self.assertEqual(set(env.values()), {"1" if rayon else "4"})

    def test_many_thread_blocks_alternate_independent_lifetimes(self):
        for n in (3, 4, 5, 7):
            self.assertEqual(list(run.blocks(n)), [
                (0, (n+1)//2), (1, (n+1)//2), (1, n//2), (0, n//2)])
        self.assertEqual(list(run.blocks(1)), [(0, 1), (1, 1)])

        case = next(plan.cases(4))
        live, log = [], []

        @contextmanager
        def worker(binary, case, engine, x, y, payload):
            self.assertFalse(live)
            live.append(engine)
            log.append([engine, 0])

            def sample():
                log[-1][1] += 1
                return log[-1][1]

            yield SimpleNamespace(sample=sample, version="1.0", pid=42)
            live.pop()

        args = SimpleNamespace(binary=None, profile=False, smoke=False)
        diagnostics = {}
        with patch.object(run, "worker", worker), patch.object(
                run, "inspect", side_effect=["broken", 2e-17, 3e-18, 4e-17]), patch.object(
                run, "block_snapshot") as probe:
            a, b, errors, _, _, warmups = run.measure(
                args, case, "faer", None, None, None, diagnostics=diagnostics)
            probe.assert_not_called()
            self.assertEqual(diagnostics, {})
        self.assertEqual(log, [[("linearspan", "faer")[i], k+1]
                               for i, k in run.blocks(case.samples)])
        self.assertEqual(a, b)
        self.assertEqual((len(a), warmups, min(a)), (case.samples, 2, 2))
        self.assertEqual(errors, ["broken", 2e-17])

        boundaries = []

        def snapshot(pid):
            boundaries.append(log[-1][1])
            return {}, set()

        args.profile = True
        with patch.object(run, "worker", worker), patch.object(run, "inspect", return_value=0.), \
                patch.object(run, "block_snapshot", snapshot), patch.object(
                    run, "usage", side_effect=[{"a": 1}, {"b": 2}]):
            result = run.measure(args, case, "faer", None, None, None, diagnostics=diagnostics)
        self.assertEqual(result[:2], (a, b))
        self.assertEqual(result[3], [{"a": 1}, {"b": 2}])
        self.assertEqual(boundaries, [0, case.samples // 2 + 1] * 4)
        self.assertEqual(diagnostics["blocks"], [
            {"side": side, "samples": case.samples // 2, "warmup_ns": 1, "cpus_allowed_list": []}
            for side in ("linearspan", "baseline", "baseline", "linearspan")])

    def test_block_counters_include_new_threads_and_tolerate_missing_proc(self):
        with patch.object(Path, "iterdir", side_effect=PermissionError):
            missing = run.block_snapshot(42)
        with tempfile.TemporaryDirectory() as root:
            tasks = Path(root)

            def write(tid, mask, switches, cpu):
                task = tasks / tid
                task.mkdir(exist_ok=True)
                (task / "status").write_text(
                    f"Cpus_allowed_list:\t{mask}\nnonvoluntary_ctxt_switches:\t{switches}\n")
                (task / "schedstat").write_text(f"{cpu} 0 0")

            with patch.object(run, "Path", return_value=tasks):
                write("42", "0-3", 5, 20)
                before = run.block_snapshot(42)
                write("42", "0-3", 7, 25)
                write("43", "2", 1, 10)
                after = run.block_snapshot(42)
                write("43", "2", 1, "invalid")
                partial = run.block_snapshot(42)
        expected = {"cpus_allowed_list": ["0-3", "2"]}
        self.assertEqual(run.block_delta(missing, after), expected)
        expected["nonvoluntary_ctxt_switches"] = 3
        self.assertEqual(run.block_delta(before, partial), expected)
        self.assertEqual(run.block_delta(before, after), dict(expected, cpu_ns=15))

    @staticmethod
    def table(suite="ecosystem", status="pass", *, tie=False, cpp=True, elapsed=1):
        extra = ["c"*64] if suite == "eigen" and cpp else []
        rows = ["\t".join(compare.EIGEN_HEADER if extra else compare.ECOSYSTEM_HEADER)]
        plans = plan.sample_plans()
        for k, key in enumerate(plan.manifest(plan.SCHEDULES[suite])):
            regime, t, name, rival = key
            warm, inner, count = plans[key]
            flag = status if k == 0 else "pass"
            base = 1 if k == 0 and tie else 2
            ls = elapsed if k == 0 else 1
            samples = [",".join([str(v * inner)] * count) for v in (ls, base)]
            rows.append("\t".join([suite, regime, t, name, str(flag == "pass").lower(),
                                   str(ls), str(ls), str(base), str(base), rival, "required", "1.0", flag,
                                   str(warm), str(inner), *samples, "a"*64, "b"*64, *extra]))
        return "\n".join(rows) + "\n"

    def test_one_numerical_failure_excludes_both_timings_and_blocks_a_pass(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = (Path(root) / f"{c}.tsv" for c in ("a", "b"))
            a.write_text(self.table())
            for flag in ("fail-linearspan", "fail-baseline", "fail-linearspan-baseline"):
                b.write_text(self.table(status=flag))
                with redirect_stdout(StringIO()) as log, redirect_stderr(StringIO()):
                    self.assertEqual(compare.compare([a, b], strict=True, runs=2), 1)
                self.assertEqual(log.getvalue().count("INVALID-"), 1)
                self.assertTrue(log.getvalue().splitlines()[1].startswith("INVALID-" + flag + "\t"))
                self.assertTrue(log.getvalue().splitlines()[1].endswith("\t\t\t"))
            b.write_text(self.table(status="fail-baseline").replace("\tfalse\t", "\ttrue\t", 1))
            with self.assertRaisesRegex(ValueError, "comparable"):
                compare.read_run(b, compare.read_manifest(compare.MANIFEST))

    def test_repeated_numerical_failures_stay_in_pair_counts(self):
        keys = list(plan.manifest())
        rival = keys[0][-1]
        total = sum(key[-1] == rival for key in keys)
        mixed = self.table(status="fail-baseline")
        invalid = mixed.replace("\ttrue\t", "\tfalse\t").replace("\tpass\t", "\tfail-baseline\t")
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ("a", "b")]
            for table, failures, errors in [(mixed, 1, 1), (invalid, len(keys), total)]:
                for path in paths:
                    path.write_text(table)
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as summary:
                    self.assertEqual(compare.compare(paths, strict=True), 1)
                self.assertIn(f"{len(keys)} required pairs, 0 tied or slower, {failures} failed validation",
                              summary.getvalue())
                self.assertIn(f"{rival}: {total - errors}/{total} faster in every run, {errors} failed validation",
                              summary.getvalue())

    def test_eigen_worker_digest_and_older_tables(self):
        new = self.table("eigen")
        old = self.table("eigen", cpp=False)
        stamp = "c"*64
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            a, b = (Path(root) / name for name in ("a", "b"))
            for table in (new, old):
                a.write_text(table)
                b.write_text(table)
                self.assertEqual(compare.compare([a, b], strict=True), 0)
            a.write_text(new)
            for bad in (old, new.replace(stamp, "d"*64), new.replace(stamp, "d"*64, 1),
                        new.replace(stamp, "g"*64), new.replace(stamp, "c"*63), new.replace(stamp, ""),
                        new.replace("eigen\t10", "scipy\t10")):
                b.write_text(bad)
                with self.assertRaisesRegex(ValueError, "worker SHA-256"):
                    compare.compare([b, a])

    def test_eigen_header_and_worker_hashes_use_the_sibling_binary(self):
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root) / "linearspan-bench.exe"
            binary.write_bytes(b"rust")
            (binary.parent / "linearspan-eigen.exe").write_bytes(b"cpp")
            argv = ["benchmark_ecosystem.py", "--binary", str(binary), "--eigen"]
            with (patch.object(run.sys, "argv", argv), redirect_stdout(StringIO()) as out,
                  patch.object(run.subprocess, "run", return_value=SimpleNamespace(returncode=0))):
                self.assertEqual(run.main(), 0)
            lines = out.getvalue().splitlines()
            non_comment = [line for line in lines if not line.startswith("#")]
            self.assertTrue(any(line.startswith("# git_sha=") for line in lines))
            self.assertEqual(non_comment, ["\t".join(compare.EIGEN_HEADER)])
            args = SimpleNamespace(suite="eigen", group=1, binary=binary, smoke=False)
            api = SimpleNamespace(fixture=lambda case: (None, None))
            with (patch.dict(run.sys.modules, {"numpy": SimpleNamespace(seterr=lambda **kw: None)}),
                  patch.object(run, "rules", return_value=api), patch.object(run, "numpy_config", return_value=()),
                  patch.object(run, "noop_ns", return_value=0), patch.object(run, "wire_input", return_value=b"input"),
                  patch.object(run, "measure", return_value=([1], [2], [0., 0.], [], "1", 2)),
                  redirect_stdout(StringIO()) as rows, redirect_stderr(StringIO())):
                self.assertEqual(run.group(args), 0)
            expected = [hashlib.sha256(x).hexdigest() for x in (b"rust", b"input", b"cpp")]
            lines = [line.split("\t") for line in rows.getvalue().splitlines()]
            self.assertEqual({row[9] for row in lines}, {"eigen", "cholmod"})
            for row in lines:
                self.assertEqual(row[-3:], expected)

    def test_all_rivals_requires_every_pair_every_run_on_one_build_and_input(self):
        with tempfile.TemporaryDirectory() as root, redirect_stderr(StringIO()):
            paths = []
            for suite in plan.SCHEDULES:
                for run_id in range(2):
                    path = Path(root) / f"{suite}-{run_id}.tsv"
                    path.write_text(self.table(suite))
                    paths.append(path)
            with redirect_stdout(StringIO()) as log:
                self.assertEqual(compare.compare(paths, all_rivals=True), 0)
            self.assertEqual(log.getvalue().count("PASS\t"), 98)
            eigen = [path for path in paths if path.stem.startswith("eigen-")]
            for path in eigen:
                path.write_text(self.table("eigen", cpp=False))
            with self.assertRaisesRegex(ValueError, "missing C[+][+] worker SHA-256"):
                compare.compare(paths, all_rivals=True)
            for path in eigen:
                path.write_text(self.table("eigen"))
            for subset in (paths[:-2], paths[:-1], paths[::2]):
                with self.assertRaises(ValueError):
                    compare.compare(subset, all_rivals=True)
            path = Path(root) / "scipy-1.tsv"
            for stamp in ("a"*64, "b"*64):
                path.write_text(self.table("scipy").replace(stamp, "c"*64, 1))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    compare.compare(paths, all_rivals=True)
            for status, args in (("INVALID", {"status": "fail-baseline"}), ("FAIL", {"tie": True})):
                path.write_text(self.table("scipy", **args))
                with redirect_stdout(StringIO()) as log:
                    self.assertEqual(compare.compare(paths, all_rivals=True), 1)
                self.assertEqual(log.getvalue().count("PASS\t"), 97)
                self.assertIn(status+"\t1\tCholesky 128x128", log.getvalue())

    def test_release_requires_all_schedules_and_separates_follow_up(self):
        with tempfile.TemporaryDirectory() as root, redirect_stderr(StringIO()):
            paths = []
            for suite in plan.SCHEDULES:
                for i in range(3):
                    path = Path(root) / f"{suite}-{i}"
                    path.write_text(self.table(suite))
                    paths.append(path)
            with self.assertRaisesRegex(ValueError, "--all-rivals"):
                compare.compare(paths[:3], release_0_1=True)
            for subset in (paths[:-3], paths[:-1], paths[::3]):
                with self.assertRaises(ValueError):
                    compare.compare(subset, release_0_1=True, all_rivals=True)
            # The first ecosystem pair is dot, the first SciPy pair is Cholesky.
            for suite, status, elapsed, result, label in [
                    ("ecosystem", "pass", 3, 0, "WITHIN\trequired"),
                    ("ecosystem", "pass", 4, 1, "OVER\trequired"),
                    ("ecosystem", "fail-baseline", 1, 1, "INVALID\trequired"),
                    ("scipy", "pass", 4, 0, "OVER\tfollow-up"),
                    ("scipy", "fail-baseline", 1, 0, "INVALID\tfollow-up"),
                    ("scipy", "fail-linearspan", 1, 1, "INVALID\tfollow-up"),
                    ("scipy", "fail-linearspan-baseline", 1, 1, "INVALID\tfollow-up")]:
                path = Path(root) / f"{suite}-2"
                path.write_text(self.table(suite, status, elapsed=elapsed))
                with redirect_stdout(StringIO()) as log:
                    self.assertEqual(compare.compare(paths, all_rivals=True, release_0_1=True), result)
                output = log.getvalue()
                self.assertEqual(output.count("\trequired\t"), 105)
                self.assertEqual(output.count("\tfollow-up\t"), 209)
                self.assertIn(label, output)
                if status != "pass":
                    self.assertIn("\t\t" + status + "\n", output)
                path.write_text(self.table(suite))

    def test_roles_and_reproducible_catalog(self):
        cases = [c for t in (1, 4) for c in plan.cases(t)]
        self.assertEqual(set(c.op for c in cases), set(plan.BLAS + plan.SOLVERS + plan.PREPARED))
        self.assertEqual(sum(len(c.rivals) for c in cases), len(plan.manifest()))
        suites = {name: plan.manifest(schedule) for name, schedule in plan.SCHEDULES.items()}
        self.assertEqual({k: len(v) for k, v in suites.items()},
                         {"ecosystem": 206, "scipy": 51, "ndarray-linalg": 21, "eigen": 36})
        self.assertEqual(sum(map(len, suites.values())), len(plan.sample_plans()))
        self.assertEqual(set().union(*suites.values()), set(plan.sample_plans()))
        seq = {c.name: c.seed for c in cases if c.threads == 1}
        for c in cases:
            self.assertEqual(seq[c.name], c.seed)
            self.assertEqual("ndarray" in c.rivals, c.op in plan.BLAS and c.threads == 1)
            self.assertEqual("nalgebra" in c.rivals, c.threads == 1)
            self.assertEqual("faer" in c.rivals, c.variant != "skipcols")
            self.assertEqual("numpy" in c.rivals, c.op not in plan.PREPARED)
        self.assertEqual(len(seq), sum(c.threads == 1 for c in cases))

    def test_optional_rivals_reuse_the_original_inputs_and_sample_budgets(self):
        self.assertEqual(len(list(plan.eigen_cases(4))), 13)
        for t in (1, 4):
            original = {c.name: c for c in plan.cases(t)}
            specialists = {c.name: c for c in plan.scipy_cases(t)}
            for c in (*plan.ndarray_linalg_cases(t), *plan.eigen_cases(t)):
                if c.op == "griddirect":
                    other = specialists[c.name]
                    self.assertEqual(c.rivals, ("eigen", "cholmod"))
                elif c.op in ("gridcg", "gensymeig", "schur"):
                    other = specialists[c.name]
                    self.assertEqual(c.rivals, ("eigen",))
                elif c.op in ("gemm", "gram", "syrk_diag"):
                    other = original[c.name]
                    self.assertEqual(c.rivals, ("eigen",))
                else:
                    other = original[c.name]
                    self.assertIn(c.op, plan.SOLVERS)
                    self.assertIn(c.rivals, (("ndarray-linalg",), ("eigen",)))
                self.assertEqual(c, replace(other, drivers=c.drivers))
                self.assertEqual(c.seed, other.seed)
                self.assertTrue(all(not run.python_engine(r) for r in c.rivals))

    def test_specialist_cases_use_distinct_versions_and_matching_rhs(self):
        cases = list(plan.scipy_cases(1))
        seeds = {case.op: case.seed for case in cases}
        self.assertEqual(seeds["hp"], seeds["hpreuse"])
        self.assertEqual(seeds["griddirect"], seeds["gridcg"])
        self.assertEqual(seeds["griddirect"], seeds["gridcg_op"])
        for expected_op in ("gensymeig", "schur", "toeplitz", "durbin", "sylvester",
                            "nearest_psd", "sqrt_psd", "spmv_csr", "spmm_csr", "gridcg_op"):
            self.assertIn(expected_op, seeds)
        for case in cases + list(plan.scipy_cases(4)):
            self.assertTrue(all(run.python_engine(engine) for engine in case.rivals))
            for name in case.rivals:
                self.assertTrue(name.startswith("scipy-"))
                self.assertIn(case.key(name), plan.manifest(plan.scipy_cases))
                self.assertNotIn(case.key(name), plan.manifest())
        self.assertTrue(run.python_engine("numpy"))
        self.assertFalse(run.python_engine("linearspan"))

    def test_reject_partial_smoke_and_modified_plans(self):
        catalog = compare.read_manifest(compare.MANIFEST)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "partial.tsv"
            case = next(plan.cases(1))
            r, t, name, rival = case.key("numpy")
            # Scaling both elapsed times and batch length keeps every
            # per-call statistic unchanged. The schedule must still reject it.
            for suite, warmups, inner, problem in [
                ("eco-smoke", 2, case.inner, "unknown"),
                ("ecosystem", 1, case.inner, "plan"),
                ("ecosystem", 2, case.inner * 2, "plan"),
                ("ecosystem", 2, case.inner, "missing"),
            ]:
                raw = ",".join([str(inner)] * case.samples)
                row = [suite, r, t, name, "true", "1", "1", "1", "1", rival, "required",
                       "1.0", "pass", str(warmups), str(inner), raw, raw]
                p.write_text("\t".join(compare.SAMPLED_HEADER) + "\n" + "\t".join(row) + "\n")
                with self.assertRaisesRegex(ValueError, problem):
                    compare.read_run(p, catalog)


@unittest.skipIf(find_spec("numpy") is None, "NumPy is required for numerical self-tests")
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __package__:
            from . import ecosystem_validation as validate
        else:
            import ecosystem_validation as validate
        cls.api = validate

    def test_vector_alignment_preserves_the_physical_packet(self):
        import numpy as np
        for case in plan.cases(1):
            if case.op not in ("dot", "norm"):
                continue
            x, y = self.api.fixture(case)
            self.assertEqual(x.shape, (case.rows, 1))
            self.assertEqual(y.shape, (case.rows if case.op == "dot" else 0,))
            for v in (x, y):
                if v.size:
                    self.assertEqual(v.ctypes.data % 64, 0)
                    self.assertTrue(v.flags.c_contiguous)
            if case.op == "dot":
                rng = np.random.Generator(np.random.PCG64(case.seed))
                expected = rng.uniform(-1., 1., size=2 * case.rows)
            else:
                expected = np.zeros(case.rows)
                expected[:4] = -3. * self.api.norm_scale(case)
                expected[-4:] = 4. * self.api.norm_scale(case)
            self.assertEqual(run.wire_input(case, x, y), expected.astype("<f8").tobytes())

    def test_native_kernel_and_independent_checks(self):
        import numpy as np
        for op in plan.BLAS + plan.SOLVERS:
            with self.subTest(op=op):
                n = 1 if op in ("dot", "norm") else 8
                m = 13 if op in ("gram", "weighted", "syrk_diag", "lstsq", "gemv") else 8
                case = plan.Case(op, m, n, 1, 1, 1)
                x, y = self.api.fixture(case)
                got = self.api.numpy_kernel(case, x, y)()
                self.assertLessEqual(self.api.check(case, x, y, got), 1e-12)
                payload = self.api.pack(case, got)
                replay = self.api.unpack(case, np.frombuffer(payload, dtype="<f8"))
                self.assertEqual(payload, self.api.pack(case, replay))
                self.assertLessEqual(self.api.check(case, x, y, replay), 1e-12)
                if op in ("svd", "eigh"):
                    bad = tuple(np.copy(a) for a in got)
                    bad[0].flat[0] += 0.25
                else:
                    bad = np.copy(got)
                    bad.flat[0] += float(got) if op == "norm" else 0.25
                with self.assertRaises(ValueError):
                    self.api.check(case, x, y, bad)

    def test_regression_packets_and_closed_forms(self):
        import numpy as np
        gram = {}
        for case in plan.regressions():
            with self.subTest(workload=case.name):
                x, y = self.api.fixture(case)
                raw = run.wire_input(case, x, y)
                data = np.frombuffer(raw, dtype="<f8")
                if case.op == "gram":
                    gram[case.variant] = x
                    pitch = 1 if case.variant == "packed" else 2
                    self.assertEqual(data.size, x.size*pitch)
                    view = np.ndarray(x.shape, dtype="<f8", buffer=raw, strides=x.strides)
                    np.testing.assert_array_equal(x, view)
                    self.assertEqual(np.count_nonzero(data == 77.), (pitch - 1)*x.size)
                if case.op == "cholrhs":
                    got = np.linalg.solve(x, y)
                elif case.op == "cholinverse":
                    got = np.eye(case.rows)*.5 - .5/(case.rows+2)
                else:
                    got = self.api.numpy_kernel(case, x, y)()
                packet = np.frombuffer(self.api.pack(case, got), dtype="<f8")
                replay = self.api.unpack(case, packet)
                self.assertLessEqual(self.api.check(case, x, y, replay), 1.e-12)
                if case.variant == "cutoff":
                    d, q = replay
                    # Omitting the nullspace preserves both reconstruction
                    # and orthogonality of the remaining columns.
                    skip = case.cols//4
                    with self.assertRaisesRegex(ValueError, "eigensystem shapes"):
                        self.api.check(case, x, y, (d[skip:], q[:, skip:]))
                    d = d.copy()
                    d[case.cols//4] = np.nextafter(2.**-28, 1.)
                    with self.assertRaisesRegex(ValueError, "rank boundary"):
                        self.api.check(case, x, y, (d, q))
                if case.variant == "rank-one":
                    u, d, vt = replay
                    d = d.copy()
                    d[1] = d[0]*1.e-13
                    with self.assertRaisesRegex(ValueError, "numerical rank"):
                        self.api.check(case, x, y, (u, d, vt))
        np.testing.assert_array_equal(gram["packed"], gram["skiprows"])
        np.testing.assert_array_equal(gram["packed"], gram["skipcols"])

    @unittest.skipIf(find_spec("scipy") is None, "SciPy is optional")
    def test_scipy_specialists_and_negative_controls(self):
        import numpy as np
        visited = set()
        for spec in plan.scipy_cases(1):
            if spec.op in visited:
                continue
            visited.add(spec.op)
            case = spec
            if spec.op in ("hp", "hpreuse"):
                case = replace(spec, rows=127)
            elif spec.op == "lstsq":
                case = replace(spec, rows=67)
            elif spec.op in ("griddirect", "gridcg", "gridcg_op", "spmv_csr"):
                case = replace(spec, rows=7)
            elif spec.op == "spmm_csr":
                case = replace(spec, rows=7, cols=4)
            elif spec.op in ("toeplitz", "durbin"):
                case = replace(spec, rows=16, cols=1)
            elif spec.op != "cholrhs":
                case = replace(spec, rows=16, cols=16)
            x, y = self.api.fixture(case)
            original = run.wire_input(case, x, y)
            for rival in case.rivals:
                with self.subTest(case=case.name, rival=rival):
                    runner = run.PythonWorker(case, rival, x, y)
                    self.assertIn("numpy", runner.version)
                    for _ in range(2):
                        out = runner.result()
                        self.assertEqual(original, run.wire_input(case, x, y))
                        wire = self.api.pack(case, out)
                        replay = self.api.unpack(case, np.frombuffer(wire, dtype="<f8"))
                        self.assertLessEqual(self.api.check(case, x, y, replay), 1.e-10)
                    damaged = np.frombuffer(wire, dtype="<f8").copy()
                    damaged[0] += 1.
                    with self.assertRaises(ValueError):
                        self.api.check(case, x, y, self.api.unpack(case, damaged))

    def test_wire_order_and_truncation(self):
        import numpy as np
        c = plan.Case("svd", 2, 2, 1, 1, 1)
        x = np.arange(10.)
        u, d, vt = self.api.unpack(c, x)
        np.testing.assert_array_equal(u, [[2, 4], [3, 5]])
        np.testing.assert_array_equal(d, [0, 1])
        np.testing.assert_array_equal(vt, [[6, 7], [8, 9]])
        with self.assertRaises(ValueError):
            self.api.unpack(c, x[:-1])

    def test_bitwise_symmetry_and_finiteness(self):
        import numpy as np
        c = plan.Case("gram", 2, 2, 1, 1, 1)
        x, y = np.eye(2), np.empty(0)
        damaged = x.copy()
        damaged[0, 1] = -0.
        with self.assertRaisesRegex(ValueError, "bitwise"):
            self.api.check(c, x, y, damaged)
        damaged[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.api.check(c, x, y, damaged)
