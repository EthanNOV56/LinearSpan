"""Run with python3 -B -m unittest discover -s tools."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import compare_benchmarks as bench
else:
    import compare_benchmarks as bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cases = [
            "both\t1\t1\tfirst\tpaired\trequired\tfaer",
            "both\t1\t1\tsecond\tpaired\trequired\tfaer",
            "full\t4\t1\t2D Grid 50x50 Jacobi-PCG\tls\trequired\t-",
            "full\t4\t1\treference\tbaseline\tobservation\tfaer",
        ]
        self.manifest = self.write(self.cases, "cases", bench.CASE_HEADER)
        self.rows = [f"small\t1\t1\t{name}\ttrue\t2.5\t2\t5\t4" for name in ("first", "second")]
        self.full = [row.replace("small", "full") for row in self.rows] + [
            "full\t4\t1\t2D Grid 50x50 Jacobi-PCG (208 it)\tfalse\t2\t1\t\t",
            "full\t4\t1\treference\tfalse\t\t\t3\t2",
        ]
        self.versioned = [row + "\tfaer\trequired\t0.23.2\tpass" for row in self.rows]
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.summary = self.enterContext(redirect_stderr(io.StringIO()))

    def write(self, rows, name="a", header=bench.HEADER):
        path = self.root / name
        path.write_text("\n".join(["\t".join(header), *rows]), encoding="utf-8")
        return path

    def compare(self, *paths, **options):
        return bench.compare(paths, manifest=self.manifest, **options)

    def test_default_manifest_small(self):
        rows = []
        for n in (8, 16, 32):
            for case in (f"Cholesky in-place {n}x{n} (reuse)", f"Cholesky factor {n}x{n} (owned)",
                         f"GEMM {n}x{n} (reuse)", f"SYRK {n}x{n} (reuse, full sym)"):
                rows.append(self.rows[0].replace("first", case))
        for shape in ("20x5", "32x16"):
            for mode in ("owned", "reuse"):
                rows.append(self.rows[0].replace("first", f"SmallQr factor+solve {shape} ({mode})"))
        for name in ("Cholesky in-place 128x128 (reuse)", "SymEig N=32",
                     "SmallQr 10000 distinct 20x5 row-major (reuse)"):
            rows.append(self.rows[0].replace("first", name))
        rows.append(self.rows[0].replace("first", "SymEig N=128").replace("small\t1", "small\t3"))
        self.assertEqual(bench.compare([self.write(rows)]), 0)
        with self.assertRaisesRegex(ValueError, "missing"):
            bench.compare([self.write(rows[:-1])])

    def release_rows(self, suite, elapsed=2, baseline=4):
        rows = []
        for (regime, threads, name, rival), (side, role) in bench.read_manifest(bench.MANIFEST)[suite].items():
            paired = side == "paired"
            left = str(float(elapsed)) if paired else ""
            right = str(float(baseline))
            rows.append("\t".join([suite, regime, threads, name, str(paired).lower(), left, left,
                                   right, right, rival, role, "1", "pass", "1", "1",
                                   f"{elapsed},{elapsed}" if paired else "", f"{baseline},{baseline}"]))
        return rows

    def test_release_limit_every_run_from_exact_samples(self):
        rows = self.release_rows("small")
        paths = [self.write(rows, str(i), bench.SAMPLED_HEADER) for i in range(5)]
        with self.assertRaisesRegex(ValueError, "5 runs"):
            bench.compare(paths[:-1], release_0_1=True, runs=4)
        unit = 2**54
        for offset, result, status in [(0, 0, "WITHIN"), (1, 1, "OVER")]:
            # Both inputs produce identical floating-point summaries.
            last = self.release_rows("small", 3 * unit + offset, 2 * unit)
            paths[-1] = self.write(last, "4", bench.SAMPLED_HEADER)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(bench.compare(paths, release_0_1=True), result)
            self.assertEqual(out.getvalue().count(status + "\trequired"), 20)
            self.assertEqual("\t1.5\t" in out.getvalue(), offset == 0)
            self.assertEqual(bench.compare(paths, strict=True), 1)

    def test_release_full_and_input_requirements(self):
        rows = self.release_rows("full")
        paths = [self.write(rows, str(i), bench.SAMPLED_HEADER) for i in range(3)]
        self.assertEqual(bench.compare(paths, release_0_1=True), 0)
        self.assertEqual(self.output.getvalue().count("WIN\trequired"), 171)
        self.assertEqual(self.output.getvalue().count("OBSERVATION"), 1)
        with self.assertRaisesRegex(ValueError, "default manifest"):
            self.compare(*paths, release_0_1=True)
        with self.assertRaisesRegex(ValueError, "3 runs"):
            bench.compare(paths[:2], release_0_1=True)
        for bad, error in [(rows[:-1], "missing"), ([rows[0].replace("pass", "fail"), *rows[1:]], "validation"),
                           ([rows[0].replace("pass\t1", "pass\t0"), *rows[1:]], "unbalanced")]:
            with self.assertRaisesRegex(ValueError, error):
                bench.compare([self.write(bad, header=bench.SAMPLED_HEADER)], release_0_1=True)
        old = [row.rsplit("\t", 4)[0] for row in rows]
        with self.assertRaisesRegex(ValueError, "raw samples"):
            bench.compare([self.write(old, header=bench.VERSIONED_HEADER)], release_0_1=True)

    def test_median_win_with_one_tie_still_fails(self):
        first = self.write(self.rows)
        self.rows[0] = self.rows[0].replace("2.5", "5")
        second = self.write(self.rows[::-1], "b")
        self.assertEqual(self.compare(first, second, strict=True, runs=2), 1)
        self.assertIn("FAIL\t1\t1\tfirst\tfaer\t1.5\t1.0\t2.0", self.output.getvalue())

    def test_invalid_or_incomplete(self):
        for bad in ["inf", "nan", "0", "1", "", "2\t1"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.compare(self.write([self.rows[0].replace("2.5", bad), self.rows[1]]))
        for bad in ["2\t1\tinf\t2", "2\t1\t3\tnan", "1e-300\t1e-301\t1e300\t2",
                    "1e300\t2\t1e-300\t1e-301", "\t\t\t", "2\t1\t\t", "2\t1\t3\t"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.compare(self.write(["small\t1\t1\tfirst\ttrue\t" + bad, self.rows[1]]))
        for rows in [[], self.rows[:-1], self.rows + self.rows[:1],
                     [self.rows[0], self.full[1]], self.full[:-1]]:
            with self.assertRaises(ValueError):
                self.compare(self.write(rows))
        with self.assertRaises(ValueError):
            self.compare(self.write([], header=[]))

    def test_both_runs_incomplete_or_renamed(self):
        for rows in [self.rows[:-1], [self.rows[0].replace("first", "other"), self.rows[1]]]:
            with self.assertRaises(ValueError):
                self.compare(self.write(rows), self.write(rows, "b"))
        self.assertEqual(self.output.getvalue(), "")

    def test_run_count_and_mismatches(self):
        first = self.write(self.rows)
        second = self.write(self.rows, "b")
        self.assertEqual(self.compare(first, second, strict=True, runs=2), 0)
        with self.assertRaises(ValueError):
            self.compare()
        with self.assertRaises(ValueError):
            self.compare(first, strict=True)
        with self.assertRaises(ValueError):
            self.compare(first, first, strict=True)
        with self.assertRaises(ValueError):
            self.compare(first, second, runs=3)
        with self.assertRaises(ValueError):
            self.compare(first, self.write(self.full, "c"))

    def test_one_sided_required_blocks_strict_only(self):
        first = self.write(self.full)
        second = self.write([row.replace("208 it", "207 it") for row in self.full], "b")
        self.assertEqual(self.compare(first), 0)
        self.assertEqual(self.compare(first, second, strict=True), 1)
        self.assertIn("2 required pairs, 0 tied or slower, 0 failed validation, 1 required but unpaired",
                      self.summary.getvalue())
        self.assertIn("ONE-SIDED\t4\t1\t2D Grid 50x50 Jacobi-PCG\t-\t\t\t\n", self.output.getvalue())
        self.assertIn("OBSERVATION\t4\t1\treference\tfaer\t\t\t\n", self.output.getvalue())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.compare(self.write(self.full + [self.full[2].replace("208 it", "207 it")]))

    def test_missing_pair_cannot_be_demoted(self):
        bad = "small\t1\t1\tfirst\tfalse\t\t\t3\t2"
        with self.assertRaisesRegex(ValueError, "expected paired"):
            self.compare(self.write([bad, self.rows[1]]))
        for old, new in [("pass", "fail"), ("required", "observation"), ("faer", "other"),
                         ("0.23.2", "0.23.1"), ("0.23.2", "")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.compare(self.write([self.versioned[0].replace(old, new), self.versioned[1]],
                                        header=bench.VERSIONED_HEADER))

    def test_chronological_sample_totals_and_unequal_arrays(self):
        samples = [row + "\t2\t2\t5,4,8\t12,10,8" for row in self.versioned]
        first = self.write(samples, header=bench.SAMPLED_HEADER)
        self.assertEqual(self.compare(first), 0)
        for old, new in [("5,4,8", "4,4,8"), ("12,10,8", "12,10,9"),
                         ("5,4,8", "5,4,8,5"), ("12,10,8", ""), ("5,4,8", "5,4,0"),
                         ("5,4,8", "5,4,5.0"), ("\t2\t2\t", "\t2\t0\t")]:
            with self.subTest(change=new), self.assertRaises(ValueError):
                self.compare(self.write([samples[0].replace(old, new), samples[1]],
                                        "bad", bench.SAMPLED_HEADER))
        second = self.write([row.replace("\t2\t2\t5,", "\t1\t2\t5,") for row in samples],
                            "b", bench.SAMPLED_HEADER)
        with self.assertRaisesRegex(ValueError, "inconsistent sample plans"):
            self.compare(first, second)
        with self.assertRaisesRegex(ValueError, "TSV formats"):
            self.compare(first, self.write(self.versioned, "c", bench.VERSIONED_HEADER))

    def test_strict_timing_requires_balanced_pairs(self):
        for warmup, raw, expected in [(2, "5,4,8,5", "12,10,8,10"),
                                      (0, "5,4,8,5", "12,10,8,10"),
                                      (2, "5,4,8", "12,10,8")]:
            data = [row + f"\t{warmup}\t2\t{raw}\t{expected}" for row in self.versioned]
            tables = [self.write(data, key, bench.SAMPLED_HEADER) for key in ("a", "b")]
            self.assertEqual(self.compare(*tables), 0)
            if not warmup or len(raw.split(",")) % 2:
                with self.assertRaisesRegex(ValueError, "unbalanced paired"):
                    self.compare(*tables, strict=True)
            else:
                self.assertEqual(self.compare(*tables, strict=True), 0)

    def test_one_sided_samples_must_leave_the_other_side_empty(self):
        self.write(self.cases[-1:], "cases", bench.CASE_HEADER)
        row = self.full[-1] + "\tfaer\tobservation\t0.23.2\tpass\t1\t1\t\t2,3,4"
        self.assertEqual(self.compare(self.write([row], header=bench.SAMPLED_HEADER)), 1)
        with self.assertRaisesRegex(ValueError, "missing side"):
            self.compare(self.write([row.replace("\t\t2,3,4", "\t4\t2,3,4")],
                                    header=bench.SAMPLED_HEADER))

    def test_mixed_versions_or_formats(self):
        first = self.write(self.versioned, header=bench.VERSIONED_HEADER)
        changed = [row.replace("0.23.2", "0.23.1") for row in self.versioned]
        for second in [self.write(changed, "b", bench.VERSIONED_HEADER), self.write(self.rows, "c")]:
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                self.compare(first, second)

    def test_explicit_observation_never_votes(self):
        self.write(self.cases + ["small\t1\t1\tfirst\tpaired\tobservation\tother"],
                   "cases", bench.CASE_HEADER)
        rows = self.versioned + ["small\t1\t1\tfirst\ttrue\t9\t1\t2\t1\tother\tobservation\t1\tpass"]
        self.assertEqual(self.compare(self.write(rows, "a", bench.VERSIONED_HEADER),
                                      self.write(rows, "b", bench.VERSIONED_HEADER), strict=True), 0)
        self.assertIn("OBSERVATION\t1\t1\tfirst\tother\t\t\t\n", self.output.getvalue())
        self.assertEqual(self.output.getvalue().count("PASS"), 2)

    def test_invalid_manifest_and_no_required_pairs(self):
        for cases in [[], self.cases + self.cases[:1], [self.cases[0].replace("required", "typo")]]:
            self.write(cases, "cases", bench.CASE_HEADER)
            with self.assertRaises(ValueError):
                self.compare(self.write(self.rows))
        self.write(self.cases[-1:], "cases", bench.CASE_HEADER)
        self.assertEqual(self.compare(self.write(self.full[-1:])), 1)
        self.assertIn("0 required pairs, 0 tied or slower, 0 failed validation, 0 required but unpaired",
                      self.summary.getvalue())

    def test_v014_regime5_and_paired_unpivoted_qr_in_default_manifest(self):
        manifest = bench.read_manifest(bench.MANIFEST)["full"]
        # All 10 Unpivoted QR cases (50kx20 + N=128..1024, 1T & 4T) are paired required.
        unpivoted = [k for k in manifest if k[2].startswith("Unpivoted QR ")]
        self.assertEqual(len(unpivoted), 10)
        for k in unpivoted:
            self.assertEqual(manifest[k], ("paired", "required"))
        # Regime 5 covers all 46 extended v0.1.4 BLAS/dense/sparse pairs.
        regime5 = [k for k in manifest if k[0] == "5"]
        self.assertEqual(len(regime5), 46)
        for k in regime5:
            self.assertEqual(manifest[k], ("paired", "required"))
