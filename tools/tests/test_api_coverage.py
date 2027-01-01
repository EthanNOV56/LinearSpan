"""Unit tests for the mechanical oracle & benchmark API coverage gate."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_POLICY_DIR = str(Path(__file__).resolve().parents[1] / "policy")
if _POLICY_DIR not in sys.path:
    sys.path.insert(0, _POLICY_DIR)

import api_coverage
import check_policy


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _base_manifest(**overrides) -> dict:
    cfg = {
        "crates": ["demo-crate"],
        "oracle_files": ["bench/oracles.rs"],
        "bench_files": ["bench/bench.rs"],
        "extreme_scale_oracle_files": [],
        "whole_file_bench": [],
        "exempt_types": ["Config"],
        "exempt_method_names": ["len"],
        "exempt_fn_prefixes": ["validate_"],
        "exempt_fn_suffixes": ["_workspace_bytes"],
        "exempt_items": [],
        "oracle_helper_only": [],
        "tracked_oracle_gaps": [],
        "tracked_bench_gaps": [],
        "extreme_scale_exempt_items": [],
        "tracked_extreme_scale_gaps": [],
        "enforce_extreme_scale": False,
    }
    cfg.update(overrides)
    return cfg


class ApiCoverageGateTests(unittest.TestCase):
    def test_workspace_manifest_passes(self) -> None:
        cfg = check_policy.load_config(check_policy.CONFIG_PATH)
        res = check_policy.check_api_coverage(cfg, check_policy.REPO_ROOT)
        self.assertTrue(res.passed, "\n".join(res.findings))

    def test_detects_new_uncovered_api_and_stale_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/demo-crate/src/lib.rs",
                """
                pub struct Solver;
                pub struct Config;
                impl Config { pub fn mode(&self) -> usize { 0 } }
                impl Solver {
                    pub fn factor() -> Self { Self }
                    pub fn solve(&self) {}
                    pub fn len(&self) -> usize { 1 }
                }
                pub fn fast_kernel() {}
                pub fn validate_input() {}
                pub fn fast_kernel_workspace_bytes() -> usize { 0 }
                #[doc(hidden)]
                pub fn internal_hidden() {}
                """,
            )
            _write(
                root,
                "bench/oracles.rs",
                """
                fn check() {
                    let s = Solver::factor();
                    s.solve();
                    fast_kernel();
                }
                """,
            )
            _write(
                root,
                "bench/bench.rs",
                """
                fn run() {
                    let s = Solver::factor();
                    pair(1, 4, 1, || {
                        let t = Solver::factor();
                        t.solve();
                        fast_kernel();
                    }, || {
                        baseline_only();
                    });
                }
                """,
            )
            rep = api_coverage.evaluate_api_coverage(_base_manifest(), root)
            self.assertEqual(rep.findings, [])
            self.assertEqual(rep.tracked_numerical, 3)
            self.assertEqual(len(rep.oracle_covered), 3)
            self.assertEqual(len(rep.bench_covered), 3)

            # Adding an uncovered public numerical function must fail.
            _write(
                root,
                "crates/demo-crate/src/lib.rs",
                (root / "crates/demo-crate/src/lib.rs").read_text(encoding="utf-8")
                + "\npub fn new_uncovered_solver() {}\n",
            )
            rep2 = api_coverage.evaluate_api_coverage(_base_manifest(), root)
            self.assertTrue(
                any("untracked oracle gap: `demo-crate::new_uncovered_solver`" in f for f in rep2.findings)
            )
            self.assertTrue(
                any("untracked benchmark gap: `demo-crate::new_uncovered_solver`" in f for f in rep2.findings)
            )

            # Registering a covered item in tracked_oracle_gaps must fail as stale.
            rep3 = api_coverage.evaluate_api_coverage(
                _base_manifest(
                    tracked_oracle_gaps=[
                        "demo-crate::fast_kernel",
                        "demo-crate::new_uncovered_solver",
                    ],
                    tracked_bench_gaps=["demo-crate::new_uncovered_solver"],
                ),
                root,
            )
            self.assertTrue(
                any("stale tracked_oracle_gaps entry `demo-crate::fast_kernel`" in f for f in rep3.findings)
            )

    def test_pair_baseline_closure_does_not_count_as_linearspan_bench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/demo-crate/src/lib.rs",
                """
                pub fn my_op() {}
                pub fn only_in_baseline() {}
                """,
            )
            _write(
                root,
                "bench/oracles.rs",
                "fn check() { my_op(); only_in_baseline(); }\n",
            )
            _write(
                root,
                "bench/bench.rs",
                """
                fn run() {
                    pair(1, 4, 1, || { my_op(); }, || { only_in_baseline(); });
                }
                """,
            )
            rep = api_coverage.evaluate_api_coverage(_base_manifest(), root)
            self.assertIn("demo-crate::my_op", rep.bench_covered)
            self.assertIn("demo-crate::only_in_baseline", rep.bench_gaps)
            self.assertTrue(
                any("untracked benchmark gap: `demo-crate::only_in_baseline`" in f for f in rep.findings)
            )

    def test_oracle_helper_only_excludes_residual_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "crates/demo-crate/src/lib.rs", "pub fn helper_norm() {}\n")
            _write(root, "bench/oracles.rs", "fn check() { helper_norm(); }\n")
            _write(root, "bench/bench.rs", "fn run() {}\n")
            rep = api_coverage.evaluate_api_coverage(
                _base_manifest(
                    oracle_helper_only=["demo-crate::helper_norm"],
                    tracked_oracle_gaps=["demo-crate::helper_norm"],
                    tracked_bench_gaps=["demo-crate::helper_norm"],
                ),
                root,
            )
            self.assertEqual(rep.findings, [])
            self.assertIn("demo-crate::helper_norm", rep.oracle_gaps)

    def test_extreme_scale_ratchet_enforces_dual_polarity_and_rejects_false_credit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/demo-crate/src/lib.rs",
                """
                pub fn covered_f64() {}
                pub fn sibling_o1_f64() {}
                pub fn clamp_only_f64() {}
                pub fn single_polarity_f64() {}
                pub fn covered_f32() {}
                pub fn uncovered_f32() {}
                pub fn symbolic_order() {}
                """,
            )
            _write(
                root,
                "bench/oracles.rs",
                """
                fn kitchen_sink() {
                    for s in [1e-200_f64, 1e200_f64] {
                        let _ = s;
                        covered_f64();
                    }
                    // Sibling O(1) loop in same function must NOT inherit credit.
                    for i in 0..4 {
                        let _ = i;
                        sibling_o1_f64();
                    }
                    // Defensive denominator clamp `.max(1e-300)` + high literal must NOT count as low.
                    {
                        let big = 1e200_f64;
                        let _ = big / 1.0_f64.max(1e-300);
                        clamp_only_f64();
                    }
                    // Single polarity (low only, no high >= 1e154) must NOT count.
                    {
                        let tiny = 1e-200_f64;
                        let _ = tiny;
                        single_polarity_f64();
                    }
                    // f32 dual polarity (<= 1e-20 and >= 1e+20).
                    for s in [1e-25_f32, 1e25_f32] {
                        let _ = s;
                        covered_f32();
                    }
                    uncovered_f32();
                    symbolic_order();
                }
                """,
            )
            _write(
                root,
                "bench/bench.rs",
                """
                fn run() {
                    pair(1, 4, 1, || {
                        covered_f64();
                        sibling_o1_f64();
                        clamp_only_f64();
                        single_polarity_f64();
                        covered_f32();
                        uncovered_f32();
                        symbolic_order();
                    }, || {});
                }
                """,
            )
            rep = api_coverage.evaluate_api_coverage(
                _base_manifest(
                    enforce_extreme_scale=True,
                    extreme_scale_exempt_items=["demo-crate::symbolic_order"],
                ),
                root,
            )
            self.assertEqual(
                rep.extreme_scale_covered,
                ["demo-crate::covered_f32", "demo-crate::covered_f64"],
            )
            self.assertEqual(
                rep.extreme_scale_gaps,
                [
                    "demo-crate::clamp_only_f64",
                    "demo-crate::sibling_o1_f64",
                    "demo-crate::single_polarity_f64",
                    "demo-crate::uncovered_f32",
                ],
            )
            self.assertTrue(
                any(
                    "untracked extreme-scale oracle gap: `demo-crate::sibling_o1_f64`" in f
                    for f in rep.findings
                )
            )
            self.assertTrue(
                any(
                    "untracked extreme-scale oracle gap: `demo-crate::clamp_only_f64`" in f
                    for f in rep.findings
                )
            )
            self.assertTrue(
                any(
                    "untracked extreme-scale oracle gap: `demo-crate::single_polarity_f64`" in f
                    for f in rep.findings
                )
            )
            self.assertTrue(
                any(
                    "untracked extreme-scale oracle gap: `demo-crate::uncovered_f32`" in f
                    for f in rep.findings
                )
            )

            # Stale tracked extreme-scale gap must fail the monotonic ratchet.
            rep_stale = api_coverage.evaluate_api_coverage(
                _base_manifest(
                    enforce_extreme_scale=True,
                    extreme_scale_exempt_items=["demo-crate::symbolic_order"],
                    tracked_extreme_scale_gaps=[
                        "demo-crate::covered_f64",
                        "demo-crate::clamp_only_f64",
                        "demo-crate::sibling_o1_f64",
                        "demo-crate::single_polarity_f64",
                        "demo-crate::uncovered_f32",
                    ],
                ),
                root,
            )
            self.assertTrue(
                any(
                    "stale tracked_extreme_scale_gaps entry `demo-crate::covered_f64`" in f
                    for f in rep_stale.findings
                )
            )

    def test_function_pointer_extreme_scale_credit_and_local_shadow_rejection(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/demo-crate/src/lib.rs",
                "pub fn fn_ptr_target_f64(_x: &[f64], _y: &mut [f64]) {}\n"
                "pub fn shadowed_local_f64(_x: f64) -> f64 { 0.0 }\n",
            )
            _write(
                root,
                "bench/oracles.rs",
                "fn build_extreme() -> Vec<f64> {\n"
                "    vec![f64::MIN_POSITIVE, f64::MAX]\n"
                "}\n"
                "fn eval_pair(_xs: &[f64], _f: fn(&[f64], &mut [f64])) {}\n"
                "fn consume(_v: f64) {}\n"
                "pub fn run() {\n"
                "    let xs = build_extreme();\n"
                "    eval_pair(\n"
                "        &xs,\n"
                "        fn_ptr_target_f64,\n"
                "    );\n"
                "    let shadowed_local_f64 = 1.0_f64;\n"
                "    consume(shadowed_local_f64);\n"
                "}\n"
                "pub fn run_o1() {\n"
                "    shadowed_local_f64(1.0);\n"
                "}\n",
            )
            _write(
                root,
                "bench/bench.rs",
                "pub fn bench() {\n"
                "    let mut y = [0.0];\n"
                "    fn_ptr_target_f64(&[1.0], &mut y);\n"
                "    shadowed_local_f64(1.0);\n"
                "}\n",
            )
            rep = api_coverage.evaluate_api_coverage(
                _base_manifest(enforce_extreme_scale=True), root
            )
            self.assertIn("demo-crate::fn_ptr_target_f64", rep.extreme_scale_covered)
            self.assertIn("demo-crate::shadowed_local_f64", rep.extreme_scale_gaps)


if __name__ == "__main__":
    unittest.main()
