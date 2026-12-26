"""Unit tests for zero-build.rs runtime provenance, OSS sanitization, and snapshots."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import benchmark_ecosystem as eco
    from . import compare_benchmarks as compare
    from . import provenance as prov
else:
    import benchmark_ecosystem as eco
    import compare_benchmarks as compare
    import provenance as prov


class ProvenanceCollectionTests(unittest.TestCase):
    def test_collect_provenance_fields_and_oss_cleanliness(self):
        meta = prov.collect_provenance(allow_numpy_import=False)
        for key in (*prov.COMMON_FIELD_ORDER, *prov.PYTHON_FIELD_ORDER):
            self.assertIn(key, meta)
            self.assertIsInstance(meta[key], str)
            self.assertTrue(meta[key], f"empty value for {key}")

        header = prov.format_comment_header(meta)
        payload = json.dumps(meta, indent=2) + "\n"
        self.assertEqual(prov.find_oss_violations(header), [])
        self.assertEqual(prov.find_oss_violations(payload), [])
        prov.assert_oss_clean(header)
        prov.assert_oss_clean(payload)

        parsed_meta, data_lines = prov.parse_comment_header(header.splitlines())
        self.assertEqual(data_lines, [])
        self.assertEqual(parsed_meta, meta)

    def test_format_cpu_list(self):
        self.assertEqual(prov.format_cpu_list([2]), "2")
        self.assertEqual(prov.format_cpu_list([0, 1, 2, 3]), "0-3")
        self.assertEqual(prov.format_cpu_list([3, 1, 0, 2, 8, 9, 12]), "0-3,8-9,12")
        self.assertEqual(prov.format_cpu_list([]), "unknown")

    def test_sanitize_and_oss_violation_detection(self):
        # Construct synthetic negative fixtures dynamically so static repo scanners stay clean.
        bad_samples = [
            ("/" + "home/alice/LinearSpan", "unix-local-path"),
            ("/" + "Users/bob/project", "unix-local-path"),
            ("/" + "mnt/c/benchmarks", "unix-local-path"),
            ("/" + "opt/_internal/scipy_openblas/lib", "unix-local-path"),
            ("C:\\" + "Users\\carol\\bench", "windows-local-path"),
            ("D:/work/repo", "windows-local-path"),
            ("alice" + "@example.com", "email-address"),
            (".".join(["192", "168", "1", "10"]), "private-or-loopback-ipv4"),
            (".".join(["10", "20", "30", "40"]), "private-or-loopback-ipv4"),
            (".".join(["172", "16", "0", "5"]), "private-or-loopback-ipv4"),
            (".".join(["127", "0", "0", "1"]), "private-or-loopback-ipv4"),
            (".".join(["169", "254", "1", "2"]), "private-or-loopback-ipv4"),
            ("aa:bb:cc:dd:ee:ff", "mac-address"),
            ("AA-BB-CC-DD-EE-FF", "mac-address"),
            ("-----BEGIN " + "OPENSSH PRIVATE KEY-----", "secret-token"),
        ]
        for sample, expected_tag in bad_samples:
            with self.subTest(sample=sample):
                violations = prov.find_oss_violations(sample, check_runtime_identity=False)
                self.assertIn(expected_tag, violations)
                self.assertEqual(prov.sanitize_value(sample), "unknown")
                with self.assertRaises(ValueError):
                    prov.assert_oss_clean(sample, check_runtime_identity=False)

    def test_runtime_username_and_hostname_are_caught(self):
        with (
            patch.dict(prov.os.environ, {"USER": "zaphod_beeblebrox"}, clear=False),
            patch.object(prov.socket, "gethostname", return_value="heart-of-gold.local"),
        ):
            self.assertIn("runtime-username", prov.find_oss_violations("built by zaphod_beeblebrox"))
            self.assertIn("runtime-hostname", prov.find_oss_violations("host=heart-of-gold"))
            self.assertEqual(prov.sanitize_value("heart-of-gold"), "unknown")

    def test_legitimate_values_pass_sanitization(self):
        good_samples = [
            "2026-12-21T14:35:00+00:00",
            "rustc 1.94.0 (4a4ef493e 2026-03-02)",
            "Intel(R) Core(TM) Ultra 9 285H",
            "Linux 7.0.0-48-generic x86_64",
            "scipy-openblas 0.3.34.237.2 (OpenBLAS 0.3.34.237.2 USE64BITINT DYNAMIC_ARCH Haswell)",
            "0-3,8",
            "avx2,fma",
        ]
        for sample in good_samples:
            with self.subTest(sample=sample):
                self.assertEqual(prov.find_oss_violations(sample, check_runtime_identity=False), [])
                self.assertEqual(prov.sanitize_value(sample), sample)

    def test_openblas_info_excludes_local_paths(self):
        fake_cfg = {
            "Build Dependencies": {
                "blas": {
                    "name": "scipy-openblas",
                    "version": "0.3.34.237.2",
                    "include directory": "/" + "opt/_internal/include",
                    "lib directory": "/" + "home/builder/lib",
                    "openblas configuration": "OpenBLAS 0.3.34.237.2 Haswell",
                    "pc file directory": "/" + "project/.openblas",
                }
            }
        }
        fake_np = SimpleNamespace(__config__=SimpleNamespace(CONFIG=fake_cfg))
        with patch.dict(sys.modules, {"numpy": fake_np}):
            info = prov.collect_openblas_info(allow_numpy_import=False)
        self.assertIn("scipy-openblas", info)
        self.assertIn("0.3.34.237.2", info)
        self.assertNotIn("/opt/", info)
        self.assertNotIn("/home/", info)
        self.assertNotIn("/project/", info)
        prov.assert_oss_clean(info, check_runtime_identity=False)

    def test_openblas_info_reads_config_file_without_importing_numpy(self):
        with patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop("numpy", None)
            info = prov.collect_openblas_info(allow_numpy_import=False)
            self.assertNotIn("numpy", sys.modules)
        if prov.importlib.util.find_spec("numpy") is not None:
            self.assertNotEqual(info, "unknown")
            prov.assert_oss_clean(info)


class SnapshotTests(unittest.TestCase):
    def test_snapshot_dir_name_and_write_snapshot(self):
        meta = {
            "git_sha": "3572cd8abcde",
            "git_dirty": "false",
            "git_commit_date": "2026-12-21T14:35:00+00:00",
            "cpu_model": "Intel(R) Xeon(R) Gold",
            "arch": "x86_64",
            "os_kernel": "Linux 6.12.0 x86_64",
            "logical_cpus": "16",
            "cpu_affinity": "0-3",
            "scaling_governor": "performance",
            "isa_features": "sse4.2,avx,avx2,fma",
            "rustc_version": "rustc 1.94.0",
            "rayon_num_threads": "4",
            "openblas_num_threads": "1",
        }
        self.assertEqual(
            prov.snapshot_dir_name(meta, date_str="2026-12-21"),
            "2026-12-21_3572cd8abcde_x86_64",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "snapshots"
            tsv_text = prov.format_comment_header(meta) + "suite\tvalue\nfull\t1.0\n"
            snap_dir = prov.write_snapshot(
                {"full.tsv": tsv_text, "oracles.txt": "ALL PASS\n"},
                metadata=meta,
                base_dir=root,
                date_str="2026-12-21",
            )
            self.assertEqual(snap_dir, root / "2026-12-21_3572cd8abcde_x86_64")
            self.assertTrue((snap_dir / "metadata.json").is_file())
            self.assertTrue((snap_dir / "full.tsv").is_file())
            self.assertTrue((snap_dir / "oracles.txt").is_file())
            loaded = json.loads((snap_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["git_sha"], "3572cd8abcde")
            self.assertEqual(loaded["isa_features"], "sse4.2,avx,avx2,fma")

    def test_write_snapshot_rejects_pii_atomically(self):
        meta = {"git_sha": "abcdef123456", "arch": "x86_64"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "snapshots"
            with self.assertRaisesRegex(ValueError, "OSS-cleanliness"):
                prov.write_snapshot(
                    {"bad.tsv": "# leaked=/" + "home/alice/secret\n"},
                    metadata=meta,
                    base_dir=root,
                    date_str="2026-12-21",
                )
            self.assertFalse(root.exists())

    def test_benchmark_ecosystem_emits_provenance_header_and_metadata_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "linearspan-bench"
            binary.write_bytes(b"rust")
            meta_out = root / "metadata.json"
            argv = [
                "benchmark_ecosystem.py",
                "--binary",
                str(binary),
                "--metadata-json",
                str(meta_out),
            ]
            with (
                patch.object(eco.sys, "argv", argv),
                redirect_stdout(StringIO()) as out,
                patch.object(eco.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            ):
                self.assertEqual(eco.main(), 0)
            parsed_meta, data_lines = prov.parse_comment_header(out.getvalue().splitlines())
            self.assertEqual(parsed_meta.get("suite"), "ecosystem")
            self.assertIn("git_sha", parsed_meta)
            self.assertEqual(data_lines, ["\t".join(compare.ECOSYSTEM_HEADER)])
            self.assertTrue(meta_out.is_file())
            raw_json = meta_out.read_text(encoding="utf-8")
            prov.assert_oss_clean(raw_json)
            loaded = json.loads(raw_json)
            self.assertEqual(loaded["suite"], "ecosystem")
            self.assertNotIn(str(binary), raw_json)

    def test_cli_check_default_and_explicit_paths(self):
        meta = {
            "git_sha": "abcdef123456",
            "arch": "x86_64",
            "cpu_model": "Test CPU",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "snapshots"
            snap_dir = prov.write_snapshot(
                {"bench.tsv": "# git_sha=abcdef123456\nsuite\tval\nfull\t1\n"},
                metadata=meta,
                base_dir=root,
                date_str="2026-12-26",
            )
            # Zero-arg --check validates live provenance and --snapshots-dir files.
            with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                rc = prov.main(["--check", "--snapshots-dir", str(root)])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertIn("PASS: checked 2 file(s) (+ live provenance); 0 violations", out.getvalue())

            # Explicit file and directory paths work cleanly.
            with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                rc = prov.main(["--check", str(snap_dir)])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertIn("PASS: checked 2 file(s); 0 violations", out.getvalue())

            # Synthetic PII triggers failure on stderr and non-zero exit.
            bad_file = snap_dir / "leaked.tsv"
            bad_file.write_text("# path=/" + "home/alice/secret\n", encoding="utf-8")
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
                rc = prov.main(["--check", "--snapshots-dir", str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("unix-local-path", err.getvalue())

            # Missing path returns non-zero cleanly.
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
                rc = prov.main(["--check", str(root / "does-not-exist.tsv")])
            self.assertEqual(rc, 1)
            self.assertIn("path not found", err.getvalue())


if __name__ == "__main__":
    unittest.main()
