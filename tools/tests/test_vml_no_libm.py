"""Unit tests for the zero-OS-`libm` static source gate and binary auditor."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest

_POLICY_DIR = str(Path(__file__).resolve().parents[1] / "policy")
if _POLICY_DIR not in sys.path:
    sys.path.insert(0, _POLICY_DIR)

import check_policy
import check_vml_no_libm


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _make_ar(members: list[tuple[str, bytes]]) -> bytes:
    out = bytearray(b"!<arch>\n")
    for name, payload in members:
        name_field = f"{name}/".encode("ascii").ljust(16, b" ")[:16]
        hdr = (
            name_field
            + b"0".ljust(12, b" ")
            + b"0".ljust(6, b" ")
            + b"0".ljust(6, b" ")
            + b"100644".ljust(8, b" ")
            + str(len(payload)).encode("ascii").ljust(10, b" ")
            + b"`\n"
        )
        out.extend(hdr)
        out.extend(payload)
        if len(payload) & 1:
            out.append(0x0A)
    return bytes(out)


def _make_coff_obj(symbols: list[tuple[str, int, int]]) -> bytes:
    """Build a minimal valid x86-64 COFF `.obj` with `(name, section_num, storage_class)`."""
    strtab = bytearray(4)
    sym_bytes = bytearray()
    for name, sec_num, storage_class in symbols:
        raw = name.encode("ascii")
        if len(raw) <= 8:
            name_field = raw.ljust(8, b"\x00")
        else:
            off = len(strtab)
            strtab.extend(raw + b"\x00")
            name_field = struct.pack("<II", 0, off)
        sym_bytes.extend(name_field)
        sym_bytes.extend(struct.pack("<IhHBB", 0, sec_num, 0, storage_class, 0))
    struct.pack_into("<I", strtab, 0, len(strtab))
    sym_ptr = 20
    header = struct.pack("<HHIIIHH", 0x8664, 1, 0, sym_ptr, len(symbols), 0, 0)
    return header + bytes(sym_bytes) + bytes(strtab)


def _make_elf64_obj(symbols: list[tuple[str, int, int]]) -> bytes:
    """Build a minimal valid ELF64 LE `.o` with `(name, st_shndx, st_info)`."""
    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # STN_UNDEF null entry
    for name, shndx, info in symbols:
        off = len(strtab)
        strtab.extend(name.encode("ascii") + b"\x00")
        symtab.extend(struct.pack("<IBBHQQ", off, info, 0, shndx, 0, 16 if shndx else 0))
    shstrtab = b"\x00.strtab\x00.symtab\x00.shstrtab\x00"

    str_off = 64
    sym_off = str_off + len(strtab)
    shstr_off = sym_off + len(symtab)
    shoff = shstr_off + len(shstrtab)

    ehdr = (
        b"\x7fELF\x02\x01\x01"
        + bytes(9)
        + struct.pack("<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 4, 3)
    )
    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_str = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
    sh_sym = struct.pack("<IIQQQQIIQQ", 9, 2, 0, 0, sym_off, len(symtab), 1, 1, 8, 24)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 17, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    return ehdr + bytes(strtab) + bytes(symtab) + shstrtab + sh_null + sh_str + sh_sym + sh_shstr


class VmlNoLibmStaticGateTests(unittest.TestCase):
    def test_workspace_vml_passes_static_gate(self) -> None:
        res = check_policy.check_vml_no_libm(check_policy.REPO_ROOT)
        self.assertTrue(res.passed, "\n".join(res.findings))

    def test_detects_forbidden_methods_extern_and_unquarantined_mul_add(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/linearspan-vml/src/clean.rs",
                """
                /// Doc comment mentioning x.powi(2) and a.mul_add(b, c) must not trigger.
                pub fn ok(x: f64) -> f64 { x.sqrt() }
                #[cfg(test)]
                mod tests {
                    #[test]
                    fn t() { let _ = (1.0_f64).powi(2); let _ = (1.0_f64).mul_add(2.0, 3.0); }
                }
                """,
            )
            res_ok = check_policy.check_vml_no_libm(root)
            self.assertTrue(res_ok.passed, "\n".join(res_ok.findings))

            _write(
                root,
                "crates/linearspan-vml/src/bad.rs",
                """
                extern "C" { fn fma(a: f64, b: f64, c: f64) -> f64; }
                pub fn leak(x: f64) -> f64 { x.powi(3) + x.mul_add(2.0, 1.0) }
                """,
            )
            res_bad = check_policy.check_vml_no_libm(root)
            self.assertFalse(res_bad.passed)
            joined = "\n".join(res_bad.findings)
            self.assertIn("extern C/system", joined)
            self.assertIn(".powi(", joined)
            self.assertIn("unquarantined `.mul_add(`", joined)

    def test_quarantined_mul_add_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "crates/linearspan-vml/src/simd/scalar.rs",
                """
                fn f(a: f64, b: f64, c: f64) -> f64 {
                    #[cfg(any(target_feature = "fma", all(target_arch = "aarch64", target_feature = "neon")))]
                    { a.mul_add(b, c) }
                }
                """,
            )
            _write(
                root,
                "crates/linearspan-vml/src/simd/x86_avx2.rs",
                """
                #[inline]
                #[target_feature(enable = "fma")]
                fn x86_hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
                    a.mul_add(b, c)
                }
                """,
            )
            res = check_policy.check_vml_no_libm(root)
            self.assertTrue(res.passed, "\n".join(res.findings))


class VmlNoLibmBinaryAuditorTests(unittest.TestCase):
    def test_normalize_libm_symbol(self) -> None:
        self.assertEqual(check_vml_no_libm.normalize_libm_symbol("fma"), "fma")
        self.assertEqual(check_vml_no_libm.normalize_libm_symbol("__imp_fmaf"), "fmaf")
        self.assertEqual(check_vml_no_libm.normalize_libm_symbol("exp@GLIBC_2.2.5"), "exp")
        self.assertEqual(check_vml_no_libm.normalize_libm_symbol("__powidf2"), "__powidf2")
        self.assertIsNone(check_vml_no_libm.normalize_libm_symbol("soft_fma_f64"))
        self.assertIsNone(check_vml_no_libm.normalize_libm_symbol("memcpy"))

    def test_rlib_coff_clean_and_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_obj = _make_coff_obj(
                [
                    ("linearspan_vml_powi_f64", 1, 2),
                    ("soft_fma_f64", 1, 2),
                    ("memcpy", 0, 2),
                ]
            )
            clean_rlib = Path(tmp) / "liblinearspan_vml_clean.rlib"
            clean_rlib.write_bytes(_make_ar([("vml.0.rcgu.o", clean_obj)]))
            rep_clean = check_vml_no_libm.audit_binary(clean_rlib)
            self.assertTrue(rep_clean.passed)
            self.assertEqual(rep_clean.format, "rlib")
            self.assertEqual(
                check_vml_no_libm.main(["--binary", str(clean_rlib), "--strict", "--json"]),
                0,
            )

            dirty_obj = _make_coff_obj(
                [
                    ("linearspan_vml_powi_f64", 1, 2),
                    ("__imp_fma", 0, 2),
                    ("__powidf2", 0, 2),
                ]
            )
            dirty_rlib = Path(tmp) / "liblinearspan_vml_dirty.rlib"
            dirty_rlib.write_bytes(_make_ar([("vml.0.rcgu.o", dirty_obj)]))
            rep_dirty = check_vml_no_libm.audit_binary(dirty_rlib)
            self.assertFalse(rep_dirty.passed)
            self.assertEqual({f.symbol for f in rep_dirty.findings}, {"fma", "__powidf2"})
            self.assertEqual(
                check_vml_no_libm.main(["--binary", str(dirty_rlib), "--strict"]),
                1,
            )

    def test_rlib_elf64_clean_and_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_elf = _make_elf64_obj(
                [
                    ("_RNvC14linearspan_vml8powi_f64", 1, (1 << 4) | 2),
                    ("memcpy", 0, (1 << 4) | 2),
                ]
            )
            clean_rlib = Path(tmp) / "liblinearspan_vml_elf_clean.rlib"
            clean_rlib.write_bytes(_make_ar([("vml.0.rcgu.o", clean_elf)]))
            rep_clean = check_vml_no_libm.audit_binary(clean_rlib)
            self.assertTrue(rep_clean.passed)

            dirty_elf = _make_elf64_obj(
                [
                    ("_RNvC14linearspan_vml8powi_f64", 1, (1 << 4) | 2),
                    ("fmaf@GLIBC_2.2.5", 0, (1 << 4) | 2),
                    ("pow", 0, (1 << 4) | 2),
                ]
            )
            dirty_rlib = Path(tmp) / "liblinearspan_vml_elf_dirty.rlib"
            dirty_rlib.write_bytes(_make_ar([("vml.0.rcgu.o", dirty_elf)]))
            rep_dirty = check_vml_no_libm.audit_binary(dirty_rlib)
            self.assertFalse(rep_dirty.passed)
            self.assertEqual({f.symbol for f in rep_dirty.findings}, {"fmaf", "pow"})


if __name__ == "__main__":
    unittest.main()
