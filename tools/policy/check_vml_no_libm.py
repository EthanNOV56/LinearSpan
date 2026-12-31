#!/usr/bin/env python3
"""Binary symbol & transitive callgraph zero-OS-`libm` auditor for `linearspan-vml`.

Python 3.11+ stdlib ONLY (zero third-party packages). Supports:
  1. Rust `.rlib` archives (`ar`): Windows COFF `.obj` (standard & BigObj) symbol tables
     and Linux ELF64 `.o` `.symtab`, asserting 0 undefined OS-`libm` / compiler-rt math refs.
  2. Windows PE64 + sibling `.pdb` executables: parses `.idata` IAT imports, `.text` `FF 25`
     import thunks, PDB `S_PUB32` + DBI CGU attribution, and `.pdata` transitive callgraph
     starting from all `linearspan_vml` CGU and ThinLTO dispatch seeds.
  3. Linux ELF64 `.o`, executables, and shared objects: checks `SHN_UNDEF` symbols (`.o`)
     or `.rela.plt` / `.rela.dyn` / `.plt` transitive callgraph from `linearspan_vml` seeds.

Usage:
    python -B tools/policy/check_vml_no_libm.py --binary target/release/linearspan-bench.exe --strict
    python -B tools/policy/check_vml_no_libm.py --binary target/release/deps/liblinearspan_vml-*.rlib --strict --json
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
import dataclasses
import json
from pathlib import Path
import struct
import sys
from typing import Any

if __package__:
    from . import check_text_sizes as cts
else:
    _POLICY_DIR = str(Path(__file__).resolve().parent)
    if _POLICY_DIR not in sys.path:
        sys.path.insert(0, _POLICY_DIR)
    import check_text_sizes as cts

FORBIDDEN_LIBM_SYMBOLS: frozenset[str] = frozenset(
    {
        "fma",
        "fmaf",
        "fmal",
        "exp",
        "expf",
        "exp2",
        "exp2f",
        "expm1",
        "expm1f",
        "log",
        "logf",
        "log2",
        "log2f",
        "log10",
        "log10f",
        "log1p",
        "log1pf",
        "pow",
        "powf",
        "__powidf2",
        "__powisf2",
        "sin",
        "sinf",
        "cos",
        "cosf",
        "sincos",
        "sincosf",
        "tan",
        "tanf",
        "asin",
        "asinf",
        "acos",
        "acosf",
        "atan",
        "atanf",
        "atan2",
        "atan2f",
        "sinh",
        "sinhf",
        "cosh",
        "coshf",
        "tanh",
        "tanhf",
        "asinh",
        "asinhf",
        "acosh",
        "acoshf",
        "atanh",
        "atanhf",
        "erf",
        "erff",
        "erfc",
        "erfcf",
        "sqrt",
        "sqrtf",
        "hypot",
        "hypotf",
        "_hypot",
        "_hypotf",
        "cbrt",
        "cbrtf",
        "floor",
        "floorf",
        "ceil",
        "ceilf",
        "round",
        "roundf",
        "rint",
        "rintf",
        "nearbyint",
        "nearbyintf",
        "trunc",
        "truncf",
        "fmod",
        "fmodf",
        "remainder",
        "remainderf",
        "ldexp",
        "ldexpf",
        "frexp",
        "frexpf",
    }
)

COFF_BIGOBJ_CLSID = bytes.fromhex("c7a1ba0ee851994e98b24d841227b67c")
COFF_MACHINES = {0x8664, 0xAA64, 0x014C}


@dataclasses.dataclass
class LibmFinding:
    symbol: str
    raw_symbol: str
    source: str
    via: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class AuditReport:
    binary: str
    format: str
    vml_seed_count: int
    vml_reachable_count: int
    findings: list[LibmFinding] = dataclasses.field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {
            "binary": self.binary,
            "format": self.format,
            "passed": self.passed,
            "vml_seed_count": self.vml_seed_count,
            "vml_reachable_count": self.vml_reachable_count,
            "forbidden_count": len(self.findings),
            "findings": [
                {
                    "symbol": f.symbol,
                    "raw_symbol": f.raw_symbol,
                    "source": f.source,
                    "via": f.via,
                }
                for f in self.findings
            ],
        }


def normalize_libm_symbol(raw: str) -> str | None:
    """Return canonical forbidden OS-`libm` name if `raw` names one, else `None`."""
    s = raw.strip()
    if not s:
        return None
    for prefix in ("__imp_", "_imp_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    if "@" in s:
        s = s.split("@", 1)[0]
    if s in FORBIDDEN_LIBM_SYMBOLS:
        return s
    return None


def _decode_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    z = buf.find(b"\x00", offset)
    end = z if z != -1 else len(buf)
    return buf[offset:end].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# COFF `.obj` (standard & BigObj) and ELF64 `.o` undefined symbol scanners
# ---------------------------------------------------------------------------


def _scan_coff_obj(data: bytes, member_name: str) -> tuple[int, list[LibmFinding]]:
    """Return `(defined_sym_count, forbidden_undef_findings)` for a Windows COFF `.obj`."""
    if len(data) < 20:
        return 0, []
    sig1, sig2 = struct.unpack_from("<HH", data, 0)
    is_bigobj = sig1 == 0x0000 and sig2 == 0xFFFF and len(data) >= 56
    if is_bigobj:
        _ver, machine = struct.unpack_from("<HH", data, 4)
        if machine not in COFF_MACHINES:
            return 0, []
        sym_ptr, sym_count = struct.unpack_from("<II", data, 48)
        sym_size = 20
    else:
        machine = sig1
        if machine not in COFF_MACHINES:
            return 0, []
        sym_ptr, sym_count = struct.unpack_from("<II", data, 8)
        sym_size = 18

    if sym_ptr == 0 or sym_count == 0 or sym_ptr + sym_count * sym_size > len(data):
        return 0, []

    strtab_off = sym_ptr + sym_count * sym_size
    strtab = data[strtab_off:] if strtab_off < len(data) else b""

    defined = 0
    findings: list[LibmFinding] = []
    seen: set[str] = set()
    idx = 0
    while idx < sym_count:
        off = sym_ptr + idx * sym_size
        name_bytes = data[off : off + 8]
        z_hi, str_off = struct.unpack_from("<II", name_bytes, 0)
        if z_hi == 0:
            raw = _decode_cstr(strtab, str_off)
        else:
            raw = name_bytes.split(b"\x00", 1)[0].decode("utf-8", errors="replace")

        if is_bigobj:
            _val, sec_num, _ty, storage_class, num_aux = struct.unpack_from("<IiHBB", data, off + 8)
        else:
            _val, sec_num, _ty, storage_class, num_aux = struct.unpack_from("<IhHBB", data, off + 8)

        idx += 1 + num_aux
        if sec_num > 0 and storage_class in (2, 3):
            defined += 1
        elif sec_num == 0 and storage_class == 2:
            norm = normalize_libm_symbol(raw)
            if norm is not None and norm not in seen:
                seen.add(norm)
                findings.append(LibmFinding(symbol=norm, raw_symbol=raw, source=member_name))
    return defined, findings


def _scan_elf64_obj(data: bytes, member_name: str) -> tuple[int, list[LibmFinding]]:
    """Return `(defined_func_count, forbidden_undef_findings)` for an ELF64 `.o`."""
    if len(data) < 64 or data[:4] != cts.ELF_MAGIC or data[4] != 2 or data[5] != 1:
        return 0, []
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, _e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return 0, []

    shdrs: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            break
        shdrs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    defined = 0
    findings: list[LibmFinding] = []
    seen: set[str] = set()
    for s in shdrs:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        sh_off, sh_size, sh_link, sh_entsize = s[4], s[5], s[6], s[9]
        if sh_entsize < 24 or sh_link >= len(shdrs):
            continue
        str_sec = shdrs[sh_link]
        strtab = data[str_sec[4] : str_sec[4] + str_sec[5]]
        for off in range(sh_off, sh_off + sh_size - 23, sh_entsize):
            st_name, st_info, _other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                "<IBBHQQ", data, off
            )
            st_type = st_info & 0x0F
            st_bind = st_info >> 4
            if st_shndx != 0 and st_type == 2:
                defined += 1
            elif st_shndx == 0 and st_bind in (1, 2):
                raw = _decode_cstr(strtab, st_name)
                norm = normalize_libm_symbol(raw)
                if norm is not None and norm not in seen:
                    seen.add(norm)
                    findings.append(LibmFinding(symbol=norm, raw_symbol=raw, source=member_name))
    return defined, findings


def _audit_rlib(binary: Path, data: bytes) -> AuditReport:
    pos = len(cts.AR_MAGIC)
    gnu_names = b""
    members = 0
    defined_total = 0
    findings: list[LibmFinding] = []

    while pos + 60 <= len(data):
        hdr = data[pos : pos + 60]
        pos += 60
        name_raw = hdr[:16].decode("ascii", errors="replace").strip()
        size_s = hdr[48:58].decode("ascii", errors="replace").strip()
        try:
            msize = int(size_s)
        except ValueError:
            break
        member = data[pos : pos + msize]
        pos += msize + (msize & 1)

        if name_raw == "//":
            gnu_names = member
            continue
        if name_raw in ("/", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED"):
            continue
        if name_raw.startswith("#1/") and name_raw[3:].isdigit():
            nlen = int(name_raw[3:])
            mname = member[:nlen].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            member = member[nlen:]
        elif name_raw.startswith("/") and name_raw[1:].isdigit():
            no = int(name_raw[1:])
            end = gnu_names.find(b"/\n", no)
            if end == -1:
                end = gnu_names.find(b"\n", no)
            if end == -1:
                end = gnu_names.find(b"\x00", no)
            mname = gnu_names[no:end].decode("utf-8", errors="replace") if end != -1 else name_raw
        else:
            mname = name_raw.rstrip("/")

        if member.startswith(cts.ELF_MAGIC):
            members += 1
            d, f = _scan_elf64_obj(member, mname)
            defined_total += d
            findings.extend(f)
        elif len(member) >= 20:
            sig1, sig2 = struct.unpack_from("<HH", member, 0)
            if sig1 in COFF_MACHINES or (sig1 == 0x0000 and sig2 == 0xFFFF):
                members += 1
                d, f = _scan_coff_obj(member, mname)
                defined_total += d
                findings.extend(f)

    return AuditReport(
        binary=str(binary),
        format="rlib",
        vml_seed_count=members,
        vml_reachable_count=defined_total,
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Windows PE64 + PDB transitive callgraph zero-OS-`libm` auditor
# ---------------------------------------------------------------------------


def _parse_pe64_math_imports(data: bytes, sections: list[cts._PeSection]) -> dict[int, tuple[str, str]]:
    """Map PE64 IAT slot RVA -> `(raw_name, canonical_libm_name)` for forbidden math imports."""
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    opt_off = pe_off + 24
    num_rva_sizes = struct.unpack_from("<I", data, opt_off + 108)[0]
    if num_rva_sizes <= 1:
        return {}
    imp_rva, imp_size = struct.unpack_from("<II", data, opt_off + 112 + 1 * 8)
    if imp_rva == 0 or imp_size < 20:
        return {}
    imp_foff = cts._rva_to_file_off(sections, imp_rva)
    if imp_foff is None:
        return {}

    iat_math: dict[int, tuple[str, str]] = {}
    pos = imp_foff
    while pos + 20 <= len(data):
        orig_ft, _ts, _fwd, name_rva, first_thunk = struct.unpack_from("<5I", data, pos)
        pos += 20
        if orig_ft == 0 and name_rva == 0 and first_thunk == 0:
            break
        lookup_rva = orig_ft if orig_ft != 0 else first_thunk
        lookup_foff = cts._rva_to_file_off(sections, lookup_rva)
        if lookup_foff is None:
            continue
        idx = 0
        while lookup_foff + idx * 8 + 8 <= len(data):
            thunk = struct.unpack_from("<Q", data, lookup_foff + idx * 8)[0]
            if thunk == 0:
                break
            if (thunk & (1 << 63)) == 0:  # Import by name
                ibn_rva = thunk & 0x7FFF_FFFF
                ibn_foff = cts._rva_to_file_off(sections, ibn_rva)
                if ibn_foff is not None and ibn_foff + 2 < len(data):
                    raw_name = _decode_cstr(data, ibn_foff + 2)
                    norm = normalize_libm_symbol(raw_name)
                    if norm is not None:
                        iat_math[first_thunk + idx * 8] = (raw_name, norm)
            idx += 1
    return iat_math


def _scan_x86_64_edges(
    code: bytes,
    func_rva: int,
    valid_direct_targets: set[int],
    direct_forbidden: dict[int, tuple[str, str]],
    indirect_forbidden: dict[int, tuple[str, str]],
) -> tuple[set[int], list[tuple[str, str]]]:
    """Extract validated x86-64 direct callees (`E8`/`E9`) and indirect IAT math calls (`FF 15`/`FF 25`)."""
    callees: set[int] = set()
    hits: list[tuple[str, str]] = []
    n = len(code)
    i = 0
    while i < n:
        b = code[i]
        if b in (0xE8, 0xE9) and i + 5 <= n:
            rel = struct.unpack_from("<i", code, i + 1)[0]
            target = (func_rva + i + 5 + rel) & 0xFFFF_FFFF
            if target in direct_forbidden:
                hits.append(direct_forbidden[target])
            elif target in valid_direct_targets:
                callees.add(target)
        elif b == 0xFF and i + 6 <= n and code[i + 1] in (0x15, 0x25):
            disp = struct.unpack_from("<i", code, i + 2)[0]
            target = (func_rva + i + 6 + disp) & 0xFFFF_FFFF
            if target in indirect_forbidden:
                hits.append(indirect_forbidden[target])
        i += 1
    return callees, hits


def _audit_pe64(binary: Path, data: bytes) -> AuditReport:
    sections, pdb_hint = cts._parse_pe64(data)
    pdata = next((s for s in sections if s.name == ".pdata"), None)
    text_sec = next((s for s in sections if s.name == ".text"), None)
    if pdata is None or text_sec is None:
        raise ValueError("PE64 binary missing .pdata or .text section")

    pdb_path = cts._find_pdb_path(binary, pdb_hint)
    rva_to_sym: dict[int, str] = {}
    sec_contribs: list[tuple[int, int, str]] = []
    if pdb_path is not None:
        rva_to_sym, sec_contribs = cts._parse_pdb_dbi_and_pubs(pdb_path.read_bytes(), sections)
    contrib_starts = [c[0] for c in sec_contribs]

    def lookup_cgu(rva: int) -> str:
        idx = bisect.bisect_right(contrib_starts, rva) - 1
        if 0 <= idx < len(sec_contribs):
            lo, hi, mod = sec_contribs[idx]
            if lo <= rva < hi:
                return mod
        return ""

    iat_math = _parse_pe64_math_imports(data, sections)
    direct_forbidden: dict[int, tuple[str, str]] = {}

    # Map PDB `S_PUB32` symbols naming forbidden OS-`libm` routines.
    for rva, raw in rva_to_sym.items():
        norm = normalize_libm_symbol(raw)
        if norm is not None:
            if raw.startswith(("__imp_", "_imp_")):
                iat_math.setdefault(rva, (raw, norm))
            else:
                direct_forbidden[rva] = (raw, norm)

    # Scan `.text` for `FF 25 [rip+disp32]` import thunks jumping into `iat_math`.
    text_raw = data[text_sec.raw_ptr : text_sec.raw_ptr + text_sec.raw_size]
    if iat_math:
        pos = 0
        tlen = len(text_raw)
        while pos + 6 <= tlen:
            idx = text_raw.find(b"\xff\x25", pos)
            if idx == -1 or idx + 6 > tlen:
                break
            disp = struct.unpack_from("<i", text_raw, idx + 2)[0]
            thunk_rva = text_sec.virtual_addr + idx
            target = (thunk_rva + 6 + disp) & 0xFFFF_FFFF
            if target in iat_math:
                direct_forbidden[thunk_rva] = iat_math[target]
            pos = idx + 1

    # Collect `.pdata` functions.
    funcs: dict[int, tuple[int, str, str, str, str]] = {}
    pdata_end = pdata.raw_ptr + min(pdata.virtual_size, pdata.raw_size)
    for off in range(pdata.raw_ptr, pdata_end - 11, 12):
        begin_rva, end_rva, _unwind = struct.unpack_from("<III", data, off)
        if end_rva <= begin_rva:
            continue
        raw = rva_to_sym.get(begin_rva, f"sub_{begin_rva:x}")
        dem = cts.demangle_symbol(raw)
        cgu = lookup_cgu(begin_rva)
        crate = cts.infer_crate(dem, cgu)
        funcs[begin_rva] = (end_rva - begin_rva, raw, dem, cgu, crate)

    valid_starts = set(funcs.keys())
    detect_isa_rvas = {
        rva
        for rva, (_sz, _raw, dem, _cgu, _crate) in funcs.items()
        if "linearspan_vml::simd::detect_isa_tag" in dem
    }

    call_graph: dict[int, set[int]] = {}
    direct_hits: dict[int, list[tuple[str, str]]] = {}
    for rva, (size, _raw, _dem, _cgu, _crate) in funcs.items():
        foff = cts._rva_to_file_off(sections, rva)
        if foff is None or foff + size > len(data):
            continue
        callees, hits = _scan_x86_64_edges(
            data[foff : foff + size], rva, valid_starts, direct_forbidden, iat_math
        )
        call_graph[rva] = callees
        if hits:
            direct_hits[rva] = hits

    # Identify `linearspan_vml` seeds: CGU functions + ThinLTO VML dispatch callers.
    seeds: set[int] = set()
    for rva, (_sz, _raw, dem, _cgu, crate) in funcs.items():
        if crate == "linearspan_vml":
            seeds.add(rva)
        elif "linearspan_vml::" in dem and not dem.startswith("linearspan_bench::"):
            seeds.add(rva)
        elif (
            detect_isa_rvas
            and not dem.startswith("linearspan_bench::")
            and (call_graph.get(rva, set()) & detect_isa_rvas)
        ):
            seeds.add(rva)

    # BFS transitive closure over all reachable VML functions.
    parent: dict[int, int | None] = {rva: None for rva in seeds}
    queue: deque[int] = deque(sorted(seeds))
    while queue:
        cur = queue.popleft()
        for nxt in sorted(call_graph.get(cur, set())):
            if nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)

    findings: list[LibmFinding] = []
    seen_finding: set[tuple[int, str]] = set()
    for rva in sorted(parent.keys()):
        hits = direct_hits.get(rva)
        if not hits:
            continue
        path: list[str] = []
        node: int | None = rva
        while node is not None and len(path) < 12:
            path.append(funcs[node][2])
            node = parent[node]
        path.reverse()
        for raw_sym, norm in hits:
            key = (rva, norm)
            if key not in seen_finding:
                seen_finding.add(key)
                findings.append(
                    LibmFinding(
                        symbol=norm,
                        raw_symbol=raw_sym,
                        source=funcs[rva][2],
                        via=path,
                    )
                )

    return AuditReport(
        binary=str(binary),
        format="pe64-pdb" if pdb_path is not None else "pe64",
        vml_seed_count=len(seeds),
        vml_reachable_count=len(parent),
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Linux ELF64 (`.o`, executable, `.so`) zero-OS-`libm` auditor
# ---------------------------------------------------------------------------


def _audit_elf64(binary: Path, data: bytes) -> AuditReport:
    if len(data) < 64 or data[4] != 2 or data[5] != 1:
        raise ValueError("unsupported ELF format (expected ELF64 little-endian)")
    e_type = struct.unpack_from("<H", data, 16)[0]
    if e_type == 1:  # ET_REL (`.o`)
        defined, findings = _scan_elf64_obj(data, binary.name)
        return AuditReport(
            binary=str(binary),
            format="elf64-rel",
            vml_seed_count=1,
            vml_reachable_count=defined,
            findings=findings,
        )

    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shdrs: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        shdrs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    shstr_sec = shdrs[e_shstrndx] if e_shstrndx < len(shdrs) else None
    shstr = data[shstr_sec[4] : shstr_sec[4] + shstr_sec[5]] if shstr_sec else b""

    def sec_name(idx: int) -> str:
        if idx >= len(shdrs):
            return ""
        return _decode_cstr(shstr, shdrs[idx][0])

    # Parse `.symtab` and `.dynsym`
    funcs: dict[int, tuple[int, int, str, str]] = {}  # addr -> (size, shndx, raw, dem)
    symtab_by_sec: dict[int, list[tuple[str, int]]] = {}
    direct_forbidden: dict[int, tuple[str, str]] = {}

    for s_idx, s in enumerate(shdrs):
        if s[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        sh_off, sh_size, sh_link, sh_entsize = s[4], s[5], s[6], s[9]
        if sh_entsize < 24 or sh_link >= len(shdrs):
            continue
        str_sec = shdrs[sh_link]
        strtab = data[str_sec[4] : str_sec[4] + str_sec[5]]
        entries: list[tuple[str, int]] = []
        for off in range(sh_off, sh_off + sh_size - 23, sh_entsize):
            st_name, st_info, _other, st_shndx, st_val, st_sz = struct.unpack_from(
                "<IBBHQQ", data, off
            )
            raw = _decode_cstr(strtab, st_name)
            entries.append((raw, st_val))
            norm = normalize_libm_symbol(raw)
            if norm is not None and st_val != 0:
                direct_forbidden[st_val] = (raw, norm)
            if (st_info & 0x0F) == 2 and st_sz > 0 and st_shndx != 0 and raw:
                dem = cts.demangle_symbol(raw)
                funcs.setdefault(st_val, (st_sz, st_shndx, raw, dem))
        symtab_by_sec[s_idx] = entries

    # Parse `.rela.plt` / `.rela.dyn` to resolve GOT slots for forbidden math symbols.
    got_forbidden: dict[int, tuple[str, str]] = {}
    for s in shdrs:
        if s[1] != 4:  # SHT_RELA
            continue
        sh_off, sh_size, sh_link, sh_entsize = s[4], s[5], s[6], s[9]
        if sh_entsize < 24 or sh_link not in symtab_by_sec:
            continue
        syms = symtab_by_sec[sh_link]
        for off in range(sh_off, sh_off + sh_size - 23, sh_entsize):
            r_offset, r_info, _r_addend = struct.unpack_from("<QQq", data, off)
            sym_idx = r_info >> 32
            if 0 <= sym_idx < len(syms):
                raw = syms[sym_idx][0]
                norm = normalize_libm_symbol(raw)
                if norm is not None:
                    got_forbidden[r_offset] = (raw, norm)

    # Scan `.plt` / `.plt.sec` for `FF 25 [rip+disp32]` stubs jumping to `got_forbidden`.
    if got_forbidden:
        for idx, s in enumerate(shdrs):
            if sec_name(idx) not in (".plt", ".plt.sec"):
                continue
            plt_addr, plt_off, plt_size = s[3], s[4], s[5]
            plt_bytes = data[plt_off : plt_off + plt_size]
            pos = 0
            while pos + 6 <= len(plt_bytes):
                hit = plt_bytes.find(b"\xff\x25", pos)
                if hit == -1 or hit + 6 > len(plt_bytes):
                    break
                disp = struct.unpack_from("<i", plt_bytes, hit + 2)[0]
                stub_addr = plt_addr + hit
                target = (stub_addr + 6 + disp) & 0xFFFF_FFFF_FFFF_FFFF
                if target in got_forbidden:
                    # Include both the `jmp` instruction and an `endbr64` (4-byte) stub prefix.
                    direct_forbidden[stub_addr] = got_forbidden[target]
                    if hit >= 4 and plt_bytes[hit - 4 : hit] == b"\xf3\x0f\x1e\xfa":
                        direct_forbidden[stub_addr - 4] = got_forbidden[target]
                pos = hit + 1

    valid_starts = set(funcs.keys())
    detect_isa_addrs = {
        addr
        for addr, (_sz, _sh, _raw, dem) in funcs.items()
        if "linearspan_vml::simd::detect_isa_tag" in dem
    }

    call_graph: dict[int, set[int]] = {}
    direct_hits: dict[int, list[tuple[str, str]]] = {}
    for addr, (size, shndx, _raw, _dem) in funcs.items():
        if shndx >= len(shdrs):
            continue
        tsec = shdrs[shndx]
        rel = addr - tsec[3]
        foff = tsec[4] + rel
        if rel < 0 or foff + size > len(data):
            continue
        callees, hits = _scan_x86_64_edges(
            data[foff : foff + size], addr, valid_starts, direct_forbidden, got_forbidden
        )
        call_graph[addr] = callees
        if hits:
            direct_hits[addr] = hits

    seeds: set[int] = set()
    for addr, (_sz, _sh, _raw, dem) in funcs.items():
        if "linearspan_vml::" in dem and not dem.startswith("linearspan_bench::"):
            seeds.add(addr)
        elif (
            detect_isa_addrs
            and not dem.startswith("linearspan_bench::")
            and (call_graph.get(addr, set()) & detect_isa_addrs)
        ):
            seeds.add(addr)

    parent: dict[int, int | None] = {addr: None for addr in seeds}
    queue: deque[int] = deque(sorted(seeds))
    while queue:
        cur = queue.popleft()
        for nxt in sorted(call_graph.get(cur, set())):
            if nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)

    findings: list[LibmFinding] = []
    seen_finding: set[tuple[int, str]] = set()
    for addr in sorted(parent.keys()):
        hits = direct_hits.get(addr)
        if not hits:
            continue
        path: list[str] = []
        node: int | None = addr
        while node is not None and len(path) < 12:
            path.append(funcs[node][3])
            node = parent[node]
        path.reverse()
        for raw_sym, norm in hits:
            key = (addr, norm)
            if key not in seen_finding:
                seen_finding.add(key)
                findings.append(
                    LibmFinding(symbol=norm, raw_symbol=raw_sym, source=funcs[addr][3], via=path)
                )

    return AuditReport(
        binary=str(binary),
        format="elf64",
        vml_seed_count=len(seeds),
        vml_reachable_count=len(parent),
        findings=findings,
    )


def audit_binary(binary: Path) -> AuditReport:
    """Audit a `.rlib`, Windows PE64 (+ `.pdb`), or Linux ELF64 artifact for OS-`libm` leaks."""
    data = binary.read_bytes()
    if data.startswith(cts.AR_MAGIC):
        return _audit_rlib(binary, data)
    if data[:2] == b"MZ":
        return _audit_pe64(binary, data)
    if data[:4] == cts.ELF_MAGIC:
        return _audit_elf64(binary, data)
    if len(data) >= 20:
        sig1, sig2 = struct.unpack_from("<HH", data, 0)
        if sig1 in COFF_MACHINES or (sig1 == 0x0000 and sig2 == 0xFFFF):
            defined, findings = _scan_coff_obj(data, binary.name)
            return AuditReport(
                binary=str(binary),
                format="coff-obj",
                vml_seed_count=1,
                vml_reachable_count=defined,
                findings=findings,
            )
    raise ValueError(f"unsupported binary format for {binary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit linearspan-vml binary artifacts for forbidden OS-libm imports/calls."
    )
    parser.add_argument(
        "--binary", required=True, type=Path, help="Path to .rlib, PE64 .exe, or ELF64 binary"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any forbidden OS-libm symbol is referenced or reachable",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    args = parser.parse_args(argv)

    if not args.binary.is_file():
        print(f"error: binary not found: {args.binary}", file=sys.stderr)
        return 2

    report = audit_binary(args.binary)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(
            f"=== LinearSpan VML Zero-OS-libm Audit ({report.format}) ===\n"
            f"Binary: {report.binary} | Status: {status} | "
            f"Seeds: {report.vml_seed_count} | Reachable: {report.vml_reachable_count} | "
            f"Forbidden OS-libm hits: {len(report.findings)}"
        )
        for finding in report.findings[:30]:
            via_s = f" via {' -> '.join(finding.via)}" if finding.via else ""
            print(f"  - [{finding.symbol}] raw={finding.raw_symbol} in {finding.source}{via_s}")

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
