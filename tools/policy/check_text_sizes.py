#!/usr/bin/env python3
"""Advisory `.text` function-size auditor for LinearSpan binaries (Issue #53).

Python 3.11+ stdlib ONLY (zero third-party packages). Uses a 2-tier reader:
  Tier 1: Probes `<sysroot>/lib/rustlib/<host>/bin/llvm-nm` and `PATH` `llvm-nm`/`nm`.
  Tier 2: Pure-Python binary parser supporting:
    - Windows PE64 `.pdata` (`<III`) joined with sibling `.pdb` MSF v7 (DBI CGUs +
      `S_PUB32` `0x110E` + `.text` `call fma` `SW_FMA`/`HW_VEC` tagger + caller lookup).
    - Linux ELF64 `.symtab` / `.dynsym` `STT_FUNC` `st_size` (and `.rlib` `ar` archives).
    - Pure-Python Rust v0 (`_R...`) and legacy (`_ZN...E`) symbol demangler.

By default, filters to `linearspan*` non-bench symbols, prints a ranked table, flags
symbols exceeding `--warn-kib` / `--max-kib`, and exits `0` (advisory) unless `--strict`
is passed and at least one filtered symbol exceeds `--max-kib`.

Usage:
    python3 tools/policy/check_text_sizes.py --binary target/release/linearspan-bench.exe
    python3 tools/policy/check_text_sizes.py --binary target/release/linearspan-bench --top 30 --max-kib 64 --json
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

MSF7_MAGIC = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\x00\x00\x00"
ELF_MAGIC = b"\x7fELF"
AR_MAGIC = b"!<arch>\n"

LEGACY_ESCAPES: dict[str, str] = {
    "$SP$": "@",
    "$BP$": "*",
    "$RF$": "&",
    "$LT$": "<",
    "$GT$": ">",
    "$LP$": "(",
    "$RP$": ")",
    "$C$": ",",
    "$u20$": " ",
    "$u27$": "'",
    "$u3b$": ";",
    "$u5b$": "[",
    "$u5d$": "]",
    "$u7b$": "{",
    "$u7d$": "}",
    "$u7e$": "~",
}
RE_HASH_SUFFIX = re.compile(r"::h[0-9a-f]{16}$")
RE_LINEARSPAN_CRATE = re.compile(r"\b(linearspan(?:_[a-z0-9]+)?)\b")
RE_CGU_CRATE = re.compile(r"([A-Za-z0-9_-]+)\.[0-9a-f]+-cgu\.\d+")


@dataclasses.dataclass
class FuncSymbol:
    raw_name: str
    demangled: str
    size: int
    rva: int = 0
    tag: str = "STD"
    cgu: str = ""
    crate: str = ""


# ---------------------------------------------------------------------------
# Pure-Python Rust legacy (`_ZN...E`) & v0 (`_R...`) symbol demangler
# ---------------------------------------------------------------------------


def _demangle_legacy(sym: str) -> str:
    s = sym[3:] if sym.startswith("_ZN") else sym[2:]
    parts: list[str] = []
    pos = 0
    end = len(s)
    while pos < end and s[pos] != "E":
        n_start = pos
        while pos < end and s[pos].isdigit():
            pos += 1
        if pos == n_start:
            return sym
        length = int(s[n_start:pos])
        seg = s[pos : pos + length]
        pos += length
        for esc, rep in LEGACY_ESCAPES.items():
            if esc in seg:
                seg = seg.replace(esc, rep)
        seg = seg.replace("..", "::")
        if seg.startswith("_"):
            seg = seg[1:]
        parts.append(seg)
    if not parts:
        return sym
    joined = "::".join(parts)
    return RE_HASH_SUFFIX.sub("", joined)


class _RustV0Demangler:
    """Compact RFC 2603 Rust v0 path/ident demangler (stdlib only)."""

    def __init__(self, sym: str) -> None:
        self.s = sym
        self.n = len(sym)
        self.pos = 2  # skip `_R`

    def _peek(self) -> str:
        return self.s[self.pos] if self.pos < self.n else ""

    def _take(self) -> str:
        if self.pos >= self.n:
            raise ValueError("unexpected EOF")
        ch = self.s[self.pos]
        self.pos += 1
        return ch

    def _dec(self) -> int:
        if self._peek() == "0":
            self.pos += 1
            return 0
        start = self.pos
        while self.pos < self.n and self.s[self.pos].isdigit():
            self.pos += 1
        if self.pos == start:
            raise ValueError("expected decimal")
        return int(self.s[start : self.pos])

    def _base62(self) -> int:
        if self._peek() == "_":
            self.pos += 1
            return 0
        val = 0
        while self.pos < self.n:
            ch = self._take()
            if ch == "_":
                return val + 1
            if "0" <= ch <= "9":
                d = ord(ch) - 48
            elif "a" <= ch <= "z":
                d = ord(ch) - 97 + 10
            elif "A" <= ch <= "Z":
                d = ord(ch) - 65 + 36
            else:
                raise ValueError(f"bad base62 char {ch!r}")
            val = val * 62 + d
        raise ValueError("unterminated base62")

    def _opt_disambiguator(self) -> int:
        if self._peek() == "s":
            self.pos += 1
            return self._base62() + 1
        return 0

    def _ident(self) -> str:
        is_puny = False
        if self._peek() == "u":
            is_puny = True
            self.pos += 1
        length = self._dec()
        if self._peek() == "_":
            self.pos += 1
        if self.pos + length > self.n:
            raise ValueError("ident out of bounds")
        raw = self.s[self.pos : self.pos + length]
        self.pos += length
        if is_puny:
            try:
                return raw.replace("_", "-").encode("ascii").decode("punycode")
            except UnicodeError:
                return raw
        return raw

    def _backref(self, fn: Any) -> str:
        off = self._base62()
        saved = self.pos
        target = 2 + off
        if target >= saved:
            raise ValueError("forward backref")
        self.pos = target
        try:
            return fn()
        finally:
            self.pos = saved

    def _skip_const(self) -> str:
        tag = self._take()
        if tag == "B":
            return self._backref(self._skip_const)
        if tag == "p":
            return "_"
        self._type()
        if tag in ("h", "t", "m", "y", "o", "a", "s", "l", "x", "n", "i", "j", "b", "c"):
            neg = False
            if self._peek() == "n":
                neg = True
                self.pos += 1
            start = self.pos
            while self.pos < self.n and self.s[self.pos] != "_":
                self.pos += 1
            hex_s = self.s[start : self.pos]
            if self._peek() == "_":
                self.pos += 1
            if tag == "b":
                return "true" if hex_s == "1" else "false"
            if hex_s:
                try:
                    v = int(hex_s, 16)
                    return f"-{v}" if neg else str(v)
                except ValueError:
                    return hex_s
            return "0"
        return "?"

    def _type(self) -> str:
        tag = self._take()
        basic = {
            "a": "i8",
            "b": "bool",
            "c": "char",
            "d": "f64",
            "e": "str",
            "f": "f32",
            "h": "u8",
            "i": "isize",
            "j": "usize",
            "l": "i32",
            "m": "u32",
            "n": "i128",
            "o": "u128",
            "s": "i16",
            "t": "u16",
            "u": "()",
            "v": "...",
            "x": "i64",
            "y": "u64",
            "z": "!",
            "p": "_",
        }
        if tag in basic:
            return basic[tag]
        if tag == "B":
            return self._backref(self._type)
        if tag == "A":
            t = self._type()
            c = self._skip_const()
            return f"[{t}; {c}]"
        if tag == "S":
            return f"[{self._type()}]"
        if tag == "T":
            elems: list[str] = []
            while self._peek() and self._peek() != "E":
                elems.append(self._type())
            if self._peek() == "E":
                self.pos += 1
            return "(" + ", ".join(elems) + ")"
        if tag in ("R", "Q"):
            if self._peek() == "L":
                self.pos += 1
                self._base62()
            inner = self._type()
            return f"&mut {inner}" if tag == "Q" else f"&{inner}"
        if tag in ("P", "O"):
            inner = self._type()
            return f"*mut {inner}" if tag == "O" else f"*const {inner}"
        if tag == "F":
            if self._peek() == "G":
                self.pos += 1
                self._base62()
            if self._peek() == "U":
                self.pos += 1
            if self._peek() == "K":
                self.pos += 1
                if self._peek() == "C":
                    self.pos += 1
                else:
                    self._ident()
            args: list[str] = []
            while self._peek() and self._peek() != "E":
                args.append(self._type())
            if self._peek() == "E":
                self.pos += 1
            ret = self._type()
            return f"fn({', '.join(args)}) -> {ret}"
        if tag == "D":
            if self._peek() == "G":
                self.pos += 1
                self._base62()
            preds: list[str] = []
            while self._peek() and self._peek() != "E":
                preds.append(self._path())
                while self._peek() == "p":
                    self.pos += 1
                    self._ident()
                    self._type()
            if self._peek() == "E":
                self.pos += 1
            if self._peek() == "L":
                self.pos += 1
                self._base62()
            return "dyn " + " + ".join(preds[:2])
        self.pos -= 1
        return self._path()

    def _generic_arg(self) -> str:
        ch = self._peek()
        if ch == "L":
            self.pos += 1
            self._base62()
            return "'_"
        if ch == "K":
            self.pos += 1
            return self._skip_const()
        return self._type()

    def _path(self) -> str:
        tag = self._take()
        if tag == "B":
            return self._backref(self._path)
        if tag == "C":
            self._opt_disambiguator()
            return self._ident()
        if tag == "N":
            ns = self._take()
            parent = self._path()
            dis = self._opt_disambiguator()
            name = self._ident()
            if ns == "C":
                return f"{parent}::{{closure#{dis}}}" if not name else f"{parent}::{name}::{{closure#{dis}}}"
            if ns == "S":
                return f"{parent}::{{shim:{name}#{dis}}}"
            return f"{parent}::{name}" if name else parent
        if tag == "M":
            self._opt_disambiguator()
            self._path()
            ty = self._type()
            return f"<{ty}>"
        if tag == "X":
            self._opt_disambiguator()
            self._path()
            ty = self._type()
            tr = self._path()
            return f"<{ty} as {tr}>"
        if tag == "Y":
            ty = self._type()
            tr = self._path()
            return f"<{ty} as {tr}>"
        if tag == "I":
            base = self._path()
            args: list[str] = []
            while self._peek() and self._peek() != "E":
                args.append(self._generic_arg())
            if self._peek() == "E":
                self.pos += 1
            short = [a for a in args if a != "'_"]
            return f"{base}<{', '.join(short)}>" if short else base
        raise ValueError(f"unknown v0 path tag {tag!r}")

    def demangle(self) -> str:
        return self._path()


def demangle_symbol(sym: str) -> str:
    s = sym.strip()
    if s.startswith("."):
        s = s[1:]
    if s.startswith("_R"):
        try:
            return _RustV0Demangler(s).demangle()
        except Exception:
            return s
    if s.startswith(("_ZN", "ZN")) and s.endswith("E"):
        return _demangle_legacy(s)
    return s


def infer_crate(demangled: str, cgu: str) -> str:
    if not demangled.startswith("sub_"):
        m = RE_LINEARSPAN_CRATE.search(demangled)
        if m:
            return m.group(1)
    if cgu:
        base = Path(cgu).name
        mc = RE_CGU_CRATE.search(base)
        if mc:
            return mc.group(1).replace("-", "_")
        matches = RE_LINEARSPAN_CRATE.findall(base.replace("-", "_"))
        if matches:
            return matches[-1]
    m = RE_LINEARSPAN_CRATE.search(demangled)
    if m:
        return m.group(1)
    head = demangled.lstrip("<").split("::", 1)[0].split("<", 1)[0]
    return head[:32]


def is_linearspan_non_bench(sym: FuncSymbol) -> bool:
    crate_norm = sym.crate.replace("-", "_")
    if crate_norm == "linearspan_bench":
        return False
    if crate_norm.startswith("linearspan"):
        return True
    if "linearspan_bench" in sym.demangled:
        return False
    return "linearspan_" in sym.demangled or "linearspan::" in sym.demangled


# ---------------------------------------------------------------------------
# Tier 1: `<sysroot>/lib/rustlib/<host>/bin/llvm-nm` + `PATH` `llvm-nm`/`nm`
# ---------------------------------------------------------------------------


def _find_nm_tool() -> list[str] | None:
    candidates: list[Path] = []
    rustc = shutil.which("rustc")
    if rustc:
        try:
            sysroot = subprocess.check_output(
                [rustc, "--print", "sysroot"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            vv = subprocess.check_output(
                [rustc, "-vV"], text=True, stderr=subprocess.DEVNULL
            )
            host = ""
            for line in vv.splitlines():
                if line.startswith("host:"):
                    host = line.split(":", 1)[1].strip()
                    break
            if sysroot and host:
                bindir = Path(sysroot) / "lib" / "rustlib" / host / "bin"
                for exe in ("llvm-nm.exe", "llvm-nm"):
                    p = bindir / exe
                    if p.is_file():
                        candidates.append(p)
        except OSError:
            pass
    for tool in ("llvm-nm", "nm"):
        found = shutil.which(tool)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        return [str(cand)]
    return None


def _read_via_nm(binary: Path) -> list[FuncSymbol] | None:
    tool = _find_nm_tool()
    if not tool:
        return None
    cmd = [*tool, "--print-size", "--size-sort", "--radix=d", str(binary)]
    res = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    out: list[FuncSymbol] = []
    for line in res.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        addr_s, size_s, kind, raw = parts
        if kind not in ("T", "t", "W", "w"):
            continue
        try:
            addr = int(addr_s, 10)
            size = int(size_s, 10)
        except ValueError:
            continue
        if size <= 0:
            continue
        dem = demangle_symbol(raw)
        out.append(
            FuncSymbol(
                raw_name=raw,
                demangled=dem,
                size=size,
                rva=addr,
                tag="NM",
                crate=infer_crate(dem, ""),
            )
        )
    return out if out else None


# ---------------------------------------------------------------------------
# Tier 2A: Pure-Python Windows PE64 `.pdata` + sibling `.pdb` MSF v7 parser
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _PeSection:
    name: str
    virtual_size: int
    virtual_addr: int
    raw_size: int
    raw_ptr: int


def _parse_pe64(data: bytes) -> tuple[list[_PeSection], str | None]:
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE binary")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError("missing PE signature")
    _machine, num_sec, _ts, _sym_p, _sym_n, opt_size, _chars = struct.unpack_from(
        "<HHIIIHH", data, pe_off + 4
    )
    opt_off = pe_off + 24
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    if opt_magic != 0x20B:
        raise ValueError(f"unsupported PE optional header magic 0x{opt_magic:x} (expected PE32+)")

    num_rva_sizes = struct.unpack_from("<I", data, opt_off + 108)[0]
    debug_rva = debug_size = 0
    if num_rva_sizes > 6:
        debug_rva, debug_size = struct.unpack_from("<II", data, opt_off + 112 + 6 * 8)

    sec_off = opt_off + opt_size
    sections: list[_PeSection] = []
    for i in range(num_sec):
        off = sec_off + i * 40
        raw_name = data[off : off + 8].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append(_PeSection(raw_name, vsize, vaddr, rsize, rptr))

    pdb_hint: str | None = None
    if debug_rva and debug_size >= 28:
        debug_file_off = _rva_to_file_off(sections, debug_rva)
        if debug_file_off is not None:
            for d_off in range(debug_file_off, debug_file_off + debug_size - 27, 28):
                _c, _t, _mj, _mn, dtype, dsz, _arva, dptr = struct.unpack_from("<IIHHIIII", data, d_off)
                if dtype == 2 and dsz >= 24 and dptr + dsz <= len(data):
                    cv = data[dptr : dptr + dsz]
                    if cv[:4] == b"RSDS":
                        pdb_bytes = cv[24:].split(b"\x00", 1)[0]
                        pdb_hint = pdb_bytes.decode("utf-8", errors="replace")
                        break
    return sections, pdb_hint


def _rva_to_file_off(sections: list[_PeSection], rva: int) -> int | None:
    for s in sections:
        span = max(s.virtual_size, s.raw_size)
        if s.virtual_addr <= rva < s.virtual_addr + span:
            rel = rva - s.virtual_addr
            if rel < s.raw_size:
                return s.raw_ptr + rel
    return None


def _read_pdb_streams(pdb_data: bytes) -> list[bytes]:
    if not pdb_data.startswith(MSF7_MAGIC):
        raise ValueError("not an MSF v7 PDB file")
    block_size, _free_map, _num_blocks, num_dir_bytes, _unk, block_map_addr = struct.unpack_from(
        "<6I", pdb_data, 32
    )
    dir_blocks_count = math.ceil(num_dir_bytes / block_size)
    dir_block_nums = struct.unpack_from(
        f"<{dir_blocks_count}I", pdb_data, block_map_addr * block_size
    )
    dir_buf = bytearray()
    for blk in dir_block_nums:
        start = blk * block_size
        dir_buf.extend(pdb_data[start : start + block_size])
    dir_bytes = bytes(dir_buf[:num_dir_bytes])

    pos = 0
    (num_streams,) = struct.unpack_from("<I", dir_bytes, pos)
    pos += 4
    stream_sizes = struct.unpack_from(f"<{num_streams}I", dir_bytes, pos)
    pos += 4 * num_streams

    streams: list[bytes] = []
    for sz in stream_sizes:
        if sz == 0 or sz == 0xFFFF_FFFF:
            streams.append(b"")
            continue
        nblk = math.ceil(sz / block_size)
        blks = struct.unpack_from(f"<{nblk}I", dir_bytes, pos)
        pos += 4 * nblk
        buf = bytearray()
        for b in blks:
            st = b * block_size
            buf.extend(pdb_data[st : st + block_size])
        streams.append(bytes(buf[:sz]))
    return streams


def _parse_pdb_dbi_and_pubs(
    pdb_data: bytes, sections: list[_PeSection]
) -> tuple[dict[int, str], list[tuple[int, int, str]]]:
    streams = _read_pdb_streams(pdb_data)
    if len(streams) <= 3 or len(streams[3]) < 64:
        return {}, []
    dbi = streams[3]
    sym_record_stream = struct.unpack_from("<H", dbi, 20)[0]
    mod_info_size, sec_contrib_size = struct.unpack_from("<ii", dbi, 24)

    # Parse DBI Module Info substream -> list of module (CGU/obj) names
    mod_names: list[str] = []
    mpos = 64
    mend = 64 + max(mod_info_size, 0)
    while mpos + 64 <= mend and mpos + 64 <= len(dbi):
        name_start = mpos + 64
        z1 = dbi.find(b"\x00", name_start, mend)
        if z1 == -1:
            break
        mod_name = dbi[name_start:z1].decode("utf-8", errors="replace")
        z2 = dbi.find(b"\x00", z1 + 1, mend)
        if z2 == -1:
            break
        obj_name = dbi[z1 + 1 : z2].decode("utf-8", errors="replace")
        mod_names.append(mod_name or obj_name)
        mpos = (z2 + 1 + 3) & ~3

    # Parse Section Contribution substream -> sorted (begin_rva, end_rva, mod_name)
    sec_contribs: list[tuple[int, int, str]] = []
    sc_pos = mend
    sc_end = sc_pos + max(sec_contrib_size, 0)
    if sc_pos + 4 <= sc_end and sc_end <= len(dbi):
        ver = struct.unpack_from("<I", dbi, sc_pos)[0]
        sc_pos += 4
        entry_sz = 32 if ver == 0xF131_51E4 else 28
        while sc_pos + entry_sz <= sc_end:
            seg, _pad, off, size, _chars, mod_idx = struct.unpack_from("<HHiiIh", dbi, sc_pos)
            sc_pos += entry_sz
            if 1 <= seg <= len(sections) and size > 0 and 0 <= mod_idx < len(mod_names):
                rva = sections[seg - 1].virtual_addr + off
                sec_contribs.append((rva, rva + size, mod_names[mod_idx]))
    sec_contribs.sort(key=lambda x: x[0])

    # Parse global symbol record stream for `S_PUB32` (`0x110E`)
    rva_to_sym: dict[int, str] = {}
    if sym_record_stream < len(streams):
        srec = streams[sym_record_stream]
        pos = 0
        slen = len(srec)
        while pos + 4 <= slen:
            rec_len, rec_kind = struct.unpack_from("<HH", srec, pos)
            rec_end = pos + 2 + rec_len
            if rec_len < 2 or rec_end > slen:
                break
            if rec_kind == 0x110E and rec_end >= pos + 15:
                _flags, off, seg = struct.unpack_from("<IIH", srec, pos + 4)
                z = srec.find(b"\x00", pos + 14, rec_end)
                if z != -1 and 1 <= seg <= len(sections):
                    name = srec[pos + 14 : z].decode("utf-8", errors="replace")
                    rva = sections[seg - 1].virtual_addr + off
                    rva_to_sym.setdefault(rva, name)
            pos = rec_end
    return rva_to_sym, sec_contribs


def _tag_x86_64_text(
    code: bytes, func_rva: int, fma_rvas: set[int]
) -> tuple[str, list[int]]:
    """Scan x86-64 `.text` slice for `call fma` (`SW_FMA`) and VEX/EVEX (`HW_VEC`)."""
    has_sw_fma = False
    has_hw_vec = False
    callees: list[int] = []
    n = len(code)
    i = 0
    while i < n:
        b = code[i]
        if b in (0xE8, 0xE9) and i + 5 <= n:
            rel = struct.unpack_from("<i", code, i + 1)[0]
            target = (func_rva + i + 5 + rel) & 0xFFFF_FFFF
            callees.append(target)
            if target in fma_rvas:
                has_sw_fma = True
        elif b in (0xC4, 0xC5, 0x62) and i + 3 < n:
            has_hw_vec = True
        i += 1
    tag = "SW_FMA" if has_sw_fma else ("HW_VEC" if has_hw_vec else "SCALAR")
    return tag, callees


def _find_pdb_path(binary: Path, pdb_hint: str | None) -> Path | None:
    candidates: list[Path] = []
    if pdb_hint:
        hint_path = Path(pdb_hint)
        candidates.append(binary.parent / hint_path.name)
        if hint_path.is_absolute():
            candidates.append(hint_path)
    candidates.append(binary.with_suffix(".pdb"))
    candidates.append(binary.parent / f"{binary.stem.replace('-', '_')}.pdb")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _read_pe64_native(binary: Path, data: bytes) -> list[FuncSymbol]:
    sections, pdb_hint = _parse_pe64(data)
    pdata = next((s for s in sections if s.name == ".pdata"), None)
    text_sec = next((s for s in sections if s.name == ".text"), None)
    if pdata is None:
        raise ValueError("PE64 binary missing .pdata section")

    pdb_path = _find_pdb_path(binary, pdb_hint)

    rva_to_sym: dict[int, str] = {}
    sec_contribs: list[tuple[int, int, str]] = []
    if pdb_path is not None:
        rva_to_sym, sec_contribs = _parse_pdb_dbi_and_pubs(pdb_path.read_bytes(), sections)
    contrib_starts = [c[0] for c in sec_contribs]

    def lookup_cgu(rva: int) -> str:
        idx = bisect.bisect_right(contrib_starts, rva) - 1
        if 0 <= idx < len(sec_contribs):
            lo, hi, mod = sec_contribs[idx]
            if lo <= rva < hi:
                return mod
        return ""

    fma_rvas = {
        rva
        for rva, name in rva_to_sym.items()
        if name in ("fma", "fmaf", "__imp_fma", "__imp_fmaf")
        or name.endswith("::fma")
    }

    funcs: list[FuncSymbol] = []
    call_graph: dict[int, list[int]] = {}
    pdata_end = pdata.raw_ptr + min(pdata.virtual_size, pdata.raw_size)
    for off in range(pdata.raw_ptr, pdata_end - 11, 12):
        begin_rva, end_rva, _unwind = struct.unpack_from("<III", data, off)
        if end_rva <= begin_rva:
            continue
        size = end_rva - begin_rva
        raw = rva_to_sym.get(begin_rva, f"sub_{begin_rva:x}")
        dem = demangle_symbol(raw)
        cgu = lookup_cgu(begin_rva)
        tag = "STD"
        if text_sec is not None:
            foff = _rva_to_file_off(sections, begin_rva)
            if foff is not None and foff + size <= len(data):
                tag, callees = _tag_x86_64_text(data[foff : foff + size], begin_rva, fma_rvas)
                if raw != f"sub_{begin_rva:x}":
                    call_graph[begin_rva] = callees
        funcs.append(
            FuncSymbol(
                raw_name=raw,
                demangled=dem,
                size=size,
                rva=begin_rva,
                tag=tag,
                cgu=cgu,
                crate=infer_crate(dem, cgu),
            )
        )

    # Caller attribution for unnamed `.pdata` fragments when referenced by a named caller.
    callee_to_caller: dict[int, str] = {}
    for caller_rva, callees in call_graph.items():
        cname = rva_to_sym.get(caller_rva)
        if not cname:
            continue
        for t in callees:
            callee_to_caller.setdefault(t, cname)
    for fn in funcs:
        if fn.raw_name.startswith("sub_") and fn.rva in callee_to_caller:
            caller_dem = demangle_symbol(callee_to_caller[fn.rva])
            fn.demangled = f"{fn.raw_name} [called by {caller_dem}]"
            if not fn.crate or fn.crate.startswith("sub_"):
                fn.crate = infer_crate(caller_dem, fn.cgu)

    return funcs


# ---------------------------------------------------------------------------
# Tier 2B: Pure-Python ELF64 & `.rlib` `ar` archive parser
# ---------------------------------------------------------------------------


def _read_elf64_native(data: bytes, cgu_label: str = "") -> list[FuncSymbol]:
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise ValueError("not an ELF binary")
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2 or ei_data != 1:
        raise ValueError(f"unsupported ELF class={ei_class} endian={ei_data} (expected ELF64 LE)")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0:
        return []

    shdrs: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        shdrs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    shstr_off = shdrs[e_shstrndx][4] if e_shstrndx < len(shdrs) else 0
    shstr_sz = shdrs[e_shstrndx][5] if e_shstrndx < len(shdrs) else 0
    shstr = data[shstr_off : shstr_off + shstr_sz]

    def sec_name(idx: int) -> str:
        if idx >= len(shdrs):
            return ""
        no = shdrs[idx][0]
        z = shstr.find(b"\x00", no)
        return shstr[no:z].decode("utf-8", errors="replace") if z != -1 else ""

    sym_secs = [s for s in shdrs if s[1] == 2]  # SHT_SYMTAB
    if not sym_secs:
        sym_secs = [s for s in shdrs if s[1] == 11]  # SHT_DYNSYM

    funcs: list[FuncSymbol] = []
    seen: set[tuple[str, int, int]] = set()
    for s in sym_secs:
        _name, _type, _flags, _addr, sh_off, sh_size, sh_link, _info, _align, sh_entsize = s
        if sh_entsize < 24 or sh_link >= len(shdrs):
            continue
        str_sec = shdrs[sh_link]
        strtab = data[str_sec[4] : str_sec[4] + str_sec[5]]
        for off in range(sh_off, sh_off + sh_size - 23, sh_entsize):
            st_name, st_info, _other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, off
            )
            if (st_info & 0x0F) != 2 or st_size == 0:  # STT_FUNC
                continue
            z = strtab.find(b"\x00", st_name)
            raw = strtab[st_name:z].decode("utf-8", errors="replace") if z != -1 else ""
            if not raw:
                continue
            key = (raw, st_value, st_size)
            if key in seen:
                continue
            seen.add(key)
            dem = demangle_symbol(raw)
            tag = "ELF"
            if 0 < st_shndx < len(shdrs) and sec_name(st_shndx).startswith(".text"):
                tsec = shdrs[st_shndx]
                rel = st_value - tsec[3]
                foff = tsec[4] + rel
                if 0 <= rel and foff + st_size <= len(data):
                    tag, _ = _tag_x86_64_text(data[foff : foff + st_size], st_value, set())
            funcs.append(
                FuncSymbol(
                    raw_name=raw,
                    demangled=dem,
                    size=st_size,
                    rva=st_value,
                    tag=tag,
                    cgu=cgu_label,
                    crate=infer_crate(dem, cgu_label),
                )
            )
    return funcs


def _read_ar_native(data: bytes) -> list[FuncSymbol]:
    pos = len(AR_MAGIC)
    gnu_names = b""
    funcs: list[FuncSymbol] = []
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
        if name_raw.startswith("/") and name_raw[1:].isdigit():
            no = int(name_raw[1:])
            end = gnu_names.find(b"/\n", no)
            if end == -1:
                end = gnu_names.find(b"\n", no)
            mname = gnu_names[no:end].decode("utf-8", errors="replace") if end != -1 else name_raw
        else:
            mname = name_raw.rstrip("/")
        if member.startswith(ELF_MAGIC):
            funcs.extend(_read_elf64_native(member, cgu_label=mname))
    return funcs


def read_symbols(binary: Path, tier: str) -> tuple[str, list[FuncSymbol]]:
    data = binary.read_bytes()
    if tier in ("auto", "nm"):
        # On Windows PE64 with sibling PDB, native tier gives exact `.pdata` sizes + SW_FMA tags.
        has_pe_pdb = False
        if data[:2] == b"MZ":
            try:
                _, pdb_hint = _parse_pe64(data)
            except ValueError:
                pdb_hint = None
            has_pe_pdb = _find_pdb_path(binary, pdb_hint) is not None
        use_nm = tier == "nm" or not has_pe_pdb
        if use_nm:
            nm_res = _read_via_nm(binary)
            if nm_res is not None:
                return "tier1-nm", nm_res
            if tier == "nm":
                raise RuntimeError("llvm-nm/nm unavailable or returned no sized function symbols")

    if data[:2] == b"MZ":
        return "tier2-pe64-pdb", _read_pe64_native(binary, data)
    if data[:4] == ELF_MAGIC:
        return "tier2-elf64", _read_elf64_native(data)
    if data.startswith(AR_MAGIC):
        return "tier2-ar-elf64", _read_ar_native(data)
    raise RuntimeError(f"unsupported binary format for {binary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit `.text` function sizes in LinearSpan release binaries (advisory)."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to PE64/ELF64/rlib binary")
    parser.add_argument("--top", type=int, default=30, help="Number of largest symbols to display")
    parser.add_argument(
        "--warn-kib", type=float, default=40.0, help="Warning threshold in KiB (default: 40)"
    )
    parser.add_argument(
        "--max-kib", type=float, default=64.0, help="Maximum threshold in KiB (default: 64)"
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any filtered symbol exceeds --max-kib",
    )
    parser.add_argument(
        "--all-crates",
        action="store_true",
        help="Include non-linearspan and linearspan-bench symbols",
    )
    parser.add_argument(
        "--tier",
        choices=("auto", "nm", "native"),
        default="auto",
        help="Force reader backend (default: auto)",
    )
    args = parser.parse_args(argv)

    if not args.binary.is_file():
        print(f"error: binary not found: {args.binary}", file=sys.stderr)
        return 2

    backend, all_syms = read_symbols(args.binary, args.tier)
    filtered = all_syms if args.all_crates else [s for s in all_syms if is_linearspan_non_bench(s)]
    filtered.sort(key=lambda s: (-s.size, s.demangled))

    warn_bytes = int(args.warn_kib * 1024.0)
    max_bytes = int(args.max_kib * 1024.0)
    over_max = [s for s in filtered if s.size > max_bytes]
    over_warn = [s for s in filtered if warn_bytes < s.size <= max_bytes]
    total_bytes = sum(s.size for s in filtered)
    top_syms = filtered[: max(args.top, 0)]

    if args.json:
        payload = {
            "binary": str(args.binary),
            "backend": backend,
            "filter": "all" if args.all_crates else "linearspan-non-bench",
            "total_symbols": len(all_syms),
            "filtered_symbols": len(filtered),
            "filtered_total_bytes": total_bytes,
            "filtered_total_kib": round(total_bytes / 1024.0, 2),
            "warn_kib": args.warn_kib,
            "max_kib": args.max_kib,
            "over_max_count": len(over_max),
            "over_warn_count": len(over_warn),
            "top": [
                {
                    "rank": idx + 1,
                    "size_bytes": s.size,
                    "size_kib": round(s.size / 1024.0, 2),
                    "status": "OVER"
                    if s.size > max_bytes
                    else ("WARN" if s.size > warn_bytes else "OK"),
                    "tag": s.tag,
                    "crate": s.crate,
                    "cgu": Path(s.cgu).name if s.cgu else "",
                    "symbol": s.demangled,
                    "raw_symbol": s.raw_name,
                }
                for idx, s in enumerate(top_syms)
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"=== LinearSpan .text Size Audit ({backend}) ===\n"
            f"Binary: {args.binary} | Filtered: {len(filtered)}/{len(all_syms)} symbols "
            f"({total_bytes / 1024.0:.1f} KiB) | warn>{args.warn_kib:.0f} KiB | "
            f"max>{args.max_kib:.0f} KiB | over_max={len(over_max)}, warn={len(over_warn)}"
        )
        print(f"{'Rank':>4}  {'KiB':>7}  {'Bytes':>7}  {'Tag':<6}  {'Stat':<4}  {'Crate':<18}  Symbol")
        print("-" * 116)
        for idx, s in enumerate(top_syms, start=1):
            st = "OVER" if s.size > max_bytes else ("WARN" if s.size > warn_bytes else "OK")
            sym_disp = s.demangled if len(s.demangled) <= 88 else s.demangled[:85] + "..."
            print(
                f"{idx:>4}  {s.size / 1024.0:>7.2f}  {s.size:>7d}  {s.tag:<6}  {st:<4}  "
                f"{s.crate[:18]:<18}  {sym_disp}"
            )
        if over_max:
            print(
                f"\n[ADVISORY] {len(over_max)} symbol(s) exceed {args.max_kib:.1f} KiB "
                f"(pass --strict to fail CI)."
            )

    if args.strict and over_max:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
