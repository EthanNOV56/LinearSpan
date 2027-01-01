#!/usr/bin/env python3
"""Mechanical oracle & benchmark coverage gate for LinearSpan public APIs.

Scans every non-`#[doc(hidden)]`, non-test public free function and inherent
method across the publishable crates (`linearspan-core`, `linearspan-blas`,
`linearspan-dense`, `linearspan-sparse`), extracts live oracle and timed
benchmark call sites, and enforces a monotonic ratchet against
`tools/policy/api_coverage.toml`:

  1. Any newly added non-exempt public numerical API without a live oracle or
     benchmark fails the check (preventing silent coverage regressions).
  2. Any tracked gap that is now covered (or removed) fails the check so the
     ratchet tightens monotonically as gaps are closed.
  3. Any stale exemption or helper-only entry fails the check.
"""

from __future__ import annotations

import dataclasses
import re
import time
import tomllib
from pathlib import Path
from typing import Any

RE_LEX_STRIP = re.compile(
    r'//[^\n]*'
    r'|/\*[\s\S]*?\*/'
    r'|(?<![A-Za-z0-9_])r(#+)"[\s\S]*?"\1'
    r'|(?<![A-Za-z0-9_])r"[^"]*"'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])'"
)
RE_STR = re.compile(r'"(?:\\.|[^"\\])*"')
RE_CHAR = re.compile(r"'(?:\\.|[^'\\])'")
RE_CFG_TEST = re.compile(r"^\s*#\[cfg\([^)]*\btest\b[^)]*\)\]")
RE_TEST_MOD_START = re.compile(r"^\s*(?:pub\s+)?mod\s+[a-zA-Z0-9_]+\s*\{")
RE_PUB_FN = re.compile(
    r"^\s*pub(?!\s*\()\s+(?:const\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)


@dataclasses.dataclass(frozen=True)
class PublicApiItem:
    item_id: str
    kind: str  # "fn" or "method"
    crate: str
    type_name: str | None
    name: str


@dataclasses.dataclass
class CoverageReport:
    total_pub_apis: int
    exempt_count: int
    tracked_numerical: int
    oracle_covered: list[str]
    oracle_gaps: list[str]
    bench_covered: list[str]
    bench_gaps: list[str]
    extreme_scale_tracked: int
    extreme_scale_covered: list[str]
    extreme_scale_gaps: list[str]
    findings: list[str]
    duration_s: float


RE_DENOM_CLAMP = re.compile(
    r"(?:\.max\s*\(\s*|\bmax\s*\([^,;\n]*,\s*)[0-9]+(?:\.[0-9]+)?[eE]-[0-9]+(?:_f(?:32|64))?\s*\)"
)
RE_SCI_LIT = re.compile(
    r"(?<![A-Za-z0-9_])([0-9]+(?:\.[0-9]+)?)[eE]([+-]?)([0-9]+)(?:_f(32|64))?\b"
)
RE_POWI_LIT = re.compile(r"(?:\.powi|pow2_f64)\s*\(\s*([+-]?[0-9]+)\s*\)")
RE_F64_MIN_POS = re.compile(r"\bf64::MIN_POSITIVE\b")
RE_F64_MAX = re.compile(r"\bf64::MAX\b")
RE_F32_MIN_POS = re.compile(r"\bf32::MIN_POSITIVE\b")
RE_F32_MAX = re.compile(r"\bf32::MAX\b")


def _strip_denom_clamps(src_clean: str) -> str:
    """Remove defensive denominator floors like `.max(1e-300)` from scale detection."""
    return RE_DENOM_CLAMP.sub("", src_clean)


def _has_extreme_scale_polarity(text: str, *, is_f32: bool) -> tuple[bool, bool]:
    """Return `(has_low, has_high)` for dual-polarity extreme-scale normal inputs.

    For `f64`: low <= 1e-154 (or 2^-512 / `f64::MIN_POSITIVE`), high >= 1e+154
    (or 2^+512 / `f64::MAX`).
    For `f32`: low <= 1e-20 (or 2^-66 / `f32::MIN_POSITIVE`), high >= 1e+20
    (or 2^+66 / `f32::MAX`).
    """
    cleaned = _strip_denom_clamps(text)
    has_low = False
    has_high = False

    if is_f32:
        if RE_F32_MIN_POS.search(cleaned):
            has_low = True
        if RE_F32_MAX.search(cleaned):
            has_high = True
        sci_thresh = 20
        powi_thresh = 66
    else:
        if RE_F64_MIN_POS.search(cleaned):
            has_low = True
        if RE_F64_MAX.search(cleaned):
            has_high = True
        sci_thresh = 154
        powi_thresh = 512

    for m in RE_SCI_LIT.finditer(cleaned):
        sign = m.group(2)
        exp = int(m.group(3))
        suffix = m.group(4)
        if is_f32 and suffix == "64":
            continue
        if not is_f32 and suffix == "32":
            continue
        if exp >= sci_thresh:
            if sign == "-":
                has_low = True
            else:
                has_high = True
        if has_low and has_high:
            return True, True

    for m in RE_POWI_LIT.finditer(cleaned):
        exp = int(m.group(1))
        if exp <= -powi_thresh:
            has_low = True
        elif exp >= powi_thresh:
            has_high = True
        if has_low and has_high:
            return True, True

    return has_low, has_high


def _extract_brace_blocks(src_clean: str) -> list[tuple[int, int, int, int]]:
    """Return `(header_start, open_brace, close_brace_end, depth)` for every `{...}` block."""
    blocks: list[tuple[int, int, int, int]] = []
    stack: list[tuple[int, int, int]] = []
    last_boundary = 0
    paren_depth = 0
    bracket_depth = 0
    for idx, ch in enumerate(src_clean):
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "{":
            # Walk header back to previous statement/block boundary so `for scale in [...] {`
            # and `fn foo() -> [f64; 16] {` headers stay intact.
            hdr = last_boundary
            while hdr < idx and src_clean[hdr] in " \t\r\n":
                hdr += 1
            stack.append((hdr, idx, len(stack)))
            last_boundary = idx + 1
        elif ch == "}":
            if stack:
                hdr, open_idx, depth = stack.pop()
                blocks.append((hdr, open_idx, idx + 1, depth))
            last_boundary = idx + 1
        elif ch == ";" and paren_depth == 0 and bracket_depth == 0:
            last_boundary = idx + 1
    return blocks


def _extreme_scale_spans(
    src_clean: str, *, dedicated_file: bool, is_f32: bool
) -> list[tuple[int, int]]:
    """Return spans verified to contain BOTH low and high extreme-scale normal inputs.

    In dedicated extreme-scale oracle files (`extreme_scale_oracle_files`), any function
    block containing both low and high extreme-scale tokens qualifies. In general oracle
    files, we credit:
      1. Any minimal enclosing `{...}` block (<= 160 lines, no dual-polarity child block)
         that directly contains BOTH low and high extreme-scale tokens, AND
      2. Any loop/block or statement consuming a local variable bound to a dual-polarity
         extreme-scale initializer (e.g., `let scales = [1e-200, 1e200]; for &s in &scales { ... }`)
         or calling a local producer function whose body has dual-polarity extreme-scale tokens.
    """
    blocks = _extract_brace_blocks(src_clean)

    # 1. Track per-function polarity (low, high) with one-hop call propagation
    #    (e.g., `specials_f64()` providing `f64::MIN_POSITIVE` called inside `build_trig_f64_inputs()`).
    fn_polarity: dict[str, tuple[bool, bool]] = {}
    fn_bodies: dict[str, str] = {}
    for hdr, open_idx, end_idx, depth in blocks:
        if depth == 0:
            m_fn = re.search(
                r"\b(?:const\s+)?fn\s+([a-z_][a-z0-9_]*)\b",
                src_clean[hdr:open_idx],
            )
            if m_fn:
                fname = m_fn.group(1)
                body = src_clean[hdr:end_idx]
                fn_bodies[fname] = body
                fn_polarity[fname] = _has_extreme_scale_polarity(body, is_f32=is_f32)

    for _ in range(2):
        changed = False
        for fname, body in fn_bodies.items():
            low, high = fn_polarity[fname]
            if low and high:
                continue
            for callee, (cl, ch) in fn_polarity.items():
                if callee == fname or not (cl or ch):
                    continue
                if re.search(rf"\b{re.escape(callee)}\s*\(", body):
                    if cl and not low:
                        low = True
                        changed = True
                    if ch and not high:
                        high = True
                        changed = True
            fn_polarity[fname] = (low, high)
        if not changed:
            break

    def _text_polarity(text: str) -> tuple[bool, bool]:
        low, high = _has_extreme_scale_polarity(text, is_f32=is_f32)
        if low and high:
            return True, True
        for callee, (cl, ch) in fn_polarity.items():
            if not (cl or ch):
                continue
            if re.search(rf"\b{re.escape(callee)}\s*\(", text):
                low = low or cl
                high = high or ch
                if low and high:
                    return True, True
        return low, high

    # 2. Find local variables initialized (or mutated via extend/push) with dual-polarity values.
    var_polarity: dict[str, tuple[bool, bool]] = {}
    for m_let in re.finditer(
        r"\blet\s+(?:mut\s+)?(?:\(\s*)?([a-z_][a-z0-9_]*)(?:\s*,[^)=]+)?\s*\)?\s*(?::[^=]+)?=\s*([^;]+);",
        src_clean,
        re.DOTALL,
    ):
        vname = m_let.group(1)
        low, high = _text_polarity(m_let.group(2))
        if low or high:
            pl, ph = var_polarity.get(vname, (False, False))
            var_polarity[vname] = (pl or low, ph or high)

    for vname in set(re.findall(r"\blet\s+mut\s+([a-z_][a-z0-9_]*)\b", src_clean)):
        mut_stmts = "\n".join(
            m.group(0)
            for m in re.finditer(
                rf"\b{re.escape(vname)}\.(?:extend_from_slice|push)\s*\([^;]+;",
                src_clean,
                re.DOTALL,
            )
        )
        if mut_stmts:
            low, high = _text_polarity(mut_stmts)
            if low or high:
                pl, ph = var_polarity.get(vname, (False, False))
                var_polarity[vname] = (pl or low, ph or high)

    dual_vars: set[str] = {v for v, (lo, hi) in var_polarity.items() if lo and hi}

    # Propagate dual-polarity through direct clones/copies (e.g., `let mut ip = trig64.clone();`).
    if dual_vars:
        for _ in range(2):
            added_alias = False
            for m_let in re.finditer(
                r"\blet\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*(?::[^=]+)?=\s*([^;]+);",
                src_clean,
                re.DOTALL,
            ):
                vname, rhs = m_let.group(1), m_let.group(2)
                if vname in dual_vars:
                    continue
                if any(
                    re.search(rf"\b{re.escape(dv)}\b", rhs) for dv in dual_vars
                ):
                    dual_vars.add(vname)
                    added_alias = True
            if not added_alias:
                break

    def _has_dual_or_var_in_header(header_text: str) -> bool:
        if not dual_vars:
            return False
        return any(re.search(rf"\b{re.escape(v)}\b", header_text) for v in dual_vars)

    dual_blocks: list[tuple[int, int, int, int]] = []
    var_driven_blocks: list[tuple[int, int, int, int]] = []
    for hdr, open_idx, end_idx, depth in blocks:
        blk_text = src_clean[hdr:end_idx]
        low, high = _has_extreme_scale_polarity(blk_text, is_f32=is_f32)
        if low and high:
            dual_blocks.append((hdr, open_idx, end_idx, depth))
        hdr_text = src_clean[hdr:open_idx]
        if _has_dual_or_var_in_header(hdr_text) and re.search(r"\bfor\b", hdr_text):
            var_driven_blocks.append((hdr, open_idx, end_idx, depth))

    spans: list[tuple[int, int]] = []
    for hdr, open_idx, end_idx, depth in dual_blocks:
        if dedicated_file:
            if depth == 0:
                spans.append((hdr, end_idx))
            continue
        has_dual_child = any(
            ch_open > open_idx and ch_end <= end_idx and ch_depth > depth
            for _, ch_open, ch_end, ch_depth in dual_blocks
        )
        if has_dual_child:
            continue
        if src_clean[hdr:end_idx].count("\n") <= 160:
            spans.append((hdr, end_idx))

    for hdr, _open_idx, end_idx, _depth in var_driven_blocks:
        if src_clean[hdr:end_idx].count("\n") <= 160:
            spans.append((hdr, end_idx))

    # 3. Credit direct call statements that pass a verified dual-polarity variable as an argument.
    if dual_vars:
        var_rx = re.compile(
            r"\b(?:" + "|".join(re.escape(v) for v in sorted(dual_vars)) + r")\b"
        )
        for stmt in re.finditer(r"[^;{}]+;", src_clean):
            st_text = stmt.group(0)
            if "(" in st_text and var_rx.search(st_text):
                spans.append((stmt.start(), stmt.end()))

    return _expand_local_closure_spans(src_clean, spans)


def _strip_comments_and_strings(src: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        newlines = "\n" * tok.count("\n")
        if tok.startswith("//") or tok.startswith("/*"):
            return newlines
        if tok.startswith("'"):
            return "''"
        return '""' + newlines

    return RE_LEX_STRIP.sub(_repl, src)


def _prod_lines(src: str) -> list[str]:
    lines = src.splitlines()
    for i, ln in enumerate(lines):
        if RE_CFG_TEST.match(ln) and "not(test)" not in ln:
            for look in range(i + 1, min(i + 5, len(lines))):
                if RE_TEST_MOD_START.match(lines[look]):
                    return lines[:i]
                if lines[look].strip() and not lines[look].lstrip().startswith("#["):
                    break
    return lines


def _is_test_file(path: Path) -> bool:
    name = path.name
    return name == "tests.rs" or name.endswith(("_tests.rs", "_test.rs"))


def extract_public_apis(repo_root: Path, crates: list[str]) -> list[PublicApiItem]:
    """Extract all non-`#[doc(hidden)]`, non-test public free fns & inherent methods."""
    apis: list[PublicApiItem] = []
    for crate in crates:
        src_dir = repo_root / "crates" / crate / "src"
        lib_rs = src_dir / "lib.rs"
        if not lib_rs.is_file():
            continue
        lib_text = lib_rs.read_text(encoding="utf-8")
        root_reexports = set(
            re.findall(
                r"\b([A-Za-z_][A-Za-z0-9_]*)\b",
                "\n".join(
                    m.group(0)
                    for m in re.finditer(r"pub\s+use\s+[^;]+;", lib_text, re.DOTALL)
                ),
            )
        )
        doc_hidden_mods = set(
            re.findall(
                r"#\[doc\(hidden\)\]\s*pub\s+mod\s+([A-Za-z_][A-Za-z0-9_]*)",
                lib_text,
            )
        )
        priv_mods = set(
            re.findall(r"(?m)^\s*mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", lib_text)
        )

        for rs in sorted(src_dir.rglob("*.rs")):
            if _is_test_file(rs):
                continue
            rel_in_src = rs.relative_to(src_dir).as_posix()
            top_mod = rel_in_src.split("/")[0].replace(".rs", "")
            in_hidden_mod = top_mod in doc_hidden_mods
            in_priv_mod = top_mod in priv_mods

            raw = rs.read_text(encoding="utf-8")
            if raw.lstrip().startswith("#![cfg(test)]"):
                continue

            lines = _prod_lines(raw)
            depth = 0
            impl_stack: list[tuple[int, str | None]] = []
            pending_impl: str | None = None
            attrs: list[str] = []

            for i, ln in enumerate(lines):
                code = ln.split("//", 1)[0]
                s = code.strip()
                if s.startswith("#["):
                    attrs.append(s)
                elif s and not s.startswith(("pub", "impl", "unsafe")):
                    attrs = []

                doc_hidden = in_hidden_mod or any("doc(hidden)" in a for a in attrs)

                if depth == 0:
                    if re.match(r"^\s*(?:unsafe\s+)?impl\b", code):
                        attrs = []
                        header = code
                        j = i
                        while "{" not in header and j + 1 < len(lines):
                            j += 1
                            header += " " + lines[j].split("//", 1)[0]
                        before = header.split("{", 1)[0]
                        if re.search(r"\bfor\b", before):
                            pending_impl = None
                        else:
                            cleaned = re.sub(r"\bwhere\b.*", "", before)
                            cleaned = re.sub(r"^\s*(?:unsafe\s+)?impl\s*", "", cleaned)
                            if cleaned.startswith("<"):
                                ang = 0
                                for idx, ch in enumerate(cleaned):
                                    if ch == "<":
                                        ang += 1
                                    elif ch == ">":
                                        ang -= 1
                                        if ang == 0:
                                            cleaned = cleaned[idx + 1 :]
                                            break
                            tm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", cleaned.strip())
                            pending_impl = tm.group(1) if tm else None
                    m_fn = RE_PUB_FN.match(code)
                    if m_fn:
                        fname = m_fn.group(1)
                        if not doc_hidden and (
                            not in_priv_mod or fname in root_reexports
                        ):
                            apis.append(
                                PublicApiItem(
                                    f"{crate}::{fname}", "fn", crate, None, fname
                                )
                            )
                        attrs = []
                elif depth == 1 and impl_stack and impl_stack[-1][1] is not None:
                    m_m = RE_PUB_FN.match(code)
                    if m_m:
                        mname = m_m.group(1)
                        tname = impl_stack[-1][1]
                        if (
                            tname is not None
                            and not doc_hidden
                            and (not in_priv_mod or tname in root_reexports)
                        ):
                            apis.append(
                                PublicApiItem(
                                    f"{crate}::{tname}::{mname}",
                                    "method",
                                    crate,
                                    tname,
                                    mname,
                                )
                            )
                        attrs = []

                clean = RE_CHAR.sub("''", RE_STR.sub('""', code))
                for ch in clean:
                    if ch == "{":
                        if depth == 0:
                            impl_stack.append((depth, pending_impl))
                            pending_impl = None
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0 and impl_stack:
                            impl_stack.pop()
    return apis


def _balanced_call_spans(src: str, pattern: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in re.finditer(pattern, src):
        start = m.end() - 1
        depth = 0
        for i in range(start, len(src)):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    spans.append((start, i + 1))
                    break
    return spans


def _pair_linearspan_arg_spans(src: str) -> list[tuple[int, int]]:
    """Return spans for ONLY the 4th argument (LinearSpan closure) of `pair(...)`."""
    spans: list[tuple[int, int]] = []
    for start, end in _balanced_call_spans(src, r"\bpair\s*\("):
        # Split arguments inside `(...)` at depth 0 across (), {}, []
        arg_starts = [start + 1]
        depth_p = depth_b = depth_k = 0
        arg_ranges: list[tuple[int, int]] = []
        for i in range(start + 1, end - 1):
            ch = src[i]
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p -= 1
            elif ch == "{":
                depth_b += 1
            elif ch == "}":
                depth_b -= 1
            elif ch == "[":
                depth_k += 1
            elif ch == "]":
                depth_k -= 1
            elif ch == "," and depth_p == 0 and depth_b == 0 and depth_k == 0:
                arg_ranges.append((arg_starts[-1], i))
                arg_starts.append(i + 1)
        arg_ranges.append((arg_starts[-1], end - 1))
        if len(arg_ranges) >= 4:
            spans.append(arg_ranges[3])
    return spans


def _expand_local_closure_spans(
    src: str, spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    extra = list(spans)
    for a, b in spans:
        blk = src[a:b]
        for cm in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*\(\)", blk):
            cname = cm.group(1)
            for dm in re.finditer(
                rf"\blet\s+(?:mut\s+)?{re.escape(cname)}\s*=\s*\|\|[^;]+;",
                src,
                re.DOTALL,
            ):
                extra.append((dm.start(), dm.end()))
    return extra


def _scan_file_calls(
    src_clean: str,
    known_types: set[str],
    allowed_spans: list[tuple[int, int]] | None = None,
    known_free_fns: set[str] | None = None,
) -> tuple[set[str], set[tuple[str, str]]]:
    """Scan stripped Rust source for free-fn calls and receiver-attributed method calls."""
    fn_calls: set[str] = set()
    method_calls: set[tuple[str, str]] = set()
    free_fns = known_free_fns or set()

    def span_overlaps(start: int, end: int) -> bool:
        if allowed_spans is None:
            return True
        return any(a < end and b > start for a, b in allowed_spans)

    def in_spans(pos: int) -> bool:
        if allowed_spans is None:
            return True
        return any(a <= pos < b for a, b in allowed_spans)

    closure_types: dict[str, str] = {}
    for m in re.finditer(
        r"\blet\s+([a-z_][a-z0-9_]*)\s*=\s*\|\|[^;]*?\b([A-Z][A-Za-z0-9_]*)::",
        src_clean,
        re.DOTALL,
    ):
        if m.group(2) in known_types:
            closure_types[m.group(1)] = m.group(2)

    # Chained Type::assoc(...)[?].method( and Type::assoc(...).and_then(|e| e.method()
    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9_]*)::([a-z_][a-z0-9_]*)\s*\([^;]{0,300}?\)\s*\??\s*\.\s*([a-z_][a-z0-9_]*)\s*\(",
        src_clean,
        re.DOTALL,
    ):
        if m.group(1) in known_types and in_spans(m.start()):
            method_calls.add((m.group(1), m.group(2)))
            if m.group(3) != "and_then":
                method_calls.add((m.group(1), m.group(3)))

    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9_]*)::([a-z_][a-z0-9_]*)\s*\([^;]{0,300}?\)\s*\.and_then\(\s*\|\s*([a-z_][a-z0-9_]*)\s*\|\s*\3\s*\.\s*([a-z_][a-z0-9_]*)\s*\(",
        src_clean,
        re.DOTALL,
    ):
        if m.group(1) in known_types and in_spans(m.start()):
            method_calls.add((m.group(1), m.group(2)))
            method_calls.add((m.group(1), m.group(4)))

    # Track closure-bound parameter names on each line so `|f| f.solve(...)`
    # does not accidentally resolve `f` to an outer `let f = Cholesky::...`.
    vt: dict[str, str] = {}
    local_vars: set[str] = set()
    lines = src_clean.splitlines(keepends=True)
    offset = 0

    for idx, ln in enumerate(lines):
        if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?fn\s+", ln) or re.match(
            r"^\s*Op::[A-Za-z0-9_| ]+\s*=>", ln
        ):
            vt.clear()
            local_vars.clear()

        win = "".join(lines[idx : min(idx + 5, len(lines))])

        for lm in re.finditer(r"\blet\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\b", ln):
            local_vars.add(lm.group(1))
        for lt in re.finditer(r"\blet\s*\(([^)]+)\)", ln):
            for ident in re.findall(r"\b(?:mut\s+)?([a-z_][a-z0-9_]*)\b", lt.group(1)):
                local_vars.add(ident)
        for pm_any in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*:", ln):
            local_vars.add(pm_any.group(1))

        m = re.match(
            r"^\s*let\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*(?::[^=]+)?=\s*(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Za-z0-9_]*)\s*(?:::<[^>]*>)?\s*::",
            win,
        )
        if m and m.group(2) in known_types:
            vt[m.group(1)] = m.group(2)

        m = re.match(
            r"^\s*let\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*=\s*\[\s*([A-Z][A-Za-z0-9_]*)::",
            ln,
        )
        if m and m.group(2) in known_types:
            vt[m.group(1)] = m.group(2)

        m = re.match(
            r"^\s*let\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*=\s*([a-z_][a-z0-9_]*)\s*\(\)",
            ln,
        )
        if m and m.group(2) in closure_types:
            vt[m.group(1)] = closure_types[m.group(2)]

        m = re.match(
            r"^\s*let\s+\(\s*([a-z_][a-z0-9_]*)\s*,[^)]*\)\s*=\s*(?:crate::data::)?build_grid_laplacian_(?:2d|3d)\s*\(",
            ln,
        )
        if m:
            vt[m.group(1)] = "CscMat"

        m = re.match(
            r"^\s*let\s+\(\s*([a-z_][a-z0-9_]*)\s*,[^)]*\)\s*=\s*(?:crate::data::)?build_grid_laplacian_2d_csr\s*\(",
            ln,
        )
        if m:
            vt[m.group(1)] = "CsrMat"

        m = re.match(
            r"^\s*let\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*=\s*(?:black_box|bb)\s*\(\s*&?\s*([a-z_][a-z0-9_]*)\s*\)",
            ln,
        )
        if m and m.group(2) in vt:
            vt[m.group(1)] = vt[m.group(2)]

        m = re.match(
            r"^\s*let\s+([a-z_][a-z0-9_]*)\s*=.*\.then\(\|\|\s*(?:[a-z_]+::)*([A-Z][A-Za-z0-9_]*)::",
            win,
            re.DOTALL,
        )
        if m and m.group(2) in known_types:
            vt[m.group(1)] = m.group(2)

        m = re.search(r"Some\(\s*([a-z_][a-z0-9_]*)\s*\)\s*=>", ln)
        if (
            m
            and "retained" in "".join(lines[max(0, idx - 3) : idx + 1])
            and "retained" in vt
        ):
            vt[m.group(1)] = vt["retained"]

        for pm in re.finditer(
            r"\b([a-z_][a-z0-9_]*)\s*:\s*&?(?:mut\s+)?(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Za-z0-9_]*)\b",
            ln,
        ):
            if pm.group(2) in known_types:
                vt[pm.group(1)] = pm.group(2)

        closure_shadowed = set(re.findall(r"\|\s*([a-z_][a-z0-9_]*)\s*\|", ln))

        if span_overlaps(offset, offset + len(ln)):
            for fm in re.finditer(
                r"(?<![.\w])(?:[a-z_][a-z0-9_]*::)*([a-z_][a-z0-9_]*)\s*(?:::<[^>]*>)?\s*\(",
                ln,
            ):
                if in_spans(offset + fm.start()):
                    fn_calls.add(fm.group(1))

            # Function-pointer arguments passed to higher-order oracle harnesses
            # (e.g. `eval_and_append(..., exp_f64_into, exp_f64_in_place)`), excluding
            # declarations and any identifier shadowed by a local binding.
            if free_fns and not re.match(
                r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:use|fn|struct|enum|trait|impl|mod|type|const|static|let)\b",
                ln,
            ):
                for fp in re.finditer(
                    r"(?:[(,]\s*|^\s*)(?:[a-z_][a-z0-9_]*::)*([a-z_][a-z0-9_]*)\s*(?=[,)])",
                    ln,
                ):
                    name = fp.group(1)
                    if (
                        name in free_fns
                        and name not in local_vars
                        and name not in closure_shadowed
                        and in_spans(offset + fp.start(1))
                    ):
                        fn_calls.add(name)

            for am in re.finditer(
                r"\b([A-Z][A-Za-z0-9_]*)\s*(?:::<[^>]*>)?\s*::\s*([a-z_][a-z0-9_]*)\s*(?:::<[^>]*>)?\s*\(",
                ln,
            ):
                if am.group(1) in known_types and in_spans(offset + am.start()):
                    method_calls.add((am.group(1), am.group(2)))

            for rm in re.finditer(
                r"(?:black_box\s*\(\s*&?\s*|bb\s*\(\s*&?\s*|\b)([a-z_][a-z0-9_]*)(?:\[[^\]]+\])?\)?\s*\.\s*([a-z_][a-z0-9_]*)\s*(?:::<[^>]*>)?\s*\(",
                win,
            ):
                if (
                    rm.start() < len(ln)
                    and rm.group(1) in vt
                    and rm.group(1) not in closure_shadowed
                    and in_spans(offset + rm.start())
                ):
                    method_calls.add((vt[rm.group(1)], rm.group(2)))

        offset += len(ln)

    return fn_calls, method_calls


def evaluate_api_coverage(
    manifest_cfg: dict[str, Any], repo_root: Path
) -> CoverageReport:
    t0 = time.monotonic()
    crates: list[str] = manifest_cfg["crates"]
    oracle_files: list[str] = manifest_cfg["oracle_files"]
    bench_files: list[str] = manifest_cfg["bench_files"]
    extreme_scale_oracle_files: set[str] = set(
        manifest_cfg.get("extreme_scale_oracle_files", [])
    )
    whole_file_bench: set[str] = set(manifest_cfg.get("whole_file_bench", []))

    exempt_types = set(manifest_cfg.get("exempt_types", []))
    exempt_methods = set(manifest_cfg.get("exempt_method_names", []))
    exempt_fn_prefixes = tuple(manifest_cfg.get("exempt_fn_prefixes", []))
    exempt_fn_suffixes = tuple(manifest_cfg.get("exempt_fn_suffixes", []))
    exempt_items = set(manifest_cfg.get("exempt_items", []))
    oracle_helper_only = set(manifest_cfg.get("oracle_helper_only", []))

    tracked_oracle_gaps = set(manifest_cfg.get("tracked_oracle_gaps", []))
    tracked_bench_gaps = set(manifest_cfg.get("tracked_bench_gaps", []))
    extreme_scale_exempt_items = set(
        manifest_cfg.get("extreme_scale_exempt_items", [])
    )
    tracked_extreme_scale_gaps = set(
        manifest_cfg.get("tracked_extreme_scale_gaps", [])
    )
    enforce_extreme_scale = bool(manifest_cfg.get("enforce_extreme_scale", True))

    apis = extract_public_apis(repo_root, crates)
    known_types = {a.type_name for a in apis if a.type_name is not None}
    known_free_fns = {a.name for a in apis if a.kind == "fn"}
    all_api_ids = {a.item_id for a in apis}

    def is_exempt(item: PublicApiItem) -> bool:
        if item.item_id in exempt_items:
            return True
        if item.kind == "method":
            if item.type_name in exempt_types or item.name in exempt_methods:
                return True
            if exempt_fn_suffixes and item.name.endswith(exempt_fn_suffixes):
                return True
            return False
        if exempt_fn_prefixes and item.name.startswith(exempt_fn_prefixes):
            return True
        if exempt_fn_suffixes and item.name.endswith(exempt_fn_suffixes):
            return True
        return False

    findings: list[str] = []

    oracle_fns: set[str] = set()
    oracle_methods: set[tuple[str, str]] = set()
    ext_f64_fns: set[str] = set()
    ext_f64_methods: set[tuple[str, str]] = set()
    ext_f32_fns: set[str] = set()
    ext_f32_methods: set[tuple[str, str]] = set()

    all_oracle_scan_files = list(
        dict.fromkeys([*oracle_files, *sorted(extreme_scale_oracle_files)])
    )
    oracle_file_set = set(oracle_files)
    for rel in all_oracle_scan_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured oracle file missing: {rel}")
            continue
        sc = _strip_comments_and_strings(p.read_text(encoding="utf-8"))
        if rel in oracle_file_set:
            f, m = _scan_file_calls(
                sc, known_types, allowed_spans=None, known_free_fns=known_free_fns
            )
            oracle_fns |= f
            oracle_methods |= m
        if enforce_extreme_scale:
            dedicated = rel in extreme_scale_oracle_files
            spans_64 = _extreme_scale_spans(sc, dedicated_file=dedicated, is_f32=False)
            if spans_64:
                f64, m64 = _scan_file_calls(
                    sc,
                    known_types,
                    allowed_spans=spans_64,
                    known_free_fns=known_free_fns,
                )
                ext_f64_fns |= f64
                ext_f64_methods |= m64
            spans_32 = _extreme_scale_spans(sc, dedicated_file=dedicated, is_f32=True)
            if spans_32:
                f32, m32 = _scan_file_calls(
                    sc,
                    known_types,
                    allowed_spans=spans_32,
                    known_free_fns=known_free_fns,
                )
                ext_f32_fns |= f32
                ext_f32_methods |= m32

    bench_fns: set[str] = set()
    bench_methods: set[tuple[str, str]] = set()
    for rel in bench_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured bench_files entry missing: {rel}")
            continue
        sc = _strip_comments_and_strings(p.read_text(encoding="utf-8"))
        if rel in whole_file_bench:
            spans = None
        else:
            spans = []
            spans.extend(_pair_linearspan_arg_spans(sc))
            spans.extend(_balanced_call_spans(sc, r"\bsession\.run\s*\("))
            spans.extend(_balanced_call_spans(sc, r"\btime\s*\("))
            spans = _expand_local_closure_spans(sc, spans)
        f, m = _scan_file_calls(sc, known_types, allowed_spans=spans)
        bench_fns |= f
        bench_methods |= m

    numerical = [a for a in apis if not is_exempt(a)]
    numerical_ids = {a.item_id for a in numerical}

    oracle_covered: list[str] = []
    oracle_gaps: list[str] = []
    bench_covered: list[str] = []
    bench_gaps: list[str] = []
    extreme_scale_covered: list[str] = []
    extreme_scale_gaps: list[str] = []

    for item in numerical:
        raw_oracle = (
            (item.name in oracle_fns)
            if item.kind == "fn"
            else ((item.type_name, item.name) in oracle_methods)
        )
        has_oracle = raw_oracle and item.item_id not in oracle_helper_only
        has_bench = (
            (item.name in bench_fns)
            if item.kind == "fn"
            else ((item.type_name, item.name) in bench_methods)
        )
        (oracle_covered if has_oracle else oracle_gaps).append(item.item_id)
        (bench_covered if has_bench else bench_gaps).append(item.item_id)

        if enforce_extreme_scale and item.item_id not in extreme_scale_exempt_items:
            is_f32_api = "f32" in item.name
            if is_f32_api:
                raw_ext = (
                    (item.name in ext_f32_fns)
                    if item.kind == "fn"
                    else ((item.type_name, item.name) in ext_f32_methods)
                )
            else:
                raw_ext = (
                    (item.name in ext_f64_fns)
                    if item.kind == "fn"
                    else ((item.type_name, item.name) in ext_f64_methods)
                )
            has_ext = raw_ext and item.item_id not in oracle_helper_only
            (extreme_scale_covered if has_ext else extreme_scale_gaps).append(
                item.item_id
            )

    oracle_gaps_set = set(oracle_gaps)
    bench_gaps_set = set(bench_gaps)
    extreme_scale_gaps_set = set(extreme_scale_gaps)
    extreme_scale_tracked_ids = numerical_ids - extreme_scale_exempt_items

    # 1. Fail on newly added public numerical APIs missing live oracle / bench / extreme-scale oracle.
    for item_id in sorted(oracle_gaps_set - tracked_oracle_gaps):
        findings.append(
            f"untracked oracle gap: `{item_id}` (add live oracle in linearspan-bench "
            "or register in tools/policy/api_coverage.toml if deferred)"
        )
    for item_id in sorted(bench_gaps_set - tracked_bench_gaps):
        findings.append(
            f"untracked benchmark gap: `{item_id}` (add benchmark in linearspan-bench "
            "or register in tools/policy/api_coverage.toml if deferred)"
        )
    if enforce_extreme_scale:
        for item_id in sorted(extreme_scale_gaps_set - tracked_extreme_scale_gaps):
            findings.append(
                f"untracked extreme-scale oracle gap: `{item_id}` (add dual-polarity "
                "<=1e-160 & >=1e+160 adversarial oracle in linearspan-bench or register "
                "in tools/policy/api_coverage.toml if deferred)"
            )

    # 2. Fail on stale ratchet entries (monotonic ratchet tightening).
    for item_id in sorted(tracked_oracle_gaps - oracle_gaps_set):
        reason = (
            "now covered by live oracle"
            if item_id in numerical_ids
            else "no longer a tracked public numerical API"
        )
        findings.append(
            f"stale tracked_oracle_gaps entry `{item_id}` ({reason}; remove to tighten ratchet)"
        )
    for item_id in sorted(tracked_bench_gaps - bench_gaps_set):
        reason = (
            "now covered by benchmark"
            if item_id in numerical_ids
            else "no longer a tracked public numerical API"
        )
        findings.append(
            f"stale tracked_bench_gaps entry `{item_id}` ({reason}; remove to tighten ratchet)"
        )
    if enforce_extreme_scale:
        for item_id in sorted(tracked_extreme_scale_gaps - extreme_scale_gaps_set):
            reason = (
                "now covered by dual-polarity extreme-scale oracle"
                if item_id in extreme_scale_tracked_ids
                else "no longer a tracked extreme-scale numerical API"
            )
            findings.append(
                f"stale tracked_extreme_scale_gaps entry `{item_id}` ({reason}; remove to tighten ratchet)"
            )

    # 3. Fail on stale config items.
    for item_id in sorted(exempt_items - all_api_ids):
        findings.append(f"stale exempt_items entry `{item_id}` (symbol not found)")
    for item_id in sorted(oracle_helper_only - numerical_ids):
        findings.append(
            f"stale oracle_helper_only entry `{item_id}` (not a tracked numerical API)"
        )
    for item_id in sorted(extreme_scale_exempt_items - numerical_ids):
        findings.append(
            f"stale extreme_scale_exempt_items entry `{item_id}` (not a tracked numerical API)"
        )

    return CoverageReport(
        total_pub_apis=len(apis),
        exempt_count=len(apis) - len(numerical),
        tracked_numerical=len(numerical),
        oracle_covered=sorted(oracle_covered),
        oracle_gaps=sorted(oracle_gaps),
        bench_covered=sorted(bench_covered),
        bench_gaps=sorted(bench_gaps),
        extreme_scale_tracked=len(extreme_scale_tracked_ids) if enforce_extreme_scale else 0,
        extreme_scale_covered=sorted(extreme_scale_covered),
        extreme_scale_gaps=sorted(extreme_scale_gaps),
        findings=findings,
        duration_s=time.monotonic() - t0,
    )


def load_manifest(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))
