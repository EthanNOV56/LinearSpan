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
    findings: list[str]
    duration_s: float


def _strip_comments_and_strings(src: str) -> str:
    return "\n".join(
        RE_CHAR.sub("''", RE_STR.sub('""', ln.split("//", 1)[0]))
        for ln in src.splitlines()
    )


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
) -> tuple[set[str], set[tuple[str, str]]]:
    """Scan stripped Rust source for free-fn calls and receiver-attributed method calls."""
    fn_calls: set[str] = set()
    method_calls: set[tuple[str, str]] = set()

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
    lines = src_clean.splitlines(keepends=True)
    offset = 0

    for idx, ln in enumerate(lines):
        if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?fn\s+", ln) or re.match(
            r"^\s*Op::[A-Za-z0-9_| ]+\s*=>", ln
        ):
            vt.clear()

        win = "".join(lines[idx : min(idx + 5, len(lines))])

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
    whole_file_bench: set[str] = set(manifest_cfg.get("whole_file_bench", []))

    exempt_types = set(manifest_cfg.get("exempt_types", []))
    exempt_methods = set(manifest_cfg.get("exempt_method_names", []))
    exempt_fn_prefixes = tuple(manifest_cfg.get("exempt_fn_prefixes", []))
    exempt_fn_suffixes = tuple(manifest_cfg.get("exempt_fn_suffixes", []))
    exempt_items = set(manifest_cfg.get("exempt_items", []))
    oracle_helper_only = set(manifest_cfg.get("oracle_helper_only", []))

    tracked_oracle_gaps = set(manifest_cfg.get("tracked_oracle_gaps", []))
    tracked_bench_gaps = set(manifest_cfg.get("tracked_bench_gaps", []))

    apis = extract_public_apis(repo_root, crates)
    known_types = {a.type_name for a in apis if a.type_name is not None}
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
    for rel in oracle_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured oracle_files entry missing: {rel}")
            continue
        sc = _strip_comments_and_strings(p.read_text(encoding="utf-8"))
        f, m = _scan_file_calls(sc, known_types, allowed_spans=None)
        oracle_fns |= f
        oracle_methods |= m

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

    oracle_gaps_set = set(oracle_gaps)
    bench_gaps_set = set(bench_gaps)

    # 1. Fail on newly added public numerical APIs missing live oracle / bench.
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

    # 3. Fail on stale config items.
    for item_id in sorted(exempt_items - all_api_ids):
        findings.append(f"stale exempt_items entry `{item_id}` (symbol not found)")
    for item_id in sorted(oracle_helper_only - numerical_ids):
        findings.append(
            f"stale oracle_helper_only entry `{item_id}` (not a tracked numerical API)"
        )

    return CoverageReport(
        total_pub_apis=len(apis),
        exempt_count=len(apis) - len(numerical),
        tracked_numerical=len(numerical),
        oracle_covered=sorted(oracle_covered),
        oracle_gaps=sorted(oracle_gaps),
        bench_covered=sorted(bench_covered),
        bench_gaps=sorted(bench_gaps),
        findings=findings,
        duration_s=time.monotonic() - t0,
    )


def load_manifest(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))
