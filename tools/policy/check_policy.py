#!/usr/bin/env python3
"""Workspace policy guard for LinearSpan.

Enforces the eight workspace-specific invariants that standard Rust tools do not
provide out of the box:

  1. arch                - Acyclic 4-layer DAG (`core -> blas -> {dense, sparse} -> facade`),
                           independent siblings, forbidden prod deps, `no_build_rs`, zero-legacy
  2. unsafe-audit        - `#![forbid(unsafe_code)]` on upper crates & explicit unsafe allowlist
  3. strict-lint-ratchet - Crate-root strict lint lock on all publishable library crates
  4. structural-hygiene  - Zero `mod.rs`, zero `#[path]`, zero prod `pub use *`, zero single-file
                           subdirs, `max_prod_loc <= 1550`
  5. diff-guard          - Block newly added panics/unwraps/unsafe and bare `#[allow(...)]`
  6. hygiene             - OSS desensitization, secrets guard, and relative markdown link integrity
  7. api-coverage        - Monotonic oracle & benchmark coverage ratchet over public numerical APIs
  8. vml-no-libm         - Zero OS-`libm` float methods / `extern "C"` leaks in `linearspan-vml/src`

Usage:
    python3 tools/policy/check_policy.py
    python3 tools/policy/check_policy.py --diff
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__:
    from . import api_coverage
else:
    _POLICY_DIR = str(Path(__file__).resolve().parent)
    if _POLICY_DIR not in sys.path:
        sys.path.insert(0, _POLICY_DIR)
    import api_coverage

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "tools" / "policy" / "policy.toml"

RE_UNSAFE_USE = re.compile(
    r"\bunsafe\s*\{|\bunsafe\s+fn\b|\bunsafe\s+impl\b|\bunsafe\s+trait\b|#!?\[\s*unsafe\s*\("
)
RE_ALLOW_UNSAFE = re.compile(r"#!?\[allow\([^)]*unsafe_code[^)]*\)\]")
RE_TEST_MOD_START = re.compile(r"^\s*(?:pub\s+)?mod\s+[a-zA-Z0-9_]+\s*\{")
RE_CFG_TEST = re.compile(r"^\s*#\[cfg\([^)]*\btest\b[^)]*\)\]")
RE_ALLOW_ATTR_START = re.compile(r"#!?\[allow\(")
RE_ALLOW_REASON = re.compile(r"\breason\s*=")
RE_STR_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')
RE_CRATE_DENY_DIRECT = re.compile(r"^#!\[\s*(?:deny|forbid)\s*\((.*)\)\s*\]$", re.DOTALL)
RE_CRATE_DENY_CFG_NOT_TEST = re.compile(
    r"^#!\[\s*cfg_attr\s*\(\s*not\s*\(\s*test\s*\)\s*,\s*"
    r"(?:deny|forbid)\s*\((.*)\)\s*,?\s*\)\s*\]$",
    re.DOTALL,
)
RE_ZERO_LEGACY = re.compile(r"::legacy\b|\b(?:crate|super|self)::legacy\b|\bmod\s+legacy\b")
RE_PATH_ATTR = re.compile(r"#!?\[\s*path\s*=")
RE_PUB_USE_GLOB = re.compile(r"\bpub(?:\([^)]*\))?\s+use\s+[^;]*::\*\s*;")
RE_VML_EXTERN_ABI = re.compile(r'\bextern\s+"(?:C|system)(?:-unwind)?"')
RE_VML_FORBIDDEN_LIBM_METHOD = re.compile(
    r"\.(?:powi|powf|exp|exp2|exp_m1|ln|log|log2|log10|ln_1p|"
    r"sin|cos|sin_cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|"
    r"hypot|cbrt|floor|ceil|round|round_ties_even|trunc|fract|rem_euclid|div_euclid)\s*\("
)
RE_VML_MUL_ADD = re.compile(r"\.mul_add\s*\(")

DIFF_FORBIDDEN: list[tuple[str, re.Pattern[str], str | None]] = [
    ("unwrap", re.compile(r"\.unwrap\s*\("), None),
    ("expect", re.compile(r"\.expect\s*\("), "policy: allow-expect"),
    ("panic", re.compile(r"\bpanic!\s*\("), None),
    ("todo", re.compile(r"\b(?:todo|unimplemented)!\s*\("), None),
    ("dbg", re.compile(r"\bdbg!\s*\("), None),
    ("unreachable", re.compile(r"\bunreachable!\s*\("), "policy: allow-unreachable"),
    (
        "bare_allow_safety",
        re.compile(r"#!?\[allow\([^)]*clippy::(?:unwrap_used|expect_used|panic|indexing_slicing)"),
        "policy: allow-safety-lint",
    ),
]

HYGIENE_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("unix-home-path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    (
        "windows-user-path",
        re.compile(r"[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+[/\\]", re.IGNORECASE),
    ),
    ("local-mount-path", re.compile(r"/mnt/[A-Za-z0-9._-]+/")),
    (
        "personal-email",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?:163|126|qq|gmail|outlook|hotmail|icloud)\.com\b",
            re.IGNORECASE,
        ),
    ),
    (
        "private-rfc1918-ip",
        re.compile(
            r"(?:(?<=@)|(?<=//)|(?<=\")|(?<='))\b"
            r"(?:192\.168\.\d{1,3}\.\d{1,3}"
            r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "regional-mirror-url",
        re.compile(
            r"mirrors\.(?:aliyun\.com|tuna\.tsinghua\.edu\.cn|ustc\.edu\.cn)",
            re.IGNORECASE,
        ),
    ),
]

FORBIDDEN_TRACKED_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tracked-dotenv", re.compile(r"(?:^|/)\.env(?:\..+)?$")),
]

RE_FENCED_CODE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_MD_LINK = re.compile(r'(?:\]\(|href=")([^)"#]+)')

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{20,}\b")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool
    duration_s: float
    summary: str
    findings: list[str] = dataclasses.field(default_factory=list)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def run_cmd(cmd: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)


def production_prefix_end_line(src: str) -> int:
    """Return 1-based line number where inline `#[cfg(test)] mod ... {` begins, else EOF+1."""
    lines = src.splitlines()
    for idx, line in enumerate(lines):
        if RE_CFG_TEST.match(line) and "not(test)" not in line:
            for look in range(idx + 1, min(idx + 5, len(lines))):
                if RE_TEST_MOD_START.match(lines[look]):
                    return idx + 1
                if lines[look].strip() and not lines[look].lstrip().startswith("#["):
                    break
    return len(lines) + 1


def is_test_rs(rel: str) -> bool:
    name = Path(rel).name
    return (
        "/tests/" in f"/{rel}"
        or "/benches/" in f"/{rel}"
        or name == "tests.rs"
        or name.endswith(("_tests.rs", "_test.rs"))
    )


def _is_cfg_test_only_file(src: str) -> bool:
    for line in src.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        return stripped.startswith("#![cfg(test)]")
    return False


def detect_cycles(adj: dict[str, set[str]]) -> list[str]:
    findings: list[str] = []
    seen_cycles: set[tuple[str, ...]] = set()
    nodes = sorted(set(adj.keys()) | {dep for deps in adj.values() for dep in deps})
    state: dict[str, int] = {node: 0 for node in nodes}
    stack: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(adj.get(node, set())):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                cycle = stack[idx:]
                min_pos = min(range(len(cycle)), key=cycle.__getitem__)
                canonical = tuple(cycle[min_pos:] + cycle[:min_pos])
                if canonical not in seen_cycles:
                    seen_cycles.add(canonical)
                    chain = " -> ".join([*canonical, canonical[0]])
                    findings.append(f"dependency cycle detected: {chain}")
            elif dep_state == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2

    for node in nodes:
        if state[node] == 0:
            dfs(node)
    return findings


def scan_zero_legacy(repo_root: Path = REPO_ROOT) -> list[str]:
    findings: list[str] = []
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return findings

    for crate_dir in sorted(p for p in crates_dir.iterdir() if p.is_dir()):
        for candidate in (crate_dir / "src" / "legacy.rs", crate_dir / "src" / "legacy"):
            if candidate.exists():
                rel = candidate.relative_to(repo_root).as_posix()
                findings.append(f"{rel}: forbidden legacy module (workspace is zero-legacy)")

    for rs in sorted(crates_dir.rglob("*.rs")):
        rel = rs.relative_to(repo_root).as_posix()
        src = rs.read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), start=1):
            code = line.split("//", 1)[0]
            m = RE_ZERO_LEGACY.search(code)
            if m:
                findings.append(
                    f"{rel}:{lineno}: forbidden legacy reference `{m.group(0)}` "
                    "(workspace is permanently zero-legacy)"
                )
    return findings


def check_arch(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult(
            "arch", False, time.monotonic() - t0, "cargo metadata failed", [res.stderr.strip()]
        )

    meta = json.loads(res.stdout)
    arch = cfg["architecture"]
    tiers: dict[str, str] = arch["tiers"]
    tier_ranks: dict[str, int] = arch["tier_ranks"]
    heavy_deps: dict[str, list[str]] = arch.get("heavy_deps", {})
    independent_siblings: list[list[str]] = arch.get("independent_siblings", [])
    no_build_rs: set[str] = set(arch.get("no_build_rs", []))
    zero_ws_deps: set[str] = set(arch.get("zero_workspace_deps", []))
    forbidden_prod_deps: set[str] = set(arch.get("forbidden_prod_deps", []))
    bench_only: set[str] = set(arch.get("bench_only_crates", []))

    findings: list[str] = []
    pkg_deps: dict[str, list[str]] = {}
    build_rs_crates: set[str] = set()
    for pkg in meta["packages"]:
        name = pkg["name"]
        if name in bench_only and pkg.get("publish") != []:
            findings.append(f"benchmark crate `{name}` must set publish = false")
        if (Path(pkg["manifest_path"]).parent / "build.rs").exists():
            build_rs_crates.add(name)
        pkg_deps[name] = [
            dep["name"]
            for dep in pkg.get("dependencies", [])
            if dep.get("kind") in (None, "build")
        ]

    ws_names = set(pkg_deps.keys())
    for name in sorted(set(tiers) - ws_names):
        findings.append(f"workspace crate missing from cargo metadata: {name}")
    adj: dict[str, set[str]] = defaultdict(set)

    for name in sorted(ws_names):
        tier = tiers.get(name)
        if tier is None:
            findings.append(f"crate `{name}` missing from tools/policy/policy.toml [architecture.tiers]")
        elif tier not in tier_ranks:
            findings.append(f"crate `{name}` has unknown tier `{tier}`")
        if name in no_build_rs and name in build_rs_crates:
            findings.append(f"crate `{name}` must not have a build.rs")

        for dep_name in pkg_deps[name]:
            if dep_name in ws_names:
                adj[name].add(dep_name)
                if name in zero_ws_deps:
                    findings.append(
                        f"zero-workspace-deps violation: `{name}` -> `{dep_name}`"
                    )
                dep_tier = tiers.get(dep_name)
                if (
                    tier in tier_ranks
                    and dep_tier in tier_ranks
                    and tier_ranks[tier] < tier_ranks[dep_tier]
                ):
                    findings.append(
                        f"upward tier edge: `{name}` ({tier}) -> `{dep_name}` ({dep_tier})"
                    )
            if name not in bench_only and dep_name in forbidden_prod_deps:
                findings.append(
                    f"forbidden prod dependency `{dep_name}` in `{name}`"
                )
            if dep_name in heavy_deps and name not in set(heavy_deps[dep_name]):
                findings.append(
                    f"heavy dependency `{dep_name}` leaked into `{name}` "
                    f"(allowed: {heavy_deps[dep_name]})"
                )

    # cargo-deny license exceptions match a package anywhere in the graph.
    # Check the complete published graph independently, even when an optional
    # or target-specific dependency would bring a benchmark tool in indirectly.
    exceptions = load_config(repo_root / "deny.toml")["licenses"].get("exceptions", [])
    restricted = forbidden_prod_deps | bench_only | {r["crate"].split("@")[0] for r in exceptions}
    restricted.update(dep for dep, consumers in heavy_deps.items() if set(consumers) <= bench_only)
    cmd = ["cargo", "tree", "--workspace", "--all-features", "--target", "all",
           "--edges", "normal,build,dev", "--prefix", "none", "--format", "{p}"]
    for name in sorted(bench_only):
        cmd.extend(["--exclude", name])
    tree = run_cmd(cmd, cwd=repo_root)
    if tree.returncode:
        findings.append(f"cannot check publishable dependency tree: {tree.stderr.strip()}")
    else:
        resolved = {line.split()[0] for line in tree.stdout.splitlines() if line.strip()}
        for name in sorted((ws_names - bench_only) - resolved):
            findings.append(f"publishable crate missing from dependency tree: {name}")
        for name in sorted(restricted & resolved):
            findings.append(f"benchmark-only or forbidden package in publishable tree: {name}")

    findings.extend(detect_cycles(adj))

    for group in independent_siblings:
        group_set = set(group)
        for crate in group:
            for dep in sorted(adj.get(crate, set())):
                if dep in group_set and dep != crate:
                    findings.append(
                        f"independent sibling edge: `{crate}` -> `{dep}` "
                        f"(siblings {group} must be mutually independent)"
                    )

    findings.extend(scan_zero_legacy(repo_root))

    return CheckResult(
        "arch",
        not findings,
        time.monotonic() - t0,
        f"verified {len(pkg_deps)} crates across 4-layer DAG, "
        f"{len(forbidden_prod_deps)} forbidden prod deps & 0 legacy modules"
        if not findings
        else f"{len(findings)} architecture/isolation violation(s)",
        findings,
    )


def check_unsafe_audit(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    ua = cfg["unsafe_audit"]
    forbid_files: list[str] = ua.get("forbid_crates", [])
    allowed: dict[str, str] = ua.get("allowed_files", {})
    findings: list[str] = []

    for rel in forbid_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured forbid_crates file missing: {rel}")
        elif "#![forbid(unsafe_code)]" not in p.read_text(encoding="utf-8"):
            findings.append(f"{rel}: missing `#![forbid(unsafe_code)]`")

    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        for rs in sorted(crates_dir.rglob("*.rs")):
            rel = rs.relative_to(repo_root).as_posix()
            if is_test_rs(rel) or rel in allowed:
                continue
            src = rs.read_text(encoding="utf-8")
            prod_lines = [
                ln.split("//", 1)[0]
                for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
            ]
            prod = "\n".join(prod_lines)
            if RE_UNSAFE_USE.search(prod) or RE_ALLOW_UNSAFE.search(prod):
                findings.append(
                    f"{rel}: unauthorized unsafe code outside tools/policy/policy.toml allowlist"
                )

    return CheckResult(
        "unsafe-audit",
        not findings,
        time.monotonic() - t0,
        f"verified {len(forbid_files)} forbid(unsafe_code) crates & "
        f"{len(allowed)} audited unsafe file(s)"
        if not findings
        else f"{len(findings)} unauthorized unsafe finding(s)",
        findings,
    )


def _extract_balanced_bracket(text: str, start_idx: int) -> str:
    open_idx = text.find("[", start_idx)
    if open_idx == -1:
        return text[start_idx:]
    depth = 0
    in_str = False
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return text[start_idx:]


def _extract_crate_denied_lints(src: str) -> set[str]:
    prod_lines = [
        ln.split("//", 1)[0]
        for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
    ]
    prod = "\n".join(prod_lines)
    lints: set[str] = set()
    pos = 0
    while True:
        idx = prod.find("#![", pos)
        if idx == -1:
            break
        attr = _extract_balanced_bracket(prod, idx)
        pos = idx + max(len(attr), 3)
        m = RE_CRATE_DENY_DIRECT.match(attr) or RE_CRATE_DENY_CFG_NOT_TEST.match(attr)
        if not m:
            continue
        for token in m.group(1).split(","):
            name = re.sub(r"\s+", "", token)
            if name:
                lints.add(name)
    return lints


def check_strict_lint_ratchet(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    slr = cfg.get("strict_lint_ratchet", {})
    required_lints: list[str] = slr.get("required_lints", [])
    crate_files: list[str] = slr.get("crates", [])
    findings: list[str] = []

    for rel in crate_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured strict_lint_ratchet crate missing: {rel}")
            continue
        enforced = _extract_crate_denied_lints(p.read_text(encoding="utf-8"))
        missing = [lint for lint in required_lints if lint not in enforced]
        if missing:
            findings.append(f"{rel}: missing strict ratchet lint(s): {', '.join(missing)}")

    return CheckResult(
        "strict-lint-ratchet",
        not findings,
        time.monotonic() - t0,
        f"verified {len(crate_files)} crate(s) enforce {len(required_lints)} strict lint(s)"
        if not findings
        else f"{len(findings)} strict-lint-ratchet violation(s)",
        findings,
    )


def check_structural_hygiene(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    sh = cfg.get("structural_hygiene", {})
    max_prod_loc = int(sh.get("max_prod_loc", 1550))
    findings: list[str] = []

    crates_dir = repo_root / "crates"
    scanned_rs = 0
    observed_max_prod_loc = 0

    if crates_dir.is_dir():
        for crate_dir in sorted(p for p in crates_dir.iterdir() if p.is_dir()):
            src_dir = crate_dir / "src"
            if not src_dir.is_dir():
                continue
            for sub in sorted(p for p in src_dir.rglob("*") if p.is_dir()):
                rs_children = [x for x in sub.iterdir() if x.is_file() and x.suffix == ".rs"]
                dir_children = [x for x in sub.iterdir() if x.is_dir()]
                if len(rs_children) == 1 and not dir_children:
                    rel_dir = sub.relative_to(repo_root).as_posix()
                    findings.append(
                        f"{rel_dir}/: single-file subdirectory containing only `{rs_children[0].name}`"
                    )

        for rs in sorted(crates_dir.rglob("*.rs")):
            scanned_rs += 1
            rel = rs.relative_to(repo_root).as_posix()
            parts = rel.split("/")
            in_src = len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src"

            if in_src and rs.name == "mod.rs":
                findings.append(
                    f"{rel}: forbidden `mod.rs` (use Rust 2024 `<name>.rs` + `<name>/*.rs`)"
                )

            src = rs.read_text(encoding="utf-8")
            lines = src.splitlines()

            for lineno, line in enumerate(lines, start=1):
                code = RE_STR_LITERAL.sub('""', line.split("//", 1)[0])
                if RE_PATH_ATTR.search(code):
                    findings.append(f"{rel}:{lineno}: forbidden `#[path = ...]` attribute")

            if not in_src or is_test_rs(rel) or _is_cfg_test_only_file(src):
                continue

            prod_end = production_prefix_end_line(src)
            prod_loc = prod_end - 1
            if prod_loc > observed_max_prod_loc:
                observed_max_prod_loc = prod_loc

            prod_code = "\n".join(
                RE_STR_LITERAL.sub('""', ln.split("//", 1)[0]) for ln in lines[:prod_loc]
            )
            for m in RE_PUB_USE_GLOB.finditer(prod_code):
                lineno = prod_code.count("\n", 0, m.start()) + 1
                findings.append(f"{rel}:{lineno}: forbidden production `pub use *`")

            if prod_loc > max_prod_loc:
                findings.append(
                    f"{rel}: {prod_loc} prod LOC exceeds max_prod_loc ({max_prod_loc})"
                )

    return CheckResult(
        "structural-hygiene",
        not findings,
        time.monotonic() - t0,
        f"verified {scanned_rs} .rs file(s): 0 mod.rs, 0 #[path], 0 pub use *, "
        f"0 single-file dirs, max prod LOC {observed_max_prod_loc} <= {max_prod_loc}"
        if not findings
        else f"{len(findings)} structural-hygiene violation(s)",
        findings,
    )


def _is_item_cfg_test(lines: list[str], lineno_1based: int) -> bool:
    idx = lineno_1based - 2
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("//"):
            idx -= 1
            continue
        if stripped.startswith("#["):
            if RE_CFG_TEST.match(lines[idx]) and "not(test)" not in stripped:
                return True
            idx -= 1
            continue
        break
    return False


def _extract_allow_attr_at(lines: list[str], lineno_1based: int, fallback_code: str) -> str:
    idx = lineno_1based - 1
    if 0 <= idx < len(lines):
        m = RE_ALLOW_ATTR_START.search(lines[idx])
        if m:
            raw_window = [
                ln
                for ln in lines[idx : min(len(lines), idx + 25)]
                if not ln.lstrip().startswith("//")
            ]
            if raw_window:
                return _extract_balanced_bracket("\n".join(raw_window), m.start())
    return fallback_code


def check_diff_guard(
    cfg: dict[str, Any], repo_root: Path = REPO_ROOT, base_ref: str = "HEAD"
) -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["git", "diff", "-U0", "--no-color", base_ref], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult(
            "diff-guard", True, time.monotonic() - t0, "skipped (git diff unavailable)"
        )

    added: list[tuple[str, int, str]] = []
    cur_file: str | None = None
    cur_line = 0
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
        elif line.startswith("@@ "):
            m = re.search(r"\+(\d+)", line)
            cur_line = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++") and cur_file:
            added.append((cur_file, cur_line, line[1:]))
            cur_line += 1

    allowed_unsafe = set(cfg.get("unsafe_audit", {}).get("allowed_files", {}).keys())
    prefix_cache: dict[str, int] = {}
    lines_cache: dict[str, list[str]] = {}
    findings: list[str] = []

    for rel, lineno, content in added:
        if not rel.endswith(".rs") or not rel.startswith("crates/") or is_test_rs(rel):
            continue
        if rel not in prefix_cache:
            full = repo_root / rel
            if full.is_file():
                text = full.read_text(encoding="utf-8")
                prefix_cache[rel] = production_prefix_end_line(text)
                lines_cache[rel] = text.splitlines()
            else:
                prefix_cache[rel] = 10**9
                lines_cache[rel] = []
        if lineno >= prefix_cache[rel]:
            continue
        stripped = content.strip()
        if stripped.startswith("//"):
            continue
        code_only = content.split("//", 1)[0]
        code_no_str = RE_STR_LITERAL.sub('""', code_only)
        file_lines = lines_cache[rel]
        if rel not in allowed_unsafe and (
            RE_UNSAFE_USE.search(code_only) or RE_ALLOW_UNSAFE.search(code_only)
        ):
            findings.append(f"{rel}:{lineno} [unsafe] {stripped}")
        for label, rx, allow_tag in DIFF_FORBIDDEN:
            if rx.search(code_only) and not (allow_tag and allow_tag in content):
                findings.append(f"{rel}:{lineno} [{label}] {stripped}")
        if RE_ALLOW_ATTR_START.search(code_no_str) and not _is_item_cfg_test(file_lines, lineno):
            attr_text = _extract_allow_attr_at(file_lines, lineno, code_only)
            if not RE_ALLOW_REASON.search(attr_text):
                findings.append(
                    f'{rel}:{lineno} [bare_allow] {stripped} (add `reason = "..."`)'
                )

    return CheckResult(
        "diff-guard",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(added)} added diff line(s); zero regressions"
        if not findings
        else f"{len(findings)} diff-guard regression(s)",
        findings,
    )


def _strip_markdown_code(text: str) -> str:
    def _keep_newlines(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_fences = RE_FENCED_CODE.sub(_keep_newlines, text)
    return RE_INLINE_CODE.sub("", no_fences)


def check_hygiene(repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    findings: list[str] = []
    binary_exts = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".parquet",
        ".so",
        ".dylib",
        ".dll",
        ".pyd",
        ".gz",
        ".zip",
        ".whl",
        ".bin",
    }

    files_to_scan: list[Path] = []
    if (repo_root / ".git").exists():
        tracked = run_cmd(["git", "ls-files"], cwd=repo_root)
        if tracked.returncode == 0:
            for line in tracked.stdout.splitlines():
                rel = line.strip()
                if not rel:
                    continue
                for label, rx in FORBIDDEN_TRACKED_PATH_PATTERNS:
                    if rx.search(rel) and not rel.endswith(".env.example"):
                        findings.append(f"{rel}: forbidden {label}")

        ls = run_cmd(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=repo_root,
        )
        if ls.returncode == 0:
            seen: set[str] = set()
            for line in ls.stdout.splitlines():
                rel = line.strip()
                if not rel or rel in seen or rel == "tools/policy/check_policy.py":
                    continue
                seen.add(rel)
                p = repo_root / rel
                if p.is_file() and p.suffix.lower() not in binary_exts:
                    files_to_scan.append(p)

    if not files_to_scan:
        for p in sorted(repo_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in binary_exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel.startswith((".git/", "target/", ".venv/")) or rel == "tools/policy/check_policy.py":
                continue
            files_to_scan.append(p)

    all_patterns = [*HYGIENE_FORBIDDEN, *SECRET_PATTERNS]
    for p in files_to_scan:
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = p.relative_to(repo_root).as_posix()
        for label, rx in all_patterns:
            m = rx.search(text)
            if m:
                lineno = text.count("\n", 0, m.start()) + 1
                findings.append(f"{rel}:{lineno}: forbidden {label} ({m.group(0)[:60]})")

        if p.suffix == ".md":
            clean_md = _strip_markdown_code(text)
            for m in RE_MD_LINK.finditer(clean_md):
                raw_href = m.group(1).strip()
                if not raw_href:
                    continue
                href = raw_href.split()[0].strip("<>")
                if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                if not (p.parent / href).resolve().exists():
                    lineno = clean_md.count("\n", 0, m.start()) + 1
                    findings.append(f"{rel}:{lineno}: broken relative link ({href})")

    return CheckResult(
        "hygiene",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(files_to_scan)} file(s): clean"
        if not findings
        else f"{len(findings)} hygiene/secret/link violation(s)",
        findings,
    )


def check_api_coverage(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    ac = cfg.get("api_coverage", {})
    manifest_rel = ac.get("manifest")
    if not manifest_rel:
        return CheckResult(
            "api-coverage",
            False,
            time.monotonic() - t0,
            "missing [api_coverage].manifest in tools/policy/policy.toml",
            ["tools/policy/policy.toml: missing `[api_coverage].manifest`"],
        )
    manifest_path = repo_root / manifest_rel
    if not manifest_path.is_file():
        return CheckResult(
            "api-coverage",
            False,
            time.monotonic() - t0,
            f"missing manifest {manifest_rel}",
            [f"missing api_coverage manifest: {manifest_rel}"],
        )
    manifest = api_coverage.load_manifest(manifest_path)
    rep = api_coverage.evaluate_api_coverage(manifest, repo_root)
    summary = (
        f"ratcheted {rep.tracked_numerical} numerical APIs "
        f"(oracle {len(rep.oracle_covered)}/{rep.tracked_numerical}, "
        f"bench {len(rep.bench_covered)}/{rep.tracked_numerical}, "
        f"extreme-scale {len(rep.extreme_scale_covered)}/{rep.extreme_scale_tracked}, "
        f"{rep.exempt_count} exempt)"
        if not rep.findings
        else f"{len(rep.findings)} api-coverage ratchet violation(s)"
    )
    return CheckResult(
        "api-coverage",
        not rep.findings,
        rep.duration_s,
        summary,
        rep.findings,
    )


def check_vml_no_libm(repo_root: Path = REPO_ROOT) -> CheckResult:
    """Enforce zero OS-`libm` std float method / extern ABI leaks in `linearspan-vml/src`."""
    t0 = time.monotonic()
    vml_src = repo_root / "crates" / "linearspan-vml" / "src"
    findings: list[str] = []
    scanned = 0

    if vml_src.is_dir():
        for rs in sorted(vml_src.rglob("*.rs")):
            scanned += 1
            rel = rs.relative_to(repo_root).as_posix()
            src = rs.read_text(encoding="utf-8")
            lines = src.splitlines()
            prod_end = production_prefix_end_line(src) - 1

            for idx in range(prod_end):
                lineno = idx + 1
                raw_code = lines[idx].split("//", 1)[0]
                code = RE_STR_LITERAL.sub('""', raw_code)

                if RE_VML_EXTERN_ABI.search(raw_code):
                    findings.append(
                        f"{rel}:{lineno}: forbidden extern C/system block in linearspan-vml"
                    )

                for m in RE_VML_FORBIDDEN_LIBM_METHOD.finditer(code):
                    findings.append(
                        f"{rel}:{lineno}: forbidden OS-libm float method `{m.group(0)}` in linearspan-vml"
                    )

                if RE_VML_MUL_ADD.search(code):
                    ctx = "\n".join(lines[max(0, idx - 12) : idx])
                    allowed_scalar = (
                        rel == "crates/linearspan-vml/src/simd/scalar.rs"
                        and 'target_feature = "fma"' in ctx
                        and "not(any(" not in ctx
                    )
                    allowed_x86 = (
                        rel == "crates/linearspan-vml/src/simd/x86_avx2.rs"
                        and '#[target_feature(enable = "fma")]' in ctx
                    )
                    if not (allowed_scalar or allowed_x86):
                        findings.append(
                            f"{rel}:{lineno}: unquarantined `.mul_add(` in linearspan-vml "
                            "(allowed only in compile-time hardware-FMA cfg arm in simd/scalar.rs "
                            "or #[target_feature(enable = \"fma\")] helpers in simd/x86_avx2.rs)"
                        )

    return CheckResult(
        "vml-no-libm",
        not findings,
        time.monotonic() - t0,
        f"verified {scanned} linearspan-vml source file(s): 0 OS-libm leaks"
        if not findings
        else f"{len(findings)} linearspan-vml OS-libm violation(s)",
        findings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workspace policy guard for LinearSpan.")
    parser.add_argument("--diff", action="store_true", help="Run only git diff-guard")
    parser.add_argument("--base", default="HEAD", help="Git base ref for --diff (default: HEAD)")
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    results = (
        [check_diff_guard(cfg, REPO_ROOT, args.base)]
        if args.diff
        else [
            check_arch(cfg, REPO_ROOT),
            check_unsafe_audit(cfg, REPO_ROOT),
            check_strict_lint_ratchet(cfg, REPO_ROOT),
            check_structural_hygiene(cfg, REPO_ROOT),
            check_diff_guard(cfg, REPO_ROOT, args.base),
            check_hygiene(REPO_ROOT),
            check_api_coverage(cfg, REPO_ROOT),
            check_vml_no_libm(REPO_ROOT),
        ]
    )

    print("\n=== LinearSpan Policy Check ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.name:<20s} ({r.duration_s:4.2f}s)  {r.summary}")
        for f in r.findings[:20]:
            print(f"         - {f}")
    ok = all(r.passed for r in results)
    print(f"Overall: {'PASS' if ok else 'FAIL'} ({sum(r.passed for r in results)}/{len(results)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
