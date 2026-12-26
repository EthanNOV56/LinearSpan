#!/usr/bin/env python3
"""Zero-build.rs, OSS-clean runtime hardware and git provenance utilities.

Collects runtime git, CPU, ISA, affinity, thread-budget, and Python/BLAS
metadata without emitting hostnames, usernames, local paths, IPs, MACs,
emails, or machine serial numbers. Also provides `# key=value` TSV comment
formatting/parsing and snapshot archiving under
`docs/developer/verification/snapshots/<YYYY-MM-DD>_<short-sha>_<arch>/`.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "docs" / "developer" / "verification" / "snapshots"

COMMON_FIELD_ORDER: tuple[str, ...] = (
    "git_sha",
    "git_dirty",
    "git_commit_date",
    "cpu_model",
    "arch",
    "os_kernel",
    "logical_cpus",
    "cpu_affinity",
    "scaling_governor",
    "isa_features",
    "rustc_version",
    "rayon_num_threads",
    "openblas_num_threads",
)

PYTHON_FIELD_ORDER: tuple[str, ...] = (
    "python_version",
    "numpy_version",
    "scipy_version",
    "openblas_info",
)

# Canonical SIMD/ISA feature order matching `crates/linearspan-bench/src/provenance.rs`.
X86_CPUINFO_FLAGS: tuple[tuple[str, str], ...] = (
    ("sse4_2", "sse4.2"),
    ("avx", "avx"),
    ("avx2", "avx2"),
    ("fma", "fma"),
    ("f16c", "f16c"),
    ("bmi2", "bmi2"),
    ("avx512f", "avx512f"),
    ("avx512dq", "avx512dq"),
    ("avx512bw", "avx512bw"),
    ("avx512vl", "avx512vl"),
    ("avx512cd", "avx512cd"),
)

ARM64_CPUINFO_FLAGS: tuple[tuple[str, str], ...] = (
    ("asimd", "neon"),
    ("asimddp", "dotprod"),
    ("fphp", "fp16"),
    ("sve", "sve"),
    ("sve2", "sve2"),
)

OSS_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unix-local-path",
        re.compile(
            r"(?:/home/|/users/|/root/|/mnt/|/tmp/|/var/|/opt/|/usr/|/etc/|/proc/|/sys/|/project/)",
            re.IGNORECASE,
        ),
    ),
    (
        "windows-local-path",
        re.compile(r"(?:[A-Za-z]:[/\\]|\\\\)"),
    ),
    (
        "email-address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "private-or-loopback-ipv4",
        re.compile(
            r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}"
            r"|127(?:\.\d{1,3}){3}"
            r"|169\.254(?:\.\d{1,3}){2}"
            r"|192\.168(?:\.\d{1,3}){2}"
            r"|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?![0-9.])"
        ),
    ),
    (
        "mac-address",
        re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b"),
    ),
    (
        "secret-token",
        re.compile(
            r"(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
            r"|\bgh[pousr]_[A-Za-z0-9]{36,}\b"
            r"|\bsk-(?:proj-)?[A-Za-z0-9]{20,}\b"
            r"|\bAKIA[0-9A-Z]{16}\b)"
        ),
    ),
)

GENERIC_IDENTITY_TOKENS: frozenset[str] = frozenset(
    {
        "root",
        "user",
        "admin",
        "runner",
        "linux",
        "intel",
        "amd",
        "arm",
        "python",
        "rust",
        "builder",
        "nobody",
        "localhost",
        "ubuntu",
        "debian",
        "fedora",
        "arch",
        "macos",
        "darwin",
        "windows",
        "generic",
    }
)


def _runtime_identity_tokens() -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for env_key in ("USER", "LOGNAME", "USERNAME"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 4 and val.lower() not in GENERIC_IDENTITY_TOKENS:
            tokens.append(("runtime-username", val))
    try:
        host = socket.gethostname().strip()
    except OSError:
        host = ""
    if host:
        short_host = host.split(".", 1)[0]
        for candidate in {host, short_host}:
            if len(candidate) >= 4 and candidate.lower() not in GENERIC_IDENTITY_TOKENS:
                tokens.append(("runtime-hostname", candidate))
    return tokens


def find_oss_violations(
    text: str,
    *,
    check_runtime_identity: bool = True,
    extra_forbidden: Iterable[str] = (),
) -> list[str]:
    """Return list of OSS cleanliness violation tags found in `text`."""
    findings: list[str] = []
    for label, pattern in OSS_FORBIDDEN_PATTERNS:
        if pattern.search(text):
            findings.append(label)
    if check_runtime_identity:
        for label, token in _runtime_identity_tokens():
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", text, re.IGNORECASE):
                if label not in findings:
                    findings.append(label)
    for token in extra_forbidden:
        if token and re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            findings.append(f"forbidden-token:{token}")
    return findings


def assert_oss_clean(
    text: str,
    *,
    context: str = "payload",
    check_runtime_identity: bool = True,
    extra_forbidden: Iterable[str] = (),
) -> None:
    """Raise ValueError if `text` contains any PII, local path, or secret."""
    violations = find_oss_violations(
        text,
        check_runtime_identity=check_runtime_identity,
        extra_forbidden=extra_forbidden,
    )
    if violations:
        raise ValueError(f"{context} failed OSS-cleanliness check: {', '.join(violations)}")


def sanitize_value(value: str | None, *, fallback: str = "unknown") -> str:
    """Collapse whitespace/control chars and reject OSS-unclean values."""
    if value is None:
        return fallback
    cleaned = re.sub(r"[\x00-\x1f\x7f\s]+", " ", str(value)).strip()
    if not cleaned:
        return fallback
    if find_oss_violations(cleaned):
        return fallback
    return cleaned


def format_cpu_list(cpus: Iterable[int]) -> str:
    """Format an iterable of CPU IDs compactly (e.g. `{0,1,2,3,8}` -> `'0-3,8'`)."""
    ordered = sorted(set(int(c) for c in cpus))
    if not ordered:
        return "unknown"
    ranges: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = cpu
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def _run_cmd(args: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        with subprocess.Popen(
            args,
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as proc:
            try:
                stdout, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return None
            if proc.returncode != 0:
                return None
            return stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _collect_git_metadata(cwd: Path) -> tuple[str, str, str]:
    sha_raw = _run_cmd(["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd)
    git_sha = "unknown"
    if sha_raw:
        candidate = sha_raw.strip().lower()
        if re.fullmatch(r"[0-9a-f]{4,40}", candidate):
            git_sha = candidate

    dirty_raw = _run_cmd(["git", "status", "--porcelain"], cwd=cwd)
    if dirty_raw is None:
        git_dirty = "unknown"
    else:
        git_dirty = "true" if dirty_raw.strip() else "false"

    date_raw = _run_cmd(["git", "show", "-s", "--format=%cI", "HEAD"], cwd=cwd)
    git_commit_date = sanitize_value(date_raw)
    return git_sha, git_dirty, git_commit_date


def _read_proc_cpuinfo() -> str:
    try:
        return Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_cpu_model(cpuinfo: str) -> str:
    for prefix in ("model name", "Model", "Hardware", "Processor"):
        for line in cpuinfo.splitlines():
            key, sep, val = line.partition(":")
            if sep and key.strip() == prefix and val.strip():
                return sanitize_value(val)
    if sys.platform == "darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return sanitize_value(brand)
    return sanitize_value(platform.processor())


def _collect_arch() -> str:
    machine = platform.machine().strip()
    if machine.lower() in ("amd64", "x86_64"):
        return "x86_64"
    if machine.lower() in ("arm64", "aarch64"):
        return "aarch64"
    return sanitize_value(machine)


def _collect_os_kernel() -> str:
    # Strictly sysname + release + machine (equivalent to `uname -srm`).
    # Never include `nodename` (hostname) or `version`.
    if hasattr(os, "uname"):
        u = os.uname()
        return sanitize_value(f"{u.sysname} {u.release} {u.machine}")
    return sanitize_value(f"{platform.system()} {platform.release()} {platform.machine()}")


def _collect_logical_cpus(cpuinfo: str) -> str:
    if cpuinfo:
        count = sum(
            1
            for line in cpuinfo.splitlines()
            if line.partition(":")[0].strip() == "processor" and ":" in line
        )
        if count > 0:
            return str(count)
    n = os.cpu_count()
    return str(n) if n is not None and n > 0 else "unknown"


def _collect_cpu_affinity() -> str:
    if hasattr(os, "sched_getaffinity"):
        try:
            return format_cpu_list(os.sched_getaffinity(0))
        except OSError:
            pass
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return sanitize_value(line.partition(":")[2])
    except OSError:
        pass
    return "unknown"


def _collect_scaling_governor() -> str:
    cpu_root = Path("/sys/devices/system/cpu")
    governors: set[str] = set()
    try:
        for entry in cpu_root.iterdir():
            name = entry.name
            if name.startswith("cpu") and name[3:].isdigit():
                gov_file = entry / "cpufreq" / "scaling_governor"
                try:
                    val = sanitize_value(gov_file.read_text(encoding="utf-8", errors="replace"))
                    if val != "unknown":
                        governors.add(val)
                except OSError:
                    continue
    except OSError:
        pass
    if governors:
        return ",".join(sorted(governors))
    try:
        return sanitize_value(
            (cpu_root / "cpu0" / "cpufreq" / "scaling_governor").read_text(
                encoding="utf-8", errors="replace"
            )
        )
    except OSError:
        return "unknown"


def _collect_isa_features(cpuinfo: str, arch: str) -> str:
    flags: set[str] = set()
    for line in cpuinfo.splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip() in ("flags", "Features"):
            flags.update(tok.lower() for tok in val.split())
            break
    if not flags:
        return "unknown"
    mapping = X86_CPUINFO_FLAGS if arch in ("x86_64", "x86", "i386", "i686") else ARM64_CPUINFO_FLAGS
    detected = [canonical for raw, canonical in mapping if raw in flags]
    return ",".join(detected) if detected else "none"


def _collect_rustc_version() -> str:
    raw = _run_cmd(["rustc", "--version"])
    if not raw:
        return "unknown"
    first = raw.splitlines()[0] if raw.splitlines() else ""
    return sanitize_value(first)


def _read_env_setting(name: str) -> str:
    val = os.environ.get(name, "").strip()
    return sanitize_value(val) if val else "unset"


def _dist_version(dist_name: str) -> str:
    try:
        return sanitize_value(importlib.metadata.version(dist_name))
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _ast_dict_lookup(node: ast.AST, target_key: str) -> ast.AST | None:
    if not isinstance(node, ast.Dict):
        return None
    for key_node, val_node in zip(node.keys, node.values):
        if isinstance(key_node, ast.Constant) and key_node.value == target_key:
            return val_node
    return None


def _extract_blas_dict_from_config_file() -> dict[str, object] | None:
    """Parse `numpy/__config__.py` statically without importing native NumPy/BLAS."""
    spec = importlib.util.find_spec("numpy")
    if spec is None or not spec.origin:
        return None
    cfg_path = Path(spec.origin).with_name("__config__.py")
    try:
        source = cfg_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "CONFIG" not in targets:
                continue
            val = node.value
            if isinstance(val, ast.Call) and val.args:
                val = val.args[0]
            deps_node = _ast_dict_lookup(val, "Build Dependencies")
            if deps_node is None:
                continue
            blas_node = _ast_dict_lookup(deps_node, "blas")
            if blas_node is None:
                continue
            try:
                parsed = ast.literal_eval(blas_node)
            except (ValueError, SyntaxError):
                return None
            if isinstance(parsed, dict):
                return parsed
    return None


def collect_openblas_info(*, allow_numpy_import: bool = False) -> str:
    """Return OSS-clean BLAS name/version/config summary with zero local paths."""
    blas_dict: Mapping[str, object] | None = None
    if "numpy" in sys.modules:
        np_mod = sys.modules["numpy"]
        cfg = getattr(getattr(np_mod, "__config__", None), "CONFIG", None)
        if isinstance(cfg, Mapping):
            deps = cfg.get("Build Dependencies", {})
            if isinstance(deps, Mapping) and isinstance(deps.get("blas"), Mapping):
                blas_dict = deps["blas"]
    elif allow_numpy_import:
        try:
            import numpy as np  # noqa: PLC0415

            cfg = getattr(np.__config__, "CONFIG", {})
            if isinstance(cfg, Mapping):
                deps = cfg.get("Build Dependencies", {})
                if isinstance(deps, Mapping) and isinstance(deps.get("blas"), Mapping):
                    blas_dict = deps["blas"]
        except ImportError:
            blas_dict = None
    else:
        blas_dict = _extract_blas_dict_from_config_file()

    if not blas_dict:
        return "unknown"

    # Explicitly whitelist ONLY path-free fields; NEVER read lib/include/pc directories.
    name = sanitize_value(str(blas_dict.get("name", "")))
    version = sanitize_value(str(blas_dict.get("version", "")))
    ob_cfg = sanitize_value(str(blas_dict.get("openblas configuration", "")))
    parts = [p for p in (name, version) if p != "unknown"]
    summary = " ".join(parts)
    if ob_cfg != "unknown":
        summary = f"{summary} ({ob_cfg})" if summary else ob_cfg
    return sanitize_value(summary)


def collect_provenance(
    *,
    cwd: Path | None = None,
    include_python: bool = True,
    allow_numpy_import: bool = False,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Collect runtime git, hardware, thread, and optional Python provenance."""
    work_dir = cwd if cwd is not None else REPO_ROOT
    git_sha, git_dirty, git_commit_date = _collect_git_metadata(work_dir)
    cpuinfo = _read_proc_cpuinfo()
    arch = _collect_arch()

    meta: dict[str, str] = {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "git_commit_date": git_commit_date,
        "cpu_model": _parse_cpu_model(cpuinfo),
        "arch": arch,
        "os_kernel": _collect_os_kernel(),
        "logical_cpus": _collect_logical_cpus(cpuinfo),
        "cpu_affinity": _collect_cpu_affinity(),
        "scaling_governor": _collect_scaling_governor(),
        "isa_features": _collect_isa_features(cpuinfo, arch),
        "rustc_version": _collect_rustc_version(),
        "rayon_num_threads": _read_env_setting("RAYON_NUM_THREADS"),
        "openblas_num_threads": _read_env_setting("OPENBLAS_NUM_THREADS"),
    }
    if include_python:
        meta["python_version"] = sanitize_value(platform.python_version())
        meta["numpy_version"] = _dist_version("numpy")
        meta["scipy_version"] = _dist_version("scipy")
        meta["openblas_info"] = collect_openblas_info(allow_numpy_import=allow_numpy_import)
    if extra:
        for key, value in extra.items():
            clean_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_")
            if clean_key:
                meta[clean_key] = sanitize_value(value)
    return meta


def format_comment_header(metadata: Mapping[str, str]) -> str:
    """Format provenance metadata as `# key=value\\n` lines and verify OSS cleanliness."""
    lines: list[str] = []
    for key, value in metadata.items():
        clean_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_")
        if not clean_key:
            continue
        clean_val = sanitize_value(value)
        lines.append(f"# {clean_key}={clean_val}")
    payload = ("\n".join(lines) + "\n") if lines else ""
    assert_oss_clean(payload, context="provenance comment header")
    return payload


def parse_comment_header(lines: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """Split `#` comment lines from non-comment lines and extract `# key=value` pairs."""
    metadata: dict[str, str] = {}
    data_lines: list[str] = []
    for raw in lines:
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            body = stripped[1:].strip()
            if "=" in body:
                key, _, val = body.partition("=")
                key = key.strip()
                if key and re.fullmatch(r"[A-Za-z0-9_.-]+", key):
                    metadata[key] = val.strip()
        else:
            data_lines.append(raw)
    return metadata, data_lines


def write_metadata_json(path: Path, metadata: Mapping[str, str]) -> Path:
    """Write OSS-clean provenance metadata to `path` as formatted JSON."""
    clean = {str(k): sanitize_value(v) for k, v in metadata.items()}
    payload = json.dumps(clean, indent=2) + "\n"
    assert_oss_clean(payload, context=f"metadata JSON ({path.name})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path


def snapshot_dir_name(metadata: Mapping[str, str], *, date_str: str | None = None) -> str:
    """Build `<YYYY-MM-DD>_<short-sha>_<arch>` directory name from provenance."""
    if date_str is None:
        date_part = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    else:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str):
            raise ValueError(f"invalid snapshot date {date_str!r}; expected YYYY-MM-DD")
        date_part = date_str
    sha = sanitize_value(metadata.get("git_sha", "unknown"))
    sha_part = re.sub(r"[^0-9a-fA-F]", "", sha)[:12].lower() or "unknown"
    arch = sanitize_value(metadata.get("arch", "unknown"))
    arch_part = re.sub(r"[^A-Za-z0-9_-]", "", arch) or "unknown"
    return f"{date_part}_{sha_part}_{arch_part}"


def write_snapshot(
    artifacts: Mapping[str, str | bytes | Path],
    *,
    metadata: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
    date_str: str | None = None,
) -> Path:
    """Archive verified OSS-clean artifacts and `metadata.json` into a dated snapshot directory."""
    meta = dict(metadata) if metadata is not None else collect_provenance()
    root = base_dir if base_dir is not None else DEFAULT_SNAPSHOTS_DIR
    snap_dir = root / snapshot_dir_name(meta, date_str=date_str)

    # Validate everything before creating/writing files so failed checks leave no dirty artifacts.
    prepared: dict[str, bytes] = {}
    meta_clean = {str(k): sanitize_value(v) for k, v in meta.items()}
    meta_text = json.dumps(meta_clean, indent=2) + "\n"
    assert_oss_clean(meta_text, context="snapshot metadata.json")
    prepared["metadata.json"] = meta_text.encode("utf-8")

    for name, content in artifacts.items():
        if Path(name).name != name or name in ("", ".", "..", "metadata.json"):
            raise ValueError(f"invalid snapshot artifact filename: {name!r}")
        if isinstance(content, Path):
            raw_bytes = content.read_bytes()
        elif isinstance(content, bytes):
            raw_bytes = content
        else:
            raw_bytes = content.encode("utf-8")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"snapshot artifact {name!r} must be UTF-8 text") from exc
        assert_oss_clean(text, context=f"snapshot artifact {name}")
        prepared[name] = raw_bytes

    snap_dir.mkdir(parents=True, exist_ok=True)
    for name, data in prepared.items():
        (snap_dir / name).write_bytes(data)
    return snap_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--json", action="store_true", help="print OSS-clean provenance JSON")
    mode.add_argument("--header", action="store_true", help="print `# key=value` provenance header")
    mode.add_argument(
        "--check",
        nargs="*",
        type=Path,
        metavar="PATH",
        help=(
            "verify files/directories (or live provenance + archived snapshots when omitted) "
            "contain zero local paths, usernames, hostnames, IPs, MACs, or secrets"
        ),
    )
    mode.add_argument(
        "--snapshot",
        nargs="+",
        type=Path,
        metavar="ARTIFACT",
        help="archive TSV/oracle files with metadata.json into docs/developer/verification/snapshots/",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help="destination parent directory for --snapshot",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="override snapshot UTC date (YYYY-MM-DD)",
    )
    args = parser.parse_args(argv)

    if args.json:
        meta = collect_provenance()
        payload = json.dumps(meta, indent=2) + "\n"
        assert_oss_clean(payload, context="provenance JSON")
        sys.stdout.write(payload)
        return 0

    if args.header:
        meta = collect_provenance()
        sys.stdout.write(format_comment_header(meta))
        return 0

    if args.check is not None:
        failed = False
        checked_files = 0
        targets: list[Path] = []
        check_live = len(args.check) == 0

        if check_live:
            meta = collect_provenance()
            for label, payload in (
                ("live provenance JSON", json.dumps(meta, indent=2) + "\n"),
                ("live provenance header", format_comment_header(meta)),
            ):
                violations = find_oss_violations(payload)
                if violations:
                    failed = True
                    print(f"FAIL {label}: {', '.join(violations)}", file=sys.stderr)
            if not args.snapshots_dir.is_dir():
                print(f"FAIL {args.snapshots_dir}: snapshots directory not found", file=sys.stderr)
                return 1
            targets.extend(sorted(p for p in args.snapshots_dir.rglob("*") if p.is_file()))
        else:
            for path in args.check:
                if path.is_dir():
                    targets.extend(sorted(p for p in path.rglob("*") if p.is_file()))
                elif path.is_file():
                    targets.append(path)
                else:
                    failed = True
                    print(f"FAIL {path}: path not found", file=sys.stderr)

        for path in targets:
            checked_files += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            violations = find_oss_violations(text)
            if violations:
                failed = True
                print(f"FAIL {path}: {', '.join(violations)}", file=sys.stderr)

        if not failed:
            scope = " (+ live provenance)" if check_live else ""
            print(f"PASS: checked {checked_files} file(s){scope}; 0 violations")
        return 1 if failed else 0

    if args.snapshot:
        artifacts = {path.name: path for path in args.snapshot}
        snap_dir = write_snapshot(artifacts, base_dir=args.snapshots_dir, date_str=args.date)
        print(snap_dir.name)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
