"""Compare repeated full, small or ecosystem runs against their case lists.

By default each required pair must beat its baseline in every run.
Use --release-0-1 for the inclusive 1.5x time limit. Observations never vote.
Use --all-rivals to group the complete ecosystem suites by input and thread count.
Exit 0 means the selected timing checks passed, 1 means a miss or a required
one-sided case in strict mode, and 2 means invalid or incomplete input.
This tool cannot certify the release, numerical accuracy or independent runs.
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
from statistics import median
import sys

if __package__:
    from . import ecosystem_plan
else:
    import ecosystem_plan

MANIFEST = Path(__file__).with_name("benchmark_cases.tsv")
CASE_HEADER = "suite regime threads_requested workload side role baseline".split()
HEADER = ("suite regime threads_requested workload comparable ls_median_ns "
          "ls_min_ns faer_median_ns faer_min_ns").split()
VERSIONED_HEADER = HEADER[:7] + (
    "baseline_median_ns baseline_min_ns baseline role baseline_version validation"
).split()
SAMPLED_HEADER = VERSIONED_HEADER + (
    "warmup_samples inner_iters ls_elapsed_ns baseline_elapsed_ns"
).split()
ECOSYSTEM_HEADER = SAMPLED_HEADER + ["binary_sha256", "input_sha256"]
EIGEN_HEADER = ECOSYSTEM_HEADER + ["cpp_binary_sha256"]


@dataclass(frozen=True)
class Measurement:
    side: str
    role: str
    version: str | None
    ratio: float | None
    plan: tuple[int, int, int] | None = None
    invalid: str | None = None
    binary: str | None = None
    payload: str | None = None
    cpp_binary: str | None = None
    ls_over_baseline: Fraction | None = None


def read_manifest(path):
    cases = {"small": {}, "full": {}}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        if next(reader, None) != CASE_HEADER:
            raise ValueError(f"{path}: incorrect manifest header")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if len(row) != len(CASE_HEADER) or any(not cell.strip() for cell in row):
                raise ValueError(f"{where}: incomplete case")
            suite, regime, threads, name, side, role, baseline = row
            if (suite not in ("small", "full", "both")
                    or side not in ("paired", "ls", "baseline")
                    or (side == "ls") != (baseline == "-")
                    or role not in ("required", "observation")):
                raise ValueError(f"{where}: invalid suite, side, role or baseline")
            key = regime, threads, name, baseline
            for target in cases.values() if suite == "both" else (cases[suite],):
                if key in target:
                    raise ValueError(f"{where}: duplicate case {key}")
                target[key] = side, role
    if path == MANIFEST:
        for suite, schedule in ecosystem_plan.SCHEDULES.items():
            cases[suite] = ecosystem_plan.manifest(schedule)
    return cases


def timing(mid, low):
    if mid == low == "":
        return None
    mid, low = float(mid), float(low)
    if not (0 < low <= mid and math.isfinite(mid)):
        raise ValueError("expected finite 0 < min <= median")
    return mid


def check_samples(values):
    """Validate both published summaries against chronological integer totals."""
    warmups, inner, left, right = values[8:]
    if not re.fullmatch(r"[0-9]+", warmups) or not re.fullmatch(r"[1-9][0-9]*", inner):
        raise ValueError("invalid warmup count or inner loop count")
    iterations = int(inner)
    counts = set()
    doubled_medians = []
    for raw, (mid, low) in ((left, values[:2]), (right, values[2:4])):
        if mid == low == "":
            if raw:
                raise ValueError("unexpected samples for missing side")
            continue
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", raw):
            raise ValueError("invalid elapsed nanoseconds")
        try:
            totals = sorted(map(int, raw.split(",")))
            samples = [float(x) / iterations for x in totals]
        except OverflowError as exc:
            raise ValueError("elapsed time or loop count out of range") from exc
        if not all(math.isfinite(x) and x > 0.0 for x in samples):
            raise ValueError("non-finite or zero sample")
        if median(samples) != float(mid) or min(samples) != float(low):
            raise ValueError("reported timing disagrees with samples")
        counts.add(len(samples))
        # Shared inner counts cancel. Keep even-sample midpoints exact.
        i = len(totals) // 2
        doubled_medians.append(totals[i] + totals[-1 - i])
    if len(counts) != 1:
        raise ValueError("unequal sample counts")
    relative = Fraction(*doubled_medians) if len(doubled_medians) == 2 else None
    return (int(warmups), iterations, counts.pop()), relative


def parse_row(row, versioned, expected, versions, *, ecosystem=False, cpp_binary=None):
    regime, threads, name, comparable, *values = row
    binary = payload = None
    if len(values) == 14:
        *values, binary, payload = values
        if not ecosystem or not all(re.fullmatch("[0-9a-f]{64}", s) for s in (binary, payload)):
            raise ValueError("invalid ecosystem SHA-256")
    ls, baseline_time = timing(*values[:2]), timing(*values[2:4])
    if ls is None and baseline_time is None:
        raise ValueError("both timings missing")
    side = "baseline" if ls is None else "ls" if baseline_time is None else "paired"
    invalid = None
    if ecosystem and versioned and side == "paired" and values[7] in (
            "fail-linearspan", "fail-baseline", "fail-linearspan-baseline"):
        invalid = values[7]
    if comparable != str(side == "paired" and invalid is None).lower():
        raise ValueError("comparable flag conflicts with timings")
    plan, relative = check_samples(values) if len(values) == 12 else (None, None)
    if versioned:
        baseline, role, version, validation = values[4:8]
        if validation != "pass" and invalid is None:
            raise ValueError(f"{name}: validation did not pass")
        if not version.strip() or (version == "-") != (side == "ls"):
            raise ValueError(f"{name}: missing or invalid baseline version")
        if versions.setdefault(baseline, version) != version:
            raise ValueError(f"{name}: mixed versions for {baseline}")
    else:
        # Historical PCG labels contain an outcome, not part of the case ID.
        name = re.sub(r"^(2D Grid 50x50 Jacobi-PCG) \([1-9][0-9]* it\)\Z", r"\1", name)
        baseline = "-" if side == "ls" else "faer"
        version = None

    key = regime, threads, name, baseline
    if key not in expected:
        raise ValueError(f"unexpected workload or baseline {key}")
    expected_side, expected_role = expected[key]
    if side != expected_side or (versioned and role != expected_role):
        raise ValueError(f"{key}: expected {expected_side} {expected_role}")
    ratio = (baseline_time / ls if side == "paired" and expected_role == "required"
             and invalid is None else None)
    if ratio is not None and not (ratio > 0 and math.isfinite(ratio)):
        raise ValueError("invalid timing ratio")
    return key, Measurement(side, expected_role, version, ratio, plan, invalid, binary, payload,
                            cpp_binary, relative if invalid is None else None)


def read_run(path, cases):
    rows = {}
    plans = ecosystem_plan.sample_plans()
    versions = {}
    suite = None
    cpp_binary = None
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = next(reader, None)
        if header not in (HEADER, VERSIONED_HEADER, SAMPLED_HEADER, ECOSYSTEM_HEADER, EIGEN_HEADER):
            raise ValueError(f"{path}: empty file or incorrect TSV header")
        for row in reader:
            try:
                if len(row) != len(header):
                    raise ValueError("wrong column count")
                if row[0] not in cases or (suite is not None and suite != row[0]):
                    raise ValueError("mixed or unknown suites")
                suite = row[0]
                if header == EIGEN_HEADER:
                    digest = row.pop()
                    if suite != "eigen" or not re.fullmatch("[0-9a-f]{64}", digest):
                        raise ValueError("unexpected or invalid C++ worker SHA-256")
                    if cpp_binary is not None and cpp_binary != digest:
                        raise ValueError("inconsistent C++ worker SHA-256")
                    cpp_binary = digest
                key, measurement = parse_row(row[1:], header != HEADER, cases[suite], versions,
                                             ecosystem=suite in ecosystem_plan.SCHEDULES, cpp_binary=cpp_binary)
                if suite in ecosystem_plan.SCHEDULES and measurement.plan != plans.get(key):
                    raise ValueError(f"unexpected ecosystem sample plan for {key}")
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                rows[key] = measurement
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty table")
    missing = cases[suite].keys() - rows.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return suite, rows


def report_rivals(groups):
    """Require LinearSpan to beat each scheduled driver in every paired run."""
    workloads = {}
    for tables in groups.values():
        for key in tables[0]:
            _, threads, name, rival = key
            wins, losses, invalid = workloads.setdefault((threads, name), ([], [], []))
            rows = [table[key] for table in tables]
            if any(row.invalid for row in rows):
                invalid.append(rival)
            elif all(row.ratio > 1 for row in rows):
                wins.append(rival)
            else:
                losses.append(rival)

    print("status\tthreads_requested\tworkload\twins\tties_or_losses\tinvalid")
    passed = 0
    for (threads, name), (wins, losses, invalid) in workloads.items():
        status = "INVALID" if invalid else "FAIL" if losses else "PASS"
        passed += status == "PASS"
        print(status, threads, name, ",".join(wins), ",".join(losses), ",".join(invalid), sep="\t")
    print(f"all rivals: {passed}/{len(workloads)} workloads faster in every run "
          f"against every scheduled baseline", file=sys.stderr)
    return int(passed != len(workloads))


def report_release(groups):
    """Apply the 0.1.0 timing scope in docs/developer/release-readiness.md."""
    required_ops = {"dot", "norm", "gemm", "solve", "lstsq", "cholrhs"}
    counts = {"required": Counter(), "follow-up": Counter()}
    failed = False
    print("status\tscope\tsuite\tregime\tthreads_requested\tworkload\tbaseline\tworst_ls_over_baseline\terrors")
    for suite, tables in groups.items():
        schedule = ecosystem_plan.SCHEDULES.get(suite)
        deferred = {case.key(rival) for t in (1, 4) for case in schedule(t)
                    if case.op not in required_ops for rival in case.rivals} if schedule else set()
        for key, row in tables[0].items():
            if row.role == "observation":
                print("OBSERVATION", "observation", suite, *key, "", "", sep="\t")
                continue
            scope = "follow-up" if key in deferred else "required"
            errors = {table[key].invalid for table in tables if table[key].invalid}
            if errors:
                status, ratio = "INVALID", ""
                failed |= scope == "required" or errors != {"fail-baseline"}
            else:
                worst = max(table[key].ls_over_baseline for table in tables)
                status = "WIN" if worst < 1 else "WITHIN" if worst <= Fraction(3, 2) else "OVER"
                # Avoid displaying a rounded tie or exact limit for a near miss.
                ratio = float(worst)
                if ratio in (1, 1.5) and worst != ratio:
                    ratio = worst
                failed |= scope == "required" and status == "OVER"
            counts[scope][status] += 1
            print(status, scope, suite, *key, ratio, ",".join(sorted(errors)), sep="\t")

    for scope, results in counts.items():
        if results:
            print(f"0.1.0 {scope}: {results.total()} pairs, {results['WIN']} wins, "
                  f"{results['WITHIN']} others within 1.5x limit, {results['OVER']} over, "
                  f"{results['INVALID']} invalid", file=sys.stderr)
    return int(failed or not counts["required"])


def compare(paths, *, strict=False, runs=None, manifest=MANIFEST, all_rivals=False, release_0_1=False):
    if not paths:
        raise ValueError("expected at least one run")
    if release_0_1:
        strict = True
        if manifest != MANIFEST:
            raise ValueError("0.1.0 requires the default manifest")
    if all_rivals and manifest != MANIFEST:
        raise ValueError("all rivals requires the default ecosystem schedules")
    cases = read_manifest(manifest)
    seen = set()
    groups = {}
    binaries = set()
    inputs = {}
    for path in paths:
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in seen:
            raise ValueError(f"{path}: duplicate run file")
        seen.add(identity)
        suite, rows = read_run(path, cases)
        if release_0_1 and not all_rivals and suite in ecosystem_plan.SCHEDULES:
            raise ValueError("0.1.0 ecosystem comparison requires --all-rivals")
        if all_rivals and suite not in ecosystem_plan.SCHEDULES:
            raise ValueError(f"{path}: expected an ecosystem suite")
        if not all_rivals and groups and suite not in groups:
            raise ValueError(f"{path}: inconsistent suites")
        tables = groups.setdefault(suite, [])
        if tables:
            if any(row.version != tables[0][key].version for key, row in rows.items()):
                raise ValueError(f"{path}: inconsistent baseline versions or TSV formats")
            if any(row.plan != tables[0][key].plan for key, row in rows.items()):
                raise ValueError(f"{path}: inconsistent sample plans or TSV formats")
        for key, row in rows.items():
            _, threads, name, _ = key
            if release_0_1 and (row.plan is None or (row.role == "required" and row.side != "paired")):
                raise ValueError(f"{path}: 0.1.0 requires raw samples and complete pairs for {name}")
            if ((strict or all_rivals) and row.side == "paired" and row.role == "required"
                    and row.plan is not None and (not row.plan[0] or row.plan[2] % 2)):
                raise ValueError(f"{path}: unbalanced paired timing plan for {name}")
            binaries.add(row.binary)
            if len(binaries) != 1 or (all_rivals and row.binary is None):
                raise ValueError(f"{path}: missing or inconsistent benchmark binary SHA-256")
            if suite == "eigen":
                if all_rivals and row.cpp_binary is None:
                    raise ValueError(f"{path}: missing C++ worker SHA-256")
                if tables and row.cpp_binary != tables[0][key].cpp_binary:
                    raise ValueError(f"{path}: inconsistent C++ worker SHA-256 or TSV formats")
            if row.payload and inputs.setdefault((threads, name), row.payload) != row.payload:
                raise ValueError(f"{path}: inconsistent input SHA-256 for {name} ({threads}T)")
        tables.append(rows)

    if all_rivals and groups.keys() != ecosystem_plan.SCHEDULES.keys():
        raise ValueError("expected all ecosystem suites")
    count = len(tables) if runs is None else runs
    if any(len(group) != count for group in groups.values()):
        raise ValueError(f"expected {count} runs per suite")
    if release_0_1:
        expected = 5 if suite == "small" else 3
        if count != expected:
            raise ValueError(f"0.1.0 requires {expected} runs per suite")
        return report_release(groups)
    if (strict or all_rivals) and count < 2:
        raise ValueError("strict comparison requires repeated runs")
    if all_rivals:
        return report_rivals(groups)

    failed = unresolved = invalid = paired = 0
    by_baseline = {}
    print("status\tregime\tthreads_requested\tworkload\tbaseline\tmedian_baseline_over_ls\tmin\tmax")
    for key, row in tables[0].items():
        rejected = {table[key].invalid for table in tables if table[key].invalid}
        won = False
        if rejected:
            invalid += 1
            print("INVALID-" + "+".join(sorted(rejected)), *key, "", "", "", sep="\t")
        elif row.role == "observation":
            print("OBSERVATION", *key, "", "", "", sep="\t")
        elif row.side != "paired":
            unresolved += 1
            print("ONE-SIDED", *key, "", "", "", sep="\t")
        else:
            ratios = [table[key].ratio for table in tables]
            miss = min(ratios) <= 1
            failed += miss
            won = not miss
            # statistics.median adds the middle values before dividing by two.
            mid = median(ratios)
            if not math.isfinite(mid):
                mid = median(value / 2 for value in ratios) * 2
            print("FAIL" if miss else "PASS", *key, mid, min(ratios), max(ratios), sep="\t")
        if row.role == "required" and row.side == "paired":
            paired += 1
            wins, total, errors = by_baseline.get(key[-1], (0, 0, 0))
            by_baseline[key[-1]] = wins + won, total + 1, errors + bool(rejected)
    mode = "strict" if strict else "diagnostic"
    print(f"{mode} {suite}: {len(tables)} run(s), {paired} required pairs, "
          f"{failed} tied or slower, {invalid} failed validation, {unresolved} required but unpaired", file=sys.stderr)
    if len(by_baseline) > 1:
        for name, (wins, count, errors) in sorted(by_baseline.items()):
            print(f"  {name}: {wins}/{count} faster in every run, {errors} failed validation", file=sys.stderr)
    return int(not paired or failed > 0 or invalid > 0 or (strict and unresolved > 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true",
                        help="require repeated runs and fail on unresolved comparisons")
    parser.add_argument("--all-rivals", action="store_true",
                        help="require all four ecosystem suites with matching Rust and C++ builds and inputs")
    parser.add_argument("--release-0-1", action="store_true",
                        help="check the 1.5x limit in three runs (five for small), requiring raw samples")
    parser.add_argument("--runs", type=int, help="exact number of expected process runs")
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="independent case list in tools/benchmark_cases.tsv format")
    args = parser.parse_args()
    try:
        raise SystemExit(compare(args.paths, strict=args.strict, runs=args.runs, manifest=args.manifest,
                                 all_rivals=args.all_rivals, release_0_1=args.release_0_1))
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
