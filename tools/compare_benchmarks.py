"""Compare repeated --bench-tsv or --bench-small-tsv runs.

Each ratio uses the two medians from the same run. A workload passes only
when every ratio exceeds one. One-sided observations have no ratio or vote.
Exit codes: 0 all paired workloads pass, 1 performance misses, 2 invalid input.
"""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median

HEADER = ("suite regime threads_requested workload comparable ls_median_ns "
          "ls_min_ns faer_median_ns faer_min_ns").split()
# Also detect truncation of the first run, even if every file ends early.
SMALL = {("1", "1", "paired"): 16}
FULL = {
    **SMALL,
    **{("2", t, side): n for t in ("1", "4") for side, n in (("paired", 4), ("faer", 1))},
    **{("3", t, side): n for t in ("1", "4") for side, n in (("paired", 24), ("faer", 4))},
    ("4", "1", "paired"): 2, ("4", "1", "ls"): 4, ("4", "1", "faer"): 1,
}


def timing(mid, low):
    if mid == low == "":
        return None
    mid, low = float(mid), float(low)
    if not (0 < low <= mid and math.isfinite(mid)):
        raise ValueError("expected finite 0 < min <= median")
    return mid


def read_run(path):
    rows = {}
    counts = Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: empty file or incorrect TSV header")
        for row in reader:
            try:
                suite, regime, threads, name, comparable, *values = row
                if len(values) != 4 or not name.strip():
                    raise ValueError("missing workload or wrong column count")
                ls, faer = timing(*values[:2]), timing(*values[2:])
                if ls is None and faer is None:
                    raise ValueError("both timings missing")
                side = "faer" if ls is None else "ls" if faer is None else "paired"
                if comparable != str(side == "paired").lower():
                    raise ValueError("comparable flag conflicts with timings")
                key = suite, regime, threads, name
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                ratio = faer / ls if side == "paired" else None
                if ratio is not None and not (ratio > 0 and math.isfinite(ratio)):
                    raise ValueError("invalid timing ratio")
                rows[key] = side, ratio
                counts[regime, threads, side] += 1
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty table")
    suites = {key[0] for key in rows}
    if suites not in ({"small"}, {"full"}):
        raise ValueError(f"{path}: mixed or unknown suites {suites}")
    expected = Counter(SMALL if suites == {"small"} else FULL)
    if counts != expected:
        raise ValueError(f"{path}: missing {expected - counts}, unexpected {counts - expected}")
    return rows


def compare(paths):
    runs = [read_run(path) for path in paths]
    first = runs[0]
    for path, run in zip(paths, runs):
        if run.keys() != first.keys():
            raise ValueError(f"{path}: missing {first.keys() - run.keys()}, extra {run.keys() - first.keys()}")
        if any(row[0] != first[key][0] for key, row in run.items()):
            raise ValueError(f"{path}: inconsistent single-sided data")
    failed = skipped = 0
    print("status\tregime\tthreads_requested\tworkload\tmedian_faer_over_ls\tmin\tmax")
    for key in first:
        _, regime, threads, name = key
        if first[key][0] != "paired":
            skipped += 1
            print("ONE-SIDED", regime, threads, name, "", "", "", sep="\t")
            continue
        ratios = [run[key][1] for run in runs]
        miss = min(ratios) <= 1
        failed += miss
        print("FAIL" if miss else "PASS", regime, threads, name,
              median(ratios), min(ratios), max(ratios), sep="\t")
    return int(failed > 0 or skipped == len(first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    try:
        raise SystemExit(compare(parser.parse_args().paths))
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
