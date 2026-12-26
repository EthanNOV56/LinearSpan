"""Paired multi-engine benchmarks. Run with a release linearspan-bench binary."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

if __package__:
    from . import provenance
    from .compare_benchmarks import ECOSYSTEM_HEADER, EIGEN_HEADER
    from .ecosystem_plan import PITCHED, SCHEDULES, cases, scipy_cases
else:
    _BENCH_DIR = str(Path(__file__).resolve().parent)
    if _BENCH_DIR not in sys.path:
        sys.path.insert(0, _BENCH_DIR)
    import provenance
    from compare_benchmarks import ECOSYSTEM_HEADER, EIGEN_HEADER
    from ecosystem_plan import PITCHED, SCHEDULES, cases, scipy_cases

ROOT = Path(__file__).resolve().parents[2]
ORACLES_DIR = ROOT / "tools" / "oracles"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS")


def rules():
    # Import NumPy only in processes with an explicit BLAS budget.
    if __package__:
        from . import ecosystem_validation as checks
    else:
        import ecosystem_validation as checks
    return checks


def specialist():
    if __package__ and "." in __package__:
        from ..oracles import scipy_benchmark
    else:
        oracles_dir = str(ORACLES_DIR)
        if oracles_dir not in sys.path:
            sys.path.insert(0, oracles_dir)
        import scipy_benchmark
    return scipy_benchmark


def python_engine(engine):
    return engine == "numpy" or engine.startswith("scipy-")


def thread_budget(engine, threads):
    # An opt-in LAPACK build also links OpenBLAS into the Rayon workers.
    # Allow only the active runtime to start a multithreaded pool.
    rayon = engine in ("linearspan", "faer")
    return {k: str(threads) if (k == "RAYON_NUM_THREADS") == rayon else "1"
            for k in THREAD_VARS}


def stats(raw, inner):
    values = [x / inner for x in raw]
    return statistics.median(values), min(values)


def pair(left, right, warmups, samples):
    a, b = [], []
    for i in range(warmups + samples):
        if i % 2:
            y = right.sample()
            x = left.sample()
        else:
            x = left.sample()
            y = right.sample()
        if i >= warmups:
            a.append(x)
            b.append(y)
    return a, b


def task_cpu_ns(task):
    return int((task / "schedstat").read_text().split()[0])


def cpu_snapshot(pid):
    """Linux scheduler time in nanoseconds, including waiting workers that spin."""
    result = {}
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            try:
                result[task.name] = task_cpu_ns(task)
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return {}
    return result


def block_snapshot(pid):
    """Keep task IDs local to a pair of snapshots. Either counter may be unavailable."""
    tasks, masks = {}, set()
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            counters = tasks[task.name] = {}
            try:
                for line in (task / "status").read_text(errors="replace").splitlines():
                    if line.startswith("Cpus_allowed_list:"):
                        masks.add(line.partition(":")[2].strip())
                    elif line.startswith("nonvoluntary_ctxt_switches:"):
                        counters["nonvoluntary_ctxt_switches"] = int(line.partition(":")[2])
            except (OSError, ValueError):
                pass
            try:
                counters["cpu_ns"] = task_cpu_ns(task)
            except (OSError, ValueError, IndexError):
                pass
    except OSError:
        return {}, set()
    return tasks, masks


def block_delta(before, after):
    start, end = before[0], after[0]
    result = {"cpus_allowed_list": sorted(before[1] | after[1])}
    # Newly created threads start at zero. Missing endpoints or exited threads
    # make a total unknowable, so omit it instead of reporting a partial count.
    if start and start.keys() <= end.keys():
        for key in ("nonvoluntary_ctxt_switches", "cpu_ns"):
            try:
                changes = [row[key] - (start[tid][key] if tid in start else 0)
                           for tid, row in end.items()]
            except KeyError:
                continue
            if min(changes) >= 0:
                result[key] = sum(changes)
    return result


def usage(worker):
    # Separate from all latency measurements. Use sufficiently long batches to
    # limit the fraction of wall time spent crossing the process boundary.
    before = cpu_snapshot(worker.pid)
    if not before:
        return {}
    start = time.perf_counter_ns()
    elapsed = 0
    while elapsed < 24_000_000:
        elapsed += worker.sample()
    wall = time.perf_counter_ns() - start
    after = cpu_snapshot(worker.pid)
    delta = [t - before[k] for k, t in after.items() if k in before]
    if not delta or wall <= 0:
        return {}
    return {"cpu_per_wall": round(sum(delta) / wall, 3),
            "busy_tasks": sum(t >= 0.05 * wall for t in delta), "wall_ns": wall}


class Remote:
    def __init__(self, proc, case, engine, payload):
        self.case = case
        self.pid = proc.pid
        self.stream = proc.stdout
        self.sink = proc.stdin
        self.sink.write(f"{engine} {case.wire_op} {case.rows} {case.cols} "
                        f"{case.threads} {case.inner}\n".encode("ascii"))
        if python_engine(engine):
            self.sink.write(hashlib.sha256(payload).digest())
        else:
            self.sink.write(payload)
        self.sink.flush()
        self.version = self.stream.readline().decode("ascii").strip()
        if not self.version:
            raise ValueError(f"{engine} failed to initialize")

    def sample(self):
        self.sink.write(b"t")
        self.sink.flush()
        ns = int(self.stream.readline())
        if ns <= 0:
            raise ValueError("nonpositive worker timing")
        return ns

    def result(self):
        import numpy as np
        checks = rules()
        self.sink.write(b"v")
        self.sink.flush()
        length = int(self.stream.readline())
        if length != checks.packet_size(self.case):
            raise ValueError("incorrect result length")
        packet = np.frombuffer(self.stream.read(length * 8), dtype="<f8")
        return checks.unpack(self.case, packet)


def numpy_config():
    import numpy as np
    info = getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {})
    return (np.__version__, info.get("name", "unknown"), info.get("version", "unknown"))


class PythonWorker:
    def __init__(self, case, engine, x, y):
        self.inner = case.inner
        self.pid = os.getpid()
        if engine == "numpy":
            self.result = rules().numpy_kernel(case, x, y)
            self.version = "+".join(numpy_config())
        elif engine.startswith("scipy-"):
            self.result = specialist().scipy_kernel(case, engine, x, y)
            self.version = specialist().version()
        else:
            raise ValueError(f"unknown Python engine {engine}")

    def sample(self):
        kernel = self.result
        start = time.perf_counter_ns()
        for _ in range(self.inner):
            kernel()
        return time.perf_counter_ns() - start


def python_worker():
    import numpy as np
    checks = rules()
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    fields = reader.readline(256).decode("ascii").split()
    engine = fields[0] if fields else ""
    schedule = scipy_cases if engine.startswith("scipy-") else cases
    case = next((c for c in schedule(4) if engine in c.rivals and fields == [
        engine, c.wire_op, str(c.rows), str(c.cols), str(c.threads), str(c.inner)]), None)
    if case is None or not python_engine(engine):
        raise ValueError("invalid Python worker case")
    x, y = checks.fixture(case)
    if hashlib.sha256(wire_input(case, x, y)).digest() != reader.read(32):
        raise ValueError("Python worker fixture mismatch")
    np.seterr(over="raise", invalid="raise", divide="raise")
    runner = PythonWorker(case, engine, x, y)
    writer.write((runner.version + "\n").encode("ascii"))
    writer.flush()
    while True:
        cmd = reader.read(1)
        if cmd == b"q":
            return 0
        if cmd == b"t":
            writer.write(f"{runner.sample()}\n".encode("ascii"))
        elif cmd == b"v":
            packet = checks.pack(case, runner.result())
            writer.write(f"{len(packet)//8}\n".encode("ascii"))
            writer.write(packet)
        else:
            raise ValueError("invalid Python sample command")
        writer.flush()


def wire_input(case, x, y):
    # Keep the unused finite canaries in the packet and its digest. The Rust
    # and NumPy views must have the same physical leading dimension.
    if case.variant in PITCHED:
        if x.base is None or x.base.shape != (case.rows, 2*case.cols):
            raise ValueError("incomplete strided input")
        x = x.base
    return (x.astype("<f8", copy=False).tobytes(order="A") +
            y.astype("<f8", copy=False).tobytes(order="A"))


def cpp_worker(binary):
    return binary.with_name("linearspan-eigen" + binary.suffix)


@contextmanager
def worker(binary, case, engine, x, y, payload):
    if python_engine(engine) and case.threads == 1:
        yield PythonWorker(case, engine, x, y)
        return
    if engine in ("eigen", "cholmod"):
        binary = cpp_worker(binary)
    args = ([sys.executable, "-B", __file__, "--python-worker"] if python_engine(engine)
            else [binary, "--ecosystem-worker"])
    env = dict(os.environ, **thread_budget(engine, case.threads))
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            yield Remote(proc, case, engine, payload)
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.stdin.close()
            if proc.wait() != 0:
                raise ValueError(f"{engine} failed at exit")
        finally:
            if proc.poll() is None:
                proc.kill()


def noop_ns():
    # The Python loop is part of public NumPy latency. Report this lower
    # bound on dispatch cost separately and never subtract it from samples.
    def noop():
        return None

    measurements = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(10_000):
            noop()
        measurements.append((time.perf_counter_ns() - start) / 10_000)
    return statistics.median(measurements)


def inspect(case, x, y, runner):
    checks = rules()
    result = runner.result()
    try:
        return checks.check(case, x, y, result)
    except (ValueError, FloatingPointError) as exc:
        return str(exc)


def blocks(samples):
    # Split the samples evenly, reversing the order on the second pass.
    # Each of the two process lifetimes per side has its own warm-up.
    first, second = samples - samples // 2, samples // 2
    yield 0, first
    yield 1, first
    if second:
        yield 1, second
        yield 0, second


def measure(args, case, rival, x, y, payload, *, diagnostics=None):
    if not args.smoke and (case.samples <= 0 or case.samples % 2):
        raise ValueError("paired timing requires a positive even sample count")
    samples = 1 if args.smoke else case.samples
    warmups = 1 if args.smoke else 2
    errors, usage_pair = [0., 0.], []
    if case.threads == 1:
        with worker(args.binary, case, "linearspan", x, y, payload) as left, \
                worker(args.binary, case, rival, x, y, payload) as right:
            a, b = pair(left, right, warmups, samples)
            version = right.version
            for i, runner in enumerate((left, right)):
                errors[i] = inspect(case, x, y, runner)
                if args.profile:
                    usage_pair.append(usage(runner))
    else:
        # A multi-thread BLAS pool can actively spin long after the timed
        # call. Exit each process before its rival starts, including when
        # the idle implementation would otherwise be LinearSpan.
        engines = ("linearspan", rival)
        values = ([], [])
        version = None
        profile_blocks = args.profile and case.threads == 4 and diagnostics is not None
        if profile_blocks:
            diagnostics["blocks"] = []
        for i, count in blocks(samples):
            with worker(args.binary, case, engines[i], x, y, payload) as runner:
                if i == 1:
                    if version is not None and runner.version != version:
                        raise ValueError("changed backend version between blocks")
                    version = runner.version
                if profile_blocks:
                    before = block_snapshot(runner.pid)
                warmup_ns = runner.sample()
                values[i].extend(runner.sample() for _ in range(count))
                if profile_blocks:
                    diagnostics["blocks"].append({
                        "side": ("linearspan", "baseline")[i], "samples": count,
                        "warmup_ns": warmup_ns, **block_delta(before, block_snapshot(runner.pid))})
                error = inspect(case, x, y, runner)
                if isinstance(error, str):
                    errors[i] = error
                elif not isinstance(errors[i], str):
                    errors[i] = max(errors[i], error)
                if args.profile and len(usage_pair) == i:
                    usage_pair.append(usage(runner))
        a, b = values
    return a, b, errors, usage_pair, version, warmups


def group(args):
    import numpy as np
    checks = rules()
    np.seterr(over="raise", invalid="raise", divide="raise")
    output = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    print(json.dumps({"numpy": numpy_config(), "requested": args.group, "sampling": "alternating" if args.group == 1 else "isolated-blocks",
                      "python": sys.version.split()[0], "noop_ns": noop_ns(),
                      "cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}),
          file=sys.stderr, flush=True)
    failures = 0
    seen = set()
    suite = args.suite
    schedule = SCHEDULES[suite]
    binary_digest = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    extra = []
    if suite == "eigen":
        extra.append(hashlib.sha256(cpp_worker(args.binary).read_bytes()).hexdigest())
    backend = ""
    if suite == "ndarray-linalg":
        # Read the system backend version in the runner, outside both timers.
        version = subprocess.check_output(["pkg-config", "--modversion", "openblas"], text=True)
        backend = "+OpenBLAS-" + version.strip()
    if args.smoke:
        suite = "eco-smoke" if suite == "ecosystem" else suite + "-smoke"
    for case in schedule(args.group):
        if args.smoke and not case.variant and case.op in seen:
            continue
        seen.add(case.op)
        x, y = checks.fixture(case)
        payload = wire_input(case, x, y)
        digest = hashlib.sha256(payload).hexdigest()
        for rival in case.rivals:
            try:
                diagnostics = {}
                a, b, errors, usage_pair, version, warmups = measure(
                    args, case, rival, x, y, payload, diagnostics=diagnostics)
                bad = [name for name, err in zip(("linearspan", "baseline"), errors)
                       if isinstance(err, str)]
                validation = "fail-" + "-".join(bad) if bad else "pass"
                failures += bool(bad)
            except Exception as exc:
                raise ValueError(f"{case.name}, {rival}, {args.group}T: {exc}") from exc
            print(json.dumps({"case": case.name, "rival": rival, "threads": args.group,
                              "seed": case.seed, "sha256": digest, "error": errors,
                              "scheduler": usage_pair, "validation": validation, **diagnostics}),
                  file=sys.stderr, flush=True)
            output.writerow([suite, case.key(rival)[0],
                             case.threads, case.name, str(not bad).lower(), *stats(a, case.inner),
                             *stats(b, case.inner), rival, "required", version + backend, validation,
                             warmups, case.inner, ",".join(map(str, a)), ",".join(map(str, b)),
                             binary_digest, digest, *extra])
            sys.stdout.flush()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target"))
    exe = "linearspan-bench.exe" if os.name == "nt" else "linearspan-bench"
    parser.add_argument("--binary", type=Path, default=target / "release" / exe)
    parser.add_argument("--smoke", action="store_true", help="one regular size per operation and all regression fixtures, no release vote")
    parser.add_argument("--profile", action="store_true", help="extra Linux scheduler measurements")
    parser.add_argument("--single-cpu", type=int, metavar="CPU",
                        help="pin both sides of one-thread comparisons to one allowed Linux CPU")
    parser.add_argument("--metadata-json", type=Path, metavar="PATH",
                        help="write OSS-clean runtime provenance metadata JSON to PATH")
    suites = parser.add_mutually_exclusive_group()
    for name, help_text in (("scipy", "SciPy solver drivers"),
                            ("ndarray-linalg", "ndarray-linalg with system OpenBLAS"),
                            ("eigen", "Eigen (1T/4T with OpenMP) and CHOLMOD")):
        suites.add_argument("--" + name, action="store_const", const=name, dest="suite", help=help_text)
    parser.set_defaults(suite="ecosystem")
    parser.add_argument("--python-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--group", type=int, choices=(1, 4), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.python_worker:
        return python_worker()
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        parser.error("build the release binary with cargo build --release -p linearspan-bench")
    if args.suite == "eigen" and not cpp_worker(args.binary).is_file():
        parser.error("build the Eigen and CHOLMOD worker beside linearspan-bench")
    if args.single_cpu is not None:
        if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
            parser.error("--single-cpu requires CPU affinity support")
        try:
            if args.single_cpu not in os.sched_getaffinity(0):
                parser.error("--single-cpu must be in the current affinity mask")
            # Pin only the one-thread child, before NumPy import or worker
            # startup. Both sides inherit its mask, including Python workers.
            if args.group == 1:
                os.sched_setaffinity(0, {args.single_cpu})
        except OSError as exc:
            parser.error(f"cannot set CPU affinity: {exc}")
    if args.group:
        if any(os.environ.get(k) != "1" for k in THREAD_VARS):
            parser.error("launch the driver without --group to configure all thread budgets")
        return 3 if group(args) else 0
    extra_meta = {"suite": args.suite}
    if args.single_cpu is not None:
        extra_meta["single_cpu"] = str(args.single_cpu)
    if args.smoke:
        extra_meta["smoke"] = "true"
    meta = provenance.collect_provenance(allow_numpy_import=False, extra=extra_meta)
    if args.metadata_json is not None:
        provenance.write_metadata_json(args.metadata_json, meta)
    sys.stdout.write(provenance.format_comment_header(meta))
    print("\t".join(EIGEN_HEADER if args.suite == "eigen" else ECOSYSTEM_HEADER), flush=True)
    # NumPy's linked BLAS can read its budget at import time. Import it only
    # in fresh children after setting all thread variables.
    status = 0
    for threads in (1, 4):
        if not any(SCHEDULES[args.suite](threads)):
            continue
        # The coordinator's validation BLAS uses one thread. Only timed
        # worker processes receive the requested multi-thread budget.
        env = dict(os.environ, **{k: "1" for k in THREAD_VARS})
        cmd = [sys.executable, "-B", __file__, "--group", str(threads),
               "--binary", str(args.binary)]
        if args.single_cpu is not None and threads == 1:
            cmd.extend(["--single-cpu", str(args.single_cpu)])
        if args.smoke:
            cmd.append("--smoke")
        if args.suite != "ecosystem":
            cmd.append("--" + args.suite)
        if args.profile:
            cmd.append("--profile")
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode == 3:
            status = 3
        elif proc.returncode:
            return proc.returncode
    return status


if __name__ == "__main__":
    raise SystemExit(main())
