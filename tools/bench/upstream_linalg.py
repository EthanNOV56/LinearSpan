"""Index linalg test definitions without importing or building upstream projects.

One row per source template, including ignored tests and macro definitions.
No parameter expansion, macro expansion, inheritance or name resolution.
SHA-256 identifies normalized syntax only. Imports, surrounding bindings and
fixtures can change behavior even for identical templates. Compare AST hashes
using the same Python version. Revisions identify HEAD, not local edits.
"""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

REPOS = ("faer-rs", "nalgebra", "ndarray", "numpy", "scipy", "ndarray-linalg")
EXTRA_REPOS = ("sprs", "kryst", "scikit-sparse", "pyamg")
SCOPES = ("linalg", "extended")
PYTHON_REPOS = frozenset({"numpy", "scipy", "scikit-sparse", "pyamg"})
SKIP_DIRS = frozenset({
    ".git",
    "target",
    "benches",
    "benchmarks",
    "examples",
    "_cython_examples",
    "__pycache__",
    "build",
    "dist",
})

# Explicit directory allowlists for crates whose tests are not nested under a
# literal `linalg/` directory.
LINALG_DIRS = {
    "ndarray-linalg": (
        ("ndarray-linalg", "src"),
        ("ndarray-linalg", "tests"),
        ("lax", "src"),
    ),
}

# Additional per-repo subtrees enabled under `--scope extended` (the default)
# and for optional `--extra-repos` checkouts.
EXTENDED_DIRS = {
    "faer-rs": (
        ("faer", "src", "operator"),
        ("faer", "src", "sparse"),
        ("faer", "src", "mat"),
        ("faer", "src", "col"),
        ("faer", "src", "row"),
        ("faer", "src", "diag"),
        ("faer", "src", "perm"),
        ("faer", "src", "stats"),
    ),
    "nalgebra": (
        ("nalgebra-sparse", "tests"),
        ("nalgebra-sparse", "src"),
        ("src", "sparse"),
        ("tests", "sparse"),
        ("tests", "core"),
        ("nalgebra-lapack", "src"),
    ),
    "ndarray": (
        ("crates", "blas-tests"),
        ("crates", "blas-mock-tests"),
        ("crates", "numeric-tests"),
    ),
    "scipy": (
        ("scipy", "sparse", "tests"),
        ("scipy", "sparse", "csgraph", "tests"),
    ),
    "sprs": (
        ("sprs", "src"),
        ("sprs", "tests"),
        ("src",),
        ("tests",),
    ),
    "kryst": (
        ("src",),
        ("tests",),
    ),
    "scikit-sparse": (
        ("sksparse", "tests"),
        ("tests",),
    ),
    "pyamg": (
        ("pyamg",),
    ),
}

# Single-file test modules enabled under `--scope extended`.
EXTENDED_FILES = {
    "faer-rs": frozenset({
        ("faer", "src", "operator.rs"),
        ("faer", "src", "sparse.rs"),
        ("faer", "src", "mat.rs"),
        ("faer", "src", "col.rs"),
        ("faer", "src", "row.rs"),
        ("faer", "src", "diag.rs"),
        ("faer", "src", "perm.rs"),
        ("faer", "src", "stats.rs"),
    }),
    "numpy": frozenset({
        ("numpy", "_core", "tests", "test_einsum.py"),
        ("numpy", "core", "tests", "test_einsum.py"),
        ("numpy", "lib", "tests", "test_twodim_base.py"),
        ("numpy", "lib", "tests", "test_shape_base.py"),
    }),
}


def digest(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def decorator_tail(decorator):
    func = decorator.func if isinstance(decorator, ast.Call) else decorator
    return ast.unparse(func).split(".")[-1]


def is_fixture(decorator):
    return decorator_tail(decorator) == "fixture"


def is_parametrize(decorator):
    return decorator_tail(decorator) == "parametrize"


def python_tests(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))

    def visit(node, classes):
        for item in ast.iter_child_nodes(node):
            if isinstance(item, ast.ClassDef):
                yield from visit(item, classes + [item])
            elif not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from visit(item, classes)
            elif item.name.startswith("test"):
                # Never descend into function bodies to collect nested helpers.
                if any(is_fixture(d) for d in item.decorator_list):
                    continue
                if ast.get_docstring(item, clean=False) is not None:
                    item.body.pop(0)
                if all(placeholder(stmt) for stmt in item.body):
                    continue
                raw_decorators = [d for obj in classes + [item]
                                  for d in obj.decorator_list]
                decorators = [ast.dump(d) for d in raw_decorators]
                macro = "parametrize" if any(is_parametrize(d) for d in raw_decorators) else ""
                name, item.name, item.decorator_list = item.name, "_", []
                yield dict(line=item.lineno, end=item.end_lineno, name=name,
                           suite=".".join(cls.name for cls in classes),
                           kind="method" if classes else "function", macro=macro,
                           sha256=digest([decorators, ast.dump(item)]))

    yield from visit(tree, [])


def placeholder(stmt):
    return isinstance(stmt, ast.Pass) or (
        isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        and (stmt.value.value is Ellipsis or isinstance(stmt.value.value, str))
    )


# Rust lexical subset for test items. Consume strings before looking for
# delimiters, comments and attributes. A lone apostrophe can start a lifetime.
TOKEN = re.compile(r"""
    (?P<skip>\s+|//[^\n]*) | (?P<block>/\*)
    | (?:br|cr|r)(?P<hashes>\#*)"
    | (?:b|c)?"(?:[^"\\]|\\[\s\S])*" | (?P<bad>")
    | b?'(?:[^'\\\n]|\\(?:x[\da-fA-F]{2}|u\{[\da-fA-F_]+\}|.))'
    | (?:r\#)?[^\W\d]\w* | \d\w*
    | ::|->|=>|==|!=|\.{2}=?|&&|\|\||<=|>=|\S
""", re.VERBOSE)
COMMENTS = re.compile(r"/\*|\*/")


def rust_tokens(source):
    pos, line = 0, 1
    while pos < len(source):
        match = TOKEN.match(source, pos)
        end = match.end()
        if match.lastgroup == "block":
            depth = 1
            for marker in COMMENTS.finditer(source, end):
                depth += 1 if marker[0] == "/*" else -1
                if depth == 0:
                    end = marker.end()
                    break
            else:
                raise ValueError(f"unclosed block comment at line {line}")
        elif match.lastgroup == "hashes":
            tail = '"' + match["hashes"]
            start = source.find(tail, end)
            if start == -1:
                raise ValueError(f"unclosed raw string at line {line}")
            end = start + len(tail)
        elif match.lastgroup == "bad":
            raise ValueError(f"unclosed string at line {line}")
        if match.lastgroup not in ("skip", "block"):
            yield source[pos:end], line
        line += source.count("\n", pos, end)
        pos = end


def test_tag(attrs):
    for attr in attrs:
        # Match both #[test] and qualified paths such as #[rstest::rstest].
        path = attr[:attr.index("(")] if "(" in attr else attr
        if path and path[-1] in ("test", "rstest", "quickcheck", "test_case", "proptest"):
            return path[-1]
    return ""


def rust_tests(path):
    tokens, lines, stack, functions, pairs = [], [], [], [], {}
    for i, (token, line) in enumerate(rust_tokens(path.read_text(encoding="utf-8"))):
        tokens.append(token)
        lines.append(line)
        if token in ("(", "[", "{"):
            stack.append(i)
        elif token in (")", "]", "}"):
            if not stack or tokens[stack[-1]] + token not in ("()", "[]", "{}"):
                raise ValueError(f"mismatched delimiter at line {line}")
            begin = stack.pop()
            pairs[i], pairs[begin] = begin, i
        elif token == "fn":
            functions.append((i, stack.copy()))
    if stack:
        raise ValueError(f"unclosed delimiter at line {lines[stack[-1]]}")

    for i, parents in functions:
        j = i
        while j and tokens[j - 1] in ("async", "const", "unsafe"):
            j -= 1
        modifiers = tokens[j:i]
        if j and tokens[j - 1] == ")":
            opening = pairs[j - 1]
            if opening and tokens[opening - 1] == "pub":
                j = opening - 1
        elif j and tokens[j - 1] == "pub":
            j -= 1
        attrs = []
        while j and tokens[j - 1] == "]":
            opening = pairs[j - 1]
            if not opening or tokens[opening - 1] != "#":
                break
            attrs.append(tokens[opening + 1:j - 1])
            j = opening - 1

        framework = ""
        if parents and parents[-1] >= 2 and tokens[parents[-1] - 1] == "!":
            framework = tokens[parents[-1] - 2]
        tag = test_tag(attrs)
        # Only quickcheck! supports implicit tests in this inventory.
        if not tag and framework != "quickcheck":
            continue
        kind = framework if framework in ("proptest", "quickcheck") else tag
        args = i + 3 if tokens[i + 1:i + 2] == ["$"] else i + 2
        # paste::item! builds the identifier inside [<...>]. Count the
        # template once, independent of its type and shape instantiations.
        if (framework == "item" and tokens[i + 1:i + 3] == ["[", "<"]
                and tokens[pairs[i + 1] - 1] == ">"):
            args = pairs[i + 1] + 1
        if args >= len(tokens) or tokens[args] != "(":
            raise ValueError(f"unsupported test signature at line {lines[i]}")
        body = pairs[args] + 1
        while body < len(tokens) and tokens[body] not in ("{", ";"):
            body = pairs[body] + 1 if tokens[body] in ("(", "[") else body + 1
        if body == len(tokens) or tokens[body] != "{":
            raise ValueError(f"missing test body at line {lines[i]}")
        end = pairs[body]
        if end == body + 1 and pairs[args] == args + 1:
            continue
        suite = "::".join(tokens[k - 1] for k in parents if k >= 2 and tokens[k - 2] == "mod")
        owner = next((tokens[k - 1] for k in reversed(parents)
                      if k >= 3 and tokens[k - 3:k - 1] == ["macro_rules", "!"]), "")
        # Keep modifiers and attributes that may affect test behavior.
        params = [a for a in attrs if a != ["test"]]
        yield dict(line=lines[i], end=lines[end], name="".join(tokens[i + 1:args]),
                   suite=suite, macro=owner, kind=kind,
                   sha256=digest([kind, params, modifiers + tokens[args:end + 1]]))


def revision(base):
    git = base / ".git"
    head = (git / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head[5:]
        if not ref.startswith("refs/") or ".." in Path(ref).parts:
            raise ValueError(f"invalid ref for {base.name}")
        if (git / ref).is_file():
            head = (git / ref).read_text().strip()
        else:
            packed = (git / "packed-refs").read_text().splitlines()
            head = next((s.split()[0] for s in packed if s.endswith(" " + ref)), "")
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", head):
        raise ValueError(f"invalid revision for {base.name}")
    return head


def fail(error):
    raise error


def _prefix_match(parts, prefixes):
    return any(parts[:len(prefix)] == prefix for prefix in prefixes)


def _include_file(repo, rel, scope):
    file_parts = rel.parts
    if any(part in SKIP_DIRS for part in file_parts):
        return False
    dir_parts = rel.parent.parts
    if repo in LINALG_DIRS:
        return _prefix_match(dir_parts, LINALG_DIRS[repo])
    if repo in EXTRA_REPOS:
        return "linalg" in dir_parts or _prefix_match(dir_parts, EXTENDED_DIRS.get(repo, ()))
    if "linalg" in dir_parts:
        return True
    if scope == "linalg":
        return False
    return (
        _prefix_match(dir_parts, EXTENDED_DIRS.get(repo, ()))
        or file_parts in EXTENDED_FILES.get(repo, frozenset())
    )


def sources(base, python, *, scope="extended"):
    if scope not in SCOPES:
        raise ValueError(f"unsupported scope {scope!r}; expected one of {SCOPES}")
    start = base / base.name if base.name in ("numpy", "scipy") else base
    for directory, dirs, files in os.walk(start, onerror=fail):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        rel_dir = Path(directory).relative_to(base)
        for name in sorted(files):
            if python:
                if not name.endswith(".py") or not (name.startswith("test_") or name.endswith("_test.py")):
                    continue
            elif not name.endswith(".rs"):
                continue
            rel_file = rel_dir / name
            if _include_file(base.name, rel_file, scope):
                yield rel_file


def counts(rows):
    return dict(raw=len(rows), unique=len({r["sha256"] for r in rows}),
                files=len({(r["repo"], r["file"]) for r in rows}))


def _resolve_repos(extra_repos):
    repos = list(REPOS)
    seen = set(repos)
    for repo in extra_repos:
        if repo not in EXTRA_REPOS:
            raise ValueError(f"unsupported extra repo {repo!r}; expected one of {EXTRA_REPOS}")
        if repo not in seen:
            repos.append(repo)
            seen.add(repo)
    return tuple(repos)


def inventory(root, *, scope="extended", extra_repos=()):
    if scope not in SCOPES:
        raise ValueError(f"unsupported scope {scope!r}; expected one of {SCOPES}")
    rows, revisions, stats = [], {}, {}
    for repo in _resolve_repos(extra_repos):
        base = root / repo
        revisions[repo] = revision(base)
        python = repo in PYTHON_REPOS
        scan = python_tests if python else rust_tests
        items = []
        for rel in sources(base, python, scope=scope):
            try:
                items.extend(dict(repo=repo, file=rel.as_posix(), **test)
                             for test in scan(base / rel))
            except ValueError as exc:
                raise ValueError(f"{repo}/{rel}: {exc}") from exc
        if not items:
            raise ValueError(f"no linalg test definitions in {repo}")
        stats[repo] = counts(items)
        rows.extend(items)
    rows.sort(key=lambda r: (r["repo"], r["file"], r["line"]))
    sizes = Counter(row["sha256"] for row in rows)
    unique = {}
    for row in rows:
        key = row["sha256"]
        first = unique.setdefault(key, row)
        row["group_size"] = sizes[key]
        row["representative"] = f"{first['repo']}/{first['file']}:{first['line']}"
    summary = dict(python=sys.version.split()[0], scope=scope, revisions=revisions,
                   linalg=stats, total=counts(rows))
    return rows, list(unique.values()), summary


def write_inventory(root, out, *, scope="extended", extra_repos=()):
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("output must be outside the source root")
    rows, unique, summary = inventory(root, scope=scope, extra_repos=extra_repos)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name, records in (("all.csv", rows), ("unique.csv", unique)):
            with (Path(tmp) / name).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        report = json.dumps(summary, indent=2) + "\n"
        (Path(tmp) / "summary.json").write_text(report, encoding="utf-8")
        for path in Path(tmp).iterdir():
            path.replace(out / path.name)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/oss"))
    parser.add_argument("--out", type=Path, default=Path("target/upstream-linalg"))
    parser.add_argument("--scope", choices=SCOPES, default="extended",
                        help="Path allowlist scope: narrow 'linalg' baseline or 'extended' (default).")
    parser.add_argument("--extra-repos", nargs="*", default=(), choices=EXTRA_REPOS,
                        help="Additional optional upstream checkouts to index.")
    return parser, parser.parse_args(argv)


if __name__ == "__main__":
    parser, args = parse_args()
    try:
        print(write_inventory(args.root, args.out, scope=args.scope,
                              extra_repos=args.extra_repos), end="")
    except (OSError, SyntaxError, ValueError) as error:
        parser.error(str(error))
