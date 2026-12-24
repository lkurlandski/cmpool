"""
Put single faults into cmpool and count those the CPU tests miss.

    mutate.py COVERAGE OUT_DIR [--per-file N] [--workers N] [--seed N] [--only FILE]
              [--skip RESULTS] [--gpu N --beyond COVERAGE --missed RESULTS] [--list]

COVERAGE is a coverage data file recorded with `--cov-context=test`: a fault runs only against the
tests that reach its line, in a copy of the tests, and stops at the first failure. Results are
appended to OUT_DIR/results.jsonl in random order, so a part of them is a random sample, too. Lines
no test reaches, module-level tables and error messages get no faults. A missed fault may still
change nothing (a speed-up, a second check): read each one. Run from the repo root.
"""

import argparse
import ast
import json
import os
import random
import shutil
import signal
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
PACKAGE = ROOT / "src/cmpool"
TIMEOUT = 300  # the slowest real run takes about 130 s; only endless loops get here
# Fast and most specific first, so that most faults are caught early.
ORDER = ["analysis", "validation", "geometry", "tiling", "reference", "modules", "in_place"]
LAST = ["dropout", "distributed"]
COMPARE = {
    ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=", ast.NotEq: "==",
    ast.In: "not in", ast.NotIn: "in", ast.Is: "is not", ast.IsNot: "is",
}  # fmt: skip
ARITHMETIC = {ast.Add: "-", ast.Sub: "+", ast.Mult: "+", ast.FloorDiv: "*", ast.Mod: "+"}


def faults(path):
    """(line, kind, start offset, end offset, replacement) of every fault in a file."""
    source = path.read_text()
    starts = [0]
    for line in source.encode().splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    raw = source.encode()

    def span(node):
        return (
            starts[node.lineno - 1] + node.col_offset,
            starts[node.end_lineno - 1] + node.end_col_offset,
        )

    def text(node):
        a, b = span(node)
        return raw[a:b].decode()

    def raises(statements):
        last = statements[-1]
        return isinstance(last, ast.Raise) or (
            isinstance(last, ast.Expr)
            and isinstance(last.value, ast.Call)
            and getattr(last.value.func, "attr", "") == "_fail"
        )

    found = []

    def add(node, kind, new):
        found.append((node.lineno, kind, *span(node), new))

    def visit(node, inside):
        if isinstance(node, (ast.Raise, ast.JoinedStr, ast.Assert, ast.arguments)):
            return
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("_fail", "warn"):
            return
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            inside = True
        if inside:
            if isinstance(node, (ast.If, ast.IfExp)):
                guard = isinstance(node, ast.If) and raises(node.body)
                add(node.test, "guard removed" if guard else "condition false", "False")
                if not guard:
                    add(node.test, "condition true", "True")
            elif isinstance(node, ast.BoolOp):
                word = " and " if isinstance(node.op, ast.And) else " or "
                for i in range(len(node.values)):
                    rest = [f"({text(v)})" for j, v in enumerate(node.values) if j != i]
                    add(node, "operand dropped", f"({word.join(rest)})")
            elif isinstance(node, ast.Compare) and len(node.ops) == 1:
                new = COMPARE[type(node.ops[0])]
                right = node.comparators[0]
                add(node, "comparison", f"(({text(node.left)}) {new} ({text(right)}))")
            elif isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
                new = ARITHMETIC[type(node.op)]
                add(node, "arithmetic", f"(({text(node.left)}) {new} ({text(node.right)}))")
            elif isinstance(node, ast.Constant) and type(node.value) is int:
                add(node, "number", f"({node.value + 1})")
            elif isinstance(node, ast.Constant) and type(node.value) is bool:
                add(node, "flag", str(not node.value))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                add(node, "call removed", "pass")
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(ast.parse(source), False)
    kept = []
    for fault in found:
        _, _, a, b, new = fault
        try:
            ast.parse(raw[:a] + new.encode() + raw[b:])
        except SyntaxError:
            continue
        kept.append(fault)
    return kept


def tests_by_line(coverage_file, path):
    from coverage import CoverageData

    data = CoverageData(coverage_file)
    data.read()
    measured = [f for f in data.measured_files() if f.endswith(f"/src/cmpool/{path.name}")]
    lines = {}
    for f in measured:
        for line, contexts in data.contexts_by_lineno(f).items():
            tests = {c.rsplit("|", 1)[0] for c in contexts if "::" in c}
            lines.setdefault(line, set()).update(tests)
    return lines


KEY = ("file", "line", "kind", "old", "new")


def key(path, fault):
    line, kind, a, b, new = fault
    return path.name, line, kind, path.read_bytes()[a:b].decode(), new


def rank(test):
    name = test.split("::")[0].removeprefix("tests/test_").removesuffix(".py")
    if name in ORDER:
        return ORDER.index(name), test
    return (len(ORDER) + 1 + LAST.index(name) if name in LAST else len(ORDER)), test


def child(copy, tests):
    """Run the tests in this forked process, which has torch loaded but not cmpool."""
    os.setsid()
    os.chdir(copy)
    log = os.open("log.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(log, 1)
    os.dup2(log, 2)
    sys.path.insert(0, str(copy / "src"))
    os.environ["PYTHONPATH"] = str(copy / "src")
    import pytest

    import cmpool

    assert Path(cmpool.__file__).is_relative_to(copy), cmpool.__file__
    markers = "gpu and not slow" if os.environ["CUDA_VISIBLE_DEVICES"] else "not gpu and not slow"
    return pytest.main(
        ["-x", "-q", "-m", markers, "-p", "no:cacheprovider", "-p", "no:cov", *tests]
    )


def start(out, i, fault, tests):
    copy = out / str(i)
    shutil.copytree(PACKAGE, copy / "src/cmpool", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "tests", copy / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    # A failure is enough: do not spend time on simplifying it.
    with (copy / "tests/conftest.py").open("a") as conftest:
        conftest.write(
            "from hypothesis import Phase\n"
            "_phases = [p for p in Phase if p not in (Phase.shrink, Phase.explain)]\n"
            'settings.register_profile("faults", settings(), phases=_phases)\n'
            'settings.load_profile("faults")\n'
        )
    for name in ("docs", "README.md", "pyproject.toml"):
        (copy / name).symlink_to(ROOT / name)
    if fault is not None:
        name, (_, _, a, b, new) = fault
        raw = (PACKAGE / name).read_bytes()
        (copy / "src/cmpool" / name).write_bytes(raw[:a] + new.encode() + raw[b:])
    pid = os.fork()
    if pid == 0:
        code = 99
        try:
            code = int(child(copy, tests))
        except BaseException as error:
            print(repr(error), flush=True)
        finally:
            sys.stdout.flush()
            os._exit(code)
    return pid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("coverage")
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-file", type=int, default=30)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", help="faults in this file only, e.g. _tiling.py")
    parser.add_argument("--skip", type=Path, nargs="*", default=[], help="results of earlier runs")
    parser.add_argument("--gpu", help="run the GPU tests instead, on this GPU")
    parser.add_argument("--beyond", help="only lines that this coverage does not reach ...")
    parser.add_argument("--missed", type=Path, nargs="*", default=[], help="... and these missed")
    parser.add_argument("--none", nargs="*", help="lines that none of these coverages reaches")
    parser.add_argument("--list", action="store_true", help="only count the faults")
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=args.gpu or "", PYTHONDONTWRITEBYTECODE="1"
    )
    rng = random.Random(args.seed)

    # Faults alike on one line cannot be told apart in the results, so those run again.
    done = Counter()
    for file in args.skip:
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        done.update({tuple(r[k] for k in KEY) for r in rows if "file" in r})

    again = set()
    for file in args.missed:
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        again |= {
            tuple(r[k] for k in KEY) for r in rows if r["outcome"] == "missed" and "file" in r
        }

    jobs = []
    for path in sorted(PACKAGE.glob(args.only or "*.py")):
        lines = tests_by_line(args.coverage, path)
        all_faults = faults(path)
        reached = [f for f in all_faults if lines.get(f[0])]
        if args.none:  # maybe the processes started by the distributed tests do
            seen = [tests_by_line(file, path) for file in args.none]
            reached = [f for f in all_faults if not any(s.get(f[0]) for s in seen)]
            lines = {f[0]: set() for f in reached}
        if args.beyond:
            others = tests_by_line(args.beyond, path)
            reached = [f for f in reached if not others.get(f[0]) or key(path, f) in again]
        keys = Counter(key(path, f) for f in reached)
        reached = [f for f in reached if key(path, f) not in done or keys[key(path, f)] > 1]
        n = args.per_file * (4 if path.name == "_analysis.py" else 1)
        sample = rng.sample(reached, min(n, len(reached)))
        print(
            f"{path.name:20}{len(all_faults):6} faults{len(reached):6} reached{len(sample):5} run"
        )
        jobs += [((path.name, f), lines[f[0]]) for f in sample]
    if args.list:
        return
    rng.shuffle(jobs)
    names = {t.split("::")[0] for _, tests in jobs for t in tests}
    if args.gpu is None:
        names = {f"tests/{f.name}" for f in ROOT.glob("tests/test_*.py")}
        for _, tests in jobs:
            # This file starts processes, which coverage does not see: run all of it.
            tests.add("tests/test_distributed.py")
    jobs = [(fault, sorted(tests, key=rank)) for fault, tests in jobs]
    for fault, tests in jobs:
        if fault[0] == "_distributed.py" and args.gpu is None:
            tests.remove("tests/test_distributed.py")
            tests.insert(0, "tests/test_distributed.py")
    # Without a fault every test must pass; one job per file, slowest first.
    jobs = [(None, [f]) for f in sorted(names, key=rank, reverse=True)] + jobs

    import torch  # noqa: F401  (loaded once, shared by the forked runs)

    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    results = (args.out / "results.jsonl").open("a")
    running, waiting, counts = {}, list(enumerate(jobs)), Counter()
    while running or waiting:
        while waiting and len(running) < args.workers:
            i, (fault, tests) = waiting.pop(0)
            running[start(args.out, i, fault, tests)] = (i, fault, tests, time.time())
        pid, status = os.waitpid(-1, os.WNOHANG)
        if pid == 0:
            for p, (*_, begun) in running.items():
                if time.time() - begun > TIMEOUT:
                    os.killpg(p, signal.SIGKILL)
            time.sleep(0.2)
            continue
        i, fault, tests, begun = running.pop(pid)
        code = os.waitstatus_to_exitcode(status)
        outcome = {0: "missed", 1: "caught", 4: "caught", -signal.SIGKILL: "timeout"}.get(
            code, f"exit {code}"
        )
        row = {"id": i, "outcome": outcome, "seconds": round(time.time() - begun)}
        row["tests"] = len(tests)
        if fault is not None:
            name, (line, kind, a, b, new) = fault
            old = (PACKAGE / name).read_bytes()[a:b].decode()
            row |= {"file": name, "line": line, "kind": kind, "old": old, "new": new}
            counts[outcome] += 1
            if outcome == "caught":  # keep the copies of the others, to look into
                shutil.rmtree(args.out / str(i))
        results.write(json.dumps(row) + "\n")
        results.flush()
        if fault is None:
            print("no fault:", tests[0].split("::")[0], outcome, flush=True)
    print(dict(counts))


if __name__ == "__main__":
    main()
