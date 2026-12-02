#!/usr/bin/env python3
"""Run scripts/run-tests.sh in CI against a tracked list of expected failures (stdlib only).

GitHub-hosted runners have no GPU, no nvidia-smi and no model weights, so a few
offline tests fail (or check nothing) there for reasons that say nothing about the
change under test. They are listed, each with its reason, in
scripts/tests/ci-expected-failures.txt (every job that runs the suite), plus a list per
job for what fails only there (e.g. ci-expected-failures-py310.txt), and this script
turns "run-tests failed" into a verdict that holds the lists to account:

  * a FAIL that is not listed fails the job (a real regression);
  * a test that checked nothing on this runner (exit 77, or a PASS whose last line
    says it skipped) and is not listed fails the job: a skip is not a pass;
  * a selected test that never reported (NO RESULT) fails the job;
  * a listed test that really PASSED fails the job: the entry is stale, remove it (the
    lists only shrink, and an entry nobody re-checks would hide the next regression);
  * a listed path that no longer exists fails the job (stale);
  * an entry without a reason, separated by a tab, or listed twice fails the job;
  * run-tests exiting anything but 0 or 1, or a result set that doesn't match the
    selection or the exit code, fails the job (never a false clean).

A listed test that this selection didn't run is reported and left alone.

  expected_failures.py run   [--list FILE]... -- <run-tests.sh arguments>
  expected_failures.py check --list FILE [--list FILE]... --selection FILE --run-dir DIR --rc N

`run` lists the selection (run-tests.sh ... --list), runs the suite with a log dir of
its own (kept, and named, when the verdict is not OK), then checks it. `check` is the
verdict alone, for the unit test's fixtures. --list defaults to
scripts/tests/ci-expected-failures.txt; give it again for each extra list.

Exit: 0 every failure was expected and no entry is stale · 1 otherwise · 2 usage error.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIST = "scripts/tests/ci-expected-failures.txt"
STATUSES = ("PASS", "FAIL", "SKIP")
SAID_SKIP = "SAYS-SKIP"        # run-tests.sh: PASS whose last line says it skipped
NOT_PASSING = ("FAIL", "SKIP", SAID_SKIP)


@dataclass
class Listed:
    reasons: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)


def read_list(path: Path, out: Listed | None = None) -> Listed:
    """`<path> <reason...>` per line, separated by a space; `#` comments and blank lines are
    skipped. Pass `out` to merge another list into it (an item in both is a duplicate)."""
    out = out if out is not None else Listed()
    out.names.append(path.name)
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            out.problems.append(f"{path.name}:{n}: a TAB in the entry; separate the path and the "
                                "reason with a space")
            continue
        item, _, reason = line.partition(" ")
        reason = reason.strip()
        if len(reason.split()) < 3:
            out.problems.append(f"{path.name}:{n}: {item} has no reason (write why it fails on a "
                                "GitHub runner and what fixes it)")
            continue
        if item in out.reasons:
            out.problems.append(f"{path.name}:{n}: {item} is listed twice (across "
                                f"{', '.join(out.names)})")
            continue
        out.reasons[item] = reason
    return out


def read_selection(text: str) -> list[str]:
    """run-tests.sh --list output: `<lane>\\t<path>` per line."""
    items = []
    for line in text.splitlines():
        if not line.strip():
            continue
        lane, sep, item = line.partition("\t")
        if not sep or not item.strip():
            raise ValueError(f"unexpected selection line: {line!r}")
        items.append(item.strip())
    return items


def read_results(run_dir: Path) -> tuple[dict[str, str], list[str]]:
    """{item: PASS|FAIL|SKIP|SAYS-SKIP} from the run's *.result files, plus format problems."""
    results, problems = {}, []
    for f in sorted(run_dir.glob("*.result")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 4 or parts[0] not in STATUSES or not parts[3]:
                problems.append(f"{f.name}: unreadable result line {line!r} (did run-tests.sh "
                                "change its .result format?)")
                continue
            said = len(parts) > 4 and parts[0] == "PASS" and parts[4].strip() == "says skipped"
            results[parts[3]] = SAID_SKIP if said else parts[0]
    return results, problems


def check(root: Path, listed: Listed, selection: list[str], results: dict[str, str],
          result_problems: list[str], rc: int, list_name: str) -> tuple[int, list[str]]:
    errors = list(listed.problems) + list(result_problems)
    lines: list[str] = []
    if rc not in (0, 1):
        errors.append(f"run-tests.sh exited {rc}: the suite did not run to a verdict")
    if not selection:
        errors.append("the selection is empty: refusing to call zero tests a pass")
    if not results:
        errors.append("no .result files: no test reported")
    selected = set(selection)
    stray = sorted(set(results) - selected)
    if stray:
        errors.append(f"results for tests outside the selection: {', '.join(stray)}")
    missing = [i for i in selection if i not in results]
    for item in missing:
        errors.append(f"NO RESULT: {item} never reported")
    failed = sorted(i for i, s in results.items() if s == "FAIL")
    if rc == 0 and failed:
        errors.append(f"run-tests.sh exited 0 with {len(failed)} FAIL result(s): the verdicts disagree")
    if rc == 1 and not failed and not missing:
        errors.append("run-tests.sh exited 1 but no test FAILED or went missing: the verdicts disagree")

    for item in failed:
        if item not in listed.reasons:
            errors.append(f"FAIL {item} is not an expected failure")
    skipped = sorted(i for i, s in results.items() if s in ("SKIP", SAID_SKIP))
    for item in skipped:
        if item not in listed.reasons:
            how = "exited 77" if results[item] == "SKIP" else "passed, but its last line says it skipped"
            errors.append(f"SKIPPED {item} {how}: it checked nothing on this runner; make it run "
                          "here, or list it with the reason")
    for item, reason in sorted(listed.reasons.items()):
        if not (root / item).exists():
            errors.append(f"STALE {item}: listed in {list_name} but no longer exists; remove the entry")
        elif item not in selected:
            lines.append(f"  not run  {item} (outside this selection; not judged)")
        elif results.get(item) == "FAIL":
            lines.append(f"  XFAIL    {item}: {reason}")
        elif results.get(item) in ("SKIP", SAID_SKIP):
            lines.append(f"  XSKIP    {item}: {reason}")
        elif item in results:
            errors.append(f"STALE {item}: listed in {list_name} but it passed on this runner; "
                          "remove the entry")
    n_x = sum(1 for i in listed.reasons if results.get(i) in NOT_PASSING and i in selected)
    lines.insert(0, f"== expected failures ({list_name}): {len(listed.reasons)} listed, "
                    f"{n_x} failed or skipped as expected")
    said = [i for i in skipped if i not in listed.reasons]
    if said:
        lines.append("  checked nothing here (unlisted): " + ", ".join(said))
    if errors:
        lines.append("")
        lines.extend(f"  ✗ {e}" for e in errors)
        lines.append(f"== ci verdict: FAILED ({len(errors)} problem(s) above)")
        return 1, lines
    lines.append(f"== ci verdict: OK ({len(results)} reported; every failure and skip is listed, "
                 "and no entry is stale)")
    return 0, lines


def read_lists(paths: list[Path]) -> Listed:
    listed = Listed()
    for p in paths:
        read_list(p, listed)
    return listed


def _check_cli(args) -> int:
    paths = [Path(p) for p in args.list]
    selection = read_selection(Path(args.selection).read_text(encoding="utf-8"))
    results, problems = read_results(Path(args.run_dir))
    code, lines = check(Path(args.root), read_lists(paths), selection, results, problems, args.rc,
                        " + ".join(p.name for p in paths))
    print("\n".join(lines))
    return code


def _run_cli(args, rest: list[str]) -> int:
    runner = ["bash", str(ROOT / "scripts/run-tests.sh"), *rest]
    paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in (args.list or [DEFAULT_LIST])]
    for p in paths:
        if not p.is_file():
            print(f"expected_failures: no list at {p}", file=sys.stderr)
            return 2
    sel = subprocess.run([*runner, "--list"], capture_output=True, text=True, encoding="utf-8",
                         check=False, cwd=ROOT)
    if sel.returncode != 0:
        print(f"expected_failures: run-tests.sh --list exited {sel.returncode}:\n{sel.stderr}",
              file=sys.stderr)
        return 2
    selection = read_selection(sel.stdout)
    logs = Path(tempfile.mkdtemp(prefix="ci-run-tests."))
    code = 1
    try:
        sys.stdout.flush()
        rc = subprocess.run([*runner, "--log-dir", str(logs)], check=False, cwd=ROOT).returncode
        runs = [d for d in logs.iterdir() if d.is_dir()]
        if len(runs) != 1:
            print(f"expected_failures: expected one run dir under {logs}, found {len(runs)}")
            return 1
        results, problems = read_results(runs[0])
        code, lines = check(ROOT, read_lists(paths), selection, results, problems, rc,
                            " + ".join(p.name for p in paths))
        print()
        print("\n".join(lines))
        return code
    finally:
        if code == 0:
            shutil.rmtree(logs, ignore_errors=True)
        else:
            print(f"expected_failures: logs kept in {logs}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the suite, then check it")
    r.add_argument("--list", action="append", help=f"an expected-failures list (default {DEFAULT_LIST}; repeat for more)")
    c = sub.add_parser("check", help="check a finished run (fixtures)")
    c.add_argument("--list", action="append", required=True)
    c.add_argument("--selection", required=True)
    c.add_argument("--run-dir", required=True)
    c.add_argument("--rc", type=int, required=True)
    c.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if not rest:
            ap.error("run needs run-tests.sh arguments after --, e.g. -- --offline -j 4")
        return _run_cli(args, rest)
    if rest:
        ap.error("check takes no arguments after --")
    return _check_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
