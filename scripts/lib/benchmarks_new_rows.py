#!/usr/bin/env python3
"""Structural lint for the BENCHMARKS.md table rows a git range ADDS (stdlib only).

BENCHMARKS.md stays hand-written (the cross-rig ledger; baselines.yml is the
machine source). This checks only rows a change adds or edits, and only their
shape, against the header of the table each row sits in:

  * the row has as many cells as the header (cells split on unescaped `|`,
    empty cells kept, so `| | Qwen | Gemma |` is a 3-column header);
  * a cell under a header named "Date" starts with a calendar-valid YYYY-MM-DD
    (anything after it is free: "2026-10-15/16", "2026-11-09 (reported)");
  * a cell under a header naming Power or VRAM is not empty — a value, or an
    explicit `—` / `not given`.

A table starts at a `|` line followed by a separator line, even with no blank
line before it; fenced code blocks are skipped. A `|` line in no table is
reported (a header or separator is missing). Rows already in the file are never
read for findings, so an old malformed row fails only when a change touches it.

    python3 scripts/lib/benchmarks_new_rows.py --range origin/master...HEAD
    python3 scripts/lib/benchmarks_new_rows.py --range <before>..<sha>

Callers: scripts/tests/test-benchmarks-new-rows.sh --range (CI), the pre-push hook.
"""
from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from dataclasses import dataclass, field

SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
DATE_HDR_RE = re.compile(r"\bdate\b", re.I)
EXPLICIT_HDR_RE = re.compile(r"power|vram", re.I)
ISO_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def _plain(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


@dataclass
class Table:
    header_line: int                     # 1-based
    header: list[str]
    sep_cells: int
    rows: list[int] = field(default_factory=list)


def is_row(line: str) -> bool:
    return line.lstrip().startswith("|")


def parse_tables(lines: list[str]) -> tuple[list[Table], set[int]]:
    """(tables, fenced line numbers). Line numbers are 1-based."""
    tables: list[Table] = []
    fenced: set[int] = set()
    in_fence = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if FENCE_RE.match(line):
            in_fence = not in_fence
            fenced.add(i + 1)
            i += 1
            continue
        if in_fence:
            fenced.add(i + 1)
            i += 1
            continue
        if is_row(line) and i + 1 < n and SEP_RE.match(lines[i + 1]):
            t = Table(i + 1, cells(line), len(cells(lines[i + 1])))
            j = i + 2
            while j < n and is_row(lines[j]) and not FENCE_RE.match(lines[j]) \
                    and not (j + 1 < n and SEP_RE.match(lines[j + 1])):
                t.rows.append(j + 1)
                j += 1
            tables.append(t)
            i = j
            continue
        i += 1
    return tables, fenced


def lint_lines(lines: list[str], added: set[int], name: str = "BENCHMARKS.md"
               ) -> tuple[list[str], int]:
    """(problems, number of added table rows checked)."""
    tables, fenced = parse_tables(lines)
    where: dict[int, tuple[str, Table]] = {}
    for t in tables:
        where[t.header_line] = ("header", t)
        where[t.header_line + 1] = ("separator", t)
        for r in t.rows:
            where[r] = ("row", t)
    problems: list[str] = []
    checked = 0
    for ln in sorted(added):
        if ln < 1 or ln > len(lines) or ln in fenced or not is_row(lines[ln - 1]):
            continue
        kind, t = where.get(ln, (None, None))
        at = f"{name}:{ln}"
        if t is None:
            problems.append(f"{at}: a table row with no header + separator line above it")
            continue
        if kind in ("header", "separator"):
            if t.sep_cells != len(t.header):
                problems.append(f"{at}: the separator has {t.sep_cells} cells, the header "
                                f"{len(t.header)} (table at line {t.header_line})")
            continue
        checked += 1
        row = cells(lines[ln - 1])
        if len(row) != len(t.header):
            problems.append(f"{at}: {len(row)} cells, but the header at line {t.header_line} "
                            f"has {len(t.header)}")
            continue
        for hdr, val in zip(t.header, row):
            h, v = _plain(hdr), _plain(val)
            if DATE_HDR_RE.search(h):
                m = ISO_RE.match(v)
                ok = False
                if m:
                    try:
                        datetime.date.fromisoformat(m.group(1))
                        ok = True
                    except ValueError:
                        ok = False
                if not ok:
                    problems.append(f"{at}: '{hdr}' is {val!r}, not a YYYY-MM-DD date")
            if EXPLICIT_HDR_RE.search(h) and not v:
                problems.append(f"{at}: '{hdr}' is empty — give the value, or write "
                                f"'—' / 'not given'")
    return problems, checked


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def added_lines(diff: str) -> set[int]:
    out: set[int] = set()
    for line in diff.splitlines():
        m = HUNK_RE.match(line)
        if m:
            start, count = int(m.group(1)), int(m.group(2) or 1)
            out.update(range(start, start + count))
    return out


def lint_range(repo: str, rng: str, path: str = "BENCHMARKS.md") -> tuple[list[str], int, str]:
    """(problems, rows checked, note). Raises RuntimeError on a git failure."""
    if ".." not in rng:
        raise RuntimeError(f"--range must be <base>..<head> or <base>...<head>, got {rng!r}")
    head = rng.split("...", 1)[1] if "..." in rng else rng.split("..", 1)[1]
    head = head or "HEAD"
    diff = _git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", rng, "--", path)
    if diff.returncode != 0:
        raise RuntimeError(f"git diff {rng} failed: {diff.stderr.strip()}")
    added = added_lines(diff.stdout)
    if not added:
        return [], 0, f"{path}: no lines added in {rng}"
    show = _git(repo, "show", f"{head}:{path}")
    if show.returncode != 0:
        return [], 0, f"{path}: not present at {head}"
    problems, checked = lint_lines(show.stdout.split("\n"), added, path)
    return problems, checked, f"{path}: {len(added)} line(s) added in {rng}, {checked} table row(s) checked"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--range", required=True, metavar="BASE..HEAD",
                    help="git range whose added BENCHMARKS.md rows to check (.. or ...)")
    ap.add_argument("--repo", default=".", help="the git checkout (default: .)")
    ap.add_argument("--file", default="BENCHMARKS.md", help="path inside the repo")
    a = ap.parse_args(argv)
    try:
        problems, _checked, note = lint_range(a.repo, a.range, a.file)
    except RuntimeError as exc:
        print(f"benchmarks-new-rows: ERROR {exc}", file=sys.stderr)
        return 2
    print(f"benchmarks-new-rows: {note}")
    for p in problems:
        print(f"  ✗ {p}")
    if problems:
        print(f"benchmarks-new-rows: FAIL — {len(problems)} problem(s) in rows this range adds")
        return 1
    print("benchmarks-new-rows: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
