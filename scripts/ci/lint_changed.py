#!/usr/bin/env python3
"""Lint only what a change adds: ruff and shellcheck findings on HEAD vs the merge base (stdlib only).

For every .py / .sh file the change adds, modifies or renames (`git diff --raw -M`),
both versions are linted: the merge base's (from the OLD path for a rename; none for a new
file) and HEAD's, each written to a scratch tree under the NEW path so path-dependent rules
see the same name. Findings are counted per (rule, message), and the job fails ONLY when
HEAD's count for some (rule, message) in a file exceeds the base's. Counting, not set
membership: a script that already carries one SC2068 still fails when a change adds a
second. Every finding in a new file is new. Pre-existing findings never fail a change.
A `line N` in a message is normalised (ruff's F811 names the line it redefines), so a pure
line shift is not a new finding. SC2148 (no shebang) is not counted under scripts/lib/,
whose .sh files are sourced, never run. Symlinks are skipped.

  lint_changed.py --base <ref> [--head <ref>]

  ruff        `ruff check --isolated --no-cache --select $RUFF_SELECT` (default E4,E7,E9,F,
              ruff's own default set), JSON output
  shellcheck  `shellcheck --severity=error --format=json1`

$LINT_RUFF / $LINT_SHELLCHECK name the binaries (default `ruff` / `shellcheck`), which is how
scripts/tests/test-ci-lint-changed.sh runs this with stub linters.

Exit: 0 no new findings · 1 new findings · 2 usage error, unknown ref, a linter missing or
crashing, or output it cannot read (never read as clean).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

RUFF_SELECT_DEFAULT = "E4,E7,E9,F"


class LintError(Exception):
    """A linter or git call that could not produce a verdict (exit 2)."""


def git(*args: str, cwd: Path) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                         encoding="utf-8", errors="surrogateescape", check=False)
    if out.returncode != 0:
        raise LintError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


SYMLINK_MODE = "120000"


def changed_files(root: Path, base: str, head: str) -> list[tuple[str, str | None]]:
    """[(path at HEAD, path at base or None for a new file)] for the .py/.sh files to lint.
    A symlink is skipped (its blob is a path, not code); one that became a file is new."""
    raw = git("diff", "--raw", "-M", "-z", base, head, cwd=root)
    parts = raw.split("\0")
    out, i = [], 0
    while i < len(parts) and parts[i]:
        meta = parts[i].lstrip(":").split()
        if len(meta) != 5:
            raise LintError(f"unexpected git diff --raw record: {parts[i]!r}")
        old_mode, new_mode, status = meta[0], meta[1], meta[4]
        if status[0] in "RC":
            old, new = parts[i + 1], parts[i + 2]
            i += 3
        else:
            old = new = parts[i + 1]
            i += 2
        if status[0] == "D" or new_mode == SYMLINK_MODE or not new.endswith((".py", ".sh")):
            continue
        out.append((new, None if status[0] in "AC" or old_mode == SYMLINK_MODE else old))
    return out


# A message that names a line ("Redefinition of unused `x` from line 12", ruff F811) would
# count as a new finding after a pure line shift; the key keeps the rule and the text only.
_LINE_REF = re.compile(r"\bline \d+")


def _key(rule: str, message: str) -> tuple[str, str]:
    return rule, _LINE_REF.sub("line N", message)


def _sourced_lib(path: str) -> bool:
    """scripts/lib/**/*.sh are sourced, never run: no shebang by convention (SC2148)."""
    return path.startswith("scripts/lib/") and path.endswith(".sh")


def _cmd(env_name: str, default: str) -> list[str]:
    return shlex.split(os.environ.get(env_name) or default)


def ruff_counts(tree: Path, files: list[str]) -> dict[str, Counter]:
    if not files:
        return {}
    select = os.environ.get("RUFF_SELECT") or RUFF_SELECT_DEFAULT
    cmd = [*_cmd("LINT_RUFF", "ruff"), "check", "--isolated", "--no-cache", "--select", select,
           "--output-format", "json", "--exit-zero", *files]
    try:
        out = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, encoding="utf-8", check=False)
    except FileNotFoundError as exc:
        raise LintError(f"ruff is not installed ({exc})") from None
    if out.returncode != 0:
        raise LintError(f"ruff exited {out.returncode}: {out.stderr.strip()[-500:]}")
    try:
        findings = json.loads(out.stdout or "null")
    except ValueError as exc:
        raise LintError(f"ruff printed no JSON ({exc}): {out.stdout[:200]!r}") from None
    if not isinstance(findings, list):
        raise LintError(f"ruff JSON is not a list: {out.stdout[:200]!r}")
    counts: dict[str, Counter] = {f: Counter() for f in files}
    for f in findings:
        rel = os.path.relpath(os.path.realpath(str(f.get("filename", ""))), os.path.realpath(tree))
        if rel not in counts:
            raise LintError(f"ruff reported a file it was not given: {f.get('filename')!r}")
        counts[rel][_key(f.get("code") or "syntax-error", str(f.get("message", "")))] += 1
    return counts


def shellcheck_counts(tree: Path, files: list[str]) -> dict[str, Counter]:
    if not files:
        return {}
    cmd = [*_cmd("LINT_SHELLCHECK", "shellcheck"), "--severity=error", "--format=json1", *files]
    try:
        out = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, encoding="utf-8", check=False)
    except FileNotFoundError as exc:
        raise LintError(f"shellcheck is not installed ({exc})") from None
    if out.returncode not in (0, 1):  # 1 = findings; 2+ = it could not check
        raise LintError(f"shellcheck exited {out.returncode}: {out.stderr.strip()[-500:]}")
    try:
        doc = json.loads(out.stdout)
    except ValueError as exc:
        raise LintError(f"shellcheck printed no JSON ({exc}): {out.stdout[:200]!r}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("comments"), list):
        raise LintError(f"shellcheck json1 has no comments list: {out.stdout[:200]!r}")
    counts: dict[str, Counter] = {f: Counter() for f in files}
    for c in doc["comments"]:
        rel = os.path.normpath(str(c.get("file", "")))
        if rel not in counts:
            raise LintError(f"shellcheck reported a file it was not given: {c.get('file')!r}")
        if c.get("code") == 2148 and _sourced_lib(rel):
            continue
        counts[rel][_key(f"SC{c.get('code')}", str(c.get("message", "")))] += 1
    return counts


def lint_tree(tree: Path, files: list[str]) -> dict[str, Counter]:
    counts = ruff_counts(tree, [f for f in files if f.endswith(".py")])
    counts.update(shellcheck_counts(tree, [f for f in files if f.endswith(".sh")]))
    return counts


def write_blob(root: Path, rev: str, path: str, dest: Path) -> None:
    data = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=root, capture_output=True, check=False)
    if data.returncode != 0:
        raise LintError(f"git show {rev}:{path} failed: {data.stderr.decode('utf-8', 'replace').strip()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data.stdout)


def new_findings(base: dict[str, Counter], head: dict[str, Counter]) -> list[str]:
    out = []
    for path in sorted(head):
        before = base.get(path, Counter())
        for (rule, msg), n in sorted(head[path].items()):
            if n > before[(rule, msg)]:
                out.append(f"{path}: {rule} {msg} (merge base {before[(rule, msg)]} → HEAD {n})")
    return out


def run(root: Path, base_ref: str, head_ref: str) -> tuple[int, list[str]]:
    head = git("rev-parse", "--verify", f"{head_ref}^{{commit}}", cwd=root).strip()
    try:
        tip = git("rev-parse", "--verify", f"{base_ref}^{{commit}}", cwd=root).strip()
    except LintError as exc:
        raise LintError(f"unknown base {base_ref!r}: {exc}") from None
    base = git("merge-base", tip, head, cwd=root).strip()
    if not base:
        raise LintError(f"{base_ref} and {head_ref} have no merge base")
    if base == head:
        return 0, [f"lint-changed: {head_ref} is the merge base with {base_ref}; nothing to lint"]
    files = changed_files(root, base, head)
    if not files:
        return 0, [f"lint-changed: no .py or .sh file changed since {base[:10]}; nothing to lint"]
    with tempfile.TemporaryDirectory() as tmp:
        base_tree, head_tree = Path(tmp, "base"), Path(tmp, "head")
        base_tree.mkdir()
        head_tree.mkdir()
        with_base = []
        for new, old in files:
            write_blob(root, head, new, head_tree / new)
            if old is not None:
                write_blob(root, base, old, base_tree / new)
                with_base.append(new)
        head_counts = lint_tree(head_tree, [n for n, _ in files])
        base_counts = lint_tree(base_tree, with_base)
    added = new_findings(base_counts, head_counts)
    n_py = sum(1 for n, _ in files if n.endswith(".py"))
    n_sh = len(files) - n_py
    lines = [f"lint-changed: {n_py} .py and {n_sh} .sh file(s) changed since {base[:10]}"]
    if added:
        lines.append(f"lint-changed: {len(added)} new finding(s) (HEAD has more than the merge base):")
        lines.extend(f"  ✗ {a}" for a in added)
        return 1, lines
    lines.append("lint-changed: no new findings")
    return 0, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="the ref to compare against (its merge base with --head)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    try:
        code, lines = run(Path(args.root).resolve(), args.base, args.head)
    except LintError as exc:
        print(f"lint-changed: ERROR: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
