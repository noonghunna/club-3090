#!/usr/bin/env python3
# club-3090-managed-hook: pre-push (installed by scripts/install-hooks.sh; --uninstall removes it)
"""club-3090 pre-push hook (stdlib only, self-contained).

Installed as a COPY (`bash scripts/install-hooks.sh`), not as a link into the tree:
core.hooksPath is shared by every worktree, and a hook that lived in the tree would vanish
when someone pushes from a branch cut before it existed. Re-run install-hooks.sh to update.

git runs it as `pre-push <remote name> <remote url>`, with one line per ref on stdin:
`<local ref> <local sha> <remote ref> <remote sha>`. For every ref that is not a delete:

  * the pushed range is <remote sha>..<local sha>, or origin/master..<local sha> for a
    new branch (never @{u}..HEAD: what is pushed is what stdin says, not what HEAD is);
  * commit messages in that range must carry no claude.ai/ links and no Claude-Session:
    trailer (a commit already on a remote-tracking ref only warns: blocking can't unpublish it);
  * BENCHMARKS.md rows the range adds go through the new-row linter
    (scripts/tests/test-benchmarks-new-rows.sh --range <base>..<local sha>);
  * when the remote URL is the canonical noonghunna/club-3090 repo (any spelling) and the
    remote ref is refs/heads/master:
      - a non-fast-forward is always blocked. `git merge-base --is-ancestor` failing in ANY
        way blocks, including exit 128 for a remote sha this clone has never fetched;
        creating master (remote sha all zeros) is blocked too;
      - a fast-forward that changes a file outside the doc set is blocked unless
        CLUB3090_ALLOW_DIRECT_MASTER=1. Docs: *.md, docs/**, BENCHMARKS.md,
        models/*/CHANGELOG.md, but not the root CHANGELOG.md (release.yml regenerates it);
        plus a .sh / .yml / .yaml / .py file whose change touches comment lines only.
        registry.yaml is never a doc. Deletes, renames, mode changes, new non-doc files,
        binary files and symlinks are never docs either.
Then, once per push, `bash scripts/run-tests.sh --changed origin/master` (skipped with a
warning when this checkout has no scripts/run-tests.sh or no origin/master). Like the
linter it runs from the checkout's top level, without the GIT_DIR & co. git hands the
hook, and it tests the working tree, which is not necessarily the ref being pushed.

The rules come from what git hands the hook, never from the command line that ran the push.
Skip every check once with `git push --no-verify`.
"""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize

ZERO_RE = re.compile(r"^0+$")
CANONICAL_RE = re.compile(
    r"^(?:(?:https?|ssh|git|git\+ssh|ssh\+git)://)?(?:[^@/]+@)?(?:www\.)?github\.com(?::\d+)?[:/]+"
    r"(?P<path>.+?)(?:\.git)?/*$", re.I)
CANONICAL_PATH = "noonghunna/club-3090"
# Test seam, additive only: more URLs treated as canonical. It can make a push stricter,
# never looser (the real canonical URL always matches).
EXTRA_CANONICAL_ENV = "CLUB3090_PREPUSH_EXTRA_CANONICAL"
LINK_RE = re.compile(r"claude\.ai/", re.I)
TRAILER_RE = re.compile(r"^[ \t]*Claude-Session[ \t]*:", re.I | re.M)
DOC_MODES = ("100644", "100755")
# What git exports to a hook about THIS repo. The hook's own git calls want them; the
# suite and the linter must not inherit them: their throwaway-repo `git -C "$TMP/r" ...`
# calls would otherwise act on the repo being pushed (githooks(5)).
HOOK_GIT_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                "GIT_QUARANTINE_PATH", "GIT_NAMESPACE")
CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=]")
SH_HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z_][A-Za-z0-9_.-]*))")
YAML_BLOCK_RE = re.compile(r"(?:^|\s)[|>][1-9+-]{0,2}$")


def say(msg: str) -> None:
    print(f"pre-push: {msg}", file=sys.stderr)


def git(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", *args], capture_output=True, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r


def out(*args: str) -> str:
    r = git(*args)
    return r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else ""


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in HOOK_GIT_ENV}


def is_canonical(url: str) -> bool:
    m = CANONICAL_RE.match(url.strip())
    if m and m.group("path").lower() == CANONICAL_PATH:
        return True
    extra = os.environ.get(EXTRA_CANONICAL_ENV, "").split()
    return url.strip().rstrip("/") in {e.rstrip("/") for e in extra if e}


def commit_exists(sha: str) -> bool:
    return git("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


# ── comment-only classification ─────────────────────────────────────────────
def sh_view(text: str) -> list[str] | None:
    """The lines of a shell script that are not comments or blank, in order. A line that
    only LOOKS like a comment stays: a heredoc body, a line inside an open quote, a line
    after a backslash continuation (a comment there ends the command early). Line 1 `#!`
    is the shebang, not a comment. None when the text can't be read safely."""
    lines = text.split("\n")
    view: list[str] = []
    quote: str | None = None
    cont = False
    pending: list[tuple[str, bool]] = []
    body: list[tuple[str, bool]] = []
    for idx, line in enumerate(lines):
        if body:
            view.append(line)
            delim, strip_tabs = body[0]
            if (line.lstrip("\t") if strip_tabs else line) == delim:
                body.pop(0)
            continue
        if quote is None and not cont:
            s = line.strip()
            if not s or (s.startswith("#") and not (idx == 0 and line.startswith("#!"))):
                continue
        view.append(line)
        quote, cont, docs = _sh_scan(line, quote)
        pending += docs
        if not cont and quote is None and pending:
            body, pending = pending, []
    if quote is not None or cont or body or pending:
        return None
    return view


def _sh_scan(line: str, quote: str | None) -> tuple[str | None, bool, list[tuple[str, bool]]]:
    j, n, docs = 0, len(line), []
    while j < n:
        c = line[j]
        if quote == "'":
            k = line.find("'", j)
            if k < 0:
                return quote, False, docs
            quote, j = None, k + 1
            continue
        if quote in ('"', "$'"):
            if c == "\\":
                if j == n - 1:
                    return quote, True, docs
                j += 2
                continue
            if c == quote[-1]:
                quote = None
            j += 1
            continue
        if c == "\\":
            if j == n - 1:
                return None, True, docs
            j += 2
            continue
        if c == "#" and (j == 0 or line[j - 1] in " \t;&|()<>"):
            break
        if c == "'":
            quote = "'"
        elif c == "$" and line[j + 1:j + 2] == "'":
            quote, j = "$'", j + 1
        elif c == '"':
            quote = '"'
        elif line.startswith("<<<", j):
            j += 3
            continue
        elif line.startswith("<<", j):
            m = SH_HEREDOC_RE.match(line, j)
            if m:
                docs.append((next(g for g in m.groups()[1:] if g is not None), m.group(1) == "-"))
                j = m.end()
                continue
            j += 2
            continue
        j += 1
    return quote, False, docs


def yaml_view(text: str) -> list[str] | None:
    """Non-comment, non-blank YAML lines. Block scalar bodies (`key: |`) and multi-line
    quoted scalars are data and stay, `#` lines included."""
    view: list[str] = []
    block: int | None = None
    quote: str | None = None
    for line in text.split("\n"):
        s = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if block is not None:
            if not s or indent > block:
                view.append(line)
                continue
            block = None
        if quote is None and (not s or s.startswith("#")):
            continue
        view.append(line)
        quote, opens = _yaml_scan(line, quote)
        if opens:
            block = indent
    return None if quote is not None else view


def _yaml_scan(line: str, quote: str | None) -> tuple[str | None, bool]:
    j, n, end = 0, len(line), len(line)
    while j < n:
        c = line[j]
        if quote == '"':
            if c == "\\":
                j += 2
                continue
            if c == '"':
                quote = None
        elif quote == "'":
            if c == "'":
                if line[j + 1:j + 2] == "'":
                    j += 2
                    continue
                quote = None
        elif c == "#" and (j == 0 or line[j - 1] in " \t"):
            end = j
            break
        elif c in "\"'":
            prev = line[:j].rstrip()
            if not prev or prev[-1] in "[{," or (prev[-1] in ":-?" and len(prev) < j):
                quote = c
        j += 1
    if quote is not None:
        return quote, False
    return None, bool(YAML_BLOCK_RE.search(line[:end].rstrip()))


def py_view(text: str):
    """Python tokens minus comments and blank lines, plus the shebang and coding lines
    (comments by syntax, but they change how the file runs). None if it doesn't parse."""
    try:
        ast.parse(text)
        toks = []
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type in (tokenize.COMMENT, tokenize.NL):
                continue
            toks.append((t.type, "" if t.type == tokenize.NEWLINE else t.string))
    except (SyntaxError, tokenize.TokenError, ValueError):
        return None
    lines = text.split("\n")[:2]
    head = [l for i, l in enumerate(lines) if (i == 0 and l.startswith("#!")) or CODING_RE.match(l)]
    return head, toks


VIEWS = {".sh": sh_view, ".yml": yaml_view, ".yaml": yaml_view, ".py": py_view}


def comment_only(path: str, old: bytes, new: bytes) -> str | None:
    """None when old -> new changes only comment / blank lines; else why not."""
    view = VIEWS.get(os.path.splitext(path)[1].lower())
    if view is None:
        return "not a doc, and comment-only counts for .sh / .yml / .yaml / .py only"
    try:
        a, b = old.decode("utf-8"), new.decode("utf-8")
    except UnicodeDecodeError:
        return "not UTF-8 text"
    va, vb = view(a), view(b)
    if va is None or vb is None:
        return "can't tell comments from code here (unclosed quote, heredoc or syntax error)"
    if va != vb:
        return "changes lines that are not comments"
    return None


def why_not_doc(status: str, old_mode: str, new_mode: str, old_sha: str, new_sha: str,
                path: str, binary: bool) -> str | None:
    name = path.rsplit("/", 1)[-1]
    if name == "registry.yaml":
        return "registry.yaml is never a doc edit (status_note: included): open a PR"
    if path == "CHANGELOG.md":
        return "the root CHANGELOG.md is regenerated by release.yml"
    if status == "D":
        return "deleted"
    if status not in ("A", "M"):
        return f"git status {status}"
    if status == "M" and old_mode != new_mode:
        return f"mode change {old_mode} -> {new_mode}"
    if new_mode not in DOC_MODES:
        return f"mode {new_mode} (symlink or submodule)"
    if binary:
        return "binary"
    if path.endswith(".md") or path.startswith("docs/"):
        return None
    if status == "A":
        return "new file outside the doc set"
    old = git("cat-file", "blob", old_sha, check=True).stdout
    new = git("cat-file", "blob", new_sha, check=True).stdout
    return comment_only(path, old, new)


def non_doc_files(base: str, head: str) -> list[tuple[str, str]]:
    raw = git("diff-tree", "-r", "-z", "--no-renames", base, head, check=True).stdout
    numstat = git("diff-tree", "-r", "-z", "--numstat", "--no-renames", base, head, check=True).stdout
    binary = set()
    for rec in numstat.split(b"\0"):
        if rec.startswith(b"-\t-\t"):
            binary.add(rec[4:].decode("utf-8", "surrogateescape"))
    parts = raw.split(b"\0")
    found = []
    k = 0
    while k + 1 < len(parts):
        meta, path = parts[k].decode(), parts[k + 1].decode("utf-8", "surrogateescape")
        k += 2
        if not meta.startswith(":"):
            continue
        old_mode, new_mode, old_sha, new_sha, status = meta[1:].split()
        why = why_not_doc(status[0], old_mode, new_mode, old_sha, new_sha, path, path in binary)
        if why:
            found.append((path, why))
    return found


# ── the hook ────────────────────────────────────────────────────────────────
def scan_messages(base: str | None, local: str) -> tuple[list[str], list[str]]:
    """-> (blocking findings, warnings) for commit messages in base..local."""
    rng = [local, f"^{base}"] if base else [local, "--not", "--remotes"]
    log = git("log", "-z", "--format=%H%n%B", *rng)
    if log.returncode != 0:
        return [f"could not read the commits in the pushed range ({' '.join(rng)})"], []
    fresh = set(out("rev-list", local, *([f"^{base}"] if base else []), "--not", "--remotes").split())
    errors, warnings = [], []
    for rec in log.stdout.decode("utf-8", "replace").split("\0"):
        sha, _, msg = rec.strip("\n").partition("\n")
        if not sha:
            continue
        what = [w for w, rx in (("a claude.ai/ link", LINK_RE), ("a Claude-Session: trailer", TRAILER_RE))
                if rx.search(msg)]
        if not what:
            continue
        line = f"commit {sha[:12]} carries {' and '.join(what)}"
        (errors if sha in fresh else warnings).append(line)
    return errors, warnings


def main(argv: list[str]) -> int:
    url = argv[2] if len(argv) > 2 else (argv[1] if len(argv) > 1 else "")
    lines = sys.stdin.read().splitlines()          # all of it, before anything else runs
    top = out("rev-parse", "--show-toplevel")
    if not top:
        say("not inside a work tree; nothing checked")
        return 0
    canonical = is_canonical(url)
    allow_direct = os.environ.get("CLUB3090_ALLOW_DIRECT_MASTER") == "1"
    origin_master = out("rev-parse", "--verify", "-q", "origin/master^{commit}")
    errors: list[str] = []
    ranges: list[tuple[str | None, str]] = []
    for raw in lines:
        parts = raw.split()
        if len(parts) != 4:
            errors.append(f"unexpected line on stdin: {raw!r}")
            continue
        _local_ref, local_sha, remote_ref, remote_sha = parts
        if ZERO_RE.match(local_sha):
            continue                                # a delete pushes no commits
        new_ref = bool(ZERO_RE.match(remote_sha))
        if canonical and remote_ref == "refs/heads/master":
            if new_ref:
                errors.append("refs/heads/master: creating master on the canonical repo is blocked")
                continue
            rc = git("merge-base", "--is-ancestor", remote_sha, local_sha).returncode
            if rc != 0:
                errors.append(f"refs/heads/master: not a fast-forward of {remote_sha[:12]} "
                              f"(merge-base --is-ancestor exit {rc}; 128 = that commit isn't in "
                              "this clone). Force pushes to master are blocked in every spelling.")
                continue
            nondoc = non_doc_files(remote_sha, local_sha)
            if nondoc and not allow_direct:
                errors.append("refs/heads/master: a direct push may change docs and comment-only "
                              "lines only. Open a PR, or set CLUB3090_ALLOW_DIRECT_MASTER=1:")
                errors += [f"    {p}: {why}" for p, why in nondoc]
            elif nondoc:
                say(f"CLUB3090_ALLOW_DIRECT_MASTER=1: pushing {len(nondoc)} non-doc file(s) to master")
        base = remote_sha if (not new_ref and commit_exists(remote_sha)) else (origin_master or None)
        if base is None:
            say(f"{remote_ref}: no origin/master here; checking the commits no remote-tracking ref has")
        ranges.append((base, local_sha))

    for base, local in ranges:
        errs, warns = scan_messages(base, local)
        errors += errs
        for w in warns:
            say(f"warning: {w} (already on a remote-tracking ref, so not blocked)")
    if errors:
        say("push blocked:")
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        say("fix a commit message with `git commit --amend` / `git rebase -i`, then push again.")
        return 1

    failed = False
    linter = os.path.join(top, "scripts", "tests", "test-benchmarks-new-rows.sh")
    for base, local in ranges:
        if not base:
            continue
        touched = out("log", "--format=%H", f"{base}..{local}", "--", "BENCHMARKS.md")
        if not touched:
            continue
        if not os.path.isfile(linter):
            say("warning: BENCHMARKS.md changed but this checkout has no "
                "scripts/tests/test-benchmarks-new-rows.sh; new-row lint skipped")
            continue
        r = subprocess.run(["bash", linter, "--range", f"{base}..{local}"], cwd=top,
                           stdin=subprocess.DEVNULL, env=child_env())
        if r.returncode != 0:
            say(f"BENCHMARKS.md new-row lint failed for {base[:12]}..{local[:12]}")
            failed = True

    runner = os.path.join(top, "scripts", "run-tests.sh")
    if not ranges:
        pass
    elif not os.path.isfile(runner):
        say("warning: this checkout has no scripts/run-tests.sh (a branch older than the "
            "runner); test run skipped")
    elif not origin_master:
        say("warning: no origin/master in this clone; `run-tests.sh --changed origin/master` skipped")
    else:
        r = subprocess.run(["bash", runner, "--changed", "origin/master"], cwd=top,
                           stdin=subprocess.DEVNULL, env=child_env())
        if r.returncode != 0:
            say(f"`bash scripts/run-tests.sh --changed origin/master` failed (exit {r.returncode})")
            failed = True
    if failed:
        say("push blocked (git push --no-verify skips every check, master rules included)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
