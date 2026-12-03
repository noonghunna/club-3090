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
    trailer. Elsewhere a commit some remote-tracking ref already has only warns (blocking
    can't unpublish it); on the canonical master every commit in the range is checked;
  * BENCHMARKS.md rows the range adds go through the new-row linter
    (scripts/tests/test-benchmarks-new-rows.sh --range <base>..<local sha>);
  * when the remote URL is the canonical noonghunna/club-3090 repo on github.com (https,
    scp-style, ssh:// including ssh.github.com:443; an ssh Host alias is not recognised:
    list it in CLUB3090_PREPUSH_EXTRA_CANONICAL) and the remote ref is refs/heads/master:
      - a non-fast-forward is always blocked. `git merge-base --is-ancestor` failing in ANY
        way blocks, including exit 128 for a remote sha this clone has never fetched;
        creating master (remote sha all zeros) is blocked too;
      - a fast-forward that changes a file outside the doc set is blocked unless
        CLUB3090_ALLOW_DIRECT_MASTER=1. The doc set: *.md, docs/**, BENCHMARKS.md,
        models/*/CHANGELOG.md, but not the root CHANGELOG.md (release.yml regenerates it),
        added, changed, deleted or renamed (both sides in the set), text or binary; plus a
        changed .sh / .yml / .yaml / .py file whose change touches comment lines only.
        registry.yaml is never a doc; symlinks, submodules and mode changes never are.
Then, once per push, `bash scripts/run-tests.sh --changed origin/master --offline` (no
docker-image or network tests; skipped with a warning when this checkout has no
scripts/run-tests.sh or no origin/master, and in a bare repo). Like the linter it runs from
the checkout's top level without the repo-local variables git hands the hook
(`git rev-parse --local-env-vars`, GIT_CONFIG_PARAMETERS & co.), and it tests the working
tree, which is not necessarily the ref being pushed.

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
    r"^(?:(?:https?|ssh|git|git\+ssh|ssh\+git)://)?(?:[^@/]+@)?(?:www\.|ssh\.)?github\.com(?::\d+)?[:/]+"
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
# calls would otherwise act on the repo being pushed (githooks(5)), and `git -c k=v push`
# hands its config to everything below through GIT_CONFIG_PARAMETERS. The live list comes
# from `git rev-parse --local-env-vars`; this tuple is its fallback.
HOOK_GIT_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_COMMON_DIR",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                "GIT_QUARANTINE_PATH", "GIT_NAMESPACE", "GIT_IMPLICIT_WORK_TREE", "GIT_CONFIG",
                "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_GRAFT_FILE",
                "GIT_NO_REPLACE_OBJECTS", "GIT_REPLACE_REF_BASE", "GIT_SHALLOW_FILE",
                "GIT_INTERNAL_SUPER_PREFIX")
CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=]")
SH_WORD_END = frozenset(" \t;&|()<>")
# Line breaks to YAML / Python that `split("\n")` doesn't see: a bare CR, NEL, LS, PS.
ODD_BREAK_RE = re.compile("\r(?!\n)|[\x85\u2028\u2029]")
WARN_LINES = 5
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
    names = set(HOOK_GIT_ENV) | set(out("rev-parse", "--local-env-vars").split())
    return {k: v for k, v in os.environ.items()
            if k not in names and not k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}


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
    only LOOKS like a comment stays: a heredoc body, a line that starts inside an open
    quote / $( ) / backtick / ${ } (nested to any depth, quotes inside "$( )" included), a
    line after a backslash continuation (a comment there ends the command early). Line 1
    `#!` is the shebang, not a comment. None when the text can't be read safely: a quote or
    heredoc left open, or a heredoc delimiter it can't parse."""
    lines = text.split("\n")
    view: list[str] = []
    stack: list[str] = []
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
        if not stack and not cont:
            s = line.strip()
            if not s or (s.startswith("#") and not (idx == 0 and line.startswith("#!"))):
                continue
        view.append(line)
        scanned = _sh_scan(line, stack)
        if scanned is None:
            return None
        cont, docs = scanned
        pending += docs
        if not cont and pending:
            body, pending = pending, []
    if stack or cont or body or pending:
        return None
    return view


def _heredoc_word(line: str, j: int) -> tuple[str, bool, int] | None:
    """The heredoc operator at line[j:] (`<<` / `<<-`) -> (delimiter, strip tabs, end), or
    None when the delimiter word can't be read (empty, or carrying $ / ` expansions)."""
    k, n = j + 2, len(line)
    strip = line[k:k + 1] == "-"
    k += 1 if strip else 0
    while k < n and line[k] in " \t":
        k += 1
    word = []
    while k < n and line[k] not in SH_WORD_END:
        c = line[k]
        if c in "'\"":
            e = line.find(c, k + 1)
            if e < 0:
                return None
            word.append(line[k + 1:e])
            k = e + 1
        elif c == "\\":
            if k + 1 >= n:
                return None
            word.append(line[k + 1])
            k += 2
        elif c in "$`":
            return None
        else:
            word.append(c)
            k += 1
    return ("".join(word), strip, k) if word and "".join(word) else None


def _sh_scan(line: str, stack: list[str]) -> tuple[bool, list[tuple[str, bool]]] | None:
    """Scan one line, updating the context stack in place. Contexts: ' " $' (quotes),
    $( and ( (command substitution and the parens inside it), ` and ${. -> (line ends in a
    backslash continuation, heredocs opened on it), or None when unreadable."""
    j, n, docs = 0, len(line), []
    while j < n:
        top = stack[-1] if stack else None
        c = line[j]
        if top == "'":
            k = line.find("'", j)
            if k < 0:
                return False, docs
            stack.pop()
            j = k + 1
            continue
        if c == "\\":
            if j == n - 1:
                return top in (None, '"', "$(", "(", "`", "${"), docs
            j += 2
            continue
        if top == "$'":
            if c == "'":
                stack.pop()
            j += 1
            continue
        if top == '"':
            if c == '"':
                stack.pop()
            elif line.startswith("$(", j) or line.startswith("${", j):
                stack.append(line[j:j + 2])
                j += 1
            elif c == "`":
                stack.append("`")
            j += 1
            continue
        # code contexts: top level, $( ... ), ( ... ) inside it, ` ... `, ${ ... }
        if (c == ")" and top in ("$(", "(")) or (c == "`" and top == "`") or (c == "}" and top == "${"):
            stack.pop()
            j += 1
            continue
        if c == "#" and top in (None, "$(", "(") and (j == 0 or line[j - 1] in " \t;&|()<>"):
            break
        if c == "'":
            stack.append("'")
        elif c == '"':
            stack.append('"')
        elif c == "$" and line[j + 1:j + 2] == "'":
            stack.append("$'")
            j += 1
        elif line.startswith("$(", j) or line.startswith("${", j):
            stack.append(line[j:j + 2])
            j += 1
        elif c == "`":
            stack.append("`")
        elif c == "(" and top in ("$(", "("):
            stack.append("(")
        elif line.startswith("<<<", j):
            j += 3
            continue
        elif line.startswith("<<", j):
            word = _heredoc_word(line, j)
            if word is None:
                return None
            docs.append(word[:2])
            j = word[2]
            continue
        j += 1
    return False, docs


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
    head = [ln for i, ln in enumerate(lines) if (i == 0 and ln.startswith("#!")) or CODING_RE.match(ln)]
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
    changed = set(a.split("\n")) ^ set(b.split("\n"))
    if any(ODD_BREAK_RE.search(ln[:-1] if ln.endswith("\r") else ln) for ln in changed):
        return "a changed line holds a bare CR / NEL / LS / PS (a line break to YAML and Python)"
    va, vb = view(a), view(b)
    if va is None or vb is None:
        return "can't tell comments from code here (unclosed quote, heredoc or syntax error)"
    if va != vb:
        return "changes lines that are not comments"
    return None


def why_not_doc(status: str, old_mode: str, new_mode: str, old_sha: str, new_sha: str,
                path: str, binary: bool) -> str | None:
    """None when this one side of the diff is a doc change. Diffs are read with
    --no-renames, so a rename is a delete plus an add and both paths must pass."""
    name = path.rsplit("/", 1)[-1]
    if name == "registry.yaml":
        return "registry.yaml is never a doc edit (status_note: included): open a PR"
    if path == "CHANGELOG.md":
        return "the root CHANGELOG.md is regenerated by release.yml"
    if status not in ("A", "M", "D"):
        return f"git status {status}"
    modes = ([old_mode] if status != "A" else []) + ([new_mode] if status != "D" else [])
    bad = [m for m in modes if m not in DOC_MODES]
    if bad:
        return f"mode {bad[0]} (symlink or submodule)"
    if status == "M" and old_mode != new_mode:
        return f"mode change {old_mode} -> {new_mode}"
    if path.endswith(".md") or path.startswith("docs/"):
        return None                                 # added, changed or deleted; text or binary
    if status != "M":
        return "added or deleted outside the doc set"
    if binary:
        return "binary"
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
def scan_messages(base: str | None, local: str, strict: bool) -> tuple[list[str], list[str]]:
    """-> (blocking findings, warnings) for commit messages in base..local. `strict` (the
    canonical master) blocks every finding; otherwise one a remote-tracking ref already
    has is a warning."""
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
        (errors if (strict or sha in fresh) else warnings).append(line)
    return errors, warnings


def main(argv: list[str]) -> int:
    url = argv[2] if len(argv) > 2 else (argv[1] if len(argv) > 1 else "")
    lines = sys.stdin.read().splitlines()          # all of it, before anything else runs
    top = out("rev-parse", "--show-toplevel")       # empty in a bare repo: rules still apply
    canonical = is_canonical(url)
    allow_direct = os.environ.get("CLUB3090_ALLOW_DIRECT_MASTER") == "1"
    origin_master = out("rev-parse", "--verify", "-q", "origin/master^{commit}")
    errors: list[str] = []
    ranges: list[tuple[str | None, str, bool]] = []
    for raw in lines:
        parts = raw.split()
        if len(parts) != 4:
            errors.append(f"unexpected line on stdin: {raw!r}")
            continue
        _local_ref, local_sha, remote_ref, remote_sha = parts
        if ZERO_RE.match(local_sha):
            continue                                # a delete pushes no commits
        new_ref = bool(ZERO_RE.match(remote_sha))
        strict = canonical and remote_ref == "refs/heads/master"
        if strict:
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
        ranges.append((base, local_sha, strict))

    msg_errors: list[str] = []
    warnings: list[str] = []
    for base, local, strict in ranges:
        errs, warns = scan_messages(base, local, strict)
        msg_errors += errs
        warnings += warns
    for w in warnings[:WARN_LINES]:
        say(f"warning: {w} (already on a remote-tracking ref, so not blocked)")
    if len(warnings) > WARN_LINES:
        say(f"warning: ...and {len(warnings) - WARN_LINES} more such commits")
    if errors or msg_errors:
        say("push blocked:")
        for e in errors + msg_errors:
            print(f"  {e}", file=sys.stderr)
        if msg_errors:
            say("fix a commit message with `git commit --amend` / `git rebase -i`, then push again.")
        return 1

    if not ranges:
        return 0
    if not top:
        say("a bare repo: the master and message rules ran; the BENCHMARKS.md lint and "
            "run-tests.sh need a work tree and were skipped")
        return 0
    failed = False
    env = child_env()
    linter = os.path.join(top, "scripts", "tests", "test-benchmarks-new-rows.sh")
    for base, local, _strict in ranges:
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
                           stdin=subprocess.DEVNULL, env=env)
        if r.returncode != 0:
            say(f"BENCHMARKS.md new-row lint failed for {base[:12]}..{local[:12]}")
            failed = True

    runner = os.path.join(top, "scripts", "run-tests.sh")
    if not os.path.isfile(runner):
        say("warning: this checkout has no scripts/run-tests.sh (a branch older than the "
            "runner); test run skipped")
    elif not origin_master:
        say("warning: no origin/master in this clone; `run-tests.sh --changed origin/master` skipped")
    else:
        head = out("rev-parse", "--verify", "-q", "HEAD")
        if head not in {local for _b, local, _s in ranges}:
            say(f"note: no pushed ref is HEAD; run-tests.sh tests this working tree ({head[:12]}), "
                "not the pushed commits")
        r = subprocess.run(["bash", runner, "--changed", "origin/master", "--offline"], cwd=top,
                           stdin=subprocess.DEVNULL, env=env)
        if r.returncode != 0:
            say("`bash scripts/run-tests.sh --changed origin/master --offline` failed "
                f"(exit {r.returncode})")
            failed = True
    if failed:
        say("push blocked (git push --no-verify skips every check, master rules included)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
