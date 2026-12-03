#!/usr/bin/env python3
"""claude-hook-repo-guard — the repo's Claude Code hooks for club-3090 (stdlib only).

Wired by .claude/settings.json, so it runs for anyone who opens this repo in Claude Code.
It holds only generic, contributor-safe rules; anything specific to one machine belongs
in that machine's own ~/.claude/settings.json, never here.

PreToolUse (default mode): reads the hook JSON on stdin ({"tool_name": "Bash",
"tool_input": {"command": ...}}). Exit 2 with the reason on stderr blocks the command;
exit 0 allows it. It blocks:

  1. reading secrets.env with cat / head / tail / less / more / grep: the file holds
     the club-3090 tokens, and whatever a command prints lands in the transcript;
  2. --show-secrets (`settings.sh show --show-secrets` prints the secret values);
  3. `Authorization: Bearer` on a curl command line, where `ps` and shell history see
     it: send the header on stdin with `-H @-` instead;
  4. piping a long-running eval (quality-test.sh, rebench-full.sh, soak-test.sh,
     verify-stress.sh, report.sh --full) into tail / head / grep: the cut hides the
     diagnostic and the run has to be repeated. Capture the full output (`> log 2>&1`
     or `| tee log`) and filter the file afterwards.

Commands are split into pipelines and simple commands (quotes, $( ) and heredoc bodies
understood), and the rules look at a command's program and its operands, not at
substrings: `command grep -rn 'secrets\\.env' scripts` and a header sent with
`-H @- <<'EOF'` stay allowed.

--stop: the opt-in Stop check. With CLUB3090_CLAUDE_STOP_TIER0=1 (the settings command
checks it before starting Python), `bash scripts/run-tests.sh --tier0` runs when Claude
is about to stop, and a red result sends Claude back to fix it (exit 2). A pass is
cached under the git dir, keyed by origin/master's SHA, HEAD and the working-tree
changes, so an unchanged tree is not re-tested.

A bug here must never brick a session: any unexpected error FAILS OPEN (exit 1, which
Claude Code reports as a non-blocking hook error, with a note on stderr).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
# fnmatch, hashlib and subprocess are imported where used: the PreToolUse path stays
# near bare interpreter start-up (it runs before every Bash command).

# ── rule tables ────────────────────────────────────────────────────────────
SECRET_FILE = "secrets.env"
READERS = frozenset({"cat", "tac", "head", "tail", "less", "more"})
GREPS = frozenset({"grep", "egrep", "fgrep", "rg"})
TEXT_ONLY = frozenset({"echo", "printf"})      # their arguments are text, not flags
EVAL_SCRIPTS = frozenset({"quality-test.sh", "rebench-full.sh", "soak-test.sh", "verify-stress.sh"})
CUTTERS = frozenset({"tail", "head", "grep", "egrep", "fgrep"})
SHELLS = frozenset({"bash", "sh", "dash", "zsh", "ksh"})
BEARER_RE = re.compile(r"authorization\s*:\s*bearer\b", re.I)
# Cheap pre-filter: a command naming none of these cannot trip a rule.
# "env" (not the dotted name) so a `*.env` glob is parsed too.
TRIGGERS = ("secrets", "env", "bearer", *EVAL_SCRIPTS, "report.sh")
# A glob counts as naming secrets.env only in a directory that can be the config dir:
# `cat ~/.config/club-3090/*.env` is a read, `tail logs/*` is not.
CONFIG_DIR_RE = re.compile(r"\.config/club-3090\b|CLUB3090_CONFIG_DIR|XDG_CONFIG_HOME")

# Words that come before the real program: keywords, and wrappers that run their operand.
KEYWORDS = frozenset({"!", "{", "}", "if", "then", "do", "else", "elif", "while", "until", "time"})
WRAPPERS = frozenset({"command", "builtin", "exec", "nohup", "setsid", "env", "sudo", "doas",
                      "nice", "ionice", "timeout", "stdbuf", "xargs", "unbuffer"})
# Wrapper options that take a separate value (`sudo -u USER cmd`, `timeout -s KILL 5 cmd`).
WRAPPER_VALUE_OPTS = {
    "env": {"-u", "-C", "-S", "--unset", "--chdir", "--split-string"},
    "sudo": {"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U", "-D", "-R", "-T"},
    "doas": {"-u", "-C"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "--class", "--classdata"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a", "--arg-file", "--delimiter",
              "--max-args", "--max-procs", "--max-lines", "--max-chars"},
}
DURATION_RE = re.compile(r"^\d+(\.\d+)?[smhd]?$")
ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\+?=")
# grep / rg options that take a separate value. -e / -f carry the pattern.
GREP_VALUE_SHORT = {"grep": set("efmABCdD"), "egrep": set("efmABCdD"), "fgrep": set("efmABCdD"),
                    "rg": set("efmABCgtTjMrE")}
GREP_VALUE_LONG = {"--regexp", "--file", "--max-count", "--after-context", "--before-context",
                   "--context", "--devices", "--directories", "--exclude", "--exclude-from",
                   "--exclude-dir", "--include", "--label", "--binary-files", "--group-separator",
                   "--glob", "--iglob", "--type", "--type-not", "--replace", "--encoding",
                   "--threads", "--max-columns", "--max-depth", "--max-filesize", "--sort",
                   "--sortr", "--pre", "--pre-glob", "--colors"}
HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z_][A-Za-z0-9_.-]*))")
OUT_REDIR_RE = re.compile(r"^\d*(?:>>?|>&|>\||&>>?|<>)(.*)$")
IN_REDIR_RE = re.compile(r"^\d*<(?![<(&])(.*)$")


class Block(Exception):
    """A rule matched: the message tells Claude what to do instead."""


# ── shell splitting ────────────────────────────────────────────────────────
def split_pipelines(cmd: str) -> list[list[str]]:
    """Every pipeline in `cmd` as a list of its stages' text. $( ) / backtick bodies and
    ( ) subshells are parsed as pipelines of their own (their text also stays in the
    enclosing word); heredoc bodies are dropped, they are stdin data."""
    out: list[list[str]] = []
    _scan(cmd, 0, None, out)
    return out


def _scan(s: str, i: int, closer: str | None, out: list[list[str]]) -> int:
    n = len(s)
    stages: list[str] = []
    cur: list[str] = []
    heredocs: list[tuple[str, bool]] = []

    def end_stage():
        stages.append("".join(cur))
        cur.clear()

    def end_pipeline():
        end_stage()
        if any(st.strip() for st in stages):
            out.append([st for st in stages])
        stages.clear()

    def word_start() -> bool:
        return not cur or cur[-1] in " \t\n;&|()<>"

    def nested(start: int, close: str) -> int:
        """Parse a ( ) subshell or { } group from `start`; its last pipeline carries into
        this one, so `( x ) | tail` and `{ x; } 2>&1 | tail` read as `x | tail`."""
        if "".join(cur).strip():                  # arr=( / <( : keep what came before
            end_stage()
        cur.clear()
        before = len(out)
        j = _scan(s, start, close, out)
        if len(out) > before:
            last = out[-1]
            stages.extend(last[:-1])
            cur.append(last[-1])
        return j

    while i < n:
        c = s[i]
        if closer is not None and c == closer and (closer != "}" or word_start()):
            end_pipeline()
            return i + 1
        if c == "\\":
            if s[i + 1:i + 2] == "\n":          # line continuation
                i += 2
                continue
            cur.append(s[i:i + 2])
            i += 2
            continue
        if c == "'":
            j = s.find("'", i + 1)
            j = n if j < 0 else j + 1
            cur.append(s[i:j])
            i = j
            continue
        if c == "$" and s[i + 1:i + 2] == "'":   # $'...' (ANSI-C quoting: \' escapes)
            j = i + 2
            while j < n and s[j] != "'":
                j += 2 if s[j] == "\\" else 1
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\":
                    j += 2
                    continue
                if s.startswith("$(", j) or s[j] == "`":
                    j = _scan(s, j + (2 if s[j] == "$" else 1), ")" if s[j] == "$" else "`", out)
                    continue
                j += 1
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == "#" and word_start():
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if s.startswith("${", i):                 # ${...}: a word, its } closes nothing else
            j, depth = i + 2, 1
            while j < n and depth:
                depth += {"{": 1, "}": -1}.get(s[j], 0)
                j += 1
            cur.append(s[i:j])
            i = j
            continue
        if s.startswith("$(", i) or c == "`":
            j = _scan(s, i + (2 if c == "$" else 1), ")" if c == "$" else "`", out)
            cur.append(s[i:j])
            i = j
            continue
        if c == "(":
            i = nested(i + 1, ")")
            continue
        if c == "{" and word_start() and s[i + 1:i + 2] in (" ", "\t", "\n"):
            i = nested(i + 1, "}")
            continue
        if c == ")":                              # an unmatched ) ends the pipeline
            end_pipeline()
            i += 1
            continue
        if c == "|":
            if cur and cur[-1].endswith(">"):     # >| (clobber redirect)
                cur.append(c)
                i += 1
            elif s[i + 1:i + 2] == "|":
                end_pipeline()
                i += 2
            else:
                end_stage()
                i += 2 if s[i + 1:i + 2] == "&" else 1
            continue
        if c == "&":
            if (cur and cur[-1][-1:] in "<>") or s[i + 1:i + 2] == ">":
                cur.append(c)                     # 2>&1, &>file
                i += 1
            else:
                end_pipeline()
                i += 2 if s[i + 1:i + 2] == "&" else 1
            continue
        if c == ";":
            end_pipeline()
            i += 1
            continue
        if c == "\n":
            end_pipeline()
            i += 1
            for delim, strip_tabs in heredocs:    # skip each heredoc body, in order
                while i < n:
                    j = s.find("\n", i)
                    line = s[i:] if j < 0 else s[i:j]
                    i = n if j < 0 else j + 1
                    if (line.lstrip("\t") if strip_tabs else line) == delim:
                        break
            heredocs.clear()
            continue
        if s.startswith("<<<", i):
            cur.append("<<<")
            i += 3
            continue
        if s.startswith("<<", i):
            m = HEREDOC_RE.match(s, i)
            if m:
                delim = next(g for g in m.groups()[1:] if g is not None)
                heredocs.append((delim, m.group(1) == "-"))
                cur.append(" ")                    # the operator is not an operand
                i = m.end()
                continue
        cur.append(c)
        i += 1
    end_pipeline()
    return n


def _words(stage: str) -> list[str]:
    try:
        return shlex.split(stage, posix=True)
    except ValueError:
        return stage.split()


def resolve(stage: str) -> tuple[str, list[str], list[str]] | None:
    """-> (program basename, operands, input-redirect files) for one simple command."""
    toks, ins = [], []
    words = _words(stage)
    k = 0
    while k < len(words):
        w = words[k]
        if w.startswith("<<<"):                    # here-string: stdin data
            k += 2 if w == "<<<" else 1
            continue
        m = OUT_REDIR_RE.match(w)
        if m:
            k += 1 if m.group(1) else 2
            continue
        m = IN_REDIR_RE.match(w)
        if m:
            if m.group(1):
                ins.append(m.group(1))
                k += 1
            else:
                if k + 1 < len(words):
                    ins.append(words[k + 1])
                k += 2
            continue
        toks.append(w)
        k += 1
    k = 0
    while k < len(toks):
        w = toks[k]
        if ASSIGN_RE.match(w) or w in KEYWORDS:
            k += 1
            continue
        name = os.path.basename(w)
        if name in WRAPPERS:
            k += 1
            vals = WRAPPER_VALUE_OPTS.get(name, set())
            while k < len(toks) and (toks[k].startswith("-") or (name == "env" and ASSIGN_RE.match(toks[k]))):
                k += 2 if toks[k] in vals else 1
            if name == "timeout" and k < len(toks) and DURATION_RE.match(toks[k]):
                k += 1
            continue
        break
    if k >= len(toks):
        return None
    prog, args = os.path.basename(toks[k]), toks[k + 1:]
    if prog in SHELLS:                             # bash x.sh ARGS -> x.sh ARGS
        j = 0
        while j < len(args) and args[j].startswith("-") and args[j] != "--":
            j += 1
        if any(not o.startswith("--") and "n" in o[1:] for o in args[:j]):
            return prog, args, ins                 # bash -n: a syntax check runs nothing
        if j < len(args) and args[j] == "--":
            j += 1
        if j < len(args):
            return os.path.basename(args[j]), args[j + 1:], ins
    return prog, args, ins


def shell_c_strings(stage: str) -> list[str]:
    """The command string of `bash -c '...'` / `eval '...'`, checked as commands too."""
    words = _words(stage)
    for k, w in enumerate(words):
        name = os.path.basename(w)
        if name == "eval":
            return [" ".join(words[k + 1:])]
        if name in SHELLS:
            for j in range(k + 1, len(words)):
                a = words[j]
                if not a.startswith("-") or a.startswith("--"):
                    break
                if "c" in a[1:] and j + 1 < len(words):
                    return [words[j + 1]]
            break
    return []


# ── rules ──────────────────────────────────────────────────────────────────
def names_secret(tok: str) -> bool:
    if "=" in tok and tok.startswith("--"):
        tok = tok.split("=", 1)[1]
    head, _, base = tok.rstrip("/").rpartition("/")
    if base == SECRET_FILE:
        return True
    if not any(ch in base for ch in "*?[") or not CONFIG_DIR_RE.search(head):
        return False
    import fnmatch
    return fnmatch.fnmatchcase(SECRET_FILE, base)


def show_secrets_flag(prog: str, args: list[str]) -> bool:
    """--show-secrets passed as a flag, not as text: grep / rg patterns, echo / printf, any
    git subcommand, and anything after `--` or as the value of -e / -S are text."""
    if prog in GREPS or prog in TEXT_ONLY or prog == "git":
        return False
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--":
            return False
        if a in ("-e", "-S"):
            k += 2
            continue
        if a == "--show-secrets" or a.startswith("--show-secrets="):
            return True
        k += 1
    return False


def grep_files(prog: str, args: list[str]) -> list[str]:
    """The FILE operands of a grep-family command (pattern files included), not its pattern."""
    files, positional, pattern_given = [], [], False
    short_vals = GREP_VALUE_SHORT[prog]
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--":
            positional += args[k + 1:]
            break
        if a.startswith("--"):
            opt, eq, val = a.partition("=")
            if opt in GREP_VALUE_LONG and not eq:
                val = args[k + 1] if k + 1 < len(args) else ""
                k += 1
            if opt in ("--regexp", "--file"):
                pattern_given = True
                if opt == "--file":
                    files.append(val)
            k += 1
            continue
        if a.startswith("-") and len(a) > 1:
            for pos, ch in enumerate(a[1:], 1):
                if ch in short_vals:
                    val = a[pos + 1:]
                    if not val:
                        val = args[k + 1] if k + 1 < len(args) else ""
                        k += 1
                    if ch in "ef":
                        pattern_given = True
                        if ch == "f":
                            files.append(val)
                    break
            k += 1
            continue
        positional.append(a)
        k += 1
    return files + (positional if pattern_given else positional[1:])


def check_command(prog: str, args: list[str], ins: list[str]) -> None:
    if prog in READERS or prog in GREPS:
        operands = grep_files(prog, args) if prog in GREPS else args
        if any(names_secret(a) for a in operands + ins):
            raise Block(f"`{prog}` would print {SECRET_FILE}, which holds tokens, into the transcript. "
                        "Check a key with `bash scripts/settings.sh show` (it hides secret values).")
    if show_secrets_flag(prog, args):
        raise Block("--show-secrets prints secret values into the transcript. "
                    "Run `bash scripts/settings.sh show` without it: it says which keys are set.")
    if prog == "curl" and any(BEARER_RE.search(a) for a in args):
        raise Block("`Authorization: Bearer` on curl's command line is visible to `ps` and shell "
                    "history. Send the header on stdin: "
                    "printf 'Authorization: Bearer %s\\n' \"$TOKEN\" | curl -H @- URL")


def is_eval(prog: str, args: list[str]) -> bool:
    if "--help" in args or "-h" in args:
        return False
    return prog in EVAL_SCRIPTS or (prog == "report.sh" and "--full" in args)


def check_pipeline(resolved: list[tuple[str, list[str], list[str]] | None]) -> None:
    for i, r in enumerate(resolved):
        if r is None or not is_eval(r[0], r[1]):
            continue
        for later in resolved[i + 1:]:
            if later is None:
                continue
            if later[0] == "tee":                 # the full output is kept
                break
            if later[0] in CUTTERS:
                raise Block(f"`{r[0]}` piped into `{later[0]}`: a long eval's output cut at run "
                            "time hides the diagnostic, and the run has to be repeated. Capture "
                            "it in full (`> run.log 2>&1`, or `| tee run.log`) and filter the "
                            "file afterwards.")


def check(cmd: str, depth: int = 0) -> None:
    low = cmd.lower()
    if not any(t in low for t in TRIGGERS):
        return
    for pipeline in split_pipelines(cmd):
        resolved = []
        for stage in pipeline:
            r = resolve(stage)
            if r is not None:
                check_command(*r)
            resolved.append(r)
            if depth < 3:
                for inner in shell_c_strings(stage):
                    check(inner, depth + 1)
        check_pipeline(resolved)


# ── the opt-in Stop check ──────────────────────────────────────────────────
def _git(top: str, *args: str) -> str:
    import subprocess
    r = subprocess.run(["git", "-C", top, *args], capture_output=True, stdin=subprocess.DEVNULL)
    return r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else ""


def tree_key(top: str) -> str:
    import hashlib
    import subprocess
    h = hashlib.sha256()
    for part in (_git(top, "rev-parse", "--verify", "-q", "origin/master"),
                 _git(top, "rev-parse", "--verify", "-q", "HEAD")):
        h.update(part.encode() + b"\0")
    diff = subprocess.run(["git", "-C", top, "diff", "HEAD", "--binary", "--no-color", "--no-ext-diff"],
                          capture_output=True, stdin=subprocess.DEVNULL)
    h.update(diff.stdout + b"\0")
    others = subprocess.run(["git", "-C", top, "ls-files", "-o", "--exclude-standard", "-z"],
                            capture_output=True, stdin=subprocess.DEVNULL).stdout
    for rel in sorted(p for p in others.split(b"\0") if p):
        h.update(rel + b"\0")
        try:
            with open(os.path.join(top.encode(), rel), "rb") as f:
                h.update(hashlib.sha256(f.read()).digest())
        except OSError:
            pass
    return h.hexdigest()


def stop_check(raw: str) -> int:
    import subprocess
    if os.environ.get("CLUB3090_CLAUDE_STOP_TIER0") != "1":
        return 0
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        data = {}
    if isinstance(data, dict) and data.get("stop_hook_active"):
        return 0                                   # already sent back once: never loop
    start = os.environ.get("CLAUDE_PROJECT_DIR") or (data.get("cwd") if isinstance(data, dict) else "") or "."
    top = _git(start, "rev-parse", "--show-toplevel")
    runner = os.path.join(top, "scripts", "run-tests.sh") if top else ""
    if not runner or not os.path.isfile(runner):
        return 0
    cache = _git(top, "rev-parse", "--path-format=absolute", "--git-path", "club3090-stop-tier0.pass")
    key = tree_key(top)
    try:
        with open(cache, encoding="utf-8") as f:
            if f.read().strip() == key:
                return 0
    except OSError:
        pass
    r = subprocess.run(["bash", runner, "--tier0"], cwd=top, stdin=subprocess.DEVNULL,
                       capture_output=True)
    if r.returncode == 0:
        try:
            with open(cache, "w", encoding="utf-8") as f:
                f.write(key + "\n")
        except OSError:
            pass
        return 0
    tail = (r.stdout + r.stderr).decode("utf-8", "replace").splitlines()[-40:]
    print("club-3090 Stop check (CLUB3090_CLAUDE_STOP_TIER0=1): `bash scripts/run-tests.sh "
          f"--tier0` failed (exit {r.returncode}). Fix it before finishing:", file=sys.stderr)
    print("\n".join(tail), file=sys.stderr)
    return 2


# ── entry point ────────────────────────────────────────────────────────────
def main(argv: list[str]) -> int:
    raw = sys.stdin.buffer.read().decode("utf-8", "replace")
    if argv[1:2] == ["--stop"]:
        return stop_check(raw)
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("tool_name") != "Bash":
        return 0
    tool_input = data.get("tool_input")
    cmd = tool_input.get("command") if isinstance(tool_input, dict) else None
    if not isinstance(cmd, str):
        return 0
    try:
        check(cmd)
    except Block as b:
        print(f"club-3090 repo guard: blocked. {b}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        rc = main(sys.argv)
    except Exception as e:  # fail OPEN: a guard bug must never block every command
        try:
            print(f"club-3090 repo guard: internal error, command allowed ({type(e).__name__}: {e})",
                  file=sys.stderr)
        except Exception:
            pass
        rc = 1
    sys.exit(rc)
