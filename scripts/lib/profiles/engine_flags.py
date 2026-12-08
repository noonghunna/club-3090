#!/usr/bin/env python3
"""Does the pinned image accept every flag a vLLM compose passes to `vllm serve`? (gate: test-engine-flags-snapshot)

Why this exists: test-compose-flags-accepted reads llama.cpp `command:` args only, so a vLLM compose could pass
a flag its pin had dropped, and nothing went red before a boot. The flag lists in docs/ENGINE_FLAGS.md are
hand-written and drifted from the pinned images (18200d8f).

One file per vLLM-type engine that has a live (non-deprecated) compose, in engine-flags/<engine-id>.json, in one
of four modes. The three without a snapshot list their live `composes`, so a new compose on them goes red
instead of joining them unchecked:
  snapshot            the flags `vllm serve --help=all` lists in the pinned image (`record` writes it);
  launcher-delegated  the composes never call `vllm serve`: a launcher in the image builds the command line
                      (`launcher` names it). `tokens` lists every --token their entrypoints and commands carry
                      (none for bucko; HyperQwen's EXTRA_ARGS adds one): those pass the launcher unchecked, and
                      any change to the list fails until someone looks;
  excluded            left out on purpose (`reason`);
  pending-image       should have a snapshot, but its pinned image was not on the recording rig (`reason`).
                      `pin` is the profile's install.spec it waits for; `record` turns it into a snapshot.

  check [--engine E] [--compose PATH] [--snapshots-dir DIR]
        no docker, offline (CI runs it). Fails when: a snapshot's or pending entry's pin is not the engine
        profile's install.spec (a pin bump needs `record`); a live compose passes a --long-flag the snapshot
        doesn't list; a --token in a checked service's entrypoint or command is neither extracted, nor in the
        snapshot, nor on RAW_IGNORE (the raw complement, below); a RAW_IGNORE entry occurs nowhere (stale; full
        runs only); a snapshot compose yields no `vllm serve` call or no flags; a live vLLM engine has no
        file; a file is stale (its engine is gone, not type vllm, or has no live compose; its `composes` or
        delegated `tokens` differ from the tree; a delegated compose calls `vllm serve` itself or no longer
        names its launcher). --compose checks one file against --engine's snapshot, and --snapshots-dir reads
        the files from another directory (both for the controls).
  record ENGINE
        runs the help in the pinned image (docker run --rm --network none, no GPU; never pulls) and writes
        the snapshot. Run after every pin bump (engine-pin-bump.sh prints it; --record-flags runs it).
  selftest
        the help parser and the flag extraction against synthetic input.

The flags of a compose, per service that runs `vllm serve` (sidecars such as the FA2 `-kernels` service don't):
  - every --flag in `command:` (the "$@" of the bash -c entrypoint); `${VAR:+--flag …}` and `${VAR:---flag}`
    count, a `${VAR:-value}` value doesn't;
  - every --flag on an `exec vllm serve` line (line continuations joined, `$$` read as `$`);
  - every --flag in the assignments (`NAME=(…)`, `NAME+=(…)`, `NAME="…"`, anywhere on a line) of a variable
    that line expands as a word ($AR, "${SPEC_ARGS[@]}"), followed through the arrays those expand, and in
    `set -- …` (it rewrites "$@").
  Comment lines and `$(…)` are dropped first, so `nvidia-smi --query-gpu`, `effort_budget.py --low` and echo
  text are not extracted. Normalised as vLLM's parser does: `_` -> `-` and `.key` dropped in the name
  (`--speculative-config.method` is `--speculative-config`), `=value` cut.
The raw complement (fails closed). The extraction follows the shapes the composes use today; a flag passed some
  other way (`${A[@]+"${A[@]}"}`, a `for` loop that fills an array, `printf -v`, a second `vllm serve` after
  `then`) would slip past it. So every --token in the service's entrypoint and command, comment lines aside,
  must be extracted, or listed in the snapshot, or on RAW_IGNORE: the flags of the shell utilities the
  entrypoints call. An unknown --token anywhere in the script fails, whatever carries it.
Not covered: short flags (-O3, -tp); flags a sourced helper adds (fa2/envelope.sh sets FA2_ARGS); flags handed
  to a delegated launcher (HyperQwen's EXTRA_ARGS, held to `tokens`); a RAW_IGNORE name or a snapshot flag
  carried in a shape the extraction misses; values; argparse prefix abbreviations (an abbreviated flag reads
  as unknown, never as a silent pass).

Hidden aliases. vLLM's EnableDisableAction pairs `--enable-x` with `--disable-x` and still ACCEPTS argparse's
`--no-` form of the DECLARED option (the one printed first: `--no-enable-x` for `--enable-x, --disable-x`,
`--no-disable-x` for `--disable-x, --enable-x`), but hides it from --help (vllm/utils/argparse_utils.py). The
qwen3.8 composes pass `--no-enable-extensible-kv-cache`. So `record` adds that alias for every such pair to
`derived`, kept apart from `flags` so the inference stays visible. Measured on vllm/vllm-openai:v0.34.0
(2026-12-02) against the parser's own option table: 496 option strings, the help lists 444, the rule adds 51,
and the one left is --headless-client-handshake-address (help-suppressed; reads as unknown, never a silent pass).

Why VLLM_TARGET_DEVICE=cpu: with no GPU, building the parser fails ("Failed to infer device type"). The CPU
platform builds the same option set; only some printed defaults differ, and defaults are not recorded.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINES_DIR = HERE / "engines"
SNAP_DIR = HERE / "engine-flags"
SCHEMA = 1
MODES = ("snapshot", "launcher-delegated", "excluded", "pending-image")
HELP_IN_IMAGE = ["-e", "VLLM_TARGET_DEVICE=cpu", "--entrypoint", "vllm"]
HELP_ARGS = ["serve", "--help=all"]
MIN_HELP_FLAGS = 50          # a vLLM serve help lists hundreds; fewer means the parse broke
RECORD_TIMEOUT_S = 600
# The shell utilities' own flags in the entrypoints, not vLLM's: nvidia-smi --query-gpu/--format, and
# effort_budget.py shell-env --engine/--default-effort/--low/--medium/--xhigh. A full `check` fails on an
# entry that no longer occurs, so the list can't outlive its reason.
RAW_IGNORE = ("--default-effort", "--engine", "--format", "--high", "--low", "--medium", "--query-gpu", "--xhigh")


class Fail(Exception):
    pass


# ---- the help ---------------------------------------------------------------------------------------------

_OPT_LINE = re.compile(r"^ {2}(-{1,2}[A-Za-z].*)$")
_OPT = re.compile(r"(?:^|,\s)(-{1,2}[A-Za-z][\w-]*)")


def parse_help(text: str) -> tuple[list[str], list[str]]:
    """(flags, derived): option strings on argparse's two-space option lines, and the hidden --no- aliases."""
    flags, derived = set(), set()
    for line in text.splitlines():
        m = _OPT_LINE.match(line)
        if not m:
            continue
        head = re.split(r"\s{2,}", m.group(1).strip(), maxsplit=1)[0]
        opts = _OPT.findall(head)
        flags.update(opts)
        # EnableDisableAction prints the declared options first, then their inverses; argparse's hidden
        # `--no-` alias exists for the declared one only (--no-enable-x OR --no-disable-x, never both).
        for k, o in enumerate(opts):
            pair = re.fullmatch(r"--(enable|disable)-([\w-]+)", o)
            if pair:
                other = {"enable": "disable", "disable": "enable"}[pair.group(1)]
                if f"--{other}-{pair.group(2)}" in opts[k + 1:]:
                    derived.add("--no-" + o[2:])
    return sorted(flags), sorted(derived - flags)


# ---- the compose ------------------------------------------------------------------------------------------

_EXPANSION_PREFIX = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*:?[-+=?]")
_FLAG = re.compile(r"(?<![\w-])--[A-Za-z][\w.-]*")
_SERVE = re.compile(r"(?m)(?:^[ \t]*|\bexec[ \t]+)vllm[ \t]+serve\b")
_SET_ARGV = re.compile(r"(?m)(?:^|[;&|][ \t]*|\bthen[ \t]+|\belse[ \t]+)[ \t]*set[ \t]+--(?=[ \t])")
_WORD_VAR = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)(?:\[[@*]\])?\}?$")


def normalize(flag: str) -> str:
    name = flag.split("=", 1)[0][2:].split(".", 1)[0].replace("_", "-")
    return "--" + name


def _strip_cmdsubs(text: str) -> str:
    """Drop $(…) and `…`: what a command substitution runs is not an argument to vLLM."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("$(", i):
            depth, i = 1, i + 2
            while i < n and depth:
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                i += 1
            out.append(" ")
        elif text[i] == "`":
            j = text.find("`", i + 1)
            i = n if j < 0 else j + 1
            out.append(" ")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def flags_in_text(text: str) -> list[str]:
    t = _EXPANSION_PREFIX.sub(" ", _strip_cmdsubs(text))
    return [normalize(f) for f in _FLAG.findall(t)]


def flags_in_argv(tokens) -> list[str]:
    """`command:` as compose passes it: a list is argv; a string is split on whitespace."""
    if isinstance(tokens, str):
        tokens = tokens.split()
    if not isinstance(tokens, list):
        return []
    out = []
    for t in map(str, tokens):
        while (m := _EXPANSION_PREFIX.match(t)):
            t = t[m.end():]
        t = t.split()[0].rstrip("}") if t.split() else ""
        if re.fullmatch(r"--[A-Za-z][\w.-]*(=.*)?", t):
            out.append(normalize(t))
    return out


def _segment(s: str, i: int) -> str:
    """From i to the end of the simple command: the first unquoted ; & | newline, or ' #'."""
    j, q, n = i, None, len(s)
    while j < n:
        c = s[j]
        if q:
            if c == "\\" and q == '"':
                j += 2
                continue
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c in ";&|\n" or (c == "#" and j > i and s[j - 1] in " \t"):
            break
        j += 1
    return s[i:j]


def _paren_value(s: str, i: int) -> str:
    """s[i] == '(': the text up to the matching ')' (quote-aware)."""
    j, depth, q, n = i + 1, 1, None, len(s)
    while j < n:
        c = s[j]
        if q:
            if c == "\\" and q == '"':
                j += 2
                continue
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if not depth:
                return s[i + 1:j]
        j += 1
    return s[i + 1:]


def _word_value(s: str, i: int) -> str:
    j, q, n = i, None, len(s)
    while j < n:
        c = s[j]
        if q:
            if c == "\\" and q == '"':
                j += 2
                continue
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c in " \t\n;&|)":
            break
        j += 1
    return s[i:j]


def word_vars(text: str) -> set[str]:
    """Variables expanded as whole words ($AR, "${SPEC_ARGS[@]}"), not ones inside a larger string."""
    try:
        words = shlex.split(text, comments=False, posix=True)
    except ValueError:
        words = [w.strip("\"'") for w in text.split()]
    return {m.group(1) for w in words if (m := _WORD_VAR.match(w))}


def assignments(s: str, name: str) -> list[str]:
    out = []
    for m in re.finditer(r"(?<![\w${}-])" + re.escape(name) + r"\+?=", s):
        i = m.end()
        out.append(_paren_value(s, i) if s[i:i + 1] == "(" else _word_value(s, i))
    return out


def _script_text(script: str) -> str:
    """`$$` read as `$`, line continuations joined, comment lines dropped."""
    s = script.replace("$$", "$").replace("\\\n", " ")
    return "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("#"))


_RAW_FLAG = re.compile(r"(?<![\w-])-{2,}([A-Za-z][\w.-]*)")


def raw_tokens(svc: dict) -> set[str]:
    """Every --token in a service's entrypoint and command, however it is carried (comment lines aside)."""
    ep, cmd = (svc or {}).get("entrypoint"), (svc or {}).get("command")
    script = _entrypoint_script(ep)
    if script is not None:
        text = _script_text(script)
    else:
        text = " ".join(map(str, ep)) if isinstance(ep, list) else str(ep or "")
    text += "\n" + ("\n".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd or ""))
    return {normalize("--" + m) for m in _RAW_FLAG.findall(text)}


def script_flags(script: str) -> tuple[list[str], int]:
    """(flags reaching `vllm serve`, number of `vllm serve` calls) in a bash -c entrypoint."""
    s = _script_text(script)
    calls = [_segment(s, m.end()) for m in _SERVE.finditer(s)]
    feeds = calls + [_segment(s, m.end()) for m in _SET_ARGV.finditer(s)] if calls else []
    flags, queue, seen = [], [], set()
    for seg in feeds:
        flags += flags_in_text(seg)
        queue += sorted(word_vars(seg))
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        for val in assignments(s, name):
            flags += flags_in_text(val)
            queue += sorted(word_vars(_strip_cmdsubs(val)))
    return flags, len(calls)


def _entrypoint_script(ep) -> str | None:
    if isinstance(ep, list):
        ep = [str(x) for x in ep]
        for k in range(len(ep) - 1):
            if ep[k] == "-c" and k >= 1 and Path(ep[k - 1]).name in ("bash", "sh"):
                return ep[k + 1]
        return None
    if isinstance(ep, str):
        return ep
    return None


def compose_services(doc: dict) -> list[dict]:
    """One row per service that runs `vllm serve`: its extracted flags, its raw --tokens, the call count."""
    rows = []
    for name, svc in ((doc or {}).get("services") or {}).items():
        svc = svc or {}
        ep, cmd = svc.get("entrypoint"), svc.get("command")
        script = _entrypoint_script(ep)
        if script is not None:
            sflags, calls = script_flags(script)
            if not calls:
                continue
        elif ep in (["vllm", "serve"], "vllm serve") or (ep is None and cmd and "VLLM_IMAGE" in str(svc.get("image"))):
            sflags, calls = [], 1
        else:
            continue
        cflags = flags_in_argv(cmd)
        rows.append({"service": name, "flags": sorted(set(sflags) | set(cflags)), "raw": sorted(raw_tokens(svc)),
                     "calls": calls})
    return rows


def compose_tokens(doc: dict) -> list[str]:
    """Every --token in every service's entrypoint and command (what a delegated entry records)."""
    out = set()
    for svc in ((doc or {}).get("services") or {}).values():
        out |= raw_tokens(svc or {})
    return sorted(out)


def _load_yaml(path: Path):
    import yaml   # composes and engine profiles only: the launcher path never imports this module
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---- the estate -------------------------------------------------------------------------------------------

def vllm_engines() -> dict[str, dict]:
    out = {}
    # Top level only, on purpose: engines/_archived/ holds retired engines no live slug runs, so they need
    # no file (test-archived-engines.sh keeps live slugs off them).
    for f in sorted(ENGINES_DIR.glob("*.yml")):
        d = _load_yaml(f) or {}
        if d.get("type") == "vllm" and d.get("id"):
            out[d["id"]] = {"spec": str((d.get("install") or {}).get("spec") or ""),
                            "method": (d.get("install") or {}).get("method"), "path": f}
    return out


def live_composes() -> dict[str, list[str]]:
    """engine -> compose paths with at least one non-deprecated registered slug."""
    sys.path.insert(0, str(ROOT))
    from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY
    by = {}
    for e in COMPOSE_REGISTRY.values():
        if e.get("status") != "deprecated" and e.get("compose_path"):
            by.setdefault(e.get("engine"), set()).add(e["compose_path"])
    return {k: sorted(v) for k, v in by.items()}


def load_snapshot(eid: str, snap_dir: Path = SNAP_DIR) -> dict | None:
    p = snap_dir / f"{eid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def canonical(obj: dict) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=True) + "\n"


def write_snapshot(eid: str, obj: dict) -> Path:
    SNAP_DIR.mkdir(exist_ok=True)
    p = SNAP_DIR / f"{eid}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(canonical(obj), encoding="utf-8")
    os.replace(tmp, p)
    return p


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ---- check ------------------------------------------------------------------------------------------------

def check_compose(path: Path, accepted: set[str], tag: str, ignored_seen: set[str]) -> tuple[list[str], int]:
    """(errors, flags checked) for one compose against an accepted set; adds the RAW_IGNORE hits to ignored_seen."""
    rows = compose_services(_load_yaml(path))
    if not rows:
        return [f"{rel(path)}: no service calls `vllm serve` (a form this parser does not read, or the compose "
                f"delegates: then the engine is launcher-delegated, not {tag})"], 0
    errs, n = [], 0
    for r in rows:
        where = f"{rel(path)} [{r['service']}]"
        if not r["flags"]:
            errs.append(f"{where}: extracted ZERO flags: the extraction broke, not the compose")
            continue
        unknown = [f for f in r["flags"] if f not in accepted]
        if unknown:
            errs.append(f"{where}: passes flag(s) {tag} does not accept: {' '.join(unknown)}")
        raw = set(r["raw"]) - set(r["flags"])
        ignored = raw & set(RAW_IGNORE) - accepted
        ignored_seen |= ignored
        unseen = sorted(raw - accepted - set(RAW_IGNORE))
        if unseen:
            errs.append(f"{where}: carries --token(s) the extraction does not follow and {tag} does not accept: "
                        f"{' '.join(unseen)}. Pass vLLM flags in a shape the extraction reads (engine_flags.py "
                        f"docstring); a shell utility's own flag goes on RAW_IGNORE")
        n += len(r["flags"])
        print(f"  {'✗' if unknown or unseen else '✓'} {where}: {len(r['flags'])} flags checked, "
              f"{len(r['raw'])} raw --tokens accounted for ({len(ignored)} RAW_IGNORE), "
              f"{r['calls']} vllm serve call{'s' if r['calls'] != 1 else ''}")
    return errs, n


def validate_snapshot(eid: str, snap: dict, spec: str) -> list[str]:
    errs = []
    for k in ("schema", "engine_id", "pin", "recorded_at", "help_cmd", "flags", "derived"):
        if k not in snap:
            errs.append(f"engine-flags/{eid}.json: no `{k}`")
    if snap.get("schema") != SCHEMA:
        errs.append(f"engine-flags/{eid}.json: schema {snap.get('schema')!r}, expected {SCHEMA}")
    if snap.get("engine_id") != eid:
        errs.append(f"engine-flags/{eid}.json: engine_id {snap.get('engine_id')!r} is not the file's name")
    if len(snap.get("flags") or []) < MIN_HELP_FLAGS:
        errs.append(f"engine-flags/{eid}.json: {len(snap.get('flags') or [])} flags (< {MIN_HELP_FLAGS}): re-record")
    if snap.get("pin") != spec:
        errs.append(f"engine-flags/{eid}.json: recorded on {snap.get('pin')}, but the engine profile pins {spec}. "
                    f"After a pin bump: python3 scripts/lib/profiles/engine_flags.py record {eid}")
    return errs


def validate_entry(eid: str, snap: dict, mode: str, spec: str, paths: list[str]) -> list[str]:
    """An entry without a snapshot: its fields, and every one of them still true of the tree."""
    f = f"engine-flags/{eid}.json"
    errs = [] if snap.get("reason") else [f"{f}: mode {mode} needs a `reason`"]
    if sorted(snap.get("composes") or []) != paths:
        listed = set(snap.get("composes") or [])
        new, gone = sorted(set(paths) - listed), sorted(listed - set(paths))
        errs.append(f"{f}: stale `composes`: the live set changed (new: {', '.join(new) or 'none'}; gone: "
                    f"{', '.join(gone) or 'none'}). A new compose on a {mode} engine is not checked: record the "
                    f"engine, or list it on purpose")
    if mode == "pending-image" and snap.get("pin") != spec:
        errs.append(f"{f}: waits for {snap.get('pin')}, but the engine profile pins {spec}. With the image local: "
                    f"engine_flags.py record {eid}; else set `pin` to the new ref")
    if mode == "launcher-delegated":
        launcher = snap.get("launcher") or ""
        if not launcher:
            errs.append(f"{f}: launcher-delegated needs `launcher`")
        tokens = set()
        for p in paths:
            doc = _load_yaml(ROOT / p)
            tokens |= set(compose_tokens(doc))
            if compose_services(doc):
                errs.append(f"{f}: stale: {p} calls `vllm serve` itself. Record a snapshot")
            elif launcher and launcher not in (ROOT / p).read_text(encoding="utf-8"):
                errs.append(f"{f}: stale: {p} no longer names launcher {launcher!r}")
        if sorted(tokens) != sorted(snap.get("tokens") or []):
            errs.append(f"{f}: stale `tokens`: the composes carry {sorted(tokens)}, the entry lists "
                        f"{sorted(snap.get('tokens') or [])}. They reach vLLM through {launcher or 'the launcher'} "
                        f"unchecked: check each by hand, then update the list")
    return errs


def check(engine: str | None = None, compose: str | None = None, snap_dir: Path = SNAP_DIR) -> int:
    engines, live = vllm_engines(), live_composes()
    errs, totals, flags_checked, ignored_seen = [], {m: 0 for m in MODES}, 0, set()

    if compose:
        if not engine:
            raise Fail("--compose needs --engine")
        snap = load_snapshot(engine, snap_dir)
        if not snap or snap.get("mode", "snapshot") != "snapshot":
            raise Fail(f"{engine}: no flag snapshot to check {compose} against")
        e, n = check_compose(Path(compose), set(snap["flags"]) | set(snap["derived"]), f"{engine} ({snap['pin']})",
                             ignored_seen)
        sys.stdout.flush()
        for m in e:
            print(f"  ✗ {m}", file=sys.stderr)
        print(f"  {n} flags checked in {compose}")
        return 1 if e else 0

    files = {p.stem for p in snap_dir.glob("*.json")}
    in_scope = {eid for eid in engines if live.get(eid)}
    if engine:
        if engine not in engines:
            raise Fail(f"{engine}: no vLLM-type engine profile with that id")
        files, in_scope = files & {engine}, in_scope & {engine}

    for eid in sorted(in_scope - files):
        errs.append(f"{eid}: {len(live[eid])} live compose(s) and no engine-flags/{eid}.json. Record it "
                    f"(engine_flags.py record {eid}) or add a launcher-delegated / excluded / pending-image file")

    for eid in sorted(files):
        snap = load_snapshot(eid, snap_dir)
        mode = snap.get("mode", "snapshot")
        if mode not in MODES:
            errs.append(f"engine-flags/{eid}.json: unknown mode {mode!r} (one of {', '.join(MODES)})")
            continue
        if eid not in engines:
            errs.append(f"engine-flags/{eid}.json: stale: no vLLM-type engine profile {eid}. Delete the file")
            continue
        paths = live.get(eid) or []
        if not paths:
            errs.append(f"engine-flags/{eid}.json: stale: {eid} has no live compose. Delete the file")
            continue
        totals[mode] += len(paths)
        if mode == "snapshot":
            e = validate_snapshot(eid, snap, engines[eid]["spec"])
            errs += e
            if e:
                continue
            accepted = set(snap["flags"]) | set(snap["derived"])
            print(f"== {eid} ({snap['pin']}; recorded {snap['recorded_at']}: {len(snap['flags'])} flags "
                  f"+ {len(snap['derived'])} derived)")
            for p in paths:
                e, n = check_compose(ROOT / p, accepted, f"{eid} ({snap['pin']})", ignored_seen)
                errs += e
                flags_checked += n
            continue
        errs += validate_entry(eid, snap, mode, engines[eid]["spec"], paths)
        what = f"launcher-delegated ({snap.get('launcher')}; tokens {snap.get('tokens')})" if mode == "launcher-delegated" \
            else f"{mode} ({snap.get('reason')})"
        print(f"  ⊘ {eid}: {what}: {len(paths)} compose(s) not flag-checked, all listed")

    print("  composes: " + " · ".join(f"{totals[m]} {m}" for m in MODES) + f"; {flags_checked} flags checked; "
          f"RAW_IGNORE hits: {len(ignored_seen)}/{len(RAW_IGNORE)}")
    if not engine:
        if totals["snapshot"] == 0 or flags_checked == 0:
            errs.append("checked zero composes: a green here would be meaningless")
        stale = sorted(set(RAW_IGNORE) - ignored_seen)
        if stale:
            errs.append(f"stale RAW_IGNORE entr{'ies' if len(stale) > 1 else 'y'} in engine_flags.py, no longer in "
                        f"any checked entrypoint: {' '.join(stale)}. Delete {'them' if len(stale) > 1 else 'it'}")
    sys.stdout.flush()   # stdout is block-buffered into a file: the errors must not land mid-line
    for m in errs:
        print(f"  ✗ {m}", file=sys.stderr)
    return 1 if errs else 0


# ---- record -----------------------------------------------------------------------------------------------

def record(eid: str) -> int:
    engines = vllm_engines()
    if eid not in engines:
        raise Fail(f"{eid}: no vLLM-type engine profile with that id")
    old = load_snapshot(eid) or {}
    if old.get("mode") == "launcher-delegated":
        raise Fail(f"{eid} is launcher-delegated ({old.get('launcher')}): there is no `vllm serve` call to snapshot")
    spec, method = engines[eid]["spec"], engines[eid]["method"]
    if method != "docker_image":
        raise Fail(f"{eid}: install.method is {method}, not docker_image")
    try:
        local = subprocess.run(["docker", "image", "inspect", spec], capture_output=True).returncode == 0
    except FileNotFoundError:
        raise Fail("record needs docker (check does not)")
    if not local:
        raise Fail(f"{eid}: {spec} is not local. This tool never pulls: docker pull it, then re-run")
    name = f"c3-engine-flags-{uuid.uuid4().hex[:12]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", *HELP_IN_IMAGE, spec, *HELP_ARGS]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=RECORD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        raise Fail(f"{eid}: the help did not finish in {RECORD_TIMEOUT_S}s")
    if r.returncode != 0:
        raise Fail(f"{eid}: `{' '.join(HELP_ARGS)}` exited {r.returncode}: {(r.stderr or r.stdout).strip()[-600:]}")
    flags, derived = parse_help(r.stdout)
    if len(flags) < MIN_HELP_FLAGS:
        raise Fail(f"{eid}: parsed {len(flags)} flags out of the help (< {MIN_HELP_FLAGS}): the parse broke")
    snap = {"schema": SCHEMA, "engine_id": eid, "mode": "snapshot", "pin": spec,
            "recorded_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
            "help_cmd": " ".join(["docker", "run", "--rm", "--network", "none", *HELP_IN_IMAGE, spec, *HELP_ARGS]),
            "flags": flags, "derived": derived}
    p = write_snapshot(eid, snap)
    print(f"  ✓ {rel(p)}: {len(flags)} flags + {len(derived)} derived from {spec}")
    if old and old.get("mode", "snapshot") != "snapshot":
        print(f"  (was {old.get('mode')}: now a snapshot)")
    return 0


# ---- selftest ---------------------------------------------------------------------------------------------

def selftest() -> int:
    hlp = ("usage: vllm serve [model_tag] [options]\n\noptions:\n"
           "  --enable-foo, --disable-foo\n                        Foo. Use --not-an-option instead.\n"
           "  --bar BAR, -b BAR     Bar {a,b}. (default: None)\n  - INFO: not an option\n"
           "  --toggle, --no-toggle\n  --disable-baz, --enable-baz\n")
    flags, derived = parse_help(hlp)
    assert flags == ["--bar", "--disable-baz", "--disable-foo", "--enable-baz", "--enable-foo", "--no-toggle",
                     "--toggle", "-b"], flags
    assert derived == ["--no-disable-baz", "--no-enable-foo"], derived   # the declared side only

    script = "\n".join([
        "# --commented-out in a comment",
        '_vram="$$(nvidia-smi --query-gpu=memory.total --format=csv)"',
        'eval "$$(python3 /etc/x.py shell-env --low 4096)"',
        'echo "[x] --in-echo"',
        'UNUSED_ARGS+=(--never-expanded)',
        '[ "$${X:-0}" = "1" ] || AR="--disable-custom-all-reduce"',
        'SPEC_ARGS=(--speculative-config "{\\"method\\":\\"mtp\\"}")',
        'ARGS=()',
        'ARGS+=(--from-array "$$_v" "$${MORE[@]}")',
        'MORE=(--from-nested)',
        'set -- "$$@" --via-set',
        'exec vllm serve $$AR $${E:+--enforce-eager} "$$@" "$${SPEC_ARGS[@]}" "$${ARGS[@]}" \\',
        '  --tail_flag "{\\"reasoning\\":\\"$$_r\\"}"',
    ])
    doc = {"services": {
        "main": {"entrypoint": ["bash", "-c", script, "--"],
                 "command": ["--model", "/m", "--max_model_len", "${X:--1}", "${P:---enable-prefix-caching}",
                             "--speculative-config.method", "mtp", "--kv=fp8"]},
        "kernels": {"image": "ghcr.io/x/fa2"},
    }}
    rows = compose_services(doc)
    assert [r["service"] for r in rows] == ["main"], rows
    want = sorted({"--disable-custom-all-reduce", "--enforce-eager", "--speculative-config", "--from-array",
                   "--from-nested", "--via-set", "--tail-flag", "--model", "--max-model-len",
                   "--enable-prefix-caching", "--kv"})
    assert rows[0]["flags"] == want, sorted(set(rows[0]["flags"]) ^ set(want))
    assert rows[0]["calls"] == 1, rows[0]
    # The raw complement sees what the extraction leaves out (comment lines aside): check() then requires each
    # to be accepted or on RAW_IGNORE, so an unexpanded array or an echo can't carry an unknown flag either.
    assert sorted(set(rows[0]["raw"]) - set(rows[0]["flags"])) == [
        "--format", "--in-echo", "--low", "--never-expanded", "--query-gpu"], rows[0]["raw"]
    delegated = {"services": {"d": {"entrypoint": ["bash", "-c", "exec qwen38-serve \"$$@\"", "--"],
                                    "command": ["/m", "--x"]}}}
    assert compose_services(delegated) == [] and compose_tokens(delegated) == ["--x"]
    print("  ✓ selftest: help parse (hidden --no- aliases derived), flag extraction (shell utilities, comments, "
          "echo and unexpanded arrays excluded) and the raw complement (all of them but comments seen)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--engine")
    c.add_argument("--compose")
    c.add_argument("--snapshots-dir", type=Path, default=SNAP_DIR)
    r = sub.add_parser("record")
    r.add_argument("engine")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            return check(a.engine, a.compose, a.snapshots_dir)
        if a.cmd == "record":
            return record(a.engine)
        return selftest()
    except Fail as e:
        print(f"engine_flags: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
