#!/usr/bin/env python3
"""Does the pinned image accept every flag a vLLM compose passes to `vllm serve`? (gate: test-engine-flags-snapshot)

Why this exists: test-compose-flags-accepted reads llama.cpp `command:` args only, so a vLLM compose could pass
a flag its pin had dropped, and nothing went red before a boot. The flag lists in docs/ENGINE_FLAGS.md are
hand-written and drifted from the pinned images (18200d8f).

One file per vLLM-type engine that has a live (non-deprecated) compose, in engine-flags/<engine-id>.json, in one
of four modes:
  snapshot            the flags `vllm serve --help=all` lists in the pinned image (`record` writes it);
  launcher-delegated  the composes never call `vllm serve`: a launcher in the image builds the command line
                      (`launcher` names it); flags that pass through it are not checked (`reason` says which);
  excluded            left out on purpose (`reason`);
  pending-image       should have a snapshot, but its pinned image was not on the recording rig (`reason`);
                      `record` turns it into a snapshot.

  check [--engine E] [--compose PATH]
        no docker, offline (CI runs it). Fails when: a snapshot's pin is not the engine profile's install.spec
        (a pin bump needs `record`); a live compose passes a --long-flag the snapshot doesn't list; a snapshot
        compose yields no `vllm serve` call or no flags, or fewer flags than the `--` items in its `command:`
        (the extraction broke, not the compose); a live vLLM engine has no file; a file is stale (its engine
        is gone, not type vllm, or has no live compose; a delegated compose now calls `vllm serve` itself or
        no longer names its launcher). --compose checks one file against --engine's snapshot (the controls).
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
  text never count, and an array the exec line never expands is not checked: it never reaches vLLM.
  Normalised as vLLM's parser does: `_` -> `-` and `.key` dropped in the name (`--speculative-config.method`
  is `--speculative-config`), `=value` cut.
Not covered: short flags (-O3, -tp); flags a sourced helper adds (fa2/envelope.sh sets FA2_ARGS); flags handed
  to a delegated launcher (HyperQwen's EXTRA_ARGS); values;
  argparse prefix abbreviations (an abbreviated flag reads as unknown, never as a silent pass).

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


def script_flags(script: str) -> tuple[list[str], int]:
    """(flags reaching `vllm serve`, number of `vllm serve` calls) in a bash -c entrypoint."""
    s = script.replace("$$", "$").replace("\\\n", " ")
    s = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("#"))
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
    """One row per service that runs `vllm serve`: its flags, the `command:` floor, the call count."""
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
        floor = {normalize(str(t).split()[0]) for t in (cmd if isinstance(cmd, list) else [])
                 if str(t).startswith("--")}
        rows.append({"service": name, "flags": sorted(set(sflags) | set(cflags)), "floor": len(floor),
                     "calls": calls})
    return rows


def _load_yaml(path: Path):
    import yaml   # composes and engine profiles only: the launcher path never imports this module
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---- the estate -------------------------------------------------------------------------------------------

def vllm_engines() -> dict[str, dict]:
    out = {}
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


def load_snapshot(eid: str) -> dict | None:
    p = SNAP_DIR / f"{eid}.json"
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

def check_compose(path: Path, accepted: set[str], tag: str) -> tuple[list[str], int]:
    """(errors, flags checked) for one compose against an accepted set."""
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
        if len(r["flags"]) < r["floor"]:
            errs.append(f"{where}: extracted {len(r['flags'])} flags, fewer than the {r['floor']} `--` items "
                        f"in its command: the extraction broke")
        unknown = [f for f in r["flags"] if f not in accepted]
        if unknown:
            errs.append(f"{where}: passes flag(s) {tag} does not accept: {' '.join(unknown)}")
        n += len(r["flags"])
        print(f"  {'✗' if unknown else '✓'} {where}: {len(r['flags'])} flags checked "
              f"(command: floor {r['floor']}, {r['calls']} vllm serve call{'s' if r['calls'] != 1 else ''})")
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


def check(engine: str | None = None, compose: str | None = None) -> int:
    engines, live = vllm_engines(), live_composes()
    errs, totals, flags_checked = [], {m: 0 for m in MODES}, 0

    if compose:
        if not engine:
            raise Fail("--compose needs --engine")
        snap = load_snapshot(engine)
        if not snap or snap.get("mode", "snapshot") != "snapshot":
            raise Fail(f"{engine}: no flag snapshot to check {compose} against")
        e, n = check_compose(Path(compose), set(snap["flags"]) | set(snap["derived"]), f"{engine} ({snap['pin']})")
        for m in e:
            print(f"  ✗ {m}", file=sys.stderr)
        print(f"  {n} flags checked in {compose}")
        return 1 if e else 0

    files = {p.stem for p in SNAP_DIR.glob("*.json")}
    in_scope = {eid for eid in engines if live.get(eid)}
    if engine:
        if engine not in engines:
            raise Fail(f"{engine}: no vLLM-type engine profile with that id")
        files, in_scope = files & {engine}, in_scope & {engine}

    for eid in sorted(in_scope - files):
        errs.append(f"{eid}: {len(live[eid])} live compose(s) and no engine-flags/{eid}.json. Record it "
                    f"(engine_flags.py record {eid}) or add a launcher-delegated / excluded / pending-image file")

    for eid in sorted(files):
        snap = load_snapshot(eid)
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
                e, n = check_compose(ROOT / p, accepted, f"{eid} ({snap['pin']})")
                errs += e
                flags_checked += n
            continue
        if not snap.get("reason"):
            errs.append(f"engine-flags/{eid}.json: mode {mode} needs a `reason`")
        if mode == "launcher-delegated":
            launcher = snap.get("launcher") or ""
            if not launcher:
                errs.append(f"engine-flags/{eid}.json: launcher-delegated needs `launcher`")
            for p in paths:
                text = (ROOT / p).read_text(encoding="utf-8")
                if compose_services(_load_yaml(ROOT / p)):
                    errs.append(f"engine-flags/{eid}.json: stale: {p} calls `vllm serve` itself. Record a snapshot")
                elif launcher and launcher not in text:
                    errs.append(f"engine-flags/{eid}.json: stale: {p} no longer names launcher {launcher!r}")
            print(f"  ⊘ {eid}: launcher-delegated ({launcher}): {len(paths)} compose(s) not flag-checked")
        else:
            print(f"  ⊘ {eid}: {mode} ({snap.get('reason')}): {len(paths)} compose(s) UNCHECKED")

    print("  composes: " + " · ".join(f"{totals[m]} {m}" for m in MODES) + f"; {flags_checked} flags checked")
    if not engine and (totals["snapshot"] == 0 or flags_checked == 0):
        errs.append("checked zero composes: a green here would be meaningless")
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
    assert rows[0]["floor"] == 4 and rows[0]["calls"] == 1, rows[0]
    assert compose_services({"services": {"d": {"entrypoint": ["bash", "-c", "exec qwen38-serve \"$$@\"", "--"],
                                                "command": ["/m", "--x"]}}}) == []
    print("  ✓ selftest: help parse (hidden --no- aliases derived) and flag extraction (shell utilities, "
          "comments, echo and unexpanded arrays excluded)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--engine")
    c.add_argument("--compose")
    r = sub.add_parser("record")
    r.add_argument("engine")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            return check(a.engine, a.compose)
        if a.cmd == "record":
            return record(a.engine)
        return selftest()
    except Fail as e:
        print(f"engine_flags: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
