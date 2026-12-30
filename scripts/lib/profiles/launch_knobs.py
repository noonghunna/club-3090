#!/usr/bin/env python3
"""launch_knobs — the launch-knob catalogue and a static per-compose scan (#1465, phase 3a).

Two halves, both STDLIB-ONLY (no PyYAML: the launcher path runs on a bare python3,
#584; this module is imported by the launcher-facing registry emit and by the #1465
resolver, scripts/lib/launch_settings.py):

1. ``launch-knobs.json`` (next to this file) DESCRIBES each launch setting a user
   may persist: its value domain, which engines read it, how it depends on other
   settings, and why. Hand-written; ``load_catalogue`` checks its shape.

2. ``scan_compose`` answers "which catalogued knobs does THIS compose read?" by
   scanning the compose TEXT. The compose is the source of truth for consumption
   (issue #1465 gotcha 4: a value set for a slug that doesn't read it does nothing,
   silently), so consumption is derived, never declared.

What counts as "reads" (``KnobUse.consumed``) — the two ways docker can deliver a
host value into a container, and nothing else (#1465 gotcha 5):

  * the knob is declared under a service's ``environment:`` so its host value is
    forwarded — ``- NAME``, ``- NAME=${NAME...}``, ``NAME:`` or ``NAME: ${NAME...}``;
  * the knob is interpolated by compose — ``${NAME}``, ``${NAME:-x}``, ``$NAME`` …
    (an ODD run of ``$``) — anywhere outside that environment entry.

A container-side read (``$${NAME}`` / ``$$NAME``, an EVEN run of ``$``) is recorded
but does NOT count: it only sees the value if the knob is also declared under
``environment:``. A compose that reads ``$${NAME}`` without declaring it is a dead
setting, which ``KnobUse.dead_read`` reports.

Comments are ignored: whole-line ``#`` comments (YAML ones, and shell ones inside a
``|`` block, which are dead code either way) and trailing `` #`` comments outside
quotes. Many composes mention knobs in comments only; counting those would claim
knobs the slug never reads.

This scan is a static claim. ``scripts/tests/test-launch-knobs.sh`` checks every
claim against ``docker compose config`` — the knob set to a sentinel must show up in
the rendered environment/command/entrypoint, and an unclaimed knob's sentinel must
not — so a scan bug cannot go green on a dead setting.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOGUE_PATH = HERE / "launch-knobs.json"
SCHEMA_VERSION = 1

TYPES = ("enum", "bool", "int", "size_gb", "string")
STATUSES = ("first-batch", "candidate")
# Where a value outside the domain is caught, if anywhere:
#   boot    — the compose's own entrypoint (or JSON splice) refuses it: the container exits.
#   request — the container boots; the failure surfaces per request (e.g. a chat
#             template raise_exception), so a bad default breaks every request that
#             doesn't send its own value.
#   none    — nothing refuses it; the engine ignores or misreads it.
#   unverified — the compose passes it through unchecked and the repo records no
#             evidence of what the engine/template then does. Say so rather than guess.
ENFORCED = ("boot", "request", "none", "unverified")
CHECK_KINDS = ("shell", "json_line", "passthrough", "program")

# Implied full-match patterns for the numeric types (a variant's own `pattern`
# replaces them). These mirror the composes' shell `case` checks — see the
# catalogue's per-variant `source` for the exact line each was taken from.
_TYPE_PATTERN = {
    "int": r"[0-9]+",
    "size_gb": r"[0-9]+(?:\.[0-9]+)?",
}

_NAME_RX = r"[A-Za-z_][A-Za-z0-9_]*"

# Knobs read by a PROGRAM the compose mounts and runs, not by the compose text. The program
# reads them from its environment, so the compose text never says `$${NAME}`. A compose whose
# (comment-stripped) code runs `invoke` reads each listed knob there — it must also forward it
# (environment:), or the value never arrives — and the knob's compose default is the value
# after its argument on that same line (None = the knob has no default). Narrow on purpose:
# only the exact invocation counts. `file` is the program's repo source (the guard checks it
# names each knob). Add a row only for a program the composes really mount and run.
MOUNTED_READERS = (
    {
        "invoke": "python3 /etc/club3090/effort_budget.py shell-env",
        "file": "scripts/lib/effort_budget.py",
        "knobs": {
            "THINKING_BUDGET_LOW": "--low",
            "THINKING_BUDGET_MEDIUM": "--medium",
            "THINKING_BUDGET_HIGH": "--high",
            "THINKING_BUDGET_XHIGH": "--xhigh",
            "THINKING_BUDGETS": None,
        },
        # read only on a line that passes the flag: the optional rung exists only where the compose declares it
        "only_with_arg": ("THINKING_BUDGET_HIGH",),
    },
    {
        # the Strata composes' entrypoint (#1695 follow-up): it runs strata_config.py, which
        # writes these into Strata's run config at every boot and refuses a bad value (exit 1)
        "invoke": '"/opt/club3090/strata-entrypoint.sh"',
        "unless": ('"inkling-2-mini"', '"qwen4-35b-a3b"', '"nemochonk"', '"glimmer"', '"hy4-flash"'),   # those families' invocations (below) read CONTEXT (and effort) only
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "SPEC_N": None,
            "ROPE_SCALING": None,
            "ROPE_SCALE": None,
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to setup
        },
    },
    {
        # the same entrypoint for Inkling-2-Mini (strata-inkling): its compose forwards none of the Flash-Next
        # settings above (Strata fixes Inkling's effort; --spec and the rope flags are Flash-Next engine flags)
        "invoke": '"/opt/club3090/strata-entrypoint.sh", "inkling-2-mini"',
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to setup
        },
    },
    {
        # the same entrypoint for Qwen4-35B-A3B (strata-q4-lite / the Strata engine at its geometry): its composes forward
        # none of the Flash-Next settings above (Strata keeps Qwen4's effort, draft window and rope in keys or arguments of
        # its own, so strata_config.py refuses them for this family)
        "invoke": '"/opt/club3090/strata-entrypoint.sh", "qwen4-35b-a3b"',
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to setup
        },
    },
    {
        # the same entrypoint for NemoChonk-Nano-95B-A7B (strata-nemochonk): its compose forwards the effort and
        # context settings, but not the Flash-Next draft window or rope flags (strata_config.py refuses them for
        # this family; the DMTP5 drafter shard has no depth flag and the pack's context scaling is setup's)
        "invoke": '"/opt/club3090/strata-entrypoint.sh", "nemochonk"',
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to setup
        },
    },
    {
        # the same entrypoint for Meta Muse-Glimmer 1.5 30B (strata-glimmer): its compose forwards the effort and
        # context settings, but not the Flash-Next draft window or rope flags (strata_config.py refuses them for
        # this family; the DFlash-2 drafter has no depth option and the model is trained to 1048576 tokens)
        "invoke": '"/opt/club3090/strata-entrypoint.sh", "glimmer"',
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to setup
        },
    },
    {
        # the same entrypoint for Hy4.1-Flash (strata-hy4): its compose forwards the context only. Strata writes this
        # model's run config anew at every start, so strata_config.py refuses the settings that would go into it
        "invoke": '"/opt/club3090/strata-entrypoint.sh", "hy4-flash"',
        "file": "models/qwen3.8-flash-next/strata/launcher/strata_config.py",
        "knobs": {
            "CONTEXT": None,          # checked here; Strata's own entrypoint hands it to its launcher
        },
    },
    {
        # the Project Maya composes' entrypoint: maya_prepare.py writes these into maya.json at every boot
        # through maya_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/maya-entrypoint.sh"',
        "file": "models/glm-5.3-flash/strata-maya/launcher/maya_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; maya_prepare.py writes it into maya.json's --max-context
        },
    },
    {
        # the DeepSeek-V4.1-Flash Project Maya composes' entrypoint (maya-ds4): ds4_prepare.py writes these into
        # maya-ds4.json at every boot through ds4_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/ds4-entrypoint.sh"',
        "file": "models/deepseek-v4.1-flash-1017/strata-maya/launcher/ds4_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; ds4_prepare.py writes it into maya-ds4.json's --max-context
        },
    },
    {
        # the DeepSeek-V4.1-Flash-1214 Project Maya composes' entrypoint (maya-ds4): ds1214_prepare.py writes these into
        # maya-ds4.json at every boot through ds1214_settings.py, which refuses a bad value (exit 1, before the SHA-256
        # check)
        "invoke": '"/opt/club3090/ds1214-entrypoint.sh"',
        "file": "models/deepseek-v4.1-flash-1214/strata-maya/launcher/ds1214_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; ds1214_prepare.py writes it into maya-ds4.json's --max-context
        },
    },
    {
        # the MiniMax-M3.1-Flash Project Maya composes' entrypoint (maya-mm3): mm3_prepare.py writes these into
        # maya-mm3.json at every boot through mm3_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/mm3-entrypoint.sh"',
        "file": "models/minimax-m3.1-flash/strata-maya/launcher/mm3_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; mm3_prepare.py writes it into maya-mm3.json's --max-context
        },
    },
    {
        # the Hy4-Flash Project Maya composes' entrypoint (maya-hy4): hy4_prepare.py writes these into maya-hy4.json at
        # every boot through hy4_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/hy4-entrypoint.sh"',
        "file": "models/hy4-flash/strata-maya/launcher/hy4_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; hy4_prepare.py writes it into maya-hy4.json's --max-context
        },
    },
    {
        # the Hy4.1-Flash Project Maya composes' entrypoint (maya-hy4): hy41_prepare.py writes these into maya-hy4.json at
        # every boot through hy41_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/hy41-entrypoint.sh"',
        "file": "models/hy4.1-flash/strata-maya/launcher/hy41_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; hy41_prepare.py writes it into maya-hy4.json's --max-context
        },
    },
    {
        # the Inkling-2-Mini Project Maya compose's entrypoint (maya-ik2): ik2_prepare.py writes these into maya-ik2.json at
        # every boot through ik2_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/ik2-entrypoint.sh"',
        "file": "models/inkling-2-mini/strata-maya/launcher/ik2_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "CONTEXT": None,          # checked here; ik2_prepare.py writes it into maya-ik2.json's --max-context
        },
    },
    {
        # the Qwen4-35B-A3B Project Maya compose's entrypoint (maya-qwen4moe): q4_prepare.py writes these into
        # maya-qwen4.json at every boot through q4_settings.py, which refuses a bad value (exit 1, before the SHA-256 check)
        "invoke": '"/opt/club3090/q4-entrypoint.sh"',
        "file": "models/qwen4-35b-a3b/strata-maya/launcher/q4_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; q4_prepare.py writes it into maya-qwen4.json's --max-context
        },
    },
    {
        # the NemoChonk-Nano-95B-A7B Project Maya composes' entrypoint (maya-nemochonk): nc_prepare.py writes these
        # into maya-nemochonk.json at every boot through nc_settings.py, which refuses a bad value (exit 1, before the
        # SHA-256 check)
        "invoke": '"/opt/club3090/nc-entrypoint.sh"',
        "file": "models/nemochonk-nano-95b-a7b/strata-maya/launcher/nc_settings.py",
        "knobs": {
            "REASONING_EFFORT": None,
            "ENABLE_THINKING": None,
            "CONTEXT": None,          # checked here; nc_prepare.py writes it into maya-nemochonk.json's --max-context
        },
    },
    {
        # the bucko-vllm composes' own default-thinking-budget patch (patches.yml
        # bucko-default-thinking-budget): reads the floor the compose declares
        "invoke": "python3 /etc/club3090/thinking-budget/apply.py",
        "file": "models/qwen3.8-flash-next/bucko-vllm/patches/default-thinking-budget/apply.py",
        "knobs": {
            "CLUB3090_DEFAULT_THINKING_TOKEN_BUDGET": None,
        },
    },
)


class CatalogueError(ValueError):
    """The catalogue file is malformed. The message names the knob and the field."""


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

def load_catalogue(path: Path | str | None = None) -> dict:
    """Load and shape-check the catalogue. Raises CatalogueError on any problem."""
    p = Path(path) if path else CATALOGUE_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CatalogueError(f"{p}: cannot read: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogueError(f"{p}: not valid JSON: {exc}") from exc
    errors = catalogue_errors(data)
    if errors:
        raise CatalogueError(f"{p}: " + "; ".join(errors))
    return data


def knob_names(catalogue: dict) -> list[str]:
    return sorted(catalogue["knobs"])


def _source_errors(where: str, src) -> list[str]:
    if not isinstance(src, dict) or not isinstance(src.get("file"), str) or not src.get("file"):
        return [f"{where}: source must be an object with a non-empty 'file'"]
    if not isinstance(src.get("what"), str) or not src["what"].strip():
        return [f"{where}: source needs a 'what' saying what that file does"]
    return []


def catalogue_errors(data) -> list[str]:
    """Every shape problem in the catalogue (empty list == valid).

    The schema is documented in launch-knobs.md; this is its enforcement.
    """
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["top level must be a JSON object"]
    if data.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    knobs = data.get("knobs")
    if not isinstance(knobs, dict) or not knobs:
        return errs + ["'knobs' must be a non-empty object"]
    for name, k in knobs.items():
        w = f"knobs.{name}"
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            errs.append(f"{w}: env name must be UPPER_SNAKE")
        if not isinstance(k, dict):
            errs.append(f"{w}: must be an object")
            continue
        for fld in ("description", "unset"):
            if not isinstance(k.get(fld), str) or not k[fld].strip():
                errs.append(f"{w}.{fld}: required non-empty string")
        if isinstance(k.get("description"), str) and "\n" in k["description"]:
            errs.append(f"{w}.description: must be one line")
        if k.get("type") not in TYPES:
            errs.append(f"{w}.type: must be one of {TYPES}")
        if k.get("status") not in STATUSES:
            errs.append(f"{w}.status: must be one of {STATUSES}")
        engines = k.get("engines")
        if not isinstance(engines, list) or not engines or not all(isinstance(e, str) for e in engines):
            errs.append(f"{w}.engines: required non-empty list of engine kinds")
        variants = k.get("variants")
        if not isinstance(variants, list) or not variants:
            errs.append(f"{w}.variants: required non-empty list")
            variants = []
        for i, v in enumerate(variants):
            errs += _variant_errors(f"{w}.variants[{i}]", k, v)
        for i, r in enumerate(k.get("requires", []) or []):
            rw = f"{w}.requires[{i}]"
            if not isinstance(r, dict):
                errs.append(f"{rw}: must be an object")
                continue
            if r.get("knob") not in knobs:
                errs.append(f"{rw}.knob: {r.get('knob')!r} is not a catalogued knob")
            if not (r.get("when") == "set" or isinstance(r.get("when"), dict) and "equals" in r["when"]):
                errs.append(f"{rw}.when: must be \"set\" or {{\"equals\": <value>}}")
            if not (r.get("then") == "set" or isinstance(r.get("then"), dict) and "equals" in r["then"]):
                errs.append(f"{rw}.then: must be \"set\" or {{\"equals\": <value>}}")
            if "match" in r:
                if not isinstance(r["match"], dict):
                    errs.append(f"{rw}.match: must be an object (omit it to apply to every reader)")
                else:
                    errs += _match_errors(f"{rw}.match", r["match"])
            errs += _source_errors(rw, r.get("source"))
        for i, c in enumerate(k.get("caveats", []) or []):
            cw = f"{w}.caveats[{i}]"
            if not isinstance(c, dict) or not isinstance(c.get("text"), str) or not c["text"].strip():
                errs.append(f"{cw}: must be an object with a non-empty 'text'")
                continue
            errs += _source_errors(cw, c.get("source"))
        for i, it in enumerate(k.get("interacts", []) or []):
            iw = f"{w}.interacts[{i}]"
            if not isinstance(it, dict) or not isinstance(it.get("knob"), str) or not isinstance(it.get("effect"), str):
                errs.append(f"{iw}: must be an object with 'knob' and 'effect'")
                continue
            errs += _source_errors(iw, it.get("source"))
    return errs


def _match_errors(w: str, m: dict) -> list[str]:
    """Shape of a `match` object, shared by variants and `requires` rules."""
    errs: list[str] = []
    for key in ("engine", "model"):
        if key in m and (not isinstance(m[key], list) or not m[key]):
            errs.append(f"{w}.{key}: must be a non-empty list")
    if "compose_contains" in m and not isinstance(m["compose_contains"], str):
        errs.append(f"{w}.compose_contains: must be a string")
    extra = set(m) - {"engine", "model", "compose_contains"}
    if extra:
        errs.append(f"{w}: unknown keys {sorted(extra)}")
    return errs


def _variant_errors(w: str, knob: dict, v) -> list[str]:
    errs: list[str] = []
    if not isinstance(v, dict):
        return [f"{w}: must be an object"]
    m = v.get("match")
    if not isinstance(m, dict):
        errs.append(f"{w}.match: required object ({{}} matches every consumer)")
    else:
        errs += _match_errors(f"{w}.match", m)
    if v.get("enforced") not in ENFORCED:
        errs.append(f"{w}.enforced: must be one of {ENFORCED}")
    t = knob.get("type")
    vals = v.get("values")
    if t in ("enum", "bool"):
        if not isinstance(vals, list) or not vals or not all(isinstance(x, str) for x in vals):
            errs.append(f"{w}.values: an {t} knob needs a non-empty list of accepted strings")
        if t == "bool":
            sp = v.get("spelling")
            if not (isinstance(sp, dict) and set(sp) == {"on", "off"}
                    and isinstance(vals, list) and sp["on"] in vals and sp["off"] in vals):
                errs.append(f"{w}.spelling: a bool knob needs {{\"on\": v, \"off\": v}} drawn from values")
    elif vals is not None:
        errs.append(f"{w}.values: only enum/bool knobs take a values list")
    if "pattern" in v:
        try:
            re.compile(v["pattern"])
        except (re.error, TypeError) as exc:
            errs.append(f"{w}.pattern: not a valid regex: {exc}")
    if "pattern_text" in v and not ("pattern" in v and isinstance(v["pattern_text"], str) and v["pattern_text"].strip()):
        errs.append(f"{w}.pattern_text: the pattern in words, so it needs a pattern and some text")
    for b in ("min", "max", "above"):
        if b in v and (isinstance(v[b], bool) or not isinstance(v[b], (int, float))):
            errs.append(f"{w}.{b}: must be a number")
    if any(b in v for b in ("min", "max", "above")) and t not in ("int", "size_gb"):
        errs.append(f"{w}: min/max/above only apply to int and size_gb knobs")
    ecc = v.get("every_consumer_contains", [])
    if not isinstance(ecc, list) or not all(isinstance(x, str) and x for x in ecc):
        errs.append(f"{w}.every_consumer_contains: must be a list of literal strings")
    aliases = v.get("aliases", {})
    if not isinstance(aliases, dict) or not all(isinstance(a, str) and isinstance(c, str) for a, c in aliases.items()):
        errs.append(f"{w}.aliases: must map accepted alias -> canonical value")
    elif isinstance(vals, list):
        for a, c in aliases.items():
            if a not in vals or c not in vals:
                errs.append(f"{w}.aliases: {a!r} -> {c!r} must both be in values")
    if "default" in v and not (v["default"] is None or isinstance(v["default"], str)):
        errs.append(f"{w}.default: must be a string, null (unset), or omitted (varies per compose)")
    errs += _source_errors(w, v.get("source"))
    for ev in v.get("evidence", []) or []:
        if not (isinstance(ev, dict) and isinstance(ev.get("file"), str) and isinstance(ev.get("contains"), str)):
            errs.append(f"{w}.evidence: entries need 'file' and 'contains'")
    checks = v.get("checks")
    if not isinstance(checks, list) or not checks:
        errs.append(f"{w}.checks: required non-empty list — how the guard proves this domain "
                    "against at least one real compose")
        return errs
    for ci, chk in enumerate(checks):
        cw = f"{w}.checks[{ci}]"
        if not isinstance(chk, dict):
            errs.append(f"{cw}: must be an object")
            continue
        if chk.get("kind") not in CHECK_KINDS:
            errs.append(f"{cw}.kind: must be one of {CHECK_KINDS}")
        if not isinstance(chk.get("compose"), str) or not chk["compose"].endswith(".yml"):
            errs.append(f"{cw}.compose: must name a real compose (.yml) path")
        if chk.get("kind") == "shell":
            for fld in ("from", "to"):
                if not isinstance(chk.get(fld), str):
                    errs.append(f"{cw}.{fld}: a shell check needs '{fld}' (line regex)")
            if "to_plus" in chk and not isinstance(chk["to_plus"], int):
                errs.append(f"{cw}.to_plus: must be an integer")
        if "mounts" in chk and not (chk.get("kind") == "shell" and isinstance(chk["mounts"], dict) and chk["mounts"]
                                    and all(isinstance(c, str) and c.startswith("/") and isinstance(h, str) and h
                                            for c, h in chk["mounts"].items())):
            errs.append(f"{cw}.mounts: a shell check's map of absolute container path -> repo-relative file")
        if chk.get("kind") == "program":
            if not isinstance(chk.get("program"), str) or not chk["program"].endswith(".py"):
                errs.append(f"{cw}.program: a program check needs 'program' (the repo-relative .py the compose mounts)")
            if not (isinstance(chk.get("args"), list) and all(isinstance(a, str) for a in chk["args"])):
                errs.append(f"{cw}.args: a program check needs 'args' (a list of strings)")
        if chk.get("kind") in ("json_line", "passthrough") and not isinstance(chk.get("line"), str):
            errs.append(f"{cw}.line: a {chk.get('kind')} check needs 'line' (line regex)")
        if "env" in chk and not (isinstance(chk["env"], dict)
                                 and all(isinstance(x, str) for x in chk["env"].values())):
            errs.append(f"{cw}.env: must map NAME -> string")
        for lst in ("accept", "reject", "stricter"):
            probes = chk.get(lst)
            if probes is None and lst == "stricter":
                continue
            if not isinstance(probes, list) or (lst != "stricter" and not probes):
                errs.append(f"{cw}.{lst}: required non-empty list of probes")
                continue
            for p in probes:
                if not (isinstance(p, str) or isinstance(p, dict)
                        and all(isinstance(x, str) for x in p.values())):
                    errs.append(f"{cw}.{lst}: probe {p!r} must be a value or a NAME -> value map")
        if chk.get("stricter") and v.get("enforced") != "boot":
            errs.append(f"{cw}.stricter: only meaningful when enforced=boot (otherwise use reject)")
    return errs


# ---------------------------------------------------------------------------
# Values: validation against a variant, dependency rules
# ---------------------------------------------------------------------------

def variant_for(knob: dict, engine_kind: str, model: str, compose_text: str = "") -> list[dict]:
    """The variants whose `match` covers (engine_kind, model, compose). A well-formed
    catalogue yields exactly one for every consuming slug; the guard enforces that.
    The engine KIND must come from scripts/lib/engine-kind.sh — never classify here."""
    return [v for v in knob["variants"] if match_covers(v["match"], engine_kind, model, compose_text)]


def match_covers(m: dict, engine_kind: str, model: str, compose_text: str = "") -> bool:
    """Whether a `match` object (variant or `requires` rule) covers this reader."""
    if "engine" in m and engine_kind not in m["engine"]:
        return False
    if "model" in m and model not in m["model"]:
        return False
    if "compose_contains" in m and m["compose_contains"] not in compose_text:
        return False
    return True


def value_error(knob: dict, variant: dict, value: str) -> str | None:
    """None when `value` is in the variant's domain, else the reason it is not.

    An empty string is never a value: "not set" is expressed by leaving the knob
    unset (the compose default then applies), never by setting it to ""."""
    if not isinstance(value, str):
        return f"value must be a string, got {type(value).__name__}"
    if value == "":
        return "empty — unset the knob instead of setting it to the empty string"
    t = knob["type"]
    vals = variant.get("values")
    pat = variant.get("pattern") or _TYPE_PATTERN.get(t)
    in_vals = isinstance(vals, list) and value in vals
    in_pat = bool(pat) and re.fullmatch(pat, value) is not None
    if not (in_vals or in_pat):
        return f"{value!r} is not one of: {_values_text(knob, variant)}"
    if in_pat and not in_vals and any(b in variant for b in ("min", "max", "above")):
        num = float(value)
        if "above" in variant and not num > variant["above"]:
            return f"{value} must be greater than {variant['above']:g}"
        if "min" in variant and num < variant["min"]:
            return f"{value} is below the minimum {variant['min']:g}"
        if "max" in variant and num > variant["max"]:
            return f"{value} is above the maximum {variant['max']:g}"
    return None


def _values_text(knob: dict, variant: dict) -> str:
    """The accepted spellings, as value_error names them: the listed values, the
    variant's own pattern (its `pattern_text`, else /pattern/), or the numeric type in words."""
    vals = variant.get("values")
    pat = variant.get("pattern") or _TYPE_PATTERN.get(knob["type"])
    allowed = " | ".join(vals) if vals else ""
    if pat and variant.get("pattern"):
        allowed = (allowed + " | " if allowed else "") + variant.get("pattern_text", f"/{pat}/")
    elif pat:
        allowed = allowed or ("a whole number" if knob["type"] == "int" else "a number of GiB, e.g. 64 or 0.5")
    return allowed


def domain_text(knob: dict, variant: dict | None) -> str | None:
    """A variant's whole domain in words, for display (c3's launch-settings form,
    the resolver's JSON): the spellings value_error accepts, its aliases and its
    numeric bounds. None without a single variant. Display only — value_error is
    the check."""
    if variant is None:
        return None
    text = _values_text(knob, variant)
    aliases = variant.get("aliases") or {}
    if aliases:
        text += " (" + ", ".join(f"{a} = {c}" for a, c in aliases.items()) + ")"
    bounds = [f"{word} {variant[b]:g}" for b, word in (("above", "greater than"), ("min", "at least"),
                                                          ("max", "at most")) if b in variant]
    return text + (f"; {', '.join(bounds)}" if bounds else "")


def _cond_holds(cond, value: str | None) -> bool:
    if cond == "set":
        return value not in (None, "")
    return value == cond["equals"]


def broken_requires(catalogue: dict, values: dict[str, str | None], engine_kind: str | None = None,
                    model: str = "", compose_text: str = "") -> list[tuple[str, dict]]:
    """(knob, rule) for every `requires` rule the effective values break (None/"" = unset).
    The resolver (scripts/lib/launch_settings.py) uses the pair to say where each
    side's value came from; dependency_errors() words the same list.

    A rule with a `match` applies only to the readers it covers (e.g. KV_OFFLOAD_DISK=1
    needs KV_OFFLOAD_GB on vLLM and SGLang, whose disk tier stages through that RAM tier,
    but not on QEngine, whose RAM archive is its own). Without a slug to match against
    (engine_kind None) every rule applies: unknown context is checked, never skipped."""
    out = []
    for name, k in catalogue["knobs"].items():
        for r in k.get("requires", []) or []:
            if "match" in r and engine_kind is not None and not match_covers(r["match"], engine_kind, model, compose_text):
                continue
            if _cond_holds(r["when"], values.get(name)) and not _cond_holds(r["then"], values.get(r["knob"])):
                out.append((name, r))
    return out


def requirement_text(name: str, rule: dict, values: dict[str, str | None]) -> str:
    want = " set" if rule["then"] == "set" else f"={rule['then']['equals']}"
    return f"{name}={values.get(name)} needs {rule['knob']}{want}: {rule.get('why', '')}".rstrip(": ")


def dependency_errors(catalogue: dict, values: dict[str, str | None], engine_kind: str | None = None,
                      model: str = "", compose_text: str = "") -> list[str]:
    """Broken `requires` rules for a set of effective knob values (None/"" = unset), for one
    reader when engine_kind is given (see broken_requires)."""
    return [requirement_text(name, r, values)
            for name, r in broken_requires(catalogue, values, engine_kind, model, compose_text)]


# ---------------------------------------------------------------------------
# Static compose scan
# ---------------------------------------------------------------------------

@dataclass
class KnobUse:
    name: str
    # One entry per environment: declaration of NAME, as (line_no, form).
    #   bare           - NAME  /  NAME:        host value forwarded when set, absent otherwise
    #   interp         - NAME=${NAME}          forwarded; unset -> compose warns, sets ""
    #   empty-default  - NAME=${NAME:-}        forwarded; unset -> EMPTY STRING, not absent
    #   default        - NAME=${NAME:-x}       forwarded; unset -> x
    #   pinned         - NAME=<no ${NAME}>     a constant: the host value never arrives
    env: list[tuple[int, str]] = field(default_factory=list)
    interp: list[int] = field(default_factory=list)   # compose-side ${NAME...} outside its own env entry
    shell: list[int] = field(default_factory=list)    # container-side $${NAME...} / $$NAME
    assigned: list[int] = field(default_factory=list)  # the container script assigns NAME itself
    mounted: list[int] = field(default_factory=list)   # lines running a MOUNTED_READERS program that reads NAME
    defaults: list[str] = field(default_factory=list)  # the `:-x` / `-x` defaults it is read with

    @property
    def forwarded(self) -> bool:
        return any(form != "pinned" for _, form in self.env)

    @property
    def consumed(self) -> bool:
        """The host value can reach the container (the emit's `knobs` field)."""
        return self.forwarded or bool(self.interp)

    @property
    def dead_read(self) -> bool:
        """The container reads $${NAME} (or runs a mounted program that reads it) but the
        compose never forwards it."""
        return (bool(self.shell) or bool(self.mounted)) and not self.forwarded and not self.assigned

    @property
    def dead_env(self) -> bool:
        """Forwarded into the container but nothing in the compose reads it."""
        return self.forwarded and not self.shell and not self.interp and not self.mounted

    def env_forms(self) -> list[str]:
        return [form for _, form in self.env]

    def compose_default(self) -> str | None:
        """The default the compose falls back to when the knob is unset.

        Collected from every `${NAME:-x}` / `$${NAME:-x}` read EXCEPT the
        `NAME=${NAME:-}` forwarding entry (an empty passthrough is read back with
        the script's own `:-x`, so the script's default is the effective one).
        The MOST COMMON default wins — a status message such as
        `echo "cap $${KV_OFFLOAD_DISK_GB:-none} GiB"` carries a display default that
        is not the effective one; `default_outliers()` lists those. "" means
        "unset = off/none"; None means no read has a default, or a tie.
        """
        if not self.defaults:
            return None
        counts: dict[str, int] = {}
        for d in self.defaults:
            counts[d] = counts.get(d, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return None
        return ranked[0][0]

    def default_outliers(self) -> list[str]:
        best = self.compose_default()
        return sorted({d for d in self.defaults if d != best})


def strip_comment(line: str) -> str:
    """The line with its comment removed ("" for a whole-line comment).

    A `#` starts a comment when it is the first non-blank character, or when it
    follows whitespace outside single/double quotes (YAML and shell agree on that
    much). Quote state is per line — a comment inside an unbalanced quote is kept,
    which can only ADD a claim, and the delivery check catches a false claim."""
    s = line.lstrip()
    if s.startswith("#"):
        return ""
    in_s = in_d = False
    prev = " "
    i = 0
    while i < len(line):
        ch = line[i]
        if in_d and ch == "\\":
            prev = ch
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d and prev in " \t":
            return line[:i].rstrip()
        prev = ch
        i += 1
    return line


_ENV_KEY_RX = re.compile(r"^(\s*)environment:\s*$")
# environment: written as a flow collection, or pulled in through a YAML alias or
# merge key — the text scan cannot see those entries, so it refuses rather than
# silently under-claiming. No shipped compose uses them.
_ENV_FLOW_RX = re.compile(r"^\s*environment:\s*[\[{*&]")
_MERGE_RX = re.compile(r"^\s*<<\s*:")
_LIST_ITEM_RX = re.compile(r"^\s*-\s+(['\"]?)(" + _NAME_RX + r")(?:=(.*?))?\1\s*$")
_MAP_ITEM_RX = re.compile(r"^\s*(['\"]?)(" + _NAME_RX + r")\1\s*:\s*(.*?)\s*$")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _env_value_form(name: str, value: str | None) -> str:
    if value is None:
        return "bare"
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    if v in ("null", "~"):          # map form `NAME: null` forwards like `NAME:`
        return "bare"
    if v == "":                     # `- NAME=` / `NAME: ""`: a constant empty string
        return "pinned"
    if re.fullmatch(r"\$\{" + re.escape(name) + r"\}", v):
        return "interp"
    own = re.fullmatch(r"\$\{" + re.escape(name) + r"(:?-)(.*)\}", v, re.S)
    if own:
        return "empty-default" if own.group(2) == "" else "default"
    # NAME=<something that interpolates NAME among other text> still forwards it.
    if _interp_refs(name, v):
        return "default"
    return "pinned"


def _dollar_refs(name: str, text: str) -> list[tuple[int, str | None]]:
    """(dollar-run length, default-or-None) for every `$..{NAME` / `$..NAME` in text."""
    out = []
    rx = re.compile(r"(\$+)(\{)?" + re.escape(name) + r"(?![A-Za-z0-9_])")
    for m in rx.finditer(text):
        run, braced = len(m.group(1)), bool(m.group(2))
        default = None
        if braced:
            rest = text[m.end():]
            dm = re.match(r"(:?-)", rest)
            if dm:
                default = _balanced_default(rest[len(dm.group(1)):])
        out.append((run, default))
    return out


def _balanced_default(rest: str) -> str | None:
    """The default text of `${NAME:-<this>}` up to its matching `}` ($$ -> $)."""
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return rest[:i].replace("$$", "$")
            depth -= 1
    return None


def _interp_refs(name: str, text: str) -> list[str | None]:
    return [d for run, d in _dollar_refs(name, text) if run % 2 == 1]


def scan_compose_text(text: str, names) -> dict[str, KnobUse]:
    """Per catalogued name, how this compose text uses it (see KnobUse)."""
    names = list(names)
    uses = {n: KnobUse(n) for n in names}
    lines = text.splitlines()
    code = [strip_comment(ln) for ln in lines]

    # 1. environment: blocks. Record each entry's line so step 2 can skip a knob's
    #    OWN forwarding entry (its ${NAME:-} is the forwarding, not a second read).
    own_entry: dict[int, str] = {}      # line index -> the knob name it declares
    i = 0
    while i < len(code):
        ln = code[i]
        if _ENV_FLOW_RX.match(ln):
            raise ValueError(f"line {i + 1}: environment: as a flow collection or YAML alias is not "
                             "supported by this scan; use a block list (- NAME) like every shipped compose")
        m = _ENV_KEY_RX.match(ln)
        if not m:
            i += 1
            continue
        base = len(m.group(1))
        j = i + 1
        while j < len(code):
            item = code[j]
            if not item.strip():
                j += 1
                continue
            # A block sequence may sit at the key's own indent (`environment:` /
            # `- NAME` aligned) — still part of the block; anything else ends it.
            if _indent(item) < base or (_indent(item) == base and not item.lstrip().startswith("- ")):
                break
            if _MERGE_RX.match(item):
                raise ValueError(f"line {j + 1}: a YAML merge key (<<:) inside environment: is not "
                                 "supported by this scan; list the entries in the service")
            lm = _LIST_ITEM_RX.match(item)
            mm = None if lm else _MAP_ITEM_RX.match(item)
            if lm:
                nm, val = lm.group(2), lm.group(3)
            elif mm:
                nm, val = mm.group(2), (mm.group(3) or None)
            else:
                j += 1
                continue
            if nm in uses:
                form = _env_value_form(nm, val)
                uses[nm].env.append((j + 1, form))
                own_entry[j] = nm
                if form == "default":
                    d = _interp_refs(nm, val or "")
                    uses[nm].defaults += [x for x in d if x is not None]
            j += 1
        i = j

    # 2. every other reference, line by line (comment-stripped).
    for idx, ln in enumerate(code):
        if not ln.strip():
            continue
        for nm in names:
            if nm not in ln:
                continue
            u = uses[nm]
            for run, default in _dollar_refs(nm, ln):
                if run % 2 == 1:
                    if own_entry.get(idx) == nm:
                        continue            # its own forwarding entry, counted in step 1
                    u.interp.append(idx + 1)
                else:
                    u.shell.append(idx + 1)
                if default is not None:
                    u.defaults.append(default)
            # `NAME=...` as a shell assignment at a statement start — not the env entry
            # `- NAME=`, and not text inside quotes (`echo "...; SPEC_N=0 disables"`).
            if own_entry.get(idx) != nm and not re.match(r"^\s*-\s", ln) and re.search(
                r"(?:^|;|&&|\|\||\bthen|\bdo|\belse)\s*(?:export\s+|local\s+|readonly\s+)?"
                + re.escape(nm) + r"=", _QUOTED_RX.sub('""', ln)
            ):
                u.assigned.append(idx + 1)

    # 3. programs the compose mounts and runs that read knobs from their environment.
    for reader in MOUNTED_READERS:
        for idx, ln in enumerate(code):
            unless = reader.get("unless") or ()
            if isinstance(unless, str):
                unless = (unless,)
            if reader["invoke"] not in ln or any(u in ln for u in unless):
                continue
            for nm, arg in reader["knobs"].items():
                if nm not in uses:
                    continue
                if nm in reader.get("only_with_arg", ()) and not re.search(re.escape(arg) + r"\s", ln):
                    continue
                uses[nm].mounted.append(idx + 1)
                m = re.search(re.escape(arg) + r"""\s+(["']?)([^\s"'$]+)\1(?=\s|\)|$)""", ln) if arg else None
                if m:
                    uses[nm].defaults.append(m.group(2))
                elif arg is None:
                    # A switch with no argument on the line (THINKING_BUDGETS): unset is its
                    # default — "" in compose_default()'s terms, shown as "(unset)".
                    uses[nm].defaults.append("")
    return uses


_QUOTED_RX = re.compile(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'')


def scan_compose(path: Path | str, names) -> dict[str, KnobUse]:
    return scan_compose_text(Path(path).read_text(encoding="utf-8"), names)


def consumed_knobs(path: Path | str, names) -> list[str]:
    """Sorted catalogued knobs whose host value this compose can deliver."""
    return sorted(n for n, u in scan_compose(path, names).items() if u.consumed)


class SlugKnobs:
    """Per-compose cache for the registry emit: compose_path -> consumed knobs."""

    def __init__(self, root: Path | str, catalogue: dict | None = None):
        self.root = Path(root)
        self.names = knob_names(catalogue or load_catalogue())
        self._cache: dict[str, list[str] | None] = {}

    def for_compose(self, compose_path: str) -> list[str] | None:
        """None when the compose cannot be read or scanned (unknown != none)."""
        if compose_path not in self._cache:
            try:
                self._cache[compose_path] = consumed_knobs(self.root / compose_path, self.names)
            except (OSError, ValueError) as exc:
                print(f"[launch-knobs] WARN: {compose_path}: {exc}", file=sys.stderr)
                self._cache[compose_path] = None
        return self._cache[compose_path]


def _main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Launch-knob catalogue: check it, or scan a compose.")
    ap.add_argument("--check", action="store_true", help="validate launch-knobs.json and exit")
    ap.add_argument("--catalogue", help="catalogue path (default: the one next to this file)")
    ap.add_argument("compose", nargs="*", help="compose file(s) to scan")
    a = ap.parse_args(argv)
    try:
        cat = load_catalogue(a.catalogue)
    except CatalogueError as exc:
        print(f"[launch-knobs] {exc}", file=sys.stderr)
        return 1
    if a.check and not a.compose:
        print(f"[launch-knobs] ok: {len(cat['knobs'])} knobs")
        return 0
    rc = 0
    for c in a.compose:
        try:
            uses = scan_compose(c, knob_names(cat))
        except (OSError, ValueError) as exc:
            print(f"{c}: {exc}", file=sys.stderr)
            rc = 1
            continue
        for n, u in sorted(uses.items()):
            if not (u.env or u.interp or u.shell or u.mounted):
                continue
            flags = [f for f, on in (("consumed", u.consumed), ("DEAD-READ", u.dead_read),
                                     ("dead-env", u.dead_env)) if on]
            print(f"{c}\t{n}\tenv={','.join(u.env_forms()) or '-'}\tinterp={len(u.interp)}"
                  f"\tshell={len(u.shell)}\tmounted={len(u.mounted)}\tdefault={u.compose_default()!r}\t{' '.join(flags)}")
    return rc


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    raise SystemExit(_main(sys.argv[1:]))
