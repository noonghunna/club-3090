#!/usr/bin/env bash
# c3-test-tier: catalog
# Gate: patches.yml entries say whether they are still in use, and diagnose's overlay hints point at
# folders that exist.
#
#   1. Dead entry: no `deprecated_on`, but every slug in its (non-empty) load_bearing_when is
#      deprecated in registry.yaml -> FAIL. Set deprecated_on + deprecation_reason. An empty
#      load_bearing_when (a diagnostic, a template with no compose) is not dead: Python's
#      all([]) == True would flag it, so it is skipped on purpose.
#   2. Wrongly retired: `deprecated_on` set while a live slug still lists it -> FAIL.
#      check-patches-on-image.py skips deprecated_on entries, so such a patch would go unchecked
#      on every pin bump.
#   3. A slug in load_bearing_when that registry.yaml doesn't know -> FAIL (never "not deprecated").
#   4. OVERLAY_PATH_HINTS (scripts/lib/profiles/diagnose_profile_cli.py): read by importing the
#      module, never by grepping it, and every path must exist on disk.
#
# Controls (run every time, below the real check): a temp registry.yaml with the only slug of a live
# patch flipped to deprecated must name that patch; qwen-qwen3coder-tool-parser-deferred-commit
# (load_bearing_when: []) must NOT be flagged; a temp patches.yml with deprecated_on planted on a
# live patch must name it; a hint dict with one planted missing path must name the path, and the
# real dict must have more than 0 paths.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

python3 - "$ROOT_DIR" "$TMP" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

root, tmp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))

from scripts.lib.profiles.compose_registry import load_registry_data  # noqa: E402
from scripts.lib.profiles import diagnose_profile_cli  # noqa: E402

PATCHES = root / "scripts/lib/profiles/patches.yml"
REGISTRY = root / "scripts/lib/profiles/registry.yaml"
errors: list[str] = []


def composes(patch: dict) -> list[str]:
    return [c for lb in (patch.get("load_bearing_when") or []) for c in (lb.get("composes") or [])]


def patch_problems(patches: list, entries: dict) -> tuple[int, list[str]]:
    """(entries with a non-empty load_bearing_when that were checked, problems)."""
    checked, out = 0, []
    for p in patches:
        pid, comps = p.get("id"), composes(p)
        unknown = [c for c in comps if c not in entries]
        if unknown:
            out.append(f"{pid}: load_bearing_when names slugs registry.yaml doesn't have: {unknown}")
            continue
        if not comps:
            continue   # nothing to be dead against (all([]) would say "all deprecated")
        checked += 1
        live = [c for c in comps if entries[c].get("status") != "deprecated"]
        if p.get("deprecated_on") and live:
            out.append(f"{pid}: deprecated_on {p['deprecated_on']} but live slugs still list it: {live} "
                       "(check-patches-on-image.py would skip it on every pin bump)")
        elif not p.get("deprecated_on") and not live:
            out.append(f"{pid}: every slug in load_bearing_when is deprecated ({', '.join(comps)}): "
                       "set deprecated_on + deprecation_reason")
    return checked, out


def hint_problems(hints: dict) -> tuple[int, list[str]]:
    checked, out = 0, []
    for oid, paths in hints.items():
        if not paths:
            out.append(f"OVERLAY_PATH_HINTS[{oid!r}] lists no path")
        for rel in paths:
            checked += 1
            if not (root / rel).exists():
                out.append(f"OVERLAY_PATH_HINTS[{oid!r}]: {rel} does not exist")
    return checked, out


patches = yaml.safe_load(PATCHES.read_text(encoding="utf-8"))["patches"]
entries = load_registry_data(REGISTRY)["entries"]

# ── the real tree ───────────────────────────────────────────────────────────────────────────
n_checked, probs = patch_problems(patches, entries)
errors += probs
print(f"  patches.yml: {len(patches)} entries, {n_checked} with a non-empty load_bearing_when checked, "
      f"{len(probs)} problem(s)")
if n_checked == 0:
    errors.append("no patch with a non-empty load_bearing_when was checked: the guard read nothing")

hints = diagnose_profile_cli.OVERLAY_PATH_HINTS
n_hint, probs = hint_problems(hints)
errors += probs
print(f"  OVERLAY_PATH_HINTS: {len(hints)} overlay(s), {n_hint} path(s) checked, {len(probs)} missing")
if n_hint == 0:
    errors.append("OVERLAY_PATH_HINTS: 0 paths checked (empty dict or import read the wrong module)")

# ── controls ────────────────────────────────────────────────────────────────────────────────
# negative 1: the only slug of a live patch deprecated, in a temp copy of registry.yaml
VICTIM_PATCH, VICTIM_SLUG = "gemma-a4b-vllm-pr63347-padded-global-blocks", "vllm/gemma-26ba4b-single"
victim = next((p for p in patches if p["id"] == VICTIM_PATCH), None)
if victim is None or composes(victim) != [VICTIM_SLUG] or victim.get("deprecated_on") \
        or entries.get(VICTIM_SLUG, {}).get("status") == "deprecated":
    errors.append(f"control setup: {VICTIM_PATCH} is no longer a live patch whose only slug is "
                  f"{VICTIM_SLUG}: pick another victim")
else:
    text = REGISTRY.read_text(encoding="utf-8")
    m = re.search(rf"^  {re.escape(VICTIM_SLUG)}:\n(?:    .*\n)*?    status: (\S+)\n", text, re.M)
    if not m:
        errors.append(f"control setup: no status line under {VICTIM_SLUG} in registry.yaml")
    else:
        planted = text[:m.start(1)] + "deprecated" + text[m.end(1):]
        (tmp / "registry.yaml").write_text(planted, encoding="utf-8")
        t_entries = load_registry_data(tmp / "registry.yaml")["entries"]
        assert t_entries[VICTIM_SLUG]["status"] == "deprecated"
        _, probs = patch_problems(patches, t_entries)
        hit = [p for p in probs if p.startswith(f"{VICTIM_PATCH}:") and "every slug" in p]
        if hit:
            print(f"  negative control 1 (slug flipped to deprecated): FAILS as it should: {hit[0]}")
        else:
            errors.append(f"negative control 1: {VICTIM_SLUG} deprecated in a temp registry, yet "
                          f"{VICTIM_PATCH} was not flagged: {probs}")

# positive 1: an empty load_bearing_when is not dead
POS = "qwen-qwen3coder-tool-parser-deferred-commit"
pos = next((p for p in patches if p["id"] == POS), None)
if pos is None or pos.get("load_bearing_when") != [] or pos.get("deprecated_on"):
    errors.append(f"control setup: {POS} is gone or no longer `load_bearing_when: []` without deprecated_on")
else:
    _, probs = patch_problems([pos], entries)
    if probs:
        errors.append(f"positive control 1: {POS} (load_bearing_when: []) was flagged: {probs}")
    else:
        print(f"  positive control 1: {POS} (load_bearing_when: []) is not flagged")

# negative 1b: deprecated_on planted on a live patch, in a temp copy of patches.yml
LIVE = "vllm-humming-w4a8"
ptext = PATCHES.read_text(encoding="utf-8")
anchor = f"  - id: {LIVE}\n"
if ptext.count(anchor) != 1:
    errors.append(f"control setup: {LIVE} not found once in patches.yml")
else:
    (tmp / "patches.yml").write_text(ptext.replace(anchor, anchor + '    deprecated_on: "2099-01-01"\n'),
                                     encoding="utf-8")
    t_patches = yaml.safe_load((tmp / "patches.yml").read_text(encoding="utf-8"))["patches"]
    _, probs = patch_problems(t_patches, entries)
    hit = [p for p in probs if p.startswith(f"{LIVE}:") and "live slugs still list it" in p]
    if hit:
        print(f"  negative control 1b (deprecated_on on a live patch): FAILS as it should: {hit[0][:110]}…")
    else:
        errors.append(f"negative control 1b: deprecated_on planted on {LIVE} was not flagged: {probs}")

# negative 2: one missing path in a temp copy of OVERLAY_PATH_HINTS
MISSING = "models/planted-overlay/vllm/patches/does-not-exist"
t_hints = {k: list(v) for k, v in hints.items()}
t_hints["planted-overlay"] = [MISSING]
n2, probs = hint_problems(t_hints)
if n2 == n_hint + 1 and any(MISSING in p for p in probs):
    print(f"  negative control 2 (planted hint path): FAILS as it should: "
          f"{next(p for p in probs if MISSING in p)}")
else:
    errors.append(f"negative control 2: planted missing hint path not named ({n2} checked): {probs}")

if errors:
    print("test-patch-dead-entries: FAILED", file=sys.stderr)
    for e in errors:
        print(f"  ✗ {e}", file=sys.stderr)
    sys.exit(1)
print("PASS test-patch-dead-entries")
PY
