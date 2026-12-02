#!/usr/bin/env bash
# c3-test-tier: catalog
# test-new-slug-baseline — every curated slug registered after the cutover has an
# entry in scripts/lib/profiles/baselines.yml: a measured primary row, a
# submissions: row, or a boot_verified: entry (booted + verify-full passed, no
# bench numbers). Deprecated and upstream-gated slugs are exempt.
#
# Slugs that predate the gate (unbaselined at master 682270db) sit in
# scripts/tests/new-slug-baseline-allowlist.txt, a ratchet that only shrinks:
#   - an allowlisted slug that now has an entry, is exempt, or left the registry
#     fails (delete its line);
#   - an allowlisted slug that is not in new-slug-baseline-frozen.txt fails (a new
#     slug can't be parked there). The frozen copy never changes: its sha256 is
#     pinned below, so the check needs no git history and has no skip path.
#
# Pin-staleness is NOT checked here and never fails anything: a pin bump without
# a re-bench stays a WARN in test-baselines.sh.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) before the first python3 call (#779).
# Guarded by test-locale-utf8.sh; exported so children inherit it.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

python3 - <<'PY'
import hashlib
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY  # noqa: E402

ALLOWLIST = "scripts/tests/new-slug-baseline-allowlist.txt"
FROZEN = "scripts/tests/new-slug-baseline-frozen.txt"
FROZEN_SHA256 = "d78ce6fc390c26c2dd692436261621300fc3b1b615481213a3d7da011a3585b2"
BASELINES = "scripts/lib/profiles/baselines.yml"
EXEMPT = ("deprecated", "upstream-gated")


def has_entry(row) -> bool:
    return isinstance(row, dict) and any(
        k in row for k in ("narr_tps", "code_tps", "submissions", "boot_verified"))


def unbaselined(statuses: dict, rows: dict) -> set:
    return {s for s, st in statuses.items() if st not in EXEMPT and not has_entry(rows.get(s))}


def check(statuses: dict, rows: dict, allow: list, frozen) -> list:
    errors = []
    seen = set()
    for s in allow:
        if s in seen:
            errors.append(f"{ALLOWLIST}: {s} is listed twice")
        seen.add(s)
        if s not in statuses:
            errors.append(f"{ALLOWLIST}: {s} is no longer registered — delete its line")
        elif statuses[s] in EXEMPT:
            errors.append(f"{ALLOWLIST}: {s} is {statuses[s]} (exempt) — delete its line")
        elif has_entry(rows.get(s)):
            errors.append(f"{ALLOWLIST}: {s} has a baselines.yml entry now — delete its line")
        if s not in frozen:
            errors.append(f"{ALLOWLIST}: {s} is not in {FROZEN} (the slugs that predate the "
                          f"gate); the list only shrinks — give it a baselines.yml entry instead "
                          f"(export_pr.py writes a boot_verified: one to fill in)")
    for s in sorted(unbaselined(statuses, rows) - seen):
        errors.append(f"{s}: new curated slug ({statuses[s]}) with no entry in {BASELINES} — "
                      f"add a primary row, a submissions: row, or a boot_verified: entry "
                      f"(date, engine_pin, rig, verify_full, source)")
    return errors


def lines(path):
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


statuses = {s: e["status"] for s, e in COMPOSE_REGISTRY.items()}
rows = (yaml.safe_load(Path(BASELINES).read_text(encoding="utf-8")) or {}).get("baselines") or {}
allow = lines(ALLOWLIST)
got = hashlib.sha256(Path(FROZEN).read_bytes()).hexdigest()
if got != FROZEN_SHA256:
    print(f"test-new-slug-baseline: FAIL — {FROZEN} changed (sha256 {got[:12]}…, pinned "
          f"{FROZEN_SHA256[:12]}…). It never changes: shrink {ALLOWLIST} instead.", file=sys.stderr)
    sys.exit(1)
frozen = set(lines(FROZEN))

# ── self-test: the guard catches what it exists for (synthetic catalog) ──────
S = {"a/old": "experimental", "a/new": "incubating", "a/booted": "experimental",
     "a/gone": "deprecated", "a/gated": "upstream-gated"}
R = {"a/booted": {"boot_verified": {"date": "2026-12-02"}}}
selftest = [
    ("a new slug with no entry fails", check(S, R, ["a/old"], {"a/old"}), "a/new: new curated slug"),
    ("a boot_verified: entry satisfies the gate",
     check(S, R, ["a/old", "a/new"], {"a/old", "a/new"}), None),
    ("an allowlisted slug with an entry is stale",
     check(S, R, ["a/old", "a/new", "a/booted"], {"a/old", "a/new", "a/booted"}),
     "a/booted has a baselines.yml entry now"),
    ("an allowlisted exempt slug is stale",
     check(S, R, ["a/old", "a/new", "a/gone"], {"a/old", "a/new", "a/gone"}), "a/gone is deprecated"),
    ("a slug added to the allowlist after the cutover fails",
     check(S, R, ["a/old", "a/new"], {"a/old"}), "a/new is not in"),
]
bad = []
for label, errs, want in selftest:
    ok = (not errs) if want is None else any(want in e for e in errs)
    if not ok:
        bad.append(f"self-test '{label}': got {errs}")
if bad:
    print("test-new-slug-baseline: FAIL (the guard's own self-test)", file=sys.stderr)
    for b in bad:
        print(f"  ✗ {b}", file=sys.stderr)
    sys.exit(1)
print(f"  ✓ self-test: {len(selftest)} synthetic cases")

# ── the real catalog ─────────────────────────────────────────────────────────
required = [s for s, st in statuses.items() if st not in EXEMPT]
if not required or not allow:
    print(f"test-new-slug-baseline: FAIL — inspected nothing ({len(required)} curated slugs, "
          f"{len(allow)} allowlisted)", file=sys.stderr)
    sys.exit(1)
errors = check(statuses, rows, allow, frozen)
if errors:
    print("test-new-slug-baseline: FAIL", file=sys.stderr)
    for e in errors:
        print(f"  ✗ {e}", file=sys.stderr)
    sys.exit(1)
covered = sum(has_entry(rows.get(s)) for s in required)
print(f"  ✓ allowlist ⊆ {FROZEN} ({len(frozen)} slugs, sha256 pinned)")
print(f"  ✓ {len(required)} curated slugs (deprecated/upstream-gated exempt): {covered} with a "
      f"baselines.yml entry, {len(allow)} pre-cutover on the allowlist, 0 new without one")
PY

echo "test-new-slug-baseline: ok"
