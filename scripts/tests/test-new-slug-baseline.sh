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
#   - an allowlisted slug that was NOT unbaselined at 682270db fails (a new slug
#     can't be parked there). That check reads the cutover commit with git; in a
#     clone without it (shallow) it is SKIPPED, visibly, and the rest still run.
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
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY, parse_registry_text  # noqa: E402

CUTOVER = "682270dba1f88616109baaa54958913b2fd3d767"
ALLOWLIST = "scripts/tests/new-slug-baseline-allowlist.txt"
BASELINES = "scripts/lib/profiles/baselines.yml"
REGISTRY = "scripts/lib/profiles/registry.yaml"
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
        if frozen is not None and s not in frozen:
            errors.append(f"{ALLOWLIST}: {s} was not an unbaselined slug at the cutover "
                          f"({CUTOVER[:8]}); the list only shrinks — give it a baselines.yml "
                          f"entry instead (export_pr.py writes a boot_verified: one to fill in)")
    for s in sorted(unbaselined(statuses, rows) - seen):
        errors.append(f"{s}: new curated slug ({statuses[s]}) with no entry in {BASELINES} — "
                      f"add a primary row, a submissions: row, or a boot_verified: entry "
                      f"(date, engine_pin, rig, verify_full, source)")
    return errors


def cutover_set():
    """Unbaselined, non-exempt slugs at the cutover commit, or None without it."""
    def show(rel):
        return subprocess.run(["git", "show", f"{CUTOVER}:{rel}"], capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout
    try:
        subprocess.run(["git", "cat-file", "-e", f"{CUTOVER}^{{commit}}"],
                       capture_output=True, check=True)
        reg = parse_registry_text(show(REGISTRY), source=f"{CUTOVER[:8]}:{REGISTRY}")["entries"]
        rows = (yaml.safe_load(show(BASELINES)) or {}).get("baselines") or {}
    except (OSError, subprocess.CalledProcessError):
        return None
    return unbaselined({s: e.get("status", "production") for s, e in reg.items()}, rows)


statuses = {s: e["status"] for s, e in COMPOSE_REGISTRY.items()}
rows = (yaml.safe_load(Path(BASELINES).read_text(encoding="utf-8")) or {}).get("baselines") or {}
allow = [ln.strip() for ln in Path(ALLOWLIST).read_text(encoding="utf-8").splitlines()
         if ln.strip() and not ln.lstrip().startswith("#")]
frozen = cutover_set()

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
     check(S, R, ["a/old", "a/new"], {"a/old"}), "a/new was not an unbaselined slug at the cutover"),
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
if frozen is None:
    print(f"  SKIP: cutover commit {CUTOVER[:8]} is not in this clone (shallow?) — the "
          "'allowlist only shrinks' check did not run")
else:
    print(f"  ✓ allowlist ⊆ the {len(frozen)} slugs unbaselined at {CUTOVER[:8]}")
print(f"  ✓ {len(required)} curated slugs (deprecated/upstream-gated exempt): {covered} with a "
      f"baselines.yml entry, {len(allow)} pre-cutover on the allowlist, 0 new without one")
PY

echo "test-new-slug-baseline: ok"
