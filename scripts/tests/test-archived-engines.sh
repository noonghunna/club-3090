#!/usr/bin/env bash
# c3-test-tier: catalog
#
# test-archived-engines — engines/_archived/ holds retired engine profiles: engines no
# live slug runs. They still load (EngineProfile.archived=True), so a deprecated slug on
# one resolves by name and launches with --force; active listings and pin sweeps leave
# them out. What that rests on, checked here:
#
#   1. no non-deprecated slug in the registry the launchers resolve (core + the local
#      layer) names an archived engine. Repoint the slug, or move the profile back to
#      engines/ when a slug needs it again;
#   2. every file in engines/_archived/ loads with archived=True, every engines/*.yml with
#      archived=False;
#   3. positive controls: the archived set is not empty, at least one deprecated slug runs
#      on an archived engine (so check 1 has real targets), and that engine's image pin
#      still resolves through the launcher path (launch_compat.resolve_engine_pin);
#   4. negative controls, on a temp copy of scripts/lib/profiles: an active slug repointed
#      at an archived engine fails check 1 with its name, and so does a deprecated slug on
#      one flipped back to experimental.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 - <<'PY'
import copy, shutil, sys, tempfile
from pathlib import Path

from scripts.lib.profiles import compat
from scripts.lib.profiles import compose_registry as cr
from scripts.lib.profiles.launch_compat import resolve_engine_pin

fails = []
def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        fails.append(msg)

PROFILES = Path("scripts/lib/profiles")
ARCHIVED = PROFILES / "engines" / "_archived"

# ── 1. the real catalog ──────────────────────────────────────────────────────
profiles = compat.load_profiles()
registry = cr.get_registry()
bad = compat.archived_engine_violations(profiles, registry)
check(not bad, "no non-deprecated slug names an archived engine" + "".join(f"\n       {b}" for b in bad))

# ── 2. archived follows the file's location ──────────────────────────────────
archived_files = sorted(ARCHIVED.glob("*.yml"))
active_files = sorted((PROFILES / "engines").glob("*.yml"))
archived_ids = {e.id for e in profiles.engines.values() if e.archived}
check(len(archived_files) == len(archived_ids),
      f"{len(archived_files)} files in engines/_archived/, {len(archived_ids)} engines loaded archived")
check(all(f.stem in archived_ids for f in archived_files), "each _archived/ file loads with archived=True")
check(not any(profiles.engines[f.stem].archived for f in active_files if f.stem in profiles.engines),
      "every engines/*.yml loads with archived=False")

# ── 3. positive controls ─────────────────────────────────────────────────────
check(archived_ids, f"the archived set is not empty: {sorted(archived_ids)}")
on_archived = {s: e for s, e in registry.items() if e.get("engine") in archived_ids}
check(on_archived and all(e.get("status") == "deprecated" for e in on_archived.values()),
      f"check 1 had real targets: {len(on_archived)} deprecated slug(s) on archived engines")
pinned = sorted({e["engine"] for e in on_archived.values()
                 if profiles.engines[e["engine"]].image_env})
check(pinned, f"an archived engine with an image pin has a deprecated slug: {pinned}")
for eid in pinned:
    env = resolve_engine_pin(profiles, eid)   # a vLLM nightly comes back as VLLM_NIGHTLY_SHA, not the image
    spec = str(profiles.engines[eid].install.get("spec") or "")
    check(env and all(v and v in spec for v in env.values()),
          f"{eid}: the launchers still resolve its pin from the archived profile: {env}")

# ── 4. negative controls on a temp copy ──────────────────────────────────────
def violations_after(edit):
    tmp = Path(tempfile.mkdtemp())
    try:
        root = tmp / "profiles"
        shutil.copytree(PROFILES, root, ignore=shutil.ignore_patterns("__pycache__"))
        data = cr.load_registry_data(root / "registry.yaml")
        data = copy.deepcopy(data)
        edit(data["entries"])
        (root / "registry.yaml").write_text(cr.dump_registry_yaml(data), encoding="utf-8")
        entries = cr._load_core_registry(root / "registry.yaml")[0]
        return compat.archived_engine_violations(compat.load_profiles(root), entries)
    finally:
        shutil.rmtree(tmp)

entries = cr.load_registry_data(PROFILES / "registry.yaml")["entries"]
live = next(s for s, e in sorted(entries.items())
            if e.get("status") != "deprecated" and e.get("engine") not in archived_ids)
target = sorted(archived_ids)[0]
def repoint(es):
    es[live]["engine"] = target
v = violations_after(repoint)
check(any(x.startswith(f"{live}:") and target in x for x in v),
      f"negative: {live} repointed at archived {target} fails: {v}")

dep = sorted(on_archived)[0]
def revive(es):
    es[dep]["status"] = "experimental"
v = violations_after(revive)
check(any(x.startswith(f"{dep}:") and "'experimental'" in x for x in v),
      f"negative: {dep} flipped to experimental fails: {v}")

if fails:
    print(f"test-archived-engines: FAIL ({len(fails)})")
    sys.exit(1)
print("test-archived-engines: ok")
PY
