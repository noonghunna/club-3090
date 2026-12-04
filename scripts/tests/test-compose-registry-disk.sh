#!/usr/bin/env bash
# c3-test-tier: catalog
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 - <<'PY'
import re
from pathlib import Path

from scripts.lib.profiles.compat import load_profiles
from scripts.lib.profiles.compose_registry import COMPOSE_REGISTRY, DEFAULTS

root = Path.cwd()
profiles = load_profiles()
registry_paths = {Path(entry["compose_path"]) for entry in COMPOSE_REGISTRY.values()}
disk_paths = set(Path("models").glob("*/*/compose/*/*/*.yml"))

failures = []

def check(cond, msg):
    if cond:
        print(f"PASS: {msg}")
    else:
        print(f"FAIL: {msg}")
        failures.append(msg)

check(len(COMPOSE_REGISTRY) > 0, f"registry has entries (got {len(COMPOSE_REGISTRY)})")
check(len(disk_paths) > 0, f"disk has compose files (got {len(disk_paths)})")
check(registry_paths <= disk_paths, "all registry compose_path values exist on disk")
parked_disk_only = disk_paths - registry_paths
# Disk-only (non-registry) composes allowed: parked SGLang archives, plus the experimental
# vLLM-Omni Qwen3-Omni compose (intentionally NOT registry-wired — custom-engine, direct
# `docker compose`-only deploy; see models/qwen3-omni-30b-a3b/vllm-omni/README.md).
# Listed one by one, never by pattern: a `/sglang/compose/` wildcard let a new unregistered
# SGLang compose, or a registered one whose entry was dropped, pass unseen. Parking or
# retiring one of these is an edit to this set, which is the point.
ALLOWED_DISK_ONLY = {
    Path("models/qwen3-omni-30b-a3b/vllm-omni/compose/dual/autoround-int4/omni.yml"),
    Path("models/qwen3.6-27b/sglang/compose/dual/autoround-int4/eagle3-experimental.yml"),
    Path("models/qwen3.6-27b/sglang/compose/single/autoround-int4/eagle3-experimental.yml"),
    Path("models/qwen3.8-27b/sglang/compose/dual/autoround-int4/dflash2-bf16.yml"),
    Path("models/qwen3.8-27b/sglang/compose/dual/fp8/dflash2.yml"),
}
unexpected = sorted(parked_disk_only - ALLOWED_DISK_ONLY)
check(not unexpected, "only the listed parked SGLang composes + the non-registry vLLM-Omni compose "
      "are disk-only" + (f"; also disk-only: {', '.join(map(str, unexpected))}" if unexpected else ""))
if parked_disk_only:
    print("INFO: disk-only parked composes: " + ", ".join(str(p) for p in sorted(parked_disk_only)))
# Ratchet: every listed compose must still be on disk and unregistered, so a stale entry
# fails here instead of quietly allowing that path later.
stale = sorted(ALLOWED_DISK_ONLY - parked_disk_only)
check(not stale, "every listed disk-only compose is still on disk and unregistered"
      + (f"; stale: {', '.join(map(str, stale))}" if stale else ""))

for name, entry in sorted(COMPOSE_REGISTRY.items()):
    path = Path(entry["compose_path"])
    parts = path.parts
    check(path.exists(), f"{name}: compose_path exists")
    check(path.name not in {"docker-compose.yml", "default.yml"}, f"{name}: filename is descriptive")
    try:
        idx = parts.index("compose")
        topology, quant_slug, filename = parts[idx + 1:idx + 4]
    except (ValueError, IndexError):
        check(False, f"{name}: path follows compose/<topology>/<quant>/<file>.yml")
        continue
    # `multi<N>` is the documented convention (compose_registry.py: "single . dual .
    # multi4 . multiN") — N varies (3/4/5/6/8), so match the SHAPE, not a literal
    # set. A hardcoded {"multi4"} silently rejected the first multi8 slug.
    check(
        topology in {"single", "dual"} or re.fullmatch(r"multi[1-9][0-9]*", topology or ""),
        f"{name}: topology segment valid",
    )
    check(filename.endswith(".yml"), f"{name}: compose filename is .yml")
    check(quant_slug == entry["weights_variant"], f"{name}: quant slug matches weights_variant")
    model = profiles.models[entry["model"]]
    check(entry["weights_variant"] in model.weights, f"{name}: weights_variant exists in ModelProfile")

for key, name in sorted(DEFAULTS.items()):
    model, _engine, topology = key
    entry = COMPOSE_REGISTRY.get(name)
    check(entry is not None, f"DEFAULTS{key}: target exists")
    if entry is None:
        continue
    path_parts = Path(entry["compose_path"]).parts
    idx = path_parts.index("compose")
    check(entry["model"] == model, f"DEFAULTS{key}: model matches target")
    check(path_parts[idx + 1] == topology, f"DEFAULTS{key}: topology matches target path")

if failures:
    raise SystemExit(f"{len(failures)} registry/disk checks failed")
PY

echo "test-compose-registry-disk: ok"
