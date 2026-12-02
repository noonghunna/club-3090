#!/usr/bin/env bash
#
# Guard: every curated engine profile says where it comes from, and our tooling
# can classify it.
#
# docs/ADDING_ENGINES.md ("CONTRACT — engine lineage"): an engine declares
# `lineage:` (relation stock | patched | derivative | fork | new, its base, and
# the public source and commit it was built from). Lineage decides what the
# engine inherits from our tooling, so it is data, not prose in `notes:`.
#
#   1. every core profile declares `lineage`
#   2. anything that isn't stock names a public `source` and a `source_ref`;
#      the few that can't yet are listed in NO_SOURCE_REF, which may only shrink
#   3. a non-new engine's `base` is the same family as its `type`
#   4. every core engine id resolves to a family in scripts/lib/engine-kind.sh
#   5. the loader rejects a malformed `lineage` (negative controls)
#   6. lineage vs pin: a stock or patched engine IS its upstream release, so its
#      `base_version` is read off the pin (scripts/lib/profiles/lineage_pin.py):
#      a release tag `:vX.Y.Z` (or pip `==X.Y.Z`) → "X.Y.Z"; a digest → the
#      `build` field of its `# pin-current:` line, whose `commit` field must
#      also prefix `source_ref`; any other tag → null or the tag itself.
#      vllm-stable's lineage lagged its pin by two releases before this.
#      (test-effort-profiles.sh's LLAMA_PIN_BUILDS tripwire reads
#      llama-cpp-local's base_version too, for its effort disclosure.) The
#      checked engines are printed and must include vllm-stable (tag) and
#      llama-cpp-local (digest); synthetic negatives prove the check bites.
#
# Core profiles only: the local layer (profiles-local/engines.d) differs on every
# rig, and local engines are allowed to predate the field.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="test-engine-lineage"

python3 - "$ROOT" <<'PY' || { echo "FAIL: $NAME" >&2; exit 1; }
import sys, subprocess, tempfile
from pathlib import Path

import yaml

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from scripts.lib.profiles import compat  # noqa: E402

# Non-stock engines with no verifiable source commit yet, defined once in
# catalog_rules.py. May only SHRINK: an entry that gains a `source_ref` must be
# removed from there.
from scripts.lib.profiles.catalog_rules import LINEAGE_NO_SOURCE_REF as NO_SOURCE_REF  # noqa: E402
TYPE_FAMILY = {"vllm": "vllm", "sglang": "sglang", "exllamav3": "exllamav3",
               "llama.cpp": "llamacpp", "llama-cpp": "llamacpp", "llamacpp": "llamacpp",
               "strata": "strata"}   # strata-maya (2026-10-15): the first fork of Strata

fails = []
profiles = []
for path in sorted((root / "scripts/lib/profiles/engines").glob("*.yml")):
    profiles.append((path, compat._engine(yaml.safe_load(path.read_text(encoding="utf-8")), path)))

for path, e in profiles:
    lin = e.lineage
    if lin is None:
        fails.append(f"{path.name}: no `lineage:` block")
        continue
    rel = lin["relation"]
    if rel != "stock":
        if not lin.get("source"):
            fails.append(f"{e.id}: relation {rel} needs a public `source`")
        if not lin.get("source_ref") and e.id not in NO_SOURCE_REF:
            fails.append(f"{e.id}: relation {rel} needs a `source_ref` (commit or release tag)")
    if e.id in NO_SOURCE_REF and lin.get("source_ref"):
        fails.append(f"{e.id}: has a source_ref now; remove it from NO_SOURCE_REF")
    if rel != "new":
        base_family = TYPE_FAMILY.get((lin.get("base") or "").lower())
        type_family = TYPE_FAMILY.get(e.type.lower())
        if base_family is None or base_family != type_family:
            fails.append(f"{e.id}: lineage.base {lin.get('base')!r} is not the family of type {e.type!r}")
print(f"  checked lineage on {len(profiles)} core engine profiles")

# 6. Lineage vs pin (stock / patched only: the other relations carry their own build).
from scripts.lib.profiles import lineage_pin  # noqa: E402
pinned = []
for path, e in profiles:
    if not e.lineage or e.lineage["relation"] not in lineage_pin.RELATIONS:
        continue
    how, problems = lineage_pin.check(e.lineage, e.install, path.read_text(encoding="utf-8"))
    pinned.append(e.id)
    print(f"    {e.id}: {how}" + ("" if not problems else "  <- DRIFT"))
    fails.extend(f"{e.id}: {p}" for p in problems)
print(f"  lineage vs pin: checked {len(pinned)} stock/patched engine profiles")
# Positive control: the guard must reach both branches on real profiles, not pass on zero.
for anchor, branch in (("vllm-stable", "release tag"), ("llama-cpp-local", "digest + pin-current")):
    if anchor not in pinned:
        fails.append(f"lineage vs pin never checked {anchor} (its {branch} branch): the positive "
                     f"control lost its anchor — repoint it at another stock engine on that branch")
# Negative controls: each of these must be reported, and the clean twins must not. Made-up
# versions, so engine-pin-bump.sh never lists this file as a fixture of a real pin.
PC = "  # pin-current: v9.8.0 · server-cuda-v9.8.0 · build b98765 · commit 9a8b7c6d5 · pinned 2099-01-01\n"
TAG = {"method": "docker_image", "spec": "vllm/vllm-openai:v9.8.7"}
DIG = {"method": "docker_image", "spec": "ghcr.io/ggml-org/llama.cpp@sha256:" + "0" * 64}
LCPP = {"relation": "stock", "base_version": "b98765", "source_ref": "9a8b7c6d5" + "e" * 31}
cases = {
    "release tag, stale base_version": ({"relation": "stock", "base_version": "9.8.6"}, TAG, "", True),
    "release tag, base_version keeps the v": ({"relation": "patched", "base_version": "v9.8.7"}, TAG, "", True),
    "release tag, null base_version": ({"relation": "stock", "base_version": None}, TAG, "", True),
    "flavoured tag, stale base_version": ({"relation": "stock", "base_version": "9.5.6"},
                                          {"method": "docker_image", "spec": "lmsysorg/sglang:v9.5.7-cu130"}, "", True),
    "pip ==, stale base_version": ({"relation": "stock", "base_version": "9.2.1"},
                                   {"method": "pip", "spec": "vllm==9.2.2"}, "", True),
    "digest, base_version != pin-current build": (dict(LCPP, base_version="b98000"), DIG, PC, True),
    "digest, source_ref != pin-current commit": (dict(LCPP, source_ref="1a2b3c4d" + "0" * 32), DIG, PC, True),
    "digest, no pin-current line": (LCPP, DIG, "", True),
    "non-release tag, a release base_version": ({"relation": "stock", "base_version": "9.3.0"},
                                                {"method": "docker_image", "spec": "vllm/vllm-openai:nightly-" + "a" * 40}, "", True),
    "clean: release tag": ({"relation": "stock", "base_version": "9.8.7"}, TAG, "", False),
    "clean: flavoured tag": ({"relation": "stock", "base_version": "9.5.7"},
                             {"method": "docker_image", "spec": "lmsysorg/sglang:v9.5.7-cu130"}, "", False),
    "clean: digest": (LCPP, DIG, PC, False),
}
for label, (lin, inst, text, should_fail) in cases.items():
    _, problems = lineage_pin.check(lin, inst, text)
    if bool(problems) != should_fail:
        fails.append(f"lineage vs pin {'missed' if should_fail else 'false-flagged'} the case '{label}': {problems}")

ids = [e.id for _, e in profiles]
out = subprocess.run(
    ["bash", "-c", 'source "$1/scripts/lib/engine-kind.sh"; shift; for i in "$@"; do echo "$i $(engine_kind_from_engine_id "$i")"; done',
     "_", str(root), *ids],
    capture_output=True, text=True, encoding="utf-8", check=False)
for line in out.stdout.splitlines():
    eid, kind = line.rsplit(" ", 1)
    if kind == "unknown":
        fails.append(f"{eid}: engine-kind.sh resolves it to unknown")
if len(out.stdout.splitlines()) != len(ids):
    fails.append(f"engine-kind.sh answered for {len(out.stdout.splitlines())} of {len(ids)} ids: {out.stderr.strip()}")

# Negative controls: the loader must refuse these, loudly.
bad = {
    "unknown relation": {"relation": "vendored", "base": "vllm"},
    "numeric base_version": {"relation": "stock", "base": "vllm", "base_version": 0.31},
    "unknown key": {"relation": "stock", "base": "vllm", "sauce": "x"},
    "chain not a list": {"relation": "fork", "base": "llama.cpp", "chain": "llama.cpp"},
}
import logging
logging.disable(logging.CRITICAL)   # the loader logs each refusal; they're expected here
with tempfile.TemporaryDirectory() as tmp:
    for label, lineage in bad.items():
        doc = {"schema_version": 1, "id": "neg", "display_name": "neg", "type": "vllm",
               "stability": "experimental", "min_sm": 7.5, "lineage": lineage}
        p = Path(tmp) / "neg.yml"
        p.write_text(yaml.safe_dump(doc), encoding="utf-8")
        try:
            compat._engine(doc, p)
        except compat.ProfileError:
            continue
        fails.append(f"loader accepted a lineage with {label}")
logging.disable(logging.NOTSET)

if fails:
    for f in fails:
        print(f"FAIL: {f}", file=sys.stderr)
    sys.exit(1)
print("  every core engine declares lineage; non-stock ones name source and commit; bases match types")
print("  every core engine id resolves to a family; malformed lineage is refused")
print("  every stock/patched engine's base_version agrees with its pin; drifted lineage is reported")
PY
echo "PASS: $NAME"
