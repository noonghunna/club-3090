#!/usr/bin/env bash
# c3-test-tier: catalog
# Gate: two weights variants may share a (subdir, verify_glob) ONLY if they
# resolve to the same artifact.
#
# WHY. `weights_state_for()` decides PRESENT/PARTIAL/ABSENT with
# `base.glob(verify_glob)`. If two DIFFERENT artifacts live in one subdir under
# one glob, each entry matches the other's file and their download states become
# indistinguishable: delete one and the catalog still reports it PRESENT, because
# its sibling satisfies the glob. Nothing errors — the column just lies.
#
# ⚠️ FOUND IN THE WILD 2026-09-18, twice:
#   • qwen3.8-27b prism-ternary-pq2 (7.25 GB, Bonsai 2.5) + prism-ternary-mmproj-q8 (0.63 GB)
#     shared subdir AND "*.gguf" — the projector reported PRESENT once deleted,
#     because the language model matched its glob.
#   • qwen3.6-35b-a3b mudler-apex-compact + -quality: two different packs, one
#     glob, mutually masking.
#   • qwen3.6-27b gguf_mmproj_f16 matched the MAIN model file.
# The GLM entries were given nested globs for exactly this reason — 9 of 87
# entries already carry one. This gate stops the next one being authored.
#
# ⚠️⚠️ SHARING IS NOT AUTOMATICALLY A BUG, which is why this keys on the FILE
# SET and not on the glob alone. Several variants are deliberate ALIASES: one
# artifact registered under two names so two engines can each name their own
# (gemma-4-12b beellama-q8kxl + unsloth-q8kxl both ARE
# gemma-4-12b-it-UD-Q8_K_XL.gguf; qwen3.6-27b beellama-q8kxl-mtp + -dflash both
# ARE Qwen3.6-27B-UD-Q8_K_XL.gguf). Their download states SHOULD be identical, a
# unique glob is impossible, and "fixing" them would invent a distinction that
# does not exist on disk. A naive glob-uniqueness gate flags all four.
#
# THE RULE: within a subdir, a variant's glob may not MATCH another variant's
# declared file, unless the two are aliases (identical `files:` set).
#
# ⚠️ An earlier version grouped by IDENTICAL glob string and missed the real
# hazard: globs that OVERLAP. Reverting one entry to "*.gguf" while its
# sibling kept "*Compact.gguf" put them in different groups, so the gate
# passed on exactly the regression it exists to catch. Overlap, not equality.
#
# ⚠️⚠️ HERMETIC SINCE 2026-12-03: the on-disk leg (the second rule, below) reads a
# FIXTURE model dir built under $T, never MODEL_DIR from the environment and never
# the real model directory. It used to fall back to the rig's real weights, so its
# verdict followed whatever happened to be downloaded that day: on the reference
# rig it failed every pre-push, whatever the change, because an older pack still sat
# next to a newer one under one variant's glob. Weights rotate; a test may not
# depend on them. The rule itself is unchanged, and each leg here runs with a
# positive control (it looked, and found nothing) and a negative one (it fires).
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
unset MODEL_DIR                         # the on-disk leg reads ONLY the fixture dirs below
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONUTF8="${PYTHONUTF8:-1}"
T="$(mktemp -d)" || exit 1
[[ -d "$T" ]] || exit 1
trap 'rm -rf "$T"' EXIT

# ── the checker: check.py <model dir> <yaml dir>... ──────────────────────────
# Exit 0 clean, 1 a finding, 2 nothing to check (no variant read: a wrong path must
# not pass as "no collisions").
cat > "$T/check.py" <<'PY'
import io, sys, collections, glob as _glob, os, pathlib
from fnmatch import fnmatch
import yaml

model_dir, yaml_dirs = sys.argv[1], sys.argv[2:]

# ⚠️ READ THE MODEL YAMLs, NOT `weights.py list --json`. That emitter does not
# carry `files:` — it returns None for every variant — so an alias check built on
# it flags the legitimate pairs and cannot ever pass. The YAML is the only place
# the declared artifact list exists.
rows = []
for _dir in yaml_dirs:
    for _f in sorted(_glob.glob(f"{_dir}/*.yml")):        # the local layer is optional
        try:
            _d = yaml.safe_load(io.open(_f, encoding="utf-8")) or {}
        except Exception as exc:
            print(f"  note: skipping unreadable {_f} ({exc})")
            continue
        for _k, _v in (_d.get("weights") or {}).items():
            if not isinstance(_v, dict):
                continue
            rows.append({
                "model": _d.get("id", pathlib.Path(_f).stem),
                "variant": _k,
                # weights.py resolves the directory as local_subdir or path
                "subdir": _v.get("local_subdir") or _v.get("path"),
                "verify_glob": _v.get("verify_glob"),
                "files": _v.get("files"),
                "hf_repo": _v.get("hf_repo"),
            })
if not rows:
    print(f"FAIL: no weights variant read from {' '.join(yaml_dirs)}: nothing was checked")
    sys.exit(2)

bysub = collections.defaultdict(list)
for r in rows:
    if r.get("subdir") and r.get("verify_glob"):
        bysub[r["subdir"]].append(r)

def catchall(r):
    """A BYO slot, not a specific artifact: nothing identifies WHICH file it is —
    no declared `files:` and no `hf_repo`. qwen3.6-27b's `gguf` variant is one
    (`size_gb: variable`), and matching anything in the directory is the POINT of
    it, so its glob overlapping a named sibling is by design, not a defect.
    A variant with an hf_repo IS a specific artifact even without `files:` — the
    prism PQ2_0 pack was exactly that, and its `*.gguf` really did mask the
    projector."""
    return not r.get("files") and not r.get("hf_repo")

def sig(r):
    """Alias signature: the declared artifact set. None = 'the whole subdir',
    which can never be an alias of a NAMED file."""
    f = r.get("files")
    return tuple(sorted(f)) if f else None

problems, aliases, pairs = [], 0, 0
for sub, members in sorted(bysub.items()):
    for a in members:
        for b in members:
            if a is b:
                continue
            bf = b.get("files")
            if not bf:
                continue                      # nothing named to be claimed
            if not any(fnmatch(f, a["verify_glob"]) for f in bf):
                continue                      # a's glob does not reach b's file
            if catchall(a):
                continue                      # BYO slot: matching anything is its job
            pairs += 1
            sa, sb = sig(a), sig(b)
            if sa is not None and sa == sb:
                aliases += 1                  # one artifact, two names — fine
                continue
            problems.append((sub, a, b))

if problems:
    print("FAIL: variants share a (subdir, verify_glob) but are DIFFERENT artifacts —")
    print("      their download states are indistinguishable, so a deleted file still")
    print("      reports PRESENT:")
    seen = set()
    for sub, a, b in problems:
        key = (sub, a["variant"], b["variant"])
        if key in seen or (sub, b["variant"], a["variant"]) in seen:
            continue
        seen.add(key)
        print(f"  ⛔ {sub}")
        print(f"       {a['variant']:26} glob={a['verify_glob']!r} files={a.get('files')}")
        print(f"       {b['variant']:26} glob={b['verify_glob']!r} files={b.get('files')}")
        print(f"       → {a['variant']}'s glob MATCHES {b['variant']}'s file")
        print("       Fix: give each variant a glob matching only ITS file")
        print("            (e.g. \"mmproj*.gguf\" / \"*Quality.gguf\"), or — if these")
        print("            really are one artifact under two names — declare the same")
        print("            `files:` list on both so they register as aliases.")
    sys.exit(1)

# --- ON-DISK LEG ----------------------------------------------------------
# ⚠️ THE DECLARATION-BASED CHECK ABOVE HAS A BLIND SPOT, found 2026-09-19: it can
# only see collisions between two REGISTRY variants. glm-5.3-flash dflash2-q4km
# carried "*.gguf" over a directory that also holds an UNDECLARED
# GLM-5.3-Flash-DFlash2-Q8_0.gguf, so deleting its own pack would still have read
# PRESENT — and no amount of comparing declarations could reveal that, because the
# neighbour is not in the registry.
#
# So: where the artifact is in the model dir AND the variant declares its files,
# assert the glob matches EXACTLY those files. Skipped per-variant when the files
# are absent. The model dir is the caller's argument: the shell part below hands it
# fixture dirs only (see the HERMETIC note at the top).
disk_bad, checked_on_disk = [], 0
for r in rows:
    decl = r.get("files")
    sub, vg = r.get("subdir"), r.get("verify_glob")
    if not (decl and sub and vg):
        continue
    base = os.path.join(model_dir, sub)
    if not os.path.isdir(base):
        continue
    # ⚠️ Compare paths RELATIVE TO subdir, not basenames: `files:` entries carry
    # the sub-directory prefix where one exists (unsloth-ud-q4kxl declares
    # "UD-Q4_K_XL/…-00001-of-00004.gguf"), so a basename comparison scores every
    # correctly-declared shard as an undeclared extra.
    matched = sorted(os.path.relpath(f, base).replace("\\", "/")
                     for f in _glob.glob(os.path.join(base, vg)))
    if not matched:
        continue                      # not downloaded; ABSENT is its own signal
    checked_on_disk += 1
    declared = {d.replace("\\", "/") for d in decl}
    extra = [m for m in matched if m not in declared]
    if extra:
        disk_bad.append((r["model"], r["variant"], vg, extra))

if disk_bad:
    print("FAIL: a verify_glob matches files the variant does not declare — deleting its")
    print("      OWN artifact would still report PRESENT:")
    for model, var, vg, extra in disk_bad:
        print(f"  ⛔ {model} / {var}   glob={vg!r}")
        print(f"       also matches: {', '.join(extra)}")
        print(f"       Fix: narrow the glob to this variant's own file(s).")
    sys.exit(1)

print(f"  ✓ no variant's glob claims another's artifact "
      f"({aliases} alias pairing(s) allowed; {pairs} overlapping pair(s) checked "
      f"across {len(bysub)} subdir(s); {checked_on_disk} verified against files on disk)")
PY

FAIL=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAIL=1; }
run() {  # <out file> <model dir> <yaml dir>... -> the checker's exit code
  local out="$1" rc=0; shift
  python3 "$T/check.py" "$@" >"$out" 2>&1 || rc=$?
  return "$rc"
}
has() { command grep -qF -- "$2" "$1"; }

# ── 1. the shipped catalog, declaration leg ──────────────────────────────────
# The real model YAMLs (and the optional machine-local layer, which is config, not
# weights) against an EMPTY model dir: the on-disk leg has nothing to read.
mkdir -p "$T/md-empty"
rc=0; run "$T/catalog.out" "$T/md-empty" scripts/lib/profiles/models scripts/lib/profiles-local/models.d || rc=$?
cat "$T/catalog.out"
if [[ $rc -eq 0 ]] && has "$T/catalog.out" "; 0 verified against files on disk)"; then
  ok "the shipped catalog: no variant's glob reaches another's declared file"
else
  bad "the shipped catalog (rc $rc): see the lines above"
fi

# ── 2. fixtures: one model, one subdir, every shape the rule distinguishes ───
#   main-q4   shards declared WITH their sub-directory prefix (relpath, not basename)
#   mmproj    a projector beside the main model under its own narrow glob
#   alias-a/b one artifact under two names: identical `files:`, so allowed
#   byo       a catch-all slot (no files, no hf_repo): its "*.gguf" is by design
#   absent    declared, but its subdir is not in the model dir: skipped, not counted
mkdir -p "$T/fx-ok" "$T/fx-overlap"
cat > "$T/fx-ok/fx.yml" <<'YML'
id: fx-model
weights:
  main-q4:
    local_subdir: fx-gguf
    hf_repo: example/fx-GGUF
    files:
      - UD-Q4_K_XL/fx-UD-Q4_K_XL-00001-of-00002.gguf
      - UD-Q4_K_XL/fx-UD-Q4_K_XL-00002-of-00002.gguf
    verify_glob: "UD-Q4_K_XL/*.gguf"
  mmproj:
    local_subdir: fx-gguf
    hf_repo: example/fx-GGUF
    files: [mmproj-fx-f16.gguf]
    verify_glob: "mmproj*.gguf"
  alias-a:
    local_subdir: fx-gguf
    hf_repo: example/fx-GGUF
    files: [fx-Q8_0.gguf]
    verify_glob: "fx-Q8_0*.gguf"
  alias-b:
    path: fx-gguf
    hf_repo: example/fx-GGUF
    files: [fx-Q8_0.gguf]
    verify_glob: "fx-Q8_0*.gguf"
  byo:
    local_subdir: fx-gguf
    verify_glob: "*.gguf"
  absent:
    local_subdir: fx-absent
    hf_repo: example/fx-absent
    files: [fx-absent.safetensors]
    verify_glob: "*.safetensors"
YML
# The declaration-leg negative: main-q4 widened back to "*.gguf" while mmproj keeps
# "mmproj*.gguf" — different strings, OVERLAPPING globs (the 2026-09-18 regression).
sed 's|verify_glob: "UD-Q4_K_XL/\*.gguf"|verify_glob: "*.gguf"|' "$T/fx-ok/fx.yml" > "$T/fx-overlap/fx.yml"
has "$T/fx-overlap/fx.yml" 'verify_glob: "*.gguf"' && ! has "$T/fx-overlap/fx.yml" 'UD-Q4_K_XL/*.gguf"' \
  || bad "fixture: the overlap edit did not apply"

# Model dirs: md-ok holds exactly the declared files; md-extra adds ONE undeclared
# neighbour that mmproj's glob reaches (the glm dflash2 Q8_0 shape, 2026-09-19).
mkdir -p "$T/md-ok/fx-gguf/UD-Q4_K_XL"
: > "$T/md-ok/fx-gguf/UD-Q4_K_XL/fx-UD-Q4_K_XL-00001-of-00002.gguf"
: > "$T/md-ok/fx-gguf/UD-Q4_K_XL/fx-UD-Q4_K_XL-00002-of-00002.gguf"
: > "$T/md-ok/fx-gguf/mmproj-fx-f16.gguf"
: > "$T/md-ok/fx-gguf/fx-Q8_0.gguf"
cp -r "$T/md-ok" "$T/md-extra"
: > "$T/md-extra/fx-gguf/mmproj-fx-bf16.gguf"

# Positive: every declared file in place, nothing else. 4 variants verified on disk
# (main-q4, mmproj, alias-a, alias-b); byo declares nothing and absent has no subdir.
# The count proves the leg looked: a leg that read nothing would also exit 0.
rc=0; run "$T/ok.out" "$T/md-ok" "$T/fx-ok" || rc=$?
if [[ $rc -eq 0 ]] && has "$T/ok.out" "2 alias pairing(s) allowed;" \
   && has "$T/ok.out" "; 4 verified against files on disk)"; then
  ok "fixture, exact files: passes, 4 variants verified on disk (prefixed shards, alias pair, BYO slot, absent subdir)"
else
  bad "fixture, exact files (rc $rc): $(cat "$T/ok.out")"
fi

# Negative, on-disk leg: the undeclared neighbour must fail, naming that variant and
# that file only.
rc=0; run "$T/extra.out" "$T/md-extra" "$T/fx-ok" || rc=$?
if [[ $rc -eq 1 ]] && has "$T/extra.out" "a verify_glob matches files the variant does not declare" \
   && has "$T/extra.out" "fx-model / mmproj   glob='mmproj*.gguf'" \
   && has "$T/extra.out" "also matches: mmproj-fx-bf16.gguf" \
   && [[ "$(command grep -c '⛔' "$T/extra.out")" -eq 1 ]]; then
  ok "fixture, an undeclared file the glob reaches: fails, naming mmproj and mmproj-fx-bf16.gguf only"
else
  bad "fixture, undeclared neighbour (rc $rc, want 1): $(cat "$T/extra.out")"
fi

# Negative, declaration leg: overlapping globs on two different artifacts.
rc=0; run "$T/overlap.out" "$T/md-empty" "$T/fx-overlap" || rc=$?
if [[ $rc -eq 1 ]] && has "$T/overlap.out" "variants share a (subdir, verify_glob) but are DIFFERENT artifacts" \
   && has "$T/overlap.out" "main-q4's glob MATCHES mmproj's file"; then
  ok "fixture, \"*.gguf\" beside \"mmproj*.gguf\": fails as an overlap"
else
  bad "fixture, overlapping globs (rc $rc, want 1): $(cat "$T/overlap.out")"
fi

# Negative, the loader: a YAML dir with no variants must not read as clean.
mkdir -p "$T/fx-none"
rc=0; run "$T/none.out" "$T/md-ok" "$T/fx-none" || rc=$?
[[ $rc -eq 2 ]] && has "$T/none.out" "nothing was checked" \
  && ok "no variant read: exit 2, not a pass" \
  || bad "empty YAML dir (rc $rc, want 2): $(cat "$T/none.out")"

[[ $FAIL -eq 0 ]] || exit 1
echo "test-weights-glob-distinct: ok"
