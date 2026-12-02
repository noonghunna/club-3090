#!/usr/bin/env bash
# Guard for scripts/engine-pin-bump.sh: syntax, refusal paths, --check is
# write-free against the real repo, and a full write-mode run against a
# synthetic PIN_BUMP_ROOT fixture (spec + display_name + functional compose
# edited; deprecated compose untouched); the printed checklist's boot step;
# and lineage: a stock/patched engine moving to a release tag gets base_version
# and source_ref (git ls-remote on a local fixture repo: annotated, lightweight,
# missing tag, --offline), a non-release tag / derivative / digest pin gets a
# note instead, and what the bump writes passes test-engine-lineage's rule.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
S="${ROOT_DIR}/scripts/engine-pin-bump.sh"

fail() { echo "ASSERTION FAILED: $1" >&2; exit 1; }

# 1. syntax
bash -n "$S" || fail "bash -n syntax check"

# 2. refusal paths → exit 2
set +e
bash "$S" >/dev/null 2>&1; [[ $? -eq 2 ]] || fail "no-arg should exit 2"
bash "$S" nosuch-engine v1 >/dev/null 2>&1; [[ $? -eq 2 ]] || fail "unknown engine should exit 2"
bash "$S" vllm-stable "$(command grep -m1 '^  spec:' "$ROOT_DIR/scripts/lib/profiles/engines/vllm-stable.yml" | awk '{print $2}' | cut -d: -f2)" >/dev/null 2>&1
[[ $? -eq 2 ]] || fail "no-op (current tag) should exit 2"
bash "$S" beellama-local sometag >/dev/null 2>&1; [[ $? -eq 2 ]] || fail "digest engine w/o digest ref should exit 2"
set -e

# 3. --check against the real repo: exits 0, plans the engine yml, writes nothing
#    (--offline: vllm-stable is stock, so without it the run would ask GitHub for the tag)
# ⚠️ The write-check SNAPSHOTS the file around the --check call. It used to assert
# `git diff --quiet` on it, which conflates "the script wrote to this file" with
# "the working tree is dirty for ANY reason" — so it red-flagged every engine-pin
# bump PR while the (legitimate, intended) spec: edit was still uncommitted. The
# snapshot measures what the assertion actually means and works in a dirty tree.
ENGINE_YML="$ROOT_DIR/scripts/lib/profiles/engines/vllm-stable.yml"
before_hash="$(md5sum "$ENGINE_YML" | awk '{print $1}')"
out="$(bash "$S" vllm-stable v999.0.0-guardtest --check --offline 2>&1)" || fail "--check should exit 0"
command grep -q "would edit" <<<"$out" || fail "--check output should say 'would edit'"
command grep -q "engines/vllm-stable.yml" <<<"$out" || fail "--check should plan the engine yml"
command grep -q "v999.0.0-guardtest" <<<"$out" || fail "--check should show the new tag"
command grep -qF '+  base_version: "999.0.0"' <<<"$out" || fail "--check should plan vllm-stable's lineage.base_version (a stock engine on a release tag)"
command grep -qF "source_ref NOT updated (--offline)" <<<"$out" || fail "--offline should report source_ref for a hand update"
after_hash="$(md5sum "$ENGINE_YML" | awk '{print $1}')"
[[ "$before_hash" == "$after_hash" ]] || fail "--check must not modify the engine yml"

# The printed checklist's boot step: one slug, bench.sh FIRST on the fresh boot, then
# verify-full on the same boot; no verify-stress, no quality-test, no high-ctx NIAH.
checklist="${out#*remaining checklist}"
[[ "$checklist" != "$out" ]] || fail "no remaining-checklist section in the report"
step4="${checklist#*  4. }"; step4="${step4%%  5. *}"
command grep -q "bench.sh" <<<"$step4" || fail "checklist step 4 should run bench.sh"
[[ "${step4%%verify-full*}" == *bench.sh* ]] || fail "checklist step 4 must run bench.sh BEFORE verify-full"
command grep -q "same boot" <<<"$step4" || fail "checklist step 4: verify-full runs on the same boot as bench.sh"
command grep -q "weights are" <<<"$step4" || fail "checklist step 4 should name the one-slug rule (weights already on disk)"
command grep -q "NIAH" <<<"$checklist" && fail "checklist still asks for a high-ctx NIAH"
command grep -q "3 warm-up requests" <<<"$checklist" && fail "checklist still asks for hand warm-ups (bench.sh runs its own)"
command grep -q "No verify-stress, no quality-test" <<<"$step4" || fail "checklist step 4 should rule out verify-stress and quality-test"

# 4. write mode against a synthetic fixture root
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/scripts/lib/profiles/engines" "$TMP/models/fake/compose" "$TMP/docs" "$TMP/services" "$TMP/c3" "$TMP/scripts/tests"
cat > "$TMP/scripts/lib/profiles/engines/fake.yml" <<'YML'
schema_version: 1
id: fake-engine
display_name: Fake engine v1.0.0 (guard fixture)
install:
  method: docker_image
  spec: example/fake:v1.0.0
YML
cat > "$TMP/models/fake/compose/live.yml" <<'YML'
services:
  fake:
    image: ${FAKE_IMAGE:-example/fake:v1.0.0}
YML
cat > "$TMP/models/fake/compose/dead.yml" <<'YML'
services:
  fake:
    image: ${FAKE_IMAGE:-example/fake:v1.0.0}
YML
cat > "$TMP/scripts/lib/profiles/compose_registry.py" <<'PYF'
COMPOSE_REGISTRY = {
    "fake/live": {"engine": "fake-engine", "compose_path": "models/fake/compose/live.yml",
                  "status": "experimental"},
    "fake/dead": {"engine": "fake-engine", "compose_path": "models/fake/compose/dead.yml",
                  "status": "deprecated"},
}
PYF
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" fake-engine v2.0.0 2>&1)" || fail "fixture write run should exit 0"
command grep -q "spec: example/fake:v2.0.0" "$TMP/scripts/lib/profiles/engines/fake.yml" || fail "spec not bumped"
command grep -q "display_name: Fake engine v2.0.0" "$TMP/scripts/lib/profiles/engines/fake.yml" || fail "display_name not bumped"
command grep -q "example/fake:v2.0.0" "$TMP/models/fake/compose/live.yml" || fail "functional (experimental) compose not bumped"
command grep -q "example/fake:v1.0.0" "$TMP/models/fake/compose/dead.yml" || fail "deprecated compose must stay untouched"
command grep -q "fake/dead" <<<"$out" || fail "deprecated skip should be listed"
command grep -q "lineage" <<<"$out" && fail "a profile with no lineage: block should get no lineage edit or note"

# 5. lineage (scripts/lib/profiles/lineage_pin.py): a stock/patched engine moving to a
#    release tag gets base_version from the tag and source_ref from `git ls-remote` on
#    lineage.source. The source is a local repo here, so the real lookup runs offline.
UP="$TMP/upstream"; mkdir -p "$UP"
g() {  # the fixture repo ignores the user's git config (signing, hooks, default branch)
  GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$UP" -c user.name=fixture \
    -c user.email=fixture@example.invalid -c commit.gpgsign=false -c tag.gpgsign=false "$@"
}
g init -q -b main
g commit -q --allow-empty -m c1; C1="$(g rev-parse HEAD)"
g commit -q --allow-empty -m c2; g tag -a v2.0.0 -m "release 2.0.0"   # annotated
C2="$(g rev-parse HEAD)"; T2="$(g rev-parse v2.0.0)"
g commit -q --allow-empty -m c3; g tag v3.0.0                         # lightweight
C3="$(g rev-parse HEAD)"
[[ "$T2" != "$C2" ]] || fail "fixture: the annotated tag's object should differ from its commit"

ENG="$TMP/scripts/lib/profiles/engines"
engine() {  # engine <file> <id> <relation> <spec> <base_version> <source_ref> <source>
  cat > "$ENG/$1" <<YML
schema_version: 1
id: $2
display_name: Lineage fixture $4
lineage:
  relation: $3
  base: "vllm"
  base_version: $5
  source: $7
  source_ref: $6
  chain: []
  delta: null
install:
  method: docker_image
  spec: $4
YML
}
lineage_of() { sed -n "s/^  $2: //p" "$ENG/$1"; }
# bump ↔ guard agreement: what engine-pin-bump.sh wrote must pass test-engine-lineage's rule
guard_problems() {
  python3 - "$ROOT_DIR" "$ENG/$1" <<'PY'
import sys, yaml
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles import lineage_pin
t = open(sys.argv[2], encoding="utf-8").read(); d = yaml.safe_load(t)
print(len(lineage_pin.check(d["lineage"], d["install"], t)[1]))
PY
}

# 5a. annotated tag: the peeled commit wins over the tag object
engine stock.yml stock-engine '"stock"' example/stock:v1.0.0 '"1.0.0"' "\"$C1\"" "\"$UP\""
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v2.0.0 2>&1)" || fail "stock bump to an annotated tag should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"2.0.0"' ]] || fail "base_version not set from the tag v2.0.0"
[[ "$(lineage_of stock.yml source_ref)" == "\"$C2\"" ]] || fail "source_ref should be v2.0.0's commit (peeled), not the tag object"
command grep -qF "git tag v2.0.0 at $UP (peeled)" <<<"$out" || fail "the report should say where source_ref came from"
command grep -q "org.opencontainers.image.revision" <<<"$out" || fail "a resolved source_ref should come with the revision-label cross-check"
[[ "$(guard_problems stock.yml)" == 0 ]] || fail "test-engine-lineage's rule disagrees with what the bump wrote (v2.0.0)"

# 5b. lightweight tag: the tag IS the commit
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v3.0.0 2>&1)" || fail "stock bump to a lightweight tag should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"3.0.0"' ]] || fail "base_version not set from the tag v3.0.0"
[[ "$(lineage_of stock.yml source_ref)" == "\"$C3\"" ]] || fail "source_ref should be the lightweight tag v3.0.0's commit"

# 5c. --check with a tag the source lacks: exit 0, nothing written, source_ref reported
before="$(md5sum "$ENG/stock.yml")"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v4.0.0 --check 2>&1)" || fail "--check with an unknown upstream tag should exit 0: $out"
[[ "$(md5sum "$ENG/stock.yml")" == "$before" ]] || fail "--check must not write the lineage"
command grep -qF '+  base_version: "4.0.0"' <<<"$out" || fail "--check should show the base_version it would write"
command grep -qF "source_ref NOT updated (no tag v4.0.0 or 4.0.0 at $UP)" <<<"$out" || fail "a failed tag lookup should be reported for a hand update"

# 5d. --offline writes base_version and leaves source_ref for a hand update
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v4.0.0 --offline 2>&1)" || fail "--offline bump should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"4.0.0"' ]] || fail "--offline should still write base_version"
[[ "$(lineage_of stock.yml source_ref)" == "\"$C3\"" ]] || fail "--offline must leave source_ref alone"
command grep -qF "source_ref NOT updated (--offline)" <<<"$out" || fail "--offline should report source_ref for a hand update"

# 5e. a non-release tag: lineage untouched, and the guard says what it must become
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine nightly-abc123 2>&1)" || fail "bump to a non-release tag should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"4.0.0"' ]] || fail "a non-release tag must not touch base_version"
command grep -q "'nightly-abc123' is not a release tag" <<<"$out" || fail "a non-release tag should get a lineage note"
[[ "$(guard_problems stock.yml)" == 1 ]] || fail "the guard should flag a release base_version on a non-release tag"

# 5f. patched, unquoted values: rewritten quoted (the loader refuses an unquoted version)
engine patched.yml patched-engine patched example/patched:v1.0.0 1.0.0 "$C1" "$UP"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" patched-engine v3.0.0 2>&1)" || fail "patched bump should exit 0: $out"
[[ "$(lineage_of patched.yml base_version)" == '"3.0.0"' ]] || fail "a patched engine's base_version should follow its release tag"
[[ "$(lineage_of patched.yml source_ref)" == "\"$C3\"" ]] || fail "a patched engine's source_ref should be resolved"

# 5g. derivative: its lineage is its own build — no edit, no lookup, a note
engine deriv.yml deriv-engine derivative example/deriv:v1.0.0 '"0.9.0"' "\"$C1\"" "\"$TMP/no-such-repo\""
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" deriv-engine v2.0.0 2>&1)" || fail "derivative bump should exit 0: $out"
[[ "$(lineage_of deriv.yml base_version)" == '"0.9.0"' ]] || fail "a derivative's base_version must not be edited"
[[ "$(lineage_of deriv.yml source_ref)" == "\"$C1\"" ]] || fail "a derivative's source_ref must not be edited"
command grep -q "relation derivative:" <<<"$out" || fail "a derivative bump should get a lineage note"
command grep -q "NOT updated\|git ls-remote" <<<"$out" && fail "a derivative bump must not look its tag up"

# 5h. digest-pinned stock: the digest names no version, so lineage is reported, not edited
engine digest.yml digest-engine '"stock"' "example/dig@sha256:$(printf 'a%.0s' {1..64})" '"b100"' "\"$C1\"" "\"$UP\""
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" digest-engine "example/dig@sha256:$(printf 'b%.0s' {1..64})" 2>&1)" || fail "digest bump should exit 0: $out"
[[ "$(lineage_of digest.yml base_version)" == '"b100"' ]] || fail "a digest bump must not guess base_version"
command grep -q "digest-pinned stock engine" <<<"$out" || fail "a digest-pinned stock bump should say lineage needs hands"

echo "PASS test-engine-pin-bump"
