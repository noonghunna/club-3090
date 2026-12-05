#!/usr/bin/env bash
# c3-test-tier: unit
# Guard: scripts/ci/catalog_network_check.py, CI's catalog-network-check job (pull requests).
#   1. the gate, on canned catalog_rules.py --json output: a required `fail` fails; only
#      `unchecked` findings pass (with a warning); an advisory fail passes; empty stdout,
#      non-JSON, an empty list, findings without rule/level/state, and a non-zero exit all
#      fail, and so does a level or state it doesn't know. Without --strict catalog_rules
#      exits 0 on its own findings, so this is the gate,
#      and "printed nothing" (no PyYAML) must never read as clean.
#   2. what a change selects, on a fixture repo: a model profile -> every live slug on that
#      model; a compose -> its live slug; a registry edit -> the entries that changed; an
#      engine profile -> that engine by its `id:`; deprecated slugs and docs select nothing.
#   3. end to end with a stub checker (run in parallel): a failing slug fails the job and is
#      named, every target reports once and in order; a checker that crashes fails the job.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CN="$ROOT/scripts/ci/catalog_network_check.py"
FAILS=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAILS=$((FAILS + 1)); }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
python3 -c 'import yaml' 2>/dev/null || { echo "test-ci-catalog-network-check: skipped (needs PyYAML)"; exit 0; }

# ── 1. the gate ─────────────────────────────────────────────────────────────
judge() {  # <rc> <stdin text> <want rc> <fixed string> <label>
  local out rc
  out="$(printf '%s' "$2" | python3 "$CN" --judge "$1" 2>&1)"; rc=$?
  if [[ "$rc" == "$3" ]] && command grep -qF -- "$4" <<<"$out"; then ok "$5"
  else bad "$5 (rc=$rc, want $3 and '$4'): $out"; fi
}
F() { printf '{"rule": "%s", "level": "%s", "state": "%s", "message": "%s", "doc": "d"}' "$@"; }
judge 0 "[$(F weights-download required fail 'x/y does not resolve (HTTP 401)'), $(F status-header required pass ok)]" \
  1 "FAIL weights-download: x/y does not resolve (HTTP 401)" "a required fail blocks"
judge 0 "[$(F weights-download required unchecked 'rate-limited (HTTP 429)'), $(F image-anonymous required unchecked 'timed out')]" \
  0 "warn weights-download unchecked: rate-limited (HTTP 429)" "only unchecked findings pass, with a warning"
judge 0 "[$(F restart-knob advisory fail 'advice'), $(F status-header required pass ok)]" \
  0 "ok (2 findings, no required failure)" "an advisory fail does not block"
judge 0 "" 1 "printed nothing" "empty stdout blocks (no false clean)"
judge 0 "   " 1 "printed nothing" "whitespace stdout blocks"
judge 0 "[skipped]" 1 "did not print JSON" "non-JSON blocks"
judge 0 "[]" 1 "no findings list" "an empty findings list blocks"
judge 0 '[{"rule": "x"}]' 1 "without rule/level/state" "findings without level/state block"
judge 2 "[$(F status-header required pass ok)]" 1 "exited 2" "a non-zero exit blocks, whatever it printed"
judge 0 "[$(F weights-download required skipped 'new state'), $(F status-header required pass ok)]" \
  1 "unknown level/state 'required'/'skipped'" "a state the gate doesn't know blocks"
judge 0 "[$(F weights-download blocking pass ok)]" 1 "unknown level/state 'blocking'/'pass'" "a level the gate doesn't know blocks"

# ── 2. what a change selects ───────────────────────────────────────────────
R="$T/repo"; git init -q -b master "$R"
mkdir -p "$R/scripts/lib/profiles/models" "$R/scripts/lib/profiles/engines" \
  "$R/models/m1/e1/compose/single/q" "$R/models/m2/e1/compose/single/q"
cat >"$R/scripts/lib/profiles/registry.yaml" <<'Y'
schema: 1
entries:
  e1/slug-a:
    model: m1
    engine: e1
    compose_path: models/m1/e1/compose/single/q/a.yml
    status: production
    status_note: null
  e1/slug-b:
    model: m2
    engine: e1
    compose_path: models/m2/e1/compose/single/q/b.yml
    status: experimental
    status_note: null
  e1/slug-old:
    model: m1
    engine: e1
    compose_path: models/m1/e1/compose/single/q/old.yml
    status: deprecated
    status_note: null
defaults: {}
Y
printf 'id: m1\nweights:\n  q:\n    hf_repo: org/m1\n' >"$R/scripts/lib/profiles/models/m1.yml"
printf 'id: m2\nweights:\n  q:\n    hf_repo: org/m2\n' >"$R/scripts/lib/profiles/models/m2.yml"
printf 'id: e1-real-id\ninstall:\n  spec: x/y:v1\n' >"$R/scripts/lib/profiles/engines/e1.yml"
for c in m1/e1/compose/single/q/a.yml m2/e1/compose/single/q/b.yml m1/e1/compose/single/q/old.yml; do
  echo "services: {}" >"$R/models/$c"
done
echo docs >"$R/README.md"
git -C "$R" add -A && git -C "$R" commit -q -m base
BASE="$(git -C "$R" rev-parse HEAD)"
branch() { git -C "$R" checkout -q -B "$1" "$BASE"; }
commit() { git -C "$R" add -A && git -C "$R" commit -q -m "$1"; }
sel() { python3 "$CN" --root "$R" --base "$BASE" --list 2>&1 | command grep -E $'^(slug|engine)\t' | tr '\t' ' ' | sort | tr '\n' ';'; }
expect_sel() {  # <want> <label>
  local got; got="$(sel)"
  [[ "$got" == "$1" ]] && ok "$2" || bad "$2: want '$1', got '$got'"
}

branch model; printf '    revision: abc\n' >>"$R/scripts/lib/profiles/models/m1.yml"; commit model
expect_sel "slug e1/slug-a;" "a model profile selects its live slugs, not the deprecated one"
branch compose; echo "# edit" >>"$R/models/m2/e1/compose/single/q/b.yml"; commit compose
expect_sel "slug e1/slug-b;" "a compose selects the slug that uses it"
branch registry
python3 - "$R/scripts/lib/profiles/registry.yaml" <<'PY'
import sys; p = sys.argv[1]; s = open(p, encoding="utf-8").read()
s = s.replace("status: experimental\n    status_note: null", "status: experimental\n    status_note: renamed")
s = s.replace("status: deprecated\n    status_note: null", "status: deprecated\n    status_note: gone")
open(p, "w", encoding="utf-8").write(s)
PY
commit registry
expect_sel "slug e1/slug-b;" "a registry edit selects the live entries that changed, not the deprecated one"
out="$(python3 "$CN" --root "$R" --base "$BASE" --list 2>&1)"
command grep -qF "e1/slug-old: deprecated, not checked" <<<"$out" && ok "a deprecated entry's change is noted, not checked" \
  || bad "deprecated note missing: $out"
branch engine; printf '# pin bump\n' >>"$R/scripts/lib/profiles/engines/e1.yml"; commit engine
expect_sel "engine e1-real-id;" "an engine profile selects that engine by its id: field"
branch archive; mkdir -p "$R/scripts/lib/profiles/engines/_archived"
git -C "$R" mv scripts/lib/profiles/engines/e1.yml scripts/lib/profiles/engines/_archived/e1.yml; commit archive
expect_sel "" "an engine moved to engines/_archived/ selects nothing (its image may be gone)"
out="$(python3 "$CN" --root "$R" --base "$BASE" --list 2>&1)"
command grep -qF "scripts/lib/profiles/engines/_archived/e1.yml: archived engine, not checked" <<<"$out" \
  && ok "an archived engine is noted, not checked" || bad "archived note missing: $out"
branch docs; echo more >>"$R/README.md"; commit docs
out="$(python3 "$CN" --root "$R" --base "$BASE" 2>&1)"; rc=$?
[[ $rc == 0 ]] && command grep -qF "no catalog changes" <<<"$out" && ok "a docs-only change checks nothing and passes" \
  || bad "docs-only: rc=$rc $out"
branch removed; git -C "$R" rm -q models/m2/e1/compose/single/q/b.yml; commit removed
expect_sel "" "a deleted compose selects nothing"

# ── 3. end to end with a stub checker ───────────────────────────────────────
branch e2e; echo "# edit" >>"$R/models/m1/e1/compose/single/q/a.yml"
echo "# edit" >>"$R/models/m2/e1/compose/single/q/b.yml"; commit e2e
out="$(python3 "$CN" --root "$R" --base "$BASE" 2>&1)"; rc=$?
[[ $rc == 1 ]] && command grep -qF "== slug e1/slug-a: FAIL" <<<"$out" && command grep -qF "exited 2" <<<"$out" \
  && ok "a checker that cannot run (here: missing) fails the job" || bad "missing checker: rc=$rc $out"
cat >"$R/scripts/lib/profiles/catalog_rules.py" <<'PY'
import json, sys
slug = sys.argv[sys.argv.index("--slug") + 1]
state = "fail" if slug == "e1/slug-b" else "pass"
print(json.dumps([{"rule": "weights-download", "level": "required", "state": state, "message": slug, "doc": ""}]))
PY
out="$(python3 "$CN" --root "$R" --base "$BASE" 2>&1)"; rc=$?
[[ $rc == 1 ]] && command grep -qF "== slug e1/slug-a: ok" <<<"$out" && command grep -qF "== slug e1/slug-b: FAIL" <<<"$out" \
  && command grep -qF "1 failed: slug e1/slug-b" <<<"$out" \
  && ok "end to end: the failing slug fails the job and is named; the passing one is ok" || bad "e2e: rc=$rc $out"
order="$(command grep -o '^== slug [^:]*' <<<"$out" | tr '\n' ';')"
[[ "$order" == "== slug e1/slug-a;== slug e1/slug-b;" ]] && ok "each target reports once, in order, from the parallel pool" \
  || bad "parallel report order: '$order'"

if (( FAILS )); then echo "test-ci-catalog-network-check: FAILED ($FAILS)" >&2; exit 1; fi
echo "test-ci-catalog-network-check: ok"
