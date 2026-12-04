#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard for scripts/engine-pin-bump.sh: syntax, refusal paths, --check is
# write-free against the real repo, and a full write-mode run against a
# synthetic PIN_BUMP_ROOT fixture (spec + display_name + functional compose
# edited; deprecated compose untouched); the printed checklist's boot step and its
# pick line (with no weights on disk: skip the boot; on a fixture root: no pick, exit
# still 0 — the pick itself is test-boot-pick.sh's); step 5's CHANGELOG item, with and
# without a models/<model>/CHANGELOG.md;
# and lineage: a stock/patched engine moving to a release tag gets base_version
# and source_ref (git ls-remote on a local fixture repo: annotated, lightweight,
# missing tag → source_ref: null, --offline, a flavoured tag, trailing comments,
# an option-shaped source), a non-release tag / derivative / digest pin gets a
# checklist step instead, and what the bump writes passes test-engine-lineage's rule.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
S="${ROOT_DIR}/scripts/engine-pin-bump.sh"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export MODEL_DIR="$TMP/no-weights"; mkdir -p "$MODEL_DIR"   # the boot pick reads it: nothing on disk
unset PIN_BUMP_PICK

fail() { echo "ASSERTION FAILED: $1" >&2; exit 1; }

# 1. syntax
bash -n "$S" || fail "bash -n syntax check"

# 2. refusal paths → exit 2
set +e
bash "$S" >/dev/null 2>&1; [[ $? -eq 2 ]] || fail "no-arg should exit 2"
bash "$S" nosuch-engine v1 >/dev/null 2>&1; [[ $? -eq 2 ]] || fail "unknown engine should exit 2"
bash "$S" vllm-stable "$(command grep -m1 '^  spec:' "$ROOT_DIR/scripts/lib/profiles/engines/vllm-stable.yml" | awk '{print $2}' | cut -d: -f2)" >/dev/null 2>&1
[[ $? -eq 2 ]] || fail "no-op (current tag) should exit 2"
out="$(bash "$S" llama-cpp-local sometag 2>&1)"; [[ $? -eq 2 ]] || fail "digest engine w/o digest ref should exit 2"
command grep -qF "'llama-cpp-local' is digest-pinned" <<<"$out" || fail "digest engine w/o digest ref: wrong refusal: $out"
out="$(bash "$S" beellama-local sometag 2>&1)"; [[ $? -eq 2 ]] || fail "an archived engine should exit 2"
command grep -qF "'beellama-local' is archived (scripts/lib/profiles/engines/_archived/beellama-local.yml)" <<<"$out" \
  || fail "an archived engine should be refused as archived: $out"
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
command grep -qF '+  source_ref: null' <<<"$out" || fail "--offline should plan source_ref: null (the guard then refuses it until a human sets it)"
command grep -qF "⚠ source_ref is null in scripts/lib/profiles/engines/vllm-stable.yml" <<<"$out" || fail "a null source_ref should be flagged with the summary"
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
command grep -qF "This rig's pick: none. No vllm-stable slug has complete weights" <<<"$step4" \
  || fail "no weights under MODEL_DIR: checklist step 4 should say to skip the boot: $step4"
command grep -qF "booted none: no vllm-stable slug had complete weights on the rig's disk" <<<"$step4" \
  || fail "checklist step 4 should give the booted text for a skipped boot"
step2="${checklist#*  2. }"; step2="${step2%%  3. *}"
command grep -qF "python3 scripts/check-patches-on-image.py vllm-stable vllm/vllm-openai:v999.0.0-guardtest" <<<"$step2" \
  || fail "checklist step 2 should run check-patches-on-image.py for vllm-stable on the NEW ref: $step2"
step6="${checklist#*  6. }"; step6="${step6%%  7. *}"
command grep -q "test-engine-lineage" <<<"$step6" || fail "checklist step 6 should name test-engine-lineage"
command grep -qF "engine_flags.py record vllm-stable" <<<"$checklist" \
  || fail "vllm-stable has a flag snapshot: the checklist should name engine_flags.py record"
step8="${checklist#*  8. }"
[[ "$step8" != "$checklist" ]] || fail "a null source_ref should get checklist step 8"
command grep -q "⚠ Lineage" <<<"$step8" || fail "checklist step 8 should flag the null source_ref"
command grep -qF "git ls-remote -- https://github.com/vllm-project/vllm 'refs/tags/v999.0.0^{}' refs/tags/v999.0.0" <<<"$step8" \
  || fail "the hand-update hint should name the tag without its flavour, both ^{} and plain"

# 4. write mode against a synthetic fixture root
mkdir -p "$TMP/scripts/lib/profiles/engines" "$TMP/models/fake/compose" "$TMP/models/fake2/compose" \
  "$TMP/models/fakeold/compose" "$TMP/docs" "$TMP/services" "$TMP/c3" "$TMP/scripts/tests"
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
# step 5's CHANGELOG item: fake2 is a second live model with no CHANGELOG; fakeold has a CHANGELOG
# but its only slug is deprecated, so it is no model the bump affects.
cp "$TMP/models/fake/compose/live.yml" "$TMP/models/fake2/compose/live.yml"
cp "$TMP/models/fake/compose/dead.yml" "$TMP/models/fakeold/compose/dead.yml"
printf '# Fakeold changelog\n' > "$TMP/models/fakeold/CHANGELOG.md"
cat > "$TMP/scripts/lib/profiles/compose_registry.py" <<'PYF'
COMPOSE_REGISTRY = {
    "fake/live": {"engine": "fake-engine", "compose_path": "models/fake/compose/live.yml",
                  "status": "experimental"},
    "fake/dead": {"engine": "fake-engine", "compose_path": "models/fake/compose/dead.yml",
                  "status": "deprecated"},
    "fake2/live": {"engine": "fake-engine", "compose_path": "models/fake2/compose/live.yml",
                   "status": "experimental"},
    "fakeold/dead": {"engine": "fake-engine", "compose_path": "models/fakeold/compose/dead.yml",
                     "status": "deprecated"},
}
PYF
# Closed upstream rows move from docs/UPSTREAM.md to docs/UPSTREAM_ARCHIVE.md. A mention of the
# old pin in either must still reach the report, each under its own heading, not as prose.
printf '| [#1](https://example.invalid/1) — fixture | 🟡 Open | live row, on example/fake:v1.0.0 | — |\n' > "$TMP/docs/UPSTREAM.md"
printf '| [#2](https://example.invalid/2) — fixture | ✅ Resolved | archived row, on example/fake:v1.0.0 | — |\n' > "$TMP/docs/UPSTREAM_ARCHIVE.md"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" fake-engine v2.0.0 2>&1)" || fail "fixture write run should exit 0"
up_part="${out#*▸ docs/UPSTREAM.md — }"; up_part="${up_part%%▸ *}"
arc_part="${out#*▸ docs/UPSTREAM_ARCHIVE.md — }"; arc_part="${arc_part%%▸ *}"
[[ "$up_part" != "$out" ]] && command grep -qF "docs/UPSTREAM.md:1:" <<<"$up_part" \
  || fail "the live UPSTREAM.md row naming the old pin is missing from its report heading: $out"
[[ "$arc_part" != "$out" ]] && command grep -qF "docs/UPSTREAM_ARCHIVE.md:1:" <<<"$arc_part" \
  || fail "the archived UPSTREAM_ARCHIVE.md row naming the old pin is missing from its report heading: $out"
command grep -qE "^ +docs/UPSTREAM_ARCHIVE.md +\(" <<<"$out" && fail "the archive was counted as prose instead of listed"
rm -f "$TMP/docs/UPSTREAM.md" "$TMP/docs/UPSTREAM_ARCHIVE.md"
command grep -q "spec: example/fake:v2.0.0" "$TMP/scripts/lib/profiles/engines/fake.yml" || fail "spec not bumped"
command grep -q "display_name: Fake engine v2.0.0" "$TMP/scripts/lib/profiles/engines/fake.yml" || fail "display_name not bumped"
command grep -q "example/fake:v2.0.0" "$TMP/models/fake/compose/live.yml" || fail "functional (experimental) compose not bumped"
command grep -q "example/fake:v1.0.0" "$TMP/models/fake/compose/dead.yml" || fail "deprecated compose must stay untouched"
command grep -q "fake/dead" <<<"$out" || fail "deprecated skip should be listed"
command grep -q "This rig's pick: none could be made" <<<"$out" \
  || fail "a fixture root has no boot picker: step 4 should say so, and the run still exit 0"
command grep -qE "^lineage \(|^  8\. " <<<"$out" && fail "a profile with no lineage: block should get no lineage edit or checklist step"
# checklist step 5's CHANGELOG item: a model with no models/<model>/CHANGELOG.md (every new model) needs
# none, and the step says so; one that has it is named for the dated entry. fakeold's CHANGELOG
# doesn't count: its only slug is deprecated.
step5="${out#*  5. }"; step5="${step5%%  6. *}"
command grep -qF "no models/<model>/CHANGELOG.md entry: no model on fake-engine has one" <<<"$step5" \
  || fail "no live model with a CHANGELOG: step 5 should say none is needed: $step5"
command grep -qF "a dated entry for each" <<<"$step5" && fail "no live model with a CHANGELOG: step 5 still asks for an entry: $step5"
command grep -qF "fakeold" <<<"$step5" && fail "a model whose only slug is deprecated must not be named in step 5: $step5"
printf '# Fake changelog\n' > "$TMP/models/fake/CHANGELOG.md"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" fake-engine v3.0.0 --check --offline 2>&1)" || fail "fixture --check with a CHANGELOG should exit 0: $out"
step5="${out#*  5. }"; step5="${step5%%  6. *}"
command grep -qF "a dated entry for each of the engine's live models that have a CHANGELOG:" <<<"$step5" \
  && command grep -qF "models/fake/CHANGELOG.md" <<<"$step5" \
  || fail "a model with a CHANGELOG: step 5 should name it for the dated entry: $step5"
command grep -qF "(1 other model(s) on fake-engine have no CHANGELOG and need none" <<<"$step5" \
  || fail "fake2 has no CHANGELOG: step 5 should count it among the models that need none: $step5"
command grep -qF "fakeold" <<<"$step5" && fail "a model whose only slug is deprecated must not be named in step 5: $step5"
rm -f "$TMP/models/fake/CHANGELOG.md"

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
[[ "$(command grep -c "org.opencontainers.image.revision" <<<"$out")" == 1 ]] || fail "the revision-label cross-check should print exactly once"
command grep -q "org.opencontainers.image.revision" <<<"${out#*  8. }" || fail "the revision-label cross-check belongs in checklist step 8"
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
command grep -qF '+  source_ref: null' <<<"$out" || fail "a failed tag lookup should plan source_ref: null"
command grep -qF "source_ref is null (no tag v4.0.0 or 4.0.0 at $UP)" <<<"${out#*  8. }" || fail "a failed tag lookup should be checklist step 8"

# 5d. --offline writes base_version and source_ref: null — never the old release's commit, so
#     test-engine-lineage stays red until a human sets it
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v4.0.0 --offline 2>&1)" || fail "--offline bump should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"4.0.0"' ]] || fail "--offline should still write base_version"
[[ "$(lineage_of stock.yml source_ref)" == "null" ]] || fail "--offline must null source_ref, not keep the old release's commit"
command grep -qF "source_ref is null (--offline)" <<<"${out#*  8. }" || fail "--offline should be checklist step 8"
[[ "$(guard_problems stock.yml)" == 1 ]] || fail "the guard should refuse the null source_ref the --offline bump left"

# 5e. a non-release tag: lineage untouched, and the guard says what it must become
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine nightly-abc123 2>&1)" || fail "bump to a non-release tag should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"4.0.0"' ]] || fail "a non-release tag must not touch base_version"
command grep -q "'nightly-abc123' is not a release tag" <<<"${out#*  8. }" || fail "a non-release tag should get a lineage checklist step"
[[ "$(guard_problems stock.yml)" == 1 ]] || fail "the guard should flag a release base_version on a non-release tag"

# 5e2. a flavoured image tag (v5.0.0-cu130) resolves its release's git tag (v5.0.0)
g commit -q --allow-empty -m c5; g tag -a v5.0.0 -m "release 5.0.0"; C5="$(g rev-parse HEAD)"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v5.0.0-cu130 2>&1)" || fail "bump to a flavoured tag should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"5.0.0"' ]] || fail "a flavoured tag's base_version drops the flavour"
[[ "$(lineage_of stock.yml source_ref)" == "\"$C5\"" ]] || fail "a flavoured tag should resolve its release's git tag v5.0.0"
[[ "$(guard_problems stock.yml)" == 0 ]] || fail "test-engine-lineage's rule disagrees with what the bump wrote (v5.0.0-cu130)"

# 5e3. trailing comments on the lineage lines survive the rewrite
sed -i 's/^  base_version: "5.0.0"$/  base_version: "5.0.0"   # kept/; s/^  source_ref: "\([0-9a-f]*\)"$/  source_ref: "\1"  # also kept/' "$ENG/stock.yml"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" stock-engine v2.0.0-cu130 2>&1)" || fail "bump with commented lineage lines should exit 0: $out"
[[ "$(lineage_of stock.yml base_version)" == '"2.0.0"   # kept' ]] || fail "base_version's trailing comment was lost"
[[ "$(lineage_of stock.yml source_ref)" == "\"$C2\"  # also kept" ]] || fail "source_ref's trailing comment was lost"

# 5e4. lineage.source is data, never a git option: a source of --upload-pack=<command> must not
#      run the command, even under --check (it would, without the refusal and the `--`)
engine evil.yml evil-engine '"stock"' example/evil:v1.0.0 '"1.0.0"' "\"$C1\"" "\"--upload-pack=touch $TMP/pwned\""
out="$(cd "$TMP" && PIN_BUMP_ROOT="$TMP" bash "$S" evil-engine v2.0.0 --check 2>&1)" || fail "an option-shaped source should be refused, not crash: $out"
[[ ! -e "$TMP/pwned" ]] || fail "lineage.source ran as a git option (--upload-pack): $out"
command grep -q "refusing lineage.source" <<<"$out" || fail "an option-shaped lineage.source should be refused by name"
command grep -q "git ls-remote" <<<"${out#*  8. }" && fail "step 8 must offer no command built from a refused lineage.source"
command grep -q "no lookup command to offer" <<<"${out#*  8. }" || fail "step 8 should say why it offers no lookup command"

# 5e5. git's stderr that isn't UTF-8 must not crash the lookup, and the report keeps more than
#      its last line (a fake git on PATH; the real one never runs here)
mkdir -p "$TMP/fakegit"
printf '#!/usr/bin/env bash\nprintf "warning: first line\\nfatal: bad \\377\\376 bytes\\n" >&2\nexit 128\n' > "$TMP/fakegit/git"
chmod +x "$TMP/fakegit/git"
got="$(PATH="$TMP/fakegit:$PATH" python3 - "$ROOT_DIR" <<'PY2'
import sys
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles import lineage_pin
sha, why = lineage_pin.resolve_source_ref("https://example.invalid/repo", "v1.0.0")
print(sha, "|", why)
PY2
)" || fail "a non-UTF-8 git error crashed the lookup: $got"
[[ "$got" == "None | "*"exited 128: warning: first line | fatal: bad "* ]] || fail "the lookup should report git's last lines, decoded with replacement: $got"

# 5e6. how git is called: `--` before the source, the transport allow-list, no prompt, C locale
#      (each would leave the refusal as the only defence if it went)
mkdir -p "$TMP/argvgit"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "%s/argv"\nprintf "%%s|%%s|%%s\\n" "$GIT_ALLOW_PROTOCOL" "$GIT_TERMINAL_PROMPT" "$LC_ALL" > "%s/env"\n' "$TMP" "$TMP" > "$TMP/argvgit/git"
chmod +x "$TMP/argvgit/git"
PATH="$TMP/argvgit:$PATH" python3 - "$ROOT_DIR" <<'PY2' >/dev/null || fail "the recording git crashed the lookup"
import sys
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles import lineage_pin
lineage_pin.resolve_source_ref("https://example.invalid/repo", "v1.0.0")
PY2
[[ "$(sed -n 1,3p "$TMP/argv" | tr '\n' ' ')" == "ls-remote -- https://example.invalid/repo " ]] \
  || fail "git ls-remote must get -- before the source: $(tr '\n' ' ' < "$TMP/argv")"
[[ "$(cat "$TMP/env")" == "https:http:git:file|0|C" ]] || fail "git's env should carry the transport allow-list, no prompt and LC_ALL=C: $(cat "$TMP/env")"

# 5e7. step 8's lookup command quotes lineage.source: pasted into a shell, it runs git with the
#      source as ONE argument and runs nothing else
engine quote.yml quote-engine '"stock"' example/quote:v1.0.0 '"1.0.0"' "\"$C1\"" '"https://example.invalid/repo; echo X #"'
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" quote-engine v2.0.0 --check --offline 2>&1)" || fail "quote bump should exit 0: $out"
cmd="$(command grep -m1 -E '^ +git ls-remote -- ' <<<"${out#*  8. }")" || fail "step 8 should print the lookup command: $out"
rm -f "$TMP/argv"
ran="$(cd "$TMP" && PATH="$TMP/argvgit:$PATH" bash -c "$cmd" 2>&1)"
[[ -z "$ran" ]] || fail "the printed command ran something besides git: $ran"
[[ "$(sed -n 3p "$TMP/argv")" == "https://example.invalid/repo; echo X #" ]] || fail "the printed command split or cut lineage.source: $cmd"
[[ "$(sed -n 4,5p "$TMP/argv" | tr '\n' ' ')" == "refs/tags/v2.0.0^{} refs/tags/v2.0.0 " ]] || fail "the printed command's refs are wrong: $cmd"

# 5e8. release -> non-release: base_version stays for a human, the OLD pin's source_ref goes
engine relnr.yml relnr-engine '"stock"' example/relnr:v3.0.0 '"3.0.0"' "\"$C3\"" "\"$UP\""
before="$(md5sum "$ENG/relnr.yml")"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" relnr-engine nightly-def456 --check 2>&1)" || fail "--check release -> non-release should exit 0: $out"
[[ "$(md5sum "$ENG/relnr.yml")" == "$before" ]] || fail "--check must not write"
command grep -qF '+  source_ref: null' <<<"$out" || fail "--check should plan source_ref: null on a release -> non-release bump"
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" relnr-engine nightly-def456 2>&1)" || fail "release -> non-release bump should exit 0: $out"
[[ "$(lineage_of relnr.yml base_version)" == '"3.0.0"' ]] || fail "a non-release bump must not guess base_version"
[[ "$(lineage_of relnr.yml source_ref)" == "null" ]] || fail "a release -> non-release bump must not keep the old release's source_ref"
command grep -q "'nightly-def456' is not a release tag" <<<"${out#*  8. }" || fail "a non-release bump should be checklist step 8"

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
command grep -q "relation derivative): base_version and source_ref describe" <<<"${out#*  8. }" || fail "a derivative bump should get a lineage checklist step"
command grep -q "source_ref is null\|git ls-remote\|refusing" <<<"$out" && fail "a derivative bump must not look its tag up"

# 5h. digest-pinned stock: the digest names no version, so lineage is reported, not edited
engine digest.yml digest-engine '"stock"' "example/dig@sha256:$(printf 'a%.0s' {1..64})" '"b100"' "\"$C1\"" "\"$UP\""
out="$(PIN_BUMP_ROOT="$TMP" bash "$S" digest-engine "example/dig@sha256:$(printf 'b%.0s' {1..64})" 2>&1)" || fail "digest bump should exit 0: $out"
[[ "$(lineage_of digest.yml base_version)" == '"b100"' ]] || fail "a digest bump must not guess base_version"
command grep -q "digest pin): set base_version to the new build" <<<"${out#*  8. }" || fail "a digest-pinned stock bump should make lineage a checklist step"

echo "PASS test-engine-pin-bump"
