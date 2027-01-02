#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard for scripts/strata-pin-bump.sh: the one-command bump for the strata and strata-maya engines.
#
# Every case runs on a COPY of the working tree, with stubs for `docker` and `gh` on PATH and for
# engine_config_reads.py, so nothing is pulled, run or booted: the boot cases replace switch.sh,
# bench.sh, verify-full.sh and verify-stress.sh in the copy with stubs that log their calls.
# MODEL_DIR is a fixture dir (weights rotate on a real rig). What it holds:
#   - a full --no-boot bump edits exactly the files the pin lives in, with the right values, and
#     records the settings evidence; docs/UPSTREAM.md, which carries no pin, stays byte-identical;
#   - --check writes nothing;
#   - a no-op, a mislabelled image, a changed interface in the image (each check) and a checkout
#     on master are refused or failed with nothing written;
#   - every edit target that doesn't match exactly once refuses BEFORE anything is written, so a
#     changed format can't leave a stale pin line under a successful run;
#   - the boot: bench.sh FIRST on the fresh boot, then verify-full on the same boot, never
#     verify-stress; --force only when the slug's status needs it; the booted model in the summary
#     and the `booted` field; a failed bench, or one that measured nothing, fails the bump; the
#     shell's bench/verify knobs never reach them. The slug is --slug's, else the one-slug rule's
#     pick (scripts/lib/boot_pick.py) from the fixture MODEL_DIR; with no weights there, no boot and
#     the `booted` field says why; with weights only for a dual/multi slug, no boot on fewer GPUs
#     than it needs, or when CUDA_VISIBLE_DEVICES selects fewer (the `booted` field gives the
#     count; CLUB3090_FAKE_GPUS fakes it, and `nvidia-smi` on PATH is a stub that logs and
#     fails), the boot on enough; a MODEL_DIR that isn't there, or isn't set, refuses.
#     --family is retired (refused). bench.sh's and preflight.sh's output formats the boot
#     reads are pinned.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
unset GGUF_FILE DRAFT_FILE MMPROJ_FILE PIN_BUMP_PICK CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES

fail() { echo "ASSERTION FAILED: $1" >&2; exit 1; }
pass=0
ok() { pass=$((pass + 1)); }

bash -n "$ROOT_DIR/scripts/strata-pin-bump.sh" || fail "bash -n"
python3 -m py_compile "$ROOT_DIR/scripts/lib/strata_pin_bump.py" || fail "py_compile"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export MODEL_DIR="$TMP/models"; mkdir -p "$MODEL_DIR"   # no weights unless a case puts them there
PRISTINE="$TMP/pristine"
mkdir -p "$PRISTINE"
# tracked + new (not ignored) files: the working tree as it stands, uncommitted edits included
(cd "$ROOT_DIR" && git ls-files -co --exclude-standard -z | tar --null -T - -cf -) | tar -xf - -C "$PRISTINE"
cat > "$PRISTINE/scripts/lib/profiles/engine_config_reads.py" <<'PY'
import os, pathlib, sys
pathlib.Path(os.environ["STUB_DIR"], "recorded").write_text(" ".join(sys.argv[1:]))
print("  ✓ stub: recorded")
PY

mkdir -p "$TMP/bin"
cat > "$TMP/bin/docker" <<'SH'
#!/usr/bin/env bash
# stub docker: answers from $STUB_DIR; anything unexpected fails loudly
case "$1" in
  pull)  echo "Digest: $(cat "$STUB_DIR/digest")"; echo "Status: Downloaded newer image for $2" ;;
  image) cat "$STUB_DIR/inspect.json" ;;
  inspect) echo "${STUB_IMAGE:-$(cat "$STUB_DIR/ref")}" ;;   # the booted container's image
  stop|rm) echo "$1 $2" >> "$STUB_DIR/calls" ;;
  run)   case "$*" in
           *"strata launch --help"*) cat "$STUB_DIR/launch-help.txt" ;;
           *"entrypoint.sh"*)        cat "$STUB_DIR/entrypoint.sh" ;;
           *"save-chats"*)           cat "$STUB_DIR/save-chats.txt" ;;
           *"strata-inkling"*)       cat "$STUB_DIR/inkling-help.txt" ;;
           *"glimmer_family"*)       cat "$STUB_DIR/glimmer-kv.txt" ;;
           *"WEB_SETTINGS_KEYS"*)    cat "$STUB_DIR/carried.txt" ;;
           *"--help 2>&1"*)          cat "$STUB_DIR/engine-help.txt" ;;
           *"maya.MODELS"*)          cat "$STUB_DIR/maya-models.json" ;;
           *) echo "stub docker: unexpected run $*" >&2; exit 97 ;;
         esac ;;
  *)     echo "stub docker: unexpected $*" >&2; exit 97 ;;
esac
SH
cat > "$TMP/bin/gh" <<'SH'
#!/usr/bin/env bash
case "$*" in
  *"/commits/"*)  cat "$STUB_DIR/commit" ;;
  *"/releases"*)  cat "$STUB_DIR/releases.json" ;;
  *) echo "stub gh: unexpected $*" >&2; exit 97 ;;
esac
SH
# stub nvidia-smi: no case reads the real one; the GPU cases fake the count with CLUB3090_FAKE_GPUS
printf '#!/usr/bin/env bash\necho "nvidia-smi $*" >> "%s/nvidia-smi.log"\nexit 9\n' "$TMP" > "$TMP/bin/nvidia-smi"
: > "$TMP/nvidia-smi.log"
chmod +x "$TMP/bin/docker" "$TMP/bin/gh" "$TMP/bin/nvidia-smi"
fake_gpus() { local i s=""; for ((i = 0; i < $1; i++)); do s+="${s:+,}$i:RTX_3090:24576:8.6"; done; printf '%s' "$s"; }

COMMIT=1234567890abcdef1234567890abcdef12345678
DIGEST=sha256:$(printf 'a%.0s' {1..64})
TODAY="$(date +%F)"

# stubs <engine> <version>: a consistent fake release in $STUB_DIR
stubs() {
  local engine="$1" ver="$2" repo
  STUB_DIR="$TMP/stub-$RANDOM$RANDOM"; mkdir -p "$STUB_DIR"; export STUB_DIR
  echo "$DIGEST" > "$STUB_DIR/digest"
  echo "$COMMIT" > "$STUB_DIR/commit"
  if [[ "$engine" == strata ]]; then repo=ghcr.io/niko1221/strata; else repo=ghcr.io/noonghunna/strata-maya-club3090; fi
  echo "$repo@$DIGEST" > "$STUB_DIR/ref"
  cat > "$STUB_DIR/inspect.json" <<JSON
{"RepoDigests": ["$repo@$DIGEST"], "Config": {"Labels": {
  "org.opencontainers.image.version": "$ver", "com.strata.engine": "9.9.8-linux-x86_64-cuda-cuda13",
  "club3090.upstream.revision": "$COMMIT", "org.opencontainers.image.revision": "fedcba9876543210fedcba9876543210fedcba98",
  "club3090.cuda_architectures": "75;80;86;89;120"}}}
JSON
  cat > "$STUB_DIR/launch-help.txt" <<'TXT'
usage: strata launch [-h] [--context SIZE] [--kv FORMAT] [--vision off|on|gpu|cpu]
  --context SIZE        context window: 32k, 64k, 128k, 256k or a number of tokens
  --kv FORMAT           conversation memory format: int8 (default), q4_0 (half
                        the memory), k8v4, fp16
  --vision off|on|gpu|cpu
                        let the model read pictures
TXT
  cat > "$STUB_DIR/engine-help.txt" <<'TXT'
  --kv fp16|int8       KV storage
  --spec N             the MTP drafter's verify window: how many tokens it proposes per check (setup
                       writes 4; --suffix-draft lets it grow by 2, up to 8, where a repeat is likely)
  --suffix-draft       grow the window where a repeat is likely
TXT
  cat > "$STUB_DIR/inkling-help.txt" <<'TXT'
strata-inkling 9.9.8 - Unified Inkling-2-Mini Shape Engine
  --selfcheck [--native PATH] [--kv auto|fp16|fp8|k8v8|k8v4]
  --serve --native PATH [--max-context N] [--parallel 1..64] [--kv auto|fp16|fp8|k8v8|k8v4] [--kv-offload auto|on|off] [--draft auto|dspark|off]
TXT
  echo 'KV: auto fp16 q8_0 q5_0 q4_1 nvfp4 q4_0' > "$STUB_DIR/glimmer-kv.txt"   # glimmer_family.KV_FORMATS, 0.2.38
  printf '%s\n' 'm="${MODEL:-}"' 'f="$FAMILY"' 'p="${MODEL_PATH:-}"' 'c="${CONTEXT:-}"' 'k="${KV:-}"' \
    'v="${VISION:-}"' 'g="${GPUS:-}"' 'r="${PRESET:-}"' 'a="${API_KEY:-}"' > "$STUB_DIR/entrypoint.sh"
  printf 'save-chats %s\n' --conversation-spill-mib STRATA_HY4_FLASH_SESSION_DIR --conversation-cache-gb > "$STUB_DIR/save-chats.txt"
  printf '%s\n' 'carried: reasoning_budget_tokens fit_max_tokens conversation_cache_gb aliases idle_unload_s' \
    'carried sampling: temperature top_p top_k min_p' > "$STUB_DIR/carried.txt"   # runner.py WEB_SETTINGS_KEYS (part), WEB_SAMPLING_KEYS, 0.2.47
  echo '["EXL3-3.05bpw", "Maya-L", "Maya-M", "Maya-S-v2-IQ2_XXS", "Maya-S24"]' > "$STUB_DIR/maya-models.json"
  local rtag="v${ver#v}"
  cat > "$STUB_DIR/releases.json" <<JSON
[{"tag_name": "$rtag", "published_at": "2099-01-03T00:00:00Z"},
 {"tag_name": "v9.9.7", "published_at": "2099-01-02T00:00:00Z"},
 {"tag_name": "v-draft", "published_at": "2099-01-02T12:00:00Z", "draft": true},
 {"tag_name": "OLDTAG", "published_at": "2099-01-01T00:00:00Z"}]
JSON
}

# fresh <branch>: a copy of the pristine tree, as a git checkout on <branch>; echoes its path
fresh() {
  local d="$TMP/case-$RANDOM$RANDOM"
  cp -a "$PRISTINE" "$d"
  git -C "$d" init -q -b "${1:-pin-test}"
  echo "$d"
}
bump() {  # bump <root> <args...>: runs the script against <root>; output in $OUT, exit in $RC
  local root="$1"; shift
  set +e
  # COMPOSE_BIN=: — belt and braces: were a stub missing, switch.sh could not start a container.
  # TMPDIR: the bump's log dirs land under $TMP, which the trap removes.
  OUT="$(COMPOSE_BIN=: TMPDIR="$TMP" PATH="$TMP/bin:$PATH" STRATA_PIN_BUMP_ROOT="$root" PIN_BUMP_ROOT="$root" \
         bash "$root/scripts/strata-pin-bump.sh" "$@" 2>&1)"
  RC=$?
  set -e
}
# (switch.sh, bench.sh, verify-full.sh and verify-stress.sh are the boot stubs, never a bump's edit)
changed() { diff -rq "$PRISTINE" "$1" -x .git -x __pycache__ -x .mutant -x .orig -x switch.sh -x bench.sh \
  -x verify-full.sh -x verify-stress.sh | sed -E "s#^Files $PRISTINE/(.*) and .* differ\$#\\1#" | sort; }
old_field() {  # old_field <engine> <n>: field n of the pin-current line in the pristine tree
  sed -n 's/^  # pin-current: //p' "$PRISTINE/scripts/lib/profiles/engines/$1.yml" | awk -F ' · ' -v n="$2" '{print $n}'
}

bumped_composes() {  # bumped_composes <root> <engine dir> <image variable>: the composes a bump repoints.
  # A compose only deprecated slugs run keeps its image (engine-pin-bump.sh skips it).
  (cd "$1" && LC_ALL=C comm -23 <(command grep -l "$3:-" models/*/"$2"/compose/*/*/*.yml | LC_ALL=C sort) \
    <(PYTHONPATH=scripts/lib/profiles PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY' | LC_ALL=C sort
import compose_registry
entries = compose_registry.get_registry().values()
live = {e["compose_path"] for e in entries if e["status"] != "deprecated"}
print("\n".join({e["compose_path"] for e in entries} - live))
PY
    ))
}

# ── 1. Strata, full bump without the boot ─────────────────────────────────────────────────────────
OLD_VER="$(old_field strata 1)"; OLD_ENG="$(old_field strata 3 | cut -d' ' -f2)"; OLD_DATE="$(old_field strata 4 | cut -d' ' -f2)"
OLD_SHORT="$(sed -n 's/^  spec: .*@sha256:\(........\).*/\1/p' "$PRISTINE/scripts/lib/profiles/engines/strata.yml")"
stubs strata 9.9.9
sed -i "s/OLDTAG/v$OLD_VER/" "$STUB_DIR/releases.json"
d="$(fresh)"; bump "$d" strata 9.9.9 --no-boot
[[ $RC -eq 0 ]] || fail "strata --no-boot should exit 0 (got $RC): $OUT"
y="$d/scripts/lib/profiles/engines/strata.yml"
command grep -qx "  spec: ghcr.io/niko1221/strata@$DIGEST" "$y" || fail "strata: spec not repointed"
command grep -qx "  source_ref: \"$COMMIT\"" "$y" || fail "strata: source_ref not updated"
command grep -qx "  # pin-current: 9.9.9 · upstream 12345678 · engine 9.9.8 · pinned $TODAY · booted pending" "$y" \
  || fail "strata: pin-current line wrong: $(command grep pin-current "$y")"
command grep -q "^  # pin-earlier: $OLD_VER \`$OLD_SHORT…\` (upstream " "$y" || fail "strata: outgoing pin not first in pin-earlier"
s_composes="$(bumped_composes "$d" strata STRATA_IMAGE)"
[[ "$(wc -l <<<"$s_composes")" -ge 10 ]] || fail "strata: expected the Flash-Next, Inkling and Qwen4 composes, found: $s_composes"
for c in $s_composes; do
  command grep -q "STRATA_IMAGE:-ghcr.io/niko1221/strata@$DIGEST}" "$d/$c" || fail "strata: $c not repointed"
done
cmp -s "$PRISTINE/docs/UPSTREAM.md" "$d/docs/UPSTREAM.md" || fail "strata: the bump edited docs/UPSTREAM.md (the pin lives in the profile)"
command grep -qxF -- "- **Pinned:** 9.9.9 (engine 9.9.8), since $TODAY ($OLD_VER, engine $OLD_ENG, from $OLD_DATE)." "$d/docs/engines/STRATA.md" \
  || fail "strata: STRATA.md Pinned line wrong"
[[ "$(cat "$STUB_DIR/recorded")" == "verify strata --record" ]] || fail "strata: settings evidence not re-recorded"
command grep -qxF -- "- **Releases skipped since the last pin:** v9.9.7" <<<"$OUT" || fail "strata: skipped releases wrong (drafts and the two pins don't count): $OUT"
want="$(printf '%s\n' docs/engines/STRATA.md scripts/lib/profiles/engines/strata.yml $s_composes | sort)"
[[ "$(changed "$d")" == "$want" ]] || fail "strata: changed files differ from the pin's places:\n$(changed "$d")"
ok

# ── 2. Maya, full bump without the boot ───────────────────────────────────────────────────────────
M_OLD="$(old_field strata-maya 1)"
stubs strata-maya v9.9.9
sed -i "s/OLDTAG/$M_OLD/" "$STUB_DIR/releases.json"
d="$(fresh)"; bump "$d" strata-maya 9.9.9 --no-boot
[[ $RC -eq 0 ]] || fail "maya --no-boot should exit 0 (got $RC): $OUT"
y="$d/scripts/lib/profiles/engines/strata-maya.yml"
command grep -qx "  spec: ghcr.io/noonghunna/strata-maya-club3090@$DIGEST" "$y" || fail "maya: spec not repointed"
command grep -qx "  # pin-current: v9.9.9 · upstream 12345678 · recipe fedcba98 · archs 75;80;86;89;120 · pinned $TODAY · booted pending" "$y" \
  || fail "maya: pin-current line wrong: $(command grep pin-current "$y")"
command grep -q "^  # pin-earlier: $M_OLD \`" "$y" || fail "maya: outgoing pin not first in pin-earlier"
cmp -s "$PRISTINE/docs/UPSTREAM.md" "$d/docs/UPSTREAM.md" || fail "maya: the bump edited docs/UPSTREAM.md (the pin lives in the profile)"
# every live compose whose image default is the engine's (GLM's, DeepSeek-1214's, ...), each repointed
m_composes="$(bumped_composes "$d" strata-maya STRATA_MAYA_IMAGE)"
[[ "$(wc -l <<<"$m_composes")" -ge 10 ]] || fail "maya: expected the GLM and DeepSeek composes, found: $m_composes"
for c in $m_composes; do
  command grep -q "STRATA_MAYA_IMAGE:-ghcr.io/noonghunna/strata-maya-club3090@$DIGEST}" "$d/$c" || fail "maya: $c not repointed"
done
want="$(printf '%s\n' scripts/lib/profiles/engines/strata-maya.yml $m_composes | sort)"
[[ "$(changed "$d")" == "$want" ]] || fail "maya: changed files differ from the pin's places:\n$(changed "$d")"
ok

# ── 3. --check writes nothing ─────────────────────────────────────────────────────────────────────
stubs strata 9.9.9
d="$(fresh master)"; bump "$d" strata 9.9.9 --check
[[ $RC -eq 0 ]] || fail "--check should exit 0 (got $RC): $OUT"
[[ "$OUT" == *"+  # pin-current: 9.9.9 · upstream 12345678"* ]] || fail "--check should show the planned pin-current line"
[[ -z "$(changed "$d")" && ! -e "$STUB_DIR/recorded" ]] || fail "--check wrote: $(changed "$d")"
[[ "$OUT" == *"This rig's pick: none. No strata slug has complete weights"* ]] \
  || fail "--check shows engine-pin-bump.sh's report, pick included (no PIN_BUMP_PICK=0 there): $OUT"
ok

# ── 4. refusals and failures write nothing ────────────────────────────────────────────────────────
expect() {  # expect <rc> <what> <root> <args...>
  local want="$1" what="$2" root="$3"; shift 3
  bump "$root" "$@"
  [[ $RC -eq $want ]] || fail "$what: expected exit $want, got $RC: $OUT"
  [[ -z "$(changed "$root")" ]] || fail "$what: wrote files although it stopped: $(changed "$root")"
  ok
}
stubs strata "$OLD_VER"
expect 2 "no-op (already pinned)" "$(fresh)" strata "$OLD_VER" --no-boot
stubs strata 9.9.9; sed -i 's/"9.9.9"/"9.9.6"/' "$STUB_DIR/inspect.json"
expect 2 "image labelled with another version" "$(fresh)" strata 9.9.9 --no-boot
stubs strata 9.9.9; echo "sha256:$(printf 'b%.0s' {1..64})" > "$STUB_DIR/digest"
expect 2 "pulled digest not among the image's repo digests" "$(fresh)" strata 9.9.9 --no-boot
stubs strata 9.9.9; sed -i 's/k8v4, //' "$STUB_DIR/launch-help.txt"
expect 1 "strata launch --kv lost a format" "$(fresh)" strata 9.9.9 --no-boot
stubs strata 9.9.9; sed -i '/--serve/s/|fp8//' "$STUB_DIR/inkling-help.txt"
expect 1 "strata-inkling --serve --kv lost fp8" "$(fresh)" strata 9.9.9 --no-boot
stubs strata 9.9.9; sed -i 's/ q5_0//' "$STUB_DIR/glimmer-kv.txt"
expect 1 "glimmer_family.KV_FORMATS lost q5_0" "$(fresh)" strata 9.9.9 --no-boot
for w in conversation-spill-mib STRATA_HY4_FLASH_SESSION_DIR conversation-cache-gb; do
  stubs strata 9.9.9; sed -i "/$w/d" "$STUB_DIR/save-chats.txt"
  expect 1 "the server lost $w (SAVE_CHATS=off)" "$(fresh)" strata 9.9.9 --no-boot
  [[ "$OUT" == *"no longer reads"*"$w"* ]] || fail "lost $w: the message doesn't name it: $OUT"
done
for e in 's/ aliases//' 's/min_p/min_p presence_penalty/' '/sampling/d'; do
  stubs strata 9.9.9; sed -i "$e" "$STUB_DIR/carried.txt"
  expect 1 "the keys a launch copies from the last start changed ($e)" "$(fresh)" strata 9.9.9 --no-boot
  [[ "$OUT" == *"copies from the last start changed"* ]] || fail "$e: the message doesn't say so: $OUT"
done
stubs strata 9.9.9; sed -i 's/writes 4/writes 3/' "$STUB_DIR/engine-help.txt"
expect 1 "--spec help changed" "$(fresh)" strata 9.9.9 --no-boot
# Strata 0.2.24's engine segfaults (139) partway through its own --help, AFTER the --spec paragraph:
# the check reads what was printed and says so; a crash BEFORE that paragraph still fails.
stubs strata 9.9.9; printf '[help-exit 139]\n' >> "$STUB_DIR/engine-help.txt"
d="$(fresh)"; bump "$d" strata 9.9.9 --no-boot
[[ $RC -eq 0 && "$OUT" == *"--help exits 139 after printing it"* ]] \
  || fail "a --help that crashes after its --spec paragraph should pass with a note (got $RC): $OUT"
ok
stubs strata 9.9.9; sed -i '/--spec N/,$d' "$STUB_DIR/engine-help.txt"; printf '[help-exit 139]\n' >> "$STUB_DIR/engine-help.txt"
expect 1 "a --help that crashes before its --spec paragraph" "$(fresh)" strata 9.9.9 --no-boot
stubs strata 9.9.9; sed -i '/GPUS/d' "$STUB_DIR/entrypoint.sh"
expect 1 "entrypoint stopped reading GPUS" "$(fresh)" strata 9.9.9 --no-boot
stubs strata-maya v9.9.9; echo '["Maya-M", "Maya-S-v2-IQ2_XXS"]' > "$STUB_DIR/maya-models.json"
expect 1 "maya.py lost Maya-L" "$(fresh)" strata-maya v9.9.9 --no-boot
stubs strata 9.9.9
expect 2 "checkout on master" "$(fresh master)" strata 9.9.9 --no-boot

# ── 5. every edit target refuses unless it matches exactly once ───────────────────────────────────
mutate() {  # mutate <what> <file> <sed program>
  local d; d="$(fresh)"
  sed -i "$3" "$d/$2"
  cp "$d/$2" "$PRISTINE/.mutant"; cp "$PRISTINE/$2" "$PRISTINE/.orig"
  cp "$PRISTINE/.mutant" "$PRISTINE/$2"            # the mutant is the baseline: nothing else may change
  stubs strata 9.9.9
  bump "$d" strata 9.9.9 --no-boot
  local diffs; diffs="$(changed "$d")"
  cp "$PRISTINE/.orig" "$PRISTINE/$2"; rm -f "$PRISTINE/.mutant" "$PRISTINE/.orig"
  [[ $RC -eq 2 ]] || fail "mutant '$1': expected a refusal (2), got $RC: $OUT"
  [[ -z "$diffs" ]] || fail "mutant '$1': wrote files before refusing: $diffs"
  [[ "$OUT" == *"$2"* ]] || fail "mutant '$1': the refusal should name $2: $OUT"
  ok
}
Y=scripts/lib/profiles/engines/strata.yml
mutate "no pin-current line"      "$Y" '/^  # pin-current: /d'
mutate "pin-current lacks engine" "$Y" 's/ · engine [^ ]*//'
mutate "two pin-earlier lines"    "$Y" 's/^\(  # pin-earlier: .*\)$/\1\n\1/'
mutate "no source_ref"            "$Y" 's/^  source_ref: /  source_url: /'
mutate "no Pinned line"           docs/engines/STRATA.md '/^- \*\*Pinned:\*\* /d'

# ── 6. --family is retired; a slug the bump can't boot refuses before anything is written ─────────
# stub_boot <root> [bench exit] [bench mode: summary | none]: switch.sh, bench.sh, verify-full.sh and
# verify-stress.sh in the copy become stubs that log each call (in order) to $STUB_DIR/calls, and
# the knobs they were handed to $STUB_DIR/env. Every case that could reach a boot uses it, so a
# regressed refusal can't reach the real switch.sh (bump() also sets COMPOSE_BIN=:).
stub_boot() {
  local root="$1" brc="${2:-0}" mode="${3:-summary}" s
  for s in switch verify-full verify-stress bench; do
    { printf '#!/usr/bin/env bash\necho "%s $*" >> "$STUB_DIR/calls"\n' "$s"
      printf '%s\n' "echo \"$s: \$(env | command grep -E '^(URL|MODEL|CONTAINER|RUNS|QUICK|ONLY|WARMUPS|BENCH_MOCK|BENCH_TEMP|SKIP_TOOLS|VERIFY_TOK_SCALE|PREFLIGHT_NO_AUTODETECT)=' | sort | tr '\n' ' ')\" >> \"\$STUB_DIR/env\""
      case "$s" in
        switch) echo 'echo "[switch] ready (12s)"' ;;
        bench)  printf '%s\n' "echo \"[autodetect] served model='fake-served' (from \$URL/v1/models)\""
                [[ "$mode" == summary ]] && printf '%s\n' \
                  "printf '=== summary [narrative] (n=5) ===\n  decode_TPS     mean=  50.00   std=  0.10\n'" \
                  "printf '=== summary [code] (n=5) ===\n  decode_TPS     mean=  60.00   std=  0.10\n'"
                echo "exit $brc" ;;
        verify-full) printf '%s\n' "echo '✓ one'" "echo '✓ two'" ;;
      esac
    } > "$root/scripts/$s.sh"
  done
}
fresh_stub() { local d; d="$(fresh "$@")"; stub_boot "$d"; echo "$d"; }
no_boot() {  # no_boot <what>: the case above never reached switch.sh
  [[ ! -e "$STUB_DIR/calls" ]] || fail "$1: reached a boot: $(cat "$STUB_DIR/calls")"
  ok
}
stubs strata 9.9.9
d="$(fresh_stub)"; bump "$d" strata 9.9.9 --family ista
[[ $RC -eq 2 && "$OUT" == *"--family is retired"*"--slug"* ]] || fail "--family should refuse, pointing at --slug (got $RC): $OUT"
[[ ! -e "$STUB_DIR/recorded" && -z "$(changed "$d")" ]] || fail "the --family refusal must come before any edit"
no_boot "--family"
stubs strata-maya v9.9.9
expect 2 "--family on maya" "$(fresh_stub)" strata-maya v9.9.9 --family ista; no_boot "--family on maya"
stubs strata 9.9.9
expect 2 "slug of another engine" "$(fresh_stub)" strata 9.9.9 --slug strata-maya/glm53-flash-dual-maya-l; no_boot "another engine's slug"
stubs strata 9.9.9
expect 2 "unregistered slug" "$(fresh_stub)" strata 9.9.9 --slug strata/no-such-slug; no_boot "an unregistered slug"

# ── 7. the boot: bench.sh first, then verify-full on the same boot ────────────────────────────────
booted_field() { sed -n 's/^  # pin-current: .* · booted //p' "$1/scripts/lib/profiles/engines/$2.yml"; }
reg_field() {  # reg_field <slug> <python expr over e (the entry) and cr (compose_registry)>
  (cd "$PRISTINE" && PYTHONPATH=scripts/lib/profiles python3 -c '
import sys, compose_registry as cr
e = cr.get_registry()[sys.argv[1]]
print(eval(sys.argv[2]))' "$1" "$2")
}
SLUG="$(cd "$PRISTINE" && PYTHONPATH=scripts/lib/profiles python3 -c '
import compose_registry as cr
print(min(s for s, e in cr.get_registry().items() if e["engine"] == "strata" and e["status"] not in cr.FUNCTIONAL_STATUSES and e["status"] != "deprecated"))')"
[[ -n "$SLUG" ]] || fail "no non-functional strata slug in the catalog to boot with --slug"
stubs strata 9.9.9
d="$(fresh_stub)"
# engine-pin-bump.sh behind a wrapper that logs PIN_BUMP_PICK: the bump makes its own pick, so it
# hands engine-pin-bump PIN_BUMP_PICK=0.
mv "$d/scripts/engine-pin-bump.sh" "$d/scripts/engine-pin-bump.real.sh"
printf '#!/usr/bin/env bash\necho "PIN_BUMP_PICK=${PIN_BUMP_PICK-unset} $*" >> "$STUB_DIR/epb"\nexec bash "$(dirname "$0")/engine-pin-bump.real.sh" "$@"\n' \
  > "$d/scripts/engine-pin-bump.sh"
# Knobs in the shell that would change what bench.sh / verify-full run: none may reach them.
MODEL=shell-model CONTAINER=shell-container RUNS=1 QUICK=1 ONLY=narr WARMUPS=0 BENCH_MOCK=1 BENCH_TEMP=1.5 \
  SKIP_TOOLS=1 VERIFY_TOK_SCALE=0.1 PREFLIGHT_NO_AUTODETECT=1 bump "$d" strata 9.9.9 --slug "$SLUG"
[[ $RC -eq 0 ]] || fail "boot with --slug should exit 0 (got $RC): $OUT"
calls="$(cut -d' ' -f1 "$STUB_DIR/calls" | tr '\n' ' ')"
[[ "$calls" == "switch bench verify-full stop rm " ]] \
  || fail "the boot must run switch, then bench.sh, then verify-full, then stop it; ran: $calls"
if command grep -q '^verify-stress' "$STUB_DIR/calls"; then fail "the boot ran verify-stress"; fi
[[ "$(head -1 "$STUB_DIR/calls")" == "switch --force $SLUG" ]] || fail "a non-functional slug boots with --force: $(head -1 "$STUB_DIR/calls")"
PORT="$(cd "$d" && bash -c 'source scripts/lib/registry-lookup.sh && registry_lookup_port "$1"' _ "$SLUG")"
for s in bench verify-full; do
  [[ "$(command grep "^$s: " "$STUB_DIR/env")" == "$s: URL=http://localhost:$PORT " ]] \
    || fail "$s should get URL and none of the shell's bench/verify knobs: $(command grep "^$s: " "$STUB_DIR/env")"
done
[[ "$(command grep "^switch: " "$STUB_DIR/env")" == *"MODEL=shell-model"* ]] || fail "the env control: switch.sh still sees the shell's knobs"
[[ "$(cat "$STUB_DIR/epb")" == "PIN_BUMP_PICK=0 strata ghcr.io/niko1221/strata@$DIGEST" ]] \
  || fail "the write run should hand engine-pin-bump.sh PIN_BUMP_PICK=0: $(cat "$STUB_DIR/epb")"
[[ "$(booted_field "$d" strata)" == "$SLUG (bench.sh, then verify-full)" ]] || fail "booted field: $(booted_field "$d" strata)"
command grep -qF -- "- **Booted model:** \`$SLUG\` (named with --slug): model \`$(reg_field "$SLUG" 'e["model"]')\`" <<<"$OUT" \
  || fail "summary should name the booted model: $OUT"
command grep -qF "served as \`fake-served\`" <<<"$OUT" || fail "summary should name the served model"
command grep -qF "bench.sh first (exit 0, narrative decode 50.00 tok/s, code decode 60.00 tok/s), then verify-full on the same boot (exit 0, 2 ✓ / 0 ✗)" <<<"$OUT" \
  || fail "summary should carry bench.sh's headline before verify-full's: $OUT"
ok
stubs strata 9.9.9
d="$(fresh)"; stub_boot "$d" 1; bump "$d" strata 9.9.9 --slug "$SLUG"
[[ $RC -eq 1 && "$OUT" == *"bench.sh exited 1"* ]] || fail "a failed bench.sh should fail the bump (got $RC): $OUT"
[[ "$(cut -d' ' -f1 "$STUB_DIR/calls" | tr '\n' ' ')" == "switch bench verify-full stop rm " ]] \
  || fail "after a failed bench, verify-full still runs for the record and the container stops: $(cat "$STUB_DIR/calls")"
[[ "$(booted_field "$d" strata)" == pending ]] || fail "a failed boot leaves booted pending: $(booted_field "$d" strata)"
ok
stubs strata 9.9.9
d="$(fresh)"; stub_boot "$d" 0 none; bump "$d" strata 9.9.9 --slug "$SLUG"
[[ $RC -eq 1 && "$OUT" == *"printed no decode summary"*"measured nothing"* ]] \
  || fail "bench.sh exiting 0 with no decode summary measured nothing: the bump should fail (got $RC): $OUT"
[[ "$(booted_field "$d" strata)" == pending ]] || fail "a bench that measured nothing leaves booted pending: $(booted_field "$d" strata)"
ok
stubs strata 9.9.9
d="$(fresh_stub)"; STUB_IMAGE=ghcr.io/niko1221/strata@sha256:old bump "$d" strata 9.9.9 --slug "$SLUG"
[[ $RC -eq 1 && "$OUT" == *"not the pinned"* && "$(cut -d' ' -f1 "$STUB_DIR/calls" | tr '\n' ' ')" == "switch stop rm " ]] \
  || fail "a container on another image fails before bench.sh (got $RC): $OUT // $(cat "$STUB_DIR/calls")"
ok
# A functional slug boots WITHOUT --force (--force also skips switch.sh's preflights).
FUNC="$(cd "$PRISTINE" && PYTHONPATH=scripts/lib/profiles python3 -c '
import compose_registry as cr
print(min((s for s, e in cr.get_registry().items() if e["engine"] == "strata" and e["status"] in cr.FUNCTIONAL_STATUSES), default=""))')"
stubs strata 9.9.9
d="$(fresh_stub)"
if [[ -z "$FUNC" ]]; then
  # No functional strata slug in the catalog today: make one in this case's copy.
  sed -i "/^  $(printf '%s' "$SLUG" | sed 's#/#\\/#g'):\$/,/^    status: /s/^    status: .*/    status: production/" "$d/scripts/lib/profiles/registry.yaml"
  FUNC="$SLUG"
fi
bump "$d" strata 9.9.9 --slug "$FUNC"
[[ $RC -eq 0 && "$(head -1 "$STUB_DIR/calls")" == "switch $FUNC" ]] \
  || fail "a functional slug boots without --force (got $RC): $(head -1 "$STUB_DIR/calls" 2>/dev/null) $OUT"
ok

# ── 8. what the boot hands bench.sh and verify-full, and how it reads bench.sh's output ──────────
# boot_env on the REAL scripts: knobs only the scripts' own `${NAME:-…}` defaults name are left
# out too (the boot cases above run stubs, so they only see the fixed names and prefixes).
# The keys always kept, pinned: even scripts whose `${NAME:-…}` defaults name every one of them
# (and MODEL, which goes) hand them through.
KEEP="CLUB3090_CONFIG_DIR ENGINE_API_KEY LANG LC_ALL PYTHONUTF8 STRATA_API_KEY TMPDIR URL"
FK="$TMP/keep-root"; mkdir -p "$FK/scripts"
for s in bench.sh verify-full.sh; do
  { for k in $KEEP MODEL; do printf ': "${%s:-x}"\n' "$k"; done; } > "$FK/scripts/$s"
done
kept="$(CLUB3090_CONFIG_DIR=/c ENGINE_API_KEY=k LANG=C.UTF-8 LC_ALL=C.UTF-8 STRATA_API_KEY=s TMPDIR=/t MODEL=m \
          python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import strata_pin_bump as s
from pathlib import Path
e = s.boot_env(Path(sys.argv[2]), "http://localhost:1")
print(" ".join(sorted(s.BOOT_ENV_KEEP)), "|", " ".join(sorted(k for k in s.BOOT_ENV_KEEP if k in e)), "|", "MODEL" in e)' \
          "$PRISTINE/scripts/lib" "$FK")"
[[ "$kept" == "$KEEP | $KEEP | False" ]] \
  || fail "BOOT_ENV_KEEP should be exactly '$KEEP', each handed through though a default names it, and MODEL dropped: $kept"
ok
envs="$(cd "$PRISTINE" && PROMPT_NARR=x MAX_TOKENS_CODE=1 STRATA_ACCEPT_MIN=0 MODEL=m CAP_TPS=1 \
          python3 -c 'import sys; sys.path.insert(0, "scripts/lib"); import strata_pin_bump as s
from pathlib import Path
e = s.boot_env(Path("."), "http://localhost:1")
print(" ".join(sorted(k for k in ("PROMPT_NARR", "MAX_TOKENS_CODE", "STRATA_ACCEPT_MIN", "MODEL", "CAP_TPS", "URL", "PATH", "HOME") if k in e)), e["URL"])')"
[[ "$envs" == "HOME PATH URL http://localhost:1" ]] \
  || fail "boot_env should drop the scripts' own knobs and keep PATH/HOME, with URL set: $envs"
ok
# bench.sh's output, as the boot reads it (a format change turns this red)
d="$(fresh)"
# Hermetic: MODEL set (no /v1/models lookup), URL on a closed port, and a curl on PATH that logs
# and fails, so no request can reach a server that happens to run on the rig.
mkdir -p "$TMP/curlbin"
printf '#!/usr/bin/env bash\necho "curl $*" >> "%s/curl.log"\nexit 7\n' "$TMP" > "$TMP/curlbin/curl"; chmod +x "$TMP/curlbin/curl"
mock="$(cd "$d" && PATH="$TMP/curlbin:$PATH" MODEL=mock URL=http://127.0.0.1:9 PREFLIGHT_NO_AUTODETECT=1 PREFLIGHT_MODEL_WAIT_S=0 \
          CONTAINER=none BENCH_MOCK=1 BENCH_RECORD=0 bash scripts/bench.sh 2>&1)"
if { _stray="$(command grep -v 'http://127.0.0.1:9/' "$TMP/curl.log" 2>/dev/null)" \
     && command grep -q . <<<"$_stray"; }; then
  fail "the mocked bench.sh sent a request elsewhere than the closed port: $(cat "$TMP/curl.log")"
fi
got="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import strata_pin_bump as s; print(s.bench_headline(s.bench_decode(sys.stdin.read())))' \
        "$PRISTINE/scripts/lib" <<<"$mock")"
[[ "$got" == "narrative decode 245.10 tok/s" ]] || fail "bench_decode no longer reads bench.sh's mock summary: '$got'"
for want in 'run_set("narrative"' 'run_set("code"' '=== summary [{label}] (n={len(walls)}) ===' 'return f"  {name:<14s} mean={m:7.2f}' \
            'print(stats("decode_TPS", decodes))'; do
  command grep -qF -- "$want" "$PRISTINE/scripts/bench.sh" || fail "bench.sh no longer prints '$want', which bench_decode reads"
done
command grep -qF "echo \"[autodetect] served model='\${MODEL}' (from" "$PRISTINE/scripts/preflight.sh" \
  || fail "preflight.sh no longer prints the [autodetect] served model='…' line the boot reads"
ok

# ── 9. no --slug: the one-slug rule's pick from MODEL_DIR ─────────────────────────────────────────
stubs strata 9.9.9
d="$(fresh_stub)"; bump "$d" strata 9.9.9
[[ $RC -eq 0 && ! -e "$STUB_DIR/calls" ]] || fail "no weights on disk: no boot, exit 0 (got $RC): $OUT"
[[ "$(booted_field "$d" strata)" == "none: no strata slug had complete weights on the rig's disk (a pin bump downloads none)" ]] \
  || fail "no boot: the booted field should say why: $(booted_field "$d" strata)"
command grep -qF -- "- **Boot:** none: no strata slug had complete weights on the rig's disk (a pin bump downloads none), by the one-slug rule" <<<"$OUT" \
  || fail "summary should say the boot was skipped: $OUT"
ok
# A MODEL_DIR that isn't there is not a disk with no weights: refused, nothing written, no boot.
stubs strata 9.9.9
MODEL_DIR="$TMP/no-such-dir" expect 2 "a MODEL_DIR that doesn't exist" "$(fresh_stub)" strata 9.9.9; no_boot "a missing MODEL_DIR"
[[ "$OUT" == *"MODEL_DIR $TMP/no-such-dir (from the environment) is not a directory"* ]] || fail "the refusal should say why: $OUT"
unset_md_bump() { local saved="$MODEL_DIR"; unset MODEL_DIR; expect "$@"; export MODEL_DIR="$saved"; }
stubs strata 9.9.9
unset_md_bump 2 "MODEL_DIR unset, no settings, no models-cache/" "$(fresh_stub)" strata 9.9.9; no_boot "MODEL_DIR unset"
[[ "$OUT" == *"set neither in the environment nor in your settings) is not a directory"* ]] || fail "the refusal should say MODEL_DIR is unset: $OUT"
stubs strata 9.9.9
d="$(fresh_stub)"; mkdir -p "$d/models-cache"; cp -a "$d/models-cache" "$PRISTINE/models-cache"   # baseline has it too
unset_md_bump 2 "MODEL_DIR unset, an empty models-cache/ standing in" "$d" strata 9.9.9; no_boot "the default models-cache/"
rmdir "$PRISTINE/models-cache"
[[ "$OUT" == *"MODEL_DIR is set neither in the environment nor in your settings"* ]] || fail "an unset MODEL_DIR must not read as no weights: $OUT"
# One candidate's weights on disk (its recipe's literal files, whatever the catalog holds), in a
# committed copy (so the picker can date composes, should the catalog give that slug a sibling on
# the same weights): it is the pick, and it boots.
mkdir -p "$TMP/one"
PICKED="$(python3 - "$PRISTINE" "$TMP/one" <<'PY'
import sys
from pathlib import Path
root, md = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "scripts" / "lib"))
import boot_pick, weights_folders as wf
reg = boot_pick.compose_registry.get_registry()
cands = boot_pick.candidates(reg, "strata")
idx = wf.build_index(root, md, slugs=set(cands))
literal = lambda m: m.recipe and m.files and not any(c in f for f in m.files for c in "*?[") \
    and not any(f.endswith("/") for f in m.files)
for s in sorted(cands, key=lambda s: (boot_pick.compose_registry.slug_topology(s) != "single", s)):
    if idx.of(s) and all(literal(m) for m in idx.of(s)):
        for m in idx.of(s):
            for f in m.files:
                (md / m.subdir / f).parent.mkdir(parents=True, exist_ok=True)
                (md / m.subdir / f).write_bytes(b"weights")
        print(s)
        break
PY
)"
[[ -n "$PICKED" ]] || fail "no strata candidate with literal recipe files to put on disk"
stubs strata 9.9.9
d="$(fresh_stub)"
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$d" add -A
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$d" -c user.name=fixture -c user.email=fixture@example.invalid \
  -c commit.gpgsign=false commit -q -m "the tree" >/dev/null
MODEL_DIR="$TMP/one" bump "$d" strata 9.9.9
[[ $RC -eq 0 ]] || fail "boot of the pick should exit 0 (got $RC): $OUT"
command grep -qF "[pick] $PICKED ($(reg_field "$PICKED" 'cr.slug_topology(sys.argv[1])'), compose added $TODAY, " <<<"$OUT" \
  || fail "the pick should be the one slug with weights on disk ($PICKED), dated by the commit: $OUT"
want_force="$(reg_field "$PICKED" '"--force " if e["status"] not in cr.FUNCTIONAL_STATUSES else ""')"
[[ "$(head -1 "$STUB_DIR/calls")" == "switch ${want_force}$PICKED" ]] \
  || fail "switch should boot the pick (${want_force:-no --force}): $(head -1 "$STUB_DIR/calls")"
[[ "$(cut -d' ' -f1 "$STUB_DIR/calls" | tr '\n' ' ')" == "switch bench verify-full stop rm " ]] || fail "pick boot order: $(cat "$STUB_DIR/calls")"
command grep -qF -- "- **Booted model:** \`$PICKED\` (picked by the one-slug rule)" <<<"$OUT" || fail "summary should say the slug was picked: $OUT"
[[ "$(booted_field "$d" strata)" == "$PICKED (bench.sh, then verify-full)" ]] || fail "booted field: $(booted_field "$d" strata)"
ok
# A dual/multi candidate whose weights alone are on disk (they complete no single, and no other
# slug): on fewer GPUs than it needs, no boot, and the `booted` field and the summary give the GPU
# count; on exactly as many, it is the pick and it boots.
mkdir -p "$TMP/multi"
read -r MSLUG MCARDS <<<"$(python3 - "$PRISTINE" "$TMP/multi" <<'PY'
import shutil, sys
from pathlib import Path
root, md = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root / "scripts" / "lib"))
import boot_pick, weights_folders as wf
reg = boot_pick.compose_registry.get_registry()
cands = boot_pick.candidates(reg, "strata")
idx = wf.build_index(root, md, slugs=set(cands))
literal = lambda m: m.recipe and m.files and not any(c in f for f in m.files for c in "*?[") \
    and not any(f.endswith("/") for f in m.files)
for s in cands:
    if boot_pick.compose_registry.slug_topology(s) == "single" or not idx.of(s) \
            or not all(literal(m) for m in idx.of(s)):
        continue
    for m in idx.of(s):
        for f in m.files:
            (md / m.subdir / f).parent.mkdir(parents=True, exist_ok=True)
            (md / m.subdir / f).write_bytes(b"weights")
    after = wf.build_index(root, md, slugs=set(cands))
    if boot_pick.bootable(reg, "strata", lambda x: wf.weights_complete(after, x)) == [s]:
        print(s, boot_pick.cards_needed(reg[s]))
        break
    for child in md.iterdir():
        shutil.rmtree(child)
PY
)"
[[ -n "${MSLUG:-}" && "${MCARDS:-0}" -ge 2 ]] || fail "no strata dual/multi candidate whose weights complete it alone"
stubs strata 9.9.9
d="$(fresh_stub)"
CLUB3090_FAKE_GPUS="$(fake_gpus $((MCARDS - 1)))" MODEL_DIR="$TMP/multi" bump "$d" strata 9.9.9
[[ $RC -eq 0 && ! -e "$STUB_DIR/calls" ]] || fail "$MSLUG on $((MCARDS - 1)) GPU(s): no boot, exit 0 (got $RC): $OUT"
want_why="the dual/multi slugs with complete weights need more GPUs than this rig has ($((MCARDS - 1)))"
[[ "$(booted_field "$d" strata)" == "none: no single-GPU strata slug had complete weights, and $want_why" ]] \
  || fail "too few GPUs: the booted field should give the GPU reason: $(booted_field "$d" strata)"
command grep -qF -- "- **Boot:** none: no single-GPU strata slug had complete weights, and $want_why, by the one-slug rule" <<<"$OUT" \
  || fail "too few GPUs: the summary should give the GPU reason: $OUT"
ok
# enough fake GPUs, but CUDA_VISIBLE_DEVICES selects one fewer: no boot, the reason naming it, on
# one line however the value was written (a leading space and a trailing newline here)
sel="$(seq -s, 0 $((MCARDS - 2)))"
stubs strata 9.9.9
d="$(fresh_stub)"
CUDA_VISIBLE_DEVICES=" $sel"$'\n' CLUB3090_FAKE_GPUS="$(fake_gpus "$MCARDS")" MODEL_DIR="$TMP/multi" bump "$d" strata 9.9.9
[[ "$(command grep -A1 '^  # pin-current: ' "$d/scripts/lib/profiles/engines/strata.yml" | tail -1)" == "  # pin-earlier: "* ]] \
  || fail "CUDA_VISIBLE_DEVICES with a newline: pin-current should stay one line, pin-earlier right under it: $(command grep -A1 'pin-current' "$d/scripts/lib/profiles/engines/strata.yml")"
[[ $RC -eq 0 && ! -e "$STUB_DIR/calls" ]] || fail "$MSLUG, CUDA_VISIBLE_DEVICES=$sel: no boot, exit 0 (got $RC): $OUT"
[[ "$(booted_field "$d" strata)" == "none: no single-GPU strata slug had complete weights, and the dual/multi slugs with complete weights need more GPUs than this rig has ($((MCARDS - 1)), the cards CUDA_VISIBLE_DEVICES=$sel selects)" ]] \
  || fail "CUDA_VISIBLE_DEVICES=$sel: the booted field should name the selection: $(booted_field "$d" strata)"
ok
stubs strata 9.9.9
d="$(fresh_stub)"
CLUB3090_FAKE_GPUS="$(fake_gpus "$MCARDS")" MODEL_DIR="$TMP/multi" bump "$d" strata 9.9.9
want_force="$(reg_field "$MSLUG" '"--force " if e["status"] not in cr.FUNCTIONAL_STATUSES else ""')"
[[ $RC -eq 0 && "$(head -1 "$STUB_DIR/calls")" == "switch ${want_force}$MSLUG" ]] \
  || fail "$MSLUG on $MCARDS GPUs should be the pick and boot (got $RC): $(cat "$STUB_DIR/calls" 2>/dev/null) $OUT"
ok
[[ ! -s "$TMP/nvidia-smi.log" ]] || fail "a case read nvidia-smi (the stub): $(cat "$TMP/nvidia-smi.log")"
ok

echo "test-strata-pin-bump: ok ($pass checks)"
