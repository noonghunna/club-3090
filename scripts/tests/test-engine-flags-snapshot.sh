#!/usr/bin/env bash
# c3-test-tier: catalog
# Gate: does the pinned vLLM image accept every flag a compose passes to `vllm serve`?
# (scripts/lib/profiles/engine_flags.py; snapshots in scripts/lib/profiles/engine-flags/)
#
# THE CLASS THIS CATCHES. test-compose-flags-accepted reads llama.cpp `command:` args only, so a vLLM
# compose could pass a flag its pin had dropped (or a typo) and stay green until a boot failed with
# "unrecognized arguments". The flags come from `command:`, the `exec vllm serve` line and the arrays it
# expands in the bash -c entrypoint; the accepted set is the snapshot `engine_flags.py record` took of
# `vllm serve --help=all` in the pinned image. No docker here: CI runs it offline.
#
#   1. selftest: the help parser, the flag extraction and the raw complement on synthetic input;
#   2. check: every live vLLM compose against its engine's snapshot, the snapshot's pin against the engine
#      profile's install.spec (a pin bump stays red until `record`), and every live vLLM engine accounted
#      for (snapshot / launcher-delegated / excluded / pending-image, the last three with their composes).
#      Positive controls: per-compose flag counts, none zero, and a nonzero total; both snapshot engines
#      checked (flipping one to excluded goes red); every RAW_IGNORE entry hit by a real entrypoint;
#   3. negative control (extraction): --hallucinated-vllm-flag planted in a temp copy of a compose, inside the
#      ARGS+=(…) array its exec line expands, must fail; the unplanted copy must pass;
#   4. negative control (raw complement): the same flag in a shape the extraction doesn't follow (a `for`
#      loop filling an expanded array) must fail;
#   5. negative control (stale entries): a pending-image engine with a live compose its entry doesn't list
#      must fail.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
T="scripts/lib/profiles/engine_flags.py"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
SNAPSHOT_ENGINES=(vllm-stable vllm-inkling)   # the engines recorded as snapshots

rc=0
bad() { echo "  ✗ $1" >&2; rc=1; }

echo "== 1. selftest"
python3 "$T" selftest || bad "selftest failed: fix the parser, not the composes"

echo "== 2. check: every live vLLM compose against its pinned image's snapshot"
python3 "$T" check >"$TMP/check.log" 2>&1 || bad "check failed (output above)"
cat "$TMP/check.log"
n_ok="$(command grep -cE '^  ✓ .*: [1-9][0-9]* flags checked' "$TMP/check.log")"
total="$(command sed -nE 's/.*; ([0-9]+) flags checked; .*/\1/p' "$TMP/check.log" | tail -1)"
if [[ "$n_ok" -gt 0 && "${total:-0}" -gt 0 ]]; then
  echo "  ✓ positive control: ${n_ok} compose service(s) checked, ${total} flags in all"
else
  bad "positive control: no compose checked with a nonzero flag count (n=${n_ok}, total=${total:-none})"
fi
for e in "${SNAPSHOT_ENGINES[@]}"; do
  command grep -qE "^== ${e} \(" "$TMP/check.log" || bad "positive control: no '== ${e}' section: its snapshot was not checked"
done
if command grep -qE 'RAW_IGNORE hits: ([0-9]+)/\1$' "$TMP/check.log"; then
  echo "  ✓ positive control: every RAW_IGNORE entry was hit by a checked entrypoint (the raw scan reads them)"
else
  bad "positive control: not every RAW_IGNORE entry was hit"
fi

# The compose the plants go into, and the exec line they hang off.
SRC="models/qwen3.8-27b/vllm/compose/single/autoround-int4/mtp.yml"
plant() {  # plant <dst> <anchor> <replacement>: the anchor must occur once, and the copy must differ
  python3 - "$SRC" "$@" <<'PY'
import sys
src, dst, anchor, repl = sys.argv[1:]
text = open(src, encoding="utf-8").read()
assert text.count(anchor) == 1, f"anchor occurs {text.count(anchor)} times in {src}"
open(dst, "w", encoding="utf-8").write(text.replace(anchor, repl))
PY
}
expect_flag_fail() {  # expect_flag_fail <label> <compose copy>
  if python3 "$T" check --engine vllm-stable --compose "$2" >"$2.log" 2>&1; then
    cat "$2.log"; bad "$1: a planted --hallucinated-vllm-flag passed"
  elif command grep -qF -- "accept: --hallucinated-vllm-flag" "$2.log"; then
    echo "  ✓ $1 fails: $(command grep -F -- 'accept: --hallucinated' "$2.log" | head -1 | sed 's/^ *✗ //')"
  else
    cat "$2.log"; bad "$1: failed for another reason"
  fi
}

echo "== 3. negative control: a flag the snapshot does not list, planted in an expanded ARGS+=(…) array"
ANCHOR='ARGS+=("$$1" "$$_gmu")'
if [[ ! -f "$SRC" ]]; then
  bad "the controls' compose moved: point SRC at a vllm-stable compose whose exec line expands ARGS"
elif plant "$TMP/planted.yml" "$ANCHOR" 'ARGS+=(--hallucinated-vllm-flag "$$1" "$$_gmu")'; then
  if python3 "$T" check --engine vllm-stable --compose "$SRC" >"$TMP/clean.log" 2>&1; then
    echo "  ✓ the unplanted compose passes"
  else
    cat "$TMP/clean.log"; bad "the unplanted compose should pass"
  fi
  expect_flag_fail "the ARGS+=(…) plant" "$TMP/planted.yml"
else
  bad "could not plant into ARGS+=(…): point ANCHOR at the array the exec line expands"
fi

echo "== 4. negative control: the raw complement catches a shape the extraction does not follow"
EXEC='        exec vllm serve $$AR "$${ARGS[@]}"'
if plant "$TMP/loop.yml" "$EXEC" "        for _f in --hallucinated-vllm-flag; do ASYNC_ARGS+=(\"\$\$_f\"); done
$EXEC"; then
  expect_flag_fail "a for-loop plant into ASYNC_ARGS" "$TMP/loop.yml"
else
  bad "could not plant the for loop: point EXEC at the compose's exec line"
fi

echo "== 5. negative control: a live compose a pending-image entry does not list"
cp -r scripts/lib/profiles/engine-flags "$TMP/flags"
if python3 - "$TMP/flags/vllm-gemma4-unified.json" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
assert d["mode"] == "pending-image" and len(d["composes"]) >= 2, d
d["composes"] = d["composes"][:1]      # the second live compose is now one the entry never listed
open(p, "w", encoding="utf-8").write(json.dumps(d, indent=1) + "\n")
PY
then
  if python3 "$T" check --snapshots-dir "$TMP/flags" >"$TMP/stale.log" 2>&1; then
    bad "a second live compose on a pending-image engine passed unlisted"
  elif command grep -qF "vllm-gemma4-unified.json: stale \`composes\`" "$TMP/stale.log"; then
    echo "  ✓ it fails: $(command grep -F 'stale `composes`' "$TMP/stale.log" | head -1 | sed 's/^ *✗ //')"
  else
    cat "$TMP/stale.log"; bad "the unlisted compose failed for another reason"
  fi
else
  bad "vllm-gemma4-unified is no longer a pending-image entry with two composes: point the control at one that is"
fi

if [[ "$rc" -eq 0 ]]; then echo "test-engine-flags-snapshot: ok"; else echo "test-engine-flags-snapshot: FAILED" >&2; fi
exit "$rc"
