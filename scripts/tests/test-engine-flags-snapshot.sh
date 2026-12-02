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
#   1. selftest: the help parser and the flag extraction on synthetic input;
#   2. check: every live vLLM compose against its engine's snapshot, the snapshot's pin against the engine
#      profile's install.spec (a pin bump stays red until `record`), and every live vLLM engine accounted
#      for (snapshot / launcher-delegated / excluded / pending-image). Positive control: per-compose flag
#      counts, none zero, and a nonzero total;
#   3. negative control: --hallucinated-vllm-flag planted in a temp copy of a compose, inside the ARGS+=(…)
#      array its exec line expands, must fail; the unplanted copy must pass.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
T="scripts/lib/profiles/engine_flags.py"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

rc=0
bad() { echo "  ✗ $1" >&2; rc=1; }

echo "== 1. selftest"
python3 "$T" selftest || bad "selftest failed: fix the parser, not the composes"

echo "== 2. check: every live vLLM compose against its pinned image's snapshot"
python3 "$T" check >"$TMP/check.log" 2>&1 || bad "check failed (output above)"
cat "$TMP/check.log"
n_ok="$(command grep -cE '^  ✓ .*: [1-9][0-9]* flags checked' "$TMP/check.log")"
total="$(command sed -nE 's/.*; ([0-9]+) flags checked$/\1/p' "$TMP/check.log" | tail -1)"
if [[ "$n_ok" -gt 0 && "${total:-0}" -gt 0 ]]; then
  echo "  ✓ positive control: ${n_ok} compose service(s) checked, ${total} flags in all"
else
  bad "positive control: no compose checked with a nonzero flag count (n=${n_ok}, total=${total:-none})"
fi

echo "== 3. negative control: a flag the snapshot does not list, planted in an expanded ARGS+=(…) array"
SRC="models/qwen3.8-27b/vllm/compose/single/autoround-int4/mtp.yml"
ANCHOR='ARGS+=("$$1" "$$_gmu")'
if [[ ! -f "$SRC" ]] || ! command grep -qF -- "$ANCHOR" "$SRC"; then
  bad "the control's compose or its anchor moved: point SRC/ANCHOR at a vllm-stable compose whose exec line expands ARGS"
else
  cp "$SRC" "$TMP/clean.yml"
  python3 - "$SRC" "$TMP/planted.yml" "$ANCHOR" <<'PY'
import sys
src, dst, anchor = sys.argv[1:]
text = open(src, encoding="utf-8").read()
assert text.count(anchor) == 1, "anchor must occur once"
open(dst, "w", encoding="utf-8").write(text.replace(anchor, anchor.replace("ARGS+=(", "ARGS+=(--hallucinated-vllm-flag ")))
PY
  cmp -s "$TMP/clean.yml" "$TMP/planted.yml" && bad "the plant changed nothing"
  if python3 "$T" check --engine vllm-stable --compose "$TMP/clean.yml" >"$TMP/clean.log" 2>&1; then
    echo "  ✓ the unplanted copy passes"
  else
    cat "$TMP/clean.log"; bad "the unplanted copy should pass"
  fi
  if python3 "$T" check --engine vllm-stable --compose "$TMP/planted.yml" >"$TMP/planted.log" 2>&1; then
    cat "$TMP/planted.log"; bad "a planted --hallucinated-vllm-flag passed: the check reads nothing"
  elif command grep -qF -- "does not accept: --hallucinated-vllm-flag" "$TMP/planted.log"; then
    echo "  ✓ the planted copy fails: $(command grep -F -- 'does not accept' "$TMP/planted.log" | head -1 | sed 's/^ *✗ //')"
  else
    cat "$TMP/planted.log"; bad "the planted copy failed for another reason"
  fi
fi

if [[ "$rc" -eq 0 ]]; then echo "test-engine-flags-snapshot: ok"; else echo "test-engine-flags-snapshot: FAILED" >&2; fi
exit "$rc"
