#!/usr/bin/env bash
# c3-test-tier: catalog
# The `*/default` names and the saved defaults behind them were removed on 2026-12-28. Both
# launchers must refuse them, start nothing, and say what to run instead. A bare launch.sh
# goes to the wizard.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
# a launch writes the slug-label override (data dir) and cache dirs: never into your real ones
export CLUB3090_DATA_DIR="$T/data" CLUB3090_CACHE_DIR="$T/cache"
export C3_LITELLM_FAKE_LIVE= C3_LITELLM_RUNTIME="$T/config.runtime.yaml"   # the gateway render stays in $T and never restarts the real gateway, nor does the waiter switch.sh leaves behind

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

assert_contains() {
  local haystack="$1" needle="$2"
  if [[ "$haystack" != *"$needle"* ]]; then
    echo "ASSERTION FAILED: expected output to contain: $needle" >&2
    echo "--- output ---" >&2
    echo "$haystack" >&2
    exit 1
  fi
}

fake_two='0:RTX_3090:24576:8.6,1:RTX_3090:24576:8.6'

sw() { NVIDIA_VISIBLE_DEVICES=0,1 FORCE=1 PREFLIGHT_NO_COMPOSE_DEPS=1 COMPOSE_BIN=: READY_TIMEOUT=1 bash scripts/switch.sh "$@" 2>&1; }
la() { CLUB3090_FAKE_GPUS="$fake_two" SWITCH=/bin/echo bash scripts/launch.sh --no-preflight --no-verify --no-projection "$@" 2>&1; }
refused() {  # refused WHAT RC OUTPUT
  if [[ "$2" == 0 ]]; then echo "ASSERTION FAILED: $1 was accepted" >&2; echo "$3" >&2; exit 1; fi
  assert_contains "$3" "was removed"
  assert_contains "$3" "bash scripts/switch.sh --list"
  if [[ "$3" == *"selected variant"* || "$3" == *"bringing up"* ]]; then echo "ASSERTION FAILED: went on after refusing $1" >&2; exit 1; fi
}

for tok in vllm/default vllm/dual/default qwen3.6-27b/default llamacpp/default; do
  rc=0; out="$(la "$tok")" || rc=$?;            refused "launch.sh $tok" "$rc" "$out"
  rc=0; out="$(la --variant "$tok")" || rc=$?;  refused "launch.sh --variant $tok" "$rc" "$out"
  rc=0; out="$(sw --no-wait "$tok")" || rc=$?;  refused "switch.sh $tok" "$rc" "$out"
  rc=0; out="$(sw --explain "$tok")" || rc=$?;  refused "switch.sh --explain $tok" "$rc" "$out"
done
assert_contains "$out" "llamacpp/mtp"   # the one removed name with an identical slug left

for flag in "--defaults" "--set-default vllm/dual" "--clear-default qwen3.6-27b"; do
  # shellcheck disable=SC2086  # the flag and its value are two words
  rc=0; out="$(sw $flag)" || rc=$?; refused "switch.sh $flag" "$rc" "$out"
done

# Positive control: the same calls with a real slug go through.
assert_contains "$(sw --no-wait vllm/dual || true)" "bringing up: vllm/dual"
assert_contains "$(la --variant vllm/dual || true)" "selected variant: vllm/dual"

# No slug at all: the wizard, whatever a leftover setting says. With no terminal it must stop
# with an error, never launch something the user didn't name.
rc=0; out="$(CLUB3090_DEFAULT_QWEN3_6_27B=vllm/dual CLUB3090_DEFAULT_GEMMA_4_31B=vllm/gemma-31b-dual la </dev/null)" || rc=$?
if [[ "$rc" == 0 || "$out" == *"selected variant"* ]]; then
  echo "ASSERTION FAILED: a bare launch.sh with no terminal launched something (rc=$rc)" >&2; echo "$out" >&2; exit 1
fi
assert_contains "$out" "pick model, GPU set, and serving variant"

echo "test-default-resolver: ok"
