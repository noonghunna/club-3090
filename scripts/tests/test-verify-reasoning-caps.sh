#!/usr/bin/env bash
# c3-test-tier: unit
# test-verify-reasoning-caps.sh — verify-full widens [6] and [11] for an always-reasoning
# model, and verify-stress names llama.cpp's chat-parser HTTP 500 instead of calling it
# Cliff 1 (#2353).
#
# WHY: [6] (streaming tool call) and [11] (vision) had fixed caps, 512 and 400 tokens. A
# model with no OFF position spends them on reasoning before it calls the tool or answers:
# Muse-Glimmer 1.5 returned finish=length on [6] and empty content on [11]. And
# verify-stress labelled every IDE-agent HTTP 500 as vLLM's Cliff 1, including llama.cpp's
# "does not match the expected peg-native format", which is a parser error with the engine up.
#
#   1. the budget block, extracted from verify-full and run per thinking control: a model
#      with a switch keeps 512 / 120 s and 400 / 180 s; `none*` or THINK_ALWAYS_ON=1 gets
#      4096 / 300 s for both; VERIFY_LONG_TIMEOUT still sets [11]'s timeout;
#   2. the real check_streaming_tools sends the cap and timeout it was given (curl stubbed);
#   3. check_vision's request reads MT_VISION / TMO_VISION (static: it needs a container);
#   4. the real check_ide_agent from verify-stress, curl stubbed: a 500 with "peg-native
#      format" is named as the parser error and shows the server body; any other 500 keeps
#      the Cliff 1 text (control); a 200 passes.
# NEGATIVE CONTROL: against the pre-#2353 scripts (VERIFY_FULL= / VERIFY_STRESS= <old copy>)
# case 1, 2's always-reasoning leg, 3 and 4a fail; 2's switch leg, 4b and 4c hold on both.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VF="${VERIFY_FULL:-$ROOT/scripts/verify-full.sh}"
VS="${VERIFY_STRESS:-$ROOT/scripts/verify-stress.sh}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAILS=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAILS=$((FAILS + 1)); }
unset VERIFY_LONG_TIMEOUT VERIFY_TOK_SCALE THINK_ALWAYS_ON

echo "== 1. verify-full's budget block"
awk '/^TOK_SCALE=1$/{p=1} /^FAILED=0$/{exit} p{print}' "$VF" > "$TMP/budget.sh"
command grep -q '^TOK_SCALE=1$' "$TMP/budget.sh" || { echo "FAIL: no budget block in $VF" >&2; exit 1; }
budgets() {  # <THINK_CONTROL> <THINK_ALWAYS_ON> [VERIFY_LONG_TIMEOUT]
  ( THINK_CONTROL="$1"; THINK_ALWAYS_ON="$2"
    [[ -n "${3:-}" ]] && VERIFY_LONG_TIMEOUT="$3"
    # shellcheck disable=SC1091
    source "$TMP/budget.sh"
    echo "${MT_TOOLSTREAM:-}/${TMO_TOOLSTREAM:-}/${MT_VISION:-}/${TMO_VISION:-}" )
}
got="$(budgets reasoning_effort 0)"
[[ "$got" == "512/120/400/180" ]] && ok "a model with an off switch keeps 512 / 120 s and 400 / 180 s" \
  || bad "switch model: want 512/120/400/180, got $got"
got="$(budgets reasoning_effort 1)"
[[ "$got" == "4096/300/4096/300" ]] && ok "a switch with no OFF position (THINK_ALWAYS_ON=1): 4096 / 300 s for [6] and [11]" \
  || bad "always-on model: want 4096/300/4096/300, got $got"
got="$(budgets none 0)"
[[ "$got" == "4096/300/4096/300" ]] && ok "no switch at all (none): 4096 / 300 s" || bad "no-switch model: want 4096/300/4096/300, got $got"
got="$(budgets reasoning_effort 1 600)"
[[ "$got" == "4096/300/4096/600" ]] && ok "VERIFY_LONG_TIMEOUT still sets [11]'s timeout" || bad "VERIFY_LONG_TIMEOUT=600: got $got"

echo "== 2. check_streaming_tools sends the cap it was given"
awk '/^check_streaming_tools\(\) \{/{p=1} p{print} p&&/^\}/{exit}' "$VF" > "$TMP/stools.sh"
command grep -q '^check_streaming_tools() {' "$TMP/stools.sh" || { echo "FAIL: could not extract check_streaming_tools" >&2; exit 1; }
streaming_tools() {  # <MT_TOOLSTREAM> <TMO_TOOLSTREAM> → "<-m>/<max_tokens>|<verdict line>"
  ( MT_TOOLSTREAM="$1"; TMO_TOOLSTREAM="$2"; URL=http://stub; MODEL=m; THINK_ON_STD=""; THINK_ON_KW='{}'
    pass() { echo "PASS $1"; }; fail() { echo "FAIL $1"; return 1; }; skip() { echo "SKIP $1"; }
    curl() {
      local m="" d=""
      while (( $# )); do case "$1" in -m|-H) [[ "$1" == -m ]] && m="$2"; shift ;; -d) d="$2"; shift ;; esac; shift; done
      printf '%s' "$d" | python3 -c 'import sys, json; print(sys.argv[1] + "/" + str(json.load(sys.stdin)["max_tokens"]))' "$m" > "$TMP/sent"
      printf 'data: %s\n\n' '{"choices":[{"delta":{"tool_calls":[{"function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}'
      printf 'data: [DONE]\n\n'
    }
    # shellcheck disable=SC1091
    source "$TMP/stools.sh"
    out="$(check_streaming_tools 2>&1 | tail -n 1)"
    echo "$(cat "$TMP/sent" 2>/dev/null)|$out" )
}
got="$(streaming_tools 4096 300)"
[[ "$got" == "300/4096|PASS"* ]] && ok "always-reasoning: the request carries -m 300 and max_tokens 4096" \
  || bad "want 300/4096 and a pass, got: $got"
got="$(streaming_tools 512 120)"
[[ "$got" == "120/512|PASS"* ]] && ok "a switch model: -m 120 and max_tokens 512, as before" || bad "want 120/512 and a pass, got: $got"

echo "== 3. check_vision reads its cap and timeout"
awk '/^check_vision\(\) \{/{p=1} p{print} p&&/^\}/{exit}' "$VF" > "$TMP/vision.sh"
if command grep -qF '\"max_tokens\": ${MT_VISION},' "$TMP/vision.sh" && command grep -qF 'curl -s -m "${TMO_VISION}"' "$TMP/vision.sh"; then
  ok "the vision request sends MT_VISION tokens with TMO_VISION seconds"
else
  bad "check_vision does not read MT_VISION / TMO_VISION"
fi

echo "== 4. verify-stress ide_agent: an HTTP 500"
awk '/^check_ide_agent\(\) \{/{p=1} /^run_check "ide_agent"/{exit} p{print}' "$VS" > "$TMP/ide.sh"
command grep -q '^check_ide_agent() {' "$TMP/ide.sh" || { echo "FAIL: could not extract check_ide_agent from $VS" >&2; exit 1; }
ide_agent() {  # <http code> <body>
  ( MODEL=m; URL=http://stub; CONTAINER=c; LOG_CMD="docker logs c"; STUB_CODE="$1"; STUB_BODY="$2"
    pass() { echo "PASS $1"; }; fail() { printf 'FAIL %s\nHINT %s\n' "$1" "$2"; return 1; }
    completion_tokens_of() { echo "12 usage"; }
    curl() {
      local o=""
      while (( $# )); do case "$1" in -o) o="$2"; shift ;; esac; shift; done
      printf '%s' "$STUB_BODY" > "$o"; printf '%s' "$STUB_CODE"
    }
    # shellcheck disable=SC1091
    source "$TMP/ide.sh"
    check_ide_agent 2>&1 )
}
peg='{"error":{"code":500,"message":"The model produced output that does not match the expected peg-native format","type":"server_error"}}'
out="$(ide_agent 500 "$peg")"
if [[ "$out" == *"chat parser rejected the reply"* && "$out" == *"Server body:"*"peg-native format"* && "$out" == *"35191"* && "$out" != *"Cliff 1 mech B"* ]]; then
  ok "4a. a parser 500 is named as llama.cpp's parser error, with the server body and the upstream fix"
else
  bad "4a. parser 500 reads: $(tr '\n' '|' <<<"$out")"
fi
out="$(ide_agent 500 '{"error":"CUDA out of memory"}')"
[[ "$out" == *"likely Cliff 1 mech B"* && "$out" != *"chat parser"* ]] && ok "4b. control: any other 500 keeps the Cliff 1 text" \
  || bad "4b. other 500 reads: $(tr '\n' '|' <<<"$out")"
out="$(ide_agent 200 '{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}')"
[[ "$out" == "PASS IDE-agent one-shot OK"* ]] && ok "4c. a 200 passes" || bad "4c. 200 reads: $(tr '\n' '|' <<<"$out")"

if (( FAILS )); then echo "test-verify-reasoning-caps: $FAILS failure(s)" >&2; exit 1; fi
echo "test-verify-reasoning-caps: ok (budget rule, [6] request, [11] request, ide_agent 500 naming)"
