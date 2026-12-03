#!/usr/bin/env bash
#
# Post-setup smoke test — confirms the stack is healthy before you start using it.
#
# Runs four checks, each short-circuits on failure with an actionable hint:
#   1. Server responds on /v1/models
#   2. Genesis patches applied cleanly (tool_call fix is the fragile one)
#   3. Basic text completion works (Paris sanity)
#   4. Tool calling works end-to-end (request includes tools → response has tool_calls[])
#
# If check 4 fails but checks 1-3 pass, your Genesis tool_call patch didn't apply
# and you're on a vLLM nightly that drifted past our pinned digest. See the README
# troubleshooting section.
#
# Env vars (optional):
#   URL          Override endpoint. Default: registry-derived for qwen3.6-27b
#                (curated DEFAULTS walk; currently :8020)
#   MODEL        Served model name. Default: qwen3.6-27b
#   CONTAINER    Docker container name for log scraping. Default: vllm-qwen36-27b

set -euo pipefail

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"

# Auto-detect running container + port + served model (env vars still win).
# See scripts/preflight.sh::preflight_autodetect_endpoint / _model.
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT_DIR}/scripts/preflight.sh" ]]; then
  # shellcheck source=preflight.sh
  source "${ROOT_DIR}/scripts/preflight.sh"
  preflight_autodetect_endpoint
fi
# Default endpoint follows the registry's curated DEFAULTS walk for qwen3.6-27b
# instead of a hand-maintained :8020/:8010 literal that drifts from the catalog.
# The trailing literal is only a last resort when the registry can't be consulted.
_DEFAULT_ENDPOINT_PORT=""
if [[ -f "${ROOT_DIR}/scripts/lib/registry-lookup.sh" ]]; then
  # shellcheck source=lib/registry-lookup.sh
  source "${ROOT_DIR}/scripts/lib/registry-lookup.sh"
  REGISTRY_LOOKUP_ROOT="${ROOT_DIR}"
  _DEFAULT_ENDPOINT_PORT="$(registry_lookup_default_port qwen3.6-27b 2>/dev/null || true)"
fi
URL="${URL:-http://localhost:${_DEFAULT_ENDPOINT_PORT:-8020}}"
# Resolve the served model from /v1/models when MODEL is unset (#372).
declare -F preflight_autodetect_model >/dev/null && preflight_autodetect_model
# #1330: NOT an unconditional `MODEL="${MODEL:-…}"` any more. That fell back to
# a qwen literal whenever autodetect no-op'd — including against a server that
# was merely still LOADING — so every request 404'd and the run looked like the
# config under test was broken. preflight_resolve_model_or_fail refuses the
# literal exactly when we know better (endpoint unreachable, or we picked the
# container ourselves and it reports no model) and keeps it otherwise.
if declare -F preflight_resolve_model_or_fail >/dev/null; then
  preflight_resolve_model_or_fail "qwen3.6-27b" || exit 1
else
  MODEL="${MODEL:-qwen3.6-27b}"
fi
if [[ -z "${CONTAINER:-}" && -f "${ROOT_DIR}/scripts/lib/registry-lookup.sh" ]]; then
  # The old literal default 'vllm-qwen36-27b' matches NO registry container, so
  # container-coupled checks silently no-op'd on an undetected endpoint. Default
  # to the MODEL's curated-default slug container instead (qwen3.6-27b →
  # vllm/minimal → vllm-qwen36-27b-minimal); the dead literal stays only as a
  # last-resort fallback when the registry can't be consulted.
  # shellcheck source=lib/registry-lookup.sh
  source "${ROOT_DIR}/scripts/lib/registry-lookup.sh"
  REGISTRY_LOOKUP_ROOT="${ROOT_DIR}"
  CONTAINER="$(registry_lookup_default_container "$MODEL" 2>/dev/null || true)"
fi
CONTAINER="${CONTAINER:-vllm-qwen36-27b}"

# Which chat_template_kwargs key turns reasoning off is model-specific, and an
# unrecognised one is silently ignored — the model then reasons at full effort
# and a 30-token budget is gone before any content token. See preflight.sh
# ::preflight_detect_thinking_control. Falls back to today's shape if absent.
if declare -F preflight_detect_thinking_control >/dev/null; then
  THINK_PROBE=1   # functional check: one extra request is harmless, coverage matters
  preflight_detect_thinking_control
else
  THINK_CONTROL="enable_thinking"
  THINK_OFF_KW='{"enable_thinking": false}'
  THINK_OFF_STD=''
fi
# Budget + timeout headroom when no switch was detected (see verify-full.sh).
TOK_SCALE=1
[[ "$THINK_CONTROL" == none* ]] && TOK_SCALE="${VERIFY_TOK_SCALE:-64}"
MT_BASIC=$(( 30 * TOK_SCALE ))
if (( TOK_SCALE > 1 )); then TMO_BASIC=300; else TMO_BASIC=30; fi

pass() { printf "  \033[32m✓\033[0m %s\n" "$1"; }
fail() { printf "  \033[31m✗\033[0m %s\n" "$1"; printf "    \033[33m→\033[0m %s\n" "$2"; exit 1; }

echo "Running smoke test against ${URL} (model=${MODEL}, container=${CONTAINER})"
echo ""

# --------------------------------------------------------------------
# 1. Server reachable
# --------------------------------------------------------------------
echo "[1/4] Server reachable on /v1/models ..."
if curl -sf -m 5 "${URL}/v1/models" >/dev/null 2>&1; then
  pass "server is serving"
else
  fail "no response from ${URL}/v1/models" \
       "Start the stack: cd compose && docker compose up -d ; docker logs -f ${CONTAINER}"
fi

# --------------------------------------------------------------------
# 2. Genesis patches applied cleanly
# --------------------------------------------------------------------
# Anchors updated 2026-05-02 for Genesis v7.14+ logging conventions. The
# pre-v7.14 "[OK] Qwen3 tool_call fix" marker is no longer emitted; v7.14+
# logs "[Genesis] applied:" per patch and "apply_all elapsed:" once at the
# end. We don't tail the grep output because v7.14+ prints 50+ apply lines
# and the canonical "apply_all elapsed:" anchor fires LAST. Reported by
# @troymroberts in club-3090#25 and refined per @JusefPol in club-3090#29.
echo "[2/4] Genesis patches applied ..."
if ! command -v docker >/dev/null 2>&1; then
  echo "  (skipped — docker not in PATH, cannot read container logs)"
elif ! docker inspect "${CONTAINER}" >/dev/null 2>&1; then
  echo "  (skipped — container '${CONTAINER}' not found; if your container has a different name, set CONTAINER=...)"
else
  logs="$(docker logs "${CONTAINER}" 2>&1)"
  if command grep -q "\[Genesis\] FAILED" <<<"$logs"; then
    fail "Genesis apply_all reported FAILED patch(es)" \
         "Inspect: docker logs ${CONTAINER} 2>&1 | grep -E 'Genesis.*FAILED' | head"
  elif command grep -q "apply_all elapsed" <<<"$logs"; then
    pass "Genesis patches applied (apply_all completed clean)"
  elif command grep -q "\[Genesis\] applied:" <<<"$logs"; then
    pass "Genesis patches applied (apply_all may still be running)"
  else
    echo "  (warn — no Genesis marker in logs; container may have been restarted. Continuing.)"
  fi
fi

# --------------------------------------------------------------------
# 3. Basic completion — Paris sanity
# --------------------------------------------------------------------
echo "[3/4] Basic completion — capital of France ..."
resp="$(curl -sf -m ${TMO_BASIC} "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of France? Reply in one short sentence.\"}],
    \"max_tokens\": ${MT_BASIC},
    \"temperature\": 0.6,
    ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
  }")" || fail "completion request failed" "Check docker logs ${CONTAINER}"

content="$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null || true)"
if command grep -qi "Paris" <<<"$content"; then
  pass "reply contains 'Paris': $(echo "$content" | head -c 70)..."
else
  fail "reply didn't mention Paris: $(echo "$content" | head -c 80)" \
       "Model may be loading badly or using wrong chat template. Check docker logs ${CONTAINER}."
fi

# --------------------------------------------------------------------
# 4. Tool calling end-to-end — request with tools[] → response with tool_calls[]
# --------------------------------------------------------------------
echo "[4/4] Tool calling — model should populate tool_calls[] ..."
tool_resp="$(curl -sf -m 60 "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"What is the weather in San Francisco right now? Use the get_weather tool.\"}
    ],
    \"tools\": [
      {
        \"type\": \"function\",
        \"function\": {
          \"name\": \"get_weather\",
          \"description\": \"Get the current weather for a given city.\",
          \"parameters\": {
            \"type\": \"object\",
            \"properties\": {
              \"city\": {\"type\": \"string\", \"description\": \"City name\"},
              \"units\": {\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"]}
            },
            \"required\": [\"city\"]
          }
        }
      }
    ],
    \"tool_choice\": \"auto\",
    \"max_tokens\": 200,
    \"temperature\": 0.3,
    ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
  }")" || fail "tool-call request failed" "Check docker logs ${CONTAINER}"

tool_calls="$(echo "$tool_resp" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    tc = d['choices'][0]['message'].get('tool_calls')
    if tc:
        print(json.dumps(tc, indent=2))
    else:
        # Check if model inlined <tool_call> as plain text — the symptom of a broken patch
        content = d['choices'][0]['message'].get('content') or ''
        if '<tool_call>' in content:
            print('__INLINED__', content[:200], sep='\n')
        else:
            print('__NONE__', content[:200], sep='\n')
except Exception as e:
    print(f'__PARSE_ERROR__: {e}')
" 2>&1)"

if command grep -q "__INLINED__" <<<"$tool_calls"; then
  fail "model emitted <tool_call> as inline text (tool_calls[] is empty)" \
       "Genesis Patch 12 (Qwen3 tool_call fix) did not apply. Re-check the container logs and pin the image digest. README § Troubleshooting has the full chain."
elif command grep -q "__NONE__" <<<"$tool_calls"; then
  fail "model answered without invoking the tool" \
       "May be a model-behavior issue (it chose not to call) rather than a patch issue. Try rephrasing the prompt or lowering temperature. Raw content: $(echo "$tool_calls" | tail -1)"
elif command grep -q "__PARSE_ERROR__" <<<"$tool_calls"; then
  fail "couldn't parse the response JSON" \
       "Response was: $(echo "$tool_resp" | head -c 400)"
elif command grep -qi "get_weather" <<<"$tool_calls"; then
  pass "tool_calls[] populated, includes get_weather:"
  echo "$tool_calls" | head -20 | sed 's/^/      /'
else
  fail "unexpected tool_calls structure" \
       "Raw: $(echo "$tool_calls" | head -c 300)"
fi

echo ""
echo "All checks passed. Stack is ready for use."
