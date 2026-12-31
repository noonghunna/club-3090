#!/usr/bin/env bash
#
# Full-functional test — fast functional smoke covering server reachability,
# patch application, basic completion, tool calling, streaming, streamed tool
# calls with thinking on, thinking mode, output quality / cascade detection,
# spec-decode acceptance, and vision.
# Run before publishing or after any major patch / vLLM image bump.
#
# This is the FAST functional check (~1-2 min). It does NOT exercise long-
# context recall or large prefill activation peaks — for those run
# `bash scripts/verify-stress.sh` (~5-40 min, KV-cache + prefill boundary tests).
#
# Checks (in order). A check that doesn't apply to the server SKIPS rather than
# fails (2 without Genesis, 8 off QEngine, 10 with no drafter, 11 on a text-only
# model), so the pass mark is "no failures", not 11/11:
#   1. Server reachable
#   2. Genesis patches applied (vLLM; skipped where Genesis isn't loaded)
#   3. Basic completion (Paris)
#   4. Tool calling (KNOWN TO FAIL in default compose; PASS in tools variants)
#   5. Streaming (SSE) — non-tool prompt, verify chunks add up to coherent text
#   6. Streaming tool calls with thinking on — the call must arrive as
#      delta.tool_calls, not leak into the content as <tool_call> text (#145)
#   7. Thinking mode — reasoning prompt, verify reasoning + content both populated
#   8. Thinking ends (QEngine) — a 64-token thinking_token_budget forces a close
#      and an answer follows; a request with no budget gets the slug's default.
#      Judged from QEngine's /api/stats thinking counters; other engines skip
#   9. Output quality / cascade detection — 2K-token completion, scan for
#      <tool_call> inline cascade and repetitive degeneracy
#  10. MTP acceptance length — parse SpecDecoding metrics from docker logs,
#      assert mean AL >= 2.0, or >= 1.5 with one draft token (sanity that
#      spec-decode is contributing).
#      llama.cpp: per-request draft acceptance rate >= LLAMACPP_ACCEPT_MIN
#      (default 0.30), judged on at least LLAMACPP_DRAFT_MIN_SAMPLE drafted
#      tokens (default 16); skipped when llama-server runs no drafter.
#      SGLang, Strata, Project Maya and exl3 each read their own log line
#  11. Vision — an image with known shapes, colours and a number, 4/4 to pass.
#      Skipped on a text-only endpoint; fails when a projector (mmproj) is
#      loaded but the image request doesn't work
#
# For boundary / stress validation (longctx needle ladder, ~25K-token tool
# prefill OOM detection): see scripts/verify-stress.sh
#
# Usage:
#   CONTAINER=<your-container> bash scripts/verify-full.sh
#   MTP_ACCEPT_MIN=1.8 bash scripts/verify-full.sh  # profile-specific measured floor
#
# Env (optional):
#   URL          Default: registry-derived for qwen3.6-27b (curated DEFAULTS
#                walk; currently :8020)
#   MODEL        Default: auto-detected from the endpoint's /v1/models, else
#                qwen3.6-27b
#   CONTAINER    Default: vllm-qwen36-27b
#   SKIP_TOOLS   Set to 1 to skip both tool-call tests (4 and 6; useful when
#                running against the default config which is known to fail
#                tool calls — see README "Known issue" section).
#   VERIFY_THINK_OFF / VERIFY_THINK_ON
#                Raw JSON objects for chat_template_kwargs, overriding the
#                auto-detected reasoning switch. Example for a model whose
#                template uses an effort dial rather than a boolean:
#                  VERIFY_THINK_OFF='{"reasoning_effort": "none"}'
#                Auto-detection handles the known families — set these only for
#                a template this harness does not recognise. Setting one also
#                suppresses the matching top-level OpenAI `reasoning_effort`
#                parameter, so an override fully specifies the request.
#   VERIFY_TOK_SCALE
#                Multiplier for the two short scored checks' token budgets.
#                Applied ONLY when no reasoning off-switch was detected
#                (default 64); models with a working switch are unaffected.
#   SERVER_LOG   A host-run Project Maya's engine log (CONTAINER=none), e.g.
#                maya-ds4.log: Maya counts its drafts only there, so step 9
#                reads them from it. Without it that check is skipped.
#
# Optional flag:
#   --bench      After all correctness checks pass, run scripts/bench.sh
#                (3 warmup + 5 measured) to report wall_TPS / decode_TPS /
#                TTFT mean+std+CV. Adds ~1-2 minutes.

set -euo pipefail

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"
# Dot decimals whatever the user's locale: under es_ES / de_DE mawk read "1.65" as 1 and bash printf rejected "9.0" (#1926, #159).
# LC_ALL would override LC_NUMERIC, so its value moves to the other categories first. Guarded by test-numeric-locale.sh.
[[ -z "${LC_ALL:-}" ]] || { for _lc in LANG LC_CTYPE LC_COLLATE LC_MESSAGES LC_TIME LC_MONETARY; do export "$_lc=$LC_ALL"; done; unset LC_ALL _lc; }; export LC_NUMERIC=C

RUN_BENCH=0
for arg in "$@"; do
  case "$arg" in
    --bench) RUN_BENCH=1 ;;
  esac
done

# Auto-detect running container + port (URL/CONTAINER env vars still win).
# See scripts/preflight.sh::preflight_autodetect_endpoint.
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Canonical engine classification (club-3090#1282). Sourced unconditionally:
# the rules live in ONE place and every consumer delegates to them.
# shellcheck source=lib/engine-kind.sh
source "${ROOT_DIR}/scripts/lib/engine-kind.sh"
# llamacpp_spec_args / llamacpp_draft_rate: step 9 on llama.cpp (shared with health.sh, report.sh)
source "${ROOT_DIR}/scripts/lib/llamacpp-spec.sh"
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

pass() { printf "  \033[32m✓\033[0m %s\n" "$1"; }
fail() { printf "  \033[31m✗\033[0m %s\n" "$1"; printf "    \033[33m→\033[0m %s\n" "$2"; return 1; }
skip() { printf "  \033[33m⊘\033[0m %s (skipped)\n" "$1"; }

# ---- Engine detection ---------------------------------------------------
# Returns one of: vllm | llamacpp | sglang | unknown
# Used to gate engine-coupled checks (Genesis markers, MTP-acceptance log
# scrape) so non-vLLM engines (especially llama.cpp host builds without
# Docker) get clean skips rather than misleading failures or fail-paths
# that the user can't act on. Surfaced by @lamentofhighborne in #85, fixed
# per #87. Engine class is detected ONCE at startup and cached.
detect_engine() {
  # Hint 1: a /props endpoint (vLLM does not ship one).
  # ⚠️⚠️ /props IS NO LONGER llama.cpp-EXCLUSIVE. TabbyAPI (exl3) serves a
  # compatible /props AND emits no `system_fingerprint`, so this hint alone
  # classified every exl3 run as llamacpp — which sent step 9 down the llamacpp
  # branch to SKIP, reading as "no drafter" on an engine whose MTP was running
  # at ~0.69 acceptance the whole time. Prefer container/image evidence whenever
  # it names a family, then what the server calls itself (/v1/models owned_by):
  # QEngine serves a llama.cpp-style /props too from 1.3.1, and a host-run one has
  # no container to name it. Strata and Project Maya send no owned_by, so their /props
  # build_info ("Strata <version>") names them (#1915: a host-run Maya read as llamacpp).
  # Fall back to llamacpp otherwise, so host builds and unconventional container names
  # behave exactly as before.
  local _props
  if _props="$(curl -sf -m 3 "${URL}/props" 2>/dev/null)"; then
    local _props_kind
    _props_kind="$(engine_kind_from_container "$CONTAINER")"
    [[ "$_props_kind" == "unknown" ]] && _props_kind="$(engine_kind_from_image "$CONTAINER")"
    [[ "$_props_kind" == "unknown" ]] && _props_kind="$(engine_kind_from_owned_by "$(curl -sf -m 5 "${URL}/v1/models" 2>/dev/null \
      | python3 -c "import sys,json; print(((json.load(sys.stdin).get('data') or [{}])[0] or {}).get('owned_by','') or '')" 2>/dev/null)")"
    [[ "$_props_kind" == "unknown" ]] && _props_kind="$(engine_kind_from_build_info "$(printf '%s' "$_props" \
      | python3 -c "import sys,json; print(json.load(sys.stdin).get('build_info','') or '')" 2>/dev/null)")"
    [[ "$_props_kind" != "unknown" ]] && { echo "$_props_kind"; return 0; }
    echo "llamacpp"; return 0
  fi
  # Hint 2: the chat-completion response's system_fingerprint. vLLM emits
  # "vllm-0.20.2rc1.dev9+g01d4d1ad3-tp2-c9120464"; llama-server emits its build
  # string, e.g. "b10454-4df29be4f" (club-3090#1067).
  local fp
  fp="$(curl -sf -m 5 "${URL}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('system_fingerprint','') or '')" 2>/dev/null)"
  local k
  k="$(engine_kind_from_fingerprint "$fp")"
  [[ "$k" != "unknown" ]] && { echo "$k"; return 0; }
  # Hint 3: container name pattern as a fallback (cheap, no extra HTTP).
  # ⚠️ sglang-* was MISSING here until club-3090#1261. SGLang does not set a
  # `sglang-`-prefixed system_fingerprint, so hint 2 never matches it and every
  # SGLang run fell through to "unknown" — which meant the `case "$ENGINE_KIND"`
  # dispatch below skipped straight past the SGLang branch into the vLLM one and
  # SKIPPED the acceptance check. A dead DFlash2 drafter (sglang#39087) leaves
  # output correct and only collapses decode, so that skip is silent. The prefix
  # is the same one rebench-full.sh and club3090-env.sh already use.
  # The prefix arms themselves now live in scripts/lib/engine-kind.sh
  # (club-3090#1282) so adding an engine is a ONE-place change.
  k="$(engine_kind_from_container "$CONTAINER")"
  [[ "$k" != "unknown" ]] && { echo "$k"; return 0; }
  # Last, /v1/models' owned_by, which needs no container (as in verify-stress.sh).
  engine_kind_from_owned_by "$(curl -sf -m 5 "${URL}/v1/models" 2>/dev/null \
      | python3 -c "import sys,json; print(((json.load(sys.stdin).get('data') or [{}])[0] or {}).get('owned_by','') or '')" 2>/dev/null)"
  return 0
}

# True only when $CONTAINER names a real Docker container. `--type container`
# stops `docker inspect none` from matching Docker's built-in `none` *network*
# object (exit 0 on any Docker host), which let host-build CONTAINER=none runs
# slip past the "no container" guard into a phantom log lookup (club-3090#1067).
container_is_real() {
  [[ -n "${CONTAINER}" && "${CONTAINER}" != "none" ]] \
    && docker inspect --type container "${CONTAINER}" >/dev/null 2>&1
}

# Respect an inherited ENGINE_KIND (host builds behind a proxy that hides /props
# and use CONTAINER=none can't be auto-detected — club-3090#1067).
ENGINE_KIND="${ENGINE_KIND:-$(detect_engine)}"

# ---- Thinking-control detection -----------------------------------------
# WHICH chat_template_kwargs key controls reasoning is model-specific, and an
# unrecognised one is silently ignored. Detection lives in preflight.sh so the
# whole script layer shares one implementation; see the block header there for
# the failure mode and the escaping rule. Sets THINK_CONTROL / THINK_OFF_KW /
# THINK_ON_KW; override with VERIFY_THINK_OFF / VERIFY_THINK_ON.
if declare -F preflight_detect_thinking_control >/dev/null; then
  THINK_PROBE=1   # functional check: one extra request is harmless, coverage matters
  preflight_detect_thinking_control
else
  # preflight.sh not found — keep the historical request shape.
  THINK_CONTROL="enable_thinking"
  THINK_OFF_KW='{"enable_thinking": false}'
  THINK_ON_KW='{"enable_thinking": true}'
  THINK_OFF_STD=''; THINK_ON_STD=''
fi

# Token budgets AND request timeouts for the two short scored checks. An
# always-reasoning model whose switch this harness doesn't know needs room for
# the preamble as well as the answer — and raising the budget alone is a trap,
# because the extra tokens take extra wall-clock and the curl caps (30s/45s)
# would then fire instead. Scale both together. Every model with a detected
# switch is unaffected: the multiplier is 1 and the timeouts are unchanged.
TOK_SCALE=1
# Widen for BOTH "no switch at all" and "switch exists but has no OFF position".
# The second case is a thinking-only model (GLM-5.3-Flash: the dial accepts only
# low|high and every level still reasons). It used to fall through to TOK_SCALE=1
# and got a 30-token budget against ~30 tokens of unavoidable reasoning, which
# surfaces as "empty completion" and reads as a model fault rather than a budget.
if [[ "$THINK_CONTROL" == none* || "${THINK_ALWAYS_ON:-0}" == "1" ]]; then
  TOK_SCALE="${VERIFY_TOK_SCALE:-64}"
fi
MT_BASIC=$(( 30 * TOK_SCALE ))
MT_STREAM=$(( 120 * TOK_SCALE ))
if (( TOK_SCALE > 1 )); then
  TMO_BASIC=300; TMO_STREAM=300
else
  TMO_BASIC=30;  TMO_STREAM=45
fi
# [6] streaming tool-call and [11] vision have fixed caps of their own (512 / 400). An
# always-reasoning model spends them on the preamble before it calls the tool or answers:
# Muse-Glimmer 1.5 returned finish=length on [6] at 256 and empty content on [11] at 400
# (llama.cpp b13597 and Strata 0.2.41, one 3090; #2353). Widen both on the TOK_SCALE rule,
# with the time to match. A model with a real switch keeps 512 / 400 and 120 s / 180 s.
if (( TOK_SCALE > 1 )); then
  MT_TOOLSTREAM=4096; TMO_TOOLSTREAM=300; MT_VISION=4096; TMO_VISION="${VERIFY_LONG_TIMEOUT:-300}"
else
  MT_TOOLSTREAM=512;  TMO_TOOLSTREAM=120; MT_VISION=400;  TMO_VISION="${VERIFY_LONG_TIMEOUT:-180}"
fi

FAILED=0
run_check() {
  local label="$1"; shift
  if "$@"; then :; else FAILED=$((FAILED + 1)); fi
}

echo "Running FULL functional test against ${URL}"
echo "  model=${MODEL}  container=${CONTAINER}  engine=${ENGINE_KIND}"
echo "  thinking-control=${THINK_CONTROL}  off=${THINK_OFF_KW}  on=${THINK_ON_KW}"
# shellcheck source=lib/steering-state.sh
source "${ROOT_DIR}/scripts/lib/steering-state.sh"
steering_note "  " "$(steering_served "$URL" "" "$MODEL")"
(( TOK_SCALE > 1 )) && echo "  always-reasoning: budgets ×${TOK_SCALE} for [3]/[5]; [6] ${MT_TOOLSTREAM} tokens, [11] ${MT_VISION}"
echo ""

# --------------------------------------------------------------------
# 1. Server reachable
# --------------------------------------------------------------------
check_server() {
  echo "[1/11] Server reachable on /v1/models ..."
  if curl -sf -m 5 "${URL}/v1/models" >/dev/null 2>&1; then
    pass "server is serving"
  else
    fail "no response from ${URL}/v1/models" \
         "Start the stack: cd compose && docker compose up -d ; docker logs -f ${CONTAINER}"
  fi
}
run_check "server" check_server

# --------------------------------------------------------------------
# 2. Genesis patches applied
# --------------------------------------------------------------------
check_patches() {
  echo "[2/11] Genesis patches applied ..."
  # Genesis is a vLLM-only patcher. Skip cleanly on other engines instead of
  # leaving the user wondering whether "no Genesis marker" means a real
  # problem or a category error.
  case "$ENGINE_KIND" in
    llamacpp) skip "llama.cpp engine — Genesis is vLLM-only, not applicable"; return 0 ;;
    sglang)   skip "SGLang engine — Genesis is vLLM-only, not applicable";    return 0 ;;
    exllamav3) skip "exl3/TabbyAPI engine — Genesis is vLLM-only, not applicable"; return 0 ;;
    strata)   skip "Strata engine — Genesis is vLLM-only, not applicable";   return 0 ;;
    qengine)  skip "QEngine — Genesis is vLLM-only, not applicable";        return 0 ;;
    unknown)  ;;  # fall through; might still be vLLM under a non-standard container name
  esac
  if ! command -v docker >/dev/null 2>&1; then
    skip "docker not in PATH (host engine build?)"
    return 0
  fi
  if ! container_is_real; then
    skip "container '${CONTAINER}' not found (host engine build? CONTAINER=none for host endpoints)"
    return 0
  fi
  # Anchors updated 2026-05-02 for Genesis v7.14+ logging conventions (the old
  # "[OK] Qwen3 tool_call fix" string is no longer emitted; markers are now
  # "[Genesis] applied:" per patch + "apply_all elapsed" at the end + "FAILED:"
  # for any patch that errored). Reported by @troymroberts in club-3090#25.
  #
  # Don't tail — Genesis v7.14+ emits 50+ "[Genesis] applied:" lines plus a
  # dispatcher matrix dump, so tail -10 was cutting off the canonical
  # "apply_all elapsed:" anchor that fires LAST. Reported by @JusefPol in
  # club-3090#29. We grep -q each anchor in priority order on the full log.
  local docker_logs
  docker_logs="$(docker logs "${CONTAINER}" 2>&1)"
  # Use here-strings instead of pipes — when grep -q matches early it closes
  # stdin, and the upstream `echo` then writes to a closed pipe → "Broken pipe"
  # on stderr (issue #101 by @a-p-l). Here-strings feed the variable directly
  # to grep without the pipe race.
  if grep -q "\[Genesis\] FAILED" <<< "$docker_logs"; then
    fail "Genesis apply_all reported FAILED patch(es)" \
         "Inspect: docker logs ${CONTAINER} 2>&1 | grep -E 'Genesis.*FAILED' | head"
  elif grep -q "apply_all elapsed" <<< "$docker_logs"; then
    pass "Genesis patches applied (apply_all completed clean)"
  elif grep -q "\[Genesis\] applied:" <<< "$docker_logs"; then
    pass "Genesis patches applied (partial log — apply_all may still be running)"
  elif container_loads_genesis; then
    skip "no Genesis marker in logs (container restarted, or Genesis not loaded)"
  else
    # No shipped compose has loaded Genesis since 2026-07-06, so on a plain vLLM
    # container the old hint above read like a fault (paulp83, #1700).
    skip "not applicable — this container doesn't load Genesis (no Genesis mount, no GENESIS_* setting)"
  fi
}

# container_loads_genesis — the container mounts Genesis's patch tree (vllm/_genesis)
# or sets a GENESIS_* variable: the two ways a compose has ever turned it on.
container_loads_genesis() {
  local spec
  spec="$(docker inspect --format '{{range .Mounts}}{{.Source}} {{.Destination}}{{"\n"}}{{end}}{{range .Config.Env}}{{.}}{{"\n"}}{{end}}' "${CONTAINER}" 2>/dev/null)" || return 0
  command grep -qE '(^|[/ ])_genesis([/ ]|$)|^GENESIS_' <<< "$spec"
}
run_check "patches" check_patches

# --------------------------------------------------------------------
# Cold-start warmup (not a scored check)
# --------------------------------------------------------------------
# The first real inference after a multi-minute boot pays cudagraph/JIT
# compile for that shape. Without this, [3/11] (a 30s-capped request) is the
# one that eats the cold start and false-fails while every later check passes
# on the now-warm engine. Fire one discard-result request with a generous cap
# so all *scored* checks reflect warm-engine behavior. Failure here is
# non-fatal (a real outage still surfaces on [3/11]).
echo "[warmup] priming engine (cold cudagraph/JIT, up to 180s, not scored) ..."
curl -sf -m 180 "${URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"ping\"}],
    \"max_tokens\": 1,
    \"temperature\": 0.0,
    ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
  }" >/dev/null 2>&1 && echo "[warmup] engine warm" || echo "[warmup] warmup request did not return in 180s — [3/11] will surface a real outage if present"

# --------------------------------------------------------------------
# 3. Basic completion — Paris sanity
# --------------------------------------------------------------------
check_basic() {
  echo "[3/11] Basic completion — capital of France ..."
  local resp
  resp="$(curl -sf -m ${TMO_BASIC} "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of France? One short sentence.\"}],
      \"max_tokens\": ${MT_BASIC},
      \"temperature\": 0.6,
      ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
    }")" || { fail "completion request failed" "Check docker logs ${CONTAINER}"; return 1; }
  local content
  content="$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null || true)"
  if command grep -qi "Paris" <<<"$content"; then
    pass "reply contains 'Paris'"
  else
    fail "reply didn't mention Paris: $(echo "$content" | head -c 80)" \
         "Model may be loading badly or wrong chat template."
  fi
}
run_check "basic" check_basic

# --------------------------------------------------------------------
# 4. Tool calling
# --------------------------------------------------------------------
check_tools() {
  echo "[4/11] Tool calling ..."
  if [[ "${SKIP_TOOLS:-0}" == "1" ]]; then
    skip "SKIP_TOOLS=1 (expected for default config — see README Known issue)"
    return 0
  fi
  local resp
  resp="$(curl -sf -m 60 "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in San Francisco? Use the get_weather tool.\"}],
      \"tools\": [{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],
      \"tool_choice\": \"auto\", \"max_tokens\": 200, \"temperature\": 0.3,
      ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
    }")" || { fail "tool-call request failed" "Check docker logs"; return 1; }
  local tool_calls
  tool_calls="$(echo "$resp" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    tc = d['choices'][0]['message'].get('tool_calls')
    if tc:
        print(json.dumps(tc, indent=2))
    else:
        content = d['choices'][0]['message'].get('content') or ''
        if '<tool_call>' in content:
            print('__INLINED__')
        else:
            print('__NONE__')
except Exception as e:
    print(f'__PARSE_ERROR__: {e}')
" 2>&1)"
  if command grep -q "__INLINED__" <<<"$tool_calls"; then
    # This hint was hardcoded to the Qwen3.6/vLLM cause and printed on EVERY engine.
    # A GLM-on-llama.cpp reporter was told "MTP x TurboQuant incompat, use
    # docker-compose.tools.yml" — a file that does not exist for that model, naming a
    # mechanism absent from their stack (club-3090#1250). A hint that confidently names
    # the WRONG cause is worse than no hint: it sends the reporter to fix something that
    # was never broken, and they cannot tell it is wrong without knowing the codebase.
    case "$ENGINE_KIND" in
      llamacpp)
        fail "model emitted <tool_call> as inline text (tool_calls[] empty)" \
             "llama.cpp builds its tool parser by statically walking the chat template. If the template uses constructs minja cannot evaluate, parser generation FAILS and the tags stay in content. Re-send a request WITH tools and look for HTTP 400 'Unable to generate parser for this template' — if present this is template/minja, not the model or the quant (GLM-5.3-Flash hits it at _args.items(): club-3090#1250). Otherwise check --jinja and --chat-template-file." ;;
      sglang)
        fail "model emitted <tool_call> as inline text (tool_calls[] empty)" \
             "Check --tool-call-parser matches the model family (qwen3_coder on the Qwen3.x composes) and that the chat template emits the format that parser expects." ;;
          exllamav3)
            fail "model emitted <tool_call> as inline text (tool_calls[] empty)" \
                 "exl3/TabbyAPI picks the parser with --tool-format (qwen3_coder for Qwen3.x, glm4_5 for GLM); unset, the server emits the tags as plain text. Also check --tool-calls-in-reasoning matches how the model emits calls while reasoning is on." ;;
      strata)
        fail "model emitted <tool_call> as inline text (tool_calls[] empty)" \
             "Strata parses tool calls in its own server (serve/), not through a --tool-call-parser flag. Check the image's Strata version (GET /metrics engine.version) against upstream's tool-call fixes, and whether the request's tools reached the template (GET /props chat_template)." ;;
      *)
        fail "model emitted <tool_call> as inline text (tool_calls[] empty)" \
             "On the Qwen3.6 vLLM tiers this is the MTP x TurboQuant incompat - use docker-compose.tools.yml or .tools-text.yml (README Known issues). On other stacks check --tool-call-parser and the chat template first." ;;
    esac
  elif command grep -qi "get_weather" <<<"$tool_calls"; then
    pass "tool_calls[] populated with get_weather"
  else
    fail "unexpected tool_calls structure" "Raw: $(echo "$tool_calls" | head -c 300)"
  fi
}
run_check "tools" check_tools

# --------------------------------------------------------------------
# 5. Streaming — SSE chunks add up to coherent text
# --------------------------------------------------------------------
check_streaming() {
  echo "[5/11] Streaming (SSE) ..."
  # Collect streamed chunks for 15 seconds max
  local stream_out
  stream_out="$(curl -sf -m ${TMO_STREAM} --no-buffer "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Write a three-sentence haiku about debugging.\"}],
      \"max_tokens\": ${MT_STREAM},
      \"temperature\": 0.6,
      \"stream\": true,
      ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
    }" 2>/dev/null)" || { fail "streaming request failed" "Check docker logs"; return 1; }

  local text chunks
  text="$(echo "$stream_out" | python3 -c "
import sys, json
text = ''
chunks = 0
for line in sys.stdin:
    line = line.strip()
    if not line or not line.startswith('data: '):
        continue
    payload = line[6:]
    if payload == '[DONE]':
        break
    try:
        d = json.loads(payload)
        dd = d['choices'][0].get('delta', {})
        delta = dd.get('content') or ''
        # Reasoning chunks prove the stream is live too ('reasoning' on vLLM >= 0.34,
        # 'reasoning_content' elsewhere). No backticks here: this python sits in a bash
        # double-quoted string, where they run as commands. Counting content alone failed a healthy
        # speculative-decoding boot: DSpark emits up to 8 tokens per chunk, so a
        # 20-token haiku arrived as 3 content chunks (Inkling-2-Mini, 2026-11-21).
        if delta:
            text += delta
        if delta or dd.get('reasoning_content') or dd.get('reasoning'):
            chunks += 1
    except Exception:
        pass
print(f'{chunks}||{text}')
" 2>/dev/null)"
  chunks="${text%%||*}"
  local final_text="${text#*||}"
  if [[ -z "$final_text" ]] || [[ "$chunks" == "0" ]]; then
    fail "no streaming content received ($chunks chunks)" \
         "Streaming broken — check that vLLM isn't buffering. stream_out head: $(echo "$stream_out" | head -c 200)"
  elif [[ "$chunks" -lt 5 ]]; then
    fail "suspiciously few chunks ($chunks) for 120 max_tokens" \
         "SSE may be buffering. Final text: $(echo "$final_text" | head -c 120)"
  elif [[ ${#final_text} -lt 20 ]]; then
    fail "streamed text too short (${#final_text} chars)" \
         "Content: $final_text"
  else
    pass "streamed $chunks chunks, ${#final_text} chars:  $(echo "$final_text" | head -c 80 | tr '\n' ' ')..."
  fi
}
run_check "streaming" check_streaming

# --------------------------------------------------------------------
# 6. Streaming tool-calls (thinking-on) — the intersection [4]+[5] cover
#    separately. club-3090#145 / vLLM#39056 live here: with reasoning on,
#    the tool call can drop at the </think>->tool_call boundary over SSE
#    (no delta.tool_calls; <tool_call> XML leaks into delta.content;
#    finish_reason=stop). Uses tool_choice=auto (the clean path on v0.22.0);
#    tool_choice=required + MTP is a known-open drop — vLLM#39598, see UPSTREAM.md.
#    The cap is 512 tokens because the reasoning comes first: Muse-Glimmer 1.5
#    on Strata 0.2.41 answers this request in about 120 or about 287 tokens,
#    and 256 cut the long reply off before the call (1 pass in 10 at 256, 10 in
#    10 at 512). The timeout grows with the cap, so the curl limit doesn't fire
#    first. A model that makes the call early stops there and takes no longer.
#    An always-reasoning model (TOK_SCALE > 1) gets 4096 and 300 s: on llama.cpp
#    Glimmer's reply ran past 256 at reasoning_effort=high (#2353).
# --------------------------------------------------------------------
check_streaming_tools() {
  echo "[6/11] Streaming tool-calls (thinking-on) ..."
  if [[ "${SKIP_TOOLS:-0}" == "1" ]]; then
    skip "SKIP_TOOLS=1 (expected for default config — see README Known issue)"
    return 0
  fi
  local stream_out tools_cap="${MT_TOOLSTREAM}"
  stream_out="$(curl -sf -m "${TMO_TOOLSTREAM}" --no-buffer "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in San Francisco? Use the get_weather tool.\"}],
      \"tools\": [{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],
      \"tool_choice\": \"auto\", \"max_tokens\": ${tools_cap}, \"temperature\": 0.3,
      \"stream\": true,
      ${THINK_ON_STD}\"chat_template_kwargs\": ${THINK_ON_KW}
    }" 2>/dev/null)" || { fail "streaming tool-call request failed" "Check docker logs"; return 1; }
  local verdict
  verdict="$(echo "$stream_out" | python3 -c "
import sys, json
content=''; tool_name=''; finish=None
for line in sys.stdin:
    line=line.strip()
    if not line.startswith('data: '): continue
    p=line[6:]
    if p=='[DONE]': break
    try: d=json.loads(p)
    except Exception: continue
    for ch in d.get('choices', []):
        delta=ch.get('delta') or {}
        if delta.get('content'): content+=delta['content']
        for tc in delta.get('tool_calls') or []:
            fn=tc.get('function') or {}
            if fn.get('name'): tool_name+=fn['name']
        if ch.get('finish_reason'): finish=ch['finish_reason']
if tool_name and finish=='tool_calls' and '<tool_call>' not in content:
    print('OK:'+tool_name)
elif '<tool_call>' in content:
    print('INLINED')
else:
    print('NONE:finish='+str(finish))
" 2>&1)"
  if [[ "$verdict" == OK:*get_weather* ]]; then
    pass "streamed delta.tool_calls (get_weather) + finish_reason=tool_calls, no <tool_call> leak"
  elif [[ "$verdict" == "INLINED" ]]; then
    fail "tool-call DROPPED over streaming — <tool_call> leaked into delta.content" \
         "club-3090#145 / vLLM#39056 streaming class. (tool_choice=required+MTP is a separate known drop — #39598.)"
  elif [[ "$verdict" == "NONE:finish=length" ]]; then
    fail "no streamed tool-call: the reply used all ${tools_cap} tokens before making the call" \
         "The model reasoned past the cap; a reply cut off here says nothing about the parser. Raw head: $(echo "$stream_out" | head -c 200)"
  else
    fail "no streamed tool-call ($verdict)" "Raw head: $(echo "$stream_out" | head -c 200)"
  fi
}
run_check "streaming_tools" check_streaming_tools

# --------------------------------------------------------------------
# 7. Thinking mode — reasoning + content both populated
# --------------------------------------------------------------------
check_thinking() {
  echo "[7/11] Thinking / reasoning mode ..."
  # enable_thinking: true (Qwen3 default). A problem that takes a couple of steps:
  # this used to ask "What is 2+2?", which adaptive and concise thinkers
  # (MiMo, ThinkingCap) rightly answer with little or no reasoning, so the check
  # failed healthy boots. max_tokens still bounds the verbose models.
  #
  # An ADAPTIVE thinker decides per request whether to reason at all, and its
  # template leaves that choice to the model (no `<think>` opener). On the train
  # question MiMo-V2.6 reasoned on 4 of 20 asks at temperature 0.3 (2026-11-13), so
  # the check failed most healthy boots. When the easy question comes back with no
  # reasoning, one harder question decides; MiMo reasoned on it 10 of 10. A model
  # that reasons on the easy question never sends the second request.
  local easy="A train leaves at 14:35 and the trip takes 3 hours and 13 minutes. What time does it arrive? Answer with the time only."
  local hard="A tank is filled by pipe A in 6 hours and by pipe B in 9 hours, while pipe C empties it in 12 hours. Starting empty, A and B run together for 2 hours, then C is also opened. How many more hours until the tank is full? Give the answer as a fraction."
  local resp analyzed r_len c_len fin r_head c_head via=""
  _thinking_ask() {
    curl -sf -m 120 "${URL}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d "{
        \"model\": \"${MODEL}\",
        \"messages\": [{\"role\": \"user\", \"content\": \"$1\"}],
        \"max_tokens\": 4000,
        \"temperature\": 0.3,
        ${THINK_ON_STD}\"chat_template_kwargs\": ${THINK_ON_KW}
      }"
  }
  _thinking_parse() {
    python3 -c "
import sys, json
d = json.load(sys.stdin)
msg = d['choices'][0]['message']
reasoning = msg.get('reasoning') or msg.get('reasoning_content') or ''
content = msg.get('content') or ''
finish = d['choices'][0].get('finish_reason')
print(f'{len(reasoning)}|{len(content)}|{finish}|{(reasoning[:60] or \"(empty)\").replace(chr(10), \" \")}|{(content[:60] or \"(empty)\").replace(chr(10), \" \")}')
" 2>/dev/null
  }
  resp="$(_thinking_ask "$easy")" || { fail "thinking request failed" "Check docker logs"; return 1; }
  analyzed="$(echo "$resp" | _thinking_parse)"
  IFS='|' read -r r_len c_len fin r_head c_head <<< "$analyzed"
  if [[ "$r_len" == "0" ]]; then
    resp="$(_thinking_ask "$hard")" || { fail "thinking request failed (the harder second question)" "Check docker logs"; return 1; }
    analyzed="$(echo "$resp" | _thinking_parse)"
    IFS='|' read -r r_len c_len fin r_head c_head <<< "$analyzed"
    via=" — on the harder second question; the easy one got no reasoning (an adaptive thinker)"
  fi
  if [[ -z "$r_len" ]]; then
    fail "couldn't parse thinking response" "$(echo "$resp" | head -c 300)"
  elif [[ "$r_len" == "0" ]]; then
    fail "reasoning field empty on both questions (thinking mode didn't engage)" \
         "May indicate Genesis Patch 12 didn't land or chat_template_kwargs not honored. content='$c_head'"
  elif [[ "$c_len" == "0" ]] && [[ "$fin" == "length" ]]; then
    # Reasoning populated but model didn't finish before max_tokens — thinking
    # mode is working (reasoning field extracted cleanly), just verbose.
    pass "reasoning $r_len chars (model kept thinking, hit max_tokens before finishing — Qwen3.6 is verbose; thinking IS extracting correctly)${via}"
    printf "    \033[2mreasoning head:\033[0m %s...\n" "$r_head"
  elif [[ "$c_len" == "0" ]]; then
    fail "reasoning present but content empty, finish=$fin (not length)${via}" \
         "Likely genuine stall — finish_reason should be length if it's just verbosity. reasoning: $r_head"
  elif [[ "$r_len" -lt 50 ]]; then
    # Short but present, with an answer in content: thinking engaged and was parsed
    # into its own field, which is what this check tests. How much a model thinks
    # is a trait (ThinkingCap is concise), not a fault. It used to FAIL here.
    pass "reasoning $r_len chars (short — a concise thinker; thinking engaged and parsed), content $c_len chars (finish=$fin)${via}"
    printf "    \033[2mreasoning:\033[0m %s\n" "$r_head"
  else
    pass "reasoning $r_len chars, content $c_len chars (finish=$fin)${via}"
    printf "    \033[2mreasoning:\033[0m %s...\n" "$r_head"
    printf "    \033[2mcontent:  \033[0m %s...\n" "$c_head"
  fi
}
run_check "thinking" check_thinking

# --------------------------------------------------------------------
# 8. Thinking ends — an explicit budget is enforced, and the slug's own
#    default reaches a request that sends none (club-3090 #2271).
#
# The witness is the ENGINE's account, not a text heuristic. /api/stats
# `thinking` carries requests_with_budget, forced_budget, forced_max_tokens,
# empty_after_forced_close, budget_from{source: count} and budget_default
# (0 = the slug declares no default). budget_source() in the server names the
# source of each request's budget: request | effort:<level> | default | none.
#
# Only QEngine keeps that account, so other engines skip by name (their budgets
# are checked by scripts/probe-effort-budget.sh). The metrics port is not
# published, so a container is read from inside it; a bare-metal QEngine is read
# from QE_STATS_URL, which also overrides the engine detection.
#
# The budget is 64 tokens (THINK_ENDS_BUDGET overrides). At 200, Qwen4-35B-A3B
# usually ended its thinking on its own just under the budget (167-194 tokens on
# this question), so the close was never exercised and the step failed a healthy
# server. Thinking that ends on its own within the budget is not a failure: the
# reasoning-token count in `usage` tells it apart from a budget that was ignored,
# and part 1 then skips with that reason.
#
# A model QEngine can't close the thinking of (no grammar C API, or a tokenizer
# without <think> tokens, e.g. Inkling-2-Mini) still keeps the counters, so the
# step can't tell it from a server that dropped the budget. QEngine says which at
# start-up ("thinking budget: not enforced …"), so a container whose log carries
# that line skips with it; without the line a budget that never reached the
# request still fails.
# --------------------------------------------------------------------
think_stats() {
  local py='import sys,json,urllib.request
try:
    d = json.load(urllib.request.urlopen(sys.argv[1], timeout=6))
except Exception:
    sys.exit(3)
t = d.get("thinking")
print(json.dumps(t) if isinstance(t, dict) else "")'
  if [[ -n "${QE_STATS_URL:-}" ]]; then
    python3 -c "$py" "$QE_STATS_URL" 2>/dev/null
  elif [[ "${CONTAINER:-}" != "none" ]] && command -v docker >/dev/null 2>&1 \
       && docker inspect "${CONTAINER}" >/dev/null 2>&1; then
    docker exec "$CONTAINER" python3 -c "$py" "${QE_STATS_IN_URL:-http://127.0.0.1:9393/api/stats}" 2>/dev/null
  fi
}

# QEngine's own start-up line when it can't enforce a thinking budget on the loaded model. Read from the
# container's log through a process substitution: under this script's pipefail, `docker logs | grep -q`
# reports the early exit of grep as a failure (#1574). A bare-metal server (no container) returns false.
think_budget_unsupported() {
  [[ -n "${CONTAINER:-}" && "${CONTAINER}" != "none" ]] || return 1
  command -v docker >/dev/null 2>&1 || return 1
  command grep -q -m1 -F "thinking budget: not enforced" < <(docker logs "$CONTAINER" 2>&1)
}

check_thinking_ends() {
  echo "[8/11] Thinking ends — an explicit budget is enforced, the slug default reaches requests that send none ..."
  if [[ -z "${QE_STATS_URL:-}" && "${ENGINE_KIND:-}" != "qengine" ]]; then
    skip "engine ${ENGINE_KIND:-unknown}: this step reads QEngine's thinking counters and does not check this engine's budget (scripts/probe-effort-budget.sh checks vLLM and SGLang budgets)"
    return 0
  fi
  local s0 s1 src
  s0="$(think_stats)"
  if [[ -z "$s0" ]]; then
    skip "no thinking account from QEngine's metrics port (a bare-metal server: set QE_STATS_URL)"
    return 0
  fi
  # A build without the budget surface (no budget_default in the thinking block) has nothing to check.
  if ! printf '%s' "$s0" | python3 -c 'import sys,json; sys.exit(0 if json.load(sys.stdin).get("budget_default") is not None else 1)' 2>/dev/null; then
    skip "this QEngine build reports no thinking budget surface"
    return 0
  fi
  if think_budget_unsupported; then
    skip "QEngine doesn't enforce thinking budgets on this model (its start-up line: 'thinking budget: not enforced'), so there is no close to check"
    return 0
  fi

  local q="A tank is filled by pipe A in 6 hours and pipe B in 9 hours, while pipe C empties it in 12 hours. Starting empty, A and B run together for 2 hours, then C is also opened. How many more hours until the tank is full? Give the answer as a fraction."
  local budget="${THINK_ENDS_BUDGET:-64}"
  local body resp
  body="{\"model\": \"${MODEL}\", \"messages\": [{\"role\": \"user\", \"content\": \"${q}\"}], \"max_tokens\": 2048, \"temperature\": 0.3, ${THINK_ON_STD}\"chat_template_kwargs\": ${THINK_ON_KW}, \"thinking_token_budget\": ${budget}}"
  resp="$(curl -sf -m 180 "${URL}/v1/chat/completions" -H "Content-Type: application/json" -d "$body")" \
    || { fail "budgeted thinking request failed" "Check server logs."; return 1; }
  s1="$(think_stats)"

  # Reasoning-token count: usage.completion_tokens_details.reasoning_tokens (QEngine reports it), else
  # usage.reasoning_tokens; "-" when neither is there.
  local parsed
  parsed="$(printf '%s' "$resp" | python3 -c '
import sys, json
d = json.load(sys.stdin)
m = d["choices"][0]["message"]
r = m.get("reasoning") or m.get("reasoning_content") or ""
c = m.get("content") or ""
fin = d["choices"][0].get("finish_reason")
tc = m.get("tool_calls") or []
u = d.get("usage") or {}
rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
if rt is None:
    rt = u.get("reasoning_tokens")
print(f"{len(r)}|{len(c)}|{len(tc)}|{fin}|{rt if isinstance(rt, int) else chr(45)}")' 2>/dev/null)" || { fail "couldn't parse the budgeted reply" "$(printf '%s' "$resp" | head -c 300)"; return 1; }
  local r_len c_len n_tc fin r_tok
  IFS='|' read -r r_len c_len n_tc fin r_tok <<< "$parsed"

  if [[ "${r_len:-0}" == "0" ]]; then
    skip "no reasoning on this slug (thinking did not engage; step 7 covers engagement)"
    return 0
  fi
  # Part 1 — an explicit budget is enforced. The engine's counter separates a
  # budget close from a max_tokens close, which is the whole point of the check.
  local counts fb0 fb1 ef0 ef1 req_d
  counts="$(python3 -c '
import sys, json
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
g = lambda d, k: int(d.get(k) or 0)
req = int((b.get("budget_from") or {}).get("request", 0)) - int((a.get("budget_from") or {}).get("request", 0))
print(g(a, "forced_budget"), g(b, "forced_budget"), g(a, "empty_after_forced_close"), g(b, "empty_after_forced_close"), req)' "$s0" "${s1:-null}" 2>/dev/null)" \
    || { fail "couldn't read the thinking counters after the budgeted request" "think_stats returned: $(printf '%s' "$s1" | head -c 200)"; return 1; }
  read -r fb0 fb1 ef0 ef1 req_d <<< "$counts"
  if [[ "$req_d" -lt 1 ]]; then
    fail "the request's thinking_token_budget was not counted as a request budget (budget_from.request +${req_d})" \
         "QEngine's budget_source() should name 'request' for a thinking_token_budget field; the budget never reached the request."
    return 1
  fi
  local answered=1
  [[ "${c_len:-0}" == "0" && "${n_tc:-0}" == "0" ]] && answered=0
  if [[ "$fb1" -gt "$fb0" ]]; then
    if [[ "$ef1" -gt "$ef0" ]]; then
      fail "a forced close left the reply empty (empty_after_forced_close ${ef0} -> ${ef1})" \
           "The budget cuts thinking but no answer follows — the failure mode this step exists for."
      return 1
    fi
    if [[ "$answered" == "0" ]]; then
      fail "budget close fired but neither content nor a tool call followed (finish=${fin})" \
           "reasoning ${r_len} chars, content 0, tool_calls 0. See #2052."
      return 1
    fi
    pass "explicit ${budget}-token budget enforced: forced_budget ${fb0} -> ${fb1}, reasoning ${r_tok} tokens, answer ${c_len} chars / ${n_tc} tool call(s)"
  elif [[ "$r_tok" =~ ^[0-9]+$ ]] && (( r_tok <= budget + 8 )); then
    # Ended on its own within the budget (+8: tokens a drafter can accept past it in one step).
    if [[ "$answered" == "0" ]]; then
      fail "thinking ended on its own (${r_tok} tokens) but neither content nor a tool call followed (finish=${fin})" \
           "reasoning ${r_len} chars, content 0, tool_calls 0. See #2052."
      return 1
    fi
    skip "part 1: thinking ended on its own at ${r_tok} tokens, within the ${budget}-token budget, so the close was not exercised (a smaller THINK_ENDS_BUDGET exercises it)"
  elif [[ "$r_tok" =~ ^[0-9]+$ ]]; then
    fail "a ${budget}-token budget was not enforced: the reply reasoned ${r_tok} tokens with no forced close (forced_budget ${fb0} -> ${fb1})" \
         "The request's budget was counted (budget_from.request +${req_d}) but thinking ran past it; finish=${fin}."
    return 1
  else
    fail "a ${budget}-token budget did not force a close (forced_budget ${fb0} -> ${fb1}), and the reply reports no reasoning-token count" \
         "Without usage.completion_tokens_details.reasoning_tokens a natural end can't be told from an ignored budget; reasoning ${r_len} chars, finish=${fin}."
    return 1
  fi

  # Part 2 — the slug's own default reaches a request that sends none.
  local bdef
  bdef="$(printf '%s' "$s0" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(json.dumps(d.get("budget_default")))' 2>/dev/null)"
  if [[ "$bdef" == "0" ]]; then
    skip "this slug declares no default budget (budget_default=0) — part 2 not applicable"
    return 0
  fi
  local body2 resp2 s2
  body2="{\"model\": \"${MODEL}\", \"messages\": [{\"role\": \"user\", \"content\": \"${q}\"}], \"max_tokens\": 2048, \"temperature\": 0.3, ${THINK_ON_STD}\"chat_template_kwargs\": ${THINK_ON_KW}}"
  resp2="$(curl -sf -m 180 "${URL}/v1/chat/completions" -H "Content-Type: application/json" -d "$body2")" \
    || { fail "the no-budget request failed" "Check server logs."; return 1; }
  s2="$(think_stats)"
  src="$(python3 -c '
import sys, json
a = json.loads(sys.argv[1]).get("budget_from") or {}
b = json.loads(sys.argv[2]).get("budget_from") or {}
new = {k: v - a.get(k, 0) for k, v in b.items() if v != a.get(k, 0)}
print(",".join(k for k in new if k != "none") or ("none" if new else ""))' "$s1" "${s2:-null}" 2>/dev/null)"
  case "$src" in
    "") fail "the no-budget request recorded no budget source" \
            "budget_from did not move; the default (${bdef}) is declared but never applied." ;;
    "none") fail "a request that sends no budget was treated as budget-less despite a declared default" \
                "budget_from gained only 'none' — the per-effort map or the 'default:' entry is not reaching this request." ;;
    *) pass "the slug default reached a request that sends none (budget_from += ${src}; budget_default=${bdef})" ;;
  esac
}
run_check "thinking_ends" check_thinking_ends
# --------------------------------------------------------------------
# 9. Output quality / cascade detection — 2K-token completion, scan
#    for the silent <tool_call> inline cascade (MTP × TurboQuant bug)
#    and for repetitive degeneracy (stale-draft / sampling collapse).
# --------------------------------------------------------------------
check_output_quality() {
  echo "[9/11] Output quality / cascade detection (2K-token completion) ..."
  local resp
  # ⚠️ Scaled, not fixed: a 2K-token generation on a CPU-OFFLOAD slug runs at
  # ~10-23 t/s, so it needs 200-400s — DeepSeek-V4-Flash measured 217s and the
  # old hardcoded 180s failed a HEALTHY server. Raise via VERIFY_LONG_TIMEOUT.
  resp="$(curl -sf -m "${VERIFY_LONG_TIMEOUT:-180}" "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Write a detailed 1500-word essay explaining how transformer attention works. Cover: query/key/value projections, scaled dot-product attention, softmax, multi-head attention, positional encodings, and a brief comparison with RNN-based attention.\"}],
      \"max_tokens\": 2000,
      \"temperature\": 0.6,
      ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
    }")" || { fail "output quality request failed" "Check docker logs ${CONTAINER}"; return 1; }

  local analysis
  analysis="$(echo "$resp" | python3 -c "
import sys, json, re
try:
    d = json.load(sys.stdin)
    msg = d['choices'][0]['message']
    c = msg.get('content') or ''
    # Thinking models put the reasoning elsewhere; an empty content with a
    # non-empty reasoning trace is a spent budget, not a dead generator.
    r = msg.get('reasoning_content') or msg.get('reasoning') or ''
    rlen = len(r)
    finish = d['choices'][0].get('finish_reason') or 'n/a'
    clen = len(c)
    cascade = 'tool_call_cascade' if '<tool_call>' in c else 'none'
    # Repetitive cascade: same non-empty line appearing >=5 times consecutively
    lines = [l.strip() for l in c.split('\n') if l.strip()]
    max_repeat, cur_line, cur_count = 0, '', 0
    for l in lines:
        if l == cur_line:
            cur_count += 1
            max_repeat = max(max_repeat, cur_count)
        else:
            cur_line, cur_count = l, 1
    # Lexical variety over the first 200 words (samples coherence)
    words = re.findall(r\"[A-Za-z']+\", c.lower())
    sample = words[:200]
    variety = (len(set(sample)) / len(sample)) if sample else 0.0
    print(f'{clen}|{cascade}|{max_repeat}|{variety:.3f}|{finish}|{rlen}')
except Exception as e:
    print(f'err|{e}|0|0|n/a|0')
" 2>/dev/null)"

  IFS='|' read -r clen cascade max_repeat variety finish rlen <<< "$analysis"
  if [[ "$clen" == "err" ]]; then
    fail "couldn't parse response: $cascade" "$(echo "$resp" | head -c 200)"
  elif [[ "${clen:-0}" == "0" && "$finish" == "length" ]]; then
    # finish=length means tokens WERE generated — they just never reached content.
    # On a thinking model whose thinking switch is inert, the reasoning trace eats
    # the whole budget. That is not a silent generation failure and must not be
    # scored as one (see GLM-5.3-Flash: no per-request thinking switch takes effect).
    skip "coherence INCONCLUSIVE — no content but ${rlen:-0} reasoning chars, finish=length (budget spent on reasoning; raise max_tokens or disable thinking)"
  elif [[ "${clen:-0}" == "0" ]]; then
    fail "empty completion (finish=${finish})" "Likely silent generation failure"
  elif [[ "$cascade" == "tool_call_cascade" ]]; then
    fail "MTP × TurboQuant cascade — <tool_call> emitted in normal text" \
         "Genesis P64/P65 not active or compose using broken MTP path. See README Known issues."
  elif [[ "${max_repeat:-0}" -ge 5 ]]; then
    fail "repetitive degeneracy — line repeats ${max_repeat}× consecutively" \
         "Sampling collapsed (stale-draft? sampler bug?). Check finish_reason=${finish}, vLLM ngram/spec settings."
  elif python3 -c "import sys; sys.exit(0 if float('${variety:-0}') >= 0.30 else 1)" 2>/dev/null; then
    pass "output OK — ${clen} chars, variety=${variety}, max_line_repeat=${max_repeat}, finish=${finish}"
  else
    fail "low lexical variety (${variety}, threshold 0.30)" \
         "Possible degenerate output. clen=${clen}, finish=${finish}"
  fi
}
run_check "output_quality" check_output_quality

# --------------------------------------------------------------------
# 10. MTP acceptance length — assert spec-decode is contributing.
#    The default floor is 2.0 (target_only baseline = 1.0); production Qwen
#    profiles see AL 3.4-3.8 with n=3. With one draft token AL cannot exceed 2.0,
#    so a vLLM line with a single per-position rate gets 1.5 instead.
#    MTP_ACCEPT_MIN permits a profile-specific measured floor when a shallower
#    drafter is independently throughput-positive; it always wins.
# --------------------------------------------------------------------
check_mtp_acceptance() {
  echo "[10/11] MTP acceptance length threshold ..."
  # Spec-decode metrics extraction is engine-specific:
  #   vLLM emits "SpecDecoding metrics: Mean acceptance length: N.NN" to stdout
  #   llama.cpp llama-server prints a per-request "draft acceptance = …" line (below)
  #   SGLang, Strata, Project Maya and exl3 each have their own (below)
  case "$ENGINE_KIND" in
    llamacpp)
      # ⚠ THIS USED TO `skip` ON EVERY llama.cpp SLUG ("vLLM-log-format-specific"), so a dead
      # drafter passed here: speculative decoding rejects bad drafts, the output stays correct
      # and only decode slows. Every drafter type llama-server runs (MTP, a draft model,
      # DFlash, n-gram) counts through the same per-request stats, so one parser covers them.
      if ! container_is_real; then
        skip "container '${CONTAINER}' not found (CONTAINER=none for host endpoints)"
        return 0
      fi
      local lc_cfg lc_since lc_out="" lc_try lc_rate lc_acc lc_gen=0 lc_min lc_floor
      lc_cfg="$(llamacpp_spec_args "${CONTAINER}")"
      lc_floor="${LLAMACPP_DRAFT_MIN_SAMPLE:-16}"
      if ! [[ "$lc_floor" =~ ^[0-9]+$ ]]; then
        fail "invalid LLAMACPP_DRAFT_MIN_SAMPLE=${lc_floor}" "Set a whole number of drafted tokens."
        return 1
      fi
      for lc_try in 1 2; do
        lc_since="$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)"
        curl -sf -m 300 "${URL}/v1/chat/completions" \
          -H "Content-Type: application/json" \
          -d "{
            \"model\": \"${MODEL}\",
            \"messages\": [{\"role\": \"user\", \"content\": \"Count from 1 to 80, one number per line.\"}],
            \"max_tokens\": 500,
            \"temperature\": 0.0,
            ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
          }" >/dev/null 2>&1 || { fail "acceptance-trigger request failed" "Check docker logs"; return 1; }
        sleep 2
        lc_out="$(docker logs --since "${lc_since}" "${CONTAINER}" 2>&1 | llamacpp_draft_rate)"
        # A second request when the first gave too small a sample to judge: an n-gram
        # drafter (ngram-mod) has little to match on the first request after a boot. On
        # our rig it drafted nothing, then 200/200 on the same request. On #1857's it
        # drafted ONE token, which was rejected, and a 0/1 sample failed the check.
        [[ -z "$lc_out" && -z "$lc_cfg" ]] && break
        read -r _ _ lc_gen _ <<<"${lc_out:-0 0 0 0}"
        (( lc_gen >= lc_floor )) && break
      done
      if [[ -z "$lc_out" ]]; then
        if [[ -n "$lc_cfg" ]]; then
          fail "a drafter is configured (${lc_cfg}) but drafted nothing in ${lc_try} request(s)" \
               "llama-server prints no 'draft acceptance' line when it drafts nothing. Check the boot log for the draft model or MTP context loading, and for 'failed to initialize speculative decoding'."
          return 1
        fi
        skip "no drafter configured (no --spec-type / -md / --model-draft on llama-server's command line)"
        return 0
      fi
      read -r lc_rate lc_acc lc_gen _ <<<"$lc_out"
      if (( lc_gen < lc_floor )); then
        fail "the drafter drafted only ${lc_gen} token(s) in ${lc_try} request(s), too few to judge (LLAMACPP_DRAFT_MIN_SAMPLE=${lc_floor}${lc_cfg:+; ${lc_cfg}})" \
             "The same counting prompt sent twice gives an n-gram drafter its own first answer to match, and an MTP head or draft model drafts on nearly every step, so a working drafter clears this easily. Check the boot log for the drafter loading."
        return 1
      fi
      lc_min="${LLAMACPP_ACCEPT_MIN:-0.30}"
      if ! [[ "$lc_min" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        fail "invalid LLAMACPP_ACCEPT_MIN=${lc_min}" "Set a non-negative numeric threshold."
        return 1
      fi
      if awk -v a="$lc_rate" -v m="$lc_min" 'BEGIN{exit !(a+0 >= m+0)}'; then
        pass "draft acceptance ${lc_rate} >= ${lc_min} (llama.cpp, ${lc_acc}/${lc_gen} accepted${lc_cfg:+; ${lc_cfg}})"
        return 0
      fi
      fail "draft acceptance ${lc_rate} < ${lc_min} (llama.cpp, ${lc_acc}/${lc_gen} accepted${lc_cfg:+; ${lc_cfg}})" \
           "The drafter's tokens are being rejected: output stays correct, decode collapses. Check the drafter matches the target model (an MTP head from the same conversion, a draft model with the same tokenizer) and the draft depth (--spec-draft-n-max)."
      return 1 ;;
    strata)
      # Strata writes its per-request lines to a log file inside the container, not to
      # docker logs, so a log grep here would find nothing and read as "no drafter".
      # GET /metrics counts drafts offered and accepted; take it before and after one
      # request (scripts/lib/strata_metrics.py). Every Strata slug runs its MTP layer, so
      # no drafts at all is a failure, and so is a /metrics we cannot read.
      local sm_dir sm_out sm_off sm_rate sm_resp sm_tm sm_acc sm_src sm_c=()
      sm_dir="$(mktemp -d)"
      # Project Maya (strata-maya) counts its drafts only in its engine log: the reader needs the container,
      # or on a host run (CONTAINER=none) the log itself, given as SERVER_LOG (as bench.sh takes it)
      if container_is_real; then sm_c=(--container "${CONTAINER}")
      elif [[ -n "${SERVER_LOG:-}" && -r "${SERVER_LOG}" ]]; then sm_c=(--log-file "${SERVER_LOG}"); fi
      if ! python3 "${ROOT_DIR}/scripts/lib/strata_metrics.py" snapshot "${URL}" "${sm_c[@]}" > "${sm_dir}/before.json" 2> "${sm_dir}/err"; then
        fail "could not read ${URL}/metrics before the request" "$(cat "${sm_dir}/err")"; rm -rf "${sm_dir}"; return 1
      fi
      local sm_dfly2
      sm_dfly2="$(python3 -c 'import json,sys; print(int(float(json.load(open(sys.argv[1]))["engine"].get("dfly2") or 0) > 0))' "${sm_dir}/before.json" 2>/dev/null)"
      # Project Maya reports whether a draft block is loaded (engine.mtp): GLM's none on one GPU, where its MTP
      # block can't run, Hy4-Flash's none with DRAFTING=off, so there is nothing to check. Hy4.1-Flash has no MTP block
      # and drafts with a DFly2 drafter: engine.mtp 0 beside engine.dfly2 1. Strata's document has no such field: no
      # skip there.
      if [[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"].get("mtp", ""))' "${sm_dir}/before.json" 2>/dev/null)" == 0 && "$sm_dfly2" != 1 ]]; then
        skip "the engine loaded no draft block (engine.mtp 0: Project Maya drafts only on two or more GPUs)"
        rm -rf "${sm_dir}"; return 0
      fi
      # Maya reports its DSpark drafter as engine.dspark: MiniMax's maya-mm3 writes 0 when DSPARK=off (Maya's own
      # default for it), DeepSeek's maya-ds4 false when the pack holds no drafter (the UD-IQ3_S slug). Either is off;
      # a missing field is not (Strata's document has none). Hy4-Flash's maya-hy4 writes dspark 0 beside its MTP
      # block (engine.mtp 1) or DFly2 drafter (engine.dfly2 1), which draft: off only when neither runs
      if [[ "$(python3 -c 'import json,sys; e=json.load(open(sys.argv[1]))["engine"]; v=e.get("dspark"); print("off" if v is not None and v == 0 and not e.get("mtp") else "")' "${sm_dir}/before.json" 2>/dev/null)" == off && "$sm_dfly2" != 1 ]]; then
        skip "the engine runs no drafter (engine.dspark off: DSPARK=off on MiniMax, no drafter in the pack on DeepSeek)"
        rm -rf "${sm_dir}"; return 0
      fi
      # The trigger request. Its response is kept: Project Maya returns that request's own draft counts in it,
      # under llama.cpp's names (timings.draft_n / draft_n_accepted, Maya's serve/server.py). They are the
      # engine's figures for this one request, so they are read first. That checks a host run with neither the
      # container nor SERVER_LOG too, and one whose /metrics names no maya_version, which the log-only path below
      # read as zero drafts and failed (#2053).
      sm_resp="$(curl -sf -m 120 "${URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
          \"model\": \"${MODEL}\",
          \"messages\": [{\"role\": \"user\", \"content\": \"Count from 1 to 80, one number per line.\"}],
          \"max_tokens\": 500,
          \"temperature\": 0.0,
          ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
        }" 2>/dev/null)" || { fail "acceptance-trigger request failed" "Check docker logs"; rm -rf "${sm_dir}"; return 1; }
      sm_tm="$(python3 -c '
import json, sys
try:
    t = (json.loads(sys.stdin.read()) or {}).get("timings") or {}
except Exception:
    t = {}
o, a = t.get("draft_n"), t.get("draft_n_accepted")
ok = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0
if ok(o) and ok(a):
    print(o, a)' <<<"$sm_resp" 2>/dev/null)"
      if [[ -n "$sm_tm" ]]; then
        rm -rf "${sm_dir}"
        read -r sm_off sm_acc <<<"$sm_tm"
        if [[ "$sm_off" == 0 ]]; then
          fail "no MTP drafts offered during the request (the response's timings: draft_n=0)" \
               "The engine drafted nothing for this request: its drafter is off or not loading. Check the engine log's drafter lines."
          return 1
        fi
        sm_rate="$(awk -v a="$sm_acc" -v o="$sm_off" 'BEGIN{printf "%.4f", a/o}')"
        sm_src="the response's timings"
      else
        # A Maya document read with neither the container nor its log carries no draft counts at all
        # (strata_metrics.py), so the /metrics check would fail a drafter that may be fine (#1915)
        if [[ ${#sm_c[@]} -eq 0 && -n "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"].get("maya_version") or "")' "${sm_dir}/before.json" 2>/dev/null)" ]]; then
          skip "Project Maya counts its drafts only in its engine log, and this response carried no timings: on a host run, set SERVER_LOG=<that log, e.g. maya-ds4.log> to check them"
          rm -rf "${sm_dir}"; return 0
        fi
        if ! python3 "${ROOT_DIR}/scripts/lib/strata_metrics.py" snapshot "${URL}" "${sm_c[@]}" > "${sm_dir}/after.json" 2> "${sm_dir}/err" \
           || ! sm_out="$(python3 "${ROOT_DIR}/scripts/lib/strata_metrics.py" delta "${sm_dir}/before.json" "${sm_dir}/after.json" 2> "${sm_dir}/err")"; then
          fail "could not read ${URL}/metrics after the request" "$(cat "${sm_dir}/err")"; rm -rf "${sm_dir}"; return 1
        fi
        rm -rf "${sm_dir}"
        sm_off="$(sed -n 's/^drafts_offered=//p' <<<"$sm_out")"
        sm_rate="$(sed -n 's/^accept_rate=//p' <<<"$sm_out")"
        if [[ "${sm_off:-0}" == 0 || -z "$sm_rate" ]]; then
          fail "no MTP drafts offered during the request (/metrics drafts_offered=0)" \
               "Strata's MTP layer is off or not loading: check the engine log for the 'strata mtp:' line and that the config passes --spec and --mtp (the data volume's mtp/rt)."
          return 1
        fi
        sm_src="/metrics"
      fi
      if awk -v a="$sm_rate" -v m="${STRATA_ACCEPT_MIN:-0.30}" 'BEGIN{exit !(a+0 >= m+0)}'; then
        pass "draft acceptance ${sm_rate} >= ${STRATA_ACCEPT_MIN:-0.30} (Strata, ${sm_off} drafted, from ${sm_src})"
        return 0
      fi
      fail "draft acceptance ${sm_rate} < ${STRATA_ACCEPT_MIN:-0.30} (Strata, ${sm_off} drafted, from ${sm_src})" \
           "The MTP layer drafts tokens that get rejected: output stays correct, decode collapses. Check the MTP tensors on the data volume match the model (Strata fetches them from Qwen/Qwen3.8-Flash-Next at setup)."
      return 1 ;;
    exllamav3)
      # ⚠️ A `skip` here is exactly the failure the SGLang branch below documents:
      # a drafter that is dead — or absent — looks identical to a healthy one,
      # because speculative decoding REJECTS bad drafts and the output stays
      # correct, only slower. exl3 was skipping for a WORSE reason still: it was
      # misclassified as llamacpp (see detect_engine), so this branch was never
      # even reached and the run read as "no drafter" while MTP was live.
      # exl3/TabbyAPI wording is per-request, appended to the completion line:
      #     ... total 3.18 s · draft 108/173      (accepted/drafted)
      # There is no rate and no accept-len in the log — derive the rate.
      if ! container_is_real; then
        skip "container '\''${CONTAINER}'\'' not found (CONTAINER=none for host endpoints)"
        return 0
      fi
      curl -sf -m 120 "${URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
          \"model\": \"${MODEL}\",
          \"messages\": [{\"role\": \"user\", \"content\": \"Count from 1 to 80, one number per line.\"}],
          \"max_tokens\": 500,
          \"temperature\": 0.0
        }" >/dev/null 2>&1 || { fail "acceptance-trigger request failed" "Check docker logs"; return 1; }
      sleep 2
      local exl_rate
      exl_rate="$(docker logs --tail 400 "${CONTAINER}" 2>&1 \
                  | command grep -oE 'draft [0-9]+/[0-9]+' | tail -5 \
                  | awk -F'[ /]' '{a+=$2; d+=$3} END{if(d>0) printf "%.3f", a/d}')"
      if [[ -z "$exl_rate" ]]; then
        skip "no '\''draft N/M'\'' in the last 400 log lines (draft_mode unset for this compose?)"
        return 0
      fi
      if awk -v a="$exl_rate" -v m="${EXL3_ACCEPT_MIN:-0.25}" 'BEGIN{exit !(a+0 >= m+0)}'; then
        pass "draft acceptance ${exl_rate} >= ${EXL3_ACCEPT_MIN:-0.25} (exl3)"
      else
        fail "draft acceptance ${exl_rate} < ${EXL3_ACCEPT_MIN:-0.25} (exl3)" \
             "The MTP head is drafting tokens that get rejected — output stays correct, decode collapses. Check draft_mode is 'mtp', that the quant actually CONTAINS an MTP head (some conversions drop it: grep the GGUF/safetensors index for nextn/mtp tensors), and that draft_num_tokens is a ceiling used with dynamic_draft rather than a fixed depth."
        return 1   # fail prints; only a non-zero return reaches FAILED and the exit code
      fi
      return 0 ;;
    sglang)
      # ⚠ THIS USED TO `skip`, AND THAT IS HOW A DEAD DRAFTER PASSED verify-full.
      # sglang#39087: a compressed-tensors DFlash2 drafter drafts garbage — accept
      # len 1.03 vs 3.71 for identical BF16 weights, decode ~38 vs ~171 tok/s — with
      # no error and no warning, because speculative decoding REJECTS bad drafts:
      # the output stays correct, it is just slow. This check was the only gate that
      # could have caught it, and it was skipping on the one engine where it happened.
      # SGLang's wording is `accept len: N.NN, accept rate: N.NN` (scheduler
      # metrics_reporter.py) — parseable, just not vLLM's.
      if ! container_is_real; then
        skip "container '${CONTAINER}' not found (CONTAINER=none for host endpoints)"
        return 0
      fi
      curl -sf -m 60 "${URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
          \"model\": \"${MODEL}\",
          \"messages\": [{\"role\": \"user\", \"content\": \"Count from 1 to 80, one number per line.\"}],
          \"max_tokens\": 500,
          \"temperature\": 0.0,
          ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
        }" >/dev/null 2>&1 || { fail "metrics-trigger request failed" "Check docker logs"; return 1; }
      sleep 3
      local sgl_al
      sgl_al="$(docker logs --tail 400 "${CONTAINER}" 2>&1 \
                | command grep -oE 'accept len: [0-9]+\.[0-9]+' | tail -5 \
                | command grep -oE '[0-9]+\.[0-9]+' \
                | awk '{s+=$1; n++} END{if(n) printf "%.3f", s/n}')"
      if [[ -z "$sgl_al" ]]; then
        skip "no 'accept len' in the last 400 log lines (spec-dec off for this compose?)"
        return 0
      fi
      if awk -v a="$sgl_al" -v m="${MTP_ACCEPT_MIN:-2.0}" 'BEGIN{exit !(a+0 >= m+0)}'; then
        pass "acceptance length ${sgl_al} >= ${MTP_ACCEPT_MIN:-2.0} (SGLang)"
      else
        fail "acceptance length ${sgl_al} < ${MTP_ACCEPT_MIN:-2.0} (SGLang)" \
             "A drafter near 1.0 is drafting garbage and being rejected — output stays correct but decode collapses (sglang#39087). Check the drafter checkpoint is UNQUANTIZED and that --speculative-draft-model-quantization is 'unquant'."
        return 1   # fail prints; only a non-zero return reaches FAILED and the exit code
      fi
      return 0 ;;
  esac
  if ! command -v docker >/dev/null 2>&1; then
    skip "docker not in PATH (host engine build? — see #87 for generalized harness work)"
    return 0
  fi
  if ! container_is_real; then
    skip "container '${CONTAINER}' not found (CONTAINER=none for host endpoints)"
    return 0
  fi

  # Trigger a fresh decode to populate metrics (some vLLM builds only emit
  # SpecDecoding stats after a non-trivial generation completes).
  curl -sf -m 60 "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Count from 1 to 80, one number per line.\"}],
      \"max_tokens\": 500,
      \"temperature\": 0.0,
      ${THINK_OFF_STD}\"chat_template_kwargs\": ${THINK_OFF_KW}
    }" >/dev/null 2>&1 || { fail "metrics-trigger request failed" "Check docker logs"; return 1; }
  sleep 3  # let log line flush

  local recent
  recent="$(docker logs --tail 200 "${CONTAINER}" 2>&1 | command grep -iE "SpecDecoding|acceptance length|spec_decode" | tail -3)"
  if [[ -z "$recent" ]]; then
    skip "no SpecDecoding metrics in logs (compose may not have spec-decode enabled)"
    return 0
  fi

  local al
  al="$(echo "$recent" | command grep -oiE "(mean acceptance length|acceptance length|al|mean_acceptance_length)[: ]+[0-9]+\.[0-9]+" \
        | command grep -oE "[0-9]+\.[0-9]+" | tail -1)"
  if [[ -z "$al" ]]; then
    skip "couldn't parse AL from: $(echo "$recent" | head -c 240 | tr '\n' ' ')"
    return 0
  fi

  local accept_min="${MTP_ACCEPT_MIN:-}"
  if [[ -z "$accept_min" && "$CONTAINER" != "none" ]] && command -v docker >/dev/null 2>&1; then
    accept_min="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER" 2>/dev/null \
      | awk -F= '$1 == "MTP_ACCEPT_MIN" {print $2; exit}')"
  fi
  # No explicit floor: derive it from the draft length. vLLM prints one per-position
  # rate per draft token on the same line, and AL tops out at 1 + n, so with one draft
  # token a 2.0 floor would demand 100 % acceptance. n=1 -> 1.5 (a dead drafter sits
  # near 1.0 and still fails); n>=2, or n unknown -> 2.0.
  if [[ -z "$accept_min" ]]; then
    local spec_n
    spec_n="$(echo "$recent" | command grep -F "Per-position acceptance rate:" | tail -1 \
              | sed -n 's/.*Per-position acceptance rate: \([0-9., ]*\).*/\1/p' \
              | command grep -oE '[0-9]+\.[0-9]+' | wc -l || true)"
    if [[ "$spec_n" -eq 1 ]]; then accept_min="1.5"; fi
  fi
  accept_min="${accept_min:-2.0}"
  if ! [[ "$accept_min" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    fail "invalid MTP_ACCEPT_MIN=${accept_min}" "Set a non-negative numeric threshold."
    return 1
  fi
  if python3 -c "import sys; sys.exit(0 if float('$al') >= float('$accept_min') else 1)" 2>/dev/null; then
    pass "MTP acceptance length = ${al} (>=${accept_min} — spec-decode contributing)"
  else
    fail "MTP acceptance length = ${al} (<${accept_min} — below this profile's floor)" \
         "Check MTP routing and the profile's measured acceptance/throughput evidence."
  fi
}
run_check "mtp" check_mtp_acceptance

# ── [11/11] Vision / multimodal ───────────────────────────────────────────────
# Capability-PROBED, not inferred from compose/registry: a model configured for
# vision that is not actually serving it is exactly the failure worth catching
# (this check exists because a -mmdev default change could not be validated by
# any existing gate). Scoring reuses the 4-fact ground truth already trusted on
# this stack. Partial credit FAILS: 1-3/4 is the corruption signature.
# 0/4 has two readings: the server ignored the image, or it read the image as noise
# (a picture embedder in the wrong dtype, a mis-loaded projector). The prompt token
# count tells them apart, on any engine: an image that was read adds tokens.
check_vision() {
  echo "[11/11] Vision / multimodal (image ground truth) ..."
  local asset="${VERIFY_VISION_ASSET:-${ROOT_DIR}/scripts/assets/vision-test.png}"
  if [[ ! -f "$asset" ]]; then
    skip "no vision asset at ${asset} (set VERIFY_VISION_ASSET=/path/to.png)"
    return 0
  fi

  # Was vision INTENDED? Container-gated. Lets us turn a silent skip into a fail
  # when an mmproj is loaded but the image path does not work.
  local intended=0
  if container_is_real && command -v docker >/dev/null 2>&1; then
    # grep -c reads to the end; grep -q would stop at the first match and SIGPIPE
    # `docker logs`, which this script's pipefail turns into "not intended" (#1574).
    if [[ "$(docker logs "${CONTAINER}" 2>&1 | command grep -ciE "loaded multimodal model|clip_ctx:|mmproj")" -gt 0 ]]; then
      intended=1
    fi
  fi

  local b64
  b64="$(python3 -c 'import base64,sys; sys.stdout.write(base64.b64encode(open(sys.argv[1],"rb").read()).decode())' "$asset" 2>/dev/null)"
  if [[ -z "$b64" ]]; then skip "could not base64-encode ${asset}"; return 0; fi

  prompt_tokens_of() {  # stdin: a chat completion; prints usage.prompt_tokens, or nothing
    python3 -c '
import sys, json
try:
    n = (json.load(sys.stdin).get("usage") or {}).get("prompt_tokens")
    print(n if isinstance(n, int) and n > 0 else "")
except Exception:
    pass
' 2>/dev/null
  }
  local ask="List every shape in this image with its colour, and read any number shown. Be literal and brief."
  local resp
  resp="$(curl -s -m "${TMO_VISION}" -w '\n%{http_code}' "${URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL}\",
      \"max_tokens\": ${MT_VISION},
      \"temperature\": 0.0,
      \"messages\": [{\"role\": \"user\", \"content\": [
        {\"type\": \"text\", \"text\": \"${ask}\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${b64}\"}}]}]
    }" 2>/dev/null)" || true          # no answer at all: curl still writes its code, 000
  local http="${resp##*$'\n'}"
  resp="${resp%$'\n'*}"

  local verdict
  verdict="$(printf '%s' "$resp" | python3 -c '
import json, re, sys
http = sys.argv[1]
raw = sys.stdin.read()
if http == "000":
    print("FAILED|no answer: the connection broke or timed out"); raise SystemExit
try:
    d = json.loads(raw)
except Exception:
    d = None
if http.startswith("5") or (isinstance(d, dict) and d.get("error")):
    msg = (json.dumps(d["error"]) if isinstance(d, dict) and d.get("error") else raw.strip())[:200]
    # The code alone decides nothing: llama.cpp refuses pictures with a 500, and Maya v1.2.41 sent a
    # CUDA fault as an invalid_request_error. A GPU fault always fails; "I take no pictures" is a
    # skip, whatever its code; any other 5xx is the server breaking on the picture.
    broken = re.search(r"cuda\w*\(|cuda error|illegal memory|out of memory|kernel failed|device-side assert", msg, re.I)
    pic = r"(image|vision|picture|multi.?modal)"
    refused = re.search(r"mmproj|text.?only|at most 0 image|(does not|cannot) read (image|picture)|without the %s encoder"
                        r"|%s.{0,60}(not support|unsupported)|(not support|unsupported|not a|\bno\b).{0,60}%s" % (pic, pic, pic), msg, re.I)
    print(("FAILED|HTTP %s: " % http if broken or (http.startswith("5") and not refused) else "NOVISION|") + msg)
    raise SystemExit
if d is None:
    print("ERR|unparseable response"); raise SystemExit
try:
    c = (d.get("choices", [{}])[0].get("message", {}) or {}).get("content") or ""
except Exception:
    c = ""
if not c.strip():
    # Cut off by max_tokens = it was still thinking. Anything else is an empty answer: 0 of 4.
    cut = ((d.get("choices") or [{}])[0] or {}).get("finish_reason") == "length"
    print("ERR|empty content, finish=length" if cut else "SCORE|0|everything (the reply was empty)"); raise SystemExit
t = c.lower()
facts = {
    "red circle":     ("red" in t and ("circle" in t or "ellipse" in t)),
    "blue square":    ("blue" in t and ("square" in t or "rectangle" in t)),
    "green triangle": ("green" in t and "triangle" in t),
    "47":             ("47" in t),
}
missed = [k for k, v in facts.items() if not v]
print("SCORE|%d|%s" % (sum(facts.values()), ",".join(missed) if missed else "-"))
' "$http" 2>/dev/null)"

  local kind="${verdict%%|*}"
  local rest="${verdict#*|}"
  case "$kind" in
    NOVISION)
      if [[ "$intended" == "1" ]]; then
        fail "server rejected an image request but an mmproj IS loaded: ${rest}" \
             "Vision is configured but not serving. Check -mmdev / --mmproj and the clip_ctx line."
        return 1
      fi
      skip "endpoint is not multimodal (${rest})"
      return 0 ;;
    FAILED)
      fail "the picture request failed (${rest})" \
           "Text requests passed, so the picture path broke the server or hung. Check the server logs."
      return 1 ;;
    SCORE)
      local score="${rest%%|*}" missed="${rest#*|}"
      if [[ "$score" == "4" ]]; then
        pass "vision 4/4 on ground truth"
        return 0
      fi
      if [[ "$score" == "0" && "$intended" == "0" ]]; then
        local with without added
        with="$(prompt_tokens_of <<<"$resp")"
        # the same question without the image
        without="$(curl -s -m "${TMO_VISION}" "${URL}/v1/chat/completions" \
          -H "Content-Type: application/json" \
          -d "{\"model\": \"${MODEL}\", \"max_tokens\": 1, \"temperature\": 0.0,
               \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"${ask}\"}]}]}" \
          2>/dev/null | prompt_tokens_of)"
        if [[ -z "$with" || -z "$without" ]]; then
          skip "0/4 and no mmproj detected — endpoint likely text-only (no prompt token count to tell a broken picture path from none)"
          return 0
        fi
        added=$(( with - without ))
        # The smallest image any engine here encodes is dozens of tokens; a chat template
        # that writes a placeholder for an image it drops adds a handful.
        if (( added < 16 )); then
          skip "0/4 and the image added ${added} prompt tokens — the endpoint seems to ignore images"
          return 0
        fi
        fail "vision 0/4, and the server did read the image (it added ${added} prompt tokens)" \
             "The picture path is broken while text works: check the --dtype and the vision weights, then the server log."
        return 1
      fi
      fail "vision ${score}/4 — missed: ${missed}" \
           "Partial vision indicates a broken projector or wrong mmproj for this model."
      return 1 ;;
    *)
      if [[ "$intended" == "1" ]]; then
        fail "vision request failed (${rest}) while an mmproj is loaded" "Check server logs."
        return 1
      fi
      skip "vision probe inconclusive (${rest})"
      return 0 ;;
  esac
}
run_check "vision" check_vision

echo ""
if [[ "$FAILED" == "0" ]]; then
  printf "\033[32mAll checks passed.\033[0m Stack is ready for full-functionality use.\n"
else
  printf "\033[31m%d check(s) failed.\033[0m See hints above.\n" "$FAILED"
fi

if [[ "$RUN_BENCH" == "1" && "$FAILED" == "0" ]]; then
  echo ""
  echo "=========================================="
  echo "  --bench: running scripts/bench.sh"
  echo "=========================================="
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  URL="${URL}" MODEL="${MODEL}" CONTAINER="${CONTAINER}" \
    bash "${SCRIPT_DIR}/bench.sh" || _BENCH_RC=$?   # kept for the exit code; the record below is still written
fi

# --- per-rig #249 record: a functional (smoke) record, no TPS -----------------
# verify-full is the functional check — it maps cleanly onto smoke_status.
# resolve-serving maps the served container -> registry slug + auto-detects the
# fingerprint; an unmatched / bare-metal run skips cleanly. VERIFY_FULL_RECORD=0
# skips. Never fails the check (|| true).
if [[ "${VERIFY_FULL_RECORD:-1}" == "1" ]] && command -v python3 >/dev/null 2>&1; then
  _vf_status="pass"; [[ "$FAILED" == "0" ]] || _vf_status="fail"
  _vf_ext="$(python3 -c 'import json,sys; print(json.dumps({"failed_checks": int(sys.argv[1])}))' "$FAILED" 2>/dev/null || echo '{}')"
  python3 "${ROOT_DIR}/scripts/lib/profiles/measurement_record.py" \
    --resolve-serving --serving-url "$URL" --bench-output /dev/null --result-class verify-only \
    --smoke-status "$_vf_status" --extension "verify=${_vf_ext}" >/dev/null 2>&1 || true
fi

[[ "$FAILED" != "0" ]] || exit "${_BENCH_RC:-0}"
exit "$FAILED"
