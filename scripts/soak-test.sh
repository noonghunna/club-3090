#!/usr/bin/env bash
#
# Soak test - runtime VRAM accretion / multi-turn traffic validation.
#
# Run before shipping config, Genesis, vLLM, or memory-policy changes that can
# pass verify-full.sh and verify-stress.sh but still accrete VRAM under
# repeated agent turns. This is intentionally slow and not part of launch.
#
# Scope:
#   - Single-stream multi-turn agent traffic, no concurrency stress.
#   - Watches VRAM growth, engine liveness, TTFT growth, and decode TPS
#     retention across sessions.
#   - Read-only against the running deployment.
#
# PASS verdict semantics:
#   PASS = no failure signal fired on the test sample. Specifically:
#     - silent_empty turns: 0 (no HTTP 200 + 0 completion tokens)
#     - max VRAM growth: under SOAK_MAX_GROWTH_MIB (default 200 MiB)
#     - TPS retention: first-5 vs last-5 median >= 98%
#     - request errors / stream interruptions: 0
#   PASS does NOT mean:
#     - "Patches in this compose's overlay set are doing useful work."
#       PASS-on-patched is consistent with patches working OR with patches
#       not being load-bearing for this workload + topology. Cliff 2 / 2b
#       mitigations target single-card 24 GB pressure; TP=2 (dual.yml)
#       structurally escapes Cliff 2 regardless of which patches load.
#     - "Deeper-context workloads will also pass." Continuous mode ramps
#       to ~22-25K accumulated tokens by turn 5; it does not push to
#       model max_ctx. Longer-context regimes can still fail.
#     - "The configuration is optimally tuned." Soak detects failures,
#       not whether perf is on the table.
#   For patch attribution, run the same soak on the same compose with
#   the overlay bind-mounts stripped (or on a baseline image) and compare
#   metrics. See https://github.com/noonghunna/club-3090/issues/140.
#
# Reading a per-turn decode figure (#1267):
#   Every turn states where its number came from, because "decode_tps=0.0" used
#   to mean two opposite things. `n/a` is NOT a measurement of zero.
#     decode_tps=83.1 ... (engine-reported: ...)      the engine's own counter
#     decode_tps=83.1 ... (client-timed: 940 ms ...)  inferred from SSE arrivals
#     decode_tps=n/a  ... (no decode figure: ...)     window too narrow to time
#     decode_tps=0.0  ... (SILENT-EMPTY: 0 ...)       the failure soak looks for
#
# Time budget:
#   Default SOAK_SESSIONS=20 x SOAK_TURNS=5, capped by SOAK_TIMEOUT_S=1800.
#   Expect 10-30 minutes depending on config.
#
# Usage (preferred):
#   bash scripts/soak-test.sh                         # default fresh mode (20 sessions × 5 turns)
#   bash scripts/soak-test.sh --continuous            # Cliff 2b detector (5 sessions × 5 turns ramping ctx)
#   bash scripts/soak-test.sh --quick                 # 8 sessions × 5 turns, fresh mode (~5-8 min)
#   bash scripts/soak-test.sh --help                  # full help
#
# Auto-detect: container + endpoint + model are sniffed from `docker ps` and
# the running endpoint's /v1/models. Override via env vars if needed.
#
# Env (advanced — flags above cover the common cases):
#   CONTAINER              Running container. Default: the first vllm-/llama-cpp-/
#                          ik-llama-/beellama-/sglang- container with an engine-port
#                          mapping (8000/8080/30000/5000) from `docker ps` — model-agnostic.
#   ENDPOINT / URL         OpenAI endpoint. Default: mapped container port for
#                          8000/tcp, falling back to http://localhost:8020.
#   MODEL                  Served model. Default: the served model (scripts/lib/served-model.sh).
#   SOAK_MODE              "fresh" (default) — each turn is an independent
#                          conversation; tests raw VRAM accretion across
#                          requests. "continuous" — each session is one
#                          multi-turn agentic conversation that ramps to
#                          ~22-25K accumulated context by turn 5; tests the
#                          context-accumulation accretion class that bit
#                          club-3090#41 (hermes/openhands traffic).
#   SOAK_SESSIONS          Independent sessions. Default: 20.
#   SOAK_TURNS             Turns per session, max 5 fixture shapes. Default: 5.
#                          (Continuous mode requires SOAK_TURNS=5 — the
#                          turn shapes are designed to ramp; partial
#                          sessions don't reach the target context size.)
#   SOAK_MAX_GROWTH_MIB    Fail if max VRAM growth exceeds this after warm
#                          baseline. Default: 200 MiB.
#   SOAK_DECODE_GRANULARITY  auto (default) | canvas | autoregressive.
#                          Canvas-granularity (block-diffusion) models emit one
#                          chunk per denoised canvas, so short responses arrive
#                          whole and the decode window is zero-width. On those
#                          turns the harness derives TPS from wall time and
#                          LABELS it, instead of printing decode_tps=0.0 (#809).
#                          "auto" detects the signature and latches; "canvas"
#                          forces it; "autoregressive" restores the old zeroing.
#                          A reply whose output arrives in ONE chunk of several
#                          (an engine that sends a tool call whole, QEngine) is
#                          not a canvas: it takes the engine counter, else n/a,
#                          and never latches (#1897).
#   SOAK_ENGINE_COUNTER    auto (default) | off. "auto" reads the ENGINE's own
#                          decode counter when one is reachable — vLLM/SGLang
#                          `<engine>:time_per_output_token_seconds` on
#                          <endpoint>/metrics, SGLang's "gen throughput
#                          (token/s)" decode-batch line, or llama.cpp's per-
#                          request "eval time" line — and falls back to timing
#                          the SSE stream when none is. An engine counter is
#                          computed over real decode steps, so it is immune to a
#                          decode window too narrow to time (#1268: #849 saw
#                          82-83 ms windows, #1261 saw 49/65/97 ms on 3 of 5
#                          turns, all reported as 0.0). "off" forces client-side
#                          timing for the whole run. Every per-turn line names
#                          the source it used; no figure is unattributed.
#   SOAK_CANVAS_WINDOW_MS  Zero-width bound for the canvas signature, in ms.
#                          Default: 5. Deliberately far below the 100 ms
#                          measurability floor — a fast autoregressive rig
#                          produces narrow-but-real windows (~82 ms on dual
#                          NVFP4 5090s, #849) that must NOT be reclassified.
#   SOAK_TIMEOUT_S         Hard wall-clock cap. Default: 1800 seconds.
#   SOAK_REQ_TIMEOUT_S     Per-request timeout. Default: 600 seconds.
#   SOAK_OUTPUT            Output dir. Default: results/soak-YYYYmmdd-HHMMSS.
#
# Outputs:
#   results/<run>/baseline.json
#   results/<run>/turn-log.csv
#   results/<run>/gpu-log.csv
#   results/<run>/summary.md
#
# VRAM baseline semantics (#829):
#   The warm VRAM baseline is captured at the END of the first session that
#   completed with ZERO errored turns — not unconditionally at the end of
#   session 1. A session that errored (engine death, non-200, stream error)
#   would baseline a failing engine, and every later reading would then read as
#   multi-GB growth: #827 reported "VRAM grew 32053 MiB" on a run whose only
#   fault was an engine crash. Rows recorded BEFORE the anchor session are
#   excluded from the growth + oscillation analysis. If no session runs clean,
#   VRAM growth is reported as UNMEASURABLE and the verdict is INCONCLUSIVE —
#   never a phantom number.
#
# Exit codes:
#   0 pass
#   1 fail
#   2 inconclusive / timeout / no warm VRAM baseline / preflight could not run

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

set -euo pipefail

usage() {
  cat <<'EOF'
soak-test.sh — multi-turn VRAM-accretion + Cliff 2b validation

USAGE
  bash scripts/soak-test.sh [MODE]

MODES
  (default)         fresh mode: 20 sessions × 5 turns, ~10-25 min
                    Tests raw per-request VRAM accretion.
  --continuous      Cliff 2b detector: 5 sessions × 5 turns, ramping context
                    to ~22-25K accumulated tokens. **The only test that
                    catches the multi-turn accumulating-context cliff** that
                    bit hermes/openhands traffic on long-* configs.
  --quick           8 sessions × 5 turns, fresh mode (~5-8 min)
  --fresh           Explicit fresh mode (same as default)

OPTIONS
  -h, --help        Show this help

ENV (advanced — auto-detected by default)
  CONTAINER         Running container. Default: the first vllm-/llama-cpp-/
                    ik-llama-/beellama-/sglang- container with an engine-port
                    mapping (8000/8080/30000/5000) from docker ps — model-agnostic.
                    Use CONTAINER=none for host-mode engines (e.g. llama.cpp
                    host build).
  ENDPOINT / URL    OpenAI endpoint. Default: mapped container port → fallback
                    http://localhost:8020.
  MODEL             Served model. Default: the served model (scripts/lib/served-model.sh).
  SOAK_SESSIONS     Override session count.
  SOAK_TURNS        Override turn count.
  SOAK_MAX_GROWTH_MIB   VRAM-growth fail threshold. Default: 200.
  SOAK_TIMEOUT_S    Hard wall-clock cap. Default: 1800.

EXAMPLES
  bash scripts/soak-test.sh --continuous          # Cliff 2b detector
  bash scripts/soak-test.sh --quick               # fast smoke
  CONTAINER=vllm-gemma-4-31b-mtp bash scripts/soak-test.sh --continuous
  CONTAINER=none ENDPOINT=http://localhost:8030 bash scripts/soak-test.sh

NOTES
  Soak-continuous is the only test that surfaces Cliff 2b under
  multi-turn accumulating-context traffic on single-card configs.
  If you're filing a bench contribution, run with --continuous and
  paste the [soak] summary alongside your bench numbers.
  See docs/CLIFFS.md for context.

PASS VERDICT — WHAT IT DOES AND DOES NOT MEAN
  PASS = no failure signal on the test sample (silent_empty=0, VRAM
  growth under threshold, TPS retention >= 98%, zero errors).
  PASS does NOT validate that patches in the compose's overlay set
  are load-bearing for the workload — topology alone (e.g. TP=2)
  can sidestep the failure mode patches target. For patch attribution,
  re-run the same soak with overlays stripped and compare.
  Full discussion: docs/CLIFFS.md and issue #140.

EOF
}

# --- arg parsing -------------------------------------------------------------
# Set defaults (env vars override; flags override env vars; --help short-circuits)
MODE_FLAG=""
QUICK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --continuous)  MODE_FLAG="continuous"; shift ;;
    --fresh)       MODE_FLAG="fresh"; shift ;;
    --quick)       QUICK=1; MODE_FLAG="${MODE_FLAG:-fresh}"; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "✗ unknown argument: $1" >&2
                   echo "  run 'bash scripts/soak-test.sh --help' for usage." >&2
                   exit 2 ;;
  esac
done

SOAK_MODE="${SOAK_MODE:-${MODE_FLAG:-fresh}}"
if [[ "$SOAK_MODE" == "continuous" ]]; then
  # Continuous mode requires the ramping turn shape; sessions=5 is the
  # standard cross-rig cadence (matches what BENCHMARKS rows cite).
  SOAK_SESSIONS="${SOAK_SESSIONS:-5}"
  SOAK_TURNS="${SOAK_TURNS:-5}"
elif [[ "$QUICK" == "1" ]]; then
  SOAK_SESSIONS="${SOAK_SESSIONS:-8}"
  SOAK_TURNS="${SOAK_TURNS:-5}"
else
  SOAK_SESSIONS="${SOAK_SESSIONS:-20}"
  SOAK_TURNS="${SOAK_TURNS:-5}"
fi
SOAK_MAX_GROWTH_MIB="${SOAK_MAX_GROWTH_MIB:-200}"
# Decode-rate granularity (#809). "auto" classifies a turn as canvas when the
# response arrives in a single chunk (zero-width decode window) with real
# tokens; the classification then latches for the rest of the run. "canvas"
# forces it from turn 1; "autoregressive" disables the derivation entirely and
# restores the pre-#809 behaviour. Exported so soak-helper.py sees it.
SOAK_DECODE_GRANULARITY="${SOAK_DECODE_GRANULARITY:-auto}"
case "$SOAK_DECODE_GRANULARITY" in
  auto|canvas|autoregressive) ;;
  *) echo "ERROR: SOAK_DECODE_GRANULARITY='${SOAK_DECODE_GRANULARITY}' — must be 'auto', 'canvas' or 'autoregressive'." >&2; exit 2 ;;
esac
export SOAK_DECODE_GRANULARITY
# Engine-side decode counter (#1268). "auto" prefers the engine's own counter
# and falls back to client-side SSE timing; "off" is the one-word reversal of
# that decision — it pins every turn to client-side timing plus the floor.
SOAK_ENGINE_COUNTER="${SOAK_ENGINE_COUNTER:-auto}"
case "$SOAK_ENGINE_COUNTER" in
  auto|off) ;;
  *) echo "ERROR: SOAK_ENGINE_COUNTER='${SOAK_ENGINE_COUNTER}' — must be 'auto' or 'off'." >&2; exit 2 ;;
esac
export SOAK_ENGINE_COUNTER
SOAK_TIMEOUT_S="${SOAK_TIMEOUT_S:-1800}"
SOAK_REQ_TIMEOUT_S="${SOAK_REQ_TIMEOUT_S:-600}"
SOAK_OUTPUT="${SOAK_OUTPUT:-results/soak-$(date +%Y%m%d-%H%M%S)}"

case "$SOAK_MODE" in
  fresh|continuous) ;;
  *) echo "ERROR: SOAK_MODE='${SOAK_MODE}' — must be 'fresh' or 'continuous'." >&2; exit 2 ;;
esac
if [[ "$SOAK_MODE" == "continuous" && "$SOAK_TURNS" -ne 5 ]]; then
  echo "ERROR: continuous mode requires SOAK_TURNS=5 (got ${SOAK_TURNS}). Turn shapes are designed to ramp; partial runs don't reach target context size." >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/club-containers.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/lib/club-containers.sh"
HELPER="${REPO_ROOT}/scripts/soak-helper.py"
cd "$REPO_ROOT"

log() { printf '[soak] %s\n' "$*"; }
die() { log "ERROR: $*"; exit 2; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' not found in PATH"; }
soft_need() { command -v "$1" >/dev/null 2>&1; }

need curl
need nvidia-smi
need python3
[[ -x "$HELPER" || -f "$HELPER" ]] || die "missing helper: $HELPER"

# docker is soft-required: only needed for container-mode tracking
# (docker stats + docker logs scrape). Host engines (e.g. llama.cpp host
# build, see #85, #87) use CONTAINER=none and run without docker.
HAVE_DOCKER=0
if soft_need docker; then HAVE_DOCKER=1; fi
if [[ "${CONTAINER:-}" == "none" ]]; then
  HOST_MODE=1
elif [[ "$HAVE_DOCKER" == "0" ]]; then
  log "docker not in PATH — running in host mode (CONTAINER=none implied)"
  HOST_MODE=1
  CONTAINER="none"
else
  HOST_MODE=0
fi

auto_container() {
  # Detect a running inference container by its ENGINE-INTERNAL port mapping
  # (vLLM 8000 / llama.cpp 8080 / sglang 30000 / TabbyAPI 5000), NOT a hardcoded model-name
  # allowlist — so ANY shipped compose is found regardless of model
  # (diffusiongemma-26b-a4b, gemma-4-26b-a4b, gemma-4-12b, a BYO container, …).
  # Re-syncs with the canonical preflight.sh::preflight_autodetect_endpoint, which
  # this function is meant to mirror: the model allowlist had drifted and silently
  # failed soak auto-detect for every model not in the list (#405: a shipped
  # diffusiongemma-26b-a4b compose — same bug class as the #310 preflight fix).
  # Among port matches, prefer a recognised club-3090 engine-family prefix;
  # otherwise take the first. The `|| true` is load-bearing under set -euo pipefail.
  # PREFERENCE is registry-derived (scripts/lib/club-containers.sh): the
  # hand-written alternation here carried no `tabbyapi-`, so an exl3 server
  # was never the PREFERRED match — it was only ever picked up by the
  # take-the-first fallback below, i.e. by luck rather than by recognition.
  local lines name
  # The image rides along: an 8080 / 5000 container counts only with evidence it
  # is an engine (#1584 — SearXNG on 8088→8080 was "the inference container").
  lines=$(docker ps --format '{{.Names}}|{{.Ports}}|{{.Image}}' 2>/dev/null \
    | club_engine_port_lines || true)
  [[ -z "$lines" ]] && return 0
  name=$(printf '%s\n' "$lines" \
    | command grep -E "$(club_container_re_loose)" | head -1 || true)
  [[ -z "$name" ]] && name=$(printf '%s\n' "$lines" | head -1)
  printf '%s\n' "${name%%|*}"
}

endpoint_from_container() {
  local container="$1"
  local mapped port internal
  # vllm maps internal 8000, llama.cpp / ik_llama map 8080, sglang maps 30000,
  # TabbyAPI (exllamav3) maps 5000 (#1360). The container is already chosen here.
  # The set is the shared CLUB_ENGINE_PORTS_ANY (club-containers.sh), in its order.
  for internal in ${CLUB_ENGINE_PORTS_ANY//|/ }; do
    mapped="$(docker port "$container" "${internal}/tcp" 2>/dev/null | head -1 || true)"
    if [[ -n "$mapped" ]]; then
      port="${mapped##*:}"
      [[ "$port" =~ ^[0-9]+$ ]] && { printf 'http://localhost:%s\n' "$port"; return 0; }
    fi
  done
  printf 'http://localhost:8020\n'
}

vram_mib() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F, '{gsub(/ /, "", $1); sum += $1} END {print sum + 0}'
}

append_gpu_snapshot() {
  local session="$1"
  local turn="$2"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -F, -v s="$session" -v t="$turn" '{
        for (i = 1; i <= NF; i++) gsub(/^ +| +$/, "", $i)
        printf "%s,%s,%s,%s,%s\n", s, t, $1, $2, $3
      }' >> "$GPU_LOG" || true
}

capture_state() {
  local label="$1"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu \
    --format=csv,noheader,nounits > "${SOAK_OUTPUT}/nvidia-smi-${label}.csv" 2>/dev/null || true
  if [[ "$HOST_MODE" == "0" ]]; then
    docker stats --no-stream --format '{{json .}}' "$CONTAINER" \
      > "${SOAK_OUTPUT}/docker-stats-${label}.jsonl" 2>/dev/null || true
  fi
}

finish() {
  local rc=$?
  capture_state "final"
  log "artifacts: ${SOAK_OUTPUT}"
  exit "$rc"
}
trap finish EXIT
trap 'log "interrupted"; exit 2' INT TERM

# #1584: an endpoint you named decides the container — the one publishing it on
# this host, else host mode. auto_container (the first engine container) made a
# soak against another machine scrape this container's logs and VRAM.
_soak_url="${ENDPOINT:-${URL:-}}"
if [[ "$HOST_MODE" == "0" && -z "${CONTAINER:-}" && -n "$_soak_url" ]]; then
  CONTAINER="$(club_container_for_url "$_soak_url")"
  if [[ -z "$CONTAINER" ]]; then
    log "no running container publishes ${_soak_url} on an engine port here"
    HOST_MODE=1
  fi
fi

if [[ "$HOST_MODE" == "1" ]]; then
  log "host mode: CONTAINER=none — skipping docker checks (URL must be set or auto-detected)"
  CONTAINER="none"
else
  CONTAINER="${CONTAINER:-$(auto_container)}"
  [[ -n "$CONTAINER" ]] || die "no running club-3090 inference container found (looked for an engine-port mapping 8000/8080/30000/5000 on a recognised engine container (scripts/lib/club-containers.sh)); set CONTAINER=... or CONTAINER=none for host engines"
  docker inspect "$CONTAINER" >/dev/null 2>&1 || die "container '$CONTAINER' not found (use CONTAINER=none for host engine builds)"
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)" == "true" ]] \
    || die "container '$CONTAINER' is not running"
fi

if [[ "$HOST_MODE" == "1" ]]; then
  # Host mode: URL must be set explicitly (or fall back to localhost:8020).
  # We can't sniff a port from a container that doesn't exist.
  ENDPOINT="${ENDPOINT:-${URL:-http://localhost:8020}}"
else
  ENDPOINT="${ENDPOINT:-${URL:-$(endpoint_from_container "$CONTAINER")}}"
fi
# The engine's API key (Strata 0.2+), read back from the container (scripts/lib/engine-auth.sh):
# the /v1/models probe below and the helper's requests need it. CONTAINER=none (host mode) is a
# no-op; an ENGINE_API_KEY the caller set wins.
# shellcheck source=lib/engine-auth.sh
source "${REPO_ROOT}/scripts/lib/engine-auth.sh"
club_engine_auth_enable "${CONTAINER:-}"
# A checkout whose results/ this account can't write (another user's, or read-only) used to stop
# here with "mkdir: cannot create directory" and no soak at all (#2006): fall back to the data dir.
# shellcheck source=lib/results-dir.sh
source "${REPO_ROOT}/scripts/lib/results-dir.sh"
SOAK_OUTPUT="$(club_results_dir "$SOAK_OUTPUT" "$REPO_ROOT")" || true
mkdir -p "$SOAK_OUTPUT"

MODELS_JSON="${SOAK_OUTPUT}/models.json"
curl -sf -m 10 "${ENDPOINT}/v1/models" -o "$MODELS_JSON" \
  || die "no response from ${ENDPOINT}/v1/models"
# served-model.sh: TabbyAPI lists every model folder in /v1/models, so the first entry can be the wrong one (#1360)
# shellcheck source=lib/served-model.sh
source "${REPO_ROOT}/scripts/lib/served-model.sh"
MODEL="${MODEL:-$(club_served_model_id "$ENDPOINT")}"
MODEL="${MODEL:-$(python3 "$HELPER" model "$MODELS_JSON")}"

# Which request field turns reasoning off is model-specific, and an unrecognised
# one is silently ignored — so a family that uses a different switch would reason
# at full effort for the ENTIRE soak while the run reports itself thinking-off.
# Resolve it once here and hand soak-helper.py the final JSON via the
# environment. See preflight.sh::preflight_detect_thinking_control.
if [[ -f "${REPO_ROOT}/scripts/preflight.sh" ]]; then
  # shellcheck source=preflight.sh
  source "${REPO_ROOT}/scripts/preflight.sh"
fi
if declare -F preflight_detect_thinking_control >/dev/null; then
  preflight_detect_thinking_control "$ENDPOINT" "$MODEL"
else
  THINK_OFF_KW='{"enable_thinking": false}'; THINK_ON_KW='{"enable_thinking": true}'
  THINK_OFF_EFFORT=''; THINK_ON_EFFORT=''
fi
export THINK_OFF_KW THINK_ON_KW THINK_OFF_EFFORT THINK_ON_EFFORT

TURN_LOG="${SOAK_OUTPUT}/turn-log.csv"
GPU_LOG="${SOAK_OUTPUT}/gpu-log.csv"
SUMMARY_MD="${SOAK_OUTPUT}/summary.md"
REQUEST_DIR="${SOAK_OUTPUT}/requests"
RESPONSE_DIR="${SOAK_OUTPUT}/responses"
STATE_DIR="${SOAK_OUTPUT}/states"
mkdir -p "$REQUEST_DIR" "$RESPONSE_DIR" "$STATE_DIR"

printf 'session_id,turn_id,t_ms,vram_mib,ttft_ms,decode_tps,completion_tokens,status,error,decode_basis,decode_source,whole_reply,broken_tool_calls\n' > "$TURN_LOG"
printf 'session_id,turn_id,gpu_index,memory_used_mib,utilization_gpu_pct\n' > "$GPU_LOG"

capture_state "baseline"
python3 "$HELPER" baseline "$SOAK_OUTPUT" "$CONTAINER" "$ENDPOINT" "$MODEL" \
  "$SOAK_SESSIONS" "$SOAK_TURNS" "$SOAK_MAX_GROWTH_MIB"

# --- decode-rate source (#1268) ---------------------------------------------
# Resolved once, before the first turn, and announced: a reader must never have
# to guess whether a decode figure is engine-reported or client-inferred. The
# probe asks the endpoint/container what it can answer — it does NOT classify
# the engine (the canonical resolver is club-3090#1282; a private classifier
# here would be its own defect).
# Which engine wrote the log lines, from the one resolver (#1282): QEngine logs its per-request rate
# in llama.cpp's "eval time" format, so the line alone named it llama.cpp (#2006, #2011). The
# container name first, then its image (a container started by hand can be named anything).
# shellcheck source=lib/engine-kind.sh
source "${REPO_ROOT}/scripts/lib/engine-kind.sh"
SOAK_ENGINE_KIND="unknown"
if [[ -n "${CONTAINER:-}" && "$CONTAINER" != "none" ]]; then
  SOAK_ENGINE_KIND="$(engine_kind_from_container "$CONTAINER")"
  if [[ "$SOAK_ENGINE_KIND" == "unknown" ]] && command -v docker >/dev/null 2>&1; then
    SOAK_ENGINE_KIND="$(engine_kind_from_image "$(docker inspect -f '{{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)")"
  fi
fi
export SOAK_ENGINE_KIND
ENGINE_COUNTER_PROBE="$(python3 "$HELPER" engine-counter-probe "$ENDPOINT" "$CONTAINER" || true)"
[[ -n "$ENGINE_COUNTER_PROBE" ]] || ENGINE_COUNTER_PROBE="none probe failed"
SOAK_ENGINE_COUNTER_KIND="${ENGINE_COUNTER_PROBE%% *}"
ENGINE_COUNTER_DETAIL="${ENGINE_COUNTER_PROBE#* }"
SOAK_ENGINE_COUNTER_METRIC=""
SOAK_ENGINE_LOG_CONTAINER=""
case "$SOAK_ENGINE_COUNTER_KIND" in
  prom)
    SOAK_ENGINE_COUNTER_METRIC="$ENGINE_COUNTER_DETAIL"
    log "decode-rate source: ENGINE counter — ${ENDPOINT}/metrics ${SOAK_ENGINE_COUNTER_METRIC} (computed over the engine's own decode steps; client-side SSE timing is the fallback)"
    ;;
  log)
    SOAK_ENGINE_LOG_CONTAINER="$ENGINE_COUNTER_DETAIL"
    log "decode-rate source: ENGINE counter — decode-rate lines in 'docker logs ${SOAK_ENGINE_LOG_CONTAINER}' (client-side SSE timing is the fallback on turns that log none)"
    ;;
  *)
    SOAK_ENGINE_COUNTER_KIND="none"
    log "decode-rate source: CLIENT-side SSE timing — ${ENGINE_COUNTER_DETAIL}. A turn whose decode window is under the measurability floor reports n/a with its window width, never 0.0 (#1267)."
    ;;
esac
export SOAK_ENGINE_COUNTER_KIND SOAK_ENGINE_COUNTER_METRIC SOAK_ENGINE_LOG_CONTAINER

log "running soak test against ${ENDPOINT} (model=${MODEL}, container=${CONTAINER})"
log "mode=${SOAK_MODE} sessions=${SOAK_SESSIONS} turns=${SOAK_TURNS} max_growth=${SOAK_MAX_GROWTH_MIB}MiB timeout=${SOAK_TIMEOUT_S}s"
log "output=${SOAK_OUTPUT}"

START_SECONDS="$SECONDS"
BOOT_VRAM_MIB=""
# Session the warm VRAM baseline was anchored at the END of; 0 = never anchored
# (no error-free session), which makes VRAM growth UNMEASURABLE rather than a
# phantom number (#829).
BASELINE_SESSION=0
TURNS_RUN=0
TIMED_OUT=0

for session in $(seq 1 "$SOAK_SESSIONS"); do
  log "session ${session}/${SOAK_SESSIONS}"
  session_errors=0
  state_file="${STATE_DIR}/state-s${session}.json"
  if [[ "$SOAK_MODE" == "continuous" ]]; then
    python3 "$HELPER" init-session "$state_file" "$session"
  fi
  for turn in $(seq 1 "$SOAK_TURNS"); do
    if (( SECONDS - START_SECONDS >= SOAK_TIMEOUT_S )); then
      TIMED_OUT=1
      log "timeout reached before session=${session} turn=${turn}"
      break 2
    fi

    req_file="${REQUEST_DIR}/s${session}-t${turn}.json"
    metrics_file="${RESPONSE_DIR}/s${session}-t${turn}.metrics.json"
    if [[ "$SOAK_MODE" == "continuous" ]]; then
      python3 "$HELPER" request-continuous "$MODEL" "$state_file" "$turn" "$req_file"
    else
      python3 "$HELPER" request "$MODEL" "$session" "$turn" "$req_file"
    fi
    python3 "$HELPER" run "$ENDPOINT" "$req_file" "$SOAK_REQ_TIMEOUT_S" "$metrics_file"
    if [[ "$SOAK_MODE" == "continuous" ]]; then
      python3 "$HELPER" ingest "$state_file" "$metrics_file" "$turn"
    fi

    vram="$(vram_mib)"
    append_gpu_snapshot "$session" "$turn"
    python3 "$HELPER" append-log "$TURN_LOG" "$session" "$turn" "$vram" "$metrics_file"

    # decode_note is LAST and free-text: `read` slurps the remainder of the line
    # into it, so the wording of every per-turn provenance label lives in
    # soak-helper.py::decode_label() and nowhere else. decode_window_ms and
    # decode_source are read for position — the label already states both.
    read -r status t_ms ttft_ms decode_tps err_flag decode_basis decode_window_ms decode_source decode_note \
      < <(python3 "$HELPER" metric "$metrics_file")
    TURNS_RUN=$((TURNS_RUN + 1))
    [[ "${err_flag:-0}" == "1" ]] && session_errors=$((session_errors + 1))
    if [[ "${decode_basis:-decode}" == "wall" ]]; then
      # Canvas-granularity turn (#809): the response arrived in a single chunk,
      # so the decode window is zero-width and the figure is derived from wall
      # time. Label it — a wall-derived number includes prefill and must never
      # be printed as a bare decode rate. Latch the classification for the rest
      # of the run so later narrow-window turns on the same model are derived
      # too, instead of alternating between a real figure and a bare 0.0.
      if [[ "$SOAK_DECODE_GRANULARITY" != "canvas" ]]; then
        SOAK_DECODE_GRANULARITY=canvas
        export SOAK_DECODE_GRANULARITY
        log "  canvas-granularity generation detected (single-chunk response, zero-width decode window)"
        log "  per-turn figures are wall-derived from here on — wall TPS, includes prefill. See issue #809."
      fi
    fi
    # An UNMEASURABLE turn must not render as a numeric 0.0 (#1267): that is
    # byte-identical to a genuine silent-empty turn, so the failure soak exists
    # to catch reads exactly like a harmless fast turn. `n/a` + the window width
    # + the label make the two impossible to confuse. The summary's silent-empty
    # discriminator is unchanged — it keys on completion_tokens, not on this.
    # A reply that arrived whole with no engine counter (`whole`, #1897) has no
    # figure either.
    decode_show="$decode_tps"
    case "${decode_basis:-decode}" in
      unmeasurable|whole) decode_show="n/a" ;;
    esac
    log "  turn ${turn}/${SOAK_TURNS}: status=${status} wall=${t_ms}ms ttft=${ttft_ms}ms decode_tps=${decode_show} vram=${vram}MiB (${decode_note})"
  done

  # Capture warm baseline at END of the first CLEAN session — after all 5 turn
  # shapes have run once and prefix cache has filled. Real accretion is measured
  # FROM this baseline across the remaining sessions, so cache-fill (typically
  # +500-1500 MiB on the first 12K-char tool-result paste) doesn't false-positive.
  # Calibration validated 2026-05-03 on long-text @ 0.93 + 180K — sessions
  # 2-10 stayed flat at session-1-end VRAM, confirming the test discriminates
  # cache fill from accretion correctly.
  #
  # CLEAN is load-bearing (#829). Anchoring unconditionally at the end of
  # session 1 is correct only when session 1 succeeded: if the engine died
  # mid-session, vram_mib() samples a corpse and every later reading reads as
  # multi-GB growth. #827 printed "VRAM grew 32053 MiB" and "oscillation
  # 63866 MiB" on a run whose only real fault was an engine crash — the loudest
  # FAIL in the report, pointing at a leak that did not exist. So we re-anchor
  # on the first error-free session instead, and if none exists the summary
  # reports VRAM as UNMEASURABLE rather than inventing a figure.
  if [[ -z "$BOOT_VRAM_MIB" ]]; then
    if (( session_errors == 0 )); then
      BOOT_VRAM_MIB="$(vram_mib)"
      BASELINE_SESSION="$session"
      log "warm baseline after session ${session}: ${BOOT_VRAM_MIB} MiB"
    else
      log "session ${session} had ${session_errors} errored turn(s) — NOT anchoring the warm VRAM baseline here (would baseline a failing engine); re-anchoring on the first clean session"
    fi
  fi
done

if [[ -z "$BOOT_VRAM_MIB" ]]; then
  # Deliberately do NOT sample vram_mib() here: with no clean session the engine
  # is by definition unhealthy, and a reading taken now is exactly the corpse
  # baseline #829 is about. Pass 0 + BASELINE_SESSION=0 so the summary reports
  # VRAM as UNMEASURABLE.
  BOOT_VRAM_MIB=0
  BASELINE_SESSION=0
  if (( TURNS_RUN == 0 )); then
    TIMED_OUT=1
    log "no completed turns; writing inconclusive summary"
  else
    log "no error-free session completed — VRAM growth + oscillation are UNMEASURABLE (no warm baseline)"
  fi
fi

set +e
python3 "$HELPER" summary "$TURN_LOG" "$SUMMARY_MD" "$BOOT_VRAM_MIB" \
  "$SOAK_MAX_GROWTH_MIB" "$TIMED_OUT" "$SOAK_SESSIONS" "$BASELINE_SESSION"
rc=$?
set -e

# --- per-rig #249 record: soak_status + retention/growth from the summary -----
# rc: 0=PASS, 1=FAIL, 2=INCONCLUSIVE/timeout. soak_status is the frozen pass|fail
# field (rc==0 -> pass, else fail); the true verdict + p50/retention/growth ride
# in the extension. resolve-serving maps the running container -> registry slug +
# fingerprint; host-mode / unmatched runs skip cleanly. SOAK_RECORD=0 skips. Never
# affects the soak exit code (|| true).
if [[ "${SOAK_RECORD:-1}" == "1" && -f "$SUMMARY_MD" ]] && command -v python3 >/dev/null 2>&1; then
  _soak_status="pass"; [[ "$rc" == "0" ]] || _soak_status="fail"
  _soak_ext="$(python3 - "$SUMMARY_MD" <<'PY' 2>/dev/null || true
import json, re, sys
try:
    txt = open(sys.argv[1], encoding="utf-8").read()
except OSError:
    print(""); raise SystemExit(0)
def m(pat, cast=str):
    g = re.search(pat, txt)
    if not g:
        return None
    try:
        return cast(g.group(1))
    except (TypeError, ValueError):
        return None
out = {
    "verdict": m(r"Verdict:\s*\*\*(\w+)\*\*"),
    "p50_decode_tps": m(r"\|\s*p50 decode TPS\s*\|\s*([0-9.]+)\s*\|", float),
    "tps_retention_pct": m(r"\|\s*TPS retention\s*\|\s*([0-9.]+)%", float),
    "p95_ttft_ms": m(r"\|\s*p95 TTFT\s*\|\s*([0-9.]+)\s*ms", float),
    "max_growth_mib": m(r"Max growth observed:\s*([0-9]+)\s*MiB", int),
}
print(json.dumps({k: v for k, v in out.items() if v is not None}, separators=(",", ":")))
PY
)"
  if [[ -n "$_soak_ext" && "$_soak_ext" != "{}" ]]; then
    _soak_flag=(--extension "soak=${_soak_ext}")
  else
    _soak_flag=()
  fi
  python3 "$REPO_ROOT/scripts/lib/profiles/measurement_record.py" \
    --resolve-serving --serving-url "${URL:-${ENDPOINT:-}}" --bench-output /dev/null --result-class soak-only \
    --soak-status "$_soak_status" "${_soak_flag[@]}" >/dev/null 2>&1 || true
fi

exit "$rc"
