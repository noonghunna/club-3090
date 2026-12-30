#!/usr/bin/env bash
#
# Quality-test wrapper around `benchlocal-cli` — measures behavioral quality
# (tool-call correctness, instruction-following, structured output, etc) of
# the running compose. Sits in the test pipeline between bench.sh and
# soak-test.sh:
#
#   verify.sh         — fast smoke ("does it serve")
#   verify-full.sh    — functional ("does everything work")
#   verify-stress.sh  — boundary ("does it survive stress")
#   bench.sh          — throughput ("what's the TPS")
#   quality-test.sh   — behavioral ("does it produce useful output")  ← THIS
#   soak-test.sh      — stability ("does it stay healthy over time")
#
# Catches what the operational tests miss: a compose can pass all 5 layers
# of operational testing and still ship with degraded tool-call accuracy or
# instruction-follow drift from quantization or Genesis env-var changes.
#
# Reference: docs/QUALITY_TEST.md
#
# Prereq: benchlocal-cli installed (see "Install" below) + a running compose.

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

# ---- usage / help ------------------------------------------------------------

usage() {
  cat <<'EOF'
quality-test.sh — behavioral quality bench against a running compose

USAGE
  bash scripts/quality-test.sh [MODE | --pack PACK_ID] [OPTIONS]

MODES
  --quick    2 packs:  toolcall-15, instructfollow-15
             ~1-5 min, no Docker required
  --medium   5 packs:  + structoutput-15, dataextract-15, reasonmath-15  (DEFAULT)
             ~4-40 min, no Docker required
  --full     8 packs:  + bugfind-15, hermesagent-20, cli-40
             ~20 min with reasoning off on a model that fits in VRAM, up to
             ~3.5 h with reasoning on; requires Docker (auto-starts sandbox
             containers). Measured times: docs/QUALITY_TEST.md "Modes"
  --reasoning
             Reasoning suite: humaneval-plus-30, lcb-v6-30, gpqa-diamond
             metadata gate, gsm-symbolic-30. Separate from --full; code
             packs require Docker.

  --pack PACK_ID   Run a single pack (overrides mode flag).
                   Available IDs:
                     toolcall-15  instructfollow-15  structoutput-15
                     dataextract-15  reasonmath-15
                     bugfind-15  cli-40  hermesagent-20  (require Docker)
  --scenario P/S   Run one pack-qualified scenario, e.g. cli-40/CLI-31 (repeatable;
                   intersects with --pack / mode when one is given, else the pack
                   set is derived from the selection).
  --scenarios-file F
                   Newline-delimited PACK_ID/SCENARIO_ID selections (# comments OK).
                   Curated probe sets live in scripts/scenario-sets/.
                   ⚠ Selection results are PARTIAL — labeled in the JSON
                   (selection + catalog_scenario_count) and never a /150 claim;
                   history ingestion and rescore refuse them without --allow-partial.
  --incremental    Journal each scored scenario to <save-json>.partial.jsonl
                   (fsynced) so an interrupted run is inspectable and resumable.
  --resume PATH    Resume a result.json or .partial.jsonl: restores the original
                   pack-set/selection/thinking/sampling/timeout config and runs
                   only the missing scenario/repeat arms. Mutually exclusive with
                   mode/--pack/--scenario/thinking/sampling/timeout flags.
  --allow-partial  Permit a partial (selection) result into --history-file / rescore.
                     humaneval-plus-30  lcb-v6-30  gsm-symbolic-30
                     gpqa-diamond  (gated metadata-only until access approved)

OPTIONS
  -h, --help       Show this help and exit
  --list-packs     List available packs and exit
  --no-sandboxed   On --full, skip the Docker sandbox packs (= --medium scope)
  --sandboxed-only Run only the 3 sandbox packs (bugfind-15, cli-40, hermesagent-20).
                   Skips the deterministic packs — useful when iterating on
                   sandbox verifiers without paying the deterministic-pack cost.

OPTIONS (extra)
  --model NAME     Pin the served-model-name. When set (here or via MODEL env),
                   we use YOUR value and never override it from /v1/models —
                   required for llama-swap / multi-model endpoints where
                   /v1/models returns the first (often wrong) registered model.
  --timeout-per-case N
                   Pass through to benchlocal-cli as --timeout-per-case N
                   (seconds). When NOT set, benchlocal-cli uses per-pack
                   metadata defaults (60s for the deterministic packs, 300s
                   for cli-40 / hermesagent-20, 1800s for aider-polyglot-30;
                   see benchlocal-cli #41). Set this only to override.
  --sandbox-log-dir DIR
                   Capture each sandboxed pack's container log to
                   DIR/sandbox-<pack_id>.log before teardown (forwarded to
                   benchlocal-cli). Without it, sandbox logs are lost on
                   container cleanup. Also settable via SANDBOX_LOG_DIR env.
  --progress / --no-progress
                   Toggle benchlocal-cli's per-scenario `[N/M]` live progress
                   to stderr. **Default ON** — long quality runs (--full,
                   --reasoning, --pack aider-polyglot-30, --pack cli-40) go
                   dark for 10-60 min without it, with no signal whether
                   anything is wrong mid-run. Pass --no-progress for CI / when
                   stderr volume matters. Also settable via PROGRESS=0/1 env.
  --sampling-from-server
                   The DEFAULT: measure the model as it is served. Sampling
                   params are omitted from requests, so the server applies its
                   own (the compose's model-card sampler: llama.cpp --temp,
                   vLLM --override-generation-config, SGLang generation config).
                   The values are recorded with the results (GET /props, or the
                   engine's boot log). ⚠ vLLM / SGLang cannot apply a compose's
                   presence_penalty server-side — see docs/RUN_EVALS.md.
                   SAMPLING_FROM_SERVER=1 env is the same.
  --pack-sampling  Use each pack's own fixed sampler instead — greedy with
                   thinking off, benchlocal's generic thinking sampler with it
                   on. Identical for every model, so it is the REPRODUCIBLE
                   BASELINE for regression gates (quality-baseline.sh uses it;
                   benchlocal refuses --exit-on-regression on server sampling).
                   SAMPLING_FROM_SERVER=0 env is the same. Explicit sampler
                   overrides after `--` (--temperature …) also imply it.
  --enable-thinking
                   Forward to benchlocal-cli --enable-thinking so reasoning
                   models are evaluated with request-level thinking enabled
                   for every pack (overrides each pack's default_thinking).
                   Also settable via ENABLE_THINKING=1 env.
  --no-thinking
                   Forward to benchlocal-cli --no-thinking — force thinking
                   OFF for every pack, ignoring per-pack default_thinking
                   (the packs that default thinking-on: instructfollow-15,
                   reasonmath-15, bugfind-15, hermesagent-20 — plus the
                   --reasoning suite). Mutually exclusive with --enable-thinking.
                   Use for a clean all-off arm of a reasoning A/B. Also
                   settable via NO_THINKING=1 env.
                   All four degrade gracefully: across 150 saved hermesagent-20
                   entries the off arm medians 11/20 vs 12/20 on, i.e. ~1-2
                   scenarios of 20 (#1269). A pack that comes back 0/N is a
                   structural failure, not a thinking-off score — the
                   structural-zero guard drops it out of the reported TOTAL
                   whatever the cause (#1270).
  --thinking-max-tokens N
                   Completion budget for packs whose thinking gate resolves on
                   (pack default or --enable-thinking). Default 16384, sent
                   explicitly: benchlocal-cli would otherwise give thinking packs
                   the --max-tokens value. Also settable via THINKING_MAX_TOKENS.
                   When the server caps reasoning itself (a vLLM / SGLang
                   compose's `[effort-budget] v1` boot line, read from `docker
                   logs`; on llama.cpp the --reasoning-budget the container
                   boots with, read from `docker inspect`), the
                   default grows to that budget + THINKING_BUDGET_HEADROOM (4096)
                   if that is larger, so the answer after the server's forced
                   close is not cut off. Not on a --no-thinking leg, --resume,
                   --pack-budgets, --thinking-budget, or when you set this cap.
  --max-tokens N   Completion budget for BOTH arms. Default 4096 — benchlocal's
                   per-pack ~1024 cuts long answers off into token_limit
                   failures that read as wrong answers (docs/RUN_EVALS.md).
                   Per-scenario timeouts scale with it on their own. Also
                   settable via MAX_TOKENS env.
  --pack-budgets   Use benchlocal-cli's own per-pack budgets (~1024 tokens,
                   300s model turns, 300s hermes episode) instead of the
                   wrapper's defaults — to compare with results taken that way.
                   Also settable via PACK_BUDGETS=1.
  --thinking-budget N
                   OPT-IN (never a default — every published BENCHMARKS row
                   was measured unbounded). Bound the model's REASONING to N
                   tokens in whatever spelling the serving engine uses, and
                   VERIFY it can take effect before running — refusing with
                   the fix when it cannot (#1383):
                     llama.cpp  boot flag --reasoning-budget N — the running
                                server must already carry EXACTLY N (the
                                shipped composes read REASONING_BUDGET=N);
                                a present-but-unset flag boots -1 = unbounded
                     vLLM       per-request thinking_token_budget; needs the
                                server booted with --reasoning-parser
                     SGLang     per-request custom_params.thinking_budget;
                                needs the server booted with
                                --enable-strict-thinking + --reasoning-parser
                                (without it SGLang IGNORES the field, silently)
                   Also derives the matching client cap: --thinking-max-tokens
                   = N + THINKING_BUDGET_HEADROOM (default 4096) unless you set
                   one above N. A reasoning cap alone RELOCATES the overrun
                   into content (measured: 8192 budget, no total cap → one
                   request still reached 13,238 tokens).
                   Checked PER PACK CLASS: on vLLM/SGLang the selection may
                   not include hermesagent-20 / aider-polyglot-30 — their
                   agent runs inside the sandbox and makes its own model
                   calls, which a per-request budget never reaches. On
                   llama.cpp the boot flag governs them for free.
                   Also settable via THINKING_BUDGET env. Verification is
                   docker-inspect / server-readback based; when NO evidence is
                   available it refuses unless THINKING_BUDGET_UNVERIFIED=1.
  --retry-runaways
                   Forward to benchlocal-cli --retry-runaways: ALSO retry
                   timeout / token_limit runaway failures. **Default OFF** —
                   benchlocal retries model verdicts 3x but never runaways,
                   because each attempt is a full generation. Opt in when
                   slow-rig `timeout` rows (a single sample against a clock,
                   not a model verdict) are polluting the score (#1023).
  --strict-thinking
                   Forward to benchlocal-cli --strict-thinking: exit code 4
                   when the thinking-validity check finds a contaminated arm
                   (e.g. the "no-thinking" leg secretly reasoned). CI-friendly;
                   pair with the canonical two-leg run in docs/QUALITY_TEST.md.
  --report FORMAT  Forward to benchlocal-cli --report: emit the paste-ready
  --report-out PATH  Results Card v2 report, e.g. --report md --report-out card.md.
  --both-modes     Run BOTH reasoning legs back-to-back (#983A): first
                   --no-thinking, then --enable-thinking — each on the server's
                   sampler (the default; --pack-sampling carries over), so the
                   compose's per-mode sampler rows stay the single source of
                   truth and the legs differ only in the thinking gate.
                   With --report-out PATH, each leg writes its own card:
                   PATH.thinking-off.ext and PATH.thinking-on.ext. Exit code is
                   the worst leg's. Mutually exclusive with --enable-thinking,
                   --no-thinking, --resume (it drives those itself).
  --               Everything after `--` is forwarded VERBATIM to
                   `benchlocal-cli run` — appended after the wrapper's own
                   args, so pass-through flags can override wrapper ones.
                   Escape hatch for benchlocal-cli flags the wrapper doesn't
                   name (--model-turn-timeout, --timeout-ceiling-s,
                   --negative-control, ...):
                     bash scripts/quality-test.sh --full -- --retry-runaways --report md

ENV VARS
  URL              Endpoint base URL (default: auto-detected via preflight,
                   falls back to the registry-derived qwen3.6-27b default,
                   currently :8020)
  MODEL            Served model name. If set (env or --model), it's respected
                   verbatim — no /v1/models override. If UNSET, auto-detected
                   from /v1/models (fixes the wrong-name → HTTP 404 footgun on
                   single-model composes). --model and MODEL are equivalent.
  TIMEOUT_PER_CASE Per-scenario HTTP timeout override in seconds. UNSET means
                   benchlocal-cli's per-pack metadata default applies (60s for
                   the deterministic packs, 300s for cli-40 / hermesagent-20,
                   1800s for aider-polyglot-30; see benchlocal-cli #41).
                   --timeout-per-case is equivalent.
  ENABLE_THINKING Set to 1 to send request-level enable_thinking=true via
                   benchlocal-cli --enable-thinking. Default: 0.
  NO_THINKING     Set to 1 to force thinking off for every pack via
                   benchlocal-cli --no-thinking. Mutually exclusive with
                   ENABLE_THINKING. Default: 0.
  BOTH_MODES      Set to 1 to run both reasoning legs (--no-thinking then
                  --enable-thinking) in one invocation. --both-modes is
                  equivalent.
  THINKING_MAX_TOKENS
                   Completion budget for thinking-enabled packs (default 16384).
                   --thinking-max-tokens is equivalent.
  MAX_TOKENS       Completion budget for BOTH arms (default 4096).
                   --max-tokens is equivalent.
  PACK_BUDGETS     Set to 1 for benchlocal-cli's own per-pack budgets instead
                   of the defaults above. --pack-budgets is equivalent.
  BENCHLOCAL_MODEL_TURN_TIMEOUT
                   Cap on one runner-owned sandbox model call (cli-40,
                   bugfind-15). Default 900s here (benchlocal's 300s cannot fit
                   a 16384-token answer below ~55 tok/s).
  BENCHLOCAL_HERMES_SUBPROCESS_TIMEOUT_S
                   The hermes agent's per-scenario episode cap. Default 600s
                   here (benchlocal's 300s). Unlike the other packs' timeouts it
                   does not scale with the token budget.
  THINKING_BUDGET  Equivalent to --thinking-budget N (opt-in reasoning budget,
                   verified per engine and per pack class).
  THINKING_BUDGET_HEADROOM
                   Answer tokens added to the budget when deriving
                   --thinking-max-tokens (default 4096) — from --thinking-budget,
                   or from the server's own budget (see --thinking-max-tokens).
  THINKING_BUDGET_UNVERIFIED
                   Set to 1 to run --thinking-budget when NO evidence about the
                   server is available (no container, no readback). Positive
                   evidence that the budget would not take effect is never
                   bypassed. The run is labelled unverified.

EXAMPLES
  bash scripts/quality-test.sh                          # --medium against running compose
  bash scripts/quality-test.sh --quick                  # quicker, 2 packs only
  bash scripts/quality-test.sh --full                   # everything, needs Docker
  bash scripts/quality-test.sh --reasoning              # HE+/LCB/GSM/GPQA reasoning suite
  bash scripts/quality-test.sh --pack toolcall-15       # just the tool-call pack
  bash scripts/quality-test.sh --pack aider-polyglot-30 --timeout-per-case 3600
  URL=http://localhost:8030 bash scripts/quality-test.sh # against a different port
  bash scripts/quality-test.sh --full --no-thinking -- --retry-runaways --strict-thinking
                                       # 8-pack, pass benchlocal-cli flags the wrapper
                                       # doesn't name (everything after `--`)
  REASONING_BUDGET=8192 bash scripts/switch.sh --force <llama.cpp slug>   # boot with the budget
  bash scripts/quality-test.sh --full --enable-thinking --thinking-budget 8192
                                       # bounded thinking-on 8-pack: verifies the
                                       # server carries 8192, caps at 12288 total

INSTALL benchlocal-cli (one-time; needs Python 3.11+)
  pip install git+https://github.com/noonghunna/benchlocal-cli.git
  # system python3 older than 3.11 (Ubuntu 22.04 ships 3.10)? use uv instead:
  uv tool install --python 3.12 git+https://github.com/noonghunna/benchlocal-cli.git
  # OR for development from source:
  pip install -e /path/to/benchlocal-cli

OUTPUT
  - Markdown table to stdout (paste-ready for BENCHMARKS quality rows)
  - JSON blob to results/quality/quality-<timestamp>.json (full detail)
  - STRUCTURAL-ZERO GUARD block when ANY pack scored 0/N (#1270): both TOTALs
    (valid subset + all packs, the latter marked "do not cite") plus the zeroed
    pack's p50 as corroboration. Cause-agnostic and post-hoc — it reports the
    outcome and lists candidate causes, it does not guess one; the per-rig
    quality record is not published for such a run. A verifier_fail row is the
    MODEL being wrong and keeps counting — only a WHOLE pack at 0/N trips it.
  - Compact one-liner for the compose `Quality:` profile field, stamped with
    per-pack versions and run provenance (#981/#983E)

EOF
}

# ---- preamble ----------------------------------------------------------------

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
# Track whether the user explicitly set MODEL (via env or the --model flag).
# If they did, we respect it and do NOT clobber it with the /v1/models
# auto-detect below — critical for llama-swap / multi-model endpoints where
# /v1/models returns the first (often wrong) registered model. Auto-detect
# only kicks in when the user left MODEL unset.
MODEL_EXPLICIT=0
[[ -n "${MODEL:-}" ]] && MODEL_EXPLICIT=1
MODEL="${MODEL:-qwen3.6-27b}"

# Track whether the user explicitly set TIMEOUT_PER_CASE (via env or
# --timeout-per-case flag). When unset, we DON'T pass --timeout-per-case to
# benchlocal-cli, so it uses per-pack metadata defaults (benchlocal-cli #41:
# 60s deterministic, 300s cli-40/hermes, 1800s aider). Passing 60 by default
# would have defeated those pack-aware budgets — the wrapper would override
# every agentic pack back to 60s.
# --progress is default-on so long quality runs surface per-scenario `[N/M]`
# lines to stderr instead of going dark for 30+ minutes. The buffered-stderr
# trap was painful enough to warrant making it default. Use --no-progress
# (or PROGRESS=0) to suppress for CI / log-volume-sensitive contexts.
PROGRESS="${PROGRESS:-1}"

TIMEOUT_PER_CASE_SET=0
if [[ -n "${TIMEOUT_PER_CASE:-}" ]]; then
  TIMEOUT_PER_CASE_SET=1
fi

# ---- arg parsing -------------------------------------------------------------
# Snapshot of the raw argv BEFORE parsing — #983A `--both-modes` re-execs the
# wrapper once per reasoning leg with this argv (minus --both-modes/--report-out)
# plus the leg's thinking flag, so every preflight reruns per leg exactly as it
# would if an operator rebooted between legs by hand.
ORIG_ARGS=("$@")

MODE="--medium"   # default
PACK=""
NO_SANDBOX=0
SANDBOXED_ONLY=0
LIST_PACKS=0
SANDBOX_LOG_DIR="${SANDBOX_LOG_DIR:-}"
# The server's sampler is the default: a quality number should measure the model
# as it is served (#1579). SAMPLING_EXPLICIT records whether YOU chose — --resume
# restores the original run's sampling and rejects a choice, and an explicit
# sampler override or --retry-failed must not have server sampling forced on it.
SAMPLING_EXPLICIT=0
[[ -n "${SAMPLING_FROM_SERVER:-}" ]] && SAMPLING_EXPLICIT=1
SAMPLING_FROM_SERVER="${SAMPLING_FROM_SERVER:-1}"
ENABLE_THINKING="${ENABLE_THINKING:-0}"
NO_THINKING="${NO_THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
THINKING_MAX_TOKENS="${THINKING_MAX_TOKENS:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
PACK_BUDGETS="${PACK_BUDGETS:-0}"
# #1383: opt-in reasoning budget, resolved per engine and VERIFIED before the
# run. Empty = no budget = the unbounded baseline every published row used.
THINKING_BUDGET="${THINKING_BUDGET:-}"
# #252: passthroughs to benchlocal-cli for the quality-baseline corpus —
# --repeat (n>=3 aggregate), --previous-result (diff vs a baseline), and a
# --save-json override (write the run to an explicit path, e.g. a baseline file).
REPEAT=""
PREVIOUS_RESULT=""
SAVE_JSON_OVERRIDE=""
# benchlocal #84/#85: scenario-level selection + incremental/resume passthroughs.
SCENARIOS=()
SCENARIOS_FILE=""
INCREMENTAL=0
RESUME=""
ALLOW_PARTIAL=0
MODE_EXPLICIT=0
# Cloud/proxy endpoint auth: bearer token handed to benchlocal-cli in its environment
# (BENCHLOCAL_API_KEY, which it reads whenever --api-key isn't given) and sent by the
# reachability probe below; never on a command line, where any user sees it in the
# process list. Falls back to BENCHLOCAL_API_KEY so
# either env works, then to the serving container's own key (scripts/lib/engine-auth.sh
# via preflight's autodetect) — Strata 0.2+ answers nothing without it. Local composes
# without a key leave it empty and behave exactly as before.
API_KEY="${API_KEY:-${BENCHLOCAL_API_KEY:-${CLUB_ENGINE_API_KEY:-}}}"
# #1023/#987: promoted first-class flags (help + validation below).
RETRY_RUNAWAYS=0
STRICT_THINKING=0
REPORT=""
REPORT_OUT=""
BOTH_MODES="${BOTH_MODES:-0}"
# `--` pass-through: everything after `--` is forwarded verbatim to
# `benchlocal-cli run`. Closes ALL unnamed benchlocal flags at once and cannot
# drift as benchlocal grows.
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick|--medium|--full|--reasoning)
      MODE="$1"
      MODE_EXPLICIT=1
      shift
      ;;
    --pack)
      PACK="${2:-}"
      if [[ -z "$PACK" ]]; then
        echo "✗ --pack requires a pack id" >&2
        exit 2
      fi
      shift 2
      ;;
    --scenario)
      if [[ -z "${2:-}" ]]; then
        echo "✗ --scenario requires PACK_ID/SCENARIO_ID (e.g. cli-40/CLI-31)" >&2
        exit 2
      fi
      SCENARIOS+=("$2")
      shift 2
      ;;
    --scenarios-file)
      if [[ -z "${2:-}" || ! -f "${2:-}" ]]; then
        echo "✗ --scenarios-file requires an existing file (see scripts/scenario-sets/)" >&2
        exit 2
      fi
      SCENARIOS_FILE="$2"
      shift 2
      ;;
    --incremental)
      INCREMENTAL=1
      shift
      ;;
    --resume)
      if [[ -z "${2:-}" || ! -e "${2:-}" ]]; then
        echo "✗ --resume requires an existing results.json or .partial.jsonl" >&2
        exit 2
      fi
      RESUME="$2"
      shift 2
      ;;
    --allow-partial)
      ALLOW_PARTIAL=1
      shift
      ;;
    --model)
      MODEL="${2:-}"
      if [[ -z "$MODEL" ]]; then
        echo "✗ --model requires a served-model-name" >&2
        exit 2
      fi
      MODEL_EXPLICIT=1
      shift 2
      ;;
    --no-sandboxed)
      NO_SANDBOX=1
      shift
      ;;
    --sandboxed-only)
      SANDBOXED_ONLY=1
      shift
      ;;
    --list-packs)
      LIST_PACKS=1
      shift
      ;;
    --sandbox-log-dir)
      SANDBOX_LOG_DIR="${2:-}"
      if [[ -z "$SANDBOX_LOG_DIR" ]]; then
        echo "✗ --sandbox-log-dir requires a directory" >&2
        exit 2
      fi
      shift 2
      ;;
    --timeout-per-case)
      TIMEOUT_PER_CASE="${2:-}"
      if [[ -z "$TIMEOUT_PER_CASE" ]] || ! [[ "$TIMEOUT_PER_CASE" =~ ^[0-9]+$ ]]; then
        echo "✗ --timeout-per-case requires a positive integer (seconds)" >&2
        exit 2
      fi
      TIMEOUT_PER_CASE_SET=1
      shift 2
      ;;
    --sampling-from-server)
      SAMPLING_FROM_SERVER=1
      SAMPLING_EXPLICIT=1
      shift
      ;;
    --pack-sampling)
      SAMPLING_FROM_SERVER=0
      SAMPLING_EXPLICIT=1
      shift
      ;;
    --enable-thinking)
      ENABLE_THINKING=1
      shift
      ;;
    --no-thinking)
      NO_THINKING=1
      shift
      ;;
    --thinking-max-tokens)
      THINKING_MAX_TOKENS="${2:-}"
      if [[ -z "$THINKING_MAX_TOKENS" ]] || ! [[ "$THINKING_MAX_TOKENS" =~ ^[0-9]+$ ]]; then
        echo "✗ --thinking-max-tokens requires a positive integer" >&2
        exit 2
      fi
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="${2:-}"
      if [[ -z "$MAX_TOKENS" ]] || ! [[ "$MAX_TOKENS" =~ ^[0-9]+$ ]]; then
        echo "✗ --max-tokens requires a positive integer" >&2
        exit 2
      fi
      shift 2
      ;;
    --pack-budgets)
      PACK_BUDGETS=1
      shift
      ;;
    --thinking-budget)
      THINKING_BUDGET="${2:-}"
      # ≥ 1: 0 is "no reasoning", which is --no-thinking's job, and llama.cpp's
      # -1 is "unbounded", which is the default this flag exists to leave.
      if [[ -z "$THINKING_BUDGET" ]] || ! [[ "$THINKING_BUDGET" =~ ^[1-9][0-9]*$ ]]; then
        echo "✗ --thinking-budget requires a positive integer (reasoning tokens)" >&2
        exit 2
      fi
      shift 2
      ;;
    --repeat)
      REPEAT="${2:-}"
      if [[ -z "$REPEAT" ]] || ! [[ "$REPEAT" =~ ^[0-9]+$ ]]; then
        echo "✗ --repeat requires a positive integer" >&2
        exit 2
      fi
      shift 2
      ;;
    --previous-result)
      PREVIOUS_RESULT="${2:-}"
      if [[ -z "$PREVIOUS_RESULT" ]]; then
        echo "✗ --previous-result requires a path to a saved RunResult JSON" >&2
        exit 2
      fi
      shift 2
      ;;
    --save-json)
      SAVE_JSON_OVERRIDE="${2:-}"
      if [[ -z "$SAVE_JSON_OVERRIDE" ]]; then
        echo "✗ --save-json requires a path" >&2
        exit 2
      fi
      shift 2
      ;;
    --api-key)
      API_KEY="${2:-}"
      if [[ -z "$API_KEY" ]]; then
        echo "✗ --api-key requires a bearer token" >&2
        exit 2
      fi
      shift 2
      ;;
    --progress)
      PROGRESS=1
      shift
      ;;
    --no-progress)
      PROGRESS=0
      shift
      ;;
    --retry-runaways)
      RETRY_RUNAWAYS=1
      shift
      ;;
    --strict-thinking)
      STRICT_THINKING=1
      shift
      ;;
    --report)
      REPORT="${2:-}"
      if [[ -z "$REPORT" ]]; then
        echo "✗ --report requires a format (e.g. md)" >&2
        exit 2
      fi
      shift 2
      ;;
    --report-out)
      REPORT_OUT="${2:-}"
      if [[ -z "$REPORT_OUT" ]]; then
        echo "✗ --report-out requires a path" >&2
        exit 2
      fi
      shift 2
      ;;
    --both-modes)
      BOTH_MODES=1
      shift
      ;;
    --)
      # #1023/#987 pass-through: forward everything after `--` VERBATIM to
      # `benchlocal-cli run`. One arm closes all unnamed benchlocal flags at
      # once and cannot drift as benchlocal grows.
      shift
      PASSTHROUGH=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "✗ unknown argument: $1" >&2
      echo "  run 'bash scripts/quality-test.sh --help' for usage." >&2
      echo "  benchlocal-cli flags the wrapper doesn't name go after '--':" >&2
      echo "    bash scripts/quality-test.sh --full -- $1" >&2
      exit 2
      ;;
  esac
done

# Whether YOU chose the thinking cap (flag or env). Recorded before anything below
# derives one (--thinking-budget, the server budget readback, the defaults), so
# only a real choice is ever kept over the server's budget.
THINKING_MAX_TOKENS_EXPLICIT=0
if [[ -n "$THINKING_MAX_TOKENS" ]]; then THINKING_MAX_TOKENS_EXPLICIT=1; fi
# The wrapper's thinking cap when nothing else sets one (docs/RUN_EVALS.md).
DEFAULT_THINKING_MAX_TOKENS=16384

# ---- prerequisite checks -----------------------------------------------------

if [[ "$ENABLE_THINKING" == "1" && "$NO_THINKING" == "1" ]]; then
  echo "✗ --enable-thinking and --no-thinking are mutually exclusive (force thinking on OR off, not both)" >&2
  exit 2
fi

# --report-out writes the Results Card; without --report there is no card to write.
if [[ -n "$REPORT_OUT" && -z "$REPORT" ]]; then
  echo "✗ --report-out requires --report (e.g. --report md --report-out card.md)" >&2
  exit 2
fi

# #983A: --both-modes drives both reasoning legs itself — a hand-picked
# thinking flag would fork leg 2's config and defeat the orchestration.
if [[ "$BOTH_MODES" == "1" ]]; then
  _both_conflicts=()
  if [[ "$ENABLE_THINKING" == "1" ]]; then _both_conflicts+=(--enable-thinking); fi
  if [[ "$NO_THINKING" == "1" ]]; then _both_conflicts+=(--no-thinking); fi
  if [[ -n "$RESUME" ]]; then _both_conflicts+=(--resume); fi
  if [[ ${#_both_conflicts[@]} -gt 0 ]]; then
    echo "✗ --both-modes runs the no-thinking leg then the enable-thinking leg itself; drop: ${_both_conflicts[*]}" >&2
    exit 2
  fi
fi

# --resume restores pack-set/selection/thinking/sampling/timeout from the saved
# run — passing any of those alongside it would silently fork the config, so refuse.
if [[ -n "$RESUME" ]]; then
  _resume_conflicts=()
  # (if-form, not `[[ ]] &&` — a false condition would trip set -e)
  if [[ "$MODE_EXPLICIT" == "1" ]]; then _resume_conflicts+=("$MODE"); fi
  if [[ -n "$PACK" ]]; then _resume_conflicts+=(--pack); fi
  if [[ ${#SCENARIOS[@]} -gt 0 ]]; then _resume_conflicts+=(--scenario); fi
  if [[ -n "$SCENARIOS_FILE" ]]; then _resume_conflicts+=(--scenarios-file); fi
  if [[ "$SANDBOXED_ONLY" == "1" ]]; then _resume_conflicts+=(--sandboxed-only); fi
  if [[ -n "$REPEAT" ]]; then _resume_conflicts+=(--repeat); fi
  if [[ -n "$PREVIOUS_RESULT" ]]; then _resume_conflicts+=(--previous-result); fi
  if [[ "$ENABLE_THINKING" == "1" ]]; then _resume_conflicts+=(--enable-thinking); fi
  if [[ "$NO_THINKING" == "1" ]]; then _resume_conflicts+=(--no-thinking); fi
  if [[ -n "$THINKING_MAX_TOKENS" ]]; then _resume_conflicts+=(--thinking-max-tokens); fi
  if [[ -n "$THINKING_BUDGET" ]]; then _resume_conflicts+=(--thinking-budget); fi
  if [[ -n "$MAX_TOKENS" ]]; then _resume_conflicts+=(--max-tokens); fi
  if [[ "$SAMPLING_EXPLICIT" == "1" ]]; then
    if [[ "$SAMPLING_FROM_SERVER" == "1" ]]; then _resume_conflicts+=(--sampling-from-server); else _resume_conflicts+=(--pack-sampling); fi
  fi
  if [[ ${#_resume_conflicts[@]} -gt 0 ]]; then
    echo "✗ --resume restores the original run configuration; drop: ${_resume_conflicts[*]}" >&2
    exit 2
  fi
fi

# Not on PATH is not the same as not installed: a non-login shell (cron, a systemd unit, some IDE or tmux
# setups) often lacks ~/.local/bin, where pip --user / uv tool / pipx put it (scripts/lib/benchlocal-path.sh).
# shellcheck source=lib/benchlocal-path.sh
source "${ROOT_DIR}/scripts/lib/benchlocal-path.sh"
if ! club_benchlocal_on_path; then
  cat >&2 <<EOF
✗ benchlocal-cli not found on \$PATH, nor in ~/.local/bin (or \$UV_TOOL_BIN_DIR / \$XDG_BIN_HOME)

Installed already? Then it is somewhere this shell can't see. Run \`command -v benchlocal-cli\` in the shell
where it works, and add that directory to PATH here.

Install it (one-time; benchlocal-cli needs Python 3.11+):
  pip install git+https://github.com/noonghunna/benchlocal-cli.git

If your system python3 is older (Ubuntu 22.04 ships 3.10), use uv instead:
  uv tool install --python 3.12 git+https://github.com/noonghunna/benchlocal-cli.git

Or from a local checkout:
  pip install -e /path/to/benchlocal-cli

See docs/QUALITY_TEST.md for full setup.
EOF
  exit 127
fi

if [[ "$LIST_PACKS" == "1" ]]; then
  benchlocal-cli list
  exit 0
fi

# ---- #983A: --both-modes orchestration ---------------------------------------
# Two legs around the existing single-run path:
#   leg 1: --no-thinking  → leg 2: --enable-thinking
# Each leg runs on the server's sampler (#983C) — the default since #1579, so
# nothing is injected; a --pack-sampling in ORIG_ARGS carries over. The compose
# encodes the model card's sampler rows per mode, so it stays the single source
# of truth and the legs differ ONLY in the thinking gate. Cards
# are namespaced per leg (<report-out>.thinking-off/on.<ext>) so both survive;
# exit code is the worst leg's. Implemented as a self re-exec with ORIG_ARGS so
# endpoint autodetect / hermes env / sandbox preflight all rerun per leg.
if [[ "$BOTH_MODES" == "1" && -z "${QUALITY_BOTH_LEG:-}" ]]; then
  export QUALITY_BOTH_LEG=1
  _pre=(); _post=(); _in_post=0; _leg_report_out=""
  _argc=${#ORIG_ARGS[@]}
  _idx=0
  while [[ $_idx -lt $_argc ]]; do
    _a="${ORIG_ARGS[$_idx]}"
    if [[ "$_a" == "--" ]]; then _in_post=1; _idx=$((_idx+1)); continue; fi
    if [[ "$_a" == "--both-modes" ]]; then _idx=$((_idx+1)); continue; fi
    if [[ "$_a" == "--report-out" ]]; then
      _leg_report_out="${ORIG_ARGS[$((_idx+1))]:-}"
      _idx=$((_idx+2))
      continue
    fi
    if [[ "$_in_post" == "1" ]]; then _post+=("$_a"); else _pre+=("$_a"); fi
    _idx=$((_idx+1))
  done
  _overall_rc=0
  _leg_no=0
  for _leg in no-thinking enable-thinking; do
    _leg_no=$((_leg_no+1))
    if [[ "$_leg" == "no-thinking" ]]; then _tag="thinking-off"; _label="OFF"; else _tag="thinking-on"; _label="ON"; fi
    echo "[quality-test] --both-modes: leg ${_leg_no}/2 — ${_leg} (thinking ${_label})"
    _leg_args=("${_pre[@]+"${_pre[@]}"}" "--${_leg}")
    if [[ -n "$_leg_report_out" && -n "$REPORT" ]]; then
      _sp="$(dirname -- "$_leg_report_out")"
      _bn="$(basename -- "$_leg_report_out")"
      if [[ "$_bn" == *.* && "$_bn" != .* ]]; then
        _leg_args+=("--report-out" "${_sp}/${_bn%.*}.${_tag}.${_bn##*.}")
      else
        _leg_args+=("--report-out" "${_sp}/${_bn}.${_tag}")
      fi
    fi
    if [[ ${#_post[@]} -gt 0 ]]; then _leg_args+=("--" "${_post[@]}"); fi
    _leg_rc=0
    BOTH_MODES=0 bash "${ROOT_DIR}/scripts/quality-test.sh" "${_leg_args[@]}" || _leg_rc=$?
    if [[ $_leg_rc -gt $_overall_rc ]]; then _overall_rc=$_leg_rc; fi
    echo "[quality-test] --both-modes: leg ${_leg_no}/2 (${_label}) exited ${_leg_rc}"
  done
  echo "[quality-test] --both-modes: both legs complete; worst exit code ${_overall_rc}"
  exit "$_overall_rc"
fi

# Reachability probe. Local composes answer 200 on /v1/models; authenticated
# proxies (LiteLLM master key) answer 401 without the key; some cloud endpoints
# (DashScope MaaS) serve only /chat/completions and 404 on /v1/models. Treat ANY
# HTTP response as "reachable" and abort only when nothing answers at all
# (http_code 000 = no connection), so cloud/proxy references work without a
# local compose. The probe sends the bearer key when one is set.
# The header comes from a process substitution, as engine-auth.sh sends it, not from argv. `command curl`
# skips engine-auth's wrapper, which would add the same header a second time.
if [[ -n "$API_KEY" ]]; then
  _probe_code=$(command curl -s -m 8 -o /dev/null -w "%{http_code}" \
    -H @<(printf 'Authorization: Bearer %s\n' "$API_KEY") "${URL}/v1/models" 2>/dev/null || echo "000")
else
  _probe_code=$(command curl -s -m 8 -o /dev/null -w "%{http_code}" "${URL}/v1/models" 2>/dev/null || echo "000")
fi
if [[ "${_probe_code}" == "000" ]]; then
  echo "✗ endpoint ${URL} not responding (no HTTP response on /v1/models)" >&2
  echo "  bring up a compose first: bash scripts/launch.sh  (or check URL= / --api-key for a cloud/proxy endpoint)" >&2
  exit 1
elif [[ "${_probe_code}" =~ ^[45] ]]; then
  echo "[quality-test] NOTE: ${URL}/v1/models returned HTTP ${_probe_code} — endpoint reachable; continuing with model=${MODEL}." >&2
fi

# Resolve the served model id from /v1/models. Behaviour depends on whether
# the user explicitly set MODEL:
#   - MODEL unset  → trust the endpoint, auto-detect (fixes the common "wrong
#                    model name → HTTP 404" footgun on single-model composes).
#   - MODEL set    → respect the user's value, do NOT override. Only warn if
#                    the endpoint disagrees. This is the llama-swap / multi-model
#                    case: /v1/models returns the first registered model (often
#                    the wrong one), and clobbering the user's choice routes the
#                    whole run at the wrong model (see disc #152, @ampersandru).
source "${ROOT_DIR}/scripts/lib/served-model.sh"   # #1360: TabbyAPI-aware served id
source "${ROOT_DIR}/scripts/lib/listen-scope.sh"   # #1578: why a container can't reach the endpoint

DETECTED_MODEL="$(club_served_model_id "${URL}")"
if [[ -n "$DETECTED_MODEL" && "$DETECTED_MODEL" != "$MODEL" ]]; then
  if [[ "$MODEL_EXPLICIT" == "1" ]]; then
    echo "[quality-test] NOTE: endpoint /v1/models reports '${DETECTED_MODEL}', but you set MODEL='${MODEL}' — using YOUR value." >&2
    echo "[quality-test]   (Expected on llama-swap/multi-model endpoints. Leave MODEL unset to auto-detect the first served model instead.)" >&2
  else
    echo "[quality-test] model id auto-detected from endpoint: ${DETECTED_MODEL} (set MODEL=... or --model to pin it)" >&2
    MODEL="$DETECTED_MODEL"
  fi
fi

# hermesagent-20 runs its agent inside a Docker sandbox container. Localhost-style
# URLs (localhost/127.x/[::1]) inside the container resolve to the container itself,
# not the host's vLLM. Auto-set BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 so benchlocal-cli
# (a) adds --add-host=host.docker.internal:host-gateway to the sandbox container, and
# (b) rewrites the model endpoint URL to use host.docker.internal:<port> for the
# hermes-agent's outbound API calls. Skip if already set (user override) or if URL
# already uses host.docker.internal / a non-loopback host (real LAN IP, k8s service).
if [[ -z "${BENCHLOCAL_HERMES_RESOLVE_LOCALHOST:-}" ]] \
   && [[ "$URL" =~ ^https?://(localhost|127\.|\[::1\]) ]]; then
  export BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1
  echo "[quality-test] localhost URL detected — auto-set BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 for hermes sandbox endpoint rewrite" >&2
fi

server_reasoning_on() {
  if curl -sf -m 3 "${URL}/props" 2>/dev/null | python3 -c '
import json, sys
try:
    obj = json.load(sys.stdin)
except Exception:
    sys.exit(1)

def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            lk = str(k).lower()
            if lk in {"reasoning", "enable_reasoning"}:
                if v is True or str(v).lower() in {"1", "true", "on", "yes"}:
                    return True
            if walk(v):
                return True
    elif isinstance(x, list):
        return any(walk(v) for v in x)
    return False
sys.exit(0 if walk(obj) else 1)
' >/dev/null 2>&1; then
    return 0
  fi
  if [[ -n "${CONTAINER:-}" && "${CONTAINER:-}" != "none" ]] \
     && command -v docker >/dev/null 2>&1 \
     && docker inspect "$CONTAINER" >/dev/null 2>&1; then
    local inspect_json
    if inspect_json="$(docker inspect "$CONTAINER" 2>/dev/null)"; then
      command grep -Eq -- '(--reasoning[= ]+on|"--reasoning"[[:space:]]*,[[:space:]]*"on")' <<<"$inspect_json" && return 0
      # SGLang spells it --reasoning-parser <name>; vLLM spells it --reasoning-parser too.
      command grep -Eq -- '--reasoning-parser' <<<"$inspect_json" && return 0
    fi
  fi
  # SGLang has no /props, so the probe above cannot see it. /get_model_info carries
  # reasoning_parser; a non-null value means the server splits <think> into
  # reasoning_content, i.e. reasoning parsing IS on. Without this the mismatch warning
  # never fired on SGLang — and an unforced leg silently inherits the pack defaults,
  # which is the "no-thinking leg is really a second thinking leg" trap.
  if curl -sf -m 3 "${URL}/get_model_info" 2>/dev/null | python3 -c '
import json, sys
try: d = json.load(sys.stdin)
except Exception: sys.exit(1)
rp = d.get("reasoning_parser")
sys.exit(0 if rp else 1)
' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

if [[ "$ENABLE_THINKING" != "1" && "$NO_THINKING" != "1" ]] && server_reasoning_on; then
  echo "[quality-test] WARN: server appears to have reasoning enabled, but --enable-thinking is not forced. Pack defaults still apply; use --enable-thinking or ENABLE_THINKING=1 to force thinking on for every pack (or --no-thinking / NO_THINKING=1 to force it off)." >&2
fi

# ---- sandbox-image preflight (--full / --sandboxed-only) --------------------
# The sandboxed packs (BugFind / CLI / Hermes) need pre-built Docker images that
# are NOT auto-pulled. benchlocal-cli's own mid-run hint points at a relative
# `tools/build-sandboxes.sh` that only exists inside a benchlocal-cli *checkout*
# (not a pip install, and not here) — so surface the correct steps UP FRONT
# instead of letting users discover a dead path mid-run (club-3090 #492).
# Does a scenario selection touch the Docker-sandboxed packs? (drives the
# same image preflight that --full gets — cli-40 probes are the primary use)
SELECTION_HAS_SANDBOX=0
if [[ ${#SCENARIOS[@]} -gt 0 || -n "$SCENARIOS_FILE" ]]; then
  _sel_lines="$(printf '%s\n' ${SCENARIOS[@]+"${SCENARIOS[@]}"})"
  if [[ -n "$SCENARIOS_FILE" ]]; then
    _sel_lines+=$'\n'"$(command grep -vE '^[[:space:]]*(#|$)' "$SCENARIOS_FILE" 2>/dev/null || true)"
  fi
  if command grep -qE '^(bugfind-15|cli-40|hermesagent-20)/' <<<"$_sel_lines"; then
    SELECTION_HAS_SANDBOX=1
  fi
fi

# ---- #1383: --thinking-budget — resolve the engine's spelling, then VERIFY ----
# OPT-IN, never a default: every published BENCHMARKS row was measured
# unbounded, and a default would silently break comparability with all of them.
#
# Verification IS the feature. llama.cpp's budget is a boot flag the harness
# cannot set per request — and the shipped composes always emit
# `--reasoning-budget "${REASONING_BUDGET:--1}"`, so the flag being PRESENT
# proves nothing; only its resolved VALUE does. vLLM rejects the per-request
# field outright without a reasoning parser (every scenario would 400); SGLang
# IGNORES it silently without --enable-strict-thinking (the run would only look
# bounded). Either way the run is not what it claims to be, so the wrapper reads
# the evidence first and refuses with the fix when it does not hold. Mechanism,
# evidence rules and the per-engine request shapes: scripts/lib/thinking-budget.sh.
THINKING_BUDGET_EXTRA_BODY=""
THINKING_MAX_TOKENS_DERIVED=0
if [[ -n "$THINKING_BUDGET" ]]; then
  # shellcheck source=lib/thinking-budget.sh
  source "${ROOT_DIR}/scripts/lib/thinking-budget.sh"
  _tb_kind="$(thinking_budget_engine_kind)"
  if [[ "$_tb_kind" == "unknown" ]]; then
    echo "✗ --thinking-budget ${THINKING_BUDGET}: cannot tell which engine family is serving ${URL} (container='${CONTAINER:-unset}')" >&2
    echo "  The budget's spelling AND its verification are per engine, so an unknown engine is a refusal, not a guess." >&2
    thinking_budget_fix_hint unknown "$THINKING_BUDGET" >&2
    exit 2
  fi
  _tb_rc=0
  thinking_budget_verify "$_tb_kind" "$THINKING_BUDGET" || _tb_rc=$?
  case "$_tb_rc" in
    0) ;;
    1)
      echo "✗ --thinking-budget ${THINKING_BUDGET}: the budget would NOT take effect on this ${_tb_kind} server — refusing to run something that would only LOOK bounded" >&2
      echo "  Evidence: ${THINKING_BUDGET_EVIDENCE}" >&2
      thinking_budget_fix_hint "$_tb_kind" "$THINKING_BUDGET" >&2
      exit 2
      ;;
    *)
      if [[ "${THINKING_BUDGET_UNVERIFIED:-0}" == "1" ]]; then
        echo "[quality-test] ⚠  THINKING BUDGET UNVERIFIED (THINKING_BUDGET_UNVERIFIED=1): ${THINKING_BUDGET_EVIDENCE}" >&2
        echo "               Proceeding on your word that this ${_tb_kind} server carries its prerequisite. If it does not," >&2
        echo "               the run is unbounded or every scenario fails, and nothing downstream will say which." >&2
        THINKING_BUDGET_EVIDENCE="UNVERIFIED — asserted by the operator via THINKING_BUDGET_UNVERIFIED=1"
      else
        echo "✗ --thinking-budget ${THINKING_BUDGET}: cannot verify the budget can take effect on this ${_tb_kind} server" >&2
        echo "  ${THINKING_BUDGET_EVIDENCE}" >&2
        echo "  A budget that is accepted and ignored is worse than none — success would be indistinguishable from failure." >&2
        echo "  Point the harness at the serving container (CONTAINER=<name>); or, if you KNOW the server carries the" >&2
        echo "  prerequisite, say so explicitly with THINKING_BUDGET_UNVERIFIED=1 (the run is then labelled unverified)." >&2
        thinking_budget_fix_hint "$_tb_kind" "$THINKING_BUDGET" >&2
        exit 2
      fi
      ;;
  esac

  # Pack class 2 — the sandboxed AGENTIC packs. Their model calls are made by
  # an agent INSIDE the sandbox container, not by benchlocal's runner. A
  # server-wide budget (llama.cpp) governs those calls for free; a per-request
  # budget (vLLM/SGLang) never reaches them — the sandbox protocol forwards
  # sampling and the token cap, not extra_body — so they would run UNBOUNDED
  # while every other pack was bounded. That is exactly the silent partial this
  # flag exists to prevent, so it is a refusal, not a footnote.
  _tb_agentic=()
  if [[ "$SANDBOXED_ONLY" == "1" ]]; then
    _tb_agentic+=(hermesagent-20)
  elif [[ -n "$PACK" ]]; then
    for _p in $THINKING_BUDGET_AGENTIC_PACKS; do
      if [[ "$PACK" == "$_p" ]]; then _tb_agentic+=("$_p"); fi
    done
  elif [[ -n "${_sel_lines:-}" ]]; then
    for _p in $THINKING_BUDGET_AGENTIC_PACKS; do
      if command grep -qE "^${_p}/" <<<"$_sel_lines"; then _tb_agentic+=("$_p"); fi
    done
  elif [[ "$MODE" == "--full" && "$NO_SANDBOX" != "1" ]]; then
    _tb_agentic+=(hermesagent-20)
  fi
  if [[ ${#_tb_agentic[@]} -gt 0 && "$_tb_kind" != "llamacpp" ]]; then
    echo "✗ --thinking-budget on ${_tb_kind}: the selection includes ${_tb_agentic[*]}, whose model calls are made by an agent INSIDE the sandbox" >&2
    echo "  A per-request ${_tb_kind} budget does not cross the sandbox protocol, so those packs would run UNBOUNDED while" >&2
    echo "  every other pack was bounded — a silently partial run. Options: drop them (--no-sandboxed, or --pack <id> per" >&2
    echo "  pack), or serve on llama.cpp, where --reasoning-budget is a server property that governs every caller." >&2
    exit 2
  fi

  # Matched client-side cap. A reasoning cap alone RELOCATES the overrun:
  # measured with --reasoning-budget 8192 and no total cap, one request still
  # reached 13,238 tokens — reasoning stopped at 8192 and the model rambled on
  # in content instead. --thinking-max-tokens overrides --max-tokens on
  # thinking-enabled packs, so it is the cap that has to move.
  _tb_headroom="${THINKING_BUDGET_HEADROOM:-4096}"
  if ! [[ "$_tb_headroom" =~ ^[1-9][0-9]*$ ]]; then
    echo "✗ THINKING_BUDGET_HEADROOM must be a positive integer (answer tokens after the reasoning budget), got '${_tb_headroom}'" >&2
    exit 2
  fi
  if [[ -z "$THINKING_MAX_TOKENS" ]]; then
    THINKING_MAX_TOKENS=$(( THINKING_BUDGET + _tb_headroom ))
    THINKING_MAX_TOKENS_DERIVED=1
  elif [[ "$THINKING_MAX_TOKENS" -le "$THINKING_BUDGET" ]]; then
    echo "✗ --thinking-max-tokens ${THINKING_MAX_TOKENS} is not above --thinking-budget ${THINKING_BUDGET}: the answer would have no" >&2
    echo "  headroom after the reasoning budget, so every budget-exhausted scenario is a token_limit with no answer." >&2
    echo "  Drop --thinking-max-tokens to derive it (budget + THINKING_BUDGET_HEADROOM, default 4096), or set it above the budget." >&2
    exit 2
  fi

  if [[ "$_tb_kind" != "llamacpp" ]]; then
    THINKING_BUDGET_EXTRA_BODY="$(thinking_budget_extra_body "$_tb_kind" "$THINKING_BUDGET")"
  fi

  case "$_tb_kind" in
    llamacpp) _tb_mech="llama.cpp --reasoning-budget (boot flag, server-wide)" ;;
    vllm)     _tb_mech="vLLM per-request thinking_token_budget" ;;
    sglang)   _tb_mech="SGLang per-request custom_params.thinking_budget (strict thinking)" ;;
    *)        _tb_mech="$_tb_kind" ;;
  esac
  echo "[quality-test] thinking budget: ${THINKING_BUDGET} reasoning tokens via ${_tb_mech}"
  echo "[quality-test]   verified: ${THINKING_BUDGET_EVIDENCE}"
  if [[ "$THINKING_MAX_TOKENS_DERIVED" == "1" ]]; then
    echo "[quality-test]   client cap: --thinking-max-tokens ${THINKING_MAX_TOKENS} (= ${THINKING_BUDGET} budget + ${_tb_headroom} answer headroom; a reasoning cap alone relocates the overrun into content)"
  else
    echo "[quality-test]   client cap: --thinking-max-tokens ${THINKING_MAX_TOKENS} (yours: ${THINKING_BUDGET} budget + $(( THINKING_MAX_TOKENS - THINKING_BUDGET )) answer headroom)"
  fi
  if [[ ${#_tb_agentic[@]} -gt 0 ]]; then
    echo "[quality-test]   sandboxed agentic packs (${_tb_agentic[*]}): governed — the budget is a property of the server, so the in-sandbox agent's own calls are bounded too"
  else
    echo "[quality-test]   sandboxed agentic packs: none in this selection"
  fi
  if [[ "$NO_THINKING" == "1" ]]; then
    echo "[quality-test]   note: thinking is forced OFF on this leg — the budget is verified but inert until a thinking-on leg"
  fi
fi

if { [[ -z "$PACK" ]] && { [[ "$MODE" == "--full" && "$NO_SANDBOX" != "1" ]] || [[ "$SANDBOXED_ONLY" == "1" ]]; }; } || [[ "$SELECTION_HAS_SANDBOX" == "1" && "$NO_SANDBOX" != "1" ]]; then
  _sb_missing=()
  _sb_stale=()
  if ! command -v docker >/dev/null 2>&1; then
    _sb_missing=("Docker not found on PATH")
  else
    # Install time of the benchlocal-cli console script — rewritten on every
    # (re)install, so it's a portable "CLI last updated" timestamp that works
    # for pip-from-git AND editable-checkout installs alike.
    _bl_bin="$(command -v benchlocal-cli || true)"
    _bl_mtime=0
    [[ -n "$_bl_bin" ]] && _bl_mtime="$(stat -c %Y "$_bl_bin" 2>/dev/null || echo 0)"
    # Editable-checkout installs (maintainer rigs): `git pull` updates the code
    # WITHOUT rewriting the console script, so the script mtime under-reports
    # "CLI last updated". Take max(script mtime, checkout last-commit time).
    if [[ -n "$_bl_bin" ]]; then
      # Take only the interpreter path: pipx writes a two-token shebang
      # (`#!/.../python -E`), and keeping the flag makes the -x test below fail.
      _bl_py="$(head -1 "$_bl_bin" 2>/dev/null | sed 's/^#!//' | awk '{print $1}')"
      _bl_src_dir="$([[ -x "$_bl_py" ]] && "$_bl_py" -c 'import importlib.metadata as m, json
try:
    d = json.loads(m.distribution("benchlocal-cli").read_text("direct_url.json") or "{}")
    u = d.get("url", "")
    print(u[7:] if (d.get("dir_info") or {}).get("editable") and u.startswith("file://") else "")
except Exception:
    pass' 2>/dev/null || true)"
      if [[ -n "$_bl_src_dir" && -d "$_bl_src_dir" ]]; then
        _bl_commit_ts="$(git -C "$_bl_src_dir" log -1 --format=%ct 2>/dev/null || echo 0)"
        [[ "$_bl_commit_ts" -gt "$_bl_mtime" ]] && _bl_mtime="$_bl_commit_ts"
      fi
    fi
    for _img in benchlocal-sandbox-bugfind benchlocal-sandbox-cli benchlocal-sandbox-hermes; do
      if ! docker image inspect "${_img}:latest" >/dev/null 2>&1; then
        _sb_missing+=("${_img}:latest")
        continue
      fi
      # Staleness heuristic: the image was built BEFORE the currently-installed
      # benchlocal-cli. If that update touched sandbox sources (verifiers,
      # harness, deps), results run against the OLD behavior — the exact
      # incident class where user rigs kept scoring on pre-fix sandboxes until
      # told to rebuild manually. Heuristic (an unrelated reinstall also trips
      # it), hence WARN not abort.
      _img_created="$(docker image inspect "${_img}:latest" --format '{{.Created}}' 2>/dev/null || true)"
      if [[ -n "$_img_created" && "$_bl_mtime" -gt 0 ]]; then
        _img_epoch="$(date -d "$_img_created" +%s 2>/dev/null || echo 0)"
        if [[ "$_img_epoch" -gt 0 && "$_img_epoch" -lt "$_bl_mtime" ]]; then
          _sb_stale+=("${_img}:latest (built $(date -d "@${_img_epoch}" '+%F %H:%M') < CLI updated $(date -d "@${_bl_mtime}" '+%F %H:%M'))")
        fi
      fi
    done
  fi
  if [[ ${#_sb_missing[@]} -gt 0 ]]; then
    if [[ "$SANDBOXED_ONLY" == "1" ]]; then
      # --sandboxed-only with nothing to run in is a guaranteed-useless run:
      # refuse up front instead of warn-and-skip-everything (#492 follow-up).
      echo "✗ --sandboxed-only requested but the sandbox prerequisites are missing: ${_sb_missing[*]}" >&2
      echo "  The sandbox packs need pre-built Docker images that aren't auto-pulled. Build them once" >&2
      echo "  from a benchlocal-cli CHECKOUT (the build tooling isn't in the pip package):" >&2
      echo "    git clone https://github.com/noonghunna/benchlocal-cli" >&2
      echo "    bash benchlocal-cli/tools/build-sandboxes.sh        # ~30 GB free; prune if tight" >&2
      echo "  then re-run. For a no-Docker run instead:  bash scripts/quality-test.sh --medium" >&2
      exit 1
    fi
    echo "[quality-test] ⚠  sandbox packs (BugFind / CLI / Hermes) will be SKIPPED — not available: ${_sb_missing[*]}" >&2
    echo "               They need pre-built Docker images that aren't auto-pulled. Build them once from a" >&2
    echo "               benchlocal-cli CHECKOUT (the build tooling isn't in the pip package):" >&2
    echo "                 git clone https://github.com/noonghunna/benchlocal-cli" >&2
    echo "                 bash benchlocal-cli/tools/build-sandboxes.sh        # ~30 GB free; prune if tight" >&2
    echo "               then re-run --full. For a clean no-Docker run now:  bash scripts/quality-test.sh --medium" >&2
    echo "               (Continuing with the deterministic packs.)" >&2
    echo >&2
  fi
  if [[ ${#_sb_stale[@]} -gt 0 ]]; then
    echo "[quality-test] ⚠  sandbox image(s) OLDER than your installed benchlocal-cli:" >&2
    for _s in "${_sb_stale[@]}"; do echo "                 - ${_s}" >&2; done
    echo "               If that benchlocal-cli update changed sandbox sources (verifiers/harness)," >&2
    echo "               your scores will reflect the OLD sandbox behavior. Rebuild to be safe:" >&2
    echo "                 bash <benchlocal-cli-checkout>/tools/build-sandboxes.sh" >&2
    echo "               (Heuristic — an unrelated CLI reinstall also trips this. Continuing.)" >&2
    echo >&2
  fi
fi

# ---- hermes container-reachability preflight (#960) --------------------------
# hermesagent-20 is the ONE pack with network_isolated=False: the SANDBOX container
# calls the model endpoint, not the runner. When the endpoint is loopback-bound,
# BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 (set above) correctly rewrites the URL to
# host.docker.internal — but a server listening only on 127.0.0.1 is not on the
# docker bridge, so every scenario is refused.
#
# That failure is DANGEROUS because it is plausible: 20 x `server_error` reads as a
# model or pack problem, and the TOTAL silently counts 20 infrastructure failures as
# model failures (a "150-scenario" score that is really 130 — 101/150 = 67% reported
# where the valid subset was 101/130 = 78%). The other two sandboxed packs are
# network_isolated=True and score fine, so it does not even look like networking.
#
# Probe it in ~2s instead. Only runs when hermes could actually be in the selection
# AND the loopback rewrite is active.
if [[ "${BENCHLOCAL_HERMES_RESOLVE_LOCALHOST:-}" == "1" && "$NO_SANDBOX" != "1" ]] \
   && { [[ -z "$PACK" && ( "$MODE" == "--full" || "$SANDBOXED_ONLY" == "1" ) ]] \
        || [[ "$PACK" == "hermesagent-20" ]] \
        || command grep -qE '^hermesagent-20/' <<<"${_sel_lines:-}"; }; then
  _q_port="${URL##*:}"; _q_port="${_q_port%%/*}"
  [[ "$_q_port" =~ ^[0-9]+$ ]] || _q_port=""
  if [[ -n "$_q_port" ]] && command -v docker >/dev/null 2>&1; then
    _q_reach=""
    # Prefer a direct probe from a throwaway container — that is exactly the path
    # the sandbox will take. Any small image with a fetcher works; try what is
    # already local before pulling anything.
    # ANY HTTP answer means the path works: a 401 from an engine that wants a key
    # (Strata 0.2+ answers nothing keyless but /health) proves it as well as a 200.
    # Only no answer at all is a failure. Counting the 401 as "unreachable" blamed a
    # firewall and aborted every --full run against a keyed Strata. curl without -f
    # exits 0 on any status; busybox wget (alpine's too) exits 1 either way, so its
    # "server returned error: HTTP/…" line is the answer that counts.
    for _img in curlimages/curl:latest alpine:latest busybox:latest; do
      docker image inspect "$_img" >/dev/null 2>&1 || continue
      case "$_img" in
        curlimages/curl:*) _q_cmd=(curl -s -o /dev/null -m 10 "http://host.docker.internal:${_q_port}/v1/models") ;;
        alpine:*)          _q_cmd=(sh -c "wget -q -T 10 -O /dev/null http://host.docker.internal:${_q_port}/v1/models") ;;
        *)                 _q_cmd=(wget -q -T 10 -O /dev/null "http://host.docker.internal:${_q_port}/v1/models") ;;
      esac
      if _q_out="$(docker run --rm --add-host=host.docker.internal:host-gateway "$_img" "${_q_cmd[@]}" 2>&1)" \
         || [[ "$_q_out" == *"server returned error: HTTP/"* ]]; then
        _q_reach=ok
      else
        _q_reach=fail
      fi
      break
    done
    # What the port actually listens on decides WHY a probe failed, and the fix (#1578).
    # Also the fallback when no probe image is cached: it catches the common failure
    # (listening on loopback only) without pulling anything.
    _q_gw="$(docker_bridge_gateway)"
    _q_scope="$(listen_scope "$_q_port" "$_q_gw")"
    if [[ -z "$_q_reach" ]]; then
      case "$_q_scope" in
        wildcard|bridge)   _q_reach=ok ;;
        loopback|specific) _q_reach=fail ;;
      esac
    fi
    if [[ "$_q_reach" == "fail" ]]; then
      _q_addrs="$(listen_addrs "$_q_port" | paste -sd ' ' -)"
      _q_gwtxt="${_q_gw:-the Docker bridge address}"
      echo "[quality-test] ✗ endpoint is NOT reachable from a container — hermesagent-20 would return 20 silent server_errors" >&2
      echo "               (and those 20 would be counted as MODEL failures in the TOTAL)" >&2
      echo "               The sandbox reaches the host through host.docker.internal = ${_q_gwtxt} (the Docker bridge)." >&2
      case "$_q_scope" in
        loopback)
          echo "               Port ${_q_port} listens on loopback only (${_q_addrs}), which the bridge cannot reach. Fix one of:" >&2
          echo "                 · a club compose publishes on \${BIND_HOST:-0.0.0.0}: if you set BIND_HOST=127.0.0.1, set it back to 0.0.0.0" >&2
          echo "                 · your own container: publish -p ${_q_port}:<port>, not -p 127.0.0.1:${_q_port}:<port>" >&2
          echo "                 · your own server: --host 0.0.0.0 — 'llama-server --host 127.0.0.1' is the classic case" >&2
          echo "               To keep it off the LAN instead, bind / publish / set BIND_HOST to ${_q_gwtxt} AND run against" >&2
          echo "               URL=http://${_q_gwtxt}:${_q_port} — the host's loopback stops answering once it listens only there." >&2
          ;;
        specific)
          _q_first="$(listen_addrs "$_q_port" | command grep -vE '^(127\.|\[::1\])' | head -1)"
          echo "               Port ${_q_port} listens only on ${_q_addrs}: not loopback and not the bridge, so the rewritten URL misses it." >&2
          echo "               Fix: run against that address — URL=http://${_q_first}:${_q_port} (a non-loopback URL is used as-is) —" >&2
          echo "                    or also bind the server to ${_q_gwtxt} or 0.0.0.0." >&2
          ;;
        wildcard|bridge)
          echo "               Port ${_q_port} listens on ${_q_addrs}, so the bind is NOT the problem: traffic from the Docker bridge to" >&2
          echo "               the host is being dropped — usually a host firewall. With ufw: sudo ufw allow in on docker0 to any port ${_q_port} proto tcp" >&2
          ;;
        *)
          echo "               Could not tell what port ${_q_port} listens on (${_q_scope}). The usual cause is a server bound to 127.0.0.1" >&2
          echo "               only: bind or publish it on 0.0.0.0 (club composes publish on \${BIND_HOST:-0.0.0.0})." >&2
          ;;
      esac
      # Note: unsetting the variable is NOT a bypass — this wrapper sets it to 1 whenever it is empty.
      echo "               Bypass (scores will be wrong): --no-sandboxed, or BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=0." >&2
      exit 2
    elif [[ "$_q_reach" == "ok" ]]; then
      echo "[quality-test] endpoint reachable from a container — hermes sandbox can reach the model ✓" >&2
    else
      echo "[quality-test] ⚠  could not verify container reachability (no cached probe image, no ss)." >&2
      echo "               If hermesagent-20 returns 20 server_errors, this is the first thing to check (#960)." >&2
    fi
  fi
fi

# ---- server-side reasoning budget: read it back, size the client cap --------
# A club vLLM / SGLang compose wired for it can cap reasoning SERVER-side with a
# budget chosen by the request's effort (scripts/lib/effort_budget.py); its
# entrypoint prints one `[effort-budget] v1 …` line at boot. A client cap at or
# below that budget cuts off the answer that follows the server's forced close,
# and the run then measures the cap — so on a thinking leg the DEFAULT thinking cap grows to
# budget + THINKING_BUDGET_HEADROOM when that is larger. The budget is also
# stamped on the Quality: line and recorded by benchlocal (--server-thinking-budget,
# when the installed benchlocal-cli has it).
#   Not read on --resume (benchlocal restores the original run's own record) or on
#   a --no-thinking leg (no reasoning, nothing to bound). Never overrides a choice:
#   --thinking-budget N (sent per request — the request's budget wins on the
#   server, so the server's is not the one in effect), an explicit
#   --thinking-max-tokens / THINKING_MAX_TOKENS, or --pack-budgets.
# Engine-neutral by design: the readback line is the same on every engine, and
# effort_budget.py owns its parsing (the LAST line wins: `docker logs` spans restarts).
# llama.cpp prints no such line; its budget is the --reasoning-budget it boots with
# (one value for every effort), read from `docker inspect` below.
SERVER_THINKING_BUDGET=""          # N | off | empty = unknown / not in effect
SERVER_THINKING_EFFORT=""          # the effort that budget was read for
THINKING_MAX_TOKENS_FROM_SERVER="" # "server-budget+H" when the cap was raised from it
if [[ -z "$RESUME" && "$NO_THINKING" != "1" && -n "${CONTAINER:-}" && "${CONTAINER}" != "none" ]] \
   && command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER" >/dev/null 2>&1; then
  _sb_effort="$(printf '%s' "$REASONING_EFFORT" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
  if [[ "$_sb_effort" == "none" ]]; then
    echo "[quality-test] server budget: not applied — REASONING_EFFORT=none runs with thinking off"
  else
    _sb_lines="$(docker logs "$CONTAINER" 2>&1 | command grep -F '[effort-budget]' || true)"
    _sb_args=(readback-budget --line -)
    if [[ -n "$_sb_effort" ]]; then _sb_args+=(--effort "$_sb_effort"); fi
    _sb_rc=0
    _sb_out="$(printf '%s\n' "$_sb_lines" | python3 "${ROOT_DIR}/scripts/lib/effort_budget.py" "${_sb_args[@]}" 2>&1)" || _sb_rc=$?
    # llama.cpp prints no [effort-budget] line (rc 2): its budget is the --reasoning-budget
    # the server booted with, ONE value for every effort. Read it the way --thinking-budget
    # verifies it — `docker inspect`, with ${REASONING_BUDGET:-N} resolved like the shell —
    # so a raw `docker run`, an override and a compose default all read alike. -1 or no
    # flag means unrestricted (`off`). A request's own reasoning_budget_tokens would win
    # over it on current builds, but the harness sends none unless --thinking-budget.
    _sb_llamacpp=""
    if [[ "$_sb_rc" == "2" ]]; then
      if ! declare -F _thinking_budget_container_facts >/dev/null; then
        # shellcheck source=lib/thinking-budget.sh
        source "${ROOT_DIR}/scripts/lib/thinking-budget.sh"
      fi
      if [[ "$(thinking_budget_engine_kind)" == "llamacpp" ]]; then
        _sb_llamacpp="$(docker inspect "$CONTAINER" 2>/dev/null | _thinking_budget_container_facts llamacpp || true)"
        case "$_sb_llamacpp" in
          "BUDGET none"|"BUDGET -1") _sb_rc=0; _sb_out="off" ;;
          BUDGET\ [0-9]*)          _sb_rc=0; _sb_out="${_sb_llamacpp#BUDGET }" ;;
        esac
      fi
    fi
    if [[ "$_sb_rc" == "0" && "$_sb_out" =~ ^[0-9]+$ ]]; then
      SERVER_THINKING_BUDGET="$_sb_out"
      SERVER_THINKING_EFFORT="$_sb_effort"
      if [[ -n "$_sb_llamacpp" ]]; then
        SERVER_THINKING_EFFORT=""   # llama.cpp's budget does not depend on the effort
      elif [[ -z "$SERVER_THINKING_EFFORT" ]]; then
        # No effort sent: the server's default effort applies — name it from the same line.
        SERVER_THINKING_EFFORT="$(printf '%s\n' "$_sb_lines" | python3 -c '
import importlib.util, sys
spec = importlib.util.spec_from_file_location("effort_budget", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
info = m.parse_readback(sys.stdin.read()) or {}
print(info.get("default_effort") or "")' "${ROOT_DIR}/scripts/lib/effort_budget.py" 2>/dev/null || true)"
      fi
      _sb_eff_note=""
      if [[ -n "$_sb_llamacpp" ]]; then
        _sb_what="server budget ${SERVER_THINKING_BUDGET} reasoning tokens (llama.cpp --reasoning-budget, the same for every effort), read from ${CONTAINER}'s boot command"
      else
        if [[ -n "$_sb_effort" ]]; then
          _sb_eff_note=" (effort ${_sb_effort})"
        elif [[ -n "$SERVER_THINKING_EFFORT" ]]; then
          _sb_eff_note=" (the server's default effort, ${SERVER_THINKING_EFFORT})"
        fi
        _sb_what="server budget ${SERVER_THINKING_BUDGET} reasoning tokens${_sb_eff_note}, read from ${CONTAINER}'s boot log"
      fi
      if [[ -n "$THINKING_BUDGET" && -n "$_sb_llamacpp" ]]; then
        # --thinking-budget on llama.cpp was verified above to EQUAL this boot value.
        echo "[quality-test] ${_sb_what} — the --thinking-budget ${THINKING_BUDGET} this run verified; cap from --thinking-budget"
        SERVER_THINKING_BUDGET=""; SERVER_THINKING_EFFORT=""
      elif [[ -n "$THINKING_BUDGET" ]]; then
        echo "[quality-test] ${_sb_what} — --thinking-budget ${THINKING_BUDGET} is sent per request and wins over it; cap from --thinking-budget"
        SERVER_THINKING_BUDGET=""; SERVER_THINKING_EFFORT=""
      elif [[ "$THINKING_MAX_TOKENS_EXPLICIT" == "1" ]]; then
        echo "[quality-test] ${_sb_what} — your thinking cap ${THINKING_MAX_TOKENS} is kept"
        if [[ "$THINKING_MAX_TOKENS" -le "$SERVER_THINKING_BUDGET" ]]; then
          echo "[quality-test] WARN: thinking cap ${THINKING_MAX_TOKENS} is not above the server budget ${SERVER_THINKING_BUDGET}: an answer after the server's forced close has no room (token_limit, not a wrong answer)" >&2
        fi
      elif [[ "$PACK_BUDGETS" == "1" ]]; then
        echo "[quality-test] ${_sb_what} — --pack-budgets keeps benchlocal's own caps (not raised)"
      else
        _sb_headroom="${THINKING_BUDGET_HEADROOM:-4096}"
        if ! [[ "$_sb_headroom" =~ ^[1-9][0-9]*$ ]]; then
          echo "✗ THINKING_BUDGET_HEADROOM must be a positive integer (answer tokens after the reasoning budget), got '${_sb_headroom}'" >&2
          exit 2
        fi
        _sb_cap=$(( SERVER_THINKING_BUDGET + _sb_headroom ))
        if [[ "$_sb_cap" -gt "$DEFAULT_THINKING_MAX_TOKENS" ]]; then
          THINKING_MAX_TOKENS="$_sb_cap"
          THINKING_MAX_TOKENS_FROM_SERVER="server-budget+${_sb_headroom}"
          echo "[quality-test] ${_sb_what} — thinking cap raised to ${THINKING_MAX_TOKENS} (= ${SERVER_THINKING_BUDGET} + ${_sb_headroom} answer headroom; the default ${DEFAULT_THINKING_MAX_TOKENS} would cut the answer off)"
        else
          echo "[quality-test] ${_sb_what} — the default thinking cap ${DEFAULT_THINKING_MAX_TOKENS} already leaves ≥ ${_sb_headroom} tokens for the answer"
        fi
      fi
    elif [[ "$_sb_rc" == "0" && "$_sb_out" == "off" ]]; then
      SERVER_THINKING_BUDGET="off"
      if [[ -n "$_sb_llamacpp" ]]; then
        echo "[quality-test] server budget: off (${CONTAINER} boots llama.cpp with --reasoning-budget -1 or none: unrestricted) — thinking cap unchanged"
      else
        echo "[quality-test] server budget: off (${CONTAINER} booted with THINKING_BUDGETS=off) — thinking cap unchanged"
      fi
    elif [[ -n "$_sb_llamacpp" ]]; then
      echo "[quality-test] server budget: unknown (llama.cpp --reasoning-budget ${_sb_llamacpp#BUDGET } in ${CONTAINER}'s boot command) — thinking cap unchanged"
    elif [[ "$_sb_rc" == "0" || "$_sb_rc" == "2" ]]; then
      echo "[quality-test] server budget: unknown (no [effort-budget] v1 line in ${CONTAINER}'s boot log) — thinking cap unchanged"
    else
      echo "[quality-test] WARN: could not read the server budget from ${CONTAINER}'s boot log — thinking cap unchanged:" >&2
      printf '%s\n' "$_sb_out" | sed 's/^/[quality-test]   /' >&2
    fi
  fi
fi

# ---- budget defaults (docs/RUN_EVALS.md) -------------------------------------
# benchlocal-cli's per-pack budgets (~1024 completion tokens, 300s per sandbox
# model turn, 300s per hermes episode) cut long answers off into token_limit and
# timeout rows that read as wrong answers. Every published recipe passed the
# values below by hand, and a run that forgot them measured the budget rather
# than the model, so they are the defaults here. Each fills only what nothing
# set: a flag or env var wins, --pack-budgets keeps benchlocal's own, and
# --resume keeps the saved run's.
# --timeout-per-case is deliberately NOT defaulted (see TIMEOUT_PER_CASE_SET
# above): left unset, benchlocal scales each scenario's clock with the token
# budget and the rig's measured speed (benchlocal-cli #103), so 4096 tokens get
# a longer clock on their own. A fixed value switches that scaling off, cuts the
# thinking arm's clock, and lowers aider-polyglot-30's 1800s.
BUDGETS_NOTE=""
if [[ -z "$RESUME" ]]; then
  if [[ "$PACK_BUDGETS" == "1" ]]; then
    BUDGETS_NOTE="benchlocal per-pack (--pack-budgets)"
  else
    _bd_default=()
    if [[ -z "$MAX_TOKENS" ]]; then MAX_TOKENS=4096; _bd_default+=(max-tokens); fi
    # Explicit even though 16384 is benchlocal's own thinking default: once
    # --max-tokens is set, benchlocal gives thinking packs THAT value instead.
    if [[ -z "$THINKING_MAX_TOKENS" ]]; then THINKING_MAX_TOKENS=$DEFAULT_THINKING_MAX_TOKENS; _bd_default+=(thinking-max-tokens); fi
    if [[ -n "$THINKING_MAX_TOKENS_FROM_SERVER" ]]; then _bd_default+=("thinking-max-tokens=${THINKING_MAX_TOKENS_FROM_SERVER}"); fi
    if [[ -z "${BENCHLOCAL_MODEL_TURN_TIMEOUT:-}" ]]; then
      export BENCHLOCAL_MODEL_TURN_TIMEOUT=900; _bd_default+=(model-turn)
    fi
    if [[ -z "${BENCHLOCAL_HERMES_SUBPROCESS_TIMEOUT_S:-}" ]]; then
      export BENCHLOCAL_HERMES_SUBPROCESS_TIMEOUT_S=600; _bd_default+=(hermes-episode)
    fi
    BUDGETS_NOTE="max ${MAX_TOKENS} · thinking ${THINKING_MAX_TOKENS} · model turn ${BENCHLOCAL_MODEL_TURN_TIMEOUT}s · hermes episode ${BENCHLOCAL_HERMES_SUBPROCESS_TIMEOUT_S}s"
    if [[ ${#_bd_default[@]} -gt 0 ]]; then
      BUDGETS_NOTE+=" (wrapper default: ${_bd_default[*]})"
    fi
  fi
fi

# ---- run benchlocal-cli ------------------------------------------------------

RESULTS_DIR="${ROOT_DIR}/results/quality"
mkdir -p "$RESULTS_DIR"
TS=$(date +%Y-%m-%dT%H-%M-%S)
JSON_OUT="${RESULTS_DIR}/quality-${TS}.json"
# #252: --save-json overrides the default per-run path (e.g. write to a baseline file).
if [[ -n "$SAVE_JSON_OVERRIDE" ]]; then
  JSON_OUT="$SAVE_JSON_OVERRIDE"
  mkdir -p "$(dirname "$JSON_OUT")"
fi

if [[ "$TIMEOUT_PER_CASE_SET" == "1" ]]; then
  TIMEOUT_DISPLAY="${TIMEOUT_PER_CASE}s"
else
  TIMEOUT_DISPLAY="pack-default (60s deterministic / 300s cli-40+hermes / 1800s aider)"
fi
if [[ -n "$RESUME" ]]; then
  echo "[quality-test] RESUME ${RESUME}  endpoint=${URL}  model=${MODEL} (config restored from the saved run)"
elif [[ ${#SCENARIOS[@]} -gt 0 || -n "$SCENARIOS_FILE" ]]; then
  _sel_n=${#SCENARIOS[@]}
  if [[ -n "$SCENARIOS_FILE" ]]; then
    _sel_n=$(( _sel_n + $(command grep -cvE '^[[:space:]]*(#|$)' "$SCENARIOS_FILE" 2>/dev/null || echo 0) ))
  fi
  echo "[quality-test] SELECTION (${_sel_n} scenarios${SCENARIOS_FILE:+, file=$SCENARIOS_FILE})${PACK:+ ∩ pack=$PACK}  endpoint=${URL}  model=${MODEL}  timeout=${TIMEOUT_DISPLAY}"
  echo "[quality-test] ⚠ partial-selection result — never a canonical pack total (needs --allow-partial for history/rescore)"
elif [[ -n "$PACK" ]]; then
  echo "[quality-test] pack=${PACK}  endpoint=${URL}  model=${MODEL}  timeout=${TIMEOUT_DISPLAY}"
else
  echo "[quality-test] mode=${MODE}  endpoint=${URL}  model=${MODEL}  timeout=${TIMEOUT_DISPLAY}"
fi
echo "[quality-test] results JSON → ${JSON_OUT}"
echo

# Build CLI args
CLI_ARGS=(
  run
  --endpoint "${URL}"
  --model "${MODEL}"
  --output markdown
  --save-json "${JSON_OUT}"
)
if [[ "$TIMEOUT_PER_CASE_SET" == "1" ]]; then
  CLI_ARGS+=(--timeout-per-case "${TIMEOUT_PER_CASE}")
fi
if [[ -n "$REPEAT" ]]; then
  CLI_ARGS+=(--repeat "$REPEAT")
fi
if [[ -n "$PREVIOUS_RESULT" ]]; then
  CLI_ARGS+=(--previous-result "$PREVIOUS_RESULT")
fi
if [[ "$PROGRESS" == "1" ]]; then
  CLI_ARGS+=(--progress)
fi
if [[ -n "$RESUME" ]]; then
  # resume restores pack-set/selection/thinking/sampling/timeout from the journal
  CLI_ARGS+=(--resume "$RESUME")
elif [[ "$SANDBOXED_ONLY" == "1" ]]; then
  CLI_ARGS+=(--sandboxed-only)
elif [[ -n "$PACK" ]]; then
  CLI_ARGS+=(--pack "$PACK")
elif [[ ${#SCENARIOS[@]} -gt 0 || -n "$SCENARIOS_FILE" ]]; then
  : # bare selection: benchlocal derives the pack set from it (mode "custom")
else
  CLI_ARGS+=("$MODE")
fi
if [[ -z "$RESUME" ]]; then
  for _sc in ${SCENARIOS[@]+"${SCENARIOS[@]}"}; do
    CLI_ARGS+=(--scenario "$_sc")
  done
  if [[ -n "$SCENARIOS_FILE" ]]; then
    CLI_ARGS+=(--scenarios-file "$SCENARIOS_FILE")
  fi
fi
if [[ "$INCREMENTAL" == "1" ]]; then
  CLI_ARGS+=(--incremental)
fi
if [[ "$ALLOW_PARTIAL" == "1" ]]; then
  CLI_ARGS+=(--allow-partial)
fi
if [[ "$NO_SANDBOX" == "1" && "$SANDBOXED_ONLY" != "1" ]]; then
  CLI_ARGS+=(--no-sandboxed-packs)
fi
# Capture each sandboxed pack's container log before teardown (else it's lost).
if [[ -n "$SANDBOX_LOG_DIR" ]]; then
  mkdir -p "$SANDBOX_LOG_DIR"
  CLI_ARGS+=(--sandbox-log-dir "$SANDBOX_LOG_DIR")
  echo "[quality-test] sandbox logs → ${SANDBOX_LOG_DIR}/sandbox-<pack>.log"
fi
# Server sampling by default — but not over choices that already fix the sampler:
#   --resume       benchlocal restores the original run's sampling itself;
#   --retry-failed restores its baseline's sampling (passing ours would override it);
#   --temperature / --top-p / --top-k / --min-p / --repeat-penalty after `--` are an
#                  explicit sampler, which benchlocal refuses alongside server sampling;
#   --exit-on-regression is a regression gate, which benchlocal refuses on server sampling
#                  (sampled runs are not deterministic) — it gets the packs' fixed sampler.
if [[ "$SAMPLING_EXPLICIT" == "0" && "$SAMPLING_FROM_SERVER" == "1" ]]; then
  for _sa in "${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}"; do
    case "$_sa" in
      --temperature|--temperature=*|--top-p|--top-p=*|--top-k|--top-k=*|--min-p|--min-p=*|--repeat-penalty|--repeat-penalty=*)
        SAMPLING_FROM_SERVER=0
        echo "[quality-test] sampling: explicit sampler flags after -- (${_sa%%=*}) — the server's sampler is not used" ;;
      --retry-failed|--retry-failed=*)
        SAMPLING_FROM_SERVER=0
        echo "[quality-test] sampling: --retry-failed re-runs under its baseline's sampling" ;;
      --exit-on-regression)
        SAMPLING_FROM_SERVER=0
        echo "[quality-test] sampling: --exit-on-regression gates on the reproducible baseline — each pack's own fixed sampler (benchlocal refuses the gate on server sampling)" ;;
    esac
    [[ "$SAMPLING_FROM_SERVER" == "0" ]] && break
  done
fi
if [[ -n "$RESUME" ]]; then
  echo "[quality-test] sampling: restored from the resumed run"
elif [[ "$SAMPLING_FROM_SERVER" == "1" ]]; then
  CLI_ARGS+=(--sampling-from-server)
  echo "[quality-test] sampling: the server's (the compose's model-card sampler — the default)"
else
  echo "[quality-test] sampling: each pack's own fixed sampler (reproducible baseline, --pack-sampling)"
fi
# ---- #1396: record the sampling in effect and the rig with the results --------
# vLLM and SGLang expose no sampling-defaults endpoint and nothing recorded the
# topology, so reports from different rigs could not be compared. run_context.py
# reads what the engine APPLIES (its own startup log lines, not our flags) plus
# the GPUs the container sees; benchlocal-cli stores them in the results JSON and
# prints them on the header and the Results Card. The engine family comes from
# engine-kind.sh (#1282). On --resume the journal already holds the first
# session's values, so nothing is re-read. A user's own `-- --run-meta k=v` is
# appended later and wins per key.
if [[ -z "$RESUME" && -n "${CONTAINER:-}" && "${CONTAINER}" != "none" ]] \
   && command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER" >/dev/null 2>&1; then
  if { _bl_help="$(benchlocal-cli run --help 2>/dev/null)" \
       && command grep -q -- "--run-meta" <<<"$_bl_help"; }; then
    # shellcheck source=lib/engine-kind.sh
    source "${ROOT_DIR}/scripts/lib/engine-kind.sh"
    _rc_kind="$(engine_kind_from_container "$CONTAINER")"
    if [[ "$_rc_kind" == "unknown" ]]; then
      _rc_kind="$(engine_kind_from_image "$(docker inspect "$CONTAINER" --format '{{.Config.Image}}' 2>/dev/null || true)")"
    fi
    if [[ "$_rc_kind" == "unknown" ]]; then
      # #2084: the container name and the image ref both said nothing (a run by bare
      # image ID, or an untagged image under a name with no engine prefix — a
      # repository-and-digest reference never reaches here, Config.Image keeps the
      # repository). The endpoint itself declares its engine in /v1/models' owned_by,
      # the same last resort health.sh, verify-stress.sh and capture.sh use. Same
      # bearer discipline as the reachability probe above: header from a process
      # substitution, `command curl` to skip engine-auth's wrapper.
      if [[ -n "$API_KEY" ]]; then
        _rc_models="$(command curl -s -m 8 -H @<(printf 'Authorization: Bearer %s\n' "$API_KEY") "${URL}/v1/models" 2>/dev/null || true)"
      else
        _rc_models="$(command curl -s -m 8 "${URL}/v1/models" 2>/dev/null || true)"
      fi
      _rc_owned="$(printf '%s' "$_rc_models" | python3 -c "import sys,json;d=json.load(sys.stdin);print((d.get('data') or [{}])[0].get('owned_by',''))" 2>/dev/null || true)"
      if [[ -n "$_rc_owned" ]]; then
        _rc_kind="$(engine_kind_from_owned_by "$_rc_owned")"
      fi
      if [[ "$_rc_kind" == "unknown" ]]; then
        # No more silence: today a log reads as "looked and found nothing" when
        # nothing was looked for. Say the resolver gave up, so no sampler row is claimed.
        echo "[run-context] no engine recognised (container name, image ref and /v1/models owned_by all said nothing) — no sampler row is claimed" >&2
      fi
    fi
    # #2030: QEngine (1.3.5.3+) prints ONE sampling row per reasoning mode, so the
    # row recorded has to be the one THIS leg ran under. --both-modes re-execs the
    # wrapper per leg with --no-thinking / --enable-thinking, so each leg resolves
    # its own gate here; with neither flag the run mixes packs and the gate is
    # unknown (run_context.py then claims no row rather than the wrong one).
    _rc_thinking="unknown"
    if [[ "$ENABLE_THINKING" == "1" ]]; then
      _rc_thinking="on"
    elif [[ "$NO_THINKING" == "1" ]]; then
      _rc_thinking="off"
    fi
    _rc_flags=(--engine "$_rc_kind" --container "$CONTAINER" --emit-args --thinking "$_rc_thinking")
    [[ "$SAMPLING_FROM_SERVER" == "1" ]] || _rc_flags+=(--no-server-defaults)
    _rc_err="$(mktemp)"
    _rc_args=()
    _rc_rc=0
    _rc_out="$(python3 "${ROOT_DIR}/scripts/lib/run_context.py" "${_rc_flags[@]}" 2>"$_rc_err")" || _rc_rc=$?
    if [[ "$_rc_rc" == "0" ]]; then
      [[ -n "$_rc_out" ]] && mapfile -t _rc_args <<<"$_rc_out"
      CLI_ARGS+=("${_rc_args[@]+"${_rc_args[@]}"}")
      _rc_rig=""; _rc_has_defaults=0; _rc_i=0
      while [[ $_rc_i -lt ${#_rc_args[@]} ]]; do
        case "${_rc_args[$_rc_i]}" in
          --run-meta)        _rc_rig+="${_rc_rig:+ · }${_rc_args[$((_rc_i+1))]}" ;;
          --server-defaults) _rc_has_defaults=1 ;;
        esac
        _rc_i=$((_rc_i+2))
      done
      echo "[quality-test] rig (${_rc_kind}): ${_rc_rig:-nothing resolved}"
      if [[ "$SAMPLING_FROM_SERVER" == "1" ]]; then
        if [[ "$_rc_has_defaults" == "1" ]]; then
          echo "[quality-test] sampling: server defaults resolved from the ${_rc_kind} boot log (recorded with the results)"
        elif [[ "$_rc_kind" != "llamacpp" && "$_rc_kind" != "unknown" ]]; then
          # Not for an unknown engine: nothing read its boot log, and the [run-context] note above
          # has already said no engine was recognised. "Could not resolve … from the boot log" there
          # read as "looked and found nothing" when nothing was looked for (#2084).
          echo "[quality-test] sampling: could not resolve the server's defaults from the boot log — the report will say 'not exposed'" >&2
        fi
      fi
      command grep -E '^\[run-context\]' "$_rc_err" >&2 || true
    else
      echo "[quality-test] WARN: could not resolve the rig/sampling context (#1396); the report will lack it:" >&2
      sed 's/^/[quality-test]   /' "$_rc_err" >&2
    fi
    rm -f "$_rc_err"
  else
    echo "[quality-test] WARN: this benchlocal-cli predates --run-meta/--server-defaults (#1396) — the report" >&2
    echo "[quality-test]   will not record the rig or the server's sampling. Upgrade:" >&2
    echo "[quality-test]   pip install --upgrade git+https://github.com/noonghunna/benchlocal-cli.git" >&2
  fi
fi
if [[ "$ENABLE_THINKING" == "1" ]]; then
  CLI_ARGS+=(--enable-thinking)
  echo "[quality-test] thinking: enabled for every pack (non-canonical)"
fi
if [[ "$NO_THINKING" == "1" ]]; then
  CLI_ARGS+=(--no-thinking)
  echo "[quality-test] thinking: disabled for every pack, ignoring per-pack defaults (non-canonical)"
fi
# ---- reasoning switch: resolved by benchlocal-cli itself (its #131) ---------
# WHICH request field turns reasoning off is model-specific, and an unrecognised
# one is silently ignored — so on such a model --no-thinking and --enable-thinking
# produce two IDENTICAL reasoning-on runs, and the 8-pack reports an off-vs-on
# comparison that never happened. Found on Inkling-Small 2026-08-12 (effort dial,
# default 0.9; reads `reasoning_effort`, not `enable_thinking`).
#
# This wrapper used to work around it by injecting the switch via --extra-body.
# That is GONE: benchlocal-cli#131 resolves the control itself and — crucially —
# forwards it through the Hermes and Aider SANDBOXES, which an --extra-body from
# out here never reached. Two detectors would only drift; theirs is complete.
# See noonghunna/benchlocal-cli#130 (report) and #131 (fix, merged 2026-08-12).
#
# ⚠️ The capability check below is the guard that matters: a benchlocal-cli older
# than #131 fails SILENTLY on such a model — no error, just a null A/B.
if ! { _bl_help="$(benchlocal-cli run --help 2>/dev/null)" \
       && command grep -q -- "--reasoning-effort" <<<"$_bl_help"; }; then
  echo "[quality-test] WARN: this benchlocal-cli predates the model-specific thinking fix (#131)." >&2
  echo "[quality-test]   On a model that does not use chat_template_kwargs.enable_thinking (e.g. an" >&2
  echo "[quality-test]   effort-dial model), --no-thinking and --enable-thinking are BOTH ignored and" >&2
  echo "[quality-test]   the two arms are the same reasoning-on run — a silently invalid A/B." >&2
  echo "[quality-test]   Upgrade: pip install --upgrade git+https://github.com/noonghunna/benchlocal-cli.git" >&2
fi
# Never on a thinking-off leg (#1966). An explicit --reasoning-effort makes
# benchlocal-cli use the effort control without reading the template, so its
# thinking-off requests carry `reasoning_effort: "none"` and no
# `enable_thinking: false`. Templates read that `none` differently: QEngine's
# rendered it as medium, with thinking on, before 1.3.5.5; ExLlamaV3's and
# Swift-1.5's reject it. Left out, benchlocal picks the off switch from the
# template itself (GET /props, where the server has it). This covers
# --both-modes and rebench-full.sh's thinking-off step too, since both run this
# with --no-thinking while REASONING_EFFORT is still in the environment.
if [[ -n "$REASONING_EFFORT" && "$NO_THINKING" == "1" ]]; then
  echo "[quality-test] reasoning effort: not sent on a --no-thinking leg (REASONING_EFFORT=$REASONING_EFFORT ignored), so benchlocal-cli picks the off switch from the model's template"
elif [[ -n "$REASONING_EFFORT" ]]; then
  CLI_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
  echo "[quality-test] reasoning effort: $REASONING_EFFORT (forwarded to benchlocal-cli)"
fi
if [[ -n "$THINKING_MAX_TOKENS" ]]; then
  CLI_ARGS+=(--thinking-max-tokens "$THINKING_MAX_TOKENS")
  echo "[quality-test] thinking max tokens: $THINKING_MAX_TOKENS (applies to thinking-enabled packs)"
fi
# The server budget rides with the results so two runs under different budgets are
# not compared blind. Informational to benchlocal (never sent to the model), and
# never on --resume: benchlocal restores the original run's value itself and
# refuses a different one. SERVER_THINKING_BUDGET is only ever a number on a
# fresh thinking-capable leg (see the readback above).
if [[ "$SERVER_THINKING_BUDGET" =~ ^[0-9]+$ && -z "$RESUME" ]]; then
  if { _bl_help="$(benchlocal-cli run --help 2>/dev/null)" \
       && command grep -q -- "--server-thinking-budget" <<<"$_bl_help"; }; then
    CLI_ARGS+=(--server-thinking-budget "$SERVER_THINKING_BUDGET")
    echo "[quality-test] server thinking budget: $SERVER_THINKING_BUDGET (recorded with the results)"
  else
    echo "[quality-test] NOTE: this benchlocal-cli predates --server-thinking-budget — the budget is stamped on the Quality: line only"
  fi
fi
if [[ -n "$MAX_TOKENS" ]]; then
  CLI_ARGS+=(--max-tokens "$MAX_TOKENS")
  echo "[quality-test] max tokens: $MAX_TOKENS (overrides the per-pack completion budget for both arms)"
fi
if [[ -n "$BUDGETS_NOTE" ]]; then
  echo "[quality-test] budgets: ${BUDGETS_NOTE}"
  # Recorded with the results: the JSON keeps no budget of its own, so a
  # ~1024-token run and a 4096-token run would otherwise read the same later.
  # A user's own `-- --run-meta budgets=…` comes later and wins.
  if { _bl_help="$(benchlocal-cli run --help 2>/dev/null)" \
       && command grep -q -- "--run-meta" <<<"$_bl_help"; }; then
    CLI_ARGS+=(--run-meta "budgets=${BUDGETS_NOTE}")
  fi
fi
if [[ -n "$API_KEY" ]]; then
  # In benchlocal-cli's environment, not its argv: the key may be the serving engine's own (a keyed
  # Strata, #1883), and argv is world-readable in /proc. benchlocal-cli has read BENCHLOCAL_API_KEY
  # since it gained --api-key (benchlocal-cli #63).
  export BENCHLOCAL_API_KEY="$API_KEY"
  echo "[quality-test] api-key: set (sent to benchlocal-cli in its environment)"
fi
# #1023/#987 promoted first-class flags.
if [[ "$RETRY_RUNAWAYS" == "1" ]]; then
  CLI_ARGS+=(--retry-runaways)
  echo "[quality-test] retry-runaways: ON (timeout/token-limit runaways retried too; default off — each attempt is a full generation)"
fi
if [[ "$STRICT_THINKING" == "1" ]]; then
  CLI_ARGS+=(--strict-thinking)
  echo "[quality-test] strict-thinking: ON (exit code 4 on a thinking-validity failure)"
fi
if [[ -n "$REPORT" ]]; then
  CLI_ARGS+=(--report "$REPORT")
  echo "[quality-test] report: Results Card v2 ($REPORT)"
fi
if [[ -n "$REPORT_OUT" ]]; then
  CLI_ARGS+=(--report-out "$REPORT_OUT")
  echo "[quality-test] report-out: $REPORT_OUT"
fi
# #1383: the per-request budget (vLLM/SGLang) rides in benchlocal's --extra-body.
# A pass-through --extra-body would REPLACE it — argparse last-wins, and the
# pass-through goes last — silently dropping the budget the run was verified
# for. So the two are merged into ONE object, refusing on a key both set.
if [[ -n "$THINKING_BUDGET_EXTRA_BODY" ]]; then
  _pt_extra=""; _pt_rest=()
  _pi=0; _pn=${#PASSTHROUGH[@]}
  while [[ $_pi -lt $_pn ]]; do
    _pa="${PASSTHROUGH[$_pi]}"
    if [[ "$_pa" == "--extra-body" ]]; then
      _pt_extra="${PASSTHROUGH[$((_pi+1))]:-}"; _pi=$((_pi+2)); continue
    fi
    if [[ "$_pa" == --extra-body=* ]]; then
      _pt_extra="${_pa#--extra-body=}"; _pi=$((_pi+1)); continue
    fi
    _pt_rest+=("$_pa"); _pi=$((_pi+1))
  done
  if [[ -n "$_pt_extra" ]]; then
    _pt_merged=""; _pt_rc=0
    _pt_merged="$(python3 - "$THINKING_BUDGET_EXTRA_BODY" "$_pt_extra" <<'PY'
import json, sys
try:
    ours, theirs = json.loads(sys.argv[1]), json.loads(sys.argv[2])
except Exception as exc:
    print("pass-through --extra-body is not valid JSON: %s" % exc)
    sys.exit(3)
if not isinstance(theirs, dict):
    print("pass-through --extra-body must be a JSON object")
    sys.exit(3)
clash = sorted(set(ours) & set(theirs))
if clash:
    print("pass-through --extra-body also sets %s — two sources of truth for the budget" % ", ".join(clash))
    sys.exit(3)
merged = dict(theirs)
merged.update(ours)
print(json.dumps(merged))
PY
)" || _pt_rc=$?
    if [[ "$_pt_rc" != "0" ]]; then
      echo "✗ --thinking-budget: ${_pt_merged}" >&2
      exit 2
    fi
    THINKING_BUDGET_EXTRA_BODY="$_pt_merged"
    PASSTHROUGH=(${_pt_rest[@]+"${_pt_rest[@]}"})
    echo "[quality-test] extra-body: merged your pass-through --extra-body with the thinking-budget fields"
  fi
  CLI_ARGS+=(--extra-body "$THINKING_BUDGET_EXTRA_BODY")
  echo "[quality-test] extra-body: ${THINKING_BUDGET_EXTRA_BODY}"
fi
# `--` pass-through goes LAST so pass-through flags can override wrapper ones
# (argparse-style CLIs let the last occurrence win).
if [[ ${#PASSTHROUGH[@]} -gt 0 ]]; then
  CLI_ARGS+=("${PASSTHROUGH[@]}")
  echo "[quality-test] pass-through (${#PASSTHROUGH[@]} arg(s)): ${PASSTHROUGH[*]}"
fi

# ---- steering: does QEngine apply a vector to this run's requests? ----------
# The server's default, or what this run's own --extra-body asks for. It is recorded with the
# results and stamped on the Quality: line, and no measurement record is written for it.
source "${ROOT_DIR}/scripts/lib/steering-state.sh"
_st_body=""
for ((_si = 0; _si < ${#CLI_ARGS[@]}; _si++)); do
  case "${CLI_ARGS[$_si]}" in
    --extra-body)   _st_body="${CLI_ARGS[$((_si + 1))]:-}" ;;
    --extra-body=*) _st_body="${CLI_ARGS[$_si]#--extra-body=}" ;;
  esac
done
STEERED="$(steering_served "$URL" "$_st_body" "$MODEL")"
if [[ -n "$STEERED" ]]; then
  if [[ "${QUALITY_REFUSE_STEERED:-0}" == "1" ]]; then
    echo "✗ ${STEERED} is steering this server, so its scores can't become a baseline. Relaunch it with STEERING=off." >&2
    exit 2
  fi
  steering_note "[quality-test] " "$STEERED"
  if command grep -q -- "--run-meta" <<<"$(benchlocal-cli run --help 2>&1 || true)"; then
    CLI_ARGS+=(--run-meta "steering=${STEERED}")
  fi
fi

# ---- #1076: engine-restart guard ------------------------------------------
# A fatal EngineCore error kills the engine, Docker restarts it, and the harness
# retries against a booting engine — the run then COMPLETES AND REPORTS A
# PLAUSIBLE SCORE. RestartCount is the only signal that separates "model got it
# wrong" from "engine was dead". Snapshot before, compare after.
source "${ROOT_DIR}/scripts/lib/engine-restart-guard.sh"
_RESTARTS_BEFORE="$(restart_guard_snapshot)"

# Run; capture exit code so we can also try to emit the compact one-liner
benchlocal-cli "${CLI_ARGS[@]}" || RC=$?
RC="${RC:-0}"

restart_guard_check "$_RESTARTS_BEFORE" "${CONTAINER:-}" "run" || _RESTART_RC=$?
if [[ "${_RESTART_RC:-0}" == "1" ]]; then
  # Taint the exit code: a restarted engine makes the score uncomparable, and a
  # warning alone gets scrolled past — which is how three tainted --full scores
  # were published in #1076 before anyone noticed.
  RC=90
fi

# ---- #1270: structural-zero guard — refuse a bare TOTAL when a pack scored 0/N
# The #960 preflight above guards ONE cause of a zeroed pack (endpoint not
# reachable from the sandbox container). @paulp83's #1253 endpoint WAS reachable,
# so that preflight passed correctly and the damage happened anyway: his leg A
# read 102/150 (68%) where the valid subset was 102/130 (78%) — ten points of
# apparent instruct deficit that was one structurally-zeroed pack.
#
# Any cause produces the same misleading arithmetic: unreachable endpoint
# (guarded above), a sandboxed pack whose agent harness failed to initialise,
# Docker dying mid-run, an image pull failure, a sandbox OOM, a pack version
# mismatch. So this check is cause-AGNOSTIC — it fires on the OUTCOME, after the
# results are in, whatever produced it. The 0/N is the trigger; latency is
# printed as corroboration only and never gates the warning.
#
# ⚠️ Deliberately NOT thinking-aware, and #1269 is why. That issue proposed
# treating hermesagent-20 as incompatible with --no-thinking; the saved results
# refute it. Across 150 full 20-scenario hermesagent-20 entries (per-pack
# thinking_enabled, run-level as fallback): thinking OFF n=74, median 11/20,
# range 0-15, 4 runs at 0/20; thinking ON n=76, median 12/20, range 0-16, 6 runs
# at 0/20. Structural zeros occur on BOTH arms and slightly MORE often with
# thinking ON, and paired per model the off arm costs ~1-2 scenarios of 20 — the
# same graceful degradation the other three thinking-default-on packs show. So
# forced thinking-off is NOT a candidate cause, and a guard that pointed at it
# would send triage the wrong way. It is also why no blanket pre-run drop of the
# pack exists: it would discard valid measurements, and benchlocal-cli has no
# pack-exclusion flag anyway (the only wrapper-side spelling is a scenario
# enumeration, which tags the run PARTIAL).
#
# Three of those four thinking-off zeros are ONE incident: three consecutive
# runs, every scenario ~1.5s, reported as 20 x verifier_fail, trace carrying
# agent_exit_code=1 / tool_events=0 / an AIAgent.__init__() keyword mismatch. A
# harness constructor fault wearing the model's label — which is exactly the
# shape this guard exists to catch, and which qualifies the verifier_fail
# caveat below: per row a verifier_fail is the model being wrong, but a WHOLE
# PACK of them can be the harness.
#
# Exit contract of the probe below: 0 = nothing to report, 3 = a pack scored
# 0/N (block printed), anything else = the probe itself broke and said so.
ZERO_GUARD_RC=0
if [[ -f "$JSON_OUT" ]]; then
  python3 - "$JSON_OUT" <<'PYZERO' || ZERO_GUARD_RC=$?
import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

path = sys.argv[1]

try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:
    # Unreadable/truncated results must be LOUD. A silent skip here would make
    # "guard found nothing" indistinguishable from "guard never ran".
    print(
        "[quality-test] WARN: structural-zero guard could not read %s (%s)" % (path, exc),
        file=sys.stderr,
    )
    print(
        "[quality-test]   the TOTAL above has NOT been checked for 0/N packs (#1270).",
        file=sys.stderr,
    )
    sys.exit(0)

# Only SCORED packs count. total == 0 means the pack never ran (sandbox
# unavailable, stubbed metadata gate) — a skip, not a zero score.
scored = [p for p in (data.get("packs") or []) if int(p.get("total") or 0) > 0]
zeroed = [p for p in scored if int(p.get("passed") or 0) == 0]
if not zeroed:
    sys.exit(0)

def fraction(passed, total):
    if not total:
        return "%d / 0" % passed
    return "%d / %d (%d%%)" % (passed, total, round(100.0 * passed / total))


all_passed = sum(int(p.get("passed") or 0) for p in scored)
all_total = sum(int(p.get("total") or 0) for p in scored)
valid = [p for p in scored if int(p.get("passed") or 0) > 0]
valid_passed = sum(int(p.get("passed") or 0) for p in valid)
valid_total = sum(int(p.get("total") or 0) for p in valid)

bar = "=" * 74
print()
print(bar)
print("⚠️  STRUCTURAL-ZERO GUARD (#1270) — a pack scored 0/N, so the bare TOTAL")
print("    printed above is NOT citable.")
print(bar)
for pack in zeroed:
    pid = pack.get("pack_id") or "?"
    total = int(pack.get("total") or 0)
    p50 = (pack.get("latency") or {}).get("p50")
    p50_txt = "p50 %.2fs" % p50 if isinstance(p50, (int, float)) else "p50 n/a"
    print(
        "  %s scored 0/%d (%s, status=%s) — excluded from the TOTAL as a"
        % (pid, total, p50_txt, pack.get("status") or "?")
    )
    print("    suspected structural failure, not as a model score.")
    print("    * cause not determined here — candidates, cheapest first: endpoint not")
    print("      reachable from a container (#960); a sandboxed agent whose harness failed")
    print("      to initialise (returns fast, reports every scenario as verifier_fail);")
    print("      Docker/sandbox health; sandbox image build or pull; sandbox OOM; pack")
    print("      version mismatch. Read the trace before reading the score:")
    print("      benchlocal-cli inspect <json> --pack %s --full" % pid)
    print("    * %s is CORROBORATION only, never the trigger. A p50 far below this" % p50_txt)
    print("      pack's own healthy figure means it failed FAST — returning without")
    print("      attempting — rather than failing hard. Compare against a run that passed.")
print()
if valid_total:
    print("  TOTAL (valid subset)  %s" % fraction(valid_passed, valid_total))
else:
    print("  TOTAL (valid subset)  none — every scored pack returned 0/N; the whole run")
    print("                        is suspect, not just one pack.")
print("  TOTAL (all packs)     %s   <- do not cite" % fraction(all_passed, all_total))
print()
print("  A whole pack at 0/N is a harness/config outcome until proven otherwise.")
print("  Individual verifier_fail rows are the MODEL being wrong and DO keep counting")
print("  toward both figures — this guard fires only on a whole pack scoring zero.")
print("  But a whole pack OF verifier_fail rows can itself be a harness fault: a")
print("  sandboxed agent that dies in its constructor reports exactly that shape.")
print(bar)
sys.exit(3)
PYZERO
fi
STRUCTURAL_ZERO=0
case "$ZERO_GUARD_RC" in
  0) ;;
  3) STRUCTURAL_ZERO=1 ;;
  *)
    echo "[quality-test] WARN: the structural-zero guard (#1270) exited ${ZERO_GUARD_RC} — the" >&2
    echo "               TOTAL above has NOT been checked for 0/N packs." >&2
    ;;
esac

# ---- emit compact one-liner suitable for compose Quality: schema field -------

if [[ -f "$JSON_OUT" ]]; then
  echo
  echo "=========================================================================="
  echo "Quality: line for compose schema field (paste into compose YAML header):"
  echo "=========================================================================="

  # #1579: the emitter lives in scripts/lib/quality_line.py so its sampler stamp
  # is testable from fixture JSONs. CLI_ARGS rides along for the two sampler
  # flags benchlocal does not record in the results JSON.
  # The server budget goes in as arguments for THIS run, never through the
  # environment, so a stale export cannot stamp a budget the run never had.
  _ql_opts=()
  if [[ -n "$SERVER_THINKING_BUDGET" ]]; then
    _ql_opts+=(--server-budget "$SERVER_THINKING_BUDGET")
    if [[ -n "$SERVER_THINKING_EFFORT" ]]; then _ql_opts+=(--server-effort "$SERVER_THINKING_EFFORT"); fi
  fi
  if [[ -n "$STEERED" ]]; then _ql_opts+=(--steering "$STEERED"); fi
  python3 "${ROOT_DIR}/scripts/lib/quality_line.py" ${_ql_opts[@]+"${_ql_opts[@]}"} "$JSON_OUT" "${PACK:-$MODE}" "${CLI_ARGS[@]}"
fi

# ---- Results Card v2 pointer (#987/#981/#983E) --------------------------------
# The card carries per-pack versions, latency and variance that the one-liner
# deliberately compresses away. Point at wherever it landed so it is actually
# read instead of scrolled past.
if [[ -n "$REPORT" && -f "$JSON_OUT" ]]; then
  if [[ -n "$REPORT_OUT" ]]; then
    if [[ -f "$REPORT_OUT" ]]; then
      echo "[quality-test] Results Card v2 → ${REPORT_OUT}"
    else
      echo "[quality-test] WARN: --report-out ${REPORT_OUT} was not written (benchlocal-cli exit ${RC})" >&2
    fi
  else
    echo "[quality-test] Results Card v2 printed above (--report md). Re-run with --report-out PATH to save it."
  fi
fi

# ---- pointer: where to read failure reasons --------------------------------
if [[ -f "$JSON_OUT" ]]; then
  echo
  echo "Failure reasons: see the 'Failure breakdown:' above (failure_mode + detail per failed scenario)."
  echo "Dig deeper — full trace / older run / filter / diff:"
  echo "  benchlocal-cli inspect ${JSON_OUT} --failed                 # all failures + reason"
  echo "  benchlocal-cli inspect ${JSON_OUT} --scenario <ID> --full   # full prompt/response/verifier trace"
  echo "  benchlocal-cli inspect ${JSON_OUT} --mode timeout           # filter by failure type"
fi

# --- emit the per-rig #249 quality record (c3's per-rig "8pk" column reads
# results/measurement-records/*.jsonl). QUALITY_RECORD=0 skips. Emits whatever
# total the run produced (P/T — /150 on --full, /75 on --medium, etc.); a later
# quality run's score supersedes in c3 (append-only history kept). resolve-serving
# maps the served container -> slug; unmatched/bare-metal runs skip cleanly. This
# writes a quality-ONLY record (no TPS) that MERGES with the bench TPS record.
# Same defect, a different consumer: the record's 8pk field IS a bare TOTAL
# (c3 renders it verbatim), so a run that tripped the structural-zero guard has
# no citable figure to publish. Skip it and say so — the skip and this notice
# are the same branch.
if [[ "$STRUCTURAL_ZERO" == "1" && "${QUALITY_RECORD:-1}" == "1" && -f "${JSON_OUT:-}" ]]; then
  echo "[quality-test] per-rig quality record NOT written: a pack scored 0/N, so this run has no citable TOTAL (#1270)."
fi
if [[ "$STRUCTURAL_ZERO" != "1" && -z "$STEERED" && "${QUALITY_RECORD:-1}" == "1" && -f "${JSON_OUT:-}" ]] && command -v python3 >/dev/null 2>&1; then
  _qt_score="$(python3 - "$JSON_OUT" <<'PYQ' 2>/dev/null
import json, sys
try:
    q = json.load(open(sys.argv[1]))
    p = sum(int(x.get("passed") or 0) for x in q.get("packs") or [])
    t = sum(int(x.get("total") or 0) for x in q.get("packs") or [])
    print(f"{p}/{t}" if t else "")
except Exception:
    print("")
PYQ
)"
  if [[ -n "${_qt_score}" ]]; then
    if [[ "${ENABLE_THINKING:-0}" == "1" ]]; then
      _qt_flag=(--quality-8pk-think-on "${_qt_score}")
    else
      _qt_flag=(--quality-8pk "${_qt_score}")
    fi
    python3 "${ROOT_DIR}/scripts/lib/profiles/measurement_record.py" \
      --resolve-serving --serving-url "$URL" --bench-output /dev/null --result-class quality-only \
      "${_qt_flag[@]}" >/dev/null 2>&1 || true
  fi
fi

echo
exit "$RC"
