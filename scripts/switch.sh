#!/usr/bin/env bash
#
# Switch between club-3090 compose variants.
#
# Brings down whatever's currently running, brings up the new variant,
# and (optionally) waits for the server to report ready on /v1/models.
# Stateless — re-run any time you want a different config.
#
# Usage:
#   bash scripts/switch.sh <variant>            # switch + tail until ready
#   bash scripts/switch.sh <variant> --no-wait  # switch and return immediately
#   bash scripts/switch.sh --force <variant>    # skip hardware/free-VRAM preflight
#   bash scripts/switch.sh <variant>            # OWUI picker is synced automatically once ready (no-op if OWUI down)
#   bash scripts/switch.sh --no-owui <variant>  # ...unless you opt out
#   bash scripts/switch.sh --list               # actionable variants on THIS machine (deprecated hidden) + defaults
#   bash scripts/switch.sh --list --all         # every variant — all GPU counts + deprecated
#   bash scripts/switch.sh --list-all           # alias for --list --all
#   bash scripts/switch.sh --local              # only models YOU registered (local layer)
#   bash scripts/switch.sh --defaults           # just the per-model defaults view
#   bash scripts/switch.sh --down               # just bring down whatever's up
#   bash scripts/switch.sh --set-default <slug>  # pin <slug> as YOUR default for its model (saved in club3090.env)
#   bash scripts/switch.sh --clear-default <model>  # remove your pinned default for <model>
#   bash scripts/switch.sh --set <slug> KEY=VALUE...  # save launch settings for ONE slug (slugs.json), e.g.
#                                                # --set sgl/qwen38-27b-dual-fast KV_OFFLOAD_GB=64 REASONING_EFFORT=medium
#   bash scripts/switch.sh --unset <slug> KEY...  # remove launch settings saved for <slug>
#   bash scripts/switch.sh --explain <slug>      # one slug's full story: registry row + engine/model/hardware/drafter facts + kv-calc fit verdict + measured BENCHMARKS row + its launch settings and their sources
#   bash scripts/switch.sh --explain <slug> --json  # same, as a structured JSON object
#
# Launch settings (#1465) are the catalogued knobs in scripts/lib/profiles/launch-knobs.json
# (KV_OFFLOAD_GB, KV_OFFLOAD_DISK, KV_OFFLOAD_DISK_GB, ENABLE_THINKING, REASONING_EFFORT, SPEC_N).
# For each knob the slug's compose reads, the value comes from the first of:
#   your shell (exported for this launch) > this slug (--set) > the model's thinking pin
#   (ENABLE_THINKING only) > your global settings (club3090.env > secrets.env > repo .env)
#   > the compose's own default.
# A bad value, an unmet dependency (KV_OFFLOAD_DISK=1 without KV_OFFLOAD_GB) or a RAM tier
# the host can't hold is refused BEFORE the running slug is taken down. Settings apply at
# the next launch; `--explain <slug>` shows each value and where it comes from.
#
# `<…>/default` tokens auto-resolve to a concrete slug (design §13.1):
#   <engine>/default        e.g. vllm/default — the maintainer's recommended
#                           config for that engine on the detected topology.
#   <engine>/<topo>/default e.g. vllm/dual/default — force the topology.
#   <model>/default         e.g. qwen3.6-27b/default — YOUR preferred config:
#                           your saved pin (--set-default) if set, else the curated pick
#                           (ENGINE_PREFERENCE walk) for the detected topology.
#
# Variant names are derived from the compose registry (the single source of
# truth); `bash scripts/switch.sh --list` is authoritative. A representative
# subset (engine/file, file is the docker-compose.<file>.yml stem):
#
#   Single-card (⭐ default = beellama/dflash):
#     beellama/dflash         102K + DFlash spec-dec — single-card DEFAULT (code-fast ~100 TPS)
#     vllm/minimal            32K + fp8, stable v0.22.0 — the supported vLLM single-card path
#                             (`vllm/default` resolves here)
#     (the Genesis/nightly single-card vLLM composes — vllm/default · long-text · long-vision ·
#      long-text-no-mtp · bounded-thinking · tools-text — were DEPRECATED 2026-05-31, hidden
#      from --list; see `switch.sh --list --all`. llama.cpp + ik_llama single-card below.)
#
#   Dual-card vLLM (TP=2):
#     vllm/dual             262K + fp8 + 2 streams + vision (Qwen dual default)
#     vllm/dual4            262K + fp8 + 4 streams + vision (4× 3090 PCIe baseline)
#     vllm/dual4-dflash     262K + FP16 + DFlash N=5 + 2 streams + vision (4× 3090 code)
#     (NVLink is auto-detected at boot by every dual compose — no separate
#      nvlink-* variant. Force it with NVLINK_MODE=force_on if auto-detect misses.)
#     vllm/gemma-31b-dual       Gemma-4-31B dual default — ~224K + bf16 KV + vision, stock v0.24.0 (overlay-free) ⭐
#       (the v0.22.0 gemma-int8-mtp / gemma-bf16-mtp / qat-w4a16 duals are DEPRECATED — see --list --all)
#     (other Qwen dual variants — dflash / tq3 / bf16 / int8 — were deprecated
#      2026-05-31; see `switch.sh --list --all`.)
#
#   Single-card llama.cpp:
#     llamacpp/default      alias for llamacpp/mtp (Q4_K_M MTP, no vision)
#     llamacpp/mtp          Q4_K_M MTP + 200K (max-safe @ -ub 512; 131K @ -ub 1024 faster prefill) + q4_0 KV (fast ~60 TPS code; no vision; cliff-immune)
#     llamacpp/bounded-thinking Q4_K_M MTP + 200K + reasoning on + per-request GBNF grammar
#     llamacpp/mtp-vision   Q4_K_M MTP + 150K @ 1M-px + q4_0 KV + mmproj (multimodal; 4M-px = override, lower ctx)
#   Single-card ik_llama (IQ4_KS — ~0.5-0.8 GB leaner; best for VRAM-tight / WSL):
#     ik-llama/iq4ks-mtp         IQ4_KS MTP + 200K + q4_0 KV (own image: ikawrakow/ik-llama-cpp)
#     ik-llama/iq4ks-mtp-vision  IQ4_KS MTP + 160K @ 1M-px + q4_0 KV + mmproj (multimodal; 4M-px = override, lower ctx)
#
# Env overrides (rarely needed):
#   COMPOSE_BIN     Default: "docker compose" (set to e.g. "podman compose" if needed)
#   CLUB3090_GPU    GPU index override, e.g. "1" on a hetero rig. Pins the card (by UUID)
#                   on every single-card slug, --force included. A dual/multi slug takes
#                   one index per card ("1,2"); a single index is ignored there
#   FORCE           Set to 1 to skip hardware/free-VRAM preflight
#   READY_URL       Default: http://localhost:8020/v1/models
#   READY_TIMEOUT   Default: 600 (seconds — longer for cold cudagraph capture)
#   READY_PROBE     Default: 1. After /v1/models answers, send ONE max_tokens=1
#                 completion and require it to succeed before declaring ready
#                 (#1100) — proves the engine can GENERATE, not just that its
#                 port is bound, and warms the moe-cache expert pool (allocated
#                 on first inference). Set 0 to skip.
#   READY_PROBE_TIMEOUT  Default: 90 (seconds) — hard cap on that one probe.
#   CLUB3090_THINKING_<MODEL>  saved pin (on|off|inherit) → ENABLE_THINKING=true|false
#                 at launch, on the slugs of that model whose compose reads it (#1014
#                 follow-up; set it from the serve-confirm [T]). An ENABLE_THINKING exported
#                 in the shell or saved for the slug wins over the pin; the pin wins over a
#                 global ENABLE_THINKING.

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

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_BIN="${COMPOSE_BIN:-docker compose}"
READY_TIMEOUT="${READY_TIMEOUT:-600}"
LAUNCH_PROFILE="${LAUNCH_PROFILE:-${ROOT_DIR}/scripts/lib/profiles/launch_compat.py}"

# Load settings so PORT / MODEL_DIR / etc. flow through to docker compose AND to
# the ready-URL probe below — through the ONE loader (club-3090#1466): your
# club-3090 config (~/.config/club-3090/club3090.env + secrets.env), then the repo
# .env as a fallback. A variable already set in the shell wins, values are taken
# literally, CRLF and `export ` are tolerated.
# shellcheck source=lib/club-config.sh
source "${ROOT_DIR}/scripts/lib/club-config.sh"
club_config_load "${ROOT_DIR}"
# shellcheck source=lib/engine-cache.sh
source "${ROOT_DIR}/scripts/lib/engine-cache.sh"
# shellcheck source=lib/slug-label.sh
source "${ROOT_DIR}/scripts/lib/slug-label.sh"
# #632 — surface a user ik-llama image pin (that image is NOT profile-injected, so
# a .env/shell pin is the only override path; echo it so a wrong-image boot is
# never silent). Fires only when actually set. LLAMACPP_IMAGE is injected from
# llama-cpp-local's profile since 2026-10-13, so the pin arm below reports it.
[[ -n "${IK_LLAMA_IMAGE:-}" ]] && echo "[switch] ik-llama image pinned: ${IK_LLAMA_IMAGE}"

# Surface the resolved MODEL_DIR + its source so the precedence is unambiguous
# (the exact confusion fixed in 9a27de83 / #187). Unset → the compose's built-in
# default applies; preflight_compose_deps notes that case.
#
# Routing: normally stdout (unchanged). But on the new `--explain … --json`
# emit path, the notice goes to stderr instead so the stdout stream stays clean
# machine-parseable JSON. This is additive — every pre-existing invocation
# (none of which is `--explain --json`) keeps stdout byte-identical. The guard
# requires BOTH tokens so a bare (still-erroring) `--json` is untouched.
if [[ -n "${MODEL_DIR:-}" ]]; then
  _switch_json_emit=0 _switch_saw_explain=0 _switch_saw_json=0
  for _switch_arg in "$@"; do
    [[ "$_switch_arg" == "--explain" ]] && _switch_saw_explain=1
    [[ "$_switch_arg" == "--json" ]] && _switch_saw_json=1
  done
  [[ "$_switch_saw_explain" -eq 1 && "$_switch_saw_json" -eq 1 ]] && _switch_json_emit=1
  if [[ "$_switch_json_emit" -eq 1 ]]; then
    echo "[switch] MODEL_DIR=${MODEL_DIR}" >&2
  else
    echo "[switch] MODEL_DIR=${MODEL_DIR}"
  fi
  unset _switch_json_emit _switch_saw_explain _switch_saw_json _switch_arg
fi

# Variant tables are DERIVED from the single source of truth
# (scripts/lib/profiles/compose_registry.py COMPOSE_REGISTRY).
declare -A VARIANT_DEFAULT_PORT=()
declare -A VARIANTS=()
declare -A VARIANT_STATUS=()
declare -A VARIANT_STATUS_NOTE=()
declare -A VARIANT_CONTAINER=()
# shellcheck source=lib/registry-emit.sh
source "${ROOT_DIR}/scripts/lib/registry-emit.sh"
derive_switch_variant_tables "${ROOT_DIR}"
# shellcheck source=lib/engine-kind.sh
source "${ROOT_DIR}/scripts/lib/engine-kind.sh"
# shellcheck source=lib/compose-meta.sh
source "${ROOT_DIR}/scripts/lib/compose-meta.sh"

# Detected GPUs as an idx|name|mem_mib|sm;... spec (the launch_compat format).
# Empty when detection fails -> the #246 arch-aware env simply stays off.
switch_gpu_profile_spec() {
  local lines idx name mem sm parts=()
  lines="$(compose_hw_detect_gpus 2>/dev/null || true)"
  [[ -n "$lines" ]] || { printf ''; return 0; }
  while IFS=$'\t' read -r idx name mem sm; do
    [[ -z "$idx" ]] && continue
    parts+=("${idx}|${name}|${mem}|${sm}")
  done <<< "$lines"
  (IFS=';'; printf '%s' "${parts[*]}")
}

# Teardown is registry-derived from VARIANT_CONTAINER (see down_running()). This
# replaced a fixed `^(vllm-|llama-cpp-)` regex that missed beellama-/ik-llama-/
# sglang- containers and leaked their VRAM across switches (#281).


PRIMARY_MODEL="${PRIMARY_MODEL:-qwen3.6-27b}"

# apply_club3090_gpu_pin <slug> — CLUB3090_GPU pins a slug to host GPUs: one index for a
# single-card slug, one per card for a dual/multi slug (CLUB3090_GPU=1,2; #1939).
# It used to be read only inside preflight_compose_hardware, which runs for vLLM slugs only,
# returns early on a compose without Requires-* metadata, and is skipped under --force. So the
# advertised override did nothing on every 🧪 slug (they need --force) and every non-vLLM
# single-card slug, which then landed on GPU 0. Applied here, once, before anything reads the
# GPU selection: the index is resolved to a UUID and exported as CUDA_/NVIDIA_VISIBLE_DEVICES,
# the same thing launch.sh --gpus does (#610).
apply_club3090_gpu_pin() {
  local v="$1" eng dir file topo
  [[ -n "${CLUB3090_GPU:-}" ]] || return 0
  [[ -n "${VARIANTS[$v]:-}" ]] || return 0   # unknown slug: check_variant reports it
  IFS='|' read -r eng dir file <<< "${VARIANTS[$v]}"
  topo="${file%%/*}"
  case "$topo" in
    dual|multi*)
      # A multi-card slug takes one index per card (c3's Catalog Start names its cards
      # this way next to running pods, #1939). One index is a single-card pin, maybe a
      # saved one, so it's ignored here as before; any other list is a mistake.
      local need=2 idx
      [[ "$topo" == multi* ]] && need="${topo#multi}"
      case "$CLUB3090_GPU" in
        *,*) ;;
        *)
          echo "[switch] CLUB3090_GPU=${CLUB3090_GPU} ignored: ${v} is a ${topo}-card slug. Give it ${need} indices (CLUB3090_GPU=$(seq -s, 0 $((need - 1)))), or pick cards with: bash scripts/launch.sh --variant ${v} --gpus <a,b>" >&2
          return 0 ;;
      esac
      local -a _pin_idx=()
      local -A _pin_seen=()
      IFS=',' read -ra _pin_idx <<< "$CLUB3090_GPU"
      for idx in "${_pin_idx[@]}"; do
        if [[ ! "$idx" =~ ^[0-9]+$ || -n "${_pin_seen[$idx]:-}" ]]; then _pin_idx=(); break; fi
        _pin_seen[$idx]=1
      done
      if [[ "${#_pin_idx[@]}" -ne "$need" ]]; then
        echo "[switch] ERROR: CLUB3090_GPU='${CLUB3090_GPU}' must be ${need} different GPU indices for ${v}, a ${topo}-card slug, e.g. $(seq -s, 0 $((need - 1)))" >&2
        exit 1
      fi ;;
    *)
      case "$CLUB3090_GPU" in
        ""|*[!0-9]*)
          echo "[switch] ERROR: CLUB3090_GPU='${CLUB3090_GPU}' must be one GPU index as nvidia-smi numbers them, e.g. 1" >&2
          exit 1 ;;
      esac ;;
  esac
  # shellcheck source=lib/gpu-select.sh
  source "${ROOT_DIR}/scripts/lib/gpu-select.sh"
  gpu_select_export "$CLUB3090_GPU" "switch"
  echo "[switch] CLUB3090_GPU=${CLUB3090_GPU}: ${v} pinned to ${CUDA_VISIBLE_DEVICES}" >&2
}

switch_topology_from_gpus() {
  local selector="${NVIDIA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" count=0
  if [[ -n "$selector" && "$selector" != "all" && "$selector" != "void" ]]; then
    IFS=',' read -ra _switch_gpu_tokens <<< "$selector"
    local token
    for token in "${_switch_gpu_tokens[@]}"; do
      token="${token//[[:space:]]/}"
      [[ -n "$token" ]] && count=$((count + 1))
    done
  elif command -v nvidia-smi >/dev/null 2>&1; then
    count="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | sed '/^$/d' | wc -l | tr -d ' ')"
  else
    count=1
  fi
  case "$count" in
    0|1) printf 'single' ;;
    2) printf 'dual' ;;
    4) printf 'multi4' ;;
    *) printf 'multi%s' "$count" ;;
  esac
}

resolve_default_variant() {
  # Resolves a `<…>/default` token to a concrete slug. Three forms (design
  # §13.1):
  #   <engine>/<topology>/default  → engine-recommendation, explicit topology
  #   <X>/default                  → dispatch on X: engine name → engine
  #                                   recommendation; model-id → the user's
  #                                   model default (saved pin ‖ curated walk)
  #   anything else                → passthrough (already a concrete slug)
  local variant="$1" engine topology target
  if [[ "$variant" =~ ^([^/]+)/(single|dual|multi[0-9]+)/default$ ]]; then
    engine="${BASH_REMATCH[1]}"
    topology="${BASH_REMATCH[2]}"
    if ! target="$(registry_default_target "$ROOT_DIR" "$PRIMARY_MODEL" "$engine" "$topology")"; then
      echo "ERROR: cannot resolve default variant '${variant}' for primary model ${PRIMARY_MODEL}." >&2
      exit 1
    fi
    printf '%s' "$target"
    return 0
  elif [[ "$variant" =~ ^([^/]+)/default$ ]]; then
    topology="$(switch_topology_from_gpus)"
    if ! target="$(x_default_dispatch "$ROOT_DIR" "$variant" "$topology" "$PRIMARY_MODEL" "$(primary_sm_from_gpu_spec "$(switch_gpu_profile_spec 2>/dev/null || true)")")"; then
      echo "ERROR: cannot resolve default variant '${variant}'." >&2
      exit 1
    fi
    printf '%s' "$target"
    return 0
  fi
  printf '%s' "$variant"
}

usage() {
  sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

# --- PR-B: user-pinnable model defaults ---------------------------------------
# Pins are saved through the ONE writer (club_config_set, club-3090#1466) in your
# club-3090 settings — club3090.env in $(club_config_dir), which every checkout
# reads — not in this checkout's .env any more. A pin still sitting in the repo .env
# is read (it is the lowest-precedence file), and --clear-default removes it from
# there too, so a cleared pin can't come back from an old copy.

# Derive (model, pin-key) from a slug, or fail with a message. Echoes
# "<model>\t<pin-key>".
slug_model_and_pinkey() {
  local slug="$1" out
  if ! out="$(python3 - "$ROOT_DIR" "$slug" <<'PY_SLUGINFO'
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import model_of_slug, model_default_pin_key  # noqa: E402
slug = sys.argv[2]
model = model_of_slug(slug)
if not model:
    print(f"unknown slug {slug!r} — run: scripts/switch.sh --list", file=sys.stderr)
    raise SystemExit(1)
print(f"{model}\t{model_default_pin_key(model)}")
PY_SLUGINFO
)"; then
    return 1
  fi
  printf '%s' "$out"
}

# switch_saved_source KEY → the settings FILE holding KEY (club3090.env, secrets.env or
# repo .env), ignoring the environment; empty when no file does. club_config_load
# exported every saved value at startup, so the environment alone can't tell.
# (awk reads to the end rather than `exit`: an early exit can SIGPIPE the writer,
# which pipefail + set -e would turn into a silent exit.)
switch_saved_source() {
  ( unset "$1"; club_config_resolve "$ROOT_DIR" ) | awk -F'\t' -v k="$1" '$1 == k && !n++ { print $2 }'
}

# switch_setting_source KEY → where the value switch.sh sees for KEY comes from: the
# settings file that holds that same value, else "your environment" (exported in the
# shell, which beats every file).
switch_setting_source() {
  local key="$1" line rest
  line="$( (unset "$key"; club_config_resolve "$ROOT_DIR") | awk -F'\t' -v k="$key" '$1 == k && !n++ { print }')"
  rest="${line#*$'\t'}"
  if [[ -n "$line" && "${rest#*$'\t'}" == "${!key-}" ]]; then
    printf '%s' "${rest%%$'\t'*}"
  else
    printf 'your environment'
  fi
}

set_default() {
  local slug="$1" info model key out
  if [[ -z "${VARIANTS[$slug]:-}" ]]; then
    echo "[switch] ERROR: '${slug}' is not a known variant — can't pin it." >&2
    echo "[switch]        Run: bash scripts/switch.sh --list" >&2
    exit 1
  fi
  if ! info="$(slug_model_and_pinkey "$slug")"; then
    exit 1
  fi
  IFS=$'\t' read -r model key <<< "$info"
  # The writer says where it saved ("[config] saved KEY to …/club3090.env"); on failure its
  # last line says why (a refused value, or an unwritable settings dir).
  if ! out="$(club_config_set "${key}=${slug}" 2>&1)"; then
    echo "[switch] ERROR: your default for ${model} was NOT pinned: $(printf '%s\n' "$out" | tail -n 1)" >&2
    exit 1
  fi
  printf '%s\n' "$out"
  echo "[switch] pinned '${slug}' as your default for ${model} (${key} in club3090.env)."
  echo "[switch] bare 'launch.sh' / '${model%%/*}…' resolves there now; clear it with:"
  echo "[switch]   bash scripts/switch.sh --clear-default ${model}"
  exit 0
}

clear_default() {
  local model="$1" key left out
  key="$(python3 - "$ROOT_DIR" "$model" <<'PY_CLEARKEY'
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import model_default_pin_key  # noqa: E402
print(model_default_pin_key(sys.argv[2]))
PY_CLEARKEY
)"
  if [[ -z "$(switch_saved_source "$key")" ]]; then
    echo "[switch] no pinned default saved for ${model} (${key} is in neither $(club_config_dir)/club3090.env nor the repo .env) — nothing to clear."
    if [[ -n "${!key:-}" ]]; then
      echo "[switch] note: ${key}=${!key} is set in your environment, which no saved setting overrides — unset it there."
    fi
    exit 0
  fi
  # --root also removes it from this checkout's legacy .env; the writer says from where.
  if ! out="$(club_config_unset --root "$ROOT_DIR" "$key" 2>&1)"; then
    echo "[switch] ERROR: your pinned default for ${model} was NOT cleared: $(printf '%s\n' "$out" | tail -n 1)" >&2
    exit 1
  fi
  printf '%s\n' "$out"
  left="$(switch_saved_source "$key")"
  if [[ -n "$left" ]]; then
    echo "[switch] ERROR: ${key} is still set in ${left} — remove it there." >&2
    exit 1
  fi
  echo "[switch] cleared your pinned default for ${model}."
  exit 0
}

# --- #1465: launch settings — per-slug store + the layered resolver ----------
#
# The resolver is scripts/lib/launch_settings.py (the per-slug store is
# scripts/lib/slug_settings.py): for each catalogued knob a slug's compose reads it
# decides the effective value and its source — shell > this slug > model pin >
# club3090.env > secrets.env > repo .env > compose default. This file only calls it:
#   check_variant  → `check`   (refusals BEFORE the running slug is torn down)
#   up_variant     → `exports` (the values are exported right before compose up)
#   --explain      → `explain` · --set / --unset → `set` / `unset`
# "Shell" means a key the settings loader did NOT export: club_config_load (top of this
# script) records every key it exported in CLUB3090_CONFIG_SOURCE, passed as --loaded.
# The per-model thinking pin (CLUB3090_THINKING_<MODEL>, #1014 follow-up) is one of the
# layers: on → ENABLE_THINKING=true, off → false, inherit adds nothing.
LAUNCH_SETTINGS_PY="${ROOT_DIR}/scripts/lib/launch_settings.py"

_launch_settings() {  # <subcommand> [args…]
  local cmd="$1" k
  shift
  local -a loaded=()
  if declare -p CLUB3090_CONFIG_SOURCE >/dev/null 2>&1; then
    for k in "${!CLUB3090_CONFIG_SOURCE[@]}"; do
      loaded+=(--loaded "${k}=${CLUB3090_CONFIG_SOURCE[$k]}")
    done
  fi
  python3 "$LAUNCH_SETTINGS_PY" "$cmd" --root "$ROOT_DIR" --prefix "[switch]" "${loaded[@]}" "$@"
}

# Export the slug's resolved launch settings for `compose up`: every value from this
# slug, the model pin or a settings file (overriding a global value the loader already
# exported); a shell value is only logged — it is already in the environment and wins.
apply_launch_settings() {
  local v="$1" rec key val line
  rec="$(mktemp)"
  if ! _launch_settings exports --slug "$v" > "$rec"; then
    rm -f "$rec"
    echo "[switch] ERROR: could not resolve the launch settings for ${v}." >&2
    exit 1
  fi
  while IFS= read -r -d '' key && IFS= read -r -d '' val && IFS= read -r -d '' line; do
    [[ -n "$key" ]] && export "${key}=${val}"
    echo "[switch] ${line}"
  done < "$rec"
  rm -f "$rec"
}

# #2059 — TEMP/TEMPERATURE are the sampler-temperature knobs, and composes
# interpolate them straight from this process's environment. A caller that
# exports TEMP as a path (AI-agent runtimes export TEMP/TMP/TMPDIR to scratch
# directories) used to reach vLLM as temperature=/path and crash-loop the
# container before the first token. Drop non-numeric values before compose up,
# with a one-line warning naming the variable and what it held; numeric values
# keep working as knobs either way.
guard_sampler_env() {
  local var value
  for var in TEMP TEMPERATURE; do
    value="${!var:-}"
    if [[ -n "$value" ]] && ! [[ "$value" =~ ^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
      echo "[switch] [sampler-env] ${var}='${value}' is not a number — dropping it for this launch. A numeric ${var} still sets sampler temperature; unset it to silence this. (#2059)" >&2
      unset "$var"
    fi
  done
}

# --set <slug> KEY=VALUE… / --unset <slug> KEY… are terminal: every word after the
# slug is a setting, so a flag there is a mistake, not an option.
_slug_settings_args_ok() {  # <flag> <slug> <args…>
  local flag="$1" slug="$2" a
  shift 2
  [[ $# -gt 0 ]] || { echo "ERROR: ${flag} ${slug} needs at least one $([[ "$flag" == --set ]] && echo KEY=VALUE || echo KEY)." >&2; exit 1; }
  for a in "$@"; do
    [[ "$a" != -* ]] || { echo "ERROR: ${flag} takes only $([[ "$flag" == --set ]] && echo KEY=VALUE || echo KEY) after the slug; got '${a}'." >&2; exit 1; }
  done
}

set_slug_settings() {  # <slug> KEY=VALUE…
  _slug_settings_args_ok --set "$@"
  local slug="$1"
  shift
  _launch_settings set --slug "$slug" "$@" || exit $?
  exit 0
}

unset_slug_settings() {  # <slug> KEY…
  _slug_settings_args_ok --unset "$@"
  local slug="$1"
  shift
  _launch_settings unset --slug "$slug" "$@" || exit $?
  exit 0
}


# Map a registry status word to the marker shown in --list and to launch
# gating. `production` → unmarked; `caveats` → "(caveats)"; the (NA) set
# (experimental/preview/upstream-gated/deprecated) → "(NA: <word>)".
status_marker() {
  case "$1" in
    production|"") printf '' ;;
    caveats)       printf '(caveats)' ;;
    *)             printf '(NA: %s)' "$1" ;;
  esac
}

# Map a topology word (as `switch_topology_from_gpus` emits it, or as a
# compose file's first path segment carries it) to a numeric rank, so we can
# compare "can this machine run that slug?". single=1, dual=2, multi*=3+.
# Unknown → 9 (sorts last; never filtered out by accident). Echoes the rank.
topology_rank() {
  case "$1" in
    single)  printf '1' ;;
    dual)    printf '2' ;;
    multi*)  printf '3' ;;
    *)       printf '9' ;;
  esac
}

# Is GPU detection RELIABLE for the hardware filter? True iff we have a
# concrete signal: an explicit selector (CUDA/NVIDIA_VISIBLE_DEVICES naming
# specific GPUs) OR nvidia-smi present AND reporting ≥1 GPU. Without either we
# can't trust the count — switch_topology_from_gpus falls back to "single" in
# that case, but for the --list filter we must FAIL OPEN (show all) rather than
# hide dual/multi based on a guess. Returns 0 (reliable) / 1 (unknown).
list_gpu_detect_reliable() {
  local selector="${NVIDIA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}"
  if [[ -n "$selector" && "$selector" != "all" && "$selector" != "void" ]]; then
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | sed '/^$/d' | wc -l | tr -d ' ')"
    [[ "${n:-0}" -ge 1 ]] && return 0
  fi
  return 1
}

# Human GPU-count label for a detected topology word, for the filter note
# (e.g. "single" → "1", "dual" → "2", "multi4" → "4", "multi6" → "6").
topology_gpu_label() {
  case "$1" in
    single)  printf '1' ;;
    dual)    printf '2' ;;
    multi*)  printf '%s' "${1#multi}" ;;
    *)       printf '?' ;;
  esac
}

# Smallest card a slug would run on here, in GB, rounded the way launch.sh's
# picker rounds (compose_hw_vram_gb). Reads the cards the topology filter counts:
# the NVIDIA/CUDA_VISIBLE_DEVICES indices when one is set, else every card.
# Prints 0 when that can't be known (no readable card, or a selector of GPU
# UUIDs), which switches the card-size filter off: --list fails open rather than
# hide slugs on a guess.
list_min_card_vram_gb() {
  local selector="${NVIDIA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" lines tok idx _name mib _sm gb min=0
  local -A want=()
  if [[ -n "$selector" && "$selector" != "all" && "$selector" != "void" ]]; then
    IFS=',' read -ra _list_vram_tokens <<< "$selector"
    for tok in "${_list_vram_tokens[@]}"; do
      tok="${tok//[[:space:]]/}"
      [[ -n "$tok" ]] || continue
      if [[ ! "$tok" =~ ^[0-9]+$ ]]; then printf '0'; return 0; fi
      want["$tok"]=1
    done
  fi
  lines="$(compose_hw_detect_gpus 2>/dev/null)" || { printf '0'; return 0; }
  while IFS=$'\t' read -r idx _name mib _sm; do
    [[ "$mib" =~ ^[0-9]+$ ]] || continue
    if [[ "${#want[@]}" -gt 0 && -z "${want[$idx]:-}" ]]; then continue; fi
    gb="$(compose_hw_vram_gb "$mib")"
    if [[ "$min" -eq 0 || "$gb" -lt "$min" ]]; then min="$gb"; fi
  done <<< "$lines"
  printf '%s' "$min"
}

# `Requires-min-vram-gb` of every listed compose, keyed by absolute path, read in
# ONE grep pass: the first matching header line per file, the key matched the way
# compose_meta_get normalises it (any case, '-', '_' or ' '). compose_meta_get per
# file walks each header line by line, ~12 ms on the long CPU-offload headers.
declare -A LIST_COMPOSE_MIN_VRAM=()
list_load_compose_min_vram() {
  local -a files=()
  local v e d f p line rest
  for v in "${!VARIANTS[@]}"; do
    IFS='|' read -r e d f <<< "${VARIANTS[$v]}"
    p="${ROOT_DIR}/${d}/${f}"
    [[ -f "$p" ]] && files+=("$p")
  done
  [[ "${#files[@]}" -gt 0 ]] || return 0
  while IFS= read -r line; do
    p="${line%%:#*}"
    rest="${line#"$p":}"
    rest="${rest,,}"
    if [[ "$rest" =~ ^#[[:space:]]*requires[-_\ ]min[-_\ ]vram[-_\ ]gb[[:space:]]*:[[:space:]]*([0-9]+) ]]; then
      LIST_COMPOSE_MIN_VRAM["$p"]="${BASH_REMATCH[1]}"
    fi
  done < <(command grep -H -m1 -i -E '^#[[:space:]]*requires[-_ ]min[-_ ]vram[-_ ]gb[[:space:]]*:' "${files[@]}" 2>/dev/null)
  return 0
}

list_variants() {
  # Grouped by model · topology so each slug's binding is visible at a glance.
  # VARIANTS stores "<engine>|<dir>|<file>" where
  #   dir  = models/<model>/<engine>/compose      → model is dir field 2
  #   file = <topology>/<quant>/<serving>.yml      → topology/quant/serving
  # (the registry emitter splits compose_path on "/compose/", so dir stops at
  #  /compose and the topology+quant live in file). Engine is the slug prefix.
  # The trailing column is the health marker derived from the registry status.
  #
  # Hardware filter (PR-C): a dual/multi slug can't run on a 1-GPU box, so by
  # default we hide slugs whose topology rank exceeds what this machine can run
  # (detected via switch_topology_from_gpus, which reads CUDA/NVIDIA_VISIBLE_-
  # DEVICES then nvidia-smi). `--list --all` (LIST_ALL=1) shows everything for
  # discoverability. Fail-open: if detection is unavailable we show ALL rather
  # than hide based on a failed probe.
  # Card-size filter: a compose whose header declares `Requires-min-vram-gb` above
  # the smallest card here is hidden too, the rule launch.sh's picker already
  # applies (variant_survives_filter). Same fail-open and --all behaviour.
  # Provenance (#1202). Local rows were INDISTINGUISHABLE in this listing: nothing
  # rendered a marker, which mattered little while they lived under a `local/`
  # namespace and matters a lot now they share the curated <engine>/<name> shape.
  # The model a listing row groups under. Curated composes live at
  # models/<model>/…, so the 2nd path segment is the model. LOCAL composes live at
  # scripts/lib/profiles-local/composes/<model>/… — taking the 2nd segment there
  # grouped every local slug under a model called "lib". Use the segment after
  # composes/ instead: the local layer's own layout, and for slugs attached to a
  # core model (extends.d) that segment is the core id, so they list under it.
  _list_model_of_dir() {
    local d="$1"
    if [[ "$d" == scripts/lib/profiles-local/composes/* ]]; then
      d="${d#scripts/lib/profiles-local/composes/}"; printf '%s' "${d%%/*}"
    else
      local -a _s; IFS=/ read -ra _s <<< "$d"; printf '%s' "${_s[1]:-?}"
    fi
  }
  declare -A _is_local=(); local _shadowed=""
  if declare -F registry_local_slugs >/dev/null; then
    local _k _v
    while IFS=$'\t' read -r _k _v; do
      case "$_k" in
        LOCAL)    _is_local["$_v"]=1 ;;
        SHADOWED) _shadowed+="${_shadowed:+, }$_v" ;;
      esac
    done < <(registry_local_slugs "$ROOT_DIR" 2>/dev/null)
  fi

  local show_all="${LIST_ALL:-0}" detected_topo max_rank
  detected_topo="$(switch_topology_from_gpus 2>/dev/null || true)"
  if [[ -z "$detected_topo" ]] || ! list_gpu_detect_reliable; then
    # Detection unavailable / count unknown → fail-open, show everything. We do
    # NOT hide dual/multi off the back of switch_topology_from_gpus's "single"
    # fallback when there's no real signal (no selector, no nvidia-smi).
    show_all=1
    max_rank=9
  else
    max_rank="$(topology_rank "$detected_topo")"
  fi
  local min_card_gb=0
  if [[ "$show_all" != "1" ]]; then
    min_card_gb="$(list_min_card_vram_gb)"
    if [[ "$min_card_gb" -gt 0 ]]; then list_load_compose_min_vram; fi
  fi

  echo "Available variants — grouped by model · topology (right cols: <quant>/<serving>.yml · max-ctx + health):"
  echo "  Health: bare max-ctx = production · (caveats, <ctx>) = works w/ documented limits · (NA: …, <ctx>) = needs --force"
  echo "  Context: a single value = registry matches the compose default · 'A/B' = validated(registry)/compose-default mismatch"

  # Counts: split into VISIBLE vs HIDDEN by the hardware filter, so the header
  # reflects what's actually shown (+ how many were hidden). Health split is
  # over the VISIBLE set; the by-topology hidden tally drives the note.
  local _prod=0 _cav=0 _na=0 _hidden=0 _dep_hidden=0 _gated_hidden=0 _inc_hidden=0 _vram_hidden=0
  declare -A _seen_models=() _hidden_by_topo=()
  for v in "${!VARIANTS[@]}"; do
    IFS='|' read -r _e _d _f <<< "${VARIANTS[$v]}"
    IFS=/ read -ra _ds <<< "$_d"
    IFS=/ read -ra _fs <<< "$_f"
    local _vtopo="${_fs[0]:-unknown}" _vrank
    _vrank="$(topology_rank "$_vtopo")"
    # Hide non-active statuses by default: deprecated (tombstoned / going away),
    # upstream-gated (PARKED — blocked on an external fix, not abandoned), and
    # incubating (pre-experimental — works but not ready for the actionable list).
    # --all reveals all three.
    if [[ "$show_all" != "1" ]]; then
      case "${VARIANT_STATUS[$v]:-production}" in
        deprecated)     _dep_hidden=$((_dep_hidden + 1)); continue ;;
        upstream-gated) _gated_hidden=$((_gated_hidden + 1)); continue ;;
        incubating)     _inc_hidden=$((_inc_hidden + 1)); continue ;;
      esac
    fi
    if [[ "$show_all" != "1" && "$_vrank" -gt "$max_rank" ]]; then
      _hidden=$((_hidden + 1))
      _hidden_by_topo["$_vtopo"]=$(( ${_hidden_by_topo["$_vtopo"]:-0} + 1 ))
      continue
    fi
    if [[ "$min_card_gb" -gt 0 && "${LIST_COMPOSE_MIN_VRAM["${ROOT_DIR}/${_d}/${_f}"]:-0}" -gt "$min_card_gb" ]]; then
      _vram_hidden=$((_vram_hidden + 1))
      continue
    fi
    if [[ "${LIST_LOCAL:-0}" == "1" && -z "${_is_local[$v]:-}" ]]; then
      continue                       # --local: yours only
    fi
    _seen_models["$(_list_model_of_dir "$_d")"]=1
    case "${VARIANT_STATUS[$v]:-production}" in
      production) _prod=$((_prod + 1)) ;;
      caveats)    _cav=$((_cav + 1)) ;;
      *)          _na=$((_na + 1)) ;;
    esac
  done
  local _visible=$(( _prod + _cav + _na ))
  # List the hidden topologies in rank order so both the header tally and the
  # filter note name exactly what's missing (e.g. "dual/multi4"). Pin C
  # collation so --list stays byte-identical across host locales (#779).
  local _topo_list="" _t
  local _hidden_topos
  _hidden_topos="$(
    for _t in "${!_hidden_by_topo[@]}"; do
      printf '%s\t%s\n' "$(topology_rank "$_t")" "$_t"
    done | LC_ALL=C sort -k1,1n -k2,2 | cut -f2
  )"
  while IFS= read -r _t; do
    [[ -n "$_t" ]] || continue
    _topo_list="${_topo_list:+$_topo_list/}$_t"
  done <<< "$_hidden_topos"
  local _hidden_note=""
  if [[ "$_hidden" -gt 0 ]]; then
    _hidden_note="  (+${_hidden} ${_topo_list} hidden — --all)"
  fi
  local _dep_note=""
  if [[ "$_dep_hidden" -gt 0 ]]; then
    _dep_note="  (+${_dep_hidden} deprecated hidden — --all)"
  fi
  local _gated_note=""
  if [[ "$_gated_hidden" -gt 0 ]]; then
    _gated_note="  (+${_gated_hidden} parked/upstream-gated hidden — --all)"
  fi
  local _inc_note=""
  if [[ "$_inc_hidden" -gt 0 ]]; then
    _inc_note="  (+${_inc_hidden} incubating hidden — --all)"
  fi
  local _vram_note=""
  if [[ "$_vram_hidden" -gt 0 ]]; then
    _vram_note="  (+${_vram_hidden} needing cards over ${min_card_gb} GB hidden — --all)"
  fi
  if [[ -n "$_shadowed" ]]; then
    echo ""
    echo "  ⚠ shadowed local slug(s): ${_shadowed}"
    echo "    A curated entry now ships under that name, and core wins the lookup."
    echo "    Your registration is intact but unreachable by slug — rename it:"
    echo "      bash scripts/catalog.sh unregister --slug <slug>   # then re-register under another name"
  fi
  echo "  Models: ${#_seen_models[@]} · variants: ${_visible} (${_prod} production · ${_cav} caveats · ${_na} NA)${_hidden_note}${_dep_note}${_gated_note}${_inc_note}${_vram_note}"

  {
    for v in "${!VARIANTS[@]}"; do
      IFS='|' read -r eng dir file <<< "${VARIANTS[$v]}"
      _lm="$(_list_model_of_dir "$dir")"
      IFS=/ read -ra fseg <<< "$file"   # fseg[0]=topology fseg[1]=quant fseg[2]=serving
      topo="${fseg[0]:-unknown}"
      rank="$(topology_rank "$topo")"
      # --local applies HERE too. Listing is two passes — one that counts, one
      # that renders — and filtering only the first produced a header saying
      # "variants: 1" above every curated row.
      if [[ "${LIST_LOCAL:-0}" == "1" && -z "${_is_local[$v]:-}" ]]; then continue; fi
      if [[ "$show_all" != "1" ]]; then
        case "${VARIANT_STATUS[$v]:-production}" in deprecated|upstream-gated|incubating) continue ;; esac
      fi
      if [[ "$show_all" != "1" && "$rank" -gt "$max_rank" ]]; then
        continue
      fi
      if [[ "$min_card_gb" -gt 0 && "${LIST_COMPOSE_MIN_VRAM["${ROOT_DIR}/${dir}/${file}"]:-0}" -gt "$min_card_gb" ]]; then
        continue
      fi
      marker="$(status_marker "${VARIANT_STATUS[$v]:-production}")"
      printf '%s\t%d\t%s\t%s\t%s/%s\t%s\t%s\t%s\n' \
        "${_lm:-?}" "$rank" "$topo" "$v" "${fseg[1]:-?}" "${fseg[2]:-${file}}" "$marker" "${VARIANT_CTX[$v]:-}" \
        "${_is_local[$v]:+local}"
    done
  } | LC_ALL=C sort -t$'\t' -k1,1 -k2,2n -k4,4 | awk -F'\t' '
    { rows[NR] = $0; cnt[$1]++ }
    END {
      for (i = 1; i <= NR; i++) {
        split(rows[i], f, "\t")
        if (f[1] != m) { printf "\n%s  (%d variants)\n", f[1], cnt[f[1]]; m = f[1]; t = "" }
        tl = (f[3] == t ? "" : f[3]); t = f[3]
        ann = f[6]; ctx = f[7]
        if (ctx != "") {
          if (ann == "") ann = ctx                  # production: bare max-ctx (stays "unmarked")
          else sub(/\)$/, ", " ctx ")", ann)         # caveats / NA: fold ctx into the paren
        }
        # provenance: yours vs shipped. Local rows look exactly like curated ones
        # since #1202 gave them the same <engine>/<name> shape, so say it.
        if (f[8] != "") ann = (ann == "" ? "local" : ann " · local")
        printf "  %-8s %-34s %-36s %s\n", tl, f[4], f[5], ann
      }
    }
  '
  # Don't silently hide: one-line note when (and only when) the filter dropped
  # something. No note under --all or when nothing was hidden.
  if [[ "$_hidden" -gt 0 ]]; then
    local _gpu_label
    _gpu_label="$(topology_gpu_label "$detected_topo")"
    echo
    echo "(showing ${detected_topo}-GPU configs for this ${_gpu_label}-GPU machine — use --list --all for ${_topo_list})"
  fi
  if [[ "$_vram_hidden" -gt 0 ]]; then
    echo
    echo "(hiding ${_vram_hidden} config(s) that need cards bigger than this machine's ${min_card_gb} GB — use --list --all to see them)"
  fi
  echo
  show_defaults_view
  echo
  echo "Switch to one:  bash scripts/switch.sh <variant>"
  echo "Or via wizard:  bash scripts/launch.sh   (or: launch.sh --variant <variant>)"
  exit 0
}

# Discoverability (design §7): per model, what `<model>/default` resolves to on
# the DETECTED topology, marked user-pin vs curated, with a hint to pin. Shared
# between `--list` (appended) and `--defaults` (standalone). Reads the pin
# straight from the environment club_config_load filled above; a pin that isn't
# from club3090.env (the legacy repo .env, or your environment) is labelled so.
show_defaults_view() {
  local topology
  topology="$(switch_topology_from_gpus)"
  echo "Defaults — what \`<model>/default\` resolves to on this rig (${topology}):"
  echo "  (pin = your --set-default pin, saved in $(club_config_dir)/club3090.env · curated = ENGINE_PREFERENCE walk · — = none for this topology)"
  local models model pin_key pin_value pin_from resolved source note
  models="$(python3 -c "import sys; sys.path.insert(0,'$ROOT_DIR'); from scripts.lib.profiles.compose_registry import model_set; print('\n'.join(sorted(model_set())))")"
  while IFS= read -r model; do
    [[ -n "$model" ]] || continue
    pin_key="$(python3 -c "import sys; sys.path.insert(0,'$ROOT_DIR'); from scripts.lib.profiles.compose_registry import model_default_pin_key; print(model_default_pin_key('$model'))")"
    pin_value="${!pin_key:-}"
    note=""
    if resolved="$(model_default_target "$ROOT_DIR" "$model" "$topology" 2>/dev/null)"; then
      if [[ -n "$pin_value" && "$resolved" == "$pin_value" ]]; then
        source="pin"
        pin_from="$(switch_setting_source "$pin_key")"
        if [[ "$pin_from" != club3090.env ]]; then note="  (from ${pin_from})"; fi
      elif [[ -n "$pin_value" ]]; then
        source="curated"
        note="  (your pin ${pin_value} was ignored — invalid/mismatched; see warnings)"
      else
        source="curated"
      fi
      printf '  %-18s %-32s [%s]%s\n' "$model" "$resolved" "$source" "$note"
    else
      printf '  %-18s %-32s [%s]\n' "$model" "—" "pick explicitly"
    fi
  done <<< "$models"
  echo "  Pin your own:    bash scripts/switch.sh --set-default <slug>"
  echo "  Clear a pin:     bash scripts/switch.sh --clear-default <model>"
}

defaults_view_standalone() {
  show_defaults_view
  exit 0
}

# --- --explain: one slug's full story ----------------------------------------
#
# `--explain <slug> [--json]` prints ONE slug's full story: its registry
# variant row (status / port / container / ctx) joined with the engine / model
# / hardware / drafter facts, the kv-calc fit verdict for the local card(s),
# and the measured BENCHMARKS.md row if one exists. `--json` emits the same
# data as a structured object; the default is a readable block.
#
# This is a READ-ONLY, terminal action — it never brings a container up/down,
# never writes a setting, and is strictly additive to the existing flag set.

# Map the local GPU (nvidia-smi name) to a hardware-profile id under
# scripts/lib/profiles/hardware/<id>.yml, which is what kv-calc's `--fit --card`
# expects. Falls back to rtx-3090 (this rig's card) when detection is
# unavailable so --explain still produces a fit verdict offline. CLUB3090_CARD
# overrides the detection explicitly. Echoes the card id.
explain_detect_card() {
  if [[ -n "${CLUB3090_CARD:-}" ]]; then
    printf '%s' "$CLUB3090_CARD"
    return 0
  fi
  local name=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  fi
  # CMP 170HX: only the ~64 GB boards have a profile (launch_compat.py does the same);
  # a stock 8 GB board takes the default below like any other unmapped card.
  if [[ "$name" == *"CMP 170HX"* ]]; then
    local mem_mib=""
    mem_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)"
    if [[ -n "$mem_mib" ]] && (( mem_mib >= 61440 )); then
      printf 'cmp-170hx-64gb'
      return 0
    fi
  fi
  case "$name" in
    *"RTX 3090 Ti"*) printf 'rtx-3090-ti' ;;
    *"RTX 3090"*)    printf 'rtx-3090' ;;
    *"RTX 4090"*)    printf 'rtx-4090' ;;
    *"RTX 5090"*)    printf 'rtx-5090' ;;
    *"A5000"*)       printf 'rtx-a5000' ;;
    *"A100"*)        printf 'a100-40gb' ;;
    *"H100"*)        printf 'h100-80gb' ;;
    *)               printf 'rtx-3090' ;;   # this rig's default
  esac
}

# Emit the joined registry/engine/model/hardware/drafter facts for one slug as
# a single JSON object on stdout (reuses COMPOSE_REGISTRY + the slug helpers —
# never reimplements the row). Exits non-zero with a message on an unknown slug.
explain_registry_json() {
  local root="$1" slug="$2"
  python3 - "$root" "$slug" "${MODEL_DIR:-}" <<'PY_EXPLAIN_REG'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from scripts.lib.profiles.compose_registry import (  # noqa: E402
    get_registry,
    model_of_slug,
    slug_topology,
)

slug = sys.argv[2]
entry = get_registry().get(slug)
if entry is None:
    print(f"unknown slug {slug!r} — run: scripts/switch.sh --list", file=sys.stderr)
    raise SystemExit(1)

cp = entry["compose_path"]
serving = cp.rsplit("/", 1)[-1] if "/" in cp else cp
out = {
    "slug": slug,
    "model": entry.get("model") or model_of_slug(slug),
    "engine": entry.get("engine"),
    "topology": slug_topology(slug),
    "weights_variant": entry.get("weights_variant"),
    "workload": entry.get("workload"),
    "drafter": entry.get("drafter"),
    "kv_format": entry.get("kv_format"),
    "tp": entry.get("tp"),
    "pp": entry.get("pp"),
    "max_ctx": entry.get("max_ctx"),
    "max_num_seqs": entry.get("max_num_seqs"),
    "mem_util": entry.get("mem_util"),
    "vision": bool(entry.get("category") == "vision")
    or "vision" in (entry.get("workload") or "")
    or bool(entry.get("vision")),
    "requires_nvlink": entry.get("requires_nvlink", False),
    "required_sm": entry.get("required_sm"),
    "default_port": entry.get("default_port"),
    "kvcalc_key": entry.get("kvcalc_key"),
    "status": entry.get("status") or "production",
    "status_note": entry.get("status_note") or "",
    "compose_path": cp,
    "serving_file": serving,
}

# Where the weights must be: the folder under MODEL_DIR that setup.sh downloads to
# and the compose mounts. Read from the model profile by the slug's own variant, not
# looked up by path. Additive keys; a profile that can't be read leaves them null
# rather than failing --explain.
def _weights_dir(model, variant):
    import os.path
    meta = ((_models.get(model) or {}).get("weights") or {}).get(variant) or {}
    subdir = str(meta.get("local_subdir") or meta.get("path") or "").strip("/")
    rel = str(meta.get("path") or subdir).strip("/")
    files = meta.get("files") or []
    if isinstance(files, str):
        files = [files]
    if subdir and files:
        # A drafter shipped inside another artifact lives in a subdir of it.
        full = [f"{subdir}/{f}" for f in files]
        common = os.path.dirname(full[0]) if len(full) == 1 else os.path.commonpath(full)
        if common.startswith(f"{rel}/"):
            rel = common
    return rel or None

model_dir = sys.argv[3] if len(sys.argv) > 3 else ""
try:
    from scripts.lib.profiles import weights as _weights_mod  # noqa: E402
    _models = _weights_mod._load_models()
except (Exception, SystemExit):
    _models = {}
companions = {}
for c in entry.get("weights_companions") or []:
    cm, _, cv = c.partition(":") if ":" in c else (out["model"], ":", c)
    companions[c] = _weights_dir(cm, cv)
out["weights_path"] = _weights_dir(out["model"], out["weights_variant"])
out["weights_companion_paths"] = companions
out["model_dir"] = model_dir or None
print(json.dumps(out))
PY_EXPLAIN_REG
}

# Call the sibling kv-calc `--fit <slug> --card <id> --json` contract and echo
# its JSON on stdout. That flag is being built in parallel; if it isn't wired
# yet (or errors), echo an "unavailable" object so --explain still completes —
# the LIVE integration is asserted in the Guard phase, not here.
explain_fit_json() {
  local root="$1" slug="$2" card="$3" out
  # Capture kv-calc's output regardless of exit status: it emits a structured
  # {"verdict":"unknown",...} (RC=2) for an unresolved card, which we want to
  # surface — not hide behind the "unavailable" stub. Only fall back to the
  # stub when there is genuinely no output (kv-calc absent / crashed).
  out="$(python3 "${root}/tools/kv-calc.py" --fit "$slug" --card "$card" --json 2>/dev/null)" || true
  if [[ -n "$out" ]]; then
    printf '%s' "$out"
    return 0
  fi
  printf '{"available": false, "card": "%s", "reason": "kv-calc --fit not available"}' "$card"
}

# Find the measured BENCHMARKS.md row(s) for a slug's compose serving-file, if
# any. BENCHMARKS rows reference the compose by its `<serving>.yml` filename in
# a backtick-quoted leading table cell (e.g. "| `minimal.yml` (…) | …"). We emit
# a JSON array of {row, columns[]} objects (empty array when none match) so the
# assembler stays language-agnostic. Pure stdlib — no markdown dependency.
explain_benchmarks_json() {
  local root="$1" serving="$2"
  python3 - "$root" "$serving" <<'PY_EXPLAIN_BENCH'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
serving = sys.argv[2]

bench = root / "BENCHMARKS.md"
rows = []
if bench.is_file() and serving:
    needle = "`" + serving + "`"
    for line in bench.read_text().splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells:
            continue
        # Match only when the FIRST (Compose) cell names this serving file, so
        # we don't pick up incidental mentions elsewhere in the table.
        if needle in cells[0]:
            rows.append({"row": s, "columns": cells})

print(json.dumps(rows))
PY_EXPLAIN_BENCH
}

# Assemble the full story object (registry row + fit verdict + benchmarks) for
# one slug and print it as a single JSON object on stdout. Exits non-zero (and
# the heredoc message goes to stderr) when the slug is unknown.
explain_assemble_json() {
  local root="$1" slug="$2" card reg fit bench
  card="$(explain_detect_card)"
  if ! reg="$(explain_registry_json "$root" "$slug")"; then
    return 1
  fi
  fit="$(explain_fit_json "$root" "$slug" "$card")"
  local serving
  serving="$(printf '%s' "$reg" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("serving_file",""))')"
  bench="$(explain_benchmarks_json "$root" "$serving")"
  # #1465: each launch knob the slug reads, its effective value and source. Never
  # fails --explain: an unreadable settings file is reported inside the object.
  local settings
  settings="$(_launch_settings explain --slug "$slug" 2>/dev/null)" \
    || settings='{"available": false, "reason": "launch_settings.py failed"}'
  python3 - "$reg" "$fit" "$bench" "$card" "$settings" <<'PY_EXPLAIN_ASSEMBLE'
import json
import sys

reg = json.loads(sys.argv[1])
fit = json.loads(sys.argv[2])
bench = json.loads(sys.argv[3])
card = sys.argv[4]
settings = json.loads(sys.argv[5])

out = {
    "slug": reg["slug"],
    "registry": reg,
    "card": card,
    "fit": fit,
    "benchmarks": bench,
    "launch_settings": settings,
}
print(json.dumps(out, indent=2))
PY_EXPLAIN_ASSEMBLE
}

# Render the assembled story object as a readable human block on stdout.
explain_render_human() {
  local obj="$1"
  python3 - "$obj" <<'PY_EXPLAIN_HUMAN'
import json
import sys

obj = json.loads(sys.argv[1])
reg = obj["registry"]


def show(label, value):
    if value is None or value == "":
        value = "—"
    print(f"  {label:<14} {value}")


print(f"{obj['slug']}  —  {reg.get('model') or '?'}  ({reg.get('topology') or '?'})")
status = reg.get("status") or "production"
note = reg.get("status_note") or ""
status_line = status if not note else f"{status}  ·  {note}"
print(f"  status:        {status_line}")
print()
print("  Config (registry):")
show("engine", reg.get("engine"))
show("weights", reg.get("weights_variant"))
_mdir = reg.get("model_dir") or "$MODEL_DIR"
if reg.get("weights_path"):
    show("weights dir", f"{_mdir}/{reg['weights_path']}")
for _c, _p in (reg.get("weights_companion_paths") or {}).items():
    if _p:
        show("  + " + _c.split(":")[-1], f"{_mdir}/{_p}")
show("workload", reg.get("workload"))
show("drafter", reg.get("drafter"))
show("KV", reg.get("kv_format"))
show("TP / PP", f"{reg.get('tp')} / {reg.get('pp')}")
show("max ctx", reg.get("max_ctx"))
show("max seqs", reg.get("max_num_seqs"))
show("mem-util", reg.get("mem_util"))
show("vision", "yes" if reg.get("vision") else "no")
show("port", reg.get("default_port"))
show("compose", reg.get("compose_path"))

fit = obj.get("fit") or {}
print()
print(f"  Fit verdict (card={obj.get('card')}):")
if not fit.get("available", True) or "verdict" not in fit:
    reason = fit.get("reason") or "no fit data"
    print(f"    (unavailable — {reason})")
else:
    verdict = fit.get("verdict", "?")
    vram = fit.get("vram_est_gb")
    band = fit.get("band_gb")
    mctx = fit.get("max_ctx")
    line = f"    {verdict}"
    if vram is not None:
        line += f"  (~{vram:.1f} GB"
        if band is not None:
            line += f" ±{band:.1f}"
        line += ")"
    if mctx is not None:
        line += f"  max ctx {mctx}"
    print(line)
    if fit.get("error"):
        print(f"      - {fit['error']}")

bench = obj.get("benchmarks") or []
print()
print("  Measured (BENCHMARKS.md):")
if not bench:
    print("    (no measured row for this compose yet)")
else:
    for b in bench:
        print(f"    {b['row']}")

# #1465 — launch settings: what the NEXT launch of this slug would use, and why.
ls = obj.get("launch_settings") or {}
print()
if not ls.get("available"):
    print("  Launch settings:")
    print(f"    (unavailable — {ls.get('reason') or 'no data'})")
else:
    print("  Launch settings (next launch; " + " > ".join(ls.get("order") or []) + "):")
    knobs = ls.get("knobs") or []
    if not knobs:
        print("    (this slug's compose reads no catalogued launch settings)")
    for k in knobs:
        src = k["source"] + (f" — {k['detail']}" if k.get("detail") else "")
        over = "; ".join(f"{o['source']}={o['value']}" for o in k.get("overrides") or [])
        print(f"    {k['knob']:<20} {k['value']:<14} {src}" + (f"   (overrides {over})" if over else ""))
    unread = ls.get("unread") or []
    if unread:
        print("    Saved but not read by this slug (no effect here):")
        for u in unread:
            print(f"      {u['knob']}={u['value']}   ({u['source']})")
    for w in ls.get("warnings") or []:
        print(f"    ⚠ {w}")
    errs = ls.get("errors") or []
    if errs:
        print("    ✗ the next launch would be REFUSED (before the running slug is taken down):")
        for e in errs:
            print(f"      - {e}")
    print(f"    Change: bash scripts/switch.sh --set {obj['slug']} KEY=VALUE   ·   --unset {obj['slug']} KEY")
PY_EXPLAIN_HUMAN
}

explain_variant() {
  local slug="$1" as_json="$2" resolved obj
  # Honour the same `<…>/default` token resolution as a normal launch, so
  # `--explain vllm/default` explains the slug it WOULD launch.
  resolved="$(resolve_default_variant "$slug")"
  if ! obj="$(explain_assemble_json "$ROOT_DIR" "$resolved")"; then
    echo "[switch] ERROR: cannot explain '${slug}'." >&2
    echo "[switch]        Run: bash scripts/switch.sh --list" >&2
    exit 1
  fi
  if [[ "$as_json" == "1" ]]; then
    printf '%s\n' "$obj"
  else
    explain_render_human "$obj"
  fi
  exit 0
}

# The log of a stopped managed container, or of a running one that has restarted, saved
# before teardown removes it: it is what a user reads after a crash. <data dir>/logs/
# stopped-containers/<name>-<finished at>.log (for a restarted one, when its last run ended);
# the newest 10 are kept. Prints the path. Fails when it can't be written: the caller then
# keeps a stopped container, and only warns for a running one (the switch goes on).
_save_stopped_container_log() {
  local c="$1" dir finished file
  dir="$(club_config_data_dir)/logs/stopped-containers"
  mkdir -p "$dir" 2>/dev/null || return 1
  finished="$(docker inspect --format '{{.State.FinishedAt}}' "$c" 2>/dev/null || true)"
  finished="${finished%%.*}"; finished="${finished//[^0-9T]/}"   # 2026-10-16T12:03:04.1Z -> 20261016T120304
  [[ "$finished" == 0001* || -z "$finished" ]] && finished="never-started"
  file="${dir}/${c}-${finished}.log"
  docker logs "$c" > "$file" 2>&1 || { rm -f "$file"; return 1; }
  # shellcheck disable=SC2012  # our own files, named <container>-<stamp>.log: no spaces
  ls -1t "$dir"/*.log 2>/dev/null | tail -n +11 | xargs -r rm -f --
  printf '%s\n' "$file"
}

# Compose down by the container's project label alone, for when its compose files are
# gone (a removed worktree, a renamed compose). `docker stop` used to be the only
# fallback, and it left the container and its network behind; enough of those exhaust
# Docker's address pools (paulp83, Discussion #1700). It runs from an empty directory
# with COMPOSE_FILE unset, so no compose file from the current directory or the
# environment is read in. `docker stop` stays the last resort: no project label, or a
# compose that can't do a down without a file (docker-compose v1).
_teardown_by_project() {
  local c="$1" project empty rc=1
  project="$(docker inspect --format '{{ index .Config.Labels "com.docker.compose.project"}}' "$c" 2>/dev/null || true)"
  if [[ -n "$project" && "$project" != "<no value>" ]] && empty="$(mktemp -d 2>/dev/null)"; then
    (cd "$empty" && env -u COMPOSE_FILE ${COMPOSE_BIN} -p "$project" down --remove-orphans) && rc=0
    rmdir "$empty" 2>/dev/null || true
  fi
  [[ $rc -eq 0 ]] || docker stop "$c" >/dev/null
}

down_running() {
  # Closed-world teardown: bring down ONLY containers switch.sh manages — those
  # whose name is in the registry-derived VARIANT_CONTAINER set — each via its
  # own compose file (+ --remove-orphans). Containers we don't manage (the
  # auxiliary services stack, estate instances with a distinct ESTATE_CONTAINER
  # name, unrelated user containers) are left untouched; gpu_preflight() is the
  # safety net for any non-managed process still pinning the GPU. This catches
  # beellama-/ik-llama-/sglang- containers the old prefix regex missed (#281).
  #
  # A managed container that is NOT running (crashed, exited, or created and never
  # started) is brought down too. Skipped, it kept its compose network forever, and
  # after a `docker network prune` (the fix for exhausted address pools) the next
  # `compose up` of that slug tried to restart it and failed with "network ... not
  # found". Its log is saved first (_save_stopped_container_log); one whose log can't
  # be saved is left as it is.
  local c state saved
  # Set of container names we manage (deduped, non-empty values of the map).
  local -A managed=()
  local slug
  for slug in "${!VARIANT_CONTAINER[@]}"; do
    [[ -n "${VARIANT_CONTAINER[$slug]}" ]] && managed["${VARIANT_CONTAINER[$slug]}"]=1
  done
  local brought_down=0
  # {{.Status}}, not {{.State}}: every Docker version has it ("Up 2 hours", "Exited (1)
  # 3 minutes ago", "Created", "Dead"). Anything not plainly stopped is brought down as
  # a running one, as before.
  # The list comes in on fd 3, so nothing in the loop can read it off stdin.
  while IFS=$'\t' read -r c state <&3; do
    [[ -n "$c" && -n "${managed[$c]:-}" ]] || continue   # not ours — leave it alone
    case "$state" in
      Exited*|Created*|Dead*)
        if ! saved="$(_save_stopped_container_log "$c")"; then
          echo "[switch] leaving stopped container ${c} as it is: its log could not be saved to $(club_config_data_dir)/logs." >&2
          echo "[switch]   read it with 'docker logs ${c}', then remove it and its network with:" >&2
          echo "[switch]   docker compose -p $(docker inspect --format '{{ index .Config.Labels "com.docker.compose.project"}}' "$c" 2>/dev/null) down" >&2
          continue
        fi
        echo "[switch] removing stopped container: ${c} (${state}); its log: ${saved}" ;;
      *)
        # A running container that has restarted crashed at least once, and its log, kept across
        # the restarts, is the only record of why. #1846: an engine that died mid-8-pack and came
        # back lost its log when the user switched slugs. So it is saved first, like a stopped one's.
        local restarts
        restarts="$(docker inspect --format '{{.RestartCount}}' "$c" 2>/dev/null || true)"
        if [[ "$restarts" =~ ^[1-9][0-9]*$ ]]; then
          if saved="$(_save_stopped_container_log "$c")"; then
            echo "[switch] bringing down: ${c} (it restarted ${restarts} time(s); its log: ${saved})"
          else
            echo "[switch] bringing down: ${c} (it restarted ${restarts} time(s); its log could not be saved to $(club_config_data_dir)/logs)" >&2
          fi
        else
          echo "[switch] bringing down: ${c}"
        fi ;;
    esac
    brought_down=1
    # derive the compose dir/file from the container's labels — project-label fallback
    local lbl_dir lbl_file
    lbl_dir=$(docker inspect --format '{{ index .Config.Labels "com.docker.compose.project.working_dir"}}' "$c" 2>/dev/null || true)
    lbl_file=$(docker inspect --format '{{ index .Config.Labels "com.docker.compose.project.config_files"}}' "$c" 2>/dev/null || true)
    # config_files is COMMA-JOINED when the container came up with more than one -f, which
    # is every launch since #1498 (the club3090.slug label override). Passed whole as one
    # -f it is a path that doesn't exist, so every teardown fell back to `docker stop` and
    # left stopped containers, networks and orphans behind (#1515). One -f per file, and a
    # file that is gone by now is dropped: the label override only adds labels, and a data
    # dir that moved must not cost the down.
    local -a cfg_args=() cfg_files=()
    local cfg
    IFS=',' read -ra cfg_files <<< "$lbl_file"
    for cfg in "${cfg_files[@]}"; do
      [[ -n "$cfg" ]] || continue
      if [[ "$cfg" == /* ]]; then [[ -e "$cfg" ]] || continue
      else [[ -e "${lbl_dir}/${cfg}" ]] || continue
      fi
      cfg_args+=(-f "$cfg")
    done
    if [[ -n "$lbl_dir" && ${#cfg_args[@]} -gt 0 ]]; then
      (cd "$lbl_dir" && ${COMPOSE_BIN} "${cfg_args[@]}" down --remove-orphans) || _teardown_by_project "$c"
    else
      _teardown_by_project "$c"
    fi
  done 3< <(docker ps -a --format '{{.Names}}\t{{.Status}}' 2>/dev/null || true)
  [[ "$brought_down" -eq 1 ]] || echo "[switch] no club-3090 container running"
  # Teardown must prune too, or `--down` leaves the OWUI picker advertising a
  # model that is no longer serving — the same stale-entry class that let seven
  # dead connections accumulate. Only club-owned ports are eligible, and it is a
  # no-op when OWUI is not running, so this is safe on every teardown path.
  if [[ "${OWUI_REGISTER:-1}" -eq 1 ]]; then
    bash "$(dirname "$0")/lib/owui-register.sh" --prune-only || true
  fi
  # Same for the gateway: after a teardown its local routes point at ports that
  # are no longer listening, which is the dead-route state this sync exists to
  # prevent. Cloud routes are untouched. On a SWITCH (SWITCH_GATEWAY_OPTIMISTIC,
  # set in main) the render advertises the model being LOADED: LITELLM_BOOTING_PORT
  # tells the renderer to include the target's route before its port answers, so
  # the gateway points at the new model (a retryable 500 while it boots) instead
  # of going routeless (a terminal 400 on `live`). The accurate render at ready
  # corrects the name and key. `--down` (no new model coming) prunes as before.
  if [[ "${SWITCH_GATEWAY_OPTIMISTIC:-0}" == "1" ]]; then
    _boot_port="${READY_URL:-}"; _boot_port="${_boot_port#*://}"; _boot_port="${_boot_port#*:}"; _boot_port="${_boot_port%%/*}"
    if [[ "$_boot_port" =~ ^[0-9]+$ ]]; then
      LITELLM_BOOTING_PORT="$_boot_port" bash "$(dirname "$0")/lib/litellm-sync.sh" --quiet \
        && echo "[switch] gateway now advertises the model loading on :${_boot_port} (retryable until it answers)" \
        || echo "[switch] WARN: gateway render failed; the booting model is not advertised"
    else
      echo "[switch] WARN: could not derive the booting port from READY_URL='${READY_URL:-}'; rendering without the hint"
      bash "$(dirname "$0")/lib/litellm-sync.sh" --quiet || true
    fi
  else
    bash "$(dirname "$0")/lib/litellm-sync.sh" --quiet || true
  fi
}

gpu_preflight() {
  # Catch the "switch.sh said no club-3090 container running but GPU is
  # still pinned at 22 GiB and the new container OOMs at boot" failure
  # mode. down_running() only catches docker containers we manage; this
  # function catches anything else (out-of-band vllm/ollama/training
  # processes, exited containers that didn't release GPU memory cleanly,
  # etc.). Skip with FORCE=1 if you know what you're doing.
  if [[ "${FORCE:-0}" == "1" ]]; then
    echo "[switch] FORCE=1 — skipping GPU pre-flight"
    return
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return
  fi
  # Free MiB per GPU. Tolerate small overhead (driver, X server) — abort
  # if any selected GPU has <80% of its total memory free.
  # A selection names cards by index or by UUID: CLUB3090_GPU and launch.sh --gpus
  # export UUIDs (#610). This loop used to match indices only, so a UUID selection
  # matched no card and the check passed with the pinned card full. A token that
  # names no card here (a MIG id, a partial UUID) means every card is checked.
  local mem_query
  mem_query=$(nvidia-smi --query-gpu=index,uuid,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null) || return
  local selector="${NVIDIA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}"
  local selector_specific=0
  if [[ -n "$selector" && "$selector" != "all" && "$selector" != "void" ]]; then
    selector_specific=1
    local tok known
    known=",$(awk -F', *' '{printf "%s,%s,", $1, $2}' <<< "$mem_query")"
    IFS=',' read -ra _gp_tokens <<< "$selector"
    for tok in "${_gp_tokens[@]}"; do
      tok="${tok//[[:space:]]/}"
      if [[ -n "$tok" && "$known" != *",${tok},"* ]]; then
        echo "[switch] GPU selection '${tok}' names no card here; checking every card." >&2
        selector_specific=0
        break
      fi
    done
    selector=",${selector//[[:space:]]/},"
  fi
  local bad=0
  while IFS=',' read -r idx uuid free total; do
    free=$(echo "$free" | tr -d ' ')
    total=$(echo "$total" | tr -d ' ')
    idx=$(echo "$idx" | tr -d ' ')
    uuid=$(echo "$uuid" | tr -d ' ')
    [[ -z "$free" || -z "$total" ]] && continue
    if [[ "$selector_specific" -eq 1 && "$selector" != *",${idx},"* && "$selector" != *",${uuid},"* ]]; then
      continue
    fi
    # Require ≥80% free. Compose default gpu-memory-utilization is 0.92.
    local need=$(( total * 80 / 100 ))
    if [[ "$free" -lt "$need" ]]; then
      if [[ "$bad" -eq 0 ]]; then
        echo "[switch] ERROR: GPU memory pre-flight failed." >&2
        echo "[switch]        Something is still pinning GPU memory after down_running()." >&2
        echo "[switch]        Per-GPU state (free / total MiB; need ≥80% free):" >&2
      fi
      echo "[switch]          GPU $idx: $free / $total MiB free  (need ≥ $need)" >&2
      bad=1
    fi
  done <<< "$mem_query"

  if [[ "$bad" -eq 1 ]]; then
    echo "[switch]" >&2
    echo "[switch]        Holding processes:" >&2
    local apps
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
    if [[ -n "$apps" ]]; then
      while IFS= read -r line; do
        echo "[switch]          $line" >&2
      done <<< "$apps"
    else
      echo "[switch]          (nvidia-smi shows no compute apps — likely a zombie process or driver state)" >&2
    fi
    echo "[switch]" >&2
    echo "[switch]        Common fixes:" >&2
    echo "[switch]          docker ps -a | grep -E 'vllm|llama'       # find stopped containers" >&2
    echo "[switch]          docker rm \$(docker ps -aq --filter status=exited)" >&2
    echo "[switch]          fuser -v /dev/nvidia*                     # find host process holding the device" >&2
    echo "[switch]" >&2
    echo "[switch]        Override (skip this check):  FORCE=1 bash scripts/switch.sh ${VARIANT}" >&2
    exit 1
  fi
}

# ⚠️ CALLED TWICE on the launch.sh path (launch.sh:1473 exports, then execs
# switch.sh, which exports again into the inherited env) -- and that is safe:
# resolve-variant-pin OMITS any key whose env var is already set (the user-env
# rule at launch_compat.py:217/311/355/401/506), so pass 2 receives an empty or
# image-only result and re-exports nothing. The image key is the exception: the
# resolver always emits it, and pass 2 finds pass 1's export equal to the pin and
# re-exports it silently (#1632). Pass 1's values stand, and the per-key
# "keeping your value" branches below stay silent instead of reporting the
# launcher's own first-pass export as a user override. Guarded by the
# double-invocation section of test-launch-compat.sh -- if the resolver ever
# stops suppressing, that test reds before a user sees a doubled message.
export_variant_engine_pin() {
  local variant="$1" output line key value gpu_spec
  # #1365: NO engine-family prefix test. It used to read
  #   [[ "$variant" == vllm/* || "$variant" == beellama/* ]] || return 0
  # because resolve_engine_pin RAISED for every other engine, so the only way to
  # keep the launcher working was to skip the call entirely -- which also skipped
  # the #246 hardware-envelope exports riding along with it. 73 of 138 slugs got
  # NO hardware injection at all (#1361). resolve_variant_pin is total now, so the
  # call is safe for every slug and an empty result is a normal answer.
  # Measured against origin/master before flipping: the effective image is
  # BYTE-IDENTICAL for all 138 slugs; what changes is that 22-28 moe-cache slugs
  # now receive their card-class MOE_RESERVE_MB (2048 on 5090, 3072 on A6000,
  # 5120 on H100, 8192 on Spark) instead of the compose default. On 2x3090 and
  # 1x4090 the flip is a no-op, so no bench baseline moves.
  gpu_spec="$(switch_gpu_profile_spec 2>/dev/null || true)"
  if ! output="$(python3 "$LAUNCH_PROFILE" resolve-variant-pin --variant "$variant" --format shell --gpu-spec "$gpu_spec" 2>&1)"; then
    echo "$output" >&2
    exit 2
  fi
  while IFS='=' read -r key value; do
    [[ -n "$key" ]] || continue
    case "$key" in
      # The engine's image pin, one arm for every engine's image var. #1365: the
      # non-vLLM ones used to RAISE in resolve_engine_pin, so the launchers gated the
      # whole call behind a vllm/beellama prefix test and 73 of 138 slugs got no
      # hardware injection at all; each var needs a name here or the `*)` below
      # turns it into exit 2. Caught by the #1363 matrix guard.
      # #1632: a value YOU exported in the shell wins for this launch (AGENTS.md
      # precedence: the shell first; docs/UPSTREAM.md documents VLLM_IMAGE as the
      # full-image override). This arm used to re-export the pin over it silently.
      # A SAVED value (club3090.env, secrets.env, repo .env) does not win: one var
      # serves several engines (nine vLLM engine profiles declare VLLM_IMAGE), so
      # a saved image would repoint all of them and outlive every pin bump. The loader
      # records the keys it exported in CLUB3090_CONFIG_SOURCE; any other value
      # is the shell's. Empty counts as unset, so the pin applies.
      # Lines go to STDOUT: check_variant dry-runs this function with stdout
      # discarded, so a stderr line would print twice.
      VLLM_NIGHTLY_SHA|VLLM_IMAGE|BEELLAMA_IMAGE|EXLLAMAV3_IMAGE|SGLANG_IMAGE|LLAMACPP_IMAGE|LLAMACPP_CLUB3090_IMAGE|LLAMACPP_PRISM_IMAGE|BUCKO_IMAGE|STRATA_IMAGE|STRATA_MAYA_IMAGE|QENGINE_IMAGE)
        if [[ -z "${!key:-}" || "${!key}" == "$value" ]]; then
          export "${key}=${value}"
        elif [[ "$(declare -p CLUB3090_CONFIG_SOURCE 2>/dev/null)" == "declare -A"* \
              && -n "${CLUB3090_CONFIG_SOURCE[$key]+x}" ]]; then
          echo "[switch] ${key}: ignoring the saved value from ${CLUB3090_CONFIG_SOURCE[$key]}, which would repoint every engine that reads ${key}; using the engine profile's pin ${value}. For a one-off image, export ${key} in the shell."
          export "${key}=${value}"
        else
          echo "[switch] ${key}: keeping your value ${!key} (the engine profile pins ${value}; this slug's patches are validated against the pin only)"
        fi ;;
      # #246 arch-aware env (pilot slugs; hardware-profile balanced default)
      # KV_CACHE_DTYPE) — arm REMOVED 2026-09-21 (#1371) along with the #246
      # Phase 1 injector that emitted it. Nothing resolves it any more, so an arm
      # here would be dead code implying the resolver still can. A user-set
      # KV_CACHE_DTYPE is untouched either way: the composes read it as
      # ${KV_CACHE_DTYPE:-…} and docker interpolates it from the environment,
      # which never went through this case statement. scripts/arch-ab.sh still
      # pins it explicitly per arm, and that path is unaffected.
      MAX_NUM_SEQS)
        # #246 arch-aware default — but a value the USER set WINS, matching the .env
        # precedence rule earlier in this script. An unconditional export silently
        # clobbered an explicit `MAX_NUM_SEQS=… scripts/switch.sh …` with no override path
        # (reported on Discord for MAX_NUM_SEQS, 2026-09-11).
        if [[ -n "${MAX_NUM_SEQS:-}" ]]; then
          echo "[switch] MAX_NUM_SEQS: keeping your value ${MAX_NUM_SEQS} (hardware profile suggested ${value})" >&2
        else
          export MAX_NUM_SEQS="$value"
          echo "[switch] memory-envelope concurrency: MAX_NUM_SEQS=${value} (measured for this card class — #246 Phase 2)"
        fi ;;
      MAX_RUNNING_REQUESTS)
        # SGLang's spelling of the same quantity (#1361). The envelope injector
        # emits the engine family's own knob name; without this arm the `*)` below
        # turns the first sglang envelope row into `exit 2`, i.e. an unlaunchable
        # slug rather than a no-op. Caught by the #1363 matrix guard's static check.
        if [[ -n "${MAX_RUNNING_REQUESTS:-}" ]]; then
          echo "[switch] MAX_RUNNING_REQUESTS: keeping your value ${MAX_RUNNING_REQUESTS} (hardware profile suggested ${value})" >&2
        else
          export MAX_RUNNING_REQUESTS="$value"
          echo "[switch] memory-envelope concurrency: MAX_RUNNING_REQUESTS=${value} (#246 Phase 2, sglang)"
        fi ;;
      GPU_MEMORY_UTILIZATION)
        # #246 arch-aware default — but a value the USER set WINS, matching the .env
        # precedence rule earlier in this script. An unconditional export silently
        # clobbered an explicit `GPU_MEMORY_UTILIZATION=… scripts/switch.sh …` with no override path
        # (reported on Discord for MAX_NUM_SEQS, 2026-09-11).
        if [[ -n "${GPU_MEMORY_UTILIZATION:-}" ]]; then
          echo "[switch] GPU_MEMORY_UTILIZATION: keeping your value ${GPU_MEMORY_UTILIZATION} (hardware profile suggested ${value})" >&2
        else
          export GPU_MEMORY_UTILIZATION="$value"
          echo "[switch] memory-fraction floor: GPU_MEMORY_UTILIZATION=${value} (a unified-memory card in the GPU set shares its memory with the OS — #246 Phase 2; set GPU_MEMORY_UTILIZATION to override)"
        fi ;;
      MEM_FRACTION)
        # SGLang's spelling of the memory-fraction floor (#1365). Same one-way
        # DOWNWARD semantics as GPU_MEMORY_UTILIZATION above; the injector picks
        # the name from the engine family, so sglang no longer receives vLLM's.
        if [[ -n "${MEM_FRACTION:-}" ]]; then
          echo "[switch] MEM_FRACTION: keeping your value ${MEM_FRACTION} (hardware profile suggested ${value})" >&2
        else
          export MEM_FRACTION="$value"
          echo "[switch] memory-envelope floor: MEM_FRACTION=${value} (#246 Phase 2, sglang)"
        fi ;;
      MOE_RESERVE_MB)
        # Expert-cache reserve floor, injected UPWARD only on cards larger than
        # the 24 GB rig the compose default was tuned on. 28 composes read it.
        # ⚠️ EVIDENCE SCOPE: measured on 24 GB Ampere only. On 32/96 GB cards the
        # scaling is a SAFETY HEURISTIC, not a tuned optimum -- it preserves the
        # reserve/VRAM ratio the reference rig validated. Erring high costs a few
        # hundred pool slots; erring low measured ~11% slower on 24 GB. Sweep on
        # WALL-CLOCK (cache hit rate improves as throughput regresses) and pin it.
        if [[ -n "${MOE_RESERVE_MB:-}" ]]; then
          echo "[switch] MOE_RESERVE_MB: keeping your value ${MOE_RESERVE_MB} (hardware profile suggested ${value})" >&2
        else
          export MOE_RESERVE_MB="$value"
          echo "[switch] expert-cache reserve: MOE_RESERVE_MB=${value} (heuristic above 24 GB — sweep on wall-clock and pin)"
        fi ;;
      VLLM_USE_DEEP_GEMM)
        # #246 arch-aware default — but a value the USER set WINS, matching the .env
        # precedence rule earlier in this script. An unconditional export silently
        # clobbered an explicit `VLLM_USE_DEEP_GEMM=… scripts/switch.sh …` with no override path
        # (reported on Discord for MAX_NUM_SEQS, 2026-09-11).
        if [[ -n "${VLLM_USE_DEEP_GEMM:-}" ]]; then
          echo "[switch] VLLM_USE_DEEP_GEMM: keeping your value ${VLLM_USE_DEEP_GEMM} (hardware profile suggested ${value})" >&2
        else
          export VLLM_USE_DEEP_GEMM="$value"
          echo "[switch] fp8 weights: VLLM_USE_DEEP_GEMM=${value} (consumer card has no DeepGEMM recipe — disc #571)"
        fi ;;
      VLLM_ATTENTION_BACKEND) export VLLM_ATTENTION_BACKEND="$value" ;;
      # #809 — the model's declared decode class. A block-diffusion (dLLM)
      # model has no measurable decode window on a single-canvas response,
      # so decode_TPS is not a decode rate for it; the harness labels the
      # output instead of printing a divide-by-epsilon figure.
      DECODE_GRANULARITY)
        export DECODE_GRANULARITY="$value"
        echo "[switch] decode granularity: DECODE_GRANULARITY=${value} (declared by the model profile; decode_TPS is not a decode rate for this class — #809)" ;;
      *) echo "[switch] ERROR: unexpected engine pin export: $key" >&2; exit 2 ;;
    esac
  done <<< "$output"
  if [[ -n "${BEELLAMA_IMAGE:-}" ]]; then
    echo "[switch] beellama image: ${BEELLAMA_IMAGE}"
  elif [[ -n "${VLLM_IMAGE:-}" ]]; then
    if [[ -n "${VLLM_NIGHTLY_SHA:-}" ]]; then
      echo "[switch] vLLM image override: ${VLLM_IMAGE} (profile nightly SHA ${VLLM_NIGHTLY_SHA})"
    else
      echo "[switch] vLLM image: ${VLLM_IMAGE}"
    fi
  else
    echo "[switch] vLLM nightly SHA: ${VLLM_NIGHTLY_SHA:-unset}"
  fi
}

# Trim a status_note for terminal display. Registry notes are maintainer-facing and
# long by design (median ~920 chars, worst case 6,116) — dumping a whole one into a
# user's terminal buries the message it is attached to. Show the opening, cap at
# ~240 chars, and point at the full text.
#   Reported via #1036: a --force launch printed ~6 KB of notes ABOVE the real
#   failure, which was a missing weight shard.
_note_brief() {
  local n="${1:-}"
  [[ -n "$n" ]] || return 0
  if (( ${#n} <= 240 )); then printf '%s' "$n"; return 0; fi
  local cut="${n:0:240}"
  cut="${cut% *}"
  printf '%s… [truncated — full note: bash scripts/switch.sh --list --all]' "$cut"
}

status_gate() {
  # Lifecycle gate (PR-A health flag). production → launch silently;
  # caveats → launch with a one-line notice; the (NA) set
  # (experimental/incubating/preview/upstream-gated/deprecated) → warn + require --force.
  local v="$1" status note
  status="${VARIANT_STATUS[$v]:-production}"
  note="${VARIANT_STATUS_NOTE[$v]:-}"
  case "$status" in
    production)
      ;;
    caveats)
      echo "[switch] NOTE: '${v}' is ⚠️ production-with-caveats.${note:+  $(_note_brief "${note}")}"
      ;;
    *)
      if [[ "${FORCE:-0}" != "1" ]]; then
        echo "[switch] ERROR: '${v}' is (NA: ${status}) — not a reliable config.${note:+  $(_note_brief "${note}")}" >&2
        echo "[switch]        It is surfaced for visibility, but won't launch without an explicit override." >&2
        echo "[switch]        Re-run with --force if you know what you're doing:" >&2
        echo "[switch]          bash scripts/switch.sh --force ${v}" >&2
        exit 1
      fi
      echo "[switch] WARNING: forcing (NA: ${status}) variant '${v}'.${note:+  $(_note_brief "${note}")}"
      ;;
  esac
}

# Every check that can refuse a launch WITHOUT needing the running slug's GPUs or
# RAM back. main runs it BEFORE down_running, so a refused launch leaves the rig
# serving what it was. It used to tear the running slug down first and refuse
# afterwards — an experimental slug without --force, a mistyped slug, model files
# missing on this host (a worktree without MODEL_DIR) — leaving nothing serving.
# Checks that measure free VRAM or host RAM stay in up_variant, after the teardown
# has freed them.
check_variant() {
  local v="$1" eng dir file full_dir
  if [[ -z "${VARIANTS[$v]:-}" ]]; then
    echo "ERROR: unknown variant '${v}'." >&2
    echo "Run: bash scripts/switch.sh --list" >&2
    exit 1
  fi
  status_gate "$v"
  IFS='|' read -r eng dir file <<< "${VARIANTS[$v]}"
  full_dir="${ROOT_DIR}/${dir}"
  if [[ ! -f "${full_dir}/${file}" ]]; then
    echo "ERROR: compose file missing at ${full_dir}/${file}" >&2
    exit 1
  fi
  # #1465 launch settings: a value outside the slug's catalogued domain, an unmet
  # dependency (KV_OFFLOAD_DISK=1 without KV_OFFLOAD_GB), a RAM tier this host can't
  # hold, or an unreadable slugs.json. Warns about saved values this slug doesn't read.
  local -a _ls_force=()
  [[ "${FORCE:-0}" == "1" ]] && _ls_force=(--force)
  _launch_settings check --slug "$v" "${_ls_force[@]}" || exit 1
  # QE_METRICS_PORT (QEngine's own setting) publishes its metrics port on 127.0.0.1 in
  # up_variant; a value that isn't a port is refused here, before the teardown.
  if [[ "$(engine_kind_from_slug "$v")" == "qengine" ]]; then
    python3 "${ROOT_DIR}/scripts/lib/qengine_metrics.py" check --port "${QE_METRICS_PORT:-}" || exit 1
  fi
  #  - repo_drift: warn if local HEAD is behind origin/master
  #  - compose_deps: HARD error if compose mounts a model dir that doesn't exist on host
  #    (catches the "you didn't WITH_DFLASH_DRAFT=1 then tried dual-dflash-noviz" case;
  #     see club-3090#37 — this is the canonical fix raphael / snoby asked for)
  #  - compose_hardware: GPU count / SM / total VRAM — the cards, not what is free on them
  #  - offload_split_mode: reads only SPLIT_MODE, so it needs none of the resolvers below
  if [[ -f "${ROOT_DIR}/scripts/preflight.sh" ]]; then
    # shellcheck source=preflight.sh
    source "${ROOT_DIR}/scripts/preflight.sh"
    preflight_repo_drift "${ROOT_DIR}" || true
    preflight_compose_deps "${full_dir}/${file}" || exit 1
    # The engine KIND, not the slug prefix ($eng): a vLLM derivative with its own prefix
    # (vllm-hyperqwen/, bucko-vllm/) gets the vLLM preflights too.
    if [[ "$(engine_kind_from_slug "$v")" == "vllm" ]]; then
      preflight_compose_hardware "${full_dir}/${file}" "$v" "${FORCE:-0}" || exit 1
    fi
    preflight_offload_split_mode "${full_dir}/${file}" || exit 1
  fi
  # The engine-pin resolver can refuse a slug for this hardware (exit 2). Dry-run it
  # in a subshell so a refusal lands here; its exports still happen in up_variant,
  # where the preflights between have always run without them.
  ( export_variant_engine_pin "$v" ) >/dev/null || exit $?
}

up_variant() {
  local v="$1"
  # check_variant has already vetted the slug, its status, compose file, model
  # files and hardware — before the teardown. What is left needs freed resources.
  IFS='|' read -r eng dir file <<< "${VARIANTS[$v]}"
  local full_dir="${ROOT_DIR}/${dir}"

  # Pre-up sanity that needs the old slug gone:
  #  - kv_format_hint: soft warn if VRAM class needs --kv-cache-dtype override (#47)
  if [[ -f "${ROOT_DIR}/scripts/preflight.sh" ]]; then
    # shellcheck source=preflight.sh
    source "${ROOT_DIR}/scripts/preflight.sh"
    if [[ "$(engine_kind_from_slug "$v")" == "vllm" ]]; then   # the kind, not the slug prefix
      # Free-VRAM gate: fail fast (not a 600s restart-loop) when the GPUs don't have
      # room for this config's gpu_memory_utilization — e.g. a desktop/other scene
      # still holding VRAM after a switch (club-3090 #535). Runs AFTER down_running(),
      # so its settle-retry also covers the just-torn-down container's VRAM lag.
      preflight_compose_gpu_fit "${full_dir}/${file}" "${FORCE:-0}" || exit 1
    fi
    # NVIDIA driver page-pool hint — WARN-only, runs even under --force, and BEFORE the
    # host-RAM gates below: a just-stopped slug's CUDA VMM host memory stays in the
    # driver's pool, outside MemAvailable, so those gates would read it as used.
    preflight_nvidia_page_pool || true
    # LMCache host-RAM guard — runs even under --force (incubating LMCache slugs
    # launch WITH --force, yet over-sizing --l1-size-gb can OOM the host; #133).
    # No-op for composes without an LMCache-l1-gb metadata header.
    preflight_lmcache_ram "${full_dir}/${file}" || exit 1
    # CPU-offload: size residency from DETECTED VRAM, then gate. Order matters —
    # the guards must see the RESOLVED config, not the compose defaults.
    resolve_offload_residency "${full_dir}/${file}"
    resolve_offload_threads   "${full_dir}/${file}"
    # exl3 CPU-MoE split, sized from DETECTED VRAM (#1366). Ordered with the two
    # above and BEFORE the guards, so preflight_cpu_offload_ram prices the split we
    # actually ship rather than the compose default -- and lowering it only ever
    # LOWERS host RAM (the CPU worker holds the tail), so the two never fight.
    # No-op on every compose without the CPU-MoE-* headers.
    resolve_cpu_moe_split     "${full_dir}/${file}"
    # vLLM UVA expert offload (CPU_OFFLOAD_GB), from the compose's MEASURED points
    # only (bucko on 32 GB cards, #1700). Same place and contract as the two above;
    # a lower value only ever LOWERS host RAM. No-op without CPU-Offload-GB-Measured.
    resolve_cpu_offload_gb    "${full_dir}/${file}"
    # CPU-offload guards: marker-scoped, no-ops on non-offload composes (#deepseek-flash)
    preflight_cpu_offload_ram "${full_dir}/${file}" || exit 1
    preflight_kv_format_hint "${full_dir}/${file}" || true
    # WARN-only first-token-latency hint; never blocks a boot.
    preflight_offload_thp "${full_dir}/${file}" || true
    # Single-card util-override guard — runs even under --force (the nvfp4 slug
    # launches with --force, and util=0.92 on one card OOMs the tool-prefill; #617).
    preflight_single_card_util "${full_dir}/${file}" "$v" || true
  fi
  gpu_preflight
  # Orphaned engine shared-memory segments (ipc: host puts them in the HOST /dev/shm, where an unclean
  # container stop leaves them resident — 65 GB on the reference rig 2026-09-25, incl. two 32 GiB
  # KV-offload regions, vllm#57303). Only old, root-owned, engine-named, unmapped files; never fails
  # the boot. CLUB3090_SHM_CLEANUP=0 disables.
  bash "$(dirname "$0")/lib/shm-cleanup.sh" || true

  echo "[switch] bringing up: ${v}  (${dir}/${file})"
  # A local engine profile that breaks the engine schema loads with a warning until the
  # next minor release makes it an error. The pin resolver runs the loader at log level
  # ERROR inside a 2>&1 KEY=VALUE capture, so it can't say so: print them here, once, on
  # stderr. Only when the local layer has engine profiles; never stops the launch.
  if compgen -G "${ROOT_DIR}/scripts/lib/profiles-local/engines.d/*.yml" >/dev/null; then
    python3 "$LAUNCH_PROFILE" local-engine-warnings || true
  fi
  export_variant_engine_pin "$v"
  preflight_ik_llama_image "$v"   # #633 — cu12 fallback on <13.2 drivers (unless pinned)
  apply_launch_settings "$v"      # #1465 — per-slug / thinking-pin / global launch settings → the compose env
  guard_sampler_env               # #2059 — drop a non-numeric TEMP/TEMPERATURE (e.g. a harness's scratch path) before compose interpolates it
  # #1466 4a/4b — compile caches in ~/.cache/club-3090/<engine image>/, the KV disk tier in
  # ~/.local/share/club-3090/kv-offload: created as you, keyed by the image this compose
  # is about to run (so AFTER the engine pin and launch settings above). No-op for a
  # compose that mounts neither; on any problem the compose keeps its in-repo default.
  club_engine_cache_export "${full_dir}" "${file}" --root "${ROOT_DIR}" --compose-bin "${COMPOSE_BIN}"
  # Label the container with the slug it runs (club3090.slug): two slugs can share one
  # compose file, and measurement records / c3 need to know which one this is.
  local label_override=""
  label_override="$(club_slug_label_override "$v" "${full_dir}/${file}" "${ROOT_DIR}")"
  # QEngine's metrics and dashboard port, on 127.0.0.1 only, when QE_METRICS_PORT asks for
  # it: compose can't publish a port conditionally, so an override carries the mapping.
  local metrics_override=""
  if [[ "$(engine_kind_from_slug "$v")" == "qengine" ]]; then
    metrics_override="$(python3 "${ROOT_DIR}/scripts/lib/qengine_metrics.py" override \
      --slug "$v" --compose "${full_dir}/${file}" --port "${QE_METRICS_PORT:-}")" || exit 1
    [[ -n "$metrics_override" ]] \
      && echo "[switch] QEngine metrics and dashboard: http://127.0.0.1:${QE_METRICS_PORT}/ (QE_METRICS_PORT; loopback only)"
  fi
  (cd "${full_dir}" && ${COMPOSE_BIN} -f "${file}" ${label_override:+-f "$label_override"} ${metrics_override:+-f "$metrics_override"} up -d --remove-orphans)
}

resolve_ready_url() {
  # Precedence: $READY_URL (full override) → $PORT (port only, host=localhost)
  # → per-variant default port from VARIANT_DEFAULT_PORT.
  local variant="$1"
  if [[ -n "${READY_URL:-}" ]]; then
    return 0
  fi
  local port="${PORT:-${VARIANT_DEFAULT_PORT[$variant]:-8020}}"
  READY_URL="http://localhost:${port}/v1/models"
}

ready_probe() {
  # #1100 — ONE bounded generation call, so "✓ ready" means the engine can
  # actually produce a token, not merely that its HTTP port is bound.
  #
  # Why /v1/models is not enough:
  #   * it answers the moment the server binds — before a single token has been
  #     generated, so a server that binds but cannot generate reads as ready and
  #     the failure only surfaces in the user's first real request;
  #   * on the moe-cache slugs the expert pool is allocated on the FIRST
  #     INFERENCE, not at load (~4.9 GB on GPU0). "Ready" therefore meant a cold
  #     cache, and whatever ran next paid pool allocation inside its own first
  #     measured request.
  #
  # Degrades gracefully — only a dead/erroring server fails the boot:
  #   transport failure or timeout → FAIL (bound, but cannot serve)
  #   HTTP 5xx (except 501)        → FAIL (accepted the request, then broke)
  #   HTTP 4xx / 501 / odd shape   → WARN (different completion shape, missing
  #                                  chat template, … — NOT a boot failure)
  # Opt out with READY_PROBE=0; bound it with READY_PROBE_TIMEOUT (default 90s).
  local container="$1" served="$2"
  local base body code rc probe_s started snippet has_choices
  if [[ "${READY_PROBE:-1}" == "0" ]]; then
    echo "[switch]   generation probe skipped (READY_PROBE=0)"
    return 0
  fi
  if [[ -z "$served" ]]; then
    echo "[switch] ⚠ generation probe skipped — could not resolve the served model id from ${READY_URL}" >&2
    return 0
  fi
  # http://host:port/v1/models[/] → http://host:port/v1 (a READY_URL override
  # that is not a /v1/models URL just yields a 404 → WARN, never a false fail).
  base="${READY_URL%/}"; base="${base%/models}"
  # Minimal JSON escaping of the served id (it came out of JSON, but never hand
  # it back unescaped).
  local served_esc="${served//\\/\\\\}"; served_esc="${served_esc//\"/\\\"}"
  body="$(mktemp)"
  started=$SECONDS
  code="$(curl -s -o "$body" -w '%{http_code}' --max-time "${READY_PROBE_TIMEOUT:-90}" \
    -X POST "${base}/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${served_esc}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"temperature\":0,\"stream\":false}" \
    2>/dev/null)" && rc=0 || rc=$?
  probe_s=$((SECONDS - started))
  snippet="$(head -c 200 "$body" 2>/dev/null | tr '\n' ' ' || true)"
  has_choices=0
  # `if`, not `A && B` — under `set -e` a failing AND-list at statement level
  # exits the shell.
  if command grep -q '"choices"' "$body" 2>/dev/null; then has_choices=1; fi
  rm -f "$body"

  if [[ $rc -ne 0 ]]; then
    echo "[switch] ERROR: server answered /v1/models but could not generate — the completion" >&2
    echo "[switch]        probe failed after ${probe_s}s (curl exit ${rc}; cap ${READY_PROBE_TIMEOUT:-90}s)." >&2
    echo "[switch]        Last 30 log lines:" >&2
    docker logs --tail 30 "$container" 2>&1 | sed 's/^/[switch]   | /' >&2
    echo "[switch]        Full logs:  docker logs ${container}" >&2
    echo "[switch]        Slow-but-healthy engine? raise READY_PROBE_TIMEOUT, or READY_PROBE=0 to skip." >&2
    return 1
  fi

  case "$code" in
    2*)
      if [[ $has_choices -eq 1 ]]; then
        echo "[switch]   generation probe ok — 1 token in ${probe_s}s (model: ${served})"
      else
        echo "[switch] ⚠ generation probe: HTTP ${code} but no choices[] in the reply — treating as ok." >&2
        echo "[switch]   ${snippet}" >&2
      fi
      return 0
      ;;
    501|4*)
      echo "[switch] ⚠ generation probe skipped — endpoint answered HTTP ${code} on ${base}/chat/completions" >&2
      echo "[switch]   (different completion shape or missing chat template — NOT a boot failure)" >&2
      echo "[switch]   ${snippet}" >&2
      return 0
      ;;
    5*)
      echo "[switch] ERROR: server answered /v1/models but FAILED to generate (HTTP ${code})." >&2
      echo "[switch]        ${snippet}" >&2
      echo "[switch]        Last 30 log lines:" >&2
      docker logs --tail 30 "$container" 2>&1 | sed 's/^/[switch]   | /' >&2
      echo "[switch]        Full logs:  docker logs ${container}" >&2
      echo "[switch]        Set READY_PROBE=0 to skip this probe if the engine is known-good." >&2
      return 1
      ;;
    *)
      echo "[switch] ⚠ generation probe inconclusive (HTTP '${code}') — treating as ok." >&2
      return 0
      ;;
  esac
}

# #1462: an engine can take disable_custom_all_reduce=False, fail to build its custom
# all-reduce, log a single warning and serve on NCCL. Nothing else in a launch says
# so, and a custom-AR benchmark from that boot measures NCCL. Detection is the shared
# classifier's (scripts/lib/p2p-state.sh), so report.sh, bench.sh and this agree.
warn_if_custom_ar_setup_failed() {
  local container="${VARIANT_CONTAINER[$VARIANT]:-}" log
  [[ -n "$container" ]] || return 0
  # shellcheck source=lib/p2p-state.sh
  source "${ROOT_DIR}/scripts/lib/p2p-state.sh" 2>/dev/null || return 0
  log="$(docker logs "$container" 2>&1 || true)"
  [[ "$(printf '%s\n' "$log" | p2p_engine_log_evidence | p2p_classify_engagement 2>/dev/null)" == "nccl_only_failed" ]] || return 0
  echo "[switch] ⚠️ custom all-reduce was requested but its SETUP FAILED — the engine fell back to NCCL, so the kernel is NOT running." >&2
  printf '%s\n' "$log" | command grep -m1 -F "Setup Custom allreduce failed" | sed 's/^/[switch]   | /' >&2
  echo "[switch]    Serving is unaffected; a custom-AR benchmark from this boot measures NCCL. See club-3090#1462." >&2
}

schedule_post_ready_sync() {
  # #1522 — the accurate gateway and OWUI syncs below the launch only run after a
  # WAITED ready. With --no-wait, or a boot slower than READY_TIMEOUT, they never
  # ran: the gateway kept advertising the model optimistically (a 500) but never
  # got the accurate name and key. Hand the same two steps to a detached waiter
  # that runs them once the port answers. On a timeout the EXIT trap has already
  # pruned the gateway (fail fast at READY_TIMEOUT); the waiter renders when the
  # slow boot comes up and prunes on its own failure paths (the --no-wait case,
  # where the trap never fires).
  local container="$1" port log_dir log
  port="${READY_URL#*://}"; port="${port#*:}"; port="${port%%/*}"
  if [[ -z "$container" ]]; then
    echo "[switch] once :${port} answers, sync the gateway with:  bash scripts/lib/litellm-sync.sh"
    return 0
  fi
  log_dir="$(club_config_data_dir)/logs"
  mkdir -p "$log_dir" 2>/dev/null || log_dir="${TMPDIR:-/tmp}"
  log="${log_dir}/post-ready-sync-${container}.log"
  local -a args=(--url "$READY_URL" --container "$container" --port "$port")
  [[ "$OWUI_REGISTER" -eq 1 ]] && args+=(--owui)
  nohup bash "${ROOT_DIR}/scripts/lib/post-ready-sync.sh" "${args[@]}" </dev/null >>"$log" 2>&1 &
  disown 2>/dev/null || true
  echo "[switch] the gateway$([[ "$OWUI_REGISTER" -eq 1 ]] && echo ' and Open WebUI') will be synced in the background once :${port} answers"
  echo "[switch]   (no generation check on that path; log: ${log})"
}

wait_ready() {
  # Find the container we just brought up so we can detect crashes mid-boot
  # AND surface stage progress markers from its logs while we wait.
  local container running_names
  container="${VARIANT_CONTAINER[$VARIANT]:-}"
  if [[ -z "$container" ]] \
     || ! { running_names="$(docker ps --format '{{.Names}}' 2>/dev/null)" \
            && command grep -Fxq -- "$container" <<<"$running_names"; }; then
    # Compose started but no container is up — almost always a syntax error
    # or env-var issue caught before vLLM even started.
    echo "[switch] ERROR: no container running after 'compose up' — boot failed before vLLM started." >&2
    echo "[switch]        Run 'docker compose -f <file> logs' for the compose-level error." >&2
    exit 1
  fi

  # The engine's API key, when it has one (Strata 0.2+ answers nothing but /health without it),
  # goes with every curl from here on: the poll below, the served-model read, the generation probe.
  source "${ROOT_DIR}/scripts/lib/engine-auth.sh"
  club_engine_auth_enable "$container"

  echo "[switch] waiting for ${READY_URL} (container=${container}, timeout ${READY_TIMEOUT}s)..."
  local elapsed=0 step=4 last_marker=""
  # #1099 — baseline the restart counter. Under a restart policy (`restart:
  # unless-stopped`, which most composes set) docker reports
  # `.State.Running == true` for a container that is crash-looping, so the old
  # Running-based check never fired and a boot-guard rejection polled a dead
  # endpoint for the full READY_TIMEOUT. Baseline instead of assuming 0: `up -d`
  # can leave an already-running container in place with a non-zero count.
  local restarts_at_start
  restarts_at_start="$(docker inspect -f '{{.RestartCount}}' "$container" 2>/dev/null || true)"
  [[ "$restarts_at_start" =~ ^[0-9]+$ ]] || restarts_at_start=0

  until curl -sf -o /dev/null --max-time 3 "${READY_URL}"; do
    # CRASH DETECTION: if the container died OR is crash-looping, dump the tail
    # and exit fast — don't silently burn through the full timeout on a server
    # that is never coming up.
    local state restarts dead=""
    state="$(docker inspect -f '{{.State.Status}}' "$container" 2>/dev/null || true)"
    [[ -n "$state" ]] || state="missing"
    restarts="$(docker inspect -f '{{.RestartCount}}' "$container" 2>/dev/null || true)"
    [[ "$restarts" =~ ^[0-9]+$ ]] || restarts="$restarts_at_start"
    if [[ "$state" != "running" ]]; then
      # exited / dead / restarting / paused / missing — `restarting` is the one
      # the old .State.Running check could never see.
      dead="state=${state}"
    elif [[ "$restarts" -gt "$restarts_at_start" ]]; then
      # A crash-loop reads `running` in the brief window between two restarts,
      # so the counter is what makes it visible at an arbitrary sample point.
      # For a boot-guard rejection even ONE restart means it won't come up.
      dead="crash-looping (restarts ${restarts_at_start}→${restarts}, state=${state})"
    fi
    if [[ -n "$dead" ]]; then
      local exit_code
      exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$container" 2>/dev/null || echo '?')"
      echo "[switch] ERROR: container '${container}' is not coming up (${dead}, exit=${exit_code})." >&2
      echo "[switch]        Last 30 log lines:" >&2
      docker logs --tail 30 "$container" 2>&1 | sed 's/^/[switch]   | /' >&2
      echo "[switch]        Full logs:  docker logs ${container}" >&2
      exit 1
    fi

    sleep $step
    elapsed=$((elapsed + step))

    # PROGRESS SIGNAL: surface boot-stage markers so users see WHAT the engine
    # is doing, not just that it's "still waiting". The grep is selective — one
    # line per phase transition, not raw log streaming. Both engine families are
    # covered (#1099): vLLM first, then llama.cpp / ik-llama, which emit none of
    # vLLM's strings and used to show a bare elapsed counter — on exactly the
    # engines with the longest load times.
    local marker
    marker="$(docker logs --tail 50 "$container" 2>&1 | command grep -oE \
      'Genesis Results: .* applied|Resolved architecture: \w+|Loading weights|Compilation finished|Memory profiling|Capturing CUDA graphs|Application startup complete|load_model: loading model|common_memory_breakdown_print|\[moe-cache\] enabled: first pool allocated|model loaded|listening on http://[^[:space:]]+' \
      | tail -1 || true)"
    if [[ -n "$marker" && "$marker" != "$last_marker" ]]; then
      echo "[switch]   ${elapsed}s — ${marker}"
      last_marker="$marker"
    elif [[ $((elapsed % 30)) -eq 0 ]]; then
      echo "[switch]   ${elapsed}s elapsed, still waiting..."
    fi

    if [[ $elapsed -ge $READY_TIMEOUT ]]; then
      echo "[switch] timeout — server not ready after ${READY_TIMEOUT}s" >&2
      echo "[switch] tail logs:  docker logs --tail 100 ${container}" >&2
      # The crash checks above passed this round, so the container is still
      # booting, not broken. The EXIT trap prunes the gateway now (fail fast at
      # READY_TIMEOUT); the waiter re-renders when the slow boot comes up
      # (#1522). Still exit 1, because nothing has answered yet.
      echo "[switch] the container is still booting (raise READY_TIMEOUT to wait longer)." >&2
      schedule_post_ready_sync "$container" >&2
      exit 1
    fi
  done

  # F3 (CLI parity with c3's serving card): print the USABLE endpoint — the LAN
  # URL an agent/client should point at, the served model id, and the auth
  # status. LANIP comes from your saved settings (#512: club3090.env, or the legacy
  # repo .env; loaded above; shell env wins); fall back to the shared c3_lan_ip helper in a SUBSHELL
  # (comfyui-paths.sh sets studio paths at source time — keep that contained),
  # then localhost.
  local _lanip _served _port
  _lanip="${LANIP:-}"
  if [[ -z "$_lanip" && -f "${ROOT_DIR}/services/comfyui/comfyui-paths.sh" ]]; then
    _lanip="$(bash -c ". '${ROOT_DIR}/services/comfyui/comfyui-paths.sh' >/dev/null 2>&1; c3_lan_ip" 2>/dev/null || true)"
  fi
  _lanip="${_lanip:-localhost}"
  _port="${READY_URL#*://}"; _port="${_port#*:}"; _port="${_port%%/*}"
  # Resolved BEFORE the ready line now: the generation probe needs the served id
  # too, and it must come from the endpoint — never a hardcoded name.
  source "${ROOT_DIR}/scripts/lib/served-model.sh"   # #1360: TabbyAPI-aware served id
  _served="$(CLUB_MODEL_ID_TIMEOUT_S=3 club_served_model_id "${READY_URL}")"

  # #1100 — prove generation works (and warm the moe-cache expert pool) before
  # claiming ready. Only a dead/erroring server fails here; see ready_probe().
  ready_probe "$container" "$_served" || exit 1

  echo "[switch] ✓ ready (${elapsed}s)"
  local _auth="no auth"
  [[ -n "${CLUB_ENGINE_API_KEY:-}" ]] && _auth="API key required: Authorization: Bearer <the container's API_KEY>"
  echo "[switch] ▶ API:  http://${_lanip}:${_port}/v1   (model: ${_served:-?} · OpenAI-compatible · ${_auth})"
}

# --- arg parsing ---
WAIT=1
FORCE="${FORCE:-0}"
VARIANT=""
LIST_REQUESTED=0
LIST_ALL=0
LIST_LOCAL=0
# Default ON (2026-09-18). It was opt-in via --owui, which meant the common case
# — launch a slug, open the picker — silently showed nothing, while the endpoints
# that HAD been registered stayed forever because the helper was append-only.
# Syncing on every launch is what makes "whatever is running is what you see"
# true. Still safe to leave on: owui-register.sh is a no-op when OWUI is not
# running, and it only ever prunes ports this repo owns.
OWUI_REGISTER=1
EXPLAIN_REQUESTED=0
EXPLAIN_SLUG=""
EXPLAIN_JSON=0
JSON_FLAG_SEEN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    # --list is deferred (not run inline) so `--list --all` works in either
    # order; --all toggles the hardware filter off. --list-all is the sibling.
    --list) LIST_REQUESTED=1 ;;
    --all) LIST_ALL=1 ;;
    --list-all) LIST_REQUESTED=1; LIST_ALL=1 ;;
    # --local: only the models YOU registered (catalog.sh / promote.py). Locality
    # is the entry's `origin` field, never the slug string — local slugs carry the
    # same <engine>/<name> shape as curated ones (#1202), so there is nothing in
    # the name to filter on.
    --local) LIST_REQUESTED=1; LIST_LOCAL=1; LIST_ALL=1 ;;
    # --explain <slug> [--json] is a deferred terminal action (like --list), so
    # `--explain X --json` and `--explain --json X` both work. The slug is the
    # next non-flag token; --json (below) toggles structured output.
    --explain)
      EXPLAIN_REQUESTED=1
      if [[ -n "${2:-}" && "$2" != --* ]]; then
        EXPLAIN_SLUG="$2"
        shift
      fi
      ;;
    # --json only modifies --explain. We record it so a standalone --json (no
    # --explain) still falls through to the same "Unknown flag" error as before
    # (preserved byte-for-byte below the loop).
    --json) EXPLAIN_JSON=1; JSON_FLAG_SEEN=1 ;;
    --defaults) defaults_view_standalone ;;
    --set-default)
      [[ -n "${2:-}" ]] || { echo "ERROR: --set-default needs a <slug> (e.g. vllm/dual)." >&2; exit 1; }
      set_default "$2"
      ;;
    --clear-default)
      [[ -n "${2:-}" ]] || { echo "ERROR: --clear-default needs a <model> (e.g. qwen3.6-27b)." >&2; exit 1; }
      clear_default "$2"
      ;;
    # #1465 — per-slug launch settings. Terminal actions: everything after the slug
    # is the KEY=VALUE (--set) or KEY (--unset) list.
    --set)
      [[ -n "${2:-}" && "$2" != --* ]] || { echo "ERROR: --set needs <slug> KEY=VALUE... (e.g. --set sgl/qwen38-27b-dual-fast KV_OFFLOAD_GB=64)." >&2; exit 1; }
      set_slug_settings "${@:2}"
      ;;
    --unset)
      [[ -n "${2:-}" && "$2" != --* ]] || { echo "ERROR: --unset needs <slug> KEY... (e.g. --unset sgl/qwen38-27b-dual-fast KV_OFFLOAD_GB)." >&2; exit 1; }
      unset_slug_settings "${@:2}"
      ;;
    --down) down_running; exit 0 ;;
    --no-wait) WAIT=0 ;;
    --force) FORCE=1 ;;
    --owui) OWUI_REGISTER=1 ;;          # back-compat: now the default
    --no-owui) OWUI_REGISTER=0 ;;       # skip OWUI sync entirely
    --*) echo "Unknown flag: $1"; exit 1 ;;
    *)
      if [[ -n "$VARIANT" ]]; then
        echo "ERROR: multiple variants supplied: '${VARIANT}' and '$1'" >&2
        exit 1
      fi
      VARIANT="$1"
      ;;
  esac
  shift
done

# --explain (possibly with --json) is a deferred terminal action — resolve it
# once after the whole arg vector is parsed, so token order doesn't matter. The
# slug may have landed in EXPLAIN_SLUG (caught next to --explain) or, if it was
# separated from --explain by --json, in VARIANT (the positional catch-all).
if [[ "$EXPLAIN_REQUESTED" -eq 1 ]]; then
  if [[ -z "$EXPLAIN_SLUG" && -n "$VARIANT" ]]; then
    EXPLAIN_SLUG="$VARIANT"
    VARIANT=""
  fi
  if [[ -z "$EXPLAIN_SLUG" ]]; then
    echo "ERROR: --explain needs a <slug> (e.g. vllm/dual). Add --json for structured output." >&2
    exit 1
  fi
  explain_variant "$EXPLAIN_SLUG" "$EXPLAIN_JSON"   # exits
fi
# --json only applies to --explain. A standalone --json reproduces the original
# "Unknown flag" rejection byte-for-byte (it used to hit the --* case).
if [[ "$JSON_FLAG_SEEN" -eq 1 ]]; then
  echo "Unknown flag: --json"; exit 1
fi

# --list (possibly with --all) is a terminal action — run it once, after the
# whole arg vector is parsed, so order doesn't matter.
if [[ "$LIST_REQUESTED" -eq 1 ]]; then
  list_variants   # exits
fi
# --all only makes sense alongside --list / --list-all.
if [[ "$LIST_ALL" -eq 1 ]]; then
  echo "ERROR: --all only applies to --list (try: bash scripts/switch.sh --list --all)." >&2
  exit 1
fi

[[ -n "$VARIANT" ]] || usage
VARIANT="$(resolve_default_variant "$VARIANT")"
# Before anything reads the GPU selection (the arch warning, the engine pin, the preflights).
apply_club3090_gpu_pin "$VARIANT"
# Explicit selection / pin of an off-arch default (e.g. beellama/dflash on a
# 4090) still launches — but warn loudly (#693). The curated default already
# steered away; this catches the deliberate-or-pinned case.
warn_if_default_arch_gated "$ROOT_DIR" "$VARIANT" "$(primary_sm_from_gpu_spec "$(switch_gpu_profile_spec 2>/dev/null || true)")"

resolve_ready_url "${VARIANT}"
# #1466 — settings still in this checkout (repo .env, gateway files): say once how to
# move them to ~/.config/club-3090. They keep working either way.
club_config_migrate_notice "${ROOT_DIR}" "[switch]"
check_variant "${VARIANT}"   # every refusal that doesn't need freed resources, BEFORE the teardown
# The teardown render (see down_running) advertises the model being loaded —
# LITELLM_BOOTING_PORT — so the gateway points at the new model (a retryable 500
# while it boots) instead of going routeless (a terminal 400 on `live`). The
# accurate render at ready corrects the name and key. If the switch dies before
# that render — a crash, or a boot that outlasts READY_TIMEOUT — this EXIT trap
# renders back to what actually answers, so a failed boot ends with a pruned
# gateway at the timeout. A scheduled detached waiter still renders when a slow
# boot comes up.
SWITCH_GATEWAY_OPTIMISTIC=1
switch_gateway_render_on_fail() {
  local rc=$?
  [[ "$rc" -ne 0 ]] || return 0
  bash "${ROOT_DIR}/scripts/lib/litellm-sync.sh" --quiet || true
}
trap switch_gateway_render_on_fail EXIT
down_running
up_variant "${VARIANT}"
[[ $WAIT -eq 1 ]] && wait_ready
[[ $WAIT -eq 1 ]] && warn_if_custom_ar_setup_failed
# --no-wait: the syncs below are skipped, so a detached waiter runs them (#1522).
[[ $WAIT -eq 0 ]] && schedule_post_ready_sync "${VARIANT_CONTAINER[$VARIANT]:-}"
# OWUI sync (default on; --no-owui to skip): surface the just-launched endpoint in
# Open WebUI's model picker AND prune club-owned connections that are no longer
# serving, so the picker matches reality. No-op if OWUI isn't running. Only
# meaningful once the server is ready — a not-yet-listening port would be pruned
# by its own liveness probe.
if [[ "$OWUI_REGISTER" -eq 1 && "$WAIT" -eq 1 ]]; then
  _owui_port="${READY_URL##*:}"; _owui_port="${_owui_port%%/*}"
  bash "$(dirname "$0")/lib/owui-register.sh" "$_owui_port" || true
fi
# Gateway sync: the LiteLLM route set follows what is serving, same contract as
# the OWUI picker above. Independent of OWUI — API clients (aider/opencode/
# agents) and the AI Studio path reach models through :4000, not the picker.
# Never fails a launch: the model is already up and serving by this point.
# LITELLM_PRIMARY_PORT keeps this model's route first, so `live` still names it when
# another model is serving too.
if [[ "$WAIT" -eq 1 ]]; then
  _primary_port="${READY_URL##*:}"; _primary_port="${_primary_port%%/*}"
  LITELLM_PRIMARY_PORT="$_primary_port" bash "$(dirname "$0")/lib/litellm-sync.sh" --quiet || true
fi
if [[ -n "${CLUB_ENGINE_API_KEY:-}" ]]; then   # the engine wants its key (engine-auth.sh, in wait_ready)
  echo "[switch] done. Try:  curl -s -H \"Authorization: Bearer \$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' ${VARIANT_CONTAINER[$VARIANT]:-<container>} | sed -n 's/^API_KEY=//p')\" ${READY_URL%/v1/models}/v1/models | jq ."
else
  echo "[switch] done. Try:  curl -s ${READY_URL%/v1/models}/v1/models | jq ."
fi
