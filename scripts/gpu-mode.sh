#!/bin/bash
# GPU/RAM Mode Switcher for AI Inference Stack
# Manages Docker containers to avoid GPU/RAM contention on dual-3090 setup
# Location: club-3090/scripts/gpu-mode.sh (symlinked to /usr/local/bin/gpu-mode)

set -e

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

# Repo root: auto-detected from this script's real location (resolving the
# /usr/local/bin/gpu-mode symlink on the reference rig), so the script is portable to
# any clone. Override with CLUB3090_DIR=... if needed.
CLUB3090_DIR="${CLUB3090_DIR:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)}"
COMPOSE_BASE="$CLUB3090_DIR/services"
# This script's own scripts/ dir, symlink resolved: the code gpu-mode runs (lib/,
# gateway-key.sh) comes from here. `dirname "${BASH_SOURCE[0]}"` alone is the
# symlink's dir when run as /usr/local/bin/gpu-mode, where no lib/ exists.
GPU_MODE_SCRIPTS="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"

# Settings for `sudo docker compose` (club-3090#1466). sudo strips the environment, so
# each compose call gets the resolved settings (your club-3090 config, then the repo
# .env; a variable already set in this shell wins) in a 0600 temp file passed as
# --env-file — built FRESH for every call, so a value saved earlier in this run
# (start_comfyui saves COMFYUI_ROOT) reaches the next one, and removed right after
# it. Not passed when nothing is configured, so compose keeps its own .env lookup.
# The loader is library code, so it comes from THIS script's tree; CLUB3090_DIR is
# only the clone whose settings (its legacy .env) are read.
# shellcheck source=lib/club-config.sh
. "$GPU_MODE_SCRIPTS/lib/club-config.sh"
# Compile-cache / KV-disk-tier dirs for model composes (#1466 phase 4). A partial copy of
# scripts/ without it (the gateway tests copy only what they exercise) keeps every
# compose on its in-repo defaults, which is what a plain `docker compose up` does.
if [ -f "$GPU_MODE_SCRIPTS/lib/engine-cache.sh" ]; then
    # shellcheck source=lib/engine-cache.sh
    . "$GPU_MODE_SCRIPTS/lib/engine-cache.sh"
else
    club_engine_cache_env() { :; }
fi
# The club3090.slug label for model composes (COMPOSE_SLUG=<slug> compose_at …): the
# same override switch.sh adds, so a mode and a switch.sh launch of one slug produce
# the same compose config and neither recreates the other's container.
if [ -f "$GPU_MODE_SCRIPTS/lib/slug-label.sh" ]; then
    # shellcheck source=lib/slug-label.sh
    . "$GPU_MODE_SCRIPTS/lib/slug-label.sh"
else
    club_slug_label_override() { :; }
fi
# A second models folder (MODEL_DIR_2), used as switch.sh uses it.
if [ -f "$GPU_MODE_SCRIPTS/lib/model-dirs.sh" ]; then
    # shellcheck source=lib/model-dirs.sh
    . "$GPU_MODE_SCRIPTS/lib/model-dirs.sh"
else
    club_second_dir() { :; }
    club_second_dir_use() { :; }
    club_model_paths() { local root="$1"; shift; printf '%s\n' "${@/#/${root}/}"; }
    club_second_dir_override() { :; }
fi
# Studio paths YOU exported, captured BEFORE comfyui-paths.sh (below) exports its derived
# ones: passed through sudo on every compose call, so a one-run override reaches the
# containers without being saved. Derived values are not passed — the saved value, else
# the compose's default, applies — so a hand-set COMFYUI_ROOT in your settings is never
# overridden by a derivation.
GPU_MODE_SHELL_ENV=()
for _v in COMFYUI_ROOT COMFYUI_OUTPUT_DIR; do
    [ -n "${!_v:-}" ] && GPU_MODE_SHELL_ENV+=("$_v=${!_v}")
done
unset _v
# ComfyUI/studio paths derive from MODEL_DIR (see services/comfyui/comfyui-paths.sh) so the
# ai-studio scene's compose mounts + missing-model check match wherever the user keeps models.
if [ -f "$COMPOSE_BASE/comfyui/comfyui-paths.sh" ]; then
    # shellcheck disable=SC1091
    . "$COMPOSE_BASE/comfyui/comfyui-paths.sh"
fi
# Post-PR-A (<quant>/ layer): dual composes live under <topology>/<quant>/.
# Point each var at the quant dir so `compose_at` cd's into it — mount-safe,
# the same invocation switch.sh uses (project dir = compose-file dir).
#
# The dirs are REGISTRY-DERIVED (dirname of each slug's compose_path) so they
# cannot drift from the catalog when a quant layout moves; the historical
# literals remain as last-resort fallbacks for rigs where the registry can't
# be consulted. Cost: one shared registry emit (~1s) per invocation, cached —
# show_status's port lookups reuse the same cached file.
if [ -f "$CLUB3090_DIR/scripts/lib/registry-lookup.sh" ]; then
    # shellcheck disable=SC1091
    . "$CLUB3090_DIR/scripts/lib/registry-lookup.sh"
fi
REGISTRY_LOOKUP_ROOT="$CLUB3090_DIR"

# _dir_from_registry <slug> <literal-fallback-dir> — dirname of the slug's
# registered compose_path when that resolves to a real directory under the
# repo, else the fallback verbatim.
_dir_from_registry() {
    local slug="$1" fallback="$2" rel=""
    if declare -F registry_lookup_compose_path >/dev/null 2>&1; then
        rel="$(registry_lookup_compose_path "$slug" 2>/dev/null || true)"
        rel="${rel%/*}"   # strip the yml basename → quant dir ("yml" w/o slash fails the -d below)
    fi
    if [[ -n "$rel" && -d "$CLUB3090_DIR/$rel" ]]; then
        printf '%s\n' "$CLUB3090_DIR/$rel"
    else
        printf '%s\n' "$fallback"
    fi
}

DUAL_27B_DIR="$(_dir_from_registry vllm/dual "$CLUB3090_DIR/models/qwen3.6-27b/vllm/compose/dual/autoround-int4")"
GEMMA_DUAL_DIR="$(_dir_from_registry vllm/gemma-bf16-mtp "$CLUB3090_DIR/models/gemma-4-31b/vllm/compose/dual/autoround-int4")"
GEMMA_31B_DUAL_DIR="$(_dir_from_registry vllm/gemma-31b-dual "$CLUB3090_DIR/models/gemma-4-31b/vllm/compose/dual/qat-awq-int4")"   # current dual default (vllm/gemma-31b-dual); autoround-int4/int8.yml deprecated 07-02

# Gemma 4 12B (gemma4_unified arch) — AutoRound INT8 weights + bf16 KV + MTP, single-card vLLM on the
# vllm-stable pin (:8038, served gemma-4-12b-int8).
GEMMA_12B_DIR="$(_dir_from_registry vllm/gemma-12b-single-int8-mtp "$CLUB3090_DIR/models/gemma-4-12b/vllm/compose/single/autoround-int8")"

# Qwen3.6-35B-A3B MoE (3B active / 35B total) — AutoRound INT4 + fp8 KV, 262K + vision (TP=2).
A3B_DUAL_DIR="$(_dir_from_registry vllm/qwen-35b-a3b-dual "$CLUB3090_DIR/models/qwen3.6-35b-a3b/vllm/compose/dual/autoround-int4")"

# Qwen3.6-40B-Deckard: uncensored dense 40B, Q6_K GGUF + embedded MTP head,
# layer-split across both cards (llama.cpp). Dual-only — see `gpu-mode deckard`.
DECKARD_DIR="$(_dir_from_registry llamacpp/deckard40B-dual-mtp "$CLUB3090_DIR/models/qwen3.6-40b-deckard/llama-cpp/compose/dual/piehsoft-q6k")"

# DiffusionGemma 26B-A4B — vLLM's first dLLM (TP=2, official :gemma image + 3 fix-mounts).
# Dual-only (both cards); served via the catalog slug vllm/diffusiongemma-dual (the dgemma scene was removed). 🧪
DGEMMA_DIR="$(_dir_from_registry vllm/diffusiongemma-dual "$CLUB3090_DIR/models/diffusiongemma-26b-a4b/vllm/compose/dual/fp8")"
# (gemma-4-12b chat brain retired from the studio 2026-06-23 — ai-studio uses the qwen
#  director only. Weights kept on disk; gemma stays a core model via `gpu-mode gemma-31b`.)

# Estate planner state file (v0.7.0+). Instances booted via launch.sh --estate
# or --estate-file are tracked here and persist via Docker `restart:
# unless-stopped`, so they DO survive a plain mode-switch unless explicitly
# torn down via launch.sh --down-estate. mode_off uses this path to clean
# them up alongside the older vLLM/Gemma/ComfyUI services.
ESTATE_YAML="${HOME}/.club3090/estate.yml"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# LAN IP for the URLs printed by the mode banners below — via the shared c3_lan_ip helper
# (prefers LAN over docker bridges; LANIP=-overridable), so it can't drift from setup-ai-
# studio.sh. Falls back to 'localhost' so a fresh clone never prints the rig's IP (#504).
LANIP="${LANIP:-$(c3_lan_ip 2>/dev/null || true)}"
LANIP="${LANIP:-localhost}"

# Standard supporting services living under $CLUB3090_DIR/services.
# Ollama removed 2026-06-22 (dropped from serving 2026-05-10 — Qwen/Gemma route
# through LiteLLM directly; the unused services/ollama/ compose dir was deleted).
SERVICES=(openwebui litellm qdrant searxng spark-dashboard)

# Run a docker compose command in any directory, with optional -f override.
# Args: <dir> <action> [compose_file]
#
# Passes --env-file $CLUB3090_COMPOSE_ENV_FILE (the resolved settings, see the
# top of this file) whenever anything is configured, so ${MODEL_DIR} (and other
# repo-level vars) resolve correctly regardless of which compose dir we're cd'd
# into. Without it, docker compose only auto-loads .env from the compose file's
# own directory and falls back to the relative-path default
# `../../../../../models-cache` (mostly empty).
#
# stderr is preserved (no 2>/dev/null) so real errors surface.
compose_at() {
    compose_at_env "$1" "$2" "${3:-docker-compose.yml}"
}

# #715 gap 4 — start-failure tracking. start_* helpers used to swallow a failed
# `compose up` ('… || echo "failed"' returns 0), so every mode printed "failed"
# per-service yet exited 0 and the caller declared the scene ready (#686). Each
# start site now RECORDS its failure; the dispatch tail prints a summary and
# exits 1 when any service failed. Failures don't abort mid-scene (a partial
# scene beats an aborted one) — they just can't masquerade as success anymore.
FAILED_SERVICES=()
c3_mark_start_failure() { FAILED_SERVICES+=("$1"); }

# Like compose_at, but injects per-invocation env assignments that survive `sudo`.
# `sudo docker compose` sanitizes the caller's environment, so vars set in the shell
# don't reach compose interpolation — pass them as leading `VAR=val` args to the
# command instead (`sudo VAR=val docker compose ...`).
# Args: <dir> <action> <file> [VAR=val ...]
compose_at_env() {
    local dir=$1 action=$2 file=$3; shift 3
    # The caller's assignments come last, so they win over the exported studio paths.
    local envs=("${GPU_MODE_SHELL_ENV[@]}" "$@")
    [ -f "$dir/$file" ] || return 0
    local env_args=() rc=0 CLUB3090_COMPOSE_ENV_FILE
    CLUB3090_COMPOSE_ENV_FILE="$(club_config_compose_env_file "$CLUB3090_DIR" 2>/dev/null || true)"
    if [ -s "$CLUB3090_COMPOSE_ENV_FILE" ]; then
        env_args=(--env-file "$CLUB3090_COMPOSE_ENV_FILE")
    fi
    # #1466 4a/4b — the compile-cache / KV-disk-tier dirs, computed HERE, as you: sudo drops
    # HOME, and docker would create a missing dir as root. Rendered the way sudo will see it
    # (--clean-env: only the env file and these assignments), so the image key matches the
    # image compose runs. Prints nothing for a compose that mounts neither.
    if [[ "$action" == up* ]]; then
        local _ec
        while IFS= read -r _ec; do envs+=("$_ec"); done < <(club_engine_cache_env "$dir" "$file" \
            --root "$CLUB3090_DIR" --compose-bin "docker compose" --docker "sudo docker" --clean-env \
            "${env_args[@]}" -- "${envs[@]}")
    fi
    local label_args=()
    if [[ "$action" == up* && -n "${COMPOSE_SLUG:-}" ]]; then
        local _lo
        _lo="$(club_slug_label_override "$COMPOSE_SLUG" "$dir/$file" "$CLUB3090_DIR")"
        [ -n "$_lo" ] && label_args=(-f "$_lo")
    fi
    # Models on the second disk (MODEL_DIR_2): model composes, and the studio's that read MODEL_DIR.
    if [[ "$action" == up* && -n "$(club_second_dir)" ]] && command grep -q 'MODEL_DIR' "$dir/$file"; then
        local _mo
        if ! { club_second_dir_use "[gpu-mode]" && _mo="$(club_second_dir_override "$dir/$file")"; }; then
            rm -f "$CLUB3090_COMPOSE_ENV_FILE"
            return 1
        fi
        [ -n "$_mo" ] && label_args+=(-f "$_mo")
    fi
    (cd "$dir" && sudo "${envs[@]}" docker compose "${env_args[@]}" -f "$file" "${label_args[@]}" $action) || rc=$?
    rm -f "$CLUB3090_COMPOSE_ENV_FILE"
    return "$rc"
}

# Standard service helpers (look in $COMPOSE_BASE/<service>)
compose_cmd() {
    compose_at "$COMPOSE_BASE/$1" "$2"
}

start_service() {
    # litellm mounts services/litellm/config.runtime.yaml, which is GITIGNORED —
    # render it first or docker creates a DIRECTORY at that path for the missing
    # bind source and the proxy fails to parse its config. This is also the
    # bootstrap on a fresh checkout. --no-restart: we are about to start it.
    if [[ "$1" == "litellm" ]]; then
        bash "$GPU_MODE_SCRIPTS/lib/litellm-sync.sh" --no-restart --quiet || true
    fi
    if ! backup_before_new_version "$1"; then
        c3_mark_start_failure "$1 (backup)"
        return 0
    fi
    printf "  ${GREEN}▲${NC} Starting %-12s" "$1..."
    if [[ "$1" == "litellm" ]]; then
        compose_litellm_up "up -d" && echo "done" || { echo "failed"; c3_mark_start_failure "$1"; }
    elif compose_cmd "$1" "up -d"; then
        echo "done"
        note_started_version
    else
        echo "failed"; c3_mark_start_failure "$1"
    fi
    if [[ "$1" == "litellm" && "$(_gateway_key)" == "$GATEWAY_DEFAULT_KEY" ]]; then
        echo -e "  ${YELLOW}⚠ The gateway is on the public default key — anyone on your network can use it: bash $CLUB3090_DIR/scripts/gateway-key.sh rotate --apply${NC}"
    fi
}

# Start the gateway with the keys this rig's own routes use (club-3090#1466). They are
# saved in secrets.env, which the gateway does not get whole: litellm_local.py writes
# just the keys a route names to a 0600 temp file, and compose loads it through
# CLUB3090_LITELLM_ROUTE_KEYS (services/litellm/docker-compose.yml). The file's PATH
# rides sudo's argv, like the studio paths above; the keys never do. Removed as soon
# as compose returns: it reads an env_file only when it creates the container.
# Args: <compose action>, e.g. "up -d"
compose_litellm_up() {
    local keys="" rc=0
    if [ -f "$GPU_MODE_SCRIPTS/lib/litellm_local.py" ]; then
        keys="$(python3 "$GPU_MODE_SCRIPTS/lib/litellm_local.py" route-keys-file --root "$CLUB3090_DIR" || true)"
    fi
    compose_at_env "$COMPOSE_BASE/litellm" "$1" docker-compose.yml ${keys:+"CLUB3090_LITELLM_ROUTE_KEYS=$keys"} || rc=$?
    if [ -n "$keys" ]; then rm -f "$keys"; fi
    return "$rc"
}

# The key the gateway gets from compose (club-3090#1467): LITELLM_MASTER_KEY as it
# goes into the --env-file above — the stored value, or the shell's when a config
# file also sets it — else the compose's public default. A key set ONLY in the shell
# is not in that file, and sudo strips the shell, so compose falls back to the
# default there too. Never printed.
GATEWAY_DEFAULT_KEY="sk-litellm-master-key"
_gateway_key() {
    local k
    k="$(club_config_resolve "$CLUB3090_DIR" 2>/dev/null | awk -F'\t' '$1 == "LITELLM_MASTER_KEY" { print $3; exit }')"
    printf '%s\n' "${k:-$GATEWAY_DEFAULT_KEY}"
}

stop_service() {
    printf "  ${RED}▼${NC} Stopping %-12s" "$1..."
    compose_cmd "$1" "down" && echo "done" || echo "skipped"
}

# ── Support-service image drift (#1436 follow-up) ────────────────────────────
# A `git pull` that bumps a service's pinned image changes nothing that is
# already running: only `docker compose up -d` recreates a container on the new
# image. switch.sh (its LiteLLM sync uses `docker restart`), reboots and
# `restart: unless-stopped` all keep the OLD image. `status` reports the drift;
# `upgrade` fixes it.
#
# service_image_rows prints one TAB-separated row per support service:
#   <service> <container> <state> <pinned image> <running image>
# state: current | drift | stopped. The pin comes from `docker compose config`
# (so ${VAR:-default} image lines resolve, with the same .env gpu-mode uses);
# the running image is the container's own Config.Image.
# docker for the read-only drift checks: plain `docker` when the user can reach
# the daemon, else sudo. SVC_SUDO_FLAGS=-n (set by update.sh) keeps sudo from
# prompting when this runs outside an interactive gpu-mode command.
_svc_docker() {
    if docker info >/dev/null 2>&1; then docker "$@"; else sudo ${SVC_SUDO_FLAGS:-} docker "$@"; fi
}

# Args: the services to list; none = all of them.
service_image_rows() {
    local svc dir env_args=() cfg pinned cname running state svcs=("$@")
    [ "${#svcs[@]}" -gt 0 ] || svcs=("${SERVICES[@]}")
    local CLUB3090_COMPOSE_ENV_FILE
    CLUB3090_COMPOSE_ENV_FILE="$(club_config_compose_env_file "$CLUB3090_DIR" 2>/dev/null || true)"
    [ -s "$CLUB3090_COMPOSE_ENV_FILE" ] && env_args=(--env-file "$CLUB3090_COMPOSE_ENV_FILE")
    for svc in "${svcs[@]}"; do
        dir="$COMPOSE_BASE/$svc"
        [ -f "$dir/docker-compose.yml" ] || continue
        cfg=$(cd "$dir" && docker compose "${env_args[@]}" -f docker-compose.yml config --format json 2>/dev/null) || continue
        read -r pinned cname < <(printf '%s' "$cfg" | python3 -c '
import json, sys
svc = next(iter(json.load(sys.stdin)["services"].values()))
print(svc.get("image") or "-", svc.get("container_name") or "-")' 2>/dev/null) || continue
        [ -n "$pinned" ] && [ "$pinned" != "-" ] || continue
        # `|| true`: gpu-mode runs under `set -e`, and a service whose container was
        # never created makes inspect exit 1 — that must read as "stopped", not end the loop.
        running=$(_svc_docker inspect "$cname" --format '{{.Config.Image}}' 2>/dev/null || true)
        if [ -z "$running" ] || [ "$(_svc_docker inspect "$cname" --format '{{.State.Running}}' 2>/dev/null || true)" != "true" ]; then
            state=stopped
        elif [ "$running" = "$pinned" ]; then
            state=current
        else
            state=drift
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$svc" "$cname" "$state" "$pinned" "${running:--}"
    done
    rm -f "$CLUB3090_COMPOSE_ENV_FILE"
}

show_service_images() {
    echo -e "${CYAN}═══ Service Images ═══${NC}"
    local svc cname state pinned running behind=0
    while IFS=$'\t' read -r svc cname state pinned running; do
        case "$state" in
            current) echo -e "  ${GREEN}✓${NC} $(printf '%-16s' "$svc") $pinned" ;;
            drift)   echo -e "  ${YELLOW}⚠${NC} $(printf '%-16s' "$svc") running $running → pinned $pinned"; behind=$((behind + 1)) ;;
            stopped) echo -e "  - $(printf '%-16s' "$svc") not running (pinned $pinned)" ;;
        esac
    done < <(service_image_rows)
    if [ "$behind" -gt 0 ]; then
        echo -e "  ${YELLOW}→ ${behind} running service(s) behind their pinned image: run 'gpu-mode upgrade'${NC}"
    fi
    # Gateway request logging writes full prompts and replies; say so while it is on
    # so it isn't left on by accident (scripts/litellm-log.sh; off by default).
    local llog
    llog=$( { _svc_docker inspect litellm --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null || true; } \
            | sed -n 's/^LITELLM_LOG=//p' | head -1)
    if [ -n "$llog" ]; then
        echo -e "  ${YELLOW}⚠ LiteLLM request logging is ON (LITELLM_LOG=${llog}) — full prompts are logged: bash $CLUB3090_DIR/scripts/litellm-log.sh off${NC}"
    fi
}

# Back up a named docker volume to $CLUB3090_DIR/backups/ (gitignored). tar runs
# inside the given image (it must have tar; qdrant's does, without gzip), and
# the stream is compressed on the host. -S keeps sparse files small. Prints the
# file; on any failure removes the partial one and returns 1 (pipefail: gzip
# writes a valid empty archive when tar dies, which would pass for a backup).
# Args: <volume> <image> <label> [extra tar args ...]
backup_volume() {
    local volume=$1 image=$2 label=$3; shift 3
    local dest="$CLUB3090_DIR/backups/${label}-$(date +%Y%m%d-%H%M%S).tar.gz"
    mkdir -p "$CLUB3090_DIR/backups" || return 1
    if (set -o pipefail; umask 077   # chats and API keys: readable by you only
        sudo docker run --rm --entrypoint tar -v "${volume}:/data:ro" "$image" "$@" -cSf - -C /data . | gzip > "$dest"); then
        echo "$dest"
    else
        rm -f "$dest"
        return 1
    fi
}

# ── Open WebUI and Qdrant: back up the data before a different version opens it ─
# A newer Open WebUI or Qdrant converts its data the first time it starts, one way,
# and EVERY gpu-mode scene starts both on whatever image their compose pins now. So
# this sits in start_service, not only in `upgrade`.
#
# "A different version" means the container's image is not the pin. `gpu-mode off`
# deletes the container, so the image of the last start is also kept in backups/
# (BK_RECORD below); with neither, the version is unknown and the volume is backed up
# once. No volume, or nothing in it yet: nothing to back up.
# GPU_MODE_NO_BACKUP=1, or `upgrade --no-backup`, skips the backup.

# What a service has to lose; returns 1 for a service with no such data.
#   BK_NAME    for messages                 BK_LABEL  the backup's file name
#   BK_TARGET  the data folder in the container, where its volume is mounted
#   BK_HAS     a `test` on the volume (at /data) that is true once there is data
#   BK_SKIP    left out of the backup       BK_RECORD the last start's image
backup_spec() {
    case "$1" in
        openwebui)
            BK_NAME="Open WebUI" BK_LABEL=open-webui-data BK_TARGET=/app/backend/data
            BK_HAS=(-s /data/webui.db)
            # the downloaded embedding and speech models: gigabytes, fetched again when missing
            BK_SKIP=(--exclude=./cache/embedding/models --exclude=./cache/whisper/models)
            BK_RECORD="$CLUB3090_DIR/backups/.open-webui-image" ;;
        qdrant)
            BK_NAME="Qdrant" BK_LABEL=qdrant-data BK_TARGET=/qdrant/storage
            BK_HAS=(-d /data/collections)
            BK_SKIP=()
            BK_RECORD="$CLUB3090_DIR/backups/.qdrant-image" ;;
        *) return 1 ;;
    esac
}
BK_PINNED=""   # set by the check, read by note_started_version after the start; empty = nothing to note

# The name of the docker volume a service's compose mounts at a folder: <service> <folder>
_data_volume() {
    local env_args=() CLUB3090_COMPOSE_ENV_FILE
    CLUB3090_COMPOSE_ENV_FILE="$(club_config_compose_env_file "$CLUB3090_DIR" 2>/dev/null || true)"
    [ -s "$CLUB3090_COMPOSE_ENV_FILE" ] && env_args=(--env-file "$CLUB3090_COMPOSE_ENV_FILE")
    (cd "$COMPOSE_BASE/$1" && docker compose "${env_args[@]}" -f docker-compose.yml config --format json 2>/dev/null) \
        | python3 -c '
import json, sys
cfg = json.load(sys.stdin)
svc = next(iter(cfg["services"].values()))
for v in svc.get("volumes") or []:
    if v.get("type") == "volume" and v.get("target") == sys.argv[1]:
        print((cfg.get("volumes") or {}).get(v["source"], {}).get("name") or v["source"])' "$2" 2>/dev/null || true
    rm -f "$CLUB3090_COMPOSE_ENV_FILE"
}

# Returns 1 when the backup was needed and failed: the caller must not start the new version.
backup_before_new_version() {
    local svc=$1 cname="" state="" pinned="" running="" last="" volume image rc=0 backup
    BK_PINNED=""
    backup_spec "$svc" || return 0
    IFS=$'\t' read -r _ cname state pinned running < <(service_image_rows "$svc") || true
    BK_PINNED="$pinned"
    [ -n "$pinned" ] || return 0            # the compose can't be read: `up` reports that itself
    [ "$running" != "$pinned" ] || return 0
    if [ "$running" = "-" ]; then
        last="$(cat "$BK_RECORD" 2>/dev/null || true)"
        [ "$last" != "$pinned" ] || return 0
        image="$pinned"
    else
        last="$running"; image="$running"
    fi
    [ "${GPU_MODE_NO_BACKUP:-0}" != "1" ] || return 0
    volume="$(_data_volume "$svc" "$BK_TARGET")"
    [ -n "$volume" ] && sudo docker volume inspect "$volume" >/dev/null 2>&1 || return 0
    sudo docker run --rm --entrypoint test -v "${volume}:/data:ro" "$image" "${BK_HAS[@]}" || rc=$?
    [ "$rc" -ne 1 ] || return 0             # nothing in it yet (any other code: docker could not look)

    echo -e "  ${YELLOW}■${NC} $BK_NAME moves from ${last:-an unknown version} to $pinned, which can convert its data one way."
    printf "  ${YELLOW}■${NC} Backing up %-10s" "$svc..."
    # Stopped first, so no file is mid-write.
    if [ "$state" = "drift" ]; then sudo docker stop "$cname" >/dev/null 2>&1 || true; fi
    if [ "$rc" -eq 0 ] && backup="$(backup_volume "$volume" "$image" "$BK_LABEL" "${BK_SKIP[@]}")"; then
        echo "done → $backup"
        return 0
    fi
    echo "FAILED — not starting $pinned"
    if [ "$state" = "drift" ]; then
        sudo docker start "$cname" >/dev/null 2>&1 && echo "    $BK_NAME is back on $running."
    fi
    echo "    To start it without a backup: GPU_MODE_NO_BACKUP=1 gpu-mode <mode>"
    return 1
}

# Remember which image has opened the data of the service that just started (see BK_RECORD).
note_started_version() {
    [ -n "$BK_PINNED" ] || return 0
    [ "$(cat "$BK_RECORD" 2>/dev/null || true)" != "$BK_PINNED" ] || return 0
    { mkdir -p "$(dirname "$BK_RECORD")" && printf '%s\n' "$BK_PINNED" > "$BK_RECORD"; } 2>/dev/null || true
}

mode_upgrade() {
    if [ "${1:-}" = "--no-backup" ]; then
        GPU_MODE_NO_BACKUP=1   # read by start_service, which backs up Open WebUI and Qdrant
    fi
    echo -e "${CYAN}═══ Upgrade support services to their pinned images ═══${NC}"
    echo "Recreates RUNNING support services whose image differs from the compose pin."
    echo "Stopped services are left alone: they pick up the pin the next time a mode starts them."
    echo ""
    local svc cname state pinned running drifted=()
    while IFS=$'\t' read -r svc cname state pinned running; do
        case "$state" in
            current) echo -e "  ${GREEN}✓${NC} $(printf '%-16s' "$svc") already on $pinned" ;;
            stopped) echo -e "  - $(printf '%-16s' "$svc") not running — nothing to do" ;;
            drift)   echo -e "  ${YELLOW}⚠${NC} $(printf '%-16s' "$svc") $running → $pinned"; drifted+=("$svc|$cname|$running") ;;
        esac
    done < <(service_image_rows)
    echo ""
    if [ "${#drifted[@]}" -eq 0 ]; then
        echo "Nothing to upgrade."
        return 0
    fi
    local entry
    for entry in "${drifted[@]}"; do
        IFS='|' read -r svc cname running <<< "$entry"
        start_service "$svc"
    done
    echo ""
    show_service_images
}

# `gpu-mode gateway` (club-3090#1467): recreate ONLY the LiteLLM gateway, the way every
# mode starts it — routes re-rendered first, then `compose_litellm_up`, so the settings
# (the gateway key in secrets.env above all) reach compose through the per-call
# --env-file, and the routes' own keys through CLUB3090_LITELLM_ROUTE_KEYS.
# This is the restart `gateway-key.sh rotate --apply` needs: no model is started or
# stopped. --force-recreate, because a container keeps the environment it was created
# with and reads config.runtime.yaml only at start, so a plain `up -d` can leave the old
# key or routes in place. Starts the gateway if it was stopped. Request logging
# (scripts/litellm-log.sh) comes back off, as after any start. Waits for
# /health/liveliness (GPU_MODE_GATEWAY_WAIT_S, default 120) at CLUB3090_GATEWAY_URL
# (default http://127.0.0.1:4000), then prints gateway-key.sh status.
mode_gateway() {
    local url="${CLUB3090_GATEWAY_URL:-http://127.0.0.1:4000}" limit="${GPU_MODE_GATEWAY_WAIT_S:-120}" waited=0
    url="${url%/}"; url="${url%/v1}"
    echo -e "${CYAN}═══ Recreating the LiteLLM gateway ═══${NC}"
    echo "Recreates ONLY the litellm container, with your current settings (the gateway key included)."
    echo "No model is started or stopped."
    echo ""
    if [ ! -f "$COMPOSE_BASE/litellm/docker-compose.yml" ]; then
        echo -e "  ${RED}✗ no $COMPOSE_BASE/litellm/docker-compose.yml${NC}" >&2
        c3_mark_start_failure "litellm"; return 0
    fi
    printf "  ${GREEN}▲${NC} Rendering the gateway's routes..."
    if bash "$GPU_MODE_SCRIPTS/lib/litellm-sync.sh" --no-restart --quiet; then
        echo "done"
    else
        echo "failed — starting with the routes already on disk"
    fi
    printf "  ${GREEN}▲${NC} Recreating %-12s" "litellm..."
    if ! compose_litellm_up "up -d --force-recreate"; then
        echo "failed"; c3_mark_start_failure "litellm"; return 0
    fi
    echo "done"
    printf "  ${GREEN}◔${NC} Waiting for %s/health/liveliness..." "$url"
    until curl -sf -m 2 -o /dev/null "$url/health/liveliness" 2>/dev/null; do
        if [ "$waited" -ge "$limit" ]; then
            echo "no answer after ${limit}s"
            echo -e "  ${RED}✗ The gateway did not come up.${NC} Inspect: sudo docker logs litellm" >&2
            c3_mark_start_failure "litellm (not answering)"; return 0
        fi
        sleep 2; waited=$((waited + 2))
    done
    echo "up"
    echo ""
    CLUB3090_DIR="$CLUB3090_DIR" CLUB3090_GATEWAY_URL="$url" bash "$GPU_MODE_SCRIPTS/gateway-key.sh" status || true
}

# Project-specific helpers
start_27b_dual_mtp() {
    printf "  ${GREEN}▲${NC} Starting 27b-dual-mtp..."
    COMPOSE_SLUG=vllm/dual compose_at "$DUAL_27B_DIR" "up -d" fp8-mtp.yml && echo "done" || { echo "failed"; c3_mark_start_failure "27b-dual-mtp"; }
}
stop_27b_dual_mtp() {
    printf "  ${RED}▼${NC} Stopping 27b-dual-mtp..."
    compose_at "$DUAL_27B_DIR" "down" fp8-mtp.yml && echo "done" || echo "skipped"
}

# Stop the 27b dual scene before starting another. The dflash / dflash-noviz / turbo
# variants it also stopped were retired with their composes (#280), and compose_at
# skips a missing file, so their helpers only printed a "done" for nothing.
stop_all_27b() {
    stop_27b_dual_mtp
}

# Qwen3.6-35B-A3B (MoE, 3B active / 35B total) dual-card vLLM — production slug
# vllm/qwen-35b-a3b-dual (AutoRound INT4 + fp8 KV + 262K + vision, :8051).
start_35b_a3b_dual() {
    printf "  ${GREEN}▲${NC} Starting 35b-a3b-dual..."
    COMPOSE_SLUG=vllm/qwen-35b-a3b-dual compose_at "$A3B_DUAL_DIR" "up -d" fp8.yml && echo "done" || { echo "failed"; c3_mark_start_failure "35b-a3b-dual"; }
}
stop_35b_a3b_dual() {
    printf "  ${RED}▼${NC} Stopping 35b-a3b-dual..."
    compose_at "$A3B_DUAL_DIR" "down" fp8.yml && echo "done" || echo "skipped"
}

# Gemma 4 12B single-card vLLM (AutoRound INT8 + MTP n=4).
start_gemma_12b() {
    printf "  ${GREEN}▲${NC} Starting gemma-12b..."
    COMPOSE_SLUG=vllm/gemma-12b-single-int8-mtp compose_at "$GEMMA_12B_DIR" "up -d" mtp.yml && echo "done" || { echo "failed"; c3_mark_start_failure "gemma-12b"; }
}
stop_gemma_12b() {
    printf "  ${RED}▼${NC} Stopping gemma-12b..."
    compose_at "$GEMMA_12B_DIR" "down" mtp.yml && echo "done" || echo "skipped"
}

# --- ComfyUI (image / video generation) -------------------------------------
# GPU-bound — mutex with all vLLM / SGLang / llama-server LLM serving.
start_comfyui() {
    printf "  ${GREEN}▲${NC} Starting comfyui..."
    # Save the derived COMFYUI_ROOT (+ COMFYUI_OUTPUT_DIR) to your club-3090 settings
    # (club3090.env, #1481) unless one is saved already, so the per-call settings file
    # compose_at passes as --env-file mounts the SAME tree the downloads went into (not the
    # /mnt default) on any rig whose MODEL_DIR isn't /mnt — #510/#530.
    type c3_persist_comfy_root >/dev/null 2>&1 && c3_persist_comfy_root || true
    # Pre-create the bind-mount sources USER-OWNED before sudo docker can root-own
    # them (#715 gap 1); a damaged (root-owned) tree fails loud with the chown fix.
    if type c3_precreate_comfy_mounts >/dev/null 2>&1 && ! c3_precreate_comfy_mounts; then
        echo "failed"; c3_mark_start_failure "comfyui"; return 0
    fi
    compose_at "$COMPOSE_BASE/comfyui" "up -d" && echo "done" || { echo "failed"; c3_mark_start_failure "comfyui"; }
}
stop_comfyui() {
    printf "  ${RED}▼${NC} Stopping comfyui..."
    compose_at "$COMPOSE_BASE/comfyui" "down" && echo "done" || echo "skipped"
}

# Video-studio sidecars: the always-on media gallery (:8189) and the prompt
# "director" LLM (:8090, GPU0). See services/studio/ + docs/ai-studio/video.md.
start_studio_gallery() {
    printf "  ${GREEN}▲${NC} Starting studio-gallery (:8189)..."
    compose_at "$COMPOSE_BASE/studio/gallery" "up -d" && echo "done" || { echo "failed"; c3_mark_start_failure "studio-gallery"; }
}
# Director placement lever — STUDIO_DIRECTOR_DEVICE (gpu0|gpu1|cpu) from the rig .env, set by
# c3's Settings "Director placement" field (default gpu0). gpu0 = ~4.6 GB on GPU0 (fast craft,
# coexists with the image lanes); gpu1 = GPU1 (NOT during a video render — GPU1 is the DiT donor);
# cpu = frees GPU0 for long single-card video, but craft is ~single-digit tok/s. See video.md.
_director_device() {
    local d=gpu0 v
    v="$(club_config_get STUDIO_DIRECTOR_DEVICE "$CLUB3090_DIR" 2>/dev/null || true)"
    v="${v//[[:space:]]/}"
    [ -n "$v" ] && d="$v"
    echo "$d"
}
start_studio_director() {
    local dev ngl cvd gpu label think_args
    dev=$(_director_device)
    # think_args empty on GPU: thinking stays ON (fast there, richer craft; the trace lands in
    # reasoning_content so `content` is still clean). On CPU a full <think> trace dominates the
    # ~14 tok/s latency, so disable it — '--reasoning off' sets the template's enable_thinking=false
    # (this 'Aggressive' fine-tune ignores /no_think and --reasoning-budget 0, but honors this).
    think_args=""
    case "$dev" in
        cpu)  ngl=0;  cvd="";  gpu=0; think_args="--jinja --reasoning off"
              label="CPU — thinking OFF for latency, ~14 tok/s craft" ;;
        gpu1) ngl=99; cvd=1;   gpu=1; label=":8090, GPU1" ;;
        *)    ngl=99; cvd=0;   gpu=0; label=":8090, GPU0" ;;
    esac
    printf "  ${GREEN}▲${NC} Starting studio-director ($label)..."
    compose_at_env "$COMPOSE_BASE/studio/enhancer" "up -d" docker-compose.yml \
        "DIRECTOR_NGL=$ngl" "STUDIO_DIRECTOR_CUDA=$cvd" "STUDIO_DIRECTOR_GPU=$gpu" "DIRECTOR_THINK_ARGS=$think_args" \
        && echo "done" || { echo "failed"; c3_mark_start_failure "studio-director"; }
}
stop_studio_director() {
    printf "  ${RED}▼${NC} Stopping studio-director..."
    compose_at "$COMPOSE_BASE/studio/enhancer" "down" && echo "done" || echo "skipped"
}
# Free a GPU-resident director before a GPU-heavy LLM scene claims the cards. A CPU-placed
# director uses no GPU, so it STAYS UP across scenes — the always-on uncensored model in OWUI.
_director_evict_if_gpu() {
    [ "$(_director_device)" != "cpu" ] && stop_studio_director
}
# `docker compose down` returns before CUDA actually releases the GPU memory, so the
# next model scene can boot into not-yet-freed VRAM and hit vLLM's free-memory check
# (club-3090 #535: ai-studio → gemma). Poll until total used-VRAM stops falling (or a
# timeout) so the incoming model sees the freed memory.
wait_gpu_vram_settle() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    local timeout="${1:-20}" prev="" cur stable=0 waited=0 noted=0
    while [ "$waited" -lt "$timeout" ]; do
        cur=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END{print s+0}')
        [ -z "$cur" ] && return 0
        if [ -n "$prev" ] && [ "$cur" -ge "$prev" ]; then
            stable=$((stable+1)); [ "$stable" -ge 2 ] && { [ "$noted" = 1 ] && echo "done"; return 0; }
        else
            if [ "$noted" = 0 ] && [ -n "$prev" ]; then printf "  ${YELLOW}◔${NC} waiting for the previous scene's GPU VRAM to release..."; noted=1; fi
            stable=0
        fi
        prev="$cur"; sleep 1; waited=$((waited+1))
    done
    [ "$noted" = 1 ] && echo "timeout"
    return 0
}
start_studio_orchestrator() {
    printf "  ${GREEN}▲${NC} Starting studio-orchestrator (:8190, long-clip chaining)..."
    compose_at "$COMPOSE_BASE/studio/orchestrator" "up -d --build" && echo "done" || { echo "failed"; c3_mark_start_failure "studio-orchestrator"; }
}
# Native-button image shim (:8191): ComfyUI reverse-proxy that crafts Ideogram-4 JSON
# captions (via the director) so OWUI's native 🖼️ image button renders instead of hitting
# the "blocked by safety filter" placeholder. Needs the director (:8090) up.
start_studio_image_shim() {
    printf "  ${GREEN}▲${NC} Starting studio-image-shim (:8191, native-button Ideogram captions)..."
    compose_at "$COMPOSE_BASE/studio/image-shim" "up -d --build" && echo "done" || { echo "failed"; c3_mark_start_failure "studio-image-shim"; }
}
# Integrated-voices TTS + audio mixdown (:8192, Kokoro on CPU). The pipe POSTs /narrate after a
# video render to mix a voiceover over the clip's native audio (ducked + normalized). No GPU.
start_studio_tts() {
    printf "  ${GREEN}▲${NC} Starting studio-tts (:8192, Kokoro voices + mixdown, CPU)..."
    compose_at "$COMPOSE_BASE/studio/tts" "up -d --build" && echo "done" || { echo "failed"; c3_mark_start_failure "studio-tts"; }
}
# Premium voice (:8193, Step-Audio-EditX, GPU1, isolated transformers 4.53.3). LAZY: the container
# comes up cheap (~0 GB) so the OWUI voice lane appears as soon as ai-studio starts it; the ~14 GB
# model loads on the FIRST /clone and is freed again by idle-unload (300s) + the pipe's POST /unload
# before a video render. Stopped wherever ComfyUI is (freeing GPU1 for a dual-card LLM scene).
# `--build` picks up server.py edits (layer-cached → fast when unchanged).
start_step_voice() {
    printf "  ${GREEN}▲${NC} Starting step-voice (:8193, lazy — model loads on first use, GPU1)..."
    compose_at "$COMPOSE_BASE/studio/step-voice" "up -d --build" && echo "done" || { echo "failed"; c3_mark_start_failure "step-voice"; }
}
stop_step_voice() {
    printf "  ${RED}▼${NC} Stopping step-voice..."
    compose_at "$COMPOSE_BASE/studio/step-voice" "down" && echo "done" || echo "skipped"
}

# (start_comfyui_gpu0 + the gemma-4-12b chat brain were retired with the
#  image-studio→ai-studio consolidation 2026-06-23 — ComfyUI now always spans both GPUs.)

# --- Gemma 4 31B dual-card serving variants ---------------------------------
# (start_gemma_mtp + the gemma-mtp/gemma-int8 scenes were removed — only 'gemma'
#  (INT8 PTH KV, 262K, :8032) remains.  stop_gemma_mtp is KEPT: stop_all_gemma
#  (→ mode_off) defensively tears down a stray bf16 gemma container.)
stop_gemma_mtp() {
    printf "  ${RED}▼${NC} Stopping gemma-mtp..."
    compose_at "$GEMMA_DUAL_DIR" "down" bf16-mtp.yml && echo "done" || echo "skipped"
}

start_gemma_int8() {
    # REPOINTED 2026-07-18: boots the CURRENT dual default vllm/gemma-31b-dual
    # (qat-awq-int4 bf16 @224K, stock v0.24.0+, MTP-off). The old target
    # autoround-int4/int8.yml = the slug DEPRECATED 2026-07-02 (int8-PTH
    # silently craters recall past ~32K without #40391) — this direct
    # compose_at path bypassed switch.sh's status gate. Function name kept
    # (every mode's stop-list references it).
    printf "  ${GREEN}▲${NC} Starting gemma-31b..."
    COMPOSE_SLUG=vllm/gemma-31b-dual compose_at "$GEMMA_31B_DUAL_DIR" "up -d" base.yml && echo "done" || { echo "failed"; c3_mark_start_failure "gemma-31b"; }
}
stop_gemma_int8() {
    printf "  ${RED}▼${NC} Stopping gemma-31b..."
    compose_at "$GEMMA_31B_DUAL_DIR" "down" base.yml >/dev/null 2>&1 || true
    compose_at "$GEMMA_DUAL_DIR" "down" int8.yml && echo "done" || echo "skipped"   # legacy int8 residue too
}

# Stop every Gemma serving variant before starting a new one
stop_all_gemma() {
    stop_gemma_mtp
    stop_gemma_int8
    stop_gemma_12b
}

start_deckard() {
    printf "  ${GREEN}▲${NC} Starting deckard-40b..."
    COMPOSE_SLUG=llamacpp/deckard40B-dual-mtp compose_at "$DECKARD_DIR" "up -d" mtp.yml && echo "done" || { echo "failed"; c3_mark_start_failure "deckard"; }
}
stop_deckard() {
    printf "  ${RED}▼${NC} Stopping deckard-40b..."
    compose_at "$DECKARD_DIR" "down" mtp.yml && echo "done" || echo "skipped"
}
# (start_diffusiongemma + the diffusiongemma SCENE were removed — the model stays
#  serveable via the catalog slug vllm/diffusiongemma-dual.  stop_diffusiongemma is
#  KEPT: mode_off + the studio modes call it to defensively clear a stray dgemma
#  container off the cards.)
stop_diffusiongemma() {
    printf "  ${RED}▼${NC} Stopping diffusiongemma-26b-a4b..."
    compose_at_env "$DGEMMA_DIR" "down" base.yml PORT=8199 && echo "done" || echo "skipped"
}

show_status() {
    echo ""
    echo -e "${CYAN}═══ Service Status ═══${NC}"
    sudo docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" 2>/dev/null
    echo ""
    show_service_images
    echo ""
    echo -e "${CYAN}═══ Active Model(s) ═══${NC}"
    # Single source of truth for "is anything serving?" (#865). Each probe
    # below sets this on success; the closing guard reads it instead of
    # keeping a SECOND hardcoded port list. The two lists had drifted:
    # :8020 / :8051 / :8090 could print a live scene line AND
    # "(no inference endpoint responding)" in the same breath. A list cannot
    # disagree with itself. Also drops up to 9 redundant 2s-timeout curls on
    # a rig where nothing is serving (the guard used to re-probe everything).
    local _endpoint_up=0
    # LLM probe ports are REGISTRY-DERIVED (slug → port via the shared lookup
    # helper; the constants block above already paid the one cached emit), so a
    # port move in the catalog updates status automatically. Literal fallbacks
    # preserve today's behavior when the registry can't be consulted. Still
    # literal: :8013 (vllm/qwen-27b-dual-max; its label was fixed in bcabbb2d);
    # :8030/:8032 are multi-slug ports; :8090/:8188/:4000 are infra, not
    # registry variants.
    local p_27b_dual=8010 p_a3b_dual=8051 p_llamacpp=8020 p_gemma12b=8038
    local p_qat=8033 p_thinkingcap=8099 p_deckard=8199
    if declare -F registry_lookup_port >/dev/null 2>&1; then
        p_27b_dual="$(registry_lookup_port vllm/dual 2>/dev/null || printf %s 8010)"
        p_a3b_dual="$(registry_lookup_port vllm/qwen-35b-a3b-dual 2>/dev/null || printf %s 8051)"
        p_llamacpp="$(registry_lookup_port llamacpp/mtp 2>/dev/null || printf %s 8020)"
        p_gemma12b="$(registry_lookup_port vllm/gemma-12b-single-int8-mtp 2>/dev/null || printf %s 8038)"
        p_qat="$(registry_lookup_port vllm/gemma-31b-qat-w4a16-dual 2>/dev/null || printf %s 8033)"
        p_thinkingcap="$(registry_lookup_port vllm/thinkingcap-dual-w4a8 2>/dev/null || printf %s 8099)"
        p_deckard="$(registry_lookup_port llamacpp/deckard40B-dual-mtp 2>/dev/null || printf %s 8199)"
    fi
    if curl -sf -m 2 "http://localhost:${p_27b_dual}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_27b_dual}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} 27b-dual-mtp @ :${p_27b_dual}    → ${m:-unknown} (MTP n=3 + fp8 + 262K + vision)"
    fi
    if curl -sf -m 2 "http://localhost:${p_a3b_dual}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_a3b_dual}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} 35b-a3b-dual @ :${p_a3b_dual}    → ${m:-unknown} (MoE 3B/35B + fp8 + 262K + vision)"
    fi
    if curl -sf -m 2 http://localhost:8013/v1/models >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 http://localhost:8013/v1/models | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} 27b-dual-max @ :8013 → ${m:-unknown} (max-tier dual + fp8 + 262K)"
    fi
    # :8020 is a multi-slug port (vllm/minimal today; the deprecated
    # llama.cpp / ik-llama single-card slugs also landed here) and every one of
    # those slugs serves the same model ids, so :8030's served-name
    # disambiguation cannot tell them apart. Classify from the REGISTRY instead
    # — match the container that actually publishes the port against each
    # variant row's registered container name — never from a name prefix.
    if curl -sf -m 2 "http://localhost:${p_llamacpp}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m c8020 fam8020
        m=$(curl -sf -m 2 "http://localhost:${p_llamacpp}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        fam8020="llamacpp"   # legacy fallback when docker/registry lookups fail
        c8020=$(sudo docker ps --filter "publish=${p_llamacpp}" --format '{{.Names}}' 2>/dev/null | sed -n '1p')
        if [[ -n "${c8020}" ]] && declare -F registry_lookup_cache_path >/dev/null 2>&1 && registry_lookup_cache_path; then
            local hit
            hit=$(REGISTRY_LOOKUP_CACHE="${_registry_lookup_cache}" REGISTRY_LOOKUP_CONTAINER="${c8020}" \
                  python3 -c "import json,os;rows=json.load(open(os.environ['REGISTRY_LOOKUP_CACHE'],encoding='utf-8')).get('variants',[]);h=[r for r in rows if r.get('container')==os.environ['REGISTRY_LOOKUP_CONTAINER']];print(h[0]['slug'].split('/',1)[0] if h else '')" 2>/dev/null)
            [[ -n "${hit}" ]] && fam8020="${hit}"
        fi
        echo -e "  ${GREEN}▶${NC} ${fam8020}/single @ :${p_llamacpp} → ${m:-unknown} (single-card)"
    fi
    if curl -sf -m 2 http://localhost:8030/v1/models >/dev/null 2>&1; then
        _endpoint_up=1
        local m container engine_tag
        m=$(curl -sf -m 2 http://localhost:8030/v1/models | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        # Multi-slug port (registry): vllm/gemma-bf16-mtp, llamacpp/deepseek-*
        # and llamacpp/mtp-vision all land here. The SERVED model ids are the
        # truth — disambiguate on them, not on container names.
        if [[ "$m" == *deepseek* ]]; then
            engine_tag="deepseek-flash-q8 @ :8030   → ${m:-unknown} (DeepSeek-V4-Flash Q8 + DSpark, incubating)"
        elif [[ "$m" == *gemma* ]]; then
            engine_tag="gemma-mtp @ :8030          → ${m:-unknown} (Gemma 4 31B + MTP n=3 + bf16 KV + 32K)"
        else
            engine_tag="llamacpp/mtp-vision @ :8030 → ${m:-unknown} (Q4_K_M + MTP + vision, 49K)"
        fi
        echo -e "  ${GREEN}▶${NC} $engine_tag"
    fi
    if curl -sf -m 2 http://localhost:8032/v1/models >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 http://localhost:8032/v1/models | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        if [[ "$m" == *int8* || "$m" == *12b* ]]; then
            echo -e "  ${GREEN}▶${NC} gemma-int8-mtp @ :8032    → ${m:-unknown} (INT8 PTH KV + MTP)"
        else
            echo -e "  ${GREEN}▶${NC} gemma-31b-dual @ :8032    → ${m:-unknown} (QAT W4A16 + bf16 KV @224K)"
        fi
    fi
    if curl -sf -m 2 "http://localhost:${p_gemma12b}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_gemma12b}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} gemma-12b @ :${p_gemma12b}        → ${m:-unknown} (gemma4_unified, INT8 + bf16 KV + MTP, single card)"
    fi
    if curl -sf -m 2 "http://localhost:${p_qat}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_qat}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} gemma-qat @ :${p_qat}        → ${m:-unknown} (QAT W4A16 + INT8 PTH KV)"
    fi
    if curl -sf -m 2 "http://localhost:${p_thinkingcap}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_thinkingcap}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} thinkingcap @ :${p_thinkingcap}      → ${m:-unknown} (AutoRound W4A16 served W4A8 + built-in MTP + 262K)"
    fi
    if curl -sf -m 2 "http://localhost:${p_deckard}/v1/models" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 "http://localhost:${p_deckard}/v1/models" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} deckard @ :${p_deckard}          → ${m:-unknown} (llama.cpp Q6_K + MTP, dual)"
    fi
    if curl -sf -m 2 http://localhost:8090/v1/models >/dev/null 2>&1; then
        _endpoint_up=1
        echo -e "  ${GREEN}▶${NC} studio director @ :8090  → qwen3.5-4b-uncensored (prompt crafter, GPU0, llama.cpp)"
    fi
    if curl -sf -m 2 http://localhost:8188/ >/dev/null 2>&1; then
        # NOT an inference endpoint — ComfyUI is image/video gen and must not
        # suppress the "no inference endpoint" warning on an LLM-idle rig.
        echo -e "  ${GREEN}▶${NC} ComfyUI @ :8188          → image/video generation (GPU-bound, mutex with LLM)"
    fi
    # The header goes in on stdin (-H @-), so the key is never on a command line.
    local gw_key
    gw_key="$(_gateway_key)"
    if curl -sf -m 2 -H @- http://localhost:4000/v1/models <<<"Authorization: Bearer $gw_key" >/dev/null 2>&1; then
        _endpoint_up=1
        local m
        m=$(curl -sf -m 2 -H @- http://localhost:4000/v1/models <<<"Authorization: Bearer $gw_key" | python3 -c "import sys,json;d=json.load(sys.stdin);print(', '.join(x['id'] for x in d.get('data',[])))" 2>/dev/null)
        echo -e "  ${GREEN}▶${NC} LiteLLM @ :4000         → ${m:-unknown}"
    fi
    if [ "$_endpoint_up" -eq 0 ]; then
        echo -e "  ${YELLOW}(none of gpu-mode's known lanes responding — this legacy view probes a fixed subset; for the full registry-derived estate use c3: tools/serve-cockpit)${NC}"
    fi
    echo ""
    echo -e "${CYAN}═══ GPU Status ═══${NC}"
    nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"
    # One-line power-cap state: enforced vs default per card (see 'gpu-mode power-cap').
    nvidia-smi --query-gpu=index,power.limit,power.default_limit --format=csv,noheader,nounits 2>/dev/null \
      | while IFS=',' read -r gi lim def; do
            gi="${gi// /}"; lim="${lim// /}"; def="${def// /}"
            if awk "BEGIN{exit !($lim < $def)}"; then
                echo -e "  power cap: GPU ${gi} ${YELLOW}${lim}W${NC} (capped; default ${def}W)"
            else
                echo -e "  power cap: GPU ${gi} ${GREEN}${lim}W${NC} (uncapped; default ${def}W)"
            fi
        done || true
    echo ""
    echo -e "${CYAN}═══ RAM Status ═══${NC}"
    free -h | head -2
    echo ""
    echo -e "${CYAN}═══ Disk Status ═══${NC}"
    df -h / /mnt/models 2>/dev/null | tail -2
    echo ""
    echo -e "${CYAN}═══ Docker Disk ═══${NC}"
    sudo docker system df 2>/dev/null | head -5 || echo "(docker not running)"
    local docker_dir_size tmp_size
    docker_dir_size=$(sudo du -sh /var/lib/docker 2>/dev/null | cut -f1)
    tmp_size=$(sudo du -sh /tmp 2>/dev/null | cut -f1)
    echo ""
    echo "  /var/lib/docker (on /):  ${docker_dir_size:-?}"
    echo "  /tmp (on /):             ${tmp_size:-?}"
    echo ""
}

mode_prune() {
    echo -e "${CYAN}═══ Docker prune (safe) ═══${NC}"
    echo "Removes images not referenced by any container (running OR stopped)."
    echo "Does NOT touch build cache or volumes — use 'prune-all' for those."
    echo ""
    echo -e "${CYAN}── Before ──${NC}"
    sudo docker system df 2>/dev/null | head -5
    echo ""
    sudo docker image prune -a -f 2>&1 | tail -10
    echo ""
    echo -e "${CYAN}── After ──${NC}"
    sudo docker system df 2>/dev/null | head -5
}

mode_prune_all() {
    echo -e "${CYAN}═══ Docker prune (aggressive) ═══${NC}"
    echo "Removes:"
    echo "  - images not referenced by any container"
    echo "  - all build cache (kept ≤5 GB)"
    echo "  - dangling networks"
    echo "Does NOT remove volumes (qdrant-data, openwebui-data are safe)."
    echo ""
    echo -e "${CYAN}── Before ──${NC}"
    sudo docker system df 2>/dev/null | head -5
    echo ""
    echo -e "${YELLOW}Pruning images...${NC}"
    sudo docker image prune -a -f 2>&1 | tail -3
    echo ""
    echo -e "${YELLOW}Pruning networks...${NC}"
    sudo docker network prune -f 2>&1 | tail -3
    echo ""
    echo -e "${YELLOW}Pruning build cache (keeping 5 GB)...${NC}"
    sudo docker buildx prune -f --keep-storage 5GB 2>&1 | tail -3
    echo ""
    echo -e "${CYAN}── After ──${NC}"
    sudo docker system df 2>/dev/null | head -5
}

mode_chat() {
    echo -e "${CYAN}═══ Switching to CHAT mode ═══${NC}"
    echo "Starting: Open WebUI + LiteLLM + Qdrant + SearXNG + uncensored director (:8090)"
    echo "The supporting-infra home: launch ANY catalog model with 'switch.sh --owui <variant>'"
    echo "and it appears in OWUI here (web search + document RAG included)."
    echo "Stopping: all GPU-served scene models (Qwen + Gemma)."
    echo ""
    stop_all_27b
    stop_deckard
    stop_all_gemma
    stop_comfyui
    stop_step_voice
    start_service openwebui
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service searxng
    start_studio_director
    echo ""
    echo -e "${GREEN}Chat mode active.${NC} Open WebUI: http://$LANIP:8080"
    echo -e "${YELLOW}Director placement: $(_director_device) (change in c3 Settings · Director placement).${NC}"
    echo -e "${YELLOW}Plug in catalog models: bash scripts/switch.sh --owui <variant>  (registers it into OWUI here).${NC}"
}

mode_27b() {
    echo -e "${CYAN}═══ Switching to 27B dual-card MTP mode (default) ═══${NC}"
    echo "Starting: Qwen3.6-27B MTP n=3 + fp8 KV + 262K + vision + 2 streams (TP=2)"
    echo "Port: 8010 | Container: vllm-qwen36-27b-dual"
    echo ""
    stop_all_gemma
    stop_deckard
    stop_35b_a3b_dual
    stop_comfyui
    stop_step_voice
    _director_evict_if_gpu
    wait_gpu_vram_settle     # let the torn-down scene's VRAM release before TP=2 boots (#535 follow-up)
    start_27b_dual_mtp
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service openwebui
    start_service searxng
    echo ""
    echo -e "${GREEN}27B dual-card MTP mode active.${NC} API: http://$LANIP:8010"
    echo -e "${YELLOW}Per-stream: 68 narr / 89 code TPS short, 36 TPS @ 100K, 28 TPS @ 200K warm.${NC}"
    echo -e "${YELLOW}2 concurrent streams. KV pool 168K, max concurrency 2.36× at full 262K.${NC}"
    echo -e "${YELLOW}Vision + tools + thinking + 262K ctx all working. Boot ~3-4 min.${NC}"
    echo -e "${YELLOW}Tail: sudo docker logs -f vllm-qwen36-27b-dual${NC}"
}

mode_35b_a3b() {
    echo -e "${CYAN}═══ Switching to 35B-A3B dual-card mode (MoE, 262K + vision) ═══${NC}"
    echo "Starting: Qwen3.6-35B-A3B AutoRound INT4 + fp8 KV + 262K + vision (TP=2)"
    echo "Port: 8051 | Container: vllm-qwen36-35b-a3b-dual"
    echo "Stopping: all other GPU models"
    echo ""
    stop_all_27b
    stop_all_gemma
    stop_deckard
    stop_comfyui
    stop_step_voice
    _director_evict_if_gpu
    stop_diffusiongemma
    wait_gpu_vram_settle     # let the torn-down scene's VRAM release before TP=2 boots (#535 follow-up)
    start_35b_a3b_dual
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service openwebui
    start_service searxng
    echo ""
    echo -e "${GREEN}35B-A3B dual-card mode active.${NC} API: http://$LANIP:8051"
    echo -e "${YELLOW}MoE: 3B active / 35B total — ~178/174 TPS, 262K ctx, vision. Boot ~3-4 min.${NC}"
    echo -e "${YELLOW}Tail: sudo docker logs -f vllm-qwen36-35b-a3b-dual${NC}"
}

mode_gemma_12b() {
    echo -e "${CYAN}═══ Switching to Gemma 4 12B mode (single-card, gemma4_unified) ═══${NC}"
    echo "Starting: Gemma 4 12B AutoRound INT8 + bf16 KV + MTP n=4 (single card, :8038)"
    echo "Port: 8038 | Container: vllm-gemma-4-12b-int8-mtp"
    echo "Stopping: all other GPU models"
    echo ""
    stop_all_27b
    stop_all_gemma
    stop_deckard
    stop_35b_a3b_dual
    stop_comfyui
    stop_step_voice
    _director_evict_if_gpu
    stop_diffusiongemma
    wait_gpu_vram_settle     # single-card boot can still land in another scene's residue (#535 follow-up)
    start_gemma_12b
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service openwebui
    start_service searxng
    echo ""
    echo -e "${GREEN}Gemma 4 12B mode active.${NC} API: http://$LANIP:8038"
    echo -e "${YELLOW}Single card; the other GPUs are free.${NC}"
    echo -e "${YELLOW}Tail: sudo docker logs -f vllm-gemma-4-12b-int8-mtp${NC}"
}

# (mode_gemma — the bf16 'gemma-mtp' fallback scene — was removed; only the INT8
#  'gemma' scene (mode_gemma_int8) remains.  The bf16 compose is still serveable
#  via its catalog slug if needed.)

mode_gemma_int8() {
    echo -e "${CYAN}═══ Switching to Gemma 4 31B mode (dual default) ═══${NC}"
    echo "Starting: Gemma 4 31B QAT-AWQ-INT4 + bf16 KV + 224K ctx (TP=2, :8032, MTP-off; canonical template)"
    echo ""
    stop_all_27b
    stop_deckard
    stop_35b_a3b_dual
    stop_gemma_12b
    stop_gemma_mtp
    stop_comfyui             # TP=2 needs both cards — clear the studio lanes too
    stop_step_voice
    _director_evict_if_gpu
    stop_gemma_int8          # clean re-switch; the dflash/awq gemma scenes were pruned
    wait_gpu_vram_settle     # let the torn-down scene's VRAM release before TP=2 gemma boots (#535)
    start_gemma_int8
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service openwebui
    start_service searxng
    echo ""
    echo -e "${GREEN}Gemma 4 31B INT8 PTH mode active.${NC} API: http://$LANIP:8032"
    echo -e "${YELLOW}Tail: sudo docker logs -f vllm-gemma-4-31b-mtp-int8${NC}"
}
mode_deckard() {
    echo -e "${CYAN}═══ Switching to DECKARD-40B mode (uncensored, dual-card) ═══${NC}"
    echo "Starting: Qwen3.6-40B-Deckard Q6_K + MTP n=2 + q8_0 KV + 128K ctx (llama.cpp, :8199)"
    echo "Stopping: all other GPU models (Deckard layer-splits across both cards)"
    echo ""
    stop_all_27b
    stop_all_gemma
    stop_35b_a3b_dual
    stop_comfyui
    stop_step_voice
    _director_evict_if_gpu
    wait_gpu_vram_settle     # 31 GB GGUF layer-splits both cards — don't boot into residue (#535 follow-up)
    start_deckard
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service openwebui
    start_service searxng
    # Deckard isn't in the LiteLLM gateway config, so wire it into Open WebUI
    # directly as an OpenAI connection (reuses switch.sh --owui's helper).
    # Best-effort: a no-op if OWUI isn't running / not ready yet.
    if [ -x "$CLUB3090_DIR/scripts/lib/owui-register.sh" ]; then
        bash "$CLUB3090_DIR/scripts/lib/owui-register.sh" 8199 || true
    fi
    echo ""
    echo -e "${GREEN}Deckard-40B mode active.${NC} API: http://$LANIP:8199  (model: deckard-40b)"
    echo -e "${YELLOW}MTP n=2: ~36 narr / 46 code TPS · 128K ctx @ q8_0 KV · uncensored, text-only.${NC}"
    echo -e "${YELLOW}First boot ~1-2 min (31 GB GGUF load + 128K KV alloc across both cards).${NC}"
    echo -e "${YELLOW}Tail: sudo docker logs -f llama-cpp-deckard-40b${NC}"
}

# (mode_diffusiongemma removed — DiffusionGemma is a niche dLLM; its gpu-mode scene
#  was redundant with the catalog slug vllm/diffusiongemma-dual, which is the way
#  to serve it.  'off' still tears down any running dgemma container.)

# Verify a studio scene's MODELS are on disk BEFORE starting its containers —
# else they boot with no weights (silent failure: the director llama.cpp has no
# GGUF, ComfyUI has no checkpoint).  gpu-mode only STARTS the bundle; the models
# are fetched by setup-image-studio.sh.  This mirrors preflight_compose_deps for
# the LLM composes — it CHECKS + points at the installer, never auto-downloads.
# Both the CLI and the cockpit reach the studio scenes through here, so one gate
# protects both.  Skip: STUDIO_NO_PREFLIGHT=1.
preflight_studio_models() {
    if [ "${STUDIO_NO_PREFLIGHT:-0}" = "1" ]; then return 0; fi
    # Drive the check off the SHARED manifest (scripts/lib/studio-models.tsv) — the SAME
    # file c3 reads — so "what ai-studio needs" is defined once (director · image · video
    # · audio) and the two surfaces can't drift.  director = HARD requirement (no lane can
    # craft without it); every other lane's models missing is a WARNING (studio still boots).
    local manifest="$CLUB3090_DIR/scripts/lib/studio-models.tsv"
    if [ ! -f "$manifest" ]; then
        echo -e "${YELLOW}[preflight] studio manifest missing ($manifest) — skipping model check.${NC}" >&2
        return 0
    fi
    # Roots: weights (director, MODEL_DIR from the settings) · comfy (image/video/audio tree).
    local model_dir comfy_models
    model_dir="$(club_config_get MODEL_DIR "$CLUB3090_DIR" 2>/dev/null || true)"
    model_dir="${model_dir:-/mnt/models/huggingface}"
    comfy_models="${COMFYUI_MODELS_DIR:-/mnt/models/comfyui/models}"
    local director_missing=0 warns=() modality label root rel size installer base
    while IFS=$'\t' read -r modality label root rel size installer; do
        case "$modality" in ''|\#*) continue ;; esac        # skip blank / comment rows
        [ -n "$rel" ] || continue
        if [ "$root" = "weights" ]; then base="$model_dir"; else base="$comfy_models"; fi
        [ "$root" = "weights" ] && [ -e "$(club_model_paths "$base" "$rel")" ] && continue   # on either disk
        [ -e "$base/$rel" ] && continue                      # model present
        if [ "$modality" = "director" ]; then
            director_missing=1
            echo -e "${RED}[preflight] ai-studio director GGUF not on disk — no lane can craft a prompt:${NC}" >&2
            echo "  - $label  → $base/$rel" >&2
            echo -e "${YELLOW}[preflight] Fix:  bash $installer${NC}" >&2
        else
            warns+=("$modality: $label → bash $installer")
        fi
    done < "$manifest"
    if [ "$director_missing" = "1" ]; then
        echo -e "${YELLOW}[preflight] Skip: STUDIO_NO_PREFLIGHT=1 gpu-mode ai-studio${NC}" >&2
        return 1
    fi
    local w
    for w in "${warns[@]}"; do
        echo -e "${YELLOW}[preflight] lane models absent — $w${NC}" >&2
    done
    return 0
}

mode_ai_studio() {
    preflight_studio_models ai-studio || return 1
    echo -e "${CYAN}═══ Switching to AI-STUDIO mode (image · video · audio · voice) ═══${NC}"
    echo "Starting: ComfyUI :8188 (both GPUs) + director :8090 + gallery/orchestrator/image-shim/tts + Open WebUI"
    echo "Stopping: all GPU-bound LLM serving (Qwen + Gemma + DiffusionGemma)"
    echo ""
    stop_all_27b
    stop_deckard
    stop_35b_a3b_dual
    stop_all_gemma
    stop_diffusiongemma
    wait_gpu_vram_settle     # ComfyUI checkpoints load into the just-freed cards (#535 follow-up)
    start_comfyui
    start_studio_director
    start_studio_gallery
    start_studio_orchestrator
    start_studio_image_shim
    start_studio_tts
    start_step_voice
    start_service openwebui
    start_service litellm
    start_service spark-dashboard
    start_service qdrant
    start_service searxng
    echo ""
    echo -e "${GREEN}AI-studio mode active.${NC} — one scene; pick the lane in Open WebUI."
    echo -e "  Open WebUI:  http://$LANIP:${OWUI_PORT:-8080}   (image · video · music · SFX · voice lanes)"
    echo -e "  Gallery:     http://$LANIP:8189   (all generated media; survives ComfyUI down)"
    echo -e "  ComfyUI:     http://$LANIP:8188   (full node graph / control)"
    echo -e "${YELLOW}First ComfyUI boot can take a few min (clones + node deps). Video DiT splits across both 3090s (DisTorch); image/audio lanes run on GPU0 beside the director.${NC}"
    echo -e "${YELLOW}GPU-mutex with the dual-card LLMs. Premium voice (step-audio-editx) is on-demand on GPU1 — mutually exclusive with an active video render.${NC}"
    echo -e "${YELLOW}Tail: sudo docker logs -f comfyui${NC}"
}

# ('bigmodel' was removed — it was ~redundant with 'off' (both stop everything).
#  Its only useful extra, the freed VRAM/RAM readout, is folded into mode_off
#  below; the cache-drop was marginal (Linux auto-reclaims page cache, and it does
#  nothing for VRAM) and the llama-server hint lives in the docs.)

stop_estate() {
    # Tear down any estate-managed instances (launch.sh --estate-file or --estate
    # bookings persist via Docker `restart: unless-stopped`). No-op if no estate
    # plan exists or launch.sh is unavailable.
    if [[ ! -f "$ESTATE_YAML" ]]; then
        return 0
    fi
    if ! command -v bash >/dev/null 2>&1 || [[ ! -x "$CLUB3090_DIR/scripts/launch.sh" ]]; then
        return 0
    fi
    if ! python3 -c "import yaml; d=yaml.safe_load(open('$ESTATE_YAML')); raise SystemExit(0 if d and d.get('estate') else 1)" 2>/dev/null; then
        return 0  # empty/missing estate list
    fi
    printf "  ${RED}▼${NC} Stopping estate-managed instances..."
    if bash "$CLUB3090_DIR/scripts/launch.sh" --down-estate "$ESTATE_YAML" >/dev/null 2>&1; then
        echo "done"
    else
        echo "skipped (no instances or already down)"
    fi
}

# --- GPU power-cap controls -------------------------------------------------
# The rig normally runs both 3090s capped below stock (quieter / cooler — see
# the systemd unit below). The cap suppresses benchmark TPS, so maintainers need
# a quick way to uncap to the hardware default for a true-TPS bench, then re-cap.
#
# ⚠️ THIS SCRIPT HOLDS NO WATTAGE OF ITS OWN. `nvidia-power-cap.service` is the
# single source of truth for the capped value, and we *read* it from the unit
# (`systemctl cat` → its `-pl <watts>` ExecStart lines) instead of restating it.
# It used to be restated: the comment block said 250W and the fallback below
# executed `nvidia-smi -pl 250`, while the installed unit on this rig caps at
# 230W — so the two halves of `power-cap on` disagreed about what "on" means,
# and both reported success (#1281). A cap applied at the wrong wattage is worse
# than no cap at all, because the benchmark it distorts still looks valid: a
# cap on this class of rig already produced a −40% reading that was very nearly
# filed upstream as a speculative-decoding regression. So when the unit is
# missing or unparseable we REFUSE and say so — we never substitute a guess.
#
# The unit re-applies the cap on every boot (Type=oneshot, RemainAfterExit=yes,
# enabled). So `power-cap on` *restarts* it — `restart` (not `start`) is
# required: the unit is already `active` from boot, and `systemctl start` on an
# already-active RemainAfterExit oneshot is a no-op (it won't re-run ExecStart,
# so the cap wouldn't actually re-apply after a `power-cap off`). `restart`
# stops it (clearing RemainAfterExit) then re-runs its ExecStart lines; the
# fallback below replays exactly those parsed lines when systemd won't.
# `power-cap off` reads each card's Default Power Limit from nvidia-smi
# (370W on GPU 0, 420W on GPU 1 here — they differ, so we never hardcode) and
# applies it. `off` is session-scoped: a reboot OR a driver reload re-applies
# the unit's cap. We never disable the service.
POWER_CAP_SERVICE="nvidia-power-cap.service"

# powercap_service_plan — the cap the service actually defines, as one
# "<gpu-index|all> <watts>" row per power-limit ExecStart directive in the unit.
# Exits 1 printing NOTHING when the unit is absent, unreadable, or carries no
# parseable wattage — the caller must refuse rather than invent one (#1281).
powercap_service_plan() {
    local unit
    unit="$(systemctl cat "$POWER_CAP_SERVICE" 2>/dev/null)" || return 1
    [ -n "$unit" ] || return 1
    printf '%s\n' "$unit" | awk '
        /^[[:space:]]*ExecStart[[:space:]]*=/ {
            idx = ""; watts = ""
            for (i = 1; i <= NF; i++) {
                if (($i == "-i" || $i == "--id") && i < NF)                 idx   = $(i+1)
                else if ($i ~ /^--id=/)                                     { split($i, a, "="); idx   = a[2] }
                else if (($i == "-pl" || $i == "--power-limit") && i < NF)  watts = $(i+1)
                else if ($i ~ /^--power-limit=/)                            { split($i, a, "="); watts = a[2] }
            }
            if (watts ~ /^[0-9]+(\.[0-9]+)?$/) {
                if (idx !~ /^[0-9]+$/) idx = "all"
                print idx, watts
                found++
            }
        }
        END { exit (found > 0 ? 0 : 1) }'
}

# Display label for a plan: "230W", or "230W/250W" when the unit caps cards
# differently. Display only — the applied values always come from the plan.
powercap_plan_watts_label() {
    printf '%s\n' "$1" | awk '
        $2 != "" && !($2 in seen) { seen[$2] = 1; out = (out == "" ? $2 "W" : out "/" $2 "W") }
        END { print out }'
}

# Same label for informational messages, degrading to a number-free phrase when
# the unit cannot be read — a message must not invent a wattage either.
powercap_service_watts_label() {
    local plan
    if plan="$(powercap_service_plan)"; then
        powercap_plan_watts_label "$plan"
    else
        printf '%s\n' "its configured cap"
    fi
}

# Print per-GPU enforced / default / min / max power limits (one row per card).
powercap_show() {
    echo -e "${CYAN}═══ GPU Power Limits ═══${NC}"
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo -e "  ${RED}✗ nvidia-smi not found${NC} — cannot read power limits."
        return 1
    fi
    if ! nvidia-smi \
        --query-gpu=index,power.limit,power.default_limit,power.min_limit,power.max_limit \
        --format=csv 2>/dev/null; then
        echo -e "  ${RED}✗ nvidia-smi query failed${NC} — driver loaded?"
        return 1
    fi
}

# Echo the current enforced limit per GPU (used after on/off to confirm effect).
powercap_echo_enforced() {
    local line
    while IFS= read -r line; do
        echo -e "  ${GREEN}▶${NC} GPU ${line%%,*} enforced limit:${line#*,} W"
    done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits 2>/dev/null)
}

mode_powercap() {
    local action="${1:-status}"
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo -e "${RED}✗ nvidia-smi not found.${NC} Install the NVIDIA driver / utils first." >&2
        exit 1
    fi
    # A numeric action = an explicit CUSTOM wattage applied to both cards (the
    # serve-cockpit power-cap menu's "custom" option).  Validated against each
    # card's [min,max] range; session-scoped like `off` (the boot service still
    # re-applies its own cap on reboot/reload).
    if [[ "$action" =~ ^[0-9]+$ ]]; then
        echo -e "${CYAN}═══ Setting custom GPU power cap (${action}W) ═══${NC}"
        local cidx cmin cmax crc=0 capplied=0
        while IFS=',' read -r cidx cmin cmax; do
            cidx="${cidx// /}"; cmin="${cmin%%.*}"; cmin="${cmin// /}"
            cmax="${cmax%%.*}"; cmax="${cmax// /}"
            [ -z "$cidx" ] && continue
            if [ -n "$cmin" ] && [ -n "$cmax" ] && { [ "$action" -lt "$cmin" ] || [ "$action" -gt "$cmax" ]; }; then
                echo -e "  ${RED}✗ GPU ${cidx}: ${action}W out of range [${cmin},${cmax}]W${NC}" >&2
                crc=1; continue
            fi
            echo "  Setting GPU ${cidx} → ${action} W..."
            if ! sudo nvidia-smi -i "$cidx" -pl "$action" >/dev/null 2>&1; then
                echo -e "  ${RED}✗ Failed to set GPU ${cidx} to ${action} W${NC} (sudo? driver?)." >&2
                crc=1
            else
                capplied=1
            fi
        done < <(nvidia-smi --query-gpu=index,power.min_limit,power.max_limit \
            --format=csv,noheader,nounits 2>/dev/null)
        if [ "$capplied" -eq 0 ]; then
            echo -e "${RED}✗ No GPUs updated.${NC} Check the value is within range: nvidia-smi -q -d POWER" >&2
            exit 1
        fi
        echo -e "${GREEN}Custom cap ${action}W applied.${NC} ${YELLOW}Session-scoped — a reboot or driver"
        echo -e "reload re-applies $(powercap_service_watts_label) via ${POWER_CAP_SERVICE}.${NC}"
        powercap_echo_enforced
        [ "$crc" -eq 0 ] || exit 1
        return
    fi
    case "$action" in
        on)
            # Resolve the wattage from the unit BEFORE touching anything. No
            # literal here, and no guess: an unverified cap distorts every
            # benchmark taken after it while still looking valid (#1281).
            local plan label pidx pwatts prc=0
            if ! plan="$(powercap_service_plan)"; then
                echo -e "${RED}✗ Refusing to re-apply a power cap: cannot resolve one from ${POWER_CAP_SERVICE}.${NC}" >&2
                echo "  The unit is missing, unreadable, or has no parseable '-pl <watts>' ExecStart line," >&2
                echo "  and this script deliberately keeps no wattage of its own. Applying a guessed cap is" >&2
                echo "  worse than applying none — the benchmark it silently suppresses still looks valid." >&2
                echo "  Inspect the unit:   systemctl cat ${POWER_CAP_SERVICE}" >&2
                echo "  Or cap explicitly:  gpu-mode power-cap <WATTS>" >&2
                exit 1
            fi
            label="$(powercap_plan_watts_label "$plan")"
            echo -e "${CYAN}═══ Re-applying GPU power cap (${label}, per ${POWER_CAP_SERVICE}) ═══${NC}"
            echo "Restarting ${POWER_CAP_SERVICE} (the boot-time ${label} enforcer)."
            # restart, not start — the unit is already active from boot, so
            # `start` is a no-op on a RemainAfterExit oneshot (won't re-run -pl).
            if sudo systemctl restart "$POWER_CAP_SERVICE" 2>/dev/null; then
                echo -e "${GREEN}Power cap re-applied via systemd.${NC}"
            else
                # Fallback: the unit exists (we just parsed it) but systemd
                # would not run it — masked, disabled, failed dependency. Replay
                # exactly the caps the unit itself defines, never a literal.
                echo -e "${YELLOW}systemctl restart failed; replaying the unit's own ExecStart caps directly (${label}).${NC}" >&2
                while read -r pidx pwatts; do
                    [ -z "$pidx" ] && continue
                    if [ "$pidx" = "all" ]; then
                        sudo nvidia-smi -pl "$pwatts" >/dev/null 2>&1 || prc=1
                    else
                        sudo nvidia-smi -i "$pidx" -pl "$pwatts" >/dev/null 2>&1 || prc=1
                    fi
                done <<< "$plan"
                if [ "$prc" -ne 0 ]; then
                    echo -e "${RED}✗ Failed to apply the ${label} cap.${NC} Check sudo + driver state with: nvidia-smi -q -d POWER" >&2
                    exit 1
                fi
            fi
            powercap_echo_enforced
            ;;
        off)
            echo -e "${CYAN}═══ Uncapping GPUs to hardware default ═══${NC}"
            # Read each card's Default Power Limit — they can differ (370 vs 420
            # here), and nvidia-smi has no "reset" flag, so we pass the value.
            local idx def rc=0 applied=0
            while IFS=',' read -r idx def; do
                idx="${idx// /}"
                def="${def// /}"
                [ -z "$idx" ] && continue
                echo "  Setting GPU ${idx} → ${def} W (default)..."
                if ! sudo nvidia-smi -i "$idx" -pl "$def" >/dev/null 2>&1; then
                    echo -e "  ${RED}✗ Failed to set GPU ${idx} to ${def} W${NC} (sudo? driver?)." >&2
                    rc=1
                else
                    applied=1
                fi
            done < <(nvidia-smi --query-gpu=index,power.default_limit \
                --format=csv,noheader,nounits 2>/dev/null)
            if [ "$applied" -eq 0 ]; then
                echo -e "${RED}✗ No GPUs updated.${NC} Check: nvidia-smi -q -d POWER" >&2
                exit 1
            fi
            echo -e "${GREEN}Uncapped to default.${NC} ${YELLOW}Session-scoped — a reboot or driver"
            echo -e "reload re-applies $(powercap_service_watts_label) via ${POWER_CAP_SERVICE}. Run 'gpu-mode power-cap on' to re-cap now.${NC}"
            powercap_echo_enforced
            [ "$rc" -eq 0 ] || exit 1
            ;;
        status)
            powercap_show
            ;;
        *)
            echo -e "${RED}Unknown power-cap action:${NC} $action" >&2
            echo "Usage: gpu-mode power-cap <on|off|status|WATTS>" >&2
            exit 1
            ;;
    esac
}

mode_off() {
    echo -e "${CYAN}═══ Stopping ALL services ═══${NC}"
    stop_all_27b
    stop_deckard
    stop_35b_a3b_dual
    stop_diffusiongemma
    stop_all_gemma
    stop_comfyui
    stop_step_voice
    stop_studio_director     # full off stops even a CPU/always-on director
    stop_estate
    # CATCH-ALL: the enumerated stop_* lists above cover the gpu-mode SCENES,
    # but a catalog-launched engine (switch.sh <slug>, e.g. vllm/minimal) isn't
    # in any of them — and 'off' promises "ALL services".  Stop every remaining
    # engine-prefixed container so the next scene never boots into held VRAM
    # (#535 class; caught live 2026-07-04 when off left vllm-qwen36-27b-minimal
    # serving and the 27b TP=2 scene booted into its residue).
    _stragglers=$(docker ps --format '{{.Names}}' 2>/dev/null \
        | command grep -E "$(club_container_re)" || true)
    if [ -n "$_stragglers" ]; then
        echo -e "  ${YELLOW}▼${NC} Stopping catalog-launched engine(s): $(echo "$_stragglers" | tr '\n' ' ')"
        echo "$_stragglers" | xargs -r docker stop >/dev/null 2>&1 || true
    fi
    for svc in "${SERVICES[@]}"; do
        stop_service "$svc"
    done
    echo ""
    echo -e "${GREEN}All services stopped.${NC}"
    # Freed-resource readout (folded in from the removed 'bigmodel' scene) — handy
    # before a one-off manual workload (a custom llama-server GGUF, an experiment).
    echo ""
    echo -e "${CYAN}═══ Free resources ═══${NC}"
    echo -e "VRAM:"
    nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader 2>/dev/null
    echo -e "RAM:"
    free -h | command grep Mem | awk '{print "  Free: "$4" / Total: "$2}'
}

# --- Scene catalog (`--list-modes [--json]`) --------------------------------
# Machine-readable mirror of the dispatch case + what each mode_* function
# actually starts. Each row: name (the dispatch keyword), group, description,
# services (logical service/container names the mode brings up), ports, gpus.
# Groups follow the contract: serving / studio / ops. This is hand-maintained
# alongside the dispatch case below — keep them in lockstep when adding a mode.
#
# Format is a TSV heredoc (name \t group \t description \t services \t ports \t
# gpus) so the data lives in one readable place; we render it to a plain table
# or to JSON via python3 (already a hard dep of show_status). The plain render
# is the default; --json emits the [{name,group,description,services,ports,gpus}]
# array the contract specifies. services/ports are comma-joined in the TSV and
# split into JSON arrays; gpus is the human GPU-usage note.
#
# Not listed, like status / upgrade / service-images: `gateway` (recreate only the
# LiteLLM gateway). It is a command, not a scene — c3 renders every row it doesn't hide
# as a scene to switch to, and its hidden set (power-cap, prune, prune-all) lives in c3.
list_modes_data() {
    # name<TAB>group<TAB>description<TAB>services<TAB>ports<TAB>gpus
    cat <<'TSV'
chat	ops	Open WebUI + LiteLLM + Qdrant + SearXNG + uncensored director — supporting-infra home for catalog models	openwebui,litellm,qdrant,searxng,studio-director,spark-dashboard	8080,4000,8090,3010	none
qwen27b	models	Qwen3.6-27B MTP n=3 + fp8 KV + 262K + vision (TP=2) — default	vllm-qwen36-27b-dual,litellm,qdrant,openwebui,searxng,spark-dashboard	8010,8080,4000,3010	both
qwen35b-a3b	models	Qwen3.6-35B-A3B MoE (3B active / 35B total) AutoRound INT4 + fp8 KV + 262K + vision (TP=2)	vllm-qwen36-35b-a3b-dual,litellm,qdrant,openwebui,searxng,spark-dashboard	8051,8080,4000,3010	both
gemma-31b	models	Gemma 4 31B QAT-AWQ-INT4 bf16 KV @224K (TP=2, MTP-off, canonical template) — dual default	vllm-gemma-4-31b-qat-awq-int4,litellm,qdrant,openwebui,searxng,spark-dashboard	8032,8080,4000,3010	both
gemma12b	models	Gemma 4 12B AutoRound INT8 + bf16 KV + MTP n=4 (single-card)	vllm-gemma-4-12b-int8-mtp,litellm,qdrant,openwebui,searxng,spark-dashboard	8038,8080,4000,3010	1
deckard	models	Qwen3.6-40B-Deckard Q6_K + MTP n=2 + q8_0 KV + 128K (llama.cpp, dual)	llama-cpp-deckard-40b,litellm,qdrant,openwebui,searxng,spark-dashboard	8199,8080,4000,3010	both
ai-studio	studio	image · video · audio · voice — ComfyUI both GPUs + qwen director + sidecars + Open WebUI (pick the lane in OWUI)	comfyui,studio-director,studio-gallery,studio-orchestrator,studio-image-shim,studio-tts,studio-step-voice,openwebui,litellm,qdrant,searxng,spark-dashboard	8188,8090,8189,8190,8191,8192,8193,8080,4000,6333,3010	both
off	ops	Stop all services	all-stopped		none
power-cap	ops	GPU power-cap controls (on/off/status; both 3090s, cap value read from nvidia-power-cap.service)			both
prune	ops	docker image prune -a (safe — only unreferenced images)			none
prune-all	ops	+ build cache (keep 5 GB) + dangling networks (volumes safe)			none
TSV
}

list_modes() {
    local as_json=0
    [[ "${1:-}" == "--json" ]] && as_json=1
    if [[ "$as_json" -eq 1 ]]; then
        list_modes_data | python3 -c '
import sys, json
rows = []
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line:
        continue
    parts = line.split("\t")
    # pad to 6 fields so trailing-empty columns survive split
    while len(parts) < 6:
        parts.append("")
    name, group, desc, services, ports, gpus = parts[:6]
    rows.append({
        "name": name,
        "group": group,
        "description": desc,
        "services": [s for s in services.split(",") if s],
        "ports": [p for p in ports.split(",") if p],
        "gpus": gpus,
    })
print(json.dumps(rows, indent=2))
'
    else
        echo ""
        echo -e "${CYAN}═══ Scene Catalog ═══${NC}"
        local cur_group=""
        while IFS=$'\t' read -r name group desc services ports gpus; do
            [[ -z "$name" ]] && continue
            if [[ "$group" != "$cur_group" ]]; then
                cur_group="$group"
                echo ""
                echo -e "${CYAN}[$group]${NC}"
            fi
            printf "  %-16s %s\n" "$name" "$desc"
        done < <(list_modes_data)
        echo ""
        echo -e "${YELLOW}--list-modes --json for the machine-readable catalog.${NC}"
    fi
}

usage() {
    echo ""
    echo -e "${CYAN}GPU Mode Switcher${NC} — AI Inference Stack Manager"
    echo ""
    echo "Usage: gpu-mode <mode>"
    echo ""
    echo "Modes:"
    echo "  chat               Open WebUI + LiteLLM + Qdrant + SearXNG + uncensored director (:8090) — catalog-model home"
    echo ""
    echo "  Qwen 3.6 27B (dual 3090, TP=2):"
    echo "  qwen27b            ⭐ DEFAULT — Qwen3.6-27B MTP + fp8 + 262K + vision + 2 streams (:8010) — alias: 27b"
    echo ""
    echo "  Qwen 3.6 35B-A3B MoE (dual 3090, TP=2):"
    echo "  qwen35b-a3b        AutoRound INT4 + fp8 KV + 262K + vision (:8051) — alias: 35b-a3b, a3b, 35b"
    echo ""
    echo "  Gemma 4 31B (dual 3090, TP=2):"
    echo "  gemma-31b          ⭐ DEFAULT — Gemma 4 31B INT8 PTH KV + 262K + vision (:8032) — alias: gemma"
    echo ""
    echo "  Gemma 4 12B (single 3090):"
    echo "  gemma12b           AutoRound INT8 + bf16 KV + MTP n=4 (:8038, served gemma-4-12b-int8) — alias: gemma-12b"
    echo ""
    echo "  Qwen 3.6 40B Deckard (uncensored, dual 3090, llama.cpp):"
    echo "  deckard            Q6_K + MTP n=2 + q8_0 KV + 128K ctx (:8199) — text-only, both cards"
    echo ""
    echo "  AI Studio (image · video · audio · voice — one scene, pick the lane in OWUI):"
    echo "  ai-studio          ⭐ ComfyUI both GPUs + qwen director (:8090) + gallery/orchestrator/tts"
    echo "                     + Open WebUI (:8080) — image/video/music/SFX/voice lanes (alias: aistudio)"
    echo ""
    echo "  off                Stop all services"
    echo "  status             Show running services, service image drift, GPU, RAM, disk, Docker disk"
    echo "  upgrade            Recreate running support services (Open WebUI, LiteLLM, Qdrant, SearXNG,"
    echo "                     spark-dashboard) that are behind their pinned image — run after a"
    echo "                     'git pull' that bumps one. Backs up Qdrant's volume and Open WebUI's"
    echo "                     chats to backups/ first (both migrate forward); '--no-backup' skips that."
    echo "                     (Every mode that starts a new version of either backs it up too;"
    echo "                     GPU_MODE_NO_BACKUP=1 skips it there.)"
    echo "  gateway            Recreate ONLY the LiteLLM gateway (:4000) with your current settings —"
    echo "                     after 'gateway-key.sh rotate' (its --apply runs this), or to reload its"
    echo "                     routes. No model is started or stopped; starts the gateway if it was"
    echo "                     stopped. Request logging (litellm-log.sh) comes back off."
    echo ""
    echo "  GPU power cap (both 3090s; normally capped below stock for quiet/cool operation):"
    echo "  power-cap on       Re-apply the cap nvidia-power-cap.service defines (read from the"
    echo "                     unit, never hardcoded; refuses if the unit is missing/unparseable)"
    echo "  power-cap off      Uncap to hardware default for a true-TPS bench"
    echo "                     (session-scoped — a reboot / driver reload re-caps via the unit)"
    echo "  power-cap <WATTS>  Apply a custom cap to both cards (e.g. 'power-cap 280';"
    echo "                     validated against each card's [min,max]; session-scoped)"
    echo "  power-cap status   Show per-GPU enforced / default / min / max power limits"
    echo "                     (alias: powercap)"
    echo ""
    echo "  Maintenance:"
    echo "  prune              docker image prune -a (safe — only unreferenced images)"
    echo "  prune-all          + build cache (keep 5 GB) + dangling networks (volumes safe)"
    echo ""
}

# #1466 — settings still in this checkout: say once how to move them to ~/.config/club-3090.
case "${1:-}" in
    chat|qwen27b|27b|qwen35b-a3b|35b-a3b|a3b|35b|gemma-31b|gemma|gemma12b|gemma-12b|deckard|ai-studio|aistudio|off|upgrade|gateway)
        club_config_migrate_notice "$CLUB3090_DIR" "[gpu-mode]" ;;
esac

case "${1:-}" in
    chat)               mode_chat ;;
    qwen27b|27b)        mode_27b ;;
    qwen35b-a3b|35b-a3b|a3b|35b)  mode_35b_a3b ;;
    gemma-31b|gemma)    mode_gemma_int8 ;;
    gemma12b|gemma-12b) mode_gemma_12b ;;
    deckard)            mode_deckard ;;
    ai-studio|aistudio)       mode_ai_studio ;;
    off)                mode_off ;;
    status)             show_status ;;
    upgrade)            mode_upgrade "${2:-}" ;;
    gateway)            mode_gateway ;;          # recreate only the LiteLLM gateway (#1467)
    service-images)     show_service_images ;;   # just the drift section (update.sh calls it)
    power-cap|powercap) mode_powercap "${2:-status}" ;;
    prune)              mode_prune ;;
    prune-all)          mode_prune_all ;;
    --list-modes)       list_modes "${2:-}" ;;
    *)                  usage ;;
esac

# #715 gap 4 — propagate start failures to the exit code (see FAILED_SERVICES).
if [ "${#FAILED_SERVICES[@]}" -gt 0 ]; then
    echo "" >&2
    echo -e "${RED}✗ ${#FAILED_SERVICES[@]} service(s) FAILED to start: ${FAILED_SERVICES[*]}${NC}" >&2
    echo "  Inspect: sudo docker compose logs <service>   (in its compose dir)" >&2
    echo "  Then re-run this mode — starts are idempotent." >&2
    exit 1
fi
