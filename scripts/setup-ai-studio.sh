#!/usr/bin/env bash
# One-command setup for the club-3090 AI STUDIO — a self-hosted, open-weight
# image / video / audio studio behind Open WebUI. Builds + downloads + brings the
# stack up + installs the OWUI pipe, so a fresh clone goes straight to generating.
#
# Usage:
#   bash scripts/setup-ai-studio.sh           # build + download (~120 GB) + up + install pipe (asks to confirm)
#   bash scripts/setup-ai-studio.sh --yes     # skip the confirmation prompt
#
# Env knobs:
#   SKIP_BUILD=1     skip the ComfyUI image build (already built)
#   SKIP_DOWNLOAD=1  skip the ~120 GB roster pull (already on disk)
#   SKIP_DISK_CHECK=1 bypass the free-space preflight (resume an idempotent download)
#   SKIP_PIPE=1      skip installing the OWUI Studio pipe (do it later)
#   ASSUME_YES=1     same as --yes (also auto-yes when not a TTY / under CI)
#   LANIP=<ip>       host IP shown in the final URLs. Auto-detected + saved to club3090.env (your
#                    club-3090 settings) on first run; edit it there if it picks the wrong NIC.
#   MODEL_DIR=<dir>  HF/GGUF cache root; the ComfyUI tree goes to a "comfyui" sibling
#                    of it (override COMFYUI_ROOT / COMFYUI_MODELS_DIR to decouple).
#
# Idempotent: re-running rebuilds/re-pulls only what changed, installs-or-updates
# the pipe, then brings the stack up via `gpu-mode ai-studio`.
# Dot decimals whatever the user's locale: under es_ES / de_DE mawk read "1.65" as 1 and bash printf rejected "9.0" (#1926, #159).
# LC_ALL would override LC_NUMERIC, so its value moves to the other categories first. Guarded by test-numeric-locale.sh.
[[ -z "${LC_ALL:-}" ]] || { for _lc in LANG LC_CTYPE LC_COLLATE LC_MESSAGES LC_TIME LC_MONETARY; do export "$_lc=$LC_ALL"; done; unset LC_ALL _lc; }; export LC_NUMERIC=C
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFYUI_DIR="$REPO_DIR/services/comfyui"
STUDIO_DIR="$REPO_DIR/services/studio"
# Derive COMFYUI_ROOT / COMFYUI_MODELS_DIR from MODEL_DIR so the download target, the disk
# check, and the container mounts all agree (a user who set MODEL_DIR gets the ComfyUI tree
# alongside it instead of the rig's /mnt fallback). See services/comfyui/comfyui-paths.sh.
# shellcheck disable=SC1091
. "$COMFYUI_DIR/comfyui-paths.sh"
# Open WebUI host port — #715 gap 3: no longer hardcoded. Set OWUI_PORT in the env or
# repo .env (compose reads .env via --env-file; export it for the register/pipe helpers).
OWUI_PORT="${OWUI_PORT:-8080}"
export OWUI_PORT
# Testability hook (#715 gap 5 regression test): the bring-up step must run even under
# SKIP_BUILD/SKIP_DOWNLOAD — the test stubs this to assert it was reached.
GPU_MODE_BIN="${GPU_MODE_BIN:-$REPO_DIR/scripts/gpu-mode.sh}"
# LAN IP for the final URLs. Resolve via the shared helper: env / saved settings win, else
# auto-detect and SAVE it to club3090.env (club-3090#1466) — or, if nothing detects, fall back to
# localhost and tell the user where to set LANIP. Keeps setup + gpu-mode from drifting. (#504, #512)
c3_resolve_lanip

ASSUME_YES="${ASSUME_YES:-}"
case "${1:-}" in
  -y|--yes) ASSUME_YES=1 ;;
  -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
# Auto-yes when non-interactive (piped / nohup / CI) so we never hang on the prompt.
[ -t 0 ] || ASSUME_YES=1
[ -n "${CI:-}" ] && ASSUME_YES=1

say()  { echo -e "\033[0;36m$*\033[0m"; }
warn() { echo -e "\033[1;33m$*\033[0m"; }
ok()   { echo -e "\033[0;32m$*\033[0m"; }

# --- 0. Preflight + plan ----------------------------------------------------
# shellcheck disable=SC1091
. "$REPO_DIR/scripts/preflight.sh" 2>/dev/null || true
if declare -f preflight_docker >/dev/null 2>&1; then
    preflight_docker || exit 1                                   # docker + compose v2 + daemon
    preflight_gpu 1  || exit 1                                   # 1 GPU runs image+audio; video wants 2 (warned below)
    [ -z "${SKIP_BUILD:-}${SKIP_DISK_CHECK:-}" ]    && { preflight_disk / 32 || exit 1; }                          # comfyui-local image + ~9 GB CUDA base
    [ -z "${SKIP_DOWNLOAD:-}${SKIP_DISK_CHECK:-}" ] && { preflight_disk "$COMFYUI_MODELS_DIR" 130 || exit 1; }      # ~120 GB roster → MODEL_DIR-derived path
    preflight_gpu_idle || true                                   # soft warn if VRAM already in use
else
    command -v docker >/dev/null 2>&1 || { echo "ERROR: docker not found." >&2; exit 1; }
fi
if [ -z "${SKIP_DOWNLOAD:-}" ] && ! command -v hf >/dev/null 2>&1; then
    echo "[preflight] ERROR: 'hf' (huggingface_hub CLI) not found — needed for the weight download." >&2
    echo "            Fix: pip install -U huggingface_hub   (or SKIP_DOWNLOAD=1 if weights are present)." >&2
    exit 1
fi
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)

say "═══ club-3090 AI Studio setup ═══"
echo "  repo:  $REPO_DIR"
echo "  GPUs:  $NGPU"
echo ""
echo "  This will:"
[ -z "${SKIP_BUILD:-}" ]    && echo "    • build the ComfyUI image (comfyui-local) — pulls a ~9 GB CUDA base (one-time, slow)" \
                            || echo "    • (skip build — SKIP_BUILD set)"
[ -z "${SKIP_DOWNLOAD:-}" ] && echo "    • download the full studio roster (~120 GB: image · video · audio · director)" \
                            || echo "    • (skip download — SKIP_DOWNLOAD set)"
[ -z "${SKIP_PIPE:-}" ]     && echo "    • install/update the Open WebUI Studio pipe (the in-OWUI lane picker)" \
                            || echo "    • (skip pipe install — SKIP_PIPE set)"
echo "    • start the studio via 'gpu-mode ai-studio':"
echo "        - ComfyUI (image / video / music / SFX lanes) → both GPUs, port 8188"
echo "        - director (qwen3.5-4b-uncensored, prompt crafter) → GPU0, port 8090"
echo "        - gallery / orchestrator / image-shim / TTS + Open WebUI"
echo ""
if [ "${NGPU:-0}" -lt 2 ]; then
    warn "  ⚠ <2 GPUs detected — the video lanes (22B/14B DiTs) want both cards; image + audio run on one."
fi
if [ -z "$ASSUME_YES" ]; then
    printf "  Proceed? [y/N] "
    read -r reply
    case "$reply" in [yY]|[yY][eE][sS]) ;; *) echo "  aborted."; exit 0 ;; esac
fi

# --- 0b. Pre-create every studio bind-mount dir USER-OWNED (#715 gap 1) --------
# Must happen before ANY `sudo docker` below — Docker root-owns missing bind-mount
# sources, and the later non-sudo download step then can't write to them (a mess
# the installer used to create itself). Fails loud with the exact chown fix when a
# previously-damaged (root-owned) tree is detected.
c3_precreate_comfy_mounts || exit 1

# --- 1. Build the ComfyUI image (clones a pinned ComfyUI + custom nodes on first boot) ---
if [ -z "${SKIP_BUILD:-}" ]; then
    say "── [1/4] Building ComfyUI image (comfyui-local:latest) ──"
    (cd "$COMFYUI_DIR" && sudo docker compose build)
else
    echo "  (SKIP_BUILD set — skipping image build)"
fi

# --- 2. Download the full roster (director · image · video · audio) ----------
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
    say "── [2/4] Downloading the studio roster (~120 GB; idempotent; skip with SKIP_DOWNLOAD=1) ──"
    bash "$COMFYUI_DIR/download_studio_models.sh"
else
    echo "  (SKIP_DOWNLOAD set — skipping weight download)"
fi

# --- 3. Bring the studio up via gpu-mode ------------------------------------
# Open WebUI's host port 8080 is fixed (hardcoded in services/openwebui, and the
# pipe/register helpers all talk to :8080). If another service already holds it,
# OWUI silently fails to bind and the studio comes up half-working — and
# gpu-mode's start_service swallows that failure ('… || echo "failed"' returns
# 0). So gate the bring-up on 8080 being free, and verify OWUI afterwards,
# instead of reporting a false "ready" (#686).
if ! { _owui_ps="$(docker ps --format '{{.Names}} {{.Ports}}' 2>/dev/null)" \
       && command grep -qE "^open-webui .*:${OWUI_PORT}->" <<<"$_owui_ps"; }; then
    _powui=""
    if command -v ss >/dev/null 2>&1; then
        _powui=$(ss -Hltn 2>/dev/null | awk '{print $4}' | command grep -E ":${OWUI_PORT}\$" | head -1)
    elif command -v lsof >/dev/null 2>&1; then
        _powui=$(lsof -iTCP:"$OWUI_PORT" -sTCP:LISTEN -Pn 2>/dev/null | tail -n +2 | head -1)
    fi
    if [ -n "$_powui" ]; then
        warn "  ✗ Port $OWUI_PORT is already in use — Open WebUI can't bind it (listener: $_powui)."
        echo "     Either free the port, or move OWUI: set OWUI_PORT=<free port> in the repo .env" >&2
        echo "     (and export it when running the register/pipe helpers), then re-run this script." >&2
        exit 1
    fi
fi

say "── [3/4] Starting the studio (gpu-mode ai-studio) ──"
bash "$GPU_MODE_BIN" ai-studio

# gpu-mode's start_service swallows a failed 'compose up' (#686), so trust the
# container STATE, not the exit code: a bind failure leaves open-webui missing
# or Exited/Restarting rather than Up.
_owui_status="$(docker ps -a --format '{{.Names}}\t{{.Status}}' 2>/dev/null | awk -F'\t' '$1=="open-webui"{print $2; exit}')"
case "$_owui_status" in
    Up*) ;;   # running (optionally "(healthy)") — good
    *)
        warn "  ✗ Open WebUI did not come up (status: ${_owui_status:-missing})."
        echo "     Most common cause: something else is bound to its host port $OWUI_PORT." >&2
        echo "     Inspect:  docker ps -a | grep open-webui" >&2
        echo "               docker logs open-webui 2>&1 | tail -20" >&2
        echo "     Fix the conflict, then re-run:  bash scripts/setup-ai-studio.sh" >&2
        exit 1 ;;
esac

# --- 4. Install the OWUI Studio pipe (install-if-absent; needs an OWUI admin) ---
# PIPE_OK drives the onboarding below: a fresh install has no OWUI admin yet (you create it by
# signing up), so the pipe install is EXPECTED to be skipped here — we then make "sign up THEN
# install the pipe" a prominent numbered step instead of a warning that scrolls past (#510).
PIPE_OK=0
if [ -z "${SKIP_PIPE:-}" ]; then
    say "── [4/4] Installing the Open WebUI Studio pipe ──"
    if bash "$STUDIO_DIR/push-pipe-to-owui.sh"; then
        ok "  Studio pipe installed/updated."
        PIPE_OK=1
    else
        warn "  Pipe install skipped — Open WebUI has no admin account yet (expected on a fresh install)."
        warn "  → see the highlighted step below: sign up first, then install the pipe."
    fi
else
    echo "  (SKIP_PIPE set — install later: bash services/studio/push-pipe-to-owui.sh)"
fi

# --- 4b. Wire the model catalog into OWUI through the LiteLLM gateway --------
# Post-collapse topology (matches the compose default in
# services/openwebui/docker-compose.yml): Open WebUI routes model traffic
# through the always-up LiteLLM gateway (:4000), which fronts every
# gateway-routed scene (27b :8010 · 35b-a3b :8051 · gemma-31b :8032 ·
# gemma-12b :8038 · deckard :8199). The ai-studio director (:8090) has NO
# gateway route (not gateway-flagged), so it stays a direct backend — the
# only non-gateway connection this script still registers.
#
# Legacy-volume caveat: OWUI stores connections in its DB (PersistentConfig),
# so an EXISTING volume keeps whatever wiring an older setup run wrote
# (per-port direct connections, :4000 dropped). This step migrates it:
# register :4000 + :8090, drop the now-redundant gateway-routed per-port
# entries so each model isn't listed twice in the picker. On a fresh volume
# the compose env already provides the same two connections and the
# unregisters are no-ops — the end state is identical either way.
#
# Rollback symmetry: the compose honors OWUI_OPENAI_API_BASE_URLS(+_KEYS) to
# restore legacy per-port backends; when that override is set here we mirror
# it and leave the stored connections untouched instead of re-imposing the
# gateway wiring on top of a deliberately pinned list.
#
# Testability hook (mirrors GPU_MODE_BIN above): the register/unregister
# helpers are overridable so the regression test can assert the wiring
# without docker/OWUI. All helpers are idempotent + no-op when OWUI is down
# or the connection already (does not) exist — safe to re-run.
OWUI_REGISTER_BIN="${OWUI_REGISTER_BIN:-$REPO_DIR/scripts/lib/owui-register.sh}"
OWUI_UNREGISTER_BIN="${OWUI_UNREGISTER_BIN:-$REPO_DIR/scripts/lib/owui-unregister.sh}"
if [ -z "${SKIP_OWUI_WIRING:-}" ]; then
    if [ -n "${OWUI_OPENAI_API_BASE_URLS:-}" ]; then
        echo "  (OWUI_OPENAI_API_BASE_URLS set — leaving OWUI connections as-is)"
    else
        say "── Wiring the LLM catalog into Open WebUI (gateway-first) ──"
        bash "$OWUI_REGISTER_BIN" 4000 || true
        # Director: no gateway route → stays a direct backend (see above).
        bash "$OWUI_REGISTER_BIN" 8090 || true
        # Drop the per-port direct connections PRE-collapse runs of this script
        # wrote: every one of these scenes is gateway-routed now.
        for port in 8010 8051 8032 8038 8199; do
            bash "$OWUI_UNREGISTER_BIN" "$port" || true
        done
    fi
else
    echo "  (SKIP_OWUI_WIRING set — leaving OWUI connections as-is)"
fi

# --- Done — onboarding -------------------------------------------------------
echo ""
ok "═══ AI Studio ready ═══"
echo "  Open WebUI:  http://$LANIP:$OWUI_PORT   ← start here"
echo "  ComfyUI:     http://$LANIP:8188   ← optional: full node-graph control"
echo "  Gallery:     http://$LANIP:8189   ← your renders (survive ComfyUI restarts)"
echo ""
say  "  Get started:"
_n=1
echo "    $_n. Open the Open WebUI URL and SIGN UP — the FIRST account becomes the admin."; _n=$((_n + 1))
# The pipe couldn't install without an admin → make installing it a LOUD, unmissable step.
if [ "$PIPE_OK" != "1" ] && [ -z "${SKIP_PIPE:-}" ]; then
    echo ""
    warn "    $_n. ⚠ INSTALL THE STUDIO LANES — they were skipped because Open WebUI had no admin"
    warn "       account yet. After you sign up (step 1), run this ONE command:"
    warn ""
    warn "           bash services/studio/push-pipe-to-owui.sh"
    warn ""
    warn "       Then reload Open WebUI — the 🎬 Studio lanes appear in the model selector."
    echo ""
    _n=$((_n + 1))
fi
echo "    $_n. Media links are pre-pointed at http://$LANIP:8189 (stamped at pipe install — #715)."
echo "       If they 404 from another machine, check Admin → Functions → Studio → 'browser_base' valve."; _n=$((_n + 1))
echo "    $_n. Pick a lane in the model selector (🎬 Video · 🖼️ Image · 🎵 Audio), type an idea,"
echo "       and refine by just replying. Full guide: docs/ai-studio/README.md"
echo ""
warn "  Notes:"
warn "    • First render after a cold ComfyUI is slow (loads the model); warm is much faster."
warn "    • Video uses both GPUs; premium voice (Step-Audio) is on-demand + mutually exclusive with a video render."
warn "    • Requirements / per-lane deep-dives: docs/ai-studio/requirements.md · docs/ai-studio/{image,video,audio}.md"
