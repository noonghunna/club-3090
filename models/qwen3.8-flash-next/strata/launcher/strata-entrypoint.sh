#!/bin/sh
# Strata entrypoint for the qwen3.8-flash-next composes (Strata 0.2+, on upstream's own image); every
# topology mounts this file. It writes club-3090's launch settings into the run config setup made,
# then runs the image's own entrypoint, which does the rest: `strata launch` with the settings below,
# setup when the model is new or CONTEXT / KV / the cards changed (the model files are kept), serving.
#
#   CONTEXT, KV            passed to `strata launch` (setup owns them: they size the KV and expert cache);
#                          KV is checked against the model's own formats (Inkling-2-Mini: fp16 fp8 k8v8 k8v4);
#                          unset, the KV the launch preset saved is cleared before every start (Strata reuses it)
#   STRATA_START_GPUS      the cards to start on, as the container sees them: "0,1" (the dual compose's
#                          default, a layer split) or one number (single card)
#   API_KEY                the key every request must send (Strata 0.2+ serves nothing but /health
#                          without one); the composes set club-3090's default unless STRATA_API_KEY is set
#   REASONING_EFFORT, ENABLE_THINKING, THINKING_BUDGET, SPEC_N,
#   ROPE_SCALING, ROPE_SCALE,
#   TEMP, TOP_P, TOP_K, MIN_P, PRESENCE_PENALTY, REPEAT_PENALTY, SERVED_NAME
#                          written into the run config by strata_config.py (mounted next to this file;
#                          its header maps each to Strata's key). Unset = Strata's own default; a bad
#                          value stops the boot. ROPE_SCALING/ROPE_SCALE extend RoPE past the model's
#                          trained 262144 (see the CONTEXT note above: raising CONTEXT re-runs setup,
#                          which picks yarn itself; these knobs override that at every boot).
#   SAVE_CHATS             on | off, for Qwen4-35B-A3B on one card, Hy4.1-Flash and Inkling-2-Mini: off writes no chat to the
#                          data volume (unset = Strata's own: chats are kept there and found again after a restart). Qwen4's
#                          and Inkling's go into the run config (strata_config.py), Hy4.1-Flash's is set in its block below
#
# Its arguments are the model family and Strata's name for the set, fixed by the compose (not settings,
# so a saved value can never point a slug at another model's files): qwen (ISTA-DASLab's GSQ-RCO of the
# original, the default when absent) or swift (a Swift 1.5 GSQ-RCO, here SC117's abliterated one), both
# IQ3_S (the default set); or unsloth with UD-IQ4_XS-v31 or UD-IQ3_XXS (Unsloth's 11-04 "Dynamic v3.1"
# GGUFs, revision d9620119, Strata 0.2.11+). The weights are our model folder, mounted read-only at
# /gguf; packs, the MTP layer and the run configs go to /data. Each unsloth set gets its own launch
# preset (club-<tag>): two sets share one data volume, and a preset keeps its user_args launch to launch.
# inkling-2-mini with SQ-20 is the other model on this launcher (models/inkling-2-mini/strata/, Strata's
# strata-inkling engine): its .strata pack is mounted read-only where setup looks for it,
# /data/Strata-data/models/inkling-2-mini, and accepted there by its pinned size, since 0.2.19's entrypoint
# takes only .gguf files as MODEL_PATH. Vision is on. Setup fetches the newest Inkling engine through
# Strata's update feed in every new container (STRATA_OFFLINE=1 doesn't stop it), so an unreachable proxy
# keeps the engine the pinned image ships: the one that was tested.
# qwen4-35b-a3b is Qwen4-35B-A3B (models/qwen4-35b-a3b/strata/, Strata 0.2.28+): Balanced is Strata's own .strata
# build on its one-card strata-q4-lite engine; UD-Q4_K_XL is Unsloth's GGUF on the Strata engine, which splits the
# layers over the cards. Both are read as the person's own files from /gguf: 0.2.37's setup prepares a pack from
# the .strata file and writes it beside files in its own models folder, which a read-only mount there refuses, but
# into the data volume for the person's own files (until 0.2.36 Balanced sat in the models folder, like Inkling's).
# Vision is on and the update feed is blocked for both; the GGUF set keeps Hugging Face reachable for the draft
# layer setup builds once (see below).
# nemochonk is NemoChonk-Nano-95B-A7B (models/nemochonk-nano-95b-a7b/strata/, Strata 0.2.35+): Strata's own .strata
# pack (Compact or Ultra) or, from 0.2.42, ISTA-DASLab's GSQ-RCO GGUF (GSQ-RCO-IQ3_S) on its strata-nemochonk shape
# engine, read as the person's own files from /gguf (the whole folder mounted there: the model, Strata's DMTP5 drafter
# shard, its Vision shard and tokenizer/ beside it; the GGUF uses the same three). On one card the experts that don't
# fit in video memory stay in RAM; on two
# cards setup plans the CUDA peer path (--peer-device: all experts in video memory across the two); Vision is on
# (the picture reader runs on the CPU on cards under 40 GB: see VISION=cpu below) and the update feed is blocked, so the engine is the one
# the pinned image ships. It needs no network at all: every file setup reads is in the mounted folder.
# For nemochonk, SPEC_N, ROPE_SCALING, ROPE_SCALE, PREFILL_CHUNK, PRESENCE_PENALTY and REPEAT_PENALTY are not
# forwarded; direct `strata_config.py validate nemochonk` refuses them before setup.
# glimmer is Meta Muse-Glimmer 1.5 30B (models/muse-glimmer-1.5-30b/strata/, Strata 0.2.38+): ISTA-DASLab's GSQ-RCO
# GGUF (GSQ-RCO-IQ3_S, Strata's own pick for a 16-24 GB card) on its strata-glimmer engine, read as the person's own
# files from /gguf, with Meta's DFlash-2 drafter (dflash-*.gguf) and the vision projector (mmproj-*.gguf) beside it,
# where setup finds both. Setup exports the tokenizer and chat template from the GGUF into the data volume, so it
# needs no network; Vision is on and the update feed is blocked, so the engine is the one the pinned image ships.
# For glimmer, SPEC_N, ROPE_SCALING, ROPE_SCALE and PREFILL_CHUNK are not forwarded; direct `strata_config.py
# validate glimmer` refuses them before setup.
# hy4-flash is Hy4.1-Flash (models/hy4.1-flash/strata/, Strata 0.2.44+): Tencent's IQ2_CH GGUF on Strata's strata-hy4
# engine, with Strata's DFly2.1 drafter beside it. It has no setup step: Strata builds a small pack once and writes the
# run config anew at every start, so nothing can be written into it, and only CONTEXT, KV, DRAFTING and SAVE_CHATS are settings
# (`strata_config.py validate hy4-flash` refuses the others). The hy4-flash block below starts it.
#
# The first start for a model in a topology (its own folder on the data volume) runs setup before there
# is a run config to write the settings into, so it serves on a port nothing outside reaches
# (SETUP_PORT) until setup is done; then the settings go in and Strata starts for real on 8080. A later
# setup (after CONTEXT or KV changed) keeps the keys it doesn't write itself and our --spec too; once
# the server answers, what it runs from is checked anyway, and when a setting didn't survive, Strata
# restarts once to read it.
#
# The server starts from the launch config, not the run config: Strata 0.2.11's launch writes
# $XDG_STATE_HOME/strata/launch/<PRESET>.json from the run config at every start and keeps that file's
# user_args from one launch to the next. Before every start `strata_config.py forget` takes our --spec
# and rope flags out of them, or a value that setup once folded in would win over every later setting
# (#1958 follow-up). It also takes out the name, the thinking budget and the sampling values the last start left there,
# which Strata would copy over the run config's; a value saved on Strata's own Settings page stays while its setting is
# unset. After the start the launch config is what the check reads.
set -eu
umask 0002                   # group-writable, so the launcher's user can clear /data

FAMILY="${1:-qwen}"
SET="${2:-IQ3_S}"                            # Strata's catalog spelling (UD-IQ4_XS-v31 has a lower-case v)
case "$FAMILY/$SET" in
  qwen/IQ3_S)  tag="iq3_s" ;;
  swift/IQ3_S) tag="swift-iq3_s" ;;
  unsloth/UD-IQ4_XS-v31|unsloth/UD-IQ3_XXS)
    tag="unsloth-$(printf '%s' "$SET" | tr '[:upper:]' '[:lower:]')" ;;   # setup's tag: family prefix + set, lower case
  inkling-2-mini/SQ-20) tag="inkling-2-mini-sq-20" ;;   # setup's tag for Inkling's .strata builds (inkling_family.TAG)
  qwen4-35b-a3b/Balanced|qwen4-35b-a3b/UD-Q4_K_XL)
    tag="qwen4-35b-a3b-$(printf '%s' "$SET" | tr '[:upper:]' '[:lower:]')" ;;   # setup's run_tag (qwen4_family.TAG + build), lower case
  nemochonk/Compact|nemochonk/Ultra|nemochonk/GSQ-RCO-IQ3_S)
    tag="nemochonk-$(printf '%s' "$SET" | tr '[:upper:]' '[:lower:]')" ;;   # setup's run_tag (nemochonk_family.TAG + build), lower case
  glimmer/GSQ-RCO-IQ3_S)
    tag="glimmer-$(printf '%s' "$SET" | tr '[:upper:]' '[:lower:]')" ;;   # setup's run_tag (glimmer_family.TAG "glimmer-" + build), lower case
  hy4-flash/IQ2_CH) tag="hy4-flash-iq2_ch" ;;   # names our launch preset only (see the hy4-flash block)
  *) echo "[strata-recipe] the family and set must be qwen or swift with IQ3_S, unsloth with UD-IQ4_XS-v31 or UD-IQ3_XXS, inkling-2-mini with SQ-20, qwen4-35b-a3b with Balanced or UD-Q4_K_XL, nemochonk with Compact, Ultra or GSQ-RCO-IQ3_S, glimmer with GSQ-RCO-IQ3_S, or hy4-flash with IQ2_CH, not '$FAMILY $SET'" >&2; exit 1 ;;
esac
PY=/opt/strata/terminal/python/bin/python3   # the image's python (it has no other)
knobs=/opt/club3090/strata_config.py
inst="/data/install/strata-$tag.json"        # setup's run config; `strata launch` copies it at every start
mark="/data/club3090/strata-$tag.applied"    # its sha256 as we last left it
export CLUB3090_STRATA_SETUP_SPEC_FILE="/data/club3090/strata-$tag.setup-spec"   # setup's own --spec

"$PY" "$knobs" validate "$FAMILY" || exit 1  # a bad setting stops here, before any setup (the family picks the KV formats)
mkdir -p /data/club3090

# the image entrypoint's own settings (docs/DOCKER.md upstream)
export MODEL="$SET" FAMILY MODEL_PATH=/gguf VISION=off
no_proxy_list=127.0.0.1,localhost
case "$FAMILY/$SET" in
  inkling-2-mini/*)
    unset MODEL_PATH ;;                      # the .strata files sit in setup's own models folder (see above)
  qwen4-35b-a3b/UD-Q4_K_XL)
    # the person's own GGUF files (MODEL_PATH=/gguf, the default above): setup writes the trunk view and the
    # draft layer it builds into /data/Strata-data/models/qwen4-35b-a3b/prepared, not into the read-only files.
    # It builds that draft layer once from the mtp.* tensors of Qwen/Qwen4-35B-A3B (a pinned revision, read by
    # range requests) and fetches the tokenizer, so Hugging Face stays reachable (STRATA_SOURCE: no ModelScope probe)
    no_proxy_list="$no_proxy_list,huggingface.co,.huggingface.co,.hf.co"
    # From 0.2.45 setup reads this GGUF directly instead of writing a trunk view (24.1 GB) first. On 0.2.45 the pack it
    # then made lacked the merged projections and the engine stopped on two cards; on 0.2.47 a user still had a
    # 75,000-token prompt refused (docs/UPSTREAM.md, Niko1221/Strata#12320). 0 is Strata's own switch back to the trunk view
    export STRATA_QWEN4_DIRECT_GGUF=0
    export STRATA_SOURCE=huggingface ;;
esac
case "$FAMILY" in
  inkling-2-mini|qwen4-35b-a3b|nemochonk|glimmer|hy4-flash)
    if [ "$FAMILY" != hy4-flash ]; then export VISION=on; fi   # 0.2.44's server refused pictures for hy4-flash; not tried since
    # Strata's update feed unreachable: setup and every start keep the engine and Control the pinned image ships
    # (0.2.28: "the next start of a model takes the new Control first, and the new Control installs the new engine")
    export HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 \
      http_proxy=http://127.0.0.1:9 NO_PROXY="$no_proxy_list" no_proxy="$no_proxy_list" ;;
esac
if [ "$FAMILY" = nemochonk ]; then
  # Strata 0.2.45 moved its own cut-off for reading pictures on the card from 40 GB to 24 GB. The encoder takes 1.6 GiB
  # there: on one 24 GB card that is room for experts, and on two the IQ3_S experts may no longer fit, in which case the
  # engine runs on the first card alone, with a line in its log and no error (Niko1221/Strata#12150). 0.2.47 reads them on
  # any card and makes room for each one, which isn't tested on the slugs yet. So the cut-off stays at 40 GB here: below it (or
  # when the size can't be read) pictures are read on the CPU.
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -n 1 | tr -dc '0-9')" || vram=""
  if [ "${vram:-0}" -lt 40000 ]; then export VISION=cpu; fi
fi
export GPUS="${STRATA_START_GPUS:-0,1}"
case "$FAMILY/$GPUS" in
  qwen4-35b-a3b/*,*)
    # Qwen4's GGUF setup writes one card (the Main) into the run config and leaves the split to the server, so the image
    # entrypoint, which drops a run config whose card differs from GPUS, would drop it at every start, and the draft layer
    # DRAFTING=mtp names (built at the start after the first, from an installed model that lacks it) would never come.
    # GPU_ROLES names the same cards without that check: the last card Main (Strata's own pick for identical cards, the
    # highest number), the others Helper. 0.2.45's entrypoint also deletes every saved run config in the folder that
    # lacks these roles, whatever the model, so this slug's compose has a folder of its own (dual-qwen4).
    main="${GPUS##*,}"
    roles="$main=main"
    for c in $(printf '%s' "${GPUS%,*}" | tr ',' ' '); do roles="$roles,$c=helper"; done
    export GPU_ROLES="$roles"
    unset GPUS ;;
esac
export CONTEXT="${CONTEXT:-131072}"
case "$FAMILY" in
  unsloth|qwen4-35b-a3b|nemochonk|glimmer|hy4-flash) export PRESET="club-$tag" ;;   # one preset per set: two sets of a family can share a data volume
  *)       export PRESET="club-$FAMILY" ;;   # unchanged, so existing volumes keep their launch configs
esac
launch="${XDG_STATE_HOME:-/data/state}/strata/launch/$PRESET.json"   # what the server starts from (Strata 0.2.11+)
preset="${XDG_CONFIG_HOME:-/data/config}/strata/launch-presets/$PRESET.json"   # the choices `--preset` reuses (an unset KV included)

SETUP_PORT=8090                              # the first start's setup serves here, unpublished

apply() {
  if [ -f "$launch" ]; then "$PY" "$knobs" forget "$launch" "$inst"; fi   # first: it reads the run config as the last start left it
  "$PY" "$knobs" apply "$inst" "$inst"
  if [ -f "$preset" ]; then "$PY" "$knobs" preset "$preset"; fi
  sha256sum "$inst" > "$mark"
}
healthy() {  # <port>
  "$PY" -c 'import sys, urllib.request
try:
    urllib.request.urlopen("http://127.0.0.1:%s/health" % sys.argv[1], timeout=3)
except Exception:
    sys.exit(1)' "$1"
}
start() {  # <port>: run the image's entrypoint until it serves on <port> (or exit with it if it stops)
  PORT="$1" /opt/strata/entrypoint.sh run &
  child=$!
  trap 'kill -TERM "$child" 2>/dev/null; wait "$child"; exit $?' TERM INT
  while kill -0 "$child" 2>/dev/null && ! healthy "$1"; do sleep 5; done
  if ! kill -0 "$child" 2>/dev/null; then wait "$child"; exit $?; fi
}
stop() {
  kill -TERM "$child"
  wait "$child" || true
  trap - TERM INT
}

if [ "$FAMILY" = hy4-flash ]; then
  # Strata 0.2.44's launcher, server and strata-hy4 engine have five faults here on a 24 GB card. 0.2.45's source fixes
  # 1, 2, 3 and 5. Each workaround goes once the slug is tested without it (docs/UPSTREAM.md, the two Hy4.1-Flash rows):
  #  1. the launcher sets STRATA_HY4_FLASH_CPU_WORKERS=0 for "auto", which the engine refuses: the engine's own rule for
  #     a 3090 instead (half the CPU threads, 4 to 12);
  #  2. it passes `--draft dfly2.1` when the drafter's real file name says so, and the engine only takes `dfly`: the
  #     drafter is mounted a second time under a plain name, and the link Strata looks for points there;
  #  3. its memory-borrowing prompt mode (STRATA_HY4_FLASH_PREFILL_BORROW, on by itself on a 24 GB card, from
  #     1,024 tokens) fails long prompts with "invalid device ordinal": off;
  #  4. the server refuses every picture for this engine, so the vision file isn't loaded (VISION=off, above);
  #  5. the engine's first pass can compute garbage: the warm-up below.
  # From 0.2.47 the engine package holds two programs, and 0.2.47 gave a GGUF to the one that reads .strata packs, which
  # stops on its options (Niko1221/Strata#12611; fixed in 0.2.48, not tried without this yet). STRATA_BIN is Strata's own
  # setting for the program to use.
  view=/data/club3090/hy4-flash-iq2_ch
  rm -rf "$view"
  mkdir -p "$view"
  for f in Hy4.1-flash-IQ2_CH-00001-of-00002.gguf Hy4.1-flash-IQ2_CH-00002-of-00002.gguf; do
    [ -f "/gguf/$f" ] || { echo "[strata-recipe] missing $f in the mounted model folder: bash scripts/setup.sh strata/hy41-flash-iq2ch-single fetches it" >&2; exit 1; }
    ln -s "/gguf/$f" "$view/$f"
  done
  [ -f /companions/hy41-drafter-q8_0.gguf ] || { echo "[strata-recipe] the drafter file isn't mounted: bash scripts/setup.sh strata/hy41-flash-iq2ch-single fetches it" >&2; exit 1; }
  ln -s /companions/hy41-drafter-q8_0.gguf "$view/Hy4.1-flash-DFly2.1-Q8_0.gguf"
  workers=$(( $(nproc) / 2 ))
  [ "$workers" -le 12 ] || workers=12
  [ "$workers" -ge 4 ] || workers=4
  export MODEL_PATH="$view/Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
  export STRATA_SET="STRATA_HY4_FLASH_CPU_WORKERS=$workers STRATA_HY4_FLASH_PREFILL_BORROW=0"
  for f in /opt/strata/components/shapes/hy4/engine/*/strata-hy4-gguf; do
    if [ -x "$f" ]; then export STRATA_BIN="$f"; fi
  done
  if [ "${SAVE_CHATS:-}" = off ]; then
    export STRATA_HY4_FLASH_SESSION_DIR=off     # Strata's own word for no chat folder (serve/hy4_kind.py resolve_session_cache_dir)
  fi
  # Strata's saved choices would win over a setting that is no longer given (its expert budget and drafter path are
  # among them), so every start begins without them
  rm -f "$preset" "$launch"
  start "${PORT:-8080}"
  "$PY" /opt/club3090/hy4_flash_warmup.py "${PORT:-8080}" || true   # it reports its own failure; the server stays up
  wait "$child"
  exit $?
fi

if [ ! -f "$inst" ]; then
  echo "[strata-recipe] first start for this model in this topology: setup first, on port $SETUP_PORT (not published)"
  start "$SETUP_PORT"
  stop
fi
if [ -f "$inst" ]; then
  apply
else
  echo "[strata-recipe] WARNING: setup left no $inst, so club-3090's settings are not applied" >&2
fi

start "${PORT:-8080}"
running() {  # what this start runs of our settings: the launch config it started from (the run config before 0.2.11)
  if [ -f "$launch" ]; then "$PY" "$knobs" effective "$launch"; else "$PY" "$knobs" effective "$inst"; fi
}
if [ -f "$inst" ] && ! sha256sum -c "$mark" >/dev/null 2>&1; then
  # setup ran during this start anyway: apply again, and restart once if what Strata runs differs from the settings
  before="$(running)"
  apply
  if [ "$before" != "$("$PY" "$knobs" effective "$inst")" ]; then
    echo "[strata-recipe] setup ran during this start and dropped a setting: restarting Strata once to read it"
    stop
    exec /opt/strata/entrypoint.sh run
  fi
elif [ -f "$inst" ] && [ "$(running)" != "$("$PY" "$knobs" effective "$inst")" ]; then
  echo "[strata-recipe] WARNING: Strata runs $(running)" >&2
  echo "[strata-recipe]          where the settings give $("$PY" "$knobs" effective "$inst")" >&2
  echo "[strata-recipe]          (a value saved on Strata's own Settings page stays while its setting here is unset)" >&2
fi
wait "$child"
