#!/bin/sh
# Project Maya entrypoint for the qwen4-35b-a3b strata-maya compose (Maya's maya-qwen4moe engine, v1.2.0 on); the
# compose mounts this file and q4_prepare.py / q4_settings.py beside it.
#
#   Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
#
# The image (strata-maya-club3090) has no entrypoint of its own and Maya's own setup (maya.sh) is not used: the weights
# come from our model directory, each file mounted read-only into /gguf under the name Maya's setup gives it (unsloth's
# UD-Q4_K_XL GGUF in its two parts), and the tokenizer, the engine's calibration store and
# the config are written on /data.
#
#   SETUP_ONLY=1        check the files, export the tokenizer, write the config, then exit (so the boot that gets
#                       benched is not the one that did the one-time work)
#   REPACK=1            export the tokenizer again
#   VERIFY=0            skip the one-time SHA-256 check of the files
#   MAYA_GPUS           the card to start on, as the container sees it: "0" (the compose sets it). maya-qwen4moe
#                       computes on one card (no tensor or expert parallel in v1.2.5)
#   CONTEXT             --max-context (default 262144: at 131072, Maya's own default, v1.2.5 returns NaN logits on
#                       long prompts on one 3090 with this quant; see the compose). q4_settings.py validates it (>= 4096)
#   REASONING_EFFORT, ENABLE_THINKING, TEMP, TOP_P, TOP_K, MIN_P, PRESENCE_PENALTY, REPEAT_PENALTY, SERVED_NAME, LOOP_GUARD, KV,
#   DRAFTING, THREADS, VRAM_RESERVE_GB
#                       written into maya-qwen4.json at every boot by q4_prepare.py through q4_settings.py (its header
#                       maps each to Maya's key); unset = the defaults below. A bad value stops the boot before the
#                       SHA-256 check.
#
# The server's defaults for requests that name none, with nothing set: effort high (the model's own; off turns thinking
# off) and sampling 1.0 / 0.95 / 20 / 0 (Qwen's card), the name qwen4-35b-a3b, drafting auto (maya-qwen4moe measures
# at its first start whether the MTP block pays here and keeps it on /data), the cache in Q8_0. A request's own
# reasoning_effort wins, and so do the Chat settings saved from Maya's web page. Text only (v1.2.5's GPU backend reads no pictures).
# One request at a time.
#
# Its one argument is the quant (qwen4-ud-q4_k_xl), fixed by the compose, never a setting, so a saved value can't point
# the slug at other files. Each quant has its own folder on /data.
set -eu
umask 0002                   # group-writable, so the launcher's user can clear /data
TAG="${1:?the quant (qwen4-ud-q4_k_xl) is the argument to this script}"
here="$(dirname "$0")"

/opt/maya/.venv/bin/python "$here/q4_prepare.py" --tag "$TAG" --context "${CONTEXT:-262144}" \
  --gpus "${MAYA_GPUS:-0}" --verify "${VERIFY:-1}" --repack "${REPACK:-0}"

if [ "${SETUP_ONLY:-0}" = "1" ]; then
  echo "[maya-recipe] setup done: /data/$TAG"
  exit 0
fi
cd /opt/maya
exec /opt/maya/.venv/bin/python /opt/maya/serve/server.py --engine maya --config "/data/$TAG/maya-qwen4.json" \
  --host 0.0.0.0 --port 8080
