#!/bin/sh
# Project Maya entrypoint for the deepseek-v4.1-flash-1214 strata-maya composes (Maya's maya-ds4 engine); every compose
# mounts this file and ds1214_prepare.py / ds1214_settings.py beside it. The image (strata-maya-club3090, Maya v1.2.23
# on: Maya-M is the last of the three quants Maya added) has no entrypoint of its own and Maya's own setup (maya.sh) is
# not used: the weights come from our model directory, mounted read-only at /gguf (the quant's folder), /engram
# (Maya-S / Maya-M: Maya-XS's n-gram table pair), /dspark (the drafter) and /vision (the vision tower), and the pack is
# built on /data.
#
#   SETUP_ONLY=1        check the files, build the pack, write the config, then exit (so the boot that gets
#                       benched is not the one that did the one-time work)
#   REPACK=1            build the pack again (the learned expert profile is kept)
#   VERIFY=0            skip the one-time SHA-256 check of the files
#   MAYA_GPUS           the cards to start on, as the container sees them: "0" (single), "0,1" (dual), "0,1,2,3"
#                       (multi4); the compose sets it
#   MAYA_TP             --tp: 1 (the compose default) is a layer split on two or four GPUs, each GPU its own layers
#                       with whole experts - what Maya's setup writes for its GGUF quants, whose experts split only in
#                       whole blocks (a wider group needs MAYA_DS4_TP_GGUF_UNEVEN=1)
#   CONTEXT             --max-context (default 65536); ds1214_settings.py validates it (>= 4096)
#   REASONING_EFFORT, ENABLE_THINKING, THINKING_BUDGET, TEMP, TOP_P, TOP_K, MIN_P, PRESENCE_PENALTY,
#   REPEAT_PENALTY, SERVED_NAME, THREADS, MMAP_EXPERTS, LOOP_GUARD
#                       written into maya-ds4.json at every boot by ds1214_prepare.py through ds1214_settings.py
#                       (its header maps each to Maya's key); unset = the defaults below. A bad value stops
#                       the boot before the SHA-256 check.
#
# The server's defaults for requests that name none, with nothing set: effort high, the quant's own sampling (Maya-XS
# 0.6 / 0.95 / top_k 20, Maya-S and Maya-M DeepSeek's 1.0 / 1.0, as Maya's own setup writes them), the name
# deepseek-v4.1-flash-1214, and a CPU lane of half the CPUs (nproc / 2). A request's own reasoning_effort /
# chat_template_kwargs win, and so do the Chat settings saved from Maya's web page (maya.shared-settings.json next to
# the config).
#
# Its one argument is the quant (1214-maya-xs, 1214-maya-s or 1214-maya-m: Maya's own setup keys), fixed by the
# compose, never a setting, so a saved value can't point a slug at another quant's pack. Each quant has its own folder
# on /data, apart from the 1017 recipe's (maya-xs, maya-s) in the same volume.
set -eu
umask 0002                   # group-writable, so the launcher's user can clear /data
TAG="${1:?the quant (1214-maya-xs, 1214-maya-s or 1214-maya-m) is the argument to this script}"
here="$(dirname "$0")"

/opt/maya/.venv/bin/python "$here/ds1214_prepare.py" --tag "$TAG" --context "${CONTEXT:-65536}" \
  --gpus "${MAYA_GPUS:-0,1}" --tp "${MAYA_TP:-1}" --verify "${VERIFY:-1}" --repack "${REPACK:-0}"

if [ "${SETUP_ONLY:-0}" = "1" ]; then
  echo "[maya-recipe] setup done: /data/$TAG"
  exit 0
fi
cd /opt/maya
exec /opt/maya/.venv/bin/python /opt/maya/serve/server.py --engine strata --config "/data/$TAG/maya-ds4.json" \
  --host 0.0.0.0 --port 8080
