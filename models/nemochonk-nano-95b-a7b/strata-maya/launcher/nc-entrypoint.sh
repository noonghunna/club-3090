#!/bin/sh
# Project Maya entrypoint for the nemochonk-nano-95b-a7b strata-maya composes (Maya's maya-nemochonk engine, v1.2.35 on
# in club-3090's image); the compose mounts this file and nc_prepare.py / nc_settings.py beside it.
#
#   Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
#
# The image (strata-maya-club3090) has no entrypoint of its own and Maya's own setup (maya.sh) is not used: the weights
# come from our model directory, mounted read-only (the quant's own folder of Maya's GGUF repo on /gguf, its vision
# projector on /vision), and the tokenizer and the config are written on /data. maya-nemochonk reads the GGUF in place
# (the second part, when there is one, beside the first), with the model's MTP block inside it.
#
#   SETUP_ONLY=1        check the files, extract the tokenizer, write the config, then exit (so the boot that gets
#                       benched is not the one that did the one-time work)
#   REPACK=1            extract the tokenizer again
#   VERIFY=0            skip the one-time SHA-256 check of the files
#   MAYA_GPUS           the cards to start on, as the container sees them: "0", "0,1" or "0,1,2,3" (the compose sets
#                       it). maya-nemochonk spreads the model over them itself (--gpus: tensor parallel or a layer
#                       split, its own choice; Maya measured TP=3 on three V100s and PP=2 on two)
#   CONTEXT             --max-context (default 262144; Maya's own setup defaults to 32768 and offers up to 1M).
#                       nc_settings.py validates it (>= 4096)
#   REASONING_EFFORT, ENABLE_THINKING, TEMP, TOP_P, TOP_K, MIN_P, PRESENCE_PENALTY, REPEAT_PENALTY, SERVED_NAME,
#   LOOP_GUARD, KV, DRAFTING, THREADS, VRAM_RESERVE_GB
#                       written into maya-nemochonk.json at every boot by nc_prepare.py through nc_settings.py (its
#                       header maps each to Maya's key); unset = the defaults below. A bad value stops the boot before
#                       the SHA-256 check.
#
# The server's defaults for requests that name none, with nothing set: effort high (the model's own; NemoChonk always
# thinks, low is its lightest), sampling 1.0 / 1.0 / min_p 0.005 (mistralai's card), the name nemochonk-nano-95b-a7b,
# the cache in f16 (--kv auto: Q8 past 512K positions), drafting auto (Maya's setup's rule on two or four cards; on one
# card club-3090's choice from its A/B, where Maya's rule is off). A request's own reasoning_effort wins, and so do the Chat settings saved from Maya's web page. Pictures are
# read through the projector (maya-nemochonk --mmproj). One request at a time.
#
# Its one argument is the quant (nemochonk-maya-s, -m or -l), fixed by the compose, never a setting, so a saved value
# can't point the slug at other files. Each quant has its own folder on /data.
set -eu
umask 0002                   # group-writable, so the launcher's user can clear /data
TAG="${1:?the quant (nemochonk-maya-s, nemochonk-maya-m or nemochonk-maya-l) is the argument to this script}"
here="$(dirname "$0")"

/opt/maya/.venv/bin/python "$here/nc_prepare.py" --tag "$TAG" --context "${CONTEXT:-262144}" \
  --gpus "${MAYA_GPUS:-0}" --verify "${VERIFY:-1}" --repack "${REPACK:-0}"

if [ "${SETUP_ONLY:-0}" = "1" ]; then
  echo "[maya-recipe] setup done: /data/$TAG"
  exit 0
fi
cd /opt/maya
exec /opt/maya/.venv/bin/python /opt/maya/serve/server.py --engine maya --config "/data/$TAG/maya-nemochonk.json" \
  --host 0.0.0.0 --port 8080
