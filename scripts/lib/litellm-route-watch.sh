#!/usr/bin/env bash
#
# litellm-route-watch.sh — self-heal for a PRUNED primary route.
#
# The renderer (litellm_sync.py) emits routes only for endpoints that answer
# /v1/models at render time. During a recreation window (the 05:00 auto-update
# train, a switch.sh teardown) a render can prune a route whose engine comes
# back minutes later — and nothing re-renders until the next switch/teardown.
# Until then the gateway answers "Invalid model name" (incident 2026-11-29
# 07:00-07:35: qengine recreated 07:37, five morning cron jobs failed).
#
# This watch detects that drift — gateway catalog missing a primary while the
# endpoint itself serves it — and re-renders. litellm-sync restarts the
# gateway ONLY when the rendered file actually changed.
#
# Prints a line ONLY when it repaired something (or saw a repairable drift it
# could not fix); empty stdout = nothing to do (watchdog pattern).
# An engine that is itself down is a real outage, not gateway drift — the
# fleet/GPU monitors own that; this watch stays silent for it.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONUTF8="${PYTHONUTF8:-1}"

# primaries owned by this rig: "port:model" (local engines only — the cloud
# block is not ours to prune and has no local endpoint to probe).
PRIMARYS=("8197:qwen3.8-27b" "8092:qwen3-4b")

# Gateway key: authoritative copy on this rig (rotated 2026-12-06; the old
# placeholder key makes /model/info answer 400 "No connected db", which this
# watch used to misread as "gateway down" and silently disable itself).
GW_KEY="$(grep -E '^LITELLM_MASTER_KEY=' /home/alex/.config/club-3090/secrets.env 2>/dev/null | cut -d= -f2-)"

# gateway catalog, one model name per line (json-parsed: no space assumptions)
mapfile -t CATALOG < <(curl -s -m 10 -H "Authorization: Bearer ${GW_KEY}" \
  http://127.0.0.1:4000/model/info 2>/dev/null \
  | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    print("\n".join(str(m.get("model_name") or "") for m in d.get("data", [])))
except Exception:
    pass' 2>/dev/null || true)
# Empty catalog = gateway itself unreachable: not this watch's problem
# (a dead gateway is a real outage; the fleet monitors own it).
[ "${#CATALOG[@]}" -gt 0 ] || exit 0

in_catalog() {
  local m="$1" x
  for x in "${CATALOG[@]}"; do [ "$x" = "$m" ] && return 0; done
  return 1
}

for pair in "${PRIMARYS[@]}"; do
  port="${pair%%:*}"
  model="${pair#*:}"
  # already advertised by the gateway -> healthy
  in_catalog "$model" && continue
  # endpoint serving the model while the gateway dropped it = drift
  live="$(curl -s -m 5 "http://127.0.0.1:${port}/v1/models" 2>/dev/null || true)"
  case "$live" in *"$model"*)
    out="$(bash "${ROOT_DIR}/scripts/lib/litellm-sync.sh" 2>&1 | tail -2 || true)"
    case "$out" in
      *"no change"*)
        # renderer refuses to restore (e.g. probe raced the endpoint going
        # down again): report, do not loop
        echo "[litellm-route-watch] drift seen for ${model} (port ${port}) but sync rendered no change: ${out}" ;;
      *)
        echo "[litellm-route-watch] restored missing route ${model} (port ${port}): ${out}" ;;
    esac
    ;;
  # endpoint not serving it = engine down (or mid-load): silent, other monitors
  esac
done
