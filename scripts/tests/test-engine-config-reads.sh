#!/usr/bin/env bash
# c3-test-tier: docker-image
# Gate: does the pinned engine READ every key a launch setting writes into its config?
# (scripts/lib/profiles/engine_config_reads.py; evidence in engine-config-reads.json)
#
# THE CLASS THIS CATCHES. #1723 wrote Strata's MAX_TOKENS into the run config as `max_tokens`; Strata reads
# that key only in its vision encoder class, so the setting did nothing, and every gate passed:
# test-launch-knobs proves a value reaches the container, not that the engine uses it. Measured 2026-10-17:
# MAX_TOKENS=64, and a request without max_tokens of its own ran 1,514 tokens.
#
#   verify, per engine whose pinned image is local: the server source and --help out of that image.
#      ⚠️ An image that isn't local can't be checked: the skip is printed, never silent, and
#      test-engine-config-reads-check.sh (selftest + check, no docker) still holds the pin to the last
#      verified one, so a pin bump stays red until someone runs `verify <engine> --record` on the new image.
# Not covered (engine_config_reads.py says why): values; settings handed to the engine's setup; keys a launcher
# writes whatever the settings say (Maya's fixed maya.json keys); a setting read other than through env("X").
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1   # the launcher folders are mounted into the containers: leave no __pycache__
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
T="scripts/lib/profiles/engine_config_reads.py"

rc=0
echo "== verify: the evidence, in each pinned image (selftest + check: test-engine-config-reads-check.sh)"
if ! command -v docker >/dev/null 2>&1; then
  echo "  ⊘ docker unavailable: image checks skipped (test-engine-config-reads-check.sh still holds each pin to its verified image)"
else
  for e in $(python3 "$T" engines); do
    pin="$(python3 "$T" pin "$e")"
    if docker image inspect "$pin" >/dev/null 2>&1; then
      python3 "$T" verify "$e" || rc=1
    else
      echo "  ⊘ $e: $pin not pulled here: its image check skipped (test-engine-config-reads-check.sh still holds the pin to the verified one)"
    fi
  done
fi

if [[ "$rc" -eq 0 ]]; then echo "test-engine-config-reads: ok"; else echo "test-engine-config-reads: FAILED" >&2; fi
exit "$rc"
