#!/usr/bin/env bash
# c3-test-tier: catalog
# Gate: does the pinned engine READ every key a launch setting writes into its config? The
# docker-free half (scripts/lib/profiles/engine_config_reads.py; evidence in engine-config-reads.json).
#
# THE CLASS THIS CATCHES. #1723 wrote Strata's MAX_TOKENS into the run config as `max_tokens`; Strata reads
# that key only in its vision encoder class, so the setting did nothing, and every gate passed:
# test-launch-knobs proves a value reaches the container, not that the engine uses it. Measured 2026-10-17:
# MAX_TOKENS=64, and a request without max_tokens of its own ran 1,514 tokens.
#
#   1. selftest: the checks against synthetic sources (a key read only in Vision.__init__ fails, --spec
#      fails when --help lists only --spec-min-p, ...): the positive and negative controls, every run;
#   2. check (no docker): the real launcher code, run once per setting, writes only keys with evidence;
#      no evidence is stale; the evidence was verified on the image the engine profile pins NOW.
# The image leg (the evidence, read out of each pinned image) is test-engine-config-reads.sh, which needs
# docker and the pulled images; these two steps were its steps 1-2 and need neither.
# Step 2 also runs inside test-strata-config-knobs / test-maya-config-knobs, the tests a launcher edit runs.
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
echo "== 1. selftest"
python3 "$T" selftest || rc=1
echo "== 2. check: what the launchers write has evidence, on the pinned image"
python3 "$T" check || rc=1

if [[ "$rc" -eq 0 ]]; then echo "test-engine-config-reads-check: ok"; else echo "test-engine-config-reads-check: FAILED" >&2; fi
exit "$rc"
