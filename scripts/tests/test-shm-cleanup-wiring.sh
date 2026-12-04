#!/usr/bin/env bash
# c3-test-tier: unit
# test-shm-cleanup-wiring — switch.sh runs scripts/lib/shm-cleanup.sh before every boot, and a
# cleanup failure can never fail that boot (`|| true`). The docker-free half of test-shm-cleanup.sh,
# whose functional leg (which segments the helper removes) needs docker and a local alpine/busybox
# image; this half needs neither, so it runs everywhere the suite runs.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
fails=0
fail() { echo "✗ $*" >&2; fails=$((fails+1)); }

# Static: switch.sh must call the helper before `compose up`, and never let it fail the boot.
sw="$(command grep -nE 'lib/shm-cleanup\.sh" \|\| true' scripts/switch.sh | head -1 | cut -d: -f1)"
# (the compose line may carry a second -f: switch.sh adds the club3090.slug label override)
up="$(command grep -nE 'COMPOSE_BIN\} -f "\$\{file\}" .*up -d' scripts/switch.sh | head -1 | cut -d: -f1)"
[[ -n "$sw" && -n "$up" && "$sw" -lt "$up" ]] || fail "switch.sh must run lib/shm-cleanup.sh (|| true) before compose up (cleanup line='${sw}', up line='${up}')"

if [[ "$fails" -gt 0 ]]; then
  echo "test-shm-cleanup-wiring: $fails failure(s)" >&2
  exit 1
fi
echo "test-shm-cleanup-wiring: ok (switch.sh line ${sw} runs lib/shm-cleanup.sh || true, before compose up at line ${up})"
