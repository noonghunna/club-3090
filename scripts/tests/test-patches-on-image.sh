#!/usr/bin/env bash
# c3-test-tier: docker-image
# Gate: do the active code patches of each engine still apply to its PINNED image?
# (scripts/check-patches-on-image.py; its mocked unit test is test-check-patches-on-image.sh)
#
# For every engine with at least one active code patch on a live slug, when its pinned image is
# local: run the patches in throwaway containers (--rm --network none --pull never, no GPU, no
# weights). A pinned image that isn't local can't be checked: the skip is printed, never silent.
# needs_gpu patches (fa2-fp8kv-sm86) report `SKIPPED (needs GPU)` here and count as neither a
# pass nor a failure; run the script with --with-gpu by hand while no model is serving.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1   # the patch folders are mounted into the containers: leave no __pycache__
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
T="scripts/check-patches-on-image.py"

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "test-patches-on-image: skipped (docker unavailable)"
  exit 0
fi
if ! engines="$(python3 "$T" --list-engines)"; then
  echo "test-patches-on-image: FAILED (--list-engines)" >&2
  exit 1
fi
if [[ -z "$engines" ]]; then
  echo "test-patches-on-image: FAILED (no engine has an active code patch: the catalog read nothing)" >&2
  exit 1
fi

rc=0
ran=0
while IFS=$'\t' read -r eng img; do
  [[ -n "$eng" ]] || continue
  if docker image inspect "$img" >/dev/null 2>&1; then
    echo "== $eng ($img)"
    python3 "$T" "$eng" "$img" || rc=1
    ran=$((ran + 1))
  else
    echo "  ⊘ $eng: $img not pulled here: its patch check skipped"
  fi
done <<<"$engines"

if [[ "$ran" -eq 0 ]]; then
  echo "test-patches-on-image: skipped (no pinned image with active code patches is local)"
  exit 0
fi
if [[ "$rc" -eq 0 ]]; then echo "test-patches-on-image: ok ($ran engine(s) checked)"; else echo "test-patches-on-image: FAILED" >&2; fi
exit "$rc"
