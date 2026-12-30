#!/usr/bin/env bash
# steering.sh — the activation-steering vectors for QEngine: list, download, delete.
#
#   bash scripts/steering.sh list   [<slug> | <model>] [--json]
#   bash scripts/steering.sh get    <slug> | <model> | <vector>
#   bash scripts/steering.sh remove <vector>
#
# list    the vectors that fit, which are on disk, and your own files next to them.
# get     downloads the published vector (under 2 MB), checks its sha256, and writes the
#         two files QEngine needs. Nothing is turned on.
# remove  deletes a vector `get` downloaded. A file of your own is never touched.
#
# The published vectors make a model refuse far less. They are off by default: turn one
# on for a slug with
#   bash scripts/switch.sh --set <slug> STEERING=<vector>          every request
#   bash scripts/switch.sh --set <slug> STEERING=<vector>:on-request   only requests that name it
# and off again with --unset <slug> STEERING, or for one launch with STEERING=off.
# From the next launch. docs/engines/QENGINE.md -> Activation steering.
#
# They live next to the weights, in $MODEL_DIR/qengine-vectors (QE_VECTORS_DIR moves it).
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONUTF8="${PYTHONUTF8:-1}"

case "${1:-}" in
  list|get|remove) exec python3 "${ROOT_DIR}/scripts/lib/steering.py" "$@" --root "$ROOT_DIR" ;;
  -h|--help|help|"")
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'
    [[ -n "${1:-}" ]] && exit 0 || exit 1
    ;;
  *) echo "[steering] unknown command: $1 (list | get | remove)" >&2; exit 1 ;;
esac
