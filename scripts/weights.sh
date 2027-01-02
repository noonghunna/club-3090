#!/usr/bin/env bash
# weights.sh — the weights folders a slug mounts, and removing them safely (#1814).
#
#   bash scripts/weights.sh show     <slug> [--json] [--model-dir DIR]
#   bash scripts/weights.sh remove   <slug> --dry-run [--json]
#   bash scripts/weights.sh remove   <slug> --yes --digest D [--allow-shared]
#   bash scripts/weights.sh coverage [--json] [--model-dir DIR]
#   bash scripts/weights.sh folders  [--json]
#
# show    every folder the slug's compose mounts (its own weights and its
#         companions: a drafter, a vision projector), with symlinks resolved, its
#         state and size, and the other slugs that use it.
# remove  deletes ONLY the recipe's `files:` in those folders (of a glob's
#         matches, only files hf's repo listing names, when the folder has one),
#         after printing exactly what goes. It refuses — and deletes nothing —
#         while another slug needs a file (deprecated slugs count; --allow-shared
#         overrides), while a running container mounts the folder, for a path
#         that leaves the model directories, and for a recipe with no `files:`
#         list. On a terminal it asks after printing the plan; unattended it needs
#         --yes AND the dry run's --digest, so nothing is deleted that wasn't read
#         first. Rules and exit codes: scripts/lib/weights_folders.py. When the
#         removal leaves an engine no slug it can pick, a note says its next
#         pin bump skips the boot test (it never refuses).
# coverage  read-only: the slug each engine's next pin bump boots — the latest
#         single-GPU slug with complete weights, else the latest such dual/multi
#         one the rig has the GPUs for, else none and why — whether it needs
#         --force, and its size. A MODEL_DIR that isn't a directory is an error.
#
# folders  the models folder and, when MODEL_DIR_2 is set, the second one on another
#         disk: free space, what is where, and the links that show the second one's
#         models in MODEL_DIR (made here when missing).
#
# MODEL_DIR comes from your settings (`bash scripts/settings.sh show`), like
# switch.sh; export it to look at another model dir.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONUTF8="${PYTHONUTF8:-1}"
# shellcheck source=lib/club-config.sh
source "${ROOT_DIR}/scripts/lib/club-config.sh"

case "${1:-}" in
  show|remove|coverage|folders) ;;
  -h|--help|help|"")
    sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    [[ -n "${1:-}" ]] && exit 0 || exit 1
    ;;
  *) echo "[weights] unknown command: $1 (show | remove | coverage | folders)" >&2; exit 1 ;;
esac

# Only the keys this needs, not every setting: MODEL_DIR, and the file knobs a
# launch would apply to every llama.cpp compose (weights_folders counts them as
# extra users, never instead of a compose's own files).
_md_src=""
[[ -n "${MODEL_DIR:-}" ]] && _md_src=environment
for _k in MODEL_DIR MODEL_DIR_2 GGUF_FILE DRAFT_FILE MMPROJ_FILE; do
  if [[ -z "${!_k+x}" ]] && _v="$(club_config_get "$_k" "$ROOT_DIR" 2>/dev/null)"; then
    export "$_k=$_v"
  fi
done
unset _k _v
# Exported above, a saved MODEL_DIR looks like the shell's own: say which it was.
[[ -z "$_md_src" && -n "${MODEL_DIR:-}" ]] && _md_src=settings

if [[ "$1" == "folders" ]]; then
  exec python3 "${ROOT_DIR}/scripts/lib/model_dirs.py" folders --root "$ROOT_DIR" "${@:2}"
fi
# --model-dir looks at another folder; MODEL_DIR_2 belongs to MODEL_DIR only.
# shellcheck source=lib/model-dirs.sh
source "${ROOT_DIR}/scripts/lib/model-dirs.sh"
[[ " $* " == *" --model-dir"* ]] || club_second_dir_link "[weights]" || exit 1
exec python3 "${ROOT_DIR}/scripts/lib/weights_folders.py" --root "$ROOT_DIR" ${_md_src:+--model-dir-source "$_md_src"} "$@"
