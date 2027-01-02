# model-dirs.sh — sourced. The scripts' bash door to scripts/lib/model_dirs.py: where a model
# is, with a second models folder (MODEL_DIR_2) on another disk. That file has the rule.
#
#   club_second_dir                   MODEL_DIR_2 as it is set, or nothing
#   club_second_dir_use [PREFIX]      check it, say on stderr what is wrong with it, and set
#                                     MODEL_DIR_2 in this shell to what applies to this run
#                                     (empty: none). Exit 2: it can't be used as it is set.
#   club_model_paths ROOT REL...      where each REL is, one path per line; ROOT is MODEL_DIR
#   club_second_dir_override COMPOSE  print the compose override for models on the second
#                                     disk, or nothing. Exit 2: it can't be made.
#   club_second_dir_place TO NAME=GB...   pick the disk for a download: "<GB first>
#                                     <GB second> <folders for MODEL_DIR_2>" (setup.sh)
#
# The setting is read from the shell, else from the saved settings: gpu-mode hands those to
# compose in an env file and never exports them. With MODEL_DIR_2 unset nothing runs here.

export PYTHONUTF8="${PYTHONUTF8:-1}"   # model_dirs.py (#779)
_CLUB_MODEL_DIRS_LIB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_CLUB_MODEL_DIRS_ROOT="${_CLUB_MODEL_DIRS_LIB%/scripts/lib}"

club_second_dir() {
  if [[ -n "${MODEL_DIR_2+x}" ]]; then
    printf '%s' "$MODEL_DIR_2"
  elif declare -F club_config_get >/dev/null; then
    club_config_get MODEL_DIR_2 "$_CLUB_MODEL_DIRS_ROOT" 2>/dev/null || true
  fi
}

# model_dirs.py resolves both folders itself (the shell, then the saved settings). MODEL_DIR is
# passed on because a launcher may hold it unexported.
_club_model_dirs() {
  local cmd="$1"; shift
  if [[ -n "${MODEL_DIR:-}" ]]; then
    MODEL_DIR="$MODEL_DIR" MODEL_DIR_2="$(club_second_dir)" python3 "$_CLUB_MODEL_DIRS_LIB/model_dirs.py" "$cmd" --root "$_CLUB_MODEL_DIRS_ROOT" "$@"
  else
    python3 "$_CLUB_MODEL_DIRS_LIB/model_dirs.py" "$cmd" --root "$_CLUB_MODEL_DIRS_ROOT" "$@"
  fi
}

club_second_dir_use() {
  [[ -n "$(club_second_dir)" ]] || return 0
  local _second
  _second="$(_club_model_dirs use --prefix "${1:-[models]}")" || return 2
  export MODEL_DIR_2="$_second"
}

club_model_paths() {
  local root="$1"; shift
  [[ $# -gt 0 ]] || return 0
  if [[ -n "$(club_second_dir)" ]] && MODEL_DIR="$root" _club_model_dirs at -- "$@"; then
    return 0
  fi
  printf '%s\n' "${@/#/${root}/}"
}

club_second_dir_override() {
  [[ -n "$(club_second_dir)" ]] || return 0
  _club_model_dirs override --compose "$1" --compose-bin "${COMPOSE_BIN:-docker compose}"
}

club_second_dir_place() {
  _club_model_dirs place --to "$@"
}
