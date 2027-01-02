# model-dirs.sh — sourced. The launchers' bash door to scripts/lib/model_dirs.py: a second
# models folder, MODEL_DIR_2 (that file documents the rules).
#
#   club_second_dir                       MODEL_DIR_2 as it is in effect, or nothing
#   club_second_dir_link [PREFIX]         make/refresh the links in MODEL_DIR; says what it
#                                         changed on stderr. Exit 2: MODEL_DIR_2 can't be used.
#   club_second_dir_override COMPOSE      print the compose override that mounts MODEL_DIR_2,
#                                         or nothing. Exit 2: it can't work with this compose.
#   club_second_dir_place TO NAME=GB...   pick the folder for a download: "<GB first> <GB second>
#                                         <folders placed in MODEL_DIR_2>" (setup.sh)
#   club_second_dir_sees FILE             can a container that mounts MODEL_DIR read FILE?
#   club_second_dir_offline PATH          say why PATH, a file under MODEL_DIR, is missing when
#                                         it is behind a link whose target isn't there; else exit 1
#
# The setting is read from the shell, else from the saved settings: gpu-mode hands those to
# compose in an env file and never exports them. With MODEL_DIR_2 unset each returns at once.

export PYTHONUTF8="${PYTHONUTF8:-1}"   # model_dirs.py (#779)
_CLUB_MODEL_DIRS_LIB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_CLUB_MODEL_DIRS_ROOT="${_CLUB_MODEL_DIRS_LIB%/scripts/lib}"

# club_second_dir — MODEL_DIR_2 as it is in effect, or nothing.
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

club_second_dir_link() {
  [[ -n "$(club_second_dir)" ]] || return 0
  _club_model_dirs link --prefix "${1:-[models]}"
}

club_second_dir_override() {
  [[ -n "$(club_second_dir)" ]] || return 0
  _club_model_dirs override --compose "$1" --compose-bin "${COMPOSE_BIN:-docker compose}"
}

club_second_dir_place() {
  _club_model_dirs place --to "$@"
}

club_second_dir_offline() {
  local path="$1" up="${MODEL_DIR:-}"
  [[ -n "$up" && "$path" == "$up"/* ]] || return 1
  up="${up}/$(cut -d/ -f1 <<<"${path#"$up"/}")"
  [[ -L "$up" && ! -e "$up" ]] || return 1
  printf '%s -> %s\n' "$up" "$(readlink "$up")"
}

club_second_dir_sees() {
  [[ -n "$(club_second_dir)" ]] || return 1
  _club_model_dirs sees --file "$1" 2>/dev/null
}
