#!/usr/bin/env bash
# install-hooks.sh — install club-3090's git hooks (pre-push, commit-msg) into this clone.
#
#   bash scripts/install-hooks.sh              # install, or update the hooks this script installed
#   bash scripts/install-hooks.sh --force      # also replace a hook installed by something else
#                                              # (kept as <hook>.pre-club3090, or .pre-club3090.N)
#   bash scripts/install-hooks.sh --uninstall  # remove only the hooks this script installed
#   bash scripts/install-hooks.sh --where      # print the hooks directory and change nothing
#
# The hooks (sources in scripts/lib/git-hooks/, each documented at its top):
#   commit-msg  rejects a claude.ai/ link or a Claude-Session: trailer in the message.
#   pre-push    checks the pushed range's messages, lints BENCHMARKS.md rows it adds, runs
#               the tree-wide guards (`bash scripts/run-tests.sh --tier0`; CI runs the full
#               offline suite on every pull request), and on the canonical repo's master
#               blocks force pushes and non-doc direct pushes
#               (CLUB3090_ALLOW_DIRECT_MASTER=1 lets a non-doc fast-forward through).
#
# Where: `git rev-parse --git-path hooks`, resolved from this checkout's top level, so a
# configured core.hooksPath is honoured, from the main checkout or any worktree. Without it,
# every worktree of a clone shares one hooks directory. The hooks are COPIED there (marked
# with a `club-3090-managed-hook:` line), not linked: a hook that lived in the tree would
# disappear when someone pushes from a branch older than it. Re-run to update them.
#
# Skip them for one command with `git commit --no-verify` / `git push --no-verify`.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/scripts/lib/git-hooks"
HOOKS=(pre-push commit-msg)
MARKER='club-3090-managed-hook:'
BACKUP_SUFFIX='.pre-club3090'

usage() { sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

MODE=install FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --uninstall) MODE=uninstall ;;
    --where) MODE=where ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install-hooks: unknown argument '$arg'" >&2; usage >&2; exit 2 ;;
  esac
done

# Run from inside a hook (or under `git -c ...`), git's repo-local variables would point
# these commands at another repo or inject a core.hooksPath: drop them first.
# shellcheck disable=SC2046
unset $(git rev-parse --local-env-vars 2>/dev/null) GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE \
  GIT_COMMON_DIR GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT
while IFS= read -r v; do unset "$v"; done < <(compgen -v | command grep -E '^GIT_CONFIG_(KEY|VALUE)_' || true)

top="$(git -C "$ROOT_DIR" rev-parse --show-toplevel 2>/dev/null)" || {
  echo "install-hooks: $ROOT_DIR is not a git checkout" >&2; exit 1; }
hooks_dir="$(cd "$top" && git rev-parse --path-format=absolute --git-path hooks 2>/dev/null)" ||
  hooks_dir="$(cd "$top" && git rev-parse --git-path hooks)"   # git < 2.31: may be relative
[[ "$hooks_dir" == /* ]] || hooks_dir="$top/$hooks_dir"

if [[ "$MODE" == where ]]; then
  printf '%s\n' "$hooks_dir"
  exit 0
fi

# Ours = a regular file whose first lines carry the marker.
is_ours() {
  [[ -f "$1" && ! -L "$1" ]] || return 1
  local n
  n="$(command grep -c "^# ${MARKER}" <<<"$(head -n 5 -- "$1")" || true)"
  [[ "${n:-0}" -gt 0 ]]
}

# The first free backup name: <hook>.pre-club3090, then .pre-club3090.1, .2, ...
backup_name() {
  local b="$1$BACKUP_SUFFIX" i=1
  while [[ -e "$b" || -L "$b" ]]; do b="$1$BACKUP_SUFFIX.$i"; i=$((i + 1)); done
  printf '%s' "$b"
}

if [[ "$MODE" == uninstall ]]; then
  for h in "${HOOKS[@]}"; do
    dst="$hooks_dir/$h"
    if is_ours "$dst"; then
      rm -f -- "$dst"
      echo "install-hooks: removed $dst"
    elif [[ -e "$dst" || -L "$dst" ]]; then
      echo "install-hooks: left $dst alone (not installed by this script)"
    fi
    for b in "$dst$BACKUP_SUFFIX" "$dst$BACKUP_SUFFIX".*; do
      if [[ -e "$b" ]]; then echo "install-hooks: a hook it replaced is still at $b (mv it back to restore it)"; fi
    done
  done
  exit 0
fi

# Check everything before writing anything: a refusal leaves the directory untouched.
foreign=()
for h in "${HOOKS[@]}"; do
  [[ -f "$SRC_DIR/$h.py" ]] || { echo "install-hooks: missing source $SRC_DIR/$h.py" >&2; exit 1; }
  dst="$hooks_dir/$h"
  if [[ -e "$dst" || -L "$dst" ]] && ! is_ours "$dst"; then
    foreign+=("$dst")
  fi
done
if (( ${#foreign[@]} > 0 && FORCE == 0 )); then
  echo "install-hooks: refusing to replace hook(s) that this script did not install:" >&2
  printf '  %s\n' "${foreign[@]}" >&2
  echo "  Merge them by hand, or re-run with --force (the old file is kept as <hook>${BACKUP_SUFFIX}[.N])." >&2
  exit 1
fi

mkdir -p -- "$hooks_dir"
for h in "${HOOKS[@]}"; do
  dst="$hooks_dir/$h"
  if [[ -e "$dst" || -L "$dst" ]] && ! is_ours "$dst"; then
    b="$(backup_name "$dst")"
    mv -- "$dst" "$b"
    echo "install-hooks: kept the previous $h as $b"
  fi
  tmp="$(mktemp "$hooks_dir/.$h.XXXXXX")"
  cp -- "$SRC_DIR/$h.py" "$tmp"
  chmod 755 "$tmp"
  mv -f -- "$tmp" "$dst"
  echo "install-hooks: installed $dst"
done
