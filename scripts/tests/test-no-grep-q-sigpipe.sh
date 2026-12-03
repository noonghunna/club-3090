#!/usr/bin/env bash
# c3-test-tier: tree-wide
#
# Guard: never pipe ANY command into an early-exiting `grep -q` (or `--quiet` /
# `--silent`) anywhere in scripts/, scripts/tests/ included.
#
# Why (club-3090#1574): grep -q exits on its first match. The writer then takes
# a SIGPIPE on its next write, and under `pipefail` the pipeline returns 141, so
# a FOUND match reads as a miss. bench.sh, report.sh, launch.sh and verify-full.sh
# all run with pipefail. A 4× 3090 rig with its NVLink bridge in use was reported
# as "driver P2P grant: REFUSED" in 7 of 8 bench reports, and launch.sh's
# host-side NVLink probe could miss the bridge the same way. It is a race, not a
# certainty, which is why it survived: `set -o pipefail; nvidia-smi topo -m |
# grep -q GPU0` returned 141 on 300 of 300 runs on the reference rig, but on a
# small output it sometimes wins.
#
# Fix shape: capture, then match. `{ out="$(producer)" && command grep -q PAT
# <<<"$out"; }` keeps the pipeline's meaning (a failing producer still reads as
# a miss, as pipefail made it) without the race, and an errexit caller does not
# abort on it; inside a function, `local out` goes on a line of its own. Where
# the producer's status never mattered, `command grep -q PAT <<<"$(producer)"`.
# Or count, which reads to the end: `[[ "$(docker logs c | command grep -c PAT)"
# -gt 0 ]]`. For an array: `command grep -qx PAT <<<"$(printf '%s\n' "${arr[@]}")"`.
#
# Scope: every producer, in every scripts/**/*.sh. It grew by evidence, and the
# evidence ran out on the side of "all of them":
# - #1574 named nvidia-smi and docker logs, where the race had been seen.
# - echo/printf pipes and scripts/tests/ used to be exempt ("one write, smaller
#   than the pipe buffer, came back 0 on every run"). GitHub CI disproved that
#   three times on a loaded runner: test-locale-utf8 (`printf '%s' "$ref" | grep
#   -qP`, ~9 KB) and test-bench-agentic-ramp (`echo "$out" | grep -qE "^\s*3\s"`,
#   on output that visibly held the match) both read 141 as "no match", and
#   maintenance/list-image-pins.sh hit the same race with `sort | head`. #2200
#   converted those and widened the list to echo and printf.
# - `docker ps`, `docker info` and `benchlocal-cli --help` stayed out then,
#   because they came back 0 on every run. Then test-engine-auth.sh's
#   `bash -c '…; declare -f curl' | command grep -q -F '@<(printf'` failed the
#   GitHub CI Python 3.10 job twice in a row: the same race, on a producer no
#   list named. A producer list records which races have been seen, not which
#   can happen, so the guard no longer keeps one.
# `grep -m1` loses only the exit status, not the value it prints, so it is not
# flagged. This file is the one path the real-tree scan skips: its fixtures below
# are the violations it plants.
#
# How a line is read: a pipe (`|` or `|&`, never `||`) into `grep` whose flags
# include q, --quiet or --silent, short flags before it allowed. A `#` at the
# start of a line or after whitespace starts a comment; a `#` inside a word does
# not (`'^\s*#'`, `${#a[@]}`), so a regex naming `#` before the pipe cannot hide
# it, as it hid two pipes from the earlier `^[^#]*` prefix. Blind spots: a pipe
# at the END of one line with the grep on the next, and a ` #` inside a quoted
# string before the pipe.
#
# Exemption: a line that is not bash under pipefail (e.g. a `sh -c '…'` body run
# in a busybox container, where `<<<` is a syntax error) may keep its pipe with
# a same-line `# sigpipe-ok: <reason>`. A marker without a reason still fires,
# and a marker on a line that no longer pipes into grep -q fails as stale.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

# Lines that are not comments and pipe anything into grep -q. The prefix takes
# any character but a `#` that starts a comment (line start or after
# whitespace); `(^|[^|])\|&?` is a pipe and never the second half of `||`.
PATTERN='^([^#]|[^[:space:]]#)*(^|[^|])\|&?[[:space:]]*(command[[:space:]]+)?grep[[:space:]]+(-[a-zA-Z0-9]+[[:space:]]+)*(-[a-zA-Z]*q|--quiet|--silent)'
SELF="scripts/tests/$(basename -- "${BASH_SOURCE[0]}")"
scan() {  # scan <root> → offending lines as path:line:text
  command grep -rnE "$PATTERN" "$1/scripts" --include='*.sh' 2>/dev/null \
    | command grep -vF "$1/$SELF:" \
    | command grep -vE '#[[:space:]]*sigpipe-ok:[[:space:]]*[^[:space:]]' || true
}
stale_markers() {  # stale_markers <root> → sigpipe-ok lines whose line no longer pipes into grep -q
  local hit text
  while IFS= read -r hit; do
    [[ -n "$hit" ]] || continue
    text="${hit#*:}"; text="${text#*:}"           # drop path:line:
    command grep -qE "$PATTERN" <<<"$text" || printf '%s\n' "$hit"
  done < <(command grep -rnE '#[[:space:]]*sigpipe-ok:' "$1/scripts" --include='*.sh' 2>/dev/null \
             | command grep -vF "$1/$SELF:" || true)
}

# --- positive control FIRST: a scan that finds nothing is indistinguishable from
# a clean tree, so prove it still sees any producer, every grep spelling, a
# continuation line, a `#` inside a regex before the pipe, and scripts/tests/.
probe="$(mktemp -d)"; trap 'rm -rf "$probe"' EXIT
mkdir -p "$probe/scripts/lib" "$probe/scripts/tests"
cat > "$probe/scripts/planted.sh" <<'EOS'
if nvidia-smi topo -m 2>/dev/null | command grep -qP '\bNV[0-9]+\b'; then :; fi
docker logs "$c" 2>&1 | grep -qiE "mmproj" && x=1
if printf '%s\n' "$log" | command grep -qE 'no peer access'; then :; fi
printf '%s\n' "${arr[@]}" | command grep -qxF "$f" && continue
bash -c 'x' | grep -q y
if ! docker ps --format '{{.Names}}' 2>/dev/null | command grep -qx "$N"; then :; fi
docker inspect "$c" 2>/dev/null \
  | command grep -Eq -- '--reasoning-parser' && return 0
benchlocal-cli run --help 2>/dev/null | command grep -q -- "--run-meta"
EOS
cat > "$probe/scripts/tests/planted.sh" <<'EOS'
echo "$out" | grep -qE "^\s*3\s" || { echo "turn 3 not reached"; exit 1; }
nvidia-smi topo -m | grep -q NV
echo "$x" | grep -q y  # sigpipe-ok:
if command grep -vE '^\s*#' "$f" | command grep -q 'kb / 1024'; then :; fi
grep -A6 -F a "$f" | grep -qF b || fail "no b"
x="$(myecho "$out" | grep -q PAT)"
ls "$d" | command grep -E -q '^x' && bad=1
run_it |& command grep --quiet error
head -1 "$f" | grep --silent '^#'
EOS
planted="$(scan "$probe" | command grep -c 'planted.sh' || true)"
if [[ "$planted" != "17" ]]; then
  echo "FAIL: positive control — expected 17 planted violations, found $planted" >&2
  scan "$probe" >&2
  exit 1
fi
echo "  ✓ scanner detects planted pipes into grep -q from any producer (bash -c, docker ps/inspect, a --help, grep, ls, head, echo, printf, nvidia-smi, docker logs), -q/--quiet/--silent after other flags, |&, a continuation line, a # inside a regex before the pipe, in scripts/ and scripts/tests/, and a sigpipe-ok marker with no reason"

# --- negative control: the fixed shapes, the full-read greps and comments must
# not register.
cat > "$probe/scripts/lib/fixed.sh" <<'EOS'
# Never `nvidia-smi … | grep -q` or `echo "$x" | grep -q` (comment explaining the rule)
topo="$(nvidia-smi topo -m 2>/dev/null)" || true
if command grep -qP '\bNV[0-9]+\b' <<<"$topo"; then :; fi
if [[ "$(docker logs "$c" 2>&1 | command grep -ciE "mmproj")" -gt 0 ]]; then :; fi
v="$(nvidia-smi 2>/dev/null | command grep -m1 -oE 'CUDA Version: [0-9.]+' || true)"
command grep -q 'echo 2 | sudo tee /proc/sys/vm/drop_caches' <<<"$out" && ok=1
command grep -qxF "$f" <<<"$(printf '%s\n' "${arr[@]}")" && continue
n="$(echo "$out" | command grep -c PAT)"
first="$(printf '%s\n' "$out" | command grep -m1 PAT)"
echo "$out" | command grep PAT >/dev/null && ok=1
printf "%s\n" "$inuse" | command grep -qxF "/dev/shm/$b" && continue  # sigpipe-ok: POSIX sh, no pipefail
[[ -n "$x" ]] || command grep -q x "$f"
a || command grep -qE 'y' "$f" && b=1
if ! { names="$(docker ps --format '{{.Names}}' 2>/dev/null)" && command grep -qx "$N" <<<"$names"; }; then :; fi
[[ "$(docker ps --format '{{.Names}}' | command grep -cx "$N")" -gt 0 ]]
command grep -q 'kb / 1024' <<<"$(command grep -vE '^\s*#' "$f")"
x=1  # never write foo | grep -q bar here
EOS
false_hits="$(scan "$probe" | command grep -cv 'planted.sh' || true)"
if [[ "$false_hits" -ne 0 ]]; then
  echo "FAIL: negative control — scanner fired on fixed shapes / full-read greps / comments:" >&2
  scan "$probe" | command grep -v 'planted.sh' >&2
  exit 1
fi
echo "  ✓ here-strings, the capture group, grep -c/-cx, grep -m1, grep without -q, ||, comments (whole-line and trailing) and a reasoned sigpipe-ok line do not register"

# --- an exemption must still mark a live pipe: a marker left on a line that was
# since converted is stale and fails, like every other exception list here.
cat > "$probe/scripts/lib/stale.sh" <<'EOS'
command grep -qxF "/dev/shm/$b" <<<"$inuse" && continue  # sigpipe-ok: POSIX sh, no pipefail
EOS
stale_probe="$(stale_markers "$probe")"
if [[ "$stale_probe" != *"stale.sh"* || "$stale_probe" == *"fixed.sh"* ]]; then
  echo "FAIL: stale-marker control — expected only stale.sh, got: ${stale_probe:-nothing}" >&2
  exit 1
fi
echo "  ✓ a sigpipe-ok marker on a line with no pipe left is reported stale; a live one is not"

# --- the real tree --------------------------------------------------------------
stale="$(stale_markers "$ROOT")"
if [[ -n "$stale" ]]; then
  echo "FAIL: sigpipe-ok marker on a line that no longer pipes into grep -q — drop the marker:" >&2
  sed "s|$ROOT/||" <<<"$stale" >&2
  exit 1
fi
hits="$(scan "$ROOT")"
if [[ -n "$hits" ]]; then
  echo "FAIL: a command piped into grep -q — the writer can take SIGPIPE after the match, and under pipefail a found match reads as a miss (#1574):" >&2
  printf '%s\n' "${hits#"$ROOT/"}" | sed "s|$ROOT/||" >&2
  echo "Fix: capture first, then match with a here-string — { out=\"\$(producer)\" && command grep -q PAT <<<\"\$out\"; } — or count with grep -c." >&2
  exit 1
fi
echo "test-no-grep-q-sigpipe: ok"
