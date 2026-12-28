#!/usr/bin/env bash
# run-tests.sh — run the scripts/tests suite by tier or by change, in parallel.
#
#   bash scripts/run-tests.sh --changed origin/master   # what this branch needs (the usual one)
#   bash scripts/run-tests.sh --tier0                   # the tree-wide guards only (seconds)
#   bash scripts/run-tests.sh --catalog                 # tree-wide + catalog
#   bash scripts/run-tests.sh --offline -j 8            # everything that needs no images / internet
#   bash scripts/run-tests.sh --all                     # every tier
#   bash scripts/run-tests.sh --only-tools [PKG]        # the tools/ pytest suites (alias --only-c3)
#
# Modes (pick one):
#   --tier0              tests tagged `tree-wide`: whole-tree invariants, run on every change
#   --catalog            tree-wide + catalog (reads the shipped registry, composes, profiles)
#   --offline            tree-wide + catalog + unit: no docker images, no network needed
#   --all                every tier, including docker-image and network. Where their dependency
#                        is missing they check nothing, end on a "skipped" line and exit 0: they
#                        count as PASS, and the runner marks them "(says skipped)".
#   --changed BASE       the tree-wide floor + the tests the changed paths map to (files changed
#                        on BASE...HEAD plus uncommitted and untracked ones), via
#                        scripts/lib/test_selector.py. Docs-only changes run the doc guards only.
#                        Add --offline (or --catalog / --tier0) to keep only the tests of those
#                        tiers, e.g. `--changed origin/master --offline` leaves out docker-image
#                        and network tests.
#   --only-tools [PKG]   only the tools/ pytest suites: all three, or tui-core | test-console |
#                        serve-cockpit (alias --only-c3)
# Options:
#   --explain            with --changed: print `path -> rule -> tests` for each changed path
#   --exclude-tier T,T   leave out the tests of these tiers
#   --with NAME,NAME     also run these tests (scripts/tests/<NAME>.sh), whatever the mode and tier filter
#                        select; repeatable. CI's rig-verified selection is --changed BASE --tier0 plus
#                        scripts/ci/rig-verified-guards.txt
#   --include-tools      also run the three tools/ pytest suites (alias --include-c3)
#   --no-tools           leave the tools/ suites out even when --changed selects them: CI's
#                        scripts-only jobs pass it, since tools-tests runs them in their venv
#   --list               print the selection and exit without running (`--list tier0` works too)
#   -j N                 parallel jobs (default 4). Tests tagged `# c3-test-lane: serial-net`
#                        (they bind a fixed port) run one at a time in a lane of their own beside
#                        the pool. Four of them read their base port from TEST_PORT /
#                        TEST_STUB_PORT (bench-capture, bench-card, offload-matrix-mocked,
#                        concurrency-probe), and this run hands them a free block of its own
#                        (a value you export wins); the other three keep fixed ports
#                        (stream-toolcall-probe 8771, verify-stress-salt 8137, verify-vision 8791).
#                        `serial-tree` ones (they rewrite a tracked file and restore it) run alone
#                        after everything else. `serial-results` ones (they write results/quality/
#                        and delete every file that appeared there while they ran) run one at a
#                        time in a second lane beside the pool. -j 1 runs everything one at a time.
#   --timeout S          per-test limit in seconds (default 900; tools suites 2400; 0 = none)
#   --log-dir DIR        keep the logs: each run writes into a fresh DIR/<time>-<pid>/ (default:
#                        a temp dir, removed when all pass)
#
# Statuses: PASS (exit 0; "(says skipped)" when its last line says it skipped) · SKIP (exit 77)
# · FAIL (anything else; "TIMED OUT" only when the limit was hit) · NO RESULT (a selected test
# that never reported: counts as a failure). A process a test leaves running is sent TERM,
# then KILL, and its log says whether it is gone.
# Ctrl-C / TERM / HUP stops every test this run started, then exits 130 / 143 / 129.
#
# Tier headers (`# c3-test-tier:`) are enforced by scripts/tests/test-test-tiers.sh.
# scripts/tests/tier2/ is never run from here: those tests need a real GPU and a model.
#
# The tools/ suites: each package runs from its own directory, with
#   PYTHONPATH=tools/serve-cockpit:tools/tui-core:tools/test-console (of THIS tree)
# first, and the run stops with exit 2 unless club3090_cockpit, club3090_tui_core and
# club3090_test_console all import from this tree. The cockpit's venv pins the main
# checkout's code with absolute paths, so a worktree run used to test master's code
# without saying so (AGENTS.md, "serve-cockpit (c3)"). Interpreter: $C3_TOOLS_PYTHON,
# else this tree's tools/serve-cockpit/.venv, else the main checkout's (for a worktree),
# else python3. An interpreter that lacks pytest or the packages' dependencies fails the
# tools suites (with the reason in their logs) and the scripts/tests part still runs.
#
# Exit: 0 all passed (or skipped) · 1 a test failed · 2 the run could not be set up.
set -uo pipefail
export PYTHONUTF8="${PYTHONUTF8:-1}"
[[ -z "${LC_ALL:-}" ]] || { for _lc in LANG LC_CTYPE LC_COLLATE LC_MESSAGES LC_TIME LC_MONETARY; do export "$_lc=$LC_ALL"; done; unset LC_ALL _lc; }; export LC_NUMERIC=C

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${ROOT_DIR}/scripts/run-tests.sh"
SELECTOR="${ROOT_DIR}/scripts/lib/test_selector.py"
TOOL_PKGS="tui-core test-console serve-cockpit"

now() { printf '%s' "${EPOCHREALTIME:-$(date +%s)}"; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", b - a }'; }
item_name() {  # <item> -> the stem its .log / .result / .pg files use
  case "$1" in tools/*/tests) printf 'tools-%s' "$(basename "$(dirname "$1")")" ;; *) basename "$1" .sh ;; esac
}
# Is this process group still one of ours? A live member must carry this run's
# RUN_TESTS_LOG_DIR in its environment, so a pgid the kernel has since recycled for an
# unrelated process is never signalled. Where /proc can't say, the group is trusted.
# (A process a test starts with a scrubbed environment, `env -i`, can't be recognised.)
group_is_ours() {  # <pgid>
  local p pids
  pids="$(pgrep -g "$1" 2>/dev/null)" || return 1
  [[ -r /proc/self/environ ]] || return 0
  for p in $pids; do
    command grep -qxF "RUN_TESTS_LOG_DIR=${RUN_TESTS_LOG_DIR}" <<<"$(tr '\0' '\n' <"/proc/$p/environ" 2>/dev/null)" && return 0
  done
  return 1
}
# TERM the group, KILL whatever is still there after 3 s, and say whether it is gone.
# `trusted`: the caller has just waited on this group's leader, so the kernel cannot have
# recycled the id while a member lives, and the environ check (which can't recognise a
# process started under `env -i`) is skipped. Without it, a group not recognised as ours
# is left alone and reported as such, never as killed.
reap_group() {  # <pgid> [trusted] -> prints "gone", "unowned", or the pids that survived
  local i
  [[ "${2:-}" == trusted ]] || group_is_ours "$1" || { echo unowned; return; }
  kill -TERM -- "-$1" 2>/dev/null
  for i in $(seq 1 30); do pgrep -g "$1" >/dev/null 2>&1 || { echo gone; return; }; sleep 0.1; done
  kill -KILL -- "-$1" 2>/dev/null
  for i in $(seq 1 20); do pgrep -g "$1" >/dev/null 2>&1 || { echo gone; return; }; sleep 0.1; done
  pgrep -g "$1" 2>/dev/null | tr '\n' ' '
}

# ── worker: run ONE test or tools suite; called through xargs ───────────────
if [[ "${1:-}" == "--__run-one" ]]; then
  item="$2"
  name="$(item_name "$item")"
  case "$item" in tools/*/tests) limit="${RUN_TESTS_TOOLS_TIMEOUT}" ;; *) limit="${RUN_TESTS_TIMEOUT}" ;; esac
  [[ -e "${RUN_TESTS_LOG_DIR}/.stop" ]] && exit 0        # the run is being interrupted: start nothing
  log="${RUN_TESTS_LOG_DIR}/${name}.log"
  t0="$(now)"
  tmo=()
  if [[ "$limit" != "0" ]] && command -v timeout >/dev/null 2>&1; then
    # timeout itself runs under the C locale, so the --verbose line it writes on a timeout
    # reads the same everywhere; the test gets the runner's locale back (LC_ALL unset).
    tmo=(env LC_ALL=C timeout -k 10 "$limit" env -u LC_ALL)
    [[ "${RUN_TESTS_TIMEOUT_VERBOSE:-0}" == 1 ]] && tmo=(env LC_ALL=C timeout --verbose -k 10 "$limit" env -u LC_ALL)
  fi
  # GNU timeout puts the test in a process group of its own, so its pid names the group:
  # whatever the test leaves running (a stub server on a fixed port) is killed below, and
  # an interrupted run signals the group through the .pg file.
  case "$item" in
    tools/*/tests)
      # the bash tests' own rule (#1466): no suite reads the user's real settings
      ( cd "${ROOT_DIR}/$(dirname "$item")" && exec env PYTHONPATH="${RUN_TESTS_TOOLS_PYTHONPATH}" \
          PYTHONDONTWRITEBYTECODE=1 CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config \
          ${tmo[@]+"${tmo[@]}"} "${RUN_TESTS_TOOLS_PY}" -m pytest tests -q \
          -p no:cacheprovider --color=no ) >"$log" 2>&1 </dev/null &
      ;;
    *)
      ( cd "$ROOT_DIR" && exec ${tmo[@]+"${tmo[@]}"} bash "${ROOT_DIR}/${item}" ) >"$log" 2>&1 </dev/null &
      ;;
  esac
  pid=$!
  if (( ${#tmo[@]} )); then echo "g $pid" >"${RUN_TESTS_LOG_DIR}/${name}.pg"; else echo "p $pid" >"${RUN_TESTS_LOG_DIR}/${name}.pg"; fi
  wait "$pid"; rc=$?
  if (( ${#tmo[@]} )) && command -v pgrep >/dev/null 2>&1 && left="$(pgrep -g "$pid" 2>/dev/null)" && [[ -n "$left" ]]; then
    survivors="$(reap_group "$pid" trusted)"   # we just waited on this group's leader
    if [[ "$survivors" == gone ]]; then
      printf '\n[run-tests] killed %s process(es) the test left running\n' "$(wc -w <<<"$left")" >>"$log"
    elif [[ "$survivors" == unowned ]]; then
      printf '\n[run-tests] the test left %s process(es) running; not signalled (ownership unconfirmed)\n' \
        "$(wc -w <<<"$left")" >>"$log"
    else
      printf '\n[run-tests] the test left %s process(es) running and these survived TERM and KILL: %s\n' \
        "$(wc -w <<<"$left")" "$survivors" >>"$log"
    fi
  fi
  dur="$(elapsed "$t0" "$(now)")"
  note=""
  if (( rc == 0 )); then
    status=PASS
    # No test exits 77 yet: a whole-test skip ends on a "skipped" line and exits 0. It stays a
    # PASS, with a note, so a reader sees the test checked nothing here. A verdict line that
    # counts a few skipped items ("ok (179 checked; 34 skipped)") is a pass, not a skip.
    last="$(command grep -v '^[[:space:]]*$' "$log" | tail -n 1)"
    if command grep -qiE '(^|[^a-z])skipped([^a-z]|$)' <<<"$last" \
       && ! command grep -qE '(^|[^A-Za-z])(ok|OK|PASS|passed)([^A-Za-z]|$)' <<<"$last"; then
      note="says skipped"
    fi
  elif (( rc == 77 )); then
    status=SKIP
  else
    status=FAIL
    # timeout exits 124 (137 after -k) when IT stopped the test, and --verbose says so in the log;
    # a test that exits 124 by itself is a plain failure.
    if (( rc == 124 || rc == 137 )) && (( ${#tmo[@]} )) && command grep -q "^timeout: sending signal" "$log"; then
      printf '\n[run-tests] TIMED OUT after %ss\n' "$limit" >>"$log"
    fi
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$status" "$dur" "$rc" "$item" "$note" >"${RUN_TESTS_LOG_DIR}/${name}.result"
  printf '%-4s %7ss  %s%s\n' "$status" "$dur" "$item" "${note:+  ($note)}"
  exit 0
fi

usage() { sed -n '2,/^set -uo pipefail/p' "$SELF" | sed '$d; s/^# \{0,1\}//'; }
die() { echo "run-tests: $*" >&2; exit 2; }

MODE=""; TIER_MODE=""; BASE=""; JOBS=4; EXPLAIN=0; LIST=0; INCLUDE_TOOLS=0; NO_TOOLS=0; ONLY_TOOLS=""; WITH=""
TIMEOUT=900; TOOLS_TIMEOUT=2400; LOG_DIR=""; EXCLUDE=""
set_mode() { [[ -z "$MODE" || "$MODE" == "$1" ]] || die "pick one mode (got --$MODE and --$1)"; MODE="$1"; }
set_tier_mode() { [[ -z "$TIER_MODE" || "$TIER_MODE" == "$1" ]] || die "pick one of --tier0/--catalog/--offline/--all"; TIER_MODE="$1"; }
while (( $# )); do
  case "$1" in
    --tier0|--catalog|--offline|--all) set_tier_mode "${1#--}" ;;
    --changed) [[ -n "${2:-}" && "${2:-}" != -* ]] || die "--changed needs a base ref (e.g. origin/master)"
               set_mode changed; BASE="$2"; shift ;;
    --changed=*) set_mode changed; BASE="${1#--changed=}" ;;
    --only-tools|--only-c3)
      set_mode tools; ONLY_TOOLS=all
      if [[ -n "${2:-}" && "${2:-}" != -* ]]; then
        [[ " $TOOL_PKGS " == *" $2 "* ]] || die "unknown tools package '$2' (want one of: $TOOL_PKGS)"
        ONLY_TOOLS="$2"; shift
      fi ;;
    --include-tools|--include-c3) INCLUDE_TOOLS=1 ;;
    --no-tools) NO_TOOLS=1 ;;
    --exclude-tier) [[ -n "${2:-}" ]] || die "--exclude-tier needs a tier list"; EXCLUDE="${EXCLUDE:+$EXCLUDE,}$2"; shift ;;
    --explain) EXPLAIN=1 ;;
    --with) [[ -n "${2:-}" && "${2:-}" != -* ]] || die "--with needs test names (test-a,test-b)"; WITH="${WITH:+$WITH,}$2"; shift ;;
    --list) LIST=1
            case "${2:-}" in tier0|catalog|offline|all) set_tier_mode "$2"; shift ;; tools) set_mode tools; ONLY_TOOLS=all; shift ;; esac ;;
    -j) [[ "${2:-}" =~ ^[0-9]+$ && "$2" -ge 1 ]] || die "-j needs a positive number"; JOBS="$2"; shift ;;
    -j[0-9]*) JOBS="${1#-j}"; [[ "$JOBS" =~ ^[0-9]+$ && "$JOBS" -ge 1 ]] || die "-j needs a positive number" ;;
    --jobs) [[ "${2:-}" =~ ^[0-9]+$ && "$2" -ge 1 ]] || die "--jobs needs a positive number"; JOBS="$2"; shift ;;
    --timeout) [[ "${2:-}" =~ ^[0-9]+$ ]] || die "--timeout needs seconds"; TIMEOUT="$2"; TOOLS_TIMEOUT="$2"; shift ;;
    --log-dir) [[ -n "${2:-}" ]] || die "--log-dir needs a directory"; LOG_DIR="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
  shift
done
if [[ -n "$TIER_MODE" ]]; then
  if [[ "$MODE" == changed ]]; then          # a tier mode beside --changed filters the selection
    case "$TIER_MODE" in
      tier0)   EXCLUDE="${EXCLUDE:+$EXCLUDE,}catalog,unit,docker-image,network" ;;
      catalog) EXCLUDE="${EXCLUDE:+$EXCLUDE,}unit,docker-image,network" ;;
      offline) EXCLUDE="${EXCLUDE:+$EXCLUDE,}docker-image,network" ;;
    esac
  else
    set_mode "$TIER_MODE"
  fi
fi
[[ -n "$MODE" ]] || { usage >&2; die "pick a mode: --changed BASE, --tier0, --catalog, --offline, --all or --only-tools"; }
(( EXPLAIN )) && [[ "$MODE" != changed ]] && die "--explain goes with --changed"
(( NO_TOOLS )) && { (( INCLUDE_TOOLS )) || [[ "$MODE" == tools ]]; } && die "--no-tools contradicts --include-tools / --only-tools"

# ── the selection ───────────────────────────────────────────────────────────
sel_args=()
case "$MODE" in
  tier0)   sel_args=(--tiers tree-wide) ;;
  catalog) sel_args=(--tiers tree-wide,catalog) ;;
  offline) sel_args=(--tiers tree-wide,catalog,unit) ;;
  all)     sel_args=(--tiers all) ;;
  changed) sel_args=(--changed "$BASE"); (( EXPLAIN )) && sel_args+=(--explain)
           # Tests that lint "what this change adds" (test-benchmarks-new-rows.sh) read the base.
           export C3_CHANGED_BASE="$BASE" ;;
  tools)   sel_args=(--tools-only "$ONLY_TOOLS") ;;
esac
(( INCLUDE_TOOLS )) && [[ "$MODE" != tools ]] && sel_args+=(--include-tools)
(( NO_TOOLS )) && sel_args+=(--no-tools)
[[ -n "$EXCLUDE" ]] && sel_args+=(--exclude-tiers "$EXCLUDE")
[[ -n "$WITH" ]] && sel_args+=(--with "$WITH")
selection="$(python3 "$SELECTOR" "${sel_args[@]}")" || die "test selection failed (above)"

PARALLEL=(); SERIAL_NET=(); SERIAL_TREE=(); SERIAL_RESULTS=(); TOOLS=(); SELECTED=()
while IFS=$'\t' read -r lane path; do
  case "$lane" in
    parallel)       PARALLEL+=("$path") ;;
    serial-net)     SERIAL_NET+=("$path") ;;
    serial-tree)    SERIAL_TREE+=("$path") ;;
    serial-results) SERIAL_RESULTS+=("$path") ;;
    tools)          TOOLS+=("$path") ;;
    "")             continue ;;
    *)              die "selector printed an unknown lane '$lane' for $path" ;;
  esac
  SELECTED+=("$path")
done <<<"$selection"
total=${#SELECTED[@]}

if (( LIST )); then
  printf '%s\n' "$selection" | command grep -v '^$'
  echo "-- ${total} selected (${#PARALLEL[@]} parallel, ${#SERIAL_NET[@]} serial-net, ${#SERIAL_RESULTS[@]} serial-results, ${#SERIAL_TREE[@]} serial-tree, ${#TOOLS[@]} tools suites)" >&2
  exit 0
fi
(( total > 0 )) || die "nothing selected — refusing to report a pass for zero tests"

# ── where this run writes: a directory of its own, so no earlier run's results count ──
KEEP_LOGS=1
if [[ -z "$LOG_DIR" ]]; then
  RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/run-tests.XXXXXX")" || die "cannot create a temp dir"; KEEP_LOGS=0
else
  mkdir -p "$LOG_DIR" || die "cannot create $LOG_DIR"
  RUN_DIR="$(mktemp -d "${LOG_DIR%/}/$(date -u +%Y%m%dT%H%M%SZ)-$$.XXXX")" || die "cannot create a run dir under $LOG_DIR"
fi
export RUN_TESTS_LOG_DIR="$RUN_DIR" RUN_TESTS_TIMEOUT="$TIMEOUT" RUN_TESTS_TOOLS_TIMEOUT="$TOOLS_TIMEOUT"
# GNU timeout --verbose names the signal it sent, which is how a real timeout is told
# apart from a test that exits 124 by itself.
RUN_TESTS_TIMEOUT_VERBOSE=0
timeout --verbose 5 true >/dev/null 2>&1 && RUN_TESTS_TIMEOUT_VERBOSE=1
export RUN_TESTS_TIMEOUT_VERBOSE

note_tools_failure() {  # <reason line>... : every selected tools suite fails with this reason
  local item name
  for item in "${TOOLS[@]}"; do
    name="$(item_name "$item")"
    printf '%s\n' "$@" >"${RUN_DIR}/${name}.log"
    printf 'FAIL\t0.0\t2\t%s\n' "$item" >"${RUN_DIR}/${name}.result"
    printf '%-4s %7ss  %s\n' FAIL 0.0 "$item"
  done
  TOOLS=()
}

# ── tools/: pick the interpreter and prove it imports THIS tree ──────────────
if (( ${#TOOLS[@]} )); then
  tools_pp="${ROOT_DIR}/tools/serve-cockpit:${ROOT_DIR}/tools/tui-core:${ROOT_DIR}/tools/test-console"
  py="${C3_TOOLS_PYTHON:-}"; why="C3_TOOLS_PYTHON"
  if [[ -z "$py" && -x "${ROOT_DIR}/tools/serve-cockpit/.venv/bin/python" ]]; then
    py="${ROOT_DIR}/tools/serve-cockpit/.venv/bin/python"; why="this tree's cockpit venv"
  fi
  if [[ -z "$py" ]]; then
    common="$(git -C "$ROOT_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    main="${common%/.git}"
    if [[ -n "$common" && "$main" != "$common" && "$main" != "$ROOT_DIR" \
          && -x "${main}/tools/serve-cockpit/.venv/bin/python" ]]; then
      py="${main}/tools/serve-cockpit/.venv/bin/python"; why="the main checkout's cockpit venv, borrowed"
    fi
  fi
  [[ -n "$py" ]] || { py="python3"; why="python3 on PATH"; }
  export RUN_TESTS_TOOLS_PY="$py"
  export RUN_TESTS_TOOLS_PYTHONPATH="${tools_pp}${PYTHONPATH:+:$PYTHONPATH}"
  echo "run-tests: tools interpreter: $py ($why)"
  check_out="$(PYTHONPATH="$RUN_TESTS_TOOLS_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 "$py" - "$ROOT_DIR" 2>&1 <<'PY'
import importlib, os, sys
root = os.path.join(os.path.realpath(sys.argv[1]), "tools") + os.sep
wrong, missing = [], []
for mod in ("club3090_cockpit", "club3090_tui_core", "club3090_test_console"):
    try:
        where = os.path.realpath(importlib.import_module(mod).__file__)
    except Exception as e:  # a missing dependency, not (yet) a wrong tree
        missing.append(f"{mod}: {e}")
        continue
    print(f"run-tests:   {mod} -> {where}", flush=True)
    if not where.startswith(root):
        wrong.append(f"{mod} imports from {where}")
for mod in ("pytest", "pytest_asyncio"):
    try:
        importlib.import_module(mod)
    except Exception as e:
        missing.append(f"{mod}: {e}")
if wrong:
    print("run-tests: WRONG TREE -- these tools packages do not come from " + root, flush=True)
    for w in wrong:
        print(f"  {w}", flush=True)
    print("  The suites would test that tree's code, not this one's. Not running them.", flush=True)
    sys.exit(2)
if missing:
    print("run-tests: the tools interpreter cannot import:", flush=True)
    for m in missing:
        print(f"  {m}", flush=True)
    print("  Fix: build a venv (tools/serve-cockpit/README.md) or point C3_TOOLS_PYTHON at one", flush=True)
    sys.exit(3)
PY
)"
  rc=$?
  printf '%s\n' "$check_out"
  case "$rc" in
    0) ;;
    3) note_tools_failure "run-tests: the tools suites did not run (interpreter: $py, $why)" "$check_out" ;;
    *) (( KEEP_LOGS )) || rm -rf "$RUN_DIR"; exit 2 ;;
  esac
fi

# ── the fixed-port lane gets a port block of its own ─────────────────────────
# The serial-net lane keeps fixed-port tests apart within this run, but another
# checkout's suite on the same machine binds the same default ports: on the
# reference rig two worktrees ran test-bench-capture.sh on 18147 at once and one
# failed. The four tests that bind a block read its base from TEST_PORT or
# TEST_STUB_PORT, so this run takes a free block above the product's ports
# (8010-8299) and below the ephemeral range, and keeps its last port bound for the
# whole run, so a concurrent run's picker sees the block as taken. A value already
# in the environment wins.
net_env=(); sentinel_pid=""
if (( ${#SERIAL_NET[@]} )) && [[ -z "${TEST_PORT:-}${TEST_STUB_PORT:-}" ]]; then
  python3 - "$$" >"${RUN_DIR}/.portblock" 2>/dev/null <<'PY' &
import os, random, socket, sys, time
parent = int(sys.argv[1])
for _ in range(200):
    base = 20000 + random.randrange(300) * 40
    held = []
    try:
        for port in range(base, base + 40):
            s = socket.socket()
            held.append(s)
            s.bind(("127.0.0.1", port))
    except OSError:
        for s in held:
            s.close()
        continue
    for s in held[:-1]:
        s.close()
    print(base, flush=True)
    while os.getppid() == parent:      # hold the sentinel until the run ends
        time.sleep(1)
    sys.exit(0)
PY
  sentinel_pid=$!
  for _ in $(seq 1 50); do [[ -s "${RUN_DIR}/.portblock" ]] && break; kill -0 "$sentinel_pid" 2>/dev/null || break; sleep 0.1; done
  block="$(head -n 1 "${RUN_DIR}/.portblock" 2>/dev/null)"
  if [[ "$block" =~ ^[0-9]+$ ]]; then
    net_env=(TEST_PORT="$block" TEST_STUB_PORT="$(( block + 32 ))")
  else
    echo "run-tests: no free port block found: the fixed-port tests use their default ports, and a concurrent run on this machine can collide with them"
  fi
fi

# ── run, and stop everything this run started if interrupted ─────────────────
pool() {  # <jobs> <item>...
  local jobs="$1"; shift
  (( $# )) || return 0
  printf '%s\0' "$@" | xargs -0 -n 1 -P "$jobs" bash "$SELF" --__run-one
}
POOL_PIDS=()
pid_is_ours() {  # <pid>: alive, and (where /proc can say) carrying this run's RUN_TESTS_LOG_DIR
  kill -0 "$1" 2>/dev/null || return 1
  [[ -r /proc/self/environ ]] || return 0
  command grep -qxF "RUN_TESTS_LOG_DIR=${RUN_TESTS_LOG_DIR}" <<<"$(tr '\0' '\n' <"/proc/$1/environ" 2>/dev/null)"
}
stop_groups() {  # <TERM|KILL>: signal the tests this run recorded in *.pg. A TERM pass skips a
                 # test that has reported (its worker reaps what it left); the KILL pass takes
                 # every recorded group that still has a live member of ours.
  local f kind id name
  for f in "${RUN_DIR}"/*.pg; do
    [[ -e "$f" ]] || continue
    name="$(basename "$f" .pg)"
    [[ "$1" != KILL && -e "${RUN_DIR}/${name}.result" ]] && continue
    read -r kind id <"$f" || continue
    [[ "$id" =~ ^[0-9]+$ ]] || continue
    if [[ "$kind" == g ]]; then
      group_is_ours "$id" && kill -"$1" -- "-$id" 2>/dev/null
    else
      pid_is_ours "$id" && kill -"$1" "$id" 2>/dev/null
    fi
  done
}
still_running() {  # the recorded groups / pids that still have a live member: ours by name, and
                   # any we couldn't confirm as ours (never signalled) marked "(unconfirmed)"
  local f kind id
  for f in "${RUN_DIR}"/*.pg; do
    [[ -e "$f" ]] || continue
    read -r kind id <"$f" || continue
    [[ "$id" =~ ^[0-9]+$ ]] || continue
    if [[ "$kind" == g ]]; then
      if group_is_ours "$id"; then printf '%s ' "$(basename "$f" .pg)"
      elif pgrep -g "$id" >/dev/null 2>&1; then printf '%s(unconfirmed) ' "$(basename "$f" .pg)"; fi
    else pid_is_ours "$id" && printf '%s ' "$(basename "$f" .pg)"; fi
  done
}
on_signal() {
  local sig="$1" code="$2" left
  trap '' INT TERM HUP
  : >"${RUN_DIR}/.stop"                                    # workers start nothing new
  (( ${#POOL_PIDS[@]} )) && kill -TERM "${POOL_PIDS[@]}" 2>/dev/null
  stop_groups TERM; sleep 1; stop_groups TERM; sleep 1; stop_groups KILL; sleep 0.5
  [[ -n "$sentinel_pid" ]] && kill "$sentinel_pid" 2>/dev/null
  wait 2>/dev/null
  left="$(still_running)"
  echo
  if [[ -z "$left" ]]; then
    echo "== run-tests: interrupted (SIG${sig}): stopped every test this run had started; logs in ${RUN_DIR}"
  else
    echo "== run-tests: interrupted (SIG${sig}); these still have processes running: ${left}(\"unconfirmed\" = not signalled, ownership could not be confirmed); logs in ${RUN_DIR}"
  fi
  exit "$code"
}
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP

echo "run-tests: --${MODE}${BASE:+ $BASE}${EXCLUDE:+ (without $EXCLUDE)} · ${total} selected · -j ${JOBS} · logs ${RUN_DIR}"
(( ${#net_env[@]} )) && echo "run-tests: fixed-port tests use ${net_env[*]} (the block's last port stays bound for this run)"
t_start="$(now)"
if (( JOBS == 1 )); then
  ( (( ${#net_env[@]} )) && export "${net_env[@]}"
    pool 1 "${TOOLS[@]}" "${PARALLEL[@]}" "${SERIAL_NET[@]}" "${SERIAL_RESULTS[@]}" "${SERIAL_TREE[@]}" ) &
  POOL_PIDS+=($!); wait "${POOL_PIDS[@]}"
else
  # serial-net: one at a time, beside the pool
  ( (( ${#net_env[@]} )) && export "${net_env[@]}"; pool 1 "${SERIAL_NET[@]}" ) & POOL_PIDS+=($!)
  # serial-results: the quality-wrapper tests share results/quality/, one at a time, beside the pool
  pool 1 "${SERIAL_RESULTS[@]}" & POOL_PIDS+=($!)
  # tools suites first: the cockpit's is the longest single item, so it must not start last
  pool "$JOBS" "${TOOLS[@]}" "${PARALLEL[@]}" & POOL_PIDS+=($!)
  wait "${POOL_PIDS[@]}"
  POOL_PIDS=()
  pool 1 "${SERIAL_TREE[@]}" & POOL_PIDS+=($!)   # rewrite a tracked file: alone, after everything else
  wait "${POOL_PIDS[@]}"
fi
trap - INT TERM HUP
[[ -n "$sentinel_pid" ]] && { kill "$sentinel_pid" 2>/dev/null; wait "$sentinel_pid" 2>/dev/null; }
wall="$(elapsed "$t_start" "$(now)")"

# ── summary: only this run's results, and only for what it selected ──────────
results=""; noresult=()
for item in "${SELECTED[@]}"; do
  f="${RUN_DIR}/$(item_name "$item").result"
  if [[ -s "$f" ]]; then results+="$(cat "$f")"$'\n'; else noresult+=("$item"); fi
done
count() { awk -F'\t' -v s="$1" '$1==s' <<<"$results" | command grep -c .; }
n_pass="$(count PASS)"; n_fail="$(count FAIL)"; n_skip="$(count SKIP)"; n_none=${#noresult[@]}
busy="$(awk -F'\t' '{ s += $2 } END { printf "%.1f", s }' <<<"$results")"

echo
echo "== slowest 10 =="
command grep . <<<"$results" | sort -t$'\t' -k2,2 -g -r | head -n 10 | awk -F'\t' '{ printf "  %7ss  %s  %s\n", $2, $1, $4 }'
if (( n_fail )); then
  echo
  while IFS=$'\t' read -r status dur rc item _note; do
    [[ "$status" == FAIL ]] || continue
    echo "==================== FAIL ${item} (rc=${rc}, ${dur}s) ===================="
    cat "${RUN_DIR}/$(item_name "$item").log"
  done <<<"$results"
fi
said_skip="$(awk -F'\t' '$1=="PASS" && $5=="says skipped" { print "  " $4 }' <<<"$results")"
if [[ -n "$said_skip" ]]; then
  echo
  echo "== PASS, but the test says it skipped (it checked nothing here) =="
  printf '%s\n' "$said_skip"
fi
if (( n_none )); then
  echo
  echo "==================== NO RESULT: these never reported (a worker died?) ===================="
  printf '  %s\n' "${noresult[@]}"
fi
echo
n_said="$(command grep -c . <<<"$said_skip")"
echo "== run-tests --${MODE}${BASE:+ $BASE}: PASS ${n_pass}$( (( n_said )) && printf ' (%s say skipped)' "$n_said") · FAIL ${n_fail} · SKIP ${n_skip}$( (( n_none )) && printf ' · NO RESULT %s' "$n_none") · ${total} selected · wall ${wall}s (test time ${busy}s, -j ${JOBS})"
if (( n_fail || n_none )); then
  echo "   logs kept in ${RUN_DIR}"
  exit 1
fi
(( KEEP_LOGS )) || rm -rf "$RUN_DIR"
exit 0
