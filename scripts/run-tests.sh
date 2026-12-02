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
#   --all                every tier, including docker-image and network (they skip, loudly,
#                        where their dependency is missing)
#   --changed BASE       the tree-wide floor + the tests the changed paths map to (files changed
#                        on BASE...HEAD plus uncommitted and untracked ones), via
#                        scripts/lib/test_selector.py. Docs-only changes run the doc guards only.
#   --only-tools [PKG]   only the tools/ pytest suites: all three, or tui-core | test-console |
#                        serve-cockpit (alias --only-c3)
# Options:
#   --explain            with --changed: print `path -> rule -> tests` for each changed path
#   --include-tools      also run the three tools/ pytest suites (alias --include-c3)
#   --list               print the selection and exit without running (`--list tier0` works too)
#   -j N                 parallel jobs (default 4). Tests tagged `# c3-test-lane: serial-net`
#                        (they bind a fixed port) run one at a time in a lane of their own beside
#                        the pool, on a free port block this run picks (TEST_PORT / TEST_STUB_PORT;
#                        a value you export wins); `serial-tree` ones (they rewrite a tracked file
#                        and restore it) run alone after everything else. `serial-results` ones
#                        (they write results/quality/ and delete every file that appeared there
#                        while they ran) run one at a time in a second lane beside the pool.
#                        -j 1 runs everything one at a time.
#   --timeout S          per-test limit in seconds (default 900; tools suites 2400; 0 = none)
#   --log-dir DIR        keep every log here (default: a temp dir, removed when all pass)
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
# else python3.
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

# ── worker: run ONE test or tools suite; called through xargs ───────────────
if [[ "${1:-}" == "--__run-one" ]]; then
  item="$2"
  case "$item" in
    tools/*/tests) name="tools-$(basename "$(dirname "$item")")"; limit="${RUN_TESTS_TOOLS_TIMEOUT}" ;;
    *)             name="$(basename "$item" .sh)";                limit="${RUN_TESTS_TIMEOUT}" ;;
  esac
  log="${RUN_TESTS_LOG_DIR}/${name}.log"
  t0="$(now)"
  tmo=()
  [[ "$limit" != "0" ]] && command -v timeout >/dev/null 2>&1 && tmo=(timeout -k 10 "$limit")
  # GNU timeout puts the test in a process group of its own, so its pid names the group:
  # whatever the test leaves running (a stub server on a fixed port) is killed below.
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
  wait "$pid"; rc=$?
  if command -v pgrep >/dev/null 2>&1 && left="$(pgrep -g "$pid" 2>/dev/null)" && [[ -n "$left" ]]; then
    printf '\n[run-tests] killed %s process(es) the test left running\n' "$(wc -w <<<"$left")" >>"$log"
    kill -TERM -- "-$pid" 2>/dev/null
  fi
  dur="$(elapsed "$t0" "$(now)")"
  last="$(command grep -v '^[[:space:]]*$' "$log" | tail -n 1)"
  if (( rc == 0 )); then
    status=PASS
    # A test reports a whole-test skip by exiting 77, or by ending on a "skipped" line.
    if command grep -qiE '(^|[^a-z])skipped([^a-z]|$)' <<<"$last" \
       && ! command grep -qE '(^|[^A-Za-z])(ok|OK|PASS|passed)([^A-Za-z]|$)' <<<"$last"; then status=SKIP; fi
  elif (( rc == 77 )); then
    status=SKIP
  else
    status=FAIL
    (( rc == 124 || rc == 137 )) && [[ ${#tmo[@]} -gt 0 ]] && printf '\n[run-tests] TIMED OUT after %ss\n' "$limit" >>"$log"
  fi
  printf '%s\t%s\t%s\t%s\n' "$status" "$dur" "$rc" "$item" >"${RUN_TESTS_LOG_DIR}/${name}.result"
  printf '%-4s %7ss  %s\n' "$status" "$dur" "$item"
  exit 0
fi

usage() { sed -n '2,/^set -uo pipefail/p' "$SELF" | sed '$d; s/^# \{0,1\}//'; }
die() { echo "run-tests: $*" >&2; exit 2; }

MODE=""; BASE=""; JOBS=4; EXPLAIN=0; LIST=0; INCLUDE_TOOLS=0; ONLY_TOOLS=""
TIMEOUT=900; TOOLS_TIMEOUT=2400; LOG_DIR=""
set_mode() { [[ -z "$MODE" || "$MODE" == "$1" ]] || die "pick one mode (got --$MODE and --$1)"; MODE="$1"; }
while (( $# )); do
  case "$1" in
    --tier0|--catalog|--offline|--all) set_mode "${1#--}" ;;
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
    --explain) EXPLAIN=1 ;;
    --list) LIST=1
            case "${2:-}" in tier0|catalog|offline|all) set_mode "$2"; shift ;; tools) set_mode tools; ONLY_TOOLS=all; shift ;; esac ;;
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
[[ -n "$MODE" ]] || { usage >&2; die "pick a mode: --changed BASE, --tier0, --catalog, --offline, --all or --only-tools"; }
(( EXPLAIN )) && [[ "$MODE" != changed ]] && die "--explain goes with --changed"

# ── the selection ───────────────────────────────────────────────────────────
sel_args=()
case "$MODE" in
  tier0)   sel_args=(--tiers tree-wide) ;;
  catalog) sel_args=(--tiers tree-wide,catalog) ;;
  offline) sel_args=(--tiers tree-wide,catalog,unit) ;;
  all)     sel_args=(--tiers all) ;;
  changed) sel_args=(--changed "$BASE"); (( EXPLAIN )) && sel_args+=(--explain) ;;
  tools)   sel_args=(--tools-only "$ONLY_TOOLS") ;;
esac
(( INCLUDE_TOOLS )) && [[ "$MODE" != tools ]] && sel_args+=(--include-tools)
selection="$(python3 "$SELECTOR" "${sel_args[@]}")" || die "test selection failed (above)"

PARALLEL=(); SERIAL_NET=(); SERIAL_TREE=(); SERIAL_RESULTS=(); TOOLS=()
while IFS=$'\t' read -r lane path; do
  case "$lane" in
    parallel)    PARALLEL+=("$path") ;;
    serial-net)  SERIAL_NET+=("$path") ;;
    serial-tree) SERIAL_TREE+=("$path") ;;
    serial-results) SERIAL_RESULTS+=("$path") ;;
    tools)       TOOLS+=("$path") ;;
    "")          ;;
    *)           die "selector printed an unknown lane '$lane' for $path" ;;
  esac
done <<<"$selection"
total=$(( ${#PARALLEL[@]} + ${#SERIAL_NET[@]} + ${#SERIAL_TREE[@]} + ${#SERIAL_RESULTS[@]} + ${#TOOLS[@]} ))

if (( LIST )); then
  printf '%s\n' "$selection" | command grep -v '^$'
  echo "-- ${total} selected (${#PARALLEL[@]} parallel, ${#SERIAL_NET[@]} serial-net, ${#SERIAL_RESULTS[@]} serial-results, ${#SERIAL_TREE[@]} serial-tree, ${#TOOLS[@]} tools suites)" >&2
  exit 0
fi
(( total > 0 )) || die "nothing selected — refusing to report a pass for zero tests"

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
  PYTHONPATH="$RUN_TESTS_TOOLS_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 "$py" - "$ROOT_DIR" <<'PY'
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
    print("run-tests: WRONG TREE -- these tools packages do not come from " + root, file=sys.stderr)
    for w in wrong:
        print(f"  {w}", file=sys.stderr)
    print("  The suites would test that tree's code, not this one's. Not running them.", file=sys.stderr)
    sys.exit(2)
if missing:
    print("run-tests: the tools interpreter cannot import:", file=sys.stderr)
    for m in missing:
        print(f"  {m}", file=sys.stderr)
    print("  Fix: build a venv (tools/serve-cockpit/README.md) or point C3_TOOLS_PYTHON at one", file=sys.stderr)
    sys.exit(2)
PY
  rc=$?
  (( rc == 0 )) || exit 2
fi

# ── run ─────────────────────────────────────────────────────────────────────
KEEP_LOGS=1
if [[ -z "$LOG_DIR" ]]; then LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/run-tests.XXXXXX")"; KEEP_LOGS=0; fi
mkdir -p "$LOG_DIR" || die "cannot create $LOG_DIR"
export RUN_TESTS_LOG_DIR="$LOG_DIR" RUN_TESTS_TIMEOUT="$TIMEOUT" RUN_TESTS_TOOLS_TIMEOUT="$TOOLS_TIMEOUT"

pool() {  # <jobs> <item>...
  local jobs="$1"; shift
  (( $# )) || return 0
  printf '%s\0' "$@" | xargs -0 -n 1 -P "$jobs" bash "$SELF" --__run-one
}

# The serial-net lane keeps fixed-port tests apart within this run, but another
# checkout's suite on the same machine binds the same default ports: on the
# reference rig two worktrees ran test-bench-capture.sh on 18147 at once and one
# failed. The tests that bind a block read its base from TEST_PORT (bench-capture,
# bench-card, offload-matrix-mocked) or TEST_STUB_PORT (concurrency-probe), so this
# run takes a free block of its own, above the product's ports (8010-8299) and
# below the ephemeral range. A value already in the environment wins.
net_env=()
if (( ${#SERIAL_NET[@]} )) && [[ -z "${TEST_PORT:-}${TEST_STUB_PORT:-}" ]]; then
  block="$(python3 - <<'PY'
import random, socket
for _ in range(100):
    base = 20000 + random.randrange(300) * 40
    held = []
    try:
        for port in range(base, base + 40):
            s = socket.socket()
            held.append(s)
            s.bind(("127.0.0.1", port))
    except OSError:
        continue
    finally:
        for s in held:
            s.close()
    print(base)
    break
PY
)"
  [[ "$block" =~ ^[0-9]+$ ]] && net_env=(TEST_PORT="$block" TEST_STUB_PORT="$(( block + 32 ))")
fi

echo "run-tests: --${MODE}${BASE:+ $BASE} · ${total} to run · -j ${JOBS} · logs ${LOG_DIR}"
(( ${#net_env[@]} )) && echo "run-tests: fixed-port tests use ${net_env[*]}"
t_start="$(now)"
if (( JOBS == 1 )); then
  ( (( ${#net_env[@]} )) && export "${net_env[@]}"
    pool 1 "${TOOLS[@]}" "${PARALLEL[@]}" "${SERIAL_NET[@]}" "${SERIAL_RESULTS[@]}" "${SERIAL_TREE[@]}" )
else
  # serial-net: one at a time, beside the pool
  ( (( ${#net_env[@]} )) && export "${net_env[@]}"; pool 1 "${SERIAL_NET[@]}" ) & net_pid=$!
  # serial-results: the quality-wrapper tests share results/quality/, one at a time, beside the pool
  pool 1 "${SERIAL_RESULTS[@]}" & res_pid=$!
  # tools suites first: the cockpit's is the longest single item, so it must not start last
  pool "$JOBS" "${TOOLS[@]}" "${PARALLEL[@]}"
  wait "$net_pid" "$res_pid"
  pool 1 "${SERIAL_TREE[@]}"   # rewrite a tracked file: alone, after everything else
fi
wall="$(elapsed "$t_start" "$(now)")"

# ── summary ─────────────────────────────────────────────────────────────────
results="$(cat "$LOG_DIR"/*.result 2>/dev/null)"
n_res="$(command grep -c . <<<"$results")"
n_pass="$(awk -F'\t' '$1=="PASS"' <<<"$results" | command grep -c .)"
n_fail="$(awk -F'\t' '$1=="FAIL"' <<<"$results" | command grep -c .)"
n_skip="$(awk -F'\t' '$1=="SKIP"' <<<"$results" | command grep -c .)"
busy="$(awk -F'\t' '{ s += $2 } END { printf "%.1f", s }' <<<"$results")"

echo
echo "== slowest 10 =="
sort -t$'\t' -k2,2 -g -r <<<"$results" | head -n 10 | awk -F'\t' '{ printf "  %7ss  %s  %s\n", $2, $1, $4 }'
if (( n_fail )); then
  echo
  while IFS=$'\t' read -r status dur rc item; do
    [[ "$status" == FAIL ]] || continue
    case "$item" in tools/*/tests) name="tools-$(basename "$(dirname "$item")")" ;; *) name="$(basename "$item" .sh)" ;; esac
    echo "==================== FAIL ${item} (rc=${rc}, ${dur}s) ===================="
    cat "${LOG_DIR}/${name}.log"
  done <<<"$results"
fi
missing=$(( total - n_res ))
echo
echo "== run-tests --${MODE}${BASE:+ $BASE}: PASS ${n_pass} · FAIL ${n_fail} · SKIP ${n_skip}$( (( missing )) && printf ' · NO RESULT %s' "$missing") · ${total} run · wall ${wall}s (test time ${busy}s, -j ${JOBS})"
if (( n_fail || missing )); then
  echo "   logs kept in ${LOG_DIR}"
  exit 1
fi
(( KEEP_LOGS )) || rm -rf "$LOG_DIR"
exit 0
