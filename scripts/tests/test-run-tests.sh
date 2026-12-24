#!/usr/bin/env bash
# c3-test-tier: unit
# test-run-tests — scripts/run-tests.sh reports what THIS run did, and leaves nothing running.
#
# Drives the real runner and selector in a fixture tree whose tests are tiny scripts with known
# outcomes, and holds it to:
#   1. a reused --log-dir never decides a verdict: an earlier run with more tests can't turn a
#      green run red ("NO RESULT -2"), and an earlier PASS can't stand in for a test whose
#      worker died before reporting (that is NO RESULT, and the run fails);
#   2. statuses: exit 77 is SKIP; a test that exits 124 by itself is a plain FAIL; only a test the
#      time limit stopped is TIMED OUT; a passing test that prints "skipped" still PASSes; a
#      process a test leaves behind is killed; the summary counts what was selected;
#   3. an interrupt (SIGINT to the run's process group, as a Ctrl-C does; and SIGTERM to the
#      runner) stops every test the run started, which sit in process groups of their own;
#   4. the fixed-port lane gets TEST_PORT, and the block's sentinel port is held while it runs;
#   5. a tools interpreter that can't import the packages fails the tools suites and still runs
#      the scripts/tests part; --no-tools reaches the selector and conflicts with --include-tools.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
FAILS=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAILS=$((FAILS + 1)); }
T="$(mktemp -d)"
SLEEP_S="61$$"                     # a sleep length unique to this run: the planted `sleep 61<pid>`
mine() { pgrep -f "^sleep ${SLEEP_S}\$" 2>/dev/null; }                # exactly ours, nothing longer
cleanup() {
  pkill -KILL -f "^sleep ${SLEEP_S}\$" 2>/dev/null
  pkill -KILL -f "^python3 $T/zz-stubborn-server " 2>/dev/null   # every one this test started
  rm -rf "$T"
}
trap cleanup EXIT
# The runner's own temp dirs (the default log dir of each nested run) land in $T and go with it.
export TMPDIR="$T/tmp"; mkdir -p "$TMPDIR"
# The fixed-port assertion is about the block the RUNNER picks: a TEST_PORT the caller
# exported would win over it, so it is dropped here on purpose.
unset TEST_PORT TEST_STUB_PORT

F="$T/repo"
mkdir -p "$F/scripts/lib" "$F/scripts/tests"
cp "$ROOT/scripts/run-tests.sh" "$F/scripts/"
cp "$ROOT/scripts/lib/test_selector.py" "$F/scripts/lib/"
# A leftover that ignores SIGTERM: the repo's fake server in its probefail scenario. Copied
# under another name, so no other suite's fake-llama-server leak check can count it.
cp "$ROOT/scripts/tests/fixtures/offload-matrix/fake-llama-server" "$T/zz-stubborn-server"
mk() {  # <name> <tier> <lane or -> <body>
  { echo '#!/usr/bin/env bash'; echo "# c3-test-tier: $2"; [[ "$3" != - ]] && echo "# c3-test-lane: $3"
    printf '%s\n' "$4"; } >"$F/scripts/tests/$1"
}
mk test-a-pass.sh tree-wide - 'echo a-ok'
mk test-b-pass.sh catalog - 'if [[ "${RT_KILL_WORKER:-}" == 1 ]]; then kill -9 "$(ps -o ppid= -p "$PPID" | tr -d " ")"; sleep 1; fi; echo b-ok'
mk test-c-pass.sh catalog - 'echo "c: one leg skipped"; echo "c: skipped"'
mk test-d-skip.sh unit - 'echo "nothing here"; exit 77'
mk test-j-partial.sh unit - 'echo "test-j-partial: ok (179 checked; 34 not resolvable, skipped)"'
mk test-e-exit124.sh unit - 'echo "I exit 124 myself"; exit 124'
mk test-f-hang.sh unit - "echo \$\$ > \"$T/hang.pid\"; sleep $SLEEP_S; echo never"
mk test-g-leftover.sh unit - "nohup sleep $SLEEP_S >/dev/null 2>&1 & echo left"
# A leftover started with a scrubbed environment: no RUN_TESTS_LOG_DIR to recognise it by.
mk test-k-envi.sh unit - "env -i sleep $SLEEP_S >/dev/null 2>&1 & echo left-an-env-i-one"
mk test-i-stubborn.sh unit - "FAKE_SCENARIO=probefail FAKE_PID_FILE=\"$T/stubborn.pid\" nohup python3 \"$T/zz-stubborn-server\" -m x >/dev/null 2>&1 &
for _ in \$(seq 1 50); do [[ -s \"$T/stubborn.pid\" ]] && break; sleep 0.1; done; sleep 0.5; echo left-a-stubborn-one"
mk test-h-port.sh unit serial-net 'echo "TEST_PORT=${TEST_PORT:-unset}"
python3 -c "import os, socket, sys
s = socket.socket()
try:
    s.bind((\"127.0.0.1\", int(os.environ[\"TEST_PORT\"]) + 39))
except OSError:
    sys.exit(0)
sys.exit(\"sentinel port was free\")"'
run() { (cd "$F" && bash scripts/run-tests.sh "$@") >"$T/out" 2>&1; RC=$?; }
summary() { command grep '^== run-tests' "$T/out" | tail -n 1; }

# --- 1. a reused --log-dir --------------------------------------------------------------
L="$T/logs"
run --catalog --log-dir "$L"
[[ "$RC" == 0 && "$(summary)" == *"PASS 3 (1 say skipped) · FAIL 0 · SKIP 0 · 3 selected"* ]] \
  && ok "first run: 3 selected, 3 pass" || bad "first run (rc=$RC): $(summary)"
run --tier0 --log-dir "$L"
[[ "$RC" == 0 && "$(summary)" == *"PASS 1 · FAIL 0 · SKIP 0 · 1 selected"* && "$(summary)" != *"NO RESULT"* ]] \
  && ok "a second, smaller run in the same --log-dir counts only its own result (no false red)" \
  || bad "smaller rerun (rc=$RC): $(summary)"
RT_KILL_WORKER=1 run --catalog --log-dir "$L"
[[ "$RC" == 1 && "$(summary)" == *"NO RESULT"* ]] && command grep -q "test-b-pass.sh" "$T/out" \
  && ok "a worker that dies before reporting is NO RESULT and fails the run, despite an earlier PASS (no false green)" \
  || bad "dead worker (rc=$RC): $(summary)"
[[ "$(find "$L" -mindepth 1 -maxdepth 1 -type d | wc -l)" == 3 ]] \
  && ok "each run wrote a directory of its own under --log-dir" || bad "run dirs: $(ls "$L")"

# --- 2. statuses ------------------------------------------------------------------------
run --offline --timeout 3 -j 4
st() { command grep -E "^(PASS|FAIL|SKIP) .*$1" "$T/out" | head -n 1 | awk '{print $1}'; }
[[ "$(st test-d-skip)" == SKIP ]] && ok "exit 77 is SKIP" || bad "exit 77 -> $(st test-d-skip)"
[[ "$(st test-c-pass)" == PASS ]] && command grep -qE '^PASS .*test-c-pass\.sh  \(says skipped\)$' "$T/out" \
  && ok "a passing test whose last line says 'skipped' is PASS, marked (says skipped)" || bad "c -> $(st test-c-pass)"
command grep -qE '^PASS .*test-j-partial\.sh$' "$T/out" \
  && ok "an ok verdict that counts a few skipped items gets no note" || bad "partial: $(command grep 'test-j-partial' "$T/out")"
[[ "$(st test-e-exit124)" == FAIL ]] && ! { _e124="$(command grep -A3 "FAIL scripts/tests/test-e-exit124" "$T/out")" && command grep -q "TIMED OUT" <<<"$_e124"; } \
  && ok "a test that exits 124 by itself is FAIL, not TIMED OUT" || bad "exit 124 mislabelled"
[[ "$(st test-f-hang)" == FAIL ]] && { _hang="$(command grep -A4 "FAIL scripts/tests/test-f-hang" "$T/out")" && command grep -q "TIMED OUT after 3s" <<<"$_hang"; } \
  && ok "a test the limit stopped is TIMED OUT" || bad "hang: $(command grep -A4 'FAIL scripts/tests/test-f-hang' "$T/out" | tr '\n' '|')"
rd="$(command grep -oE 'logs kept in .*' "$T/out" | tail -n 1 | sed 's/^logs kept in //')"
[[ "$(st test-g-leftover)" == PASS ]] && command grep -q "killed 1 process(es) the test left running" "$rd/test-g-leftover.log" 2>/dev/null \
  && ok "a process a passing test leaves behind is killed, and its log says so" || bad "leftover: $(cat "$rd/test-g-leftover.log" 2>&1)"
[[ "$(st test-i-stubborn)" == PASS ]] && command grep -q "killed 1 process(es) the test left running" "$rd/test-i-stubborn.log" 2>/dev/null \
  && ! kill -0 "$(cat "$T/stubborn.pid" 2>/dev/null || echo 0)" 2>/dev/null \
  && ok "a leftover that ignores SIGTERM is KILLed, and only then reported killed" \
  || bad "stubborn leftover: pid $(cat "$T/stubborn.pid" 2>/dev/null) alive=$(kill -0 "$(cat "$T/stubborn.pid" 2>/dev/null || echo 0)" 2>/dev/null && echo yes || echo no); log: $(tail -n 2 "$rd/test-i-stubborn.log" 2>&1 | tr '\n' '|')"
[[ "$(st test-k-envi)" == PASS ]] && command grep -q "killed 1 process(es) the test left running" "$rd/test-k-envi.log" 2>/dev/null \
  && ok "a leftover started under env -i is killed too, and only then reported killed" \
  || bad "env -i leftover: $(tail -n 2 "$rd/test-k-envi.log" 2>&1 | tr '\n' '|')"
[[ -n "$(mine)" ]] && bad "a process a test left (or a timed-out test) is still running" \
  || ok "nothing the tests started is left running"
[[ "$(st test-h-port)" == PASS ]] && ok "the fixed-port lane got TEST_PORT and its block's sentinel port was held" \
  || bad "port lane: $(command grep -A3 'test-h-port' "$T/out" | tr '\n' '|')"
[[ "$(summary)" == *"PASS 8 (1 say skipped) · FAIL 2 · SKIP 1 · 11 selected"* && "$RC" == 1 ]] && ok "the summary counts what was selected (11) and fails the run" \
  || bad "summary (rc=$RC): $(summary)"

# --- 3. interrupts ----------------------------------------------------------------------
int_res="$(python3 - "$F" "$T" <<'PY'
import os, signal, subprocess, sys, time
F, T = sys.argv[1], sys.argv[2]
def start():
    # A Ctrl-C reaches the whole foreground process group with SIGINT at its default action,
    # so the runner starts in a group of its own with SIGINT not ignored.
    return subprocess.Popen(["bash", "scripts/run-tests.sh", "--offline", "-j", "4"], cwd=F,
                            stdout=open(os.path.join(T, "int.out"), "w"), stderr=subprocess.STDOUT,
                            start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
for how in ("INT", "TERM"):
    pidf = os.path.join(T, "hang.pid")
    if os.path.exists(pidf):
        os.unlink(pidf)
    p = start()
    for _ in range(300):
        if os.path.exists(pidf) and open(pidf).read().strip():
            break
        time.sleep(0.1)
    else:
        print(f"{how} the hanging test never started"); p.kill(); continue
    hang = int(open(pidf).read().strip())
    if how == "INT":
        os.killpg(p.pid, signal.SIGINT)      # what a terminal does on Ctrl-C
    else:
        p.send_signal(signal.SIGTERM)        # a supervisor stopping the runner
    # Generous: this nested run shares a loaded CI runner with the outer suite, and one
    # SIGTERM run there outlasted 60 s. A run that never exits still fails, with its output.
    try:
        rc = p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        tail = open(os.path.join(T, "int.out")).read()[-800:].replace("\n", "|")
        print(f"{how} did not exit within 180 s of the signal; its output ends: {tail}")
        continue
    time.sleep(1)
    out = open(os.path.join(T, "int.out")).read()
    print(f"{how} rc={rc} hang_alive={os.path.exists(f'/proc/{hang}')} said={'interrupted' in out}")
PY
)"
for want in "INT rc=130 hang_alive=False said=True" "TERM rc=143 hang_alive=False said=True"; do
  code="${want#* rc=}"; code="${code%% *}"
  [[ "$int_res" == *"$want"* ]] && ok "SIG${want%% *}: the run exits $code and stops the test it had started" \
    || bad "SIG${want%% *}: want '$want', got: $(tr '\n' '|' <<<"$int_res")"
done
[[ -n "$(mine)" ]] && bad "an interrupted run left a test running" \
  || ok "nothing an interrupted run started is left running"

# --- 5. a tools interpreter that can't import the packages ------------------------------
C3_TOOLS_PYTHON=python3 run --tier0 --include-tools
[[ "$RC" == 1 ]] && command grep -qE '^PASS .*test-a-pass' "$T/out" \
  && command grep -qE '^FAIL .*tools/serve-cockpit/tests' "$T/out" && command grep -q "cannot import" "$T/out" \
  && ok "an interpreter without the tools packages fails the tools suites, and the bash tests still run" \
  || bad "tools fallback (rc=$RC): $(tail -n 5 "$T/out" | tr '\n' '|')"

# --no-tools reaches the selector (a selector that refused it would exit 2 here), and the runner
# refuses it beside --include-tools / --only-tools. The --changed drop is test_test_selector.py's.
run --tier0 --list --no-tools
[[ "$RC" == 0 ]] && command grep -q 'test-a-pass' "$T/out" && ! command grep -q '^tools' "$T/out" \
  && ok "--no-tools reaches the selector and lists the bash tests" || bad "--no-tools --list (rc=$RC): $(tail -n 3 "$T/out" | tr '\n' '|')"
run --tier0 --list --include-tools
command grep -q '^tools' "$T/out" && ok "positive control: --include-tools --list lists the tools lane" \
  || bad "--include-tools --list printed no tools lane (rc=$RC)"
for conflict in "--tier0 --include-tools --no-tools" "--only-tools --no-tools"; do
  # shellcheck disable=SC2086  # the words are the arguments
  run $conflict
  [[ "$RC" == 2 ]] && command grep -q 'contradicts' "$T/out" && ok "refused: $conflict" \
    || bad "$conflict: want rc 2 and 'contradicts', got rc=$RC: $(tail -n 2 "$T/out" | tr '\n' '|')"
done

# refuse a vacuous pass: the runner and selector under test are this tree's
cmp -s "$ROOT/scripts/run-tests.sh" "$F/scripts/run-tests.sh" || bad "the fixture is not running this tree's run-tests.sh"

if (( FAILS )); then echo "test-run-tests: $FAILS failure(s)" >&2; exit 1; fi
{ _nested="$(ls "$TMPDIR")" && command grep -q . <<<"$_nested"; } && echo "  (nested runs' temp dirs, removed with \$T: $(ls "$TMPDIR" | wc -l))"
echo "test-run-tests: ok (reused --log-dir both ways, statuses, stubborn leftovers, interrupts, port lane, tools fallback, --no-tools)"
