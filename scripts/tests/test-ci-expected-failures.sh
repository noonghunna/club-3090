#!/usr/bin/env bash
# c3-test-tier: unit
# Guard: scripts/ci/expected_failures.py, the CI verdict over `run-tests.sh --offline` and
# scripts/tests/ci-expected-failures.txt. The list is an allowlist, so it must not grow
# silently or keep entries nobody re-checks (AGENTS.md: exception tables fail when stale).
#
# `check` is driven with fixture run dirs (*.result files in run-tests.sh's format) and
# fixture lists, and must:
#   1. pass when every FAIL is listed (positive control: the XFAIL lines name each one);
#   2. fail an unlisted FAIL, a NO RESULT, a listed test that PASSED or SKIPPED (stale),
#      a listed path that doesn't exist (stale), an entry without a reason or listed twice;
#   3. fail when run-tests' exit code disagrees with the results (rc 1 and nothing failed,
#      rc 0 with a FAIL), when it exited 2, on an empty selection or no results, and on a
#      result line it can't read (a changed .result format is never a clean run);
#   4. leave a listed test outside the selection alone;
#   5. the shipped list parses: every entry has a reason and names a test that exists.
# And `run` end to end on a fixture tree with the real run-tests.sh and selector.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
EF="$ROOT/scripts/ci/expected_failures.py"
FAILS=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; FAILS=$((FAILS + 1)); }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export TMPDIR="$T/tmp"; mkdir -p "$TMPDIR"

# A fixture "repo" whose tests exist on disk (stale-path checks look there).
R="$T/repo"; mkdir -p "$R/scripts/tests"
for t in a b c d; do echo '#!/usr/bin/env bash' >"$R/scripts/tests/test-$t.sh"; done
sel="$T/sel.txt"
printf 'parallel\tscripts/tests/test-a.sh\nparallel\tscripts/tests/test-b.sh\nparallel\tscripts/tests/test-c.sh\n' >"$sel"

results() {  # <dir> <item=STATUS>... -> one .result file per item
  local d="$1" kv item st; shift
  rm -rf "$d"; mkdir -p "$d"
  for kv in "$@"; do
    item="${kv%=*}"; st="${kv##*=}"
    printf '%s\t0.1\t%s\t%s\t\n' "$st" "$([[ $st == FAIL ]] && echo 1 || echo 0)" "$item" \
      >"$d/$(basename "$item" .sh).result"
  done
}
list() { printf '%s\n' "$@" >"$T/list.txt"; }
check() {  # <rc> -> runs check, prints its output, returns its exit code
  python3 "$EF" check --list "$T/list.txt" --selection "$sel" --run-dir "$T/run" --rc "$1" --root "$R" 2>&1
}
expect() {  # <want rc> <grep pattern> <label> <rc to pass>
  local out rc
  out="$(check "$4")"; rc=$?
  if [[ "$rc" == "$1" ]] && command grep -qF -- "$2" <<<"$out"; then ok "$3"
  else bad "$3 (rc=$rc, want $1 and '$2'): $out"; fi
}
A=scripts/tests/test-a.sh B=scripts/tests/test-b.sh C=scripts/tests/test-c.sh D=scripts/tests/test-d.sh

# 1. positive control
results "$T/run" "$A=PASS" "$B=FAIL" "$C=FAIL"
list "# comment" "" "$B needs nvidia-smi on the runner" "$C reads weights that are not there"
expect 0 "XFAIL    $B: needs nvidia-smi on the runner" "every FAIL listed: OK, and each listed failure is named" 1
out="$(check 1)"; command grep -qF "XFAIL    $C" <<<"$out" && command grep -qF "2 failed as expected" <<<"$out" \
  && ok "the verdict counts both expected failures" || bad "expected-failure count wrong: $out"

# 2. the failures it exists to catch
list "$B needs nvidia-smi on the runner"
expect 1 "FAIL $C is not an expected failure" "an unlisted FAIL fails" 1
results "$T/run" "$A=PASS" "$B=FAIL"
list "$B needs nvidia-smi on the runner"
expect 1 "NO RESULT: $C never reported" "a selected test with no result fails" 1
results "$T/run" "$A=PASS" "$B=PASS" "$C=FAIL"
list "$B needs nvidia-smi on the runner" "$C reads weights that are not there"
expect 1 "STALE $B: listed in list.txt but it passed" "a listed test that passed is stale" 1
results "$T/run" "$A=PASS" "$B=SKIP" "$C=FAIL"
expect 1 "STALE $B: listed in list.txt but it was skipped" "a listed test that skipped is stale" 1
results "$T/run" "$A=PASS" "$B=FAIL" "$C=FAIL"
list "$B needs nvidia-smi on the runner" "$C reads weights that are not there" "scripts/tests/test-gone.sh was deleted long ago"
expect 1 "STALE scripts/tests/test-gone.sh: listed in list.txt but no longer exists" "a listed path that is gone is stale" 1
list "$B" "$C reads weights that are not there"
expect 1 "$B has no reason" "an entry without a reason fails" 1
list "$B needs" "$C reads weights that are not there"
expect 1 "$B has no reason" "a one-word reason is not a reason" 1
list "$B needs nvidia-smi on the runner" "$B needs nvidia-smi on the runner" "$C reads weights that are not there"
expect 1 "is listed twice" "a duplicate entry fails" 1

# 3. verdicts that disagree, setup errors, unreadable results
list "$B needs nvidia-smi on the runner" "$C reads weights that are not there"
expect 1 "run-tests.sh exited 2" "run-tests exit 2 fails" 2
expect 1 "exited 0 with 2 FAIL" "rc 0 beside FAIL results fails" 0
results "$T/run" "$A=PASS" "$B=FAIL" "$C=FAIL"
printf 'FAILED\t0.1\t1\t%s\t\n' "$C" >"$T/run/test-c.result"
expect 1 "unreadable result line" "a .result line in another format fails" 1
results "$T/run" "$A=PASS" "$B=PASS" "$C=PASS"
list "# nothing listed"
expect 1 "exited 1 but no test FAILED" "rc 1 with every test passing fails" 1
results "$T/run"
expect 1 "no .result files" "no results at all fails" 0
: >"$T/empty-sel.txt"; sel_saved="$sel"; sel="$T/empty-sel.txt"
expect 1 "the selection is empty" "an empty selection fails" 0
sel="$sel_saved"

# 4. listed but not selected: not judged
results "$T/run" "$A=PASS" "$B=FAIL" "$C=PASS"
list "$B needs nvidia-smi on the runner" "$D needs a docker image, docker-image tier"
expect 0 "not run  $D" "a listed test outside the selection is left alone" 1

# 5. the shipped list
out="$(python3 - "$ROOT" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "scripts/ci"))
import expected_failures as ef
listed = ef.read_list(root / ef.DEFAULT_LIST)
bad = list(listed.problems) + [f"{p} does not exist" for p in listed.reasons if not (root / p).is_file()]
print("\n".join(bad) if bad else f"ok {len(listed.reasons)}")
PY
)"
[[ "$out" == ok* ]] && ok "the shipped list parses (${out#ok } entries, each with a reason, each a real test)" \
  || bad "the shipped list: $out"

# 6. `run` end to end: the real runner and selector on a fixture tree.
F="$T/runrepo"; mkdir -p "$F/scripts/lib" "$F/scripts/tests" "$F/scripts/ci"
cp "$ROOT/scripts/run-tests.sh" "$F/scripts/"; cp "$ROOT/scripts/lib/test_selector.py" "$F/scripts/lib/"
cp "$EF" "$F/scripts/ci/"
mk() { printf '#!/usr/bin/env bash\n# c3-test-tier: %s\n%s\n' "$2" "$3" >"$F/scripts/tests/$1"; }
mk test-p.sh tree-wide 'echo p-ok'
mk test-x.sh unit 'echo "needs a GPU"; exit 1'
printf '%s\n' "scripts/tests/test-x.sh needs a GPU the runner lacks" >"$F/scripts/tests/ci-expected-failures.txt"
out="$(cd "$F" && python3 scripts/ci/expected_failures.py run -- --offline -j 2 2>&1)"; rc=$?
[[ $rc == 0 ]] && command grep -qF "XFAIL    scripts/tests/test-x.sh" <<<"$out" \
  && ok "run: an expected failure through the real runner is OK" || bad "run, expected failure: rc=$rc $out"
mk test-x.sh unit 'echo fixed'
out="$(cd "$F" && python3 scripts/ci/expected_failures.py run -- --offline -j 2 2>&1)"; rc=$?
[[ $rc == 1 ]] && command grep -qF "STALE scripts/tests/test-x.sh" <<<"$out" \
  && ok "run: the same entry once the test passes is stale" || bad "run, stale: rc=$rc $out"
mk test-y.sh unit 'exit 3'
printf '%s\n' "# empty" >"$F/scripts/tests/ci-expected-failures.txt"
out="$(cd "$F" && python3 scripts/ci/expected_failures.py run -- --offline -j 2 2>&1)"; rc=$?
[[ $rc == 1 ]] && command grep -qF "FAIL scripts/tests/test-y.sh is not an expected failure" <<<"$out" \
  && ok "run: an unlisted failure through the real runner fails" || bad "run, unlisted: rc=$rc $out"
leftover="$(find "$TMPDIR" -maxdepth 1 -name 'ci-run-tests.*' | wc -l)"
[[ "$leftover" == 0 ]] && ok "run removes its log dir" || bad "run left $leftover log dir(s) behind"

if (( FAILS )); then echo "test-ci-expected-failures: FAILED ($FAILS)" >&2; exit 1; fi
echo "test-ci-expected-failures: ok"
