#!/usr/bin/env bash
# c3-test-tier: unit
# test-ci-rig-verified.sh — the `rig-verified` pull-request label in .github/workflows/ci.yml.
#
# The rule (maintainer, 2026-12-06): a pull request the maintainer has booted through switch.sh (verify-full
# passing) and run `run-tests.sh --changed` green on the rig gets the label, and CI then runs only the tree-wide
# floor of its change plus scripts/ci/rig-verified-guards.txt, and skips the Python 3.10 leg. Everything else
# keeps the full selection. This runs guards-offline's real step script, extracted from ci.yml, with the test
# runner stubbed, and checks the selection it would hand to run-tests.sh in each case:
#   1. labelled pull request  -> --changed origin/<base> --tier0 --with <every name in the guard list> --no-tools
#   2. unlabelled pull request -> --changed origin/<base> --offline --no-tools (negative control: unchanged)
#   3. push to master          -> --offline                                (unchanged)
# (--no-tools: the tools/ suites a change selects run in tools-tests, the only job with their venv; the
# Python 3.10 leg's pull-request selection carries it too, and tools-tests' own selection must not.)
# and that every job is gated so another label's event runs nothing, that the 3.10 leg skips only with the
# label, that the guard list names real tests, and that run-tests.sh --with adds them (and refuses a bad name).
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
fail=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; fail=1; }
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT

wf=.github/workflows/ci.yml
guards_file=scripts/ci/rig-verified-guards.txt
mapfile -t guards < <(command grep -v -E '^[[:space:]]*(#|$)' "$guards_file")
(( ${#guards[@]} > 0 )) && ok "$guards_file names ${#guards[@]} tests" || bad "$guards_file names no test"
for g in "${guards[@]}"; do
  [[ -f "scripts/tests/$g.sh" ]] || bad "$guards_file names $g, which is not a test in scripts/tests/"
done

echo "== 1-3. guards-offline's selection by event and label"
python3 - "$wf" "$work/step.sh" <<'PY' || bad "could not extract guards-offline's step from $wf"
import sys, yaml
d = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
steps = d["jobs"]["guards-offline"]["steps"]
run = next(s["run"] for s in steps if s.get("name") == "Offline suite against the expected-failures list")
open(sys.argv[2], "w", encoding="utf-8").write(run)
PY
# the stub: `python3 scripts/ci/expected_failures.py run --list … -- <selection>` prints the selection only
mkdir -p "$work/bin"
cat > "$work/bin/python3" <<'STUB'
#!/usr/bin/env bash
while (( $# )) && [[ "$1" != -- ]]; do shift; done
shift
printf '%s\n' "$*"
STUB
chmod +x "$work/bin/python3"
sel() {  # <event> <rig_verified>
  ( cd "$ROOT" && PATH="$work/bin:$PATH" EVENT_NAME="$1" RIG_VERIFIED="$2" BASE_REF=master \
      bash -e "$work/step.sh" 2>&1 | tail -1 )
}
want_guards="$(IFS=,; echo "${guards[*]}")"
got="$(sel pull_request true)"
[[ "$got" == "--changed origin/master --tier0 --with $want_guards --no-tools -j 4" ]] \
  && ok "labelled pull request: the tree-wide floor + the guard list" || bad "labelled pull request selects: $got"
got="$(sel pull_request false)"
[[ "$got" == "--changed origin/master --offline --no-tools -j 4" ]] \
  && ok "unlabelled pull request: --changed origin/master --offline --no-tools" || bad "unlabelled pull request selects: $got"
got="$(sel push false)"
[[ "$got" == "--offline -j 4" ]] && ok "push to master: unchanged (--offline)" || bad "push selects: $got"
got="$(sel push true)"
[[ "$got" == "--offline -j 4" ]] && ok "push to master ignores the label" || bad "push with the label selects: $got"

echo "== 4. triggers, gates and the 3.10 leg"
python3 - "$wf" <<'PY' && ok "triggers, every job's gate, the concurrency group and the 3.10 leg" || bad "workflow shape (above)"
import sys, yaml
d = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
errs = []
types = (d[True].get("pull_request") or {}).get("types") or []
for t in ("opened", "synchronize", "reopened", "labeled", "unlabeled"):
    if t not in types:
        errs.append(f"pull_request.types lacks {t}")
gate = "(github.event.action != 'labeled' && github.event.action != 'unlabeled') || github.event.label.name == 'rig-verified'"
for name, job in d["jobs"].items():
    if gate not in str(job.get("if", "")):
        errs.append(f"job {name} has no label gate: another label's event would run it")
group = d["concurrency"]["group"]
if "github.event.label.name != 'rig-verified'" not in group or "github.run_id" not in group:
    errs.append("the concurrency group doesn't give another label's event a group of its own")
steps = d["jobs"]["community-env-matrix"]["steps"]
c = [s for s in steps if s.get("name", "").startswith("C: offline suite")]
if len(c) != 1 or "!contains(github.event.pull_request.labels.*.name, 'rig-verified')" not in c[0].get("if", ""):
    errs.append("the Python 3.10 suite step is not skipped by the label")
elif 'sel=(--changed "origin/$BASE_REF" --offline --no-tools)' not in c[0].get("run", ""):
    errs.append("the Python 3.10 leg's pull-request selection lacks --no-tools (a tools/ edit would select a suite it can't run)")
need = [s for s in d["jobs"]["tools-tests"]["steps"] if s.get("id") == "need"]
if len(need) != 1 or "--changed" not in need[0].get("run", "") or "--no-tools" in need[0].get("run", ""):
    errs.append("tools-tests' own selection must run --changed without --no-tools, or it never sees a tools/ suite")
for e in errs:
    print("    " + e)
sys.exit(1 if errs else 0)
PY

echo "== 5. run-tests.sh --with"
n_floor="$(bash scripts/run-tests.sh --tier0 --list 2>/dev/null | command grep -c $'^parallel\t\|^serial')"
n_with="$(bash scripts/run-tests.sh --tier0 --with "$want_guards" --list 2>/dev/null | command grep -c $'^parallel\t\|^serial')"
(( n_with == n_floor + ${#guards[@]} )) && ok "--with adds the ${#guards[@]} guards to the floor ($n_floor -> $n_with)" \
  || bad "--with: floor $n_floor, with the guards $n_with (want $(( n_floor + ${#guards[@]} )))"
n_dup="$(bash scripts/run-tests.sh --tier0 --with test-locale-utf8,test-locale-utf8 --list 2>/dev/null | command grep -c $'^parallel\t\|^serial')"
(( n_dup == n_floor )) && ok "--with a test the selection has already: listed once" || bad "--with duplicated a test ($n_floor -> $n_dup)"
bash scripts/run-tests.sh --tier0 --with test-no-such-test --list >/dev/null 2>&1; rc=$?
(( rc == 2 )) && ok "--with an unknown test: exit 2" || bad "--with an unknown test: exit $rc"

if (( fail )); then echo "test-ci-rig-verified: FAILED" >&2; exit 1; fi
echo "test-ci-rig-verified: ok"
