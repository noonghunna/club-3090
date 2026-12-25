#!/usr/bin/env bash
# c3-test-tier: unit
# test-report-concurrency — report.sh --concurrency, also part of --full (#2335).
#
# The numbers-from-your-rig form asks for `report.sh --full`, which had no concurrency
# stage, so no row filed that way could carry an N>1 cell. The stage runs the same rungs
# as rebench-full.sh (concurrency_ladder in scripts/lib/served-slots.sh). Asserted here:
#   1. --full runs the probe at N=1/2/4 on a server with the slots for it
#   2. rungs above the served slot count are dropped, with the reason in the report
#   3. an unreadable slot count runs N=1 only, and the report says so outside the fold
#   4. a rung that fails reaches the check summary and the exit code
#   5. a report that didn't ask for it doesn't run it
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"   # #779: python3 below must not decode with the locale codec
unset CONCURRENCY_RUNGS CONCURRENCY_PROMPT_TOKENS CONCURRENCY_GEN_TOKENS CONCURRENCY_ROUNDS

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# shellcheck source=fixtures/report-harness/report-env.sh
source "${ROOT_DIR}/scripts/tests/fixtures/report-harness/report-env.sh"

fail() { echo "FAIL: $1" >&2; exit 1; }
assert_contains() { [[ "$1" == *"$2"* ]] || { echo "FAIL: missing '$2' in report" >&2; echo "$1" >&2; exit 1; }; }
assert_not_contains() { [[ "$1" != *"$2"* ]] || { echo "FAIL: must NOT contain '$2'" >&2; echo "$1" >&2; exit 1; }; }
assert_rungs() {
  local ran
  ran="$(command grep '^N=' "$REPORT_TRACE" | paste -sd' ' - || true)"
  [[ "$ran" == "$1" ]] || fail "expected rungs '$1', the probe ran '$ran' ($2)"
}

report_env_init "$ROOT_DIR"
trap report_env_cleanup EXIT

# The probe stand-in records the N and the URL it was given; FAIL_AT makes that rung fail.
probe_stub() {
  cat > "${REPORT_FAKE_ROOT}/scripts/concurrency-probe.sh" <<STUB
#!/usr/bin/env bash
echo "N=\${CONCURRENCY}" >> "${REPORT_TRACE}"
[[ "\$URL" == "${REPORT_STUB_URL}" ]] || { echo "wrong URL: \$URL"; exit 2; }
if [[ "\$CONCURRENCY" == "${1:-}" ]]; then echo "  concurrency \$CONCURRENCY @ ~256 tok: FAIL — fit"; exit 1; fi
echo "  concurrency \$CONCURRENCY @ ~256 tok: PASS — sustained clean"
STUB
}
for s in verify-full.sh verify-stress.sh soak-test.sh bench.sh bench-agentic.sh; do
  report_stage_stub "$s" 0 "ok"
done

# ── 1. --full on a 4-slot server: N=1/2/4 ───────────────────────────────────
STUB_TOTAL_SLOTS=4 report_stub_start
probe_stub
report_run --full --no-redact
assert_rungs "N=1 N=2 N=4" "--full, 4 slots"
assert_contains "$REPORT_OUT" "## concurrency-probe.sh output"
assert_contains "$REPORT_OUT" "served slots: 4 (detected: server /props total_slots)"
assert_contains "$REPORT_OUT" "concurrency 4 @ ~256 tok: PASS"
assert_contains "$REPORT_OUT" "| concurrency-probe.sh | 0 | PASS |"
assert_not_contains "$REPORT_OUT" "concurrency: N=1 only"
[[ "$REPORT_RC" -eq 0 ]] || fail "all rungs passed, expected exit 0, got $REPORT_RC"

# ── 4. a failing rung is in the summary and the exit code; later rungs still run ──
probe_stub 2
report_run --concurrency --no-redact
assert_rungs "N=1 N=2 N=4" "a failed rung doesn't stop the ladder"
assert_contains "$REPORT_OUT" "| concurrency-probe.sh | 1 | FAIL |"
[[ "$REPORT_RC" -eq 1 ]] || fail "a failed rung must exit 1, got $REPORT_RC"

# ── 5. not asked for → not run ──────────────────────────────────────────────
probe_stub
report_run --bench --no-redact
assert_rungs "" "--bench"
assert_not_contains "$REPORT_OUT" "## concurrency-probe.sh output"
report_stub_stop

# ── 2. a 2-slot server: N=4 is dropped, not measured as concurrency ─────────
STUB_TOTAL_SLOTS=2 report_stub_start
probe_stub
report_run --concurrency --no-redact
assert_rungs "N=1 N=2" "2 slots"
assert_contains "$REPORT_OUT" "rung N=4 dropped"
report_stub_stop

# ── 3. no readable slot count: N=1 only, said outside the fold ──────────────
report_stub_start
probe_stub
report_run --concurrency --no-redact
assert_rungs "N=1" "slot count unreadable"
assert_contains "$REPORT_OUT" "> ⚠️ concurrency: N=1 only"
[[ "$REPORT_RC" -eq 0 ]] || fail "an unreadable slot count is not a failure, got $REPORT_RC"

CONCURRENCY_RUNGS="1 2" report_run --concurrency --no-redact
assert_rungs "N=1 N=2" "CONCURRENCY_RUNGS override"
assert_not_contains "$REPORT_OUT" "concurrency: N=1 only"

echo "PASS: test-report-concurrency"
