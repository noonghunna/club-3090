#!/usr/bin/env bash
# c3-test-tier: unit
#
# Guard: verify-full's step 9 (vLLM arm) derives its default acceptance-length floor
# from the draft length, so one draft token can pass.
#
# Why this exists: the default floor was a flat 2.0, taken from n=3 profiles (AL 3.4-3.8).
# Mean acceptance length is 1 + accepted drafts per step, so with num_speculative_tokens=1
# it tops out at exactly 2.0: the check demanded 100 % acceptance in one log window and
# failed a healthy drafter (AL 1.77, 77 % accepted, on a Qwen4-35B-A3B MTP-1 server).
# vLLM prints one per-position rate per draft token on the same SpecDecoding line, so the
# check can read n there: n=1 -> floor 1.5, n>=2 -> 2.0 as before. An explicit
# MTP_ACCEPT_MIN (shell or container env) still wins, and a dead drafter (AL ~1.0) still fails.
#
# This drives the REAL check_mtp_acceptance (extracted from scripts/verify-full.sh) with
# docker, curl and the pass/fail/skip helpers stubbed. The n=1 and n=2 lines are verbatim
# from a vLLM server's log (RustFrontend wording, one with docker's colour codes); the n=3
# line is the one test-bench-capture.sh uses.
#
# ⚠️ Against the pre-fix tree this test must FAIL (the n=1 case reads FAIL at floor 2.0).
# If it passes there, it is asserting the wrong thing.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
VF="${VERIFY_FULL:-${ROOT}/scripts/verify-full.sh}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAIL=0

ok()  { printf "  \033[32m✓\033[0m %s\n" "$1"; }
bad() { printf "  \033[31m✗\033[0m %s\n" "$1"; printf "    expected=%s\n    got=%s\n" "$2" "$3"; FAIL=1; }
check() { [[ "$2" == "$3" ]] && ok "$1" || bad "$1" "$2" "$3"; }

awk '/^check_mtp_acceptance\(\) \{/,/^\}/' "$VF" > "${TMP}/fns.sh"
if ! command grep -q '^check_mtp_acceptance() {' "${TMP}/fns.sh"; then
  bad "verify-full.sh defines check_mtp_acceptance()" "a function body" "not found"
  echo "FAIL: test-verify-full-mtp-floor"; exit 1
fi
source "${TMP}/fns.sh"

# --- fixtures: vLLM SpecDecoding lines ---------------------------------------------
P='(RustFrontend pid=168) INFO 12-05 19:54:48 [log_stats.rs:352] SpecDecoding metrics:'
# n=1, healthy: the window that failed verify-full at the flat 2.0 floor
echo "$P Mean acceptance length: 1.77, Accepted throughput: 6.70 tokens/s, Drafted throughput: 8.70 tokens/s, Accepted: 67 tokens, Drafted: 87 tokens, Verified: 87 tokens, Per-position acceptance rate: 0.770, Avg Draft acceptance rate: 77.0%" > "${TMP}/n1-good"
# n=1, dead drafter: nearly every draft rejected
echo "$P Mean acceptance length: 1.10, Accepted throughput: 0.90 tokens/s, Drafted throughput: 9.00 tokens/s, Accepted: 9 tokens, Drafted: 90 tokens, Verified: 90 tokens, Per-position acceptance rate: 0.100, Avg Draft acceptance rate: 10.0%" > "${TMP}/n1-dead"
# n=2, a sparse window below 2.0
echo "$P Mean acceptance length: 1.92, Accepted throughput: 6.10 tokens/s, Drafted throughput: 13.20 tokens/s, Accepted: 61 tokens, Drafted: 132 tokens, Verified: 132 tokens, Per-position acceptance rate: 0.667, 0.258, Avg Draft acceptance rate: 46.2%" > "${TMP}/n2-low"
# n=2, as docker logs prints it with colour on
printf '\033[0;36m(RustFrontend pid=168)\033[0m \033[32mINFO\033[0m \033[90m12-05 19:41:29\033[0m \033[90m[log_stats.rs:352]\033[0m SpecDecoding metrics: Mean acceptance length: 2.38, Accepted throughput: 57.10 tokens/s, Drafted throughput: 82.80 tokens/s, Accepted: 571 tokens, Drafted: 828 tokens, Verified: 828 tokens, Per-position acceptance rate: 0.843, 0.536, Avg Draft acceptance rate: 69.0%%\n' > "${TMP}/n2-ansi"
# n=3 (test-bench-capture.sh's line) and the same shape with a low AL
echo "(APIServer pid=1) INFO [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 3.37, Accepted throughput: 7.10 tokens/s, Drafted throughput: 9.00 tokens/s, Accepted: 71 tokens, Drafted: 90 tokens, Per-position acceptance rate: 0.867, 0.767, 0.733, Avg Draft acceptance rate: 78.9%" > "${TMP}/n3-good"
echo "(APIServer pid=1) INFO [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 1.90, Accepted throughput: 2.70 tokens/s, Drafted throughput: 9.00 tokens/s, Accepted: 27 tokens, Drafted: 90 tokens, Per-position acceptance rate: 0.500, 0.250, 0.150, Avg Draft acceptance rate: 30.0%" > "${TMP}/n3-low"
# a SpecDecoding line without the per-position field: n unknown
echo "(APIServer pid=1) INFO [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 1.77, Accepted: 67 tokens, Drafted: 87 tokens, Avg Draft acceptance rate: 77.0%" > "${TMP}/no-pp"

# --- run_step <log fixture> [container env line] -> "<verdict> floor=<n> rc=<n>" ----------
run_step() {
  ( set +e
    ENGINE_KIND=vllm CONTAINER=c URL=http://127.0.0.1:1 MODEL=m
    THINK_OFF_STD='' THINK_OFF_KW='{"enable_thinking": false}'
    pass() { echo "PASS $1"; }; fail() { echo "FAIL $1"; return 1; }; skip() { echo "SKIP $1"; }
    container_is_real() { return 0; }
    sleep() { :; }
    curl() { return 0; }
    docker() {
      case "$1" in
        logs)    cat "$LOG_F" ;;
        inspect) printf '%s\n' "PATH=/usr/bin" ${ENV_LINE:+"$ENV_LINE"} ;;
      esac
    }
    LOG_F="$1" ENV_LINE="${2:-}"
    # verify-full runs under set -euo pipefail: a pipeline that finds nothing must not end the check
    out="$(set -e; check_mtp_acceptance 2>&1)"; rc=$?
    v="$(printf '%s\n' "$out" | command grep -oE '^(PASS|FAIL|SKIP)' | head -1)"
    f="$(printf '%s\n' "$out" | command grep -oE '[<>]=?[0-9]+\.[0-9]+' | head -1 | tr -d '<>=')"
    echo "${v:-NONE} floor=${f:-none} rc=${rc}"
  )
}

check "n=1, AL 1.77 -> PASS against the derived floor 1.5" \
  "PASS floor=1.5 rc=0" "$(run_step "${TMP}/n1-good")"
check "n=1, AL 1.10 (dead drafter) -> FAIL against 1.5" \
  "FAIL floor=1.5 rc=1" "$(run_step "${TMP}/n1-dead")"
check "n=3, AL 1.90 -> FAIL, floor stays 2.0" \
  "FAIL floor=2.0 rc=1" "$(run_step "${TMP}/n3-low")"
check "n=3, AL 3.37 -> PASS at 2.0" \
  "PASS floor=2.0 rc=0" "$(run_step "${TMP}/n3-good")"
check "no per-position field, AL 1.77 -> FAIL at the old 2.0" \
  "FAIL floor=2.0 rc=1" "$(run_step "${TMP}/no-pp")"
check "MTP_ACCEPT_MIN=1.8 in the shell beats the derived floor (n=1, AL 1.77 -> FAIL)" \
  "FAIL floor=1.8 rc=1" "$(MTP_ACCEPT_MIN=1.8 run_step "${TMP}/n1-good")"
check "MTP_ACCEPT_MIN=1.8 in the container env (the Gemma n=2 compose) -> PASS at 1.8" \
  "PASS floor=1.8 rc=0" "$(run_step "${TMP}/n2-low" "MTP_ACCEPT_MIN=1.8")"
check "n=2 line with docker colour codes, AL 2.38 -> PASS at 2.0" \
  "PASS floor=2.0 rc=0" "$(run_step "${TMP}/n2-ansi")"

if [[ "$FAIL" == 0 ]]; then
  echo "PASS: test-verify-full-mtp-floor"
else
  echo "FAIL: test-verify-full-mtp-floor"; exit 1
fi
