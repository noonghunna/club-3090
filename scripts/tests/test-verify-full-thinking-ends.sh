#!/usr/bin/env bash
# c3-test-tier: unit
# test-verify-full-thinking-ends.sh — verify-full [8/11] "thinking ends" passes a healthy
# QEngine slug and still fails the real faults (club-3090 #2271, #2276).
#
# WHY: the step judges by QEngine's /api/stats thinking counters. Its first version sent a
# 200-token budget and failed whenever forced_budget did not move. Qwen4-35B-A3B thinks
# 167-194 tokens on the step's question, so it usually ended its thinking on its own just
# under the budget, and the step failed a healthy server in 6 of 7 runs on the reference
# rig. Thinking that ends on its own within the budget is not a failure; the reasoning-
# token count in `usage` tells it apart from a budget that was ignored.
#
# This runs the REAL `check_thinking_ends` from scripts/verify-full.sh (extracted, not
# copied) with `curl` stubbed to serve each reply and `think_stats` stubbed to serve one
# /api/stats thinking snapshot per call, and checks the verdict, a line the output must
# carry, and how many requests were sent.
# NEGATIVE CONTROL: against the first version (VERIFY_FULL=<its verify-full.sh>) the
# "ended on its own" cases fail, and the vLLM case skips with a QEngine-only reason.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VF="${VERIFY_FULL:-$ROOT/scripts/verify-full.sh}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# The function body, from `check_thinking_ends() {` to its closing `}` at column 0.
awk '/^check_thinking_ends\(\) \{/{p=1} p{print} p&&/^\}/{exit}' "$VF" > "$TMP/check.sh"
command grep -q '^check_thinking_ends() {' "$TMP/check.sh" || { echo "FAIL: could not extract check_thinking_ends from $VF" >&2; exit 1; }

# /api/stats `thinking` snapshot: forced_budget, empty_after_forced_close, budget_from (JSON), budget_default (JSON)
st() { printf '{"requests_with_budget": 0, "forced_budget": %s, "forced_max_tokens": 0, "empty_after_forced_close": %s, "budget_from": %s, "budget_default": %s}' "$1" "$2" "$3" "$4"; }
MAP='{"low": 8192, "high": 16384, "xhigh": 32768}'
S0=$(st 0 0 '{}' "$MAP")
S1_CLOSE=$(st 1 0 '{"request": 1}' "$MAP")
S1_NOCLOSE=$(st 0 0 '{"request": 1}' "$MAP")
S1_EMPTY=$(st 1 1 '{"request": 1}' "$MAP")
S1_UNCOUNTED=$(st 1 0 '{}' "$MAP")
S2_HIGH=$(st 1 0 '{"request": 1, "effort:high": 1}' "$MAP")
S2_NONE=$(st 1 0 '{"request": 1, "none": 1}' "$MAP")
S0_NODEF=$(st 0 0 '{}' 0)
S1_NODEF=$(st 1 0 '{"request": 1}' 0)
S0_NOSURFACE='{"requests_with_budget": 0, "forced_budget": 0, "budget_from": {}}'
S0_INK=$(st 0 0 '{}' 0)   # QEngine's Inkling-2-Mini server: the counters, no default, no budget enforced

# reply <reasoning> <content> <finish> <reasoning_tokens or -> [tool_calls 0|1]
reply() { python3 -c '
import json, sys
r, c, f, rt = sys.argv[1:5]
tc = int(sys.argv[5]) if len(sys.argv) > 5 else 0
m = {"reasoning_content": r, "content": c}
if tc:
    m["tool_calls"] = [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
d = {"choices": [{"message": m, "finish_reason": f}]}
if rt != "-":
    d["usage"] = {"completion_tokens_details": {"reasoning_tokens": int(rt)}}
print(json.dumps(d))' "$@"; }
R=$(printf 'step %.0s' {1..40})
R_CLOSED=$(reply "$R" "11/3 hours" stop 90)          # 64 + QEngine's wrap-up (measured: 90 at 64)
R_OWN=$(reply "$R" "11/3 hours" stop 50)             # ended on its own under 64
R_SLACK=$(reply "$R" "11/3 hours" stop 70)           # within 64 + 8 (a drafter step past it)
R_OVER=$(reply "$R" "11/3 hours" stop 900)           # ran far past the budget
R_NOCOUNT=$(reply "$R" "11/3 hours" stop -)          # no reasoning-token count
R_NOANSWER=$(reply "$R" "" stop 90)
R_OWN_NOANSWER=$(reply "$R" "" stop 50)
R_TOOL=$(reply "$R" "" tool_calls 90 1)
R_NOREASON=$(reply "" "11/3 hours" stop -)

fails=0
# case <name> <expect pass|fail|skip> <must-contain regex> <requests> <reply1> <reply2> <snap1> [snap2] [snap3]
# ENGINE=<kind> and STATS_URL=<url> (env) override the defaults (qengine, unset).
case_() {
  local name=$1 want=$2 rx=$3 nreq=$4 b1=$5 b2=$6; shift 6
  rm -rf "$TMP/run"; mkdir -p "$TMP/run"
  local i=0; for snap in "$@"; do i=$((i+1)); printf '%s' "$snap" > "$TMP/run/s$i"; done
  local out rc=0
  out=$(BODY="$b1" BODY2="$b2" RUN="$TMP/run" ENGINE_KIND="${ENGINE:-qengine}" QE_STATS_URL="${STATS_URL:-}" NOBUDGET="${NOBUDGET:-}" bash -c '
    pass() { echo "PASS: $1"; }
    fail() { echo "FAIL: $1"; return 1; }
    skip() { echo "SKIP: $1"; }
    curl() {
      local n=$(( $(cat "$RUN/calls" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$RUN/calls"
      if [[ $n -ge 2 ]]; then printf "%s" "$BODY2"; else printf "%s" "$BODY"; fi
    }
    think_budget_unsupported() { [[ -n "$NOBUDGET" ]]; }   # the real one reads docker logs (tested below)
    think_stats() {
      local n=$(( $(cat "$RUN/stats" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$RUN/stats"
      [[ -f "$RUN/s$n" ]] && cat "$RUN/s$n"; return 0
    }
    URL=http://mock MODEL=m THINK_ON_STD="" THINK_ON_KW="{\"enable_thinking\": true}"
    source "'"$TMP/check.sh"'"
    check_thinking_ends' 2>&1) || rc=$?
  local got=skip
  if [[ $rc -ne 0 || "$out" == *"FAIL: "* ]]; then got=fail; elif [[ "$out" == *"PASS: "* ]]; then got=pass; fi
  local sent; sent=$(cat "$TMP/run/calls" 2>/dev/null || echo 0)
  if [[ "$got" == "$want" ]] && command grep -qE "$rx" <<<"$out" && [[ "$sent" == "$nreq" ]]; then
    echo "  ok  $name → $got ($sent request(s))"
  else
    echo "FAIL: $name → $got with $sent request(s), expected $want with $nreq and /$rx/" >&2
    echo "$out" | sed 's/^/      /' >&2; fails=$((fails+1))
  fi
}

# --- healthy servers
case_ "close + answer; the default reaches a request without one" pass "PASS: the slug default reached .*effort:high" 2 "$R_CLOSED" "$R_CLOSED" "$S0" "$S1_CLOSE" "$S2_HIGH"
case_ "close + a tool call instead of content"                     pass "PASS: explicit 64-token budget enforced"       2 "$R_TOOL"   "$R_CLOSED" "$S0" "$S1_CLOSE" "$S2_HIGH"
case_ "thinking ends on its own under the budget (Qwen4 at 200)"   pass "SKIP: part 1: thinking ended on its own at 50" 2 "$R_OWN"    "$R_CLOSED" "$S0" "$S1_NOCLOSE" "$S2_HIGH"
case_ "ends on its own within budget + a drafter step"             pass "ended on its own at 70"                        2 "$R_SLACK"  "$R_CLOSED" "$S0" "$S1_NOCLOSE" "$S2_HIGH"
case_ "no default budget: part 2 not applicable"                   pass "SKIP: .*part 2 not applicable"                 1 "$R_CLOSED" "$R_CLOSED" "$S0_NODEF" "$S1_NODEF"
# --- faults
case_ "budget ignored: 900 tokens, no close"                       fail "FAIL: a 64-token budget was not enforced"      1 "$R_OVER"    "" "$S0" "$S1_NOCLOSE"
case_ "no close and no reasoning-token count"                      fail "reports no reasoning-token count"              1 "$R_NOCOUNT" "" "$S0" "$S1_NOCLOSE"
case_ "the forced close left the reply empty"                      fail "empty_after_forced_close 0 -> 1"               1 "$R_CLOSED"  "" "$S0" "$S1_EMPTY"
case_ "close fired, no content and no tool call"                   fail "neither content nor a tool call"               1 "$R_NOANSWER" "" "$S0" "$S1_CLOSE"
case_ "ended on its own but no answer"                             fail "ended on its own \(50 tokens\) but neither"    1 "$R_OWN_NOANSWER" "" "$S0" "$S1_NOCLOSE"
case_ "the request's budget was not counted as a request budget"   fail "not counted as a request budget"               1 "$R_CLOSED"  "" "$S0" "$S1_UNCOUNTED"
case_ "map without the default effort: only 'none' (QENGINE.md trap)" fail "treated as budget-less despite a declared"  2 "$R_CLOSED" "$R_CLOSED" "$S0" "$S1_CLOSE" "$S2_NONE"
case_ "the default never moved budget_from"                        fail "recorded no budget source"                     2 "$R_CLOSED" "$R_CLOSED" "$S0" "$S1_CLOSE" "$S1_CLOSE"
case_ "counters unreadable after the request"                      fail "couldn't read the thinking counters"           1 "$R_CLOSED"  "" "$S0"
# --- not applicable: skip with a reason, send nothing
case_ "metrics port unreachable"                                   skip "SKIP: no thinking account from QEngine"        0 "" ""
case_ "a build without the budget surface"                         skip "no thinking budget surface"                    0 "" "" "$S0_NOSURFACE"
case_ "thinking did not engage"                                    skip "SKIP: no reasoning on this slug"               1 "$R_NOREASON" "" "$S0" "$S1_NOCLOSE"
NOBUDGET=1 case_ "QEngine says it enforces no budget here (Inkling)" skip "SKIP: QEngine doesn.t enforce thinking budgets" 0 "" "" "$S0_INK"
ENGINE=vllm     case_ "vLLM: skipped by engine name, nothing sent" skip "SKIP: engine vllm: .*probe-effort-budget"      0 "" ""
ENGINE=llamacpp STATS_URL=http://host:9393/api/stats \
                case_ "QE_STATS_URL overrides the engine detection" pass "PASS: the slug default reached"               2 "$R_CLOSED" "$R_CLOSED" "$S0" "$S1_CLOSE" "$S2_HIGH"


# --- the real think_budget_unsupported, against a stub `docker` on PATH, under verify-full's own pipefail:
# a log with the line far from its end must still read as "not enforced" (`docker logs | grep -q` would
# report grep's early exit as a failure, #1574); a log without it, or no container, must not.
awk '/^think_budget_unsupported\(\) \{/{p=1} p{print} p&&/^\}/{exit}' "$VF" > "$TMP/tbu.sh"
command grep -q '^think_budget_unsupported() {' "$TMP/tbu.sh" || { echo "FAIL: could not extract think_budget_unsupported from $VF" >&2; exit 1; }
mkdir -p "$TMP/bin"
cat > "$TMP/bin/docker" <<'STUB'
#!/usr/bin/env bash
[[ "$1" == "logs" ]] || exit 1
cat "$DOCKER_LOG"
STUB
chmod +x "$TMP/bin/docker"
{ echo "inkling: context per conversation 122848 tokens"
  echo "thinking budget: not enforced (the engine has no grammar C API or the tokenizer no <think> tokens): budgets are ignored"
  for i in $(seq 1 200000); do echo "[chat] slot 0 prompt $i | gen 1 @ 100 tok/s"; done; } > "$TMP/log_ink"
printf 'qflash ready, context 262144\n' > "$TMP/log_qwen4"
tbu() {  # tbu <log file> <container> -> yes | no
  DOCKER_LOG="$1" CONTAINER="$2" PATH="$TMP/bin:$PATH" bash -c 'set -euo pipefail; source "'"$TMP/tbu.sh"'"; if think_budget_unsupported; then echo yes; else echo no; fi'
}
for c in "log_ink qe-ink yes" "log_qwen4 qe-qwen4 no" "log_ink none no" "log_ink '' no"; do
  set -- $c; want=$3; ctr=$2; [[ "$ctr" == "''" ]] && ctr=""
  got=$(tbu "$TMP/$1" "$ctr")
  if [[ "$got" == "$want" ]]; then echo "  ok  think_budget_unsupported $1 container='${ctr}' → $got"
  else echo "FAIL: think_budget_unsupported $1 container='${ctr}' → $got, expected $want" >&2; fails=$((fails+1)); fi
done

if [[ $fails -gt 0 ]]; then echo "test-verify-full-thinking-ends: $fails case(s) failed" >&2; exit 1; fi
echo "test-verify-full-thinking-ends: all cases pass"
