#!/usr/bin/env bash
# c3-test-tier: catalog
# c3-test-lane: serial-net
# test-bench-capture — guards for scripts/lib/capture.sh and bench.sh's capture layer.
#
# Extends the #835 mocked-scrape pattern: TIER 0 checks that can be made from the
# source text alone, TIER 1 unit tests of every scrape against fixture logs with
# the REAL line shapes, and TIER 1 end-to-end runs of the actual bench against the
# fake llama-server.
#
# WHAT THIS SUITE IS FOR
#   The capture layer exists because a bench harness fails by printing a PLAUSIBLE
#   WRONG NUMBER, not by crashing. Every assertion below corresponds to a defect
#   that has actually shipped: a 0.00 TPS printed next to a healthy TTFT; a
#   cumulative hit rate that says a bigger pool is worse; an '[moe-cache] enabled:'
#   banner that hides a device with no pool (#824); a drafter reporting 0.992
#   acceptance while firing on a quarter of the requests.
#
# So: assert STRUCTURE, STATUS and WARNINGS — never a throughput value. Numbers
# from a fake server mean nothing.
#
# HERMETIC BY CONSTRUCTION — both are load-bearing:
#   SERVER_PID=<pid>           capture.sh otherwise runs `pgrep -x llama-server`
#                              and would adopt a production server's argv/env.
#   PREFLIGHT_NO_AUTODETECT=1  bench.sh otherwise adopts whatever container is up.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONUTF8="${PYTHONUTF8:-1}"   # repo rule: locale must not decide python decoding
BENCH="$ROOT_DIR/scripts/bench.sh"
LIB="$ROOT_DIR/scripts/lib/capture.sh"
FIX="$ROOT_DIR/scripts/tests/fixtures/offload-matrix"
# ⚠️⚠️ FIXTURE PORTS LIVE ABOVE THE PRODUCT'S PORT SPACE, ON PURPOSE.
# This test binds fake servers across PORT_BASE..PORT_BASE+32. The registry
# allocates real slug `default_port`s across 8010-8299, so a base inside that
# span silently collides: any slug parked on one of these 28 ports makes this
# guard fail WHENEVER THAT MODEL IS SERVING, and the failure reads as a broken
# test rather than a port clash. Measured 2026-09-18: the old 8147 base overlapped
# ELEVEN registry slugs (eight sgl/qwen38-27b-multi* on 8147-8154 plus three
# newer ones), and three suite failures were misdiagnosed as pre-existing before
# the cause was found. 18147+ is clear of the product space entirely.
# The other fixtures that used to sit inside it moved above it the same way
# (test-bench-card 18171, test-offload-matrix-mocked 18137,
# tier2/test-offload-matrix-real 18138).
PORT_BASE="${TEST_PORT:-18147}"
fail() { echo "FAIL: $1" >&2; exit 1; }

for f in "$BENCH" "$LIB" "$FIX/fake-llama-server" "$FIX/fake-nvidia-smi"; do
  [[ -f "$f" ]] || fail "missing fixture or script: $f"
done

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"; [[ -n "${SRV_PID:-}" ]] && kill "$SRV_PID" 2>/dev/null; true' EXIT
mkdir -p "$TMP/bin"
install -m 0755 "$FIX/fake-nvidia-smi"   "$TMP/bin/nvidia-smi"
install -m 0755 "$FIX/fake-llama-server" "$TMP/bin/fake-llama-server"
: > "$TMP/model.gguf"

# ===========================================================================
# TIER 0 — source-text guards
# ===========================================================================
echo "  tier 0: source guards"

bash -n "$BENCH" || fail "bash -n: syntax error in bench.sh"
bash -n "$LIB"   || fail "bash -n: syntax error in capture.sh"
python3 -m py_compile "$FIX/fake-llama-server" || fail "py_compile: fake-llama-server"
# bench.sh's measurement core is a python heredoc; a syntax error in it would only
# surface at run time, against a real model.
python3 - "$BENCH" <<'PY' || fail "python heredoc in bench.sh does not parse"
import ast, re, sys
src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"<< 'PYEOF'\n(.*?)\nPYEOF\n", src, re.S)
assert m, "no PYEOF heredoc found in bench.sh"
ast.parse(m.group(1))
PY
# Inline `python3 -c '...'` snippets are the sneakiest syntax hazard in this
# codebase: a single quote INSIDE the single-quoted shell string silently ends
# it, python then gets a truncated program, and a `2>/dev/null || true` swallows
# the error completely — the capture just never prints. Parse every one of them.
python3 - "$BENCH" "$LIB" <<'PY' || fail "an inline python3 -c snippet does not parse"
import ast, re, sys
total = 0
for path in sys.argv[1:]:
    src = open(path, encoding="utf-8").read()
    for m in re.finditer(r"python3 -c '((?:[^']|\n)*?)'\s*[\"$\n]", src):
        body = m.group(1)
        if not body.strip():
            continue
        total += 1
        try:
            ast.parse(body)
        except SyntaxError as e:
            sys.exit(f"{path}: inline python3 -c does not parse ({e}):\n{body[:400]}")
        if "'" in body:
            sys.exit(f"{path}: inline python3 -c contains a single quote — it would "
                     f"terminate the shell string early:\n{body[:400]}")
assert total >= 3, f"only found {total} inline snippets — did the extraction regex rot?"
print(f"  ✓ {total} inline python3 -c snippets parse and are quote-safe")
PY
echo "  ✓ syntax (bash -n x2, py_compile, embedded-python ast)"

# `pgrep -f` / `pkill -f` match against the FULL command line, which includes the
# harness running the script — they have killed the calling shell (exit 144).
for f in "$LIB" "$BENCH"; do
  # `^[^#]*` keeps this to CODE — the rule itself is documented in comments in
  # both files, and matching those would make the guard unwritable.
  if command grep -nE '^[^#]*\b(pgrep|pkill) +-[a-zA-Z]*f' "$f"; then
    fail "$(basename "$f") uses pgrep/pkill -f — self-match footgun; use pgrep -x and kill by pid"
  fi
done
echo "  ✓ no pgrep/pkill -f (self-match footgun)"

# #809: the decode window must never be floored to an epsilon and divided by.
# `max(wall - ttft, 1e-6)` is the exact expression that printed
# `decode_TPS=690000000.00` on a block-diffusion model (#822).
# `^[^#]*` keeps this to CODE — the defect is quoted verbatim in the comment that
# explains it, and matching that would make the guard unwritable.
if command grep -nE '^[^#]*max\(wall ?- ?ttft, ?1e-6\)' "$BENCH"; then
  fail "bench.sh still floors the decode window to 1e-6 and divides by it (#809)"
fi
command grep -q 'DEGEN_WINDOW_FRAC' "$BENCH" \
  || fail "bench.sh must guard the decode window by RATIO (#809)"
echo "  ✓ no divide-by-epsilon decode window (#809)"

# #817: bench.sh has TWO print sites for the engine-log PP scrape. Both must go
# through the lib's gate — a copy of the thresholds in the python heredoc is
# exactly how the two callers of a shared scrape drifted apart before.
command grep -q 'cap_pp_plausible' "$LIB" || fail "capture.sh must define the PP plausibility gate (#817)"
command grep -q 'cap_pp_plausible' "$BENCH" || fail "bench.sh must CALL the lib gate, not reimplement it (#817)"
# `^[^#]*` keeps this to CODE — the header block names the three knobs so an
# operator can find them, which is documentation, not a second implementation.
for thresh in CAP_PP_MIN_PROMPT_TOKS CAP_PP_MIN_TPS CAP_PP_MAX_CV; do
  command grep -qE "^[^#]*${thresh}" "$BENCH" \
    && fail "bench.sh carries a copy of the PP threshold $thresh — it must live only in the lib"
done
[[ "$(command grep -c '^cap_pp_plausible()' "$LIB")" == "1" ]] \
  || fail "cap_pp_plausible must be defined exactly once"
echo "  ✓ PP plausibility policy defined once, in the lib (#817)"

# grep is shimmed to ugrep in interactive shells on some rigs, which breaks exact
# output matching. Every scrape in the lib must use `command grep`.
bare=$(command grep -nE '(^|[|;&(]|\$\()\s*grep ' "$LIB" || true)
[[ -z "$bare" ]] || fail "capture.sh uses bare grep (ugrep shim breaks exact matching):
$bare"
echo "  ✓ capture.sh uses 'command grep' throughout"

# The degradation contract: ONE line, in a fixed shape, whenever a source is
# missing. A capture that cannot run must be visibly absent, never silently zero.
command grep -q 'capture: ${thing} unavailable (${why})' "$LIB" \
  || fail "capture.sh's degradation notice no longer matches the documented shape"
echo "  ✓ degradation notice keeps the 'capture: <thing> unavailable (<why>)' shape"

# The deferral EXPIRED — offload-matrix.sh adopted the lib. Assert the adoption is
# recorded and that the old deferral note is gone, so nobody re-reads a stale
# "duplication is accepted" note as licence to fork a scrape again.
command grep -q 'adoption is DEFERRED' "$LIB" \
  && fail "the deferral note outlived the adoption — offload-matrix.sh now consumes the lib"
command grep -q 'BOTH scripts consume this lib' "$LIB" \
  || fail "capture.sh must record that both callers consume it (and that copies were DELETED)"
command grep -q 'Fork the statistic, never the scrape' "$LIB" \
  || fail "the lib must record the rule that keeps the two callers from re-forking"
echo "  ✓ lib records the completed adoption (both callers, copies deleted)"

# Sourcing the lib must have no side effects — no output, no exit, and safe to
# source twice (bench.sh and a future sweep may both pull it in).
out=$(bash -c "set -euo pipefail; source '$LIB'; source '$LIB'; echo READY" 2>&1)
[[ "$out" == "READY" ]] || fail "sourcing capture.sh is not side-effect-free / idempotent: $out"
echo "  ✓ capture.sh sources cleanly and idempotently"

command grep -q 'source "${ROOT_DIR}/scripts/lib/capture.sh"' "$BENCH" \
  || fail "bench.sh does not source the shared capture lib"
echo "  ✓ bench.sh consumes the shared lib"

# ===========================================================================
# TIER 1a — unit tests of every scrape, against the REAL line shapes
# ===========================================================================
echo "  tier 1a: scrape units"

# Two snapshots of a log whose hit rate CHANGES: a cold-fill phase followed by a
# steady state. Constructed so cumulative and marginal DISAGREE — the whole reason
# the marginal rate exists (item 3b). Also carries the measured per-device
# asymmetry (~48% / ~58% on a layer-split MoE), which averaging would destroy.
cat > "$TMP/start.log" <<'EOF'
llama_context: n_ctx_seq = 262144
CUDA_Host model buffer size = 98304.00 MiB
[moe-cache] enabled: reserve=1536 MiB admit=1/64
[moe-cache] CUDA0 pool[0]: type=mxfp4 expert=4352 KiB slots=3038 total=12911 MiB
[moe-cache] CUDA0 pool[1]: type=mxfp4 expert=4352 KiB slots=1000 total=4250 MiB
[moe-cache] CUDA1 pool[0]: type=mxfp4 expert=4352 KiB slots=2500 total=10625 MiB
[moe-cache] CUDA0 hits=10000/200000 evictions=5 skips=0 fill-fail=0 dispatch-fail=0 collect-fail=0
[moe-cache] CUDA1 hits=12000/200000 evictions=6 skips=0 fill-fail=0 dispatch-fail=0 collect-fail=0
EOF
cp "$TMP/start.log" "$TMP/end.log"
cat >> "$TMP/end.log" <<'EOF'
prompt eval time =  5000.00 ms /  10000 tokens (    0.50 ms per token,  2000.00 tokens per second)
       eval time = 10000.00 ms /    300 tokens (   33.33 ms per token,    30.00 tokens per second)
       eval time =   500.00 ms /     16 tokens (   31.25 ms per token,    32.00 tokens per second)
draft acceptance = 0.992 (  248 accepted /   250 generated)
[moe-cache] CUDA0 hits=58000/300000 evictions=25 skips=0 fill-fail=0 dispatch-fail=0 collect-fail=0
[moe-cache] CUDA1 hits=70000/300000 evictions=26 skips=0 fill-fail=3 dispatch-fail=0 collect-fail=0
EOF

# shellcheck source=../lib/capture.sh
source "$LIB"

# --- census: a device can hold MULTIPLE pools; slots and bytes AGGREGATE ------
cen=$(cap_moe_parse census "$TMP/end.log") || fail "census scrape returned nothing"
command grep -q 'CUDA0 pools=2 slots=4038 total_mib=17161' <<<"$cen" \
  || fail "census must SUM every pool on a device (3038+1000=4038 slots), got:
$cen"
command grep -q 'CUDA1 pools=1 slots=2500' <<<"$cen" || fail "census lost CUDA1: $cen"
command grep -q 'expert_kib=4352' <<<"$cen" || fail "census did not read expert size: $cen"
echo "  ✓ pool census aggregates multiple pools per device, keeps devices separate"

# --- #824: detection must count DEVICES WITH A POOL, not pool lines ----------
pd=$(cap_moe_parse pooldev "$TMP/end.log") || fail "pooldev scrape returned nothing"
command grep -q 'devices=2' <<<"$pd" || fail "pooldev device count wrong: $pd"
# The generalised trap: two pools on ONE device makes pool_lines >= NGPU while a
# whole device holds nothing. A count-of-lines detector passes that; only a
# count-of-devices detector catches it.
cat > "$TMP/halfcached.log" <<'EOF'
[moe-cache] enabled: reserve=1536 MiB admit=1/64
[moe-cache] CUDA0 has no cache budget after 1536 MiB reserve
[moe-cache] CUDA1 pool[0]: type=mxfp4 expert=4352 KiB slots=3038 total=12911 MiB
[moe-cache] CUDA1 pool[1]: type=mxfp4 expert=4352 KiB slots=1000 total=4250 MiB
EOF
pd2=$(cap_moe_parse pooldev "$TMP/halfcached.log") || fail "pooldev failed on half-cached log"
command grep -q 'devices=1' <<<"$pd2" \
  || fail "half-cached log must report devices=1 (only CUDA1 has a pool), got: $pd2"
command grep -q 'pool_lines=2' <<<"$pd2" || fail "expected pool_lines=2 in: $pd2"
command grep -q 'enabled=1' <<<"$pd2" \
  || fail "the 'enabled:' banner must still be reported — that it prints in this state IS the #824 hole"
echo "  ✓ #824: half-cached run reports devices=1 while pool_lines=2 and enabled=1"

# --- pool lines are INVISIBLE below verbosity 4: absence is not "0 pools" ------
# A stock moe-cache boot logs at verbosity 3, where every [moe-cache] line (pool lines
# included) is dropped. The allocation check read that as "0 of N devices hold a pool"
# and the run as HALF-CACHED / CACHE_DISABLED — on our own 2026-10-02 bench and on
# community #1543/#1547, whose cards sat at full-minus-reserve, i.e. the pool HAD filled.
cat > "$TMP/v3.log" <<'EOF'
0.01.067.965 I cmn  common_param: common_params_print_info: verbosity = 3 (adjust with the `-lv N` CLI arg)
0.01.654.334 I cmn  common_init_: MoE cache: mode=auto budget=free-minus-reserve; use -lv 4 for resolved backend state, actual pools, and statistics
EOF
cat > "$TMP/v4none.log" <<'EOF'
0.01.067.965 I cmn  common_param: common_params_print_info: verbosity = 4 (adjust with the `-lv N` CLI arg)
[moe-cache] enabled: reserve=1536 MiB admit=1/64
[moe-cache] CUDA0 has no cache budget after 1536 MiB reserve
[moe-cache] CUDA1 has no cache budget after 1536 MiB reserve
EOF
pdv3=$(cap_moe_parse pooldev "$TMP/v3.log") || fail "pooldev failed on a verbosity-3 log"
command grep -q 'verbosity=3' <<<"$pdv3" || fail "pooldev must report the engine's verbosity, got: $pdv3"
cap_pool_lines_hidden "$pdv3" "" || fail "verbosity 3 with no pool line must read as NOT VISIBLE, not as 0 pools"
pdv4=$(cap_moe_parse pooldev "$TMP/v4none.log") || fail "pooldev failed on a verbosity-4 log"
cap_pool_lines_hidden "$pdv4" "" && fail "verbosity 4 with no pool line is a REAL miss (no budget) — must not be hidden"
cap_pool_lines_hidden "$pd2" "" && fail "a partial allocation (pool lines present) must never be hidden — that is the #824 state"
# No verbosity line in the log: the env value decides, else llama.cpp's default 3.
cap_pool_lines_hidden "devices=0 pool_lines=0 verbosity=-" "4" && fail "env verbosity 4 with no pool line must not be hidden"
cap_pool_lines_hidden "devices=0 pool_lines=0 verbosity=-" "" || fail "no verbosity anywhere = default 3 = pool lines not visible"
# bench.sh: the hidden branch must not flip CAP_CACHE_OK (that renders CACHE_DISABLED),
# and the real-miss branch after it still must. Asserts the CODE, not the comments.
python3 - "$ROOT_DIR/scripts/bench.sh" <<'PYEOF' || fail "bench.sh: the not-visible branch must leave CAP_CACHE_OK alone, and the real-miss branch must still clear it"
import sys
src = open(sys.argv[1], encoding="utf-8").read()
i = src.index("NOT VISIBLE at this log verbosity")
start = src.rindex("cap_pool_lines_hidden", 0, i)
elif_at = src.index("elif (( CAP_CACHE_WANTED ))", i)
hidden_body = src[start:elif_at]
live = lambda body: [l for l in body.splitlines() if "CAP_CACHE_OK=0" in l and not l.lstrip().startswith("#")]
assert not live(hidden_body), live(hidden_body)
miss_body = src[elif_at:src.index("HALF-CACHED path", elif_at)]
assert live(miss_body), "the real-miss branch lost CAP_CACHE_OK=0"
PYEOF
echo "  ✓ pool lines below verbosity 4: NOT VISIBLE (status untouched); a real miss or a partial pool still warns"

# --- marginal vs cumulative MUST disagree ------------------------------------
cap_moe_parse counters "$TMP/start.log" > "$TMP/c0" || fail "counters scrape (start) failed"
cap_moe_parse counters "$TMP/end.log"   > "$TMP/c1" || fail "counters scrape (end) failed"
mar=$(cap_marginal_rates "$TMP/c0" "$TMP/c1") || fail "marginal-rate derivation failed"
command grep -q 'CUDA0 marginal=48.0% cumulative=19.3%' <<<"$mar" \
  || fail "CUDA0 marginal rate wrong (expect 48.0% marginal vs 19.3% cumulative), got:
$mar"
command grep -q 'CUDA1 marginal=58.0% cumulative=23.3%' <<<"$mar" \
  || fail "CUDA1 marginal rate wrong (expect 58.0% vs 23.3%), got:
$mar"
# If these ever agree the fixture stopped exercising the defect this exists for.
python3 - <<PY || fail "marginal and cumulative agree — the fixture no longer covers item 3b"
import re, sys
t = """$mar"""
for ln in t.splitlines():
    m = re.search(r"marginal=([\d.]+)% cumulative=([\d.]+)%", ln)
    if m and abs(float(m.group(1)) - float(m.group(2))) < 5:
        sys.exit(1)
PY
echo "  ✓ marginal rate derived per device, and disagrees with cumulative (48/58 vs 19/23)"

# --- ABSENCE OF MEASUREMENT != a measured zero (club-3090 #1105/#1106) --------
# Two field reports rendered `cumulative=0.0% dhits=0 dlookups=0` and were read
# (by us) as "the cache did nothing". Both were actually NO-MEASUREMENT runs:
#   #1106 the parsed `hits=` line came from a session whose container had EXITED
#         HOURS EARLIER — the counters never moved during the bench.
#   #1105 the cache never allocated at all.
# The engine's own comment names the class: "an ABSENCE OF MEASUREMENT reported
# as data". Guard both halves.
#
CF_STATS="$ROOT_DIR/models/deepseek-v4-flash-0731/llamacpp-club3090/compose/dual/unsloth-q8-kxl/moecache.yml"
# NEGATIVE CONTROL FIRST: identical snapshots => lookups do not advance.
cat > "$TMP/stale0.kv" <<'EOF'
CUDA0 hits=0 total=12 evictions=0 skips=0 admission=12 fill_fail=0 dispatch_fail=0 collect_fail=0
EOF
cp "$TMP/stale0.kv" "$TMP/stale1.kv"
stale=$(cap_marginal_rates "$TMP/stale0.kv" "$TMP/stale1.kv")   || fail "marginal derivation must still succeed on a stale pair"
command grep -q 'dlookups=0' <<<"$stale"   || fail "a stale (non-advancing) counter pair must report dlookups=0, got: $stale"
# The renderer's decision hinges on summed dlookups — assert the arithmetic the
# guard in bench.sh performs, so a change to the field name breaks HERE.
dlk=$(printf '%s\n' "$stale" | awk '{
  for (i = 1; i <= NF; i++) if ($i ~ /^dlookups=/) { split($i, a, "="); t += a[2] }
} END { print t + 0 }')
[[ "$dlk" == "0" ]] || fail "summed dlookups on a stale pair must be 0, got: $dlk"

# POSITIVE CONTROL: an advancing pair must NOT trip the guard, or the warning
# would fire on every healthy run and be trained away as noise.
dlk_live=$(printf '%s\n' "$mar" | awk '{
  for (i = 1; i <= NF; i++) if ($i ~ /^dlookups=/) { split($i, a, "="); t += a[2] }
} END { print t + 0 }')
[[ "$dlk_live" -gt 0 ]] || fail "the LIVE fixture must advance lookups, got: $dlk_live"

# bench.sh must actually branch on it, and must not print a rate headline when
# there is no measurement.
command grep -q 'NO MEASUREMENT IN THIS RUN' "$ROOT_DIR/scripts/bench.sh"   || fail "bench.sh lost the no-measurement branch"
command grep -q 'UNSCOPED — may belong to another session' "$ROOT_DIR/scripts/bench.sh"   || fail "bench.sh must label unscoped counters rather than presenting them as this run's"
command grep -q 'MOE_STATS=200 AND LLAMA_ARG_LOG_VERBOSITY=4' "$ROOT_DIR/scripts/bench.sh" || fail "bench.sh must name BOTH knobs - STATS alone emits nothing (measured 2026-08-26: STATS=200 at default verbosity gave 0 [moe-cache] lines)"
# The branch must NOT assert CACHE_DISABLED from an absence. cap_status_classify
# turns cache_ok=0 into that status, which claims the cache is OFF when all we
# know is that this run did not measure it - the same error the branch prevents.
# Assert the CODE, not the comment: scan the no-measurement branch BODY for a
# live CAP_CACHE_OK=0. Grepping the explanatory comment would pass even if the
# assignment came back — a gate guarding prose instead of behaviour.
python3 - "$ROOT_DIR/scripts/bench.sh" <<'PYEOF' || fail "the no-measurement branch must not flip CAP_CACHE_OK (it renders as CACHE_DISABLED, asserting the cache is OFF when it was merely unmeasured)"
import sys
src = open(sys.argv[1], encoding="utf-8").read()
i = src.index("NO MEASUREMENT IN THIS RUN")
start = src.rindex('if [[ "${_dlk:-0}" -eq 0 ]]; then', 0, i)
body = src[start:src.index("raw (UNSCOPED", i)]
live = [l for l in body.splitlines()
        if "CAP_CACHE_OK=0" in l and not l.lstrip().startswith("#")]
sys.exit(1 if live else 0)
PYEOF
# And the compose must document the co-requirement, or the next reader re-runs
# the same dead-feature boot we just did.
command grep -q 'THIS VAR ALONE IS NOT ENOUGH' "$CF_STATS" || fail "moecache.yml must document that verbosity 4 is ALSO required"
echo "  ✓ no-measurement guard: stale pair flagged, live pair untouched, bench.sh branches"

# --- the compose must be ABLE to deliver the telemetry ------------------------
# Root cause of the whole class: the var was absent from `environment:`, so docker
# never forwarded it and NO caller could switch the instrument on. A regex over
# the compose is the only cheap guard — the delivery path is docker's, not ours.
# EVERY compose that enables the cache, not just the one that was being debugged:
# the var was absent from ALL of them, and a gate that pins one path would have
# gone green while four composes stayed unreachable.
mapfile -t CACHE_COMPOSES < <(command grep -rl -- '--moe-cache' "$ROOT_DIR"/models/*/*/compose/*/*/*.yml 2>/dev/null || true)
[[ ${#CACHE_COMPOSES[@]} -ge 5 ]] \
  || fail "expected >=5 moe-cache composes, found ${#CACHE_COMPOSES[@]} — did the glob or the layout change?"
for CF in "${CACHE_COMPOSES[@]}"; do
  # Must be DECLARED (docker forwards only what is declared) and OVERRIDABLE.
  # ⚠️ The default is deliberately 0 as of 2026-08-26: telemetry is OPT-IN so
  # instrumentation does not run when nothing reads it. (An earlier comment here
  # claimed a ~6% decode cost; RETRACTED — run-to-run variance on the SHIPPED
  # image alone was 8-9%, and the arithmetic puts the counters at ~1e-4 % of
  # wall time.) Do NOT "fix" this back to a non-zero default.
  command grep -qE '^\s+- GGML_CUDA_MOE_CACHE_STATS=\$\{MOE_STATS:-[0-9]+\}' "$CF" \
    || fail "$(basename "$(dirname "$CF")")/$(basename "$CF"): needs a declared, overridable GGML_CUDA_MOE_CACHE_STATS=\${MOE_STATS:-N}"
  command grep -qE '^\s+- GGML_CUDA_MOE_CACHE_STATS=\$\{MOE_STATS:-0\}' "$CF" \
    || fail "$(basename "$(dirname "$CF")")/$(basename "$CF"): telemetry must default OFF (0) — it costs ~6% decode when live"
  command grep -qE '^\s+- LLAMA_ARG_LOG_VERBOSITY\s*$' "$CF" \
    || fail "$(basename "$(dirname "$CF")")/$(basename "$CF"): needs the LLAMA_ARG_LOG_VERBOSITY passthrough — STATS alone emits NOTHING (verbosity <4 drops every [moe-cache] line)"
done
echo "  ✓ all ${#CACHE_COMPOSES[@]} moe-cache composes declare both telemetry knobs"
CF="$ROOT_DIR/models/deepseek-v4-flash-0731/llamacpp-club3090/compose/dual/unsloth-q8-kxl/moecache.yml"
if [[ -f "$CF" ]]; then
  command grep -qE '^\s+- GGML_CUDA_MOE_CACHE_STATS' "$CF"     || fail "moecache.yml must declare GGML_CUDA_MOE_CACHE_STATS — undeclared vars are NOT forwarded by docker"
  # Non-empty default required: engine `stats_every` defaults to 0, so a bare
  # passthrough would leave every community report with no telemetry again.
  command grep -qE '^\s+- GGML_CUDA_MOE_CACHE_STATS=\$\{MOE_STATS:-0\}' "$CF" || fail "$(basename "$(dirname "$CF")")/$(basename "$CF"): telemetry must default OFF (MOE_STATS:-0) — opt-in, so instrumentation does not run when nothing reads it"
  echo "  ✓ compose declares the stats var with a non-zero default (delivery path exists)"
fi

# --- health counters: all-zero is the pass condition (item 3c) ---------------
[[ "$(cap_health_verdict "$TMP/c0")" == PASS* ]] || fail "clean counters should PASS"
v=$(cap_health_verdict "$TMP/c1")
[[ "$v" == FAIL* ]] || fail "a non-zero fill-fail must FAIL the health panel, got: $v"
command grep -q 'CUDA1' <<<"$v" || fail "health verdict must name the offending device: $v"
# ⚠ `skips` is NOT a hard failure. It counts admission throttling (insert queue
#   exhausted under the configured THROTTLE), so under a low ADMIT_AFTER a non-zero
#   value is normal steady-state pressure. A live run on a HEALTHY server showed
#   skips at 0.5% of misses — the original "all counters zero" spec would have
#   failed it. Report it as load, never as a defect.
cat > "$TMP/skips.kv" <<'EOF'
CUDA0 hits=100 total=200 evictions=5 skips=13955 admission=4000 fill_fail=0 dispatch_fail=0 collect_fail=0
CUDA1 hits=120 total=200 evictions=6 skips=2330 admission=900 fill_fail=0 dispatch_fail=0 collect_fail=0
EOF
v=$(cap_health_verdict "$TMP/skips.kv")
[[ "$v" == PASS* ]] || fail "non-zero skips with zero hard failures must PASS, got: $v"
command grep -q 'informational' <<<"$v" || fail "skips must still be REPORTED as a load metric: $v"
command grep -q 'skips=13955' <<<"$v" || fail "the informational tail must carry the value: $v"
command grep -q 'THROTTLE tuning signal, not a defect' <<<"$v" \
  || fail "the verdict must say why skips is not a defect: $v"
# ...and each hard-failure counter on its own must still fail.
for hard in fill_fail dispatch_fail collect_fail; do
  printf 'CUDA0 hits=1 total=2 skips=99 %s=1\n' "$hard" > "$TMP/hard.kv"
  [[ "$(cap_health_verdict "$TMP/hard.kv")" == FAIL* ]] \
    || fail "a non-zero $hard must FAIL the health panel"
done
echo "  ✓ health: hard failures FAIL, skips/admission report as load (the corrected pass condition)"

# --- acceptance WITH fire rate ----------------------------------------------
acc=$(cap_moe_parse acceptance "$TMP/end.log") || fail "acceptance scrape returned nothing"
command grep -q 'fired=1' <<<"$acc" || fail "acceptance fire count wrong: $acc"
command grep -q 'mean=0.992' <<<"$acc" || fail "acceptance value wrong: $acc"
command grep -q 'accepted=248 drafted=250' <<<"$acc" \
  || fail "drafts-attempted must be captured alongside acceptance: $acc"
# BOTH statistics, because the two callers need different ones: bench.sh quotes the
# MEAN over its run, while offload-matrix's TSV `accept` column has always meant the
# arm's LAST logged value. Forking the statistic in the lib is what stops the two
# from re-forking the whole scrape.
command grep -q 'last=0.992' <<<"$acc" || fail "acceptance must expose last= for the sweep: $acc"
cat >> "$TMP/end.log" <<'EOF'
draft acceptance = 0.500 (  100 accepted /   200 generated)
EOF
acc2=$(cap_moe_parse acceptance "$TMP/end.log")
command grep -q 'last=0.500' <<<"$acc2" || fail "last= must track the FINAL value: $acc2"
command grep -q 'mean=0.746' <<<"$acc2" || fail "mean= must average both values: $acc2"
echo "  ✓ acceptance exposes last= (sweep) and mean= (bench) from one scrape"

# --- acceptance across ALL FOUR ENGINES (club-3090-todo §D) -------------------
# Each engine words acceptance differently, and an unrecognised wording reads as
# "spec-dec OFF" rather than as a parser gap. That is not hypothetical: modern
# vLLM's SpecDecoding block matched NOTHING until 2026-09-18, so our PRIMARY
# engine silently reported no drafter on every bench while its log carried 26
# acceptance lines. Pin one fixture per engine.

# vLLM, MODERN wording. ⚠️ the rate is a PERCENT, not a [0,1] fraction.
cat > "$TMP/acc-vllm.log" <<'EOF'
(APIServer pid=1) INFO [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 3.37, Accepted throughput: 7.10 tokens/s, Drafted throughput: 9.00 tokens/s, Accepted: 71 tokens, Drafted: 90 tokens, Per-position acceptance rate: 0.867, 0.767, 0.733, Avg Draft acceptance rate: 78.9%
EOF
a_v=$(cap_moe_parse acceptance "$TMP/acc-vllm.log")   || fail "vLLM SpecDecoding wording not parsed (reads as spec-dec OFF)"
command grep -q 'mean=0.789' <<<"$a_v" || fail "vLLM percent rate must scale to [0,1]: $a_v"
command grep -q 'accepted=71 drafted=90' <<<"$a_v" || fail "vLLM token counters lost: $a_v"
command grep -q 'accept_len_mean=3.370' <<<"$a_v" || fail "vLLM acceptance LENGTH lost: $a_v"
echo "  ✓ acceptance: vLLM modern SpecDecoding block"

# exl3 / TabbyAPI: per-request accepted/drafted appended to the completion line.
cat > "$TMP/acc-exl3.log" <<'EOF'
INFO: #1 chat/completions (stream): 24 prompt tokens · 41.1 T/s · total 3.18 s · draft 108/173
INFO: #2 chat/completions (stream): 24 prompt tokens · 42.0 T/s · total 3.02 s · draft 96/171
EOF
a_e=$(cap_moe_parse acceptance "$TMP/acc-exl3.log")   || fail "exl3 'draft N/M' wording not parsed (reads as spec-dec OFF)"
command grep -q 'fired=2' <<<"$a_e" || fail "exl3 fire count wrong: $a_e"
command grep -q 'accepted=204 drafted=344' <<<"$a_e" || fail "exl3 counters must accumulate: $a_e"
echo "  ✓ acceptance: exl3 draft N/M"

# SGLang: a LENGTH and a rate, in separate lists (averaging one into the other
# yields a number that is neither).
cat > "$TMP/acc-sgl.log" <<'EOF'
[INFO] accept len: 3.71, accept rate: 0.67
EOF
a_s=$(cap_moe_parse acceptance "$TMP/acc-sgl.log") || fail "SGLang wording regressed"
command grep -q 'accept_len_mean=3.710' <<<"$a_s" || fail "SGLang length lost: $a_s"
command grep -q 'mean=0.670' <<<"$a_s" || fail "SGLang rate lost: $a_s"
! command grep -qE 'accepted=|drafted=' <<<"$a_s" || fail "SGLang logs no token counts; 'accepted=0 drafted=0' must not be printed: $a_s"
echo "  ✓ acceptance: SGLang accept len/rate"

# ⚠️ vLLM's "Drafted throughput: 9.00 tokens/s" must NOT be read as a ratio by
# the exl3 arm. Guarded by the `continue` in capture.sh; assert it here so a
# future edit that drops it fails loudly instead of inflating vLLM counters.
command grep -q 'drafted=90' <<<"$a_v" || fail "vLLM drafted counter contaminated by the exl3 pattern: $a_v"
echo "  ✓ acceptance: engine wordings do not cross-contaminate"

# NEGATIVE CONTROL — a log with no drafter must still fail, not invent a rate.
cat > "$TMP/acc-none.log" <<'EOF'
INFO: serving on 0.0.0.0:8080
INFO: request completed in 3.2s
EOF
if cap_moe_parse acceptance "$TMP/acc-none.log" >/dev/null 2>&1; then
  fail "no-drafter log must NOT yield an acceptance figure"
fi
echo "  ✓ acceptance: no-drafter log correctly yields nothing"

# --- timings: prefill and decode must not be confused; short runs filtered ----
tim=$(cap_moe_parse timings "$TMP/end.log") || fail "timings scrape returned nothing"
# The two prefill populations (short canonical prompts vs deep haystacks) differ by
# ~4x, so they are reported separately rather than averaged into one meaningless mean.
command grep -q '^prefill_deep(>=2000tok) n=1 mean=2000.00' <<<"$tim" \
  || fail "deep-prefill timing mis-parsed: $tim"
command grep -q '^prefill_short(<2000tok) n=0' <<<"$tim" \
  || fail "the short-prefill population must be reported even when empty: $tim"
command grep -q '^decode n=2' <<<"$tim" || fail "decode timing mis-parsed: $tim"
tim2=$(CAP_MIN_DECODE_TOKENS=32 cap_moe_parse timings "$TMP/end.log")
command grep -q '^decode n=1 ' <<<"$tim2" \
  || fail "the 16-token completion should be excluded at floor=32: $tim2"
command grep -q 'dropped_short_decode n=1 floor=32' <<<"$tim2" \
  || fail "dropping a short completion must be REPORTED, not silent: $tim2"
echo "  ✓ timings split prefill/decode and report (not hide) short-completion filtering"

# --- the decode cross-check compares the SAME requests, per shape (#1862) -----
# The #1862 shape: prose decodes at ~156, code at ~212 (MTP drafts code better), and the
# log also holds a warm-up and two prefill probes' decodes at depth. Line 1 is the warm-up;
# narrative's measured runs are lines 2-6, code's 7-11; the probes come after.
{
  echo "       eval time =  5000.00 ms /  1000 tokens (    5.00 ms per token,   175.00 tokens per second)"
  for v in 151.6 163.5 149.6 164.0 154.1; do
    echo "       eval time =  6400.00 ms /  1000 tokens (    6.40 ms per token,   ${v} tokens per second)"
  done
  for v in 203.1 236.8 209.2 208.0 207.5; do
    echo "       eval time =  3600.00 ms /   800 tokens (    4.50 ms per token,   ${v} tokens per second)"
  done
  echo "       eval time =   128.00 ms /    16 tokens (    8.00 ms per token,   125.00 tokens per second)"
  echo "       eval time =   300.00 ms /    40 tokens (    7.50 ms per token,   124.00 tokens per second)"
  echo "       eval time =   300.00 ms /    40 tokens (    7.50 ms per token,   133.00 tokens per second)"
} > "$TMP/xc.log"
xc_summary() {  # $1=path $2=code's client runs (JSON list of [tps, tokens])
  cat > "$1" <<EOF
{"shapes": {
 "narrative": {"decode_tps_mean": 156.6, "decode_runs": [[151.58,986],[163.48,1000],[149.55,1000],[163.95,1000],[154.06,1000]], "log_lines": [1, 6]},
 "code": {"decode_tps_mean": 212.9, "decode_runs": $2, "log_lines": [6, 11]},
 "no_window": {"decode_tps_mean": 99.0, "decode_runs": [[99.0,500]], "log_lines": [null, null]}}}
EOF
}
xc_summary "$TMP/xc.json" '[[203.06,372],[236.80,742],[209.23,800],[207.97,800],[207.49,622]]'
xc="$(CAP_LOG="$TMP/xc.log" CAP_LINE_OFFSET=0 CAP_MIN_DECODE_TOKENS=32 cap_decode_crosscheck "$TMP/xc.json")"
command grep -q 'divergence (narrative: medians over its 5 measured runs; engine n=5)' <<<"$xc" \
  || fail "narrative must be compared over its own 5 runs on both sides: $xc"
command grep -q 'divergence (code: medians over its 5 measured runs; engine n=5)' <<<"$xc" \
  || fail "code must be compared over its own 5 runs on both sides: $xc"
command grep -q 'no_window' <<<"$xc" && fail "a shape without a log window must be skipped, not compared: $xc"
command grep -q 'WARN' <<<"$xc" && fail "the same requests on both sides must not WARN on this healthy run: $xc"
# Positive control: the fixture IS the trap. The old comparison (the whole window's pooled
# median against the mean of the shapes' means) warns on these same numbers.
pooled="$(CAP_LOG="$TMP/xc.log" CAP_LINE_OFFSET=0 CAP_MIN_DECODE_TOKENS=32 cap_moe_parse timings | command grep -m1 '^decode ' | command grep -oE 'median=[0-9.]+' | cut -d= -f2)"
old_div="$(cap_divergence_pct "$pooled" "$(awk 'BEGIN{ printf "%.2f", (156.6 + 212.9) / 2 }')")"
awk -v d="$old_div" 'BEGIN{ exit !(d + 0 > 5) }' || fail "fixture no longer reproduces #1862 (old comparison read ${old_div}%)"
# Negative control: an engine that genuinely disagrees on one shape still WARNs.
xc_summary "$TMP/xc-bad.json" '[[290.0,800],[300.0,800],[295.0,800],[310.0,800],[305.0,800]]'
xc="$(CAP_LOG="$TMP/xc.log" CAP_LINE_OFFSET=0 CAP_MIN_DECODE_TOKENS=32 cap_decode_crosscheck "$TMP/xc-bad.json")"
command grep -q '⚠ WARN: >5% divergence' <<<"$xc" || fail "a real per-shape disagreement must WARN: $xc"
echo "  ✓ decode cross-check: per shape over the same requests (old pooled form read ${old_div}%), a real gap still WARNs"

# --- always-on fingerprint pieces -------------------------------------------
ARGV="python3 /x/llama-server -m /models/m.gguf -ot blk.(1|2).ffn_up_exps.weight=CPU -t 24 -ub 2048 -ct q8_0 -ngl 99 -ts 1,1 --moe-cache 8192"
fp=$(cap_argv_fingerprint "$ARGV") || fail "argv fingerprint returned nothing"
for want in "kv=q8_0" "threads=24" "ngl=99" "split=1,1" "ubatch=2048"; do
  command grep -q -- "$want" <<<"$fp" || fail "argv fingerprint missing $want: $fp"
done
[[ "$(cap_kv_type "$ARGV")" == "q8_0 (source: argv)" ]] || fail "KV type not read from argv"
cat > "$TMP/sglang-kv.log" <<'EOF'
[old boot] server_args={'kv_cache_dtype': 'fp8_e5m2'}
[old boot] KV Cache is allocated. dtype: torch.float8_e5m2, #tokens: 100
[current boot] server_args={'tp_size': 2, 'kv_cache_dtype': 'fp8_e4m3'}
EOF
CAP_PROPS_TRIED=1; CAP_PROPS=""; CAP_LOG="$TMP/sglang-kv.log"
v="$(cap_kv_type '' || true)"
[[ "$v" == "fp8_e4m3 (source: SGLang server_args)" ]] \
  || fail "SGLang KV type must come from the latest server_args boot, got: '$v'"
printf '%s\n' '[boot] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 177667' \
  > "$TMP/sglang-kv-allocation.log"
CAP_LOG="$TMP/sglang-kv-allocation.log"
v="$(cap_kv_type '' || true)"
[[ "$v" == "torch.float8_e4m3fn (source: SGLang allocation log)" ]] \
  || fail "SGLang allocation-log KV dtype not captured, got: '$v'"
# With no -ctk/-ctv the llama.cpp default is f16 — a fact the reader can act on,
# where "unavailable" is not. Only inferred once the engine family is identified.
CAP_LOG="$TMP/end.log"
v="$(cap_kv_type 'llama-server -m /m/x.gguf -ngl 99' || true)"
[[ "$v" == "f16 (engine default; no -ctk/-ctv in argv)" ]] \
  || fail "a llama.cpp run with no KV flag should report the engine default, got: '$v'"
# An argv we never read (SERVER_PID=none: a host-run or remote server) says nothing about
# -ctk/-ctv, so llama.cpp markers in the log no longer earn the f16 default: #2160 launched with
# -ctk q8_0 -ctv q8_0 and its bench card said "f16 (engine default; no -ctk/-ctv in argv)".
v="$(cap_kv_type '' 2>/dev/null || echo UNAVAILABLE)"
[[ "$v" == "UNAVAILABLE" ]] \
  || fail "an unread argv must not be reported as llama.cpp's f16 default, got: '$v'"
# llama.cpp names the types itself when it allocates the cache; that answers it without argv.
cat > "$TMP/llamacpp-kv.log" <<'EOF'
llama_model_loader: loaded meta data with 52 key-value pairs and 733 tensors
llama_kv_cache: size = 1280.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q8_0):  640.00 MiB, V (q8_0):  640.00 MiB
llama_memory_recurrent: size =   62.81 MiB (     1 cells,  40 layers,  1 seqs), R (f32):    2.81 MiB, S (f32):   60.00 MiB
EOF
CAP_LOG="$TMP/llamacpp-kv.log"
v="$(cap_kv_type '' || true)"
[[ "$v" == "q8_0 (source: boot log)" ]] \
  || fail "llama.cpp's KV allocation line must give the KV type, got: '$v'"
# K and V can differ, and a log holding two boots answers with the last one.
cat > "$TMP/llamacpp-kv-2boots.log" <<'EOF'
llama_kv_cache: size = 2560.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (f16): 1280.00 MiB, V (f16): 1280.00 MiB
llama_kv_cache: size = 1920.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q8_0):  640.00 MiB, V (f16): 1280.00 MiB
EOF
CAP_LOG="$TMP/llamacpp-kv-2boots.log"
v="$(cap_kv_type '' || true)"
[[ "$v" == "K q8_0 / V f16 (source: boot log)" ]] \
  || fail "the last boot's KV line must win, naming K and V when they differ, got: '$v'"
# ik_llama.cpp prints the same K (…) / V (…) pair on its own line.
printf '%s\n' 'llama_new_context_with_model: KV self size  = 2176.00 MiB, K (q8_0): 1088.00 MiB, V (q8_0): 1088.00 MiB' \
  > "$TMP/ik-kv.log"
CAP_LOG="$TMP/ik-kv.log"
v="$(cap_kv_type '' || true)"
[[ "$v" == "q8_0 (source: boot log)" ]] \
  || fail "ik_llama.cpp's KV line must give the KV type, got: '$v'"
# An argv KV flag still outranks the log.
[[ "$(cap_kv_type 'llama-server -m /m/x.gguf -ctk turbo4')" == "turbo4 (source: argv)" ]] \
  || fail "an argv KV flag must still win over the boot log"
echo "  ✓ KV type: an unread argv earns no f16 guess; llama.cpp's allocation line answers it (#2160)"
CAP_LOG=""; CAP_PROPS_TRIED=1; CAP_PROPS=""
v="$(cap_kv_type '' 2>/dev/null || echo UNAVAILABLE)"
[[ "$v" == "UNAVAILABLE" ]] || fail "with no argv and no identifiable engine, KV must stay unavailable, got: '$v'"
command grep -q 'argv -ot' <<<"$(cap_offload_detected "$ARGV")" || fail "-ot must trigger offload detection"
command grep -q 'moe_cache_cap=8192' <<<"$(cap_moe_cache_config "$ARGV")" \
  || fail "--moe-cache cap must be captured (the census self-limits below it)"
# --n-cpu-moe is the other offload spelling, and a CUDA_Host buffer line is the
# third signal for a server whose argv we cannot read.
command grep -q 'n-cpu-moe' <<<"$(cap_offload_detected 'llama-server --n-cpu-moe 20')" \
  || fail "--n-cpu-moe must trigger offload detection"
# ExLlamaV3 uses a different spelling for its CPU-resident expert split.
command grep -q 'cpu-moe-split-experts' <<<"$(cap_offload_detected 'python main.py --cpu-moe-split-experts 144')" \
  || fail "--cpu-moe-split-experts must trigger offload detection"
CAP_LOG="$TMP/end.log" && command grep -q 'CUDA_Host' <<<"$(cap_offload_detected '')" \
  || fail "a CUDA_Host model buffer line must trigger offload detection"
echo "  ✓ argv/env fingerprint: KV type, offload signals (x3), moe-cache cap"

# --- offload on the engines that aren't llama.cpp (paulp83, #1700) ------------
# bucko-vllm keeps its experts in host RAM through vLLM's own --cpu-offload-gb, and
# Strata narrates loading its expert arena into RAM. Both read "not detected", so
# the bench said "nothing for an expert cache to cache" about engines built on one.
CAP_LOG=""
v="$(cap_offload_detected 'vllm serve /models/m --offload-backend uva --cpu-offload-gb 30 --cpu-offload-params experts' || true)"
[[ "$v" == "argv --cpu-offload-gb 30" ]] || fail "vLLM --cpu-offload-gb 30 must trigger offload detection, got: '$v'"
v="$(cap_offload_detected 'vllm serve /models/m --cpu-offload-gb 0' || true)"
[[ -z "$v" ]] || fail "--cpu-offload-gb 0 is vLLM's default (no offload) and must not count, got: '$v'"
printf '%s\n' 'INFO 10-15 12:00:01 [uva.py:59] Total CPU offloaded parameters: 29.6' > "$TMP/vllm-offload.log"
CAP_LOG="$TMP/vllm-offload.log"; v="$(cap_offload_detected '' || true)"
[[ "$v" == "boot log (vLLM CPU offload 29.6 GiB)" ]] || fail "vLLM's offload line must be read, got: '$v'"
printf '%s\n' "[strata] starting the engine: reading the model's weights ..." \
  '[strata] loading the experts into RAM (about 52 GB) and locking part of them for the GPU.' > "$TMP/strata-ram.log"
CAP_LOG="$TMP/strata-ram.log"; v="$(cap_offload_detected '' || true)"
[[ "$v" == "boot log (experts loaded into host RAM)" ]] || fail "Strata's expert-arena narration must count, got: '$v'"
printf '%s\n' "[strata] starting the engine: reading the model's weights ..." > "$TMP/strata-start.log"
CAP_LOG="$TMP/strata-start.log"; v="$(cap_offload_detected '' || true)"
[[ -z "$v" ]] || fail "Strata's start line alone says nothing about RAM, got: '$v'"
# QEngine (#1926): Flash-Next's expert groups that don't fit stay in pinned host RAM, said per card
# at load. Only the LAST boot counts; the dense 27B (no such lines) and 0 GB are not offload.
printf '%s\n' "==== qengine server start: QEngine 1.3.4.2, pid 1, build x (/app), log /x.log" \
  "[flash] GPU0 expert budget: 9.00 GiB free -> 20000 of 61440 routed groups on the device, 41440 host-backed (20.99 GB)" \
  "==== qengine server start: QEngine 1.3.4.3, pid 1, build 5083e04 (/app), log /x.log" \
  "[flash] GPU0 expert budget: 16.12 GiB free -> 31112 of 61440 routed groups on the device, 30328 host-backed (15.37 GB)" \
  "[flash] GPU1 expert budget: 15.42 GiB free -> 29623 of 61440 routed groups on the device, 31817 host-backed (16.13 GB)" \
  > "$TMP/qe-fn.log"
CAP_LOG="$TMP/qe-fn.log"; v="$(cap_offload_detected '' || true)"
[[ "$v" == "boot log (QEngine: 31.50 GB of experts host-backed over 2 cards)" ]] \
  || fail "QEngine's host-backed expert groups (last boot, summed over cards) must count, got: '$v'"
cap_offload_is_llamacpp "$v" && fail "QEngine's host-backed experts print no [moe-cache] lines: '$v'"
# #1942: with `--log-file off` QEngine prints no start line, so a restarted container's log holds every
# boot's per-card lines with nothing between them. Three 4-card boots: only each card's last line counts.
: > "$TMP/qe-nostart.log"
for boot in "7.00 7.00 7.00 7.00" "7.50 7.50 7.50 7.50" "7.65 7.70 7.60 7.66"; do
  i=0
  for gb in $boot; do
    printf '[flash] GPU%d expert budget: 6.10 GiB free -> 9000 of 15360 routed groups on the device, 6360 host-backed (%s GB)\n' \
      "$i" "$gb" >> "$TMP/qe-nostart.log"
    i=$((i + 1))
  done
done
CAP_LOG="$TMP/qe-nostart.log"; v="$(cap_offload_detected '' || true)"
[[ "$v" == "boot log (QEngine: 30.61 GB of experts host-backed over 4 cards)" ]] \
  || fail "QEngine boots with no start line between them must count each card once (its last line), got: '$v'"
printf '%s\n' "==== qengine server start: QEngine 1.3.4.3, pid 1, build 5083e04 (/app), log /x.log" \
  "MTP draft vocabulary: 65536 most frequent tokens" \
  "[flash] GPU0 expert budget: 20.00 GiB free -> 61440 of 61440 routed groups on the device, 0 host-backed (0.00 GB)" \
  > "$TMP/qe-27.log"
CAP_LOG="$TMP/qe-27.log"; v="$(cap_offload_detected '' || true)"
[[ -z "$v" ]] || fail "a QEngine boot with nothing host-backed is not offload, got: '$v'"
CAP_LOG=""
# Only llama.cpp-family reasons may open the [moe-cache] parser. The round trip
# through cap_offload_detected catches a reason string renamed on one side only.
for r in "$(cap_offload_detected 'llama-server -ot x=CPU')" "$(cap_offload_detected 'llama-server --n-cpu-moe 20')" \
         "boot log (CUDA_Host model buffer)"; do
  cap_offload_is_llamacpp "$r" || fail "'$r' is a llama.cpp offload and must open the moe-cache capture"
done
for r in "argv --cpu-offload-gb 30" "boot log (vLLM CPU offload 29.6 GiB)" "boot log (experts loaded into host RAM)" \
         "$(cap_offload_detected 'python3 main.py --cpu-moe-split-experts 144')" "container argv --cpu-moe-threads" \
         "engine log (RAM tier 109.57 GB pinned)" "/metrics (9799 expert slots in RAM)" ""; do
  cap_offload_is_llamacpp "$r" && fail "'$r' is not a llama.cpp offload: no [moe-cache] lines to parse"
done
# The serving pid from the container when no process has a known server name
# (Strata, Project Maya, TabbyAPI), so RSS and swap are captured there too. A
# stub docker and pgrep keep it hermetic; the pids can't exist on any host.
mkdir -p "$TMP/stub"
cat > "$TMP/stub/docker" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  top) printf '%s\n' 'PID RSS' '999999901 120000' '999999902 98000000' '999999903 5000' ;;
  inspect) printf '%s\n' "${STUB_INSPECT:-[{\"Config\":{\"Cmd\":[\"--port\",\"8080\"]}}]}" ;;
  *) exit 1 ;;
esac
EOF
printf '#!/usr/bin/env bash\nexit 1\n' > "$TMP/stub/pgrep"
chmod +x "$TMP/stub/docker" "$TMP/stub/pgrep"
v="$(PATH="$TMP/stub:$PATH" CONTAINER=maya-x SERVER_PID= cap_server_pid || true)"
[[ "$v" == "999999902" ]] || fail "with no named server process, the pid must be the container's largest, got: '$v'"
[[ "$(PATH="$TMP/stub:$PATH" CONTAINER=maya-x SERVER_PID= cap_server_pid_source 999999902)" == "largest process in container maya-x" ]] \
  || fail "the fingerprint must say the pid came from the container"
v="$(PATH="$TMP/stub:$PATH" CONTAINER=maya-x SERVER_PID=none cap_server_pid || true)"
[[ -z "$v" ]] || fail "SERVER_PID=none must disable the container fallback too, got: '$v'"
v="$(PATH="$TMP/stub:$PATH" CONTAINER=none SERVER_PID= cap_server_pid || true)"
[[ -z "$v" ]] || fail "CONTAINER=none must not reach docker, got: '$v'"
# #1942: a named server process counts only when it owns URL's port. Over an SSH
# tunnel the port is ssh's, and an unrelated local llama-server used to be reported
# as the engine (its argv, RSS and swap). Real processes, real pgrep: a decoy named
# llama-server listening on one port, and a stand-in for the tunnel on another.
if cap_have python3 && cap_have pgrep && [[ -r /proc/net/tcp ]]; then
  mkdir -p "$TMP/bin"; ln -sf "$(command -v python3)" "$TMP/bin/llama-server"
  _listen='import socket, sys, time
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen()
print(s.getsockname()[1], flush=True); time.sleep(120)'
  "$TMP/bin/llama-server" -c "$_listen" > "$TMP/decoy.port" & _decoy=$!
  python3 -c "$_listen" > "$TMP/tunnel.port" & _tunnel=$!
  for _ in $(seq 50); do [[ -s "$TMP/decoy.port" && -s "$TMP/tunnel.port" ]] && break; sleep 0.1; done
  _dp="$(cat "$TMP/decoy.port")"; _tp="$(cat "$TMP/tunnel.port")"
  [[ "$(cat "/proc/${_decoy}/comm" 2>/dev/null)" == "llama-server" ]] || fail "test setup: the decoy's comm isn't llama-server"
  v="$(URL="http://127.0.0.1:${_dp}" CONTAINER=none SERVER_PID= cap_server_pid || true)"
  [[ "$v" == "$_decoy" ]] || fail "a llama-server that owns URL's port must be the serving pid (want ${_decoy}), got: '$v'"
  v="$(URL="http://127.0.0.1:${_tp}" CONTAINER=none SERVER_PID= cap_server_pid || true)"
  [[ "$v" != "$_decoy" ]] || fail "a llama-server on ANOTHER port must not be taken for URL's server (#1942)"
  [[ -z "$v" ]] || fail "with no named server on URL's port, the pid must be unknown, got: '$v'"
  v="$(URL="http://10.255.255.1:${_dp}" CONTAINER=none SERVER_PID= cap_server_pid || true)"
  [[ -z "$v" ]] || fail "a remote URL must never adopt a local process, got: '$v'"
  [[ "$(cap_url_local_port 'http://localhost:8020')" == "8020" ]] || fail "localhost:8020 is local, port 8020"
  [[ "$(cap_url_local_port 'http://[::1]:9393/v1')" == "9393" ]] || fail "[::1]:9393 is local, port 9393"
  cap_url_local_port 'http://example.invalid:8020' >/dev/null && fail "example.invalid is not this machine"
  # #2006: a docker-served engine (QEngine, started by hand) on a host that also runs an unrelated
  # llama-server (an embedder on another port). URL's port belongs to docker, so the pid must be the
  # container's largest process, never the host llama-server. Real pgrep (the decoy is visible),
  # stub docker only.
  mkdir -p "$TMP/stub-docker"; cp "$TMP/stub/docker" "$TMP/stub-docker/docker"
  v="$(PATH="$TMP/stub-docker:$PATH" URL="http://127.0.0.1:${_tp}" CONTAINER=qengine SERVER_PID= cap_server_pid || true)"
  [[ "$v" == "999999902" ]] \
    || fail "a container's engine with an unrelated host llama-server on another port: the pid must be the container's (#2006), got: '$v'"
  kill "$_decoy" "$_tunnel" 2>/dev/null || true; wait "$_decoy" "$_tunnel" 2>/dev/null || true
  echo "  ✓ host runs: only a named server that owns URL's port is adopted, a container's process otherwise (#1942, #2006)"
fi
# The container command is read even when an argv was found: the adopted process
# need not be the one the container command starts.
v="$(PATH="$TMP/stub:$PATH" CONTAINER=exl3-x STUB_INSPECT='[{"Config":{"Cmd":["--cpu-moe-split-experts","144"]}}]' \
     cap_offload_detected 'python3 main.py --host 0.0.0.0' || true)"
[[ "$v" == "container argv --cpu-moe-split-experts" ]] || fail "a container command with the exl3 flag must count, got: '$v'"
v="$(PATH="$TMP/stub:$PATH" CONTAINER=exl3-x cap_offload_detected 'python3 main.py --host 0.0.0.0' || true)"
[[ -z "$v" ]] || fail "a container command without an offload flag must not count, got: '$v'"
echo "  ✓ offload on bucko-vllm / Strata / ExLlamaV3 detected, only llama.cpp reasons open the moe-cache parser, container pid fallback"

# --- derived RAM demand + status enum + divergence ---------------------------
# 94001 misses x 4352 KiB / 1024 / 60 s = 6658 MB/s
[[ "$(cap_ram_rd_mbps 94001 4352 60)" == "6658" ]] || fail "derived ram_rd arithmetic changed"
cap_ram_rd_mbps 0 4352 60 >/dev/null 2>&1 && fail "ram_rd must refuse to invent a value from zero misses"
[[ "$(cap_status_classify 0 0 0 0 1 0)"     == NO_TOKENS ]]      || fail "zero tokens must be NO_TOKENS"
[[ "$(cap_status_classify 500 0 0 0 1 0)"   == NO_TOKENS ]]      || fail "zero TPS must be NO_TOKENS"
[[ "$(cap_status_classify 500 30 2 0 1 0)"  == REQ_ERRORS ]]     || fail "request errors must outrank OK"
[[ "$(cap_status_classify 500 30 0 1 0 0)"  == CACHE_DISABLED ]] || fail "unallocated requested cache must not read OK"
[[ "$(cap_status_classify 500 30 0 0 1 3)"  == INVALID_BYPASS ]] || fail "bypass>0 must not read OK"
[[ "$(cap_status_classify 500 30 0 0 1 0)"  == OK ]]             || fail "a clean run must read OK"
# NO_TOKENS outranks the cache states: a run with no tokens says nothing about a cache.
[[ "$(cap_status_classify 0 0 0 1 0 5)"     == NO_TOKENS ]]      || fail "NO_TOKENS must outrank the cache states"
# ...and REQ_ERRORS outranks NO_TOKENS in turn: a run that errored EXPLAINS its own
# zero, and reporting NO_TOKENS there sends the reader hunting a scrape bug that is
# not the cause. This is offload-matrix's original precedence, adopted verbatim so
# per-arm rows keep their meaning.
[[ "$(cap_status_classify 0 0 3 0 1 0)"     == REQ_ERRORS ]]     || fail "REQ_ERRORS must outrank NO_TOKENS"
[[ "$(cap_status_classify 0 0 3 1 0 5)"     == REQ_ERRORS ]]     || fail "REQ_ERRORS must outrank everything"
[[ "$(cap_divergence_pct 30 32)" == "6.2" ]] || fail "divergence arithmetic changed"
echo "  ✓ status enum precedence, derived-demand arithmetic, divergence"

# --- PP plausibility gate against the REAL reported samples (#817) -----------
# Every row below is a figure a human actually pasted into an issue as data.
pp_case() {   # $1=expect(plausible|suppress) $2=mean $3=cv $4=prompt_toks $5=source
  local out rc
  # `set -e` aborts on a failing command substitution in an assignment, and this
  # gate signals "suppress" with a non-zero exit BY DESIGN.
  out="$(cap_pp_plausible "$2" "$3" "$4")" && rc=0 || rc=$?
  if [[ "$1" == "plausible" ]]; then
    (( rc == 0 )) || fail "$5: mean=$2 CV=$3% prompt=$4 should PRINT, gate said: $out"
    [[ -z "$out" ]] || fail "$5: a plausible sample must print no reason, got: $out"
  else
    (( rc == 1 )) || fail "$5: mean=$2 CV=$3% prompt=$4 must be SUPPRESSED — it was printed as data"
    [[ -n "$out" ]] || fail "$5: a suppressed sample must say WHY (a number that vanishes silently is its own defect)"
  fi
}
pp_case suppress  2.00    55.9  15     "#769 — 65-char prompt"
pp_case suppress  6.88    19.7  15     "#822 [code] shape"
pp_case suppress  7.60    40.9  15     "#822 [narrative] shape"
pp_case suppress  6.07    49.5  10000  "#822 prefill-10k windowed — long prompt, absurd rate"
pp_case suppress  1127.30 171.9 90000  "#817 windowed-in-prefill — passes mean AND depth, CV is the only tell"
pp_case plausible 9968.67 14.0  90000  "#822 prefill-90k windowed — the one that IS a rate"
pp_case plausible 3950.40 0.0   9876   "PP fallback shape"
# ...and the CV condition must be load-bearing on its own, or the #817 case above
# would print: it clears both the depth and the rate floor.
[[ "$(CAP_PP_MAX_CV=1000 cap_pp_plausible 1127.30 171.9 90000; echo rc=$?)" == "rc=0" ]] \
  || fail "the CV condition is not what suppresses the windowed-in-prefill sample"
echo "  ✓ PP gate: every figure pasted as data in #769/#822 is suppressed, with a reason"

# --- BENCH_GPUS: every nvidia-smi read is limited to the selected cards --------
# The VRAM triplet is a SUM. Beside a TP=2 server on GPU 0/1, a one-card run on
# GPU 2 reported peak=68382 MiB while that card peaked at 23232 — the neighbours
# were measured too. Three fake cards, the third nearly empty, so any leak of a
# neighbour into the sum is a 20+ GiB error, not a rounding one.
gq() {   # $1=BENCH_GPUS  $2=command — runs one capture call against 3 fake cards
  PATH="$TMP/bin:$PATH" FAKE_NGPU=3 FAKE_VRAM_MIB=22000,22000,1000 BENCH_GPUS="$1" \
    bash -c "source '$LIB'; $2" 2>/dev/null
}
[[ "$(gq '' cap_vram_used)" == "45000" ]] || fail "BENCH_GPUS unset must still sum every card"
[[ "$(gq 2 cap_vram_used)" == "1000" ]] || fail "BENCH_GPUS=2 must sum GPU 2 only, got: $(gq 2 cap_vram_used)"
[[ "$(gq 0,2 cap_vram_used)" == "23000" ]] || fail "BENCH_GPUS=0,2 must sum those two cards"
[[ "$(gq GPU-fake00000002 cap_vram_used)" == "1000" ]] || fail "a GPU UUID must select like an index"
[[ "$(gq 2 cap_gpu_count)" == "1" ]] || fail "cap_gpu_count must count the selected cards"
# Labels keep the REAL index: BENCH_GPUS=2 is GPU2, not a renumbered GPU0.
[[ "$(gq 2 cap_vram_per_device)" == "GPU2 1000" ]] \
  || fail "per-device VRAM must carry the real index, got: $(gq 2 cap_vram_per_device)"
[[ "$(gq '' cap_vram_per_device | paste -sd' ' -)" == "GPU0 22000 GPU1 22000 GPU2 1000" ]] \
  || fail "per-device VRAM, unfiltered, must list every card by index"
{ _link="$(gq 2 cap_pcie_link)" && command grep -qx 'GPU2 gen=0/0 width=0/0' <<<"$_link"; } \
  || fail "PCIe link state must carry the real index under BENCH_GPUS"
_dm="$(gq 2 'f=$(mktemp); p=$(cap_dmon_start "$f"); sleep 1.5; kill $p; cat "$f"; rm -f "$f"')"
{ _dm_cards="$(awk '$2 !~ /^#/ && NF >= 10' <<<"$_dm" | awk '{print $2}' | sort -u | paste -sd, -)" \
  && command grep -qx 2 <<<"$_dm_cards"; } || fail "dmon must stream the selected card only, got: $_dm"
# A card that is not there, or a malformed list, must read as UNAVAILABLE. The
# real nvidia-smi prints "No devices were found" on stdout, which a plain sum
# turns into a fabricated 0.
gq 9 cap_vram_used >/dev/null && fail "BENCH_GPUS naming an absent card must fail, not print 0"
gq '2;x' cap_vram_used >/dev/null && fail "a malformed BENCH_GPUS must fail, not fall back to every card"
gq '2;x' cap_gpus_valid && fail "cap_gpus_valid must reject '2;x'"
echo "  ✓ BENCH_GPUS: sums, labels, dmon and link state follow the selection; absent/malformed = unavailable"

# --- BENCH_GPUS unset: the serving process's cards (#2081) -------------------------
# A slug on GPUs 0,1 of a four-card box was measured over all four, its VRAM summed
# with two idle neighbours. Unset, cap_init now narrows to the cards the server's
# process tree holds a compute context on, by nvidia-smi's compute apps. A real
# parent + child, with the context on the CHILD, so the tree walk is exercised.
bash -c 'sleep 600 & wait' & _gp=$!
# `|| true`: until the child exists pgrep finds nothing and exits 1, and under `set -e` +
# pipefail that ended the whole test with no message (GitHub's runner, 2026-12-02).
_gc=""; for _i in 1 2 3 4 5 6 7 8 9 10; do _gc="$(pgrep -P "$_gp" | head -1)" || true; [[ -n "$_gc" ]] && break; sleep 0.2; done
[[ -n "$_gc" ]] || fail "could not start the parent/child pair for the GPU-follow test"
gi() {   # $1=FAKE_APPS $2=SERVER_PID $3=BENCH_GPUS → "BENCH_GPUS|CAP_NGPU|vram|CAP_GPUS_SOURCE"
  PATH="$TMP/bin:$PATH" FAKE_NGPU=3 FAKE_VRAM_MIB=22000,22000,1000 FAKE_APPS="$1" \
    SERVER_PID="$2" CONTAINER=none BENCH_GPUS="$3" \
    bash -c "source '$LIB'; cap_init '$TMP'; echo \"\${BENCH_GPUS:-}|\$CAP_NGPU|\$(cap_vram_used)|\$CAP_GPUS_SOURCE\"" 2>/dev/null
}
_r="$(gi "$_gc:2" "$_gp" '')"
[[ "$_r" == "2|1|1000|the serving process's cards; BENCH_GPUS=all for every card" ]] \
  || fail "unset BENCH_GPUS must narrow to the card the server's child holds (GPU2), got: $_r"
_r="$(gi "$_gc:2" "$_gp" all)"
[[ "$_r" == "|3|45000|every card: BENCH_GPUS=all" ]] || fail "BENCH_GPUS=all must measure every card, got: $_r"
_r="$(gi "$_gc:2" "$_gp" 0)"
[[ "$_r" == "0|1|22000|" ]] || fail "an explicit BENCH_GPUS must win over the server's cards, got: $_r"
_r="$(gi "" "$_gp" '')"
[[ "$_r" == "|3|45000|" ]] || fail "no compute context found must fall back to every card, got: $_r"
_r="$(gi "999999:2" "$_gp" '')"
[[ "$_r" == "|3|45000|" ]] || fail "another process's context must not count as the server's, got: $_r"
_r="$(gi "$_gc:0,$_gc:1,$_gc:2" "$_gp" '')"
[[ "$_r" == "|3|45000|the serving process uses every card" ]] \
  || fail "a server on every card must keep every card and say so, got: $_r"
_r="$(gi "$_gc:2" none '')"
[[ "$_r" == "|3|45000|" ]] || fail "SERVER_PID=none must not look for the server's cards, got: $_r"
kill "$_gc" "$_gp" 2>/dev/null || true; wait "$_gp" 2>/dev/null || true   # a killed job exits 143
echo "  ✓ BENCH_GPUS unset follows the server's cards (child context, explicit wins, =all, none found, foreign pid, SERVER_PID=none)"

# ===========================================================================
# TIER 1b — end-to-end bench.sh against the fake server
# ===========================================================================
echo "  tier 1b: end-to-end bench runs (no GPU, no model)"

SRV_PID=""
SRV_LOG=""
# Extra environment for the FAKE SERVER (not for bench.sh) — run_bench forwards this
# array to start_server. Used where a scenario needs a knob the plain scenario name
# does not carry (a small window, an inflating tokenizer). Set it empty again after.
SRV_EXTRA_ENV=()
# ⚠ TWO hermeticity traps here, both of which produced a run that measured the
# RIG'S REAL SERVER instead of the fake:
#   1. NEVER call this through a command substitution — `$( )` is a subshell, so
#      SRV_PID would not propagate out.
#   2. NEVER trust `$!` for the server pid. The shebang plus the `env` prefix
#      re-execs, and the pid bash recorded can already be gone while the server
#      runs under another. The fixture writes its OWN pid to FAKE_PID_FILE.
# Either way, capture.sh with an empty/stale SERVER_PID falls back to
# `pgrep -x llama-server` and adopts a production server's argv and env.
start_server() {   # $1=scenario $2=port [extra env as VAR=VAL ...]
  local scen="$1" port="$2"; shift 2
  SRV_LOG="$TMP/server-$scen-$port.log"
  local pidfile="$TMP/server-$scen-$port.pid"
  rm -f "$pidfile"
  env FAKE_SCENARIO="$scen" FAKE_NGPU=2 FAKE_TOKENS=40 FAKE_PID_FILE="$pidfile" "$@" \
      GGML_CUDA_MOE_CACHE_RESERVE_MB=1536 GGML_CUDA_MOE_CACHE_ADMIT_AFTER=1/64 \
      GGML_CUDA_MOE_CACHE_MAX_BATCH=8 GGML_CUDA_MOE_CACHE_STATS=1000 \
      "$TMP/bin/fake-llama-server" -m "$TMP/model.gguf" \
        -ot 'blk.(1|3|5).ffn_.*_exps.weight=CPU' -t 24 -ub 2048 -ct q8_0 -ngl 99 -ts 1,1 \
        --moe-cache 8192 --host 127.0.0.1 --port "$port" > "$SRV_LOG" 2>&1 &
  local i
  for i in $(seq 1 40); do
    curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    sleep 0.25
  done
  curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 \
    || { sed -n '1,15p' "$SRV_LOG" >&2; fail "$scen: fake server never became ready on $port"; }
  SRV_PID="$(cat "$pidfile" 2>/dev/null || true)"
  [[ -n "$SRV_PID" && -r "/proc/$SRV_PID/cmdline" ]] \
    || fail "$scen: fake server did not report a readable pid — the run would not be hermetic"
  # #1137: proceed AS SOON AS the first stats sample exists -- do not sleep a
  # fixed duration. The marginal derivation differences two periodic samples, and
  # it needs the SECOND one to land INSIDE the bench window.
  #
  # Measured 2026-09-06: the fake server emits its first sample at ~0.9 s
  # (iters=9 on every scenario), and the interval is ~1 s. The old `sleep 2`
  # therefore did not "wait too little" -- it waited too MUCH: samples at ~0.9 s
  # and ~1.9 s both landed BEFORE the bench started at t=2, so the window had no
  # delta to difference and the derivation was skipped with
  # `win_miss=0 miss=0`. Waiting LESS is what fixes it: the bench starts right
  # after the first sample, and the next one lands inside the window.
  #
  # On this box the old form failed DETERMINISTICALLY (2/2 with win_miss=0), not
  # intermittently; the variation seen across sweeps was bench-duration
  # sensitivity, not randomness. The condition wait is 2/2 here and 5/5 including
  # under deliberate 6-way CPU load.
  local _s
  for _s in $(seq 1 200); do
    command grep -q '\[moe-cache\].*hits=' "$SRV_LOG" 2>/dev/null && break
    sleep 0.1
  done
  command grep -q '\[moe-cache\].*hits=' "$SRV_LOG" 2>/dev/null \
    || fail "$scen: fake server emitted no [moe-cache] hits= sample in 20s -- the
       marginal derivation would have no 'before' to difference against
       (GGML_CUDA_MOE_CACHE_STATS=1000 set?)"
}

run_bench() {   # $1=scenario $2=port $3=outfile [extra bench env ...]
  local scen="$1" port="$2" out="$3"; shift 3
  start_server "$scen" "$port" ${SRV_EXTRA_ENV[@]+"${SRV_EXTRA_ENV[@]}"}
  PATH="$TMP/bin:$PATH" PREFLIGHT_NO_AUTODETECT=1 CONTAINER=none \
    SERVER_LOG="$SRV_LOG" SERVER_PID="$SRV_PID" URL="http://127.0.0.1:$port" \
    MODEL=fake-model RUNS=2 WARMUPS=1 PREFILL_PROBE=0 \
    env "$@" timeout 300 bash "$BENCH" > "$out" 2>"${out}.err" && BENCH_RC=0 || BENCH_RC=$?
  kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""
  # The fingerprint must describe the server this run actually drove. If the pid
  # ever fails to reach capture.sh again, this catches it on the next run instead
  # of silently reporting a production config.
  # Skipped when the run deliberately disabled /proc inspection (SERVER_PID=none):
  # there is no pid to adopt, so there is nothing to get wrong.
  if ! command grep -q 'serving pid    : unknown' "$out" \
     && command grep -q 'moe-cache cfg' "$out" \
     && ! command grep -q 'moe_cache_cap=8192' "$out"; then
    command grep -m1 'moe-cache cfg' "$out" >&2
    fail "$scen: fingerprint did not describe the FAKE server — the run was not hermetic"
  fi
}

# --- 1. healthy: the always-on captures all fire ----------------------------
run_bench healthy "$((PORT_BASE))" "$TMP/healthy.out"
H="$TMP/healthy.out"
[[ "$BENCH_RC" == 0 ]] || fail "a healthy run must exit 0, got $BENCH_RC"
for want in \
  "CONFIG FINGERPRINT" "KV cache type  : q8_0" "CPU offload    : DETECTED" \
  "moe-cache cfg  : moe_cache_cap=8192" "RESERVE_MB=1536" "ADMIT_AFTER=1/64" \
  "SYSTEM RAM" "mem_total_gib=" "swap check" \
  "CAPTURE: PCIe" "CAPTURE: VRAM" "CAPTURE: EXPERT CACHE" "CAPTURE: INTEGRITY" \
  "serving argv   :" "served ctx     :"; do
  command grep -q "$want" "$H" || { sed -n '1,40p' "$H" >&2; fail "healthy run missing: $want"; }
done
command grep -q 'status: OK' "$H" || fail "healthy run should classify OK: $(command grep -A2 'CAPTURE: INTEGRITY' "$H")"
# per-device values must survive into the OUTPUT, not just detection (item 3d)
command grep -q 'CUDA0 marginal=' "$H" || fail "per-device marginal rate missing from output"
command grep -q 'CUDA1 marginal=' "$H" || fail "the CUDA0/CUDA1 split was averaged away — item 3d"
command grep -q 'CUDA0 pools=' "$H" || fail "per-device pool census missing from output"
# #1137: these are TWO different failures and used to produce one message. If the
# derivation was skipped, say which input was empty — do not report it as missing
# caveat TEXT, which points at formatting and hides the real cause.
if command grep -q 'derived host-RAM read demand: NOT DERIVED' "$H"; then
  fail "the RAM derivation was SKIPPED, so its caveat is legitimately absent: $(
        command grep -m1 'NOT DERIVED' "$H")"
fi
command grep -q 'DERIVED, NOT A PERF COUNTER' "$H" \
  || fail "the derived RAM figure must carry its 'not a counter' caveat"
command grep -q 'MARGINAL' "$H" || fail "the marginal-vs-cumulative caveat is missing"
echo "  ✓ healthy: fingerprint + RAM + PCIe + VRAM + per-device cache + OK status"

# --- 2. NO_TOKENS: the loud warn, and the engine-side cross-check ------------
run_bench no_tokens "$((PORT_BASE+1))" "$TMP/notok.out"
N="$TMP/notok.out"
command grep -q 'status: NO_TOKENS' "$N" \
  || { sed -n '/INTEGRITY/,$p' "$N" >&2; fail "a run that produced no tokens must classify NO_TOKENS"; }
command grep -q 'NO_TOKENS: the run measured' "$N" || fail "NO_TOKENS must warn LOUDLY, not just set a status"
command grep -q 'SCRAPE failure, not a' "$N" \
  || fail "the NO_TOKENS warning must name the failure class (scrape, not a slow model)"
command grep -q 'Do NOT quote any throughput number' "$N" || fail "NO_TOKENS must tell the reader not to quote the run"
echo "  ✓ no_tokens: NO_TOKENS status + loud warning naming the failure class"

# --- 3. engine-side cross-check divergence (item 1b) ------------------------
command grep -q 'CAPTURE: ENGINE-SIDE TIMINGS' "$H" || fail "engine-side timing section missing"
command grep -q 'cross-check: client-observed' "$H" \
  || fail "SERVER_LOG was set — the engine-side cross-check must run (item 4 + item 1b)"
command grep -qE 'divergence' "$H" || fail "divergence must be reported"
# the fake's engine-side rate is deliberately far from the client-observed one
command grep -q '⚠ WARN: >5% divergence' "$H" \
  || fail "a >5% client-vs-engine divergence must WARN: $(command grep -A2 'cross-check' "$H")"
echo "  ✓ engine-side scrape from SERVER_LOG + >5% divergence warning"

# --- 4. short EOS: n-usable per shape (item 2) ------------------------------
run_bench short_eos "$((PORT_BASE+2))" "$TMP/short.out"
S="$TMP/short.out"
command grep -q 'n-usable' "$S" || fail "n-usable must be reported per shape"
command grep -q 'EOSed well below max_tokens' "$S" \
  || fail "runs EOSing far below max_tokens must WARN — a 5-run shape silently becomes n=1"
command grep -q 'treat the CV as unreliable' "$S" || fail "the short-EOS warning must discredit the CV"
command grep -q '⚠ n-usable' "$S" || fail "n-usable belongs on the integrity panel too"
echo "  ✓ short_eos: n-usable per shape + warning that the CV is untrustworthy"

# --- 5. acceptance WITH fire rate (item 11a) --------------------------------
run_bench low_fire "$((PORT_BASE+3))" "$TMP/fire.out"
F="$TMP/fire.out"
command grep -q 'CAPTURE: DRAFT ACCEPTANCE' "$F" || fail "acceptance section missing"
command grep -qE 'mean=0\.99' "$F" || fail "high acceptance value not reported: $(command grep -A3 'DRAFT ACCEPT' "$F")"
command grep -q 'fire rate: fired on' "$F" \
  || fail "acceptance without a fire rate is a deception — both must be reported"
command grep -q 'acceptance WITHOUT a fire rate is a deception' "$F" \
  || fail "a drafter idle on most requests must WARN: $(command grep -A6 'DRAFT ACCEPT' "$F")"
# The fire rate is a fraction of requests, so it can never exceed 100%.
python3 - "$F" <<'PY' || fail "fire rate exceeded 100% — numerator and denominator come from different windows"
import re, sys
for ln in open(sys.argv[1], encoding="utf-8"):
    m = re.search(r"fire rate: fired on (\d+) of (\d+) requests .*?\(([\d.]+)%\)", ln)
    if m:
        assert float(m.group(3)) <= 100.0, ln
        assert int(m.group(1)) <= int(m.group(2)), ln
PY
echo "  ✓ low_fire: high acceptance + low fire rate BOTH reported, and warned about"

# --- 6. graceful degradation: none of the sources present -------------------
# docker-less, GPU-less, no server log, no readable pid. bench.sh must still run
# end to end and say exactly what it could not capture.
run_bench healthy "$((PORT_BASE+4))" "$TMP/degraded.out" \
  SERVER_LOG= SERVER_PID=none PATH="/usr/bin:/bin"
D="$TMP/degraded.out"
command grep -q 'CONFIG FINGERPRINT' "$D" || fail "degraded run did not complete its fingerprint section"
command grep -q 'CAPTURE: INTEGRITY' "$D" \
  || { tail -25 "$D" "$D.err" >&2; fail "degraded run did not reach the end — degradation is not graceful"; }
command grep -qE '^capture: .* unavailable \(.*\)$' "$D" \
  || fail "a missing source must produce a 'capture: <thing> unavailable (<why>)' line"
# ...and each missing thing exactly once, never in a loop.
python3 - "$D" <<'PY' || fail "a degradation notice was printed more than once"
import collections, re, sys
c = collections.Counter(
    re.match(r"capture: (.*?) unavailable", ln).group(1)
    for ln in open(sys.argv[1], encoding="utf-8") if ln.startswith("capture: "))
dupes = {k: v for k, v in c.items() if v > 1}
assert not dupes, dupes
PY
command grep -q 'no CPU offload detected' "$D" \
  || fail "with no argv and no log, the moe-cache capture must be SKIPPED with a reason"
echo "  ✓ degradation: run completes, one notice per missing source, cache capture skipped with a reason"

# --- 7. the historical output shape is untouched ----------------------------
# Two shipped tests parse bench.sh's BENCH_MOCK output. The capture layer is
# additive by contract; if the mock branch ever grows a capture line, they break.
for kind in vllm llamacpp; do
  out=$(PREFLIGHT_NO_AUTODETECT=1 CONTAINER=none ENGINE_KIND="$kind" BENCH_MOCK=1 bash "$BENCH" 2>/dev/null)
  command grep -q '^capture:' <<<"$out" && fail "BENCH_MOCK output ($kind) grew a capture line"
  command grep -q 'CAPTURE:' <<<"$out" && fail "BENCH_MOCK output ($kind) grew a capture section"
  command grep -qE '(NARRATIVE|PROMPT-PROCESSING)' <<<"$out" || fail "BENCH_MOCK output ($kind) lost its canonical block"
done
echo "  ✓ BENCH_MOCK output shape unchanged (test-submit-bench / test-measurement-record)"

# --- 8. CAPTURE=0 disables the whole layer ----------------------------------
run_bench healthy "$((PORT_BASE+5))" "$TMP/off.out" CAPTURE=0
command grep -q 'CAPTURE:' "$TMP/off.out" && fail "CAPTURE=0 must suppress the capture sections"
command grep -q 'summary \[narrative\]' "$TMP/off.out" || fail "CAPTURE=0 broke the normal bench output"
echo "  ✓ CAPTURE=0 leaves the pre-capture output shape exactly as it was"

# --- 9. ENDPOINT: chat is the historical default; completion is the new mode ---
run_bench healthy "$((PORT_BASE+6))" "$TMP/chat.out" ONLY=narr RUNS=1 WARMUPS=0
command grep -q 'mode=chat' "$TMP/chat.out" || fail "ENDPOINT must default to chat (the historical path)"
command grep -q 'endpoint=/v1/chat/completions' "$SRV_LOG" \
  || fail "the default run did not drive /v1/chat/completions"
run_bench healthy "$((PORT_BASE+7))" "$TMP/comp.out" ONLY=narr RUNS=1 WARMUPS=0 ENDPOINT=completion
command grep -q 'mode=completion' "$TMP/comp.out" || fail "ENDPOINT=completion not reflected in the fingerprint"
command grep -q 'endpoint=/v1/completions' "$SRV_LOG" \
  || fail "ENDPOINT=completion did not actually drive the raw completions endpoint"
command grep -q 'status: OK' "$TMP/comp.out" \
  || fail "raw completions must still count tokens (choices[0].text, not a delta)"
echo "  ✓ ENDPOINT: chat default preserved, completion drives the raw endpoint and still counts tokens"

# --- 10. haystacks sized by MEASURED tokens, not words (item 7) --------------
# The fake tokenizer emits 1.375 tok/word, so the old word-count sizing would
# overshoot a 2000-token target by ~37% — exactly the "40K that tokenized to 55K".
run_bench healthy "$((PORT_BASE+8))" "$TMP/ratio.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=1
python3 - "$TMP/ratio.out" <<'PY' || fail "prefill warm-up haystack is not sized by a measured token ratio"
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"warm-1\s+wall=.*?prompt_toks=\s*(\d+)", txt)
assert m, "no prefill warm-up line found:\n" + txt[-1500:]
got = int(m.group(1))
# within 10% of the 2000-token target; the word heuristic lands ~37% over
assert 1800 <= got <= 2200, f"warm-up haystack was {got} tokens for a 2000-token target"
PY
echo "  ✓ prefill warm-up lands on its token target (word-count sizing would overshoot ~37%)"

# --- 11. STREAM triad ceiling is opt-in, and reports how it was measured -----
command grep -q 'RAM BANDWIDTH CEILING' "$TMP/healthy.out" \
  && fail "the STREAM calibration must be OPT-IN (it is not free)"
run_bench healthy "$((PORT_BASE+9))" "$TMP/stream.out" ONLY=narr RUNS=1 WARMUPS=0 STREAM_CALIB=1
# Branch on the triad VALUE line, not the "RAM BANDWIDTH CEILING" header: the
# header is printed unconditionally when STREAM_CALIB=1 (bench.sh), so it cannot
# tell a produced ceiling from a numpy-absent degradation. The value line is
# printed only when a ceiling was actually measured.
if command grep -q 'triad ceiling  :' "$TMP/stream.out"; then
  command grep -qE 'triad ceiling  : [0-9.]+ GB/s  \([0-9]+ concurrent workers' "$TMP/stream.out" \
    || fail "the triad ceiling must state its worker count — a single-threaded number is not a host ceiling"
  echo "  ✓ STREAM_CALIB=1 reports a multi-worker sustained ceiling (and is off by default)"
else
  # numpy-less rigs are a supported configuration, not a failure.
  command grep -q 'capture: STREAM triad ceiling unavailable' "$TMP/stream.out" \
    || fail "STREAM_CALIB=1 produced neither a ceiling nor a degradation notice"
  echo "  ✓ STREAM_CALIB=1 degrades cleanly where numpy is absent (and is off by default)"
fi

# --- 12. canvas granularity: no divide-by-epsilon decode rate (#809) --------
# A block-diffusion model denoises a whole canvas in parallel and the endpoint
# emits ~one chunk per canvas, so TTFT == wall and the decode window is zero
# width. master divided by 1e-6 and printed 8- and 9-digit "throughputs"
# (decode_TPS=690000000.00, shape mean=2728143.37 CV=223.6% — #822, real).
#
# The realism bound below is the assertion that matters: NO decode figure
# anywhere in the output, per-run or aggregate, may exceed it.
REALISM_BOUND=100000

assert_no_absurd_decode() {   # $1=file $2=context
  python3 - "$1" "$2" "$REALISM_BOUND" <<'PY' || fail "an absurd decode figure was printed"
import re, sys
path, ctx, bound = sys.argv[1], sys.argv[2], float(sys.argv[3])
bad = []
for ln in open(path, encoding="utf-8"):
    for m in re.finditer(r"decode_TPS[= ]\s*(?:mean=\s*)?([0-9]+(?:\.[0-9]+)?)", ln):
        if float(m.group(1)) > bound:
            bad.append(ln.rstrip())
if bad:
    sys.exit(f"{ctx}: decode figure above the realism bound ({bound:.0f}):\n" + "\n".join(bad))
PY
}

run_bench canvas "$((PORT_BASE+10))" "$TMP/canvas.out" ONLY=narr
C="$TMP/canvas.out"
assert_no_absurd_decode "$C" "canvas run"
command grep -q 'decode_TPS=   n/a' "$C" \
  || { command grep -m2 'run-' "$C" >&2; fail "a zero-width decode window must print n/a, never a number"; }
command grep -q 'single-block emission' "$C" \
  || fail "the n/a must name WHY the window is unmeasurable"
command grep -q '⚠ CANVAS GRANULARITY' "$C" \
  || fail "an all-degenerate shape must be classified canvas-granularity (#809)"
command grep -q 'HEADLINE number is wall_TPS' "$C" \
  || fail "the canvas marker must name wall_TPS as the headline"
command grep -q 'DERIVED, NOT MEASURED' "$C" \
  || fail "with no measurable run the decode figure is derived and must say so"
command grep -q '⚠ decode-win : narrative' "$C" \
  || fail "the integrity panel must state the unmeasurable-window split"
# ...and the run must not be mistaken for a failed one. A canvas run's decode mean
# is DERIVED, so it is excluded from the engine cross-check — which used to leave
# the status enum with no TPS at all and classify a healthy run NO_TOKENS.
command grep -q 'status: NO_TOKENS' "$C" \
  && { command grep -A3 'CAPTURE: INTEGRITY' "$C" >&2; fail "a healthy canvas run must not classify NO_TOKENS"; }
# The record producer refuses to write a measured record without a parseable
# `decode_TPS mean=` line, so suppressing the column outright would break it.
command grep -qE '^\s+decode_TPS\s+mean=' "$C" \
  || fail "the decode_TPS summary line must stay parseable (measurement_record.py keys off it)"
echo "  ✓ canvas: n/a per run, derived+labelled aggregate, canvas marker, no absurd figure"

# --- 13. the #822 SHAPE: some runs degenerate, some measurable --------------
# Four plausible runs and one 690000000.00 is what produced mean=2728143.37.
# The degenerate run must be EXCLUDED from the statistic, and the exclusion said
# out loud — a quietly-dropped sample is its own defect.
run_bench canvas_mixed "$((PORT_BASE+11))" "$TMP/mixed.out" ONLY=narr
M="$TMP/mixed.out"
assert_no_absurd_decode "$M" "canvas_mixed run"
command grep -qE 'decode-window  unmeasurable on [0-9]+/[0-9]+ run\(s\)' "$M" \
  || fail "excluding a run from decode_TPS must be stated, not silent"
command grep -q 'decode_TPS above is over the' "$M" \
  || fail "the summary must say how many runs the decode statistic actually rests on"
python3 - "$M" <<'PY' || fail "the mixed shape did not produce a finite, interpretable decode CV"
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"^\s+decode_TPS\s+mean=\s*([\d.]+)\s+std=\s*([\d.]+)\s+CV=\s*([\d.]+)%", txt, re.M)
assert m, "no decode_TPS summary line"
mean, cv = float(m.group(1)), float(m.group(3))
# master on this same scenario: mean=81584.17 CV=140.7%
assert mean < 100000, f"decode mean {mean} is not interpretable"
assert cv < 100, f"decode CV {cv}% — the degenerate run is still in the sample"
PY
echo "  ✓ canvas_mixed: degenerate run excluded from the statistic, and the exclusion is stated"

# --- 14. AR models are untouched, and the guard is not overridable ----------
# The healthy (autoregressive) run must carry NONE of the canvas machinery.
for unwanted in 'decode_TPS=   n/a' 'CANVAS GRANULARITY' 'decode-win :' 'DERIVED, NOT MEASURED'; do
  command grep -qF "$unwanted" "$H" \
    && fail "an autoregressive run grew canvas output: $unwanted"
done
echo "  ✓ AR run carries none of the canvas machinery (output unchanged)"

# DECODE_GRANULARITY=canvas declares the class on a model whose runs look AR.
run_bench healthy "$((PORT_BASE+12))" "$TMP/declared.out" ONLY=narr RUNS=1 WARMUPS=0 \
  DECODE_GRANULARITY=canvas
command grep -q 'declared: DECODE_GRANULARITY=canvas' "$TMP/declared.out" \
  || fail "DECODE_GRANULARITY=canvas must declare the class without waiting for auto-detection"
# ...and declaring `token` must NOT buy back the divide-by-epsilon. The per-run
# guard is unconditional: there is no decode rate to print, whatever the label.
run_bench canvas "$((PORT_BASE+13))" "$TMP/forced.out" ONLY=narr RUNS=1 WARMUPS=0 \
  DECODE_GRANULARITY=token
assert_no_absurd_decode "$TMP/forced.out" "canvas run with DECODE_GRANULARITY=token"
command grep -q 'CANVAS GRANULARITY' "$TMP/forced.out" \
  && fail "DECODE_GRANULARITY=token must suppress the canvas classification"
echo "  ✓ DECODE_GRANULARITY declares the class, and cannot re-enable the epsilon divide"

# --- 15. PP scrape end-to-end: suppressed where meaningless (#817) ----------
# The canonical narrative prompt is ~11 tokens on this fixture. The engine's
# windowed prompt-throughput average over it is not a prefill rate and must not
# render as one — `PP tok/s mean=2.00 CV=55.9%` reached three community reports.
run_bench healthy "$((PORT_BASE+14))" "$TMP/pp.out" ONLY=narr RUNS=2 WARMUPS=1 \
  PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=2
P="$TMP/pp.out"
command grep -q 'PP tok/s       n/a (engine-log scrape suppressed:' "$P" \
  || { command grep -n 'PP tok/s' "$P" >&2; fail "the short-prompt PP scrape must be suppressed (#817)"; }
command grep -q 'a prompt this short cannot fill one' "$P" \
  || fail "the suppression must state WHY, not just vanish"
command grep -q 'client-side `prefill tok/s`' "$P" \
  || fail "the suppression must point at the number that IS trustworthy"
# The short-prompt shape must not print a numeric PP line at all.
python3 - "$P" <<'PY' || fail "a short-prompt shape still printed a numeric PP tok/s"
import re, sys
blocks = re.split(r"^=== summary \[([^\]]+)\] \(n=\d+\) ===$", open(sys.argv[1], encoding="utf-8").read(), flags=re.M)
for name, body in zip(blocks[1::2], blocks[2::2]):
    if name.startswith("prefill-"):
        continue
    bad = re.search(r"^\s+PP tok/s\s+mean=", body, re.M)
    assert not bad, f"shape [{name}] printed a numeric PP tok/s line: {bad.group(0)}"
PY
# ...while the DEEP probe, where the figure can be a rate, still prints — labelled.
command grep -q 'PP tok/s (engine log, windowed — indicative only) mean=' "$P" \
  || { command grep -n 'windowed' "$P" >&2; fail "a plausible windowed scrape must still print, labelled indicative"; }
echo "  ✓ PP scrape: suppressed with a reason on short prompts, printed+labelled at depth"

# --- 16. the CV condition fires at depth too (#817's second named case) -----
# min 13 / max 8044 across the sampled windows: passes the depth and rate floors,
# and is still not a rate.
# Exported, not passed through run_bench: this one configures the SERVER, which
# start_server launches from the ambient environment.
export FAKE_PP_JITTER=13,8044,13,8044
run_bench healthy "$((PORT_BASE+15))" "$TMP/ppcv.out" ONLY=narr RUNS=1 WARMUPS=1 \
  PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=2
unset FAKE_PP_JITTER
command grep -q 'PP tok/s (engine log, windowed) n/a (suppressed: scraped CV' "$TMP/ppcv.out" \
  || { command grep -n 'windowed' "$TMP/ppcv.out" >&2; fail "a CV>100% windowed sample must be suppressed at depth (#817)"; }
command grep -q 'is the client-side measurement for this depth' "$TMP/ppcv.out" \
  || fail "the depth suppression must point at the client-side prefill line"
echo "  ✓ windowed-in-prefill scrape suppressed on CV, pointing at the client-side number"

# --- 17. a PLAUSIBLE short-shape scrape keeps the parseable line shape -------
# measurement_record.py and rebench-report.py both key on `^\s+PP tok/s\s+mean=`.
# The `(engine log, windowed — indicative only)` label is appended as a SUFFIX so
# the number stays where the parsers look for it.
LONGP="$(python3 -c 'print("calibration filler sentence with stable token shape. " * 200)')"
run_bench healthy "$((PORT_BASE+16))" "$TMP/pplong.out" ONLY=narr RUNS=1 WARMUPS=1 \
  PREFILL_PROBE=0 "PROMPT_NARR=$LONGP"
python3 - "$TMP/pplong.out" <<'PY' || fail "a plausible PP line no longer matches the shipped parsers"
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"^\s+PP tok/s\s+mean=\s*([0-9.]+)\s+std=\s*([0-9.]+)\s+CV=\s*([0-9.]+)%", txt, re.M)
assert m, "no parseable PP tok/s line on a long-prompt shape:\n" + "\n".join(
    l for l in txt.splitlines() if "PP tok/s" in l)
assert "indicative only" in m.string[m.start():m.string.find("\n", m.start())], \
    "the plausible line must still carry its 'indicative only' qualifier"
PY
echo "  ✓ a plausible PP line keeps the shape measurement_record/rebench-report parse"

# --- 18. --quick is a PRESET over existing knobs, and nothing more (#832) ----
# Deliberately NOT run through run_bench: that helper exports RUNS/WARMUPS/
# PREFILL_PROBE itself, which the preset would (correctly) refuse to overwrite,
# so the test would prove nothing. This one sets only what hermeticity needs.
QUICK_EXPANSION='WARMUPS=1 RUNS=1 ONLY=narr PREFILL_PROBE=0 QUIET=1'
command grep -qF "QUICK_PRESET=($QUICK_EXPANSION)" "$BENCH" \
  || fail "the --quick preset array drifted from the documented expansion (#832)"
bash "$BENCH" --help > "$TMP/help.out" 2>&1 || fail "--help must exit 0"
command grep -qF "$QUICK_EXPANSION" "$TMP/help.out" \
  || fail "--help must print the exact knob set --quick expands to"
for want in "NOT CANONICAL" "NO CV" "comparable across boots" "BENCHMARKS.md row" \
            ">=2 BOOTS per arm"; do
  command grep -qF "$want" "$TMP/help.out" \
    || fail "--help is missing the guardrail text: $want"
done
echo "  ✓ --help documents --quick and every guardrail the issue asks for"

run_bench_bare() {   # $1=scenario $2=port $3=outfile $4=script args (may be "") [VAR=VAL ...]
  local scen="$1" port="$2" out="$3" argstr="$4"; shift 4
  local -a bargs=(); read -r -a bargs <<< "$argstr"
  start_server "$scen" "$port"
  PATH="$TMP/bin:$PATH" PREFLIGHT_NO_AUTODETECT=1 CONTAINER=none \
    SERVER_LOG="$SRV_LOG" SERVER_PID="$SRV_PID" \
    URL="http://127.0.0.1:$port" MODEL=fake-model \
    env "$@" timeout 300 bash "$BENCH" ${bargs[@]+"${bargs[@]}"} > "$out" 2>"${out}.err" || true
  kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""
}

run_bench_bare healthy "$((PORT_BASE+17))" "$TMP/quick.out" "--quick"
Q="$TMP/quick.out"
command grep -q '⚠ QUICK MODE — NOT CANONICAL' "$Q" || fail "--quick must print a non-canonical banner"
command grep -qF "preset applied : $QUICK_EXPANSION" "$Q" \
  || { command grep -n 'preset applied' "$Q" >&2; fail "--quick did not expand to exactly the documented knob set"; }
# ...and each knob must actually have taken effect, not merely been announced.
command grep -q '=== warmups (1) ===' "$Q"  || fail "--quick did not set WARMUPS=1"
command grep -q '=== measured (1) ===' "$Q" || fail "--quick did not set RUNS=1"
command grep -q 'summary \[narrative\]' "$Q" || fail "--quick lost the narrative shape"
command grep -q 'summary \[code\]' "$Q"      && fail "--quick did not set ONLY=narr"
command grep -q 'PREFILL-' "$Q"              && fail "--quick did not set PREFILL_PROBE=0"
command grep -qE '^  (run|warm)-[0-9]+ ' "$Q" && fail "--quick did not set QUIET=1 (per-run lines printed)"
# The banner must survive a tail: a reader who scrolls to the summary and copies
# it never sees the opening one.
{ _q_tail="$(tail -8 "$Q")" && command grep -q 'QUICK MODE' <<<"$_q_tail"; } \
  || fail "the non-canonical warning must be repeated at the END of the run"
echo "  ✓ --quick expands to exactly the documented set, and every knob took effect"

# --- 19. --quick guardrails: no card, explicit env wins, QUICK=1 parity -----
if out="$(CARD=snapshot bash "$BENCH" --quick 2>&1)"; then
  fail "CARD under --quick must be refused (a card from n=1 data has a zero noise band)"
fi
command grep -q 'incompatible' <<<"$out" || fail "the CARD refusal must say why: $out"
command grep -q 'noise band' <<<"$out" \
  || fail "the CARD refusal must name the degenerate-noise-band reason"
# An explicitly-set knob wins over the preset AND is reported — silently
# overriding what the operator typed makes the run a third protocol.
run_bench_bare healthy "$((PORT_BASE+18))" "$TMP/quickov.out" "--quick" RUNS=3
command grep -q 'your env kept  : RUNS=3 (preset wanted 1)' "$TMP/quickov.out" \
  || { command grep -n 'preset\|env kept' "$TMP/quickov.out" >&2; fail "an explicit knob must win over the preset and be REPORTED"; }
command grep -q '=== measured (3) ===' "$TMP/quickov.out" || fail "the explicit RUNS=3 did not take effect"
# QUICK=1 must be the same thing as --quick (the issue offers both spellings).
run_bench_bare healthy "$((PORT_BASE+19))" "$TMP/quickenv.out" "" QUICK=1
command grep -qF "preset applied : $QUICK_EXPANSION" "$TMP/quickenv.out" \
  || fail "QUICK=1 must behave exactly like --quick"
# Unknown arguments are rejected rather than silently ignored.
bash "$BENCH" --not-a-flag >/dev/null 2>&1 && fail "an unknown argument must be rejected"
echo "  ✓ --quick guardrails: card refused, explicit env wins + reported, QUICK=1 parity"

# --- 20. --quick is additive: a default run carries none of it --------------
for unwanted in 'QUICK MODE' 'preset applied'; do
  command grep -qF "$unwanted" "$H" && fail "a default run grew --quick output: $unwanted"
done
out=$(PREFLIGHT_NO_AUTODETECT=1 CONTAINER=none BENCH_MOCK=1 bash "$BENCH" --quick 2>/dev/null)
command grep -q 'QUICK MODE' <<<"$out" \
  && fail "BENCH_MOCK output must stay byte-identical even under --quick (two shipped tests parse it)"
echo "  ✓ --quick is additive: default runs and BENCH_MOCK output are untouched"

# --- 21. interconnect: all three layers land in the artifact (#805) ---------
# report.sh has reported the three-layer P2P state since #789; bench.sh did not,
# so every BENCHMARKS Rig cell's field 4 (resolved custom-AR state) was
# hand-transcribed from a different run and went stale silently.
#
# The healthy run above is CONTAINER=none against a host-mode fake llama-server
# — i.e. exactly the degradation case the issue calls out: there is no engine
# all-reduce to report, and saying "off" would read as a misconfiguration.
command grep -q '=== Interconnect (three layers) ===' "$H" \
  || { command grep -n 'GPU state' "$H" >&2; fail "the bench artifact must self-document its interconnect state (#805)"; }
for layer in 'layer 1  driver P2P grant :' 'layer 2  NCCL use         :' 'layer 3  engine custom-AR :'; do
  command grep -qF "$layer" "$H" || fail "interconnect block is missing '$layer' — all THREE layers are the point"
done
# Layer 3 must degrade cleanly in host-mode / llama.cpp, per the issue's spec.
# ⚠️ This assertion is only meaningful if the run actually reached the MULTI-GPU
# branch. It previously passed while taking the single-card path: the fixture's
# fake-nvidia-smi had no `-L` arm, so p2p_gpu_count saw 0 GPUs — and the OLD
# p2p_gpu_count returned the two-line string "0\n0", making `[[ "0\n0" -lt 2 ]]`
# a SHELL SYNTAX ERROR, so the single-card `if` went false and execution fell
# through to the llama.cpp branch by accident (exposed by club-3090#1279).
# Assert the precondition first, or a green here means nothing.
if command grep -q 'single-card run' "$H"; then
  fail "interconnect block took the SINGLE-CARD path — the custom-AR assertion below would pass vacuously. Check the fixture's nvidia-smi -L arm."
fi
command grep -qE 'layer 3  engine custom-AR : .*custom-AR n/a' "$H" \
  || { command grep -F 'layer 3' "$H" >&2; fail "a host-mode/llama.cpp run must read 'custom-AR n/a', never 'off' (there is no AR kernel to disable)"; }
# ...and layers 1-2 must still report on that same run — degrading layer 3 must
# not take the whole block down with it.
command grep -qE 'layer 1  driver P2P grant : (GRANTED|REFUSED|NVLink|n/a)' "$H" \
  || fail "layer 1 must still report in host mode"
# The block is a FOOTER fact, not a measurement: BENCH_MOCK output is parsed by
# two shipped tests and must stay byte-identical.
out=$(PREFLIGHT_NO_AUTODETECT=1 CONTAINER=none BENCH_MOCK=1 bash "$BENCH" 2>/dev/null)
command grep -q 'Interconnect' <<<"$out" \
  && fail "BENCH_MOCK output must not grow the interconnect block (test-submit-bench parses it)"
# A CAPTURE=0 run keeps it too — the block is not part of the capture layer, and
# a harness that turned capture off still wants to know what it ran under.
run_bench healthy "$((PORT_BASE+20))" "$TMP/icap0.out" CAPTURE=0
command grep -q '=== Interconnect (three layers) ===' "$TMP/icap0.out" \
  || fail "CAPTURE=0 must keep the interconnect block (it is a footer fact, not a capture)"
echo "  ✓ interconnect: three layers reported, layer 3 degrades to n/a in host mode, BENCH_MOCK untouched"

# --- BENCH_GPUS end to end: the report names the selection and reads one card ---
run_bench healthy "$((PORT_BASE+21))" "$TMP/gsel.out" BENCH_GPUS=1 FAKE_VRAM_MIB=20000,500
G="$TMP/gsel.out"
command grep -q 'GPUs measured  : 1 (1 card(s); BENCH_GPUS)' "$G" \
  || fail "the fingerprint must name the BENCH_GPUS selection"
command grep -q 'idle=500 MiB  peak=500 MiB  post=500 MiB' "$G" \
  || fail "the VRAM triplet must read GPU 1 only: $(command grep -m1 'idle=' "$G")"
command grep -q 'GPU1 500 MiB (post-run)' "$G" || fail "per-device VRAM must list GPU1"
command grep -q 'GPU0 20000 MiB (post-run)' "$G" && fail "GPU0 must not be measured under BENCH_GPUS=1"
run_bench healthy "$((PORT_BASE+22))" "$TMP/gbad.out" BENCH_GPUS=7
command grep -q "BENCH_GPUS='7' selects no GPU" "$TMP/gbad.out.err" \
  || fail "BENCH_GPUS naming an absent card must stop the run with a Fix: hint"
command grep -q 'NARRATIVE' "$TMP/gbad.out" && fail "a bad BENCH_GPUS must stop before measuring"
echo "  ✓ BENCH_GPUS end to end: fingerprint names it, VRAM reads the selected card, a bad one stops the run"

# --- 22. a non-llama.cpp offload never reaches the [moe-cache] parser (#1700) ----
# The log below HAS [moe-cache] pool lines (the healthy fake server's own), so if
# the gate opened on any offload, the census would be printed. The control run adds
# a llama.cpp offload line to the same log and must print it: that proves the lines
# parse, so their absence in the first run is the gate, not a bad fixture.
command grep -v -E 'CUDA_Host +model buffer|CPU +model buffer size' "$TMP/server-healthy-$PORT_BASE.log" > "$TMP/vllm-moe.log"
command grep -q '\[moe-cache\] CUDA[0-9] pool' "$TMP/vllm-moe.log" || fail "fixture: the healthy server log has no pool lines"
printf '%s\n' 'INFO 10-15 12:00:01 [uva.py:59] Total CPU offloaded parameters: 29.6' >> "$TMP/vllm-moe.log"
run_bench healthy "$((PORT_BASE+23))" "$TMP/vllmoff.out" SERVER_LOG="$TMP/vllm-moe.log" SERVER_PID=none
V="$TMP/vllmoff.out"
command grep -q 'CPU offload    : DETECTED via boot log (vLLM CPU offload 29.6 GiB)' "$V" \
  || fail "vLLM's offload line must reach the fingerprint: $(command grep -m1 'CPU offload' "$V")"
command grep -q 'not captured: experts are in host RAM (boot log (vLLM CPU offload 29.6 GiB))' "$V" \
  || fail "a non-llama.cpp offload must say why the moe-cache capture is empty"
command grep -q 'pool census (per device' "$V" && fail "a vLLM offload must not parse llama.cpp's [moe-cache] lines"
{ cat "$TMP/vllm-moe.log"; echo 'llm_load_tensors:   CUDA_Host model buffer size = 52011.25 MiB'; } > "$TMP/llama-moe.log"
run_bench healthy "$((PORT_BASE+24))" "$TMP/llamaoff.out" SERVER_LOG="$TMP/llama-moe.log" SERVER_PID=none
command grep -q 'pool census (per device' "$TMP/llamaoff.out" \
  || fail "control: a llama.cpp offload on the same log must parse the census (else the fixture proves nothing)"
echo "  ✓ a vLLM offload is reported but kept out of the moe-cache parser; the llama.cpp control still parses"

# --- 23. a host-run Project Maya's drafts are read from SERVER_LOG (D#1572) -------
# Maya's /metrics carries no draft counts; they are one line per request in its engine
# log. On a host run (CONTAINER=none) the draft snapshot read only a container, so a
# drafter keeping 100 of 107 printed "no MTP drafts offered ... off or not working".
# Ports +23 / +24 again: each run_bench above has killed and reaped its server.
run_bench maya "$((PORT_BASE+23))" "$TMP/maya-log.out" ENGINE_KIND=strata
M="$TMP/maya-log.out"
command grep -q 'Strata /metrics, every request in the capture window' "$M" \
  || fail "maya: the Strata /metrics capture did not run: $(tail -3 "$M")"
command grep -qE '^  drafts accepted [0-9]+ of [0-9]+ \(93\.5%\)' "$M" \
  || fail "maya with SERVER_LOG: the log's drafts must be read, got: $(command grep -m1 -iE 'drafts' "$M")"
command grep -q 'no drafts offered\|no MTP drafts offered' "$M" \
  && fail "maya with SERVER_LOG: a drafter keeping 100 of 107 must not be reported off"
# No container and no log: there is nothing to count, which is not "no drafts"
run_bench maya "$((PORT_BASE+24))" "$TMP/maya-nolog.out" ENGINE_KIND=strata SERVER_LOG= SERVER_PID=none
M="$TMP/maya-nolog.out"
command grep -q '^  drafts: not read. Project Maya counts them only in its engine log' "$M" \
  || fail "maya without SERVER_LOG: must say the drafts were not read, got: $(command grep -m1 -iE 'drafts' "$M")"
command grep -q 'no drafts offered\|no MTP drafts offered' "$M" \
  && fail "maya without SERVER_LOG: an unread drafter must not be reported off"
echo "  ✓ a host-run Project Maya's drafts come from SERVER_LOG; without it they are 'not read', not 'off'"

# --- 24. a server that refuses ignore_eos: forced runs drop it, said once (2026-11-14) ---
# Project Maya's MiniMax engine answers any request carrying ignore_eos with HTTP 400
# and serves min_tokens alone. bench.sh forces every measured prefill-depth run
# (DEPTH_DECODE_TOKENS=128), so each one failed with a bare "HTTP Error 400: Bad
# Request" and the depth table came back empty. Ports +23 / +24 again (see case 23).
run_bench no_ignore_eos "$((PORT_BASE+23))" "$TMP/noeos.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=2
E="$TMP/noeos.out"
command grep -qE 'run-[0-9]+ +FAIL' "$E" \
  && fail "no_ignore_eos: a forced run still failed: $(command grep -m1 -E 'run-[0-9]+ +FAIL' "$E")"
command grep -q '^=== summary \[prefill-2k\] (n=2) ===' "$E" \
  || fail "no_ignore_eos: both measured depth runs must be measured: $(command grep -A3 'PREFILL-2K' "$E")"
command grep -q 'the server refused ignore_eos (HTTP 400: ignore_eos: this engine does not apply token biases' "$E" \
  || fail "no_ignore_eos: the refusal must be reported in the server's own words"
[[ "$(command grep -c 'the server refused ignore_eos (HTTP 400' "$E")" == 1 ]] \
  || fail "no_ignore_eos: the refusal must be said once, not per run"
[[ "$(command grep -c '\[fake\] refused: ignore_eos' "$SRV_LOG")" == 1 ]] \
  || fail "no_ignore_eos: after one refusal ignore_eos must not be sent again ($(command grep -c 'refused: ignore_eos' "$SRV_LOG") refusals)"
command grep -q 'forcing ignore_eos=False min_tokens=128' "$SRV_LOG" \
  || fail "no_ignore_eos: the forced runs must keep min_tokens when ignore_eos goes"
command grep -q 'depth  n/a (the answers ended after 40 of the 128 tokens forced; the server refused ignore_eos, and min_tokens alone did not hold the runs open' "$E" \
  || fail "no_ignore_eos: an empty decode-at-depth leg must say why: $(command grep -m1 'decode tok/s @' "$E")"
# Positive control, case 10's healthy server: it takes ignore_eos, so the forcing is
# unchanged there and nothing is reported refused.
command grep -q 'forcing ignore_eos=True min_tokens=128' "$TMP/server-healthy-$((PORT_BASE+8)).log" \
  || fail "control: a server that accepts ignore_eos must still be sent it"
command grep -q 'refused ignore_eos' "$TMP/ratio.out" && fail "control: nothing was refused on the healthy server"
command grep -q "depth  n/a (the answers ended after 40 of the 128 tokens forced; the server doesn't honour ignore_eos / min_tokens)" "$TMP/ratio.out" \
  || fail "control: a short forced run on a server that accepted ignore_eos must say so, without blaming a refusal: $(command grep -m1 'decode tok/s @' "$TMP/ratio.out")"
# A 400 that does not name ignore_eos is not retried, and the run's failure carries
# the server's reason instead of the bare status line.
export FAKE_400_MSG="unsupported request field"
run_bench no_ignore_eos "$((PORT_BASE+24))" "$TMP/noeos-other.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=2
unset FAKE_400_MSG
O="$TMP/noeos-other.out"
command grep -qE 'run-1 +FAIL: HTTP 400: unsupported request field' "$O" \
  || fail "another 400: the run's failure must carry the server's reason: $(command grep -m1 -E 'run-1 ' "$O")"
command grep -q 'refused ignore_eos' "$O" && fail "another 400: must not be read as an ignore_eos refusal"
[[ "$(command grep -c '\[fake\] refused: ignore_eos' "$SRV_LOG")" == 2 ]] \
  || fail "another 400: each forced run is sent once, not retried ($(command grep -c 'refused: ignore_eos' "$SRV_LOG") requests)"
echo "  ✓ a server that refuses ignore_eos: forced runs keep min_tokens, said once; other 400s show their reason"

# --- 24b. decode at depth needs the forced count, not "2+ tokens over 0.25 s" (2026-11-27) ---
# Strata takes ignore_eos and min_tokens and still ends at the depth prompt's one-word
# reply (~4 tokens); after a 90K prefill those 4 tokens took 0.34 s, so the old gate
# printed "decode tok/s @ 90k depth mean= 12.03" from them. A run now counts only at
# 90% of the forced tokens; the first short one switches the remaining depth runs to a
# long-answer prompt, labelled "prompted, not forced". Ports +23 / +24 again.
export FAKE_TOKEN_DELAY=0.004      # 128 forced tokens = 0.5 s: past the 0.25 s window floor
run_bench honours_force "$((PORT_BASE+23))" "$TMP/force-ok.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=2
F="$TMP/force-ok.out"
command grep -qE '^  decode tok/s @ 2k depth mean= +[0-9.]+' "$F" \
  || fail "honours_force: a server that runs to the forced count must give a decode-at-depth reading: $(command grep -m1 'decode tok/s @' "$F")"
command grep -qE 'prompted, not forced|ended after [0-9]+ of the' "$F" \
  && fail "honours_force: nothing may be read as short or prompted on a server that honours the forcing"
command grep -q '\[fake\] long-answer prompt' "$SRV_LOG" \
  && fail "honours_force: a server that honours the forcing must get the unchanged depth prompt"
run_bench ignores_force "$((PORT_BASE+24))" "$TMP/force-ignored.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=3
unset FAKE_TOKEN_DELAY
G="$TMP/force-ignored.out"
[[ "$(command grep -c "ended after 4 of the 128 tokens forced: the server doesn't honour ignore_eos / min_tokens" "$G")" == 1 ]] \
  || fail "ignores_force: the first short run must be reported once: $(command grep -m2 'ended after' "$G")"
command grep -qE '^  decode tok/s @ 2k depth mean= +[0-9.]+' "$G" \
  || fail "ignores_force: the prompted runs must give a reading: $(command grep -m1 'decode tok/s @' "$G")"
command grep -q '(prompted, not forced: 2 run(s) asked for a long answer' "$G" \
  || fail "ignores_force: the reading must be labelled prompted, with its run count"
[[ "$(command grep -c '\[fake\] long-answer prompt' "$SRV_LOG")" == 2 ]] \
  || fail "ignores_force: exactly the two runs after the short one ask for a long answer ($(command grep -c 'long-answer prompt' "$SRV_LOG"))"
command grep -q '^=== summary \[prefill-2k\] (n=3) ===' "$G" \
  || fail "ignores_force: every run still counts for prefill: $(command grep -m1 'summary \[prefill-2k\]' "$G")"
echo "  ✓ decode at depth: counted only at the forced length; a short run switches the rest to a labelled prompted reading"

# --- 24. an engine's error is a failed request, never a short or skipped run ------
# Project Maya v1.1.65 (#827) ends an answer the engine faulted on with a choices-less
# `data: {"error": ...}` chunk; vLLM and llama.cpp report mid-stream errors the same
# way. bench.sh used to skip that chunk, so a cut-off answer scored as a short normal
# run. And the prefill calibrator read any reason containing the digits 400 as
# "exceeds the served context", so a 422 that named a position skipped silently.
run_bench stream_error "$((PORT_BASE+25))" "$TMP/serr.out" ONLY=narr RUNS=2 WARMUPS=0
X="$TMP/serr.out"
[[ "$BENCH_RC" == 91 ]] || fail "stream_error: failed measured prompts must exit 91, got $BENCH_RC"
command grep -q '^✗ measured prompts that failed: narrative 2$' "$X" \
  || fail "stream_error: the failed prompts must be named at the end: $(command grep '✗' "$X")"
command grep -qE 'run-1 +FAIL: the server ended the stream with an error: server_error: the engine stopped this answer' "$X" \
  || fail "stream_error: the error chunk must fail the run with the server's reason: $(command grep -m1 -E 'run-1 ' "$X")"
command grep -q 'status: REQ_ERRORS' "$X" \
  || fail "stream_error: runs that ended on an error must classify REQ_ERRORS: $(command grep -m1 'status:' "$X")"
run_bench engine_422 "$((PORT_BASE+26))" "$TMP/e422.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=1
Y="$TMP/e422.out"
# A depth whose every run failed used to go missing from the summary, with exit 0 and "status: OK".
[[ "$BENCH_RC" == 91 ]] || fail "engine_422: a depth that only failed must exit 91, got $BENCH_RC"
command grep -q 'summary \[prefill-2k\] (n=0)' "$Y" && command grep -q 'no numbers: 1 of 1 run(s) failed' "$Y" \
  || fail "engine_422: the summary must say the depth has no numbers: $(command grep 'summary \[' "$Y")"
command grep -qE '✗ measured prompts that failed:.*prefill-2k 1' "$Y" \
  || fail "engine_422: the failed depth must be named at the end: $(command grep '✗' "$Y")"
command grep -q 'status: REQ_ERRORS' "$Y" \
  || fail "engine_422: a failed prefill prompt must classify REQ_ERRORS: $(command grep -m1 'status:' "$Y")"
command grep -qE 'warm-1 +FAIL: HTTP 422: the engine stopped at position 14003' "$Y" \
  || fail "engine_422: the prefill warm-up must FAIL with the reason: $(command grep -m1 -E 'warm-1 |SKIP:' "$Y")"
command grep -q 'exceeds the served context' "$Y" \
  && fail "engine_422: a 422 whose reason contains 400 is not a context overflow"
# Positive control: llama.cpp's own over-context 400 names none of the context
# phrases, so the status alone must still make it a SKIP.
run_bench ctx_400 "$((PORT_BASE+27))" "$TMP/ctx400.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=1
command grep -q 'SKIP: 2000 tokens exceeds the served context (HTTP 400: the request exceeds the available context size' "$TMP/ctx400.out" \
  || fail "control: an over-context 400 must still SKIP: $(command grep -m1 -E 'warm-1 |SKIP:' "$TMP/ctx400.out")"
command grep -q 'prefill-2k' <<<"$(command grep '✗' "$TMP/ctx400.out")" \
  && fail "control: a depth that doesn't fit the context is a skip, not a failed prompt"
# That stub refuses the short prompt too. Here only the depth is too long, and the server
# publishes no window to clamp to: nothing failed, so the exit code stays 0. Ports +34.
SRV_EXTRA_ENV=(NO_PROPS=1 FAKE_OVERFLOW_TOKS=1500)
run_bench healthy "$((PORT_BASE+34))" "$TMP/deep400.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=2000 PREFILL_RUNS=1
SRV_EXTRA_ENV=()
command grep -q 'SKIP: 2000 tokens exceeds the served context' "$TMP/deep400.out" \
  || fail "deep400: a depth the server refuses must SKIP: $(command grep -m1 -E 'warm-1 |SKIP:|FAIL:' "$TMP/deep400.out")"
[[ "$BENCH_RC" == 0 ]] || fail "deep400: a depth that doesn't fit the context must still exit 0, got $BENCH_RC: $(command grep '✗' "$TMP/deep400.out")"
# and the healthy run (case 1) carries no failed request
command grep -qE 'FAIL: ' "$H" && fail "control: the healthy run must have no failed request"
echo "  ✓ an engine's error fails the run (stream chunk → REQ_ERRORS; a 422 is not 'exceeds context'); over-context 400 still skips"

# --- 25. reasoning streamed before the answer starts the TTFT clock (2026-11-21) ---
# vLLM >= 0.34 streams reasoning as `delta.reasoning`. bench.sh started TTFT on
# `content` / `reasoning_content` only, so on a model that reasons first the whole
# reasoning phase was charged to prefill: Inkling-2-Mini on vLLM read 2-8 s TTFT on
# a 27-token prompt and decode_TPS 170-2,029. The fake streams 20 reasoning chunks
# 20 ms apart (~0.4 s) before any content: TTFT must sit near the first chunk.
run_bench reasoning_first "$((PORT_BASE+28))" "$TMP/rfirst.out" ONLY=narr RUNS=2 WARMUPS=0
R="$TMP/rfirst.out"
rf_max="$(command grep -m1 -E '^  TTFT +mean=' "$R" | sed -nE 's/.*max=([0-9]+)ms.*/\1/p')"
[[ "$rf_max" =~ ^[0-9]+$ ]] || fail "reasoning_first: no TTFT summary line: $(command grep -m1 -E 'run-1 |TTFT' "$R")"
(( rf_max < 200 )) \
  || fail "reasoning_first: TTFT must start at the first \`delta.reasoning\` chunk (~20 ms), got max=${rf_max}ms — it waited for the answer"
echo "  ✓ reasoning streamed in vLLM's \`reasoning\` field starts the TTFT clock (max ${rf_max} ms)"

# --- 26. the prefill calibrator may not push its request past the served window (#2168) ---
# The warm-up doubles as the token calibrator: it scales every measured run by ONE
# sample's tokens-per-word. Where the engine counts under 1 token per request word the
# sample INFLATES the request, and on a 2-card Inkling boot that lost a 90K depth to a
# bare `run-1 FAIL` — the harness's own request had left the 92 128 window it fitted.
# This case builds the shape offline: a small /props window, a tokenizer that counts
# 0.9 tok/word, and a server that refuses anything over 4 200 prompt tokens. The warm-up
# is capped at (4100 - 16 - 16) x 0.95 = 3 864 TOKENS — one unit, not two: prefill_prompt()
# takes a token target, so dividing the cap by token_ratio() here capped it twice (#2168
# review, point 1). Calibration must then name the request the warm-up actually sent
# (3 864), not the depth's target (point 2). The measured budget (4100 - 128 - 16) x 0.95
# = 3 758 tokens bites at 4 000. Two depths ride the same server: 4 000 must be clamped
# and still produce its summary; 2 000 fits the window and must be sent unchanged — the
# control against a clamp that bites everywhere. Ports +29.
SRV_EXTRA_ENV=(FAKE_CTX=4100 FAKE_TOK_PER_WORD=0.9 FAKE_OVERFLOW_TOKS=4200)
run_bench healthy "$((PORT_BASE+29))" "$TMP/clamp.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=4000,2000 PREFILL_RUNS=2
SRV_EXTRA_ENV=()
C="$TMP/clamp.out"
command grep -q 'served ctx     : 4100' "$C" \
  || fail "clamp: bench.sh never bound the served context from /props — the clamp cannot engage: $(command grep -m1 'served ctx' "$C")"
command grep -qE '\[calibrated: [0-9]+ tok at request=3864 → measured runs request 39[0-9][0-9]\]' "$C" \
  || fail "clamp: the warm-up must be capped to 3 864 tokens (one unit) and the calibration must name the request it sent: $(command grep -m1 'calibrated' "$C")"
command grep -qE '\[clamped: 39[0-9][0-9] → 37[0-9][0-9] request tokens — served ctx 4100' "$C" \
  || fail "clamp: the ceiling did not bite — the request would leave the window: $(command grep -m1 -E 'clamped|calibrated' "$C")"
command grep -qE '^  run-2 +wall=' "$C" \
  || fail "clamp: the clamped depth did not land both measured runs: $(command grep -A4 '=== measured' "$C" | tail -4)"
command grep -q 'overflow' "$SRV_LOG" \
  && fail "clamp: a request crossed the server's ceiling despite the clamp ($(command grep -m1 'overflow' "$SRV_LOG"))"
command grep -qE '^=== summary \[prefill-4k\] \(n=2\) ===  \(clamped to [0-9]+ tokens\)' "$C" \
  || fail "clamp: the summary line must carry the mark so a card reader sees the depth was moved: $(command grep -m1 '=== summary \[prefill-4k\]' "$C")"
command grep -q 'request clamped to' "$C" \
  || fail "clamp: the summary must say what was actually sent, not only label itself"
command grep -qE 'FAIL: |SKIP:' "$C" \
  && fail "clamp: a clamped depth must not read as a failure or a skip: $(command grep -m1 -E 'FAIL: |SKIP:' "$C")"
command grep -qE '^  prefill tok/s +mean=' "$C" \
  || fail "clamp: the leg produced no reading: $(command grep -A3 '=== summary \[prefill-4k\]' "$C")"
# the control: the depth the window can hold keeps its own summary, unmarked
command grep -q '^=== summary \[prefill-2k\]' "$C" \
  || fail "clamp control: the 2k depth must still get its summary: $(command grep -m1 '=== summary' "$C")"
ctl="$(command grep -A6 '=== summary \[prefill-2k\]' "$C")"
command grep -q 'clamp' <<<"$ctl" \
  && fail "clamp control: a request inside the window must be sent and reported unchanged"
echo "  ✓ the calibrator is clamped to the served window, marked on the summary, and silent when the depth fits"

# --- 27. the WARM-UP's own ceiling, on a window the depth cannot fit (#2168 review) ---
# Case 26 leaves the warm-up uncapped in the old arithmetic (min(4000, 3864/0.9) = 4000),
# so its warm-up change had no test. Here the window is 3 000: the warm-up alone would
# leave it under the old code (sent at 3 999 tokens against a 3 000 ceiling), and under
# the double-divided cap too (3 864/0.9 = 4 293 → min(4 000, 4 293) = 4 000; on a 0.9
# tokenizer the 3 130 tokens the first cut produced still overflowed). With the cap in
# tokens the warm-up is sent at (3000 - 16 - 16) x 0.95 = 2 819, counts ~2 819, and the
# depth survives to be calibrated and clamped to (3000 - 128 - 16) x 0.95 = 2 713.
# The assertions are the review's three: no overflow in the server's log, the calibration
# naming the request it sent, and both measured runs landing with the summary marked.
# Ports +30.
SRV_EXTRA_ENV=(FAKE_CTX=3000 FAKE_TOK_PER_WORD=0.9 FAKE_OVERFLOW_TOKS=3000)
run_bench healthy "$((PORT_BASE+30))" "$TMP/warmcap.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=4000 PREFILL_RUNS=2
SRV_EXTRA_ENV=()
W="$TMP/warmcap.out"
command grep -q 'served ctx     : 3000' "$W" \
  || fail "warmcap: bench.sh never bound the 3 000-token window: $(command grep -m1 'served ctx' "$W")"
command grep -q 'overflow' "$SRV_LOG" \
  && fail "warmcap: the warm-up left the window the cap exists to keep it inside ($(command grep -m1 'overflow' "$SRV_LOG"))"
command grep -qE '\[calibrated: [0-9]+ tok at request=2819 → measured runs request 39[0-9][0-9]\]' "$W" \
  || fail "warmcap: the warm-up must be sent at 2 819 tokens and the calibration must name that request: $(command grep -m1 -E 'calibrated|warm-1 ' "$W")"
command grep -qE '\[clamped: 39[0-9][0-9] → 27[0-9][0-9] request tokens — served ctx 3000' "$W" \
  || fail "warmcap: the measured request must be clamped to the 2 713-token budget: $(command grep -m1 -E 'clamped|calibrated' "$W")"
command grep -qE '^  run-2 +wall=' "$W" \
  || fail "warmcap: both measured runs must land after a capped warm-up: $(command grep -A4 '=== measured' "$W" | tail -4)"
command grep -qE '^=== summary \[prefill-4k\] \(n=2\) ===  \(clamped to [0-9]+ tokens\)' "$W" \
  || fail "warmcap: the summary must carry the clamp mark: $(command grep -m1 '=== summary \[prefill-4k\]' "$W")"
command grep -qE 'FAIL: |SKIP:' "$W" \
  && fail "warmcap: neither run may read as a failure or a skip: $(command grep -m1 -E 'FAIL: |SKIP:' "$W")"
echo "  ✓ the warm-up is capped in tokens, so a depth the window cannot hold still lands (clamped) instead of dying uncalibrated"

# --- 28. no /props: the window binds from /v1/models and the clamp still engages (#2239) ---
# The maintainer's case: vLLM and SGLang publish the window only through /v1/models (or
# SGLang's server info), so a /props-only read failed open and a 4 000-token depth could
# be sent at a 3 000-token server. Same window as case 27, so the arithmetic is the same
# — only the source of the bound changes, and the card has to say which source answered.
# Ports +31.
SRV_EXTRA_ENV=(NO_PROPS=1 MAX_MODEL_LEN=3000 FAKE_TOK_PER_WORD=0.9 FAKE_OVERFLOW_TOKS=3000)
run_bench healthy "$((PORT_BASE+31))" "$TMP/noprops.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=4000,2000 PREFILL_RUNS=2
SRV_EXTRA_ENV=()
N="$TMP/noprops.out"
command grep -q 'served ctx     : 3000' "$N" \
  || fail "noprops: bench.sh did not bind the window from /v1/models when /props is absent: $(command grep -m1 'served ctx' "$N")"
command grep -q 'served ctx src : models' "$N" \
  || fail "noprops: the card must name the source that answered, or a reader cannot tell which window the bench believed"
command grep -q 'overflow' "$SRV_LOG" \
  && fail "noprops: a request crossed the window the /v1/models bound exists to keep it inside ($(command grep -m1 'overflow' "$SRV_LOG"))"
command grep -qE '^=== summary \[prefill-4k\] \(n=2\) ===  \(clamped to [0-9]+ tokens\)' "$N" \
  || fail "noprops: the summary must carry the clamp mark: $(command grep -m1 '=== summary \[prefill-4k\]' "$N")"
ctl="$(command grep -A6 '=== summary \[prefill-2k\]' "$N")"
command grep -q 'clamp' <<<"$ctl" \
  && fail "noprops control: a depth inside the window must be sent and reported unchanged"
command grep -qE 'FAIL: |SKIP:' "$N" \
  && fail "noprops: neither depth may read as a failure or a skip: $(command grep -m1 -E 'FAIL: |SKIP:' "$N")"
echo "  ✓ with no /props the clamp binds from /v1/models, the card names the source, and a depth that fits is untouched"

# --- 29. two sources, two answers: /props wins and the other is printed (#2239) ---
# A llama.cpp-shaped /props saying 4 100 beside a /v1/models saying 1 048 576 is the
# QEngine shape (props() answers the window it can hold; max_model_len is the configured
# maximum). The bench must use the smaller — that is the one the server refuses at — and
# must print the other, so a card is never read as if the two agreed.
# Ports +32.
SRV_EXTRA_ENV=(FAKE_CTX=4100 MAX_MODEL_LEN=1048576 FAKE_TOK_PER_WORD=0.9 FAKE_OVERFLOW_TOKS=4200)
run_bench healthy "$((PORT_BASE+32))" "$TMP/disagree.out" \
  ONLY=narr RUNS=1 WARMUPS=0 PREFILL_PROBE=1 PREFILL_DEPTHS=4000 PREFILL_RUNS=2
SRV_EXTRA_ENV=()
D="$TMP/disagree.out"
command grep -q 'served ctx     : 4100' "$D" \
  || fail "disagree: /props must win — it is the window the server will refuse past: $(command grep -m1 'served ctx' "$D")"
command grep -q 'served ctx note: sources disagree' "$D" \
  || fail "disagree: the second answer must be printed, not dropped: $(command grep -m1 'served ctx' "$D")"
command grep -q 'models=1048576' "$D" \
  || fail "disagree: the note must name the source and its value: $(command grep -m1 'served ctx note' "$D")"
command grep -q 'served ctx src' "$D" \
  && fail "disagree: /props is the default source and must not print an extra 'src' line"
command grep -q 'overflow' "$SRV_LOG" \
  && fail "disagree: the clamp used the wrong window ($(command grep -m1 'overflow' "$SRV_LOG"))"
echo "  ✓ with two answers the smaller (/props) binds, both are printed, and no request leaves the window"

# --- 30. no source answers: no line, not a zero (#2282 review 2) ---
# NO_PROPS with no MAX_MODEL_LEN is the one shape where every HTTP rung of the ladder
# is silent. The ladder then reports value 0 / source "none"; `SERVED_CTX=0` is harmless
# for the clamp (it reads 0 as none), but the CARD must not print "served ctx : 0" —
# that sentence says the server serves zero tokens, and master printed nothing here.
# Ports +33.
SRV_EXTRA_ENV=(NO_PROPS=1)
run_bench healthy "$((PORT_BASE+33))" "$TMP/nosource.out" ONLY=narr RUNS=1 WARMUPS=0
SRV_EXTRA_ENV=()
Z="$TMP/nosource.out"
command grep -q 'served ctx' "$Z" \
  && fail "nosource: with no ladder source answering the card must print NO served-ctx line: $(command grep -m1 'served ctx' "$Z")"
echo "  ✓ with no source answering, the card stays silent instead of asserting a zero-token server"

echo "test-bench-capture: ok"
