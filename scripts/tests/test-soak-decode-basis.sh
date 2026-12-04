#!/usr/bin/env bash
# c3-test-tier: unit
# test-soak-decode-basis — canvas-granularity decode reporting (#809, soak half).
#
# decode TPS = completion_tokens / (wall - ttft) assumes autoregressive
# streaming. Canvas-granularity (block-diffusion) models denoise a whole canvas
# in parallel and emit ~one chunk per canvas, so a short response arrives whole,
# ttft == wall, and the window is zero-width. soak printed decode_tps=0.0 on 20
# of 25 turns in #809 — a wrong number replaced by a misleading one, with the
# zeros then dropped from the summary's percentiles so the run silently
# described only the multi-canvas subset.
#
# Contract asserted here:
#   1. canvas turns report a wall-derived figure, LABELLED, never a bare 0.0
#   2. the summary states the measured/derived split and keeps the two series
#      apart (wall TPS includes prefill; it is not a decode rate)
#   3. genuine silent-empty (completion_tokens == 0) still reports 0.0 and still
#      counts toward the silent-empty verdict — the discriminator must not regress
#   4. a fast AUTOREGRESSIVE rig with a narrow-but-real window (#849: 82 ms on
#      dual NVFP4 5090s) is NOT reclassified as canvas
#   5. SOAK_DECODE_GRANULARITY=autoregressive restores the pre-fix behaviour
#
# ⚠️ Two expectations here were SUPERSEDED by #1267 / #1268, deliberately:
#   - a narrow-but-real window no longer prints `decode_tps=0.0`. That zero was
#     byte-identical to a genuine silent-empty turn, so it now renders as
#     `decode_tps=n/a` plus the window width. The byte-identity-with-master leg
#     therefore covers the `ok` shape only; `narrow` asserts the new contract.
#   - a run with unmeasurable turns now DOES emit a "Decode-window basis:" line.
#     It used to appear only when a canvas turn existed, which left an
#     autoregressive run's p50 describing an unstated subset of its turns.
# What has NOT changed, and is still asserted below: canvas turns stay
# wall-derived and labelled, the two series stay apart, and the silent-empty
# discriminator still keys on completion_tokens.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) for every python3 this script runs.
# Repo sources are full of unicode (— × → ⚠), and without this a rig on a real
# non-UTF-8 locale (de_DE.iso88591 and friends) decodes reads, stdout AND argv
# with the locale codec, which crashes the launcher/emit paths (#779). Python
# already auto-enables UTF-8 mode for the C/POSIX locale, so this covers the
# case it does NOT: a genuine non-UTF-8, non-C locale. Exported, so child
# processes and nested scripts inherit it. Guarded by test-locale-utf8.sh.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# shellcheck source=fixtures/soak-harness/soak-env.sh
source "${ROOT_DIR}/scripts/tests/fixtures/soak-harness/soak-env.sh"

fail() { echo "FAIL: $1" >&2; exit 1; }
assert_contains() { [[ "$1" == *"$2"* ]] || { echo "FAIL: missing '$2' in:" >&2; echo "$1" >&2; exit 1; }; }
assert_not_contains() { [[ "$1" != *"$2"* ]] || { echo "FAIL: must NOT contain '$2':" >&2; echo "$1" >&2; exit 1; }; }

soak_env_init
trap soak_env_cleanup EXIT

PLAN_DIR="${SOAK_ENV_DIR}/plans"
mkdir -p "$PLAN_DIR"
export SOAK_SESSIONS=2
export SOAK_TURNS=5

# ── 1. canvas granularity: derived + labelled, never a bare 0.0 ──────────────
cat > "${PLAN_DIR}/canvas" <<'PLAN'
canvas:31900
PLAN

soak_stub_start "${PLAN_DIR}/canvas"
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-canvas"
soak_stub_stop
canvas_out="$SOAK_OUT"
canvas_summary="$(cat "${SOAK_ENV_DIR}/run-canvas/summary.md")"

assert_contains "$canvas_out" "canvas-granularity generation detected"
assert_contains "$canvas_out" "(wall-derived, canvas)"
assert_not_contains "$canvas_out" "decode_tps=0.0 "
assert_contains "$canvas_summary" "Decode-window basis:"
assert_contains "$canvas_summary" "wall-derived (canvas) turns | 10 / 10"
assert_contains "$canvas_summary" "p50 wall-derived TPS (canvas)"
assert_contains "$canvas_summary" "INCLUDES prefill and is not a decode rate"
assert_contains "$canvas_out" "p50_wall_tps_canvas"
# The derived series must NOT be folded into the decode percentiles.
assert_contains "$canvas_summary" "| p50 decode TPS | 0.00 |"
# ...and the CSV must carry the basis so a consumer can tell them apart.
assert_contains "$(head -1 "${SOAK_ENV_DIR}/run-canvas/turn-log.csv")" "decode_basis"
assert_contains "$(tail -1 "${SOAK_ENV_DIR}/run-canvas/turn-log.csv")" ",wall"
# A canvas run with no errors is still a PASS.
[[ "$SOAK_RC" -eq 0 ]] || fail "clean canvas run should exit 0, got $SOAK_RC"

# ── 2. escape hatch: forcing autoregressive disables the canvas derivation ───
# Pre-#1267 this asserted a bare `decode_tps=0.0`. The canvas apparatus is still
# off — that is what this leg exists to prove — but the turns it produces are
# `unmeasurable`, and an unmeasurable turn must no longer wear a silent-empty
# turn's rendering.
soak_stub_start "${PLAN_DIR}/canvas"
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-canvas-forced" SOAK_DECODE_GRANULARITY=autoregressive
soak_stub_stop
forced_summary="$(cat "${SOAK_ENV_DIR}/run-canvas-forced/summary.md")"
assert_contains "$SOAK_OUT" "decode_tps=n/a"
assert_contains "$SOAK_OUT" "no decode figure"
assert_not_contains "$SOAK_OUT" "decode_tps=0.0"
assert_not_contains "$SOAK_OUT" "(wall-derived, canvas)"
assert_contains "$(tr -d '\r' < "${SOAK_ENV_DIR}/run-canvas-forced/turn-log.csv" | tail -1)" ",unmeasurable"
# The basis line is now emitted for an unmeasurable run too (#1267) — but it
# must describe them as unmeasurable, never as canvas.
assert_contains "$forced_summary" "Decode-window basis:"
assert_contains "$forced_summary" "unmeasurable"
assert_not_contains "$forced_summary" "wall-derived"

# ── 3. silent-empty must not regress ────────────────────────────────────────
# HTTP 200, >=1s, completion_tokens == 0. Not canvas — nothing was produced —
# so it stays 0.0 AND still counts toward the silent-empty verdict.
cat > "${PLAN_DIR}/silent-empty" <<'PLAN'
empty:31900
PLAN

soak_stub_start "${PLAN_DIR}/silent-empty"
SOAK_SESSIONS=1 SOAK_TURNS=2 soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-empty"
soak_stub_stop
empty_summary="$(cat "${SOAK_ENV_DIR}/run-empty/summary.md")"
assert_contains "$SOAK_OUT" "decode_tps=0.0 "
assert_not_contains "$SOAK_OUT" "(wall-derived, canvas)"
assert_contains "$empty_summary" "Silent-empty turns (HTTP 200 + 0 completion tokens): 2 / 2"
assert_contains "$empty_summary" "returned HTTP 200 with empty completion"
assert_contains "$(tail -1 "${SOAK_ENV_DIR}/run-empty/turn-log.csv")" ",empty"
assert_not_contains "$empty_summary" "Decode-window basis:"
[[ "$SOAK_RC" -ne 0 ]] || fail "100% silent-empty must not exit 0"

# ── 4. stickiness: a canvas turn latches, so later narrow turns derive too ───
cat > "${PLAN_DIR}/mixed" <<'PLAN'
canvas:31900
narrow:31900
narrow:31900
PLAN

soak_stub_start "${PLAN_DIR}/mixed"
SOAK_SESSIONS=1 SOAK_TURNS=3 soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-mixed"
soak_stub_stop
assert_not_contains "$SOAK_OUT" "decode_tps=0.0 "
# NB: csv.writer emits CRLF row terminators, so strip the CR before comparing.
mixed_basis="$(tr -d '\r' < "${SOAK_ENV_DIR}/run-mixed/turn-log.csv" | cut -d, -f10 | tail -n +2 | paste -sd, -)"
[[ "$mixed_basis" == "wall,wall,wall" ]] || fail "expected the canvas classification to latch, got: '$mixed_basis'"

# ── 4b. whole replies (#1897): an AR engine that sends a tool call whole ────
# QEngine streams role, ONE tool_calls chunk, finish. The window to the finish
# chunk is ~0, so master read every such turn as a block-diffusion canvas: a
# wall-derived "decode" figure (mostly prefill), the engine counter discarded,
# and the whole run latched to canvas.
cat > "${PLAN_DIR}/whole" <<'PLAN'
whole:31900
PLAN

# (a) no engine counter: no figure, labelled, never wall-derived, no latch.
soak_stub_start "${PLAN_DIR}/whole"
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-whole"
soak_stub_stop
whole_summary="$(cat "${SOAK_ENV_DIR}/run-whole/summary.md")"
assert_not_contains "$SOAK_OUT" "canvas"
assert_not_contains "$whole_summary" "canvas"
assert_not_contains "$SOAK_OUT" "decode_tps=0.0 "
assert_contains "$SOAK_OUT" "decode_tps=n/a"
assert_contains "$SOAK_OUT" "the reply arrived whole in one output chunk"
assert_contains "$SOAK_OUT" "whole_replies        10 / 10"
assert_contains "$whole_summary" "10 no decode figure (reply arrived whole in one output chunk, no engine counter) of 10 turn(s)"
assert_contains "$whole_summary" "10 of 10 turn(s) arrived whole"
assert_contains "$whole_summary" "TTFT is the time to the whole reply, decode included"
whole_basis="$(tr -d '\r' < "${SOAK_ENV_DIR}/run-whole/turn-log.csv" | cut -d, -f10,12 | tail -n +2 | sort -u | paste -sd' ' -)"
[[ "$whole_basis" == "whole,1" ]] || fail "expected every whole reply as basis 'whole' with whole_reply=1, got: '$whole_basis'"
[[ "$SOAK_RC" -eq 0 ]] || fail "a clean whole-reply run should exit 0, got $SOAK_RC"

# (b) an engine counter answers: the figure is the engine's own decode rate.
soak_stub_start "${PLAN_DIR}/whole" STUB_TPOT_TPS=123.456
soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-whole-counter"
soak_stub_stop
whole_counter_summary="$(cat "${SOAK_ENV_DIR}/run-whole-counter/summary.md")"
assert_not_contains "$SOAK_OUT" "canvas"
assert_contains "$SOAK_OUT" "decode_tps=123.456"
assert_contains "$SOAK_OUT" "engine-reported: /metrics time_per_output_token_seconds; the reply arrived whole, so its TTFT includes its decode"
assert_contains "$whole_counter_summary" "| p50 decode TPS | 123.46 |"
assert_contains "$whole_counter_summary" "10 of 10 turn(s) arrived whole: "
assert_contains "$whole_counter_summary" "10 of them carry the engine's own decode counter"
assert_contains "$(tr -d '\r' < "${SOAK_ENV_DIR}/run-whole-counter/turn-log.csv" | tail -1)" ",engine,prom-tpot,1"

# (c) a whole reply must not latch the run to canvas: later narrow turns stay
# autoregressive (compare 4. above, where a real canvas turn does latch).
cat > "${PLAN_DIR}/whole-then-narrow" <<'PLAN'
whole:31900
narrow:31900
narrow:31900
PLAN
soak_stub_start "${PLAN_DIR}/whole-then-narrow"
SOAK_SESSIONS=1 SOAK_TURNS=3 soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-whole-narrow"
soak_stub_stop
assert_not_contains "$SOAK_OUT" "canvas"
wn_basis="$(tr -d '\r' < "${SOAK_ENV_DIR}/run-whole-narrow/turn-log.csv" | cut -d, -f10 | tail -n +2 | paste -sd, -)"
[[ "$wn_basis" == "whole,unmeasurable,unmeasurable" ]] || fail "a whole reply must not latch canvas, got: '$wn_basis'"

# ── 5. autoregressive regression guard — byte-identical to origin/master ────
# The leg that matters most. Two plans: a normal stream (measurable window) and
# the #849 fast-burst shape (82 ms window — sub-threshold but NOT zero). Both
# must behave exactly as they do on master, per-turn stream included.

# A base run that could not start leaves no summary.md. Without this the gate
# dies on `cat:` and the reader has no idea the BASE TREE was the problem.
require_base_summary() {
  local d="$1"
  if [[ ! -f "$d/summary.md" ]]; then
    echo "FAIL: the BASELINE soak run produced no summary.md in $d." >&2
    echo "      The base tree could not run — almost always a dependency that" >&2
    echo "      origin/master's soak-test.sh sources but this gate does not extract." >&2
    exit 1
  fi
  cat "$d/summary.md"
}
BASE_TREE="${SOAK_ENV_DIR}/base-tree"
mkdir -p "${BASE_TREE}/scripts/lib"
have_base=1
# ⚠️ THIS LIST MUST COVER EVERY FILE THE BASE soak-test.sh RESOLVES RELATIVE TO
# ITSELF (BASH_SOURCE), not just the entrypoints. soak-test.sh sources
# lib/club-containers.sh; while that was missing, the base tree was unrunnable,
# the base run produced no summary.md, and this gate died on a bare
# `cat: .../summary.md: No such file or directory` that named neither the cause
# nor the fix. The have_base guard below did not catch it because it only tests
# whether `git show` succeeded — which it did, for the two files it knew about.
# #1883 made soak-test.sh source lib/engine-auth.sh (and through it engine-kind.sh, listen-scope.sh)
# and soak-helper.py import lib/engine_http.py. A per-file list missed them and both soak gates went
# red on master, so the whole of origin/master's scripts/lib comes along now (git archive).
if ! git archive origin/master scripts/lib 2>/dev/null | tar -x -C "${BASE_TREE}" 2>/dev/null; then
  echo "SKIP: origin/master:scripts/lib not available — cannot run the byte-identity leg" >&2
  have_base=0
fi
# preflight.sh too: the base soak-test.sh sources it when present (its thinking-control
# detection), so without it the base run took a path the new run did not.
for f in soak-test.sh soak-helper.py preflight.sh; do
  if ! git show "origin/master:scripts/${f}" > "${BASE_TREE}/scripts/${f}" 2>/dev/null; then
    echo "SKIP: origin/master:scripts/${f} not available — cannot run the byte-identity leg" >&2
    have_base=0
    break
  fi
done

# Coverage check: re-derive the BASE script's own relative dependencies and
# assert we extracted them. This is what makes the next added `source` fail
# LOUDLY here instead of silently three steps later at a missing summary.md.
if [[ "$have_base" == "1" ]]; then
  while IFS= read -r dep; do
    [[ -z "$dep" || -f "${BASE_TREE}/scripts/${dep}" ]] && continue
    # ⚠️ FAIL, not SKIP. "origin/master unavailable" is an ENVIRONMENT condition and
    # skipping is honest. An incomplete extraction list is OUR BUG, fixable in-repo —
    # skipping it would silently retire the byte-identity leg while the gate stayed
    # green, which is the exact failure this whole guard exists to prevent.
    echo "FAIL: base tree INCOMPLETE — origin/master's soak-test.sh sources scripts/${dep}," >&2
    echo "      which this gate does not extract. Add it to the extraction list above." >&2
    exit 1
  done < <({ command grep -oE 'pwd\)/[A-Za-z0-9_./-]+' "${BASE_TREE}/scripts/soak-test.sh" 2>/dev/null | sed 's|pwd)/||'
             command grep -oE '\$\{(REPO_ROOT|ROOT_DIR)\}/scripts/[A-Za-z0-9_./-]+' "${BASE_TREE}/scripts/soak-test.sh" 2>/dev/null \
               | sed -E 's#^\$\{(REPO_ROOT|ROOT_DIR)\}/scripts/##'; } | sort -u)
fi

normalise() {
  # The per-turn provenance label and the decode-rate-source banner are new in
  # #1267/#1268 and have no counterpart on master. They are dropped here so this
  # leg keeps asserting what it was written to assert: that no FIGURE drifted.
  # Their presence is asserted in test-soak-decode-source.sh.
  sed -E \
    -e '/decode-rate source:/d' \
    -e 's/ \((client-timed|engine-reported)[^)]*\)$//' \
    -e 's#run-ar-(new|base)-[a-z]+#<RUNDIR>#g' \
    -e 's#http://127\.0\.0\.1:[0-9]+#<ENDPOINT>#g' \
    -e 's/[0-9]+\.[0-9]+/<NUM>/g' \
    -e 's/wall=[0-9]+ms/wall=<NUM>ms/g' \
    -e 's/ttft=[0-9]+ms/ttft=<NUM>ms/g' \
    -e 's/\| [0-9]+ ms \|/| <NUM> ms |/g' \
    -e 's/(p[0-9]+_ttft_ms +)[0-9]+/\1<NUM>/g' \
    -e 's/[0-9]+ turn\(s\) exceeded/<NUM> turn(s) exceeded/g'
}

# assert_same <label> <baseline-text> <new-text> — equal once measured
# durations and the run directory are normalised away.
assert_same() {
  local label="$1" d
  d="$(diff <(printf '%s\n' "$2" | normalise) <(printf '%s\n' "$3" | normalise) || true)"
  [[ -z "$d" ]] || {
    echo "FAIL: autoregressive ${label} drifted from origin/master:" >&2
    echo "$d" >&2
    exit 1
  }
}

if [[ "$have_base" == "1" ]]; then
  chmod +x "${BASE_TREE}/scripts/soak-test.sh"
  for shape in ok narrow; do
    printf '%s:31900\n' "$shape" > "${PLAN_DIR}/ar-${shape}"

    soak_stub_start "${PLAN_DIR}/ar-${shape}"
    soak_run "$ROOT_DIR" "${SOAK_ENV_DIR}/run-ar-new-${shape}"
    soak_stub_stop
    new_out="$SOAK_OUT"
    new_summary="$(cat "${SOAK_ENV_DIR}/run-ar-new-${shape}/summary.md")"

    soak_stub_start "${PLAN_DIR}/ar-${shape}"
    soak_run "$BASE_TREE" "${SOAK_ENV_DIR}/run-ar-base-${shape}"
    soak_stub_stop
    base_out="$SOAK_OUT"
    base_summary="$(require_base_summary "${SOAK_ENV_DIR}/run-ar-base-${shape}")"

    # No canvas apparatus may appear on an autoregressive run.
    assert_not_contains "$new_out" "canvas"
    assert_not_contains "$new_summary" "canvas"
    if [[ "$shape" == "narrow" ]]; then
      # Prove this leg is actually exercising the #849 fast-burst path rather
      # than quietly landing in the measurable branch: the window is under the
      # 100 ms floor, so it must record the 'unmeasurable' basis — NOT be
      # reclassified as canvas. Its RENDERING is #1267's, not master's, so the
      # byte-identity comparison below deliberately does not cover this shape.
      assert_contains "$new_out" "decode_tps=n/a"
      assert_not_contains "$new_out" "decode_tps=0.0"
      assert_contains "$(tr -d '\r' < "${SOAK_ENV_DIR}/run-ar-new-${shape}/turn-log.csv" | tail -1)" ",unmeasurable"
      # NB: no base-vs-new comparison here on purpose, in either direction. An
      # assertion that master still PRINTS the defect would pass today and fail
      # the moment this lands on master — a test that dies of its own success.
    else
      assert_contains "$(tr -d '\r' < "${SOAK_ENV_DIR}/run-ar-new-${shape}/turn-log.csv" | tail -1)" ",decode"
      assert_same "${shape} summary" "$base_summary" "$new_summary"
      assert_same "${shape} stdout"  "$base_out"     "$new_out"
    fi
  done
fi

echo "PASS: test-soak-decode-basis"
