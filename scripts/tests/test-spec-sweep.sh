#!/usr/bin/env bash
# c3-test-tier: unit
# test-spec-sweep — offline guards for scripts/spec-sweep.sh (the draft-depth
# n-sweep tool). The live sweep needs a running server; these check only what
# can be verified without one: syntax, the SWEEP_N refusal, engine resolution
# from the registry, the vLLM-needs-SLUG refusal, and that SWEEP_DRY plans
# arms WITHOUT booting or measuring.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SWEEP="$ROOT_DIR/scripts/spec-sweep.sh"
fail() { echo "FAIL: $1" >&2; exit 1; }

# --- hermetic docker layer -----------------------------------------------------
# Cases 4 and 5 run spec-sweep.sh for real in SWEEP_DRY mode and assert on stdout.
# A stdout assertion cannot see a boot that happens in an exit trap or after the
# last printed line — which is exactly how the sibling tool (concurrency-probe.sh)
# booted a 20 GB model under a GREEN guard sweep on 2026-09-08. spec-sweep.sh is
# currently safe (its dry path `exit 0`s before the traps are installed), but
# nothing proved that, and nothing stopped a future edit from regressing it.
#
# Stub `docker` on PATH: the tool and switch.sh still run for real, but cannot
# touch the estate, and any boot attempt is RECORDED so we assert on the side
# effect rather than the output.
SHIMDIR="$(mktemp -d)"
trap 'rm -rf "$SHIMDIR"' EXIT
COMPOSE_UP_LOG="$SHIMDIR/compose-up.log"
: > "$COMPOSE_UP_LOG"
cat > "$SHIMDIR/docker" <<SHIM
#!/usr/bin/env bash
_c=0
for a in "\$@"; do
  [ "\$a" = "compose" ] && _c=1
  if [ "\$_c" = 1 ] && [ "\$a" = "up" ]; then echo "\$*" >> "$COMPOSE_UP_LOG"; exit 0; fi
done
exit 0
SHIM
chmod +x "$SHIMDIR/docker"
export PATH="$SHIMDIR:$PATH"

# Negative control: without this, a clean COMPOSE_UP_LOG proves nothing.
docker compose -f /dev/null up -d >/dev/null 2>&1 || true
[[ -s "$COMPOSE_UP_LOG" ]] || fail "docker stub does not record 'compose up' — the boot assertion would be vacuous"
: > "$COMPOSE_UP_LOG"
echo "  ✓ docker stubbed (estate-safe) + stub self-test"

# 1. syntax
bash -n "$SWEEP" || fail "bash -n: syntax error"
echo "  ✓ syntax"

# 2. SWEEP_N is mandatory (exit 2)
set +e
out="$(bash "$SWEEP" 2>&1)"; rc=$?
set -e
[[ "$rc" == "2" ]] || fail "no SWEEP_N should exit 2, got $rc"
grep -q "SWEEP_N is required" <<<"$out" || fail "SWEEP_N-required message missing"
echo "  ✓ refuses without SWEEP_N (exit 2)"

# 3. unknown slug refused (exit 2)
set +e
out="$(SWEEP_N="0 2" SLUG=vllm/definitely-not-real bash "$SWEEP" 2>&1)"; rc=$?
set -e
[[ "$rc" == "2" ]] || fail "unknown SLUG should exit 2, got $rc"
grep -q "unknown SLUG" <<<"$out" || fail "unknown-SLUG message missing"
echo "  ✓ refuses unknown SLUG (exit 2)"

# 4. SWEEP_DRY plans per-arm without booting/measuring — llama.cpp slug:
#    fast-path plan lines (per-request, no reboot), engine + URL resolved
#    from the registry (llamacpp/tess-dual-mtp -> :8115).
out="$(SWEEP_N="0 1 2" SLUG=llamacpp/tess-dual-mtp SWEEP_DRY=1 bash "$SWEEP" 2>&1)"
grep -q "engine=llamacpp" <<<"$out" || fail "llama.cpp slug should resolve engine=llamacpp"
grep -q "localhost:8115" <<<"$out" || fail "URL should derive from the slug's default_port (8115)"
[[ "$(grep -c 'sweep:dry' <<<"$out")" == "3" ]] || fail "SWEEP_DRY should print one plan line per n (3)"
grep -q "per-request speculative.n_max" <<<"$out" || fail "llama.cpp dry plan should be the per-request fast path"
grep -q "switch.sh" <<<"$out" && fail "llama.cpp SWEEP_DRY must not plan reboots"
echo "  ✓ llama.cpp SWEEP_DRY plans per-request arms, no reboots"

# 5. SWEEP_DRY — vLLM slug: reboot-per-arm plans. Since 2026-08-18 EVERY arm
#    (n=0 included) uses the one knob every drafter compose honours, so the
#    baseline arm no longer needs a different variable from the rest.
out="$(SWEEP_N="0 3" SLUG=vllm/dual SWEEP_DRY=1 bash "$SWEEP" 2>&1)"
grep -q "engine=vllm" <<<"$out" || fail "vllm/dual should resolve engine=vllm"
grep -q "SPEC_N=0 switch.sh vllm/dual" <<<"$out" || fail "n=0 arm should plan SPEC_N=0"
grep -q "SPEC_N=3 switch.sh vllm/dual" <<<"$out" || fail "n=3 arm should plan SPEC_N=3"
if [[ -s "$COMPOSE_UP_LOG" ]]; then
  fail "SWEEP_DRY ran 'docker compose up' — a dry run must boot nothing: $(tr '\n' ';' < "$COMPOSE_UP_LOG")"
fi
echo "  ✓ vLLM SWEEP_DRY plans reboot-per-arm (one knob, SPEC_N=0 baseline)"
echo "  ✓ SWEEP_DRY booted nothing at the docker layer (both slugs)"

# 6. A reboot-per-arm engine without SLUG refused (exit 2) — can't reboot
#    without a target. (Engine defaults to llamacpp without a slug, so forcing
#    it via a vllm slug minus SLUG isn't expressible — assert the guard itself.)
#    ⚠️ club-3090#1282 widened this from `== "vllm"` to `!= "llamacpp"` so a
#    NEWLY ADDED engine inherits the safe reboot path instead of silently taking
#    llama.cpp's per-request fast path. Assert the condition, not the old
#    vLLM-specific wording.
command grep -q 'ENGINE_FAMILY" != "llamacpp" && -z "$SLUG"' "$SWEEP" \
  || fail "reboot-per-arm-needs-SLUG guard missing (or narrowed back to == vllm)"
echo "  ✓ reboot-per-arm-needs-SLUG guard present, and engine-agnostic"

echo "test-spec-sweep: ok"
