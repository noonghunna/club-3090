#!/usr/bin/env bash
# c3-test-tier: unit
# test-check-model-facts — scripts/check-model-facts.py (model_facts.py) against a
# recorded config.json fixture. Offline: every case either passes --config-json or
# declares no repo at all, so nothing here reaches the network.
#
#   1. positive  — the shipped qwen3.8-27b profile vs the fixture: every dim the
#                  fixture carries is COMPARED (counted, named), and all agree
#   2. negative  — a temp copy with num_hidden_layers: 99 fails with MISMATCH
#   3. overrides — a differing field with architecture_overrides.<f>.reason passes
#                  as "overridden"; an override on a field that now agrees fails
#                  as STALE; an override with no reason is refused by the loader
#   4. --strict  — a GGUF-only profile with no facts_source is UNCHECKED (passes)
#                  without --strict and fails with it
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)

# Force Python's UTF-8 mode (PEP 540) before the first python3 call (#779).
# Guarded by test-locale-utf8.sh; exported so children inherit it.
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

CHECK="scripts/check-model-facts.py"
PROFILE="scripts/lib/profiles/models/qwen3.8-27b.yml"
FIXTURE="scripts/tests/fixtures/model-facts/qwen3.8-27b.config.json"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

FAIL=0
pass() { echo "  ✓ $1"; }
fail() { echo "  ✗ $1"; FAIL=1; }

run() { # <expected rc> <label> <args...> — leaves the output in $OUT
  local want="$1" label="$2"; shift 2
  OUT="$(python3 "$CHECK" "$@" 2>&1)"; local rc=$?
  if [[ "$rc" == "$want" ]]; then pass "$label (rc=$rc)"; else fail "$label: rc=$rc, want $want"; printf '%s\n' "$OUT" | sed 's/^/      /'; fi
}
has() { # <label> <substring> — against $OUT
  if [[ "$OUT" == *"$2"* ]]; then pass "$1"; else fail "$1: no '$2' in:"; printf '%s\n' "$OUT" | sed 's/^/      /'; fi
}

echo "test-check-model-facts"

# 1. positive control: the real profile against the fixture.
run 0 "qwen3.8-27b profile agrees with its config.json fixture" \
  --profile "$PROFILE" --config-json "$FIXTURE" --strict
for f in "hidden_size = 5120" "num_hidden_layers = 64" "num_attn_heads = 24" \
         "num_kv_heads = 4" "head_dim_attn = 256" "max_ctx_supported = 262144"; do
  has "compared: $f" "ok          $f"
done
has "6 fields compared (the text_config dims were read, not skipped)" "ok: 6 field(s) compared, 0 failing"

# 2. negative control: a planted wrong layer count.
sed 's/^num_hidden_layers: 64$/num_hidden_layers: 99/' "$PROFILE" > "$TMP/bad.yml"
if command grep -q '^num_hidden_layers: 99$' "$TMP/bad.yml"; then
  run 1 "num_hidden_layers: 99 fails" --profile "$TMP/bad.yml" --config-json "$FIXTURE"
  has "the mismatch names both values" "MISMATCH    num_hidden_layers: profile 99 != config.json 64"
else
  fail "could not plant num_hidden_layers: 99 (the profile's line changed?)"
fi

# 3. overrides.
{ cat "$TMP/bad.yml"; printf 'architecture_overrides:\n  num_hidden_layers:\n    reason: "test: counts a block config.json does not"\n'; } > "$TMP/override.yml"
run 0 "a differing field with an override reason passes" --profile "$TMP/override.yml" --config-json "$FIXTURE"
has "reported as overridden, with the reason" "overridden  num_hidden_layers: profile 99, config.json 64 — test: counts a block"
{ cat "$PROFILE"; printf 'architecture_overrides:\n  num_kv_heads:\n    reason: "no longer true"\n'; } > "$TMP/stale.yml"
run 1 "an override on a field that agrees fails as stale" --profile "$TMP/stale.yml" --config-json "$FIXTURE"
has "the stale override names what to delete" "delete architecture_overrides.num_kv_heads"
{ cat "$PROFILE"; printf 'architecture_overrides:\n  num_kv_heads: {}\n'; } > "$TMP/noreason.yml"
run 1 "an override with no reason is refused" --profile "$TMP/noreason.yml" --config-json "$FIXTURE"
has "the refusal asks for the reason" "architecture_overrides.num_kv_heads.reason is REQUIRED"

# 4. --strict on a profile with nothing to read (no network is attempted: no repo).
python3 - "$PROFILE" "$TMP/gguf.yml" <<'PY'
import sys
import yaml
d = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
d["weights"] = {k: v for k, v in d["weights"].items() if str(v.get("format")) == "gguf"}
d["default_weight_variant"] = next(iter(d["weights"]))
with open(sys.argv[2], "w", encoding="utf-8") as f:
    yaml.safe_dump(d, f, sort_keys=False)
PY
run 0 "GGUF-only, no facts_source: UNCHECKED without --strict" --profile "$TMP/gguf.yml"
has "it says why" "UNCHECKED: no repo with a config.json"
run 1 "GGUF-only, no facts_source: fails with --strict" --profile "$TMP/gguf.yml" --strict

if [[ "$FAIL" -ne 0 ]]; then
  echo "test-check-model-facts: FAIL"
  exit 1
fi
echo "test-check-model-facts: ok"
