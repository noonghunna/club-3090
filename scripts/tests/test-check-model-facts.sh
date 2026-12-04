#!/usr/bin/env bash
# c3-test-tier: catalog
# test-check-model-facts — scripts/check-model-facts.py (model_facts.py) against a
# recorded config.json fixture, and its GGUF-only allowlist against the shipped
# profiles. Offline: every case passes --config-json, declares no repo at all, or
# fetches through a fixture fetcher, so nothing here reaches the network.
#
#   1. positive  — the shipped qwen3.8-27b profile vs the fixture: every dim the
#                  fixture carries is COMPARED (counted, named), and all agree
#   2. negative  — a temp copy with num_hidden_layers: 99 fails with MISMATCH
#   3. overrides — a differing field with architecture_overrides.<f>.reason passes
#                  as "overridden"; an override on a field that now agrees fails
#                  as STALE; an override with no reason is refused by the loader
#   4. --strict  — a GGUF-only profile with no facts_source warns (exit 3, never a
#                  pass) without --strict and fails with it, unless it is on the
#                  GGUF-only allowlist (then it warns under --strict too)
#   5. allowlist — the shipped list checks out; a listed profile that declares
#                  facts_source: is stale, an id not in the frozen copy is refused
#   6. fetching  — through a fixture fetcher: a declared facts_source is read and
#                  compared, every repo tried is printed; a declared source that
#                  404s fails (no fall-through); HF answering 503 warns "facts
#                  unverified: HF unreachable"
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
run 3 "GGUF-only, no facts_source: a warning without --strict" --profile "$TMP/gguf.yml"
has "it says why" "WARN: facts unverified: no repo with a config.json"
run 1 "GGUF-only, no facts_source, not allowlisted: fails with --strict" --profile "$TMP/gguf.yml" --strict
cp scripts/lib/profiles/models/glm-5.3-flash.yml "$TMP/glm.yml"
run 3 "an allowlisted GGUF-only profile warns under --strict (not a pass, not a failure)" \
  --profile "$TMP/glm.yml" --strict
has "the warning names the allowlist" "(on the GGUF-only allowlist, model-facts-unchecked.txt)"

# 5. the allowlist.
run 0 "the shipped GGUF-only allowlist checks out" --check-allowlist
has "it inspected the listed profiles" "allowlist ok (11 GGUF-only profile(s) listed"
python3 - "$TMP" <<'PY' || FAIL=1
import shutil, sys
from pathlib import Path
sys.path.insert(0, ".")
from scripts.lib.profiles import model_facts as mf
tmp = Path(sys.argv[1])
models = tmp / "models"
shutil.copytree("scripts/lib/profiles/models", models)
with open(models / "glm-5.3-flash.yml", "a", encoding="utf-8") as f:
    f.write("facts_source:\n  hf_repo: example/GLM-base\n")
got = mf.allowlist_problems(models_dir=models)
ok1 = any("glm-5.3-flash declares facts_source: now" in g for g in got)
live = tmp / "allow.txt"
live.write_text(mf.UNCHECKED_ALLOWLIST.read_text(encoding="utf-8") + "qwen3.8-27b\n", encoding="utf-8")
got2 = mf.allowlist_problems(allowlist=live)
ok2 = any("qwen3.8-27b was not GGUF-only" in g for g in got2)
print(f"  {'✓' if ok1 else '✗'} a listed profile that declares facts_source: is stale")
print(f"  {'✓' if ok2 else '✗'} an id added to the live list (not in the frozen copy) is refused")
sys.exit(0 if ok1 and ok2 else 1)
PY

# 6. fetching, offline: a fixture fetcher stands in for Hugging Face.
python3 - "$TMP/gguf.yml" "$TMP" "$FIXTURE" "$PROFILE" <<'PY' || FAIL=1
import sys
from pathlib import Path
sys.path.insert(0, ".")
from scripts.lib.profiles import deriver, model_facts as mf

src, tmp, fixture = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).read_bytes()
REPO = "Qwen/Qwen3.8-27B-FP8"


class Fake:
    def __init__(self, status=200):
        self.status, self.urls = status, []

    def get(self, url, headers=None, range_=None):
        self.urls.append(url)
        if f"/{REPO}/resolve/main/config.json" in url:
            return deriver.FetchResponse(self.status, fixture if self.status == 200 else b"")
        return deriver.FetchResponse(404, b"")


prof = tmp / "declared.yml"
prof.write_text(src.read_text(encoding="utf-8") + f"facts_source:\n  hf_repo: {REPO}\n",
                encoding="utf-8")
bad = []
fake = Fake()
rep = mf.check(prof, fetcher=fake)
text = "\n".join(rep.lines(strict=True))
if not (rep.outcome(True) == "pass" and rep.compared == 6
        and f"tried       {REPO} (facts_source): config.json read" in text):
    bad.append(f"the facts_source route was not read and compared:\n{text}")
else:
    print(f"  ✓ facts_source route: {REPO} read through the fetcher, {rep.compared} fields compared")

# the FULL profile: its own weights repo (Qwen3.8-27B-FP8) serves the fixture, so a
# fall-through would pass — the declared typo must fail first
typo = tmp / "typo.yml"
typo.write_text(Path(sys.argv[4]).read_text(encoding="utf-8") + "facts_source:\n  hf_repo: Qwen/Qwen3.8-27B-FP9\n",
                encoding="utf-8")
fake = Fake()
rep = mf.check(typo, fetcher=fake)
text = "\n".join(rep.lines(strict=False))
if rep.outcome(False) != "fail" or len(fake.urls) != 1 or "HTTP 404" not in text:
    bad.append(f"a declared facts_source that 404s did not fail on its own:\n{text}")
else:
    print("  ✓ a declared facts_source that 404s fails, with no fall-through (1 request, tried printed)")

rep = mf.check(prof, fetcher=Fake(status=503))
text = "\n".join(rep.lines(strict=True))
if rep.outcome(True) != "warn" or "facts unverified: HF unreachable (HTTP 503" not in text:
    bad.append(f"HF answering 503 did not warn:\n{text}")
else:
    print("  ✓ HF answering 503 warns \"facts unverified: HF unreachable\" (not a pass, not a failure)")
for b in bad:
    print(f"  ✗ {b}")
sys.exit(1 if bad else 0)
PY

if [[ "$FAIL" -ne 0 ]]; then
  echo "test-check-model-facts: FAIL"
  exit 1
fi
echo "test-check-model-facts: ok"
