#!/usr/bin/env bash
# c3-test-tier: catalog
# registry-emit.sh --json — structured JSON catalog emit (shape assertions).
#
# Exercises the ADDITIVE direct-invocation path
# (`bash scripts/lib/registry-emit.sh --json <root>`) and asserts the JSON is
# well-formed with the contract's top-level + per-section keys. Also guards the
# hard requirement that SOURCING the file and calling registry_variant_rows
# still produces byte-identical tab output (the JSON path must be purely
# additive).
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

fail() {
  echo "ASSERTION FAILED: $1" >&2
  exit 1
}

# --- 1. Direct --json invocation emits valid JSON ---------------------------
json="$(bash scripts/lib/registry-emit.sh --json "$ROOT_DIR" 2>/dev/null)"
[[ -n "$json" ]] || fail "--json produced no stdout"

# Validate JSON + assert SHAPE (top-level keys, per-section keys, types) in one
# python pass. The JSON is passed via the environment (not stdin) so the heredoc
# can serve as the python script. Exits non-zero with a clear message on the
# first mismatch.
# Temp file, not env: a single env value is capped at MAX_ARG_STRLEN
# (~128 KB on Linux) — the emit crossed that at 63 registry entries
# ("Argument list too long", 2026-07-11).
json_file="$(mktemp)"
trap 'rm -f "$json_file"' EXIT
printf '%s' "$json" > "$json_file"
REGISTRY_JSON_FILE="$json_file" python3 - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

d = json.loads(Path(os.environ["REGISTRY_JSON_FILE"]).read_text(encoding="utf-8"))

def need(cond, msg):
    if not cond:
        print(f"ASSERTION FAILED: {msg}", file=sys.stderr)
        raise SystemExit(1)

# top-level
need(set(d.keys()) == {"variants", "defaults", "profiles"},
     f"top-level keys != variants/defaults/profiles (got {sorted(d.keys())})")
need(isinstance(d["variants"], list) and d["variants"], "variants must be a non-empty list")
need(isinstance(d["defaults"], list) and d["defaults"], "defaults must be a non-empty list")

# variants — the parse_variant_rows fields (+ source + configured_ctx +
# weights_companions/drafter/vision + baseline); port is an int.  configured_ctx
# is the EXACT numeric registry max_ctx int behind ctx_label (the cockpit's
# divergence badge compares the probe against it).  weights_companions = the
# per-slug extra weight keys (DFlash draft / mmproj) the cockpit Download
# fetches alongside the core; drafter / vision are the per-slug facets.
# baseline = the shipped catalog-baseline row joined from
# scripts/lib/profiles/baselines.yml with the emit-computed 'stale' verdict
# (catalog-baselines slice 1) — None when the slug has no accepted row.
VARIANT_KEYS = {
    "slug", "switch_engine", "launch_engine", "compose_dir", "file", "port",
    "model", "engine", "kvcalc_key", "container", "compose_path", "status",
    "ctx_label", "configured_ctx", "status_note", "source",
    "weights_companions", "drafter", "spec_method", "moe_cache", "vision", "baseline",
    # c3 catalog Weights/KV columns (#600): registry kv_format + the model
    # profile's weights format / explicit quant_label joins.
    "kv_format", "weights_format", "weights_quant_label",
    # c3 catalog act column (#723): registry act_format facet — "16bit"
    # default / "int8" / "fp8" (the A in W4A16/W4A8/W8A8).
    "act_format",
    # template-regime facet (2026-07-18): froggeric | gemma-canonical | native
    "chat_template",
    # c3 serve-confirm W4A8 checkbox capability (#609).
    "act8_capable",
    # c3 catalog offload column: weight-offload backend — None (resident, the
    # default) / "uva" / "residency" / "tensor-override" / "prefetch".
    "offload", "host_ram_gb",
    # KV-cache offload tier the compose exposes: None / "opt-in" (shown as
    # "kv opt" in the same c3 column; a different axis from weight offload).
    "kv_offload",
    # Per-mode model-card sampler rows (#1014 L2→L3) — {"instruct": …,
    # "thinking": …} when the card publishes them (qwen38-27b today), else null.
    "sampler_profiles",
    # The name the slug's OpenAI API serves under (--served-model-name), emitted
    # as a first-class fact: registry override wins, else plain-text compose
    # parse, else None (llamacpp-family slugs).
    "served_name",
    # Catalogued launch settings the slug's compose reads (#1465 phase 3a) —
    # sorted list, [] for none; scanned from the compose by launch_knobs.py.
    # Its per-slug correctness is guarded by test-launch-knobs.sh.
    "knobs",
    # Per-variant reasoning-effort facts (#1951): the model's ladder + this
    # engine pair's fold/refuse/default, emitted so the gateway and omp render
    # the same surface. None when the slug's model+engine pair declares none.
    "effort",
}
v0 = d["variants"][0]
need(set(v0.keys()) == VARIANT_KEYS,
     f"variant keys mismatch (got {sorted(v0.keys())})")
# weights_companions is a list; drafter a str; vision a bool.
need(isinstance(v0["weights_companions"], list),
     f"variant.weights_companions must be list (got {type(v0['weights_companions']).__name__})")
need(isinstance(v0["vision"], bool),
     f"variant.vision must be bool (got {type(v0['vision']).__name__})")
# The vision facet follows each compose's own `Vision:` header (#2332), or the
# LiteLLM route tells clients the wrong thing: until 2026-12-24 every slug outside a
# vision-coding workload emitted false, 151 of them with the tower loaded. Every live
# curated slug is checked. The header's first words decide; an unknown form fails, so
# a new compose says yes or no. Measured or inferred doesn't matter here: the flag
# says the default boot loads the tower, and the header records the evidence.
_vision_rx = re.compile(r"^#\s+Vision:\s*(.*)$", re.M)
_VISION_ON = re.compile(r"(yes|tower present|measured working|available|⚠️\s*unprobed on this topology"
                        r"|base is vl-capable \(tower resident\))", re.I)
_VISION_OFF = re.compile(r"(no\b|off\b|⛔\s*not in this gguf)", re.I)
# Loads the tower on one tier only, so the default boot depends on the card.
_VISION_UNCHECKED = re.compile(r"full tier: tower loaded", re.I)

def _header_vision(text):
    h = re.sub(r"^✅\s*", "", text.strip())
    if _VISION_UNCHECKED.match(h):
        return None
    if _VISION_ON.match(h):
        return "served text-only here" not in h.lower()
    if _VISION_OFF.match(h):
        return False
    return "unknown"

qwen4 = [v for v in d["variants"] if v["model"].endswith("qwen4-35b-a3b") and v["source"] == "curated"]
need({v["vision"] for v in qwen4} == {True, False}, "expected both vision and text-only Qwen4 slugs")
_live = [v for v in d["variants"] if v["source"] == "curated" and v["status"] != "deprecated"]
_vision_seen = {True: 0, False: 0}
for v in _live:
    m = _vision_rx.search(Path(v["compose_path"]).read_text(encoding="utf-8"))
    need(m is not None, f"{v['slug']}: no `Vision:` line in the compose header")
    want = _header_vision(m[1])
    need(want != "unknown", f"{v['slug']}: `Vision: {m[1][:60]}` is not a form this check reads; start it with yes or no")
    if want is None:
        continue
    _vision_seen[want] += 1
    need(v["vision"] == want,
         f"{v['slug']}: vision={v['vision']} but its compose header says Vision: {m[1][:80]}")
# A parser that read every header as one value would pass the loop above.
need(_vision_seen[True] >= 100 and _vision_seen[False] >= 50,
     f"vision header check read too few of each side: {_vision_seen}")
need(isinstance(v0["port"], int), f"variant.port must be int (got {type(v0['port']).__name__})")
need(v0["source"] == "curated", f"variant.source default must be 'curated' (got {v0['source']!r})")
# configured_ctx is an int (or None) — the exact registry max_ctx behind ctx_label.
need(v0["configured_ctx"] is None or isinstance(v0["configured_ctx"], int),
     f"variant.configured_ctx must be int|None (got {type(v0['configured_ctx']).__name__})")
# knobs: a sorted list of strings on every variant (None only when the catalogue is
# unusable, which the checked-in one never is).
bad_knobs = [v["slug"] for v in d["variants"]
             if not (isinstance(v["knobs"], list) and all(isinstance(k, str) for k in v["knobs"])
                     and v["knobs"] == sorted(v["knobs"]))]
need(not bad_knobs, f"variant.knobs must be a sorted list of names (bad: {bad_knobs[:5]})")

# --- served_name: first-class emitted fact ------------------------------------
# Precedence: a registry override (_entry served_name=) wins when set; otherwise
# the compose's --served-model-name parsed PLAIN-TEXT (${VAR:-default} unwrapped
# to its default); None when neither applies. Asserted against an INDEPENDENT
# parse here so a parser drift on either side fails loudly.
need(all("served_name" in v for v in d["variants"]),
     "some variant is missing the served_name key")

sys.path.insert(0, os.getcwd())
from scripts.lib.profiles.compose_registry import get_registry

_REG = get_registry()
_SERVED_RX = re.compile(r"--served-model-name\s+(?:-\s+)?(\S+)")


def _compose_served(compose_path):
    try:
        txt = Path(compose_path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = _SERVED_RX.search(txt)
    if not m:
        return None
    raw = m.group(1)
    unwrapped = re.fullmatch(r"\$\{[A-Z_0-9]+:-(.+)\}", raw)
    return unwrapped.group(1) if unwrapped else raw


for v in d["variants"]:
    expected = (_REG.get(v["slug"], {}) or {}).get("served_name") \
        or _compose_served(v["compose_path"])
    need(v["served_name"] == expected,
         f"{v['slug']}: served_name {v['served_name']!r} != expected {expected!r}")

by_slug = {v["slug"]: v for v in d["variants"]}
# Sample across engines: a stock vllm slug + the ${SERVED_NAME:-default}
# env-fallback form (must unwrap to the default, not stay braced).
need(by_slug.get("vllm/qwen38-27b-dual-fast", {}).get("served_name") == "qwen3.8-27b",
     "vllm/qwen38-27b-dual-fast: served_name != qwen3.8-27b")
need(by_slug.get("vllm/gemma-12b-dual-bf16-mtp", {}).get("served_name") == "gemma-4-12b",
     "vllm/gemma-12b-dual-bf16-mtp: ${SERVED_NAME:-...} did not unwrap to gemma-4-12b")
# The same fallback inside an SGLang shell command (`--served-model-name ${SERVED_NAME:-…} \`).
need(by_slug.get("sgl/qwen38-27b-dual-fast", {}).get("served_name") == "qwen3.8-27b",
     "sgl/qwen38-27b-dual-fast: shell-form ${SERVED_NAME:-...} did not unwrap to qwen3.8-27b")
# Null-safe: composes with no --served-model-name (llama.cpp family) emit None,
# never "" / "None" / a braced literal.
nulls = [v for v in d["variants"] if v["served_name"] is None]
need(nulls, "expected at least one null served_name (llamacpp-family slugs)")
need(all(v["served_name"] not in ("", "None") for v in d["variants"]),
     "a served_name degenerated to ''/'None' instead of a real value or null")

# defaults
DEFAULT_KEYS = {"model", "engine", "topology", "slug", "source"}
need(set(d["defaults"][0].keys()) == DEFAULT_KEYS,
     f"default keys mismatch (got {sorted(d['defaults'][0].keys())})")

# profiles — four catalog blocks, each a non-empty dict.
prof = d["profiles"]
need(set(prof.keys()) == {"engines", "models", "hardware", "drafters"},
     f"profiles keys != engines/models/hardware/drafters (got {sorted(prof.keys())})")
for block in ("engines", "models", "hardware", "drafters"):
    need(isinstance(prof[block], dict) and prof[block],
         f"profiles.{block} must be a non-empty dict")

# per-profile field shapes
eng = next(iter(prof["engines"].values()))
need({"image", "min_sm", "supported_kv_formats", "supported_weight_formats",
      "supported_drafters", "supported_model_families"} <= set(eng.keys()),
     f"engine profile missing fields (got {sorted(eng.keys())})")

mod = next(iter(prof["models"].values()))
need({"family", "valid_tp", "max_ctx", "hf_repo", "weights"} <= set(mod.keys()),
     f"model profile missing fields (got {sorted(mod.keys())})")

hw = next(iter(prof["hardware"].values()))
need({"vram_gb", "sm", "supported_kv_formats"} <= set(hw.keys()),
     f"hardware profile missing fields (got {sorted(hw.keys())})")

dr = next(iter(prof["drafters"].values()))
need({"type", "accept"} <= set(dr.keys()),
     f"drafter profile missing fields (got {sorted(dr.keys())})")

print(
    f"json shape ok: {len(d['variants'])} variants, {len(d['defaults'])} defaults, "
    f"{len(prof['engines'])} engines, {len(prof['models'])} models, "
    f"{len(prof['hardware'])} hardware, {len(prof['drafters'])} drafters"
)
PY

# --- 2. usage error when invoked with no flag ------------------------------
if bash scripts/lib/registry-emit.sh >/dev/null 2>&1; then
  fail "direct invocation with no flag should exit non-zero"
fi

# --- 3. HARD: sourced tab output stays present + additive --------------------
# Sourcing must remain silent (the direct-invocation guard must not fire) and
# registry_variant_rows must still emit VARIANT/DEFAULT rows.
src_noise="$(bash -c 'source scripts/lib/registry-emit.sh; echo READY' 2>&1)"
[[ "$src_noise" == "READY" ]] || fail "sourcing the file is not silent: $src_noise"

tab="$(bash -c 'source scripts/lib/registry-emit.sh && registry_variant_rows "$1"' _ "$ROOT_DIR" 2>/dev/null)"
[[ "$tab" == VARIANT* ]] || fail "sourced registry_variant_rows lost its VARIANT rows"
grep -q '^DEFAULT' <<<"$tab" || fail "sourced registry_variant_rows lost its DEFAULT rows"

echo "test-registry-json: ok"
