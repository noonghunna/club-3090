#!/usr/bin/env bash
# c3-test-tier: catalog
# The curated `defaults:` walk (compose_registry.curated_default_target): which slug we
# recommend for a model on a given number of cards. The gateway's ports, the bench and
# verify scripts and the docs tables read it. Nothing launches from it since the
# `*/default` names were removed on 2026-12-28 (test-default-resolver holds the refusals).
#   - the walk picks the first FUNCTIONAL DEFAULTS slug per ENGINE_PREFERENCE
#   - (NA) candidates are skipped (never recommend a broken config); none left → None
#   - a slug validated on another GPU generation warns, naming what to run instead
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

fail=0
note() { echo "FAIL: $1" >&2; fail=1; }

assert_eq() {
  local got="$1" want="$2" msg="$3"
  [[ "$got" == "$want" ]] || note "${msg}: got '${got}' want '${want}'"
}
assert_contains() {
  local hay="$1" needle="$2" msg="$3"
  [[ "$hay" == *"$needle"* ]] || note "${msg}: '${hay}' lacks '${needle}'"
}

# shellcheck source=../lib/registry-emit.sh
source "$ROOT_DIR/scripts/lib/registry-emit.sh"

# curated MODEL TOPOLOGY [SM] → the slug, or "None".
curated() {
  python3 - "$ROOT_DIR" "$@" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles.compose_registry import curated_default_target
print(curated_default_target(*sys.argv[2:4], (sys.argv[4:] or [None])[0] or None))
PY
}

# --- the walk ----------------------------------------------------------------
# qwen3.6-27b on one card: llamacpp is first in the walk but has held no functional slug
# since 2026-08-12, so it lands on vLLM.
assert_eq "$(curated qwen3.6-27b single)" "vllm/minimal" "qwen single"
assert_eq "$(curated qwen3.6-27b dual)" "vllm/dual" "qwen dual"
assert_eq "$(curated gemma-4-31b dual)" "vllm/gemma-31b-dual" "gemma dual"
assert_eq "$(curated qwen3.6-27b multi4)" "None" "no multi4 row → None, not the dual slug"

# --- (NA) skip ---------------------------------------------------------------
assert_eq "$(curated gemma-4-31b single)" "None" "gemma single: no functional slug since the beellama retirement"
assert_eq "$(curated qwen3.6-35b-a3b single)" "None" "qwen-35b-a3b single: its row is a preview slug"
assert_eq "$(curated not-a-model dual)" "None" "unknown model"

# --- GPU generation gate (#693) ----------------------------------------------
# Every generation gets vllm/minimal today; a slug limited to one must be skipped on others.
for sm in 8.6 8.9 12.0 ''; do
  assert_eq "$(curated qwen3.6-27b single "$sm")" "vllm/minimal" "qwen single on sm '${sm}'"
done
gate="$(python3 - "$ROOT_DIR" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles import compose_registry as cr
entry = cr.get_registry()["vllm/minimal"]
real = cr.get_registry
cr.get_registry = lambda root=None: {**real(), "vllm/minimal": {**entry, "default_arch_allow": ["8.6"]}}
print(*(cr.curated_default_target("qwen3.6-27b", "single", sm) for sm in ("8.6", "8.9", None)))
PY
)"
assert_eq "$gate" "vllm/minimal None vllm/minimal" "a slug limited to sm_8.6 is skipped on sm_8.9 only"

# --- helpers: primary_sm_from_gpu_spec + warn_if_default_arch_gated -----------
assert_eq "$(primary_sm_from_gpu_spec '0|NVIDIA GeForce RTX 4090|24564|8.9;1|x|24564|8.9')" \
  "8.9" "primary_sm_from_gpu_spec extracts the first GPU sm"
assert_eq "$(primary_sm_from_gpu_spec '')" "" "primary_sm_from_gpu_spec empty → empty"
warn_out="$(warn_if_default_arch_gated "$ROOT_DIR" beellama/dflash 8.9 2>&1 >/dev/null)"
assert_contains "$warn_out" "arch-gate" "warn fires for beellama/dflash on sm_8.9"
assert_contains "$warn_out" "vllm/minimal" "warn recommends the functional single-card qwen slug"
assert_contains "$(warn_if_default_arch_gated "$ROOT_DIR" beellama/gemma-dflash 8.9 2>&1 >/dev/null)" \
  "No validated single-card default" "gemma warn → no-fallback message"
assert_eq "$(warn_if_default_arch_gated "$ROOT_DIR" beellama/dflash 8.6 2>&1)" \
  "" "warn silent for beellama/dflash on sm_8.6 (on-arch)"
assert_eq "$(warn_if_default_arch_gated "$ROOT_DIR" vllm/minimal 8.9 2>&1)" \
  "" "warn silent for a non-gated slug"

if [[ "$fail" -ne 0 ]]; then
  echo "[model-default-resolver] FAIL" >&2
  exit 1
fi
echo "test-model-default-resolver: ok"
