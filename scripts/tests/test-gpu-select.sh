#!/usr/bin/env bash
# c3-test-tier: catalog
# test-gpu-select.sh — the shared GPU-UUID resolver (#610 Phase A) has TWO
# implementations that MUST agree: scripts/lib/gpu-select.sh (bash, for
# launch.sh) and resolve_gpu_uuids() in estate_cli.py (python, for the estate
# boot path). This guard asserts:
#   1. both resolve the SAME indices to the SAME UUID csv (real nvidia-smi);
#   2. both fall back to empty/None identically when a resolver can't run
#      (fake-GPU test mode / no nvidia-smi);
#   3. gpu_select_export sets both CUDA_ and NVIDIA_VISIBLE_DEVICES;
#   4. the launcher sources the lib (no re-inlined resolver drift).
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
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck source=../lib/gpu-select.sh
source "$ROOT/scripts/lib/gpu-select.sh"

fail() { echo "FAIL: $*" >&2; exit 1; }

# (4) launch.sh sources the lib rather than re-inlining the resolver.
grep -q 'scripts/lib/gpu-select.sh' scripts/launch.sh \
  || fail "launch.sh no longer sources gpu-select.sh (resolver drift risk)"
grep -q 'gpu_select_export' scripts/launch.sh \
  || fail "launch.sh no longer calls gpu_select_export"

# (2) fallback parity: with no real GPUs to resolve, both yield empty/None.
if ! command -v nvidia-smi >/dev/null 2>&1; then
  bash_out="$(gpu_select_indices_to_uuids "0,1")"
  [[ -z "$bash_out" ]] || fail "bash resolver should be empty without nvidia-smi (got '$bash_out')"
fi
# python resolver under the fake-GPU seam must return None (empty print).
py_fake="$(CLUB3090_FAKE_GPUS='0:RTX 3090:24576:8.6' python3 - <<'PY'
import sys
sys.path.insert(0, ".")
from scripts.lib.profiles.estate_cli import resolve_gpu_uuids
v = resolve_gpu_uuids([0, 1])
print("" if v is None else v)
PY
)"
[[ -z "$py_fake" ]] || fail "python resolver should be None under CLUB3090_FAKE_GPUS (got '$py_fake')"

# (3) gpu_select_export exports both masks (UUID when resolvable, else index).
( gpu_select_export "0" "test" >/dev/null 2>&1
  [[ -n "${CUDA_VISIBLE_DEVICES:-}" && -n "${NVIDIA_VISIBLE_DEVICES:-}" ]] \
    || { echo "gpu_select_export did not set both masks" >&2; exit 1; }
  [[ "${CUDA_VISIBLE_DEVICES}" == "${NVIDIA_VISIBLE_DEVICES}" ]] \
    || { echo "masks disagree: cuda=${CUDA_VISIBLE_DEVICES} nvidia=${NVIDIA_VISIBLE_DEVICES}" >&2; exit 1; }
) || fail "gpu_select_export contract"

# (5) post-boot placement check (#1620): the container's compute apps come back
# one UUID per LINE. A multi-GPU container must list them comma-separated, so a
# TP=2 request reads as placed. Stripping all whitespace (newlines included)
# glued them into one token, and every multi-GPU launch with --gpus printed a
# false "PLACEMENT MISMATCH". Stub docker so this runs without a container.
STUB="$(mktemp -d)"; trap 'rm -rf "$STUB"' EXIT
cat > "$STUB/docker" <<'EOS'
#!/usr/bin/env bash
# `docker exec <c> nvidia-smi --query-compute-apps=gpu_uuid …` — one line per
# compute process per GPU, in the shape nvidia-smi prints (repeats included).
printf '%s\n' "${STUB_APPS:-}" | tr '|' '\n'
EOS
chmod +x "$STUB/docker"
U0=GPU-11111111-aaaa-bbbb-cccc-000000000000
U3=GPU-33333333-aaaa-bbbb-cccc-000000000003
U9=GPU-99999999-aaaa-bbbb-cccc-000000000009
apps2="${U0}|${U3} |${U0}"   # two cards, a trailing space, a repeat
got="$(PATH="$STUB:$PATH" STUB_APPS="$apps2" gpu_select_container_uuids c)"
[[ "$got" == "${U0},${U3}" ]] \
  || fail "two-GPU container: expected '${U0},${U3}', got '$got'"
out="$(PATH="$STUB:$PATH" STUB_APPS="$apps2" gpu_select_assert_placement c "${U0},${U3}" t 2>&1)"
[[ "$out" == *"placement verified"* && "$out" != *"MISMATCH"* ]] \
  || fail "TP=2 on the requested pair must verify, got: $out"
# positive control: a card the model is NOT on must still be called out
out="$(PATH="$STUB:$PATH" STUB_APPS="$apps2" gpu_select_assert_placement c "${U0},${U9}" t 2>&1)"
[[ "$out" == *"PLACEMENT MISMATCH"*"${U9}"* ]] \
  || fail "a requested card the model isn't on must be a MISMATCH, got: $out"
got="$(PATH="$STUB:$PATH" STUB_APPS="${U3}" gpu_select_container_uuids c)"
[[ "$got" == "${U3}" ]] || fail "one-GPU container: expected '${U3}', got '$got'"
# parity: the estate boot path reads placement with its own python twin
# (container_placement_uuids), which split by line all along — the two must agree.
py_got="$(PATH="$STUB:$PATH" STUB_APPS="$apps2" python3 - <<'PY'
import sys
sys.path.insert(0, ".")
from scripts.lib.profiles.estate_cli import container_placement_uuids
print(container_placement_uuids("c"))
PY
)"
[[ "$py_got" == "${U0},${U3}" ]] \
  || fail "bash/python placement readers disagree: python='$py_got' bash='${U0},${U3}'"

# (1) real-hardware parity: only when nvidia-smi is present with >=1 GPU.
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  n="$(nvidia-smi -L | grep -c '^GPU ' || echo 0)"
  if [[ "$n" -ge 1 ]]; then
    bash_uuids="$(gpu_select_indices_to_uuids "0")"
    py_uuids="$(python3 - <<'PY'
import sys
sys.path.insert(0, ".")
from scripts.lib.profiles.estate_cli import resolve_gpu_uuids
v = resolve_gpu_uuids([0])
print("" if v is None else v)
PY
)"
    [[ "$bash_uuids" == "$py_uuids" ]] \
      || fail "bash/python resolver disagree for GPU 0: bash='$bash_uuids' python='$py_uuids'"
    [[ "$bash_uuids" == GPU-* ]] \
      || fail "resolver returned a non-UUID for GPU 0: '$bash_uuids'"
  fi
fi

echo "PASS: gpu-select.sh + estate_cli resolver agree; launcher sources the lib; export sets both masks; multi-GPU placement verifies"
