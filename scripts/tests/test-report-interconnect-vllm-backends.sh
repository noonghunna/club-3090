#!/usr/bin/env bash
# c3-test-tier: unit
# test-report-interconnect-vllm-backends — report.sh's interconnect section reads current vLLM's
# per-group backend line. vLLM logs nothing when its custom all-reduce comes up; it prints
# "Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' …" and,
# on an MoE model, a later 'ep:0' line with PYNCCL alone. A container started without the
# [nvlink] entrypoint (bring-your-own server, `URL=… CONTAINER=…`) showed neither of the lines
# the section read, so a 2x3090 + NVLink boot with the kernel live got "P2P engagement
# undetermined" and "the bridge is idle". Asserts, on an NVLink host:
#   1. kernel live: the backend lines are shown and the verdict is NVLink engaged, custom AR ON
#   2. --disable-custom-all-reduce: operator-off verdict, not idle and not ON
#   3. older vLLM (no backend line) with its veto line: unchanged, engine-gated
#   4. negative control: a log with no evidence keeps the "undetermined" fallback
# Hermetic: the interconnect region is extracted from report.sh, p2p-state.sh is the real one, and
# docker and the GPU / host probes are stubs.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"   # #779
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() { echo "FAIL: $1" >&2; exit 1; }
ok() { echo "  ✓ $1"; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
awk '/_p2p_class_stream="\$\(docker logs/ {on=1} /# Kernel-module flavor/ {on=0} on' \
  "$ROOT_DIR/scripts/report.sh" > "$TMP/region.sh"
command grep -q '\*\*Interconnect verdict:\*\*' "$TMP/region.sh" || fail "the interconnect region is not extractable from report.sh"
mkdir -p "$TMP/bin"
cat > "$TMP/bin/docker" <<'SH'
#!/usr/bin/env bash
case "$1" in
  logs) cat "$ENGINE_LOG_FILE" ;;
  exec) exit 0 ;;
esac
exit 0
SH
chmod +x "$TMP/bin/docker"

region() {  # <log lines…> -> the section's output for a vLLM container on an NVLink host
  printf '%s\n' "$@" > "$TMP/engine.log"
  ENGINE_LOG_FILE="$TMP/engine.log" PATH="$TMP/bin:$PATH" bash -c '
    source "$2"
    p2p_gpu_count() { echo 2; }; p2p_host_capability() { echo nvlink; }
    ENGINE_KIND=vllm CONTAINER=vllm-test; source "$1"' _ "$TMP/region.sh" "$ROOT_DIR/scripts/lib/p2p-state.sh" 2>&1
}

POTENTIAL="out of potential backends: ['FLASHINFER_PCIE_IPC', 'FLASHINFER', 'NCCL_SYMM_MEM', 'QUICK_REDUCE', 'AITER_CUSTOM', 'CUSTOM', 'SYMM_MEM', 'PYNCCL']."
TP_ON="(Worker pid=227) INFO 12-06 15:07:00 [cuda_communicator.py:380] Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' $POTENTIAL"
TP_OFF="(Worker pid=227) INFO 12-05 18:48:35 [cuda_communicator.py:380] Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' $POTENTIAL"
EP="(Worker pid=227) INFO 12-06 15:07:00 [cuda_communicator.py:380] Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'ep:0' $POTENTIAL"
NCCL="(Worker pid=227) INFO 12-06 15:06:59 [pynccl.py:148] vLLM is using nccl==2.31.2"
OP_ARGS="(EngineCore pid=135) INFO 12-05 18:48:27 [core.py:156] Initializing a V1 LLM engine (v0.1.dev26393+gf247de72b) with config: model='/models/model', disable_custom_all_reduce=True, quantization=compressed-tensors"

out="$(region "$NCCL" "$TP_ON" "$EP")"
[[ "$out" == *"[vllm] AR group=tp:0 backends=CUSTOM,PYNCCL"* ]] || fail "kernel live: the TP backend line is not shown: $out"
[[ "$out" == *"**Interconnect verdict:** ✓ interconnect: NVLink engaged (custom all-reduce ON)"* ]] || fail "kernel live: verdict: $out"
[[ "$out" != *"P2P engagement undetermined"* && "$out" != *"the bridge is idle"* ]] || fail "kernel live read as no signal: $out"
ok "custom all-reduce live (tp:0 lists CUSTOM, ep:0 last with PYNCCL): NVLink engaged, custom AR ON"

out="$(region "$OP_ARGS" "$NCCL" "$TP_OFF" "$EP")"
[[ "$out" == *"custom all-reduce OFF by operator request"* ]] || fail "--disable-custom-all-reduce: verdict: $out"
[[ "$out" != *"the bridge is idle"* && "$out" != *"custom all-reduce ON)"* ]] || fail "--disable-custom-all-reduce read as idle or ON: $out"
ok "--disable-custom-all-reduce: operator-off, not idle and not ON"

out="$(region "Custom allreduce is disabled because it's not supported on more than two PCIe-only GPUs. To silence this warning, specify disable_custom_all_reduce=True explicitly.")"
[[ "$out" == *"the engine disabled its custom all-reduce"* ]] || fail "older vLLM veto line: verdict changed: $out"
ok "older vLLM without the backend line: its veto line still decides"

out="$(region 'INFO some unrelated line')"
[[ "$out" == *"P2P engagement undetermined"* ]] || fail "no-evidence fallback changed: $out"
ok "negative control: a log with no evidence keeps the existing fallback"
echo "PASS test-report-interconnect-vllm-backends"
