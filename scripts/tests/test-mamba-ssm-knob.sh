#!/usr/bin/env bash
# c3-test-tier: tree-wide
# test-mamba-ssm-knob — the Qwen3.8-family vLLM composes must expose a WORKING SSM-state dtype knob.
#
# WHY THIS TEST EXISTS
# --------------------
# These composes shipped `MAMBA_CACHE_DTYPE=bfloat16`, documented as "store conv+ssm state in bf16".
# It never moved the SSM state: for Qwen3.5-family models vLLM (Qwen3_5ForConditionalGenerationConfig)
# copies the HF config's `mamba_ssm_dtype` (float32) into `--mamba-ssm-cache-dtype` whenever that is
# `auto`, so `--mamba-cache-dtype` alone only changes the tiny conv state. A clean boot, a plausible
# log line, and a knob that did nothing for the part that matters.
#
# `MAMBA_SSM_CACHE_DTYPE` → `--mamba-ssm-cache-dtype` is the lever that works (+11.2% KV pool on the
# dual-fast tier, measured 2026-09-24). This guard keeps it wired, keeps the comment honest, and runs
# each compose's REAL entrypoint block to prove the default and the override resolve as documented:
#   every Qwen3.8-family vLLM compose (14 MTP + 24 DFlash): default bfloat16, `auto` reverts
#   to the model's float32, and every `exec vllm serve` line actually passes MAMBA_ARGS.
#   the CUDA-graph memory estimate is off by default on the two dual-fast composes and on
#   vllm/qwen38-27b-single-fast ONLY (its lean tier was sized and validated with it off: 81,920
#   context, a 79,813-token prompt and verify-stress on one 3090, 2026-10-02 — turning it on
#   takes ~0.5 GiB from the KV pool and that context would no longer fit).
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
fails=0
fail() { echo "✗ $*" >&2; fails=$((fails+1)); }

DUAL_FAST=(
  models/qwen3.8-27b/vllm/compose/dual/autoround-int4/mtp.yml
  models/thinkingcap-qwen3.8-27b/vllm/compose/dual/autoround-int4/mtp.yml
  models/qwen3.8-27b/vllm/compose/single/autoround-int4/mtp.yml   # lean tier measured with it off
)
# Every Qwen3.8-family vLLM compose — MTP (14) and DFlash (24). Coverage is asserted, not assumed:
# a new tier that forgets the knob would otherwise simply fall outside this guard's file set.
# Model scope is deliberate (the knob was measured on Qwen3.8-27B and ThinkingCap); the set comes from
# the registry by model + engine kind, not from the vllm/ directory, so a derivative engine dir is in it.
QWEN38_MODELS=(--model qwen3.8-27b --model thinkingcap-qwen3.8-27b)
# In scope by model and kind, but launched by the image's own entrypoint, which builds the `vllm serve`
# line itself: the compose has no MAMBA_ARGS to wire. Each entry must stay in scope and keep that shape:
# the value is the launch line that must stay on a non-comment line, with no vllm serve and no knob beside it.
declare -A EXEMPT=(
  [models/qwen3.8-27b/vllm-hyperqwen/compose/single/hyperqwen-w4a16/dflash2.yml]="exec bash docker/entrypoint.sh"  # HyperQwen
)
scope="$(python3 scripts/tests/lib_registry_composes.py --kind vllm "${QWEN38_MODELS[@]}")" \
  || { echo "✗ lib_registry_composes.py found no Qwen3.8-family vLLM compose — the file set this guard covers is gone" >&2; exit 1; }
mapfile -t SCOPE <<< "$scope"
FILES=()
for f in "${SCOPE[@]}"; do
  [[ -n "${EXEMPT[$f]+x}" ]] || FILES+=("$f")
done
[[ ${#FILES[@]} -gt 0 && -n "${FILES[0]}" ]] || { echo "✗ no Qwen3.8-family vLLM compose found — the file set this guard covers is gone" >&2; exit 1; }
for f in "${!EXEMPT[@]}"; do
  [[ " ${SCOPE[*]} " == *" $f "* ]] || fail "$f: exempt (${EXEMPT[$f]}) but no longer a Qwen3.8-family vLLM compose in the registry — drop the entry"
  [[ -f "$f" ]] || continue
  body="$(command grep -vE '^[[:space:]]*#' "$f")"
  [[ "$body" == *"${EXEMPT[$f]}"* ]] \
    || fail "$f: exempt as launched by '${EXEMPT[$f]}', which is no longer on a non-comment line — drop or correct the entry"
  if command grep -qE 'exec vllm serve|MAMBA_ARGS|MAMBA_SSM_CACHE_DTYPE' <<<"$body"; then
    fail "$f: exempt ('${EXEMPT[$f]}') but now launches vllm serve or carries the knob itself — drop the entry so the guard checks it"
  fi
done

# The real block: from `MAMBA_ARGS=()` to the ssm-dtype line, compose `$$` unescaped to `$`.
block_of() { awk '/MAMBA_ARGS=\(\)/{f=1} f{print} f&&/mamba-ssm-cache-dtype|ssm cache dtype/&&/echo/{exit}' "$1" | sed 's/\$\$/$/g'; }
resolve() {  # resolve <file> [VAR=VAL] → prints the resulting MAMBA_ARGS, one per line
  local f="$1"; shift
  env -i PATH="$PATH" "$@" bash -c "set -u; $(block_of "$f")"$'\n''printf "%s\n" "${MAMBA_ARGS[@]+"${MAMBA_ARGS[@]}"}"' 2>/dev/null
}
is_dual_fast() { local d; for d in "${DUAL_FAST[@]}"; do [[ "$d" == "$1" ]] && return 0; done; return 1; }

for f in "${FILES[@]}"; do
  command grep -qE '^      - MAMBA_SSM_CACHE_DTYPE=\$\{MAMBA_SSM_CACHE_DTYPE:-\}$' "$f" \
    || fail "$f: MAMBA_SSM_CACHE_DTYPE not declared in environment: (docker would not forward it)"
  # Delivery: a computed MAMBA_ARGS that no exec line passes is a silent no-op.
  ex="$(command grep -c 'exec vllm serve' "$f")"; mx="$(command grep -c 'exec vllm serve.*MAMBA_ARGS\[@\]' "$f")"
  [[ "$ex" -gt 0 && "$ex" == "$mx" ]] || fail "$f: $mx of $ex 'exec vllm serve' lines pass MAMBA_ARGS"
  command grep -q -- '--mamba-ssm-cache-dtype' "$f" || fail "$f: --mamba-ssm-cache-dtype not wired in the entrypoint"
  command grep -q 'store conv+ssm state in bf16' "$f" && fail "$f: still claims MAMBA_CACHE_DTYPE moves the SSM state"
  unset_args="$(resolve "$f")"
  set_args="$(resolve "$f" MAMBA_SSM_CACHE_DTYPE=float16)"
  auto_args="$(resolve "$f" MAMBA_SSM_CACHE_DTYPE=auto)"
  [[ "$set_args" == *$'--mamba-ssm-cache-dtype\nfloat16'* ]] || fail "$f: an explicit MAMBA_SSM_CACHE_DTYPE=float16 did not reach the flag (got: ${set_args//$'\n'/ })"
  [[ "$auto_args" != *'--mamba-ssm-cache-dtype'* ]] || fail "$f: MAMBA_SSM_CACHE_DTYPE=auto still passed the flag (auto must defer to the model)"
  [[ "$unset_args" == *$'--mamba-ssm-cache-dtype\nbfloat16'* ]] || fail "$f: default is not bfloat16 (got: ${unset_args//$'\n'/ })"
done
for d in "${DUAL_FAST[@]}"; do [[ -f "$d" ]] || fail "dual-fast compose missing: $d"; done

# --- the CUDA-graph memory ESTIMATE: off by default on the two dual-fast composes ONLY -------------
# v0.30.0 reserves 0.5 GiB for graphs that take 0.1 GiB; off, plus bf16 SSM, is what clears two
# 262K sessions on dual-fast (1.98x -> 2.09x, full verify-stress passed). Everywhere else the
# estimate stays on — it is vLLM's own OOM accounting, and removing it is a per-tier decision.
for d in "${DUAL_FAST[@]}"; do
  command grep -qE '^      - VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=\$\{VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0\}$' "$d" \
    || fail "$d: graph-estimate default (\${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0}) missing"
  if docker compose version >/dev/null 2>&1; then
    off="$(env -u VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS docker compose -f "$d" config 2>/dev/null | command grep -oE 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: "[0-9]"')"
    on="$(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 docker compose -f "$d" config 2>/dev/null | command grep -oE 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: "[0-9]"')"
    [[ "$off" == *'"0"' ]] || fail "$d: renders '$off' by default, expected \"0\""
    [[ "$on" == *'"1"' ]] || fail "$d: =1 override renders '$on', expected \"1\" (the opt-out must work)"
  fi
done
# Engine-wide: every vLLM-family compose in the registry, picked by engine kind, not by the vllm/ directory.
vscope="$(python3 scripts/tests/lib_registry_composes.py --kind vllm)" || fail "lib_registry_composes.py --kind vllm failed (cannot check the estimate's scope)"
mapfile -t VSCOPE <<< "$vscope"
[[ ${#VSCOPE[@]} -gt 0 && -n "${VSCOPE[0]}" ]] || fail "no vLLM-family compose in the registry — the estimate scope check would pass over nothing"
for f in "${VSCOPE[@]}"; do
  [[ -n "$f" ]] && command grep -qE 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=\$\{VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0\}' "$f" || continue
  is_dual_fast "$f" && continue
  fail "$f: turns the CUDA-graph memory estimate off — only the dual-fast tier does, by measured decision"
done

if [[ "$fails" -gt 0 ]]; then
  echo "test-mamba-ssm-knob: $fails failure(s) across ${#FILES[@]} composes" >&2
  exit 1
fi
echo "test-mamba-ssm-knob: ok (${#FILES[@]} Qwen3.8-family composes default bfloat16, ${#EXEMPT[@]} exempt; ${#DUAL_FAST[@]} dual-fast with the graph estimate off, checked over ${#VSCOPE[@]} vLLM-family composes)"
