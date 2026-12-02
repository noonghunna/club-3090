#!/usr/bin/env bash
# c3-test-tier: unit
# test-run-context — a quality report must record the sampling the engine
# APPLIED and the rig it ran on (club-3090#1396).
#
# WHY THIS TEST EXISTS
# --------------------
# vLLM and SGLang expose no sampling-defaults endpoint, so every
# `--sampling-from-server` report read "value not exposed by endpoint", and no
# report recorded TP size or GPUs — results from different rigs could not be
# compared, and in #1396 the sampling was a main suspect in a cross-rig gap.
# scripts/lib/run_context.py resolves both from the serving container; the
# wrapper hands them to benchlocal-cli (--server-defaults / --run-meta).
#
# THE ASSERTIONS HAVE TO DISCRIMINATE
# -----------------------------------
# The obvious implementation reads the flags we PASSED — vLLM's
# `override_generation_config`, SGLang's `preferred_sampling_params` — and is
# wrong on both engines: vLLM filters the override to an allowlist (a compose's
# presence_penalty never applies), and SGLang's preferred params are inert on
# /v1/chat/completions (sglang#39096). So every fixture below makes the flag
# DIFFER from what the engine applies, and asserts the applied value. A
# flag-reading implementation fails legs 1 and 4; "the report mentions the
# sampling" would pass it.
#
# Contract:
#   1-3. vLLM: the effective line wins; the filtered override without it
#        (generation_config=vllm); nothing logged → null + a note, never a guess.
#   4-5. SGLang: model generation_config + the chat adapter's fallbacks; with no
#        model defaults → the OpenAI fallbacks; preferred params are noted as
#        not in effect.
#   6.   GPUs: only those the container's CUDA sees (DeviceIDs, then
#        CUDA_VISIBLE_DEVICES indexing INTO them), power cap, PCIe, NVLink.
#   7.   --engine is required (the engine family is engine-kind.sh's call, #1282);
#        a log with no dump says so instead of emitting an empty rig.
#   8.   the wrapper passes both flags (server sampling is the default, #1579);
#        drops --server-defaults under --pack-sampling; re-reads nothing on --resume; warns on a
#        benchlocal-cli that predates the flags.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RC_PY="${ROOT}/scripts/lib/run_context.py"
WRAPPER="${ROOT}/scripts/quality-test.sh"
fails=0
fail() { echo "✗ $*" >&2; fails=$((fails+1)); }
assert_contains() { [[ "$1" == *"$2"* ]] || { fail "expected to contain: $2"; echo "--- actual ---" >&2; echo "$1" >&2; }; }
assert_not_contains() { [[ "$1" != *"$2"* ]] || { fail "expected NOT to contain: $2"; echo "--- actual ---" >&2; echo "$1" >&2; }; }
jq_py() { python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(eval(sys.argv[1]), sort_keys=True))" "$1"; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# ---------------------------------------------------------------- fixtures
cat > "$tmp/vllm.log" <<'LOG'
(APIServer pid=1) INFO 09-24 02:18:50 [utils.py:300] LLM engine (v0.30.0) with config: model='/models/x'
(APIServer pid=1) INFO 09-24 02:18:51 [api_utils.py:286] non-default args: {'model_tag': '/models/x', 'override_generation_config': {'temperature': 0.7, 'min_p': 0.0, 'presence_penalty': 1.5}, 'tensor_parallel_size': 4, 'quantization': 'auto_round', 'kv_cache_dtype': 'fp8_e5m2', 'max_model_len': 131072, 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3}}
(APIServer pid=1) WARNING 09-24 02:24:16 [model.py:1772] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.0, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8, 'min_p': 0.0}`. If this is not intended, please relaunch vLLM instance with `--generation-config vllm`.
LOG
cat > "$tmp/vllm-genvllm.log" <<'LOG'
(APIServer pid=1) INFO 09-24 02:18:51 [api_utils.py:286] non-default args: {'generation_config': 'vllm', 'override_generation_config': {'temperature': 0.6, 'presence_penalty': 1.5}, 'tensor_parallel_size': 2}
LOG
cat > "$tmp/vllm-neutral.log" <<'LOG'
(APIServer pid=1) INFO 09-24 02:18:51 [api_utils.py:286] non-default args: {'generation_config': 'vllm', 'tensor_parallel_size': 1}
LOG
cat > "$tmp/sglang.log" <<'LOG'
[2026-09-24 01:50:02] server_args={'model_path': '/models/x', 'tp_size': 8, 'pp_size': 1, 'quantization': 'auto-round', 'kv_cache_dtype': 'fp8_e4m3', 'context_length': 262144, 'speculative_algorithm': 'DFLASH', 'speculative_num_draft_tokens': 8, 'preferred_sampling_params': '{"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}', 'sampling_defaults': 'model'}
[2026-09-24 01:52:16] Using default chat sampling params from model generation config: {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}
LOG
cat > "$tmp/sglang-nomodel.log" <<'LOG'
[2026-09-24 01:50:02] server_args={'model_path': '/models/x', 'tp_size': 2, 'sampling_defaults': 'openai'}
LOG
echo "no engine dump here" > "$tmp/empty.log"
cat > "$tmp/smi.csv" <<'CSV'
0, GPU-aaaa0000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 3090, 350.00 W, 4, 16
1, GPU-bbbb0000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 3090, 230.00 W, 4, 8
2, GPU-cccc0000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 3090, 230.00 W, 4, 8
3, GPU-dddd0000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 5090, 575.00 W, 5, 16
CSV
cat > "$tmp/nvlink-off.txt" <<'TXT'
GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-bbbb0000-0000-0000-0000-000000000000)
NVML: Unable to retrieve Nvlink information as all links are inActive
GPU 2: NVIDIA GeForce RTX 3090 (UUID: GPU-cccc0000-0000-0000-0000-000000000000)
NVML: Unable to retrieve Nvlink information as all links are inActive
TXT
cat > "$tmp/nvlink-on.txt" <<'TXT'
GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-bbbb0000-0000-0000-0000-000000000000)
	 Link 0: 14.062 GB/s
GPU 2: NVIDIA GeForce RTX 3090 (UUID: GPU-cccc0000-0000-0000-0000-000000000000)
	 Link 0: 14.062 GB/s
TXT
inspect() {  # $1 = DeviceIDs JSON (or null), $2 = extra Env entries (JSON list body)
  printf '[{"Config":{"Image":"vllm/vllm-openai:v0.30.0","Env":["PATH=/usr/bin"%s]},"HostConfig":{"DeviceRequests":[{"Driver":"nvidia","Count":%s,"DeviceIDs":%s}]}}]' \
    "${2:+,$2}" "$([[ "$1" == null ]] && echo -1 || echo 0)" "$1"
}
rc() { python3 "$RC_PY" "$@"; }

# ---------------------------------------------------------------- 1. vLLM effective line
echo "--- 1. vLLM: the effective (post-allowlist) defaults, not the override ---"
out="$(rc --engine vllm --boot-log "$tmp/vllm.log" 2>"$tmp/err")"
got="$(jq_py 'd["server_defaults"]' <<<"$out")"
assert_contains "$got" '"presence_penalty": 0.0'   # the override said 1.5; vLLM drops it
assert_contains "$got" '"temperature": 0.7'
assert_contains "$got" '"top_p": 0.8'           # top_p/top_k come from generation_config.json,
assert_contains "$got" '"top_k": 20'             # which only the effective line carries
assert_contains "$got" '"source": "vLLM effective defaults (generation_config.json + --override-generation-config)"'
assert_not_contains "$got" '1.5'
assert_contains "$(cat "$tmp/err")" "vLLM ignores presence_penalty=1.5 in --override-generation-config"
got="$(jq_py 'd["run_meta"]' <<<"$out")"
assert_contains "$got" '"engine": "vllm 0.30.0"'
assert_contains "$got" '"tp": "4"'
assert_contains "$got" '"spec": "mtp n=3"'
assert_contains "$got" '"kv": "fp8_e5m2"'
assert_contains "$got" '"max_ctx": "131072"'
assert_contains "$got" '"quant": "auto_round"'

# ---------------------------------------------------------------- 2-3. vLLM without the line
echo "--- 2. vLLM generation_config=vllm: the override, filtered to what vLLM honours ---"
got="$(rc --engine vllm --boot-log "$tmp/vllm-genvllm.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 0.6'
assert_contains "$got" '"presence_penalty": 0.0'
assert_contains "$got" 'generation_config=vllm'
echo "--- 3. vLLM with nothing logged: null and a note, never a guess ---"
out="$(rc --engine vllm --boot-log "$tmp/vllm-neutral.log" 2>"$tmp/err")"
assert_contains "$(jq_py 'd["server_defaults"]' <<<"$out")" "null"
assert_contains "$(cat "$tmp/err")" "neutral defaults apply"

# ---------------------------------------------------------------- 4-5. SGLang
echo "--- 4. SGLang: model generation_config + chat fallbacks; preferred params NOT in effect ---"
# QEngine and Project Maya state their request-absent sampler in a start-up line of their own
printf '%s\n' "QEngine 1.3.4.3 (build 5083e04)" \
  "sampling defaults (when the request has none): temperature 0.70, top_p 0.80, top_k 40, min_p 0.05" \
  "sampling defaults (when the request has none): temperature 1.00, top_p 0.95, top_k 20, min_p 0.00" > "$tmp/qe.log"
got="$(rc --engine qengine --boot-log "$tmp/qe.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 1.0'          # the LAST boot's line (a restarted container)
assert_contains "$got" '"top_p": 0.95'
assert_contains "$got" '"top_k": 20'
assert_contains "$got" '"source": "QEngine start-up line'
echo "10:45:23 [maya] sampling defaults from the config: temperature=1.0, top_p=1.0" > "$tmp/maya.log"
got="$(rc --engine strata --boot-log "$tmp/maya.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 1.0'
assert_contains "$got" '"top_p": 1.0'
assert_contains "$got" 'Strata / Project Maya start-up line'
echo "[strata] loading" > "$tmp/strata-none.log"
out="$(rc --engine strata --boot-log "$tmp/strata-none.log" 2>"$tmp/err")"
assert_contains "$(jq_py 'd["server_defaults"]' <<<"$out")" "null"
assert_contains "$(cat "$tmp/err") $(jq_py 'd["notes"]' <<<"$out")" "no sampling-defaults line in the boot log"

out="$(rc --engine sglang --boot-log "$tmp/sglang.log" 2>"$tmp/err")"
got="$(jq_py 'd["server_defaults"]' <<<"$out")"
assert_contains "$got" '"temperature": 1.0'      # preferred said 0.7 — inert on chat
assert_contains "$got" '"top_p": 0.95'
assert_contains "$got" '"top_k": 20'
assert_contains "$got" '"min_p": 0.0'            # chat-adapter fallback
assert_contains "$got" '"repetition_penalty": 1.0'
assert_contains "$got" '"presence_penalty": 0.0'
assert_not_contains "$got" '0.7'
assert_contains "$(cat "$tmp/err")" "sglang#39096"
got="$(jq_py 'd["run_meta"]' <<<"$out")"
assert_contains "$got" '"tp": "8"'
assert_contains "$got" '"spec": "DFLASH n=8"'
echo "--- 5. SGLang with no model defaults: the OpenAI fallbacks ---"
got="$(rc --engine sglang --boot-log "$tmp/sglang-nomodel.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"top_k": -1'
assert_contains "$got" '"top_p": 1.0'
assert_contains "$got" 'OpenAI fallbacks'

# ---------------------------------------------------------------- 6. GPUs
echo "--- 6. GPUs: only the ones the container's CUDA sees ---"
inspect '["1","3"]' '"CUDA_VISIBLE_DEVICES=1"' > "$tmp/i1.json"
got="$(rc --engine vllm --boot-log "$tmp/vllm.log" --inspect-json "$tmp/i1.json" --smi-csv "$tmp/smi.csv" 2>/dev/null | jq_py 'd["run_meta"]')"
assert_contains "$got" '"gpus": "1x RTX 5090"'   # CUDA index 1 INTO DeviceIDs [1,3] = host GPU 3
assert_contains "$got" '"power_cap": "575 W"'
assert_not_contains "$got" 'nvlink'              # one GPU: nothing to link
inspect '["1","2"]' > "$tmp/i2.json"
got="$(rc --engine vllm --boot-log "$tmp/vllm.log" --inspect-json "$tmp/i2.json" --smi-csv "$tmp/smi.csv" --nvlink-txt "$tmp/nvlink-off.txt" 2>/dev/null | jq_py 'd["run_meta"]')"
assert_contains "$got" '"gpus": "2x RTX 3090"'
assert_contains "$got" '"power_cap": "230 W"'
assert_contains "$got" '"pcie": "gen4 x8"'
assert_contains "$got" '"nvlink": "no"'
got="$(rc --engine vllm --boot-log "$tmp/vllm.log" --inspect-json "$tmp/i2.json" --smi-csv "$tmp/smi.csv" --nvlink-txt "$tmp/nvlink-on.txt" 2>/dev/null | jq_py 'd["run_meta"]')"
assert_contains "$got" '"nvlink": "yes"'
inspect null '"NVIDIA_VISIBLE_DEVICES=all","CUDA_VISIBLE_DEVICES"' > "$tmp/i3.json"
got="$(rc --engine vllm --boot-log "$tmp/vllm.log" --inspect-json "$tmp/i3.json" --smi-csv "$tmp/smi.csv" 2>/dev/null | jq_py 'd["run_meta"]')"
assert_contains "$got" '"gpus": "3x RTX 3090, 1x RTX 5090"'
assert_contains "$got" '"power_cap": "350 W / 230 W / 230 W / 575 W"'

# ---------------------------------------------------------------- 7. engine is an input; no-dump honesty
echo "--- 7. --engine is required; a missing dump is said, not emitted empty ---"
python3 "$RC_PY" --boot-log "$tmp/vllm.log" >/dev/null 2>&1 && fail "run_context.py ran without --engine (it must not classify, #1282)"
out="$(rc --engine vllm --boot-log "$tmp/empty.log" 2>"$tmp/err")"
assert_contains "$(cat "$tmp/err")" "startup dump not found"
assert_not_contains "$(jq_py 'd["run_meta"]' <<<"$out")" '"tp"'
out="$(rc --engine llamacpp --boot-log "$tmp/empty.log" --inspect-json "$tmp/i2.json" 2>/dev/null)"
assert_contains "$(jq_py 'd["server_defaults"]' <<<"$out")" "null"
assert_contains "$(jq_py 'd["run_meta"]' <<<"$out")" '"engine": "llamacpp v0.30.0"'
args="$(rc --engine vllm --boot-log "$tmp/vllm.log" --emit-args --no-server-defaults 2>/dev/null)"
assert_not_contains "$args" "--server-defaults"
assert_contains "$args" $'--run-meta\ntp=4'

# ---------------------------------------------------------------- 8. the wrapper
echo "--- 8. quality-test.sh hands both to benchlocal-cli ---"
bin="$tmp/bin"; mkdir -p "$bin"
cp "$tmp/vllm.log" "$tmp/boot.log"; cp "$tmp/i2.json" "$tmp/inspect.json"
cat > "$bin/docker" <<MOCK
#!/usr/bin/env bash
case "\$1" in
  inspect)
    for a in "\$@"; do case "\$a" in --format*|'{{'*) fmt="\$a" ;; esac; done
    case "\$2\$3" in
      *qengine-mock*)
        if [[ -n "\${fmt:-}" ]]; then
          case "\$*" in *Config.Image*) echo "ghcr.io/bpx03/qengine:1.3.5.9" ;; *RestartCount*) echo 0 ;; esac
        else cat "$tmp/qe-inspect.json"; fi
        exit 0 ;;
      *id-mock*)
        # #2084: started by bare image ID under a name with no engine prefix —
        # both the container name and Config.Image are silent on the engine.
        if [[ -n "\${fmt:-}" ]]; then
          case "\$*" in *Config.Image*) echo "sha256:feedfacedeadbeef00112233445566778899aabbccddeeff0011223344556677" ;; *RestartCount*) echo 0 ;; esac
        else cat "$tmp/id-inspect.json"; fi
        exit 0 ;;
    esac
    [[ "\$2" == "vllm-mock" || "\$3" == "vllm-mock" ]] || exit 1
    if [[ -n "\${fmt:-}" ]]; then
      case "\$*" in *Config.Image*) echo "vllm/vllm-openai:v0.30.0" ;; *RestartCount*) echo 0 ;; esac
    else cat "$tmp/inspect.json"; fi ;;
  logs)
    case "\$2" in qengine-mock|id-mock) cat "$tmp/qe-boot.log" ;; *) cat "$tmp/boot.log" ;; esac ;;
  *) exit 1 ;;
esac
MOCK
cat > "$bin/nvidia-smi" <<MOCK
#!/usr/bin/env bash
case "\$*" in *nvlink*) cat "$tmp/nvlink-off.txt" ;; *query-gpu*) cat "$tmp/smi.csv" ;; esac
MOCK
cat > "$bin/curl" <<MOCK
#!/usr/bin/env bash
for a in "\$@"; do case "\$a" in */v1/models)
  if [[ -f "$tmp/owned_by" ]]; then
    printf '{"data":[{"id":"mock-model","owned_by":"%s"}]}' "\$(cat "$tmp/owned_by")"
  else
    printf '{"data":[{"id":"mock-model"}]}'
  fi
  exit 0 ;; esac; done
exit 0
MOCK
cat > "$bin/benchlocal-cli" <<'MOCK'
#!/usr/bin/env bash
if [[ "${1:-}" == "run" && "${2:-}" == "--help" ]]; then
  [[ "${MOCK_OLD_BLC:-0}" == "1" ]] && { echo "--reasoning-effort"; exit 0; }
  echo "--reasoning-effort --run-meta --server-defaults"; exit 0
fi
printf '%s\n' "$@" > "${MOCK_ARGV}"
exit 0
MOCK
chmod +x "$bin"/*
qrun() {
  PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
    URL=http://mock MODEL=mock-model CONTAINER=vllm-mock bash "$WRAPPER" --quick "$@" 2>&1
}
: > "$tmp/argv"; out="$(qrun --sampling-from-server)"; argv="$(cat "$tmp/argv")"
assert_contains "$argv" $'--run-meta\ntp=4'
assert_contains "$argv" $'--run-meta\ngpus=2x RTX 3090'
assert_contains "$argv" $'--server-defaults\n{"temperature":0.7,'
assert_contains "$out" "[quality-test] rig (vllm): engine=vllm 0.30.0 · tp=4"
assert_contains "$out" "server defaults resolved from the vllm boot log"
# Server sampling is the default since #1579: a run with no sampling flag records the defaults too.
: > "$tmp/argv"; out="$(qrun)"; argv="$(cat "$tmp/argv")"
assert_contains "$argv" "--sampling-from-server"
assert_contains "$argv" $'--server-defaults\n{"temperature":0.7,'
: > "$tmp/argv"; out="$(qrun --pack-sampling)"; argv="$(cat "$tmp/argv")"
assert_contains "$argv" $'--run-meta\ntp=4'
assert_not_contains "$argv" "--sampling-from-server"
assert_not_contains "$argv" "--server-defaults"   # benchlocal-cli refuses it without --sampling-from-server
: > "$tmp/argv"; out="$(MOCK_OLD_BLC=1 qrun --sampling-from-server)"; argv="$(cat "$tmp/argv")"
assert_contains "$out" "predates --run-meta/--server-defaults (#1396)"
assert_not_contains "$argv" "--run-meta"
echo '{}' > "$tmp/resume.partial.jsonl"
: > "$tmp/argv"; out="$(PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
  URL=http://mock MODEL=mock-model CONTAINER=vllm-mock bash "$WRAPPER" --resume "$tmp/resume.partial.jsonl" 2>&1)"
argv="$(cat "$tmp/argv")"
[[ -n "$argv" ]] || fail "the --resume leg never reached benchlocal-cli — its assertion would be vacuous"
assert_not_contains "$argv" "--run-meta"            # the journal already holds the first session's values

# ---------------------------------------------------------------- 9. QEngine per-mode rows (#2030)
echo "--- 9. QEngine prints one sampling row per reasoning mode: the gate picks the row ---"
printf '%s\n' "QEngine 1.3.5.9 (build ee98bd10)" \
  "sampling defaults, thinking (when the request has none): temperature 1.00, top_p 0.95, top_k 20, min_p 0.00, presence_penalty 0.00" \
  "sampling defaults, non-thinking (when the request has none): temperature 0.70, top_p 0.80, top_k 20, min_p 0.00, presence_penalty 1.50" > "$tmp/qe-modes.log"
got="$(rc --engine qengine --boot-log "$tmp/qe-modes.log" --thinking on 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 1.0'
assert_contains "$got" '"presence_penalty": 0.0'
assert_contains "$got" 'thinking row'
assert_not_contains "$got" '0.7'
got="$(rc --engine qengine --boot-log "$tmp/qe-modes.log" --thinking off 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 0.7'
assert_contains "$got" '"top_p": 0.8'
assert_contains "$got" '"presence_penalty": 1.5'   # QEngine sets it server-side; vLLM/SGLang cannot
assert_contains "$got" 'non-thinking row'
assert_not_contains "$got" '1.00'
out="$(rc --engine qengine --boot-log "$tmp/qe-modes.log" 2>"$tmp/err")"
assert_contains "$(jq_py 'd["server_defaults"]' <<<"$out")" "null"    # gate unknown: never a guess
assert_contains "$(cat "$tmp/err")" "one sampling row per reasoning mode"
echo "--- 9b. the pre-1.3.5.3 mode-less line still resolves under either gate ---"
got="$(rc --engine qengine --boot-log "$tmp/qe.log" --thinking on 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 1.0'
# the single line has no mode, so the source names none (not "thinking row") and doesn't repeat itself
assert_contains "$got" '"source": "QEngine start-up line (sampling defaults for requests that send none)"'
got="$(rc --engine qengine --boot-log "$tmp/qe.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"source": "QEngine start-up line (sampling defaults for requests that send none)"'
echo "--- 9b'. only the OTHER mode's row (a trimmed or hand-made log): nothing claimed, a note, no crash ---"
printf '%s\n' "sampling defaults, non-thinking (when the request has none): temperature 0.70, top_p 0.80, top_k 20, min_p 0.00, presence_penalty 1.50" > "$tmp/qe-nt-only.log"
out="$(rc --engine qengine --boot-log "$tmp/qe-nt-only.log" --thinking on 2>"$tmp/err")"; code=$?
[[ $code -eq 0 ]] || fail "a missing thinking row must not crash run_context.py (rc=$code): $(tail -2 "$tmp/err")"
assert_contains "$(jq_py 'd["server_defaults"]' <<<"$out")" "null"
assert_contains "$(cat "$tmp/err")" "no thinking sampling row"
assert_not_contains "$(cat "$tmp/err")" "Traceback"
echo "--- 9c. presence_penalty is kept for QEngine only ---"
printf '%s\n' "[maya] sampling defaults from the config: temperature=1.0, top_p=1.0, presence_penalty=1.5" > "$tmp/maya-pp.log"
got="$(rc --engine strata --boot-log "$tmp/maya-pp.log" 2>/dev/null | jq_py 'd["server_defaults"]')"
assert_contains "$got" '"temperature": 1.0'
assert_not_contains "$got" 'presence_penalty'
echo "--- 9d. the wrapper hands the leg's gate to run_context (per-mode row recorded) ---"
printf '[{"Config":{"Image":"ghcr.io/bpx03/qengine:1.3.5.9","Env":["PATH=/usr/bin"]},"HostConfig":{"DeviceRequests":[{"Driver":"nvidia","Count":0,"DeviceIDs":["0","1"]}]}}]' > "$tmp/qe-inspect.json"
cp "$tmp/qe-modes.log" "$tmp/qe-boot.log"
: > "$tmp/argv"
out="$(PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
  URL=http://mock MODEL=mock-model CONTAINER=qengine-mock bash "$WRAPPER" --quick --enable-thinking 2>&1)"
argv="$(cat "$tmp/argv")"
[[ -n "$argv" ]] || fail "the qengine leg never reached benchlocal-cli — its assertion would be vacuous"
assert_contains "$argv" $'--server-defaults\n{"temperature":1.0,'
assert_not_contains "$argv" '"temperature":0.7'
: > "$tmp/argv"
out="$(PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
  URL=http://mock MODEL=mock-model CONTAINER=qengine-mock bash "$WRAPPER" --quick --no-thinking 2>&1)"
argv="$(cat "$tmp/argv")"
assert_contains "$argv" $'--server-defaults\n{"temperature":0.7,'
assert_contains "$argv" '"presence_penalty":1.5'

# ---------------------------------------------------------------- 10. owned_by types what name and image cannot (#2084)
echo "--- 10. #2084: container silent, image silent — /v1/models owned_by types the run ---"
printf '[{"Config":{"Image":"sha256:feedfacedeadbeef00112233445566778899aabbccddeeff0011223344556677","Env":["PATH=/usr/bin"]},"HostConfig":{"DeviceRequests":[{"Driver":"nvidia","Count":0,"DeviceIDs":["0","1"]}]}}]' > "$tmp/id-inspect.json"
# (a) positive: the endpoint declares QEngine; the run must be TYPED, not a guess.
printf '%s' 'QEngine 1.3.6 (build 444b2e4)' > "$tmp/owned_by"
: > "$tmp/argv"
out="$(PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
  URL=http://mock MODEL=mock-model CONTAINER=id-mock bash "$WRAPPER" --quick --enable-thinking 2>&1)"
argv="$(cat "$tmp/argv")"
[[ -n "$argv" ]] || fail "the id-mock leg never reached benchlocal-cli — its assertion would be vacuous"
assert_contains "$out" "[quality-test] rig (qengine):"
assert_contains "$argv" $'--server-defaults\n{"temperature":1.0,'
assert_not_contains "$out" "no engine recognised"
# (b) negative: an owned_by the resolver does not know stays unknown — with the note,
#     never silence (today a log reads as "looked and found nothing" when nothing was looked for).
printf '%s' 'MysteryServing 9.9' > "$tmp/owned_by"
: > "$tmp/argv"
out="$(PATH="${bin}:$PATH" MOCK_ARGV="$tmp/argv" PREFLIGHT_NO_AUTODETECT=1 \
  URL=http://mock MODEL=mock-model CONTAINER=id-mock bash "$WRAPPER" --quick --enable-thinking 2>&1)"
assert_contains "$out" "[run-context] no engine recognised"
# ...and only the note: the "could not resolve the server's defaults from the boot log" line would
# say a boot log was read when none was.
assert_not_contains "$out" "from the boot log"
assert_not_contains "$out" "rig (qengine)"
# (c) precedence: a run whose NAME types the engine never consults owned_by —
#     the same vllm-mock leg as §8 with a qengine owned_by planted to contradict it.
printf '%s' 'QEngine 1.3.6 (build 444b2e4)' > "$tmp/owned_by"
: > "$tmp/argv"; out="$(qrun --sampling-from-server)"; argv="$(cat "$tmp/argv")"
assert_contains "$out" "[quality-test] rig (vllm):"
assert_contains "$argv" $'--server-defaults\n{"temperature":0.7,'
rm -f "$tmp/owned_by"

if [[ "$fails" -gt 0 ]]; then
  echo "test-run-context: $fails failure(s)" >&2
  exit 1
fi
echo "test-run-context: ok"
