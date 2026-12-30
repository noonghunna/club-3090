#!/usr/bin/env bash
# c3-test-tier: unit
#
# Guard: a server that answers /props is not llama.cpp until nothing names another engine.
#
# Why this exists: QEngine serves a llama.cpp-style GET /props from 1.3.1. verify-full.sh and
# verify-stress.sh took any /props answer as llama.cpp unless a container name or image said
# otherwise, so a host-run QEngine (CONTAINER=none) was classified llamacpp. And bench.sh's
# capture (cap_kv_type) inferred llama.cpp's default KV type, "f16", from a /props answer, so every
# QEngine bench from 1.3.1 on, container or not, reported f16 for an engine whose only KV format is
# FP8 e4m3 (seen in #1870's report). The server's own name, /v1/models owned_by, now decides first.
# Strata and Project Maya send no owned_by; their /props build_info ("Strata <version>") names them, so a
# host-run Maya read as llama.cpp in verify-full and report.sh, and bench.sh gave it llama.cpp's f16 (#1915).
# bench.sh names a host engine only from build_info (bench_endpoint_kind): its unknown paths were tuned for a
# host-run llama.cpp and vLLM, so their owned_by is deliberately not read there.
#
# Drives the real functions against a stub server: detect_engine() extracted from both scripts with
# CONTAINER=none, report.sh's report_endpoint_kind, and cap_kv_type from scripts/lib/capture.sh.
# ⚠️ Must FAIL against the pre-fix tree.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"; PIDS=()
trap 'for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; rm -rf "$TMP"' EXIT
FAIL=0
ok()  { printf "  \033[32m✓\033[0m %s\n" "$1"; }
bad() { printf "  \033[31m✗\033[0m %s\n" "$1"; printf "    expected=%s got=%s\n" "$2" "$3"; FAIL=1; }
check() { [[ "$2" == "$3" ]] && ok "$1" || bad "$1" "$2" "$3"; }

# stub <var> <owned_by or ""> [build_info] — start a server with a llama.cpp-style /props (QEngine 1.3.1's
# shape; with build_info, Strata's and Maya's) and /v1/models, and put its port in <var>. Runs in this shell (never as "$(stub …)"), so the PID reaches
# the EXIT trap (test-tests-stub-lifecycle).
stub() {
  local port
  port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
  python3 - "$port" "$2" "${3:-}" <<'PY' >/dev/null 2>&1 &
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, owned, build = int(sys.argv[1]), sys.argv[2], sys.argv[3]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/props":
            body = {"model_alias": "m", "total_slots": 32, "default_generation_settings": {"n_ctx": 262144}}
            if build:
                body["build_info"] = build
        elif self.path == "/v1/models":
            card = {"id": "m", "object": "model"}
            if owned:
                card["owned_by"] = owned
            body = {"object": "list", "data": [card]}
        else:
            self.send_response(404); self.end_headers(); return
        b = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        self.send_response(404); self.end_headers()
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
  PIDS+=($!)
  for _ in $(seq 1 50); do curl -sf -m 1 "http://127.0.0.1:$port/props" >/dev/null 2>&1 && break; sleep 0.1; done
  printf -v "$1" '%s' "$port"
}

stub QE qengine; stub LC llamacpp; stub NONAME ""
stub MAYA "" "Strata ds4-0.1"; stub LCBUILD "" "b10454-4df29be4f"

echo "== 1. detect_engine, host-run (CONTAINER=none)"
for script in verify-full.sh verify-stress.sh; do
  for case in "qengine $QE qengine" "llamacpp $LC llamacpp" "no-owned_by $NONAME llamacpp" \
              "maya-build_info $MAYA strata" "llamacpp-build_info $LCBUILD llamacpp"; do
    set -- $case
    got="$(bash -c 'source "$1/scripts/lib/engine-kind.sh"
      eval "$(sed -n "/^detect_engine() {/,/^}/p" "$1/scripts/$2")"
      URL="http://127.0.0.1:$3" CONTAINER=none MODEL=m detect_engine' _ "$ROOT" "$script" "$2" 2>/dev/null)"
    check "$script: /props + owned_by '$1' -> $3" "$3" "$got"
  done
done

echo "== 2. cap_kv_type (bench.sh's KV capture)"
kv() {  # <port> <argv> <kind>
  bash -c 'source "$1/scripts/lib/capture.sh"; URL="http://127.0.0.1:$2"; CAP_LOG=""
    cap_kv_type "$3" "$4" 2>/dev/null || echo UNAVAILABLE' _ "$ROOT" "$1" "$2" "$3"
}
check "QEngine, kind from owned_by -> fp8_e4m3" "fp8_e4m3 (QEngine's Qwen engines: their only KV format)" \
  "$(kv "$QE" "python3 server/app.py --model /app/models/Qwen3.8-27B-INT4" "")"
check "QEngine, kind from the caller -> fp8_e4m3" "fp8_e4m3 (QEngine's Qwen engines: their only KV format)" \
  "$(kv "$QE" "python3 server/app.py --model /app/models/Qwen3.8-27B-INT4" qengine)"
# QEngine 1.6.0 added an Inkling-2-Mini engine whose K and V are bf16 (INT8 from 2.7.3); every Inkling bench said
# fp8_e4m3 until the label asked which engine served. Its boot log says so first; with no log, the model folder.
check "QEngine Inkling, no log -> both defaults, from the model folder" \
  "int8 from QEngine 2.7.3, bf16 before (its Inkling engine's default; source: the model folder in argv)" \
  "$(kv "$QE" "python3 server/app.py --model /app/models/Inkling-2-Mini --served-name inkling-2-mini" qengine)"
kvlog() {  # <port> <argv> <kind> <log file>
  bash -c 'source "$1/scripts/lib/capture.sh"; URL="http://127.0.0.1:$2"; CAP_LOG="$5"
    cap_kv_type "$3" "$4" 2>/dev/null || echo UNAVAILABLE' _ "$ROOT" "$1" "$2" "$3" "$4"
}
printf '%s\n' "[ink] server pool: 2 slots, 124928 rows (7.26 GB free after the weights; drafter on)" \
  "inkling: K/V pool 124928 rows for 2 slots (every row that fits), context per conversation 124896 tokens, drafter on, 34.1 KB per row" \
  > "$TMP/qe-inkling.log"
printf '%s\n' "KV pool: 538624 tokens shared by 16 sequence slots (max context 262144)" > "$TMP/qe-qwen.log"
cat "$TMP/qe-qwen.log" "$TMP/qe-inkling.log" > "$TMP/qe-both.log"
check "QEngine Inkling up to 2.7.2, its boot log -> bf16, whatever the folder is called" \
  "bf16 (QEngine's Inkling engine; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-inkling.log")"
check "QEngine Qwen, its boot log -> fp8_e4m3" \
  "fp8_e4m3 (QEngine's Qwen engines: their only KV format; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/Inkling-2-Mini" qengine "$TMP/qe-qwen.log")"
check "QEngine, a log with two boots -> the last boot's engine" \
  "bf16 (QEngine's Inkling engine; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-both.log")"
# From 2.7.3 --kv-bits changes the format and three engines print the one they run (lines from real 2.7.3 starts;
# mistral5's from its source): the label is that line's, not the engine's old default.
ink273() { printf '%s\n' "[ink] K/V cache $1; 18752 bytes a token on this card (BF16 34880), the pool holds 229376 tokens. Sliding layers BF16" \
  "inkling: K/V pool 229376 rows for 8 slots (every row that fits), context per conversation 229344 tokens, drafter on, 18.3 KB per row"; }
ink273 "int8: 8 bits, a scale a row, rotated" > "$TMP/qe-ink-int8.log"
ink273 "bf16: BF16, as the model computes it" > "$TMP/qe-ink-bf16.log"
echo "[glimmer] K/V cache: window layers INT8, global layers 4 bits (GLIMMER_KV=8, the default)" > "$TMP/qe-glimmer.log"
echo "mistral5: K/V cache with 8 bits (FP8, as published): 4752 bytes a token in all attention layers, and 1188 for the index keys (M5_KV_BITS)" > "$TMP/qe-m5.log"
for row in "ink-int8|int8 (QEngine's Inkling engine; source: boot log)" "ink-bf16|bf16 (QEngine's Inkling engine; source: boot log)" \
           "glimmer|window layers INT8, global layers 4 bits (QEngine's Glimmer engine; source: boot log)" \
           "m5|8 bits (FP8, as published) (QEngine's Mistral 5 engine; source: boot log)"; do
  check "QEngine 2.7.3, ${row%%|*}: the format its own start line names" "${row#*|}" \
    "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-${row%%|*}.log")"
done
# QEngine 2.5.0 added a DeepSeek-V4.1-Flash engine (libqdsv4) whose compressed K/V pool is bf16; its benches
# said fp8_e4m3 (the Qwen label) because its boot log has neither line above. It prints "[dsv4] engine ready in".
printf '%s\n' "[dsv4] engine ready in 54 s; context 262144" \
  "[dsv4] request: prompt 70, reused 0 (none), completion 83, prefill 0.544 s; archive 2 conversations 0.05 GB; KV pool: 0 parked in VRAM 0 MB/card" \
  > "$TMP/qe-dsv4.log"
cat "$TMP/qe-qwen.log" "$TMP/qe-dsv4.log" > "$TMP/qe-qwen-then-dsv4.log"
cat "$TMP/qe-dsv4.log" "$TMP/qe-qwen.log" > "$TMP/qe-dsv4-then-qwen.log"
check "QEngine DeepSeek, its boot log -> bf16, whatever the folder is called" \
  "bf16 (QEngine's DeepSeek-V4.1-Flash engine: its only KV format; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-dsv4.log")"
check "QEngine DeepSeek, no log -> bf16 from the club's /app/models/dsv4 mount" \
  "bf16 (QEngine's DeepSeek-V4.1-Flash engine: its only KV format; source: the model folder in argv)" \
  "$(kv "$QE" "python3 server/app.py --model /app/models/dsv4/UD-IQ2_XXS --served-name deepseek-v4.1-flash-1214" qengine)"
check "QEngine, a Qwen boot then a DeepSeek boot -> the last boot's engine (bf16)" \
  "bf16 (QEngine's DeepSeek-V4.1-Flash engine: its only KV format; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-qwen-then-dsv4.log")"
check "QEngine, a DeepSeek boot then a Qwen boot -> the last boot's engine (fp8_e4m3)" \
  "fp8_e4m3 (QEngine's Qwen engines: their only KV format; source: boot log)" \
  "$(kvlog "$QE" "python3 server/app.py --model /app/models/m" qengine "$TMP/qe-dsv4-then-qwen.log")"
check "QEngine, a folder merely NAMED like dsv4 -> still the Qwen label (whole path component only)" \
  "fp8_e4m3 (QEngine's Qwen engines: their only KV format)" \
  "$(kv "$QE" "python3 server/app.py --model /app/models/notdsv4x/Qwen3.8-27B" qengine)"
check "llama.cpp with no KV flag -> its f16 default (unchanged)" "f16 (engine default; no -ctk/-ctv in argv)" \
  "$(kv "$LC" "llama-server -m /m/x.gguf -ngl 99" "")"
check "a family that names another engine -> no f16 guess" "UNAVAILABLE" \
  "$(kv "$NONAME" "python3 -m some.server" exllamav3)"
check "an argv KV flag still wins" "q8_0 (source: argv)" \
  "$(kv "$QE" "llama-server -m x.gguf -ctk q8_0" "")"
check "host-run Maya, kind from /props build_info -> no f16 guess" "UNAVAILABLE" \
  "$(kv "$MAYA" "python3 serve/server.py --engine maya --config /data/x.json" "")"

echo "== 3. report.sh's report_endpoint_kind (CONTAINER=none)"
rk() {  # <url>
  bash -c 'source "$1/scripts/lib/engine-kind.sh"
    eval "$(sed -n "/^report_endpoint_kind() {/,/^}/p" "$1/scripts/report.sh")"
    report_endpoint_kind "$2"' _ "$ROOT" "$1" 2>/dev/null
}
check "Maya: /props build_info -> strata" strata "$(rk "http://127.0.0.1:$MAYA")"
check "Maya, a URL ending in /v1 -> strata" strata "$(rk "http://127.0.0.1:$MAYA/v1")"
check "QEngine: owned_by -> qengine" qengine "$(rk "http://127.0.0.1:$QE")"
check "llama.cpp: owned_by -> llamacpp" llamacpp "$(rk "http://127.0.0.1:$LC")"
check "nothing names it -> unknown (no guess)" unknown "$(rk "http://127.0.0.1:$NONAME")"

echo "== 4. bench.sh's bench_endpoint_kind (CONTAINER=none)"
bk() {  # <url>
  bash -c 'source "$1/scripts/lib/engine-kind.sh"
    eval "$(sed -n "/^bench_endpoint_kind() {/,/^}/p" "$1/scripts/bench.sh")"
    bench_endpoint_kind "$2"' _ "$ROOT" "$1" 2>/dev/null
}
check "Maya: /props build_info -> strata" strata "$(bk "http://127.0.0.1:$MAYA")"
check "Maya, a URL ending in /v1 -> strata" strata "$(bk "http://127.0.0.1:$MAYA/v1")"
check "llama.cpp (owned_by only) -> unknown, as before" unknown "$(bk "http://127.0.0.1:$LC")"
check "a llama.cpp build string -> unknown, as before" unknown "$(bk "http://127.0.0.1:$LCBUILD")"

if (( FAIL )); then echo "test-engine-detection-props: FAIL"; exit 1; fi
echo "test-engine-detection-props: ok"
