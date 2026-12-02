#!/usr/bin/env bash
# c3-test-tier: unit
# test-probes-autodetect — concurrency-probe.sh takes the URL from CONTAINER=, deep-context-probe.sh
# resolves MODEL from the endpoint, and compaction-probe.sh / spec-sweep.sh (no SLUG) find the running
# server, as the other serving scripts do (#1584, #372).
#
# Why this exists (2026-10-31): concurrency-probe.sh took its URL from URL= or the registry's default
# port, never from CONTAINER=, though the repo guide says CONTAINER= sets it. A run told
# CONTAINER=<the QEngine Flash-Next slug> probed the default port, and every request errored.
# deep-context-probe.sh refused to run at all without MODEL=.
#
#   1. club_url_for_container: the host port a container publishes on an engine port (docker stubbed);
#   2. concurrency-probe.sh with CONTAINER= and no URL= announces and uses that port; URL= still wins;
#   3. concurrency-probe.sh with NO URL=/CONTAINER= autodetects the running container and its port
#      (fails on the pre-autodetect tree), and --url to another server binds NO local container
#      (fails if autodetect runs before the argument loop — the #1590 class through the flag);
#   4. deep-context-probe.sh with no MODEL= asks the endpoint (a stub server) for it, and with no URL= finds the
#      running engine container's port, as the other serving scripts do;
#   5. compaction-probe.sh and spec-sweep.sh (no SLUG) with no URL= find that port too (they probed :8020
#      whatever was up); PREFLIGHT_NO_AUTODETECT=1 keeps the old default, and spec-sweep refuses a vLLM
#      server found that way (it needs SLUG) instead of sweeping it as llama.cpp;
#   6. concurrency-probe.sh SWEEP= + SLUG= (it reboots SLUG per N) probes SLUG's own port, not the
#      running container autodetect would bind (switch.sh tears that one down); URL= still wins.
# ⚠️ Against the pre-fix tree this must FAIL.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
fail() { echo "FAIL: test-probes-autodetect — $1" >&2; exit 1; }
pass() { echo "  ✓ $1"; }
tmp="$(mktemp -d)"
PIDS=()
cleanup() { for p in "${PIDS[@]+"${PIDS[@]}"}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$tmp"; }
trap cleanup EXIT

# docker: `ps --filter name=^NAME$ --format {{.Ports}}` answers for three fake containers; anything else
# fails like a docker with nothing running.
bin="$tmp/bin"; mkdir -p "$bin"
cat > "$bin/docker" <<'EOF'
#!/usr/bin/env bash
if [[ "$1" == ps ]]; then
  f=""; for a in "$@"; do case "$a" in name=*) f="$a" ;; esac; done
  # preflight's scan of running containers: one engine container, publishing the stub server's port
  if [[ -z "$f" && -n "${STUB_DEEP_PORT:-}" && "$*" == *"{{.Names}}|{{.Ports}}"* ]]; then
    echo "${STUB_DEEP_NAME:-deep-x}|0.0.0.0:${STUB_DEEP_PORT}->8000/tcp|vllm/vllm-openai:v0.34.0"; exit 0
  fi
  case "$f" in
    'name=^qengine-x$') echo "9393/tcp, 0.0.0.0:8198->8080/tcp, [::]:8198->8080/tcp" ;;
    'name=^strata-y$')  echo "127.0.0.1:8024->8080/tcp" ;;
    'name=^noport-z$')  echo "9393/tcp" ;;
  esac
  exit 0
fi
exit 1
EOF
chmod +x "$bin/docker"

# --- 1. club_url_for_container -----------------------------------------------------------
u() { PATH="$bin:$PATH" bash -c 'source scripts/lib/club-containers.sh; club_url_for_container "$1"' _ "$1"; }
[[ "$(u qengine-x)" == "http://localhost:8198" ]] || fail "qengine-x: got '$(u qengine-x)'"
[[ "$(u strata-y)" == "http://localhost:8024" ]] || fail "a 127.0.0.1-bound container: got '$(u strata-y)'"
[[ -z "$(u noport-z)" && -z "$(u none)" && -z "$(u missing)" ]] || fail "no engine port / none / missing must give nothing"
pass "club_url_for_container: the published engine port, nothing without one"

# --- 2. concurrency-probe.sh: CONTAINER= sets the URL ----------------------------------------
out="$(env -u URL PATH="$bin:$PATH" CONTAINER=qengine-x MODEL=m timeout 60 bash scripts/concurrency-probe.sh --sweep --dry --n 1 2>&1 || true)"
[[ "$out" == *"[concurrency-probe] URL=http://localhost:8198 (the port qengine-x publishes"* ]] \
  || { echo "$out" | head -20 >&2; fail "CONTAINER=qengine-x with no URL= did not use its port"; }
out="$(PATH="$bin:$PATH" URL=http://127.0.0.1:1 CONTAINER=qengine-x MODEL=m timeout 60 bash scripts/concurrency-probe.sh --sweep --dry --n 1 2>&1 || true)"
[[ "$out" != *"the port qengine-x publishes"* ]] || fail "an explicit URL= must win over CONTAINER="
pass "concurrency-probe.sh: CONTAINER= with no URL= probes that container's port; URL= still wins"

# --- 3. concurrency-probe.sh: endpoint autodetect, and --url outranks the running container ------
# Both cases run against the stub container `deep-x` publishing an engine port. Autodetect must
# run AFTER the argument loop: resolving it first made --url <other server> keep the locally
# bound container (the #1590 class through the flag — slots, VRAM scope, API key, logs).
free_port() { python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()'; }
# 3a. no URL=/CONTAINER= → the running container's port wins over the registry default.
#     Fails on the pre-autodetect tree, which probes :8020 and dies on the #818 slot FATAL.
APORT="$(free_port)"
out="$(env -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$APORT" MODEL=m timeout 60 \
  bash scripts/concurrency-probe.sh --sweep --dry --n 1 2>&1 || true)"
[[ "$out" == *"[autodetect] using running container=deep-x url=http://localhost:$APORT"* ]] \
  || { echo "$out" | head -20 >&2; fail "no URL=/CONTAINER=: the probe did not autodetect the running container and its port"; }
pass "concurrency-probe.sh: no URL=/CONTAINER= autodetects the running container and its port"
# 3b. --url to a server that container does NOT publish → host-only: no container bound.
#     Fails if autodetect runs before the argument loop: URL= is not yet set, so preflight
#     binds deep-x and the probe reads slots/VRAM/key from a container behind a different URL.
out="$(env -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$APORT" MODEL=m timeout 60 \
  bash scripts/concurrency-probe.sh --url "http://127.0.0.1:$(free_port)" --sweep --dry --n 1 2>&1 || true)"
[[ "$out" == *"host-only mode"* && "$out" != *"using running container=deep-x"* ]] \
  || { echo "$out" | head -20 >&2; fail "--url to another server must not bind the locally running container"; }
pass "concurrency-probe.sh: --url to another server binds no local container (host-only)"

# --- 4. deep-context-probe.sh: MODEL from the endpoint ------------------------------------
python3 -c '
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            b = json.dumps({"object": "list", "data": [{"id": "stub-model", "object": "model"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        else:
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
print(s.server_address[1], flush=True); s.serve_forever()' > "$tmp/port" 2>/dev/null </dev/null &
PIDS+=("$!")
port=""; for _ in $(seq 1 50); do port="$(head -1 "$tmp/port" 2>/dev/null || true)"; [[ -n "$port" ]] && break; sleep 0.1; done
[[ -n "$port" ]] || fail "the stub server did not start"
# MODE=sideways stops the script right after MODEL is settled, before it would run the probe itself.
set +e
out="$(env -u MODEL PATH="$bin:$PATH" URL="http://127.0.0.1:$port" MODE=sideways bash scripts/deep-context-probe.sh 2>&1)"; rc=$?
set -e
[[ "$out" == *"[deep-context] model=stub-model"* ]] || { echo "$out" >&2; fail "MODEL unset: not resolved from the endpoint"; }
[[ $rc -eq 2 && "$out" == *"MODE must be"* ]] || fail "expected the MODE refusal after MODEL resolved (rc=$rc)"
pass "deep-context-probe.sh: MODEL unset resolves to what the endpoint serves"
set +e
out="$(env -u MODEL -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$port" MODE=sideways bash scripts/deep-context-probe.sh 2>&1)"; rc=$?
set -e
[[ "$out" == *"[deep-context] model=stub-model (what http://localhost:$port serves"* ]] \
  || { echo "$out" >&2; fail "URL unset: the running container's port was not found"; }
pass "deep-context-probe.sh: URL unset finds the running engine container's port"

# --- 5. compaction-probe.sh and spec-sweep.sh: URL unset finds the running server ---------------
# compaction-probe execs its python probe right after the url= line; the stub serves no chat, so it ends there.
out="$(env -u MODEL -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$port" REPS=1 timeout 30 bash scripts/compaction-probe.sh 2>&1 || true)"
[[ "$out" == *"[compaction] url=http://localhost:$port model=stub-model"* ]] \
  || { echo "$out" | head -8 >&2; fail "compaction-probe.sh: URL unset did not find the running container's port"; }
out="$(env -u MODEL -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$port" PREFLIGHT_NO_AUTODETECT=1 REPS=1 timeout 30 bash scripts/compaction-probe.sh 2>&1 || true)"
[[ "$out" != *"localhost:$port"* ]] || fail "compaction-probe.sh: PREFLIGHT_NO_AUTODETECT=1 must keep the default port"
pass "compaction-probe.sh: URL unset finds the running engine container's port; PREFLIGHT_NO_AUTODETECT=1 keeps the default"
out="$(env -u URL -u CONTAINER -u SLUG PATH="$bin:$PATH" STUB_DEEP_PORT="$port" SWEEP_N="0 2" SWEEP_DRY=1 bash scripts/spec-sweep.sh 2>&1 || true)"
[[ "$out" == *"[spec-sweep] engine=llamacpp url=http://localhost:$port "* ]] \
  || { echo "$out" | head -8 >&2; fail "spec-sweep.sh (no SLUG): URL unset did not find the running container's port"; }
set +e
out="$(env -u URL -u CONTAINER -u SLUG PATH="$bin:$PATH" STUB_DEEP_PORT="$port" STUB_DEEP_NAME=vllm-x SWEEP_N="0 2" SWEEP_DRY=1 bash scripts/spec-sweep.sh 2>&1)"; rc=$?
set -e
[[ $rc -eq 2 && "$out" == *"vllm sweeps need SLUG"* ]] \
  || { echo "$out" | head -8 >&2; fail "spec-sweep.sh (no SLUG) found a vLLM server: it must refuse, not sweep it as llama.cpp (rc=$rc)"; }
out="$(env -u URL -u CONTAINER -u SLUG PATH="$bin:$PATH" STUB_DEEP_PORT="$port" PREFLIGHT_NO_AUTODETECT=1 SWEEP_N="0 2" SWEEP_DRY=1 bash scripts/spec-sweep.sh 2>&1 || true)"
[[ "$out" == *"url=http://localhost:8020 "* ]] || fail "spec-sweep.sh: PREFLIGHT_NO_AUTODETECT=1 must keep :8020"
pass "spec-sweep.sh (no SLUG): URL unset finds the running server and its family; PREFLIGHT_NO_AUTODETECT=1 keeps :8020"

# --- 6. concurrency-probe.sh SWEEP= + SLUG=: the slug's own port, not the running container -----
# SWEEP reboots SLUG once per N, so whatever runs now is torn down at the first boot. Autodetect bound
# it (or :8020 stood), and every N waited on and probed an endpoint the sweep never booted.
# qengine/qwen38-27b-dual is on :8197 in the registry; the stub runs `deep-x` on another port.
out="$(env -u URL -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$APORT" MODEL=m SWEEP="1 2" \
  SLUG=qengine/qwen38-27b-dual SWEEP_DRY=1 timeout 60 bash scripts/concurrency-probe.sh 2>&1 || true)"
[[ "$out" == *"[sweep] slug=qengine/qwen38-27b-dual url=http://localhost:8197 "* ]] \
  || { echo "$out" | head -20 >&2; fail "SWEEP=+SLUG= must probe the slug's own port (:8197)"; }
[[ "$out" != *"using running container=deep-x"* ]] || fail "SWEEP=+SLUG= must not bind the running container it will tear down"
out="$(env -u CONTAINER PATH="$bin:$PATH" STUB_DEEP_PORT="$APORT" MODEL=m SWEEP="1" URL=http://127.0.0.1:9 \
  SLUG=qengine/qwen38-27b-dual SWEEP_DRY=1 timeout 60 bash scripts/concurrency-probe.sh 2>&1 || true)"
[[ "$out" == *"url=http://127.0.0.1:9 "* ]] || { echo "$out" | head -10 >&2; fail "SWEEP=+SLUG= with URL= must keep the pinned URL"; }
pass "concurrency-probe.sh SWEEP=+SLUG=: the slug's registry port, not the running container; URL= still wins"

echo "test-probes-autodetect: ok"
