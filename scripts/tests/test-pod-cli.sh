#!/usr/bin/env bash
# c3-test-tier: unit
# test-pod-cli.sh — scripts/pod.sh + the estate_cli pod verbs
# (#610 Phase A′). Runs hardware-free via CLUB3090_FAKE_GPUS (kv-calc prices
# by card NAME, no real GPU needed) so CI exercises the full lifecycle:
#   create (with D1 fit) · count!=TP hard-reject · GPU-collision reject ·
#   list --json · status · rm · the index-based estate file.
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

# Two fake RTX 3090s so a TP=2 slug fits and a TP=1 slug leaves GPU 0 free.
export CLUB3090_FAKE_GPUS='0:NVIDIA GeForce RTX 3090:24576:8.6,1:NVIDIA GeForce RTX 3090:24576:8.6'
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
EST="$TMP/estate.yml"
CL=(bash scripts/pod.sh)

fail() { echo "FAIL: $*" >&2; exit 1; }

# 1. create a TP=1 pod on GPU 1 — must fit + write the file.
"${CL[@]}" create chat --gpus 1 --slug vllm/minimal --file "$EST" >/dev/null 2>&1 \
  || fail "create chat (TP=1 on GPU 1) should succeed"
[[ -f "$EST" ]] || fail "estate file not written"
grep -q 'name: chat' "$EST" || fail "chat not in estate file"
# Indices stay index-based in the file (UUIDs resolved at boot, #610 Phase A).
grep -qE '^\s*-\s*1\s*$' "$EST" || fail "estate file should store index-based gpus"

# 2. D1: count != compose TP -> hard reject (vllm/dual is TP=2).
if "${CL[@]}" create bad --gpus 1 --slug vllm/dual --file "$EST" >/dev/null 2>&1; then
  fail "create with 1 GPU for a TP=2 slug must be rejected (D1)"
fi
err="$("${CL[@]}" create bad --gpus 1 --slug vllm/dual --file "$EST" 2>&1 || true)"
grep -q 'TP=2' <<<"$err" || fail "D1 rejection should name the TP mismatch (got: $err)"

# 3. GPU collision -> validate_estate reject (GPU 1 already claimed by chat).
if "${CL[@]}" create chat2 --gpus 1 --slug vllm/minimal --file "$EST" >/dev/null 2>&1; then
  fail "second pod on the same GPU must be rejected"
fi

# 4. list --json: one pod, GPU 0 free.
json="$("${CL[@]}" list --json --file "$EST" 2>/dev/null)"
python3 - "$json" <<'PY' || exit 1
import json, sys
d = json.loads(sys.argv[1])
assert len(d["pods"]) == 1, d
assert d["pods"][0]["name"] == "chat", d
assert d["free_gpus"] == [0], d
assert d["claimed_gpus"] == [1], d
print("  list --json ok")
PY

# 5. status (nothing running) -> down, placement unknown, valid --json shape.
sjson="$("${CL[@]}" status --json --file "$EST" 2>/dev/null)"
python3 - "$sjson" <<'PY' || exit 1
import json, sys
d = json.loads(sys.argv[1])
c = d["pods"][0]
assert c["running"] is False, c
assert c["placement"]["placement"] == "unknown", c
assert set(c["placement"]) == {"requested", "actual", "placement"}, c
print("  status --json ok")
PY

# 6. a second, non-colliding pod on GPU 0 succeeds.
"${CL[@]}" create chat0 --gpus 0 --slug vllm/minimal --file "$EST" >/dev/null 2>&1 \
  || fail "create chat0 on the free GPU 0 should succeed"

# 7. rm removes it from the plan.
"${CL[@]}" rm chat0 --file "$EST" >/dev/null 2>&1 || fail "rm chat0 should succeed"
grep -q 'name: chat0' "$EST" && fail "chat0 still in estate file after rm"

# 8. create --up (#1939, c3's Catalog "Add as pod"): ONE command that creates the
#    pod, then boots just that pod, with the estate file forwarded to both. A stub
#    estate CLI (ESTATE_HELPER, which launch.sh honours too) logs each call and
#    exits, so nothing boots.
STUB="$TMP/estate-stub.py"
cat > "$STUB" <<'PY'
import os, sys
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
sys.exit(int(os.environ.get("STUB_CREATE_RC", "0")) if sys.argv[1:2] == ["create"] else 0)
PY
export STUB_LOG="$TMP/stub.log"
: > "$STUB_LOG"
ESTATE_HELPER="$STUB" "${CL[@]}" create pal --gpus 0 --slug vllm/minimal --port 8099 --up --file "$EST" >/dev/null 2>&1 \
  || fail "create --up should create, then boot"
want="create pal --gpus 0 --slug vllm/minimal --port 8099 --file $EST
boot --only pal --file $EST"
[[ "$(cat "$STUB_LOG")" == "$want" ]] \
  || fail "create --up must call create (without --up), then boot --only pal with the same --file; got: $(cat "$STUB_LOG")"
# A create that fails boots nothing, and its failure is the exit code.
: > "$STUB_LOG"
if STUB_CREATE_RC=1 ESTATE_HELPER="$STUB" "${CL[@]}" create pal --gpus 0 --slug vllm/minimal --up --file "$EST" >/dev/null 2>&1; then
  fail "create --up must fail when the create fails"
fi
[[ "$(cat "$STUB_LOG")" == "create pal --gpus 0 --slug vllm/minimal --file $EST" ]] \
  || fail "a failed create must not boot; got: $(cat "$STUB_LOG")"
# Without --up, create is one create and nothing else.
: > "$STUB_LOG"
ESTATE_HELPER="$STUB" "${CL[@]}" create pal --gpus 0 --slug vllm/minimal --file "$EST" >/dev/null 2>&1 \
  || fail "a plain create through the stub should succeed"
[[ "$(cat "$STUB_LOG")" == "create pal --gpus 0 --slug vllm/minimal --file $EST" ]] \
  || fail "a plain create must not boot; got: $(cat "$STUB_LOG")"
# --up needs the name first (it is what the boot names).
if ESTATE_HELPER="$STUB" "${CL[@]}" create --gpus 0 --slug vllm/minimal pal --up >/dev/null 2>&1; then
  fail "create --up with the name not first must be refused"
fi

echo "PASS: pod.sh create/list/status/rm + D1 count!=TP + GPU-collision rejects (fake-GPU) + create --up"
