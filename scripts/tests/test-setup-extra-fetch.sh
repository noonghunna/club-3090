#!/usr/bin/env bash
# c3-test-tier: unit
# test-setup-extra-fetch — a weights entry's `extra_fetch:` script runs after the download,
# and a failure in it never costs the user the model (DeepSeek-1214's image encoder).
#
# WHY: QEngine reads that model's image encoder from vision/vision.safetensors, which no repo
# holds: fetch_ds1214_vision.py cuts it out of DeepSeek's 300 GB checkpoint. On the rig the file
# is already there, so the path new users take never runs here by itself.
#   1. every `extra_fetch:` names a script that exists, and weights.py hands it to setup.sh;
#   2. setup.sh runs it for the main weights and for a companion; a failing script warns, prints
#      the command to run again, and the setup carries on;
#   3. the fetcher, against a small fake hub: only the wanted tensors, sorted, in a valid file;
#      a 502 is retried; a wrong SHA-256, a missing repo or a short answer leaves no file; a file
#      that is there is kept, ours without a single request.
# Offline: the hub is a server on 127.0.0.1.
set -euo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: test-setup-extra-fetch — $1" >&2; exit 1; }
pass() { echo "  ✓ $1"; }

# --- 1. the catalog ---------------------------------------------------------------------------
python3 - <<'PY' || fail "an extra_fetch: doesn't resolve (see above)"
import glob, os, subprocess, sys, yaml
n = 0
for p in sorted(glob.glob("scripts/lib/profiles/models/*.yml")):
    d = yaml.safe_load(open(p, encoding="utf-8"))
    for v, m in (d.get("weights") or {}).items():
        f = m.get("extra_fetch") if isinstance(m, dict) else None
        if not f:
            continue
        n += 1
        if "/" in f or not os.path.isfile(f"scripts/lib/profiles/{f}"):
            sys.exit(f"{p}: {v}: extra_fetch: {f} is not a script in scripts/lib/profiles/")
        out = subprocess.run([sys.executable, "scripts/lib/profiles/weights.py", "entry", f"{d['id']}:{v}"],
                             capture_output=True, text=True).stdout
        if f"WEIGHT_EXTRA_FETCH={f}" not in out:
            sys.exit(f"weights.py entry {d['id']}:{v} doesn't print WEIGHT_EXTRA_FETCH={f}")
if not n:
    sys.exit("no weights entry has an extra_fetch: the search is wrong, not the tree")
PY
pass "every extra_fetch: names a script that exists, and weights.py prints it"

# --- 2. setup.sh ------------------------------------------------------------------------------
for f in run_extra_fetch weights_root download_weight_key; do
  awk -v f="$f" 'index($0, f "() {") == 1 {on=1} on{print} on&&/^}$/{exit}' scripts/setup.sh
done > "$T/fn.sh"
[[ "$(command grep -c '^}$' "$T/fn.sh")" -eq 3 ]] || fail "could not extract the three functions from setup.sh"
mkdir -p "$T/root/scripts/lib/profiles"
cat > "$T/root/scripts/lib/profiles/fake.py" <<'PY'
import os, sys
print("fetched into " + sys.argv[1]); sys.exit(int(os.environ.get("FAKE_RC", "0")))
PY
run() { ROOT_DIR="$T/root" MODEL_DIR="$T/my models" bash -c 'set -euo pipefail; source scripts/lib/model-dirs.sh; source "$1"; shift; "$@"; echo carried-on' _ "$T/fn.sh" "$@" 2>&1; }
out="$(run run_extra_fetch fake.py set)" && [[ "$out" == "fetched into $T/my models/set"$'\n'"carried-on" ]] || fail "a working script: $out"
out="$(FAKE_RC=1 run run_extra_fetch fake.py set)" || fail "a failing script stopped the setup: $out"
[[ "$out" == *carried-on && "$out" == *"python3 "*"/fake.py "*'my\ models/set'* ]] || fail "a failing script must print the command to run again: $out"
out="$(run run_extra_fetch "" set)"; [[ "$out" == carried-on ]] || fail "an entry without extra_fetch ran something: $out"
cat >> "$T/fn.sh" <<'SH'
load_weight_recipe() { WEIGHT_REPO=r WEIGHT_SUBDIR=sub WEIGHT_FILES="" WEIGHT_VERIFY_GLOB="*" WEIGHT_EXTRA_FETCH=fake.py; }
_hf_download_repo() { echo download; }; _verify_downloaded_files() { echo verify; }
SH
out="$(run download_weight_key k)"; [[ "$(command grep -xE 'download|verify|fetched into .*' <<<"$out" | cut -d' ' -f1 | tr '\n' ' ')" == "download verify fetched " ]] \
  || fail "a companion's extra_fetch must run after its download and check: $out"
# the main weights take the same two steps outside a function: the call must follow their check
[[ "$(command grep -A1 -xF '_verify_downloaded_files "${MODEL_REPO}" "${MODEL_SUBDIR}" "${VERIFY_GLOB}" "${MODEL_REVISION:-main}"' scripts/setup.sh | tail -1)" == 'run_extra_fetch "${MODEL_EXTRA_FETCH:-}" "${MODEL_SUBDIR}"' ]] \
  || fail "setup.sh doesn't run the main weights' extra_fetch right after checking them"
pass "setup.sh runs it for main weights and companions; a failure warns, says how to retry, and carries on"

# --- 3. the fetcher ---------------------------------------------------------------------------
FETCH_RETRY_WAIT_S=0 python3 - "$T" <<'PY' || fail "fetch_ds1214_vision.py (see above)"
import hashlib, http.server, json, os, struct, sys, threading
sys.path.insert(0, "scripts/lib/profiles")
import fetch_ds1214_vision as F
T = sys.argv[1]

def shard(tensors):
    head, body = {}, b""
    for k, data in tensors:
        head[k] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    h = json.dumps(head).encode()
    return struct.pack("<Q", len(h)) + h + body

A = [("layers.0.mlp.gate.weight", b"no" * 9), ("vision.blocks.1", b"V1" * 40), ("layers.0.mlp.gate.bias_vl", b"BB")]
B = [("aligner.x", b"AL" * 7), ("embed.weight", b"no"), ("image_newline", b"NL"), ("mtp.0.gate.bias_vl", b"MM"), ("vision.blocks.0", b"V0" * 33)]
want = dict(sorted(x for x in A + B if x[1][:2] != b"no"))
files = {"a.safetensors": shard(A), "b.safetensors": shard(B)}
files["model.safetensors.index.json"] = json.dumps({"weight_map": {**{k: "a.safetensors" for k, _ in A}, **{k: "b.safetensors" for k, _ in B}}}).encode()
seen, mode = [], {"fail": 0, "status": 502, "short": False}

class Hub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        seen.append(self.path)
        base = f"/{F.REPO}/resolve/{F.REVISION}/"
        code, body = 200, files.get(self.path[len(base):]) if self.path.startswith(base) else None
        if mode["fail"] > 0:
            mode["fail"] -= 1; code, body = mode["status"], b""
        elif body is None:
            code, body = 404, b""
        elif self.headers.get("Range"):
            a, b = self.headers["Range"][6:].split("-"); code, body = 206, body[int(a):int(b) + 1]
            if mode["short"]: body = body[:-1]
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{srv.server_address[1]}"

def case(name, rc, there, sha=None, before=None, size=None, **m):
    d = os.path.join(T, name); os.makedirs(d); out = os.path.join(d, F.OUT); seen.clear()
    mode.update({"fail": 0, "status": 502, "short": False}, **m)
    F.SHA256, F.SIZE = sha or "0" * 64, size or 1
    if before is not None:
        os.makedirs(os.path.dirname(out)); open(out, "wb").write(before)
    got = F.main(["x", d])
    left = os.listdir(os.path.dirname(out)) if os.path.isdir(os.path.dirname(out)) else []
    assert got == rc, f"{name}: exit {got}, expected {rc}"
    assert left == (["vision.safetensors"] if there else []), f"{name}: left {left}"
    return open(out, "rb").read() if there else None

good = b"".join(F.build())
n = struct.unpack("<Q", good[:8])[0]; head = json.loads(good[8:8 + n]); body = good[8 + n:]
assert n % 8 == 0 and list(head) == list(want), f"tensors {list(head)}"
assert {k: body[slice(*v["data_offsets"])] for k, v in head.items()} == want, "a tensor's bytes are wrong"
sha = hashlib.sha256(good).hexdigest()
assert case("clean", 0, True, sha) == good
assert case("flaky-502", 0, True, sha, fail=2) == good
case("wrong-sha", 1, False)
case("missing-repo", 1, False, sha, fail=99, status=404); assert len(seen) == 1, f"a 404 was retried: {len(seen)} requests"
case("short-answer", 1, False, sha, short=True)
assert case("ours-there", 0, True, sha, before=good, size=len(good)) == good and not seen, "asked the hub for a file that is there"
assert case("someone-elses", 0, True, sha, before=b"mine", size=len(good)) == b"mine" and not seen, "overwrote a file that isn't ours"
assert F.main(["x", os.path.join(T, "no-such-folder")]) == 1 and F.main(["x"]) == 1
PY
pass "the fetcher: the right tensors in a valid file; 502 retried; wrong hash, 404 or a short answer leaves nothing; an existing file is kept"
echo "test-setup-extra-fetch: ok"
