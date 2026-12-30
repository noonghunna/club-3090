#!/usr/bin/env bash
# c3-test-tier: catalog
# test-steering — QEngine steering vectors: the catalogue, the files, the STEERING setting on
# every QEngine compose, the launch check, and the labels that keep a steered run out of the
# catalogue's numbers (docs/engines/QENGINE.md → Activation steering).
#
# WHY each part:
#   1. a vector fits one model. A wrong name in the catalogue makes QEngine refuse to start,
#      so every slug of a vector's models must pass the engine's own name rule.
#   2. the setting is one shell block copied into every QEngine compose: a copy that drifts
#      would steer, or stay unsteered, on one slug only.
#   3. `get` and `remove` work next to the user's own files, which they must never touch.
#   4. a launch that can't be steered as asked is refused while the running model is still up.
#   5. a steered run must not become a record, a baseline or a BENCHMARKS.md row.
# Offline: the hub and the engine are servers on 127.0.0.1; docker is a shim.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
while IFS= read -r _v; do unset "$_v"; done < <(compgen -e | command grep -E '^(STEERING|QE_.*|MODEL_DIR|FORCE|WITH_STEERING|SKIP_MODEL|ENGINE_API_KEY|CLUB_ENGINE_API_KEY)$')
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
fail=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*" >&2; fail=1; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export CLUB3090_DATA_DIR="$T/data" CLUB3090_CACHE_DIR="$T/cache"

python3 - "$ROOT" "$T" <<'PY' || fail=1
import copy, hashlib, http.server, json, os, re, struct, subprocess, sys, threading
from pathlib import Path
root, T = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
import yaml
from scripts.lib import launch_settings as ls, quality_line as ql, steering as st
from scripts.lib.profiles import measurement_record as mr
from scripts.lib.profiles.compose_registry import get_registry

bad = 0
def check(cond, msg, extra=""):
    global bad
    print(f"  ✓ {msg}" if cond else f"  ✗ {msg}{': ' + str(extra) if extra else ''}", file=sys.stdout if cond else sys.stderr)
    bad += not cond
def refuses(fn, *needles):
    try:
        got = fn()
    except st.SteeringError as exc:
        return all(n in str(exc) for n in needles), str(exc)
    return False, f"not refused: {got}"

# ── 1. the catalogue ──────────────────────────────────────────────────────────
print("[1] catalogue")
cat = st.catalogue()
check(st.catalogue_problems(cat) == [], "its shape is right", st.catalogue_problems(cat))
def broken(edit):
    c = copy.deepcopy(cat); edit(c); return st.catalogue_problems(c)
one = next(n for n, v in cat["vectors"].items() if not v.get("included"))
for what, edit in (("an unpinned revision", lambda c: c["vectors"][one]["source"].update(revision="main")),
                   ("no warning", lambda c: c["vectors"][one].pop("warning")),
                   ("no checkpoints", lambda c: c["vectors"][one].update(checkpoints=[])),
                   ("a name the setting can't take", lambda c: c["vectors"].update({"off": c["vectors"][one]})),
                   ("an unknown model", lambda c: c["vectors"][one].update(models=["nope"]))):
    check(broken(edit), f"control: {what} is a problem")

steer = [s for n in get_registry() if n.startswith("qengine/") and (s := st.slug_info(n))]
check(len(steer) >= 20 and all(s.reads_steering for s in steer), f"every QEngine compose reads STEERING ({len(steer)})",
      [s.slug for s in steer if not s.reads_steering])
others = [n for n in get_registry() if not n.startswith("qengine/") and (s := st.slug_info(n)) and s.reads_steering]
check(not others, "and no other engine's compose does", others)
for mid in sorted({s.model for s in steer}):
    prof = yaml.safe_load((root / f"scripts/lib/profiles/models/{mid}.yml").read_text(encoding="utf-8"))
    want = {"hidden_size": prof["hidden_size"], "layers": prof["num_hidden_layers"] * (2 if mid == "inkling-2-mini" else 1)}
    check(cat["models"].get(mid) == want,     # QEngine counts Inkling's looped layers twice
          f"{mid}: hidden size and layers match its profile", f"{cat['models'].get(mid)} != {want}")

def served_name(text):
    """What QEngine compares with the vector's compatibility.model: the id our converter
    writes into the checkpoint, else the checkpoint's folder name in the container."""
    cid = re.search(r"^\s*- QE_CHECKPOINT_ID=(\S+)", text, re.M)
    if cid:
        return cid.group(1), "x"
    inside = re.search(r"^\s*- QE_MODEL=(\S+)", text, re.M) or re.search(r"^\s*- \$\{MODEL_DIR:-[^}]*\}/\S+?:(/app/models/[^:\s]+)", text, re.M)
    return None, inside.group(1).rstrip("/").rsplit("/", 1)[-1]

def vector(hidden, layers, count="auto", arch="controlvector"):
    """A control-vector GGUF with one row of ones per layer."""
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch)
    n = 1
    if count is not None:
        n += 1; kv += s("controlvector.layer_count") + struct.pack("<II", 4, len(layers) if count == "auto" else count)
    ti = b"".join(s(f"direction.{l}") + struct.pack("<IQIQ", 1, hidden, 0, i * hidden * 4) for i, l in enumerate(layers))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(layers), n) + kv + ti
    return head + b"\0" * (-len(head) % 32) + struct.pack("<f", 1.0) * (hidden * len(layers))

wrong = []
for s in steer:
    for name, v in cat["vectors"].items():
        if v.get("included"):
            continue
        fits = s.model in v["models"]
        dims = cat["models"][s.model]
        shared = v["sidecar"]["dir"] == "shared"
        raw = vector(dims["hidden_size"], [1])          # the right size, so only the name can refuse it
        side = {**st._finished_sidecar(name, v, cat), "vector_file_sha256": "", "dir": "shared"}
        side["layer_range"] = [0, 1]
        why = st.fit_error(raw, side, Path("x.json"), dims, served_name(s.text))
        if (why is None) != fits:
            wrong.append((s.slug, name, why))
check(not wrong, "each vector passes QEngine's name rule on every slug of its models, and on no other model's", wrong)

# ── 2. the block in the composes ──────────────────────────────────────────────
print("[2] the STEERING block")
def block(text):
    m = re.search(r"^        # STEERING \(our knob\).*?^        # Ours first", text, re.M | re.S)
    return m.group(0) if m else ""
blocks = {s.slug: block(s.text) for s in steer}
ref = blocks["qengine/qwen38-27b-dual"]
check(ref and all(b == ref for b in blocks.values()), "is the same in every QEngine compose",
      [n for n, b in blocks.items() if b != ref])
vdir, app = T / "blk/vectors", T / "blk/app"
vdir.mkdir(parents=True); app.mkdir()
(vdir / "mine.gguf").touch(); (app / "included.gguf").touch()
code = ref.replace("$$", "$").replace("/app/vectors", str(app)).replace(" /vectors", f" {vdir}")
SHOW = '\nfor v in QE_STEERING QE_STEER QE_STEER_DIR QE_STEER_DEFAULT QE_STEER_META; do echo "$v=${!v-<unset>}"; done'
def run(**env):
    p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + code + SHOW], capture_output=True, text=True, env={"PATH": os.environ["PATH"], **env})
    return p.returncode, dict(l.split("=", 1) for l in p.stdout.splitlines()), p.stderr
none = dict.fromkeys(("QE_STEERING", "QE_STEER", "QE_STEER_DIR", "QE_STEER_DEFAULT", "QE_STEER_META"), "<unset>")
mine = {"QE_STEER": "/x.gguf", "QE_STEER_DEFAULT": "off"}
check(run() == (0, none, ""), "unset: nothing changes, nothing is printed", run())
check(run(**mine)[1] == {**none, **mine}, "unset: QEngine's own variables stay as you set them", run(**mine))
check(run(STEERING="off", QE_STEERING="1", QE_STEER_META="m", **mine)[1] == none, "off clears QEngine's own variables too")
check(run(STEERING="mine")[1] == {**none, "QE_STEER": f"{vdir}/mine.gguf"}, "<name>: that file, on by default", run(STEERING="mine"))
check(run(STEERING="included")[1]["QE_STEER"] == f"{app}/included.gguf", "a name in the image is found there")
check(run(STEERING="mine:on-request")[1] == {**none, "QE_STEER": f"{vdir}/mine.gguf", "QE_STEER_DEFAULT": "off"},
      "<name>:on-request: loaded, not the default")
for what, env, needle in (("a missing vector", {"STEERING": "nope"}, "no vector 'nope'"),
                          ("a bad value", {"STEERING": "../etc"}, "must be off"),
                          ("STEERING with QE_STEER", {"STEERING": "mine", **mine}, "both set")):
    rc, _, err = run(**env)
    check(rc == 1 and needle in err, f"{what} stops the start with a reason", (rc, err))

# ── 3. get and remove ─────────────────────────────────────────────────────────
print("[3] get and remove")
MODEL, DIMS = "qwen3.8-27b", cat["models"]["qwen3.8-27b"]
pub = vector(DIMS["hidden_size"], [0], count=None)              # as published: without the field QEngine needs
ready = st.add_layer_count(pub, 1)
v0, v1 = st.read_vector(pub), st.read_vector(ready)
check(v0.layer_count is None and v1.layer_count == 1 and v0.layers == v1.layers and pub[-20480:] == ready[-20480:]
      and not v1.problems and (v1.head_end + 31) // 32 * 32 + 20480 == len(ready), "the added header field leaves the vector's data as it was")
hub_state = {"body": pub, "hits": 0, "steer": {"default": None, "vectors": []}, "code": 200}
class Hub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/steering":
            body, code = json.dumps(hub_state["steer"]).encode(), hub_state["code"]
        else:
            hub_state["hits"] += 1; body, code = hub_state["body"], 200
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
os.environ[st.HF_BASE_ENV] = base
fake = copy.deepcopy(cat)
sha = lambda b: hashlib.sha256(b).hexdigest()
tv = fake["vectors"]["t-refusal"] = copy.deepcopy(cat["vectors"]["qwen3.8-27b-refusal"])
tv.update(ready_sha256=sha(ready), layer_count=1)
tv["source"].update(size=len(pub), sha256=sha(pub))
catfile = T / "cat.json"; catfile.write_text(json.dumps(fake), encoding="utf-8")
st.CATALOGUE = catfile
d = T / "vec"; env = {"QE_VECTORS_DIR": str(d), "CLUB3090_CONFIG_DIR": os.environ["CLUB3090_CONFIG_DIR"], "HOME": str(T)}
state = lambda: st.catalogue_state("t-refusal", tv, d, fake)
check(state() == st.MISSING, "not there: missing")
hub_state["body"] = pub[:-4] + b"\0\0\0\0"
r = refuses(lambda: st.get("t-refusal", env), "sha256"); check(r[0] and not d.exists(), "a file with another sha256 is refused, and nothing is written", r[1])
hub_state["body"] = pub
changed, msg = st.get("t-refusal", env)
check(changed and state() == st.READY and (d / "t-refusal.gguf").read_bytes() == ready, "get writes the finished pair", msg)
check(sorted(p.name for p in d.iterdir()) == ["t-refusal.gguf", "t-refusal.json"], "and nothing else", list(d.iterdir()))
hits = hub_state["hits"]
check(st.get("t-refusal", env)[0] is False and hub_state["hits"] == hits, "a second get downloads nothing")
side = json.loads((d / "t-refusal.json").read_text(encoding="utf-8")); side["scale"] = 9
(d / "t-refusal.json").write_text(json.dumps(side), encoding="utf-8")
check(state() == st.STALE and st.get("t-refusal", env)[0] and state() == st.READY and hub_state["hits"] == hits,
      "an outdated .json is repaired without a download")
(d / "t-refusal.gguf").unlink(); check(state() == st.STALE, "control: half a pair doesn't count as downloaded")
st.get("t-refusal", env)
st.remove("t-refusal", env); check(not list(d.iterdir()), "remove deletes the pair")
(d / "t-refusal.gguf").write_bytes(b"my file"); (d / "t-refusal.json").write_text('{"name": "mine"}', encoding="utf-8")
before = {p.name: p.read_bytes() for p in d.iterdir()}
r1, r2 = refuses(lambda: st.get("t-refusal", env), "your own"), refuses(lambda: st.remove("t-refusal", env), "your own")
check(r1[0] and r2[0] and before == {p.name: p.read_bytes() for p in d.iterdir()}, "a file of yours under that name is left alone by both", (r1, r2))
for p in d.iterdir(): p.unlink()
r = refuses(lambda: st.remove("refusal_projection", env), "part of QEngine's image"); check(r[0], "the included vector can't be removed", r[1])

# ── 4. what a launch accepts ──────────────────────────────────────────────────
print("[4] the setting")
SLUG = "qengine/qwen38-27b-dual"
def own(name, raw, **side):
    (d / f"{name}.gguf").write_bytes(raw)
    (d / f"{name}.json").write_text(json.dumps({"direction": "x", "effects": {"intended": "y"}, "mode": "add", "dir": "per-layer", **side}), encoding="utf-8")
H = DIMS["hidden_size"]
own("mine", vector(H, [3, 4])); own("small", vector(64, [3])); own("gap", vector(H, [3, 5])); own("deep", vector(H, [64]))
own("nocount", vector(H, [3], count=None)); own("other", vector(H, [3]), compatibility={"model": ["DeepSeek"]})
own("model", vector(H, [3], arch="llama")); (d / "bare.gguf").write_bytes(vector(H, [3]))
text = st.slug_info(SLUG).text
why = lambda val: st.value_error(val, MODEL, text, SLUG, env)
for val in ("off", "mine", "mine:on-request", "t-refusal"):
    check(why(val) is None, f"{val} is fine", why(val))
for val, needle in (("small", "64 values a layer"), ("gap", "in a row"), ("deep", "layers end at 63"), ("nocount", "layer_count"),
                    ("model", "not a control vector"), ("bare", "description file"), ("ghost", "no vector 'ghost'"),
                    ("nemochonk-nano-95b-a7b-refusal", "not on qwen3.8-27b"), ("refusal_projection", "not on qwen3.8-27b")):
    check(needle in (why(val) or ""), f"{val} is refused ({needle})", why(val))
md = T / "models"; (md / re.search(r"\$\{MODEL_DIR:-[^}]*\}/(\S+?):/app/models", text).group(1)).mkdir(parents=True)
check("compatibility.model" in (st.value_error("other", MODEL, text, SLUG, {**env, "MODEL_DIR": str(md)}) or ""), "a vector of another checkpoint of the same size is refused by its name")
check(st.value_error("other", MODEL, text, SLUG, {**env, "MODEL_DIR": str(md), "QE_STEER_MODEL_CHECK": "0"}) is None, "control: unless QE_STEER_MODEL_CHECK=0 turns that check off")

cfg = T / "cfg"; cfg.mkdir()
def res(shell=None, saved=None, slug=SLUG):
    (cfg / "slugs.json").write_text(json.dumps({"version": 1, "slugs": {slug: saved} if saved else {}}), encoding="utf-8")
    return ls.resolve(slug, root=root, environ={**env, "CLUB3090_CONFIG_DIR": str(cfg), **(shell or {})})
r = res(); check(not r.errors and r.settings["STEERING"].is_unset, "the default is no steering", r.errors)
r = res(saved={"STEERING": "mine"}); check(not r.errors and r.settings["STEERING"].value == "mine", "a saved vector is used", r.errors)
r = res(saved={"STEERING": "small"}); check(any("STEERING=small (from this slug" in e and "--unset" in e for e in r.errors), "a saved vector that doesn't fit refuses the launch, with the way out", r.errors)
r = res({"STEERING": "off"}, {"STEERING": "small"}); check(not r.errors, "STEERING=off in the shell gets past it for one launch", r.errors)
envs = {**env, "CLUB3090_CONFIG_DIR": str(cfg)}
ch = ls.save_values(SLUG, {"STEERING": "ghost"}, root, envs); check(ch.problems, "--set refuses a vector that isn't there", ch)
ch = ls.save_values(SLUG, {"STEERING": "mine:on-request"}, root, envs); check(not ch.problems, "--set takes one that is", ch.problems)
check(st.set_for("mine", envs) == [SLUG], "and it is known which slugs are set to a vector", st.set_for("mine", envs))
ch = ls.save_values("vllm/qwen38-27b-dual-fast", {"STEERING": "off"}, root, envs); check(ch.problems, "a slug that can't be steered refuses the setting", ch)
names = {v.name: v for v in st.for_model(MODEL, d, fake)}
check("small" not in names and names["mine"].state == st.OWN and not names["mine"].problem and names["gap"].problem
      and names["t-refusal"].default_pick, "list: the catalogue's, yours, a broken one with its reason, and none of another model", names)

# ── 5. a steered run ──────────────────────────────────────────────────────────
print("[5] a steered run is labelled and kept out of the catalogue's numbers")
S = lambda body=None: st.served_default(base, body)
check(S() is None, "a server whose default is off isn't steered")
hub_state["steer"] = {"default": "mine", "vectors": []}
check(S() == "mine", "a server with a default vector is")
check(S('{"steering": false}') is None and S('{"steering": "z"}') == "z" and S('{"steering": {"vector": "q"}}') == "q" and S('{"top_k": 1}') == "mine",
      "the run's own request fields win over the server's default")
hub_state["code"] = 404; check(S() is None, "a server without the endpoint isn't steered"); hub_state["code"] = 200
check(st.served_default("http://127.0.0.1:9") is None, "nor is one that doesn't answer")
mr.resolve_serving = lambda url=None: ("vllm/dual", "c"); mr._detect_serving_fingerprint = lambda *a, **k: (None, None, None)
log = T / "bench.log"; log.write_text("=== summary [narrative] (n=5) ===\n  decode_TPS     mean= 100.00   std=  1.00   CV= 1.0%   min=99.00   max=101.00\n", encoding="utf-8")
def record():
    out = T / "corpus"; rc = mr.main(["--resolve-serving", "--serving-url", base, "--bench-output", str(log), "--corpus-dir", str(out)])
    return rc, len(list(out.rglob("*.jsonl"))) if out.exists() else 0
keep = sys.stdout, sys.stderr
sys.stdout = sys.stderr = open(os.devnull, "w")
steered = record(); hub_state["steer"]["default"] = None; plain = record()
sys.stdout, sys.stderr = keep
check(steered == (0, 0), "no measurement record is written for it", steered)
check(plain == (0, 1), "control: the same run unsteered writes one", plain)
q = {"packs": [{"pack_id": "toolcall-15", "passed": 9, "total": 15, "score": .6}]}
check("steering=mine" in ql.quality_line(q, "--quick", [], "d", steering="mine") and "steering" not in ql.quality_line(q, "--quick", [], "d")
      and "steering=rec" in ql.quality_line({**q, "run_meta": {"steering": "rec"}}, "--quick", [], "d"), "the Quality: line says so, from the run or from its results file")
sys.exit(bad and 1)
PY

# ── the scripts that turn a run into a published number ──
tag="$T/tag"; mkdir -p "$tag"
printf 'x\n' > "$tag/REPORT.md"; printf '{}\n' > "$tag/_internal.json"; printf '[]\n' > "$tag/container-config.json"
for steered in 1 0; do
  printf 'hostname: h\npower_cap_w: 230\n' > "$tag/rig.txt"; [[ $steered == 1 ]] && printf 'steering: mine\n' >> "$tag/rig.txt"
  cb="$(bash scripts/catalog-baseline.sh qengine/qwen38-27b-dual --tag-dir "$tag" --dry-run 2>&1)"; cb_rc=$?
  if [[ $steered == 1 ]]; then
    [[ $cb_rc -ne 0 && "$cb" == *"steered by mine"* ]] && ok "catalog-baseline.sh refuses a steered run" || bad "catalog-baseline.sh took a steered run: $cb"
  else
    [[ "$cb" != *steered* ]] && ok "control: it doesn't say so of an unsteered one" || bad "catalog-baseline.sh calls an unsteered run steered: $cb"
  fi
done
command grep -q 'steering: //p' scripts/submit-bench.sh && ok "submit-bench.sh reads the same line" || bad "submit-bench.sh doesn't check rig.txt for steering"

# ── switch.sh: refused while the running model is still up ──
echo "[6] switch.sh"
FIX="$T/root"; mkdir -p "$FIX" "$T/bin" "$T/running" "$T/vec6" "$T/cfg6"
for d in scripts models tools; do ln -s "$ROOT/$d" "$FIX/$d"; done; : > "$FIX/.env"
cat > "$T/bin/docker" <<'EOS'
#!/usr/bin/env bash
sub="${1:-}"; shift || true
case "$sub" in
  ps) printf '%s\n' "${MOCK_RUNNING:-}" ;;
  inspect) case "$*" in *working_dir*) printf '%s\n' "$MOCK_WORKDIR" ;; *config_files*) echo running.yml ;; esac ;;
  stop|rm|kill|restart) echo "TEARDOWN $sub $*" >> "$MOCK_LOG" ;;
  compose) case " $* " in *" down "*) echo TEARDOWN >> "$MOCK_LOG" ;; esac ;;
esac
exit 0
EOS
cat > "$T/bin/compose-shim" <<'EOS'
#!/usr/bin/env bash
case " $* " in *" up "*) echo "UP STEERING=${STEERING-<unset>}" >> "$MOCK_LOG" ;; *" down "*) echo TEARDOWN >> "$MOCK_LOG" ;; esac
exit 0
EOS
chmod +x "$T/bin/docker" "$T/bin/compose-shim"
export MOCK_LOG="$T/calls.log" MOCK_WORKDIR="$T/running" MOCK_RUNNING=vllm-qwen38-27b-dual-fast
export PREFLIGHT_NO_FETCH=1 PREFLIGHT_NO_COMPOSE_DEPS=1 CLUB3090_SHM_CLEANUP=0 C3_LITELLM_FAKE_LIVE= C3_LITELLM_RUNTIME="$T/config.runtime.yaml"
launch() {  # <slugs.json text> [VAR=value…] → the launch's output; calls in $MOCK_LOG
  printf '%s' "$1" > "$T/cfg6/slugs.json"; shift; : > "$MOCK_LOG"
  env PATH="$T/bin:$PATH" COMPOSE_BIN="$T/bin/compose-shim" CLUB3090_CONFIG_DIR="$T/cfg6" QE_VECTORS_DIR="$T/vec6" \
    CLUB3090_STEERING_HF_BASE=http://127.0.0.1:9 "$@" bash "$FIX/scripts/switch.sh" --no-wait --no-owui --force qengine/qwen38-27b-dual 2>&1
}
SAVED='{"version": 1, "slugs": {"qengine/qwen38-27b-dual": {"STEERING": "qwen3.8-27b-refusal"}}}'
out="$(launch "$SAVED")"; rc=$?
if [[ $rc -ne 0 && "$out" == *"could not download"* ]] && [[ ! -s "$MOCK_LOG" ]]; then ok "a saved vector that can't be fetched refuses the launch before the teardown"
else bad "a missing vector: rc=$rc calls=$(cat "$MOCK_LOG") $out"; fi
out="$(launch "$SAVED" STEERING=off)"; rc=$?
if [[ $rc -eq 0 ]] && command grep -q TEARDOWN "$MOCK_LOG" && command grep -qx 'UP STEERING=off' "$MOCK_LOG"; then ok "control: STEERING=off launches the same slug, and the container gets it"
else bad "STEERING=off: rc=$rc calls=$(cat "$MOCK_LOG") $out"; fi
out="$(launch '{"version": 1, "slugs": {}}')"; rc=$?
if [[ $rc -eq 0 && "$out" != *"steering"* ]] && command grep -qx 'UP STEERING=<unset>' "$MOCK_LOG"; then ok "without the setting nothing is fetched, said or passed on"
else bad "no setting: rc=$rc calls=$(cat "$MOCK_LOG") $out"; fi
out="$(launch '{"version": 1, "slugs": {}}' STEERING=refusal_projection)"; rc=$?
if [[ $rc -ne 0 && "$out" == *"not on qwen3.8-27b"* && ! -s "$MOCK_LOG" ]]; then ok "another model's vector is refused before the teardown"
else bad "another model's vector: rc=$rc calls=$(cat "$MOCK_LOG") $out"; fi
out="$(launch '{"version": 1, "slugs": {}}' STEERING=qwen3.8-27b-refusal QE_STEER=/x.gguf)"; rc=$?
if [[ $rc -ne 0 && "$out" == *"are both set"* && ! -s "$MOCK_LOG" ]]; then ok "STEERING next to QE_STEER is refused before the teardown"
else bad "both set: rc=$rc calls=$(cat "$MOCK_LOG") $out"; fi

# ── setup.sh's question: only for weights a steerable slug serves ──
echo "[7] setup.sh"
offer() { QE_VECTORS_DIR="$T/none" python3 scripts/lib/steering.py offer "$@"; }
[[ "$(offer qwen3.8-27b --slug qengine/qwen38-27b-dual)" == qwen3.8-27b-refusal$'\t'* && -n "$(offer qwen3.8-27b --weights qwen3.8-27b:redhat-int4)" ]] \
  && ok "QEngine's weights are offered their vector" || bad "no offer for QEngine's weights"
[[ -z "$(offer qwen3.8-27b --weights qwen3.8-27b:fp8)$(offer qwen3.8-27b --slug vllm/qwen38-27b-dual-fast)$(offer gemma-4-31b --weights x)$(offer qwen3.8-flash-next --slug qengine/qwen38-flash-next-dual)" ]] \
  && ok "other engines' weights, a model without one and the included vector are not" || bad "an offer where there should be none"
out="$(bash scripts/steering.sh get gemma-4-31b 2>&1)"; rc=$?
[[ $rc -ne 0 && "$out" == *"neither a slug nor a model"* ]] && ok "WITH_STEERING=1 on a model without one stops with a reason" || bad "gemma: rc=$rc $out"

[[ "$(command grep -c 'steering\.\(sh" get\|py" offer\)' scripts/setup.sh)" == 3 && "$(command grep -c 'MODEL_DIR="${MODEL_DIR}" .*steering\.\(sh" get\|py" offer\)' scripts/setup.sh)" == 3 ]] \
  && ok "each call gets the models folder picked at the prompt, saved or not" || bad "setup.sh calls steering without its MODEL_DIR"

# ── the folder: next to the weights, the same one for the tool and for every compose ──
echo "[8] the vectors folder"
# The launch check and weights.sh read a compose's ${MODEL_DIR} mounts as its weights. An optional
# folder among them would refuse every launch, and offer the vectors up for deletion.
paths="$(source scripts/preflight.sh >/dev/null 2>&1; for c in models/*/qengine/compose/*/*/*.yml; do preflight_compose_weight_paths "$c" 2>/dev/null | sed "s#^#$c\t#"; done)"
[[ "$paths" != *vectors* ]] && ok "it isn't taken for weights" || bad "read as weights: $(command grep -m1 vectors <<<"$paths")"
[[ "$(cut -f1 <<<"$paths" | sort -u | wc -l)" == "$(ls models/*/qengine/compose/*/*/*.yml | wc -l)" ]] && ok "control: every compose's real weights are still read" || bad "a compose without weights paths: $paths"
HAVE_COMPOSE=0; docker compose version >/dev/null 2>&1 && HAVE_COMPOSE=1
HAVE_COMPOSE=$HAVE_COMPOSE python3 - "$ROOT" "$T/folder" <<'PY' || fail=1
import contextlib, io, os, subprocess, sys
from pathlib import Path
ROOT, T = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from scripts.lib import club_config, engine_cache as ec, steering as st
failed = False
def check(cond, msg, got=""):
    global failed
    print(f"  ✓ {msg}" if cond else f"  ✗ {msg}: {got}", file=sys.stdout if cond else sys.stderr)
    failed |= not cond
(T / "cfg").mkdir(parents=True); (T / "models").mkdir()
LINE = "- ${QE_VECTORS_DIR:-${MODEL_DIR:-../../../../../../models-cache}/qengine-vectors}:/vectors:ro"
composes = sorted((ROOT / "models").glob("*/qengine/compose/*/*/*.yml"))
drift = [str(c.relative_to(ROOT)) for c in composes if c.read_text(encoding="utf-8").count(LINE) != 1]
check(len(composes) >= 20 and not drift, f"all {len(composes)} QEngine composes mount it the same way", drift)

base = {"HOME": str(T), "PATH": os.environ["PATH"], "CLUB3090_CONFIG_DIR": str(T / "cfg"), "CLUB3090_DATA_DIR": str(T / "data")}
compose = ROOT / "models/qwen3.8-27b/qengine/compose/dual/redhat-int4/mtp.yml"
have = os.environ["HAVE_COMPOSE"] == "1"
if not have:
    print("  - SKIP: no docker compose here, so only the tool's half is checked")
def saved(**kv):
    (T / "cfg/club3090.env").write_text("".join(f"{k}={v}\n" for k, v in kv.items()), encoding="utf-8")
def launch_env(env):
    env = {**base, **env}; club_config.load(ROOT, env, warn=False); return env
M, V = str(T / "models"), str(T / "mine")
for what, files, shell, want in (
        ("nothing set", {}, {}, ROOT / "models-cache/qengine-vectors"),
        ("MODEL_DIR in the shell", {}, {"MODEL_DIR": M}, T / "models/qengine-vectors"),
        ("a saved MODEL_DIR", {"MODEL_DIR": M}, {}, T / "models/qengine-vectors"),
        ("QE_VECTORS_DIR over MODEL_DIR", {"MODEL_DIR": M, "QE_VECTORS_DIR": V}, {}, T / "mine"),
        ("an empty QE_VECTORS_DIR in the shell over a saved one", {"MODEL_DIR": M, "QE_VECTORS_DIR": V}, {"QE_VECTORS_DIR": ""}, T / "models/qengine-vectors")):
    saved(**files)
    tool = st.vectors_dir({**base, **shell}, ROOT)
    mount = ec.vectors_source(ec.render([compose], ["docker", "compose"], launch_env(shell))) if have else want
    check(tool == mount == want, f"{what}: the tool and the container use {'the same folder' if have else 'the folder expected'}", (tool, mount, want))

def prepare(**env):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        out = ec.prepare([compose], env=launch_env(env), docker_cmd=("false",), pull=False, repo_root=ROOT)
    return out, err.getvalue()
saved(); new, old = T / "models/qengine-vectors", T / "data/qengine-vectors"
if have:
    out, err = prepare(MODEL_DIR=M)
    check(new.is_dir() and new.stat().st_uid == os.getuid() and "QE_VECTORS_DIR" not in out and "[steering]" not in err,
          "a launch creates it as you, and says nothing about it", (out, err))
    prepare(MODEL_DIR=str(T / "unmounted"))
    check(not (T / "unmounted").exists(), "but never the models folder itself: the disk may not be mounted")
    ro = T / "ro"; ro.mkdir(); ro.chmod(0o555)
    if os.getuid():
        out, err = prepare(MODEL_DIR=str(ro))
        check(out.get("QE_VECTORS_DIR") == str(old) and old.is_dir() and "couldn't create" in err,
              "a models folder you can't write to doesn't stop the launch: it mounts the data folder's, and says so", (out, err))
        sh = subprocess.run(["bash", "-c", '. scripts/lib/engine-cache.sh; club_engine_cache_export "$1" "$2" --root "$PWD" --docker false --no-pull; '
                             'printf %s "${QE_VECTORS_DIR-<unset>}"', "_", str(compose.parent), compose.name],
                            cwd=ROOT, env={**base, "MODEL_DIR": str(ro)}, capture_output=True, encoding="utf-8")
        check(sh.stdout == str(old), "and switch.sh's half passes that on to docker", (sh.stdout, sh.stderr[-300:]))
        out, _ = prepare(MODEL_DIR=M, QE_VECTORS_DIR=str(ro / "x"))
        check("QE_VECTORS_DIR" not in out, "control: a folder you chose yourself is never swapped", out)
    ro.chmod(0o755)

# Vectors in the folder that was the default before: said, with a command that works; never moved.
new.mkdir(exist_ok=True); old.mkdir(parents=True, exist_ok=True)
env = {**base, "MODEL_DIR": M}
check(st.left_behind(env, ROOT) == "", "an empty old folder isn't mentioned")
for f in ("mine.gguf", "mine.json"): (old / f).write_text("x", encoding="utf-8")
note = st.left_behind(env, ROOT)
check("mine" in note and str(old) in note and (old / "mine.gguf").exists(), "vectors still in the old folder are named, and left there", note)
check(st.left_behind({**env, "QE_VECTORS_DIR": V}, ROOT) == "", "control: not when you chose a folder of your own")
if have:
    check("Move: " in prepare(MODEL_DIR=M)[1], "the launch says it")
why = st.value_error("mine", "qwen3.8-27b", env=env, root=ROOT)
check(why and "Move: " in why, "so does the refusal of a vector that is only there", why)
subprocess.run(["bash", "-c", note.split("Move: ", 1)[1]], check=False)
check(sorted(p.name for p in new.iterdir()) == ["mine.gguf", "mine.json"] and st.left_behind(env, ROOT) == "", "the command it prints moves them, and the note is gone")
sys.exit(1 if failed else 0)
PY

if [[ $fail == 0 ]]; then echo "test-steering: PASS"; else echo "test-steering: FAIL" >&2; exit 1; fi
