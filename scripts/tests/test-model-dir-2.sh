#!/usr/bin/env bash
# c3-test-tier: catalog
# test-model-dir-2 — a second models folder (MODEL_DIR_2, scripts/lib/model_dirs.py).
#
# A model comes from MODEL_DIR when it is there, else from MODEL_DIR_2, on the host and in the
# container alike. Nothing records where a model is, and nothing is written into either folder.
#
#   1. the rule: which copy of a folder or file is used.
#   2. settings that can't work are refused; a saved pair isn't used with another MODEL_DIR.
#   3. the container gets each file from the place the host finds it, for every kind of mount,
#      and nothing changes for a launch that needs nothing from the second disk.
#   4. preflight: finds a model on either disk, and a disk that isn't mounted is not reported
#      as a missing download.
#   5. switch.sh, gpu-mode and the estate launcher hand compose the override, from the shell
#      and from the saved settings, and none when the model is on the first disk.
#   6. setup.sh: which disk a download goes to, where it lands, and that it resumes there.
#   7. weights.sh shows and removes the files where they are.
#   8. no script joins a model's name onto MODEL_DIR by itself.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
unset MODEL_DIR_2 GGUF_FILE DRAFT_FILE MMPROJ_FILE PREFLIGHT_DISK_GB
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
fail=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*" >&2; fail=1; }
eq()  { [[ "$2" == "$3" ]] && ok "$1" || bad "$1: got '$2', want '$3'"; }
has() { [[ "$2" == *"$3"* ]] && ok "$1" || bad "$1: '$3' not in: $2"; }

T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export CLUB3090_DATA_DIR="$T/data" CLUB3090_CACHE_DIR="$T/cache" HOME="$T/home"
mkdir -p "$HOME" "$T/bin"
md() { MODEL_DIR="$A" MODEL_DIR_2="$B" python3 scripts/lib/model_dirs.py "$@"; }
model() { mkdir -p "$1"; echo '{}' > "$1/config.json"; }
fresh() { A="$T/$1/first"; B="$T/$1/second"; mkdir -p "$A" "$B"; }

# `docker compose … config` prints the mounts of $FAKE_TARGET (MODEL_DIR's place in the
# container) and $FAKE_TEXT as its command; anything else is logged.
cat > "$T/bin/docker" <<'MOCK'
#!/usr/bin/env bash
if [[ "$1 " == "compose " && " $* " == *" config "* ]]; then
  exec python3 - <<'PY'
import json, os
v = [{"type": "bind", "source": os.environ.get("FAKE_SOURCE") or os.environ["MODEL_DIR"],
      "target": os.environ.get("FAKE_TARGET", "/models"), **({"read_only": True} if os.environ.get("FAKE_RO", "1") == "1" else {})}]
print(json.dumps({"services": {"engine": {"image": "x", "command": [os.environ.get("FAKE_TEXT", "")], "volumes": v}, "helper": {"image": "y"}}}))
PY
fi
echo "docker $*" >> "${MOCK_LOG:-/dev/null}"
MOCK
for b in nvidia-smi curl sudo systemctl; do printf '#!/usr/bin/env bash\nexit 0\n' > "$T/bin/$b"; done
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH"
[[ "$(command -v docker)" == "$T/bin/docker" ]] || { echo "docker shim not first on PATH" >&2; exit 1; }

echo "1. the rule"
python3 - "$T/rule" <<'PY' && ok "first, else second; an incomplete copy gives way; links, empty and hidden folders" || bad "the rule (above)"
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from scripts.lib import model_dirs as m
a, b = Path(sys.argv[1]) / "a", Path(sys.argv[1]) / "b"
d = m.Dirs(a, str(b))
def put(p, text="x"): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
def at(rel, where): got = m.locate(d, rel); assert got == where / rel, f"{rel}: {got}"
def index(p, *shards): put(p / "model.safetensors.index.json", json.dumps({"weight_map": {s: s for s in shards}}))
put(a / "mine/x"); put(b / "theirs/x"); put(a / "both/x"); put(b / "both/x")
at("mine/x", a); at("theirs/x", b); at("theirs", b); at("both", a); at("both/x", a)
at("nowhere/x", a)                                       # reported missing where people look
assert m.locate(m.Dirs(a), "theirs/x") == a / "theirs/x"     # no second folder: MODEL_DIR, always
(a / "theirs").mkdir(); at("theirs/x", b); at("theirs", b)   # docker's empty folder is no copy
os.rename(b / "theirs", a / "moved"); at("moved/x", a)       # moving is all there is to it
os.rename(a / "moved", b / "moved"); at("moved/x", b)
# quants that share a folder, split over the disks
put(a / "gguf/q4/m.gguf"); put(a / "gguf/mmproj.gguf"); put(b / "gguf/q8/m.gguf"); put(b / "gguf/flat.gguf")
at("gguf/q4/m.gguf", a); at("gguf/q8/m.gguf", b); at("gguf/mmproj.gguf", a); at("gguf/flat.gguf", b)
# an incomplete copy gives way to a whole one, as one folder; two incomplete ones: MODEL_DIR's
index(a / "st", "1", "2"); put(a / "st/1"); index(b / "st", "1", "2"); put(b / "st/1"); put(b / "st/2")
at("st", b); at("st/1", b); at("st/model.safetensors.index.json", b)
put(a / "st/mtp/h"); put(b / "st/mtp/h"); at("st/mtp/h", b); at("st/mtp", b)      # its drafter goes with it
put(a / "st/2"); at("st", a); at("st/mtp/h", a); os.unlink(a / "st/2"); os.unlink(b / "st/2"); at("st", a)
put(a / "parts/m-00001-of-00002.gguf"); put(b / "parts/m-00001-of-00002.gguf"); put(b / "parts/m-00002-of-00002.gguf")
at("parts/m-00001-of-00002.gguf", b)
put(a / "dl/m"); put(a / "dl/n.incomplete"); put(b / "dl/m"); at("dl/m", b)
os.symlink(b / "moved", a / "moved"); at("moved/x", b)                       # a leftover link is the same model
os.symlink(a / "gone", a / "dead"); put(b / "dead/x"); at("dead/x", b)      # a dead one is none
put(a / ".cache/h/x"); put(b / ".cache/h/y"); at(".cache/h", a)
assert m.pieces(d, ".cache") == [(".cache", str(a / ".cache"))]
# a disk in fstab that isn't mounted, against a new, empty folder
m.FSTAB = str(a / "fstab"); put(a / "fstab", f"# c\nUUID=1 {b}2 ext4 defaults 0 2\n")
(a.parent / "b2").mkdir(); assert "isn't mounted" in m.unavailable(m.Dirs(a, str(b) + "2"))
(a.parent / "b3").mkdir(); assert m.unavailable(m.Dirs(a, str(b) + "3")) == ""
PY
fresh show; model "$A/mine"; model "$A/both"; model "$B/both"; model "$B/theirs"
before="$(find "$A" "$B" | sort)"
out="$(MODEL_DIR="$A" MODEL_DIR_2="$B" bash scripts/weights.sh folders)"
has "weights.sh folders lists the second disk's models" "$out" "  theirs"
has "… and which copy of a double one is used" "$out" "both  (in both; MODEL_DIR's copy is used)"
eq "… and changes nothing" "$(find "$A" "$B" | sort)" "$before"

echo "2. settings"
refuse() { local out rc; out="$(MODEL_DIR="$A" MODEL_DIR_2="$2" python3 scripts/lib/model_dirs.py use 2>&1)"; rc=$?
           [[ $rc == 2 && "$out" == *"$3"* ]] && ok "$1" || bad "$1: rc $rc: $out"; }
refuse "a relative path" "models2" "must be a full path"
refuse "a ~ path" "~/models" "must be a full path"
refuse "a system folder" "/opt" "system folder"
refuse "the same folder" "$A/" "must be separate"
refuse "a folder inside MODEL_DIR" "$A/mine" "must be separate"
refuse "a folder that contains MODEL_DIR" "$T/show" "must be separate"
has "a folder that isn't there: a warning, the rest still works" "$(MODEL_DIR="$A" MODEL_DIR_2="$T/nope" python3 scripts/lib/model_dirs.py use 2>&1)" "Is its disk mounted?"
mkdir -p "$T/cfg" "$T/other"; printf 'MODEL_DIR=%s\nMODEL_DIR_2=%s\n' "$A" "$B" > "$T/cfg/club3090.env"
paths() { bash -c 'source scripts/lib/club-config.sh; source scripts/lib/model-dirs.sh; [[ -z "${LOAD:-}" ]] || club_config_load "$PWD"; club_second_dir_use; club_model_paths "$1" theirs' _ "$1"; }
eq "the saved pair works, without loading the settings" "$(CLUB3090_CONFIG_DIR="$T/cfg" MODEL_DIR="$A" paths "$A" 2>/dev/null)" "$B/theirs"
eq "… and with them loaded" "$(CLUB3090_CONFIG_DIR="$T/cfg" LOAD=1 paths "$A")" "$B/theirs"
eq "a saved pair isn't used with another MODEL_DIR" "$(CLUB3090_CONFIG_DIR="$T/cfg" LOAD=1 MODEL_DIR="$T/other" paths "$T/other" 2> "$T/err")" "$T/other/theirs"
has "… and that is said" "$(cat "$T/err")" "so it is not used"
eq "an empty MODEL_DIR_2 in the shell turns it off" "$(CLUB3090_CONFIG_DIR="$T/cfg" MODEL_DIR="$A" MODEL_DIR_2= paths "$A")" "$A/theirs"

echo "3. host and container agree"
python3 - "$T/box" <<'PY' && ok "each kind of mount: every file from where the host finds it, same access; nothing changed without need" || bad "host and container differ (above)"
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from scripts.lib import model_dirs as m
base = Path(sys.argv[1]); a, b, views = base / "a", base / "b", base / "views"
d = m.Dirs(a, str(b))
def put(p): p.parent.mkdir(parents=True, exist_ok=True); p.write_text("x")
for p in ("first/w", "gguf/q4/m.gguf", "gguf/mm.gguf", "twice/w", ".cache/h"): put(a / p)
for p in ("far/w", "far/deep/w", "gguf/q8/m.gguf", "gguf/flat.gguf", "twice/w", "lone.gguf"): put(b / p)
before = sorted(map(str, base.rglob("*")))
def check(text, mounts):
    """{service mount target: source} → the changed mounts, after checking every file."""
    vols = [{"type": "bind", "source": str(s), "target": t, "read_only": ro} for s, t, ro in mounts]
    got = m.binds({"services": {"e": {"command": [text], "volumes": vols}}}, d, views).get("e", [])
    now = {v["target"]: (v["source"], v["read_only"]) for v in vols}
    now.update({x.target: (x.source, x.read_only) for x in got})
    for s, t, ro in mounts:
        if got and (s == a or a in s.parents):
            for f in {p.relative_to(r) for r in (a, b) for p in r.rglob("*") if p.is_file()}:
                if not m._under(str(a / f), str(s)): continue
                inside = t + str(a / f)[len(str(s)):]
                top = max((x for x in now if m._under(inside, x)), key=len)
                assert now[top][0] + inside[len(top):] == str(m.locate(d, str(f))), (text, f, now[top])
                assert now[top][1] == ro, (text, f, "access changed")
    for x in got:                    # docker must find a place for every mount inside a view
        view = next((y for y in got if x.target.startswith(y.target + "/") and "/views/" in y.source), None)
        if view: assert os.path.exists(view.source + x.target[len(view.target):]), x
    return got
whole, hf = [(a, "/models", True)], [(a, "/root/.cache/huggingface", False)]
assert check("--model /models/first", whole) == []                         # nothing from the second disk
assert check("--model /models/farther/x /models/first-far", whole) == []       # a longer name isn't a mention
assert check("python -m comfy", hf) == []                                  # names no model: left alone
assert check("--model /models/far", whole) and check("--model /root/.cache/huggingface/far/deep", hf)
assert check("MODEL_SUBDIR=far", whole) and check("-m /models/gguf/q8/m.gguf", whole) and check("-m /models/lone.gguf", whole)
assert check("-m /models/gguf/q4/m.gguf --mmproj /models/gguf/mm.gguf", whole) == []
assert check("--model-dir /models/gguf", whole)                             # the folder that holds q8
one = check("", [(a / "far", "/gguf", True)]); assert one == [m.Bind(str(b / "far"), "/gguf", True)], one
assert check("", [(a / "gguf/q8/m.gguf", "/gguf/x.gguf", True)]) == [m.Bind(str(b / "gguf/q8/m.gguf"), "/gguf/x.gguf", True)]
assert check("", [(a / "first", "/gguf", True)]) == [] == check("", [(a / "missing", "/gguf", True)]) == check("", [(Path("/elsewhere"), "/x", True)])
assert len(check("", [(a / "gguf", "/gguf", True)])) > 2                     # one folder split over both
assert [p for p in sorted(map(str, base.rglob("*"))) if "/views" not in p] == before, "wrote into a models folder"
same = {x.source for _ in range(2) for x in check("far", whole) if "/views/" in x.source}; assert len(same) == 1, same
PY
fresh ov; model "$A/mine"; model "$B/far"
cat > "$T/c.yml" <<< 'services: {engine: {image: x}}'
ov() { FAKE_TEXT="${1-/models/far}" md override --compose "$T/c.yml"; }
f="$(ov)"; has "the override file" "$f" "$T/data/compose-labels/model-dir-2-"
has "… with the model from the second disk" "$(cat "$f")" "source: \"$B/far\""
has "… which docker must not create" "$(cat "$f")" "create_host_path: false"
[[ "$(cat "$f")" != *helper* ]] && ok "a service without the mount gets none" || bad "helper got a mount"
eq "a launch of a first-disk model gets none" "$(ov /models/mine)" ""
eq "disk away: none" "$(MODEL_DIR="$A" MODEL_DIR_2="$T/nope" FAKE_TEXT=/models/far python3 scripts/lib/model_dirs.py override --compose "$T/c.yml")" ""

echo "4. preflight"
cat > "$T/vllm.yml" <<'YAML'
services:
  v:
    image: vllm/vllm-openai:v0.36.0
    volumes:
      - ${MODEL_DIR:-/x}:/root/.cache/huggingface
    command: ["--model", "/root/.cache/huggingface/far-model"]
YAML
fresh pre; model "$B/far-model"; model "$B/other"
deps() { ( export MODEL_DIR="$A" PREFLIGHT_NO_FETCH=1 ROOT_DIR="$ROOT" "$@"; source scripts/preflight.sh; preflight_compose_deps "$T/vllm.yml" ) 2>&1; }
eq "a model on the second disk passes" "$(deps MODEL_DIR_2="$B"; echo "rc $?")" "rc 0"
out="$(deps MODEL_DIR_2=)"; rc=$?; [[ $rc != 0 && "$out" == *"missing: $A/far-model/config.json"* ]] && ok "without the setting it is missing" || bad "unset: rc $rc: $out"
echo '{"weight_map": {"a": "model-00001-of-00001.safetensors"}}' > "$B/far-model/model.safetensors.index.json"
has "an incomplete copy is named where it is" "$(deps MODEL_DIR_2="$B")" "missing: $B/far-model/model-00001-of-00001.safetensors"
mkdir "$A/far-model"; cp "$B/far-model/"* "$A/far-model/"; : > "$A/far-model/model-00001-of-00001.safetensors"
eq "… and a whole one on the other disk is used instead" "$(deps MODEL_DIR_2="$B"; echo "rc $?")" "rc 0"
rm -r "${A:?}/far-model"; rm "$B/far-model/model.safetensors.index.json"
mv "$B" "$B.away"; out="$(deps MODEL_DIR_2="$B")"; rc=$?
[[ $rc != 0 && "$out" == *"the second models folder can't be read"* && "$out" != *"aren't on host"* ]] \
  && ok "disk away: said so, and not as a missing download" || bad "disk away: rc $rc: $out"
mv "$B.away" "$B"; model "$T/third/x"; ln -s "$T/third/x" "$A/far-model"; rm -r "${B:?}/far-model"
out="$(deps MODEL_DIR_2="$B")"; rc=$?; [[ $rc != 0 && "$out" == *"resolve OUTSIDE"* && "$out" == *"set MODEL_DIR_2="* ]] \
  && ok "a link to a third place is still refused, and the setting is named" || bad "third place: rc $rc: $out"

echo "5. the launchers"
SLUG=llamacpp/qwen38-27b-single-iq4xs
COMPOSE="$(python3 -c 'import sys; sys.path.insert(0, "."); from scripts.lib.profiles.compose_registry import get_registry; print(get_registry()[sys.argv[1]]["compose_path"])' "$SLUG")"
fresh sw
while IFS=$'\t' read -r _ rel; do mkdir -p "$B/$(dirname "$rel")"; echo x > "$B/$rel"; done \
  < <(bash -c 'source scripts/preflight.sh; preflight_compose_weight_paths "$1"' _ "$COMPOSE")
[[ -n "$(ls -A "$B")" ]] || bad "fixture: $SLUG names no weights"
has "switch.sh --explain names the folder the model is in" "$(MODEL_DIR="$A" MODEL_DIR_2="$B" CLUB3090_CONFIG_DIR="$T/none" bash scripts/switch.sh --explain "$SLUG" 2>&1)" "$B/"
export FAKE_TEXT="--model /models/$(ls "$B" | head -1)/x"
S="$T/tree"; mkdir -p "$S"; for d in scripts models tools docs; do ln -s "$ROOT/$d" "$S/$d"; done; : > "$S/.env"
export MOCK_LOG="$T/docker.log" CLUB3090_SHM_CLEANUP=0 C3_LITELLM_FAKE_LIVE='' C3_LITELLM_RUNTIME="$T/runtime.yaml" PREFLIGHT_NO_FETCH=1
sw() { : > "$MOCK_LOG"; env -u MODEL_DIR -u MODEL_DIR_2 PATH="$T/bin:$PATH" "$@" timeout 240 bash "$S/scripts/switch.sh" --no-wait --no-owui --force "$SLUG" > "$T/sw.out" 2>&1
       command grep -E '^docker compose .* up -d' "$MOCK_LOG" | head -1; }
up="$(sw MODEL_DIR="$A" MODEL_DIR_2="$B")"
[[ "$up" == *"/compose-labels/model-dir-2-"*" up -d"* ]] && ok "compose up gets the override" || bad "up: '${up:-none}' ($(tail -3 "$T/sw.out"))"
eq "the launch writes nothing into MODEL_DIR" "$(ls -A "$A")" ""
saved="$T/saved"; mkdir -p "$saved"; printf 'MODEL_DIR=%s\nMODEL_DIR_2=%s\n' "$A" "$B" > "$saved/club3090.env"
up="$(sw CLUB3090_CONFIG_DIR="$saved")"
[[ "$up" == *"/compose-labels/model-dir-2-"* ]] && ok "… from the saved settings too" || bad "saved, switch.sh: '${up:-none}' ($(tail -3 "$T/sw.out"))"
G="$T/gpu-tree"; mkdir -p "$G"; git ls-files -z | tar --null -T - -cf - | tar -xf - -C "$G"
cat > "$T/bin/sudo" <<'MOCK'
#!/usr/bin/env bash
while [[ "${1:-}" == *=* ]]; do shift; done
[[ "${1:-}" == docker ]] && exec "$@"
exit 0
MOCK
gm() { local n="$1"; shift; : > "$T/gm-$n.log"
       env -u HF_TOKEN -u LITELLM_MASTER_KEY -u MODEL_DIR -u MODEL_DIR_2 PATH="$T/bin:$PATH" MOCK_LOG="$T/gm-$n.log" FAKE_SOURCE="$A" "$@" CLUB3090_DIR="$G" GPU_MODE_SETTLE_TIMEOUT=0 \
         timeout 180 bash "$G/scripts/gpu-mode.sh" 27b > "$T/gm-$n.out" 2>&1; }
gmup() { command grep -E 'compose .*-f fp8-mtp\.yml .* up -d' "$T/gm-$1.log" | head -1; }
gm saved CLUB3090_CONFIG_DIR="$saved" CLUB3090_DATA_DIR="$T/gm-data" & gm unset CLUB3090_DATA_DIR="$T/gm-data2" & wait
up="$(gmup saved)"
[[ "$up" == *"/compose-labels/model-dir-2-"* ]] && ok "gpu-mode adds it from the saved settings" || bad "saved, gpu-mode: '${up:-none}' ($(tail -3 "$T/gm-saved.out"))"
eq "… and nothing into MODEL_DIR" "$(ls -A "$A")" ""
up="$(gmup unset)"; [[ -n "$up" && "$up" != *model-dir-2* ]] && ok "gpu-mode without the setting: as before" || bad "unset, gpu-mode: '${up:-none}'"
if python3 -c 'import yaml' 2>/dev/null; then
  : > "$MOCK_LOG"
  env -u MODEL_DIR -u MODEL_DIR_2 PATH="$T/bin:$PATH" COMPOSE_BIN="$T/bin/docker compose" CLUB3090_CONFIG_DIR="$saved" CLUB3090_ESTATE_BOOT_LOG_DIR="$T/boot" \
    python3 - "$ROOT" "$SLUG" > "$T/estate.out" 2>&1 <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from scripts.lib.profiles import estate_cli as e
e.resolve_gpu_uuids = lambda idx: None                 # no nvidia-smi in a test
e.run_compose(e.InstanceSpec(name="t", compose_name=sys.argv[2], gpu_indices=(0,), port=8999), "up")
PY
  command grep -q 'model-dir-2-.* up -d' "$MOCK_LOG" && ok "the estate launcher adds it from the saved settings" || bad "saved, estate: $(cat "$MOCK_LOG") $(tail -2 "$T/estate.out")"
else
  echo "  - skipped the estate launcher: no PyYAML"
fi
mv "$B"/* "$A/"; model "$B/other"
up="$(sw MODEL_DIR="$A" MODEL_DIR_2="$B")"; [[ -n "$up" && "$up" != *model-dir-2* ]] && ok "moved to the first disk: the plain command" || bad "moved: '${up:-none}' ($(tail -3 "$T/sw.out"))"
up="$(sw MODEL_DIR="$A")"; [[ -n "$up" && "$up" != *model-dir-2* ]] && ok "MODEL_DIR_2 unset: the plain command" || bad "unset: '${up:-none}' ($(tail -3 "$T/sw.out"))"
up="$(sw MODEL_DIR="$A" MODEL_DIR_2=/opt)"; [[ -z "$up" ]] && ! command grep -qE ' (stop|rm|down)( |$)' "$MOCK_LOG" \
  && ok "a MODEL_DIR_2 that can't work stops before anything is torn down" || bad "bad setting reached docker: $(cat "$MOCK_LOG")"

echo "6. setup.sh"
python3 - "$T/place" <<'PY' && ok "the disk: where it already is, by space, on request, and never guessed with the disk away" || bad "placement (above)"
import os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from scripts.lib import model_dirs as m
base, n = Path(sys.argv[1]), 0
def dirs():
    global n
    n += 1
    a, b = base / str(n) / "a", base / str(n) / "b"
    a.mkdir(parents=True); b.mkdir()
    return m.Dirs(a, str(b))
def space(a, b):
    m.free_gb = lambda p: a if str(p).endswith("/a") else b
def refused(f, text):
    try: f()
    except m.ModelDirError as e: assert text in str(e), e
    else: raise AssertionError("not refused: " + text)
d = dirs(); space(500, 500)
assert m.place(d, [("x", 20)]) == (20, 0, [])
assert m.place(d, [("x", 20), ("y", 2)], "second") == (0, 22, ["x", "y"])
space(25, 500)
assert m.place(d, [("x", 20), ("y", 2)]) == (0, 22, ["x", "y"]) and not any(d.main.iterdir()) and not os.listdir(d.second)
space(500, 500); (Path(d.second) / "x").mkdir(); (Path(d.second) / "x/part").write_text("1")
assert m.place(d, [("x", 20), ("z", 5)], "first") == (5, 20, ["x"])          # a started download stays where it is
(d.main / "w").mkdir(); (d.main / "w/part").write_text("1")
assert m.place(d, [("w", 20), ("z", 5)], "second") == (20, 5, ["z"])
space(5, 5)
assert m.place(dirs(), [("x", 20)]) == (20, 0, [])          # setup's own disk check says so
refused(lambda: m.place(dirs(), [("x", 20)], "second"), "only 5 GB free")
assert m.place(dirs(), [("x", 20)], "second", check_room=False).second_gb == 20
space(500, 500); d = dirs(); os.rmdir(d.second); (d.main / "h").mkdir(); (d.main / "h/f").write_text("1")
refused(lambda: m.place(d, [("x", 20)]), "DOWNLOAD_TO=first")
assert m.place(d, [("x", 20)], "first") == (20, 0, []) and m.place(d, [("h", 1)]) == (1, 0, [])
assert not os.path.exists(d.second), "created a folder on a disk that isn't there"
PY
fresh dl
{ awk '/^weights_root\(\) \{/{f=1} f{print} f&&/^\}$/{exit}' scripts/setup.sh; awk '/^_hf_download_repo\(\) \{/{f=1} f{print} f&&/^\}$/{exit}' scripts/setup.sh; } > "$T/fn.sh"
cat > "$T/bin/hf" <<'MOCK'
#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do [[ "$1" == --local-dir ]] && { mkdir -p "$2"; echo data >> "$2/model.safetensors"; }; shift; done
MOCK
chmod +x "$T/bin/hf"
dl() { MODEL_DIR="$A" MODEL_DIR_2="$B" bash -c 'set -uo pipefail; source scripts/lib/model-dirs.sh; source "$1"; ensure_hf_cli() { return 0; }
         _TO_SECOND="$2"; WEIGHTS_ROOT="$(weights_root some-model)"; _hf_download_repo some/repo some-model' _ "$T/fn.sh" "$1" > "$T/dl.out" 2>&1; }
dl ",some-model,"; [[ -f "$B/some-model/model.safetensors" && -z "$(ls -A "$A")" ]] && ok "a download lands on the second disk, and nothing in MODEL_DIR" || bad "download went elsewhere: $(cat "$T/dl.out")"
dl ","; eq "… and a second run goes on there" "$(wc -l < "$B/some-model/model.safetensors"):$(ls -A "$A")" "2:"
rm -r "${B:?}/some-model"; dl ","; [[ -f "$A/some-model/model.safetensors" ]] && ok "by default it lands in MODEL_DIR" || bad "default: $(cat "$T/dl.out")"

echo "7. weights.sh"
if python3 -c 'import yaml' 2>/dev/null; then
  fresh ws
  MODEL_DIR_2="$B" python3 - "$ROOT" "$A" "$B" <<'PY' && ok "shown, planned for removal and refused when shared or in use, on the second disk" || bad "weights.sh (above)"
import json, os, sys
from pathlib import Path
root, a, b = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path[:0] = [str(root / "scripts/lib"), str(root / "scripts/lib/profiles"), str(root)]
import weights_folders as w
groups = {}                       # two slugs with the same GGUF weights, and one that has nothing to do with them
for slug, e in w.compose_registry.get_registry().items():
    if str(e.get("engine")).startswith("llamacpp"):
        groups.setdefault((e["model"], e["weights_variant"]), []).append(slug)
slug, partner = next(g for g in groups.values() if len(g) > 1)[:2]
other = next(s for s in w.compose_registry.get_registry() if s.startswith("sgl/"))
index = lambda: w.build_index(root, a, slugs={slug, partner, other})
for m in index().of(slug):
    for f in m.files:
        p = Path(b) / m.subdir / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("weights")
running = []
w._docker_json = lambda docker, args: " ".join(map(str, range(len(running)))) if args[0] == "ps" else json.dumps(running)
idx = index(); show = w.show(idx, slug)
assert show["folders"] and all(f["path"].startswith(b + "/") and f["state"] == "complete" for f in show["folders"]), show["folders"]
os.environ["MODEL_DIR_2"] = ""; alone = index(); os.environ["MODEL_DIR_2"] = b
assert w.weights_complete(idx, slug) and not w.weights_complete(alone, slug)
plan = w.plan_remove(idx, slug)
assert plan.targets and all(t["resolved"].startswith(b + "/") for t in plan.targets), plan.targets
assert {r["code"] for r in plan.refusals} == {"shared"}, plan.refusals
# A running container's view mounts every model: it counts as one mount of everything does.
folder = show["folders"][0]["resolved"]
def refused(user):
    running[:] = [{"Name": "/c", "Config": {"Labels": {"com.docker.compose.project.config_files": idx.registry[user]["compose_path"]}}, "Mounts": [
        {"Type": "bind", "Source": "/data/model-views/abc", "Destination": "/models"},
        {"Type": "bind", "Source": folder, "Destination": "/models/" + os.path.relpath(folder, b)}]}]
    return [r for r in w.plan_remove(idx, slug).refusals if r["code"] == "container"]
assert refused(slug) and refused(partner), "a running user of the files wasn't refused"
assert not refused(other), "a container that doesn't use them blocks the removal"
PY
else
  echo "  - skipped weights.sh: no PyYAML"
fi

echo "8. one lookup"
python3 - <<'PY' && ok "no script or c3 screen joins a model's name onto MODEL_DIR by itself; every launcher is wired" || bad "a path that misses the second disk, or a launcher that isn't wired (above)"
import re, subprocess
from pathlib import Path
code = lambda f: re.sub(r"(?m)^\s*#.*$", "", Path(f).read_text(encoding="utf-8"))
need = {"scripts/switch.sh": ["club_second_dir_use", "club_second_dir_override"], "scripts/gpu-mode.sh": ["club_second_dir_use", "club_second_dir_override"],
        "scripts/launch.sh": ["club_second_dir_use"], "scripts/setup.sh": ["club_second_dir_use", "club_second_dir_place"],
        "scripts/lib/profiles/estate_cli.py": ["model_dirs.override_for("],
        "tools/serve-cockpit/club3090_cockpit/services.py": ["_second_model_dir_args(compose_path, env)", "_second_model_dir_args(rel, {})"]}
miss = [f"{f}: {w}" for f, ws in need.items() for w in ws if w not in code(f)]
join = re.compile(r"""\$\{?(MODEL_DIR|model_dir)\}?/|MODEL_DIR["']\]?\)?\s*/|[Mm]odel_dir\(\)\)?\s*/|\bmodel_dir\)?\s*/\s|path\.join\([^)]*(MODEL_DIR|model_dir)\b""")
# the lookup itself, a folder it chose, text shown when MODEL_DIR isn't set, and what isn't a model
fine = (".cache", "comfyui", "WEIGHTS_ROOT:-", "item_path#", "return Path(self.weights_model_dir()) / rel",
        "return Path(model_dir) / meta.subdir", "model_dir / m.", "model_dir / hf_token", "_at.get(", 'model_dir / "config.json"')
for f in subprocess.run(["git", "ls-files", "scripts/*.sh", "scripts/*.py", "services/*.sh", "tools/serve-cockpit/club3090_cockpit/*.py"],
                        capture_output=True, encoding="utf-8", check=True).stdout.split():
    if "/tests/" not in f and f != "scripts/lib/model_dirs.py":
        miss += [f"{f}: {ln.strip()[:150]}" for ln in code(f).splitlines() if join.search(ln) and not any(t in ln for t in fine)]
print("\n".join(miss)); raise SystemExit(bool(miss))
PY

[ "$fail" -eq 0 ] && echo "test-model-dir-2: ok" || { echo "test-model-dir-2: FAIL"; exit 1; }
