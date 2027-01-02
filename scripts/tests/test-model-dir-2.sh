#!/usr/bin/env bash
# c3-test-tier: catalog
# test-model-dir-2 — a second models folder (MODEL_DIR_2, scripts/lib/model_dirs.py).
#
# Everything reads one MODEL_DIR. A model that exists only in MODEL_DIR_2 gets a link there,
# and a launch of a compose that mounts all of MODEL_DIR also mounts MODEL_DIR_2 at its own
# path, or the container would see a link that leads nowhere.
#
#   1. links: made, refreshed, never over real files, kept when the disk isn't mounted.
#   2. settings that can't work are refused; a saved pair isn't used with another MODEL_DIR.
#   3. the compose override: the compose's own access, only for whole-folder mounts.
#   4. which links a container can follow, hop by hop.
#   5. preflight: passes with MODEL_DIR_2, refuses without it, and a missing disk is not
#      reported as a missing download.
#   6. switch.sh, gpu-mode and the estate launcher hand compose the override, from the shell
#      and from the saved settings; with MODEL_DIR_2 unset compose runs as before.
#   7. setup.sh's placement: by free space, on request, and never on an unmounted disk.
#   8. every launcher that starts a model is wired.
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
# container) plus $FAKE_EXTRA (source:target); anything else is logged.
cat > "$T/bin/docker" <<'MOCK'
#!/usr/bin/env bash
if [[ "$1 " == "compose " && " $* " == *" config "* ]]; then
  exec python3 - <<'PY'
import json, os
v = [{"type": "bind", "source": os.environ.get("FAKE_SOURCE") or os.environ["MODEL_DIR"],
      "target": os.environ.get("FAKE_TARGET", "/models"), **({"read_only": True} if os.environ.get("FAKE_RO", "1") == "1" else {})}]
if os.environ.get("FAKE_EXTRA"):
    s, _, t = os.environ["FAKE_EXTRA"].partition(":"); v.append({"type": "bind", "source": s, "target": t})
print(json.dumps({"services": {"engine": {"image": "x", "volumes": v}, "helper": {"image": "y"}}}))
PY
fi
echo "docker $*" >> "${MOCK_LOG:-/dev/null}"
MOCK
for b in nvidia-smi curl sudo systemctl; do printf '#!/usr/bin/env bash\nexit 0\n' > "$T/bin/$b"; done
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH"
[[ "$(command -v docker)" == "$T/bin/docker" ]] || { echo "docker shim not first on PATH" >&2; exit 1; }

echo "1. links"
fresh links
model "$A/mine"; model "$A/both"; model "$B/both"; model "$B/theirs"; mkdir -p "$A/hollow" "$B/empty" "$B/.cache/x"; model "$B/hollow"
err="$(md link 2>&1)"
eq "a model only in the second folder is linked" "$(readlink "$A/theirs")" "$B/theirs"
eq "an EMPTY folder in MODEL_DIR gives way to the link" "$(readlink "$A/hollow")" "$B/hollow"
[[ -d "$A/both" && ! -L "$A/both" && -f "$A/both/config.json" ]] && ok "files in both: MODEL_DIR's copy stays" || bad "MODEL_DIR's own copy was replaced"
[[ ! -e "$A/empty" && ! -e "$A/.cache" ]] && ok "empty and hidden folders are not linked" || bad "linked an empty or hidden folder"
has "what was linked is said" "$err" "hollow, theirs"
eq "a second run changes and says nothing" "$(md link 2>&1)" ""
has "weights.sh folders names the model that is in both" "$(MODEL_DIR="$A" MODEL_DIR_2="$B" bash scripts/weights.sh folders)" "both: in both folders; the copy in MODEL_DIR is used"
ln -s "$B/not-ours-target" "$A/not-ours"; rm -rf "${B:?}/theirs"; err="$(md link 2>&1)"
[[ ! -L "$A/theirs" ]] && ok "a link whose model is gone is removed" || bad "dead link kept"
[[ -L "$A/not-ours" ]] && ok "a dead link we didn't make stays" || bad "removed a link we didn't make"
mv "$B" "$B.away"; has "second disk gone: a warning" "$(md link 2>&1)" "Is its disk mounted?"
mkdir "$B"; has "an empty mount point: the same warning" "$(md link 2>&1)" "Is its disk mounted?"
[[ -L "$A/hollow" ]] && ok "… and the links stay" || bad "links were removed while the disk was away"
rmdir "$B"; mv "$B.away" "$B"

echo "2. settings"
refuse() { local out rc; out="$(MODEL_DIR="$A" MODEL_DIR_2="$2" python3 scripts/lib/model_dirs.py link 2>&1)"; rc=$?
           [[ $rc == 2 && "$out" == *"$3"* ]] && ok "$1" || bad "$1: rc $rc: $out"; }
refuse "a relative path" "models2" "must be a full path"
refuse "a ~ path" "~/models" "must be a full path"
refuse "a system folder" "/opt" "system folder"
refuse "the same folder" "$A/" "must be separate"
refuse "a folder inside MODEL_DIR" "$A/mine" "must be separate"
refuse "a folder that contains MODEL_DIR" "$T/links" "must be separate"
mkdir -p "$T/cfg" "$T/other"; printf 'MODEL_DIR=%s\nMODEL_DIR_2=%s\n' "$A" "$B" > "$T/cfg/club3090.env"
CLUB3090_CONFIG_DIR="$T/cfg" MODEL_DIR="$T/other" MODEL_DIR_2="$B" python3 scripts/lib/model_dirs.py link 2> "$T/err"
[[ -z "$(ls -A "$T/other")" ]] && ok "a saved pair isn't used with another MODEL_DIR (an empty folder stays empty)" || bad "another MODEL_DIR got the saved second folder's models: $(ls "$T/other")"
has "… and that is said" "$(cat "$T/err")" "so it is not used"
rm "$A/hollow"; CLUB3090_CONFIG_DIR="$T/cfg" bash scripts/weights.sh folders > /dev/null
[[ -L "$A/hollow" ]] && ok "the saved pair works" || bad "the saved pair was not used"

echo "3. the compose override"
cat > "$T/c.yml" <<< 'services: {engine: {image: x}}'
ov() { md override --compose "$T/c.yml"; }
f="$(ov)"; has "a whole-folder mount gets one" "$f" "$T/data/compose-labels/model-dir-2-"
has "… at the same path in the container" "$(cat "$f")" "target: \"$B\""
has "… read-only like the compose's own mount" "$(cat "$f")" "read_only: true"
has "… which docker must not create" "$(cat "$f")" "create_host_path: false"
[[ "$(cat "$f")" != *helper* ]] && ok "a service that doesn't mount MODEL_DIR gets none" || bad "helper got a mount"
has "a writable compose keeps its access" "$(cat "$(FAKE_RO=0 FAKE_TARGET=/root/.cache/huggingface ov)")" "read_only: false"
eq "a compose that mounts one model's folder needs none" "$(FAKE_SOURCE="$A/mine" ov)" ""
out="$(FAKE_TARGET="$B" ov 2>&1)"; eq "a path the container already uses is refused (rc)" "$?" 2
has "… with the reason" "$out" "is already taken by"
eq "disk away: no override" "$(MODEL_DIR="$A" MODEL_DIR_2="$T/nope" python3 scripts/lib/model_dirs.py override --compose "$T/c.yml")" ""
ln -s "$B" "$T/alias"
has "a MODEL_DIR_2 that is itself a link is mounted at its real path too" \
  "$(cat "$(MODEL_DIR="$A" MODEL_DIR_2="$T/alias" python3 scripts/lib/model_dirs.py override --compose "$T/c.yml")")" "target: \"$B\""

echo "4. what a container can follow"
sees() { md sees --file "$A/$1" && echo yes || echo no; }
model "$T/third/x"; ln -s "$T/third/x" "$A/third"; ln -s "$T/third/x" "$B/hop"; ln -s "$B/hop" "$A/hop"
ln -s mine "$A/alias"; ln -s "../second/hollow" "$A/rel"
eq "a real folder" "$(sees mine/config.json)" yes
eq "a link into the second folder" "$(sees hollow/config.json)" yes
eq "a relative link inside MODEL_DIR" "$(sees alias/config.json)" yes
eq "a link to a third place" "$(sees third/config.json)" no
eq "a link into the second folder that leads on to a third place" "$(sees hop/config.json)" no
eq "a relative link that climbs out" "$(sees rel/config.json)" no

echo "5. preflight"
cat > "$T/vllm.yml" <<'YAML'
services:
  v:
    image: vllm/vllm-openai:v0.36.0
    volumes:
      - ${MODEL_DIR:-/x}:/root/.cache/huggingface
    command: ["--model", "/root/.cache/huggingface/far-model"]
YAML
fresh pre; model "$B/far-model"; model "$B/other"; md link 2>/dev/null
deps() { ( export MODEL_DIR="$A" PREFLIGHT_NO_FETCH=1 ROOT_DIR="$ROOT" "$@"; source scripts/preflight.sh; preflight_compose_deps "$T/vllm.yml" ) 2>&1; }
out="$(deps MODEL_DIR_2="$B")"; eq "a model in the second folder passes" "$?:$out" "0:"
out="$(deps MODEL_DIR_2=)"; rc=$?; [[ $rc != 0 ]] && ok "the same link without MODEL_DIR_2 is refused" || bad "a link the container can't follow passed"
has "… and the setting is named" "$out" "set MODEL_DIR_2="
mv "$B" "$B.away"; out="$(deps MODEL_DIR_2="$B")"; rc=$?
[[ $rc != 0 && "$out" == *"on another disk that isn't there now"* ]] && ok "disk away: said so" || bad "disk away: rc $rc: $out"
[[ "$out" != *"scripts/setup.sh "*"far-model"* && "$out" != *"aren't on host"* ]] && ok "… and not as a missing download" || bad "disk away reads as a missing download: $out"
mv "$B.away" "$B"

echo "6. switch.sh"
SLUG=llamacpp/qwen38-27b-single-iq4xs
COMPOSE="$(python3 -c 'import sys; sys.path.insert(0, "."); from scripts.lib.profiles.compose_registry import get_registry; print(get_registry()[sys.argv[1]]["compose_path"])' "$SLUG")"
fresh sw
while IFS=$'\t' read -r _ rel; do mkdir -p "$B/$(dirname "$rel")"; echo x > "$B/$rel"; done \
  < <(bash -c 'source scripts/preflight.sh; preflight_compose_weight_paths "$1"' _ "$COMPOSE")
[[ -n "$(ls -A "$B")" ]] || bad "fixture: $SLUG names no weights"
S="$T/tree"; mkdir -p "$S"; for d in scripts models tools docs; do ln -s "$ROOT/$d" "$S/$d"; done; : > "$S/.env"
export MOCK_LOG="$T/docker.log" CLUB3090_SHM_CLEANUP=0 C3_LITELLM_FAKE_LIVE='' C3_LITELLM_RUNTIME="$T/runtime.yaml" PREFLIGHT_NO_FETCH=1
sw() { : > "$MOCK_LOG"; env -u MODEL_DIR -u MODEL_DIR_2 PATH="$T/bin:$PATH" "$@" timeout 240 bash "$S/scripts/switch.sh" --no-wait --no-owui --force "$SLUG" > "$T/sw.out" 2>&1
       command grep -E '^docker compose .* up -d' "$MOCK_LOG" | head -1; }
up="$(sw MODEL_DIR="$A" MODEL_DIR_2="$B")"
[[ "$up" == *"/compose-labels/model-dir-2-"*" up -d"* ]] && ok "compose up gets the override" || bad "up: '${up:-none}' ($(tail -3 "$T/sw.out"))"
has "the launch says what it linked" "$(cat "$T/sw.out")" "[switch] linked from MODEL_DIR_2"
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
gm() { : > "$MOCK_LOG"; env -u HF_TOKEN -u LITELLM_MASTER_KEY -u MODEL_DIR -u MODEL_DIR_2 PATH="$T/bin:$PATH" FAKE_SOURCE="$A" "$@" CLUB3090_DIR="$G" GPU_MODE_SETTLE_TIMEOUT=0 \
         timeout 180 bash "$G/scripts/gpu-mode.sh" 27b > "$T/gm.out" 2>&1
       command grep -E 'compose .*-f fp8-mtp\.yml .* up -d' "$MOCK_LOG" | head -1; }
up="$(gm CLUB3090_CONFIG_DIR="$saved")"
[[ "$up" == *"/compose-labels/model-dir-2-"* ]] && ok "gpu-mode adds it from the saved settings" || bad "saved, gpu-mode: '${up:-none}' ($(tail -3 "$T/gm.out"))"
up="$(gm)"; [[ -n "$up" && "$up" != *model-dir-2* ]] && ok "gpu-mode without the setting: as before" || bad "unset, gpu-mode: '${up:-none}'"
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
rm -rf "$A"; mkdir -p "$A"; cp -r "$B/." "$A/"
up="$(sw MODEL_DIR="$A")"; [[ -n "$up" && "$up" != *model-dir-2* ]] && ok "MODEL_DIR_2 unset: compose up as before" || bad "unset: '${up:-none}' ($(tail -3 "$T/sw.out"))"
up="$(sw MODEL_DIR="$A" MODEL_DIR_2=/opt)"; [[ -z "$up" ]] && ! command grep -qE ' (stop|rm|down)( |$)' "$MOCK_LOG" \
  && ok "a MODEL_DIR_2 that can't work stops before anything is torn down" || bad "bad setting reached docker: $(cat "$MOCK_LOG")"

echo "7. setup.sh's placement"
python3 - "$T/place" <<'PY' && ok "placement: by space, on request, leftovers, no room, no disk" || bad "placement (above)"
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
assert m.place(d, [("x/q4", 20)]) == (20, 0, []) and not (d.main / "x").exists()
space(25, 500)
assert m.place(d, [("x/q4", 20), ("x/mmproj", 1), ("y", 2)]) == (0, 23, ["x", "y"])
assert os.readlink(d.main / "x") == d.second + "/x"
space(500, 500)          # an earlier try left empty folders: decided again, and cleaned up
assert m.place(d, [("x/q4", 20)], "first") == (20, 0, []) and not os.path.lexists(d.main / "x") and not os.path.exists(d.second + "/x")
assert m.place(d, [("x/q4", 20)], "second") == (0, 20, ["x"])
(d.main / "x" / "part").write_text("1")          # a started download stays where it is
assert m.place(d, [("x/q4", 20), ("z", 5)], "first") == (5, 20, [])
space(5, 5)
assert m.place(dirs(), [("x", 20)]) == (20, 0, [])          # setup's own disk check says so
refused(lambda: m.place(dirs(), [("x", 20)], "second"), "only 5 GB free")
assert m.place(dirs(), [("x", 20)], "second", check_room=False).second_gb == 20
space(5, 500); d = dirs(); os.rmdir(d.second)
refused(lambda: m.place(d, [("x", 20)]), "isn't there")
assert not os.path.exists(d.second), "created a folder on a disk that isn't there"
os.symlink(d.second + "/w", d.main / "w")
refused(lambda: m.place(d, [("w", 20)]), "isn't there")
PY
cat > "$T/bin/hf" <<'MOCK'
#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do [[ "$1" == --local-dir ]] && { mkdir -p "$2"; echo data > "$2/model.safetensors"; }; shift; done
MOCK
chmod +x "$T/bin/hf"; fresh dl
MODEL_DIR="$A" MODEL_DIR_2="$B" python3 scripts/lib/model_dirs.py place --to second some-model=1 > "$T/placed" 2>&1 || true
awk '/^_hf_download_repo\(\) \{/{f=1} f{print} f&&/^\}$/{exit}' scripts/setup.sh > "$T/fn.sh"
MODEL_DIR="$A" bash -c 'set -uo pipefail; source "$1"; ensure_hf_cli() { return 0; }; _hf_download_repo some/repo some-model' _ "$T/fn.sh" > "$T/dl.out" 2>&1
if [[ "$(cat "$T/placed")" == "0 1 some-model" ]]; then
  [[ -f "$B/some-model/model.safetensors" ]] && ok "setup.sh's download lands in the second folder" || bad "download went elsewhere: $(cat "$T/dl.out")"
else bad "place: $(cat "$T/placed")"; fi

echo "8. every launcher"
python3 - <<'PY' && ok "switch.sh, gpu-mode, the estate launcher and c3's generated serve add the override; launch.sh and setup.sh link" || bad "a launcher isn't wired (above)"
import re
from pathlib import Path
need = {"scripts/switch.sh": ["club_second_dir_link", "club_second_dir_override"],
        "scripts/gpu-mode.sh": ["club_second_dir_link", "club_second_dir_override"],
        "scripts/launch.sh": ["club_second_dir_link"], "scripts/setup.sh": ["club_second_dir_link", "club_second_dir_place"],
        "scripts/lib/profiles/estate_cli.py": ["model_dirs.override_for("],
        "tools/serve-cockpit/club3090_cockpit/services.py": ["_second_model_dir_args(compose_path, env)", "model_dirs.write_override("]}
miss = [f"{f}: {w}" for f, ws in need.items() for w in ws
        if w not in re.sub(r"(?m)^\s*#.*$", "", Path(f).read_text(encoding="utf-8"))]
print("\n".join(miss)); raise SystemExit(bool(miss))
PY

[ "$fail" -eq 0 ] && echo "test-model-dir-2: ok" || { echo "test-model-dir-2: FAIL"; exit 1; }
