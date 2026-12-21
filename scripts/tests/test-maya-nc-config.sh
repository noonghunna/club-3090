#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard: the NemoChonk-Nano-95B-A7B Project Maya recipe (models/nemochonk-nano-95b-a7b/strata-maya/launcher/) writes
# club-3090's launch settings into maya-nemochonk.json at every boot (nc_prepare.py config() through nc_settings.py),
# the way Maya's setup writes that config (maya.py write_config_nemochonk / nemochonk_platform_args, v1.2.35). Runs the
# launcher's own functions against scratch folders (no /opt/maya, no weights):
#   1. no settings, per quant: effort high; sampling 1.0 / 1.0 / min_p 0.005; the name nemochonk-nano-95b-a7b (the model id); the
#      installer record Maya's setup writes (family nemochonk, the manifest's quant name, nemochonk_quant = Maya's
#      key); args --serve --backend cuda --model <the first part> --max-context --kv auto --drafting --mmproj
#      <the projector>; no --gpus on one GPU, --drafting off there except Maya-S (auto, club-3090's A/B); auto and
#      --gpus 0..N-1 on two or four;
#   2. each setting lands on Maya's key; none / off / minimal / ENABLE_THINKING=false run at low (no off for this model
#      on Maya), with a note; medium / xhigh become high / max;
#   3. the config is rewritten from scratch each time, so a setting removed is gone;
#   4. a bad value exits 2 from `validate` and stops nc_prepare.py's main() before it looks at any file;
#   5. verify(): a file whose SHA-256 is wrong stops the boot; a matching set is recorded and not hashed again;
#   6. every key a setting writes has evidence that the pinned Maya reads it (engine_config_reads.py check);
#   7. tokenizer(): the image's tool runs once on the first part and is not run again while the GGUF and the tool are
#      the same; a changed GGUF runs it again; a failed extraction stops the boot;
#   8. the launcher's SHA-256 tables name the files the model profile downloads, and the composes mount them: each
#      compose's quant tag, its quant folder, the projector, its GPU count and port match the registry entry; one card
#      is base.yml (no drafter) except Maya-S (mtp.yml: it drafts on one card), two and four are mtp.yml.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1   # the launcher folder is mounted into the container: leave no __pycache__
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
L="models/nemochonk-nano-95b-a7b/strata-maya/launcher"

rc=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; rc=1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
SETTINGS="REASONING_EFFORT ENABLE_THINKING TEMP TOP_P TOP_K MIN_P PRESENCE_PENALTY REPEAT_PENALTY SERVED_NAME LOOP_GUARD KV DRAFTING THREADS VRAM_RESERVE_GB CONTEXT"
clean() { for v in $SETTINGS; do printf -- '-u %s ' "$v"; done; }
# config() for a tag into $work/<tag>/maya-nemochonk.json on the given GPUs, with the given settings:
#   write <tag> <gpus> [K=V ...]
write() {
  local tag="$1" gpus="$2"; shift 2
  env $(clean) "$@" python3 - "$L" "$work" "$tag" "$gpus" <<'PY'
import sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import nc_prepare
tag = sys.argv[3]
d = Path(sys.argv[2]) / tag; d.mkdir(exist_ok=True)
f = {"gguf": [Path("/gguf") / n for n in nc_prepare.WEIGHTS[tag]["gguf"]],
     "vision": [Path("/vision") / n for n in nc_prepare.VISION]}
nc_prepare.config(tag, d, f, d / "maya-nemochonk" / "tokenizer", types.SimpleNamespace(gpus=sys.argv[4], context=65536))
PY
}
T=nemochonk-maya-s   # the tag sections 2-3 write
get() { python3 -c "import json,sys; c=json.load(open('$work/$T/maya-nemochonk.json')); a=c['args']; print(eval(sys.argv[1]))" "$1"; }
arg() { get "a[a.index('$1')+1] if '$1' in a else None"; }
P=NemoChonk-Nano-95B-A7B-Preview

echo "== 1. no settings, per quant and GPU count"
for tag in nemochonk-maya-s nemochonk-maya-m nemochonk-maya-l; do
  T=$tag; key="${tag#nemochonk-}"; Q="Maya-$(tr '[:lower:]' '[:upper:]' <<<"${key#maya-}")"   # maya-s -> Maya-S
  write "$tag" 0 >/dev/null || { bad "$tag: config() failed with no settings"; continue; }
  [[ "$(get 'c["sampling"]')" == "{'temperature': 1.0, 'top_p': 1.0, 'min_p': 0.005}" ]] \
    && ok "$tag: sampling 1.0 / 1.0 / min_p 0.005" || bad "$tag sampling: $(get 'c["sampling"]')"
  [[ "$(get 'c["reasoning_effort"], c["model_name"], c["exe"], c["backend"]')" == "('high', 'nemochonk-nano-95b-a7b', '/opt/maya/build/maya-nemochonk', 'cuda')" ]] \
    && ok "$tag: effort high, served as nemochonk-nano-95b-a7b, maya-nemochonk on cuda" \
    || bad "$tag: $(get 'c.get("reasoning_effort"), c.get("model_name"), c["exe"], c.get("backend")')"
  # Maya names the quant and picks the model's defaults from these (maya_quants.py model_defaults, the dashboard)
  [[ "$(get 'c["installer"]["family"], c["installer"]["quant"], c["installer"]["nemochonk_quant"], c["installer"]["mtp"]')" == "('nemochonk', '$P-$Q', '$key', 'builtin')" ]] \
    && ok "$tag: installer family nemochonk, quant $P-$Q, nemochonk_quant $key, mtp builtin" || bad "$tag installer: $(get 'c["installer"]')"
  first="$(python3 -c "import sys; sys.path.insert(0, '$L'); import nc_prepare; print(next(iter(nc_prepare.WEIGHTS['$tag']['gguf'])))")"
  [[ "$(get 'a[:5]')" == "['--serve', '--backend', 'cuda', '--model', '/gguf/$first']" ]] \
    && ok "$tag: --serve --backend cuda --model <its first part>" || bad "$tag head: $(get 'a')"
  # Maya-S drafts on one card by club-3090's own A/B (nc_settings.DRAFT_ON_ONE_GPU); Maya-M / Maya-L keep Maya's rule
  [[ $tag == nemochonk-maya-s ]] && d1=auto || d1=off
  [[ "$(arg --max-context) $(arg --kv) $(arg --drafting) $(arg --mmproj) $(arg --gpus)" == "65536 auto $d1 /vision/mmproj-$P-BF16.gguf None" ]] \
    && ok "$tag on one GPU: --max-context 65536, --kv auto, --drafting $d1, --mmproj the projector, no --gpus" || bad "$tag args: $(get 'a')"
  [[ "$(get '"--cpu-threads" in a or "--reserve-gb" in a or "loop_guard" in c or "--mtp" in a')" == False ]] \
    && ok "$tag: no --cpu-threads / --reserve-gb / loop_guard / --mtp: the engine's own (the MTP block is in the GGUF)" \
    || bad "$tag: an unset setting was written: $(get 'a')"
  [[ "$(get 'c["gpu"]') $(get 'c["log"].endswith("/'"$tag"'/maya-nemochonk.log")') $(get 'c["chat_template"].endswith("/'"$tag"'/maya-nemochonk/tokenizer/chat_template.jinja")')" == "[0] True True" ]] \
    && ok "$tag: GPU [0]; the log and the tokenizer in the quant's folder" || bad "$tag gpu/log: $(get 'c["gpu"], c["log"], c["chat_template"]')"
done
T=nemochonk-maya-m
write $T 0,1 >/dev/null
[[ "$(arg --gpus) $(arg --drafting) $(get 'c["gpu"]')" == "0,1 auto [0, 1]" ]] && ok "two GPUs: --gpus 0,1, --drafting auto" || bad "two GPUs: $(get 'a, c["gpu"]')"
write $T 0,1,2,3 >/dev/null
[[ "$(arg --gpus) $(arg --drafting) $(get 'c["gpu"]')" == "0,1,2,3 auto [0, 1, 2, 3]" ]] && ok "four GPUs: --gpus 0,1,2,3, --drafting auto" || bad "four GPUs: $(get 'a, c["gpu"]')"

T=nemochonk-maya-s
echo "== 2. each setting reaches Maya's key"
write $T 0 REASONING_EFFORT=medium TEMP=0.7 TOP_P=0.9 TOP_K=40 MIN_P=0.05 PRESENCE_PENALTY=0.5 REPEAT_PENALTY=1.1 \
      THREADS=7 VRAM_RESERVE_GB=2.5 KV=q8 DRAFTING=mtp >/dev/null || bad "config() failed"
[[ "$(get 'c["reasoning_effort"]')" == high ]] && ok "medium -> high" || bad "effort: $(get 'c["reasoning_effort"]')"
[[ "$(arg --cpu-threads) $(arg --reserve-gb) $(arg --kv) $(arg --drafting)" == "7 2.5 q8 mtp" ]] \
  && ok "THREADS / VRAM_RESERVE_GB / KV / DRAFTING -> --cpu-threads 7 --reserve-gb 2.5 --kv q8 --drafting mtp" || bad "args: $(get 'a')"
[[ "$(get 'a.count("--kv"), a.count("--drafting"), a.index("--mmproj") > a.index("--drafting")')" == "(1, 1, True)" ]] \
  && ok "each flag once, in Maya's setup's order" || bad "flag order: $(get 'a')"
[[ "$(get 'sorted(c["sampling"].items())')" == "[('min_p', 0.05), ('presence_penalty', 0.5), ('repetition_penalty', 1.1), ('temperature', 0.7), ('top_k', 40), ('top_p', 0.9)]" ]] \
  && ok "sampler settings" || bad "sampling: $(get 'c["sampling"]')"
write $T 0 TEMP=0.6 >/dev/null
[[ "$(get 'sorted(c["sampling"].items())')" == "[('min_p', 0.005), ('temperature', 0.6), ('top_p', 1.0)]" ]] \
  && ok "TEMP=0.6 replaces only the temperature of the card's sampling" || bad "TEMP: $(get 'c["sampling"]')"
write $T 0 REASONING_EFFORT=xhigh >/dev/null; [[ "$(get 'c["reasoning_effort"]')" == max ]] && ok "xhigh -> max" || bad "xhigh"
write $T 0 REASONING_EFFORT=max >/dev/null; [[ "$(get 'c["reasoning_effort"]')" == max ]] && ok "max -> max" || bad "max"
for e in none off minimal; do
  out="$(write $T 0 REASONING_EFFORT=$e)"
  [[ "$(get 'c["reasoning_effort"]')" == low ]] && command grep -q "always thinks" <<<"$out" \
    && ok "$e -> low, with a note (no off on Maya)" || bad "$e: $(get 'c["reasoning_effort"]') $out"
done
write $T 0 SERVED_NAME=llm >/dev/null; [[ "$(get 'c["model_name"]')" == llm ]] && ok "SERVED_NAME=llm -> model_name llm" || bad "served name: $(get 'c["model_name"]')"
write $T 0 LOOP_GUARD=false >/dev/null; [[ "$(get 'c["loop_guard"]')" == False ]] && ok "LOOP_GUARD=false -> loop_guard false" || bad "loop guard off: $(get 'c.get("loop_guard")')"
write $T 0,1 DRAFTING=off >/dev/null; [[ "$(arg --drafting)" == off ]] && ok "DRAFTING=off wins over two GPUs' auto" || bad "drafting off: $(get 'a')"
out="$(write $T 0 ENABLE_THINKING=false REASONING_EFFORT=max)"
[[ "$(get 'c["reasoning_effort"]')" == low ]] && command grep -q "wins over REASONING_EFFORT=max" <<<"$out" \
  && ok "ENABLE_THINKING=false -> low, winning over REASONING_EFFORT, with a note" || bad "thinking off: $out"
write $T 0 ENABLE_THINKING=true REASONING_EFFORT=max >/dev/null
[[ "$(get 'c["reasoning_effort"]')" == max ]] && ok "ENABLE_THINKING=true leaves the effort" || bad "thinking on: $(get 'c["reasoning_effort"]')"

echo "== 3. a removed setting is gone"
write $T 0 >/dev/null
[[ "$(get 'c["reasoning_effort"], c["model_name"], "--cpu-threads" in a, "--reserve-gb" in a, "loop_guard" in c, a[a.index("--kv")+1], a[a.index("--drafting")+1], c["sampling"]')" == "('high', 'nemochonk-nano-95b-a7b', False, False, False, 'auto', 'auto', {'temperature': 1.0, 'top_p': 1.0, 'min_p': 0.005})" ]] \
  && ok "back to the defaults" || bad "a setting lingered: $(get 'c["reasoning_effort"], c["model_name"], a, c["sampling"]')"

echo "== 4. a bad value"
for probe in REASONING_EFFORT=auto REASONING_EFFORT=HIGH REASONING_EFFORT=75 ENABLE_THINKING=off TEMP=x TOP_P=0 TOP_K=0 \
             MIN_P=2 PRESENCE_PENALTY=-1 REPEAT_PENALTY=0 THREADS=0 THREADS=four VRAM_RESERVE_GB=-1 LOOP_GUARD=off \
             KV=q4_0 KV=f32 DRAFTING=yes CONTEXT=4095 CONTEXT=64K; do
  err="$(env $(clean) "$probe" python3 "$L/nc_settings.py" validate 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "$probe refused" || bad "$probe: rc=$r $err"
done
err="$(env $(clean) "SERVED_NAME=my model" python3 "$L/nc_settings.py" validate 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *SERVED_NAME* ]] && ok "SERVED_NAME with a space refused" || bad "SERVED_NAME=my model: rc=$r $err"
for good in REASONING_EFFORT=none KV=auto DRAFTING=mtp+lookup VRAM_RESERVE_GB=0 CONTEXT=1048576; do
  err="$(env $(clean) "$good" python3 "$L/nc_settings.py" validate 2>&1)"; r=$?
  [[ $r -eq 0 ]] && ok "$good accepted" || bad "$good refused: rc=$r $err"
done
nowhere=(--src "$work/nowhere" --vision "$work/nowhere" --data "$work")
err="$(env $(clean) REASONING_EFFORT=auto python3 "$L/nc_prepare.py" --tag nemochonk-maya-s "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *REASONING_EFFORT* && "$err" != *missing* ]] \
  && ok "nc_prepare.py stops on it before looking at the files" || bad "main(): rc=$r $err"
err="$(env $(clean) python3 "$L/nc_prepare.py" --tag nemochonk-maya-l "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *missing:* && "$err" == *setup.sh* && "$err" == *MXFP4-00002-of-00002* && "$err" == *mmproj-* ]] \
  && ok "missing weights: stops, names every file (both parts and the projector) and the download" || bad "missing weights: rc=$r $err"
err="$(env $(clean) python3 "$L/nc_prepare.py" --tag maya-s "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *"invalid choice"* ]] && ok "another recipe's tag (maya-s) is refused: the data folders stay apart" || bad "tag maya-s: rc=$r $err"

echo "== 5. verify(): the SHA-256 table stops a damaged file; a match is recorded"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import hashlib, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import nc_prepare as p
w = Path(sys.argv[2]) / "v"; w.mkdir()
f = w / "a.gguf"; f.write_bytes(b"good")
p.WEIGHTS["t"] = {"gguf": {"a.gguf": hashlib.sha256(b"good").hexdigest()}}
p.VISION.clear()
files = {"gguf": [f], "vision": []}
p.verify("t", files, w)                             # matches: recorded
calls = []
p.sha256 = lambda x: calls.append(x) or "never"     # a second verify must not hash again
p.verify("t", files, w)
print("rehashed" if calls else "not rehashed")
f.write_bytes(b"bad!")                               # same size, different bytes, and a later mtime
st = f.stat()
os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
p.sha256 = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
p.verify("t", files, w)
print("NOT STOPPED")
PY
)"
command grep -q "every file matches" <<<"$out" && command grep -q "not rehashed" <<<"$out" \
  && ok "a matching file is recorded and not hashed again" || bad "verify record: $out"
command grep -q "SHA-256 mismatch" <<<"$out" && ! command grep -q "NOT STOPPED" <<<"$out" \
  && ok "a changed file is hashed again and stops the boot" || bad "verify mismatch: $out"

echo "== 6. the pinned engine reads every key a setting writes (engine-config-reads.json; no docker)"
PYTHONDONTWRITEBYTECODE=1 python3 scripts/lib/profiles/engine_config_reads.py check --engine strata-maya:nc || rc=1

echo "== 7. tokenizer(): extracted once, again when the GGUF changes; a failed extraction stops the boot"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import nc_prepare as p
w = Path(sys.argv[2]) / "tk"; w.mkdir()
model = w / "m.gguf"; model.write_bytes(b"gguf")
log = w / "runs.txt"
tool = w / "extract.py"
tool.write_text("import sys, pathlib\n"
                f"open({str(log)!r}, 'a').write(sys.argv[1] + '\\n')\n"
                "out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)\n"
                "for n in ('vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json', 'chat_template.jinja'):\n"
                "    (out / n).write_text('x')\n")
d = w / "data"; d.mkdir()
t1 = p.tokenizer(model, d, False, python=sys.executable, tool=tool)
p.tokenizer(model, d, False, python=sys.executable, tool=tool)
print("runs after two calls:", len(log.read_text().splitlines()), "at", t1 == d / "maya-nemochonk" / "tokenizer")
st = model.stat()
os.utime(model, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
p.tokenizer(model, d, False, python=sys.executable, tool=tool)
print("runs after the GGUF changed:", len(log.read_text().splitlines()))
p.tokenizer(model, d, True, python=sys.executable, tool=tool)
print("runs after REPACK:", len(log.read_text().splitlines()))
tool.write_text("import sys; sys.exit('no tokenizer here')\n")
try:
    p.tokenizer(model, d, True, python=sys.executable, tool=tool)
    print("FAILED EXTRACTION ACCEPTED")
except SystemExit:
    print("failed extraction stops the boot")
PY
)"
command grep -q "^runs after two calls: 1 at True$" <<<"$out" && ok "extracted once into <tag>/maya-nemochonk/tokenizer, then up to date" || bad "tokenizer once: $out"
command grep -q "^runs after the GGUF changed: 2$" <<<"$out" && ok "a changed GGUF extracts again" || bad "tokenizer rerun: $out"
command grep -q "^runs after REPACK: 3$" <<<"$out" && ok "REPACK=1 extracts again" || bad "tokenizer repack: $out"
command grep -q "^failed extraction stops the boot$" <<<"$out" && command grep -q "no tokenizer here" <<<"$out" \
  && ok "a failed extraction stops the boot with the tool's message" || bad "tokenizer failure: $out"

echo "== 8. the launcher's files = the model profile's = the composes' mounts"
out="$(python3 - "$L" <<'PY' 2>&1
import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import nc_prepare as p
prof = Path("scripts/lib/profiles/models/nemochonk-nano-95b-a7b.yml").read_text(encoding="utf-8")
def listed(variant):
    block = re.search(rf"^  {re.escape(variant)}:\n(.*?)(?=^  \S|\Z)", prof, re.M | re.S).group(1)
    return [Path(m).name for m in re.findall(r"^\s+- (\S+)$", re.search(r"files:\n((?:\s+- \S+\n)+)", block).group(1), re.M)]
hexok = all(re.fullmatch(r"[0-9a-f]{64}", h) for t in p.WEIGHTS.values() for h in t["gguf"].values()) \
    and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in p.VISION.values())
print("sha256s ok:", hexok)
for key in ("maya-s", "maya-m", "maya-l"):
    print(f"{key}:", listed(key) == list(p.WEIGHTS["nemochonk-" + key]["gguf"]))
print("vision:", listed("nc-maya-vision") == list(p.VISION))
reg = {e["slug"]: e for e in json.loads(subprocess.run(["bash", "scripts/lib/registry-emit.sh", "--json"],
                                                       capture_output=True, text=True, encoding="utf-8",
                                                       check=True).stdout)["variants"]}
n = 0
for slug, e in sorted(reg.items()):
    if not slug.startswith("strata-maya/nemochonk-"):
        continue
    n += 1
    c = Path(e["compose_path"]).read_text(encoding="utf-8")
    topo, q = re.fullmatch(r"strata-maya/nemochonk-nano-95b-a7b-(single|dual|multi4)-(maya-[sml])", slug).groups()
    tp = {"single": 1, "dual": 2, "multi4": 4}[topo]
    tag = re.search(r'nc-entrypoint\.sh", "([^"]+)"\]', c).group(1)
    gpus = re.search(r'MAYA_GPUS: "\$\{MAYA_GPUS:-([0-9,]+)\}"', c).group(1)
    dev = re.search(r"device_ids: \['\$\{ESTATE_GPUS:-\$\{CUDA_VISIBLE_DEVICES:-([0-9,]+)\}\}'\]", c).group(1)
    folder = re.search(r"nemochonk-nano-95b-a7b-preview-maya-gguf/(Maya-\w+):/gguf:ro", c).group(1)
    serving = Path(e["compose_path"]).stem
    good = (tag == "nemochonk-" + q and gpus == dev and len(gpus.split(",")) == tp and folder.lower() == q
            and "nemochonk-nano-95b-a7b-preview-maya-gguf/vision:/vision:ro" in c and f"PORT:-{e['port']}}}" in c
            and serving == ("base" if tp == 1 and q != "maya-s" else "mtp") and e.get("model") == "nemochonk-nano-95b-a7b")
    print(f"compose {slug}: {'ok' if good else f'BAD tag={tag} gpus={gpus}/{dev} tp={tp} folder={folder} serving={serving}'}")
print("slugs:", n)
PY
)"
[[ "$(command grep -c '^sha256s ok: True$' <<<"$out")" == 1 ]] && ok "every SHA-256 is 64 hex digits" || bad "sha256s: $out"
for key in maya-s maya-m maya-l; do
  command grep -q "^$key: True$" <<<"$out" && ok "$key: the launcher's parts = the profile's files, in order" || bad "$key files: $out"
done
command grep -q "^vision: True$" <<<"$out" && ok "the projector: the launcher's = the profile's nc-maya-vision" || bad "vision files: $out"
# Maya-S only for now: Maya-M and Maya-L get their slugs once booted (their launcher tags and weights are checked above).
command grep -q "^slugs: 3$" <<<"$out" && ok "three registry slugs for the model on Maya (Maya-S)" || bad "slug count: $out"
# three "ok" lines, not "no BAD line": a registry read that fails prints neither (a false clean)
if [[ "$(command grep -c '^compose strata-maya/nemochonk-nano-95b-a7b-.*: ok$' <<<"$out")" == 3 ]]; then
  ok "each of the three composes: its tag, its quant folder, the projector, GPUs = its topology, the port, base.yml on one card (mtp.yml for Maya-S) / mtp.yml on more"
else bad "the composes against their registry entries: $out"; fi

if [[ "$rc" -eq 0 ]]; then echo "test-maya-nc-config: ok"; else echo "test-maya-nc-config: FAILED" >&2; fi
exit "$rc"
