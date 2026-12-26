#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard: the Hy4.1-Flash Project Maya recipe (models/hy4.1-flash/strata-maya/launcher/) writes club-3090's launch settings
# into maya-hy4.json at every boot (hy41_prepare.py config() through hy41_settings.py), and prepares the pack the way the
# slugs need. Runs the launcher's own functions against scratch folders (no /opt/maya, no weights):
#   1. no settings: effort high, sampling 0.9 / 1.0, name hy4.1-flash, maya-hy4, --dfly2 and a --cpu-threads from threads();
#      no --kv, no --vision, no --profile (v1.2.40 ships no Hy4 expert profile); the engine's measurement files on the data volume; the installer record Maya's
#      model_label reads (family hy4, hy4_quant 41-maya-l);
#   2. each setting lands on Maya's key: REASONING_EFFORT none is thinking off, any other level runs at high (Hy4.1-Flash's
#      two levels) with a note; ENABLE_THINKING=false wins; KV, DRAFTING, VISION and THREADS set their flags;
#      HY4_EG_POPULATE goes into the config's env; LOOP_GUARD writes loop_guard; SPEC_N / MAX_TOKENS write nothing;
#   3. the config is rewritten from scratch each time, so a setting removed is gone;
#   4. a bad value exits 2 from `validate` and stops hy41_prepare.py's main() before it looks at any file; missing weights
#      stop the boot naming the files and the download;
#   5. threads(): half the CPUs, at least 1;
#   6. pack(): pack_gguf.py gets the two shards by name, the vision tower, no MTP block, the converted drafter by its path,
#      and --out on the data volume; a pack without the drafter or the n-gram table's scales stops the boot;
#   7. verify(): a file whose SHA-256 is wrong stops the boot; a matching set is recorded and not hashed again;
#   8. every key a setting writes has evidence that the pinned Maya reads it (engine_config_reads.py check);
#   9. the drafter's conversion (hy41_drafter.py) on a synthetic shard: Tencent's names and values kept, vectors and
#      one-row matrices widened to F32 exactly, the other matrices left in BF16; another file is refused; an up-to-date drafter isn't converted again.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1   # the launcher folder is mounted into the container: leave no __pycache__
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
L="models/hy4.1-flash/strata-maya/launcher"

rc=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; rc=1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
SETTINGS="REASONING_EFFORT ENABLE_THINKING THINKING_BUDGET MAX_TOKENS KV SPEC_N TEMP TOP_P TOP_K MIN_P PRESENCE_PENALTY REPEAT_PENALTY SERVED_NAME THREADS LOOP_GUARD DRAFTING VISION HY4_EG_POPULATE HY4_TP_LANE HY4_TP_GRAPH HY4_TP_P2P CONTEXT LAYER_SPLIT"
clean() { for v in $SETTINGS; do printf -- '-u %s ' "$v"; done; }
# config() for hy41-maya-l into $work/hy41-maya-l/maya-hy4.json, with the given settings
write() {
  env $(clean) "$@" python3 - "$L" "$work" <<'PY'
import sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import hy41_prepare
d = Path(sys.argv[2]) / "hy41-maya-l"; d.mkdir(exist_ok=True)
hy41_prepare.config("hy41-maya-l", d, d / "pack", types.SimpleNamespace(gpus=__import__("os").environ.get("TEST_GPUS", "0,1"), context=32768))
PY
}
get() { python3 -c "import json,sys; c=json.load(open('$work/hy41-maya-l/maya-hy4.json')); a=c['args']; print(eval(sys.argv[1]))" "$1"; }
arg() { get "a[a.index('$1')+1] if '$1' in a else None"; }
has() { get "'$1' in a"; }

echo "== 1. no settings"
write >/dev/null || bad "config() failed with no settings"
[[ "$(get 'c["reasoning_effort"]')" == high ]] && ok "effort high (Hy4.1-Flash's own, as Maya's setup writes it)" || bad "effort: $(get 'c.get("reasoning_effort")')"
[[ "$(get 'c["sampling"]')" == "{'temperature': 0.9, 'top_p': 1.0}" ]] && ok "sampling 0.9 / 1.0 (Tencent's)" || bad "sampling: $(get 'c["sampling"]')"
[[ "$(get 'c["model_name"]')" == hy4.1-flash ]] && ok "served as hy4.1-flash" || bad "model_name: $(get 'c.get("model_name")')"
[[ "$(get 'c["exe"]')" == /opt/maya/build/maya-hy4 ]] && ok "exe maya-hy4" || bad "exe: $(get 'c["exe"]')"
[[ "$(get 'c["installer"]["family"], c["installer"]["hy4_quant"], c["installer"]["quant"]')" == "('hy4', '41-maya-l', 'Hy4.1-Flash-Maya-L')" ]] \
  && ok "installer record: family hy4, hy4_quant 41-maya-l" || bad "installer: $(get 'c["installer"]')"
[[ "$(arg --max-context) $(has --dfly2) $(has --kv) $(has --vision) $(has --profile)" == "32768 True False False False" ]] \
  && ok "--max-context 32768, --dfly2; no --kv / --vision / --profile" || bad "args: $(get 'a')"
[[ "$(get 'sorted((k, str(__import__("pathlib").Path(v).relative_to(__import__("os").path.dirname(c["log"])))) for k, v in c["env"].items() if k.endswith("_FILE"))')" == "[('HY4_HOT_FILE', 'hy4-expert-hot.bin'), ('HY4_Q4X_FILE', 'hy4-cpu-lane.txt'), ('HY4_ROUTE_FILE', 'hy4-prompt-route.txt')]" ]] \
  && ok "what the engine measures once stays on the data volume" || bad "env: $(get 'c.get("env")')"
r="$(get 'c["env"].get("HY4_ATTN_SUB")')"
[[ "$r" =~ ^[0-9]+$ ]] && (( r >= 256 && r * 64 <= 65535 )) && ok "HY4_ATTN_SUB=$r: $((r * 64)) rows on the 64-head layers, under CUDA's 65,535" \
  || bad "HY4_ATTN_SUB=$r: Maya v1.2.41 fails prompts on one and two 3090s unless its rows x 64 heads stay under 65,535"
# layout and prompt rows by cards (hy41_settings.layout): "GPUs settings -> --tp --chunk HY4_ATTN_SUB HY4_TP_DOWN"
layout() { TEST_GPUS="$1" write "${@:2}" >/dev/null; echo "$(arg --tp) $(arg --chunk) $(get 'c["env"].get("HY4_ATTN_SUB")') $(get 'c["env"].get("HY4_TP_DOWN")')"; }
[[ "$(layout 0)" == "None None $r None" ]] && ok "one card: HY4_ATTN_SUB, the engine's own chunk, no --tp" || bad "one card: $(layout 0)"
[[ "$(layout 0,1)|$(layout 0,1 DRAFTING=off)|$(layout 0,1 HY4_TP_LANE=0)" == "0 None $r None|0 None $r None|0 None $r None" ]] \
  && ok "two cards: --tp 0, the layer split without the abandoned tensor-parallel try" || bad "two cards: $(layout 0,1): with the engine's own order Maya v1.2.41 answers long prompts wrong"
t="$(layout 0,1,2,3)"; read -r tp c sub down <<<"$t"
[[ "$tp $down" == "None 0" && "$c" =~ ^[0-9]+$ && "$sub" =~ ^[0-9]+$ ]] && (( c >= 512 && c < 1024 && c == 2 * sub )) \
  && ok "four cards: HY4_TP_DOWN=0, --chunk $c with HY4_ATTN_SUB half of it" \
  || bad "four cards: $t: tensor parallel on Maya v1.2.41 needs --chunk under 1,024 and HY4_ATTN_SUB exactly half of it (unset: garbled long prompts; less: wrong answers and a crash)"
[[ "$(layout 0,1,2)|$(layout 0,1,2,3 DRAFTING=off)|$(layout 0,1 HY4_TP_LANE=1)" == "$t|$t|$t" ]] && ok "the same for three cards, without drafting, and for two with HY4_TP_LANE=1" \
  || bad "tensor parallel elsewhere: $(layout 0,1,2) / $(layout 0,1,2,3 DRAFTING=off) / $(layout 0,1 HY4_TP_LANE=1)"
# drafting on several cards (hy41_settings.drafting_on_cards): "GPUs settings -> --main-gpu HY4_TP_GRAPH HY4_TP_P2P"
cards() { TEST_GPUS="$1" write "${@:2}" >/dev/null; echo "$(arg --main-gpu) $(get 'c["env"].get("HY4_TP_GRAPH")') $(get 'c["env"].get("HY4_TP_P2P")')"; }
[[ "$(cards 0)" == "None None None" ]] && ok "one card: the engine's own head placement and tensor-parallel defaults" || bad "one card: $(cards 0)"
[[ "$(cards 0,1)" == "1 0 None" && "$(cards 2,3)" == "1 0 None" ]] && ok "two cards, drafting: the head on the second (an index, whichever cards)" || bad "two cards: $(cards 0,1) / $(cards 2,3)"
[[ "$(cards 0,1,2,3)" == "None 0 None" ]] && ok "four cards, drafting: tensor parallel's graphs off, card-to-card sums the engine's choice" || bad "four cards: $(cards 0,1,2,3)"
[[ "$(cards 0,1 DRAFTING=off)" == "None None None" && "$(cards 0,1,2,3 DRAFTING=off)" == "None None None" ]] && ok "DRAFTING=off leaves all three to the engine" || bad "drafting off: $(cards 0,1,2,3 DRAFTING=off)"
[[ "$(cards 0,1,2,3 HY4_TP_GRAPH=1)" == "None 1 None" && "$(cards 0,1,2,3 DRAFTING=off HY4_TP_P2P=0)" == "None None 0" ]] && ok "a set HY4_TP_GRAPH / HY4_TP_P2P wins" || bad "set switches: $(cards 0,1,2,3 HY4_TP_GRAPH=1)"
# LAYER_SPLIT (the four-card Maya-L compose's): a fixed layer split, the head beside the layers the drafter reads
[[ "$(layout 0,1,2,3 LAYER_SPLIT=9,17,25) $(arg --layer-split)|$(cards 0,1,2,3 LAYER_SPLIT=9,17,25)" == "0 None $r None 9,17,25|3 None None" ]] \
  && ok "LAYER_SPLIT on four cards: --tp 0, the split, the head on the last card, HY4_ATTN_SUB=$r" || bad "LAYER_SPLIT: $(layout 0,1,2,3 LAYER_SPLIT=9,17,25) $(arg --layer-split) / $(cards 0,1,2,3 LAYER_SPLIT=9,17,25)"
[[ "$(layout 0,1,2 LAYER_SPLIT=9,17,25) $(arg --layer-split)|$(layout 0,1 LAYER_SPLIT=9,17,25) $(arg --layer-split)|$(layout 0 LAYER_SPLIT=9,17,25) $(arg --layer-split)" == "$t None|0 None $r None None|None None $r None None" ]] \
  && ok "LAYER_SPLIT for another number of cards is left out" || bad "LAYER_SPLIT on three, two, one: $(layout 0,1,2 LAYER_SPLIT=9,17,25) / $(layout 0,1 LAYER_SPLIT=9,17,25) / $(layout 0 LAYER_SPLIT=9,17,25)"
ls_l="$(sed -n 's/^ *LAYER_SPLIT: "\(.*\)"$/\1/p' models/hy4.1-flash/strata-maya/compose/multi4/maya-l/dfly2.yml)"
[[ "$ls_l" == 9,17,25 && "$(command grep -l 'LAYER_SPLIT: ' models/hy4.1-flash/strata-maya/compose/*/*/dfly2.yml | wc -l)" == 1 ]] \
  && ok "only the four-card Maya-L compose sets it" || bad "LAYER_SPLIT in the composes: '$ls_l'"
write >/dev/null
want="$(env $(clean) python3 -c "import sys; sys.path.insert(0, '$L'); import hy41_settings; print(hy41_settings.threads())")"
[[ "$(arg --cpu-threads)" == "$want" ]] && ok "--cpu-threads $want (threads())" || bad "--cpu-threads $(arg --cpu-threads), want $want"

echo "== 2. each setting lands on Maya's key"
write REASONING_EFFORT=none >/dev/null; [[ "$(get 'c["reasoning_effort"]')" == none ]] && ok "REASONING_EFFORT=none: thinking off" || bad "none: $(get 'c["reasoning_effort"]')"
out="$(write REASONING_EFFORT=low 2>&1)"; [[ "$(get 'c["reasoning_effort"]')" == high && "$out" == *"runs at high"* ]] \
  && ok "REASONING_EFFORT=low runs at high, and the boot says so" || bad "low: $(get 'c["reasoning_effort"]') / $out"
write REASONING_EFFORT=max ENABLE_THINKING=false >/dev/null; [[ "$(get 'c["reasoning_effort"]')" == none ]] && ok "ENABLE_THINKING=false wins" || bad "enable_thinking: $(get 'c["reasoning_effort"]')"
write THINKING_BUDGET=256 >/dev/null; [[ "$(get 'c["thinking_budget"]')" == 256 ]] && ok "THINKING_BUDGET -> thinking_budget" || bad "budget: $(get 'c.get("thinking_budget")')"
write TEMP=0.6 TOP_P=0.95 TOP_K=20 MIN_P=0.05 PRESENCE_PENALTY=0.5 REPEAT_PENALTY=1.1 >/dev/null
[[ "$(get 'c["sampling"]')" == "{'temperature': 0.6, 'top_p': 0.95, 'min_p': 0.05, 'presence_penalty': 0.5, 'repetition_penalty': 1.1, 'top_k': 20}" ]] \
  && ok "the six sampler settings land in sampling" || bad "sampling: $(get 'c["sampling"]')"
write SERVED_NAME=llm LOOP_GUARD=false >/dev/null; [[ "$(get 'c["model_name"], c["loop_guard"]')" == "('llm', False)" ]] && ok "SERVED_NAME, LOOP_GUARD" || bad "name/guard: $(get 'c.get("model_name"), c.get("loop_guard")')"
write KV=q8 DRAFTING=off VISION=off THREADS=7 >/dev/null
[[ "$(arg --kv) $(has --dfly2) $(arg --vision) $(arg --cpu-threads)" == "q8 False off 7" ]] && ok "KV=q8 -> --kv q8, DRAFTING=off drops --dfly2, VISION=off -> --vision off, THREADS=7" || bad "args: $(get 'a')"
write HY4_EG_POPULATE=1 >/dev/null; [[ "$(get 'c["env"].get("HY4_EG_POPULATE")')" == 1 ]] && ok "HY4_EG_POPULATE goes into the config's env" || bad "env: $(get 'c.get("env")')"
write SPEC_N=4 MAX_TOKENS=100 >/dev/null; [[ "$(get 'sorted(k for k in c if k in ("spec_n", "max_tokens"))') $(has --draft)" == "[] False" ]] \
  && ok "SPEC_N / MAX_TOKENS write nothing" || bad "spec/max: $(get 'c')"

echo "== 3. the config is rewritten from scratch"
write THINKING_BUDGET=256 >/dev/null; write >/dev/null
[[ "$(get '"thinking_budget" in c')" == False ]] && ok "a setting removed is gone at the next boot" || bad "thinking_budget kept"

echo "== 4. bad values stop the boot; missing weights name the files"
for kv in REASONING_EFFORT=auto REASONING_EFFORT=HIGH ENABLE_THINKING=off TEMP=-1 TOP_P=0 TOP_K=0 KV=q4 KV=fp8 DRAFTING=yes VISION=1 THREADS=0 HY4_EG_POPULATE=2 HY4_TP_GRAPH=on HY4_TP_P2P=2 CONTEXT=4095 SERVED_NAME="a b" LOOP_GUARD=yes LAYER_SPLIT=auto LAYER_SPLIT=17,9,25 LAYER_SPLIT=9,17,30 LAYER_SPLIT=0,9,17; do
  env $(clean) "$kv" python3 "$L/hy41_settings.py" validate 2>/dev/null; r=$?
  [[ $r == 2 ]] && ok "$kv refused (exit 2)" || bad "$kv: exit $r"
done
out="$(env $(clean) REASONING_EFFORT=auto python3 "$L/hy41_prepare.py" --tag hy41-maya-l --src "$work/none" --data "$work/d" 2>&1)"; r=$?
[[ $r != 0 && "$out" == *REASONING_EFFORT* && ! -d "$work/d/hy41-maya-l/Hy4.1-Flash-Maya-L" ]] && ok "a bad setting stops main() before the files" || bad "main() with a bad setting: rc=$r $out"
out="$(env $(clean) python3 "$L/hy41_prepare.py" --tag hy41-maya-l --src "$work/none" --data "$work/d" 2>&1)"; r=$?
[[ $r != 0 && "$out" == *"Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf"* && "$out" == *"setup.sh"* ]] && ok "missing weights: the files and the download named" || bad "missing weights: rc=$r $out"

echo "== 5. threads()"
python3 -c "import sys; sys.path.insert(0, '$L'); import hy41_settings as s; assert s.threads(list(range(16))) == 8 and s.threads([0]) == 1 and s.threads([0, 1, 2]) == 1" \
  && ok "half the CPUs, at least 1" || bad "threads()"

echo "== 6. pack(): the shards by name, the vision tower, the converted drafter, --out on the data volume"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import hy41_prepare as p
w = Path(sys.argv[2]) / "pk"; (w / "gguf").mkdir(parents=True)
for n in p.want("hy41-maya-l"):
    (w / "gguf" / n).write_bytes(b"x")
f = p.files_of("hy41-maya-l", w / "gguf")
seen, geo = [], ["engram_scales x", "dfly_layers 5"]
def fake_run(cmd, cwd=None):
    seen.append(cmd)
    out = Path(cmd[cmd.index("--out") + 1]); (out / "tokenizer").mkdir(parents=True, exist_ok=True)
    for n in ("hy4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
        (out / n).write_text("\n".join(geo) if n == "hy4.txt" else "x")
    return types.SimpleNamespace(returncode=0)
p.subprocess.run = fake_run
d = w / "data"; d.mkdir()
df = w / "drafter.dfly2"; df.write_bytes(b"d")
N = p.WEIGHTS["hy41-maya-l"][1]
pk = p.pack(f, df, d, N, False)
cmd = seen[-1]
print("files", cmd[cmd.index("--files") + 1:] == ["Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf", "Hy4.1-Flash-engram-00002-of-00002.gguf"])
print("mmproj", cmd[cmd.index("--mmproj") + 1] == "mmproj-Hy4.1-Flash.gguf")
print("mtp", cmd[cmd.index("--mtp") + 1] == "none")
print("drafter", cmd[cmd.index("--drafter") + 1] == str(df))
print("out", Path(cmd[cmd.index("--out") + 1]).parent == d and pk == d / "Hy4.1-Flash-Maya-L")
p.pack(f, df, d, N, False)
print("rebuilt-when-unchanged", len(seen) > 1)
for lost in ("engram_scales", "dfly_layers"):
    geo[:] = [x for x in ("engram_scales x", "dfly_layers 5") if not x.startswith(lost)]
    try:
        p.pack(f, df, d, N, True)
        print("NOT STOPPED without", lost)
    except SystemExit:
        print("stopped without", lost)
print("old-pack-kept", "dfly_layers 5" in (pk / "hy4.txt").read_text())
PY
)"
[[ "$out" == *"files True"* && "$out" == *"mmproj True"* && "$out" == *"mtp True"* && "$out" == *"drafter True"* && "$out" == *"out True"* ]] \
  && ok "pack_gguf.py gets both shards, the vision tower, no MTP block, the drafter and --out on /data" || bad "pack command: $out"
[[ "$out" == *"rebuilt-when-unchanged False"* ]] && ok "an up-to-date pack isn't built again" || bad "pack rebuilt: $out"
[[ "$out" == *"stopped without engram_scales"* && "$out" == *"stopped without dfly_layers"* && "$out" == *"old-pack-kept True"* && "$out" != *"NOT STOPPED"* ]] \
  && ok "a pack missing the scales or the drafter stops the boot; the old pack stays" || bad "incomplete pack: $out"

echo "== 7. verify(): the SHA-256 table stops a damaged file; a match is recorded"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import hashlib, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import hy41_prepare as p
w = Path(sys.argv[2]) / "v"; w.mkdir()
f = w / "a.gguf"; f.write_bytes(b"good")
p.want = lambda tag: {"a.gguf": hashlib.sha256(b"good").hexdigest()}
p.verify("t", [f], w)                               # matches: recorded
calls = []
p.sha256 = lambda x: calls.append(x) or "never"     # a second verify must not hash again
p.verify("t", [f], w)
print("rehashed" if calls else "not rehashed")
f.write_bytes(b"bad!")
st = f.stat()
os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
p.sha256 = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
p.verify("t", [f], w)
print("NOT STOPPED")
PY
)"
command grep -q "every file matches" <<<"$out" && command grep -q "not rehashed" <<<"$out" \
  && ok "a matching file is recorded and not hashed again" || bad "verify record: $out"
command grep -q "SHA-256 mismatch" <<<"$out" && ! command grep -q "NOT STOPPED" <<<"$out" \
  && ok "a changed file is hashed again and stops the boot" || bad "verify mismatch: $out"

echo "== 8. the pinned engine reads every key a setting writes (engine-config-reads.json; no docker)"
PYTHONDONTWRITEBYTECODE=1 python3 scripts/lib/profiles/engine_config_reads.py check --engine strata-maya:hy41 || rc=1

echo "== 9. the drafter's conversion"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import json, struct, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import hy41_drafter as h, hy41_prepare as p
w = Path(sys.argv[2]) / "df"; w.mkdir()
def shard(path, n, prefix=h.PREFIX):
    head, data = {}, b""
    for i in range(n):
        shape = ([3], [2, 3], [1, 3])[i % 3]            # a vector, a matrix, a one-row matrix (the confidence head's)
        size = 2 * (6 if shape[0] == 2 else 3)
        head[f"{prefix}t{i:03d}.weight"] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + size]}
        data += bytes((i + j) % 251 for j in range(size))
    j = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(j)) + j + data)
    return head, data
s = w / "s.safetensors"
head, data = shard(s, h.COUNT)
print("count", h.convert(s, w / "o.dfly2") == h.COUNT)
b = (w / "o.dfly2").read_bytes(); at = 0
def u(f):
    global at
    v = struct.unpack_from("<" + f, b, at)[0]; at += struct.calcsize("<" + f); return v
def st():
    global at
    n = u("Q"); v = b[at:at + n].decode(); at += n; return v
def val(t):
    if t == 8: return st()
    if t == 9:
        et, n = u("I"), u("Q"); return [val(et) for _ in range(n)]
    return u({4: "I", 6: "f", 7: "?"}[t])
at = 4; u("I"); nt, nk = u("Q"), u("Q")
kv = {}
for _ in range(nk):
    k = st(); kv[k] = val(u("I"))
info = []
for _ in range(nt):
    n = st(); dims = [u("Q") for _ in range(u("I"))]; info.append((n, dims, u("I"), u("Q")))
start = (at + 31) // 32 * 32
same = nt == h.COUNT
for n, dims, typ, off in info:
    lo, hi = head[n]["data_offsets"]; raw = data[lo:hi]; o = start + off
    if dims != [3, 2]:                                  # maya-hy4 reads these with its F32-only loader
        vals = struct.unpack("<3f", b[o:o + 12]); want = [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0] for i in (0, 2, 4)]
        same &= typ == 0 and dims == head[n]["shape"][::-1] and [struct.pack("<f", x) for x in vals] == [struct.pack("<f", x) for x in want]
    else:
        same &= typ == 30 and dims == [3, 2] and b[o:o + len(raw)] == raw
print("values", same)
print("keys", kv["general.type"] == "drafter" and kv["general.architecture"] == "hy_v4_flash_dfly"
      and all(kv[f"hy_v4_flash_dfly.{k}"] == v for k, v in h.GEOMETRY.items()))
for name, args in (("other tensors", (h.COUNT, "model.layers.0.")), ("a tensor missing", (h.COUNT - 1,))):
    shard(w / "bad", *args)
    try:
        h.convert(w / "bad", w / "bad.dfly2"); print("NOT REFUSED", name)
    except ValueError:
        print("refused", name, not (w / "bad.dfly2").exists())
d = w / "data"; first = p.drafter(s, d)
calls = []; real = h.convert
h.convert = lambda a, o: calls.append(1) or real(a, o)
p.drafter(s, d); print("again", len(calls))
shard(s, h.COUNT); import os; os.utime(s, ns=(1, 1)); p.drafter(s, d); print("changed", len(calls))
PY
)"
[[ "$out" == *"count True"* && "$out" == *"values True"* && "$out" == *"keys True"* ]] \
  && ok "91 tensors under their own names, values exact, Tencent's geometry in the keys" || bad "conversion: $out"
[[ "$out" == *"refused other tensors True"* && "$out" == *"refused a tensor missing True"* && "$out" != *"NOT REFUSED"* ]] \
  && ok "another file is refused and leaves nothing" || bad "refusals: $out"
[[ "$out" == *"again 0"* && "$out" == *"changed 1"* ]] && ok "converted once, and again when the shard changes" || bad "reuse: $out"

exit $rc
