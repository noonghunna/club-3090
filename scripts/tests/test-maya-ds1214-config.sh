#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard: the DeepSeek-V4.1-Flash-1214 Project Maya recipe (models/deepseek-v4.1-flash-1214/strata-maya/launcher/)
# writes club-3090's launch settings into maya-ds4.json at every boot (ds1214_prepare.py config() through
# ds1214_settings.py), and prepares the pack the way each slug needs. Runs the launcher's own functions against scratch
# folders (no /opt/maya, no weights):
#   1. no settings, per quant: effort high; sampling Maya-XS 0.6 / 0.95 / top_k 20 / min_p 0, Maya-S / Maya-M 1.0 / 1.0
#      (what Maya's setup writes for each); the name deepseek-v4.1-flash-1214; the installer record Maya's setup writes
#      (family deepseek, quant DeepSeek-V4.1-Flash-1214, ds4_quant = the tag); --tp 1, --dspark on, no --vision off;
#      --threads on on one GPU only;
#   2. each setting lands on Maya's key; medium / xhigh become high / max; ENABLE_THINKING=false wins;
#   3. the config is rewritten from scratch each time, so a setting removed is gone;
#   4. a bad value exits 2 from `validate` and stops ds1214_prepare.py's main() before it looks at any file;
#   5. verify(): a file whose SHA-256 is wrong stops the boot; a matching set is recorded and not hashed again;
#   6. every key a setting writes has evidence that the pinned Maya reads it (engine_config_reads.py check);
#   7. per quant, pack_gguf.py's command line: Maya-XS its five shards, no --engram; Maya-S / Maya-M their four shards,
#      Maya-XS's table pair through --engram and their own pair left out with --without; the drafter's .json and the
#      vision folder for all three; a pack built without the vision tower stops the boot;
#   8. the launcher's SHA-256 tables name the files the model profile downloads, and the composes mount them: each
#      compose's quant tag, its /engram mounts (Maya-S / Maya-M only) and its GPU count match the registry entry.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1   # the launcher folder is mounted into the container: leave no __pycache__
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
L="models/deepseek-v4.1-flash-1214/strata-maya/launcher"

rc=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; rc=1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
SETTINGS="REASONING_EFFORT ENABLE_THINKING THINKING_BUDGET MAX_TOKENS KV SPEC_N TEMP TOP_P TOP_K MIN_P PRESENCE_PENALTY REPEAT_PENALTY SERVED_NAME THREADS LOOP_GUARD MMAP_EXPERTS CONTEXT"
clean() { for v in $SETTINGS; do printf -- '-u %s ' "$v"; done; }
# config() for a tag into $work/<tag>/maya-ds4.json on the given GPUs, with the given settings: write <tag> <gpus> [K=V ...]
write() {
  local tag="$1" gpus="$2"; shift 2
  env $(clean) "$@" python3 - "$L" "$work" "$tag" "$gpus" <<'PY'
import sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ds1214_prepare
d = Path(sys.argv[2]) / sys.argv[3]; d.mkdir(exist_ok=True)
ds1214_prepare.config(sys.argv[3], d, d / "pack", types.SimpleNamespace(gpus=sys.argv[4], tp=1, context=65536))
PY
}
T=1214-maya-s   # the tag sections 2-3 write
get() { python3 -c "import json,sys; c=json.load(open('$work/$T/maya-ds4.json')); a=c['args']; print(eval(sys.argv[1]))" "$1"; }
arg() { get "a[a.index('$1')+1] if '$1' in a else None"; }

echo "== 1. no settings, per quant"
want="$(env $(clean) python3 -c "import sys; sys.path.insert(0, '$L'); import ds1214_settings; print(ds1214_settings.threads())")"
for tag in 1214-maya-xs 1214-maya-s 1214-maya-m; do
  T=$tag
  write "$tag" 0,1 >/dev/null || { bad "$tag: config() failed with no settings"; continue; }
  case "$tag" in
    1214-maya-xs) s="{'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0}" ;;
    *)            s="{'temperature': 1.0, 'top_p': 1.0}" ;;
  esac
  [[ "$(get 'c["sampling"]')" == "$s" ]] && ok "$tag: sampling $s" || bad "$tag sampling: $(get 'c["sampling"]')"
  [[ "$(get 'c["reasoning_effort"], c["model_name"], c["exe"]')" == "('high', 'deepseek-v4.1-flash-1214', '/opt/maya/build/maya-ds4')" ]] \
    && ok "$tag: effort high, served as deepseek-v4.1-flash-1214, maya-ds4" || bad "$tag: $(get 'c.get("reasoning_effort"), c.get("model_name"), c["exe"]')"
  # Maya's model label and its per-quant rules read installer.ds4_quant; its server's 1214 tokenizer pick reads "1214"
  # in the name / quant (server.py _is_deepseek_1214)
  [[ "$(get 'c["installer"]["family"], c["installer"]["quant"], c["installer"]["ds4_quant"]')" == "('deepseek', 'DeepSeek-V4.1-Flash-1214', '$tag')" ]] \
    && ok "$tag: installer family deepseek, quant DeepSeek-V4.1-Flash-1214, ds4_quant $tag" || bad "$tag installer: $(get 'c["installer"]')"
  [[ "$(arg --tp) $(arg --dspark) $(arg --max-context) $(arg --vision) $(arg --threads)" == "1 on 65536 None None" ]] \
    && ok "$tag: --tp 1, --dspark on, --max-context 65536; no --vision off, no --threads on two GPUs" || bad "$tag args: $(get 'a')"
  [[ "$(arg --cpu-threads)" == "$want" && "$want" -ge 1 ]] && ok "$tag: --cpu-threads $want = threads()" || bad "$tag --cpu-threads $(arg --cpu-threads), threads() $want"
  [[ "$(get '"thinking_budget" in c or "--kv" in a or "--spec" in a or "loop_guard" in c or "--mmap-experts" in a')" == False ]] \
    && ok "$tag: no thinking_budget / --kv / --spec / loop_guard / --mmap-experts: Maya's own" || bad "$tag: an unset setting was written"
  [[ "$(get 'c["gpu"]') $(get 'c["log"].endswith("/'"$tag"'/maya-ds4.log")')" == "[0, 1] True" ]] \
    && ok "$tag: GPUs [0, 1], the engine log in the quant's folder" || bad "$tag gpu/log: $(get 'c["gpu"], c["log"]')"
done
T=1214-maya-xs
write 1214-maya-xs 0 >/dev/null
[[ "$(arg --threads) $(get 'c["gpu"]')" == "on [0]" ]] && ok "one GPU: --threads on (Maya's setup's one-GPU prompt path)" || bad "one GPU: $(get 'a, c["gpu"]')"
write 1214-maya-xs 0,1,2,3 >/dev/null
[[ "$(arg --threads) $(get 'c["gpu"]')" == "None [0, 1, 2, 3]" ]] && ok "four GPUs: no --threads, GPUs [0, 1, 2, 3]" || bad "four GPUs: $(get 'a, c["gpu"]')"

T=1214-maya-s
echo "== 2. each setting reaches Maya's key"
write $T 0,1 REASONING_EFFORT=medium THINKING_BUDGET=8192 TEMP=0.7 TOP_P=0.9 TOP_K=40 MIN_P=0.05 PRESENCE_PENALTY=0.5 \
      REPEAT_PENALTY=1.1 THREADS=7 KV=int8 SPEC_N=3 MAX_TOKENS=4096 >/dev/null || bad "config() failed"
[[ "$(get 'c["reasoning_effort"]')" == high ]] && ok "medium -> high" || bad "effort: $(get 'c["reasoning_effort"]')"
[[ "$(get 'c["thinking_budget"]')" == 8192 ]] && ok "thinking_budget" || bad "budget: $(get 'c.get("thinking_budget")')"
[[ "$(arg --cpu-threads)" == 7 ]] && ok "THREADS=7 -> --cpu-threads 7" || bad "threads: $(get 'a')"
[[ "$(get '"--kv" in a or "--spec" in a or "max_tokens" in c')" == False ]] \
  && ok "KV / SPEC_N / MAX_TOKENS write nothing (maya-ds4 has no --kv or depth flag)" || bad "KV/SPEC_N/MAX_TOKENS written: $(get 'a')"
[[ "$(get 'sorted(c["sampling"].items())')" == "[('min_p', 0.05), ('presence_penalty', 0.5), ('repetition_penalty', 1.1), ('temperature', 0.7), ('top_k', 40), ('top_p', 0.9)]" ]] \
  && ok "sampler settings" || bad "sampling: $(get 'c["sampling"]')"
T=1214-maya-xs
write $T 0,1 TEMP=1.0 >/dev/null
[[ "$(get 'sorted(c["sampling"].items())')" == "[('min_p', 0.0), ('temperature', 1.0), ('top_k', 20), ('top_p', 0.95)]" ]] \
  && ok "Maya-XS: TEMP=1.0 replaces only the temperature of its own sampling" || bad "XS TEMP: $(get 'c["sampling"]')"
T=1214-maya-s
write $T 0,1 REASONING_EFFORT=xhigh >/dev/null; [[ "$(get 'c["reasoning_effort"]')" == max ]] && ok "xhigh -> max" || bad "xhigh"
write $T 0,1 SERVED_NAME=llm >/dev/null; [[ "$(get 'c["model_name"]')" == llm ]] && ok "SERVED_NAME=llm -> model_name llm" || bad "served name: $(get 'c["model_name"]')"
write $T 0,1 LOOP_GUARD=false >/dev/null; [[ "$(get 'c["loop_guard"]')" == False ]] && ok "LOOP_GUARD=false -> loop_guard false" || bad "loop guard off: $(get 'c.get("loop_guard")')"
for m in on off auto; do
  write $T 0,1 MMAP_EXPERTS=$m >/dev/null
  [[ "$(arg --mmap-experts)" == "$m" ]] && ok "MMAP_EXPERTS=$m -> --mmap-experts $m" || bad "mmap $m: $(get 'a')"
done
out="$(write $T 0,1 ENABLE_THINKING=false REASONING_EFFORT=low)"
[[ "$(get 'c["reasoning_effort"]')" == none ]] && command grep -q "ENABLE_THINKING=false wins" <<<"$out" \
  && ok "ENABLE_THINKING=false -> none, with a note" || bad "thinking off: $out"

echo "== 3. a removed setting is gone"
write $T 0,1 >/dev/null
[[ "$(get 'c["reasoning_effort"], "thinking_budget" in c, c["model_name"], a[a.index("--cpu-threads")+1], "loop_guard" in c, "--mmap-experts" in a')" == "('high', False, 'deepseek-v4.1-flash-1214', '$want', False, False)" ]] \
  && ok "back to the defaults" || bad "a setting lingered: $(get 'c["reasoning_effort"], "thinking_budget" in c, c["model_name"], a')"

echo "== 4. a bad value"
for probe in REASONING_EFFORT=minimal REASONING_EFFORT=75 REASONING_EFFORT=HIGH ENABLE_THINKING=off THINKING_BUDGET=-1 \
             TEMP=x TOP_P=0 TOP_K=65 MIN_P=2 PRESENCE_PENALTY=-1 REPEAT_PENALTY=0 THREADS=0 THREADS=four \
             LOOP_GUARD=off MMAP_EXPERTS=yes CONTEXT=4095 CONTEXT=64K; do
  err="$(env $(clean) "$probe" python3 "$L/ds1214_settings.py" validate 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "$probe refused" || bad "$probe: rc=$r $err"
done
err="$(env $(clean) "SERVED_NAME=my model" python3 "$L/ds1214_settings.py" validate 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *SERVED_NAME* ]] && ok "SERVED_NAME with a space refused" || bad "SERVED_NAME=my model: rc=$r $err"
nowhere=(--src "$work/nowhere" --engram "$work/nowhere" --dspark "$work/nowhere" --vision "$work/nowhere" --data "$work")
err="$(env $(clean) REASONING_EFFORT=minimal python3 "$L/ds1214_prepare.py" --tag 1214-maya-s "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *REASONING_EFFORT* && "$err" != *missing* ]] \
  && ok "ds1214_prepare.py stops on it before looking at the files" || bad "main(): rc=$r $err"
err="$(env $(clean) python3 "$L/ds1214_prepare.py" --tag 1214-maya-s "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *missing:* && "$err" == *setup.sh* && "$err" == *vision.json* && "$err" == *IQ1_S-00004* ]] \
  && ok "missing weights: stops, names every file (the shared tables and the tower too) and the download" || bad "missing weights: rc=$r $err"
err="$(env $(clean) python3 "$L/ds1214_prepare.py" --tag maya-xs "${nowhere[@]}" 2>&1)"; r=$?
[[ $r -ne 0 && "$err" == *"invalid choice"* ]] && ok "the 1017 recipe's tag (maya-xs) is refused: the data folders stay apart" || bad "tag maya-xs: rc=$r $err"

echo "== 5. verify(): the SHA-256 table stops a damaged file; a match is recorded"
out="$(python3 - "$L" "$work" <<'PY' 2>&1
import hashlib, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ds1214_prepare as p
w = Path(sys.argv[2]) / "v"; w.mkdir()
f = w / "a.gguf"; f.write_bytes(b"good")
p.WEIGHTS["t"] = {"gguf": {"a.gguf": hashlib.sha256(b"good").hexdigest()}, "engram": {}, "without": []}
p.verify("t", [f], w)                               # matches: recorded
calls = []
p.sha256 = lambda x: calls.append(x) or "never"     # a second verify must not hash again
p.verify("t", [f], w)
print("rehashed" if calls else "not rehashed")
f.write_bytes(b"bad!")                               # same size, different bytes, and a later mtime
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

echo "== 6. the pinned engine reads every key a setting writes (engine-config-reads.json; no docker)"
PYTHONDONTWRITEBYTECODE=1 python3 scripts/lib/profiles/engine_config_reads.py check --engine strata-maya:ds1214 || rc=1

echo "== 7. pack_gguf.py's command line per quant; a pack without the vision tower stops the boot"
out="$(env $(clean) python3 - "$L" "$work" <<'PY' 2>&1
import sys, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ds1214_prepare as p
w = Path(sys.argv[2]) / "pk"
src, eg, dsp, vis = (w / n for n in ("gguf", "engram", "dspark", "vision"))
for tag in sorted(p.WEIGHTS):
    for d, names in ((src / tag, p.WEIGHTS[tag]["gguf"]), (eg, p.XS_TABLES), (dsp, p.DSPARK), (vis, p.VISION)):
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            (d / n).write_bytes(b"x")
    f = p.files_of(tag, src / tag, eg, dsp, vis)
    a = p.pack_argv(tag, f, w / "out", python="py", tool=Path("pack_gguf.py"))
    shards = a[a.index("--shards") + 1:]
    engram = a[a.index("--engram") + 1] if "--engram" in a else None
    without = a[a.index("--without") + 1:a.index("--shards")] if "--without" in a else []
    print(f"{tag} shards={len(shards)} own={shards == list(p.WEIGHTS[tag]['gguf'])} engram={engram == str(eg) if engram else None}"
          f" without={[n.split('-')[-3] for n in without]} drafter={a[a.index('--drafter') + 1] == str(dsp / 'dspark-xs2.json')}"
          f" vision={a[a.index('--vision') + 1] == str(vis)} model={a[a.index('--model') + 1] == str(src / tag)}")
# pack(): pack_gguf.py run (faked) without writing the tower's geometry into ds4.txt -> the boot stops, old pack kept
def fake_run(argv, cwd=None, vision=False):
    out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True)
    (out / "tensors.txt").write_text("")
    (out / "ds4.txt").write_text("vision.num_hidden_layers 32\n" if vision else "model_name x\n")
    return types.SimpleNamespace(returncode=0)
tag = "1214-maya-m"
f = p.files_of(tag, src / tag, eg, dsp, vis)
d = w / "data"; d.mkdir()
p.subprocess = types.SimpleNamespace(run=lambda argv, cwd=None: fake_run(argv, cwd, vision=True))
p.pack(tag, f, d, False)
print("built with the tower:", (d / "pack" / "tensors.txt").is_file(), flush=True)
p.subprocess = types.SimpleNamespace(run=lambda *a, **k: (_ for _ in ()).throw(SystemExit("rebuilt")))
p.pack(tag, f, d, False)
print("up to date next time: yes", flush=True)
p.subprocess = types.SimpleNamespace(run=lambda argv, cwd=None: fake_run(argv, cwd, vision=False))
try:
    p.pack(tag, f, d, True)
    print("NO-VISION PACK ACCEPTED")
except SystemExit:
    print("no-vision pack refused; old pack kept:", (d / "pack" / "ds4.txt").read_text().startswith("vision."))
PY
)"
command grep -q "^1214-maya-xs shards=5 own=True engram=None without=\[\] drafter=True vision=True model=True$" <<<"$out" \
  && ok "Maya-XS: its five shards (the tables among them), no --engram / --without, the drafter and the tower" || bad "XS argv: $out"
for q in s m; do
  command grep -q "^1214-maya-$q shards=4 own=True engram=True without=\['00005', '00006'\] drafter=True vision=True model=True$" <<<"$out" \
    && ok "Maya-${q^^}: its four shards, Maya-XS's tables through --engram, its own shards 5-6 left out with --without" \
    || bad "Maya-${q^^} argv: $out"
done
command grep -q "^built with the tower: True$" <<<"$out" && command grep -q "^up to date next time: yes$" <<<"$out" \
  && ok "pack(): built once with the tower, then up to date" || bad "pack build: $out"
command grep -q "no-vision pack refused; old pack kept: True" <<<"$out" \
  && ok "pack(): a pack without the tower stops the boot, the old pack kept" || bad "pack vision gate: $out"

echo "== 8. the launcher's files = the model profile's = the composes' mounts"
out="$(python3 - "$L" <<'PY' 2>&1
import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ds1214_prepare as p
prof = Path("scripts/lib/profiles/models/deepseek-v4.1-flash-1214.yml").read_text(encoding="utf-8")
def listed(variant):
    block = re.search(rf"^  {re.escape(variant)}:\n(.*?)(?=^  \S|\Z)", prof, re.M | re.S).group(1)
    return sorted(Path(m).name for m in re.findall(r"^\s+- (\S+)$", re.search(r"files:\n((?:\s+- \S+\n)+)", block).group(1), re.M))
hexok = all(re.fullmatch(r"[0-9a-f]{64}", h) for t in p.WEIGHTS.values() for h in t["gguf"].values()) \
    and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in {**p.DSPARK, **p.VISION}.values())
print("sha256s ok:", hexok)
print("xs:", listed("maya-xs") + listed("ds1214-ngram") == sorted(p.WEIGHTS["1214-maya-xs"]["gguf"]))
print("s:", listed("maya-s") == sorted(p.WEIGHTS["1214-maya-s"]["gguf"]), "m:", listed("maya-m") == sorted(p.WEIGHTS["1214-maya-m"]["gguf"]))
print("tables:", listed("ds1214-ngram") == sorted(p.XS_TABLES), "drafter:", listed("maya-1214-dspark-xs2") == sorted(p.DSPARK),
      "vision:", listed("ds1214-vision") == sorted(p.VISION))
reg = {e["slug"]: e for e in json.loads(subprocess.run(["bash", "scripts/lib/registry-emit.sh", "--json"],
                                                       capture_output=True, text=True, encoding="utf-8",
                                                       check=True).stdout)["variants"]}
n = 0
for slug, e in sorted(reg.items()):
    # the Maya slugs only: QEngine's (qengine/deepseek41-flash-1214-*) run another set and launcher
    if e.get("model") != "deepseek-v4.1-flash-1214" or not slug.startswith("strata-maya/"):
        continue
    n += 1
    c = Path(e["compose_path"]).read_text(encoding="utf-8")
    topo, q = re.fullmatch(r"strata-maya/deepseek41-flash-1214-(single|dual|multi4)-(maya-(?:xs|s|m))", slug).groups()
    tp = {"single": 1, "dual": 2, "multi4": 4}[topo]
    tag = re.search(r'ds1214-entrypoint\.sh", "([^"]+)"\]', c).group(1)
    gpus = re.search(r'MAYA_GPUS: "\$\{MAYA_GPUS:-([0-9,]+)\}"', c).group(1)
    dev = re.search(r"device_ids: \['\$\{ESTATE_GPUS:-\$\{CUDA_VISIBLE_DEVICES:-([0-9,]+)\}\}'\]", c).group(1)
    engram = sorted(re.findall(r":/engram/(\S+?):ro", c))
    folder = re.search(r'deepseek-v4\.1-flash-1214-maya-gguf/(Maya-\w+):/gguf:ro', c).group(1)
    want_engram = sorted(p.WEIGHTS[tag]["engram"])
    good = (tag == "1214-" + q and gpus == dev and len(gpus.split(",")) == tp and engram == want_engram
            and folder.lower() == q and "/dspark:ro" in c and "/vision:ro" in c and f"PORT:-{e['port']}}}" in c)
    print(f"compose {slug}: {'ok' if good else f'BAD tag={tag} gpus={gpus}/{dev} tp={tp} engram={engram} folder={folder}'}")
print("slugs:", n)
PY
)"
[[ "$(command grep -c '^sha256s ok: True$' <<<"$out")" == 1 ]] && ok "every SHA-256 is 64 hex digits" || bad "sha256s: $out"
command grep -q "^xs: True$" <<<"$out" && ok "Maya-XS: the launcher's five shards = the profile's maya-xs + ds1214-ngram files" || bad "xs files: $out"
command grep -q "^s: True m: True$" <<<"$out" && ok "Maya-S / Maya-M: the launcher's four shards = the profile's files" || bad "s/m files: $out"
command grep -q "^tables: True drafter: True vision: True$" <<<"$out" && ok "tables, drafter and tower: the launcher's = the profile's companions" || bad "companions: $out"
command grep -q "^slugs: 9$" <<<"$out" && ok "nine registry slugs for the model" || bad "slug count: $out"
# nine "ok" lines, not "no BAD line": a registry read that fails prints neither (a false clean)
if [[ "$(command grep -c '^compose strata-maya/deepseek41-flash-1214-.*: ok$' <<<"$out")" == 9 ]]; then
  ok "each of the nine composes: its tag, its quant folder, its /engram mounts (S / M only), GPUs = its topology, the port, /dspark and /vision"
else bad "the composes against their registry entries: $out"; fi

if [[ "$rc" -eq 0 ]]; then echo "test-maya-ds1214-config: ok"; else echo "test-maya-ds1214-config: FAILED" >&2; fi
exit "$rc"
