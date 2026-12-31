#!/usr/bin/env bash
# c3-test-tier: catalog
# Guard: the Strata recipe's strata_config.py, which writes club-3090's launch settings into
# Strata's run config at every boot (models/qwen3.8-flash-next/strata/launcher/).
#   1. no settings: the run config is setup's, unchanged;
#   2. each setting lands on the key Strata reads (reasoning_effort, reasoning_budget_tokens,
#      sampling.*, --spec in args, --rope-scaling/--rope-scale in args, aliases; never max_tokens, never
#      user_args, never setup's model_name);
#      xhigh / max become Strata's "high"; ENABLE_THINKING=false wins over REASONING_EFFORT;
#   3. the input is never written; a removed setting is gone at the next apply, also after Strata 0.2's
#      setup has kept our keys and folded our --spec into user_args / args_written (setup's own --spec
#      comes back: the recorded one, else the documented 4; the rope pair goes back to setup's own for the
#      context -- none inside the trained 262144, its yarn past it -- also after an apply with the settings
#      still set has consumed the folded user_args, the sequence that kept a removed ROPE_SCALING in force);
#      an unchanged in-place apply leaves the bytes;
#   4. effective: what the server runs of our settings -- user_args over args, as it merges them -- blind to
#      args_written;
#   5. a bad value exits 2 with the reason, for each setting (the launch-knob catalogue's
#      domain checks run the same `validate`); a short API_KEY is a warning, not a refusal;
#   6. every key a setting writes has evidence that the pinned Strata reads it (engine_config_reads.py check:
#      a new setting needs an entry in engine-config-reads.json);
#   7. forget: our flags leave the launch config's user_args (Strata 0.2.11 keeps them from launch to
#      launch), what it starts is unchanged, the person's own user_args and the file's mode stay, and the
#      next launch -- emulated from strata_control/arg_layers.py -- takes --spec from the run config again.
#   8. an Inkling run config loses the `--draft off` Strata 0.2.23's setup writes when it finds no drafter beside the
#      model, only when STRATA_INK_DFLASH2 names a file that is there (args and args_written alike); a path to no
#      file, no variable, a Flash-Next config or a --draft that isn't off leave the config alone.
#   9. KV: each model takes its own formats (validate <family>; apply goes by the run config's arch): Inkling
#      fp16 / fp8 / k8v8 / k8v4, Qwen3.8-Flash-Next fp16 / int8 / q4_0 / k8v4, and the refusal names the model and
#      the one-launch form (KV is not a catalogued per-slug setting). An Inkling run config loses a `--kv` setup wrote once KV is unset (args and args_written
#      alike, which setup never rewrites for a KV change alone); with KV set, or on a Flash-Next config, it stays.
#  10. preset: with KV unset, the KV Strata's saved launch preset keeps is cleared (the next `--preset` launch would
#      reuse it), the file keeps its other choices, its API key and its mode; with KV set, or nothing saved, its bytes stay.
#  11. PREFILL_CHUNK: Inkling-2-Mini's --chunk, 64..4096, refused for a Qwen family; apply writes it into args, a removed
#      one leaves args, args_written and user_args (setup never writes it); effective reports it; forget moves a folded
#      one out of the launch config's user_args.
#  12. Qwen4-35B-A3B: its own KV formats and refused settings;
#  13. NemoChonk-Nano-95B-A7B: its own KV formats, effort aliases, sampler defaults and refused settings.
#  14. Muse-Glimmer 1.5 30B: its own KV formats, effort ladder with no off (none / thinking off -> low), sampler
#      defaults a removed setting returns to, penalties read, refused settings, args left alone, and an unset KV putting
#      the run config's --kv back to auto.
#  17. SAVE_CHATS: on / off for Qwen4-35B-A3B, Hy4.1-Flash and Inkling-2-Mini, refused for the other families; off writes
#      a size of 0 (Qwen4, Inkling) or sets Strata's own variable (Hy4.1-Flash), nothing of it outlives the setting, and a
#      size or folder the person set stays unless off is given.
#  18. a changed or removed SERVED_NAME, THINKING_BUDGET or TEMP / TOP_P / TOP_K / MIN_P reaches the next start, although
#      Strata copies those from the last one; a value saved on Strata's own Settings page stays while its setting is unset.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
H="models/qwen3.8-flash-next/strata/launcher/strata_config.py"

rc=0
ok()  { echo "  ✓ $*"; }
bad() { echo "  ✗ $*"; rc=1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# setup's run config as Strata 0.2.1 writes it for the ISTA family (/data/install/strata-iq3_s.json, trimmed)
cat > "$work/setup.json" <<'JSON'
{"exe": "component:strata-engine",
 "args": ["--pack", "/data/Strata-data/packs/iq3_s", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5",
          "--mtp", "/data/Strata-data/mtp/rt", "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"],
 "args_written": ["--pack", "/data/Strata-data/packs/iq3_s", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5",
          "--mtp", "/data/Strata-data/mtp/rt", "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"],
 "model_name": "qwen3.8-flash-next-iq3_s", "port": 8080, "gpu": [0, 1], "gpus_asked": true, "layer_split": "auto"}
JSON
cp "$work/setup.json" "$work/setup.orig"
SETTINGS="SAVE_CHATS PREFILL_CHUNK REASONING_EFFORT ENABLE_THINKING THINKING_BUDGET SPEC_N ROPE_SCALING ROPE_SCALE MAX_TOKENS TEMP TOP_P TOP_K MIN_P PRESENCE_PENALTY REPEAT_PENALTY SERVED_NAME CONTEXT KV API_KEY STRATA_INK_DFLASH2"
export CLUB3090_STRATA_SETUP_SPEC_FILE="$work/setup-spec"
run() { env $(for v in $SETTINGS; do printf -- '-u %s ' "$v"; done) "$@" python3 "$H" "${CMD[@]}"; }
get() { python3 -c "import json,sys; c=json.load(open('$work/cfg.json')); print(eval(sys.argv[1]))" "$1"; }
same() { cmp -s <(python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1])),sort_keys=True))" "$1") \
                <(python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1])),sort_keys=True))" "$2"); }

echo "== 1. no settings"
CMD=(apply "$work/setup.json" "$work/cfg.json")
out="$(run)" || bad "apply with no settings failed: $out"
same "$work/setup.json" "$work/cfg.json" && ok "run config == setup's" || bad "no settings changed the config"
command grep -q "settings: none" <<<"$out" && ok "says it applied none" || bad "summary: $out"

echo "== 2. each setting reaches Strata's key"
out="$(run REASONING_EFFORT=xhigh THINKING_BUDGET=2048 MAX_TOKENS=4096 SPEC_N=3 TEMP=0.6 TOP_P=0.95 TOP_K=20 \
          MIN_P=0 PRESENCE_PENALTY=1.5 REPEAT_PENALTY=1.05)" || bad "apply failed: $out"
[[ "$(get 'c["reasoning_effort"]')" == high ]] && ok "REASONING_EFFORT=xhigh -> reasoning_effort high" || bad "effort: $(get 'c.get("reasoning_effort")')"
[[ "$(get 'c["reasoning_budget_tokens"]')" == 2048 ]] && ok "THINKING_BUDGET -> reasoning_budget_tokens" || bad "budget"
# MAX_TOKENS is not a Strata setting (#1723 wrote it; Strata never read it): nothing may write max_tokens
[[ "$(get '"max_tokens" in c')" == False ]] && ok "MAX_TOKENS ignored (Strata reads no output cap from its config)" \
  || bad "max_tokens written into the config"
[[ "$(get 'c["args"][c["args"].index("--spec")+1]')" == 3 && "$(get 'c["args"].count("--spec")')" == 1 ]] \
  && ok "SPEC_N=3 replaces --spec 4 (once)" || bad "spec: $(get 'c["args"]')"
[[ "$(get '"user_args" in c or c["args_written"] != json.load(open("'"$work"'/setup.orig"))["args_written"]')" == False ]] \
  && ok "SPEC_N leaves setup's bookkeeping alone (no user_args; args_written as setup wrote it)" || bad "bookkeeping written"
[[ "$(get 'sorted(c["sampling"].items())')" == "[('min_p', 0.0), ('presence_penalty', 1.5), ('repetition_penalty', 1.05), ('temperature', 0.6), ('top_k', 20), ('top_p', 0.95)]" ]] \
  && ok "sampler settings -> sampling block" || bad "sampling: $(get 'c.get("sampling")')"
out="$(run SERVED_NAME=llm)" || bad "apply failed: $out"
[[ "$(get 'c["aliases"], c["model_name"]')" == "(['llm'], 'qwen3.8-flash-next-iq3_s')" ]] \
  && ok "SERVED_NAME=llm -> aliases [llm]; setup's model_name kept" || bad "served name: $(get 'c.get("aliases"), c.get("model_name")')"
out="$(run ENABLE_THINKING=false REASONING_EFFORT=low)" || bad "apply failed: $out"
[[ "$(get 'c["reasoning_effort"]')" == none ]] && command grep -q "ENABLE_THINKING=false wins" <<<"$out" \
  && ok "ENABLE_THINKING=false -> none, and says it overrode REASONING_EFFORT" || bad "thinking off: $out"
out="$(run ROPE_SCALING=yarn ROPE_SCALE=2 CONTEXT=524288)" || bad "apply failed: $out"
[[ "$(get 'c["args"][c["args"].index("--rope-scaling")+1] + "/" + c["args"][c["args"].index("--rope-scale")+1]')" == yarn/2 \
   && "$(get 'c["args"].count("--rope-scaling") + c["args"].count("--rope-scale")')" == 2 ]] \
  && ok "ROPE_SCALING/ROPE_SCALE -> --rope-scaling yarn --rope-scale 2 (once each)" || bad "rope: $(get 'c["args"]')"
[[ "$(get 'c["args_written"] != json.load(open("'"$work"'/setup.orig"))["args_written"]')" == False ]] \
  && ok "rope settings leave setup's args_written alone" || bad "rope wrote args_written"
out="$(run ROPE_SCALING=yarn CONTEXT=524288)" || bad "apply failed: $out"
[[ "$(get 'c["args"][c["args"].index("--rope-scale")+1]')" == 2 ]] && ok "ROPE_SCALE derived from CONTEXT=524288 (2)" \
  || bad "derived scale: $(get 'c["args"]')"

echo "== 3. the input is never written; a removed setting is gone"
cmp -s "$work/setup.json" "$work/setup.orig" && ok "input untouched (apply <in> <out>)" || bad "apply wrote its input"
cp "$work/setup.orig" "$work/cfg.json"; rm -f "$work/setup-spec"
CMD=(apply "$work/cfg.json" "$work/cfg.json")
run >/dev/null
[[ "$(cat "$work/setup-spec" 2>/dev/null)" == 4 ]] && ok "setup's own --spec recorded (4) from a run config we hadn't changed" || bad "setup's --spec not recorded"
run REASONING_EFFORT=low SPEC_N=3 TEMP=0.5 SERVED_NAME=llm >/dev/null
run >/dev/null
same "$work/cfg.json" "$work/setup.orig" && ok "in place: set, then nothing set -> back to setup's config" || bad "a setting lingered: $(cat "$work/cfg.json")"
# setup ran again (a new CONTEXT): it kept our keys and folded our --spec into user_args, args and args_written
run REASONING_EFFORT=low SPEC_N=3 TEMP=0.5 >/dev/null
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); a = c["args"]
a.remove("--spec"); a.remove("3"); a += ["--spec", "3"]
c["args_written"] = list(a); c["user_args"] = ["--spec", "3"]
json.dump(c, open(sys.argv[1], "w"))
PY
run >/dev/null
[[ "$(get '"reasoning_effort" in c or "sampling" in c or "user_args" in c')" == False \
   && "$(get 'c["args"][c["args"].index("--spec")+1] + "/" + c["args_written"][c["args_written"].index("--spec")+1]')" == 4/4 ]] \
  && ok "after setup folded --spec 3 into its bookkeeping: removed settings gone, --spec back to setup's 4" \
  || bad "folded: $(get '[c.get(k) for k in ("reasoning_effort","user_args")] + [c["args"][-2:]]')"
# the rope pair, same fold: our flags in user_args -> ours -> gone at the next apply
cp "$work/setup.orig" "$work/cfg.json"
run ROPE_SCALING=yarn ROPE_SCALE=2 >/dev/null
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["args_written"] = list(c["args"]); c["user_args"] = ["--rope-scaling", "yarn", "--rope-scale", "2"]
json.dump(c, open(sys.argv[1], "w"))
PY
run >/dev/null
[[ "$(get '"user_args" in c or "--rope-scaling" in c["args"] or "--rope-scale" in c["args"]')" == False ]] \
  && ok "after setup folded our rope flags into user_args: a removed setting is gone" \
  || bad "rope folded: $(get 'c.get("user_args")')"
# and the other direction: setup's OWN auto-yarn past the trained length (a 524288 context: yarn, factor 2) survives strip
cp "$work/setup.orig" "$work/cfg.json"
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); a = c["args"]
a[a.index("--max-context") + 1] = "524288"
c["args"] += ["--rope-scaling", "yarn", "--rope-scale", "2"]; c["args_written"] = list(c["args"])
json.dump(c, open(sys.argv[1], "w"))
PY
out="$(run 2>&1)"
[[ "$(get 'c["args"][c["args"].index("--rope-scaling")+1] + "/" + c["args"][c["args"].index("--rope-scale")+1]')" == yarn/2 ]] \
  && ok "setup's own auto-yarn (in args_written, no user_args) survives strip" || bad "stripped setup's rope: $(get 'c["args"]')"
# the third state: our override OF setup's resolution (args linear/4, args_written yarn/2, no user_args) ->
# strip restores setup's value; leaving ours is a stale override, deleting would unscale the boot
cp "$work/setup.orig" "$work/cfg.json"
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); a = c["args"]
a[a.index("--max-context") + 1] = "524288"
c["args"] += ["--rope-scaling", "yarn", "--rope-scale", "2"]; c["args_written"] = list(c["args"])
json.dump(c, open(sys.argv[1], "w"))
PY
run ROPE_SCALING=linear ROPE_SCALE=4 >/dev/null          # apply rewrites args only (args_written stays yarn/2)
[[ "$(get 'c["args"][c["args"].index("--rope-scaling")+1] + "/" + c["args"][c["args"].index("--rope-scale")+1]')" == linear/4 ]] \
  && ok "override of setup's resolution lands in args" || bad "override apply: $(get 'c["args"]')"
run >/dev/null                                            # settings removed: strip must restore setup's pair
[[ "$(get 'c["args"][c["args"].index("--rope-scaling")+1] + "/" + c["args"][c["args"].index("--rope-scale")+1]')" == yarn/2 \
   && "$(get 'c["args"].count("--rope-scaling") + c["args"].count("--rope-scale")')" == 2 ]] \
  && ok "a removed override reverts to setup's yarn/2 (not left stale, not deleted)" \
  || bad "override strip: $(get 'c["args"]')"
# the rig's sequence (#1958 follow-up), inside the trained length: a boot with SPEC_N=2 ROPE_SCALING=yarn ROPE_SCALE=2
# whose setup ran (it folds all three into user_args and stamps them into args_written), that boot's second apply with
# the settings still set (it takes the user_args entries out), then a boot with nothing set. The rope pair sat in
# args_written with no user_args entry, was read as setup's own and stayed: the engine kept yarn x2.
cp "$work/setup.orig" "$work/cfg.json"; echo 4 > "$work/setup-spec"
run SPEC_N=2 ROPE_SCALING=yarn ROPE_SCALE=2 >/dev/null
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["user_args"] = ["--spec", "2", "--rope-scaling", "yarn", "--rope-scale", "2"]; c["args_written"] = list(c["args"])
json.dump(c, open(sys.argv[1], "w"))
PY
run SPEC_N=2 ROPE_SCALING=yarn ROPE_SCALE=2 >/dev/null
run >/dev/null
[[ "$(get '[f in c[k] for k in ("args", "args_written") for f in ("--rope-scaling", "--rope-scale")].count(True)')" == 0 \
   && "$(get 'c["args"][c["args"].index("--spec")+1] + "/" + c["args_written"][c["args_written"].index("--spec")+1]')" == 4/4 ]] \
  && ok "set, folded by setup, applied again, then removed: no rope flag in args or args_written, --spec 4" \
  || bad "after the fold: args $(get 'c["args"][-6:]') args_written $(get 'c["args_written"][-6:]')"
# a run config already left in that state (the rope pair in args and args_written inside 262144, no user_args)
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["args"] += ["--rope-scaling", "yarn", "--rope-scale", "2"]; c["args_written"] = list(c["args"])
json.dump(c, open(sys.argv[1], "w"))
PY
run >/dev/null
[[ "$(get '[f in c[k] for k in ("args", "args_written") for f in ("--rope-scaling", "--rope-scale")].count(True)')" == 0 ]] \
  && ok "a run config left in that state is cleaned at the next apply (setup writes no rope inside 262144)" \
  || bad "left state: $(get 'c["args"][-6:]')"
rm -f "$work/setup-spec"
run SPEC_N=3 >/dev/null
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["args_written"] = list(c["args"]); c["user_args"] = ["--spec", "3"]; json.dump(c, open(sys.argv[1], "w"))
PY
run >/dev/null
[[ "$(get 'c["args"][c["args"].index("--spec")+1]')" == 4 ]] && ok "with no record of setup's --spec: the documented 4" || bad "no record: $(get 'c["args"]')"
cp "$work/setup.orig" "$work/cfg.json"; run REASONING_EFFORT=low >/dev/null; h="$(sha256sum < "$work/cfg.json")"
run REASONING_EFFORT=low >/dev/null
[[ "$h" == "$(sha256sum < "$work/cfg.json")" ]] && ok "an unchanged in-place apply leaves the bytes alone" || bad "an unchanged apply rewrote the file"

echo "== 4. effective: what the server runs of our settings"
CMD=(effective "$work/cfg.json")
e1="$(run)"
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["args_written"] = ["--spec", "9"]; c["user_args"] = ["--x", "1"]; json.dump(c, open(sys.argv[1], "w"))
PY
[[ "$(run)" == "$e1" ]] && ok "blind to args_written and to the person's other user_args" || bad "effective changed with setup's bookkeeping"
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["user_args"] = ["--x", "1", "--spec", "9"]; json.dump(c, open(sys.argv[1], "w"))
PY
[[ "$(run)" == *'"--spec": "9"'* ]] && ok "an --spec in user_args wins over args, as the server merges them" || bad "user_args --spec: $(run)"
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c.pop("user_args"); json.dump(c, open(sys.argv[1], "w"))
PY
python3 - "$work/cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["reasoning_effort"] = "high"; json.dump(c, open(sys.argv[1], "w"))
PY
[[ "$(run)" != "$e1" ]] && ok "sees a managed key change" || bad "effective missed reasoning_effort"

echo "== 5. a bad value exits 2 with the reason"
CMD=(validate)
for probe in REASONING_EFFORT=minimal ENABLE_THINKING=off THINKING_BUDGET=-1 SPEC_N=0 SPEC_N=9 \
             ROPE_SCALING=ntk ROPE_SCALE=0.5 \
             TEMP=x TOP_P=0 TOP_K=65 MIN_P=2 PRESENCE_PENALTY=-1 REPEAT_PENALTY=0 KV=q8 CONTEXT=100; do
  err="$(run "$probe" 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "$probe refused" || bad "$probe: rc=$r $err"
done
err="$(run ROPE_SCALING=none CONTEXT=524288 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *ROPE_SCALING* ]] && ok "ROPE_SCALING=none past the trained 262144 refused (setup refuses it too)" \
  || bad "ROPE_SCALING=none CONTEXT=524288: rc=$r $err"
err="$(run "SERVED_NAME=my model" 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *SERVED_NAME* ]] && ok "SERVED_NAME with a space refused" || bad "SERVED_NAME=my model: rc=$r $err"
run REASONING_EFFORT=max SPEC_N=8 KV=k8v4 CONTEXT=262144 ROPE_SCALING=yarn ROPE_SCALE=2 >/dev/null && ok "valid values pass" || bad "valid values refused"
out="$(run API_KEY=short 2>&1)"; r=$?
[[ $r -eq 0 && "$out" == *"API_KEY is 5 characters"* ]] && ok "a short API_KEY: a warning, not a refusal" || bad "short key: rc=$r $out"

echo "== 6. the pinned engine reads every key a setting writes (engine-config-reads.json; no docker)"
PYTHONDONTWRITEBYTECODE=1 python3 scripts/lib/profiles/engine_config_reads.py check --engine strata || rc=1

echo "== 7. forget: our flags leave the launch config Strata 0.2.11 keeps from launch to launch"
# the launch config after the rig's frozen boot: the launch copied setup's folded user_args (ours, plus one of the
# person's) and stamped args_written / args_derived; the run config is back to setup's --spec 4, no rope. The rope
# pair appears twice in args and args_written: Strata compares a flag's whole list of groups, so one copy left in
# args_written reads as a hand edit (a live boot showed it)
python3 - "$work" <<'PY'
import json, sys
w = sys.argv[1]
run = json.load(open(w + "/setup.orig"))
a = list(run["args"]); a[a.index("--spec") + 1] = "2"
a += ["--rope-scaling", "yarn", "--rope-scale", "2", "--vram-reserve-mib", "0", "--rope-scaling", "yarn", "--rope-scale", "2"]
launch = {"args": a, "args_written": list(a), "args_derived": list(a), "api_key": "k" * 24,
          "user_args": ["--spec", "2", "--vram-reserve-mib", "0", "--rope-scaling", "yarn", "--rope-scale", "2"]}
json.dump(launch, open(w + "/launch.json", "w")); json.dump(run, open(w + "/run.json", "w"))
PY
chmod 600 "$work/launch.json"
CMD=(effective "$work/launch.json"); e_before="$(run)"
CMD=(forget "$work/launch.json" "$work/run.json"); run >/dev/null || bad "forget failed"
CMD=(effective "$work/launch.json")
[[ "$(run)" == "$e_before" ]] && ok "what the launch config starts is unchanged" || bad "forget changed what it starts: $(run)"
[[ "$(stat -c %a "$work/launch.json")" == 600 ]] && ok "its mode stays 600 (it holds the API key)" || bad "mode: $(stat -c %a "$work/launch.json")"
python3 - "$work" <<'PY' && ok "user_args keeps only the person's own; the next launch takes --spec 4 and no rope from the run config" || rc=1
import json, sys
w = sys.argv[1]
prev, run = json.load(open(w + "/launch.json")), json.load(open(w + "/run.json"))
# strata_control/user_args.py + arg_layers.py (Strata 0.2.11), reduced to what decides an option's value
def groups(a):
    out = []
    for t in a or []:
        (out.append([t]) if t.startswith("--") or not out else out[-1].append(t))
    return out
flat = lambda gs: [t for g in gs for t in g]
def merge(args, user):
    ug = groups(user); mine = {g[0] for g in ug}
    return flat([g for g in groups(args) if g[0] not in mine] + ug)
def by_flag(gs):                                      # a flag's whole list of groups, as Strata compares them
    d = {}
    for g in gs:
        d.setdefault(g[0], []).append(g)
    return d
def capture(cfg):
    mine = by_flag(groups(cfg.get("user_args")))
    cur, was = by_flag(groups(cfg["args"])), by_flag(groups(cfg["args_written"]))
    for f, gs in cur.items():
        if was.get(f) != gs:
            mine[f] = gs
    for f in list(mine):
        if f in was and f not in cur:
            del mine[f]
    return flat([g for gs in mine.values() for g in gs])
hand = capture(prev)                                  # _hand_edits(prev): prev has args_derived and no launch_set
args = merge(run["args"], merge(run.get("user_args"), hand))
val = lambda a, f: a[a.index(f) + 1] if f in a else None
bad = []
if prev.get("user_args") != ["--vram-reserve-mib", "0"]:
    bad.append(f"user_args {prev.get('user_args')}")
if val(args, "--spec") != "4" or "--rope-scaling" in args or "--rope-scale" in args:
    bad.append(f"the next launch runs --spec {val(args, '--spec')}, rope {val(args, '--rope-scaling')}/{val(args, '--rope-scale')}")
if val(args, "--vram-reserve-mib") != "0":
    bad.append("the person's --vram-reserve-mib 0 was lost")
for b in bad:
    print("  ✗ " + b)
sys.exit(1 if bad else 0)
PY
h="$(sha256sum < "$work/launch.json")"; CMD=(forget "$work/launch.json" "$work/run.json"); run >/dev/null
[[ "$h" == "$(sha256sum < "$work/launch.json")" ]] && ok "forget on a clean launch config leaves the bytes alone" || bad "forget rewrote a clean file"

echo "== 8. Inkling: setup's --draft off goes only when the DFlash 2 file named by STRATA_INK_DFLASH2 is there"
# setup's Inkling run config as Strata 0.2.23 writes it on a fresh install with no drafter beside the model (trimmed)
cat > "$work/ink.json" <<'JSON'
{"exe": "component:strata-inkling", "arch": "inkling2_loop", "drafting": "off", "model_name": "inkling-2-mini-sq-20",
 "args": ["--native", "/data/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQv2-20.strata", "--max-context", "262144",
          "--draft", "off", "--vision", "/data/Strata-data/models/inkling-2-mini/Inkling-2-Mini-Vision-v2.strata"],
 "args_written": ["--native", "/data/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQv2-20.strata", "--max-context", "262144",
          "--draft", "off", "--vision", "/data/Strata-data/models/inkling-2-mini/Inkling-2-Mini-Vision-v2.strata"]}
JSON
: > "$work/dflash2.safetensors"
has_draft() { python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if '--draft' in c['args'] or '--draft' in c['args_written'] else 1)" "$1"; }
CMD=(apply "$work/ink.json" "$work/ink-out.json")
out="$(run STRATA_INK_DFLASH2="$work/dflash2.safetensors")" || bad "apply failed: $out"
if has_draft "$work/ink-out.json"; then bad "--draft off stayed with the drafter file there"; else ok "--draft off left out of args and args_written"; fi
command grep -q "draft off left out" <<<"$out" && ok "the summary says so" || bad "summary: $out"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c['args'][:4]==['--native','/data/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQv2-20.strata','--max-context','262144'] and '--vision' in c['args'] else 1)" "$work/ink-out.json" \
  && ok "the other args stay" || bad "other args changed: $(cat "$work/ink-out.json")"
CMD=(apply "$work/ink-out.json" "$work/ink-out2.json"); run STRATA_INK_DFLASH2="$work/dflash2.safetensors" >/dev/null
same "$work/ink-out.json" "$work/ink-out2.json" && ok "a second apply changes nothing" || bad "the second apply changed the config"
CMD=(apply "$work/ink.json" "$work/ink-neg.json")
run STRATA_INK_DFLASH2="$work/no-such-file.safetensors" >/dev/null
same "$work/ink.json" "$work/ink-neg.json" && ok "a path to no file: unchanged" || bad "a path to no file dropped --draft off"
run >/dev/null
same "$work/ink.json" "$work/ink-neg.json" && ok "no STRATA_INK_DFLASH2: unchanged" || bad "no variable dropped --draft off"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['args']=[('dflash2' if a=='off' else a) for a in c['args']]; c['args_written']=list(c['args']); json.dump(c,open(sys.argv[2],'w'))" "$work/ink.json" "$work/ink-on.json"
CMD=(apply "$work/ink-on.json" "$work/ink-neg.json"); run STRATA_INK_DFLASH2="$work/dflash2.safetensors" >/dev/null
same "$work/ink-on.json" "$work/ink-neg.json" && ok "--draft dflash2: unchanged" || bad "a --draft that isn't off was touched"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['args']+=['--draft','off']; c['args_written']+=['--draft','off']; json.dump(c,open(sys.argv[2],'w'))" "$work/setup.orig" "$work/fn.json"
CMD=(apply "$work/fn.json" "$work/ink-neg.json"); run STRATA_INK_DFLASH2="$work/dflash2.safetensors" >/dev/null
same "$work/fn.json" "$work/ink-neg.json" && ok "a Flash-Next run config: unchanged" || bad "a non-Inkling config was touched"

echo "== 9. KV: each model's own formats; Inkling's --kv leaves the run config once KV is unset"
CMD=(validate inkling-2-mini)
for kv in fp16 fp8 k8v8 k8v4; do run KV=$kv >/dev/null && ok "Inkling KV=$kv passes" || bad "Inkling KV=$kv refused"; done
# the one-launch form the refusal names (printf: a launcher command written as a string, not run)
printf -v one_launch '%s' "KV=<format> bash scripts/switch.sh <slug>"
for kv in int8 q4_0; do
  err="$(run KV=$kv 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *Inkling-2-Mini* && "$err" == *"$one_launch"* ]] \
    && ok "Inkling KV=$kv refused, naming the model and the one-launch form" || bad "Inkling KV=$kv: rc=$r $err"
done
for fam in qwen ""; do
  CMD=(validate); [[ -n "$fam" ]] && CMD+=("$fam")
  for kv in fp8 k8v8; do
    err="$(run KV=$kv 2>&1)"; r=$?
    [[ $r -eq 2 && "$err" == *Qwen3.8-Flash-Next* ]] && ok "${fam:-no family}: KV=$kv refused" || bad "${fam:-no family} KV=$kv: rc=$r $err"
  done
  run KV=int8 >/dev/null && ok "${fam:-no family}: KV=int8 passes" || bad "${fam:-no family}: KV=int8 refused"
done
# setup's Inkling run config after a start with KV=fp8 (setup.py writes --kv into args; the drafter flag is not the point here)
python3 - "$work/ink.json" "$work/ink-kv.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in ("args", "args_written"):
    a = [t for t in c[k]]; i = a.index("--draft"); del a[i:i + 2]; c[k] = a + ["--kv", "fp8"]
json.dump(c, open(sys.argv[2], "w"))
PY
has_kv() { python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if '--kv' in c['args'] or '--kv' in c['args_written'] else 1)" "$1"; }
CMD=(apply "$work/ink-kv.json" "$work/ink-kv-out.json")
out="$(run)" || bad "apply failed: $out"
if has_kv "$work/ink-kv-out.json"; then bad "--kv fp8 stayed with KV unset"; else ok "KV unset: --kv fp8 left out of args and args_written"; fi
command grep -q -- "--kv fp8 left out" <<<"$out" && ok "the summary says so" || bad "summary: $out"
CMD=(apply "$work/ink-kv-out.json" "$work/ink-kv-out2.json"); run >/dev/null
same "$work/ink-kv-out.json" "$work/ink-kv-out2.json" && ok "a second apply changes nothing" || bad "the second apply changed the config"
CMD=(apply "$work/ink-kv.json" "$work/ink-kv-neg.json")
for kv in fp8 k8v8; do
  run KV=$kv >/dev/null
  same "$work/ink-kv.json" "$work/ink-kv-neg.json" && ok "KV=$kv set: the run config keeps its --kv (Strata's launch writes KV at every start)" \
    || bad "KV=$kv set: the run config was changed"
done
err="$(run KV=int8 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *Inkling-2-Mini* ]] && ok "apply on an Inkling run config refuses KV=int8" || bad "apply KV=int8 on Inkling: rc=$r $err"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['args']+=['--kv','int8']; c['args_written']+=['--kv','int8']; json.dump(c,open(sys.argv[2],'w'))" "$work/setup.orig" "$work/fn-kv.json"
CMD=(apply "$work/fn-kv.json" "$work/fn-kv-out.json"); run >/dev/null
same "$work/fn-kv.json" "$work/fn-kv-out.json" && ok "a Flash-Next run config keeps setup's --kv with KV unset" || bad "a Flash-Next --kv was touched"

echo "== 10. preset: an unset KV clears the KV Strata's saved launch preset would bring back"
# Strata 0.2.23's launch preset after a start with KV=fp8 (/data/config/strata/launch-presets/club-inkling-2-mini.json, trimmed)
cat > "$work/preset.json" <<'JSON'
{"access": "lan", "api_key": "club-3090-strata-local-key", "context": 262144, "drafting": "auto", "extra": {},
 "family": "inkling-2-mini", "gpus": [0], "kv": "fp8", "model": "SQ-20", "name": "club-inkling-2-mini", "parallel": null,
 "schema": "strata.launch/1", "vision": "on"}
JSON
chmod 600 "$work/preset.json"; cp "$work/preset.json" "$work/preset.orig"
CMD=(preset "$work/preset.json")
h="$(sha256sum < "$work/preset.json")"
for kv in fp8 k8v8; do
  run KV=$kv >/dev/null
  [[ "$h" == "$(sha256sum < "$work/preset.json")" ]] && ok "KV=$kv set: the preset's bytes stay (the launch gives --kv itself)" || bad "KV=$kv set: the preset was rewritten"
done
out="$(run)" || bad "preset failed: $out"
python3 - "$work/preset.json" "$work/preset.orig" <<'PY' && ok "KV unset: the preset's kv is null, every other choice and the API key as they were" || rc=1
import json, sys
new, old = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
bad = []
if new.get("kv", "missing") is not None:
    bad.append(f"kv {new.get('kv', 'missing')!r}")
if {k: v for k, v in new.items() if k != "kv"} != {k: v for k, v in old.items() if k != "kv"}:
    bad.append("another choice changed")
for b in bad:
    print("  ✗ " + b)
sys.exit(1 if bad else 0)
PY
command grep -q "preset's KV fp8 cleared" <<<"$out" && ok "the boot log says so" || bad "message: $out"
[[ "$(stat -c %a "$work/preset.json")" == 600 ]] && ok "its mode stays 600 (it holds the API key)" || bad "mode: $(stat -c %a "$work/preset.json")"
h="$(sha256sum < "$work/preset.json")"; run >/dev/null
[[ "$h" == "$(sha256sum < "$work/preset.json")" ]] && ok "a preset with nothing saved: its bytes stay" || bad "a clean preset was rewritten"

echo "== 11. PREFILL_CHUNK: Inkling's --chunk"
CMD=(validate inkling-2-mini)
run PREFILL_CHUNK=1024 >/dev/null && ok "Inkling PREFILL_CHUNK=1024 passes" || bad "Inkling PREFILL_CHUNK=1024 refused"
for v in 63 4097 1k; do
  err="$(run PREFILL_CHUNK=$v 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *PREFILL_CHUNK* ]] && ok "PREFILL_CHUNK=$v refused" || bad "PREFILL_CHUNK=$v: rc=$r $err"
done
CMD=(validate qwen)
err="$(run PREFILL_CHUNK=1024 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *Inkling-2-Mini* ]] && ok "a Qwen family refuses PREFILL_CHUNK" || bad "qwen PREFILL_CHUNK: rc=$r $err"
chunk_of() { python3 -c "import json,sys; c=json.load(open(sys.argv[1])); k=sys.argv[2]; a=c.get(k) or []; print(a[a.index('--chunk')+1] if '--chunk' in a else '-')" "$1" "$2"; }
CMD=(apply "$work/ink-kv-out.json" "$work/ink-ch.json")
out="$(run PREFILL_CHUNK=1024)" || bad "apply failed: $out"
[[ "$(chunk_of "$work/ink-ch.json" args)" == 1024 ]] && ok "apply writes --chunk 1024 into args" || bad "args: $(cat "$work/ink-ch.json")"
command grep -q -- "--chunk 1024" <<<"$out" && ok "the summary says so" || bad "summary: $out"
CMD=(effective "$work/ink-ch.json")
[[ "$(run)" == *'"--chunk": "1024"'* ]] && ok "effective reports --chunk" || bad "effective: $(run)"
# setup's next run folds ours into user_args and args_written, as it does --spec and the rope pair
python3 - "$work/ink-ch.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["user_args"] = ["--chunk", "1024"]; c["args_written"] = c["args_written"] + ["--chunk", "1024"]
json.dump(c, open(sys.argv[1], "w"))
PY
CMD=(apply "$work/ink-ch.json" "$work/ink-ch-off.json"); run >/dev/null
for k in args args_written user_args; do
  [[ "$(chunk_of "$work/ink-ch-off.json" $k)" == - ]] && ok "PREFILL_CHUNK unset: no --chunk in $k" || bad "--chunk stayed in $k"
done
CMD=(apply "$work/ink-ch.json" "$work/ink-ch-2048.json"); run PREFILL_CHUNK=2048 >/dev/null
[[ "$(chunk_of "$work/ink-ch-2048.json" args)" == 2048 && "$(chunk_of "$work/ink-ch-2048.json" user_args)" == - ]] \
  && ok "a new value replaces the folded one" || bad "2048 over a folded 1024: $(cat "$work/ink-ch-2048.json")"
python3 - "$work/ink-ch.json" "$work/ink-launch.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); json.dump(c, open(sys.argv[2], "w"))
PY
CMD=(effective "$work/ink-launch.json"); e_before="$(run)"
CMD=(forget "$work/ink-launch.json" "$work/ink-ch.json"); run >/dev/null
CMD=(effective "$work/ink-launch.json")
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if '--chunk' not in (c.get('user_args') or []) else 1)" "$work/ink-launch.json" \
  && [[ "$(run)" == "$e_before" ]] && ok "forget moves a folded --chunk out of the launch config's user_args, what it starts unchanged" \
  || bad "forget and --chunk: $(cat "$work/ink-launch.json")"

echo "== 12. Qwen4-35B-A3B: its own KV formats; the settings it has no key for stop the boot; setup's arguments stay"
CMD=(validate qwen4-35b-a3b)
for kv in int8 fp16 k8v4 fp8 q4_0; do run KV=$kv >/dev/null && ok "Qwen4 KV=$kv passes" || bad "Qwen4 KV=$kv refused"; done
err="$(run KV=k8v8 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *Qwen4-35B-A3B* ]] && ok "Qwen4 KV=k8v8 refused, naming the model" || bad "Qwen4 KV=k8v8: rc=$r $err"
for kv in fp8 q4_0; do
  CMD=(validate qwen); err="$(run KV=$kv 2>&1)"; r=$?
  if [[ $kv == fp8 ]]; then [[ $r -eq 2 ]] && ok "Flash-Next still refuses KV=fp8" || bad "qwen KV=fp8: rc=$r"; else [[ $r -eq 0 ]] && ok "Flash-Next still takes KV=q4_0" || bad "qwen KV=q4_0: rc=$r"; fi
done
CMD=(validate qwen4-35b-a3b)
for kv in REASONING_EFFORT=high ENABLE_THINKING=false THINKING_BUDGET=1024 SPEC_N=3 ROPE_SCALING=yarn ROPE_SCALE=2 PREFILL_CHUNK=1024; do
  err="$(run "$kv" 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${kv%%=*}"* ]] && ok "Qwen4 refuses $kv" || bad "Qwen4 $kv: rc=$r $err"
done
run TEMP=0.7 TOP_K=20 SERVED_NAME=qwen4 >/dev/null && ok "Qwen4 takes the sampler and SERVED_NAME" || bad "Qwen4 sampler refused"
# setup's Qwen4 run config for the .strata build on strata-q4-lite, as Strata 0.2.28 wrote it on the reference rig
# (/data/install/strata-qwen4-35b-a3b-balanced.json, trimmed): serve adds --mtp / --spec from the qwen4_mtp key
cat > "$work/q4.json" <<'JSON'
{"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-balanced",
 "drafting": "off", "effort": "high", "thinking": "on", "ui_thinking_written": "on",
 "qwen4_mtp": "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata", "qwen4_mtp_mode": "auto", "gpu": 0,
 "args": ["--model", "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf",
          "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q8_0.gguf", "--max-ctx", "262144", "--kv", "int8",
          "--vision", "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata"],
 "args_written": ["--model", "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Balanced.strata", "--ple-gguf",
          "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q8_0.gguf", "--max-ctx", "262144", "--kv", "int8",
          "--vision", "/data/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Vision.strata"]}
JSON
CMD=(apply "$work/q4.json" "$work/q4-out.json")
out="$(run TEMP=0.7 SERVED_NAME=qwen4)" || bad "apply failed: $out"
python3 - "$work/q4.json" "$work/q4-out.json" <<'PY' && ok "apply on a Qwen4 run config: setup's args, args_written and effort keys stay; the sampler and alias are written" || rc=1
import json, sys
old, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
bad = []
for k in ("args", "args_written", "effort", "thinking", "ui_thinking_written"):
    if new.get(k) != old.get(k):
        bad.append(f"{k}: {old.get(k)!r} -> {new.get(k)!r}")
if new.get("sampling") != {"temperature": 0.7}:
    bad.append(f"sampling {new.get('sampling')!r}")
if new.get("aliases") != ["qwen4"]:
    bad.append(f"aliases {new.get('aliases')!r}")
for b in bad:
    print("  ✗ " + b)
sys.exit(1 if bad else 0)
PY
CMD=(apply "$work/q4-out.json" "$work/q4-back.json"); run >/dev/null
same "$work/q4.json" "$work/q4-back.json" && ok "with both unset again, the run config is setup's own" || bad "unset left: $(cat "$work/q4-back.json")"
CMD=(apply "$work/q4.json" "$work/q4-same.json"); run >/dev/null
same "$work/q4.json" "$work/q4-same.json" && ok "nothing set: a Qwen4 run config is unchanged" || bad "nothing set changed a Qwen4 run config"
# the GGUF build's run config on the Strata engine, as 0.2.28 wrote it for the dual (trimmed): setup's --spec 2 in args, while
# the engine drafts with qwen4_mtp_spec (3); --prefill, --kv-resident and --max-context are setup's too
cat > "$work/q4g.json" <<'JSON'
{"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "drafting": "off",
 "effort": "high", "thinking": "on", "ui_thinking_written": "on", "qwen4_mtp": "/data/Strata-data/models/qwen4-35b-a3b/prepared/UD-Q4_K_XL/mtp-rt",
 "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 3, "own_gguf_dir": "/gguf", "gpu": 1,
 "args": ["--pack", "/data/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl", "--native", "/data/Strata-data/models/qwen4-35b-a3b/prepared/UD-Q4_K_XL/trunk40.gguf",
          "--ple-gguf", "/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "--expert-cache", "auto", "--prefill", "4096",
          "--vram-reserve-mib", "512", "--kv", "int8", "--vision", "--spec", "2", "--max-context", "262144", "--kv-resident", "32768"],
 "args_written": ["--pack", "/data/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl", "--native", "/data/Strata-data/models/qwen4-35b-a3b/prepared/UD-Q4_K_XL/trunk40.gguf",
          "--ple-gguf", "/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "--expert-cache", "auto", "--prefill", "4096",
          "--vram-reserve-mib", "512", "--kv", "int8", "--vision", "--spec", "2", "--max-context", "262144", "--kv-resident", "32768"]}
JSON
CMD=(apply "$work/q4g.json" "$work/q4g-same.json"); run >/dev/null
same "$work/q4g.json" "$work/q4g-same.json" && ok "nothing set: the GGUF build's run config is unchanged" || bad "nothing set changed the GGUF run config"
CMD=(apply "$work/q4g.json" "$work/q4g-t.json"); run TOP_P=0.9 >/dev/null
python3 -c "import json,sys; a,b=json.load(open(sys.argv[1])),json.load(open(sys.argv[2])); b.pop('sampling'); sys.exit(0 if a==b else 1)" "$work/q4g.json" "$work/q4g-t.json" \
  && ok "TOP_P on the GGUF build: only the sampler block is added" || bad "TOP_P changed more: $(cat "$work/q4g-t.json")"

echo "== 13. NemoChonk-Nano-95B-A7B: its own KV formats, effort aliases, sampler defaults and refused settings"
CMD=(validate nemochonk)
for kv in bf16 q8_0 q4_0; do
  run KV=$kv >/dev/null && ok "NemoChonk KV=$kv passes" || bad "NemoChonk KV=$kv refused"
done
for kv in fp16 int8 k8v4 fp8; do
  err="$(run KV=$kv 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *NemoChonk-Nano-95B-A7B* ]] && ok "NemoChonk KV=$kv refused, naming the model" || bad "NemoChonk KV=$kv: rc=$r $err"
done
for probe in REASONING_EFFORT=extreme REASONING_EFFORT=LOW ENABLE_THINKING=off SPEC_N=3 ROPE_SCALING=yarn ROPE_SCALE=2 PREFILL_CHUNK=1024 PRESENCE_PENALTY=1.5 REPEAT_PENALTY=1.05; do
  err="$(run "$probe" 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "NemoChonk refuses $probe" || bad "NemoChonk $probe: rc=$r $err"
done
run REASONING_EFFORT=minimal >/dev/null && ok "NemoChonk validate accepts minimal" || bad "NemoChonk validate rejects minimal"
run CONTEXT=262144 >/dev/null && ok "NemoChonk validate accepts 262144" || bad "NemoChonk validate rejects 262144"

cat > "$work/nemo.json" <<'JSON'
{"exe": "component:strata-nemochonk", "arch": "nemochonk", "model_name": "nemochonk-nano-95b-a7b-compact",
 "args": ["--pack", "/data/Strata-data/packs/nemochonk", "--spec", "4", "--max-context", "262144", "--kv", "bf16"],
 "args_written": ["--pack", "/data/Strata-data/packs/nemochonk", "--spec", "4", "--max-context", "262144", "--kv", "bf16"],
 "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}}
JSON
nemo_effort() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("reasoning_effort"))' "$1"
}
CMD=(apply "$work/nemo.json" "$work/nemo-same.json")
out="$(run)" || bad "NemoChonk apply with no settings failed: $out"
python3 -c 'import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); sys.exit(0 if b.pop("kv_resident",None)==0 and a==b else 1)' "$work/nemo.json" "$work/nemo-same.json" && ok "NemoChonk no-settings apply adds kv_resident 0 and nothing else" || bad "NemoChonk no-settings apply changed something else in the config"
command grep -q "settings: kv_resident=0" <<<"$out" && ok "NemoChonk summary names kv_resident alone" || bad "NemoChonk summary: $out"

for pair in none:none minimal:low low:low medium:high high:high xhigh:max max:max; do
  effort="${pair%%:*}"; expected="${pair##*:}"
  CMD=(apply "$work/nemo.json" "$work/nemo-effort.json")
  run REASONING_EFFORT="$effort" >/dev/null || bad "NemoChonk REASONING_EFFORT=$effort failed"
  actual="$(nemo_effort "$work/nemo-effort.json")"
  [[ "$actual" == "$expected" ]] && ok "NemoChonk REASONING_EFFORT=$effort -> $expected" || bad "NemoChonk effort $effort -> $actual (expected $expected)"
done

CMD=(apply "$work/nemo.json" "$work/nemo-thinking.json")
out="$(run ENABLE_THINKING=false REASONING_EFFORT=minimal)" || bad "NemoChonk thinking-off apply failed: $out"
[[ "$(nemo_effort "$work/nemo-thinking.json")" == none ]] && command grep -q "ENABLE_THINKING=false wins" <<<"$out" && ok "NemoChonk ENABLE_THINKING=false overrides minimal" || bad "NemoChonk thinking-off result: $out"

CMD=(apply "$work/nemo.json" "$work/nemo-sampler.json")
run TEMP=0.7 TOP_P=0.9 TOP_K=20 MIN_P=0.1 >/dev/null || bad "NemoChonk sampler apply failed"
python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); s=c["sampling"]; sys.exit(0 if s.get("temperature")==0.7 and s.get("top_p")==0.9 and s.get("top_k")==20 and s.get("min_p")==0.1 else 1)' "$work/nemo-sampler.json" && ok "NemoChonk sampler overrides land" || bad "NemoChonk sampler overrides did not land"
CMD=(apply "$work/nemo-sampler.json" "$work/nemo-restored.json")
run >/dev/null || bad "NemoChonk sampler removal failed"
python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get("sampling")=={"temperature":1.0,"top_p":1.0,"min_p":0.005} else 1)' "$work/nemo-restored.json" && ok "NemoChonk sampler removal restores 1.0/1.0/0.005 and drops top_k" || bad "NemoChonk restored sampling did not match the defaults"

CMD=(apply "$work/nemo.json" "$work/nemo-refused.json")
err="$(run PRESENCE_PENALTY=1.5 2>&1)"; r=$?
[[ $r -eq 2 && "$err" == *PRESENCE_PENALTY* ]] && ok "NemoChonk apply refuses PRESENCE_PENALTY" || bad "NemoChonk apply refusal: rc=$r $err"

# Strata 0.2.45 moves the KV cache of a 256K start on a 24 GB card to host RAM, where drafting then reads stale rows
# (Strata #12302, fixed in 0.2.47's source); ours keeps it in VRAM, on one card as on two
nemo_kvres() {   # nemo_kvres <args as JSON, added to both lists> [<other keys as JSON>]: what apply leaves in kv_resident
  python3 - "$work/nemo.json" "$work/nemo-kv.json" "$1" "${2:-{\}}" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); extra = json.loads(sys.argv[3])
c["args"] += extra; c["args_written"] += extra; c.update(json.loads(sys.argv[4]))
json.dump(c, open(sys.argv[2], "w"))
PY
  CMD=(apply "$work/nemo-kv.json" "$work/nemo-kv-out.json")
  run >"$work/nemo-kv.log" || { echo "apply failed"; return; }
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("kv_resident"))' "$work/nemo-kv-out.json"
}
got="$(nemo_kvres '["--peer-device", "1"]')"
[[ "$got" == 0 ]] && command grep -q "kv_resident=0" "$work/nemo-kv.log" && ok "NemoChonk on two cards: kv_resident 0, and the log says so" || bad "NemoChonk two cards: kv_resident=$got, $(cat "$work/nemo-kv.log")"
CMD=(apply "$work/nemo-kv-out.json" "$work/nemo-kv-again.json"); run >/dev/null || bad "NemoChonk second apply failed"
same "$work/nemo-kv-out.json" "$work/nemo-kv-again.json" && ok "NemoChonk on two cards: a second apply changes nothing" || bad "NemoChonk two cards: a second apply changed the config"
got="$(nemo_kvres '[]')"
[[ "$got" == 0 ]] && command grep -q "kv_resident=0" "$work/nemo-kv.log" && ok "NemoChonk on one card: kv_resident 0, and the log says so" || bad "NemoChonk one card: kv_resident=$got, $(cat "$work/nemo-kv.log")"
got="$(nemo_kvres '[]' '{"user_args": ["--kv-resident", "16384"]}')"
[[ "$got" == None ]] && ok "NemoChonk on one card: a person's --kv-resident wins" || bad "NemoChonk one card with the person's --kv-resident: kv_resident=$got"
got="$(nemo_kvres '["--peer-device", "1"]' '{"user_args": ["--kv-resident", "16384"]}')"
[[ "$got" == None ]] && ok "NemoChonk on two cards: a person's --kv-resident wins" || bad "NemoChonk with the person's --kv-resident: kv_resident=$got"
got="$(nemo_kvres '["--peer-device", "1"]' '{"kv_resident": 16384}')"
[[ "$got" == 16384 ]] && ok "NemoChonk on two cards: a kv_resident already chosen stays" || bad "NemoChonk with a chosen kv_resident: $got"

echo "== 14. Muse-Glimmer 1.5 30B: its own KV formats, effort ladder with no off, sampler defaults and refused settings"
CMD=(validate glimmer)
for kv in auto fp16 q8_0 q5_0 q4_1 q4_0; do
  run KV=$kv >/dev/null && ok "Glimmer KV=$kv passes" || bad "Glimmer KV=$kv refused"
done
for kv in int8 bf16 k8v4 fp8 nvfp4; do
  err="$(run KV=$kv 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *Muse-Glimmer* ]] && ok "Glimmer KV=$kv refused, naming the model" || bad "Glimmer KV=$kv: rc=$r $err"
done
for probe in REASONING_EFFORT=extreme REASONING_EFFORT=off REASONING_EFFORT=LOW ENABLE_THINKING=off SPEC_N=3 ROPE_SCALING=yarn ROPE_SCALE=2 PREFILL_CHUNK=1024; do
  err="$(run "$probe" 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "Glimmer refuses $probe" || bad "Glimmer $probe: rc=$r $err"
done
for probe in REASONING_EFFORT=max REASONING_EFFORT=none PRESENCE_PENALTY=1.5 REPEAT_PENALTY=1.05 CONTEXT=1048576; do
  run "$probe" >/dev/null && ok "Glimmer validate accepts $probe" || bad "Glimmer validate rejects $probe"
done

cat > "$work/glim.json" <<'JSON'
{"exe": "/opt/strata/engines/glimmer/strata-glimmer", "arch": "muse-glimmer", "model_name": "glimmer-gsq-rco-iq3_s",
 "args": ["--model", "/gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", "--ctx", "262144", "--parallel", "1", "--kv", "q8_0", "--draft", "/gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"],
 "args_written": ["--model", "/gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", "--ctx", "262144", "--parallel", "1", "--kv", "q8_0", "--draft", "/gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"],
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}}
JSON
glim_effort() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("reasoning_effort"))' "$1"
}
glim_kv() {
  python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); a,w=c["args"],c["args_written"]; print(a[a.index("--kv")+1], w[w.index("--kv")+1])' "$1"
}
CMD=(apply "$work/glim.json" "$work/glim-same.json")
out="$(run KV=q8_0)" || bad "Glimmer apply with no settings failed: $out"
same "$work/glim.json" "$work/glim-same.json" && ok "Glimmer no-settings apply (KV set) leaves the run config unchanged" || bad "Glimmer no-settings apply changed the config"
command grep -q "settings: none" <<<"$out" && ok "Glimmer summary says settings: none" || bad "Glimmer summary: $out"

for pair in none:low minimal:low low:low medium:medium high:high xhigh:xhigh max:xhigh; do
  effort="${pair%%:*}"; expected="${pair##*:}"
  CMD=(apply "$work/glim.json" "$work/glim-effort.json")
  out="$(run KV=q8_0 REASONING_EFFORT="$effort")" || bad "Glimmer REASONING_EFFORT=$effort failed"
  actual="$(glim_effort "$work/glim-effort.json")"
  [[ "$actual" == "$expected" ]] && ok "Glimmer REASONING_EFFORT=$effort -> $expected" || bad "Glimmer effort $effort -> $actual (expected $expected)"
  if [[ "$effort" == none ]]; then
    command grep -q "no thinking off" <<<"$out" && ok "Glimmer REASONING_EFFORT=none says the model has no off" || bad "Glimmer none note: $out"
  fi
done

CMD=(apply "$work/glim.json" "$work/glim-thinking.json")
out="$(run KV=q8_0 ENABLE_THINKING=false REASONING_EFFORT=high)" || bad "Glimmer thinking-off apply failed: $out"
[[ "$(glim_effort "$work/glim-thinking.json")" == low ]] && command grep -q "ENABLE_THINKING=false wins" <<<"$out" \
  && command grep -q "no thinking off" <<<"$out" && ok "Glimmer ENABLE_THINKING=false writes low over high, with notes" || bad "Glimmer thinking-off result: $out"

CMD=(apply "$work/glim.json" "$work/glim-sampler.json")
run KV=q8_0 TEMP=0.7 TOP_P=0.9 TOP_K=20 MIN_P=0.1 PRESENCE_PENALTY=1.5 REPEAT_PENALTY=1.05 >/dev/null || bad "Glimmer sampler apply failed"
python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); s=c["sampling"]; sys.exit(0 if s=={"temperature":0.7,"top_p":0.9,"top_k":20,"min_p":0.1,"presence_penalty":1.5,"repetition_penalty":1.05} else 1)' "$work/glim-sampler.json" \
  && ok "Glimmer sampler and penalty settings land" || bad "Glimmer sampler settings: $(cat "$work/glim-sampler.json")"
python3 -c 'import json,sys; a,b=json.load(open(sys.argv[1])),json.load(open(sys.argv[2])); sys.exit(0 if a["args"]==b["args"] and a["args_written"]==b["args_written"] else 1)' "$work/glim.json" "$work/glim-sampler.json" \
  && ok "Glimmer settings leave the engine args alone" || bad "Glimmer settings changed the args"
CMD=(apply "$work/glim-sampler.json" "$work/glim-restored.json")
run KV=q8_0 >/dev/null || bad "Glimmer sampler removal failed"
python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get("sampling")=={"temperature":1.0,"top_p":0.95,"top_k":64} else 1)' "$work/glim-restored.json" \
  && ok "Glimmer sampler removal restores 1.0 / 0.95 / 64 and drops min_p and the penalties" || bad "Glimmer restored sampling: $(cat "$work/glim-restored.json")"

CMD=(apply "$work/glim.json" "$work/glim-kv.json")
out="$(run)" || bad "Glimmer KV-unset apply failed: $out"
[[ "$(glim_kv "$work/glim-kv.json")" == "auto auto" ]] && command grep -q -- "--kv q8_0 back to auto" <<<"$out" \
  && ok "Glimmer KV unset puts --kv back to auto in args and args_written" || bad "Glimmer KV unset: $(glim_kv "$work/glim-kv.json") $out"
CMD=(apply "$work/glim-kv.json" "$work/glim-kv2.json")
run >/dev/null || bad "Glimmer second KV-unset apply failed"
same "$work/glim-kv.json" "$work/glim-kv2.json" && ok "Glimmer --kv auto stays as it is" || bad "Glimmer --kv auto changed"

CMD=(apply "$work/glim.json" "$work/glim-ctx.json")
out="$(run KV=q8_0 CONTEXT=1048576)" || bad "Glimmer CONTEXT=1048576 apply failed: $out"
command grep -q "trained" <<<"$out" && bad "Glimmer CONTEXT past 262144 got the Flash-Next rope note: $out" || ok "Glimmer CONTEXT=1048576: no rope note (trained to 1M)"

echo "== 15. Hy4.1-Flash: only CONTEXT and KV, because Strata writes its run config anew at every start"
CMD=(validate hy4-flash)
for probe in KV=int8 KV=fp16 CONTEXT=262144 CONTEXT=1048576; do
  run "$probe" >/dev/null && ok "Hy4.1-Flash accepts $probe" || bad "Hy4.1-Flash refuses $probe"
done
for kv in q8_0 q4_0 bf16 fp8 auto; do
  err="$(run KV=$kv 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *Hy4.1-Flash* ]] && ok "Hy4.1-Flash KV=$kv refused, naming the model" || bad "Hy4.1-Flash KV=$kv: rc=$r $err"
done
for probe in CONTEXT=4095 REASONING_EFFORT=high ENABLE_THINKING=false THINKING_BUDGET=1024 SPEC_N=3 ROPE_SCALING=yarn ROPE_SCALE=2 \
             PREFILL_CHUNK=1024 TEMP=0.7 TOP_P=0.9 TOP_K=20 MIN_P=0.1 PRESENCE_PENALTY=1.5 REPEAT_PENALTY=1.05 SERVED_NAME=x; do
  err="$(run "$probe" 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *"${probe%%=*}"* ]] && ok "Hy4.1-Flash refuses $probe" || bad "Hy4.1-Flash $probe: rc=$r $err"
done

echo "== 16. Hy4.1-Flash's warm-up (hy4_flash_warmup.py): the request it sends, and a server that never answers"
out="$(python3 - "$(dirname "$H")/hy4_flash_warmup.py" <<'PY'
import contextlib, http.server, importlib.util, io, json, os, sys, threading
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("warmup", sys.argv[1]); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
seen = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.reply({"data": [{"id": "m"}]})
    def do_POST(self):
        seen.append((self.path, self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        self.reply({"usage": {"prompt_tokens": 2501}})
srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["API_KEY"] = "k" * 16
with contextlib.redirect_stdout(io.StringIO()) as o: rc = w.main(["w", str(srv.server_port)])
srv.shutdown(); srv.server_close()
path, auth, body = seen[0]
print("sent", rc == 0 and len(seen) == 1 and path == "/v1/completions" and auth == "Bearer " + "k" * 16 and "warm-up done" in o.getvalue())
print("long", body["model"] == "m" and body["prompt"].startswith("0") and len(body["prompt"].split()) > 2048)
w.TRIES = 1; w.time.sleep = lambda s: None
with contextlib.redirect_stderr(io.StringIO()) as e: rc = w.main(["w", str(srv.server_port)])
print("dead", rc == 1 and "WARNING" in e.getvalue())
PY
)"
command grep -qx "sent True" <<<"$out" && ok "one completion, with the server's key" || bad "warm-up request: $out"
command grep -qx "long True" <<<"$out" && ok "its prompt is longer than two read steps and starts unlike a chat" || bad "warm-up prompt: $out"
command grep -qx "dead True" <<<"$out" && ok "a server that never answers: a warning and exit 1" || bad "warm-up without a server: $out"
echo "== 17. SAVE_CHATS: Qwen4-35B-A3B, Hy4.1-Flash and Inkling-2-Mini; off reaches the engine, unset or on leaves nothing behind"
for fam in qwen4-35b-a3b hy4-flash inkling-2-mini; do
  CMD=(validate $fam)
  for v in on off; do run SAVE_CHATS=$v >/dev/null && ok "$fam takes SAVE_CHATS=$v" || bad "$fam refuses SAVE_CHATS=$v"; done
  for v in 0 false OFF none; do
    err="$(run SAVE_CHATS=$v 2>&1)"; r=$?
    [[ $r -eq 2 && "$err" == *"expected on or off"* ]] && ok "$fam refuses SAVE_CHATS=$v" || bad "$fam SAVE_CHATS=$v: rc=$r $err"
  done
done
for fam in qwen nemochonk glimmer; do
  CMD=(validate $fam); err="$(run SAVE_CHATS=off 2>&1)"; r=$?
  [[ $r -eq 2 && "$err" == *SAVE_CHATS* ]] && ok "$fam refuses SAVE_CHATS, which would do nothing there" || bad "$fam SAVE_CHATS: rc=$r $err"
done
opt_of() { python3 -c "import json,sys; a=json.load(open(sys.argv[1])).get(sys.argv[2]) or []; f=sys.argv[3]; print(a[a.index(f)+1] if f in a else '-')" "$1" "$2" "$3"; }
with_opts() {  # <in> <out> <keys, comma-separated> <options...>: the options added to those lists of the config
  python3 - "$@" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in sys.argv[3].split(","):
    c[k] = (c.get(k) or []) + sys.argv[4:]
json.dump(c, open(sys.argv[2], "w"))
PY
}
for m in "q4 --conversation-spill-mib 8192" "ink-kv-out --conversation-cache-gb 20"; do
  read -r base flag size <<<"$m"
  in="$work/$base.json"; w="$work/save-$base"
  CMD=(apply "$in" "$w-off.json"); out="$(run SAVE_CHATS=off)" || bad "$base: apply failed: $out"
  [[ "$(opt_of "$w-off.json" args $flag)" == 0 ]] && ok "$base: off writes $flag 0 into args" || bad "$base args: $(cat "$w-off.json")"
  command grep -q "chats saved before stay" <<<"$out" && ! command grep -q "taken out" <<<"$out" \
    && ok "$base: the start log says that chats saved before stay" || bad "$base: off's log line: $out"
  CMD=(effective "$w-off.json")
  [[ "$(run SAVE_CHATS=off)" == *"\"$flag\": \"0\""* && "$(run)" == *"\"$flag\": \"0\""* ]] && ok "$base: effective reports it, also after the setting is gone" || bad "$base effective: $(run)"
  CMD=(apply "$in" "$w-on.json"); run SAVE_CHATS=on >/dev/null
  same "$in" "$w-on.json" && ok "$base: on: the run config is setup's own" || bad "$base: on changed the run config: $(cat "$w-on.json")"
  # setup's next run folds ours into user_args and args_written, as it does the other options
  with_opts "$w-off.json" "$w-folded.json" user_args,args_written $flag 0
  CMD=(apply "$w-folded.json" "$w-unset.json"); run >/dev/null
  same "$in" "$w-unset.json" && ok "$base: unset after off: gone from args, args_written and user_args, the rest is setup's own" \
    || bad "$base: off outlived the setting: $(cat "$w-unset.json")"
  with_opts "$in" "$w-cap.json" user_args,args $flag $size
  CMD=(apply "$w-cap.json" "$w-cap-out.json"); run >/dev/null
  same "$w-cap.json" "$w-cap-out.json" && ok "$base: a disk cap the person set in the run config stays" || bad "$base: their cap: $(cat "$w-cap-out.json")"
  CMD=(apply "$w-cap.json" "$w-cap-off.json"); out="$(run SAVE_CHATS=off)"
  CMD=(effective "$w-cap-off.json")
  [[ "$(run SAVE_CHATS=off)" == *"\"$flag\": \"0\""* && "$out" == *"$flag $size taken out"* ]] && ok "$base: off wins over it and says so" || bad "$base: off over a person's cap: $(run) $out"
  # the launch config: what forget does to an off of ours, and to a person's cap (saved by Strata's own page, say)
  cp "$w-folded.json" "$w-launch.json"
  CMD=(effective "$w-launch.json"); e_before="$(run)"
  CMD=(forget "$w-launch.json" "$in"); run >/dev/null
  CMD=(effective "$w-launch.json")
  [[ "$(opt_of "$w-launch.json" user_args $flag)" == - && "$(run)" == "$e_before" ]] \
    && ok "$base: forget moves a folded one out of the launch config's user_args, what it starts unchanged" || bad "$base forget: $(cat "$w-launch.json")"
  cp "$w-cap.json" "$w-launch-cap.json"
  CMD=(forget "$w-launch-cap.json" "$in"); run >/dev/null
  same "$w-cap.json" "$w-launch-cap.json" && ok "$base: forget leaves a person's cap in the launch config" || bad "$base: forget took their cap: $(cat "$w-launch-cap.json")"
  run SAVE_CHATS=off >/dev/null
  [[ "$(opt_of "$w-launch-cap.json" user_args $flag)" == - ]] && ok "$base: with off it takes it out, so the run config's 0 counts" || bad "$base: forget with off: $(cat "$w-launch-cap.json")"
done
# Inkling's engine goes back to 8 GB when a folder follows the size, so off takes a person's folder out as well
dir=--conversation-cache-dir
with_opts "$work/ink-kv-out.json" "$work/ink-dir.json" user_args,args,args_written $dir /data/mine
CMD=(apply "$work/ink-dir.json" "$work/ink-dir-out.json"); run >/dev/null
same "$work/ink-dir.json" "$work/ink-dir-out.json" && ok "Inkling: a folder the person set stays" || bad "their folder: $(cat "$work/ink-dir-out.json")"
CMD=(apply "$work/ink-dir.json" "$work/ink-dir-off.json"); out="$(run SAVE_CHATS=off)"
command grep -q -- $dir "$work/ink-dir-off.json" && bad "off left their folder: $(cat "$work/ink-dir-off.json")" || ok "Inkling: off takes it out of args, args_written and user_args"
[[ "$out" == *"$dir /data/mine taken out"* ]] && ok "Inkling: and says so" || bad "off's log line: $out"
cp "$work/ink-dir.json" "$work/ink-dir-launch.json"; CMD=(forget "$work/ink-dir-launch.json" "$work/ink-dir.json"); run SAVE_CHATS=off >/dev/null
[[ "$(opt_of "$work/ink-dir-launch.json" user_args $dir)" == - ]] && ok "Inkling: forget with off takes it out of the launch config's user_args" || bad "forget with off: $(cat "$work/ink-dir-launch.json")"
# Hy4.1-Flash's run config is written anew at every start, so the entrypoint's own block carries the setting to Strata
E="models/qwen3.8-flash-next/strata/launcher/strata-entrypoint.sh"
frag="$(sed -n '/if \[ "${SAVE_CHATS:-}" = off \]; then/,/^ *fi$/p' "$E")"
for v in off on ''; do
  got="$(env -u STRATA_HY4_FLASH_SESSION_DIR SAVE_CHATS="$v" sh -euc "$frag"'; echo "${STRATA_HY4_FLASH_SESSION_DIR-unset}"')"
  [[ "$got" == "$([[ $v == off ]] && echo off || echo unset)" ]] && ok "Hy4.1-Flash SAVE_CHATS='$v': session folder $got" || bad "Hy4.1-Flash SAVE_CHATS='$v': $got"
done
a="$(command grep -n '^if \[ "$FAMILY" = hy4-flash \]' "$E" | cut -d: -f1)"; b="$(command grep -n 'STRATA_HY4_FLASH_SESSION_DIR=off' "$E" | cut -d: -f1)"
c="$(awk -v a="$a" 'NR > a && /^  start / {print NR; exit}' "$E")"
[[ -n "$a" && -n "$b" && -n "$c" && $a -lt $b && $b -lt $c ]] && ok "it is set inside the Hy4.1-Flash block, before the server starts" || bad "order in $E: block $a, setting $b, start $c"
for f in models/qwen4-35b-a3b/strata/compose/single/strata-balanced/mtp.yml models/hy4.1-flash/strata/compose/single/angelslim-iq2ch/dfly2.yml \
  models/inkling-2-mini/strata/compose/single/strata-sq20/base.yml; do
  command grep -qE '^      SAVE_CHATS:$' "$f" && ok "$f forwards it" || bad "$f doesn't forward SAVE_CHATS"
done
echo "== 18. a changed or removed setting reaches the next start, a value saved on Strata's own page stays"
# start <dir> <settings...>: one start, with the entrypoint's own apply(), then Strata's launch reduced to what decides
# these keys: the launch config is the run config, with the last start's values over it (runner.py carry_settings)
frag="$(sed -n '/^apply() {$/,/^}$/p' "$E")"
start() {
  local d="$1"; shift
  env $(for v in $SETTINGS; do printf -- '-u %s ' "$v"; done) "$@" PY=python3 knobs="$H" inst="$d/inst.json" launch="$d/launch.json" \
    preset="$d/none" mark="$d/mark" sh -euc "$frag"'; apply' > "$d/log" 2>&1 || bad "apply() failed: $(cat "$d/log")"
  python3 - "$d" <<'PY'
import json, os, sys
d = sys.argv[1]; c = json.load(open(d + "/inst.json")); prev = json.load(open(d + "/launch.json")) if os.path.exists(d + "/launch.json") else {}
for k in ("reasoning_budget_tokens", "aliases"):
    if k in prev:
        c[k] = prev[k]
keep = {k: v for k, v in (prev.get("sampling") or {}).items() if k in ("temperature", "top_p", "top_k", "min_p")}
if keep:
    c["sampling"] = {**(c.get("sampling") or {}), **keep}
json.dump(c, open(d + "/launch.json", "w"))
PY
}
runs() { python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/launch.json")); s=c.get("sampling") or {}; print(s.get("temperature","-"), s.get("top_k","-"), (c.get("aliases") or ["-"])[0], c.get("reasoning_budget_tokens","-"))' "$1"; }
page() { python3 - "$@" <<'PY'
import json, sys
p = sys.argv[1] + "/launch.json"; c = json.load(open(p)); c.update(json.loads(sys.argv[2]))
if len(sys.argv) > 3: c.setdefault("sampling", {}).update(json.loads(sys.argv[3]))
json.dump(c, open(p, "w"))
PY
}
want() { local got; got="$(runs "$1")"; [[ "$got" == "$2" ]] && ok "$3: temperature, top_k, name, budget = $got" || bad "$3: $got, expected $2"; }
for m in "setup.orig -" "nemo.json 1.0" "glim.json 1.0"; do   # setup's own temperature: none, or the model card's
  read -r f t <<<"$m"; d="$work/start-${f%%.*}"; mkdir -p "$d"; cp "$work/$f" "$d/inst.json"
  k=-; [[ $f == glim.json ]] && k=64                         # and its top_k
  start "$d"; want "$d" "$t $k - -" "$f, nothing set"
  start "$d" TEMP=0.7 TOP_K=20 SERVED_NAME=a THINKING_BUDGET=256; want "$d" "0.7 20 a 256" "$f, four settings given after a start without"
  start "$d" TEMP=0.5 TOP_K=20 SERVED_NAME=b THINKING_BUDGET=512; want "$d" "0.5 20 b 512" "$f, three changed"
  start "$d" TEMP=0.5; want "$d" "0.5 $k - -" "$f, three removed"
  start "$d"; want "$d" "$t $k - -" "$f, all removed"
  page "$d" '{"aliases": ["mine"], "reasoning_budget_tokens": 99}' '{"temperature": 0.3}'
  start "$d"; start "$d"; want "$d" "0.3 $k mine 99" "$f, saved on Strata's page, two starts later"
  start "$d" TEMP=0.6; want "$d" "0.6 $k mine 99" "$f, a given setting wins over the page's, the others stay"
  page "$d" '{}' '{"temperature": 0.4}'
  start "$d"; want "$d" "0.4 $k mine 99" "$f, saved on the page while TEMP was given, then TEMP removed"
  start "$d" SERVED_NAME=c THINKING_BUDGET=64; want "$d" "0.4 $k c 64" "$f, a given name and budget win over the page's too"
done
if [[ "$rc" -eq 0 ]]; then echo "test-strata-config-knobs: ok"; else echo "test-strata-config-knobs: FAILED" >&2; fi
exit "$rc"
