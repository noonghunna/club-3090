#!/usr/bin/env bash
# c3-test-tier: catalog
# test-omp-setup — scripts/omp-setup.sh manages ONE marked `club` provider block in
# omp's models.yml and never touches anything else in that file.
#
# WHY THIS TEST EXISTS
# --------------------
# models.yml is the user's file: it holds their other providers (cloud keys,
# hand-tuned models). A setup script that rewrote it wholesale, duplicated its
# block on a re-run, or silently replaced a provider the user named `club`
# themselves would destroy real configuration. Offline: PI_CODING_AGENT_DIR points
# omp's agent dir at a scratch directory; omp itself is not needed.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export PI_CODING_AGENT_DIR="$T/agent"
fail=0
bad() { echo "✗ $1" >&2; fail=1; }
yq() { python3 - "$PI_CODING_AGENT_DIR/models.yml" "$1" <<'PY'
import io, sys, yaml
d = yaml.safe_load(io.open(sys.argv[1], encoding="utf-8"))
cur = d
for k in sys.argv[2].split("/"):   # "/" — model ids contain dots
    cur = cur.get(k) if isinstance(cur, dict) else None
print("" if cur is None else cur)
PY
}

# 1. --print changes nothing
bash "$ROOT/scripts/omp-setup.sh" --print >/dev/null
[ ! -e "$PI_CODING_AGENT_DIR/models.yml" ] || bad "--print must not write models.yml"

# 2. fresh: creates a valid file with the club provider on LiteLLM discovery
bash "$ROOT/scripts/omp-setup.sh" >/dev/null || bad "fresh run failed"
[ "$(yq providers/club/discovery/type)" = "litellm" ] || bad "club provider must use discovery: litellm"
[ "$(yq providers/club/baseUrl)" = "http://127.0.0.1:4000/v1" ] || bad "club baseUrl must be the gateway (:4000/v1)"
[ "$(yq providers/club/modelOverrides/qwen3.8-27b/compat/qwenTemplateReasoningEffort)" = "True" ] \
  || bad "qwen3.8-27b override must set qwenTemplateReasoningEffort"
# The reply cap must not depend on the gateway reporting it: without model_info omp
# falls back to its catalog's 65,536, the whole window of the 65K single-card slug.
[ "$(yq providers/club/modelOverrides/qwen3.8-27b/maxTokens)" = "32768" ] \
  || bad "qwen3.8-27b override must pin maxTokens: 32768 (got '$(yq providers/club/modelOverrides/qwen3.8-27b/maxTokens)')"
# `qwen` would send a top-level enable_thinking that vLLM and SGLang ignore, so omp's
# "off" level would keep thinking on; chat_template_kwargs is what the engines read.
[ "$(yq providers/club/compat/thinkingFormat)" = "qwen-chat-template" ] \
  || bad "club provider must use thinkingFormat: qwen-chat-template (got '$(yq providers/club/compat/thinkingFormat)')"

# 3. existing file with another provider: appended, other provider untouched, backup taken
cat > "$PI_CODING_AGENT_DIR/models.yml" <<'EOF'
providers:
  modelscope:
    baseUrl: https://api-inference.example/v1
    api: openai-completions
    apiKey: MY_SECRET
EOF
bash "$ROOT/scripts/omp-setup.sh" >/dev/null || bad "run over an existing file failed"
[ "$(yq providers/modelscope/apiKey)" = "MY_SECRET" ] || bad "another provider must survive untouched"
[ "$(yq providers/club/discovery/type)" = "litellm" ] || bad "club provider must be added beside the existing one"
ls "$PI_CODING_AGENT_DIR"/models.yml.bak-* >/dev/null 2>&1 || bad "the previous file must be backed up"

# 4. re-run is idempotent: still exactly one managed block
bash "$ROOT/scripts/omp-setup.sh" --gateway http://10.0.0.5:4000/v1 >/dev/null || bad "re-run failed"
n=$(command grep -c '>>> club-3090 local models' "$PI_CODING_AGENT_DIR/models.yml")
[ "$n" = "1" ] || bad "re-run must refresh, not duplicate (found $n managed blocks)"
[ "$(yq providers/club/baseUrl)" = "http://10.0.0.5:4000/v1" ] || bad "re-run must refresh the block (new --gateway)"
[ "$(yq providers/modelscope/apiKey)" = "MY_SECRET" ] || bad "re-run must keep the other provider"

# 5. a hand-written `club` provider (no markers) is refused, file unchanged
cat > "$PI_CODING_AGENT_DIR/models.yml" <<'EOF'
providers:
  club:
    baseUrl: http://my-own-thing/v1
    api: openai-completions
EOF
before=$(md5sum < "$PI_CODING_AGENT_DIR/models.yml")
if bash "$ROOT/scripts/omp-setup.sh" >/dev/null 2>&1; then bad "must refuse to overwrite a hand-written club provider"; fi
[ "$(md5sum < "$PI_CODING_AGENT_DIR/models.yml")" = "$before" ] || bad "a refused run must leave models.yml unchanged"
rm -f "$PI_CODING_AGENT_DIR"/models.yml.bak-*; bash "$ROOT/scripts/omp-setup.sh" >/dev/null 2>&1
ls "$PI_CODING_AGENT_DIR"/models.yml.bak-* >/dev/null 2>&1 && bad "a refused run must not write a backup either"

# 6. the overlay parses and carries the settings the doc promises
python3 - "$ROOT/services/omp/omp-club.yml" <<'PY' || bad "services/omp/omp-club.yml is missing a promised setting"
import io, sys, yaml
d = yaml.safe_load(io.open(sys.argv[1], encoding="utf-8"))
need = [d["provider"]["appendOnlyContext"] == "on", d["compaction"]["thresholdPercent"] > 0,
        d["tools"]["artifactSpillThreshold"] <= 16, d["task"]["maxConcurrency"] >= 1,
        d["providers"]["streamFirstEventTimeoutSeconds"] >= 600,
        all(":" in v for v in d["modelRoles"].values()),   # every role names an effort
        # no enabledModels: it narrows omp's model scope for every session, and
        # omp must not be limited to club models (maintainer, 2026-09-27). The
        # startup risk it covered is documented instead ("Start the slug before omp").
        "enabledModels" not in d,
        # one model per role: an ordered list (`a, b`) does not prefer its first
        # entry at startup — omp started on the OpenRouter entry with the club
        # model served, cold and warm discovery cache alike
        all("," not in v for v in d["modelRoles"].values())]
sys.exit(0 if all(need) else 1)
PY

# The expected render, written down on purpose: one row per ROUTE ID, with the ladder and
# the default that route's own engines give it. Check 8 derives the NAME SET from the
# composes independently (a YAML walk of command/entrypoint, not the generator's regex
# scan); this table pins what each name must RENDER. A new alias in the catalog fails
# check 8 first — add it here when you add one. The third field is the CLIENT family (the
# MODEL_FAMILIES entry) that supplies maxTokens and the compat pins: those ARE keyed by
# model, unlike the ladder. ("family" in effort_families.STRATA_FAMILY_NAMES is a different
# thing — Strata's own weights family, which names a served id.)
cat > "$T/omp_expected.py" <<'PY'
QWEN = ["low", "medium", "xhigh"]
WIDE = ["low", "medium", "xhigh", "high", "max", "minimal"]
STRATA = ["low", "medium", "xhigh", "high", "max"]
PER_ID = {
    # qwen3.8-27b: 42 routes over 6 engines; the aliases are single-engine routes, so
    # each carries what its own engine accepts and what its own compose defaults to.
    "qwen3.8-27b": (QWEN, "low", "qwen38"),
    "qwen3.8-27b-fp8": (WIDE, "low", "qwen38"),               # vLLM only
    # llama-cpp-prism: the profile records only the evidenced `unknown_name: xhigh` fact,
    # no `low` refusal, so the ladder keeps low — while docs/engines/LLAMA_CPP_PRISM.md
    # reports upstream treats low as xhigh. That evidence question belongs to the engine
    # profile (phase 1/2); this row pins what the EMIT says, and test-pi-setup /
    # test-dsh-setup name the same aliases as a KNOWN GAP for their own hand-written map.
    "qwen3.8-27b-prism-ternary": (QWEN, "medium", "qwen38"),
    "qwen3.8-27b-prism-ternary-mtp": (QWEN, "medium", "qwen38"),
    "qwen3.8-27b-swift15": (QWEN, "medium", "qwen38"),        # llama.cpp
    "thinkingcap38-27b": (WIDE, "low", "qwen38"),
    "thinkingcap38-27b-fp8": (WIDE, "low", "qwen38"),
    # qwen3.8-flash-next: the shared id is served by engines that refuse high/max and
    # default low; Strata's and bucko's own ids keep high/max and their xhigh default,
    # which is the #1951 per-id decision this table exists to hold.
    "qwen3.8-flash-next": (QWEN, "low", "flashnext"),
    "qwen3.8-flash-next-exl3-3.05bpw": (QWEN, "xhigh", "flashnext"),   # ExLlamaV3
    "qwen3.8-flash-next-exl3-4.05bpw": (QWEN, "xhigh", "flashnext"),
    "qwen3.8-flash-next-iq3_s": (STRATA, "xhigh", "flashnext"),        # Strata
    "qwen3.8-flash-next-unsloth-ud-iq3_xxs": (STRATA, "xhigh", "flashnext"),
    "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31": (STRATA, "xhigh", "flashnext"),
    "qwen3.8-flash-next-ple": (QWEN, "xhigh", "flashnext"),            # bucko-vllm
    "qwen3.8-flash-next-swift15": (QWEN, "xhigh", "flashnext"),
    "swift-1.5-iq3_s": (STRATA, "xhigh", "flashnext"),                 # Strata, swift
    "glm-5.3-flash": (["low", "high", "max"], "max", "glm"),
    # hy4-flash: one thinking level (Tencent's card: high or no_think); every other name
    # folds to high on Maya, the only engine serving the id, so the fold sources are listed.
    "hy4-flash": (["high", "low", "max", "medium", "xhigh"], "high", "hy4"),
    "hy4.1-flash": (["high", "low", "max", "medium", "xhigh"], "high", "hy4"),   # the same server and fold
    # Hy4.1-Flash on Strata (strata/hy41-flash-iq2ch-single, 🐣, 2026-12-26): Strata names the route after the build,
    # and its dialect folds minimal onto high too.
    "hy4-flash-iq2_ch": (["high", "low", "max", "medium", "minimal", "xhigh"], "high", "hy4"),
    # inkling-2-mini: the probed ladder plus max, which every route (vLLM and strata-maya, the same template) folds onto xhigh;
    # the default is the composes' REASONING_EFFORT high, the template's own.
    "inkling-2-mini": (["minimal", "low", "medium", "high", "xhigh", "max"], "high", "inkling"),
    # inkling-2-mini-sq-20: Strata's own id for its SQ-20 build. The emit renders the model's ladder and the
    # template's default, but Strata's Inkling dialect serves every name as none (engines/strata.yml
    # by_model evidence): the names reach the server and change nothing there.
    "inkling-2-mini-sq-20": (["minimal", "low", "medium", "high", "xhigh"], "low", "inkling"),
    # qwen4-35b-a3b: mainline llama.cpp (🧪 experimental, booted 2026-12-04 on pin v1.1.1) and
    # QEngine 1.7.0 (qengine/qwen4-35b-a3b-single / -dual, 🐣, 2026-12-05). The ladder is the model
    # profile's evidenced levels; the default is high on both: llama.cpp's engine pair
    # `by_model.default_when_unset` (that compose carries no effort knob by design) and the QEngine
    # composes' REASONING_EFFORT; `off` is an engine spelling, not a rung. vLLM
    # (vllm/qwen4-35b-a3b-single-fast, engine vllm-stable since 2026-12-28) serves the same id with REASONING_EFFORT high.
    "qwen4-35b-a3b": (["low", "high", "xhigh"], "high", "llamacpp"),
    # thinkingcap-qwen4-35b-a3b: QEngine only (qengine/thinkingcap-qwen4-35b-a3b-*, 🐣, 2026-12-23): the model's
    # ladder plus the fold sources QEngine's Qwen4 path takes (medium -> high, minimal -> low, max -> xhigh; the engine
    # pair's `maps`), and the composes' REASONING_EFFORT high when a request names none.
    "thinkingcap-qwen4-35b-a3b": (["low", "high", "xhigh", "max", "medium", "minimal"], "high", "llamacpp"),
    # Strata's own ids for Qwen4 (strata/qwen4-35b-a3b-balanced-single, -ud-q4kxl-dual, 🐣, 2026-12-06): the model's
    # ladder plus the fold sources Strata's Qwen4 dialect takes (medium -> high, max -> xhigh, the engine pair's
    # `maps`), and the run config's high when a request names none (wire-probed on both).
    "qwen4-35b-a3b-balanced": (["low", "high", "xhigh", "max", "medium"], "high", "llamacpp"),
    "qwen4-35b-a3b-ud-q4_k_xl": (["low", "high", "xhigh", "max", "medium"], "high", "llamacpp"),
    # NemoChonk-Nano-95B-A7B on Strata's strata-nemochonk engine (strata/nemochonk-nano-95b-a7b-compact-dual,
    # 🐣, 2026-12-20): model card levels low / high / max, default high, with the fold sources Strata's
    # NemoChonk dialect takes that litellm names (minimal -> low, medium -> high, xhigh -> max; engines/strata.yml).
    "nemochonk-compact": (["low", "high", "max", "medium", "minimal", "xhigh"], "high", "nemochonk"),
    # The same engine and dialect on ISTA-DASLab's GSQ-RCO GGUF (strata/nemochonk-nano-95b-a7b-iq3s-{single,dual}, 🐣,
    # 2026-12-25): Strata names the route after the build.
    "nemochonk-gsq-rco-iq3_s": (["low", "high", "max", "medium", "minimal", "xhigh"], "high", "nemochonk"),
    # NemoChonk-Nano-95B-A7B on Project Maya's maya-nemochonk (strata-maya/nemochonk-nano-95b-a7b-*-maya-{s,m,l}, 🐣,
    # served under the model id): the same ladder and default; Maya's frontend.py takes every name (minimal -> low,
    # medium -> high, xhigh -> max; engines/strata-maya.yml), and has no off for this model. QEngine's Mistral 5
    # engine (qengine/nemochonk-nano-95b-a7b-{dual,multi3}, 🐣, 2026-12-21) serves the same id with the same ladder and
    # folds (server/formats/mistral.py ALIASES; engines/qengine.yml by_model), and no off either.
    "nemochonk-nano-95b-a7b": (["low", "high", "max", "medium", "minimal", "xhigh"], "high", "nemochonk"),
    # Meta Muse-Glimmer 1.5 30B on Strata's strata-glimmer engine (strata/muse-glimmer-1.5-30b-iq3s-single, 🐣,
    # 2026-12-22): the template's levels low / medium / high / xhigh, default xhigh, with the fold sources Strata's
    # Muse dialect takes that litellm names (max -> xhigh; minimal is thinking off from 0.2.49; engines/strata.yml).
    "glimmer-gsq-rco-iq3_s": (["low", "medium", "high", "xhigh", "max"], "xhigh", "glimmer"),
    # The same model on QEngine's Glimmer engine (qengine/muse-glimmer-1.5-30b-{single,dual,multi3}, 🐣, 2026-12-24),
    # served under the model id: the template's levels, the fold sources QEngine's server takes that litellm names
    # (minimal -> low, max -> xhigh; the engine pair's `maps`), and the composes' REASONING_EFFORT xhigh. No off.
    # llama.cpp (llamacpp/muse-glimmer-1.5-30b-dual-q8, 🐣, 2026-12-26) serves the same id with the same folds.
    "muse-glimmer-1.5-30b": (["low", "medium", "high", "xhigh", "max", "minimal"], "xhigh", "glimmer"),
}
# The client families, not the routes: which sit behind LiteLLM's Responses -> chat
# bridge (omp adds `summary: "auto"` to the reasoning object and the bridge forwards the
# whole {effort, summary} as reasoning_effort, which those engines reject), and which
# take the chat-completions thinking budget.
# 2026-12-04: "llamacpp" joins for Qwen4-35B-A3B — mainline llama.cpp ships no /v1/responses, so
# the same bridge would forward omp's whole {effort, summary} object as reasoning_effort. Same
# reason class as flashnext/glm; unprobed on this slug.
SUMMARY_FALSE = {"flashnext", "glm", "llamacpp", "nemochonk", "glimmer"}
BUDGET = {"qwen38", "flashnext"}

# Which engines' rows answer to each route id. The ladder and the default can stay equal
# while the SET behind them changes — that is exactly what the union rule did (Prism's rows
# counted under qwen3.8-27b, Strata's, bucko's and ExLlamaV3's under qwen3.8-flash-next),
# and one profile fact (a refusal) would then move a shared id no such engine serves. Row
# COUNTS are not pinned: a new slug on an existing engine is not a fact change.
PER_ID_ENGINES = {
    "qwen3.8-27b": {"llama-cpp-local", "qengine", "sglang-stable", "vllm-hyperqwen",
                    "vllm-stable"},
    "qwen3.8-27b-fp8": {"vllm-stable"},
    "qwen3.8-27b-prism-ternary": {"llama-cpp-prism"},
    "qwen3.8-27b-prism-ternary-mtp": {"llama-cpp-prism"},
    "qwen3.8-27b-swift15": {"llama-cpp-local"},
    "thinkingcap38-27b": {"sglang-stable", "vllm-stable"},
    "thinkingcap38-27b-fp8": {"vllm-stable"},
    "qwen3.8-flash-next": {"llamacpp-club3090-v1.6", "qengine", "vllm-stable"},
    "qwen3.8-flash-next-exl3-3.05bpw": {"exllamav3"},
    "qwen3.8-flash-next-exl3-4.05bpw": {"exllamav3"},
    "qwen3.8-flash-next-iq3_s": {"strata"},
    "qwen3.8-flash-next-unsloth-ud-iq3_xxs": {"strata"},
    "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31": {"strata"},
    "qwen3.8-flash-next-ple": {"bucko-vllm"},
    "qwen3.8-flash-next-swift15": {"bucko-vllm"},
    "swift-1.5-iq3_s": {"strata"},
    "glm-5.3-flash": {"llamacpp-club3090-v1.6", "strata-maya"},
    "hy4-flash": {"strata-maya"},
    "hy4.1-flash": {"strata-maya"},
    "hy4-flash-iq2_ch": {"strata"},
    "inkling-2-mini": {"qengine", "strata-maya", "vllm-stable"},
    "inkling-2-mini-sq-20": {"strata"},
    "qwen4-35b-a3b": {"llama-cpp-local", "qengine", "strata-maya", "vllm-stable"},
    "thinkingcap-qwen4-35b-a3b": {"qengine"},
    "qwen4-35b-a3b-balanced": {"strata"},
    "qwen4-35b-a3b-ud-q4_k_xl": {"strata"},
    "nemochonk-compact": {"strata"},
    "nemochonk-gsq-rco-iq3_s": {"strata"},
    "glimmer-gsq-rco-iq3_s": {"strata"},
    "muse-glimmer-1.5-30b": {"llama-cpp-local", "qengine"},
    "nemochonk-nano-95b-a7b": {"qengine", "strata-maya"},
}
# A QEngine server with a steering vector loaded gets a second route, <name>-steered: the
# same model on the same server, so the same ladder, default, cap and pins.
PER_ID.update({n + "-steered": PER_ID[n] for n, e in PER_ID_ENGINES.items() if "qengine" in e})

def group(name):
    return PER_ID[name][2]

def ladder(name):
    return PER_ID[name][:2]
PY

# 8. the override keys are EXACTLY the names the covered models' routes answer to. The
#    gateway names its routes from the engine's own /v1/models (litellm_sync.probe), NOT
#    from the registry, so every alias a compose boots under — --served-model-name,
#    --alias (one-line or YAML list), --served-name, SERVED_MODEL_NAME, Strata's
#    "<family>-<quant>" name, Project Maya's model_name — is a route that needs its own
#    override. A route without one reads as a non-reasoning model: omp sends no effort and
#    the engine runs its own slowest default (#1690). Derived here INDEPENDENTLY of the
#    generator: this walks the compose YAML and reads command/entrypoint tokens, where
#    effort_families scans the same files as text with regexes.
PRINTED="$T/omp-print.yml"
bash "$ROOT/scripts/omp-setup.sh" --print > "$PRINTED" || bad "omp-setup --print failed"
python3 - "$ROOT" "$PRINTED" <<'PY' || bad "omp-setup.sh modelOverrides keys must be exactly the names the covered models' routes serve"
import glob, os, re, sys, yaml
root, printed = sys.argv[1], sys.argv[2]
FLAGS = {"--served-model-name", "--served-name", "--alias", "--model-name"}
STRATA = {"qwen": "qwen3.8-flash-next", "swift": "swift-1.5",
          "unsloth": "qwen3.8-flash-next-unsloth", "inkling-2-mini": "inkling-2-mini",
          "qwen4-35b-a3b": "qwen4-35b-a3b", "nemochonk": "nemochonk", "glimmer": "glimmer", "hy4-flash": "hy4-flash"}
NAME = re.compile(r"[A-Za-z0-9][\w.\-]*")
def resolved(tok):
    m = re.fullmatch(r"\$\{\w+:-([^}]+)\}", tok)      # ${SERVED_NAME:-x} -> its default
    return m.group(1) if m else tok
def seq(v):
    if v is None:
        return []
    return v.split() if isinstance(v, str) else [str(x) for x in v]
def after_flags(tokens):
    out, i = set(), 0
    while i < len(tokens):
        if tokens[i] in FLAGS:
            i += 1
            while i < len(tokens) and not tokens[i].startswith("-"):
                n = resolved(tokens[i]).strip().strip("\"'")
                if NAME.fullmatch(n):
                    out.add(n)
                i += 1
            continue
        i += 1
    return out
served = set()
by_file = {}
for model_dir in ("qwen3.8-27b", "thinkingcap-qwen3.8-27b", "qwen3.8-flash-next",
                  "glm-5.3-flash", "hy4-flash", "hy4.1-flash", "inkling-2-mini", "qwen4-35b-a3b",
                  "thinkingcap-qwen4-35b-a3b", "nemochonk-nano-95b-a7b", "muse-glimmer-1.5-30b"):
    for f in sorted(glob.glob(os.path.join(root, "models", model_dir, "*", "compose",
                                           "*", "*", "*.yml"))):
        doc = yaml.safe_load(open(f, encoding="utf-8")) or {}
        services = doc.get("services") or {}
        got = set()
        for svc in services.values():
            got |= after_flags(seq(svc.get("entrypoint")) + seq(svc.get("command")))
            env = svc.get("environment") or {}
            items = (env.items() if isinstance(env, dict) else
                     [(str(e).split("=", 1)[0], str(e).split("=", 1)[-1]) for e in env])
            for k, v in items:
                if v is None or "SERVED" not in str(k).upper():
                    continue
                n = resolved(str(v)).strip().strip("\"'")
                if NAME.fullmatch(n):
                    got.add(n)
        engine = f.split("/compose/")[0].split("/")[-1]
        args = seq(next(iter(services.values()), {}).get("entrypoint"))
        if engine == "strata":
            at = next((j for j, a in enumerate(args) if a.endswith("strata-entrypoint.sh")),
                      None)
            fam = args[at + 1] if at is not None and len(args) > at + 1 else "qwen"
            quant = args[at + 2].lower() if at is not None and len(args) > at + 2 else None
            if quant is None:
                p = os.path.join(f.split("/compose/")[0], "launcher",
                                 "strata-entrypoint.sh")
                m = re.search(r'^SET="\$\{2:-([^}"]+)\}"',
                              open(p, encoding="utf-8").read(), re.M) if os.path.exists(p) \
                    else None
                quant = m.group(1).lower() if m else None
            if fam in STRATA and quant:
                got.add("%s-%s" % (STRATA[fam], quant))
        elif engine == "strata-maya":
            p = os.path.join(f.split("/compose/")[0], "launcher", "maya_prepare.py")
            m = re.search(r'"model_name":\s*"([^"]+)"',
                          open(p, encoding="utf-8").read()) if os.path.exists(p) else None
            if m:
                got.add(m.group(1))
        by_file[f] = got
        served |= got
        if engine == "qengine":
            served |= {n + "-steered" for n in got}
# A compose that declares NO name is served under the name the registry declares for it —
# the one place a route takes its name from the registry (HyperQwen today; the gateway's
# booting placeholder is the only other user, and the ready render renames it). The
# generator's rule is "the compose's names, or the registry name when it declares none",
# so the expected set here needs the same fallback.
COVERED = {"qwen3.8-27b", "thinkingcap-qwen3.8-27b", "qwen3.8-flash-next", "glm-5.3-flash",
           "hy4-flash", "hy4.1-flash", "inkling-2-mini", "qwen4-35b-a3b", "thinkingcap-qwen4-35b-a3b",
           "nemochonk-nano-95b-a7b", "muse-glimmer-1.5-30b"}
sys.path.insert(0, os.path.join(root, "scripts", "lib"))     # the registry reader only
from litellm_sync import registry_variants
for _v in registry_variants(root):
    if _v.get("model") not in COVERED or not _v.get("compose_path"):
        continue
    _cp = os.path.join(root, _v["compose_path"])
    if _cp in by_file and not by_file[_cp]:
        _sid = _v.get("served_name") or _v.get("model")
        if _sid:
            served.add(_sid)
            if _v.get("engine") == "qengine":    # its second route when a steering vector is loaded
                served.add(_sid + "-steered")
if not served:
    sys.exit("the compose scan found no served names — the scan itself is broken")
mo = yaml.safe_load(open(printed, encoding="utf-8"))["providers"]["club"]["modelOverrides"]
if set(mo) != served:
    print("  served but no override: %s\n  override nothing serves: %s"
          % (sorted(served - set(mo)), sorted(set(mo) - served)), file=sys.stderr)
    sys.exit(1)
PY


# 9. each route id's ladder and default are the ones the registry's per-variant effort
#    facts derive for THAT ROUTE, not written down: the rungs every route serving the id
#    accepts (its engines' levels minus any rung one refuses, plus the fold sources only
#    when every route folds the same src->dst), and the LOWEST of those routes' compose
#    defaults (an empty REASONING_EFFORT falling back to that engine's pair default).
#    This is the per-id rule #1951 settled, and the shape guard: a family that lumps two
#    routes together shows up here as a wrong ladder or a wrong default, not as a passing
#    "alias == canonical" assertion. This is the rendering test the #1949 drift tripwire
#    becomes.
PYTHONPATH="$T:$ROOT/scripts/lib" python3 - "$ROOT" "$PRINTED" <<'PY' || bad "omp-setup.sh overrides: a route's ladder, engine set or default drifted from the registry (see above)"
import sys, yaml
from omp_expected import PER_ID, PER_ID_ENGINES
from litellm_sync import registry_variants
from effort_families import route_names
root, printed = sys.argv[1], sys.argv[2]
# Which engines answer to each route, from the registry rows through the SAME route_names
# the generator uses. The independent guard for the NAME set is check 8's own YAML walk;
# this one pins the SET behind a name, which is the column that moved while every ladder
# and default stayed equal.
engines = {}
for _v in registry_variants(root):
    for _n in route_names(root, _v)[0]:
        engines.setdefault(_n, set()).add(_v.get("engine"))
mo = yaml.safe_load(open(printed, encoding="utf-8"))["providers"]["club"]["modelOverrides"]
bad = []
for name in sorted(set(PER_ID) | set(mo)):
    if name not in PER_ID:
        bad.append("%s: rendered but not in the expected per-id table" % name)
        continue
    if name not in mo:
        bad.append("%s: expected from the table but not rendered" % name)
        continue
    exp_ladder, exp_default = PER_ID[name][:2]
    v = mo[name]
    t = v.get("thinking") or {}
    if t.get("efforts") != exp_ladder:
        bad.append("%s: ladder %r != %r" % (name, t.get("efforts"), exp_ladder))
    if t.get("defaultLevel") != exp_default:
        bad.append("%s: default %r != %r" % (name, t.get("defaultLevel"), exp_default))
    if v.get("maxTokens") != 32768:
        bad.append("%s: maxTokens %r != 32768" % (name, v.get("maxTokens")))
    exp_engines = PER_ID_ENGINES.get(name)
    if exp_engines is not None and engines.get(name) != exp_engines:
        bad.append("%s: served by %s, expected %s — the ladder can stay equal while the "
                   "engines behind it change, and one refusal fact would then move this id "
                   "for engines that never serve it"
                   % (name, sorted(engines.get(name) or []), sorted(exp_engines)))
if bad:
    print("  " + "\n  ".join(bad), file=sys.stderr); sys.exit(1)
PY


# 10. the compat pins ride the right client family — keyed by MODEL, so the aliases of a
#     model carry its pins too: supportsReasoningSummary: false on Flash-Next and GLM
#     (omp adds `summary: "auto"` to the Responses reasoning object, and LiteLLM's
#     Responses -> chat-completions bridge — tabbyAPI, Project Maya — would otherwise
#     forward the whole {effort, summary} object as reasoning_effort, which both reject),
#     and the 8192 thinking budget on the Qwen line (vLLM enforces it on the THINKING
#     field, not the reply; SGLang ignores it).
PYTHONPATH="$T" python3 - "$PRINTED" <<'PY' || bad "omp-setup.sh overrides: wrong compat pins (see above)"
import sys, yaml
from omp_expected import BUDGET, PER_ID, SUMMARY_FALSE, group
mo = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["providers"]["club"]["modelOverrides"]
bad = []
for mid, v in sorted(mo.items()):
    c = v.get("compat") or {}
    g = group(mid) if mid in PER_ID else "?"
    if g in SUMMARY_FALSE:
        if c.get("supportsReasoningSummary") is not False:
            bad.append("%s: must set supportsReasoningSummary: false" % mid)
    elif "supportsReasoningSummary" in c:
        bad.append("%s: the Qwen line keeps its measured shape (no summary pin)" % mid)
    if g in BUDGET:
        if c.get("extraBody", {}).get("thinking_token_budget") != 8192:
            bad.append("%s: must pin the 8192 thinking budget" % mid)
    elif "extraBody" in c:
        bad.append("%s: no thinking budget on this family" % mid)
if bad:
    print("  " + "\n  ".join(bad), file=sys.stderr); sys.exit(1)
PY


# 7. the config.yml block the doc tells readers to paste == the overlay we ship
python3 - "$ROOT/docs/CODING_AGENTS.md" "$ROOT/services/omp/omp-club.yml" <<'PY' || bad "docs/CODING_AGENTS.md's config.yml block and services/omp/omp-club.yml have drifted apart"
import io, re, sys, yaml
doc = io.open(sys.argv[1], encoding="utf-8").read()
sec = doc.split("### Settings for `~/.omp/agent/config.yml`", 1)[1]
block = yaml.safe_load(re.search(r"```yaml\n(.*?)```", sec, re.S).group(1))
overlay = yaml.safe_load(io.open(sys.argv[2], encoding="utf-8"))
if block != overlay:
    for k in sorted(set(block) | set(overlay)):
        if block.get(k) != overlay.get(k):
            print(f"  {k}: doc={block.get(k)!r} overlay={overlay.get(k)!r}", file=sys.stderr)
    sys.exit(1)
PY

# 8. --auto-switching: installs the extension AND writes its club-live.json
#    settings beside it — and never touches config.yml, which stays the user's.
#    The settings file must carry the gateway (minus /v1), a key, the rendered
#    view path, and families that MATCH the modelOverrides written into
#    models.yml: one source, two renderings; this is the drift tripwire.
export PI_CODING_AGENT_DIR="$T/agent-auto"
bash "$ROOT/scripts/omp-setup.sh" --auto-switching --gateway http://127.0.0.1:4100/v1 >/dev/null \
  || bad "--auto-switching run failed"
[ -f "$PI_CODING_AGENT_DIR/extensions/club-live.ts" ] \
  || bad "--auto-switching must install the club-live extension into the agent dir"
[ -f "$PI_CODING_AGENT_DIR/extensions/club-live.json" ] \
  || bad "--auto-switching must write the club-live settings file"
[ ! -e "$PI_CODING_AGENT_DIR/config.yml" ] \
  || bad "--auto-switching wrote config.yml — the roles stay the user's"
[[ "$(stat -c '%a' "$PI_CODING_AGENT_DIR/extensions/club-live.json")" == "600" ]] \
  || bad "club-live.json holds the gateway key and must be mode 600"
# Capture, then grep: `... | grep -q` under pipefail failed whenever omp was not on PATH, because
# omp-setup.sh then echoes an install hint after the matched line and takes the SIGPIPE.
auto_out="$(bash "$ROOT/scripts/omp-setup.sh" --auto-switching --gateway http://127.0.0.1:4100/v1 2>&1)" \
  || bad "--auto-switching (second run) failed: $auto_out"
command grep -qF 'club-live/live:medium' <<<"$auto_out" || bad "--auto-switching must print the modelRoles block to paste"
python3 - "$PI_CODING_AGENT_DIR/extensions/club-live.json" "$PI_CODING_AGENT_DIR/models.yml" <<'PY' || bad "--auto-switching settings drifted from models.yml or are malformed"
import io, json, subprocess, sys, yaml
j = json.load(io.open(sys.argv[1], encoding="utf-8"))
ov = yaml.safe_load(io.open(sys.argv[2], encoding="utf-8"))["providers"]["club"]["modelOverrides"]
if j["gateway"] != "http://127.0.0.1:4100":
    print(f"  gateway {j['gateway']!r} != the --gateway arg minus /v1", file=sys.stderr); sys.exit(1)
if not j["key"]:
    print("  settings file carries no gateway key", file=sys.stderr); sys.exit(1)
if not j["renderedCfg"].endswith("config.runtime.yaml"):
    print(f"  renderedCfg {j['renderedCfg']!r} is not the rendered view", file=sys.stderr); sys.exit(1)
src = j.get("source") or {}
if not (src.get("repo") and src.get("files") and src.get("hash")):
    print("  settings file carries no staleness stamp (source)", file=sys.stderr); sys.exit(1)
import hashlib, os
_h = hashlib.sha256()
for _rel in sorted(src["files"]):
    _h.update(_rel.encode("utf-8") + b"\x00")
    with open(os.path.join(src["repo"], *_rel.split("/")), "rb") as _fh:
        _h.update(_fh.read())
    _h.update(b"\n")
if _h.hexdigest() != src["hash"]:
    print(f"  staleness stamp {src['hash'][:8]} != the inputs it names ({_h.hexdigest()[:8]})", file=sys.stderr); sys.exit(1)
if not any(_rel.startswith("scripts/lib/profiles/models/") for _rel in src["files"]):
    print("  stamp file list carries no model profiles", file=sys.stderr); sys.exit(1)
# What the list must COVER, not just that it re-hashes: the generator and the
# readers it shells out to, the extension the install copies, and every compose
# the registry points a slug at — a compose's REASONING_EFFORT and its served
# names decide the families, so a stamp without them would stay silent through
# the exact pull the check exists for.
_need = {"scripts/omp-setup.sh", "scripts/lib/effort_families.py",
         "scripts/lib/registry-emit.sh", "scripts/lib/litellm_sync.py",
         "scripts/lib/profiles/compose_registry.py", "scripts/lib/profiles/registry.yaml",
         "services/omp/extensions/club-live.ts"}
_absent = sorted(_need - set(src["files"]))
if _absent:
    print(f"  stamp list omits its own inputs: {_absent}", file=sys.stderr); sys.exit(1)
_emit = subprocess.run(["bash", os.path.join(src["repo"], "scripts", "lib", "registry-emit.sh"),
                        "--json"], capture_output=True, text=True, encoding="utf-8")
_cps = {v["compose_path"] for v in json.loads(_emit.stdout or "{}").get("variants", [])
        if v.get("compose_path")}
if not _cps:
    print("  registry-emit produced no variants to check the stamp against", file=sys.stderr); sys.exit(1)
_uncovered = sorted(_cps - set(src["files"]))
if _uncovered:
    print(f"  stamp covers no compose for {_uncovered[:3]}", file=sys.stderr); sys.exit(1)
seen = set()
for fam in j["families"]:
    ladder, cap = fam["ladder"], fam["maxTokens"]
    # The live-alias clamp intersects the route advertisement against `rungs`, so every
    # family the installer writes must carry it, as a subset of the nameable ladder.
    if not ladder.get("rungs") or set(ladder["rungs"]) - set(ladder["efforts"]):
        print(f"  {mid}: settings family carries no usable rungs: {ladder}", file=sys.stderr); sys.exit(1)
    for mid in fam["ids"]:
        seen.add(mid)
        if mid not in ov:
            print(f"  {mid}: in the settings families but not in models.yml", file=sys.stderr); sys.exit(1)
        o, t = ov[mid], ov[mid]["thinking"]
        if t["efforts"] != ladder["efforts"] or t["defaultLevel"] != ladder["defaultLevel"]:
            print(f"  {mid}: ladder {t} != settings {ladder}", file=sys.stderr); sys.exit(1)
        if o["maxTokens"] != cap:
            print(f"  {mid}: maxTokens {o['maxTokens']} != settings {cap}", file=sys.stderr); sys.exit(1)
        for k, want in fam["compat"].items():
            if o["compat"].get(k) != want:
                print(f"  {mid}: compat {k}={o['compat'].get(k)!r} != settings {want!r}", file=sys.stderr); sys.exit(1)
if set(ov) - seen:
    print(f"  models.yml overrides with no settings family: {sorted(set(ov) - seen)}", file=sys.stderr); sys.exit(1)
PY
bash "$ROOT/scripts/omp-setup.sh" --auto-switching >/dev/null || bad "--auto-switching re-run failed"
[ "$(grep -c 'club-3090 local models' "$PI_CODING_AGENT_DIR/models.yml")" = 2 ] \
  || bad "--auto-switching re-run must keep exactly one marked provider block"
python3 -c "import io, json, sys; json.load(io.open(sys.argv[1], encoding='utf-8'))" \
  "$PI_CODING_AGENT_DIR/extensions/club-live.json" \
  || bad "club-live.json must stay valid JSON across re-runs"

# 9. --auto-switching with the gateway on ANOTHER machine stops before writing
#    anything: the alias reads the rendered config from this machine's disk, so
#    it could only follow a stale local file or this machine's own gateway.
#    192.0.2.1 is TEST-NET-1 (RFC 5737): never an address of this machine, and a
#    literal, so no DNS. Positive control: this machine's own LAN address (not
#    loopback) is allowed, so the check isn't a loopback-only rule.
export PI_CODING_AGENT_DIR="$T/agent-remote"
if out="$(bash "$ROOT/scripts/omp-setup.sh" --auto-switching --gateway http://192.0.2.1:4000/v1 2>&1)"; then
  bad "--auto-switching must refuse a gateway on another machine"
fi
command grep -q 'not on this machine' <<<"$out" \
  || bad "--auto-switching must say why it refused a gateway on another machine"
[ ! -e "$PI_CODING_AGENT_DIR/models.yml" ] && [ ! -e "$PI_CODING_AGENT_DIR/extensions" ] \
  || bad "--auto-switching with a gateway on another machine must write nothing"
lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [[ -n "$lan_ip" && "$lan_ip" != 127.* ]]; then
  export PI_CODING_AGENT_DIR="$T/agent-lan"
  bash "$ROOT/scripts/omp-setup.sh" --auto-switching --gateway "http://$lan_ip:4000/v1" >/dev/null 2>&1 \
    || bad "--auto-switching must accept this machine's own LAN address ($lan_ip)"
  [ -f "$PI_CODING_AGENT_DIR/extensions/club-live.json" ] \
    || bad "--auto-switching with this machine's LAN address must write club-live.json"
else
  echo "  (no LAN address on this machine: the LAN-address control is skipped)"
fi

# 10. No litellm container on this machine (a docker stub that finds none): the
#     run still installs, falls back to this checkout's rendered view, and WARNS
#     that the alias only follows a gateway whose container runs here (a loopback
#     tunnel to another machine passes check 9). Hermetic: the stub, not the rig.
export PI_CODING_AGENT_DIR="$T/agent-nocontainer"
mkdir -p "$T/stub"
printf '#!/usr/bin/env bash\nexit 1\n' > "$T/stub/docker"; chmod +x "$T/stub/docker"
out="$(PATH="$T/stub:$PATH" bash "$ROOT/scripts/omp-setup.sh" --auto-switching 2>&1)" \
  || bad "--auto-switching must still install when no litellm container runs here"
command grep -q 'no litellm container runs on this machine' <<<"$out" \
  || bad "--auto-switching must warn when no litellm container runs here"
python3 - "$PI_CODING_AGENT_DIR/extensions/club-live.json" "$ROOT/services/litellm/config.runtime.yaml" <<'PY' \
  || bad "without a litellm container, renderedCfg must be this checkout's rendered view"
import io, json, sys
sys.exit(0 if json.load(io.open(sys.argv[1], encoding="utf-8"))["renderedCfg"] == sys.argv[2] else 1)
PY


# 11. the generator's edge shapes, on synthetic registry rows. The live catalog reaches
#     none of these today — each is a state a future profile, a new served name, or a
#     hand-edited MODEL_FAMILIES entry CAN reach, and the render must never emit a value
#     omp would put on the wire. (a) a name whose routes reach no nameable default gets
#     NO family plus a warning naming the profile to fix: a rendered None would go out as
#     the effort name "None", and an omitted defaultLevel makes omp fall back to the
#     ladder TOP, a silent xhigh — so the honest answer is no override at all. (b) a
#     served name claimed by two models is refused, never resolved by row order. (c) the
#     block shapes the emit legitimately produces for an unprofiled pair skip instead of
#     crashing the setup.
python3 - "$ROOT" "$T" <<'PY' || bad "effort_families edge shapes (see above)"
import contextlib, io, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "lib"))
from effort_families import compute_families

MF = [{"models": ["m"], "maxTokens": 1024,
       "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True}}]

def gen(*rows):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        fams = compute_families(list(rows), MF)
    return fams, err.getvalue()

def row(**eff):
    return {"model": "m", "served_name": "x", "effort": eff}

# (a) the only default is no rung and no fold reaches it -> no family, with a Fix: hint
fams, err = gen(row(levels=["low", "medium"], compose_default="xhigh"))
if fams:
    print("  a name with no nameable default must generate no family, got:", fams)
    sys.exit(1)
if "no route serving this name" not in err or "Fix:" not in err:
    print("  the skip must warn and name the fix, got:", err)
    sys.exit(1)
# a fold source that DOES reach it keeps the family, rendered as the SOURCE
fams, _ = gen(row(levels=["low", "medium"], compose_default="xhigh", maps={"high": "xhigh"}))
if [f["ladder"]["defaultLevel"] for f in fams] != ["high"]:
    print("  a fold-target default must render as the source that reaches it:", fams)
    sys.exit(1)

# (b) two models under one served name -> refuse, never rows[0]
try:
    compute_families([{"model": "m", "served_name": "x",
                       "effort": {"levels": ["low"], "compose_default": "low"}},
                      {"model": "other", "served_name": "x",
                       "effort": {"levels": ["low", "high"], "compose_default": "low"}}], MF)
except ValueError as e:
    if "one route name must map" not in str(e):
        print("  the refusal must name the fix, got:", e)
        sys.exit(1)
else:
    print("  a served name claimed by two models must raise, not pick rows[0]")
    sys.exit(1)
# the same refusal when rows[0] is the UNCOVERED model: the check must not sit behind
# the coverage skip, or the guard depends on registry row order
try:
    compute_families([{"model": "other", "served_name": "x",
                       "effort": {"levels": ["low"], "compose_default": "low"}},
                      {"model": "m", "served_name": "x",
                       "effort": {"levels": ["low"], "compose_default": "low"}}], MF)
except ValueError as e:
    if "one route name must map" not in str(e):
        print("  the reversed-order refusal must name the fix, got:", e)
        sys.exit(1)
else:
    print("  a collision whose first row is an uncovered model must still raise")
    sys.exit(1)

# (c) the shapes the emit really produces for an unprofiled pair: skip, never crash
for label, v in (("no effort key at all", {"model": "m", "served_name": "x"}),
                 ("budget-only block", row()),
                 ("levels null with a compose default",
                  row(levels=None, compose_default="low"))):
    fams, _ = gen(v)
    if fams:
        print(f"  {label}: must generate no family, got:", fams)
        sys.exit(1)
# a maps that is not a dict is not a fold table: the base ladder survives, the fold does not
fams, _ = gen(row(levels=["low"], maps="high:xhigh", compose_default="low"))
if [f["ladder"] for f in fams] != [{"efforts": ["low"], "rungs": ["low"], "defaultLevel": "low"}]:
    print("  a non-dict maps must be ignored, not crash or invent a fold:", fams)
    sys.exit(1)
# (d) the rules the live catalog's fold tables exercise, on synthetic rows: a refusal by
#     ANY route drops the rung for all; a route with no fold table means NO fold sources;
#     the default is the lowest of the routes' compose defaults; and two fold sources
#     reaching one target resolve deterministically (ladder order), not by set iteration.
fams, _ = gen(row(levels=["low", "medium"], compose_default="low"),
              row(levels=["low", "medium"], refuses=["medium"], compose_default="low"))
if [f["ladder"] for f in fams] != [{"efforts": ["low"], "rungs": ["low"], "defaultLevel": "low"}]:
    print("  a refusal by any route must drop the rung for all:", fams)
    sys.exit(1)
fams, _ = gen(row(levels=["low", "medium", "xhigh"], maps={"high": "xhigh"},
                  compose_default="low"),
              row(levels=["low", "medium", "xhigh"], compose_default="low"))
if [f["ladder"]["efforts"] for f in fams] != [["low", "medium", "xhigh"]]:
    print("  a route with no fold table means no fold sources:", fams)
    sys.exit(1)
# (d2) the fold sources belong to `efforts` ONLY. `rungs` is what the routes IMPLEMENT, and
#      it is the list the live alias clamps against: intersecting the route advertisement
#      with `efforts` admits a stale fold name and the route then folds it — the switch
#      window #1951 phase 4 exists to close, and the exact shape #2109 round 1 caught.
fams, _ = gen(row(levels=["low", "medium"], maps={"high": "xhigh", "max": "xhigh"},
                  compose_default="low"),
              row(levels=["low", "medium"], maps={"high": "xhigh", "max": "xhigh"},
                  compose_default="low"))
if [f["ladder"] for f in fams] != [{"efforts": ["low", "medium", "high", "max"],
                                    "rungs": ["low", "medium"], "defaultLevel": "low"}]:
    print("  fold sources must ride in `efforts`, never in `rungs`:", fams)
    sys.exit(1)
fams, _ = gen(row(levels=["low", "high"], compose_default="high"),
              row(levels=["low", "high"], compose_default="low"))
if [f["ladder"]["defaultLevel"] for f in fams] != ["low"]:
    print("  the default must be the lowest of the routes' compose defaults:", fams)
    sys.exit(1)
# two fold sources reach one target: the earliest in ladder order wins, in every process
import subprocess
snippet = ("import sys; sys.path.insert(0, %r);"
           "from effort_families import compute_families;"
           "MF = [{'models': ['m'], 'maxTokens': 1024,"
           " 'compat': {'supportsReasoningEffort': True,"
           "            'qwenTemplateReasoningEffort': True}}];"
           "case = [{'model': 'm', 'served_name': 'x', 'effort':"
           " {'levels': ['low', 'high'], 'refuses': ['xhigh'],"
           "  'maps': {'high': 'xhigh', 'max': 'xhigh'},"
           "  'compose_default': 'xhigh'}}];"
           "print(compute_families(case, MF)[0]['ladder']['defaultLevel'])"
           % os.path.join(sys.argv[1], "scripts", "lib"))
seen = set()
for seed in ("0", "1", "2", "3"):
    r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONHASHSEED=seed))
    seen.add(r.stdout.strip())
if seen != {"high"}:
    print("  two fold sources to one target must resolve deterministically to the "
          "earliest ladder source (high), got:", sorted(seen))
    sys.exit(1)
# (h) a route whose default is a fold SOURCE its own family does not carry still counts,
#     resolved through that route's own fold table: the route RUNS the target, so the
#     family must not round up past it. And a fold source the ladder DOES carry is sent as
#     the compose wrote it — rewriting it through maps would move the default UP.
fams, _ = gen(row(levels=["low", "medium", "xhigh"], maps={"minimal": "low"},
                  compose_default="minimal"),
              row(levels=["low", "medium", "xhigh"], compose_default="xhigh"))
if [f["ladder"]["defaultLevel"] for f in fams] != ["low"]:
    print("  a fold-source default must resolve through that route's own maps (the route "
          "runs low), not round up to the other route's xhigh:", fams)
    sys.exit(1)
fams, _ = gen(row(levels=["low", "high", "xhigh"], maps={"high": "xhigh"},
                  compose_default="high"))
if [f["ladder"]["defaultLevel"] for f in fams] != ["high"]:
    print("  a fold source the ladder carries is sent as the compose wrote it:", fams)
    sys.exit(1)
# (e) a MODEL_FAMILIES entry the renderer would index into a crash or a silent drop is
#     refused with the entry and the field named
from effort_families import validate_model_families
good = {"models": ["m"], "maxTokens": 1024,
        "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True}}
for label, bad_fam in (
        ("missing compat key", {"models": ["m"], "maxTokens": 1024, "compat": {}}),
        ("maxTokens not an int", {"models": ["m"], "maxTokens": "1024",
                                  "compat": {"supportsReasoningEffort": True,
                                             "qwenTemplateReasoningEffort": True}}),
        ("compat not a dict", {"models": ["m"], "maxTokens": 1024, "compat": []}),
        ("extraBody budget not an int",
         {"models": ["m"], "maxTokens": 1024,
          "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                     "extraBody": {"thinking_token_budget": "8192"}}}),
        ("models not a list", {"models": "m", "maxTokens": 1024,
                               "compat": {"supportsReasoningEffort": True,
                                          "qwenTemplateReasoningEffort": True}})):
    try:
        validate_model_families([bad_fam])
    except ValueError:
        continue
    print(f"  {label}: validate_model_families must refuse it")
    sys.exit(1)
try:
    validate_model_families([good, dict(good)])
except ValueError:
    pass
else:
    print("  a model listed in two entries must be refused (the last one silently wins)")
    sys.exit(1)

# (f) an alias two models' composes both boot under is REFUSED: one route cannot carry two
#     overrides, and its ladder and compat would depend on which row was read first. A
#     route NO client family covers must not trip it — an unrelated catalog entry must not
#     break the render.
# (g) a row counts under the names its OWN compose boots under: the alias route gets its
#     own ladder and default, and the shared route is built only from the rows that answer
#     to it. The per-id rule #1951 settled, which grouping by the registry name breaks —
#     and the registry-name-AND-alias union breaks it the other way, letting an engine that
#     serves only its own alias move the shared id.
alias_root = os.path.join(sys.argv[2], "aliascase")
MF2 = [dict(MF[0], models=["ma"]), dict(MF[0], models=["mb"])]
Q = "models/%s/engine/compose/single/q/%s"
def write_compose(model, name, text):
    d = os.path.join(alias_root, "models", model, "engine", "compose", "single", "q")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
        fh.write(text)
def alias_list(*names):
    return "services:\n  s:\n    command:\n" + "".join(
        "      - '--alias'\n      - '%s'\n" % n for n in names)
def arow(model, compose, served=None, **eff):
    r = {"model": model,
         "effort": dict({"levels": ["low", "high"], "compose_default": "low"}, **eff),
         "compose_path": Q % (model, compose)}
    if served:
        r["served_name"] = served
    return r
def gen2(mf, *rows):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        fams = compute_families(list(rows), mf, root=alias_root)
    return fams, err.getvalue()

write_compose("ma", "shared.yml", alias_list("a-shared"))
write_compose("ma", "alias.yml", alias_list("a-only"))
fams, _ = gen2(MF2, arow("ma", "shared.yml", levels=["low"]),
               arow("ma", "alias.yml", levels=["low", "high"], compose_default="high"))
got = {f["name"]: (f["ids"], f["ladder"]) for f in fams}
if got.get("a-only") != (["a-only"], {"efforts": ["low", "high"], "rungs": ["low", "high"],
                                      "defaultLevel": "high"}):
    print("  an alias is its own family, with its own ladder and its own default:", got)
    sys.exit(1)
if got.get("a-shared") != (["a-shared"], {"efforts": ["low"], "rungs": ["low"],
                                          "defaultLevel": "low"}):
    print("  the shared route keeps the ladder of the rows that answer to it — the alias "
          "must not widen it or steal its default:", got)
    sys.exit(1)
if "ma" in got:
    print("  a compose that declares its own name is not a route for the registry name — "
          "nothing here answers to `ma`:", sorted(got))
    sys.exit(1)

# (g2) the refusal half, which is what the union actually broke. The catalog shape exactly:
#     the shared route is the registry served_name, one compose declares it, the other
#     declares ONLY its own alias — and under the union its row still counts under the
#     registry name. A Prism `refuses: [low]` then rounded the main qwen3.8-27b id up, and a
#     Strata `refuses: [xhigh]` took xhigh away from llama.cpp, QEngine and vLLM, which
#     never refuse it.
write_compose("ma", "main.yml", alias_list("ma"))
write_compose("ma", "ref.yml", alias_list("a-ref"))
fams, _ = gen2(MF2, arow("ma", "main.yml"), arow("ma", "ref.yml", refuses=["high"]))
got = {f["name"]: f["ladder"]["efforts"] for f in fams}
if got.get("ma") != ["low", "high"] or got.get("a-ref") != ["low"]:
    print("  a row whose compose declares only an alias must not drop a rung from the "
          "shared route:", got)
    sys.exit(1)

write_compose("ma", "c1.yml", alias_list("shared-name"))
write_compose("mb", "c2.yml", alias_list("shared-name"))
try:
    gen2(MF2, arow("ma", "c1.yml"), arow("mb", "c2.yml"))
except ValueError as e:
    if "served by 2 models" not in str(e):
        print("  the alias-collision refusal must name the fix, got:", e)
        sys.exit(1)
else:
    print("  an alias two models' composes both boot under must raise, not render twice")
    sys.exit(1)
write_compose("mc", "c3.yml", alias_list("shared2"))
write_compose("md", "c4.yml", alias_list("shared2"))
fams, _ = gen2(MF2, arow("mc", "c3.yml"), arow("md", "c4.yml"))
if fams:
    print("  a route no client family covers must generate nothing, got:", fams)
    sys.exit(1)

# (i) the one-line scan stops at the next flag and reads the `=` form. A value list that
#     ran past the next option turns "8080" into an alias — and two such composes in two
#     families would then collide and refuse the whole render.
write_compose("ma", "flags.yml",
              "services:\n  s:\n    command: llama-server --model /m.gguf --alias my-alias "
              "--port 8080 -c 262144 --jinja\n")
write_compose("mb", "eq.yml",
              "services:\n  s:\n    command: tabby --served-model-name=eq-alias "
              "--port 8080\n")
fams, _ = gen2(MF2, arow("ma", "flags.yml"), arow("mb", "eq.yml"))
if sorted(f["name"] for f in fams) != ["eq-alias", "my-alias"]:
    print("  the one-line form must stop at the next flag and read --flag=value:",
          sorted(f["name"] for f in fams))
    sys.exit(1)

# (j) a route that records no default of its own falls back to its MODEL's — but only when
#     its OWN ladder carries it. An off-ladder fallback is omp's silent xhigh, so that id
#     is skipped with the Fix: hint while its model's own route keeps rendering.
write_compose("ma", "nd.yml", alias_list("a-nd"))
fams, _ = gen2(MF2, arow("ma", "shared.yml"),
               arow("ma", "nd.yml", served="a-nd", compose_default=None))
if [f["ladder"]["defaultLevel"] for f in fams if f["name"] == "a-nd"] != ["low"]:
    print("  a route with no default of its own must fall back to its model's:", fams)
    sys.exit(1)
write_compose("ma", "nd2.yml", alias_list("a-nd2"))
fams, err = gen2(MF2, arow("ma", "shared.yml"),
                 arow("ma", "nd2.yml", served="a-nd2", refuses=["low"],
                      compose_default=None))
if sorted(f["name"] for f in fams) != ["a-shared"]:
    print("  a fallback the route's own ladder does not carry must skip that id, not the "
          "rest of its model:", sorted(f["name"] for f in fams))
    sys.exit(1)
if "no route serving this name" not in err or "Fix:" not in err:
    print("  the skipped fallback must warn and name the fix, got:", err)
    sys.exit(1)

# (k) an inline comment ends the one-line value list, and SERVED_MODEL_NAME is read in the
#     `KEY: value` and `KEY=value` forms as well as the `${…:-…}` one. A word absorbed from
#     a comment is a bogus route that can collide with another compose and refuse the whole
#     render; a missed env form is a route with no override (#1690).
write_compose("ma", "cmt.yml",
              "services:\n  s:\n    command: llama-server --alias cmt-alias # the alias\n")
fams, _ = gen2(MF2, arow("ma", "cmt.yml"))
if sorted(f["name"] for f in fams) != ["cmt-alias"]:
    print("  an inline comment must not become an alias:", sorted(f["name"] for f in fams))
    sys.exit(1)
write_compose("ma", "env1.yml", "services:\n  s:\n    environment:\n"
              "      - SERVED_MODEL_NAME=env-eq\n")
write_compose("ma", "env2.yml", "services:\n  s:\n    environment:\n"
              "      SERVED_MODEL_NAME: env-colon\n")
fams, _ = gen2(MF2, arow("ma", "env1.yml"), arow("ma", "env2.yml"))
if sorted(f["name"] for f in fams) != ["env-colon", "env-eq"]:
    print("  SERVED_MODEL_NAME must be read as `KEY: value` and `KEY=value` too:",
          sorted(f["name"] for f in fams))
    sys.exit(1)

# (l) a covered route whose engines declare no ladder at all is skipped WITH a warning.
#     omp-setup's completeness refusal tells the operator to read the warning above it and
#     names a default fix, so a silent skip here would send them looking for a problem that
#     is not theirs — the fix is the profile's effort block.
write_compose("ml", "nol.yml", alias_list("a-nol"))
fams, err = gen2([dict(MF[0], models=["ml"])],
                 {"model": "ml", "effort": {"compose_default": "low"},
                  "compose_path": Q % ("ml", "nol.yml")})
if fams:
    print("  a route with no ladder must generate nothing, got:", fams)
    sys.exit(1)
if "declares an effort ladder" not in err or "Fix:" not in err:
    print("  the no-ladder skip must warn and name the profile to fix, got:", err)
    sys.exit(1)
PY


# 12. an unreadable registry FAILS CLOSED. registry_variants() turns any failure into [],
#     and an empty family list would otherwise write a `club` provider with no
#     modelOverrides — every model then reads as non-reasoning, omp sends no effort, and
#     the engine runs its own slowest default: #1690, silently. A bare community VM with no
#     PyYAML is the real case; a PYTHONPATH shim reproduces it without uninstalling
#     anything from this rig.
mkdir -p "$T/noyaml"
printf 'raise ImportError("no PyYAML on this VM")\n' > "$T/noyaml/yaml.py"
if PYTHONPATH="$T/noyaml" bash "$ROOT/scripts/omp-setup.sh" --print > "$T/fc.out" 2> "$T/fc.err"; then
    bad "an empty registry must fail, not render a provider with no modelOverrides"
elif ! grep -q "registry-emit:" "$T/fc.err"; then
    bad "the empty-registry failure must carry the emit's own diagnostic, so the operator "
        "sees WHY (no PyYAML? a broken emit?) and not just that it failed"
    sed 's/^/  /' "$T/fc.err" >&2
fi


# 13. the new-model gate (docs/ADDING_MODELS.md, checklist step 7b): every live model with a
#     PROBED effort ladder (`levels:` in its model profile) has an omp family. Without one omp
#     reads it as a non-reasoning model and sends it no effort (#1690); Hy4-Flash sat like that
#     until #2121. A model still `status: unprobed` can't have a family yet (compute_families
#     renders nothing for it), so it's only listed. A positive control drops one covered model
#     and the check must name it: a check that can't see a gap would pass forever.
python3 - "$ROOT" <<'PY' || bad "a live model with a probed effort ladder has no omp family (MODEL_FAMILIES in scripts/omp-setup.sh)"
import glob, os, re, sys, yaml
root = sys.argv[1]
src = open(os.path.join(root, "scripts", "omp-setup.sh"), encoding="utf-8").read()
blk = src[src.index("MODEL_FAMILIES = ["):]
blk = blk[:blk.index("\n]\n")]
covered = set()
for m in re.finditer(r'"models":\s*\[([^\]]*)\]', blk):
    covered |= set(re.findall(r'"([^"]+)"', m.group(1)))
reg = os.path.join(root, "scripts", "lib", "profiles", "registry.yaml")
entries = (yaml.safe_load(open(reg, encoding="utf-8")) or {}).get("entries", {})
live = {v.get("model") for v in entries.values() if v.get("status") != "deprecated"}
probed, unprobed = set(), set()
for f in glob.glob(os.path.join(root, "scripts", "lib", "profiles", "models", "*.yml")):
    mid = os.path.basename(f)[:-len(".yml")]
    effort = (yaml.safe_load(open(f, encoding="utf-8")) or {}).get("effort") or {}
    if mid in live and effort.get("levels"):
        probed.add(mid)
    elif mid in live and effort.get("status") == "unprobed":
        unprobed.add(mid)
def missing(cov):
    return sorted(probed - cov)
pick = sorted(probed & covered)
if not pick or set(missing(covered - {pick[0]})) != set(missing(covered)) | {pick[0]}:
    print("  positive control failed: with %r dropped from the families, the check didn't name it"
          % (pick[0] if pick else None), file=sys.stderr)
    sys.exit(1)
gap = missing(covered)
if gap:
    print("  probed but no omp family: %s. Fix: add each to MODEL_FAMILIES in scripts/omp-setup.sh "
          "and its route ids to this test's per-id table (docs/ADDING_MODELS.md, step 7b)"
          % ", ".join(gap), file=sys.stderr)
    sys.exit(1)
left = sorted(unprobed - covered)
if left:
    print("  note: still unprobed, so omp sends them no effort: %s (docs/ADDING_MODELS.md, step 7b)"
          % ", ".join(left))
PY


[ "$fail" -eq 0 ] && echo "test-omp-setup: ok (print-only, create, append beside other providers, idempotent refresh, refuses a hand-written club, overlay, doc block == overlay, override keys == every route the composes serve, per-route ladders and defaults, compat pins by model, auto-switching installs extension + settings + staleness stamp and leaves config.yml alone, refuses a gateway on another machine, warns with no local litellm container, generator edge shapes: refusals, fold sources, lowest default, deterministic fold, MODEL_FAMILIES types, per-alias ladders, collisions, one-line scan, default fallback, empty registry fails closed)"
exit "$fail"
