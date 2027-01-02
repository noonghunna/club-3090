#!/usr/bin/env bash
# omp-setup.sh — point omp (oh-my-pi) at this rig's local models, through the
# LiteLLM gateway, with the settings a local GPU needs.
#
#   bash scripts/omp-setup.sh            # write/refresh the `club` provider, print the next steps
#   bash scripts/omp-setup.sh --print    # show the provider block, change nothing
#   bash scripts/omp-setup.sh --gateway http://gateway-host:4000/v1   # a gateway on another box
#   bash scripts/omp-setup.sh --auto-switching   # also install the live alias: the
#     club-live extension plus its club-live.json settings (see below); it needs
#     the gateway on this machine and stops otherwise
#
# WHAT IT WRITES — one marked block in ~/.omp/agent/models.yml (or
# $PI_CODING_AGENT_DIR/models.yml): a `club` provider on the LiteLLM gateway
# (:4000) with `discovery: litellm`. The gateway's route set is re-rendered from
# whatever is actually serving on every switch.sh (scripts/lib/litellm-sync.sh),
# and each route carries model_info, so omp sees the live model with its REAL
# context window and output cap — no hand-kept model list, no edit on a switch.
# Other providers in the file are never touched; the old file is backed up.
#
# WHAT IT DOES NOT WRITE — your config.yml. Runtime settings (effort per role,
# append-only context, compaction, artifact spill, subagent concurrency, stream
# timeouts) ship as an overlay, services/omp/omp-club.yml, that you load per run:
#     omp --config <repo>/services/omp/omp-club.yml
# so your own roles and settings stay as they are. docs/CODING_AGENTS.md explains
# every setting and which slug to serve for agent work.
# The one exception: --auto-switching installs the live alias — it copies the
# club-live extension into the agent dir and writes its settings beside it
# (extensions/club-live.json). config.yml stays yours: the flag PRINTS the
# modelRoles block to paste. Re-run it after a gateway-key rotate.
#
# THE KEY — the gateway's LITELLM_MASTER_KEY from your club-3090 settings
# (~/.config/club-3090/secrets.env; `bash scripts/gateway-key.sh rotate` makes one),
# else the public default every install shares. LITELLM_MASTER_KEY set in the shell
# wins (a gateway on another box). After a rotate, re-run this script.
set -euo pipefail
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

PRINT=0
AUTO=0
GATEWAY="http://127.0.0.1:4000/v1"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --print) PRINT=1; shift ;;
    --gateway) GATEWAY="${2:?--gateway needs a URL}"; shift 2 ;;
    --auto-switching) AUTO=1; shift ;;
    -h|--help) sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "omp-setup: unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
done

AGENT_DIR="${PI_CODING_AGENT_DIR:-$HOME/.omp/agent}"
MODELS_YML="$AGENT_DIR/models.yml"
# The key through the one settings loader (#1466, #1467) — never read out of the
# compose file, whose line is `${LITELLM_MASTER_KEY:-…}` now, not the key.
# shellcheck source=lib/club-config.sh
. "$ROOT_DIR/scripts/lib/club-config.sh"
KEY="$(club_config_get LITELLM_MASTER_KEY "$ROOT_DIR" || true)"
KEY="${KEY:-sk-litellm-master-key}"   # the compose's default, when nothing is stored

python3 - "$MODELS_YML" "$GATEWAY" "$KEY" "$PRINT" "$AUTO" "$AGENT_DIR/extensions" "$ROOT_DIR" <<'PY'
import datetime, hashlib, io, json, os, re, subprocess, sys

path, gateway, key, print_only = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
auto, ext_dir, root = sys.argv[5] == "1", sys.argv[6], sys.argv[7]

# The FAMILIES are generated from the registry's per-variant effort facts (the same
# source the gateway's model_info renders), not written down: load the generator and
# the registry reader before the block below that needs them.
sys.path.insert(0, os.path.join(root, "scripts", "lib"))
from effort_families import compute_families, route_names, validate_model_families
from steering import STEERED_SUFFIX
from litellm_sync import registry_variants

# --auto-switching needs the gateway on THIS machine. The club-live extension
# reads which model is serving from the gateway's rendered config on this
# machine's disk (mounted_runtime_path() below asks this machine's docker), so
# with --gateway pointing at another machine it would silently follow a stale or
# missing local file, or this machine's own gateway. An address of this machine
# is one a socket can bind to: loopback, and this machine's LAN address too.
def gateway_is_this_machine(url: str) -> bool:
    import socket, urllib.parse
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_DGRAM)
    except OSError:
        return False
    for fam, typ, proto, _, sa in infos:
        try:
            with socket.socket(fam, typ, proto) as s:
                s.bind((sa[0], 0) + tuple(sa[2:]))  # IPv6 keeps flowinfo + scope
            return True
        except OSError:
            continue
    return False

if auto and not print_only and not gateway_is_this_machine(gateway):
    sys.exit(f"[omp-setup] --auto-switching: the gateway at {gateway} is not on this machine. "
             "The live alias reads which model is serving from the gateway's rendered config on "
             "this machine's disk, so it can only follow a gateway running here. Run "
             "omp-setup.sh --auto-switching on the gateway's machine, or keep club/<id> roles. "
             "Nothing was written.")
BEGIN = "  # >>> club-3090 local models (generated by club-3090 scripts/omp-setup.sh; re-run to refresh) >>>"
END = "  # <<< club-3090 local models <<<"

# The per-model wire knowledge that has no home in the profiles: which models the
# `club` provider covers, and each model's reply cap and compat pins (the
# chat_template_kwargs form, the summary-bridge hazard, the thinking budget). The
# ladder and default are NOT written down here — compute_families derives them from
# the registry's per-variant effort facts, the same source the gateway's model_info
# renders, so the override and the routes it names cannot drift.
#
# One family per ROUTE ID — every name a route actually answers to. The gateway names its
# routes from the engine's own /v1/models, not from the registry (litellm_sync.probe), so a
# compose's --served-model-name / --alias (one-line or YAML list), --served-name,
# SERVED_MODEL_NAME, Strata's "<family>-<quant>" name and Project Maya's model_name are
# each a route of their own: a route with no override reads as a non-reasoning model, gets
# no effort, and runs the engine's own slowest default — #1690. And each route answers to a
# DIFFERENT set of engines, so each gets its own ladder and its own default: Strata's id
# accepts high/max and defaults to xhigh, while the shared qwen3.8-flash-next id is served
# by engines that refuse those rungs and default to low. That per-id split is the #1951
# decision; grouping by the registry name would hand every alias the shared id's ladder and
# default. Only maxTokens and the compat pins below are keyed by model.
MODEL_FAMILIES = [
    {"models": ["qwen3.8-27b", "thinkingcap-qwen3.8-27b"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "extraBody": {"thinking_token_budget": 8192}}},
    {"models": ["qwen3.8-flash-next"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "supportsReasoningSummary": False,
                "extraBody": {"thinking_token_budget": 8192}}},
    {"models": ["glm-5.3-flash"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "supportsReasoningSummary": False}},
    # Hy4-Flash on Project Maya (maya-hy4): no supportsReasoningSummary pin. GLM needs it
    # because its server 400s the whole `reasoning` object the Responses bridge forwards;
    # probed through the gateway 2026-11-20, Hy4's route answered effort high with
    # summary auto (171 chars of reasoning) and effort none with summary auto (0).
    # Hy4.1-Flash runs on the same engine and server, with the same one thinking level. On Strata
    # (strata/hy41-flash-iq2ch-single, 🐣) the route is hy4-flash-iq2_ch, with the same level.
    {"models": ["hy4-flash", "hy4.1-flash"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True}},
    # Inkling-2-Mini on vLLM: the template reads chat_template_kwargs.reasoning_effort (it ignores
    # enable_thinking, and none is 0.0, which still reasons). A vLLM route, so no Responses-bridge summary pin,
    # and no thinking budget (vLLM's thinking_token_budget is the Qwen line's; the effort ladder is the dial here).
    # NOT probed through the gateway yet: the route id and its effort were wire-probed on the engine only.
    {"models": ["inkling-2-mini"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True}},
    # Qwen4-35B-A3B on mainline llama.cpp (llamacpp/qwen4-35b-a3b-dual-udq4km, 🧪
    # experimental — unsloth UD-Q4_K_M, booted 2026-12-04) and on QEngine 1.7.0
    # (qengine/qwen4-35b-a3b-single / -dual, 🐣, 2026-12-05), whose server renders the same
    # template variable (it folds medium/minimal/max onto high/low/xhigh first; wire-probed:
    # engines/qengine.yml by_model evidence).
    # qwenTemplateReasoningEffort: TRUE on template evidence AND wire-probed — upstream's
    # models/templates/Qwen4-35B-A3B.jinja (llama.cpp release v1.1.1) reads `reasoning_effort` as a
    # template variable (xhigh|high|low|off, default('high'), anything else raises) alongside
    # `enable_thinking`, and a wire probe on the booted slug confirmed the kwargs form reaches
    # the template (top-level and chat_template_kwargs both).
    # supportsReasoningSummary: false is the conservative side of an unprobed claim: llama.cpp
    # ships no /v1/responses, so LiteLLM's Responses bridge would forward omp's whole
    # {effort, summary} object as reasoning_effort. No
    # thinking_token_budget: llama.cpp's budget is the server flag --reasoning-budget, one cap
    # for every level, not a wire field.
    # ThinkingCap-Qwen4-35B-A3B (qengine/thinkingcap-qwen4-35b-a3b-*, 🐣, 2026-12-23): the same template and server path.
    {"models": ["qwen4-35b-a3b", "thinkingcap-qwen4-35b-a3b"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "supportsReasoningSummary": False}},
    # NemoChonk-Nano-95B-A7B on Strata's strata-nemochonk engine (strata/nemochonk-nano-95b-a7b-{compact-dual,iq3s-single,iq3s-dual}):
    # its template reads chat_template_kwargs.reasoning_effort (low / high / max, none = thinking off), and
    # the 0.2.36 server's own dialect maps the same names. supportsReasoningSummary false is the conservative
    # side of an unprobed claim; no thinking_token_budget (the model has no Qwen budget hook).
    {"models": ["nemochonk-nano-95b-a7b"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "supportsReasoningSummary": False}},
    # Meta Muse-Glimmer 1.5 30B on Strata's strata-glimmer engine (strata/muse-glimmer-1.5-30b-iq3s-single): its
    # template reads reasoning_effort (low / medium / high / xhigh, default xhigh; no thinking off), and the 0.2.38
    # server's Muse dialect maps the same names (max -> xhigh; none / minimal -> low, off from 0.2.49). supportsReasoningSummary false
    # is the conservative side of an unprobed claim; no thinking_token_budget (the model has no Qwen budget hook).
    # QEngine's Glimmer engine (qengine/muse-glimmer-1.5-30b-{single,dual,multi3}, 🐣, 2026-12-24) serves the model id
    # itself, renders the same template and folds the same names (server/formats/glimmer.py; engines/qengine.yml).
    # llama.cpp (llamacpp/muse-glimmer-1.5-30b-dual-q8, 🐣, 2026-12-26) serves the same id; its template carries the folds
    # (engines/llama-cpp-local.yml by_model).
    {"models": ["muse-glimmer-1.5-30b"],
     "maxTokens": 32768,
     "compat": {"supportsReasoningEffort": True, "qwenTemplateReasoningEffort": True,
                "supportsReasoningSummary": False}},
]

# MODEL_FAMILIES is the one hand-maintained input left, and the renderer below INDEXES
# it: a family missing a key, or carrying a value of the wrong type, would die mid-render
# (a KeyError/TypeError with no hint which entry) or silently register a model with no
# thinking config (club-live.ts drops a family whose maxTokens is not a number). Name the
# entry and the field instead.
try:
    validate_model_families(MODEL_FAMILIES)
except ValueError as exc:
    raise SystemExit("omp-setup: " + str(exc))

# The single source for both the modelOverrides written into models.yml and the
# families list written into extensions/club-live.json (--auto-switching): one list,
# two renderings, so the alias and the `club` provider cannot drift.
#
# Fail CLOSED on an empty catalog. registry_variants() turns ANY failure — a bare
# community VM without PyYAML, a checkout whose registry-emit cannot run — into [], and an
# empty family list renders a provider with no modelOverrides: every model then reads as
# non-reasoning, omp sends no effort, and the engine runs its own slowest default. That is
# #1690 arriving silently, so refuse, and surface the emit's own diagnostic instead of
# guessing at the cause.
variants = registry_variants(root)
if not variants:
    why = ""
    try:
        p = subprocess.run(["bash", os.path.join(root, "scripts", "lib", "registry-emit.sh"),
                            "--json"], capture_output=True, text=True, encoding="utf-8",
                           timeout=60)
        why = (p.stderr or p.stdout or "").strip()[-300:]
    except Exception as exc:
        why = str(exc)
    raise SystemExit(
        "omp-setup: the registry produced no variants, so the club provider would carry no "
        "modelOverrides and every model would run at the server's default effort (the "
        "silent xhigh, #1690). Fix: run this from a club-3090 checkout whose python3 can "
        "import yaml (PyYAML); `bash scripts/lib/registry-emit.sh --json` says why."
        + ("\n  registry-emit: " + why if why else ""))

# Staleness stamp (the #1951 leftover docs/CODING_AGENTS.md flags): a hash over
# every input the install's content derives from, so the club-live extension can
# tell an installed settings file from a stale one and say so, instead of running
# old ladders in silence. The list is what this run actually reads: this generator,
# the extension it installs, the generator's own helpers (effort_families, plus the
# registry chain registry_variants shells out to — registry-emit.sh and
# compose_registry.py — and litellm_sync, which supplies the rows), the registry,
# every model/engine profile, EVERY COMPOSE the registry points a slug at (a
# compose's REASONING_EFFORT and its served names are inputs), and the gitignored
# local layer when present. Whole-file and conservative: an unrelated commit does
# not move it; a profile edit, a compose default or a pin bump does.
def stamp_files(root_: str, variants_: list) -> list:
    def walk(base: str) -> list:
        # os.walk, not glob: a checkout under a path containing [ ] * or ? must
        # not silently match nothing.
        found = []
        for dirpath, _dirs, names in os.walk(base):
            for name in names:
                p = os.path.join(dirpath, name)
                if os.path.isfile(p):
                    found.append(os.path.relpath(p, root_).replace(os.sep, "/"))
        return found
    files = ["scripts/omp-setup.sh",
             "scripts/lib/effort_families.py",
             "scripts/lib/registry-emit.sh",
             "scripts/lib/litellm_sync.py",
             "scripts/lib/profiles/compose_registry.py",
             "scripts/lib/profiles/registry.yaml",
             "services/omp/extensions/club-live.ts"]
    for sub in ("models", "engines"):
        files += walk(os.path.join(root_, "scripts", "lib", "profiles", sub))
    files += [v["compose_path"] for v in variants_ if v.get("compose_path")]
    local = os.path.join(root_, "scripts", "lib", "profiles-local")
    for sub in ("models.d", "composes", "extends.d"):
        files += walk(os.path.join(local, sub))
    if os.path.isfile(os.path.join(local, "registry.local.json")):
        files.append("scripts/lib/profiles-local/registry.local.json")
    # Only files that exist: the list the install writes IS the set staleness()
    # re-hashes, so a listed entry that goes missing later always means drift —
    # never a catalog row pointing at a compose the pull had already deleted.
    return sorted({f for f in files if os.path.isfile(os.path.join(root_, *f.split("/")))})


def stamp_hash(root_: str, files: list) -> str:
    """path \\0 content \\n, concatenated — the byte scheme staleness() recomputes,
    pinned writer-to-reader by test-omp-club-live.sh leg 2b. A file the stamp
    cannot read is left out rather than killing the install: a catalog row that
    points at a deleted compose is a broken checkout, and the registry edit that
    deleted it moves the hash on its own."""
    h = hashlib.sha256()
    for rel in files:
        try:
            with open(os.path.join(root_, *rel.split("/")), "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        h.update(rel.encode("utf-8") + b"\x00")
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


# Hashed BEFORE compute_families reads those files, not after: a pull landing in
# between would otherwise stamp the NEW inputs over the OLD families and read as
# fresh forever. The other window warns once spuriously — the safe direction,
# since re-running the script is cheap and idempotent. Only --auto-switching
# writes the stamp, so a plain run pays nothing for it.
if auto:
    STAMP_FILES = stamp_files(root, variants)
    STAMP_HASH = stamp_hash(root, STAMP_FILES)
FAMILIES = compute_families(variants, MODEL_FAMILIES, root=root)

# A covered model that produces no family is the same silent-no-effort by a quieter path:
# the name is covered here but nothing was rendered for it. Refuse with the reason instead
# of writing a provider that quietly omits a model.
_registry_models = {v.get("model") for v in variants}
_rendered = {f["name"] for f in FAMILIES}
for _fam in MODEL_FAMILIES:
    _models = [m for m in _fam["models"] if m in _registry_models]
    if not _models:
        raise SystemExit(
            "omp-setup: MODEL_FAMILIES covers %s but the registry lists no variant for any "
            "of them, so the club provider would carry no override for that model and omp "
            "would send it no effort (#1690). Fix: restore the model's registry entry, or "
            "drop the entry from MODEL_FAMILIES in scripts/omp-setup.sh."
            % ", ".join(_fam["models"]))
    # The expected set is the ROUTES the model's rows answer to, not their registry
    # served_names: under the declared-names rule a compose that boots under its own alias
    # is not a route for the registry name, so served_id here would demand an override for
    # a name nothing serves — and a skipped alias route would only warn where a registry
    # name refuses.
    _missing = sorted({n for v in variants if v.get("model") in _models
                       for n in route_names(root, v)[0]} - _rendered)
    if _missing:
        raise SystemExit(
            "omp-setup: %s is covered by MODEL_FAMILIES but no family was generated for "
            "%s, so omp would send it no effort (#1690). The effort_families warning above "
            "names the fix per name: a route with no ladder needs its model/engine pair's "
            "effort block in the profiles; a route whose default reaches no nameable rung "
            "needs REASONING_EFFORT in the serving compose, or the pair's default_when_unset."
            % (", ".join(_models), ", ".join(_missing)))

# A QEngine server with a steering vector loaded gets a second route, <name>-steered
# (litellm_sync.steered_route): the same model on the same server, so the same settings.
# Without them omp would send that name no effort.
_qengine = {n for v in variants if v.get("engine") == "qengine" for n in route_names(root, v)[0]}
for f in FAMILIES:
    f["ids"] = f["ids"] + [n + STEERED_SUFFIX for n in f["ids"] if n in _qengine]

def override(mid: str, fam: dict) -> str:
    c = fam["compat"]
    # supportsReasoningSummary: false rides the Flash-Next and GLM families only —
    # omp adds `summary: "auto"` to the Responses `reasoning` object, and LiteLLM's
    # Responses -> chat-completions bridge (routes on engines without /v1/responses:
    # tabbyAPI, Project Maya) forwards the WHOLE object as `reasoning_effort`, which
    # both reject. The engines that serve Responses themselves don't use the summary.
    summary = ("          supportsReasoningSummary: %s\n" % str(c["supportsReasoningSummary"]).lower()) \
        if "supportsReasoningSummary" in c else ""
    # The chat-completions thinking budget (vLLM enforces it on the THINKING field,
    # not the reply — keep it generous; effort is the lever; SGLang ignores it).
    budget = ("          # Chat-completions wire only (omp talks Responses to an `openai/` gateway\n"
              "          # route and does not send it there). vLLM enforces it on the THINKING\n"
              "          # field, not the reply — keep it generous; effort is the lever. SGLang\n"
              "          # ignores it.\n"
              "          extraBody:\n"
              "            thinking_token_budget: %d\n" % c["extraBody"]["thinking_token_budget"]) \
        if "extraBody" in c else ""
    return f"""      {mid}:
        # Reply cap (thinking + answer). The gateway reports it per route, but when
        # it can't (routes rendered before model_info existed, or an engine that
        # reports no context) omp falls back to its catalog's 65,536 — the WHOLE
        # window of the 65K single-card slug. Pinned here, it wins over discovery;
        # 32768 is at most half the window on every Qwen3.8 slug.
        maxTokens: {fam["maxTokens"]}
        # A thinking model on every engine. Stated here because the gateway only
        # says so for slugs that declare a thinking sampler profile; without it omp
        # treats the model as non-reasoning and never sends an effort at all.
        reasoning: true
        thinking:
          mode: effort
          efforts: [{", ".join(fam["ladder"]["efforts"])}]
          defaultLevel: {fam["ladder"]["defaultLevel"]}
        compat:
          supportsReasoningEffort: {str(c["supportsReasoningEffort"]).lower()}
          # The chat-completions form, chat_template_kwargs.reasoning_effort: vLLM,
          # SGLang, llama.cpp and Project Maya all read it as well as the top-level
          # field, so the effort reaches the template on every engine.
          qwenTemplateReasoningEffort: {str(c["qwenTemplateReasoningEffort"]).lower()}
{summary}{budget}"""


block = f"""{BEGIN}
  club:
    baseUrl: {gateway}
    apiKey: {key}
    api: openai-completions
    discovery:
      # Reads LiteLLM's /model_group/info: the live model list plus each route's
      # model_info (max_input_tokens, max_output_tokens, capabilities), which
      # scripts/lib/litellm-sync.sh renders from the serving engine on every switch.
      type: litellm
    compat:
      supportsDeveloperRole: false
      # Thinking on/off rides chat_template_kwargs.enable_thinking — the field vLLM,
      # SGLang and llama.cpp all read. (`qwen` would send a top-level enable_thinking
      # that vLLM and SGLang ignore, so omp's "off" level would silently keep thinking on.)
      thinkingFormat: qwen-chat-template
      # ...on chat completions. Through the gateway omp talks the Responses API
      # (`discovery: litellm`), where "off" used to send no `reasoning` field at all,
      # so the template's default (thinking on) still ran. This makes it send
      # `reasoning: {{effort: "none"}}`, which vLLM and SGLang both serve with no
      # reasoning. Upstream's answer to oh-my-pi#11184; checked through the gateway.
      reasoningDisableMode: none-effort
    modelOverrides:
{"".join(override(m, fam) for fam in FAMILIES for m in fam["ids"])}{END}
"""

if print_only:
    print("providers:")
    print(block, end="")
    sys.exit(0)

os.makedirs(os.path.dirname(path), exist_ok=True)
text = io.open(path, encoding="utf-8").read() if os.path.exists(path) else ""
if BEGIN.strip() in text and END.strip() in text:
    pre, rest = text.split(BEGIN.strip(), 1)
    _, post = rest.split(END.strip(), 1)
    pre = pre.rstrip(" ")               # drop the old marker line's own indent
    new = pre + block + post.lstrip("\n")
    action = "refreshed"
elif re.search(r"^\s+club:\s*$", text, re.M) and BEGIN.strip() not in text:
    sys.exit("[omp-setup] models.yml already has a hand-written `club:` provider — "
             "rename or remove it, then re-run (this script only manages its own marked block).")
elif not text.strip():
    new = "providers:\n" + block
    action = "created"
elif re.search(r"^providers:\s*$", text, re.M):
    # models.yml's root holds only `providers:`, so the block can be appended at
    # the end of the file and still sit inside that mapping.
    new = text.rstrip("\n") + "\n" + block
    action = "added"
else:
    sys.exit("[omp-setup] models.yml has no top-level `providers:` key — not touching it.")

if text:                                # back up only when we are about to write
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    io.open(f"{path}.bak-{stamp}", "w", encoding="utf-8").write(text)
    print(f"[omp-setup] backed up {path} -> {path}.bak-{stamp}")
tmp = path + ".tmp"
io.open(tmp, "w", encoding="utf-8").write(new)
os.replace(tmp, path)
print(f"[omp-setup] {action} the `club` provider in {path}")

if auto:
    # The club-live extension's settings — one small JSON file next to the
    # installed extension, the single place the extension gets its config.
    # renderedCfg is the file the RUNNING litellm container actually mounts
    # (mounted_runtime_path(); a worktree setup's file can live outside this
    # checkout), falling back to this checkout's rendered view. The key comes
    # from the club_config loader above — the extension never re-implements
    # that precedence; a rotate means re-running this script, as for `club`.
    # families is the same FAMILIES list the modelOverrides above are built from — including
    # ladder.rungs, the BASE rungs (levels minus refusals, no fold aliases) the extension
    # clamps against; models.yml keeps rendering only efforts/defaultLevel, so `club/<id>`
    # is unaffected by that field.
    rendered = None
    try:
        from litellm_sync import mounted_runtime_path
        rendered = mounted_runtime_path()
    except Exception:
        pass
    if not rendered:
        rendered = os.path.join(root, "services", "litellm", "config.runtime.yaml")
        # Not fatal (a local gateway can be down while this runs), but say it: the
        # gateway check above passes a loopback URL, and that can be a tunnel to
        # another machine's gateway, which this file would never follow.
        print(f"[omp-setup] warning: no litellm container runs on this machine, so the live alias "
              f"will read {rendered}. It only follows a gateway whose container runs here: not one "
              "reached through a tunnel, nor one that later starts from another checkout. Re-run "
              "--auto-switching once the gateway is up.", file=sys.stderr)
    gw = gateway.rstrip("/")
    if gw.endswith("/v1"):
        gw = gw[:-len("/v1")]
    # The stamp itself is built above, before compute_families read the files;
    # see the stamp_files / stamp_hash comment for what it covers and why.
    settings = {"generatedBy": "club-3090 scripts/omp-setup.sh --auto-switching",
                "renderedCfg": rendered, "gateway": gw, "key": key,
                "families": FAMILIES,
                "source": {"repo": root, "files": STAMP_FILES, "hash": STAMP_HASH}}
    os.makedirs(ext_dir, exist_ok=True)
    jpath = os.path.join(ext_dir, "club-live.json")
    jtmp = jpath + ".tmp"
    # The gateway key sits in it: create at 0600, and re-assert the mode
    # before writing (a tmp an older run left behind could predate the create
    # mode), so the key never lands world-readable, not even briefly.
    fd = os.open(jtmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(jtmp, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as jf:
        jf.write(json.dumps(settings, indent=2) + "\n")
    os.replace(jtmp, jpath)
    print(f"[omp-setup] wrote the club-live settings -> {jpath}")
PY

[[ $PRINT -eq 1 ]] && exit 0

STEP4=""
if [[ $AUTO -eq 1 ]]; then
  mkdir -p "$AGENT_DIR/extensions"
  cp "$ROOT_DIR/services/omp/extensions/club-live.ts" "$AGENT_DIR/extensions/club-live.ts"
  echo "[omp-setup] installed the club-live extension -> $AGENT_DIR/extensions/club-live.ts"
  STEP4="  4. Live alias: INSTALLED —
         extension: $AGENT_DIR/extensions/club-live.ts
         settings:  $AGENT_DIR/extensions/club-live.json — the rendered config
                    the gateway mounts, the gateway URL and key, and the
                    per-family wire settings (generated from the same lists as
                    the modelOverrides above, so alias and provider cannot
                    drift). Re-run --auto-switching after a gateway-key rotate
                    or a --gateway change; the extension picks it up on its
                    next refresh, no omp restart.
       config.yml stays yours — paste the roles in yourself:

         modelRoles:
           default: club-live/live:medium
           plan: club-live/live:xhigh
           slow: club-live/live:xhigh
           task: club-live/live:low
           smol: club-live/live:low
           tiny: club-live/live:low
           commit: club-live/live:low

       If config.yml has an enabledModels list, add club-live/* to it — an
       allow-list without the alias degrades these roles with only a startup
       warning.
       Effort suffixes clamp to the SERVING family's ladder: on GLM
       (low/high/max) a :medium role runs at low and :xhigh at high — the
       nearest lower rung goes on the wire; never an error, never an effort
       the serving engine has never heard of."
else
  STEP4="  4. Optional, recommended — keep roles pointed at whatever is serving, across
     every switch.sh and inside running sessions:
                      bash \"$ROOT_DIR/scripts/omp-setup.sh\" --auto-switching
     (installs the extension + its club-live.json settings and prints the
     modelRoles block to paste; docs/CODING_AGENTS.md, \"The live alias\")."
fi

cat <<EOF

Next:
  1. Serve a model:   bash scripts/switch.sh --force vllm/qwen38-27b-dual-fast   (experimental; the slug docs/CODING_AGENTS.md recommends for agents)
  2. Check omp sees it with its real context window:
                      omp models club
  3. Add the local-GPU settings — this script never touches your config.yml:
     paste the block from docs/CODING_AGENTS.md ("Settings for ~/.omp/agent/config.yml")
     into ~/.omp/agent/config.yml, or load them per run:
                      omp --config "$ROOT_DIR/services/omp/omp-club.yml"
     ⚠️ Set modelRoles either way: with none, omp picks a model on its own from every
     gateway route, and a route you can't use can win.

${STEP4}

  Optional: decode speed + prompt-cache share in the statusline:
                      cp "$ROOT_DIR/services/omp/extensions/tps-meter.ts" ~/.omp/agent/extensions/

  Always write models as club/<id> — a bare id can fuzzy-match a cloud provider.
  Scripted:  omp -p --model club/qwen3.8-27b --thinking low "..." </dev/null
EOF
if ! command -v omp >/dev/null 2>&1; then
  echo ""
  echo "  (omp is not on PATH — install it first: https://github.com/can1357/oh-my-pi)"
fi
