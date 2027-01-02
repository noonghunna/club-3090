#!/usr/bin/env python3
"""Apply club-3090's launch settings to Strata's run config at every boot (#1695 follow-up).

The entrypoint runs this inside the container (with the image's python), on the run config setup
writes, /data/install/strata-<tag>.json, before the server starts (Strata 0.2's launcher makes the
live launch config from it at every start, so an edit there is lost). Strata reads these keys from
its config (serve/server.py; engine_config_reads.py re-checks that on every bump), but setup writes none of them:

  knob                   config key                    Strata's own rule (server.py)
  REASONING_EFFORT       reasoning_effort              none | low | medium | high (high = the template's xhigh)
  ENABLE_THINKING=false  reasoning_effort: none        thinking off for requests that don't ask for it
  THINKING_BUDGET        reasoning_budget_tokens       whole tokens, 0 = no budget
  SPEC_N                 args: --spec N                the MTP drafter's verify window (setup writes 4; 1..8)
  ROPE_SCALING           args: --rope-scaling T        none | linear | yarn: extend past the model's trained 262144
                                                positions (llama.cpp's types; engine 0.1.21+). Past 262144 setup picks
                                                yarn and derives the factor itself; this knob overrides that at every
                                                boot, and inside the trained range it is a deliberate choice (the
                                                scaling applies at every position, so the run is a slightly different
                                                model from the stock one).
  ROPE_SCALE             args: --rope-scale F          the factor, >= 1: 2 -> 524288 positions. With linear/yarn and
                                                no ROPE_SCALE the factor is derived from CONTEXT (ctx / 262144, min 1)
                                                exactly as Strata's setup does past the trained length.
  PREFILL_CHUNK          args: --chunk N               Inkling-2-Mini only: prompt tokens per prefill step, 64..4096
                                                (strata-inkling's --chunk). A bigger chunk reads a prompt faster and
                                                takes working memory from the card; unset, the engine picks 512 / 1024
                                                / 2048 from the memory left after the experts (strata/core/ink_chunk.hpp),
                                                which with the context's K/V still to grow counted in gives 512 here.
                                                Setup never writes it, so a removed one is simply gone.
  TEMP TOP_P TOP_K       sampling.temperature / top_p  >= 0 / 0 < x <= 1 / integer 1..64
  MIN_P                  sampling.min_p                0..1
  PRESENCE_PENALTY       sampling.presence_penalty     >= 0
  REPEAT_PENALTY         sampling.repetition_penalty   > 0 (1 = off)
  SERVED_NAME            aliases: [name]               another name the model answers to (Strata #297, like
                                                llama-server's --alias): /v1/models lists it after setup's own
                                                name, and an answer to a request that names it carries it.
                                                One name, no spaces
  SAVE_CHATS=off         args: --conversation-spill-mib 0 (Qwen4-35B-A3B), --conversation-cache-gb 0 (Inkling-2-Mini)
                                                no chat goes to the data volume (see below)

A new setting here needs its key's evidence in scripts/lib/profiles/engine-config-reads.json (where the
pinned server reads it): test-strata-config-knobs fails until it has some.

NemoChonk-Nano-95B-A7B uses the same entrypoint with the `nemochonk` family argument. Its compose forwards
only effort, thinking, sampler, context, KV and the other run-config settings; `SPEC_N`, `ROPE_*`,
`PREFILL_CHUNK`, `PRESENCE_PENALTY` and `REPEAT_PENALTY` are deliberately not forwarded. Direct validation
with `strata_config.py validate nemochonk` refuses those settings instead of writing keys the NemoChonk
engine does not read. It also gets `kv_resident: 0`, with or without a setting (nemochonk_kv_on_cards).

Meta Muse-Glimmer 1.5 30B uses it with the `glimmer` family argument (Strata's strata-glimmer engine, 0.2.38+). Its
template has no thinking off: the effort is low, medium, high or xhigh (the template's default), and
`REASONING_EFFORT=none` and `ENABLE_THINKING=false` write low (with a note), as Strata's server ran them up to 0.2.47.
From 0.2.49 that server turns thinking off for a request that says none; what it does with none as its default isn't
tested. Its KV formats are strata-glimmer's (GLIMMER_KV_FORMATS), its sampling block starts as setup's model-card
values, which a removed TEMP / TOP_P / TOP_K returns to, and penalties are read. `SPEC_N`, `ROPE_*` and
`PREFILL_CHUNK` stop the boot: the DFlash-2 drafter has no depth option and the model is trained to 1048576 tokens.
Unset, KV puts the run config's --kv back to auto (glimmer_kv_reset), as for Inkling: Strata's launch never runs
setup again for a KV change alone for this family.

Hy4.1-Flash uses it with the `hy4-flash` family argument (Strata's strata-hy4 engine, 0.2.44+), for `validate` only:
Strata writes that model's run config anew at every start (strata_cli/launch/runner.py ensure_model), so a key written
into it would be lost. CONTEXT, KV (HY4_FLASH_KV_FORMATS) and SAVE_CHATS are its settings here; every other one stops the boot, since
effort, thinking and sampling are per request (Strata's defaults: thinking on at high, temperature 0.9, top_p 1.0).

SAVE_CHATS (on | off) is for the three models whose chats Strata writes to the data volume: Hy4.1-Flash (from 0.2.45) and
Inkling-2-Mini (from 0.2.25), which it finds again after a restart, and Qwen4-35B-A3B on one card, which 0.2.47 also found
again and 0.2.49 keeps only while it runs. Unset or on is Strata's own behaviour. For Qwen4 off
is the engine option --conversation-spill-mib 0: Strata's server then gives the engine no chat folder (serve/qwen4_kind.py
conversation_spill_args) and the engine writes none. The run config's `conversation_spill_persist: false` would only end the
keeping: the engine would still write chats to a folder of its own while it runs. For Inkling off is the engine option
--conversation-cache-gb 0: the server then passes no folder (serve/inkling_kind.py conversation_cache_args), and without one
the engine writes nothing. The run config's own key for it, `conversation_cache_gb`, isn't used: Strata carries the value its
last start ran with over the run config's (runner.py carry_settings), so an off would be lost to a size saved on Strata's
Settings page, and would stay after the setting is gone. The option leaves that size alone. Off also takes out a
--conversation-cache-dir a person set, because the engine goes back to 8 GB when it reads one after the size. A size other
than 0 that a person set is theirs, and stays while the setting is unset or on. For Hy4.1-Flash the entrypoint
sets STRATA_HY4_FLASH_SESSION_DIR=off, since a key written here would be lost; it is only checked here. Chats saved before
stay on the disk either way (docs/engines/STRATA.md says where).

MAX_TOKENS is not one of them: Strata reads no default output cap from the run config (its max_tokens
there is the vision encoder's); a default cap comes only from the Chat settings its web page saves.

A setting removed is a setting gone: `apply` first takes out every key it manages (Strata 0.2's setup
keeps keys it doesn't write itself across a new setup, so they would otherwise linger) and puts --spec
back to setup's own value, then writes the settings in the environment. SPEC_N goes into args; at its next
run setup keeps it as an option of the user's (user_args, folded into args and args_written), which is how
a later apply knows it is ours. Setup's own --spec is remembered in CLUB3090_STRATA_SETUP_SPEC_FILE, since
after an override setup writes ours instead. The rope pair needs no record: setup is never given a rope option here
(Strata's launch runs it with the context alone), so its own rope flags follow from the run config's --max-context
(setup.py resolve_rope): none inside the trained 262144, and past it yarn with factor context / 262144 (setup refuses
no scaling there). strip puts both args and args_written back to that, whatever an earlier setup folded into
args_written: a carried flag of ours sits there too, and once its user_args entry is gone it can't be told from
setup's own any other way (#1958 follow-up). CONTEXT and KV belong to setup (they size the KV and the expert
cache): Strata's own entrypoint passes them to `strata launch`, which runs setup again when they change; here they
are only checked, against the formats of the model the slug runs (KV_FORMATS, or INKLING_KV_FORMATS). Unset, KV is
not passed at all, and Strata's entrypoint then reuses the launch preset it saved last time (`--preset <name>`, which
keeps every choice the command line doesn't give): a KV once set would stay after it is unset. `preset` clears the
saved KV then, for every family. Inkling-2-Mini needs one step more: Strata's launch writes the KV into the engine
command at every start but never runs setup again for a KV change, so the `--kv` setup wrote stays in the run
config's args; `apply` takes it out (inkling_kv_reset).

Strata 0.2.11's launch keeps a second copy, the launch config /data/state/strata/launch/<preset>.json, which is
what the server starts from (strata_control/arg_layers.py). Each launch builds it from the run config plus the
previous launch config's user_args and hand edits, which win. When setup folds our --spec or rope flags into the
run config's user_args, the launch copies them there, and from then on every launch kept them over the run config:
a changed or removed SPEC_N / ROPE_* never reached the engine, even across later setups. `forget` takes our flags
out of the launch config before every start, keeping what it starts unchanged, so the next launch takes them from
the run config again.

The same launch config keeps some keys too: `aliases`, `reasoning_budget_tokens` and temperature / top_p / top_k / min_p
(CARRIED, CARRIED_SAMPLING). Strata's own Settings page saves into that file, so each launch copies them from the last
one over the run config's (runner.py carry_settings), and a changed or removed SERVED_NAME, THINKING_BUDGET or TEMP never
reached the server after the first start; where setup writes a sampling block (NemoChonk, Muse-Glimmer) not even the first
TEMP did. `forget` takes such a key out when its setting is given, and, when it isn't, if the last start ran the value the
run config still holds, which is ours or setup's. Any other value was saved on that page and stays. So `forget` reads
the run config as the last start left it: it runs before `apply`.

  strata_config.py validate [<family>]    check the settings in the environment (exit 2 on a bad one); the
                                          family (the entrypoint's first argument) picks the KV formats
  strata_config.py apply <in> <out>       write <out> = <in> with the settings (<in> = <out>: in place;
                                          an unchanged result is not written, so its bytes stay put)
  strata_config.py forget <launch config> <run config>
                                          take our flags out of the launch config's user_args, and the keys Strata
                                          would carry over the run config's (in place; the file keeps its mode, and
                                          an unchanged one its bytes). The run config as the last start left it
  strata_config.py preset <launch preset> KV unset: clear the KV the saved launch preset keeps (in place; the
                                          file keeps its mode, and an unchanged one its bytes)
  strata_config.py effective <config>     print what the server runs of our settings: --spec, the rope pair and --chunk (with
                                          SAVE_CHATS=off, or after it, its option too)
                                          (user_args over args, as the server merges them; not args_written)
                                          and the managed keys; the entrypoint compares the launch config's
                                          with the run config's after the start
"""
import json
import os
import sys

EFFORTS = {"none": "none", "low": "low", "medium": "medium", "high": "high",
           "xhigh": "high", "max": "high"}     # our other engines' names for Strata's "high" (the template's xhigh)
KV_FORMATS = ("fp16", "int8", "q4_0", "k8v4")  # `strata launch --kv` choices; strata-pin-bump.sh checks each new image still offers them
INKLING_KV_FORMATS = ("fp16", "fp8", "k8v8", "k8v4")  # strata-inkling's own on CUDA (Strata's INKLING_KV_MODES_CUDA; fp16 is its default); strata-pin-bump.sh checks the engine still takes them
INKLING_FAMILY = "inkling-2-mini"              # the entrypoint's family argument for the Inkling compose
QWEN4_KV_FORMATS = ("int8", "fp16", "k8v4", "fp8", "q4_0")  # Strata's Qwen4-35B-A3B formats on CUDA, both builds (qwen4_family.KV_CHOICES; int8 is its default)
QWEN4_FAMILY = "qwen4-35b-a3b"                 # the entrypoint's family argument for the Qwen4-35B-A3B composes
QWEN4_ARCH = "qwen4exp_q4_lite"                # setup's "arch" for a Qwen4-35B-A3B run config, the .strata and the GGUF build alike
QWEN4_REFUSED = ("REASONING_EFFORT", "ENABLE_THINKING", "THINKING_BUDGET", "SPEC_N", "ROPE_SCALING", "ROPE_SCALE")
NEMOCHONK_FAMILY = "nemochonk"
NEMOCHONK_ARCH = "nemochonk"                   # setup's "arch" for a NemoChonk-Nano-95B-A7B run config
NEMOCHONK_KV_FORMATS = ("bf16", "q8_0", "q4_0")  # strata-nemochonk's formats (nemochonk_family.KV_FORMATS; bf16 is its default)
NEMOCHONK_EFFORTS = {"none": "none", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
NEMOCHONK_SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}  # setup.py install_nemochonk writes these
NEMOCHONK_REFUSED = ("SPEC_N", "ROPE_SCALING", "ROPE_SCALE", "PREFILL_CHUNK", "PRESENCE_PENALTY", "REPEAT_PENALTY")
GLIMMER_FAMILY = "glimmer"
GLIMMER_ARCH = "muse-glimmer"                  # setup's "arch" for a Muse-Glimmer 1.5 run config (glimmer_family.ARCH)
GLIMMER_KV_FORMATS = ("auto", "fp16", "q8_0", "q5_0", "q4_1", "q4_0")  # glimmer_family.KV_FORMATS (auto is its default) less nvfp4, Blackwell's format, untested here
GLIMMER_EFFORTS = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                   "xhigh": "xhigh", "max": "xhigh"}   # serve/muse_dialect.py EFFORT: the template's levels; no off (none runs as low)
GLIMMER_SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # glimmer_family.SAMPLING_DEFAULTS, which setup writes
GLIMMER_REFUSED = ("SPEC_N", "ROPE_SCALING", "ROPE_SCALE", "PREFILL_CHUNK")
HY4_FLASH_FAMILY = "hy4-flash"
HY4_FLASH_KV_FORMATS = ("int8", "fp16")        # strata-hy4's latent cache formats (hy4_flash.KV_FORMATS)
HY4_FLASH_REFUSED = ("REASONING_EFFORT", "ENABLE_THINKING", "THINKING_BUDGET", "SPEC_N", "ROPE_SCALING", "ROPE_SCALE", "PREFILL_CHUNK",
                     "TEMP", "TOP_P", "TOP_K", "MIN_P", "PRESENCE_PENALTY", "REPEAT_PENALTY", "SERVED_NAME")
ROPE_METHODS = ("none", "linear", "yarn")      # `strata --help`: --rope-scaling choices (setup.py's resolve_rope set)
ROPE_FLAGS = ("--rope-scaling", "--rope-scale")
CHUNK_FLAG = "--chunk"                         # strata-inkling's prefill chunk (PREFILL_CHUNK); setup never writes it
SPILL_FLAG = "--conversation-spill-mib"        # Qwen4-35B-A3B: the disk space for saved chats (SAVE_CHATS=off writes 0); setup never writes it
CACHE_FLAG = "--conversation-cache-gb"         # Inkling-2-Mini: the same, in GB
CACHE_DIR_FLAG = "--conversation-cache-dir"    # and its folder, which Strata's server adds at the start unless one of the two is given
MANAGED_FLAGS = ("--spec",) + ROPE_FLAGS + (CHUNK_FLAG,)   # the engine options our settings write (SPEC_N, ROPE_SCALING, ROPE_SCALE, PREFILL_CHUNK)
TRAINED_CTX = 262144                           # the model's trained length: setup.py picks yarn past it (factor ctx/262144, min 1) and refuses none; --yarn-orig-ctx's default


def save_flags(cfg):
    """The engine options for the saved chats of this config's model: the size SAVE_CHATS=off sets to 0, then the folder."""
    return {QWEN4_ARCH: (SPILL_FLAG,), INKLING_ARCH: (CACHE_FLAG, CACHE_DIR_FLAG)}.get(cfg.get("arch"), ())


def managed_flags(cfg, args):
    """MANAGED_FLAGS, and SAVE_CHATS's options too: all of the model's with SAVE_CHATS=off, else only a size of 0 in `args`
    (an earlier off). Any other size or folder is the person's own."""
    ours = save_flags(cfg)
    if env("SAVE_CHATS") != "off":
        ours = tuple(f for f in ours[:1] if arg_value(args or [], f) == "0")
    return MANAGED_FLAGS + ours


MANAGED = ("reasoning_effort", "reasoning_budget_tokens", "aliases")
MANAGED_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
# Of those, the ones Strata's launch copies from the last start's launch config (runner.py WEB_SETTINGS_KEYS and
# WEB_SAMPLING_KEYS). The effort isn't: it is copied only while the run config's is unchanged since (effort_moved).
CARRIED = ("reasoning_budget_tokens", "aliases")
CARRIED_SAMPLING = ("temperature", "top_p", "top_k", "min_p")


class Bad(ValueError):
    pass


def env(name):
    v = os.environ.get(name, "")
    return v if v != "" else None


def as_int(name, v, lo=None, hi=None):
    if not v.isdigit():
        raise Bad(f"{name}={v!r}: expected a whole number")
    n = int(v)
    if (lo is not None and n < lo) or (hi is not None and n > hi):
        rng = f"{lo}..{hi}" if hi is not None else f">= {lo}"
        raise Bad(f"{name}={v!r}: expected {rng}")
    return n


def as_float(name, v, ok, rule):
    try:
        x = float(v)
    except ValueError:
        raise Bad(f"{name}={v!r}: expected a number ({rule})") from None
    if not ok(x):
        raise Bad(f"{name}={v!r}: expected {rule}")
    return x


def settings(inkling=False, qwen4=False, nemochonk=False, glimmer=False, hy4flash=False):
    """The settings in the environment, checked: (config keys, sampling keys, spec, engine flags {flag: value} -- the rope
    pair, --chunk and SAVE_CHATS's size --, notes).
    `inkling`: the slug runs Inkling-2-Mini, whose KV formats are strata-inkling's, not the Qwen engine's.
    `qwen4`: the slug runs Qwen4-35B-A3B, whose KV formats are its own, and whose run config keeps effort and thinking in
    keys of its own (qwen4_family.effort_keys) and the draft window and rope in setup's arguments: none of the settings
    that write those apply, so each one stops the boot instead of writing a key Strata would not read for this model.
    `nemochonk`: the slug runs NemoChonk-Nano-95B-A7B, whose KV formats (bf16, q8_0, q4_0) and effort levels
    (none, minimal, low, medium, high, xhigh, max; minimal folds to low, medium to high, xhigh / max to max)
    are its own, and whose engine rejects penalties: flags it has no setting for stop the boot instead of
    writing a key it would ignore or refuse.
    `glimmer`: the slug runs Meta Muse-Glimmer 1.5 30B, whose KV formats (GLIMMER_KV_FORMATS) and effort levels (low,
    medium, high, xhigh; no off, so none runs as low) are its own; its drafter and context have no setting here, so
    SPEC_N, ROPE_* and PREFILL_CHUNK stop the boot.
    `hy4flash`: the slug runs Hy4.1-Flash, whose run config Strata rewrites at every start: only CONTEXT, KV
    (HY4_FLASH_KV_FORMATS) and SAVE_CHATS are settings, and each of HY4_FLASH_REFUSED stops the boot."""
    keys, sampling, notes = {}, {}, []
    spec = None
    if qwen4:
        for name in QWEN4_REFUSED:
            if env(name) is not None:
                raise Bad(f"{name}={env(name)!r}: not a setting of the Qwen4-35B-A3B slugs on Strata. Effort and thinking "
                          f"are per request (reasoning_effort, chat_template_kwargs.enable_thinking); the draft window and "
                          f"the context's rope are setup's")
    if nemochonk:
        for name in NEMOCHONK_REFUSED:
            if env(name) is not None:
                raise Bad(f"{name}={env(name)!r}: not a setting of the NemoChonk-Nano-95B-A7B slugs on Strata. Its DMTP5 "
                          f"drafter and context planning are Strata's own, and the engine refuses penalty fields "
                          f"(repetition, presence); set reasoning effort, the sampler and SERVED_NAME instead")
    if glimmer:
        for name in GLIMMER_REFUSED:
            if env(name) is not None:
                raise Bad(f"{name}={env(name)!r}: not a setting of the Muse-Glimmer 1.5 slugs on Strata. Its DFlash-2 "
                          f"drafter has no depth option and the model is trained to 1048576 tokens (no rope scaling); "
                          f"set reasoning effort, the sampler, the penalties and SERVED_NAME instead")
    if hy4flash:
        for name in HY4_FLASH_REFUSED:
            if env(name) is not None:
                raise Bad(f"{name}={env(name)!r}: not a setting of the Hy4.1-Flash slug on Strata, which rewrites this model's "
                          f"run config at every start. Send effort (reasoning_effort: high or none), sampling and penalties "
                          f"with the request; CONTEXT, KV, DRAFTING and SAVE_CHATS are the slug's settings")
    effort = env("REASONING_EFFORT")
    if effort is not None:
        efforts = NEMOCHONK_EFFORTS if nemochonk else GLIMMER_EFFORTS if glimmer else EFFORTS
        if effort not in efforts:
            if nemochonk:
                raise Bad(f"REASONING_EFFORT={effort!r}: expected none, minimal, low, medium, high "
                          f"(or xhigh / max, which Strata runs as max)")
            elif glimmer:
                raise Bad(f"REASONING_EFFORT={effort!r}: expected low, medium, high or xhigh (none / minimal run as "
                          f"low, max as xhigh)")
            else:
                raise Bad(f"REASONING_EFFORT={effort!r}: expected none, low, medium, high (or xhigh / max, "
                          f"which Strata runs as high)")
        keys["reasoning_effort"] = efforts[effort]
        if glimmer and effort == "none":
            notes.append("REASONING_EFFORT=none: Muse-Glimmer 1.5's template has no thinking off; requests that name no effort "
                         "run at low, the least thinking (one that says none gets no thinking)")
    thinking = env("ENABLE_THINKING")
    if thinking is not None:
        if thinking not in ("true", "false"):
            raise Bad(f"ENABLE_THINKING={thinking!r}: expected true or false")
        if thinking == "false" and glimmer:
            if keys.get("reasoning_effort") not in (None, "low"):
                notes.append(f"ENABLE_THINKING=false wins over REASONING_EFFORT={effort}: low")
            notes.append("ENABLE_THINKING=false: Muse-Glimmer 1.5's template has no thinking off; requests that name no effort "
                         "run at low, the least thinking (one that says none gets no thinking)")
            keys["reasoning_effort"] = "low"
        elif thinking == "false":
            if keys.get("reasoning_effort") not in (None, "none"):
                notes.append(f"ENABLE_THINKING=false wins over REASONING_EFFORT={effort}: thinking off")
            keys["reasoning_effort"] = "none"
    budget = env("THINKING_BUDGET")
    if budget is not None:
        keys["reasoning_budget_tokens"] = as_int("THINKING_BUDGET", budget, lo=0)
    spec_n = env("SPEC_N")
    if spec_n is not None:
        spec = as_int("SPEC_N", spec_n, lo=1, hi=8)
    for name, key, ok, rule in (
            ("TEMP", "temperature", lambda x: x >= 0, ">= 0 (0 = greedy)"),
            ("TOP_P", "top_p", lambda x: 0 < x <= 1, "0 < top_p <= 1"),
            ("MIN_P", "min_p", lambda x: 0 <= x <= 1, "0 <= min_p <= 1"),
            ("PRESENCE_PENALTY", "presence_penalty", lambda x: x >= 0, ">= 0"),
            ("REPEAT_PENALTY", "repetition_penalty", lambda x: x > 0, "> 0 (1 = off)")):
        v = env(name)
        if v is not None:
            sampling[key] = as_float(name, v, ok, rule)
    top_k = env("TOP_K")
    if top_k is not None:
        sampling["top_k"] = as_int("TOP_K", top_k, lo=1, hi=64)
    served = env("SERVED_NAME")
    if served is not None:
        if any(c.isspace() for c in served):
            raise Bad(f"SERVED_NAME={served!r}: expected one name, without spaces")
        keys["aliases"] = [served]
    kv = env("KV")
    formats, model = ((INKLING_KV_FORMATS, "Inkling-2-Mini") if inkling else (QWEN4_KV_FORMATS, "Qwen4-35B-A3B") if qwen4
                      else (NEMOCHONK_KV_FORMATS, "NemoChonk-Nano-95B-A7B") if nemochonk
                      else (GLIMMER_KV_FORMATS, "Muse-Glimmer 1.5") if glimmer
                      else (HY4_FLASH_KV_FORMATS, "Hy4.1-Flash") if hy4flash
                      else (KV_FORMATS, "Qwen3.8-Flash-Next"))
    if kv is not None and kv not in formats:
        raise Bad(f"KV={kv!r}: expected one of {', '.join(formats)} for {model}. The formats differ between models, and a "
                  f"saved KV reaches every Strata and Maya slug: give it for one launch, KV=<format> bash scripts/switch.sh <slug>")
    context = env("CONTEXT")
    ctx = as_int("CONTEXT", context, lo=4096) if context is not None else None
    rope = {}
    scaling = env("ROPE_SCALING")
    if scaling is not None:
        if scaling not in ROPE_METHODS:
            raise Bad(f"ROPE_SCALING={scaling!r}: expected none, linear or yarn (Strata's --rope-scaling)")
        rope["--rope-scaling"] = scaling
    scale = env("ROPE_SCALE")
    if scale is not None:
        rope["--rope-scale"] = "%g" % as_float("ROPE_SCALE", scale, lambda x: x >= 1,
                                               ">= 1 (the extension factor: 2 -> 524288 positions)")
    if rope.get("--rope-scaling") == "none" and ctx is not None and ctx > TRAINED_CTX:
        raise Bad(f"ROPE_SCALING=none with CONTEXT={ctx}: past the trained {TRAINED_CTX} Strata's setup refuses no "
                  f"scaling (the stock angles break there)")
    if rope.get("--rope-scaling") in ("linear", "yarn"):
        if "--rope-scale" not in rope:
            if ctx is not None and ctx > TRAINED_CTX:
                rope["--rope-scale"] = "%g" % max(1.0, ctx / TRAINED_CTX)   # setup.py's own derivation past the trained length
                notes.append(f"ROPE_SCALE unset: derived {rope['--rope-scale']} from CONTEXT={ctx} / {TRAINED_CTX}, as setup does")
            else:
                notes.append(f"ROPE_SCALING={rope['--rope-scaling']} with no ROPE_SCALE: the factor comes from the model "
                             f"file, and this GGUF ships none (1 = no extension)")
        elif ctx is not None and ctx > TRAINED_CTX and float(rope["--rope-scale"]) * TRAINED_CTX < ctx:
            notes.append(f"ROPE_SCALE={rope['--rope-scale']} covers {int(float(rope['--rope-scale']) * TRAINED_CTX)} "
                         f"positions; CONTEXT={ctx} is past that (Strata keeps an explicit factor as given)")
        elif ctx is not None and ctx <= TRAINED_CTX:
            notes.append(f"ROPE_SCALING={rope['--rope-scaling']} inside the trained {TRAINED_CTX}: the scaling applies at "
                         f"every position, so the run is a slightly different model from the stock one")
    if "--rope-scale" in rope and "--rope-scaling" not in rope:
        notes.append("ROPE_SCALE set without ROPE_SCALING: Strata applies the factor only to linear/yarn scaling")
    key = env("API_KEY")                              # read by Strata's own entrypoint; here only checked
    if key is not None and len(key) < 16:
        notes.append(f"API_KEY is {len(key)} characters; Strata warns below 16 (openssl rand -hex 24 makes one)")
    save = env("SAVE_CHATS")
    if save is not None:
        if not (qwen4 or hy4flash or inkling):
            raise Bad(f"SAVE_CHATS={save!r}: it is for Qwen4-35B-A3B on one card, Hy4.1-Flash and Inkling-2-Mini, not for this model")
        if save not in ("on", "off"):
            raise Bad(f"SAVE_CHATS={save!r}: expected on or off")
        if save == "off":
            notes.append("SAVE_CHATS=off: no chat is written to the data volume from here on; chats saved before stay "
                         "there until you delete them (docs/engines/STRATA.md)")
            if qwen4 or inkling:
                rope[SPILL_FLAG if qwen4 else CACHE_FLAG] = "0"
    chunk = env("PREFILL_CHUNK")
    if chunk is not None:
        if not inkling:
            raise Bad(f"PREFILL_CHUNK={chunk!r}: it is Inkling-2-Mini's (strata-inkling --chunk); the Qwen engine has no such option")
        rope[CHUNK_FLAG] = str(as_int("PREFILL_CHUNK", chunk, lo=64, hi=4096))
    return keys, sampling, spec, rope, notes


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args[:-1] else None


SETUP_SPEC = "4"   # `strata --help`: "--spec N ... (setup writes 4)", re-checked by strata-pin-bump.sh; used when setup's own was never seen


def setup_spec_record(value=None):
    """Setup's own --spec, kept beside the run config (CLUB3090_STRATA_SETUP_SPEC_FILE, set by the entrypoint):
    once we override it, setup writes ours instead, so its value is remembered from a run config we haven't."""
    path = os.environ.get("CLUB3090_STRATA_SETUP_SPEC_FILE", "")
    if not path:
        return None
    if value is not None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(value + "\n")
        return value
    try:
        return open(path, encoding="utf-8").read().strip() or None
    except OSError:
        return None


def del_arg(args, flag):
    """args without flag and its value, every time it appears."""
    args = list(args)
    while flag in args[:-1]:
        i = args.index(flag)
        del args[i:i + 2]
    return args


def set_arg(args, flag, value):
    """args with flag's value set where it first appears (appended when absent), and any later copy of it removed."""
    args = list(args)
    if flag in args[:-1]:
        i = args.index(flag)
        return args[:i] + [flag, value] + del_arg(args[i + 2:], flag)
    return args + [flag, value]


def groups(args):
    """An argument list as option groups (an option and the values after it), as Strata's user_args.groups splits them."""
    out = []
    for a in args if isinstance(args, list) else []:
        a = str(a)
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out


def merged(args, user):
    """args with user_args over them: what serve/server.py engine_args (user_args.merge) starts the engine with."""
    ug = groups(user)
    mine = {g[0] for g in ug}
    return [t for g in [g for g in groups(args) if g[0] not in mine] + ug for t in g]


def setup_rope(cfg):
    """The rope flags setup itself writes for this run config's context ({flag: value}; {} for none): setup.py resolve_rope
    with no rope option given, which is how Strata's launch runs it -- nothing inside the trained 262144, past it yarn with
    factor context / 262144, written with %g. None when the config names no --max-context: then args_written's are taken
    as setup's."""
    ctx = arg_value(cfg.get("args_written") or cfg.get("args") or [], "--max-context")
    if ctx is None or not str(ctx).isdigit():
        return None
    ctx = int(ctx)
    if ctx <= TRAINED_CTX:
        return {}
    return {"--rope-scaling": "yarn", "--rope-scale": "%g" % max(1.0, ctx / TRAINED_CTX)}


def strip_managed(cfg, args_too=True, sampling_baseline=None):
    """Take out what an earlier apply wrote: the managed keys, --spec back to setup's own value, and the rope pair back
    to setup's own for the context. `args_too=False` (a Qwen4-35B-A3B or Muse-Glimmer run config) leaves setup's arguments
    alone, its own --chunk and --spec among them. SAVE_CHATS=off's size of 0 goes either way (save_flags).

    Strata 0.2's setup keeps an option it doesn't choose itself as user_args (what args has beyond
    args_written) and folds it into both at its next run, so an --spec of ours is recognised by user_args.
    Rope flags are put back to setup_rope in args and args_written alike: a folded flag of ours also sits in
    args_written, and after the first strip has taken its user_args entry out it looks like setup's own (#1958
    follow-up: a removed ROPE_SCALING stayed in force). Past the trained 262144 that keeps setup's yarn, so a
    removed setting never unscales a long-context boot."""
    for k in MANAGED:
        cfg.pop(k, None)
    sampling = {k: v for k, v in (cfg.get("sampling") or {}).items() if k not in MANAGED_SAMPLING}
    if sampling_baseline is not None and isinstance(cfg.get("sampling"), dict):
        # NemoChonk's setup writes the model card's sampling block; a removed TEMP/TOP_P/MIN_P
        # returns to those values instead of deleting the block setup made.
        sampling = {**sampling, **sampling_baseline}
    if sampling:
        cfg["sampling"] = sampling
    else:
        cfg.pop("sampling", None)
    for flag in save_flags(cfg)[:1]:                   # SAVE_CHATS=off's 0: setup never writes one; another size is the person's own cap
        for key in ("args", "args_written", "user_args"):
            if arg_value(cfg.get(key) or [], flag) == "0":
                cfg[key] = del_arg(cfg[key], flag)
        if cfg.get("user_args") == []:
            cfg.pop("user_args")
    if not args_too:
        return cfg
    user = list(cfg.get("user_args") or [])
    for flag in ROPE_FLAGS + (CHUNK_FLAG,):
        user = del_arg(user, flag)                     # in user_args: setup folded ours
    theirs = setup_rope(cfg)
    if theirs is None:                                 # no context to derive from: args_written's are setup's
        written = cfg.get("args_written") or []
        theirs = {f: arg_value(written, f) for f in ROPE_FLAGS if arg_value(written, f) is not None}
    for key in ("args", "args_written"):
        if key in cfg:
            for flag in ROPE_FLAGS:
                cfg[key] = set_arg(cfg[key] or [], flag, theirs[flag]) if flag in theirs else del_arg(cfg[key] or [], flag)
            cfg[key] = del_arg(cfg[key] or [], CHUNK_FLAG)   # setup never writes --chunk: one there is ours
    if user:
        cfg["user_args"] = user
    else:
        cfg.pop("user_args", None)
    if "--spec" not in user[:-1]:                      # no --spec of ours: setup's value is the one there
        theirs = arg_value(cfg.get("args_written") or [], "--spec") or arg_value(cfg.get("args") or [], "--spec")
        if theirs is not None:
            setup_spec_record(theirs)
            if "--spec" in (cfg.get("args") or [])[:-1]:
                cfg["args"] = set_arg(cfg["args"], "--spec", theirs)
        return cfg
    i = user.index("--spec")
    del user[i:i + 2]
    if user:
        cfg["user_args"] = user
    else:
        cfg.pop("user_args", None)
    theirs = setup_spec_record() or SETUP_SPEC
    for key in ("args", "args_written"):
        if key in cfg:
            cfg[key] = set_arg(cfg[key] or [], "--spec", theirs)
    return cfg


def apply(in_cfg):
    inkling = in_cfg.get("arch") == INKLING_ARCH
    qwen4 = in_cfg.get("arch") == QWEN4_ARCH
    nemochonk = in_cfg.get("arch") == NEMOCHONK_ARCH
    glimmer = in_cfg.get("arch") == GLIMMER_ARCH
    keys, sampling, spec, flags, notes = model_settings(in_cfg)
    cfg = strip_managed(json.loads(json.dumps(in_cfg)), args_too=not (qwen4 or glimmer),   # a deep copy: the input is never touched
                        sampling_baseline=NEMOCHONK_SAMPLING_DEFAULTS if nemochonk
                        else GLIMMER_SAMPLING_DEFAULTS if glimmer else None)
    cfg.update(keys)
    if sampling:
        cfg["sampling"] = {**(cfg.get("sampling") or {}), **sampling}
    if spec is not None:                              # setup records it as user_args itself at its next run
        cfg["args"] = set_arg(cfg.get("args") or [], "--spec", str(spec))
    for flag, value in flags.items():                 # ours: setup keeps them as user_args at its next run
        cfg["args"] = set_arg(cfg.get("args") or [], flag, value)
        if flag in save_flags(cfg):                    # off: the person's own size or folder would win over it
            for f in save_flags(cfg):
                was = arg_value(merged(in_cfg.get("args") or [], in_cfg.get("user_args")), f)
                if was not in (None, "0"):
                    notes.append(f"SAVE_CHATS=off: {f} {was} taken out of the run config; set it again when you turn saving back on")
                for key in ("user_args",) if f == flag else ("user_args", "args", "args_written"):
                    if f in (cfg.get(key) or []):
                        cfg[key] = del_arg(cfg[key], f)
            if cfg.get("user_args") == []:
                cfg.pop("user_args")
    unblocked = drafter_unblocked(cfg)
    kv_on_cards = nemochonk and nemochonk_kv_on_cards(cfg)
    kv_left = inkling_kv_reset(cfg) if inkling else glimmer_kv_reset(cfg) if glimmer else None
    context = env("CONTEXT")
    if not (nemochonk or glimmer) and context is not None and int(context) > TRAINED_CTX and "--rope-scaling" not in (cfg.get("args") or []):
        notes.append(f"CONTEXT={context} is past the trained {TRAINED_CTX} and the live args carry no rope scaling: "
                     f"a CONTEXT change re-runs setup, which derives yarn itself; until then this run extrapolates")
    shown = [f"{k}={v}" for k, v in keys.items()] + [f"sampling.{k}={v}" for k, v in sampling.items()]
    if spec is not None:
        shown.append(f"--spec {spec}")
    shown += [f"{flag} {value}" for flag, value in flags.items()]
    if kv_on_cards:
        shown.append("kv_resident=0 (the whole KV cache in VRAM)")
    if unblocked:
        shown.append(f"setup's --draft off left out (the DFlash 2 drafter is at {INKLING_DRAFTER_ENV})")
    if kv_left and glimmer:
        shown.append(f"--kv {kv_left} back to auto (KV is unset: Strata's own pick for the card and context)")
    elif kv_left:
        shown.append(f"--kv {kv_left} left out (KV is unset: the engine's own format)")
    return cfg, shown, notes


INKLING_ARCH = "inkling2_loop"            # setup's "arch" for an Inkling-2-Mini run config
INKLING_DRAFTER_ENV = "STRATA_INK_DFLASH2"


def drafter_unblocked(cfg):
    """Take out the `--draft off` that Strata 0.2.23's setup writes into an Inkling run config when it finds no
    dflash2.safetensors beside the model, when STRATA_INK_DFLASH2 names a file that is there. True when it did.

    Setup looks for the drafter only beside the model (setup.py inkling_fetch_dflash2), and our model folder is
    mounted read-only with Strata's network blocked, so a fresh install always gets `--draft off` in args, which
    then wins over the drafter file and over `--drafting` at every start. Strata's server does read STRATA_INK_DFLASH2
    (inkling_family.dflash2_sidecar), so without the flag it drafts as the launch's --drafting says (the Inkling compose
    fixes DRAFTING=auto: Strata's probe decides). A launch with `--drafting off` still runs without a drafter, because
    Strata's launch writes --draft off into the launch config itself."""
    path = env(INKLING_DRAFTER_ENV)
    if (cfg.get("arch") != INKLING_ARCH or not path or not os.path.isfile(path)
            or arg_value(cfg.get("args") or [], "--draft") != "off"):
        return False
    for key in ("args", "args_written"):         # both: a flag left in args_written alone reads as a hand edit
        if isinstance(cfg.get(key), list):
            cfg[key] = del_arg(cfg[key], "--draft")
    return True


def nemochonk_kv_on_cards(cfg):
    """Keep NemoChonk's whole KV cache in VRAM. Returns whether the config says so because of us.

    On Strata 0.2.45 a 256K start on a 24 GB card keeps 32,768 positions a layer in VRAM and the rest in host RAM
    (`--kv-resident 32768`, nemochonk_fit.auto_kv_resident_cells). With drafting on, that gives wrong answers once a
    chat has gone past those positions, with no error: a rejected draft's KV rows stay in the VRAM copy (Strata #12302,
    docs/UPSTREAM.md). It also slows decoding deep in a long prompt (docs/engines/STRATA.md). 0.2.47's source
    fixes both; this stays until a slug is tested without it. 0 is Strata's own word for off, read by its server
    (serve/nemochonk_kind.py engine_args). A person's --kv-resident or --kv-grow wins."""
    if any(g[0] in ("--kv-resident", "--kv-grow", "--no-kv-grow") for g in groups(cfg.get("user_args"))):
        return False
    if cfg.get("kv_grow") is not None or cfg.get("kv_resident") not in (None, 0):
        return False
    cfg["kv_resident"] = 0
    return True


def inkling_kv_reset(cfg):
    """Take `--kv` out of an Inkling run config when KV is unset; returns the value taken out, or None.

    Strata's setup writes the KV it was started with into the run config's args (setup.py, `--kv` for Inkling), and
    `strata launch` never runs setup again for a KV change alone (runner.py desc_matches compares only the context
    and the pictures for Inkling), so a KV once set would stay there for good (the saved preset's KV is `preset`'s).
    With KV set, Strata's launch writes it into the launch config at every start itself (runner.py derive_config),
    so there is nothing to do."""
    if env("KV") is not None:
        return None
    old = arg_value(cfg.get("args") or [], "--kv")
    if old is None:
        return None
    for key in ("args", "args_written"):         # both: a flag left in args_written alone reads as a hand edit
        if isinstance(cfg.get(key), list):
            cfg[key] = del_arg(cfg[key], "--kv")
    return old


def glimmer_kv_reset(cfg):
    """Put a Muse-Glimmer run config's `--kv` back to auto when KV is unset; returns the value replaced, or None.

    Strata's setup always writes `--kv` into a Muse-Glimmer run config (glimmer_fit.launch_plan: the format it was
    given, else auto, which the engine resolves for the card and context), and `strata launch` never runs setup again
    for a KV change alone for this family (runner.py desc_matches leaves the KV out for glimmer), so a KV once set would
    stay in the run config for good. With KV set, the launch writes it into the launch config at every start itself
    (runner.py derive_config), so there is nothing to do."""
    if env("KV") is not None:
        return None
    old = arg_value(cfg.get("args") or [], "--kv")
    if old is None or old == "auto":
        return None
    for key in ("args", "args_written"):         # both: a flag left in args_written alone reads as a hand edit
        if isinstance(cfg.get(key), list) and "--kv" in cfg[key][:-1]:
            cfg[key] = set_arg(cfg[key], "--kv", "auto")
    return old


def preset_kv_reset(preset):
    """Clear the KV of Strata's saved launch preset when KV is unset; returns the value cleared, or None.

    Strata's entrypoint passes KV to `strata launch` only when it is set, and a launch with `--preset <name>` keeps
    every choice its command line doesn't give (strata_cli/launch: the preset in $XDG_CONFIG_HOME/strata/launch-presets/,
    written back by --save-preset at every start), so the KV of an earlier start would come back at every later one.
    None is the preset's own "not chosen": the launch then gives setup and the engine no --kv."""
    if env("KV") is not None or preset.get("kv") is None:
        return None
    old = preset["kv"]
    preset["kv"] = None
    return old


def model_settings(cfg):
    """settings() for the model this run or launch config is for."""
    arch = cfg.get("arch")
    return settings(arch == INKLING_ARCH, arch == QWEN4_ARCH, arch == NEMOCHONK_ARCH, arch == GLIMMER_ARCH)


def forget_carried(cfg, run):
    """Take the keys out of the launch config `cfg` that Strata would carry over the run config's although nobody saved
    them on its Settings page: a key whose setting is given, or whose value is still the one in `run`, the run config the
    last start was made from (ours, or setup's own)."""
    keys, sampling = model_settings(run)[:2]
    for k in CARRIED:
        if k in cfg and (k in keys or cfg[k] == run.get(k)):
            del cfg[k]
    block, last = cfg.get("sampling"), run.get("sampling")
    if isinstance(block, dict):
        last = last if isinstance(last, dict) else {}
        for k in CARRIED_SAMPLING:
            if k in block and (k in sampling or block[k] == last.get(k)):
                del block[k]
        if not block:
            del cfg["sampling"]


def forget(cfg, run=None):
    """The launch config (/data/state/strata/launch/<preset>.json) without our flags in its user_args, and with `run`, the
    run config as the last start left it, without the keys Strata would carry over it (forget_carried).

    Strata 0.2.11's launch builds this file from the run config plus the previous launch config's user_args and hand
    edits (args changed since args_written), and those win (strata_control/arg_layers.py). A --spec or rope flag of
    ours that setup folded into the run config's user_args lands here and would be kept by every later launch. Each
    one's value moves into args, so what this file starts is unchanged (user_args over args gives the same), and
    args_written agrees with args on our flags, so the next launch sees no hand edit and takes them from the run
    config. The person's other user_args stay."""
    flags = managed_flags(cfg, merged(cfg.get("args") or [], cfg.get("user_args")))
    ug = groups(cfg.get("user_args"))
    ours = [g for g in ug if g[0] in flags]
    if ours:
        args = [g for g in groups(cfg.get("args")) if g[0] not in {g[0] for g in ours}] + ours
        cfg["args"] = [t for g in args for t in g]
        rest = [t for g in ug if g[0] not in flags for t in g]
        if rest:
            cfg["user_args"] = rest
        else:
            cfg.pop("user_args", None)
    if isinstance(cfg.get("args_written"), list):    # our flags' groups exactly as in args: Strata compares each flag's whole list of groups
        cfg["args_written"] = [t for g in [g for g in groups(cfg["args_written"]) if g[0] not in flags]
                               + [g for g in groups(cfg.get("args")) if g[0] in flags] for t in g]
    if run is not None:
        forget_carried(cfg, run)
    return cfg


def effective(cfg):
    """What the server runs of our settings: --spec and the rope pair as it starts the engine (user_args over args), and
    the managed keys. A run config and the launch config made from it give the same when nothing kept a value of ours."""
    args = merged(cfg.get("args") or [], cfg.get("user_args"))
    return {"args": {f: arg_value(args, f) for f in managed_flags(cfg, args)}, **{k: cfg.get(k) for k in ("sampling", *MANAGED)}}


def write_in_place(path, cfg):
    """Write cfg to path through a temporary sibling, keeping path's mode (the launch config holds the API key: 0600).
    The sibling is created 0600, so the key is never readable under the entrypoint's umask 0002 in between."""
    tmp = path + ".tmp"
    try:
        os.unlink(tmp)                                # a leftover keeps its own mode through O_CREAT
    except FileNotFoundError:
        pass
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    try:
        os.chmod(tmp, os.stat(path).st_mode & 0o7777)
    except OSError:
        pass
    os.replace(tmp, path)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    try:
        if cmd == "validate" and len(argv) <= 3:     # validate [<family>]: the entrypoint's family argument
            for n in settings(inkling=len(argv) == 3 and argv[2] == INKLING_FAMILY,
                              qwen4=len(argv) == 3 and argv[2] == QWEN4_FAMILY,
                              nemochonk=len(argv) == 3 and argv[2] == NEMOCHONK_FAMILY,
                              glimmer=len(argv) == 3 and argv[2] == GLIMMER_FAMILY,
                              hy4flash=len(argv) == 3 and argv[2] == HY4_FLASH_FAMILY)[4]:
                print(f"[strata-recipe] {n}")
            return 0
        if cmd == "effective" and len(argv) == 3:       # what the server runs of our settings
            cfg = json.load(open(argv[2], encoding="utf-8"))
            print(json.dumps(effective(cfg), sort_keys=True))
            return 0
        if cmd == "forget" and len(argv) == 4:
            cur = json.load(open(argv[2], encoding="utf-8"))
            cfg = forget(json.loads(json.dumps(cur)), json.load(open(argv[3], encoding="utf-8")))
            if cfg != cur:
                write_in_place(argv[2], cfg)
            return 0
        if cmd == "preset" and len(argv) == 3:
            cur = json.load(open(argv[2], encoding="utf-8"))
            cfg = json.loads(json.dumps(cur))
            old = preset_kv_reset(cfg)
            if old is not None:
                write_in_place(argv[2], cfg)
                print(f"[strata-recipe] the launch preset's KV {old} cleared (KV is unset: Strata's own format)")
            return 0
        if cmd == "apply" and len(argv) == 4:
            cur = json.load(open(argv[2], encoding="utf-8"))
            cfg, shown, notes = apply(cur)
            for n in notes:
                print(f"[strata-recipe] {n}")
            print("[strata-recipe] settings: " + (", ".join(shown) if shown else "none (Strata's defaults)"))
            if cfg == cur and os.path.realpath(argv[2]) == os.path.realpath(argv[3]):
                return 0                                      # unchanged, in place: leave the bytes alone
            tmp = argv[3] + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            os.replace(tmp, argv[3])
            return 0
    except Bad as e:
        print(f"[strata-recipe] {e}", file=sys.stderr)
        return 2
    print("usage: strata_config.py validate [<family>] | apply <in.json> <out.json> | forget <launch.json> <run.json> | preset <preset.json> | effective <config.json>",
          file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
