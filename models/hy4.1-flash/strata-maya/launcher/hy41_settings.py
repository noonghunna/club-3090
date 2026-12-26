#!/usr/bin/env python3
"""club-3090's launch settings for Hy4.1-Flash on Project Maya, as hy41_prepare.py writes them into the run config at
every boot.

The same settings as Hy4-Flash's hy4_settings.py (one engine, maya-hy4), but for the name and the drafter: one
serve/server.py reads the same run-config keys for every engine. hy41_prepare.py rewrites the config at each start,
so a setting removed is gone at the next boot. Maya's serve/server.py (the strata-maya-club3090 image) reads:

  setting                config key            Maya's own rule
  REASONING_EFFORT       reasoning_effort      Hy4.1-Flash thinks at one level, high, or not at all (frontend.py:
                                               "none" and "high", the model's no_think and high). none turns thinking
                                               off; every other level runs at high (the server's own fold), so this
                                               file folds it too and says so. club default high, as Maya's own setup
                                               writes it (maya_quants.MODEL_DEFAULTS["hy4"])
  ENABLE_THINKING=false  reasoning_effort      none: thinking off (wins over REASONING_EFFORT)
  THINKING_BUDGET        thinking_budget       tokens, 0 = none; unset = Maya's own
  TEMP TOP_P             sampling.temperature  >= 0 / 0 < x <= 1; club defaults 0.9 / 1.0 (Tencent's
                                               generation_config.json, maya_quants.MODEL_DEFAULTS["hy4"])
  TOP_K MIN_P            sampling.top_k        integer 1..64 / 0..1
  PRESENCE_PENALTY       sampling.presence_penalty   >= 0
  REPEAT_PENALTY         sampling.repetition_penalty > 0 (1 = off)
  SERVED_NAME            model_name            the name /v1/models reports; unset = hy4.1-flash. One name, no spaces
  LOOP_GUARD             loop_guard            true | false: the server's loop guard; unset = Maya's own (on)
  KV                     args: --kv            q8 (8-bit latent rows, the engine's default from Maya v1.2.41) | f16 |
                                               auto (F16 rows, 8-bit where F16 does not fit). The cache sits in VRAM: the engine's KV
                                               streaming (v1.1.69 on) is off and this launcher doesn't set it
  DRAFTING               args: --dfly2         on | off: Tencent's DFly2.1 drafter (hy41_drafter.py) drafts. Named, not
                                               left to the engine's --drafting auto, which only ever takes a DFly2
                                               drafter on one card (src/hy4/hy4_main.cpp pick_drafting). On
                                               several cards it needs the settings of drafting_on_cards() below
  HY4_TP_LANE            args: --tp, --chunk   the cards' layout and the prompt rows, set on every start for wrong answers and
                         env.HY4_ATTN_SUB,     failures in Maya v1.2.41 (layout(), below). HY4_TP_LANE on: two cards run
                         env.HY4_TP_DOWN       tensor parallel with the CPU lane instead of splitting the layers. On more
                                               cards the engine reads it itself
  HY4_TP_GRAPH           env.HY4_TP_GRAPH      0 | 1: tensor parallel's CUDA graphs. Unset: 0 while drafting on several
                                               cards, else the engine's default (on)
  HY4_TP_P2P             env.HY4_TP_P2P        0 | 1: tensor parallel's direct card-to-card sums. Unset = the engine's
                                               default (on where every card reaches every other)
  VISION                 args: --vision off    on | off: the vision tower (the mmproj file in the pack). Unset = on,
                                               the engine's default when the pack has the tower. From v1.1.69 a picture
                                               borrows the prompt buffers, so off frees no VRAM
  THREADS                args: --cpu-threads   the CPU lane's threads (the experts VRAM doesn't hold are computed
                                               there, from RAM); whole number >= 1. Unset: half the CPUs this
                                               container may use, at least 1 (threads(), below)
  HY4_EG_POPULATE        env.HY4_EG_POPULATE   1 | 0: map the n-gram table (63 GB) into the page cache in the background
                                               after the load (1), or read each looked-up page from the disk at its
                                               first use (0, Maya's default: the table belongs on an SSD). Written into
                                               the config's env, which the server hands to the engine
  CONTEXT                args: --max-context   the cache's capacity, a whole number >= 4096 (the floor the other Maya
                                               recipes check). Unset: the entrypoint's default (262144); hy41_prepare.py
                                               writes it, this file only checks it

Nor SPEC_N: maya-hy4 sizes its drafts by itself (--draft is its bench's).

A new setting here needs its key's evidence in scripts/lib/profiles/engine-config-reads.json (where the pinned
server reads it): test-maya-hy41-config fails until it has some.

  hy41_settings.py validate     check the settings in the environment; exit 2 with the reason on a bad one
Python stdlib only, no Maya import: the launch-knob guard runs `validate` on the host.
"""
import os
import re
import sys

DEFAULT_EFFORT = "high"
DEFAULT_SAMPLING = {"temperature": 0.9, "top_p": 1.0}     # Tencent's card, as Maya's setup writes it
DEFAULT_NAME = "hy4.1-flash"
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")   # the club's level names: none, else the model's high
KV_FORMATS = ("auto", "f16", "q8")
ON_OFF = ("on", "off")
TP_SWITCHES = ("HY4_TP_GRAPH", "HY4_TP_P2P")
# The prompt rows for layout(), below: x 64 heads = 64,512, under the 65,535 CUDA takes in one launch dimension. Drop layout()
# once a pinned Maya fixes what it works around (docs/UPSTREAM.md, the mw00/project-maya rows). Re-test without it: prompts of about 1,200
# and 2,500 tokens on one card, the ANSWERS to prompts of 3,500 to 50,000 tokens on two and four, and on four the token
# probabilities against one card's (maya-hy4 --trace): the answers alone looked right there.
PROMPT_ROWS = 1008
DRAFT_LAYER = 25                     # the first layer DFly2.1 reads: it and all later ones go on the output head's card
MIN_CONTEXT = 4096                   # the floor the other Maya recipes check for the same engine flag


class Bad(ValueError):
    pass


def _env(name):
    v = os.environ.get(name, "")
    return v if v != "" else None


def _int(name, v, lo, hi=None):
    if not v.isdigit():
        raise Bad(f"{name}={v!r}: expected a whole number")
    n = int(v)
    if n < lo or (hi is not None and n > hi):
        raise Bad(f"{name}={v!r}: expected {lo}..{hi}" if hi is not None else f"{name}={v!r}: expected >= {lo}")
    return n


def _float(name, v, ok, rule):
    try:
        x = float(v)
    except ValueError:
        raise Bad(f"{name}={v!r}: expected a number ({rule})") from None
    if not ok(x):
        raise Bad(f"{name}={v!r}: expected {rule}")
    return x


def _choice(name, v, allowed):
    if v not in allowed:
        raise Bad(f"{name}={v!r}: expected one of {', '.join(allowed)}")
    return v


def _cpus():
    """The CPUs this process may use (its affinity: a container's or taskset's share)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def threads(cpus=None):
    """The CPU lane's default thread count: half the usable CPUs (as the other Maya recipes), at least 1."""
    cpus = _cpus() if cpus is None else cpus
    return max(1, len(cpus) // 2)


def context():
    """CONTEXT from the environment, checked; None when unset (the entrypoint's own default applies)."""
    v = _env("CONTEXT")
    return None if v is None else _int("CONTEXT", v, MIN_CONTEXT)


def layer_split(n):
    """LAYER_SPLIT for n cards: the first layer of each card after the first ("9,17,25" on four), or None. A compose sets it for
    a size whose experts don't all fit in VRAM on more than two cards: the engine would run tensor parallel with the CPU
    lane there, where drafting costs more than it saves (Maya-L on four 3090s: 30 / 19 tok/s with drafts, 62 / 54 without).
    A list for another number of cards is left out (MAYA_GPUS can name fewer)."""
    v = _env("LAYER_SPLIT")
    if v is None or n < 2:
        return None
    if not re.fullmatch(r"\d+(,\d+)*", v):
        raise Bad(f"LAYER_SPLIT={v!r}: expected each later card's first layer, such as 9,17,25")
    at = [int(x) for x in v.split(",")]
    if at != sorted(set(at)) or at[0] < 1 or at[-1] > DRAFT_LAYER:
        raise Bad(f"LAYER_SPLIT={v!r}: expected rising layers from 1 to {DRAFT_LAYER} (the drafter reads layers {DRAFT_LAYER} to 41 on one card)")
    return v if len(at) == n - 1 else None


def layout(n):
    """(engine args, config env): the cards' layout and prompt rows that keep Maya v1.2.41 right on long prompts, for n cards.
    Left to itself (--tp auto, its own chunk) it fails them, or answers as if it hadn't read them, with no error. All in
    src/hy4/hy4_model.cu, measured 2026-12-25 on 3090s (docs/engines/STRATA_MAYA.md has the numbers):
      one card, and two that split the layers: HY4_ATTN_SUB=1008. The attention launches a kernel (f16_to_f32_2d) over tokens x
        heads rows, past CUDA's 65,535 where a card holds all 64 heads, so a prompt whose last chunk is 1,024-1,536 or
        2,048-3,584 tokens fails. The setting cuts up only the attention, which costs less than a smaller --chunk;
      two cards: --tp 0, the same layer split without first trying tensor parallel: the buffer sizes of a try the engine gives up
        stay behind (sFFE, helper_only). HY4_TP_DOWN=0, no try with fewer cards, for the same reason on more;
      tensor parallel (more than two cards; two with HY4_TP_LANE on): --chunk 1008 with HY4_ATTN_SUB=504. A card's buffer for the
        experts' rows (sh16) holds only its even share of them, and on four cards most chunks send some card more, which overwrites
        the next buffer. An HY4_ATTN_SUB below the chunk puts one between them that tensor parallel doesn't use (wcache, 160
        MiB; at most 18 MiB runs over). Half the chunk exactly: the attention takes a chunk in halves here, and a smaller value
        makes ITS buffers too small (wrong answers, then a crash)."""
    split = layer_split(n)
    if split:
        return ["--tp", "0", "--layer-split", split], {"HY4_ATTN_SUB": str(PROMPT_ROWS)}
    lane = re.match(r"\s*[+-]?\d+", _env("HY4_TP_LANE") or "")      # (the engine reads it with atoi: other text is 0)
    if n > 2 or (n == 2 and lane and int(lane.group()) != 0):
        return ["--chunk", str(PROMPT_ROWS)], {"HY4_ATTN_SUB": str(PROMPT_ROWS // 2), "HY4_TP_DOWN": "0"}
    return (["--tp", "0"] if n == 2 else []), {"HY4_ATTN_SUB": str(PROMPT_ROWS)}


def drafting_on_cards(n, args, env):
    """(engine args, config env) that maya-hy4 (v1.2.41) needs to draft with DFly2 on n cards; nothing on one card or with
    drafting off. Measured 2026-12-25 on 3090s with Maya-XS:
      two cards (the layers split): the drafter runs only with the output head and the layers it reads (25 to 41) on one card.
        The engine puts the head on the first and those layers on the second, and says "decoding without drafts";
      more cards with LAYER_SPLIT: the same, so the head goes on the last card, which holds layers 25 to 41;
      more cards in tensor parallel: with its CUDA graphs on, the engine doesn't record what the drafter reads, so it hardly
        ever drafts (src/hy4/hy4_model.cu sets df.snap_p0 there only for a head outside the group)."""
    if n < 2 or "--dfly2" not in args:
        return [], {}
    if layer_split(n):
        return ["--main-gpu", str(n - 1)], {}
    return (["--main-gpu", "1"] if n == 2 else []), ({} if "HY4_TP_GRAPH" in env else {"HY4_TP_GRAPH": "0"})


def settings():
    """(config keys to set, sampling block, extra engine args, config env, notes) from the environment, checked."""
    keys, notes, args, env = {}, [], [], {}
    context()                                 # CONTEXT is checked here too: a bad value stops the boot
    layer_split(4)                            # and LAYER_SPLIT
    effort = _env("REASONING_EFFORT")
    if effort is not None:
        _choice("REASONING_EFFORT", effort, EFFORTS)
    level = "none" if effort == "none" else DEFAULT_EFFORT
    if effort not in (None, "none", "high"):
        notes.append(f"REASONING_EFFORT={effort}: Hy4.1-Flash thinks at high or not at all, so it runs at high")
    keys["reasoning_effort"] = level
    thinking = _env("ENABLE_THINKING")
    if thinking is not None:
        _choice("ENABLE_THINKING", thinking, ("true", "false"))
        if thinking == "false":
            if effort is not None and effort != "none":
                notes.append(f"ENABLE_THINKING=false wins over REASONING_EFFORT={effort}: thinking off")
            keys["reasoning_effort"] = "none"
    budget = _env("THINKING_BUDGET")
    if budget is not None:
        keys["thinking_budget"] = _int("THINKING_BUDGET", budget, 0)
    sampling = dict(DEFAULT_SAMPLING)
    for name, key, ok, rule in (
            ("TEMP", "temperature", lambda x: x >= 0, ">= 0 (0 = greedy)"),
            ("TOP_P", "top_p", lambda x: 0 < x <= 1, "0 < top_p <= 1"),
            ("MIN_P", "min_p", lambda x: 0 <= x <= 1, "0 <= min_p <= 1"),
            ("PRESENCE_PENALTY", "presence_penalty", lambda x: x >= 0, ">= 0"),
            ("REPEAT_PENALTY", "repetition_penalty", lambda x: x > 0, "> 0 (1 = off)")):
        v = _env(name)
        if v is not None:
            sampling[key] = _float(name, v, ok, rule)
    top_k = _env("TOP_K")
    if top_k is not None:
        sampling["top_k"] = _int("TOP_K", top_k, 1, 64)
    served = _env("SERVED_NAME")
    if served is not None:
        if any(c.isspace() for c in served):
            raise Bad(f"SERVED_NAME={served!r}: expected one name, without spaces")
        keys["model_name"] = served
    guard = _env("LOOP_GUARD")
    if guard is not None:
        keys["loop_guard"] = _choice("LOOP_GUARD", guard, ("true", "false")) == "true"
    kv = _env("KV")
    if kv is not None:
        args += ["--kv", _choice("KV", kv, KV_FORMATS)]
    drafting = _env("DRAFTING")
    if drafting is not None:
        _choice("DRAFTING", drafting, ON_OFF)
    if (drafting or "on") == "on":
        args += ["--dfly2"]
    vision = _env("VISION")
    if vision is not None:
        _choice("VISION", vision, ON_OFF)
    if vision == "off":
        args += ["--vision", "off"]
    n = _env("THREADS")
    if n is not None:
        args += ["--cpu-threads", str(_int("THREADS", n, 1))]
    else:
        n = threads()
        args += ["--cpu-threads", str(n)]
        notes.append(f"CPU lane: {n} threads (half the CPUs; THREADS sets it)")
    pop = _env("HY4_EG_POPULATE")
    if pop is not None:
        env["HY4_EG_POPULATE"] = _choice("HY4_EG_POPULATE", pop, ("0", "1"))
    for name in TP_SWITCHES:
        v = _env(name)
        if v is not None:
            env[name] = _choice(name, v, ("0", "1"))
    return keys, sampling, args, env, notes


def main(argv):
    if argv[1:] == ["validate"]:
        try:
            settings()
        except Bad as e:
            print(f"[maya-recipe] {e}", file=sys.stderr)
            return 2
        return 0
    print("usage: hy41_settings.py validate", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
