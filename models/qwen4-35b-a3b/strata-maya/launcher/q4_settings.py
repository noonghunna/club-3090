#!/usr/bin/env python3
"""club-3090's launch settings for Qwen4-35B-A3B on Project Maya's maya-qwen4moe, as q4_prepare.py writes them into the
run config at every boot.

The same shape as Inkling-2-Mini's ik2_settings.py, with Qwen4-35B-A3B's own defaults and levels: one serve/server.py
reads the same run-config keys for every engine. q4_prepare.py rewrites the config at each start, so a setting removed
is gone at the next boot. Maya's serve/server.py (the strata-maya-club3090 image, v1.2.0 on) reads:

  setting                config key            Maya's own rule
  REASONING_EFFORT       reasoning_effort      the level for requests that name none, written into the system turn as
                                               "Reasoning effort is set to X." (docs/QWEN4.md "The APIs"): off (also
                                               none, minimal), low, high (the model's own default) and max (xhigh);
                                               medium is read as high. club default high, as Maya's own setup writes it
                                               (tools/qwen4moe_setup.py DEFAULTS)
  ENABLE_THINKING=false  reasoning_effort      off: thinking off for requests that name no effort (wins over
                                               REASONING_EFFORT, with a note); true leaves the effort
  TEMP TOP_P             sampling.temperature  >= 0 / 0 < x <= 1; club defaults 1.0 / 0.95 (Qwen/Qwen4-35B-A3B's card,
                                               thinking mode, which Maya's setup writes)
  TOP_K MIN_P            sampling.top_k        a whole number >= 1 / 0..1; club defaults 20 / 0.0 (the same card)
  PRESENCE_PENALTY       sampling.presence_penalty   >= 0
  REPEAT_PENALTY         sampling.repetition_penalty > 0 (1 = off)
  SERVED_NAME            model_name            the name /v1/models reports; unset = qwen4-35b-a3b (the name every
                                               Qwen4-35B-A3B slug serves). One name, no spaces
  LOOP_GUARD             loop_guard            true | false: the server's loop guard; unset = Maya's own (on)
  KV                     args: --kv            q8 (Q8_0, Maya's default on the GPU) | f16
  DRAFTING               args: --drafting      auto (the default: maya-qwen4moe measures on its first start whether
                                               the model's own MTP block pays here and keeps the answer in its
                                               calibration file on the data volume) | on | off | mtp | lookup |
                                               mtp+lookup
  THREADS                args: --cpu-threads   the CPU lane's threads (the experts VRAM does not hold run there);
                                               a whole number >= 1. Unset: the engine's own choice
  VRAM_RESERVE_GB        args: --reserve-gb    GB of the card the engine's placement leaves free; club default 5.
                                               maya-qwen4moe (v1.2.5) fills "free less the reserve" with experts but
                                               does not count what it allocates later, so with no reserve it stops
                                               out of memory on a 24 GB card at any context (32K too); measured
                                               2026-12-07 on a 3090 with UD-Q4_K_XL: 4 starts at 262K but fails at
                                               131K, 5 and 6 start at both with MTP drafting. A number >= 0
  CONTEXT                args: --max-context   the cache's capacity, a whole number >= 4096 (the floor the other Maya
                                               recipes check). Unset: the entrypoint's default (262144; NOT 131072,
                                               Maya's own default, which gives NaN logits on long prompts on a 3090 in
                                               v1.2.5); q4_prepare.py writes it, this file only checks it

Not SPEC_N (the engine sizes its MTP drafts itself), not VISION (v1.2.5's GPU backend reads no pictures).

A new setting here needs its key's evidence in scripts/lib/profiles/engine-config-reads.json (where the pinned
server reads it).

  q4_settings.py validate     check the settings in the environment; exit 2 with the reason on a bad one
Python stdlib only, no Maya import: the launch-knob guard runs `validate` on the host.
"""
import os
import sys

DEFAULT_EFFORT = "high"
# tools/qwen4moe_setup.py DEFAULTS: Qwen/Qwen4-35B-A3B's card, thinking mode
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
DEFAULT_NAME = "qwen4-35b-a3b"
DEFAULT_KV = "q8"
DEFAULT_RESERVE_GB = 5.0                         # see VRAM_RESERVE_GB above
EFFORTS = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")   # docs/QWEN4.md "The APIs"
OFF = ("off", "none", "minimal")                 # the names Maya reads as thinking off for Qwen4
KV_FORMATS = ("q8", "f16")                       # maya-qwen4moe --kv (src/qwen4moe/q4_main.cpp)
DRAFTING = ("auto", "on", "off", "mtp", "lookup", "mtp+lookup")   # maya-qwen4moe --drafting
MIN_CONTEXT = 4096                               # the floor the other Maya recipes check for the same engine flag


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


def context():
    """CONTEXT from the environment, checked; None when unset (the entrypoint's own default applies)."""
    v = _env("CONTEXT")
    return None if v is None else _int("CONTEXT", v, MIN_CONTEXT)


def settings():
    """(config keys to set, sampling block, extra engine args, config env, notes) from the environment, checked."""
    keys, notes, args, env = {}, [], [], {}
    context()                                 # CONTEXT is checked here too: a bad value stops the boot
    effort = _env("REASONING_EFFORT")
    keys["reasoning_effort"] = DEFAULT_EFFORT if effort is None else _choice("REASONING_EFFORT", effort, EFFORTS)
    thinking = _env("ENABLE_THINKING")
    if thinking is not None:
        if _choice("ENABLE_THINKING", thinking, ("true", "false")) == "false":
            if effort is not None and effort not in OFF:
                notes.append(f"ENABLE_THINKING=false wins over REASONING_EFFORT={effort}: thinking off")
            keys["reasoning_effort"] = "off"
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
        sampling["top_k"] = _int("TOP_K", top_k, 1)
    served = _env("SERVED_NAME")
    if served is not None:
        if any(c.isspace() for c in served):
            raise Bad(f"SERVED_NAME={served!r}: expected one name, without spaces")
        keys["model_name"] = served
    guard = _env("LOOP_GUARD")
    if guard is not None:
        keys["loop_guard"] = _choice("LOOP_GUARD", guard, ("true", "false")) == "true"
    kv = _env("KV")
    args += ["--kv", DEFAULT_KV if kv is None else _choice("KV", kv, KV_FORMATS)]
    drafting = _env("DRAFTING")
    args += ["--drafting", "auto" if drafting is None else _choice("DRAFTING", drafting, DRAFTING)]
    n = _env("THREADS")
    if n is not None:
        args += ["--cpu-threads", str(_int("THREADS", n, 1))]
    r = _env("VRAM_RESERVE_GB")
    reserve = DEFAULT_RESERVE_GB if r is None else _float("VRAM_RESERVE_GB", r, lambda x: x >= 0, ">= 0 (GB)")
    args += ["--reserve-gb", f"{reserve:g}"]
    return keys, sampling, args, env, notes


def main(argv):
    if argv[1:] == ["validate"]:
        try:
            settings()
        except Bad as e:
            print(f"[maya-recipe] {e}", file=sys.stderr)
            return 2
        return 0
    print("usage: q4_settings.py validate", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
