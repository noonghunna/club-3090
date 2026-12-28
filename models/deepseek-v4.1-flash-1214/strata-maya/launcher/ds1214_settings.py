#!/usr/bin/env python3
"""club-3090's launch settings for DeepSeek-V4.1-Flash-1214 on Project Maya, as ds1214_prepare.py writes them into the
run config at every boot.

The 1017 recipe's ds4_settings.py (models/deepseek-v4.1-flash-1017/strata-maya/launcher/) with 1214's own defaults, as
Maya's setup writes them for its 1214 quants (maya.py write_config_ds4): the served name deepseek-v4.1-flash-1214, and
the sampling of each quant (maya_quants.py QUANT_SAMPLING: Maya-XS takes the web page's Balanced preset, Maya-S and
Maya-M DeepSeek's own). One serve/server.py reads the same run-config keys for every Maya engine (frontend.py's
effort_kwargs / deepseek_effort_kwargs). ds1214_prepare.py rewrites the config at each start, so a setting removed is
gone at the next boot. Maya's serve/server.py (the strata-maya-club3090 image, v1.2.23 on for all three quants) reads:

  setting                config key            Maya's own rule
  REASONING_EFFORT       reasoning_effort      none | low | high | max (frontend.py EFFORT: medium is high, xhigh is
                                               max); DeepSeek's template turns low / high / max into its 1-100
                                               effort level. club default high, as Maya's own setup writes it for
                                               DeepSeek (maya.py DS4_EFFORT). A request may name a level 1..100
                                               itself (frontend.py deepseek_effort_kwargs); the setting keeps the
                                               1017 recipe's words
  ENABLE_THINKING=false  reasoning_effort      none: the template answers in chat mode (wins over REASONING_EFFORT)
  THINKING_BUDGET        thinking_budget       tokens, 0 = none; unset = Maya's own
  TEMP TOP_P             sampling.temperature  >= 0 / 0 < x <= 1; club defaults by quant (TAG_SAMPLING below):
                                               Maya-XS 0.6 / 0.95 with top_k 20 and min_p 0, Maya-S and Maya-M
                                               DeepSeek's own 1.0 / 1.0
  TOP_K MIN_P            sampling.top_k        integer 1..64 / 0..1
  PRESENCE_PENALTY       sampling.presence_penalty   >= 0
  REPEAT_PENALTY         sampling.repetition_penalty > 0 (1 = off)
  SERVED_NAME            model_name            the name /v1/models reports; unset = deepseek-v4.1-flash-1214. One
                                               name, no spaces
  LOOP_GUARD             loop_guard            true | false: the server's loop guard (serve/loop_guard.py); unset =
                                               Maya's own (on)
  THREADS                args: --cpu-threads   the CPU lane's threads (the experts VRAM doesn't hold are computed
                                               there, from RAM); whole number >= 1. Unset: half the CPUs this
                                               container may use, at least 1 (threads(), below)
  MMAP_EXPERTS           args: --mmap-experts  auto | on | off: the CPU lane's experts read in place from the files
                                               (on), copied into RAM (off), or copied when they all fit (auto,
                                               maya-ds4's default). maya-ds4 reads any other word as auto, so this
                                               file refuses one. Unset: Maya's own (auto)
  CONTEXT                args: --max-context   KV capacity, a whole number >= 4096. Unset: the entrypoint's default;
                                               ds1214_prepare.py writes it, this file only checks it

KV is not one of them: maya-ds4 has no --kv (its latent cache is fp16). Nor SPEC_N: DSpark's block length comes from
the pack's geometry (ds4.txt dspark_block_size), and maya-ds4 has no depth flag.

A new setting here needs its key's evidence in scripts/lib/profiles/engine-config-reads.json (where the pinned
server reads it): test-maya-ds1214-config fails until it has some.

  ds1214_settings.py validate     check the settings in the environment; exit 2 with the reason on a bad one
Python stdlib only, no Maya import: the launch-knob guard runs `validate` on the host.
"""
import os
import sys

DEFAULT_EFFORT = "high"
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 1.0}      # DeepSeek's own, as Maya's setup writes it (DS4_SAMPLING)
# A quant's own sampling, as Maya's setup writes it (maya_quants.py QUANT_SAMPLING, keyed by the setup's ds4_quant):
# the owner set Maya-XS's to the web page's Balanced preset (15 Dec 2026); Maya-S and Maya-M keep DeepSeek's own
TAG_SAMPLING = {"1214-maya-xs": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}}
DEFAULT_NAME = "deepseek-v4.1-flash-1214"
EFFORTS = {"none": "none", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
MIN_CONTEXT = 4096                   # the floor the Strata recipe checks for the same engine flag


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


def _cpus():
    """The CPUs this process may use (its affinity: a container's or taskset's share)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def threads(cpus=None):
    """The CPU lane's default thread count: half the usable CPUs (nproc / 2), at least 1 - the 1017 recipe's rule."""
    cpus = _cpus() if cpus is None else cpus
    return max(1, len(cpus) // 2)


def context():
    """CONTEXT from the environment, checked; None when unset (the entrypoint's own default applies)."""
    v = _env("CONTEXT")
    return None if v is None else _int("CONTEXT", v, MIN_CONTEXT)


def effort():
    """REASONING_EFFORT from the environment, checked: the run config's value, or None when unset."""
    v = _env("REASONING_EFFORT")
    if v is None:
        return None
    if v not in EFFORTS:
        raise Bad(f"REASONING_EFFORT={v!r}: expected none, low, high, max (or medium / xhigh, which Maya runs as "
                  f"high / max)")
    return EFFORTS[v]


def settings(tag=None):
    """(config keys to set, sampling block, extra engine args, notes) from the environment, checked. tag: the quant
    (1214-maya-xs, 1214-maya-s, 1214-maya-m), which picks the default sampling."""
    keys, notes, args = {}, [], []
    context()                                 # CONTEXT is checked here too: a bad value stops the boot
    level = effort()
    keys["reasoning_effort"] = level if level is not None else DEFAULT_EFFORT
    thinking = _env("ENABLE_THINKING")
    if thinking is not None:
        if thinking not in ("true", "false"):
            raise Bad(f"ENABLE_THINKING={thinking!r}: expected true or false")
        if thinking == "false":
            if level is not None and level != "none":
                notes.append(f"ENABLE_THINKING=false wins over REASONING_EFFORT={_env('REASONING_EFFORT')}: "
                             "thinking off")
            keys["reasoning_effort"] = "none"
    budget = _env("THINKING_BUDGET")
    if budget is not None:
        keys["thinking_budget"] = _int("THINKING_BUDGET", budget, 0)
    sampling = dict(TAG_SAMPLING.get(tag, DEFAULT_SAMPLING))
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
        if guard not in ("true", "false"):
            raise Bad(f"LOOP_GUARD={guard!r}: expected true or false")
        keys["loop_guard"] = guard == "true"
    mode = _env("MMAP_EXPERTS")
    if mode is not None:
        if mode not in ("auto", "on", "off"):
            raise Bad(f"MMAP_EXPERTS={mode!r}: expected auto, on or off")
        args += ["--mmap-experts", mode]
    n = _env("THREADS")
    if n is not None:
        args += ["--cpu-threads", str(_int("THREADS", n, 1))]
    else:
        n = threads()
        args += ["--cpu-threads", str(n)]
        notes.append(f"CPU lane: {n} threads (half the CPUs; THREADS sets it)")
    return keys, sampling, args, notes


def main(argv):
    if argv[1:] == ["validate"]:
        try:
            settings()
        except Bad as e:
            print(f"[maya-recipe] {e}", file=sys.stderr)
            return 2
        return 0
    print("usage: ds1214_settings.py validate", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
