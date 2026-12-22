#!/usr/bin/env python3
"""club-3090's launch settings for NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview) on Project Maya's maya-nemochonk, as
nc_prepare.py writes them into the run config at every boot.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
(maya-nemochonk is under the Project Maya Attribution License 1.0; this launcher is club-3090's, MIT.)

The same shape as Qwen4-35B-A3B's q4_settings.py (maya-qwen4moe, the same generation of Maya engine), with NemoChonk's
own defaults and levels. nc_prepare.py rewrites the config at each start, so a setting removed is gone at the next boot.
Maya's serve/server.py (the strata-maya-club3090 image, v1.2.35 on: the first with maya-nemochonk) reads:

  setting                config key            Maya's own rule
  REASONING_EFFORT       reasoning_effort      the level for requests that name none: low, high (the model's own
                                               default) or max (serve/frontend.py ChatTemplate.thinking_levels for
                                               NemoChonk). medium is read as high and xhigh as max (frontend.py EFFORT).
                                               NemoChonk always thinks: none / off / minimal run as low, its lightest
                                               (ChatTemplate.effort_shown), and the launcher writes low for them, with
                                               a note. club default high, as Maya's own setup writes it
                                               (maya_quants.py MODEL_DEFAULTS["nemochonk"])
  ENABLE_THINKING=false  reasoning_effort      low (the same rule: no off switch), with a note; true leaves the effort
  TEMP TOP_P             sampling.temperature  >= 0 / 0 < x <= 1; club defaults 1.0 / 1.0 (mistralai's card, which
                                               Maya's setup writes: MODEL_DEFAULTS["nemochonk"])
  TOP_K MIN_P            sampling.top_k        a whole number >= 1 (unset: none) / 0..1 (club default 0.005, the same
                                               card)
  PRESENCE_PENALTY       sampling.presence_penalty   >= 0
  REPEAT_PENALTY         sampling.repetition_penalty > 0 (1 = off)
  SERVED_NAME            model_name            the name /v1/models reports; unset = nemochonk-nano-95b-a7b, the
                                               model id (Maya's own setup says nemochonk-nano-95b; the club's routes
                                               and omp's effort overrides are named by the model id). One name, no
                                               spaces
  LOOP_GUARD             loop_guard            true | false: the server's loop guard; unset = Maya's own (on)
  KV                     args: --kv            auto (Maya's setup's choice: f16 up to 512K positions, then Q8 in place;
                                               the indexer keys stay f16) | f16 | q8
  DRAFTING               args: --drafting      auto | on | off | mtp | lookup | mtp+lookup (maya-nemochonk --drafting;
                                               the MTP block is in the quant's own GGUF). Unset: auto, on any number
                                               of cards. On one card that is club-3090's choice from its A/B on a
                                               3090 for each quant (code +17.5% / +6.4% / +19.6% for Maya-S / M / L,
                                               prompts -4%), against Maya's setup's rule (maya.py
                                               nemochonk_default_drafting): off on one card under 60 GB (verifying
                                               drafts multiplies the experts' RAM -> VRAM copies); off restores it
  THREADS                args: --cpu-threads   the CPU lane's threads (the experts VRAM does not hold run there); a
                                               whole number >= 1. Unset: the engine's own (its physical cores)
  VRAM_RESERVE_GB        args: --reserve-gb    GB of each card the engine's placement leaves free; a number >= 0.
                                               Unset: the engine's own (Maya's setup passes none on CUDA)
  CONTEXT                args: --max-context   the cache's capacity, a whole number >= 4096 (the floor the other Maya
                                               recipes check). Unset: the entrypoint's default (262144; Maya's own
                                               setup defaults to 32768 and offers up to 1M); nc_prepare.py writes it,
                                               this file only checks it

Not SPEC_N (the engine sizes its MTP drafts itself), not VISION: the projector is passed (--mmproj) as Maya's setup
passes it unless --no-vision, and Maya's CHANGELOG (v1.2.23) has it "loaded on demand with zero persistent VRAM
between" pictures (docs/MEMORY.md: "vision on demand, 0 GiB resident").

A new setting here needs its key's evidence in scripts/lib/profiles/engine-config-reads.json (where the pinned
server reads it).

  nc_settings.py validate     check the settings in the environment; exit 2 with the reason on a bad one
Python stdlib only, no Maya import: the launch-knob guard runs `validate` on the host.
"""
import os
import sys

DEFAULT_EFFORT = "high"
# maya_quants.py MODEL_DEFAULTS["nemochonk"]: mistralai/NemoChonk-Nano-95B-A7B-Preview's card ("Recommended sampling")
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
# the model id, as in every Maya launcher but GLM's: the gateway's routes and omp's effort overrides are named from it
DEFAULT_NAME = "nemochonk-nano-95b-a7b"
DEFAULT_KV = "auto"
# the words the server takes (frontend.py EFFORT) -> the level NemoChonk runs (ChatTemplate.effort_shown)
EFFORTS = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
           "xhigh": "max", "max": "max"}
KV_FORMATS = ("auto", "f16", "q8")               # maya-nemochonk --kv (f32 too: not offered)
DRAFTING = ("auto", "on", "off", "mtp", "lookup", "mtp+lookup")   # maya-nemochonk --drafting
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


# Quants that draft on ONE card by club-3090's own measurement, against Maya's setup's rule (off on one card under
# 60 GB). One 3090 at 230 W, one boot per arm, bench.sh then verify-full (passes either way), prompts -4% with drafting:
#   nemochonk-maya-s (2026-12-21): decode 95.95 / 96.67 off -> 99.32 / 113.60 auto (code +17.5%, narrative in the noise)
#   nemochonk-maya-m (2026-12-22): 78.13 / 79.60 -> 78.15 / 84.68 (code +6.4%, narrative +0%), +1.8 GB of host RAM
#   nemochonk-maya-l (2026-12-22): 70.95 / 72.07 -> 79.54 / 86.18 (narrative +12.1%, code +19.6%), +2.6 GB of host RAM
DRAFT_ON_ONE_GPU = ("nemochonk-maya-s", "nemochonk-maya-m", "nemochonk-maya-l")


def default_drafting(n_gpus, tag=None):
    """Auto on two or more cards and for the quants in DRAFT_ON_ONE_GPU; otherwise Maya's setup's rule for CUDA cards
    under 60 GB (maya.py nemochonk_default_drafting): off on one."""
    return "auto" if n_gpus > 1 or tag in DRAFT_ON_ONE_GPU else "off"


def settings(n_gpus=1, tag=None):
    """(config keys to set, sampling block, extra engine args, notes) from the environment, checked. n_gpus and tag
    (the quant's setup id, nemochonk-maya-s ...): what picks the default drafting."""
    keys, notes, args = {}, [], []
    context()                                 # CONTEXT is checked here too: a bad value stops the boot
    effort = _env("REASONING_EFFORT")
    if effort is None:
        keys["reasoning_effort"] = DEFAULT_EFFORT
    else:
        keys["reasoning_effort"] = EFFORTS[_choice("REASONING_EFFORT", effort, tuple(EFFORTS))]
        if effort in ("none", "off", "minimal"):
            notes.append(f"REASONING_EFFORT={effort}: NemoChonk always thinks; it runs at low, its lightest level")
    thinking = _env("ENABLE_THINKING")
    if thinking is not None:
        if _choice("ENABLE_THINKING", thinking, ("true", "false")) == "false":
            notes.append("ENABLE_THINKING=false: NemoChonk always thinks; effort low, its lightest level"
                         + (f" (wins over REASONING_EFFORT={effort})" if effort is not None and EFFORTS[effort] != "low"
                            else ""))
            keys["reasoning_effort"] = "low"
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
    args += ["--drafting",
             default_drafting(n_gpus, tag) if drafting is None else _choice("DRAFTING", drafting, DRAFTING)]
    n = _env("THREADS")
    if n is not None:
        args += ["--cpu-threads", str(_int("THREADS", n, 1))]
    r = _env("VRAM_RESERVE_GB")
    if r is not None:
        args += ["--reserve-gb", f"{_float('VRAM_RESERVE_GB', r, lambda x: x >= 0, '>= 0 (GB)'):g}"]
    return keys, sampling, args, notes


def main(argv):
    if argv[1:] == ["validate"]:
        try:
            settings()
        except Bad as e:
            print(f"[maya-recipe] {e}", file=sys.stderr)
            return 2
        return 0
    print("usage: nc_settings.py validate", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
