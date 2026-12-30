#!/usr/bin/env python3
"""Render the LiteLLM config the gateway ACTUALLY serves, from what is running.

See scripts/lib/litellm-sync.sh for the full rationale. In short:

  config.yaml          tracked CATALOG view — one canonical slug per model,
                       port-pinned, registry-derived. Right for a file in git.
  config.runtime.yaml  gitignored RUNTIME view — what the container mounts,
                       rendered from endpoints that actually answered.

The catalog view cannot be what a gateway serves: its route for a model names
ONE slug's default_port, so running a sibling slug for that model advertises a
model on a port with nothing behind it, and 13 of 22 models have no route at all.
Both failures are silent — the model list looks populated either way.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import ipaddress
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from typing import NamedTuple

try:                                    # run as a file from scripts/lib (litellm-sync.sh)
    import litellm_local
    import club_config
    import steering
except ImportError:                     # imported as scripts.lib.litellm_sync
    from scripts.lib import litellm_local
    from scripts.lib import club_config
    from scripts.lib import steering

BEGIN = "  # === BEGIN GENERATED LOCAL BLOCK"
END = "  # === END GENERATED LOCAL BLOCK ==="
LOCAL_BEGIN = "  # === BEGIN THIS RIG'S OWN ROUTES — {src} (not tracked) ==="
# Every runtime view carries this in its generated block. A file without it is not ours to rewrite (#1945).
RUNTIME_MARKER = "RUNTIME VIEW, rendered by scripts/lib/litellm-sync.sh"
LOCAL_END = "  # === END THIS RIG'S OWN ROUTES ==="


def registry_variants(root: str) -> list[dict]:
    try:
        out = subprocess.run(
            ["bash", os.path.join(root, "scripts/lib/registry-emit.sh"), "--json"],
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        ).stdout
        return json.loads(out).get("variants", [])
    except Exception:
        return []


def registry_ports(variants: list[dict]) -> list[int]:
    """Every port the catalog owns. These are the ONLY ports this sync probes,
    and the only ones it may prune — see PRUNE SCOPE in the wrapper."""
    return sorted({v["port"] for v in variants if v.get("port")})


# A live route: port, served id, context window or None; whether Claude Code's
# /v1/messages goes to the engine's own Anthropic endpoint — see serves_messages;
# whether the engine serves /v1/responses itself — see serves_responses; and the
# key the server requires — "" for a keyless engine, see engine_key_for_port.
class Live(NamedTuple):
    port: int
    model: str
    ctx: "int | None"
    native_messages: bool
    responses: bool
    key: str
    # The engine's own output ceiling, tri-state: -1 = it explicitly declared
    # "no cap" (null), a positive int = its declared cap, None = it never said.
    out_cap: "int | None" = None
    # The steering vector this server has loaded (QEngine), "" without one: the model
    # gets a second route that uses it — see steered_route.
    steer: str = ""


def bearer(req: urllib.request.Request, key: str) -> urllib.request.Request:
    """The Bearer header on a probe request, when a key applies. Keyless stays
    keyless — exactly the request shape as before (#1794)."""
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    return req


def get_models(port: int, key: str) -> list[dict]:
    """The /v1/models listing, with the Bearer header when a key applies.
    Raises urllib.error.HTTPError — a 401 is the signal to go find the key."""
    req = bearer(urllib.request.Request(f"http://127.0.0.1:{port}/v1/models"), key)
    with urllib.request.urlopen(req, timeout=2) as r:
        return json.load(r).get("data") or []


def probe(port: int, declared_budget: int = 0) -> list[Live]:
    """Ask the server what it serves. Names come from /v1/models, NOT from the
    registry's `served_name`: 72 of 138 variants do not declare one, so a
    registry-derived name would have nothing to emit for half the catalog.
    vLLM and SGLang also report the booted `max_model_len` there — the real
    context window of THIS boot.
    tabbyAPI is the exception: with auth disabled every caller is admin, and an
    admin /v1/models lists every directory under --model-dir (other engines'
    weights, .cache) — a request naming one silently runs the loaded model.
    Its names come from /v1/model, the loaded model only.
    A server that requires a key (Strata 0.2+ answers nothing but GET /health
    without one) 401s the keyless first try; the key is then resolved from the
    server's own container (see engine_key_for_port) and the probe retried once
    with it as a Bearer header — without the retry, a keyed Strata slug
    renders no route at all (#1794). The key rule is Strata's (the
    container's API_KEY, else STRATA_API_KEY): a keyed engine of another kind
    resolves no key and renders no route, the way a dead port does — the
    runtime view never advertises a model it cannot serve. A keyless engine
    pays one keyless request, exactly as before."""
    key = ""
    try:
        data = get_models(port, "")
    except urllib.error.HTTPError as e:
        if e.code != 401:
            return []
        key = engine_key_for_port(port)
        if not key:
            return []
        try:
            data = get_models(port, key)
        except Exception:
            return []
    except Exception:
        return []
    try:
        owned_by = next((str(m["owned_by"]) for m in data if m.get("owned_by")), "")
        kind = engine_kind_from_owned_by(owned_by)
        if kind == "exllamav3":
            data = loaded_model(port) or data
        steer = loaded_vector(port) if kind == "qengine" else ""
        first_id = next((str(m["id"]) for m in data if m.get("id")), "")
        native = (serves_messages(port, first_id, key, declared_budget)
                  if first_id else False)
        responses = serves_responses(port, key)
        out: list[Live] = []
        for m in data:
            if not m.get("id"):
                continue
            ml = m.get("max_model_len")
            ml = int(ml) if isinstance(ml, int) and ml > 0 else None
            if ml is None:
                ml = llamacpp_ctx(port, key)   # llama.cpp reports its window on /props instead
            # `max_output_tokens: null` is a declaration ("no server-side cap"),
            # which is not the same as the field being absent: vLLM and SGLang omit
            # it and DO reject prompt + max_tokens > max_model_len, so they must keep
            # the conservative advertised cap. Send -1 for the explicit null.
            oc = m.get("max_output_tokens")
            if "max_output_tokens" in m and oc is None:
                out_cap: "int | None" = -1
            elif isinstance(oc, int) and oc > 0:
                out_cap = int(oc)
            else:
                out_cap = None
            out.append(Live(port, m["id"], ml, native, responses, key, out_cap, steer))
        return out
    except Exception:
        return []


def loaded_model(port: int) -> list[dict]:
    """tabbyAPI's /v1/model (singular): the loaded model, as a one-entry list.
    Empty when the endpoint is missing or answers without an id, so the caller
    keeps the /v1/models listing."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/model", timeout=2) as r:
            m = json.load(r)
    except Exception:
        return []
    return [m] if isinstance(m, dict) and m.get("id") else []


def engine_kind_from_owned_by(owned_by: str) -> str:
    """The engine family, decided by scripts/lib/engine-kind.sh (#1282) — never here."""
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine-kind.sh")
    try:
        out = subprocess.run(
            ["bash", "-c", 'source "$1" && engine_kind_from_owned_by "$2"', "_", lib, owned_by],
            capture_output=True, text=True, encoding="utf-8", timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def engine_key_for_port(port: int) -> str:
    """The key the server on this port requires, when it has one — resolved by
    the repo's own helpers, never by a copy of their rules here:
    club-containers.sh's club_container_for_url answers WHICH container
    publishes this URL (the one answer, #1584), and engine-auth.sh's
    club_engine_api_key answers WHICH key that container needs (the one rule).
    Called lazily — only after a keyless probe was refused — so a rig with
    only keyless engines pays nothing (#1794).
    ENGINE_API_KEY — engine-auth.sh's override for a remote URL= with no
    container here — is stripped from the helpers' environment: this probe
    only ever asks 127.0.0.1, where the container decides, so a saved
    override must never answer for a local port.
    TEST SEAM: C3_LITELLM_FAKE_ENGINE_KEYS="8018=key,..." substitutes the
    container lookup wholesale — env-only, for tests, not operators."""
    fake = os.environ.get("C3_LITELLM_FAKE_ENGINE_KEYS")
    if fake is not None:
        for item in fake.split(","):
            p, _, k = item.partition("=")
            if p.strip() == str(port):
                return k
        return ""
    lib = os.path.dirname(os.path.abspath(__file__))
    # The probe is never a remote URL=, so engine-auth.sh's first precedence
    # (ENGINE_API_KEY, meant for exactly that) must not reach its helpers:
    # run both without it, or a saved override answers for any local port
    # that 401s — keyed engine of another kind or not.
    env = {k: v for k, v in os.environ.items() if k != "ENGINE_API_KEY"}
    try:
        out = subprocess.run(
            ["bash", "-c", 'source "$1" && club_container_for_url "http://127.0.0.1:${2}"',
             "_", os.path.join(lib, "club-containers.sh"), str(port)],
            capture_output=True, text=True, encoding="utf-8", timeout=15, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    container = out.stdout.strip()
    if not container:
        return ""
    try:
        out = subprocess.run(
            ["bash", "-c", 'source "$1" && club_engine_api_key "$2"',
             "_", os.path.join(lib, "engine-auth.sh"), container],
            capture_output=True, text=True, encoding="utf-8", timeout=15, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def count_tokens(port: int, model: str, body: dict, key: str = "") -> "int | None":
    """Anthropic /v1/messages/count_tokens: renders the prompt, generates nothing."""
    req = bearer(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/messages/count_tokens",
        data=json.dumps({"model": model, **body}).encode(),
        headers={"content-type": "application/json"},
    ), key)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            n = json.load(r).get("input_tokens")
    except Exception:
        return None
    return n if isinstance(n, int) else None


def anthropic_call(port: int, model: str, messages: list, key: str = "",
                   max_tokens: int = 8, timeout: int = 30) -> "dict | None":
    """POST /v1/messages, parsed. None on any failure."""
    req = bearer(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/messages",
        data=json.dumps({"model": model, "max_tokens": max_tokens, "messages": messages}).encode(),
        headers={"content-type": "application/json"},
    ), key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except Exception:
        return None


def serves_anthropic(port: int, model: str, key: str = "",
                     declared_budget: int = 0) -> bool:
    """Whether the engine answers Anthropic /v1/messages itself, with a real
    message. Measured on THIS boot, because LiteLLM's own translation is not
    equivalent: through the Responses bridge Strata answers with a text block
    only, thinking dropped, streaming and non-streaming alike (measured 2026-11-15:
    blocks=['text'], thinking_len=0 against 116/304 chars from its own endpoint at
    effort low/xhigh); through the chat-completions bridge QEngine answered a
    non-streaming request with `content: []` — the #1520 gap recorded under
    RESPONSES_BRIDGE. Both engines answer /v1/messages themselves, with a thinking
    block and a text block.
    A tiny generation is the only honest test. The empty-body 400-vs-404 trick
    serves_responses uses cannot tell a working endpoint from one that answers
    with empty content, and empty content is exactly the failure this avoids.
    The probe is 8 tokens; the full classification can spend up to four
    generations per live port per render (the 8-token probe, one 512-token
    retry, and two ~20-token count_tokens calls in keeps_system_in_place) —
    still once per render, still cheap. A thinking engine can spend that
    whole budget inside its thinking block and answer with no text at all — a
    budget artifact, not a dead endpoint. Two rules decide what the envelope
    means (#2055 review it5-3):
      - a route whose compose declares a default thinking budget bigger than
        the retry's 512 (bucko's CLUB3090_DEFAULT_THINKING_TOKEN_BUDGET,
        16,384) gets the thinking-only envelope accepted as native on the
        first probe: the knob guarantees text once the reasoning reaches the
        declared budget, and LiteLLM's translation never produces a thinking
        block (measured 2026-11-15: text-only, thinking dropped) — so the
        envelope is proof of native serving;
      - without such a knob, ONE retry at 512: text there → native; an
        endpoint with no text at either budget is classified translated.
        The boundary this accepts (#2055 review it7-7): a route whose
        default-effort thinking exceeds BOTH budgets on the trivial probe
        prompt — the flash-next strata/vllm routes run the template's xhigh
        with no knob — loses the reasoning the passthrough exists to
        preserve, and Claude Code's own max_tokens is far larger, so text
        WOULD appear for it. The translation always answers with text, so
        Claude Code keeps working either way; the reasoning loss is the
        accepted cost of a probe that must stay cheap (an 8-token probe, up
        to four generations per live port per render) until a heavier probe
        is justified. test 16's
        "think" stub pins exactly this classification."""
    probe = anthropic_call(
        port, model, [{"role": "user", "content": "Reply with the single word OK."}], key)
    if not (isinstance(probe, dict) and probe.get("type") == "message"):
        return False
    if (isinstance(probe.get("content"), list)
            and any(b.get("type") == "text" and b.get("text") for b in probe["content"])):
        return True
    if (isinstance(probe.get("content"), list)
            and any(b.get("type") == "thinking" for b in probe["content"])
            and declared_budget > 512):
        return True
    body = anthropic_call(
        port, model, [{"role": "user", "content": "Reply with the single word OK."}],
        key, max_tokens=512, timeout=90)
    return (isinstance(body, dict) and body.get("type") == "message"
            and isinstance(body.get("content"), list)
            and any(b.get("type") == "text" and b.get("text") for b in body["content"]))


def serves_messages(port: int, model: str, key: str = "",
                    declared_budget: int = 0) -> bool:
    """Whether the gateway should hand Claude Code's Anthropic /v1/messages to the
    engine's own endpoint instead of translating it. Both must hold:
      - the engine answers /v1/messages itself (serves_anthropic). NOT the engine's
        name: the check was an allowlist of SGLang and vLLM — the two originally
        checked with the Claude Code CLI — and it silently cost every other engine
        its reasoning. QEngine and Strata both serve the endpoint and both were
        excluded; Strata reports no `owned_by` at all, so no family rule could
        have found it.
      - the endpoint keeps a mid-conversation `system` message where it is.
        Claude Code sends one every turn. An endpoint that moves it into the
        leading system block changes the front of the prompt each turn, and the
        whole conversation after the system prompt is re-prefilled (vLLM v0.30.0
        without `--chat-template`: new tokens per turn grew 7.8K → 9.9K → 12.8K
        over three turns, against 2.9K). count_tokens tells the two apart without
        generating anything: moved, the message renders exactly like the same text
        appended to the top-level system prompt; kept in place, it adds its own
        turn markers. An endpoint without count_tokens (Project Maya 404s it)
        gets the same question answered by its prompt cache instead
        (keeps_system_in_place). A server without the endpoint (an older build)
        fails the request and stays on LiteLLM's translation, which still works.
    vLLM v0.30.0 keeps the message in place only when started with
    `--chat-template` — it tests the flag, not the template it loaded; our Qwen3.8
    composes pass it. vllm#58754 fixes the check (docs/UPSTREAM.md).
    QEngine and Strata pass the count_tokens check as served here (measured
    2026-11-15: inline 59 vs merged 55, and 71 vs 65), and hold up under the
    Claude Code sequence on their own endpoint: thinking blocks out, a replayed
    thinking block answered from, `tool_use` with `stop_reason: tool_use`, prefix
    reuse reported (QEngine `cache_read_input_tokens: 1585` on the follow-up).
    Project Maya passes the cache-based one (keeps_system_in_place).
    End-to-end coverage under the Claude Code CLI, on the engine's OWN endpoint:
    SGLang and vLLM (the two the old allowlist was built from), QEngine and
    Strata (2026-11-15, the sequence above). Project Maya's gate is the
    cache-based probe — it has not been through the CLI here. The probe is
    behaviour-based, so llama.cpp (which serves both /v1/messages and
    count_tokens), TabbyAPI and bucko can pass it too; none of the three has
    been through the CLI on this rig — a pass means the endpoint answers and
    keeps `system` in place, not a verified agentic session on that engine.
    """
    if not serves_anthropic(port, model, key, declared_budget):
        return False
    turns = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    inline = count_tokens(port, model, {"system": "Be brief.", "messages": [
        turns[0], {"role": "system", "content": "Env: linux"}, turns[1]]}, key)
    merged = count_tokens(port, model, {"system": [
        {"type": "text", "text": "Be brief."}, {"type": "text", "text": "Env: linux"}], "messages": turns}, key)
    if inline is not None and merged is not None:
        return inline > merged + 1
    return keeps_system_in_place(port, model, key)


def keeps_system_in_place(port: int, model: str, key: str = "") -> bool:
    """The placement half of serves_messages for an endpoint without
    count_tokens: Project Maya answers /v1/messages for real and 404s
    /v1/messages/count_tokens, so the cheap probe cannot run. The prompt cache
    answers the same question: a follow-up that only APPENDS a mid-array system
    message must hit the cache on the front it did not touch, while an endpoint
    that merges the message into the leading system block rewrites the front and
    misses. Measured on maya-s24 2026-11-15: the follow-up reports
    cache_read_input_tokens 1561 against a 1562-token front. Two 20-token
    generations, only on engines that lack count_tokens; an engine that reports
    no cache accounting at all fails this and keeps LiteLLM's translation."""
    long = "Background: " + ("The atmosphere scatters short wavelengths. " * 220)
    base = [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": long + "\n\nReply OK."}]
    follow = base + [{"role": "assistant", "content": "OK."},
                     {"role": "system", "content": "Env: linux"},
                     {"role": "user", "content": "Say DONE."}]
    first = anthropic_call(port, model, base, key, max_tokens=20, timeout=60)
    second = anthropic_call(port, model, follow, key, max_tokens=20, timeout=60)
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    front = (first.get("usage") or {}).get("input_tokens") or 0
    cached = (second.get("usage") or {}).get("cache_read_input_tokens") or 0
    return bool(front) and cached > front // 2


def loaded_vector(port: int) -> str:
    """The steering vector a QEngine server has loaded, for the model's steered route: the
    server's default, or the only one there is. "" for none, and for several with no default
    (QE_STEERING / QE_STEER_DIR by hand), where a name would be a guess. Nothing it meets
    may cost the model its own route (probe), so any surprise is "" too."""
    try:
        state = steering.served_state(f"http://127.0.0.1:{port}")
    except Exception:
        return ""
    if state is None:
        return ""
    default, names = state
    return default or (names[0] if len(names) == 1 else "")


def serves_responses(port: int, key: str = "") -> bool:
    """Whether the engine serves the Responses API itself. omp talks Responses to
    every gateway route, and LiteLLM turns Claude Code's /v1/messages into a
    Responses call too; both are forwarded to the engine's /v1/responses as-is.
    tabbyAPI has no such endpoint: it 404s, and LiteLLM then cools the whole
    model group down for 5 s — chat completions included (#1520).
    An empty body costs no generation: an engine with the endpoint rejects it
    (SGLang: 400, missing `input`), one without it answers 404 for the path.
    Only a 404 counts as absent. Anything else — including no answer — keeps
    today's route, because bridging an engine that has the endpoint would move
    omp off the wire whose prefix reuse docs/CODING_AGENTS.md measures."""
    req = bearer(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/responses", data=b"{}",
        headers={"content-type": "application/json"},
    ), key)
    try:
        with urllib.request.urlopen(req, timeout=2):
            return True
    except urllib.error.HTTPError as e:
        return e.code != 404
    except Exception:
        return True


def llamacpp_ctx(port: int, key: str = "") -> "int | None":
    """llama.cpp's runtime context window (/props n_ctx); None anywhere else."""
    try:
        req = bearer(urllib.request.Request(f"http://127.0.0.1:{port}/props"), key)
        with urllib.request.urlopen(req, timeout=2) as r:
            props = json.load(r)
    except Exception:
        return None
    gen = props.get("default_generation_settings") or {}
    for v in (props.get("n_ctx"), gen.get("n_ctx")):
        if isinstance(v, int) and v > 0:
            return v
    return None


def live_routes(ports: list[int],
                budgets: "dict[int, int] | None" = None) -> list[Live]:
    # TEST SEAM. Probing real sockets makes a gate depend on whatever the rig
    # happens to be serving, which is neither deterministic nor reproducible on
    # a contributor's machine. `C3_LITELLM_FAKE_LIVE="8182=a,8091=b"` substitutes
    # the probe result wholesale; `8113=qwen@262144` adds the context window,
    # a trailing `+messages` marks a server that serves /v1/messages itself,
    # `+noresponses` one without /v1/responses, `+keyed=<key>` one that requires
    # that key, and `+outcap=none|<n>` the output ceiling the engine declares in
    # its own /v1/models — `none` for the explicit null QEngine sends, a number to
    # pin an engine that reports one, and `+steer=<vector>` a loaded steering vector
    # (flags combine: `+messages+noresponses+keyed=k+outcap=none`).
    # Deliberately env-only and undocumented in --help: it is for tests, not
    # operators.
    fake = os.environ.get("C3_LITELLM_FAKE_LIVE")
    if fake is not None:
        out: list[Live] = []
        for item in fake.split(","):
            if "=" in item:
                p, rest = item.split("=", 1)
                rest, *flags = rest.split("+")
                flags = {f.strip() for f in flags}
                mid, _, ml = rest.partition("@")
                key = next((f[len("keyed="):] for f in flags if f.startswith("keyed=")), "")
                oc = next((f[len("outcap="):] for f in flags if f.startswith("outcap=")), None)
                out_cap: "int | None" = None
                if oc == "none":
                    out_cap = -1          # the engine declared "no cap"
                elif oc and oc.isdigit():
                    out_cap = int(oc)
                steer = next((f[len("steer="):] for f in flags if f.startswith("steer=")), "")
                if p.strip().isdigit():
                    out.append(Live(int(p.strip()), mid.strip(),
                                    int(ml) if ml.strip().isdigit() else None,
                                    "messages" in flags, "noresponses" not in flags,
                                    key, out_cap, steer))
        return out
    found: list[Live] = []
    budgets = budgets or {}
    with cf.ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(lambda p: probe(p, budgets.get(p, 0)), ports):
            found += res
    return found

def add_booting_route(live: list[Live], variants: list[dict]) -> list[Live]:
    """Advertise the model that is mid-boot, before its port answers.

    switch.sh sets LITELLM_BOOTING_PORT to the target's port on the teardown
    render, so the gateway points at the model being loaded — a retryable 500
    while it boots — instead of going routeless (a terminal 400 on `live`). The
    name is a placeholder the accurate render at ready corrects from the
    engine's own /v1/models: the registry's served_name for the port, else the
    model id — but only when every slug on that port agrees on the model, else
    `booting-<port>`. A port can host several slugs (:8030 serves both
    gemma-4-31b and deepseek-v4-flash-0731), and naming it after either would
    advertise a model that is not the one loading — the same rule port_facts
    follows: a fact the rows disagree on is not guessed. primary_port puts the
    route first, so the `live` alias (which mirrors the first route) points at
    the model being loaded even when another deployment answers; it is a no-op
    once the port answers (it is already in `live`)."""
    port_s = os.environ.get("LITELLM_BOOTING_PORT", "").strip()
    if not (port_s.isascii() and port_s.isdigit()):
        return live
    port = int(port_s)
    if any(r.port == port for r in live):
        return live   # already answering — the probe found it
    rows = [v for v in variants if str(v.get("port")) == port_s]
    models = {v.get("model") for v in rows if v.get("model")}
    if len(models) != 1:
        name = f"booting-{port}"        # several models share this port: naming it would lie
    else:
        names = {v.get("served_name") for v in rows if v.get("served_name")}
        name = names.pop() if len(names) == 1 else models.pop()
    return [Live(port=port, model=name, ctx=None, native_messages=False,
                 responses=True, key="", out_cap=None)] + live


def _port_effort(rows: list[dict]) -> "dict | None":
    """Per port, the #1951 effort facts every slug on it agrees on. A port
    hosting slugs whose ladders differ advertises NOTHING: an advertisement is
    a promise routing must honor, and litellm intersects a group's levels
    across its deployments anyway — so a partial fact here would advertise a
    rung the served model raises on. Unknown stays unknown (principle 3)."""
    blocks = [r["effort"] for r in rows if isinstance(r.get("effort"), dict)]
    if not blocks:
        return None
    # The ladder is the ANCHOR: every other effort fact names a rung, so a port
    # that cannot agree on the rungs advertises no effort facts at all — never a
    # `default_reasoning_effort` or `supports_none` about a ladder it did not
    # declare. Same for `status:` (a model has one or the other, never both).
    # Returning None hands the caller back to the plain capability heuristic.
    for key in ("levels", "status"):
        vals = {json.dumps(b.get(key), sort_keys=True) for b in blocks}
        v = blocks[0].get(key)
        if len(vals) == 1 and v not in (None, "", [], {}):
            out: dict = {key: v}
            if key == "levels":
                # The scalar pair facts (default, none claim) travel with the
                # ladder: two slugs on one port can only agree on them by
                # declaring the same values — agree-or-drop like every other
                # fact here (#1951 review r5).
                for k in ("supports_none", "compose_default", "default_when_unset"):
                    other = {json.dumps(b.get(k)) for b in blocks}
                    if len(other) == 1 and blocks[0].get(k) is not None:
                        out[k] = blocks[0][k]
                # Refusal is a NEGATIVE fact: the port can boot either engine,
                # so a rung ANY row refuses is not safely nameable — union,
                # never agree-or-drop (dropping would over-advertise the
                # refused rung, #2055 review it5-5).
                rf = set()
                for b in blocks:
                    rf |= set(b.get("refuses") or [])
                if rf:
                    out["refuses"] = sorted(rf)
                # A fold source is nameable only if EVERY row accepts the same
                # fold: intersect per source (exact src->dst), minus the
                # refused names. A row with no fold table means UNKNOWN, so
                # the port advertises no fold sources at all.
                tables = [b.get("maps") for b in blocks]
                if all(isinstance(t, dict) and t for t in tables):
                    # Preserve the first row's key order — the render appends
                    # fold sources in maps order and test-litellm-sync.sh's
                    # it4-1 advertise assertion pins that rendered order.
                    common = {s: d for s, d in tables[0].items()
                              if all(t.get(s) == d for t in tables[1:])}
                    common = {s: d for s, d in common.items() if s not in rf}
                    if common:
                        out["maps"] = common
                # The pair default fills ONLY a port where no compose sets the
                # knob. One slug's compose setting low beside a sibling's that
                # leaves it unset is a disagreement about the DEFAULT itself:
                # the route could boot either compose, and advertising the pair
                # default would lie to the slug whose compose sets low (#1951
                # review r6). Drop it and advertise nothing.
                if any(b.get("compose_default") for b in blocks):
                    out.pop("default_when_unset", None)
            return out
    return None



def port_facts(variants: list[dict]) -> dict[int, dict]:
    """Per port, the registry facts every variant on that port agrees on. A port
    can host several slugs (:8020 is multi-slug); a fact they disagree on is
    left out rather than guessed."""
    by_port: dict[int, list[dict]] = {}
    for v in variants:
        if v.get("port"):
            by_port.setdefault(int(v["port"]), []).append(v)
    facts: dict[int, dict] = {}
    for port, rows in by_port.items():
        f: dict = {}
        for key in ("configured_ctx", "vision"):
            vals = {json.dumps(r.get(key), sort_keys=True) for r in rows}
            if len(vals) == 1 and rows[0].get(key) not in (None, "", []):
                f[key] = rows[0].get(key)
        # Reasoning: the #1951 effort block is the source when a slug has one;
        # the sampler-profile heuristic is the fallback for models that predate
        # it. Only from slugs that DECLARE something — no profiles is "unknown",
        # not "no": a false `supports_reasoning: false` makes a client turn
        # thinking off on a thinking model (measured on this rig 2026-11-15:
        # /model_group/info reported false for a thinking model that declares
        # no sampler profiles, because litellm's off-map default is false).
        eff = _port_effort(rows)
        if eff:
            f["effort"] = eff
        else:
            declared = [r["sampler_profiles"] for r in rows
                        if isinstance(r.get("sampler_profiles"), dict) and r["sampler_profiles"]]
            thinking = {any("think" in str(k).lower() for k in p) for p in declared}
            if len(thinking) == 1:
                f["thinking"] = thinking.pop()
        facts[port] = f
    return facts


# Every local route: the openai provider, plus reasoning_effort let through.
#   - openai, NOT hosted_vllm: LiteLLM's hosted_vllm transform drops
#     `reasoning_content` from past assistant turns (it keeps `reasoning`) — the
#     field omp replays and SGLang answers with. Qwen3.8's template re-renders
#     past reasoning, so the model would see an empty think block where the
#     reasoning its client chose to keep should be. openai forwards the messages
#     untouched. (Prefix reuse is unaffected either way: measured 2026-09-27.)
#   - allowed_openai_params: the openai provider otherwise answers a top-level
#     `reasoning_effort` with HTTP 400 (UnsupportedParamsError) before the request
#     reaches the engine. vLLM and SGLang render it into the chat template;
#     llama.cpp ignores it.
# chat_template_kwargs, thinking_token_budget and top_k pass through as-is.
# ⚠️ omp's `discovery: litellm` talks the Responses API to a route whose provider
# is `openai` (chat completions otherwise); /v1/responses is served natively by
# vLLM, SGLang and llama.cpp — see docs/CODING_AGENTS.md. tabbyAPI does not
# serve it; its routes get RESPONSES_BRIDGE below.
# Claude Code talks Anthropic /v1/messages. On an `openai` route LiteLLM translates
# that to the engine's Responses API, and that bridge builds thinking blocks only
# from a reasoning SUMMARY, which vLLM and SGLang never produce: Claude Code got the
# answer but none of the model's reasoning, so it had nothing to replay. Its
# chat-completions bridge maps reasoning both ways, but it re-routes a thinking
# request to Responses unless the route says `supports_reasoning: false`, which
# /model_group/info publishes (pi-setup.sh would turn thinking off). So a route
# on an engine whose own /v1/messages holds up lists it in `supported_endpoints`,
# and LiteLLM forwards the Anthropic request to the engine untranslated. Which
# engines hold up is PROBED per boot (serves_messages), never inferred from the
# engine's name: the bridge drops a real thinking block, so Strata and QEngine —
# both of which serve the endpoint themselves — lost their reasoning to it.
MESSAGES_ENDPOINTS = '      supported_endpoints: ["/v1/chat/completions", "/v1/responses", "/v1/messages"]'
ROUTE_PARAMS = ["      allowed_openai_params: [reasoning_effort]"]
# An engine without /v1/responses (tabbyAPI — see serves_responses) gets LiteLLM's
# Responses → chat-completions bridge, so omp's and Claude Code's requests reach
# it as chat completions. Reasoning crosses it both ways: the reply's
# reasoning_content comes back as a reasoning item / thinking block, and past
# reasoning goes out as reasoning_content on the assistant turn. One gap, on
# LiteLLM's side: a NON-streaming /v1/messages through the bridge comes back with
# empty content; Claude Code streams (#1520). Mirrored by litellm-emit.sh.
RESPONSES_BRIDGE = "      use_chat_completions_api: true"


def output_ceiling(ctx: int, out_cap: "int | None") -> int:
    """The max_output_tokens worth advertising for a live route.

    An engine that reports `max_output_tokens: null` truncates at ctx minus the
    prompt instead of rejecting the request, so the honest advertisement is the
    whole window — clamping that to 32768 is what silently cut long generations
    short downstream. An engine that reports a number gets that number. Engines
    that say nothing keep the historical cap: they hard-fail on over-budget
    requests, and advertising more than they accept breaks them."""
    if out_cap == -1:
        return ctx
    if out_cap:
        return min(out_cap, ctx)
    return min(32768, ctx // 2)


def model_info(ctx: "int | None", facts: dict, native_messages: bool = False,
               out_cap: "int | None" = None) -> list[str]:
    """What omp's `discovery: litellm` reads from /model_group/info. Without it
    an agent falls back to a default context window and output cap: compaction
    fires far too early and busts the prefix cache, and long file writes get
    cut off at the output cap."""
    ctx = ctx or (facts.get("configured_ctx") if isinstance(facts.get("configured_ctx"), int) else None)
    lines = ["    model_info:", "      mode: chat", "      supports_function_calling: true"]
    if ctx:
        lines += [f"      max_input_tokens: {ctx}", f"      max_output_tokens: {output_ceiling(ctx, out_cap)}"]
    eff = facts.get("effort") or {}
    levels = eff.get("levels")
    if levels:
        # litellm reads `reasoning_effort_levels` first and it wins whole
        # (router_utils/reasoning_effort_capability.py), so the ladder is the
        # advertisement and the per-level flags are not needed alongside it.
        # The advertisement is the route's NAMEABLE set (#2055 review it4-1):
        # the ladder minus the pair's refused rungs (a name the server 400s as
        # a request), plus the fold sources — names the server accepts by
        # mapping. A client may send either form and the server honors both.
        refuses = set(eff.get("refuses") or [])
        maps = eff.get("maps") or {}
        nameable = [r for r in levels if r not in refuses]
        nameable += [s for s in maps if s not in levels]
        lines.append("      supports_reasoning: true")
        lines.append("      reasoning_effort_levels: [" + ", ".join(nameable) + "]")
        if eff.get("supports_none") is not None:
            lines.append("      supports_none_reasoning_effort: "
                         + ("true" if eff["supports_none"] else "false"))
        # The compose's own REASONING_EFFORT default wins — it is the deployment's
        # explicit choice. Where the compose leaves the knob unset (the strata and
        # bucko routes), the PAIR fact says what the engine applies instead: the
        # template's own default. litellm's `default_reasoning_effort` Literal
        # EXCLUDES max (v1.100.3), so a max default is OMITTED — never downgraded
        # to a rung the server does not actually apply. Which models may default to
        # max is ratcheted by scripts/tests/test-effort-profiles.sh (MAX_DEFAULT_MODELS).
        # The same rule binds a REFUSED default (#2055 review it5-1): a default the
        # advertise does not name — strata's xhigh, which the server 400s as a
        # request name — is omitted, never downgraded. litellm consumes
        # model_info.default_reasoning_effort (utils.py, the gpt-5/responses
        # transformations), so a refused default would be injected into unset
        # requests and 400 on the route it describes.
        dflt = eff.get("compose_default") or eff.get("default_when_unset")
        if dflt and dflt != "max" and dflt in nameable:
            lines.append(f"      default_reasoning_effort: {dflt}")
    elif eff.get("status"):
        # An honest `status:` instead of a ladder. Only `no-thinking` says the
        # model cannot think: `unprobed` / `no-string-ladder` mean it DOES think
        # and the string rungs are unknown, so the capability is advertised and
        # the ladder is not — litellm leaves a group with no declared levels
        # un-narrowed, and rendering nothing here would fall back to its off-map
        # `supports_reasoning: false`, turning thinking off on a thinking model.
        lines.append("      supports_reasoning: "
                     + ("false" if eff["status"] == "no-thinking" else "true"))
    elif "thinking" in facts:
        lines.append(f"      supports_reasoning: {'true' if facts['thinking'] else 'false'}")
    if facts.get("vision") not in (None, "", "no", False):
        lines.append("      supports_vision: true")
    if native_messages:
        lines.append(MESSAGES_ENDPOINTS)
    return lines


# The key every shipped strata compose falls back to — e.g.
# models/qwen3.8-flash-next/strata/compose/dual/ista-iq3s/base.yml:
# `API_KEY: "${STRATA_API_KEY:-club-3090-strata-local-key}"`. Public by
# definition (it is published in the repo), so it is the only key the runtime
# view may carry as a literal; a user's own key never does.
PUBLIC_DEFAULT_ENGINE_KEY = "club-3090-strata-local-key"


def route_api_key(key: str, root: str, port: int, warnings: list) -> "str | None":
    """The route's api_key line. A keyless engine keeps EMPTY. A keyed one
    references the setting ONLY when the stored value is the one the container
    runs — the key stays in secrets.env and the route-keys file hands it to
    the gateway. The public default renders literally. An unstored key renders
    the reference too, plus a warning telling the user to save it: the runtime
    file is world-readable like the rest of the checkout, and the repo's rule
    is that a user's key lives in 0600 secrets.env, not in a rendered config
    (#1794 review). A SAVED key that differs from the container's renders NO
    route — None here, skipped by render_block — and not an EMPTY one either:
    the reference would hand the user's secret to a server that does not use
    it, and an EMPTY route advertises a model that 401s every request, which
    the runtime view never does — the way a dead port, or a keyed engine of
    another kind, does."""
    if not key:
        return "EMPTY"
    if key == PUBLIC_DEFAULT_ENGINE_KEY:
        return json.dumps(key)
    stored = club_config.get("STRATA_API_KEY", root)
    if stored == key:
        return "os.environ/STRATA_API_KEY"
    if not stored:
        warnings.append(
            f":{port} runs a key that is not saved in your settings — its route "
            "references os.environ/STRATA_API_KEY, which the gateway does not "
            "have yet. Save it: bash scripts/settings.sh set STRATA_API_KEY=…")
        return "os.environ/STRATA_API_KEY"
    warnings.append(
        f":{port} runs a key that is not the saved STRATA_API_KEY — no route "
        "is rendered for it rather than hand your saved secret to a server "
        "that does not use it. Make STRATA_API_KEY the key this container "
        "runs, then re-sync: bash scripts/settings.sh set STRATA_API_KEY=…")
    return None


def primary_port(live: list[Live], current: "str | None") -> "int | None":
    """The port whose route renders first, which is the one `live` names.

    LITELLM_PRIMARY_PORT is the model that has just come up (switch.sh and
    post-ready-sync.sh set it once the port answers); LITELLM_BOOTING_PORT is the one
    still loading (add_booting_route). It is a separate variable because it only
    orders: it never adds a route for a port the probe did not find.

    Every other render (a key rotate, `gpu-mode gateway`, a mode start, a sync run by
    hand) names nobody, so it keeps the route that `current`, the file being replaced,
    has first. Without that, the first such render would hand `live` back to whichever
    model name sorts first. None when no candidate is serving: order by name."""
    serving = {r.port for r in live}
    for var in ("LITELLM_PRIMARY_PORT", "LITELLM_BOOTING_PORT"):
        val = os.environ.get(var, "").strip()
        if val.isascii() and val.isdigit() and int(val) in serving:
            return int(val)
    b = (current or "").find(BEGIN)
    e = (current or "").find(END, b)
    if b < 0 or e < 0:
        return None
    m = re.search(r"^\s+api_base:\s*http://host\.docker\.internal:(\d+)/", current[b:e], re.M)
    return int(m.group(1)) if m and int(m.group(1)) in serving else None


def steered_route(r: Live, api_key: str, facts: dict) -> list[str]:
    """<model>-steered: the same model on the same server, each request naming the loaded
    vector (docs/engines/QENGINE.md → Activation steering). It sits right after the model's
    own route, so it is never the first one, which `live` and the omp extension follow.

    The vector goes in `extra_body`, which reaches the engine on chat completions and on the
    Responses bridge. It does NOT on /v1/messages forwarded untranslated: LiteLLM drops it
    there without a word, and Claude Code would talk to the unsteered model. So this route
    never lists /v1/messages (MESSAGES_ENDPOINTS), and Claude Code's requests are translated
    to chat completions, where the field arrives. A client's own `steering` field still wins."""
    info = model_info(r.ctx, facts, False, r.out_cap)
    return [
        f"  - model_name: {r.model}{steering.STEERED_SUFFIX}",
        "    litellm_params:",
        f"      model: openai/{r.model}",
        f"      api_base: http://host.docker.internal:{r.port}/v1",
        f"      api_key: {api_key}",
        *ROUTE_PARAMS,
        *([] if r.responses else [RESPONSES_BRIDGE]),
        f"      extra_body: {{steering: {json.dumps(r.steer)}}}",
    ] + info


def render_block(live: list[Live], facts: "dict[int, dict] | None" = None,
                 root: str = "", warnings: "list | None" = None,
                 taken: "set[str] | None" = None,
                 primary: "int | None" = None) -> tuple[str, int]:
    lines = [
        BEGIN.rstrip() + " — " + RUNTIME_MARKER + " ===",
        "  # Routes for endpoints that answered /v1/models at render time, plus the",
        "  # model mid-boot (advertised before it answers, so `live` stays retryable).",
        "  # Names come from each server's own model list — the booting one from the",
        "  # registry — so a slug with no registry served_name still gets a route.",
        "  # Regenerated on every switch.sh launch and teardown.",
        "  # DO NOT EDIT — edit services/litellm/config.yaml (the catalog view) instead.",
    ]
    seen: set[str] = set()
    first: "list[str] | None" = None
    facts = facts or {}
    warnings = warnings if warnings is not None else []
    # The primary route first (primary_port), the rest by name: the alias mirror below,
    # the omp extension and any other first-route reader then get the model that was
    # launched last, not the one whose name sorts first.
    for r in sorted(live, key=lambda t: (t.port != primary, t.model, t.port)):
        if r.model in seen:
            lines.append(f"  # ⚠️ '{r.model}' is also served on :{r.port}; keeping the first route only")
            continue
        ak = route_api_key(r.key, root, r.port, warnings)
        if ak is None:   # a saved key the container does not use: no route, warned
            continue
        seen.add(r.model)
        route = [
            f"  - model_name: {r.model}",
            "    litellm_params:",
            f"      model: openai/{r.model}",
            f"      api_base: http://host.docker.internal:{r.port}/v1",
            f"      api_key: {ak}",
            *ROUTE_PARAMS,
            *([] if r.responses else [RESPONSES_BRIDGE]),
        ] + model_info(r.ctx, facts.get(r.port, {}), r.native_messages, r.out_cap)
        if first is None:
            first = route
        lines += route + [""]
        if r.steer and r.model + steering.STEERED_SUFFIX not in seen:
            seen.add(r.model + steering.STEERED_SUFFIX)
            lines += steered_route(r, ak, facts.get(r.port, {})) + [""]
    if not seen:
        # `live` may be non-empty with every route skipped (a saved key no
        # container uses): something serves, yet the block has no local routes.
        lines.append("  # (no local routes right now — nothing serving, or no key matched)")
    elif "live" not in seen and "live" not in (taken or set()):
        # The club-live omp alias (services/omp/extensions/club-live.ts) registers a
        # virtual model named `live`. Agent turns reach the real slug through the
        # extension's rewrite hook, but omp's compaction and skill-compression
        # dispatch bypass that hook — such a request arrives here still named
        # `live` and must resolve, not 400. The alias mirrors the FIRST route (the
        # same one the extension names) and sits after every real route, so the
        # extension's parser — which reads only the first route — never sees it.
        # A route named `live` elsewhere already resolves that name — a real slug
        # (seen check) or one of this rig's own config.local.yaml routes (taken) —
        # and a second route with the name would make LiteLLM load-balance `live`
        # traffic between the two, so the alias stands down.
        lines += ["  - model_name: live", *first[1:]] + [""]
    return "\n".join(lines).rstrip() + "\n" + END + "\n", len(seen)


def prune(text: str, reg_ports: set[str], live_ports: set[str]) -> str:
    """Drop OUR dead routes. A route is ours when its api_base is
    host.docker.internal on a registry-owned port. Everything else — the cloud
    block, anything on a port we do not own — passes through untouched: not ours
    to garbage-collect, and a cloud endpoint is not dead because a GPU is idle."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    for ln in text.split("\n"):
        # A route chunk ends at the next route OR at any top-level key: a block
        # like `litellm_settings:` after the last route must never ride along
        # with (and be pruned together with) that route.
        top_level = bool(ln) and not ln[0].isspace() and not ln.startswith("#")
        if (ln.startswith("  - model_name:") or top_level) and cur:
            chunks.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        chunks.append(cur)
    kept: list[str] = []
    for c in chunks:
        body = "\n".join(c)
        m = re.search(r"api_base:\s*http://host\.docker\.internal:(\d+)/", body)
        if m and m.group(1) in reg_ports and m.group(1) not in live_ports:
            continue
        kept.append(body)
    return "\n".join(kept)


def local_routes(root: str) -> str:
    """This rig's own routes — cloud endpoints, private services — so they never go
    into the tracked catalog: litellm/config.local.yaml in the club-3090 config dir,
    else (an older install) the checkout's gitignored services/litellm/
    config.local.yaml — see litellm_local.py. Its `model_list:` entries are copied
    VERBATIM (comments kept; stdlib only, like the rest of the switch path) and
    re-indented to match the catalog. They are not on registry ports, so the prune
    never touches them. Returns '' when there is no file or it lists no routes."""
    found, _origin = litellm_local.active_routes(root)
    if found is None or not found.is_file():
        return ""
    path = str(found)
    body, inside = [], False
    for ln in io.open(path, encoding="utf-8").read().splitlines():
        top = bool(ln) and not ln[0].isspace() and not ln.startswith("#") and not ln.startswith("-")
        if top:
            inside = ln.split("#", 1)[0].strip() == "model_list:"
            continue
        if inside:
            body.append(ln)
    items = [ln for ln in body if ln.lstrip().startswith("- ")]
    if not items:
        print(f"[litellm-sync] WARN: {path} has no model_list entries — nothing added", file=sys.stderr)
        return ""
    shift = 2 - min(len(ln) - len(ln.lstrip()) for ln in items)   # catalog items sit at 2 spaces
    fixed = []
    for ln in body:
        if not ln.strip():
            fixed.append("")
        elif shift >= 0:
            fixed.append(" " * shift + ln)
        else:
            fixed.append(ln[min(-shift, len(ln) - len(ln.lstrip())):])
    return (LOCAL_BEGIN.format(src=litellm_local.display_path(found, root)) + "\n"
            + "\n".join(fixed).strip("\n") + "\n" + LOCAL_END + "\n")


def local_route_names(root: str) -> "set[str]":
    """Model names this rig's own config.local.yaml serves. The `live` alias
    must not mirror onto a name the local block already carries: two routes
    with one name are one LiteLLM load-balancing group, and hook-bypassed
    `live` traffic (omp compaction) would split between the mirrored engine
    and the user's own endpoint. Scoped to `model_list:` exactly like
    local_routes above."""
    found, _origin = litellm_local.active_routes(root)
    if found is None or not found.is_file():
        return set()
    names: "set[str]" = set()
    inside = False
    for ln in io.open(found, encoding="utf-8").read().splitlines():
        top = bool(ln) and not ln[0].isspace() and not ln.startswith("#") and not ln.startswith("-")
        if top:
            inside = ln.split("#", 1)[0].strip() == "model_list:"
            continue
        if inside:
            m = re.match(r"\s*-\s*model_name:\s*(\S+)", ln)
            if m:
                names.add(m.group(1))
    return names


def mounted_runtime_path() -> "str | None":
    """Host path of the file the running `litellm` container mounts as its config."""
    try:
        out = subprocess.run(
            ["docker", "inspect", "litellm", "--format",
             '{{range .Mounts}}{{if eq .Destination "/app/config.yaml"}}{{.Source}}{{end}}{{end}}'],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    path = out.stdout.strip()
    return path if out.returncode == 0 and path else None


def gateway_env_names(container: str = "litellm") -> "set[str] | None":
    """The variable NAMES in the gateway container's environment. docker's own
    template drops the values, so none leaves docker. None when there is no such
    container or docker can't be asked."""
    try:
        out = subprocess.run(
            ["docker", "inspect", container, "--format",
             '{{range .Config.Env}}{{index (split . "=") 0}}{{"\\n"}}{{end}}'],
            capture_output=True, text=True, encoding="utf-8", timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return {ln.strip() for ln in out.stdout.splitlines() if ln.strip()}


def choose_runtime(checkout_runtime: str, mounted: "str | None", root: str = "") -> "tuple[str | None, str]":
    """The file to render: the checkout's runtime view, or the one the gateway mounts when it
    is another runtime view (a worktree run renders the main checkout's file). A mounted file
    WITHOUT the marker is someone's own config: (None, why) — it is never rewritten, since the
    render would replace every route it has that the template lacks (#1945)."""
    if not mounted or os.path.abspath(mounted) == os.path.abspath(checkout_runtime):
        return checkout_runtime, ""
    shown = litellm_local.display_path(mounted, root or None)
    try:
        with io.open(mounted, encoding="utf-8") as f:
            ours = RUNTIME_MARKER in f.read()
    except (OSError, UnicodeDecodeError):
        ours = False
    if ours:
        return mounted, ""
    return None, (f"the gateway mounts {shown} as its config, and it is not a club-3090 runtime view "
                  f"(no '{RUNTIME_MARKER}' line), so it was left untouched and nothing was rendered. "
                  "Put this rig's own routes in ~/.config/club-3090/litellm/config.local.yaml (every "
                  "render serves them), and mount services/litellm/config.runtime.yaml instead.")


def _proc_net_addr(hexaddr: str) -> "ipaddress.IPv4Address | ipaddress.IPv6Address | None":
    """A /proc/net/tcp{,6} local address (little-endian hex words) as an address."""
    try:
        raw = bytes.fromhex(hexaddr)
    except ValueError:
        return None
    if len(raw) == 4:
        return ipaddress.IPv4Address(raw[::-1])
    if len(raw) == 16:
        return ipaddress.IPv6Address(b"".join(raw[i:i + 4][::-1] for i in range(0, 16, 4)))
    return None


def loopback_only_ports(ports, tcp_files=("/proc/net/tcp", "/proc/net/tcp6")) -> "set[int]":
    """The ports whose every LISTEN socket on this host is bound to loopback (127.0.0.0/8, ::1).
    The probe asks 127.0.0.1, but the gateway container reaches the host at
    host.docker.internal (Docker's bridge), so such a port answers the probe and not the
    gateway (#1945). A port with no listening socket here (Docker's iptables-only publishing)
    is not listed: that is unknown, not unreachable. Test seam: C3_LITELLM_FAKE_LOOPBACK."""
    want = {int(p) for p in ports}
    if os.environ.get("C3_LITELLM_FAKE_LIVE") is not None:
        fake = os.environ.get("C3_LITELLM_FAKE_LOOPBACK", "")
        return {int(x) for x in fake.split(",") if x.strip().isdigit()} & want
    seen: "dict[int, set[bool]]" = {}
    for path in tcp_files:
        try:
            lines = io.open(path, encoding="utf-8").read().splitlines()[1:]
        except OSError:
            continue
        for ln in lines:
            f = ln.split()
            if len(f) < 4 or f[3] != "0A" or ":" not in f[1]:
                continue
            addr_hex, port_hex = f[1].rsplit(":", 1)
            try:
                port = int(port_hex, 16)
            except ValueError:
                continue
            if port not in want:
                continue
            addr = _proc_net_addr(addr_hex)
            if addr is None:
                continue
            mapped = getattr(addr, "ipv4_mapped", None)
            seen.setdefault(port, set()).add(bool(addr.is_loopback or (mapped and mapped.is_loopback)))
    return {p for p, flags in seen.items() if flags == {True}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    def log(msg: str) -> None:
        if not a.quiet:
            print(f"[litellm-sync] {msg}")

    # Routes or keys still read from the checkout: say so (every run unless
    # --quiet; quiet — switch.sh, gpu-mode — only once). Never on a --check.
    if not a.check:
        litellm_local.notice(a.root, quiet=a.quiet)

    template = os.path.join(a.root, "services/litellm/config.yaml")
    # Test seam: render to an isolated path. The live runtime view is watched by
    # the club-live omp extension, which re-points every live agent session at
    # whatever it sees — a suite writing fixtures here hijacks those sessions
    # onto slugs the gateway never serves, and their turns 400. Same seam
    # convention as C3_LITELLM_FAKE_LIVE / C3_LITELLM_LOCAL_CONFIG. Honored
    # together with C3_LITELLM_FAKE_LIVE (the suite sets both): a REAL render
    # must follow the mount, so choose_runtime below overrides this seam.
    runtime = os.environ.get("C3_LITELLM_RUNTIME") \
        or os.path.join(a.root, "services/litellm/config.runtime.yaml")
    # The gateway serves the file its container MOUNTS. A switch.sh run from a
    # worktree used to re-render the worktree's copy while the gateway kept the
    # main checkout's stale routes. Real renders follow the mount; the test seam
    # never does (a test must not rewrite a live gateway's config).
    if os.environ.get("C3_LITELLM_FAKE_LIVE") is None:
        chosen, why = choose_runtime(runtime, mounted_runtime_path(), a.root)
        if chosen is None:
            print(f"[litellm-sync] WARN: {why}", file=sys.stderr)
            return 1 if a.check else 0
        if chosen != runtime:
            log(f"gateway mounts {litellm_local.display_path(chosen, a.root)} — rendering that file")
        runtime = chosen
    if not os.path.exists(template):
        print(f"[litellm-sync] no template at {template}", file=sys.stderr)
        return 1

    src = io.open(template, encoding="utf-8").read()
    b, e = src.find(BEGIN), src.find(END)
    if b < 0 or e < 0:
        print("[litellm-sync] template has no BEGIN/END markers", file=sys.stderr)
        return 1

    variants = registry_variants(a.root)
    ports = registry_ports(variants)
    # The compose's declared default thinking budget, per port: the probe's
    # retry cannot cover a budget bigger than its own 512, so a route whose
    # knob declares one gets the thinking-only envelope accepted as native
    # (#2055 review it5-3). The rule it feeds is per ROUTE — the running
    # boot's compose — but the probe is per port and the render cannot know
    # which variant is booted: every flash-next slug shares the model id and
    # none declares a served_name, so no per-variant match is possible. A
    # port hosting a knob-less sibling beside a knob-bearing one therefore
    # gets NO budget at all: the honest 512 retry runs and measures
    # whichever boot is actually up (#2055 review it6-2) instead of
    # inheriting the sibling's 16384 for a compose that declares nothing.
    budgets: "dict[int, int]" = {}
    knobless: "set[int]" = set()
    for v in variants:
        p = v.get("port")
        if not p:
            continue
        eb = (v.get("effort") or {}).get("default_thinking_budget") or 0
        if eb > 0:
            budgets[p] = max(eb, budgets.get(p, 0))
        else:
            knobless.add(p)
    for p in knobless:
        budgets.pop(p, None)
    live = live_routes(ports, budgets)
    live = add_booting_route(live, variants)
    for p in sorted(loopback_only_ports({r.port for r in live})):
        print(f"[litellm-sync] WARN: :{p} answers on 127.0.0.1 only, so the gateway container can't reach it "
              f"at host.docker.internal:{p}; it gets no route. Publish it on all interfaces "
              "(BIND_HOST=0.0.0.0 for a club-3090 compose, or the server's own --host 0.0.0.0).", file=sys.stderr)
        live = [r for r in live if r.port != p]
    reg_ports = {str(p) for p in ports}
    live_ports = {str(r[0]) for r in live}

    cur = io.open(runtime, encoding="utf-8").read() if os.path.exists(runtime) else None
    warnings: list = []
    block, n_routes = render_block(live, port_facts(variants), a.root, warnings,
                                   taken=local_route_names(a.root),
                                   primary=primary_port(live, cur))
    for w in warnings:
        print(f"[litellm-sync] WARN: {w}", file=sys.stderr)
    out = (prune(src[:b], reg_ports, live_ports)
           + block
           + local_routes(a.root)
           + prune(src[e + len(END):], reg_ports, live_ports))

    if a.check:
        if cur == out:
            log("runtime config is up to date")
            return 0
        log("runtime config is STALE — run: bash scripts/lib/litellm-sync.sh")
        return 1

    # A route whose saved key the running gateway was created without (a new route,
    # or a key saved since): the restart below can't add it, only a recreate can.
    # Skipped under --no-restart (the caller is about to start the gateway itself,
    # with its keys) and under the test seam.
    if not a.no_restart and os.environ.get("C3_LITELLM_FAKE_LIVE") is None:
        names = gateway_env_names()
        missing = litellm_local.keys_missing_from_gateway(a.root, names, runtime_path=runtime) if names is not None else []
        if missing:
            print(f"[litellm-sync] WARN: the running gateway has no {', '.join(missing)}, which your routes use. "
                  "A restart can't add it; recreate the gateway: bash scripts/gpu-mode.sh gateway", file=sys.stderr)

    if cur == out:
        log(f"no change ({n_routes} live route(s))")
        return 0

    tmp = runtime + ".tmp"                       # temp + replace: a failed encode
    io.open(tmp, "w", encoding="utf-8").write(out)   # never truncates the original
    os.replace(tmp, runtime)
    log(f"rendered {n_routes} live route(s) -> {litellm_local.display_path(runtime, a.root)}")

    # LiteLLM has NO config-reload endpoint on the pinned image (POST
    # /config/reload -> 404), so a changed file needs a restart. Only on a real
    # change, or every launch would bounce the gateway for nothing.
    # Never under the test seam: a fake live set is not this rig's state, so
    # nothing rendered from it may reach the running gateway. A test's docker
    # shim does not cover this, because a waiter that switch.sh starts detached
    # (post-ready-sync.sh) can outlive the test and its shim, and then its
    # `docker restart` reaches the real daemon.
    if os.environ.get("C3_LITELLM_FAKE_LIVE") is not None:
        log("test seam (C3_LITELLM_FAKE_LIVE): not restarting litellm")
    elif not a.no_restart:
        try:
            names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"],
                                   capture_output=True, text=True, timeout=15).stdout.split()
            if "litellm" in names:
                subprocess.run(["docker", "restart", "litellm"],
                               capture_output=True, timeout=90, check=True)
                log("restarted litellm to pick it up")
        except Exception:
            log("WARN: could not restart litellm — routes apply on its next start")
    return 0


if __name__ == "__main__":
    sys.exit(main())
