# qwen38-gguf-reasoning-effort-template

The chat template embedded in unsloth's Qwen3.8-27B GGUFs, served from a file, with one
change: the reasoning efforts `minimal` and `max` are clamped to `low` and `xhigh` instead
of raising. Mounted by the two mainline llama.cpp slugs,
`llamacpp/qwen38-27b-single-iq4xs` and `llamacpp/qwen38-27b-dual-q8kxl`, and since
2026-10-20 by the three Qwen3.8-Flash-Next moe-cache slugs
(`llamacpp-club3090/qwen38-flash-next-{dual,multi4,multi8}-q4kxl-moecache`), whose GGUF
embeds the same template.

## The defect

The GGUF's template knows three rungs, `low < medium < xhigh`, and maps `high` onto
`xhigh` itself. Anything else raises:

```jinja
{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. ...') }}
```

llama-server turns that into **HTTP 500**, while `/health` and `/v1/models` stay 200.
`minimal` and `max` are part of the wider OpenAI-compatible vocabulary (Hermes Agent,
OpenRouter-shaped clients), and llama-server's own `--reasoning-effort` help lists both.

Measured on `llamacpp/qwen38-27b-single-iq4xs`, 2026-10-20, stock template:

| effort | top-level `reasoning_effort` | in `chat_template_kwargs` |
|---|---|---|
| `high`, `medium`, `xhigh`, `low` | 200 | 200 |
| `max` | **500** | **500** |
| `minimal` | **500** | **500** |
| `none` | 200, but runs at **xhigh** (see below) | **500** |

The pinned mainline image has no effort allow-list. PrismML's
`--reasoning-effort-allow` is a fork flag, so the fix has to be the template.

## The change

One block, inserted after the GGUF's own `high` -> `xhigh` mapping and before the raise:

```jinja
    {%- if resolved_reasoning_effort == 'minimal' %}
        {%- set resolved_reasoning_effort = 'low' %}
    {%- elif resolved_reasoning_effort == 'max' %}
        {%- set resolved_reasoning_effort = 'xhigh' %}
    {%- endif %}
```

plus its `{#- club-3090 PATCH … -#}` comment. These are the clamps the vLLM and SGLang
slugs' template already carries (`models/qwen3.8-27b/vllm/patches/qwen38-reasoning-effort-template`),
so the mainline slugs now accept the same effort vocabulary.

Unchanged: `low`, `medium`, `xhigh` and `high` render byte for byte as before; a request
with no effort still defaults to the server's `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`
(`medium`), and a template call with no effort at all to `xhigh`; an unknown value is still
rejected. `none` inside `chat_template_kwargs` still raises, as it does on the vLLM
template.

## `none` does not turn thinking off on this engine

Measured on the patched single slug, 2026-10-20, through `POST /apply-template`: a
request with top-level `reasoning_effort: "none"` renders byte for byte the same prompt as
`xhigh`, thinking open, and the reply carries `reasoning_content`; a request with no
effort renders the compose's `medium`. So llama-server does not pass `none` to the
template (it would raise on it, as the kwargs form shows), and what renders is the
template's own `xhigh` default. The clamp block does not touch that path, so the stock
template behaves the same, and no template change can fix it. Turn thinking off per
request with `chat_template_kwargs: {"enable_thinking": false}` (the prompt then closes
the think block), or server-wide with `INSTRUCT=1`.

## Measured with the patch

Both slugs, 2026-10-20, booted with `switch.sh`:

| check | `single-iq4xs` | `dual-q8kxl` |
|---|---|---|
| `GET /props` `chat_template` is the vendored file (club-3090 PATCH marker) | yes | yes |
| `supports_tools` / `supports_tool_calls` / `supports_parallel_tool_calls` | all true | all true |
| `high` `max` `minimal` `medium` `xhigh` `low`, top-level and in kwargs | 200 | 200 |
| `bogus`, both forms; `none` in kwargs | 500, as before | 500, as before |
| `POST /apply-template`, both forms: `minimal` = `low`; `max` = `high` = `xhigh`, byte for byte | yes | yes |
| `verify-full.sh` | 9/9 | not run |

`llamacpp-club3090/qwen38-flash-next-dual-q4kxl-moecache`, 2026-10-20, booted with `switch.sh` on its
default instruct row (`--reasoning off`), thinking turned on per request with
`chat_template_kwargs: {"enable_thinking": true}`. Positive control first: with that, `xhigh` and `low`
render their reasoning instructions, so the requests reach the effort branch.

| check | result |
|---|---|
| `GET /props` serves the vendored file (club-3090 PATCH marker); tool capabilities | yes; all true |
| `high` `max` `minimal` `medium` `xhigh` `low`, top-level and in kwargs | 200 |
| `bogus`, both forms; `none` in kwargs | 500 |
| `POST /apply-template`, both forms: `minimal` = `low`; `max` = `high` = `xhigh`, byte for byte | yes |
| `verify-full.sh` | 9/9 |

The stock-template 500 was not re-measured on Flash-Next: it follows from the identical template
(the raise is in the template, not the engine). On this instruct server a top-level `none` with no
`enable_thinking` renders thinking closed, because the server's own `--reasoning off` applies.

## Re-measured on v1.1.0 (b12774), 2026-11-29

`llamacpp/qwen38-27b-single-iq4xs` on the `llama-cpp-local` pin, image
`ghcr.io/ggml-org/llama.cpp@sha256:207146b5…` (`llama-server --version`: `1.1.0-dev (build 12774,
commit 171527522)`), booted with `switch.sh --force`, with the compose's
`LLAMA_ARG_CHAT_TEMPLATE_KWARGS={"reasoning_effort":"medium"}` in effect. Nothing changed from
2026-10-20. Two changes in v1.1.0 touch this path (`docs/UPSTREAM.md`, the v1.1.0 pin row):
ggml-org/llama.cpp#32763 passes `reasoning_effort: "none"` only to templates that support it, and
ggml-org/llama.cpp#32332 answers the levels a template rejects with 400. Neither changes anything on this template.

| request | `POST /apply-template` | `/v1/chat/completions` |
|---|---|---|
| no effort | the compose's `medium` | 200, reasoning |
| top-level `none` | byte for byte `xhigh`, think block open | 200, reasoning |
| top-level `xhigh`, `high`, `max`; `xhigh` in kwargs | identical to each other | 200 (`xhigh` and `max` sent) |
| top-level `low`, `minimal`; `low` in kwargs | identical to each other, different from `medium` and `xhigh` | 200 (`low` and `minimal` sent) |
| `none` in `chat_template_kwargs` | 500, the template's raise | 500 |
| `bogus`, both forms | 500 | 500 |
| `chat_template_kwargs: {"enable_thinking": false}` | think block closed (`<think>\n\n</think>`) | 200, no `reasoning_content` (3 tokens) |

`GET /props` → `chat_template_caps` lists `reasoning_effort_levels` `["low", "medium", "max"]` and
an empty `reasoning_effort_rejected`. The clamp makes `max` and `minimal` render, so #32332's 400
has nothing to answer, and an unknown name still gets the template's 500. `none` is in neither
list, and a top-level `none` still renders as the template's own `xhigh`, above the compose's
`medium`. So `none` still does not turn thinking off on this engine;
`chat_template_kwargs: {"enable_thinking": false}` does.

## Re-measured on v1.2.0 (b13368), 2026-12-26

`llamacpp/qwen38-27b-single-iq4xs` again, image `ghcr.io/ggml-org/llama.cpp@sha256:e9f4537d…`
(`llama-server --version`: `1.2.0-dev (build 13368, commit 7b923e60a)`), booted with `switch.sh --force`.
The v1.1.0 table above holds row for row, both endpoints: a top-level `none` still renders byte for byte as
`xhigh` and reasons, `none` in `chat_template_kwargs` and an unknown name still get the template's 500, and
`{"enable_thinking": false}` closes the think block with no `reasoning_content`. `GET /props` lists the same
`reasoning_effort_levels`.

## Re-measured on b13880 (v1.3.0 plus 15 commits), 2027-01-02

`POST /apply-template` only, no slug booted: this template and the swift15 one, each served by v1.2.0 and by
`ghcr.io/ggml-org/llama.cpp@sha256:1626a2b4…` on the CPU (another Qwen-based GGUF, `--chat-template-file`, the composes'
`LLAMA_ARG_CHAT_TEMPLATE_KWARGS` and `--reasoning on`). All 14 requests render byte for byte the same on the two builds
and for the two templates, and every row of the v1.1.0 table's first column holds.

It also shows why a top-level `none` runs at `xhigh` here. llama-server does read it: it clears `reasoning_effort` and
turns thinking off. But the composes start the server with `--reasoning on`, which puts `enable_thinking: true` in the
template's arguments, and that wins, so the template renders its own default effort with thinking open. Without
`--reasoning on` the same request closes the think block, on both builds.

## Why not reuse the vLLM template

It is built from Qwen's safetensors `chat_template.jinja`, which differs from the GGUF's:
the GGUF's merges every system and developer message into one leading system turn, and
renders tools and raises differently. Serving it here would change how every prompt on
these slugs is built, not just the effort handling.

## Base

`tokenizer.chat_template` from `unsloth/Qwen3.8-27B-GGUF`, read 2026-10-20:

| GGUF | template sha256 |
|---|---|
| `Qwen3.8-27B-UD-IQ4_XS.gguf` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` (`unsloth/Qwen3.8-Flash-Next-GGUF`) | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |

9,993 bytes, no trailing newline. `scripts/tests/test-qwen38-gguf-template.sh` removes the
club-3090 block and checks the rest still hashes to this, so nothing else can change
unnoticed. With `MODEL_DIR` exported it also reads each GGUF's header and checks the
embedded template is still this one. That is how a re-pushed GGUF gets caught.

## Regenerating

If unsloth re-pushes the GGUFs with a different template, extract it with the repo's own
GGUF header reader, re-insert the block, and update `GGUF_TEMPLATE_SHA256` in the test:

```bash
PYTHONPATH=scripts/lib/profiles python3 -c '
import sys; from deriver import read_gguf_header
sys.stdout.write(read_gguf_header(sys.argv[1])["kv"]["tokenizer.chat_template"])' \
  "${MODEL_DIR}/qwen3.8-27b-gguf/unsloth-iq4xs/Qwen3.8-27B-UD-IQ4_XS.gguf" > /path/to/new-base.jinja
MODEL_DIR=... bash scripts/tests/test-qwen38-gguf-template.sh
```

Write the file without adding a trailing newline; the base has none.
