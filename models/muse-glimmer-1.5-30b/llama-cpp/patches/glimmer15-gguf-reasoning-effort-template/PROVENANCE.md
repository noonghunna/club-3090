# glimmer15-gguf-reasoning-effort-template

The chat template embedded in Unsloth's Muse-Glimmer 1.5 30B GGUFs (Meta's own), served from a file, with one block
added: thinking off, `none` and `minimal` run as effort `low`, and `max` as `xhigh`. Mounted by
`llamacpp/muse-glimmer-1.5-30b-dual-q8`.

## Why

The template knows `low`, `medium`, `high` and `xhigh` (the default) and has no thinking-off switch: the model always
reasons. On llama.cpp that gives three wrong answers. Measured on release v1.2.0 (b13368), 2026-12-26, through
`POST /apply-template` and `/v1/chat/completions`:

| request | the GGUF's template | with the block |
|---|---|---|
| no effort, `xhigh` | `xhigh` | the same |
| `low`, `medium`, `high` | themselves | the same, byte for byte |
| `chat_template_kwargs: {"enable_thinking": false}` | ignored: runs at `xhigh` | byte for byte `low` |
| top-level `reasoning_effort: "none"` | runs at `xhigh` | byte for byte `low` |
| `none` in `chat_template_kwargs` | HTTP 500 | byte for byte `low` |
| `minimal` | HTTP 400 | byte for byte `low` |
| `max` | HTTP 400 | byte for byte `xhigh` |
| an unknown name | HTTP 500 | HTTP 500 |

Re-probed on b13880 (v1.3.0 plus 15 commits), 2027-01-02: the right-hand column on the booted slug, both endpoints, and
the middle one through `/apply-template` on the CPU. Every row is the same, so the block is still needed.

Strata and QEngine already serve this model with the same folds (`engines/strata.yml`, `engines/qengine.yml`), and our
agent setups offer `minimal` and `max` for its model id, so without the block an agent moved from one of them to
llama.cpp gets errors.

`bench.sh` sends thinking off, so with the block its numbers are at effort `low`, as on the two other engines.

## The change

Inserted after the template's own default (`reasoning_effort | default('xhigh', true)`) and before the check that raises:

```jinja
{%- if (enable_thinking is defined and enable_thinking is false) or reasoning_effort in ['none', 'minimal'] -%}
    {%- set reasoning_effort = 'low' -%}
{%- elif reasoning_effort == 'max' -%}
    {%- set reasoning_effort = 'xhigh' -%}
{%- endif -%}
```

plus its `{#- club-3090 PATCH … -#}` comment.

## Base

`tokenizer.chat_template` of `Muse-Glimmer-1.5-30B-Q8_0.gguf` (`unsloth/Muse-Glimmer-1.5-30B-GGUF` at revision
`3fd47b68`), read 2026-12-26: 17,034 bytes, sha256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`.
The template in ISTA-DASLab's GSQ-RCO GGUF of the model is byte-identical.

To re-vendor: extract the template from the new GGUF, add the block again, and update the hash here and in
`scripts/tests/test-glimmer15-gguf-template.sh`:

```bash
MODEL_DIR=... bash scripts/tests/test-glimmer15-gguf-template.sh
```
