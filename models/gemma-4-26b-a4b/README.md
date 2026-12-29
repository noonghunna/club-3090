# Gemma 4 26B-A4B on RTX 3090s

[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) is a mixture-of-experts model with about 4B active parameters.
Both configurations below serve the full 262,144-token context with tool calls and speculative decoding, text only.

| Slug | Cards | KV | Compose |
|---|---|---|---|
| `vllm/gemma-26ba4b-single` | 1 | INT8 per token and head | [single/awq/int8.yml](vllm/compose/single/awq/int8.yml) |
| `vllm/gemma-26ba4b-dual` | 2 | bf16 | [dual/awq/mtp.yml](vllm/compose/dual/awq/mtp.yml) |

Speeds are in [`BENCHMARKS.md`](../../BENCHMARKS.md).

## Run it

```bash
WITH_ASSISTANT_DRAFT=1 bash scripts/setup.sh gemma-4-26b-a4b    # weights + the drafter both slugs use
bash scripts/switch.sh vllm/gemma-26ba4b-single
bash scripts/switch.sh vllm/gemma-26ba4b-dual --force           # experimental, so it needs --force
```

`SPEC_N=0` in front of `switch.sh` starts either slug without the drafter.

## Weights

| | Repo | Notes |
|---|---|---|
| Model | [`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit) | 17 GB, AWQ 4-bit |
| Drafter | [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) | ~0.97 GB, drafts 4 tokens at a time |

Intel's AutoRound INT4 of this model doesn't start on a 3090: its experts are 704 wide, which vLLM's 4-bit kernel for these cards
can't take in groups of 128.

## Patches

The one-card slug carries [one small vLLM patch](vllm/patches/vllm-pr63347-padded-global-blocks/README.md), which is what makes 262K
fit on 24 GB. The two-card slug has none.
