# Inkling-2-Mini on vLLM

**Engine id:** `vllm-stable` · **Slug prefix:** `vllm/` · **Status of its slugs:** 🐣 Incubating · **Requires:** compute capability 8.6 (RTX 3090 class; nothing else is tested), one or two 24 GB cards

## What it is

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines' looped MoE with
vision, shipped as one mixed NVFP4 + MXFP8 ModelOpt checkpoint (19.5 GB of weights plus its 0.64 GB DSpark
drafter). Stock vLLM runs it on RTX 3090s since v0.35.0 (vllm#69028 and #69165), with FP8 KV since #70581, so the slugs run
on the image the other vLLM slugs use; [VLLM.md](VLLM.md) is that engine's page, and this page holds what is specific
to Inkling-2-Mini.

From 2026-11-21 to 2026-12-28 the slugs ran on an image club-3090 built, `vllm-inkling`, because vLLM's launch image
refused anything below Hopper. "The retired image" below says what it did and what changed.

## Slugs

| Slug | Cards | Port | Notes |
|---|---|---|---|
| `vllm/inkling-2-mini-dual-fast` | 2 | 8226 | TP=2, 262K (the maintainer's cap), BF16 KV, DSpark 7 tokens, `--max-num-seqs 8` |
| `vllm/inkling-2-mini-single-max` | 1 | 8227 | 240K, FP8 KV, no drafter, util 0.94 |
| `vllm/inkling-2-mini-single-fast` | 1 | 8228 | 142K, FP8 KV, DSpark 7 tokens, util 0.94 |

**How the one-card windows fit.**
- `--max-num-batched-tokens 512 --max-num-seqs 2 --no-async-scheduling`: the sliding-window and conv-state caches
  reserve window plus in-flight tokens per request, so small batches are what leave room for the window.
- FP8 KV: BF16 KV topped out at about 97K on one card.
- The input embedding (0.86 GiB) stays in pinned host memory (`--cpu-offload-gb 1 --cpu-offload-params embed_tokens`).
  On `single-max` that raises the memory for KV from 3.41 to 4.27 GiB, and speed doesn't change.
- Every slug passes `--no-enable-extensible-kv-cache`, because vLLM's extensible KV cache held back about 2.9 GiB a card
  on this model (vLLM 0.34).

**Why not 262K on one card.** One 262K request needs 4.51 GiB of KV on `single-max` against 4.27 GiB there (vLLM's
estimate: 246,656 tokens). `single-fast` has less room, because the drafter keeps its own KV in BF16. Util 0.95 left less
than verify-stress's 1,024 MB of free VRAM on the old image.

**Why BF16 on two cards:** with FP8 KV the same config was slower on the old image's overlay (105.80 / 158.25 against
113.98 / 164.07 on 2026-11-21), and one verify-full request looped on both boots tried. It hasn't been tried on stock vLLM.

Measurements, with dates and settings, are in the compose headers and in [BENCHMARKS.md](../../BENCHMARKS.md)
(Inkling-2-Mini).

## What club-3090 adds

No engine patches. The composes add:
- **Our launch knobs:** `SPEC_N` sets the DSpark depth (0, or `SPEC=off`, turns the drafter off) and
  `DRAFT_SAMPLE_METHOD` picks `probabilistic` (the default, vLLM's recipe) or `greedy`. `REASONING_EFFORT` becomes
  `--default-chat-template-kwargs`, the effort a request that sends none gets (`high` by default, the template's own).
  A request's own `chat_template_kwargs.reasoning_effort` or top-level `reasoning_effort` wins.
- **Our compose conventions** on vLLM's flags: internal port 8000, `BIND_HOST` / `ESTATE_PORT` / `ESTATE_CONTAINER`,
  the launcher's GPU choice, the restart knob, the cache mounts with the host GID and `umask 0002`, and on two cards
  `detect_nvlink.sh` for the peer transport.

## The retired image

`ghcr.io/noonghunna/vllm-inkling-club3090` (engine `vllm-inkling`, archived; recipe in
[`models/inkling-2-mini/vllm-inkling/image/`](../../models/inkling-2-mini/vllm-inkling/image/README.md)) was vLLM's launch
image with its two op libraries rebuilt for sm_86 and a diff baked in. The launch image's compiled ops carried sm_100
code (plus Marlin's sm_80) only, so on a 3090 `moe_align_block_size` returned its buffers unwritten, with no error. The
one-card slugs were to stay on it until a release ran FP8 KV on sm_86 at full speed; v0.36.0 does.

**What the move costs: about 10–12% decode on `dual-fast` and `single-max`, and 8,000 tokens of window on `single-fast`** (150,000 → 142,000),
whose decode is within its run-to-run spread of the old image's.
What it brings: faster prefill, most of all on one card, and no image of ours to maintain.

The numbers, on the same RTX 3090s at 230 W (`bench.sh`, wall tok/s narrative / code; prefill at 10K / 90K, one-card 10K figures leave out one slow
run in three, which both images show):

| Slug | Old image r2 (2026-11-27) | Stock v0.36.0 (2026-12-28) |
|---|---|---|
| `dual-fast` | 138.2 / 207.1 · 5,817 / 4,454 · pool 327,414 | 124.6 / 185.3 · 5,855 / 4,630 · pool 312,246 |
| `single-max` | 88.0 / 87.6 · 2,737 / 1,643 · pool 243,989 | 77.3 / 77.2 · 2,954 / 2,197 · pool 245,900 |
| `single-fast` | 91.7 / 138.7 · 2,692 / 1,660 · pool 155,935 | 87.4 / 136.9 · 2,878 / 2,235 · pool 147,742 |

The decode difference is the old image's int8 weights (`VLLM_INKLING_W8`: attention, the LM head and the drafter, on a
community kernel from lulakien/inkling2-mini-3090-recipe). Stock vLLM reads those weights as BF16 and has no option for them on
this model; the same image without them measured 76.7 / 76.4 on `single-max`. `VLLM_INKLING_W8` does nothing now.

## Known gaps

- **Quality:** not measured (no 8-pack), and no soak.
- **Reasoning loops:** the model card warns of long reasoning loops, "particularly when debugging code", and
  recommends output-token and agent-turn limits. Cap `max_tokens` on agent traffic.
- **Always reasons:** the template reads `reasoning_effort` (minimal … xhigh), not `enable_thinking`, and its
  minimum doesn't switch reasoning off. `none` reaches the template as 0.0, which reasoned more than `minimal` in the
  2026-11-21 probe.
- **Sampling:** the checkpoint's `generation_config` sets temperature 1.0, which is what a request that names none
  gets. The bench ran at the stack's 0.6 / 0.95 / 20, and DSpark's acceptance depends on the temperature, so treat the
  drafter's measured gain as an upper bound.
- **KV calculator:** kv-calc can't model the looped core, so the slugs are `kvcalc_key: SKIP` and `switch.sh
  --explain` gives no fit verdict.
