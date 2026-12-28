# vllm-qwen4 — vLLM's day-0 Qwen4 image, until a vLLM release carries Qwen4

**Engine id:** `vllm-qwen4` · **Slug prefix:** `vllm/` · **Status of its slugs:** 🐣 Incubating · **Requires:** compute capability 8.6 (RTX 3090 class), one 24 GB card

## What it is

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) needs vLLM's Qwen4 support (`Qwen4MoeForConditionalGeneration`: hyper-connections, the QSA sparse-attention indexer, the PLE n-gram table, the MTP head). That support is vllm-project/vllm#71659, which merged to vLLM's main on 2026-12-04 and is first released in v0.36.0, the `vllm-stable` pin from 2026-12-28. The slug has not been booted there yet. vLLM published a day-0 image built from that PR, `vllm/vllm-openai:qwen4`, and this engine pins it by digest.

It is temporary by design (maintainer, 2026-12-06): now that a vLLM release carries Qwen4, the next step is to move the slug to `vllm-stable` and retire this engine.

## Image

- **Pinned:** `vllm/vllm-openai@sha256:63a160da…` (the `:qwen4` tag, pushed 2026-12-04), in `scripts/lib/profiles/engines/vllm-qwen4.yml` (`install.spec`). It pulls without credentials.
- **Inside:** vLLM `0.1.dev26393+gf247de72b` (the PR's head `90d317c0`), Python 3.14, transformers 5.24.1, and the Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) with a native Qwen4 chat renderer.
- **Pinned by digest because the tag can be re-pushed.** The slug's overlays are copies of files in this digest, so a re-pin re-derives them.

## Slugs

| Slug | Cards | Port | Weights | Notes |
|---|---|---|---|---|
| `vllm/qwen4-35b-a3b-single-fast` | 1 | 8241 | `autoround-int4-fp8ple`: club-3090's AutoRound W4A16 with Qwen's own FP8 n-gram table (`wasifb/Qwen4-35B-A3B-AutoRound-W4A16` @`94890df0`, with Qwen's 2026-12-07 MTP) | W4A8 (humming, int8 activations) plus int8 LM head, hyper-connections and shared experts, the input embedding in pinned host memory; FP8 KV; MTP n=2; 200,192 tokens on one card |

Measurements, with dates and settings, are in the compose header and the slug's baselines row.

## What club-3090 adds

The compose mounts whole-file overlays into the image, recorded in `scripts/lib/profiles/patches.yml`:

- **`vllm-qwen4-humming-w4a8`:** the catalogued `vllm-humming-w4a8` fixes (vllm#68194 via the open PR vllm#68202; vllm#68195, filed by us), applied to this image's `humming.py`. It also mounts a config that keeps the BF16 sparse-attention indexer out of humming (`modules_to_not_convert`).
- **`vllm-qwen4-club3090-w8`:** lulakien's W8 GEMM (the kernel `vllm-inkling` bakes in) and our Qwen4 hooks. The hooks put int8 per-channel weights on the LM head, the hyper-connection mixers and the shared experts, and keep the input embedding in pinned host memory.
  - It is a community engine patch, so it is an exception to the upstream-first rule, approved by the maintainer on 2026-12-06.
  - On one card, against W4A8 alone at MTP n=1, it raises the context from 92,928 tokens to 223,872 and decode from 158.8 / 175.0 to 187.8 / 205.5 tok/s.
- **Reasoning and sampling:** the compose follows the Qwen4 template.
  - `ENABLE_THINKING=true` (the default) sends `REASONING_EFFORT` (low, high or xhigh; high by default) as the default effort, with the model card's thinking sampler except its presence penalty: **1.5, not the card's 0** (`PRESENCE_PENALTY` overrides; next bullet).
  - `ENABLE_THINKING=false` sends `reasoning_effort: off` and the instruct sampler.
  - `--reasoning-effort-map` folds medium, minimal and max onto the template's levels. A request's own effort wins.
- **Thinking budget by effort, and presence 1.5 while thinking (2026-12-08).** The compose mounts the Qwen3.8 slugs' `vllm-effort-budget` and `vllm-default-thinking-budget` patches (both self-tests pass on this image) with a rung of its own for `high`: low 8192 · medium 16384 · **high 16384** (the default effort) · xhigh 32768.
  - Why: Qwen4 narrates in agent sessions that send their earlier thinking back ("I'm going to run the command now", hundreds of times before the tool call), and vLLM has no forced close near `max_tokens`. On one captured agent request at the card's sampler, 5 of 10 replies ran to the token cap inside thinking with no tool call. With presence 1.5 and the budget, none did. The measurements, on both engines: [QENGINE.md → "Qwen4 narration in agent sessions"](QENGINE.md#qwen4-narration-in-agent-sessions).
  - **On this image only the floor applies.** The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) builds requests without the Python chat path the effort hook patches, so every request without its own budget gets the default effort's budget, 16384, whatever effort it asks for. Measured with `scripts/probe-effort-budget.sh` on tiny budgets: `low` and `xhigh` requests both got the floor, while an explicit `thinking_token_budget`, thinking off and the Responses API behave as on the Qwen3.8 slugs. `REASONING_EFFORT=xhigh` raises the floor to 32768, and `THINKING_BUDGET_HIGH` moves it. `/v1/messages` answers HTTP 501 on this frontend.
  - Measured on the captured agent request (30 replays, the compose's defaults): no reply ran to the cap without a tool call (stock: 5 of 10), 2 of 30 still narrated more than 50 lines, all bounded at about 16.7K tokens. verify-full passes; verify-stress passes every probe and recalls to 183,536 tokens, with the slug's known VRAM-margin advisory (712 MB).
  - The cost of presence 1.5: more stray Chinese words in the thinking, 15 of 266 replies at 1.25-1.5 against 2 of 260 at 0 on the same request, with the answers staying English. Details in [QENGINE.md](QENGINE.md) "Qwen4 narration in agent sessions".
  - A request's own `thinking_token_budget` / `presence_penalty` wins. `THINKING_BUDGET_LOW` / `_MEDIUM` / `_HIGH` / `_XHIGH` override a rung, `THINKING_BUDGETS=off` turns the budget off, and `PRESENCE_PENALTY=0.0` restores the card's row. The boot log carries one `[effort-budget] v1` readback line.
- **The n-gram table** (20.5 GB, FP8) stays in the checkpoint files and is read through the page cache (`--engram-config.disk_offload`), never on the GPU.
- **FP8 KV on sm_86:** the image's QSA FP8 path stores the KV as uint8 and decodes the bytes below SM89. `compat.py` allows FP8 KV on sm_86 for this engine and model only.

## Known gaps

- **Quality is unmeasured.** W4A8 and the int8 heads change precision; no 8-pack yet.
- **Vision is off** (`--limit-mm-per-prompt image 0`).
- **`--no-async-scheduling` costs 24% decode on this model.** The compose never sets it.
- **Upstream:** vllm#71659 (merged, unreleased) is the move to `vllm-stable`; the humming rows in [UPSTREAM.md](../UPSTREAM.md) say when the humming fixes can go.
