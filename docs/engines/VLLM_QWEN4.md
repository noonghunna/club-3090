# Qwen4-35B-A3B on vLLM

**Engine id:** `vllm-stable` · **Slug prefix:** `vllm/` · **Status of its slug:** 🐣 Incubating · **Requires:** compute capability 8.6 (RTX 3090 class), one 24 GB card

## What it is

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) needs `Qwen4MoeForConditionalGeneration`: hyper-connections, the QSA sparse-attention indexer, the PLE n-gram table and the MTP head. vLLM has it since v0.36.0 (vllm-project/vllm#71659), so the slug runs on the stock image the other vLLM slugs use; [VLLM.md](VLLM.md) is that engine's page, and this page holds what is specific to Qwen4.

From 2026-12-06 to 2026-12-28 the slug ran on an engine of its own, `vllm-qwen4`: vLLM's day-0 Qwen4 image plus four whole-file overlays. That engine is archived (`scripts/lib/profiles/engines/_archived/vllm-qwen4.yml`).

## Slug

| Slug | Cards | Port | Weights | Notes |
|---|---|---|---|---|
| `vllm/qwen4-35b-a3b-single-fast` | 1 | 8241 | `autoround-int4-fp8ple`: club-3090's AutoRound W4A16 with Qwen's own FP8 n-gram table (`wasifb/Qwen4-35B-A3B-AutoRound-W4A16` @`94890df0`, with Qwen's 2026-12-07 MTP) | W4A8 (humming, int8 activations), int8 LM head, the input embedding in pinned host memory; FP8 KV; MTP n=2; 200,192 tokens on one card |

Measurements, with dates and settings, are in the compose header and the slug's baselines row.

## How 200K tokens fit on one card

- **W4A8 on humming** needs the shared `vllm-humming-w4a8` patch (vllm#68194 through the open PR vllm#68202; vllm#68195, filed by us) and a config that keeps the BF16 sparse-attention indexer out of humming ([patches/README.md](../../models/qwen4-35b-a3b/vllm/patches/README.md)).
- **The LM head is int8**, one scale per output channel, quantized while loading: `--quantization-config` with a target on `lm_head`. It is a vLLM option that works next to `--quantization humming`.
- **The input embedding (0.95 GiB) stays in pinned host memory** and is read over PCIe: `--cpu-offload-gb 1 --cpu-offload-params embed_tokens`.
- **The n-gram table** (20.5 GB, FP8) stays in the checkpoint files and is read through the page cache (`--engram-config.disk_offload`), never on the GPU.
- **FP8 KV on sm_86:** the QSA FP8 path stores the KV as uint8 and decodes the bytes below SM89. `compat.py` allows FP8 KV on sm_86 for this engine and model.
- **What the old engine's overlays did:** the int8 head, int8 hyper-connections and int8 shared experts ran on a community kernel, and the embedding offload was ours. vLLM's own options replace the head and the embedding. The hyper-connections and shared experts are BF16 again: v0.36.0 has fused 3090 kernels for the hyper-connection mixers that read those weights directly, so an int8 copy can't be hooked in front of them.

## Reasoning, sampling and the thinking budget

- **The compose follows the Qwen4 template.**
  - `ENABLE_THINKING=true` (the default) sends `REASONING_EFFORT` (low, high or xhigh; high by default) as the default effort, with the model card's thinking sampler except its presence penalty: **1.5, not the card's 0** (`PRESENCE_PENALTY` overrides; next bullet).
  - `ENABLE_THINKING=false` sends `reasoning_effort: off` and the instruct sampler.
  - `--reasoning-effort-map` folds medium, minimal and max onto the template's levels. A request's own effort wins.
- **Thinking budget by effort, and presence 1.5 while thinking (2026-12-08).** The compose mounts the Qwen3.8 slugs' `vllm-effort-budget` and `vllm-default-thinking-budget` patches with a rung of its own for `high`: low 8192 · medium 16384 · **high 16384** (the default effort) · xhigh 32768.
  - Why: Qwen4 narrates in agent sessions that send their earlier thinking back ("I'm going to run the command now", hundreds of times before the tool call), and vLLM has no forced close near `max_tokens`. On one captured agent request at the card's sampler, 5 of 10 replies ran to the token cap inside thinking with no tool call. With presence 1.5 and the budget, none did. The measurements, on both engines: [QENGINE.md → "Qwen4 narration in agent sessions"](QENGINE.md#qwen4-narration-in-agent-sessions).
  - **Only the floor applies.** The Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) builds requests without the Python chat path the effort hook patches, so every request without its own budget gets the default effort's budget, 16384, whatever effort it asks for. Measured on v0.36.0 (2026-12-28) with `scripts/probe-effort-budget.sh` on tiny budgets: `low` and `xhigh` requests both got the floor, while an explicit `thinking_token_budget`, `budget_tokens` on `/v1/messages`, thinking off and the Responses API behave as on the Qwen3.8 slugs. `REASONING_EFFORT=xhigh` raises the floor to 32768, and `THINKING_BUDGET_HIGH` moves it.
  - Measured on the captured agent request on the old image (30 replays, the compose's defaults, 2026-12-08): no reply ran to the cap without a tool call (stock: 5 of 10), 2 of 30 still narrated more than 50 lines, all bounded at about 16.7K tokens. Not repeated on v0.36.0.
  - The cost of presence 1.5: more stray Chinese words in the thinking, 15 of 266 replies at 1.25-1.5 against 2 of 260 at 0 on the same request, with the answers staying English. Details in [QENGINE.md](QENGINE.md) "Qwen4 narration in agent sessions".
  - Requests that send no `presence_penalty` do get the 1.5 on v0.36.0 (2026-12-28): asked to repeat a word 60 times at temperature 0, 16 of 16 replies with an explicit 0.0 ran to the token cap, against 1 of 16 that sent none and 4 of 16 with an explicit 1.5.
  - A request's own `thinking_token_budget` / `presence_penalty` wins. `THINKING_BUDGET_LOW` / `_MEDIUM` / `_HIGH` / `_XHIGH` override a rung, `THINKING_BUDGETS=off` turns the budget off, and `PRESENCE_PENALTY=0.0` restores the card's row. The boot log carries one `[effort-budget] v1` readback line.

## Known gaps

- **Quality is unmeasured.** W4A8 and the int8 head change precision; no 8-pack yet.
- **Vision is off** (`--limit-mm-per-prompt image 0`).
- **MTP n=3 and n=4** were measured only on the old image.
- **`--no-async-scheduling` costs 24% decode on this model** (old image). The compose never sets it.
- **Upstream:** the humming rows in [UPSTREAM.md](../UPSTREAM.md) say when the humming fixes can go.
