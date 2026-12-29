# vLLM: release notes per pin

What each vLLM pin changes for the catalog's `vllm-stable` slugs, from v0.36.0. The engine page, [VLLM.md](../VLLM.md), keeps
the current state: the settings, the measurements and the traps. Earlier pins are the dated "vLLM stable pin" rows in
[UPSTREAM.md](../../UPSTREAM.md) and the engine profile's `# pin-earlier:` line
(`scripts/lib/profiles/engines/vllm-stable.yml`).

## v0.36.0 (pinned 2026-12-28; rollback v0.34.0)

`vllm/vllm-openai:v0.36.0`, index digest `sha256:690e6f53…`, built from `770a0d5ea` (the image's revision label). It brings in
v0.35.0 too, which was never pinned here. Image: CUDA 13.0 → 13.2, Python 3.12 → 3.14, FlashInfer 0.7.6.post1, humming-kernels
0.1.20; PyTorch stays 2.14.0. It runs on the reference rig's 610.57.04 driver.

**What reaches our slugs** (from the release notes and the source; not measured here unless "Boots" says so):
- **Prefix cache with the MTP drafter** (`#66234`). Until v0.34.0 a cache hit had to give up its last block, because the hidden
  state there could come from rejected draft tokens. Each block's hash now also covers the next token, so a hit proves the
  boundary. This replaces the mechanism our `vllm-pr48375` patch repaired.
- **Hybrid models resume from the cache in one prefill pass instead of three** when the hit ends inside a block (`#66938`), and
  states a decode has passed are kept (`#67053`). With many users at once those extra states can cause preemptions (upstream issue
  `#74863`, open); `--prefix-cache-retention-interval None` avoids it. One user at a time doesn't meet it.
- **GDN layers:** faster convolution in prefill (`#69135`), faster MTP decode with 16-bit states (`#69065`), and draft checks of up to 16 tokens in one
  fused step (`#70253`).
- **DFlash2:** query/key normalisation, rotary embedding and KV writes run as one kernel (`#72349`).
- **Sampling:** an exact top-k / top-p sampler that upstream measures at about three times the speed (`#66792`).
- **Media URLs** that can't be reached return HTTP 422 after retries, and an out-of-range `top_k` returns HTTP 400.
- **Kernel choice on a 3090 is unchanged:** INT4 runs on Marlin, `W4A8=1` on humming, FP8 weights on Marlin.

**Patches.** The DFlash2 slugs' FA2 FP8-KV kernels are built for one PyTorch, CUDA and Python, so our fork builds them again in
this image; every check of its README passes on RTX 3090s. Two installers had `python3.12` in a path and now find the installed
vLLM, and the humming one accepts a changed line. `vllm-pr48375` prints `not needed` and changes nothing: with only its path fixed
it still applied, and the first prefix-cache lookup then failed with a `NameError`. The effort-budget, FlashInfer and
drafter patches apply as before. The upstream fixes behind the remaining patches are all still open.

**Flags:** the command lines of 61 composes, 1,694 flags, parse on the new image. Gone upstream: `--mamba-cache-mode`,
`--disable-cascade-attn` and `--log-config-file`; no compose passes them. `--no-enable-extensible-kv-cache` stays.

**Newly in a release:** Qwen4 (`#71659`) and Inkling 2 Mini on RTX 3090s, with opt-in FP8 KV (`#69028`, `#69165`, `#70581`).
`vllm/qwen4-35b-a3b-single-fast` moved to this image on 2026-12-28 ([VLLM_QWEN4.md](../VLLM_QWEN4.md)) and its engine
`vllm-qwen4` is archived. The three `vllm/inkling-2-mini-*` slugs moved the same day from the image club-3090 built for them,
and `vllm-inkling` is archived; [VLLM_INKLING.md](../VLLM_INKLING.md) has the comparison.

**Gemma 4 12B on one card** (`vllm/gemma-12b-single-int8-mtp`, `vllm/gemma-12b-qat-w4a16-single`) moved here on 2026-12-29 from
vLLM's `gemma4-unified` preview tag, and `vllm-gemma4-unified` is archived. The architecture has been in stock vLLM since v0.24.0;
what held the slugs back was their MTP drafter, which crashed while capturing CUDA graphs (`#48503`) until `#53884`. The vision
patch of the QAT slug is gone: vLLM now leaves that layer unquantized by itself (`#44494`), and one `--hf-overrides` key supplies the
setting its checkpoint leaves out. Two things to know on this architecture:
- **Sliding-window layers reserve KV for two batches in flight** (`#49878`, since v0.26, open), so a larger
  `--max-num-batched-tokens` costs KV. The slugs pass 2496.
- **2496 is also the floor** while video input is on: a media item can't be split over batches, and vLLM refuses to start below it.

Both slugs now run in bf16. Their compose files asked for fp16, and in fp16 the QAT slug read every test picture as noise on v0.36.0
while text and tool calls worked: the picture embedder's first layer reaches 109,624 on them and fp16 stops at 65,504. Not tested
on the preview image.

**Gemma 4 26B-A4B** changed on 2026-12-29 too. `vllm/gemma-26ba4b-single` moved here from v0.22.0 (`vllm-gemma-stable`, which now
has only deprecated slugs) and goes from 176K to 262K of context. It keeps INT8 per-token-head KV. Stock vLLM recalls correctly with
it on this model, but leaves half of each global-layer page empty, so one card fits 137K; a small
[patch](../../../models/gemma-4-26b-a4b/vllm/patches/vllm-pr63347-padded-global-blocks/README.md) after the open `#63347` fills the
page. It replaces the ~240-line overlay of `#40391`. `vllm/gemma-26ba4b-dual` drafts again: MTP had been off since 2026-07-01
because it broke streamed tool calls (`#39043`). Both slugs got 60 of 60 streamed two-tool calls right, up to eight at a time.
Both recalled every phrase up to 240K tokens and passed the soak with no memory growth. The one-card slug leaves about 500 MiB free,
so `verify-stress` ends on its spare-memory check (it wants 1,024). The 8-pack was not re-run.

**Boots** (2026-12-28; two RTX 3090s with NVLink, 230 W a card, custom all-reduce off; each its own start through `switch.sh`,
`bench.sh` first, then `verify-full`: all pass, vision 4/4 on the 27B slugs, no error lines, no restarts):

| Slug | Narrative / code, tok/s | Prefill at 10K / 90K, tok/s | KV pool | Draft acceptance length |
|---|---|---|---|---|
| `vllm/qwen38-27b-dual-ultrafast` (DFlash2, the rebuilt kernels) | 142.8 / 254.4 | 3,721 / 2,362 | 546,981 tokens | 3.89 in the bench, 3.71 in verify-full |
| `vllm/qwen38-27b-dual-fast` (MTP) | 103.2 / 142.2 | 3,602 / 2,191 | 598,589 tokens (602,678 on v0.34.0) | 3.50 in the bench, 2.93 in verify-full |
| `vllm/qwen38-27b-dual-max` (FP8 weights, MTP) | 84.2 / 107.0 | 1,746 / 1,318 | 281,765 tokens | 3.07 in the bench, 2.90 in verify-full |
| `vllm/qwen4-35b-a3b-single-fast` (one card, MTP; vision off) | 180.0 / 228.2 | 7,416 / 7,254 | 205,506 tokens | 2.36 in the bench, 2.28 in verify-full |
| `vllm/inkling-2-mini-dual-fast` (BF16 KV, DSpark) | 125.5 / 187.9 | 5,855 / 4,630 | 312,246 tokens | 2.63 in the bench, 2.75 in verify-full |
| `vllm/inkling-2-mini-single-max` (one card, FP8 KV, no drafter) | 78.0 / 78.1 | 2,954 / 2,197 | 245,900 tokens | — |
| `vllm/inkling-2-mini-single-fast` (one card, FP8 KV, DSpark) | 87.9 / 138.6 | 2,878 / 2,235 | 147,742 tokens | 2.67 in the bench, 2.95 in verify-full |
| `vllm/gemma-12b-single-int8-mtp` (one card, BF16 KV, MTP; 2026-12-29) | 117.1 / 150.0 | 1,890 / 884 | 337,167 tokens | 3.42 in the bench, 3.09 in verify-full |
| `vllm/gemma-26ba4b-single` (one card, INT8 KV, MTP; 2026-12-29) | 199.9 / 260.3 | 4,744 / 1,718 | 272,493 tokens | 3.34 in the bench, 3.22 in verify-full |
| `vllm/gemma-26ba4b-dual` (BF16 KV, MTP; 2026-12-29) | 270.5 / 349.2 | 7,891 / 2,920 | 657,487 tokens | 3.25 in the bench, 3.40 in verify-full |
| `vllm/gemma-12b-qat-w4a16-single` (one card, BF16 KV, MTP; 2026-12-29) | 132.3 / 172.5 | 2,030 / 932 | 546,147 tokens | 2.44 in the bench, 2.64 in verify-full |

There is no v0.34.0 bench of these slugs on these cards, so this is not a before and after.

On `dual-fast`, with MTP and the prefix cache both on, questions about an 18,000-token list were asked with and without a cache
hit: 16 of 16 right each way, tool calls included, in 1.4 s from the cache against 5.8 s without.
A temperature-0 answer can still be worded differently when it comes from the cache. That is not a wrong cached state: on this
slug the first token's probabilities move more when the same prompt is prefilled in other chunks with no cache at all (0.20 mean
total variation over four prompts) than on a full cache hit (0.08), while two identical cold runs agree exactly.

**Not booted on this pin:** the one-card and multi-card 27B slugs, ThinkingCap, Qwen3.6, the 31B and two-card 12B Gemma slugs, Nanbeige and Nemotron.
On a 24 GB card `vllm/qwen38-27b-single-fast`, the one-slug rule's pick, runs without a drafter, so it would not have shown the
prefix-cache change; `dual-fast` was booted instead.
