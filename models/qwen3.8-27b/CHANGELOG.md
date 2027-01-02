# Qwen3.8-27B — Changelog

Dated history for Qwen3.8-27B configs in this repo. Append-only — add a new entry, don't rewrite past ones.

## 2027-01-02 — llama.cpp slugs: a request's `none` turns thinking off

On `llamacpp/qwen38-27b-single-iq4xs`, `-dual-q8kxl` and `-swift15-iq3s-mtp`, a request with `reasoning_effort: "none"` (Hermes Agent's
`/reasoning none`, for example) used to think at `xhigh`, the most thinking there is. It now gets no thinking. The composes
started llama-server with `--reasoning on`, which overrules the request; they now start it with `--reasoning auto`. Everything else is as before:
thinking is on by default, at `medium`, and `INSTRUCT=1` turns it off for every request. The gateway now advertises that these slugs take `none`.
If you saved `REASONING=on`, clear it to get this.

Turning thinking off for one request keeps the thinking sampler (temperature 1.0, top_p 0.95, presence_penalty 0.0). The model card's
values without thinking are 0.7 / 0.80 / 1.5; send them with the request.

Prompts were compared for both templates with the old and the new setting: only `none` and `off` change. `-single-iq4xs` booted with
the change on one RTX 3090 (230 W, llama.cpp b13880, MTP n=2, q4_0 KV, 262,144 tokens): `bench.sh` 48.5 / 57.4 tok/s narrative / code,
prefill 1,095 / 756 tok/s at 10K / 90K, 21,968 MiB at the bench's peak, `verify-full` all pass with vision 4/4. The other two
slugs were not booted with it. Details: `llama-cpp/patches/qwen38-gguf-reasoning-effort-template/PROVENANCE.md`.

## 2026-12-28 — `vllm/qwen38-27b-dual-max` booted on vLLM v0.36.0

The FP8-weights slug (MTP n=3, FP8 KV, 262,144 tokens) on two RTX 3090s with NVLink, 230 W a card, custom all-reduce off, its own
start: `bench.sh` 84.2 / 107.0 tok/s narrative / code, prefill 1,746 / 1,318 tok/s at 10K / 90K, a KV pool of 281,765 tokens,
46,500 MiB over both cards at its peak. `verify-full` all pass, vision 4/4. With MTP and the prefix cache both on, 8 of 8 questions about
a long list were answered right cold and 8 of 8 from the cache. The slug's first row (2026-08-17: 67.4 / 85.8 on vLLM v0.27.1) was measured on
other cards without NVLink, so the difference isn't all vLLM's.

## 2026-12-28 — vLLM slugs move to v0.36.0

`vllm-stable` moves from v0.34.0 to v0.36.0 (v0.35.0 skipped). Its image is Python 3.14 and CUDA 13.2, so the FA2 FP8-KV
kernels of the DFlash2 slugs are rebuilt in our fork (`ghcr.io/noonghunna/fa2-fp8kv-sm86@sha256:8ca0bfe2…`, artifact
`e943257b…`), and two patch installers no longer assume `python3.12`. The prefix-cache fix `vllm-pr48375` is no longer needed:
vLLM replaced the mechanism (vllm#66234), and the installer says so and changes nothing. No setting changed.

Booted on two RTX 3090s with NVLink (230 W a card), each its own start, `verify-full` all pass with vision 4/4:
`-dual-ultrafast` 142.8 / 254.4 tok/s narrative / code, prefill 3,721 / 2,362 tok/s at 10K / 90K; `-dual-fast` 103.2 / 142.2 and
3,602 / 2,191. Neither has a v0.34.0 bench on these cards to compare with. The other slugs were not booted on this pin.
Release notes: `docs/engines/changelogs/VLLM.md`.

## 2026-12-28 — SGLang slugs move to v1.0.1

The `sgl/qwen38-27b-*` slugs now run `lmsysorg/sglang:v1.0.1` (from v0.5.23) with the same two patches and the same settings.
`-single-fast` booted on one RTX 3090 at 230 W, where it runs without a drafter: 33.1 / 33.1 tok/s narrative / code, prefill
about 1,470 tok/s at 10K, `verify-full` all pass with vision 4/4. The dual and multi-card slugs, and the drafters, were not booted
on this pin; their command lines were checked against the new image. v1.0 refuses image URLs on a private network address
(base64 images are fine). Release notes: `docs/engines/changelogs/SGLANG.md`.

## 2026-12-28 — QEngine 27B slugs: the two start-up files come from release v2.4.0

QEngine is faster on this model with two files from its GitHub releases, `model_mtp_ft.safetensors` (a tuned MTP head)
and `token_rank.bin` (the draft vocabulary). Its server downloads them at the first start from its *latest* release, and
v2.5.0 to v2.7.1 don't carry them (bpx03/QEngine#150 fixed that on v2.4.0 only). So a first start of
`qengine/qwen38-27b-{dual,multi3,multi4}` without them in the weights folder got a 404, one warning line and the stock
head (upstream: ~8-9% fewer accepted drafts). The three composes now set `QE_ASSETS_URL` to release v2.4.0.

Checked on the pinned 2.7.1 image: with QEngine's default the download fails with the 404, with v2.4.0 both files arrive
and match their checksums. `-dual` booted from a weights folder without them. The first start gave up waiting after two
minutes on a slow line and served with the stock head, as designed; the second used both files and the DFlash2 drafter:
163.80 / 321.85 tok/s narrative / code, prefill 3,085 / 2,461 tok/s at 10K / 90K (two RTX 3090s, 230 W a card), `verify-full`
passes 11 of 11, vision 4/4. First boot of this slug on 2.7.1. The other two were not booted. The headers also say now that
QEngine's loop guard is off on this model by default (since 2.6.0).

## 2026-12-26 — llama.cpp pin v1.1.1 → release v1.2.0 (b13368)

`llama-cpp-local` moves to release v1.2.0 (`ghcr.io/ggml-org/llama.cpp@sha256:e9f4537d…`, commit `7b923e60a`). This
model's three llama.cpp composes (`dual-q8kxl`, `single-iq4xs`, `swift15-iq3s-mtp`) change only their image pin.

`llamacpp/qwen38-27b-single-iq4xs` booted on it (MTP drafting) for the reasoning-effort claims: nothing changed since
v1.1.0. A top-level `reasoning_effort: "none"` still renders as `xhigh`, and only `chat_template_kwargs
{"enable_thinking": false}` turns thinking off. It was not benched. The other two were not booted: `dual-q8kxl`'s
0.55 / 0.45 split was tuned before v1.2.0 made the draft context share its target's compute buffers
(ggml-org/llama.cpp#34202), so check both cards' memory on its next boot. Notes: `docs/engines/changelogs/LLAMA_CPP.md`.

## 2026-12-06 — HyperQwen :sha-ecec722 (vLLM 0.34.0) for `vllm-hyperqwen/qwen38-27b-single-ultrafast`

The `vllm-hyperqwen` pin moves from `:sha-3d6c954` (vLLM 0.33.0) to `:sha-ecec722` (`sha256:ba8e7ccc…`, commit
ecec7220), syv-ai's port of its patch series to vLLM 0.34.0. For this slug's setup (DFlash2 at 7 tokens, `CTX=fast`)
the launcher changes only the vLLM base and turns 0.34's extensible KV cache off by default, as our own vLLM composes
do; 64K and 8 slots stay (syv-ai booted every launcher profile at its shipped defaults on an RTX 3090 on 0.34,
DFlash2 at 7 tokens included). It also brings xgrammar fixes on the tool-call path (a tool call with no arguments is
bounded). The compose changes only its image pin and Engine line. Not booted: the slug's checkpoint isn't on the
reference rig.

## 2026-12-08 — QEngine 2.0.0 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 1.7.4 to 2.0.0 (`2.0.0-vision`, `sha256:e43559dd…`). For the 27B, 2.0.0 adds a host-staged copy-engine all-reduce for two cards without P2P (`QE_HOST_CE_2C`; upstream, prefill 10K / 90K +15 % / +12 %); this rig has P2P. The composes change
only their image pin and Engine line. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-07 — QEngine 1.7.4 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 1.7.3 to 1.7.4 (`1.7.4-vision`, `sha256:9357b49f…`). The 27B engine shares the archive-pinning fix (one slow host-memory registration no longer pauses archive pinning for 30 s); 1.7.4's batched-decode and Qwen4 / Flash-Next changes don't touch it. The composes change
only their image pin and Engine line. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-06 — QEngine 1.7.3 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 1.7.2 to 1.7.3 (`1.7.3-vision`, `sha256:b8ac5743…`). The server is 1.7.2's. The 27B
engine is rebuilt with the shared kernels, whose changes are reached only from the Qwen4 / Flash-Next code (an
out-of-memory fallback and a watchdog hook for D3's worker load, NF4 lookups for a new Qwen4 checkpoint). The
composes change only their image pin. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-06 — PrismML prism-b12303-ba8becb for the `llama-cpp-prism/qwen38-27b-*` slugs

The `llama-cpp-prism` pin moves from prism-b12232-f702476 to prism-b12303-ba8becb (`sha256:f52d2861…`), our
wrap of PrismML's own CUDA 12.8 release tarball. For the PQ2_0 weights both slugs serve on a 3090 it brings
upstream's norm fusions (PrismML-Eng/llama.cpp#499); the rest of the release is for other weight formats, GPUs
and backends. Greedy output on the MTP slug is byte-identical to b12232's and across SPEC_N 0 / 2 / 4. The
composes change only their image pin. Booted `llama-cpp-prism/qwen38-27b-single-ternary-mtp` (390 W): 93.47 /
135.35 tok/s narrative / code, then verify-full all pass with vision 4/4. Notes: the dated entry in
`scripts/lib/profiles/engines/llama-cpp-prism.yml`.

## 2026-12-05 — QEngine 1.7.2 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 1.7.1 to 1.7.2 (`1.7.2-vision`, `sha256:25e62288…`) the same day. 1.7.2 changes
only the Flash-Next family's engine code (`src/flash/`) and docs, so the 27B engine and the server are 1.7.1's.
The composes change only their image pin. Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-05 — QEngine 1.7.1 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 1.6.2 to 1.7.1 (`1.7.1-vision`, `sha256:7d159948…`), which carries 1.7.0
(out the same day). For the 27B, 1.7.0 adds load-time checks of every `weight_packed` / `weight_scale`
tensor (dtype, shape, byte size: a checkpoint in another layout now stops the start with the tensor's
name) and `tools/import_checkpoint.py` for AutoRound / GPTQ / compressed-tensors 27B exports; 1.7.1
doesn't touch the 27B engine. Upstream: the 27B gives 1.6.2's tokens. The composes change only their
image pin; nothing new is forwarded. Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-04 — llama.cpp pin b12973 → release v1.1.1 (b12977)

`llama-cpp-local` moves off the digest-pinned nightly b12973 to **release v1.1.1** = build **b12977**
(`ghcr.io/ggml-org/llama.cpp@sha256:e401af28…` = `server-cuda-v1.1.1`, commit `1579b02545…`). The bump
exists for the Qwen4 arch, and v1.1.1 carries it, so the nightly-digest workaround retires the same day
it was introduced — upstream publishes no image for b12974…b13001 (probed 2026-12-04), which is why
b12973 stood in that morning. `engine-pin-bump.sh` moved this model's three llama.cpp composes
(`dual-q8kxl`, `single-iq4xs`, `swift15-iq3s-mtp`) plus the other engines' composes.

**No flag or `LLAMA_ARG_*` change** between b12973 and b12977 that any compose here reads, and no
vendored overlay to re-validate (this engine carries none). ⚠️ **The effort disclosure is STALE to
b12973**: the qwen38-template claims in `scripts/lib/profiles/engines/llama-cpp-local.yml`
(`effort.evidence`) were measured on `server-cuda-b12973` and were NOT re-probed on this binary — the
boot leg of this bump ran the Qwen4 slug (`llamacpp/qwen4-35b-a3b-dual-udq4km`), not a qwen3.8 one.
Re-measure on a qwen3.8 llama.cpp boot before extending them.

## 2026-11-17 — vLLM v0.34.0: W4A8 moves to humming, KV sized the v0.33.0 way

`vllm-stable` moves to v0.34.0. That release removed Marlin's 8-bit activations (#65542), so every
W4A8 tier here (`vllm/qwen38-27b-*-fast`, `-superfast`, `-ultrafast`, single and multi included)
now serves `W4A8=1` as `--quantization humming` with `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'`.
The command line keeps `--quantization auto_round` and the entrypoint rewrites it; `W4A8=0` still
serves Marlin W4A16. Humming needs two fixes on these checkpoints, vendored as
`vllm/patches/vllm-humming-w4a8` (vllm#68194, the fix from open PR #68202; vllm#68195, ours), and
the boot log prints `[humming-w4a8] effective activations a_dtype=int8`.

v0.34.0's new extensible KV cache keeps a margin of at least 1 GiB on top of the memory fraction,
which cost `dual-max` its 262K fit. Every compose passes `--no-enable-extensible-kv-cache`, back to
v0.33.0's sizing.

Measured 2026-11-17 (2× RTX 3090, 230 W, one boot per arm): `dual-fast` loads 9.17 GiB a card, pools
602,678 tokens at 262,144 (605,009 on v0.33.0) and prefills 2,555 / 1,626 tok/s at 10K / 90K
(v0.33.0 Marlin W4A8: 2,030 / 1,409). `dual-max` pools 283,527 (285,111 on v0.33.0) and fills to
240,663 tokens under verify-stress. Boots on v0.34.0 with verify-full passing: `dual-fast`,
`dual-ultrafast` (the DFlash2 drafter keeps its own Marlin W4A16 checkpoint) and the slugs listed in
the bump PR.

## 2026-11-07 — HyperQwen moves to commit 6ab9bd05

`vllm-hyperqwen/qwen38-27b-single-ultrafast` now runs syv-ai's `:sha-6ab9bd0` (commit `6ab9bd05`,
2026-11-03; was `f382342d`), still vLLM 0.32.0. Its eight commits change nothing on this slug's default path:
- **Latent Sparse Attention** (`LSA=1`, syv-ai/HyperQwen#431): opt-in, and only with `SPEC=mtp CTX=long`. This slug
  is upstream's setup B (`SPEC=dflash2`), so the compose doesn't forward it.
- **A Cyrillic draft vocabulary** in `prepare/` (syv-ai/HyperQwen#423): for the MTP head's draft vocabulary, which this
  DFlash2 slug doesn't use.
- **A fix for a stored prefix that returned no cached tokens** (syv-ai/HyperQwen#424, issue syv-ai/HyperQwen#405): a hybrid Mamba target with a
  sliding-window drafter under sparse CPU KV retention. It reaches this slug only with a CPU KV tier
  added through `EXTRA_ARGS` (`--kv-offloading-size`); the default has none.
No setting our compose passes was renamed. On the reference rig (230 W) the slug booted in 280 s (a cold
start: the new image has an empty compile cache) on the same backend (FLASH_ATTN, bf16 KV, 64K, DFlash2
with 7 tokens a verify), with `reasoning_effort` low, and passed verify-full with a DFlash2 acceptance
length of 3.68. Boot test only: no new throughput numbers.

## 2026-10-31 — HyperQwen moves to commit f382342d

`vllm-hyperqwen/qwen38-27b-single-ultrafast` now runs syv-ai's `:sha-f382342` (commit
`f382342d`; was `6cd7265d`), still vLLM 0.32.0. The nine commits add an opt-in prefill path for
long `CTX=long` prompts on the pth-flash-attn INT8 cache (bounded FA2 slabs, syv-ai/HyperQwen#386,
with a fix for vLLM 0.32's warm-up stream), off unless `PTH_FA2_SLAB_PREFILL=1` and only with
`MAX_SEQS=1`, plus documentation. Neither reaches this slug's default (`CTX=fast`, bf16 KV), and
the compose forwards neither setting.
The default setup is unchanged: on the reference rig it boots in 299 s (a cold first start on
the new image) on the same backend (FLASH_ATTN, bf16 KV, 64K, prefix caching on), with
`reasoning_effort` low, and passes verify-full with a DFlash2 acceptance length of 3.90.
Boot test only: no new throughput numbers.

## 2026-10-30 — HyperQwen moves to commit 6cd7265d, on vLLM 0.32.0

`vllm-hyperqwen/qwen38-27b-single-ultrafast` now runs syv-ai's `:sha-6cd7265` (commit
`6cd7265d`; was `ce9615c4`). HyperQwen moved its base from vLLM 0.31.0 to 0.32.0 and re-cut
its patch series against it: 56 patches, up from 51. Five are new: the 0.32 re-cuts, a
FlashInfer async barrier, a DFlash context-capacity check, Mamba-state KV sizing and
streamed-usage updates. One fix now ships in vLLM 0.32 and was dropped.
The image also builds xgrammar with a fix for tool string parameters that carry a
`maxLength`. HyperQwen's default `TOOL_STRICT=parameter` reaches that path, where syv-ai
measured decode falling to ~7 tok/s on the released xgrammar.
The default setup is unchanged: on the reference rig it boots in 295 s (a cold first start
on the new image) on the same backend (FLASH_ATTN, bf16 KV, 64K, prefix caching on), with
`reasoning_effort` low, and passes verify-full with a DFlash2 acceptance length of 3.84.
Boot test only: no new throughput numbers.

## 2026-10-28 — GPU Unlock comparison on `dual-max`

The [Qwen3.8 dual-card vLLM benchmark row](../../BENCHMARKS.md#qwen38-27b) records
@eddietheengineer's mixed RTX 3090 + RTX 3090 Ti comparison with GPU Unlock OFF
versus ON ([#1755](https://github.com/noonghunna/club-3090/issues/1755)).
[GPU Unlock](https://github.com/Zagitta/gpu-unlock) lifts GeForce cards' half-rate cap
on FP16 / BF16 / TF32 tensor-core math with FP32 accumulation, at boot. On the
reported PCIe P2P, no-NVLink rig, fp8 KV and MTP decode stayed within the stated
noise band, while prefill improved **14.5% at 10K / 18.4% at 90K**. Peak VRAM
was unchanged at 46,404 MiB; the 1,496 MiB first-run increase was warmup
allocation, not a monotonic leak. The baseline is one fresh boot, while the ON
arm has two repetitions on one boot, so treat this as a prefill-heavy-workload
comparison rather than a general decode-speed claim.

## 2026-10-28 — HyperQwen moves to commit ce9615c4; CTX=long changes backend

`vllm-hyperqwen/qwen38-27b-single-ultrafast` now runs syv-ai's `:sha-ce9615c` (commit
`ce9615c4`, still vLLM 0.31.0; was `95ee3b64`). The default setup is unchanged: on the
reference rig it boots in 288 s (a cold first start on the new image) on the same backend
(FLASH_ATTN, bf16 KV, 64K, prefix caching on), with `reasoning_effort` low, and passes
verify-full with a DFlash2 acceptance length of 3.42. Boot test only: no new throughput numbers.

`CTX=long` changed in the image. On a 3090 it now defaults to int8 KV on HyperQwen's own
pth-flash-attn kernel (`PTH_FA=1`). With any `SPEC_N` but 7, or `PTH_FA=0`, it uses fp8 KV
through the FA2 fp8-KV plugin our ultrafast tiers use (`FA2_FP8KV=1`). Our measured numbers
(2026-10-14) are for the old int8-on-Triton arm, which `PTH_FA=0 FA2_FP8KV=0` restores; the
compose now forwards both. These were checked with `PRINT_ARGV=1`; neither new arm was booted.
The 2026-10-14 entry's "there is no fp8 KV" no longer holds on this image.
## 2026-10-21 — Swift 1.5 (UkisAI fine-tune) single-card slug

New curated slug `llamacpp/qwen38-27b-swift15-iq3s-mtp`: UkisAI's Swift-1.5
post-trained (RL+OPD) Qwen3.8-27B as a GSQ-RCO IQ3_S-mtp GGUF (12.12 GB, MTP
head embedded — 866 tensors) plus ukisai's F16 projector, single card,
`llama-cpp-local`. Compose default: q4_0 KV @262144, projector on GPU, MTP
n=2, and Swift's own GGUF template with an effort mapping (high and max ->
xhigh, minimal -> low; the stock one answers those with HTTP 500). 🧪
experimental, the status of the sibling it was cloned from. Validated on a
waterblocked 4090 (450 W — not the 3090 reference rig, and on the stock
template): verify-full 8/8, verify-stress all pass
(2,996 MB flat at 91% fill), bench 102.86 / 120.74 decode TPS, prefill
2,691 @10K, 0 MiB leak; quality --medium 66/75 pass@1; soak PASS. Same-card
A/B against the base IQ4_XS at the same standard config: +11% / +8% decode,
−5% prefill, 1.7 GiB less VRAM. The thinking-reduction claim (58.5% fewer
thinking tokens, [ukisai.com/swift-1-5-27b](https://www.ukisai.com/swift-1-5-27b))
is UkisAI's, not independently reproduced here. ⚠️ Swift Open License 1.0:
commercial use only below US$1M annual revenue.

## 2026-10-19 — SGLang slugs move to v0.5.22

The `sgl/` slugs now run `lmsysorg/sglang:v0.5.22` (was v0.5.21). Both SGLang patches carry
over unchanged: W4A8 (int8 activations, on by default on the autoround-int4 slugs) and the
reasoning budget chosen by effort. On the reference rig, `sgl/qwen38-27b-dual-fast` and
`-dual-superfast` boot with both, pass verify-full 9/9, and still honour effort per request
and the budgets (`probe-effort-budget.sh`). Boot tests only: no new throughput numbers. The
multi-card and fp8 `-max` slugs were not booted. Details: `docs/UPSTREAM.md`, SGLang pin row.

## 2026-10-14 — HyperQwen: a new engine and one single-card slug (🐣)

New engine `vllm-hyperqwen`: syv-ai's [HyperQwen](https://github.com/syv-ai/HyperQwen), a
vLLM 0.31.0 derivative with its own patch series, run from syv-ai's own image
(`ghcr.io/syv-ai/hyperqwen`, commit `95ee3b64`, pinned by digest). Its slug,
**`vllm-hyperqwen/qwen38-27b-single-ultrafast`** (port 8023), is upstream's setup B on one
card: the dbirks W4A16 export, which HyperQwen prepares in place at the first start, with
the syvai DFlash2 W4A16 drafter at 7 tokens per verify, bf16 KV and a 64K window. Measured on
one 3090 at the stock 370 W: **131.4 / 230.1 decode**, 1,190 prefill @10K, 23.3 GB peak.
`CTX=long` gives a 128K window on int8 KV at the same decode (128.7 / 230.9) with slower
prefill (1,017 @10K, 403 @90K). There is no fp8 KV: HyperQwen offers none for DFlash2 on
sm_86. The first start takes ~6 min (prepare + compile; give it `READY_TIMEOUT=1800`), later
ones ~90 s. Default effort is low, as on the other Qwen3.8 slugs; HyperQwen serves its own
hardened template, and thinking budgets aren't wired. Credit: community PR #1634 (VykosX)
proposed it. The slug was first registered as `vllm/qwen38-27b-single-hyperqwen` (#1687)
and renamed the same day (#1689); with it, `switch.sh`'s hardware and free-VRAM preflights
now follow the slug's engine kind, not its prefix. Engine page: `docs/engines/HYPERQWEN.md`.

## 2026-10-09 — reasoning budget chosen by effort (vLLM + SGLang)

Every vLLM and SGLang Qwen3.8 compose now caps reasoning with a budget picked from the
request's effort: **low 4,096 · medium 16,384 · xhigh 32,768 tokens** (`high`/`max` count
as xhigh, `minimal` as low). The budget closes the reasoning and the model answers,
instead of `max_tokens` cutting the answer off. An explicit per-request budget wins
(`thinking_token_budget`, `/v1/messages` `budget_tokens`, SGLang `custom_params`); a
request that sends no effort gets the compose default's (low → 4,096); thinking-off
requests are untouched. Knobs: `THINKING_BUDGET_LOW` / `_MEDIUM` / `_XHIGH`,
`THINKING_BUDGETS=off`. SGLang slugs now run `--enable-strict-thinking` (the budget's
enforcement; no measurable decode cost). On vLLM, a sampled request with `top_p < 1` and
top-k disabled gets no default budget (vllm#58231 would emit token 0 at the cut). Patches:
`vllm/patches/vllm-effort-budget`, `vllm/patches/vllm-default-thinking-budget`,
`sglang/patches/sglang-effort-thinking-budget`; live check: `scripts/probe-effort-budget.sh`.

## 2026-09-27 — SGLang slugs: `--sleep-on-idle` (idle CPU ~2 cores → under half a core)

Every SGLang Qwen3.8 compose now passes `--sleep-on-idle`. Without it each scheduler
rank busy-polls its event loop while nothing is being served: measured on
`sgl/qwen38-27b-dual-fast` (TP=2, v0.5.20), **192 % of a CPU core at idle** —
about one core per GPU, all day — against 3 % for the vLLM dual-fast slug. With it,
rank 0 blocks in a zmq poll until a request arrives: **42 %** at idle. Serving is
unchanged within run noise: TTFT after a 4 s idle gap 84 vs 80 ms (median of 8),
decode 63.4 vs 66.3 tok/s. The flag exists upstream but defaults off. The residual
~20 % per rank is the scheduler's idle bookkeeping waking ~16×/s (rank 0) and the
other ranks following it through the gloo broadcast.

## 2026-09-27 — tool schemas render with sorted keys (prefix cache)

The vendored `qwen38-reasoning-effort-template` now renders each tool schema with
`tojson(sort_keys=True)`. Qwen3.8 puts the tool definitions first in the prompt, so
a client, gateway or MCP server that re-serialised a schema with its keys in another
order used to change the prompt at its very start: on vLLM the next turn then missed
the prefix cache for the whole conversation (0 of 29.6K tokens cached, an 18 s
re-prefill). Sorted, the same tools always render the same bytes. Only key order
inside each schema changes; prompts without tools are byte-identical. Detail: the
patch's [`PROVENANCE.md`](vllm/patches/qwen38-reasoning-effort-template/PROVENANCE.md).

## 2026-09-27 — SGLang: a request's reasoning_effort is honoured again

On every SGLang Qwen3.8 slug the client's `reasoning_effort` was ignored: the
server default (`low`) rendered instead, whether the effort came top-level or in
`chat_template_kwargs` — SGLang ≤ 0.5.20 lets a `--default-chat-template-kwargs`
`reasoning_effort` override the request's own
([sglang#38104](https://github.com/sgl-project/sglang/issues/38104)). Measured on
`sgl/qwen38-27b-dual-fast`: `low`, `medium`, `xhigh` and `high` all rendered the
same 41-token prompt.

The SGLang composes now mount the vendored `qwen38-reasoning-effort-template` over
the checkpoint's own and set their server default as `default_reasoning_effort`,
which the template reads only when a request names no effort. Requests that send
nothing still get `low` (or `REASONING_EFFORT`); requests that send an effort now get
it, and `high` maps to `xhigh` as on the vLLM slugs. vLLM slugs render exactly as
before. Detail: the patch's
[`PROVENANCE.md`](vllm/patches/qwen38-reasoning-effort-template/PROVENANCE.md).

## 2026-09-13 — ULTRAMAX: prebuilt FP8 KV kernels and native FlashAttention plugin

Fold the FA2 FP8 KV configuration into the existing `ultramax` slug and
`dual/fp8/dflash2.yml`. Remove the additional `hypermax` entry. Target and
DFlash2 now select `FLASH_ATTN` through vLLM's plugin API, with no FlashInfer
backend substitution. An init service supplies compiled kernels and a wheel;
the serving container verifies the artifact and installs it without a build.

Keep 262144 context, vision and DFlash2 n=7. Explain that fixed KV bytes bypass
`gpu_memory_utilization` and that scheduler settings account for the context
capacity. Add explicit supported-SM gates without changing `required_sm`'s
lower-bound meaning. SM86 is GPU-tested; SM89/SM120 are compiled targets with
GPU validation pending. Keep stock native FlashAttention on SM90/SM100.

The controlled four-arm comparison found similar draft acceptance for matched
workloads. The native plugin and compiled stock control each scored 63/75 on
the same quality packs. See
[`REVIEW_VALIDATION.md`](vllm/patches/fa2-fp8kv-sm86/REVIEW_VALIDATION.md)
for sampling, graph policy, per-card memory and validation limits.

## 2026-09-12 — HYPERMAX: FA2 with FP8 KV on dual SM86

Add experimental `vllm/qwen38-27b-dual-hypermax`, served by
`vllm/compose/dual/fp8/dflash2-fp8-fa2.yml`: official FP8 weights, DFlash2 W4A16
n=7, FP8 KV for target and draft, FA2 attention, 262K context and one image.
The pinned source build runs inside stock vLLM 0.29.0; a small version-checked
adapter follows its KV layout contract. The model default remains unchanged.
Validation results for 0.29.0 are reported separately from historical 0.27.1
measurements. This profile has a tight VRAM budget and stays experimental.

## 2026-09-11 — SGLang W4A8: vendor @A1RM4X's re-cut patch, wire it to every `sgl/` slug

Takes the **patch half** of [#1226](https://github.com/noonghunna/club-3090/pull/1226) — the
installer, the v0.5.19 re-cut and the `patches.yml` entry, cherry-picked with @A1RM4X's authorship
intact — and leaves his TP=4 compose out, because the eleven `sgl/` slugs shipped in
[#1237](https://github.com/noonghunna/club-3090/pull/1237) already cover that shape with a
`W4A8=1` toggle. His bench numbers are banked in BENCHMARKS.md as a community 4-card row.

`W4A8=1` now works on all 13 SGLang composes with no extra steps: the patch dir is vendored at
`models/qwen3.8-27b/sglang/patches/sglang-autoround-w4a8-v0.5.19/` and each compose already mounted
that path at `/etc/club3090/w4a8`. Until this commit the mount resolved to nothing and the toggle
hard-failed by design rather than silently serving W4A16; that guard stays, but its message no
longer tells you to go land #1226.

**Why a patch at all.** SGLang has no env-gated W4A8 path the way vLLM does
(`VLLM_MARLIN_INPUT_DTYPE=int8`) — here, applying the patch *is* the activation. The patch is a
**re-cut of @jb-seo's `0004-autoround-w4a8.patch` (cut against v0.5.18) onto v0.5.19**, which is the
first release carrying DFlash2 upstream, so a single engine build can serve W4A8 + DFlash2 together.

**The re-cut's real contribution is the shape guard.** jb-seo's eligibility gate omitted the
per-shard `K%128==0 / N%64==0` constraint that `prepare_w4a8` hard-asserts. On Qwen3.8-27B's merged
GDN `in_proj_ba` tensor (N=96 → 48/rank at TP=4, not 64-divisible) a naive W4A8 pass crashes in
`gptq_marlin_repack` with `size_n=48 is not divisible by 64`. The guard pre-checks each shard and
routes non-conformant layers to standard Marlin W4A16 instead of crashing. @A1RM4X proved it
necessary by isolation: stock v0.5.19 without the guard crashes identically, which exonerates the
rest of the patch.

**⚠️ Checkpoint data fix — separate from the patch, do not skip.** Stock SGLang crashes on the Avuja
AutoRound checkpoint at weight-load *even without* W4A8: its GDN `in_proj_a`/`in_proj_b` layers are
BF16 in the checkpoint, but SGLang builds a merged `in_proj_ba` and routes it through GPTQ-Marlin.
The fix is data-side, in the target's `config.json`
(`".*in_proj_ba.*": {"bits":16,"data_type":"fp"}`). The patch does **not** fix this — it is a
checkpoint property. Full story in the patch README.

**Measured on @A1RM4X's 4× 3090 Turbo (NVLink, 220 W, fp8 KV, TP=4, DFlash2 n=8), 2026-09-09:**
SGLang wins c=1 decode **+43%** (144.6 narr / 244.8 code vs vLLM 100.8 / 185.0); the win narrows to
+4%/+6% by c=8 as vLLM's batching scales harder (crossover c=4→8), then +11%/+10% at c=16. Prefill
raw TPS −2%…−17%, but **TTFT is lower at 4K+** (5.0 s vs 8.6 s @16K). `spec_accept_length` 5.65
tok/step, accept rate 66%. Raw in `results/sglang-q38-ar-w4a8-dflash2-tp4-20260909/`.
⚠️ That is a 4-card NVLink rig; it does not transfer to the PCIe-only dual tiers.

On our own 2× 3090, the same toggle measured **+44.5% prefill@10K / +33.9%@90K for −11.1% code
decode** on `sgl/qwen38-27b-dual-fast`, and took `dual-superfast` prefill to 1779 tok/s against
vLLM's 1778 — parity, while still ahead on decode. It is a trade, not a free win.

**Status: 🧪 Experimental**, unchanged. No verify-stress, soak or 8-pack has been run on any `sgl/`
slug with `W4A8=1`.


## 2026-09-04 — dual-fast: `MAMBA_BLOCK_SIZE` knob — the "2.17×/2.49× concurrency" pool figures were ~20% optimistic; 8192-token SSM checkpoints recover it (2×242K concurrent, 0 preemptions)

**Finding.** vLLM's "GPU KV cache size: N tokens" counts attention KV only. In `--mamba-cache-mode align` (the shipped default) the GDN/SSM state is checkpointed at **every attention block** — 1,616 tokens on this slug, since align pads the attention block up to the mamba page — and those state pages are carved out of the *same* pool at runtime without appearing in N. Measured on the ref 2×3090 (v0.27.1, W4A8, MTP n=4, util 0.92, 4 seqs): pool reported **530,081 tokens (2.02×)**, but two ~200K prompts filled it (`kv_cache_usage_perc` → 0.98) at ~400K live tokens, preempted twice and serialized (TTFT 292 s / 481 s). Effective capacity ≈ **80% of nominal**, so the header's 652,346 → 2.49× and 567,737 → 2.17× read as ~2.0× / ~1.75× in practice. `max_num_seqs` (4→2: +0.8%), util 0.90→0.92 (+3%), `MAX_NUM_BATCHED_TOKENS` 8192→4096 (0 — the 1.96 GiB "peak activation" reserve is fixed) and `MAMBA_CACHE_MODE=none` (a no-op while prefix caching is on) do not move it.

**Fix.** `--mamba-block-size 8192` checkpoints the SSM state every 8,192 tokens instead of every 1,616 (≈5× fewer state pages per sequence; prefix-cache hit granularity is unchanged — see the trade-off check below). Same boot, same nominal 530,081: **2×200K ran fully concurrent, 0 preemptions, KV peak 0.77; 2×242K fully concurrent, 0 preemptions, KV peak 0.91; both answers correct.** Prefix caching intact — a re-sent ~100K prompt: TTFT 109.8 s cold → 3.7 s warm (29×). `--mamba-cache-dtype bfloat16` changed nothing here (the state is already bf16 under `auto`), kept as a knob. At util 0.94 the pool is 556,150 (2.12×) and 2×258K completes concurrently with 0 preemptions — but the CUDA caching allocator logs `expandable_segments … OOM … free: 5 MB` at the prefill peak, i.e. zero margin; 0.92 stays the recommendation (2×~245K comfortable).

**Wired.** Entrypoint knobs `MAMBA_BLOCK_SIZE=<tokens>` and `MAMBA_CACHE_DTYPE=<dtype>` (both off by default → upstream behaviour unchanged), plus the same `ASYNC_SCHED=off` → `--no-async-scheduling` toggle the `dual-max` compose got in #1139 (this compose already vendors `vllm-flashinfer-decode-pin` + `vllm-gdn-mtp-async-spec-order`; the async-off mitigation for the still-open [vllm#50021](https://github.com/vllm-project/vllm/pull/50021) was missing). Header note added next to `--mamba-cache-mode`. Likely applies to every Qwen3.x hybrid-GDN slug that runs `align` — worth re-deriving the catalog's KV-pool concurrency claims with a live `kv_cache_usage_perc` probe rather than the boot-log token count.

**Trade-off check (2026-09-05) — no per-turn tail-block cost.** Review concern: a bigger mamba block means a bigger always-uncached tail per turn (up to 8K tokens ≈ 4 s at 2K tok/s prefill) — a real cost for short interactive/voice traffic. Measured instead of assumed: prompt sweep 2K / 5K / 10K / 20K / 50K / 100K / 150K / 200K, each cold + 3 follow-ups appending ~250 tokens, 500-token greedy answers, thinking off, MTP n=4, at `MAMBA_BLOCK_SIZE` **1616 (unset) / 4096 / 8192**, reading follow-up TTFT, decode tok/s and vLLM's `prefix_cache_queries − hits` (= tokens actually re-prefilled) per request. Mean of the 3 follow-ups:

| prompt | TTFT 1616 / 4096 / 8192 (s) | decode 1616 / 4096 / 8192 (tok/s) | uncached tail (identical in all three) |
|---|---|---|---|
| 2K | 1.37 / 1.37 / 1.37 | 69.5 / 71.4 / 69.9 | 2.3–2.8K (prompt shorter than one block → nothing cached, in every config) |
| 5K | 1.30 / 1.29 / 1.30 | 72.5 / 72.9 / 72.3 | 2.0–2.5K |
| 10K | 1.45 / 1.45 / 1.45 | 71.5 / 70.7 / 70.5 | 2.2–2.7K |
| 20K | 1.71 / 1.70 / 1.71 | 68.9 / 69.1 / 68.8 | 2.5–3.0K |
| 50K | 1.99 / 1.99 / 2.00 | 66.4 / 66.7 / 66.6 | 2.0–3.4K |
| 100K | 2.95 / 2.94 / 2.95 | 63.5 / 64.6 / 63.5 | 2.1–3.4K |
| 150K | 3.56 / 3.56 / 3.56 | 59.1 / 62.7 / 59.2 | 2.0–3.3K |
| 200K | 4.67 / 4.66 / 4.67 | 54.7 / 56.4 / 54.9 | 2.8–3.3K |

The uncached-token count per request is the same integer in all three configs at every length, so the block size does not change how much of the tail gets re-prefilled: on v0.27.1 prefix-cache keys are computed every `--prefix-match-unit` (16 here) tokens and a hit that ends inside a physical block is served through a copy-on-write tail block, so `mamba_block_size` only sets how many SSM state pages a sequence allocates (the capacity win), not where a follow-up can resume. Cold TTFT and decode are likewise identical (decode drifts 72 → 55 tok/s from 2K to 200K depth in every config — context cost, not the knob). The decode column sits below the BENCHMARKS row (80.6 / 113.6) because the sweep's answer is a long-form essay at greedy, on which the MTP drafter accepts only ~1.6 tokens/step; a code task on the same boot accepts ~2.8/step and decodes at 108 tok/s. Verified the nonsense-word prefix is not the cause (75.7 vs 75.3 tok/s with/without it) — treat the column as a same-workload A/B, not a throughput figure. `4096` was also checked for capacity: 2×200K concurrent, 0 preemptions. Recommendation unchanged: knob stays opt-in; set 8192 (or 4096) when you run long concurrent sessions, leave it unset otherwise — either way per-turn latency is the same. Raw rows: `results/rebench/qwen38-dual-fast-mamba8192-20260904/tailtax-2026-09-05/` (gitignored; attached to the PR).

**Gates (`rebench-full.sh`, tag `qwen38-dual-fast-mamba8192-20260904`, same rig, `MAMBA_BLOCK_SIZE=8192` + MTP n=4 + util 0.92 + 4 seqs):** verify-full ✓ · bench **75.3 narr / 106.7 code** decode (TTFT ~100 ms) · concurrency 1/2/4 @256 tok + deep 4×10K all PASS · **verify-stress 8/8**, ceiling ladder 6/6 recalled to **240,662 tok (91% of 262,144)**, VRAM free flat 1,077 MB across the ladder · **8-pack thinking-low 128/150** (pass@3 138: toolcall 14 · instructfollow 14 · structoutput 15 · dataextract 13 · reasonmath 13 · bugfind 15 · hermesagent 14 · cli-40 30) — vs 127/135 for the same tier without the knob the day before, i.e. quality-neutral · **soak PASS** (20×5 fresh: 0 MiB growth, 0/100 silent-empty, p50 decode 92.8, retention 146%). Report: `results/rebench/qwen38-dual-fast-mamba8192-20260904/REPORT.md` (gitignored; attached to the PR).

## 2026-09-02 — dual-max: `ASYNC_SCHED=off` wired — vllm#50021 mitigation (1), drafter kept at ~0% cost

The `dual/fp8/mtp.yml` header has documented two mitigations for the [vllm#50021](https://github.com/vllm-project/vllm/pull/50021) MTP × hybrid-GDN wild write since the 2026-08-19 production crash (#1059): (1) `ASYNC_SCHED=off` → `--no-async-scheduling`, which keeps the drafter, and (2) `SPEC=off`, which drops it. Only (2) was actually plumbed — `ASYNC_SCHED` was header prose with no env passthrough and no entrypoint branch, so anyone following the header got the drafter-off path by default and paid for it in decode. This wires (1) the same way `SPEC` is wired: env passthrough + entrypoint `case`, off by default, appended to both `exec vllm serve` branches.

**Measured on-rig (2026-09-02, ref 2×3090 PCIe, v0.27.1, canonical 3 warm + 5 measured, same boot family):**

| Config | narr / **code** decode | prefill @10K / @90K | TTFT | MTP AL |
|---|--:|--:|--:|--:|
| `SPEC=off` (mitigation 2) | 44.2 / **45.1** | 1353 / 1097 | 77–84 ms | — |
| `ASYNC_SCHED=off`, MTP n=3 (mitigation 1) | **67.8 / 88.1** | 1316 / 1058 | 98–113 ms | 3.0–3.3 |
| BENCHMARKS row 2026-08-17 (async ON, MTP n=3) | 67.4 / 85.8 | 1166 / 942 | 152 ms | 2.62 |

Mitigation (1) restores **+53% prose / +95% code** decode over the drafter-off path and is at parity or better with the async-ON catalog row on every column — the header's ~0% cost claim holds. Decode CV 2.1% / 3.3%; VRAM 22.3 GB/card, 0 MiB leak; no Xid / CUDA-error signatures across bench + 8-pack + verify-full on the new config. ⚠️ This bounds the crash *mechanism* the maintainer identified (MTP + prefix-cache + async), not #50021 itself, which is still open — a 10-minute bench is not 44 h of agent traffic. If Xid 31 recurs, `SPEC=off` remains the fallback.
## 2026-08-23 — every vLLM slug accepts `reasoning_effort: "high"` again (mapped to `medium`)

All 20 Qwen3.8 vLLM slugs returned **HTTP 500** on any thinking-mode request carrying `reasoning_effort: "high"`. Qwen3.8's ladder is `low` / `medium` / `xhigh` — there is **no `high`** — and the stock `chat_template.jinja` `raise_exception()`s on anything else. OpenAI and Anthropic both use `low`/`medium`/`high`, so a generic client sending the standard top rung got a Jinja `TemplateError` surfaced as a 500. Reported on-rig through vLLM's Anthropic-compatible `POST /v1/messages`: a Claude-API client turns thinking **on** and sends `high`, which overrides *both* keys of `--default-chat-template-kwargs` (a fallback for callers that send nothing, never a clamp) and re-arms the raise that the shipped `enable_thinking: false` default otherwise keeps dormant.

⚠️ **Wider than first reported, since the 2026-09-01 thinking flip (#1135):** `ENABLE_THINKING` now defaults to `true` on all 20 slugs, so `reasoning_effort` is read on *every* request and the raise is armed by default — a caller no longer has to opt into thinking to reach it. `ENABLE_THINKING=false` is now the only thing that puts it back to sleep.

⚠️ **The failure mode is the dangerous kind:** `/v1/models` and `/health` keep returning 200 and the model is demonstrably serving, so the endpoint looks healthy while every thinking-mode chat request fails.

New patch [`qwen38-reasoning-effort-template`](vllm/patches/qwen38-reasoning-effort-template/PROVENANCE.md) — the model's own template plus **seven lines** mapping `high` → `medium` before the validation. `medium` is the **un-nudged baseline** (no branch in the template, no injected preamble), deliberately not `xhigh`: `xhigh` injects a "think carefully, validate assumptions, consider alternatives" preamble that is slow and timeout-prone, and a Claude-API client sends `high` on *every* request, which would put all agent traffic in the slowest mode on slugs shipping `max_num_seqs=1`. `xhigh` remains reachable by name; `xhigh`/`medium`/`low` and invalid values are byte-for-byte unchanged.

**Wired mount-only** — bind-mounted *over* the served checkpoint's own `chat_template.jinja`, which vLLM auto-loads from the model dir, so no `--chat-template` argument and the compose `command:` lists are untouched (the carnice override's style, not froggeric's). That is a rebase-surface choice: 11 upstream commits touched these composes in the 7 days to 2026-08-23, and an inserted flag collides with every one of them.

One vendored file covers all 20 slugs: `chat_template.jinja` is sha256 `c3cf9e34…81041` (8,952 bytes) on all three served checkpoints — official FP8, the Frozenlock AutoRound INT4 repack, and the RadixArk NVFP4 export — unchanged by the [#1070](https://github.com/noonghunna/club-3090/pull/1070) weights swap. The DFlash2 drafter repo ships no `chat_template.jinja` at all and is never the render source.

## 2026-08-23 — dual-fast: FlashInfer decode-buffer unpin merged (#1051) — MTP concurrency unlocked to C=32

Merged **[#1051](https://github.com/noonghunna/club-3090/pull/1051)** (thanks **@A1RM4X** — reproduced independently on-rig before promoting). New patch [`vllm-flashinfer-decode-pin`](vllm/patches/vllm-flashinfer-decode-pin/README.md) flips `pin_memory=True→False` on the `flashinfer/decode.py` workspace-buffer allocs, forcing a synchronous plan copy per step and closing the stale-plan async-copy race ([vllm#40756](https://github.com/vllm-project/vllm/issues/40756)) that crashed `vllm/qwen38-27b-dual-fast` (W4A8 + MTP n=4 + fp8 KV) with an Xid 31 VIRT_READ under concurrency. Idempotent, marker-gated, no-ops without FlashInfer, hard-fails on drift (boot-refused). Wired on `mtp.yml` alongside `vllm-gdn-mtp-async-spec-order` (the two fix **distinct** bugs: async wild-write vs decode-plan race).

**On-rig validation (2026-08-23, ref 2×3090, v0.27.1, real delivery path — switch.sh → compose mount → entrypoint install.sh):** the fix holds far past the PR's conservative c=4 claim. With `MAX_NUM_SEQS=32` it survived the full concurrency ladder **clean to C=32** (spec-ON MTP n=4): agg 71→241 tok/s (C=1→32), per-stream decode 84→18, drafter accepting (mean accept 2.85), zero crashes. Unpatched, the same slug crashes at C≥8. Distinct from DFlash2 (dual-superfast), which OOMs at C=8 regardless (VRAM, not this race). Full A/B + all four arms: `learnings/qwen3.8-27b.md` 2026-08-23.

## 2026-08-21 — DFlash2 super/ultra tiers benched (full matrix); iq4xs single-card slug; HOL flag

**The DFlash2 tier hierarchy is measured.** All six dual slugs benched fresh, same session (canonical 3 warm + 5 measured, stock `vllm/vllm-openai:v0.27.1` + the vendored [`vllm-dflash2-backport`](vllm/patches/vllm-dflash2-backport/README.md) of [vllm#52816](https://github.com/vllm-project/vllm/pull/52816)). Decode TPS, narrative / **code**:

| Slug | Drafter · KV / attn | Ctx | narr / **code** | vs base |
|---|---|--:|--:|--:|
| `dual-fast` | MTP n=4 · fp8 | 262K | 73 / **100** | — |
| `dual-superfast` | DFlash2 · fp8 / FlashInfer | 262K | 78 / **141** | **+41%** |
| `dual-ultrafast` | DFlash2 · bf16 / FA2 | ~200K | 128 / **231** | **+131%** |
| `dual-max` | MTP n=3 · fp8 | 262K | 69 / **87** | — |
| `dual-supermax` | DFlash2 · fp8 / FlashInfer | 144K | 68 / **130** | **+49%** |
| `dual-ultramax` | DFlash2 · bf16 / FA2 | 64K | 90 / **172** | **+98%** |

Two structural findings: (1) the **FA2 ⊕ fp8-KV mutual exclusion on Ampere** is what splits `super` (fp8 KV → FlashInfer → keeps 262K, ~40% slower decode) from `ultra` (bf16 KV → FA2 → fastest decode, but 2× KV so context drops); (2) the **fidelity (fp8-weight) series decodes slower than the speed (int4) series** — Ampere has no native fp8 compute, so fp8 weights upcast to fp16. Full numbers + prefill/VRAM in [`../../BENCHMARKS.md`](../../) (stack) and `learnings/qwen3.8-27b.md`.

**Single-card slug swapped `iq4nl` → `iq4xs`.** unsloth removed `Qwen3.8-27B-IQ4_NL.gguf` from the repo (2026-08-19), so `llamacpp/qwen38-27b-single-iq4nl` is dead. Replacement `llamacpp/qwen38-27b-single-iq4xs` (unsloth UD-IQ4_XS, 14.3 GB) ships **q4_0 KV at the full 262144** (halving the KV clears the q8 build's 131072 ceiling) **+ F16 vision** (mmproj-F16, `WITH_VISION=1`). Decode 61.6 narr / 71.3 code; NIAH-clean to 240,635 (91% of n_ctx); one correct image recognition. ⚠️ **q4_0 KV is below the stack serving floor** — a max-ctx / vision *exhibit*, not serving-grade; `KV_TYPE=q8_0 CTX_SIZE=131072` restores the q8@131K config. **🐣 Incubating.** (PR [#1068](https://github.com/noonghunna/club-3090/pull/1068).)

**HOL flag defaulted.** `--long-prefill-token-threshold 4096` added to all 20 vLLM composes (env `LONG_PREFILL_TOKEN_THRESHOLD`, 0 disables). Inert at the shipped `max_num_seqs=1` — preparatory for concurrency (Zylone's tip; qwen3.6 dual-fast precedent).

**Fast-tier weights swap** `Avuja` → `Frozenlock` (both AutoRound INT4) landed earlier — see [vllm#52873](https://github.com/vllm-project/vllm/issues/52873): the permanent MTP acceptance-collapse was checkpoint-specific to Avuja, not a vLLM bug (PR [#1070](https://github.com/noonghunna/club-3090/pull/1070)).

**Port hygiene.** Resolved 3 cross-model `default_port` collisions by moving the qwen3.8 side: `single-iq4xs` 8086→8090, `dual-fast` 8095→8113, `multi4-fast` 8096→8114 (nemotron/inkling/agents-a1 keep their ports). New gate `scripts/tests/test-compose-port-conflicts.sh` fails on any cross-model port overlap (aliases + same-model variants allowed); 8020/8032 allowlisted pending a separate hygiene PR.

## 2026-08-14/16 — onboarding: 5 incubating slugs + v0.27.1 pin + W4A8 default

Qwen3.8-27B onboarded as 🐣 Incubating across llama.cpp + vLLM (1/2/4/8 cards). Served from the official [FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) and unsloth's [dynamic GGUFs](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF); AutoRound INT4 fast tier ships **W4A8** (int8 activations) by default. Numbers deliberately withheld at onboarding after a bench ran on a silently-degraded (pipeline-parallelism-off) config — see discussion [#993](https://github.com/noonghunna/club-3090/discussions/993) for the slugs, the sampler rows, and the traps. Same Qwen3-Next hybrid-GDN architecture as 3.5/3.6, so it inherits the [vllm#50021](https://github.com/vllm-project/vllm/pull/50021) MTP crash exposure (mitigate `SPEC=off`).

## 2026-12-09 — QEngine 2.1.0 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.0.0 to 2.1.0 (`2.1.0-vision`, `sha256:db4f3a45…`). `QE_MAX_SEQS` becomes the most conversations at once, and a slot takes memory only while its conversation is active (`QE_SLOT_LAZY=0` gives the fixed slots back; greedy output unchanged). Upstream, on three cards: 4 at once +11 %, KV pool 1,229,824 → 1,374,208 tokens at the default 16. The composes change
only their image pin and Engine line. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-19 — QEngine 2.5.0 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin jumps from 2.1.0 to 2.5.0 (`2.5.0-vision`, `sha256:f7c20574…`), four releases. For the 27B the visible change is 2.4.0's W4A8 batched-decode GEMM for 17-64-row passes (draft verification, several conversations): upstream two cards +4.9 % at 4 conversations, single stream +1.2 %; its greedy output can differ from 2.3.0 in the last digits (next-token KL 5-7e-4 against the 16-bit path; `QE_DEC_D8=0` reverts). 2.2.0 keys the 27B's GEMM-tune cache by kernel code so it survives updates. The composes change only their image pin and Engine line. Not booted on this bump (the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`, which needs both GPUs). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-21 — QEngine 2.6.0 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.5.0 to 2.6.0 (`2.6.0-vision`, `sha256:038132e9…`, tag v2.6.0 `45a0b08b`). For the 27B upstream reports GPU code equal to 2.5.0's and the same speed. Two defaults change with no compose change: the thinking-loop and cross-turn loop guards are now **off** on the 27B (upstream keeps them on only for Qwen4-35B-A3B, the one model that looped; `QE_THINK_LOOP_GUARD=1` / `QE_LOOP_GUARD_TURNS=3` turn them on), and the archive of idle conversations is sized by host RAM, a third of what the engine's plan leaves and at least the old 32 GiB (upstream: 34 → 71 GB on a 251 GiB machine). The archive comes on top of the slugs' declared host RAM, as before. Not booted on a 27B slug (the bump's one boot was the Qwen4 AutoRound single); `docs/engines/changelogs/QENGINE.md` → 2.6.0.

## 2026-12-22 — QEngine 2.6.1 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.6.0 to 2.6.1 (`2.6.1-vision`, `sha256:29620762…`, tag v2.6.1 `6696cefb`), a quick fix release for Mistral 5 Nano (a full K/V pool could stop the server; faster long conversations with `M5_KV=ram`). Upstream: "The other models are unchanged", so the 27B runs as on 2.6.0. The composes change only their image pin. Not booted on this bump (the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`).

## 2026-12-23 — QEngine 2.6.2 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.6.1 to 2.6.2 (`2.6.2-vision`, `sha256:bb737a03…`, tag v2.6.2 `ee290462`). The release is mostly about Mistral 5 Nano. Upstream says "The engines of the other models are unchanged", so the 27B runs on the same engine code as on 2.6.1.

The shared server carries two tool-call fixes for the Qwen models:
- a call whose opening tag lost its last character is now read, where before the agent stopped mid-task;
- a command that only appears quoted, for example in a file about tool calls, is never handed to the client as a call.

Upstream ran the 27B on the new server code: long prompt, second turn, tool call and four at once, 4 of 4. The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`.

## 2026-12-24 — QEngine 2.7.0 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.6.2 to 2.7.0 (`2.7.0-vision`, `sha256:dc3fe7ef…`, tag v2.7.0 `844c0708`). The release adds Muse Glimmer 1.5 and Mistral 5 Nano on one card. Upstream says "The engines of the older models did not change, except for DeepSeek's opt-in switch and Flash-Next's two log lines", so the 27B runs on the same engine code as on 2.6.2.

The shared server changes for every model with image input: it reads pictures only as JPEG, PNG, GIF, BMP, WebP or TIFF. In long conversations it prepares a new message without going through the whole history again. Upstream started, chatted with and ran a tool call on each older model on 2.7.0: right on all seven. The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/thinkingcap-qwen4-35b-a3b-single`.

## 2026-12-26 — QEngine 2.7.1 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.7.0 to 2.7.1 (`2.7.1-vision`, `sha256:8998bcbc…`, tag v2.7.1 `6c62e6df`). The release fixes Muse Glimmer 1.5 and DeepSeek-V4.1-Flash and speeds up Flash-Next and Qwen4. Upstream says of the 27B, GLM-5.3-Flash and gpt-oss-120B: "their engines did not change, apart from how the file of a steering vector is found": a vector named in `QE_STEER` that also lies in `QE_STEER_DIR` was loaded twice and then not used, which is fixed.

The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/muse-glimmer-1.5-30b-single`.

## 2026-12-29 — QEngine 2.7.2 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.7.1 to 2.7.2 (`2.7.2-vision`, `sha256:07906a25…`, tag v2.7.2 `f7480909`). For the 27B:

- **Images:** a text message in a conversation with an older image no longer waits until another conversation's long prompt is read. Upstream on two cards, beside a prompt of 161,547 tokens: first token after 0.14 s instead of 46.7.
- **First message behind a new image:** a first token after 0.07 s instead of 0.41 to 0.43 (upstream, prompts of 1,688 and 5,803 tokens). Greedy replies behind a new image can differ from 2.7.1, because the last token of such a prompt is now computed on its own. Upstream: other words in 6 of 6 replies, all 6 answers right in both. Text prompts give the same text.
- **Speed otherwise the same** (upstream: 284.4 and 284.6 tok/s for one conversation).

The release doesn't carry the two start-up files either, so the composes keep fetching them from v2.4.0. They change only their image pin and that note. Not booted on this bump: the one-slug rule boots `qengine/muse-glimmer-1.5-30b-single`.

## 2026-12-30 — QEngine 2.7.3 for the `qengine/qwen38-27b-*` slugs

The `qengine` pin moves from 2.7.2 to 2.7.3 (`2.7.3-vision`, `sha256:63267e63…`, tag v2.7.3 `f5d940ad`). For the 27B:

- **Start-up files:** the server now fetches the tuned draft head and the draft ranking from release v2.4.0 by itself (bpx03/QEngine#150). The composes have pointed it there since 2026-12-28, so nothing changes for these slugs. The setting stays for a rollback to 2.7.2.
- **Without drafts** (`SPEC_N=0`) the engine stopped when two conversations wrote at once. Fixed.
- **Speed the same:** upstream measured 127.8 tok/s on both versions for one conversation without drafts on three cards, and 562 against 535 for four at once on two.

The composes change only their image pin and that note. Not booted on this bump; their start commands are the same on both images.

## 2027-01-02 — llama.cpp pin v1.2.0 → b13880 (release v1.3.0 plus 15 commits)

`llama-cpp-local` moves to the daily build b13880 (`ghcr.io/ggml-org/llama.cpp@sha256:1626a2b4…`, commit `2836c22f3`):
release v1.3.0 has no published image yet. This model's three llama.cpp composes (`dual-q8kxl`, `single-iq4xs`,
`swift15-iq3s-mtp`) change only their image pin. None was booted on it.

The reasoning-effort claims were re-measured without a boot, through `/apply-template` on the CPU with both vendored
templates: every request renders byte for byte as on v1.2.0. It also showed why a top-level `reasoning_effort: "none"`
still thinks at `xhigh` on these slugs: they start the server with `--reasoning on`, which wins over it. Turn thinking off
with `chat_template_kwargs {"enable_thinking": false}`, as before.
