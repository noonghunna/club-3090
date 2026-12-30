# Qwen3.8-Flash-Next — Changelog

Dated history for Qwen3.8-Flash-Next configs in this repo. Append-only — add a new entry, don't rewrite past ones.

## 2026-10-18 — first slug on stock vLLM: `vllm/qwen38-flash-next-dual` (🧪)

Flash-Next on our own `vllm-stable` pin (`vllm/vllm-openai:v0.31.0`), no custom image, for
**2× CMP 170HX 64 GB** (sm_80, the A100's chip). Port 8196. Findings: discussion #1735;
PR #1736.

Layout, chosen by measurement on one rig (Gen2 x8 per card, no P2P, 175 W cap): pipeline
parallel over the two cards with a 26/22 layer split (TP saturates the link: 45/63 vs
117/163 tok/s narr/code), the 51.2 GB FP8 PLE table memory-mapped from NVMe instead of
pinned in RAM (host RAM ~19 GB instead of ~83 GB, decode within 3%), FP8 e4m3 KV (pool
1.99M tokens), MTP n=3 through albucino's compact draft with an INT4 copy of `lm_head`
as the draft head, `--prefix-match-unit 16` and the shared-prefix checkpoint.

Seven new overlays under `models/qwen3.8-flash-next/vllm/patches/` (rows in
`scripts/lib/profiles/patches.yml`, upstream bugs in `docs/UPSTREAM.md`):

- `qwen4exp-pp-ple-rank0` and `qwen4exp-mtp-pp`: stock refuses PP for PLE models and the
  MTP drafter asserts under PP. Ports of Minachist's patches (Apache-2.0).
- `qwen4exp-ple-mmap`: Minachist's mmap PLE, ported to v0.31.0; refuses other versions.
- `qwen4exp-ple-fp8-bytecopy` and `qwen4exp-qsa-fp8kv-ampere`: two `fp8e4nv` compile
  failures on Ampere (pinned-RAM PLE copy, QSA attention reading FP8 KV). The e4m3
  decode is halt95's (Merlin).
- `qwen4exp-mtp-draft-head`: the drafter's own W4A16 `lm_head`, built on first boot
  (port of AlexBrandes/vllm 14457f89e; quantizer MIT). c=8 code 668 -> 754, json
  745 -> 809 tok/s.
- `w4a8-inc-moe`: four vLLM bugs that make W4A8 answer `!!!!` on AutoRound MoE models.
  Opt-in `W4A8=1`; GSM8K 386/400 vs 388/400, decode mixed, so it stays off.

Vision is on, `GPU_MEMORY_UTILIZATION` is 0.95 (pool 2.23M tokens, ~2.7 GB left per
card), and the slug shares the Qwen3.8-27B serving contract: reasoning budget by effort
(`vllm-effort-budget` + `vllm-default-thinking-budget`: low 4,096 / medium 16,384 / xhigh
32,768) and the model card's sampler row chosen by `ENABLE_THINKING`.

Measured 2026-10-18 at 175 W. `report.sh --full` PASS: verify-full incl. vision 4/4,
verify-stress ladder to 240,657 tokens, soak-continuous 0 MiB growth, bench-agentic.
`bench.sh`: 126.1 / 174.0 narr/code, prefill 5,159 @10K / 7,557 @90K, peak 62.8 / 62.2 GB.
sparkDash protocol (greedy, thinking off, 400 forced tokens), aggregate decode
c=1/c=8: code 186/695, prose 163/620, json 192/840 tok/s.

Also: the `vllm-stable` engine lists the `qwen4exp` family; compat allows `fp8_e4m3` KV
for `qwen4exp` on sm_80+ (the overlay above); a `2x-cmp-170hx-64gb` canonical scenario;
`diagnose-profile` picks a card of a slug's `supported_sm`.

Known gaps: `KV_OFFLOAD_GB` does not start under PP=2 (vLLM OffloadingConnector bug);
measured on one rig only.

## 2026-10-18 — `vllm/qwen38-flash-next-dual` moves to vLLM v0.32.0

The slug follows `vllm-stable` to the stock `vllm/vllm-openai:v0.32.0` (#1740).

Overlays:

- `qwen4exp-ple-mmap`: re-ported to v0.32.0 (`ple-mmap-v0.32.0.diff`). Upstream's PLE
  prefetch interface changed (`start_prefetch(ngram_ids)`, `finalize_prefetch(total_tokens)`,
  a `reduce_results` argument).
- `qwen4exp-qsa-fp8kv-ampere`: also turns off v0.32.0's fused QSA prepare (vllm#57097) for
  FP8 KV below sm_89. That launch writes the cache through an `fp8e4nv` cast, which Triton
  can't compile on Ampere; the write goes back to `reshape_and_cache_flash`.
- `qwen4exp-ple-fp8-bytecopy`: retired. vllm#60142, in v0.32.0, is the same fix.
- The rest apply unchanged.

Measured 2026-10-18 at 175 W, with vLLM's v0.32.0 release wheel installed into the v0.31.0
image (the v0.32.0 Docker image was not published yet; same torch, CUDA and Python).
`report.sh --full` PASS: verify-full incl. vision 4/4, verify-stress ladder to 240,659
tokens, soak-continuous 0 MiB growth, bench-agentic. `bench.sh`: 126.3 / 171.6 narr/code,
prefill 5,171 @10K / 7,546 @90K, the same as v0.31.0 within noise; decode at 90K depth 148
vs 129 tok/s (one sample each). KV pool 2.23M tokens, as on v0.31.0 (the first boot on a
cold kernel cache got 2.06M: 1.4 GiB more non-torch memory on stage 0).

Quality (`quality-test.sh --full`, benchlocal-cli v0.11.0, on v0.31.0, thinking budget
65,536 at every effort), pass@1 / pass@3 of 150: instruct 123 / 131, low 122 / 135, medium
128 / 139, xhigh 130 / 141. Analysis and raw cards: #1737.

## 2026-10-18 — `vllm/qwen38-flash-next-dual`: one layout, gated to 64 GB cards (PR #1736 review)

- Renamed from `vllm/qwen38-flash-next-dual-cmp170hx`; the compose is now
  `vllm/compose/dual/albucino-autoround-int4-fp8ple/mtp.yml`, container
  `vllm-qwen38-flash-next-dual`. Engine `vllm-stable`, which lists the `qwen4exp` family.
- Ships PP=2 only, with the measured defaults. The `PARALLEL`, `EP`, `COMPILE` and
  `CUDAGRAPH_SIZES` knobs are gone; the compile mode follows `PLE_PLACEMENT` (nvme lean,
  ram stock), as it did by default.
- The entrypoint reads both cards with `nvidia-smi` and refuses to start below 61,440 MiB
  per card, or with fewer than two cards. The message names
  `strata/qwen3.8-flash-next-iq3s-dual` and `bucko-vllm/qwen3.8-flash-next-ple-dual` for
  3090s. Header: `Requires-min-vram-gb: 64`, `Requires-min-gpu-count: 2`,
  `Tensor-parallel: 2` (the card count preflight looks for; the layout stays PP=2).
- Knob names as on the other Qwen3.8 vLLM composes, defaults unchanged: `MAMBA_SSM_DTYPE`
  is now `MAMBA_SSM_CACHE_DTYPE`; new `SERVED_NAME`, `DRAFT_SAMPLE_METHOD` (default greedy,
  vLLM's default and what everything here was measured with), `ASYNC_SCHED`, `OFFLINE`
  (default 1, as the fixed `HF_HUB_OFFLINE=1` was), `PROMPT_TOKENS_DETAILS_ARG`,
  `MAMBA_CACHE_MODE` (default align) and `MAMBA_BLOCK_SIZE`.
- `--disable-custom-all-reduce` dropped: PP=2 runs TP=1 per stage, so there is no all-reduce.
- Booted on the published `vllm/vllm-openai:v0.32.0` image (`sha256:befccf0e…`) at stock
  clocks, 175 W: verify-full PASS incl. vision 4/4; `bench.sh` 122.9 / 170.9 narr/code,
  prefill 5,147 @10K / 7,610 @90K, peak 63.2 / 62.4 GB, KV pool 2,232,041 tokens. Within
  noise of the earlier wheel-in-v0.31.0-image run.
- `docs/UPSTREAM.md`: the overlay rows now name the upstream PRs that cover them (vllm#60234,
  #58815, #49039 / #61405 / #48926 / #59895, #50653), and a row for vllm#61281, the prefix-cache
  miss under concurrent prefills that `--prefix-match-unit 16` makes likely (read from the
  source, not reproduced).

## 2026-10-31 — RoPE-extension launch settings on every Strata slug (`ROPE_SCALING` / `ROPE_SCALE`)

- New launcher knobs `ROPE_SCALING` (`none`/`linear`/`yarn`) and `ROPE_SCALE` (factor ≥ 1),
  written into the run config as the engine args `--rope-scaling` / `--rope-scale` at every
  boot, forwarded by all five Strata composes and catalogued in `launch-knobs.json` — so
  `switch.sh <slug> --set ROPE_SCALING=yarn` (or a one-off `ROPE_SCALING=yarn CONTEXT=524288
  bash scripts/switch.sh <slug>`) extends the existing slug instead of a dedicated one.
  The pinned engine (0.1.55, image 0.2.9) and setup already had YaRN; this is plumbing.
- Past the trained 262144 setup resolves yarn itself (factor ctx/262144); the knobs override
  that at every boot. `none` past 262144 is refused; `linear`/`yarn` with no factor derive
  the same value as setup. The launcher strips the flags it wrote — including ones setup
  folded into its own record — and leaves flags setup wrote itself alone, so unscale-back
  past 262144 is refused the same way setup refuses it.
- Raising `CONTEXT` re-runs setup at the next boot (it sizes the KV and expert cache); the
  run-config folder is shared, so one slug walks 131072 → 524288 → back without a second
  slug or a re-download — the packs and MTP layer stay in `Strata-data`.
- YaRN's mscale applies at every position: inside 262144 the run is a slightly different
  model from the stock one (upstream's greedy comparison diverges after ~19 tokens). An
  ordinary-RoPE KV session can't be restored into a yarn engine; replay the conversation.
  Upstream with this scheme: 8/8 needles at 512K
  (Strata's `bench/results/2026-09-28-rope-scaling`), 1M 3-fact 3/3 YaRN vs 0/3 ordinary
  (Strata's `bench/results/2026-10-09-rope-yarn-long-context`).
- RAM at a raised CONTEXT: the pinned KV pool IS allocated at start (engine default: the
  whole `--max-context`; only `--kv-grow` defers it, single-GPU only) and grows ~13.7
  KB/token (int8): +5.4 GB at 524288 over 131K, +12.7 GB at 1048576 — against 22-24 GB
  measured headroom while the 131K slug runs (2026-10-30). `KV=q4_0` (half the pool,
  upstream-benched) is the fallback at 1M.
- `test-strata-config-knobs.sh` covers the apply/strip/refusal paths; `test-launch-knobs.sh`
  proves the catalogue domains through `strata_config.py validate` (program checks) and the
  delivery through the compose scan. Bench gates — 8-pack, a >262144 needle probe on this
  rig, a within-262144 quality A/B against the unscaled boot, MTP acceptance under yarn —
  pending.

## 2026-10-31 — PLE residency switch on every Strata compose (`STRATA_PLE_AUTO_RAM`)

- Two mechanisms put the n-gram table in RAM (review on this branch, verified on the
  reference rig): **setup, by disk type** — on a rotational disk setup writes
  `--ple-io ram` into the run config when the RAM holds the table, and
  `STRATA_PLE_AUTO_RAM=0` does NOT override that (the boot still logged
  `PLE table locked in RAM (--ple-io ram)` with the switch set); and **the engine's
  residency policy, by free RAM at the moment of the check** (0.2.7+, decides only for
  `--ple-io direct`) — it counts only the ~27 GiB table and the 46.8 GiB expert arena,
  not the KV stream, the conversation cache or the batch sessions that fill right after
  it. A big-CONTEXT boot on an SSD can therefore page-lock the table and then starve
  the arena — measured 2026-10-31 at CONTEXT=524288 on an SSD rig: 46.8 GiB needed,
  34.6 available, and the host hung. Either RAM path needs the ~93 GB figure.
- All five Strata composes now forward `STRATA_PLE_AUTO_RAM` as a bare launch-env key
  (unset = Strata's auto policy, the default slug unchanged). `0` keeps the table on
  direct disk reads — the right call for an SSD model disk at a raised CONTEXT (at
  stock context the lock costs 2–3% of prompt speed per upstream, and on a rotational
  disk setup's own `--ple-io ram` wins regardless). Proven at CONTEXT=524288 + yarn ×2:
  arena fills clean, `verify-stress.sh` ceiling ladder to 481K tokens, MemAvailable
  floor 6.7 GiB, zero swap.
- `strip_managed` also learned the third rope state the review of this branch found: our
  `ROPE_SCALING`/`ROPE_SCALE` overriding setup's own auto-resolution in place (the flag in
  `args` AND in `args_written`, different value) — removing the settings now restores
  setup's value instead of leaving the override forever. Test covers it.

## 2026-11-17 — `vllm/qwen38-flash-next-dual` retired, held on vLLM v0.33.0 (🗑️)

Retired with the `vllm-stable` move to vLLM v0.34.0 (maintainer decision). Nobody in the community
runs Flash-Next on vLLM, and on 2× RTX 3090 QEngine (`qengine/qwen38-flash-next-dual`) and Strata
(`strata/qwen3.8-flash-next-*`) serve the model better. The slug needs two 64 GB cards, so it was
never bootable on the reference rig.

Why it could not simply follow the pin: its overlays refuse v0.34.0 (checked offline on the image,
2026-11-17). `qwen4exp-pp-ple-rank0` and `qwen4exp-mtp-pp` fail their anchors, `qwen4exp-mtp-draft-head`
lost its `utils.py` anchor, and `qwen4exp-ple-mmap` has no v0.34.0 port. v0.34.0 itself now carries
part of what they did (PP with a PLE layer, the MTP drafter branching on its inputs instead of the PP
rank, and PLE rows read from the checkpoint with `--engram-config '{"disk_offload": true}'`), but a
port could not be validated without the cards. Its W4A8 opt-in (Marlin int8 plus `w4a8-inc-moe`) has
no v0.34.0 path either: Marlin's int8 code is gone (#65542).

So the compose keeps its v0.33.0 form and pins `image: vllm/vllm-openai:v0.33.0` as a literal, which
the launchers' `VLLM_IMAGE` injection does not reach. It still boots with `switch.sh --force` on the
image it was last checked against, overlays and W4A8 opt-in included.

## 2026-12-05 — QEngine 1.7.1 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 1.6.2 to 1.7.1 (`1.7.1-vision`, `sha256:7d159948…`), which carries 1.7.0
(out the same day). Flash-Next changes in 1.7.0: idle conversation slots lend their recurrent-state
memory to the expert cache (`FLASH_SS_LEND`), batched decode of 17-32 rows splits the router and the
DeltaNet a/b projections over more blocks (upstream on 3 cards: 8 sequences 25.6 -> 23.6 ms a step),
`FLASH_COMM=ce` now gives P2P's output on long prompts (`FLASH_QPF_CE`, bpx03/QEngine#50 / #51), and
`--mtp-k 0` (our `SPEC_N=0`) batches several conversations again. Single-conversation output is 1.6.2's;
batched decode can differ in the last digits of the logits. In 1.7.1, five kernels on by default with
bit-identical results (`FLASH_DNCONVF`, `FLASH_XLL`, `FLASH_XLLQ3`, `FLASH_DNF`, `FLASH_RQ_MB`): upstream
measured +4 % single stream and +8.7 % with 8 agents on 3 cards. The composes change only their image
pin: the new settings are off switches in upstream's `docs/advanced.md` and aren't forwarded. Not booted
on this bump (the one-slug rule boots `qengine/inkling-2-mini-single`), so the speedup isn't measured
here. Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-05 — QEngine 1.7.2 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 1.7.1 to 1.7.2 (`1.7.2-vision`, `sha256:25e62288…`) the same day. For Flash-Next:
a follow-up on a long prompt that had itself reused a cached prefix is answered from the cache again
(upstream, 238K: 14.3 -> 0.6 s to the first token), and on 2 cards the cards agree on the prefill batch size
at start, so a card with less free memory no longer stops the server. The KV eviction rules (`kv_evict.h`)
changed with the first. The composes change only their image pin; the new switches aren't forwarded. Not
booted on this bump (the one-slug rule boots `qengine/qwen4-35b-a3b-single`). Notes:
`docs/engines/changelogs/QENGINE.md`.

## 2026-12-08 — QEngine 2.0.0 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 1.7.4 to 2.0.0 (`2.0.0-vision`, `sha256:e43559dd…`). On two cards Flash-Next's large prefill batch goes from 8192 to 10240 rows (`FLASH_PFB_BIG`; upstream, 10K prefill +16 % with P2P). That changes greedy output on long prompts slightly (next-token KL 4.5e-3 / 1.8e-2 on 16K / 100K prompts, top-1 508 of 512); `FLASH_PFB_BIG=8192` restores the old split. The composes change
only their image pin, Engine line and that comment. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-07 — QEngine 1.7.4 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 1.7.3 to 1.7.4 (`1.7.4-vision`, `sha256:9357b49f…`). Flash-Next shares 1.7.4's engine changes: a reply at its thinking budget closes inside the batched decode step, tool / JSON-schema / logprobs / stop-sequence replies no longer step alone (upstream, 3 cards at 8 conversations: 744 → 882 tok/s), stop-sequence rollback with several conversations no longer re-processes a token, and archive pinning no longer stalls. The composes change
only their image pin and Engine line. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-06 — QEngine 1.7.3 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 1.7.2 to 1.7.3 (`1.7.3-vision`, `sha256:b8ac5743…`). Flash-Next shares the engine
code that 1.7.3 changes for Qwen4 (`src/flash/`): a request that failed on a restored cached prefix no longer fails
again on every retry (the bad cached copy is dropped), and before a prompt's first big prefill batch idle
conversations are packed down the KV pool when its top reaches the big-batch area (`FLASH_PF_PACK`, on, not
forwarded). The pool-bound fix for bpx03/QEngine#60 doesn't change Flash-Next, whose pool holds one context. The
composes change only their image pin. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-06 — exllamav3 1.7.0 (TabbyAPI 5a9afb16) for the `exllamav3/qwen38-flash-next-*` slugs

The `exllamav3` pin moves to TabbyAPI's `:cu13` image built from 5a9afb16 (`sha256:642d6f48…`), which carries
exllamav3 1.7.0 instead of 1.6.9 (torch 2.11.0+cu130, unchanged). For these slugs: an int8 hgemm path is on by
default, the Hadamard rotation is fused with the activation functions, and there are new GEMM / GEMV kernel shapes,
so outputs can differ from 1.6.9 in the last bits. 1.7.0 also adds Qwen4, which no exllamav3 slug serves.
TabbyAPI's own changes are a tool-calling docs note and a lazy torch import. The composes change only their image
pin. Not booted: neither slug's EXL3 weights are on the reference rig.

## 2026-12-09 — QEngine 2.1.0 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.0.0 to 2.1.0 (`2.1.0-vision`, `sha256:db4f3a45…`). `FLASH_MAX_SEQS` becomes the most conversations at once, and a slot takes memory only while its conversation is active (`FLASH_DYN_SLOTS=0` gives the fixed slots back; greedy output unchanged). Upstream, on two cards: one conversation +4.7 % / +7.1 % (narrative / code), 4 / 8 at once +27 % / +22 %. The composes change
only their image pin and Engine line. Not booted on this bump (the one-slug rule boots
`qengine/qwen4-35b-a3b-single-autoround`). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-19 — QEngine 2.5.0 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin jumps from 2.1.0 to 2.5.0 (`2.5.0-vision`, `sha256:f7c20574…`), four releases. For Flash-Next on two cards the gains are 2.4.0's faster batched decode (+5.4 % at 4 conversations, `FLASH_EC_PF`) and prefill (32K prompt 2.4 % faster), with code +10.9 % single-stream; 2.5.0 adds a two-card image-position fix and a lossless pause/resume. The composes change only their image pin and Engine line. Not booted on this bump (the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`, which needs both GPUs). Notes: `docs/engines/changelogs/QENGINE.md`.

## 2026-12-21 — QEngine 2.6.0 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.5.0 to 2.6.0 (`2.6.0-vision`, `sha256:038132e9…`, tag v2.6.0 `45a0b08b`). For Flash-Next upstream reports greedy text equal to 2.5.0's (4 of 4) and the same speed on three cards (+0.3 % one conversation, −0.7 % at four). Two defaults change with no compose change: the thinking-loop and cross-turn loop guards are now **off** on Flash-Next (upstream keeps them on only for Qwen4-35B-A3B; `QE_THINK_LOOP_GUARD=1` / `QE_LOOP_GUARD_TURNS=3` turn them on), and the archive of idle conversations (`FLASH_KV_ARCHIVE_GB`) is sized by host RAM, a third of what the engine's plan leaves and at least the old 48 GB (upstream: 48 → 52 GB on a 251 GiB machine). The archive comes on top of the slugs' declared host RAM, as before. Not booted on a Flash-Next slug (the bump's one boot was the Qwen4 AutoRound single); `docs/engines/changelogs/QENGINE.md` → 2.6.0.

## 2026-12-22 — QEngine 2.6.1 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.6.0 to 2.6.1 (`2.6.1-vision`, `sha256:29620762…`, tag v2.6.1 `6696cefb`), a quick fix release for Mistral 5 Nano (a full K/V pool could stop the server; faster long conversations with `M5_KV=ram`). Upstream: "The other models are unchanged", so Flash-Next runs as on 2.6.0. The composes change only their image pin. Not booted on this bump (the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`).

## 2026-12-23 — QEngine 2.6.2 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.6.1 to 2.6.2 (`2.6.2-vision`, `sha256:bb737a03…`, tag v2.6.2 `ee290462`). The release is mostly about Mistral 5 Nano. Upstream says "The engines of the other models are unchanged", so Flash-Next runs on the same engine code as on 2.6.1.

The shared server carries two tool-call fixes for the Qwen models:
- a call whose opening tag lost its last character is now read, where before the agent stopped mid-task;
- a command that only appears quoted, for example in a file about tool calls, is never handed to the client as a call.

Upstream ran Flash-Next on the new server code: long prompt, second turn, tool call and four at once, 4 of 4. The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/qwen4-35b-a3b-single-autoround`.

## 2026-12-23 — Strata 0.2.41 for the `strata/qwen3.8-flash-next-*` slugs

The `strata` pin moves from 0.2.40 to 0.2.41 (`ghcr.io/niko1221/strata@sha256:c68fb8af…`, upstream `b931c306`, engine 0.1.93). The main Strata engine refreshes (0.1.91 -> 0.1.93), and every `strata` compose moves its fallback image line; the release notes name no Flash-Next-specific change. Not booted on this bump: the one-slug rule's pick is `strata/muse-glimmer-1.5-30b-iq3s-single`, which the bump bench-verified (`bench.sh` 66.28 / 108.26 decode, `verify-full` 8 pass / 0 fail / 3 skipped). Notes: `docs/engines/changelogs/STRATA.md` -> 0.2.41.

## 2026-12-24 — QEngine 2.7.0 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.6.2 to 2.7.0 (`2.7.0-vision`, `sha256:dc3fe7ef…`, tag v2.7.0 `844c0708`). The release adds Muse Glimmer 1.5 and Mistral 5 Nano on one card. Upstream says "The engines of the older models did not change, except for DeepSeek's opt-in switch and Flash-Next's two log lines", so Flash-Next runs on the same engine code as on 2.6.2. Flash-Next's log now says when `FLASH_MTP_K` shortens a request's drafts (two log lines, contributed upstream).

The shared server changes for every model with image input: it reads pictures only as JPEG, PNG, GIF, BMP, WebP or TIFF. In long conversations it prepares a new message without going through the whole history again. Upstream started, chatted with and ran a tool call on each older model on 2.7.0: right on all seven. The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/thinkingcap-qwen4-35b-a3b-single`.

## 2026-12-24 — Strata 0.2.42 for the `strata/qwen3.8-flash-next-*` slugs

The `strata` pin moves from 0.2.41 to 0.2.42 (`ghcr.io/niko1221/strata@sha256:ad485eaf…`, upstream `64056e7d`, engine 0.1.94). For Flash-Next the main engine now restores every expert slot it lent to a prompt, keeps saved conversations across restarts better, and tries a draft window that a cold start priced too high again after 16 rounds instead of 300. The composes change only their fallback image line. Not booted on this bump: the one-slug rule boots `strata/muse-glimmer-1.5-30b-iq3s-single` (`bench.sh` 51.22 / 86.74 decode, the same speed as on 0.2.41; `verify-full` 9 pass / 0 fail / 2 skipped). Notes: `docs/engines/changelogs/STRATA.md` -> 0.2.42.

## 2026-12-26 — Strata 0.2.44 for the `strata/qwen3.8-flash-next-*` slugs

The `strata` pin moves from 0.2.42 to 0.2.44 (`ghcr.io/niko1221/strata@sha256:c6a2b2c6…`, upstream `464a7bde`). Nothing changes for Flash-Next: its engine binary is byte-identical to 0.2.42's (0.1.94), and the release is about NemoChonk and Hy4.1-Flash. The composes change only their fallback image line. Not booted on this bump: the one-slug rule boots `strata/nemochonk-nano-95b-a7b-iq3s-single`. Notes: `docs/engines/changelogs/STRATA.md` -> 0.2.44.

## 2026-12-26 — QEngine 2.7.1 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.7.0 to 2.7.1 (`2.7.1-vision`, `sha256:8998bcbc…`, tag v2.7.1 `6c62e6df`). Flash-Next now also copies drafts from the last replies it wrote when a new conversation asks for something similar (`FLASH_CORPUS`, on, kept in memory only). Upstream on three cards, the same code asked for again: 763 tok/s instead of 484, with one change in the request 499 instead of 491, other texts the same. Greedy texts can differ from 2.7.0 where two tokens are almost equally likely; `FLASH_CORPUS=0` gives 2.7.0's, but our composes don't forward it. On cards that share only part of their memory, a start on three cards no longer runs out of memory (upstream imitated such a card; it has none).

The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/muse-glimmer-1.5-30b-single`.

## 2026-12-28 — exllamav3 1.7.6 (TabbyAPI 263a7408) for the `exllamav3/qwen38-flash-next-*` slugs

The `exllamav3` pin moves from exllamav3 1.7.0 to 1.7.6: TabbyAPI's `:cu13` image built from 263a7408 (`sha256:c195d124…`, torch 2.11.0+cu130, unchanged). The composes change only their image pin. For these two slugs:

- **Prompts:** with a Q4 cache, which both slugs use, prompt chunks now take the grouped sparse-attention path that only FP16 caches took before (1.7.2, tuned for the RTX 3090 in 1.7.3). Since 1.7.5 it unpacks the cache once per chunk, which can use up to about 256 MiB more VRAM per card while a prompt is read; `EXL3_QSA_DEQUANT_TOKENS` sets that budget, but our composes don't forward it. 1.7.1 also cut the VRAM that large prompt chunks need.
- **Experts on the CPU:** new CPU kernels, and a test of under a second at start picks the fastest for the machine (1.7.1). Expert weights sent to the GPU for a prompt now overlap with the compute.
- **Drafting:** two fixes to the built-in MTP drafter's own cache (1.7.5, 1.7.6). exllamav3 also lowered its default draft cut-off for MTP from 0.4 to 0.25, but TabbyAPI passes its own 0.4, so that doesn't change here.
- **Replies:** a tool call cut off by the token limit now ends with `length` instead of `tool_calls`, and non-streaming chat reply ids start with `chatcmpl-`.
- **New and not used here:** `--sparse-kv-sysmem-layers` keeps part of this model's cache in system RAM.

Outputs can differ slightly from 1.7.0. Not booted: neither slug's EXL3 weights are on the reference rig, so speeds and the expert split calibrated on 1.6.5 are unchecked on this pin. If a card runs out of memory, raise `MOE_SPLIT`.

## 2026-12-29 — QEngine 2.7.2 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.7.1 to 2.7.2 (`2.7.2-vision`, `sha256:07906a25…`, tag v2.7.2 `f7480909`). For Flash-Next:

- **Images:** a text message in a conversation with an older image no longer waits until another conversation's long prompt is read. Upstream beside a prompt of 215,740 tokens: first token after 0.24 s instead of 32.2 on two cards, 0.41 instead of 19.2 on three. The price: on two cards another text message beside such a prompt took 1.9 s instead of 1.0.
- **As a pipeline** (`FLASH_PAR=pp`, also when the start picks it by itself), a pool that ran full under a long prompt could end every open request. Now the prompt is read in smaller pieces while room is short.
- **Speed and text otherwise the same** (upstream on two and three cards, against 2.7.1).

The composes change only their image pin. Not booted on this bump: the one-slug rule boots `qengine/muse-glimmer-1.5-30b-single`.

## 2026-12-30 — QEngine 2.7.3 for the `qengine/qwen38-flash-next-*` slugs

The `qengine` pin moves from 2.7.2 to 2.7.3 (`2.7.3-vision`, `sha256:63267e63…`, tag v2.7.3 `f5d940ad`). For Flash-Next:

- **Without drafts** (`SPEC_N=0`) a step for a single conversation now counts against its token limit and no longer uses an outdated undo.
- **Speed about the same:** upstream on two cards 225 / 305 tok/s prose / code against 226 / 318, reading 10K / 90K tokens at 4,978 / 5,952 against 5,157 / 5,921.

The composes change only their image pin. Not booted on this bump; their start commands are the same on both images.
