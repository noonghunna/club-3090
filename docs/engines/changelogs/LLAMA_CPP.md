# llama.cpp (mainline): release notes per pin

The notes of each `llama-cpp-local` pin, oldest first. The engine page, [LLAMA_CPP.md](../LLAMA_CPP.md), keeps the current state: the pin and its rollback, the settings, the caveats. A bump adds its release's notes at the end of this file ([the bump runbook](../../NIGHTLY_BUMP_RUNBOOK.md#6-land-the-bump), step 6). Pins before b12973 are in the engine profile's `notes:` pin history (`scripts/lib/profiles/engines/llama-cpp-local.yml`) and their bump PRs.

## b12973 (pinned 2026-12-04; rollback v1.1.0 / b12774)

`ghcr.io/ggml-org/llama.cpp@sha256:aeea46f3…` = `server-cuda-b12973` (commit `59b716523`, CUDA 12.8.1, amd64 + arm64). It is a **digest-pinned nightly, not a release**, deliberately: the bump exists for the Qwen4 arch (`qwen4exp`, ggml-org/llama.cpp#33626, merge `74e7f446` = tip of tag `b12969`), and no release tag carries it — v1.1.0 is 195 commits behind that merge, and upstream published images only for some builds (`server-cuda-b12973` resolves; `b12969`…`b12972` and `b12974`+ are 404 as of 2026-12-04). `engine-pin-bump.sh` moved the engine profile plus the 10 llama-cpp compose defaults, including the Qwen3.8-27B `qwen38-27b-dual-q8kxl`, `qwen38-27b-single-iq4xs` and `qwen38-27b-swift15-iq3s-mtp` slugs.

**Booted AND measured 2026-12-04, on the Qwen4 slug.** `llamacpp/qwen4-35b-a3b-dual-q6k` came up on this digest at 262144 ctx and passed `verify-full.sh` 10/10 (MTP accept 0.583, vision 4/4, 19.7 / 17.7 GiB per card), then carried the whole gate the same day (rebench tag `qwen4-35b-a3b-dual-q6k-20261204`, 65 m): verify-stress 8/8 · decode 119.76 narrative / 145.90 code TPS (CV 2.9% / 1.5%) · 8-pack 112/150 thinking-OFF and 130/150 thinking-ON · soak PASS (0 silent-empty in 50, p50 decode 142.18 TPS, 0 MiB growth) · NIAH clean to 240,282 tokens. ⚠️ `bench.sh`'s TTFT scrape mis-attributes ONE run per phase on this engine (the tag's 10960 ms narrative mean is a single 19.9 s outlier; clean runs and a direct streaming probe give 85-134 ms), so the inducted baselines row carries no `ttft_ms`. The two vendored chat-template patches (`models/qwen3.8-27b/llama-cpp/patches/qwen38-gguf-reasoning-effort-template`, `…/swift15-gguf-reasoning-effort-template`) are template data, not engine code, so the bump has nothing to rebase — but they have not been exercised on b12973 either. Rollback: v1.1.0 / b12774 `207146b5…`.

## v1.1.1 (pinned 2026-12-04; rollback b12973)

`ghcr.io/ggml-org/llama.cpp@sha256:e401af28…` = `server-cuda-v1.1.1` (the same digest also tagged `server-cuda12-v1.1.1`), commit `1579b02545…`. ⚠️ **v1.1.1 is an annotated tag**: `git ls-remote` lists its tag object `731c0117…` — match the peeled `refs/tags/v1.1.1^{}` = `1579b02545…`, and that commit is ALSO tag `b12977`, which is the build id lineage records. It carries the Qwen4 arch, so the digest-pinned nightly above is superseded the same day it was introduced; upstream publishes no image for b12974…b13001 (probed 2026-12-04, all 404), which is why b12973 stood in that morning. `engine-pin-bump.sh` moved the engine profile and the 9 functional compose defaults.

**Booted 2026-12-04 on `llamacpp/qwen4-35b-a3b-dual-udq4km`** (unsloth UD-Q4_K_M — the slug that replaced the Q6_K one whose upstream file was deleted): 262144 ctx, the EMBEDDED MTP head active (`creating MTP draft context against the target model`), `verify-full.sh` 10/10 (MTP accept 0.601, vision 4/4), bench 122.06 narr / 148.49 code TPS (CV 1.9% / 0.9%), prefill 4072@10k / 3637@90k, 16,668 / 14,112 MiB per card. Wire-probed on this binary: `enable_thinking:false` alone → 200 with no reasoning content; the same plus `reasoning_effort` → the model template's 500; an effort with thinking on → 200. ⚠️ The engine's `effort.evidence` (the qwen38-template claims) is **STALE to b12973** — not re-probed here. No vendored overlay to re-validate, and `arch_patches.yml` carries no llama.cpp pin at all.

## v1.2.0 (pinned 2026-12-26; rollback v1.1.1 / b12977)

`ghcr.io/ggml-org/llama.cpp@sha256:e9f4537d…` = `server-cuda-v1.2.0` (also tagged `server-cuda12-v1.2.0`), commit `7b923e60a`, which is also tag `b13368` (v1.2.0 is an annotated tag: match the peeled `refs/tags/v1.2.0^{}`). `engine-pin-bump.sh` moved the engine profile and the 10 live compose defaults.

**What reaches our slugs** (from the full release notes):
- Pictures: decoding moves from stb to Wuffs (ggml-org/llama.cpp#34268, ggml-org/llama.cpp#34512), and the default maximum image size is lower, because mtmd no longer reallocates (ggml-org/llama.cpp#33377).
- Drafting: a draft context shares its target's compute buffers (ggml-org/llama.cpp#34202); DFlash gets sanity checks and optional attention biases (ggml-org/llama.cpp#34254, ggml-org/llama.cpp#34486).
- Qwen4 (`qwen4exp`): the MTP hidden input is normalized over the full width (ggml-org/llama.cpp#33778) and `eh_proj` runs as one matmul (ggml-org/llama.cpp#33702). Upstream reports higher draft acceptance at depth 3, the depth `llamacpp/qwen4-35b-a3b-dual-udq4km` uses; not measured here.
- Server: old context checkpoints are thinned out by the minimum step (ggml-org/llama.cpp#34101), a slot aborted by a failed decode drops its prompt (ggml-org/llama.cpp#33777), an oversized batch returns an error instead of aborting the server (ggml-org/llama.cpp#30523), and named `tool_choice` works in the qwen3-coder parser (ggml-org/llama.cpp#33701).
- Llama Chat: MCP is off by default (ggml-org/llama.cpp#34188).

**Flags:** nothing removed. Added: `--service-sock`, `--[no-]chat-input-special`. `--ui-agent` is deprecated and ignored. Every flag and `LLAMA_ARG_*` variable a live compose passes is still read.

**Boot**, on the reference rig at 230 W:
- `llamacpp/mimo9b-single-vision` (the one-slug rule's pick): `bench.sh` 61.1 / 60.9 tok/s narrative / code (CV 0.6 % / 0.2 %), prefill 3,527 tok/s at 10K and 2,658 at 90K, 17,624 MiB; `verify-full` 8 pass / 0 fail / 3 n/a, vision 4/4.
- `llamacpp/qwen38-27b-single-iq4xs`, for the reasoning-effort claims: the v1.1.0 table holds row for row, and MTP drafts. The STALE note in the engine profile is gone.

**Not booted:** the other eight slugs. On the dual ones the card balance is unverified after ggml-org/llama.cpp#34202.

**Not in this release:** picture input for Muse-Glimmer 1.5 (ggml-org/llama.cpp#35153, merged two days later). This build refuses its projector (`unknown projector type: muse-glimmer-1.5`).

## b13880 (release v1.3.0 plus 15 commits; pinned 2027-01-02; rollback v1.2.0 / b13368)

`ghcr.io/ggml-org/llama.cpp@sha256:1626a2b4…` = `server-cuda-b13880`, commit `2836c22f3` (CUDA 12.8.1, amd64 + arm64). It is a **daily build, not a release**, on purpose: v1.3.0 (b13865, 2026-12-31) had no image by 2027-01-02. Upstream starts its release images by hand, and `server-cuda-v1.3.0` was still 404; b13880 is the first daily image after the release. `engine-pin-bump.sh` moved the engine profile and the 11 live compose defaults. The next move is v1.4.0: v1.3.0's own image, if it comes, would be a step back.

**What reaches our slugs** (from the full v1.3.0 notes and the 15 commits after it):
- Muse-Glimmer 1.5: picture input (ggml-org/llama.cpp#35153, ggml-org/llama.cpp#35195), so `llamacpp/muse-glimmer-1.5-30b-dual-q8` loads the projector now, and a token-aware parser for its replies and tool calls (ggml-org/llama.cpp#35283).
- Requests with tools: with `tool_choice: "none"`, or a list of allowed tools, the server adds a sentence saying so to the last user message (`--prompt-hints`, **on by default**, ggml-org/llama.cpp#33394). Ordinary tool requests (`auto`) are unchanged. It is also why Muse-Glimmer no longer answers `tool_choice: "none"` with HTTP 500 here (8 of 8 requests), although the parser fix, ggml-org/llama.cpp#35191, is still open.
- Every model: the pre-tokenizer runs on a new engine instead of `std::regex` (ggml-org/llama.cpp#35021), and the chat parsers were reorganised (ggml-org/llama.cpp#35332).
- Drafting: DFlash reserves less memory for its draft graphs (ggml-org/llama.cpp#33537); Qwen4's DFlash2 is fixed (ggml-org/llama.cpp#33695; no slug of ours uses it).
- After the release: compute graphs are kept per batch shape (ggml-org/llama.cpp#31156), which upstream keeps off when the cards run as a pipeline. `LLAMA_GRAPH_ARENAS_DISABLE=1` turns it off.
- CUDA: several new kernels for small batches and MoE prompts, and the prompt kernel turns Q2_K, Q3_K, IQ2_XS and IQ2_S blocks into 8-bit values as it reads them (faster on a 3090 from a micro-batch of 64 up; GPU memory use doesn't change, and Q2_K and IQ2 round very slightly).

**New and not used by our composes:** a disk prompt cache (`--cache-disk`), pausing requests when a unified K/V pool is full, a RAM tier and automatic sizing for the MoE cache, Mistral NemoChonk, GLM-5.4, and DFly2 drafting for Hy4 Flash.

**Flags:** nothing a live compose passes was removed, renamed or re-defaulted.

**Boots**, on the reference rig at 230 W, each slug on its own boot (`bench.sh`, then `verify-full`):
- `llamacpp/mimo9b-single-vision`: 61.5 / 60.9 tok/s narrative / code (CV 0.3 % / 0.1 %), prefill 3,528 tok/s at 10K and 2,672 at 90K, 17,554 MiB; 8 pass / 0 fail / 3 n/a, vision 4/4. v1.2.0 gave 61.1 / 60.9.
- `llamacpp/muse-glimmer-1.5-30b-dual-q8`: 52.9 / 90.2 tok/s (CV 4.8 % / 6.1 %), prefill 1,241 / 1,137, 18,642 / 17,020 MiB; 9 pass / 0 fail / 2 n/a, vision 4/4. v1.2.0 gave 51.3 / 88.2 and 1,213 / 1,108, text only.
- More on the Glimmer boot: a picture after a 101K-token prompt is read 4/4; the effort names behave as on v1.2.0; 53 of 60 list lines found at 250K tokens with `-ub 64` (v1.2.0: 52).
- ggml-org/llama.cpp#36491 (Muse-Glimmer tool arguments losing their first character past ~100K tokens, reported on this build with Intel cards): not seen here. Ten of ten calls at 112K tokens arrived whole, streaming and not, with the drafter on.
- The Qwen3.8 reasoning-effort claims, through `/apply-template` on the CPU: byte for byte what v1.2.0 renders.

**Not booted:** the other nine slugs. The reworked graph reuse (ggml-org/llama.cpp#31156) ran on MiMo, which has no drafter; a two-card layer split stays on the old path. So a one-card slug that drafts (`llamacpp/qwen38-27b-single-iq4xs`, for one) hasn't run on it.

**An existing Muse-Glimmer install** runs `bash scripts/setup.sh llamacpp/muse-glimmer-1.5-30b-dual-q8` once more: it fetches only the projector (2.06 GB). Until then `switch.sh` stops and names the missing file.

**Not in it:** a fix for the long-prompt recall fault on RTX 3090s (ggml-org/llama.cpp#35562, still open). ggml-org/llama.cpp#36325 stops an overflow in the same code, but its author says it reduces the lost contributions only in the tile kernel, not in the one these cards use here. The Glimmer slug keeps `-ub 64`.
