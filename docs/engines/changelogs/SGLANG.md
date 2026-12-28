# SGLang: release notes per pin

What each SGLang pin changes for the catalog's `sgl/` slugs, from v1.0.1. The engine page, [SGLANG.md](../SGLANG.md), keeps
the current state: the settings, the measurements and the traps. Earlier pins are the dated "SGLang stable pin" rows in
[UPSTREAM.md](../../UPSTREAM.md) and the engine profile's `# pin-earlier:` line
(`scripts/lib/profiles/engines/sglang-stable.yml`).

## v1.0.1 (pinned 2026-12-28; rollback v0.5.23)

`lmsysorg/sglang:v1.0.1`, index digest `sha256:a5e89fd8…`, built from `48602b700` (the image's revision label, and the commit
of tag v1.0.1). It brings in v1.0.0 too, which was never pinned here. Image: torch 2.14.1+cu130 → 2.15.0+cu134, Triton 3.8.0 →
3.9.0, FlashInfer 0.7.2 → 0.7.7. The CUDA 13.4 build runs on the reference rig's 610.57.04 driver.

**What reaches our slugs** (from the release notes and the source; not measured here unless "Boot" says so):
- **Unsupported settings stop the start** instead of being ignored. 16 flags are gone, none of them one we pass.
- **`--mamba-max-states-per-path` is deprecated** for `--hybrid-cache-checkpoints-level 2`, the new default: a hybrid model's
  prefix cache keeps recurrent state only at fork points and request ends, not at every chunk. The four `KV_OFFLOAD_GB` composes
  still pass the old flag, and it is still applied.
- **Speculative decoding near the context limit** no longer writes into another request's entry (`#52926`, `#53185`, `#53339`).
- **Claude Code and other `/v1/messages` clients:** system messages in the middle of a conversation keep the prefix cache
  (`#47138`; upstream reports the first token after 0.5 s instead of 8.3 on Qwen3.8-27B), and earlier thinking is passed to
  templates that read it (`#52560`).
- **Images:** GPU memory for image preprocessing is bounded (`#50007`). An image URL that resolves to a private address is
  refused unless the server has `--allow-private-media-hosts`; base64 images work as before.
- **GDN layers:** less overhead in prefill and in preparing the inputs (`#48585`, `#49905`, `#50306`; upstream's numbers are from
  an H200).
- **Admin routes** need `--admin-api-key`. Our scripts use none of them.

**Our two patches stay, unchanged.** v1.0.1 has no W4A8 path of its own for AutoRound weights on NVIDIA cards, and no thinking
budget per effort. Both install, and a second install changes nothing (`check-patches-on-image.py`: 2 passed). On an RTX 3090 the
W4A8 kernel compiles with the new toolchain and matches exact arithmetic to 0.2% in nine shapes, the same as on v0.5.23. The
effort-budget self-test passes 64/64 on both images; its stand-in server now runs v1.0's own effort handling.

**Flags:** the real entrypoint of every `sgl` compose ran in both images, in its default, offload, disk, session and full-tier
variants, and the 101 command lines went through the server's own argument checks. The 99 whose weights are on disk are accepted,
and no setting we pass resolves differently. The other two are `sgl/nanbeige43-33b-dual`: parsed, but not checked further.

**New and not used here:** Paged Experts can keep MoE experts on disk as well as in host RAM (one GPU, no GGUF). Architectures
new since v0.5.23 include Qwen4-35B-A3B, Inkling-2-Mini, Hy4-Flash and Mistral-Large-4.

**Boot** (2026-12-28, `sgl/qwen38-27b-single-fast`, the one-slug rule's pick; one RTX 3090, GPU0, 230 W). On a 24 GB card this
slug runs its lean tier: W4A8, **no drafter**, 32,768 context, one request at a time.
- Ready in 132 s. W4A8 prepared on 256 layers (64 × 4), KV pool 36,563 tokens (36,588 on v0.5.21).
- `bench.sh` on that fresh boot: 33.1 / 33.1 tok/s narrative / code (decode means; wall 33.0 / 33.0; CV 0.2 / 0.1%). Prefill
  1,465-1,471 tok/s at 10K (the first of the three runs was slower, 849) and 1,270 at 31K, the most this context allows. TTFT 76 / 72 ms,
  peak 23,399 MiB. The card sat at its power limit (~720 MHz). These are the slug's first recorded decode numbers, so there is
  nothing to compare them with.
- Then `verify-full`: all pass, vision 4/4; the drafter and Genesis steps don't apply.
- Thinking budgets, on a second boot with tiny ones (64 / 128 / 256): `probe-effort-budget.sh` passes every check, with answers capped
  at 900 tokens instead of 6,144 to keep it short. The server
  reports one token more than the budget (65 for 64): the closing `</think>`. Counted from the text, the reasoning is exactly 64.
- **Not booted on this pin:** any slug with a drafter (MTP or DFlash2), any slug on two or more cards, the fp8 weights,
  ThinkingCap, Nanbeige, and the `KV_OFFLOAD_GB` host tier.
