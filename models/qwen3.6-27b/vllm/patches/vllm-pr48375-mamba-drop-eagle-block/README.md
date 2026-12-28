# Vendored vllm#48375 — honor `drop_eagle_block` in MambaManager

**Upstream:** bug [vllm#43559](https://github.com/vllm-project/vllm/issues/43559)
(MTP × prefix-caching corrupts recurrent-state KV on Qwen3-Next hybrids; ~20% acc
drop reproduced upstream on 35B-A3B) · fix [vllm#48375](https://github.com/vllm-project/vllm/pull/48375)
(open) — `MambaManager.find_longest_cache_hit` receives `drop_eagle_block` but
silently ignores it; the fix lowers the hit-search ceiling by one page so the
final page's recurrent-state snapshot (possibly taken over later-rejected draft
tokens) is recomputed instead of reused.

**What ships here:** the PR's 9-line source delta as an idempotent, anchor-checked
install script (`install.sh` → `patch_mamba_drop_eagle_block.py`), mounted at
`/etc/club3090/pr48375/` and invoked from the compose entrypoint before serve.
Anchor drift → the container **refuses to boot** rather than serving unpatched.

**Runtime behavior:** ACTIVE by default — the same PR (#736) flipped the
pair-capable composes back to `--enable-prefix-caching` (the #720 off-default
cost 7.4× TTFT on long prefixes; see the UPSTREAM.md row for the evidence
stack). Measured cost of the fix: ~5% fewer prefix-cache hit tokens (the
by-design one-block search reduction), correctness-neutral otherwise. Opt-out:
`PREFIX_CACHE_ARG=--no-enable-prefix-caching` (makes the patched path dormant).

**Validation (2026-07-17, reference 2×3090, v0.25.1):** boots + serves both
hybrid families (27B dense-hybrid, 35B-A3B MoE) with MTP n=3 + prefix-ON;
tool-calls clean 12/12 post-agent probes per arm (probe-validity asserted via
`vllm:prefix_cache_hits_total`); MTP accept-len 3.2–3.9 intact. Full arm matrix
+ the non-repro bounds discussion: club-3090 #710.

**From vLLM v0.35.0 it does nothing (2026-12-28).** vllm#66234 removed `drop_eagle_block`:
each block hash now also covers the next token, so a hit already proves the boundary. The
installer prints `[pr48375] not needed` and leaves the file alone. It must not be applied
there: the anchor line still exists, and the inserted code raises `NameError` on the first
prefix-cache lookup.

**Drop trigger:** the v0.34.0 rollback and the slug held on v0.33.0
(`vllm/qwen38-flash-next-dual`) are both gone → remove the mounts + entrypoint call + this
dir; `patches.yml` row retires.
