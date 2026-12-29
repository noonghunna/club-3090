# vLLM PR #63347, adapted: fill padded global-layer KV pages

**Upstream PR:** [vllm-project/vllm#63347](https://github.com/vllm-project/vllm/pull/63347) by bluayer (open)
**Used by:** `vllm/gemma-26ba4b-single`, on the `vllm-stable` image
**Delivery:** `install.sh` in the entrypoint, before `vllm serve`

## What it fixes

Gemma 4 26B-A4B has 25 sliding-window layers and 5 global ones, with different head counts and sizes. With
`--kv-cache-dtype int8_per_token_head`, 16 tokens take this much KV:

| Layer | Heads × bytes per token and head | 16-token page |
|---|---|---|
| sliding | 8 × 520 | 66,560 bytes |
| global | 2 × 1,032 | 33,024 bytes |

vLLM needs one page size for all layers. 66,560 isn't a multiple of 33,024, so it pads the global page to 66,560 and leaves
half of it empty. The global layers are the ones that grow with the context, so the padding costs half the context.

The patch lets a padded full-attention page hold as many of its own blocks as fit, here two. With the slug's settings on one
RTX 3090, vLLM fits 137,408 tokens without it and the full 262,144 with it.

It isn't needed for correctness: stock vLLM v0.36.0 recalled every phrase we hid in prompts of up to 62K tokens. bf16 KV never
reaches this branch.

## Checked on v0.36.0 (2026-12-29, one RTX 3090)

- **Reading back what was stored:** the model gets a long text, then the same text as its own reply, and each copied token is
  scored. Over 31,245 tokens in a 63K prompt the mean log-probability is −0.0226 and −0.0237 with the patch, −0.0236 and −0.0248
  without it (two runs each).
- **Reusing cached context:** in growing chats of 9K to 41K tokens, every follow-up answer was right with 90% or more of the
  prompt cached, and the same as with an empty cache.
- **One wrong answer at ~92K tokens:** in a growing chat of that size the patched server named a wrong code once. Replaying the
  identical chat gave both the right and the wrong answer on the patched server and on an unpatched one, so it happens without the
  patch too. In six other ~92K chats with three codes to report, cold and cached, both servers were right 12 times out of 12.

## How it's applied

`install.sh` runs `patch_padded_global_blocks.py`, which changes one branch of `unify_kv_cache_spec_page_size` in
`vllm/v1/core/kv_cache_planning.py`. The PR's own diff doesn't apply to v0.36.0; this is a smaller adaptation of the same idea.
The script does nothing if the patch is already in, steps aside if the image has the upstream PR, and exits 1 if the source has
changed, so the container never serves with half its context.

## When to drop it

When the PR is merged and in the image `vllm-stable` pins, and 262K still fits with the mount removed:

```
gh api repos/vllm-project/vllm/pulls/63347 --jq '.state, .merged_at'
```

This replaced the ~240-line overlay of vllm-project/vllm#40391 that the slug carried on v0.22.0 (closed upstream without a merge).
The Gemma 4 31B slugs that still list that overlay are deprecated.
