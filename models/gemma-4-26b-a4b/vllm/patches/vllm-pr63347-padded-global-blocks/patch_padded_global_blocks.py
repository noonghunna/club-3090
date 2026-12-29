#!/usr/bin/env python3
"""Fill padded global-attention KV pages, adapted from vllm-project/vllm#63347 (bluayer, open).

Gemma 4 keeps two kinds of attention layers. With `--kv-cache-dtype int8_per_token_head`, one
16-token block takes 66,560 bytes on a sliding layer (8 heads x 520 x 16) and 33,024 on a global one
(2 heads x 1032 x 16). vLLM needs one page size, 66,560 is not a multiple of 33,024, so it pads
the global page and leaves half of it empty. The global layers are the ones that grow with context,
so about half the context is lost: 137K fits where 262K does with this patch.

This lets a padded full-attention page hold as many of its own blocks as fit (here two). Nothing
changes for a layer that needs no padding, so bf16 KV is untouched.

Idempotent and anchor-checked: it exits non-zero when the vLLM source is not what it expects, so the
entrypoint refuses to boot rather than serve without the patch.
"""
import importlib.util
import io
import os
import sys

TAG = "[pr63347]"
MARKER = "club-3090: vllm-project/vllm#63347"
UPSTREAM = "def _grown_block_sizes("          # the upstream PR's own helper
START, END = "def unify_kv_cache_spec_page_size(", "\ndef _get_kv_cache_groups_uniform_page_size("
NEEDS = ("unpadded_page_size = layer_spec.unpadded_page_size_bytes", "for layer_name, layer_config in layer_configs.items():")
ANCHOR = """            else:
                new_spec = replace(layer_spec, page_size_padded=max_page_size)
"""
PATCHED = """            else:
                # club-3090: vllm-project/vllm#63347 (bluayer), adapted: a padded
                # full-attention page takes as many of its blocks as fit, instead
                # of one block plus padding.
                block_size = layer_spec.block_size
                if layer_config.manager_cls is FullAttentionManager:
                    block_size *= max(1, max_page_size // unpadded_page_size)
                new_spec = replace(
                    layer_spec, block_size=block_size, page_size_padded=max_page_size
                )
"""


def refuse(why: str) -> int:
    print(f"{TAG} REFUSE: {why}")
    return 1


def main() -> int:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return refuse("vllm is not importable in this container")
    target = os.path.join(list(spec.submodule_search_locations)[0], "v1", "core", "kv_cache_planning.py")
    try:
        src = io.open(target, encoding="utf-8").read()
    except OSError as e:
        return refuse(f"cannot read the target: {e}")
    if MARKER in src:
        print(f"{TAG} already patched (nothing to do)")
        return 0
    if UPSTREAM in src:
        print(f"{TAG} not needed: this vLLM has vllm-project/vllm#63347; nothing changed")
        return 0
    i, j = src.find(START), src.find(END)
    if i < 0 or j < i:
        return refuse("anchor drift - unify_kv_cache_spec_page_size not found where expected")
    body = src[i:j]
    missing = [n for n in NEEDS if n not in body]
    if missing or "    FullAttentionManager,\n" not in src[:i]:
        return refuse(f"anchor drift - a name the patch uses is gone ({missing or 'FullAttentionManager import'})")
    if body.count(ANCHOR) != 1:
        return refuse(f"anchor drift - the padding branch occurs {body.count(ANCHOR)} times, expected 1")
    new = src[:i] + body.replace(ANCHOR, PATCHED) + src[j:]
    compile(new, target, "exec")
    with io.open(target, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"{TAG} applied: a padded global KV page now holds every block that fits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
