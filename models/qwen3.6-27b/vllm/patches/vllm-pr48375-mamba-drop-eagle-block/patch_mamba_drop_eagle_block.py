#!/usr/bin/env python3
"""Vendored vllm#48375 — honor `drop_eagle_block` in MambaManager.find_longest_cache_hit.

Upstream bug (vllm#43559): with MTP/EAGLE spec-decode + prefix caching on a
Qwen3-Next hybrid, MambaManager receives drop_eagle_block but ignores it, so the
final matched page's recurrent-state snapshot can reflect draft tokens that
verification later rejected. Fix (upstream PR #48375, open): lower the hit-search
ceiling by one page.

Only runs when prefix caching is enabled. Idempotent; anchor-checked; exits
non-zero on drift so the entrypoint can refuse to boot a silently-unpatched
configuration.

vLLM v0.35.0 removed the parameter (vllm#66234): each block hash now also covers
the next token, so a hit already proves the boundary and nothing has to be
dropped. There the patch steps aside. It must not be applied: the anchor line
still exists, so the text would go in and then raise NameError on the first
prefix-cache lookup.
"""
import importlib.util
import io
import os
import sys

MARKER = "drop_eagle_block and max_num_blocks > 0"
ANCHOR = "        max_num_blocks = max_length // block_size\n"
INSERT = """        if drop_eagle_block and max_num_blocks > 0:
            # club-3090 vendored vllm#48375 (see patches.yml). EAGLE/MTP: drop the
            # final matched page -- its recurrent-state snapshot may reflect draft
            # tokens that verification later rejected. Mamba keeps only the
            # rightmost real block, so lower the search ceiling by one page
            # instead of popping (a pop would delete the state block itself).
            max_num_blocks -= 1
"""

def vllm_file(*parts: str) -> str:
    """Path of a file in the installed vLLM, whatever Python the image runs (3.12 to v0.34.0, 3.14 from v0.35.0)."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("[pr48375] REFUSE: vllm is not importable in this container")
    return os.path.join(list(spec.submodule_search_locations)[0], *parts)


def main() -> int:
    target = vllm_file("v1", "core", "single_type_kv_cache_manager.py")
    try:
        src = io.open(target, encoding="utf-8").read()
    except OSError as e:
        print(f"[pr48375] REFUSE: cannot read target: {e}")
        return 1
    if MARKER in src:
        print("[pr48375] already patched (idempotent no-op)")
        return 0
    cls = src.find("class MambaManager")
    if cls < 0:
        print("[pr48375] REFUSE: anchor drift - class MambaManager not found")
        return 1
    if "drop_eagle_block" not in src and "num_hash_lookahead_tokens" in src:
        print("[pr48375] not needed: this vLLM has no drop_eagle_block (vllm#66234, "
              "lookahead block hashes); nothing changed")
        return 0
    lookup = src.find("def find_longest_cache_hit(", cls)
    signature = src[lookup:src.find(") ->", lookup)] if lookup >= 0 else ""
    if "drop_eagle_block" not in signature:
        print("[pr48375] REFUSE: anchor drift - MambaManager.find_longest_cache_hit "
              "does not take drop_eagle_block")
        return 1
    i = src.find(ANCHOR, lookup)
    if i < 0:
        print("[pr48375] REFUSE: anchor drift - max_num_blocks line not found in MambaManager")
        return 1
    j = i + len(ANCHOR)
    io.open(target, "w", encoding="utf-8").write(src[:j] + INSERT + src[j:])
    print("[pr48375] applied: MambaManager now honors drop_eagle_block")
    return 0

if __name__ == "__main__":
    sys.exit(main())
