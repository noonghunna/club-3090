"""Tencent's DFly2.1 drafter as the GGUF Maya's tools/hy4/pack_gguf.py takes, for hy41_prepare.py.

tencent/Hy4.1-flash keeps its five draft layers in the checkpoint's last shard (model-00132-of-00132.safetensors: 91
model.dfly_layers.* tensors, BF16, nothing else). The pack builder reads a drafter from a GGUF of general.type "drafter"
and architecture hy_v4_flash_dfly, with the tensors under those same names. So this file writes that GGUF around them:
the matrices stay in Tencent's BF16 (maya-hy4 rounds them to Q8_0 as it loads them) and the vectors, with the confidence
head's one-row weight, become F32, which holds every BF16 value exactly and is the only type the engine reads them in. No
value changes.
Python stdlib only."""
import json
import os
import struct
from pathlib import Path

ARCH, PREFIX = "hy_v4_flash_dfly", "model.dfly_layers."
COUNT = 91
# Tencent's config.json (tencent/Hy4.1-flash @e0835510), under the keys pack_gguf.py's drafter_geometry() reads
GEOMETRY = {
    "block_count": 5,                                   # dfly_num_hidden_layers
    "embedding_length": 3072,                           # text_config.hidden_size
    "feed_forward_length": 9216,                        # dfly_intermediate_size
    "attention.head_count": 32,                         # text_config.num_attention_heads
    "attention.q_lora_rank": 1024,                      # text_config.q_lora_rank
    "attention.kv_lora_rank": 512,                      # text_config.kv_lora_rank
    "target_kv_layers": [25, 29, 33, 37, 41],           # dfly_target_kv_layers
    "target_index_layers": [25, 29, 33, 37, 41],        # dfly_target_index_layer
    "mask_token_id": 120009,                            # dfly_mask_token_id
    "num_speculative_tokens": 7,                        # dfly_logit_correction_num_slots (a block of 8: the last
                                                        # token and its 7 drafts)
    "mtp_fusion": "fuse012",                            # dfly_mtp_fusion
    "hidden_correction": False,                         # dfly_enable_hidden_correction
    "logit_correction": True,                           # dfly_enable_logit_correction
    "sample_from_anchor": True,                         # dfly_sample_from_anchor
    "has_own_lm_head": False,                           # dfly_has_own_lm_head
    "confidence_head": True,                            # dfly_enable_confidence_head
    "confidence_head_with_lc": True,                    # dfly_confidence_head_with_lc
}
ALIGN, F32, BF16 = 32, 0, 30                            # GGUF's default alignment; ggml's type numbers


def _str(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, v):
    if isinstance(v, bool):
        return _str(key) + struct.pack("<IB", 7, v)
    if isinstance(v, int):
        return _str(key) + struct.pack("<II", 4, v)
    if isinstance(v, str):
        return _str(key) + struct.pack("<I", 8) + _str(v)
    return _str(key) + struct.pack("<IIQ", 9, 4, len(v)) + struct.pack(f"<{len(v)}I", *v)


def convert(shard: Path, out: Path) -> int:
    """Write the drafter in `shard` to `out` (through a .tmp beside it); the number of tensors. ValueError on a file
    that isn't Tencent's drafter shard."""
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 16 << 20:
            raise ValueError("not a safetensors file")
        head = json.loads(f.read(n))
        head.pop("__metadata__", None)
        odd = [k for k, v in head.items() if not k.startswith(PREFIX) or v["dtype"] != "BF16"]
        if odd or len(head) != COUNT:
            raise ValueError(f"{len(head)} tensors, {COUNT} BF16 {PREFIX}* expected" + (f" ({odd[0]})" if odd else ""))
        meta = {"general.architecture": ARCH, "general.type": "drafter",
                "general.name": "Hy4.1-flash DFly2.1 drafter", "general.alignment": ALIGN,
                **{f"{ARCH}.{k}": v for k, v in GEOMETRY.items()}}
        top = b"GGUF" + struct.pack("<IQQ", 3, len(head), len(meta)) + b"".join(_kv(k, v) for k, v in meta.items())
        off, plan = 0, []
        for name in sorted(head):
            dims = head[name]["shape"][::-1]            # ggml counts the innermost dimension first
            lo, hi = head[name]["data_offsets"]
            vector = len(dims) == 1 or dims[1] == 1     # one row: confidence_head.proj.weight
            top += _str(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, F32 if vector else BF16, off)
            plan.append((name, off, lo, hi, vector))
            off = (off + (hi - lo) * (2 if vector else 1) + ALIGN - 1) // ALIGN * ALIGN
        top += b"\0" * (-len(top) % ALIGN)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as g:
            g.write(top)
            for name, at, lo, hi, vector in plan:
                g.write(b"\0" * (len(top) + at - g.tell()))
                f.seek(8 + n + lo)
                b = f.read(hi - lo)
                if len(b) != hi - lo:
                    raise ValueError(f"{name} is cut short")
                if vector:                              # a BF16 is the upper half of the F32 of the same value
                    wide = bytearray(2 * len(b))
                    wide[2::4], wide[3::4] = b[0::2], b[1::2]
                    b = bytes(wide)
                g.write(b)
            g.write(b"\0" * (len(top) + off - g.tell()))
    os.replace(tmp, out)
    return len(plan)
