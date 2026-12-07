"""Target writers: the intermediate form (sources.QLinear) -> the tensors an engine loads.

Implemented:
* `qengine_int4` (27B INT4 and the Flash-Next dense / expert layout): compressed-tensors pack-quantized as the engines
  read it: weight_packed int32 [N, K/8] (stored u = q + 8, LSB first along K), weight_scale [N, K/128] in the
  engine's scale dtype (27B: bf16; Flash-Next routed / shared experts: fp16, its dense GDN: bf16), weight_shape int64
  [2] (27B). The words of a 4-bit sym g128 source are the target words as they are (GPTQ: transposed): no value moves.
* `qengine_int8` (27B INT8, tools/quant_int8.py's layout): weight_packed int32 [N, K/4] (bytes LSB first, u = q + 128),
  bf16 weight_scale [N, K/128], weight_shape int64 [2].
* scale conversion: `convert_scales` rounds to the target dtype (round to nearest even) and returns the largest
  relative change; a scale that overflows or flushes to zero is refused by name.
* `check_dir` (--check): reads an output checkpoint back and compares every converted matrix against the source
  reader (codes word for word, scales as converted, the dequantized values).

Documented slots, not implemented (each raises NotImplementedError naming the slot):
* GGUF (GLM-5.3-Flash, DeepSeek-V4.1-Flash): those engines read llama.cpp block formats (Q4_K / IQ* / Q8_0 blocks,
  per-block fp16 d / dmin, 256-value super-blocks). A writer takes QLinear (bits, group 128 -> super-block mapping) and
  emits the block bytes plus the GGUF key/value header; only exact mappings (no requantization) belong here.
* NVFP4 / MXFP8 (Inkling 2 Mini): U8 packs of E2M1 pairs with F8_E4M3 per-16 scales and an fp32 global scale (NVFP4),
  or FP8 E4M3 values with E8M0 per-32 scales (MXFP8). An int4 g128 source has no exact NVFP4 image (the grids differ);
  a writer here would only take NVFP4 / MXFP8 sources.
"""
import numpy as np

from .sources import Refused, unpack_rows
from .st import bf16_to_f32, f32_to_bf16, to_f32

SCALE_DTYPES = ("BF16", "F16")


def convert_scales(name, raw, src_dtype, dst_dtype):
    """raw scales in src_dtype -> (raw scales in dst_dtype, max relative change); exact when the dtypes match"""
    if src_dtype == dst_dtype:
        return raw, 0.0
    f = to_f32(raw, src_dtype)
    if dst_dtype == "BF16":
        out = f32_to_bf16(f)
        back = bf16_to_f32(out)
    elif dst_dtype == "F16":
        with np.errstate(over="ignore"):
            out = f.astype(np.float16)
        back = out.astype(np.float32)
    else:
        raise ValueError(dst_dtype)
    nz = f != 0
    if not np.isfinite(back).all() or (nz & (back == 0)).any():
        raise Refused(f"{name}: a scale does not fit {dst_dtype} (overflow or flush to zero)")
    rel = float(np.max(np.abs(back[nz] - f[nz]) / np.abs(f[nz]))) if nz.any() else 0.0
    if rel > HALF_STEP[dst_dtype]:  # more than half a step of the target format: a subnormal or a wrong conversion
        raise Refused(f"{name}: converting the scales to {dst_dtype} changes one by {rel:.3g} (more than half a step, "
                      f"{HALF_STEP[dst_dtype]:.3g}: a subnormal scale?)")
    return out, rel


# largest relative change of round-to-nearest into a normal number of the format (half a unit in the last place)
HALF_STEP = {"BF16": 2.0 ** -8, "F16": 2.0 ** -11}


def qengine_int4(ql, scale_dtype="BF16", shape=True):
    """QLinear (4-bit, symmetric, group 128) -> ({suffix: (array, dtype)}, report)"""
    if ql.bits != 4 or ql.group != 128 or ql.zero != 8:
        raise Refused(f"{ql.name}: {ql.bits}-bit group {ql.group}: the INT4 target takes 4-bit symmetric group 128")
    w = ql.words()
    if w.shape != (ql.N, ql.K // 8) or w.dtype != np.int32:
        raise Refused(f"{ql.name}: words {w.dtype} {list(w.shape)}, expected int32 [{ql.N}, {ql.K // 8}]")
    sc, rel = convert_scales(ql.name, ql.scales, ql.scale_dtype, scale_dtype)
    out = {".weight_packed": (w, "I32"), ".weight_scale": (np.ascontiguousarray(sc), scale_dtype)}
    if shape:
        out[".weight_shape"] = (np.array([ql.N, ql.K], dtype=np.int64), "I64")
    return out, {"format": ql.fmt, "bits": 4, "codes": "words as in the source",
                 "scales": f"{ql.scale_dtype} -> {scale_dtype}" + (f" (max rel {rel:.3g})" if rel else " (exact)"),
                 "scale_rel_max": rel}


def qengine_int8(ql, scale_dtype="BF16", shape=True):
    """QLinear (8-bit, symmetric, group 128) -> the 27B INT8 layout"""
    if ql.bits != 8 or ql.group != 128 or ql.zero != 128:
        raise Refused(f"{ql.name}: {ql.bits}-bit group {ql.group}: the INT8 target takes 8-bit symmetric group 128")
    w = ql.words()
    if w.shape != (ql.N, ql.K // 4):
        raise Refused(f"{ql.name}: words {list(w.shape)}, expected [{ql.N}, {ql.K // 4}]")
    sc, rel = convert_scales(ql.name, ql.scales, ql.scale_dtype, scale_dtype)
    out = {".weight_packed": (w, "I32"), ".weight_scale": (np.ascontiguousarray(sc), scale_dtype)}
    if shape:
        out[".weight_shape"] = (np.array([ql.N, ql.K], dtype=np.int64), "I64")
    return out, {"format": ql.fmt, "bits": 8, "codes": "words as in the source",
                 "scales": f"{ql.scale_dtype} -> {scale_dtype}" + (f" (max rel {rel:.3g})" if rel else " (exact)"),
                 "scale_rel_max": rel}


def write_linear(ql, scale_dtype="BF16", shape=True):
    return (qengine_int4 if ql.bits == 4 else qengine_int8)(ql, scale_dtype, shape)


def dequant_bf16(ql, rows=8192, stats=None):
    """a quantized source module the engine reads in 16 bits: its values rounded once to bf16 (no requantization).
    Yields raw bf16 row chunks [<= rows, K] (peak RAM: a few chunks, not the matrix); stats["rel"] gets the largest
    relative change of a nonzero weight"""
    rel = 0.0
    for r0 in range(0, ql.N, rows):
        w = ql.dequant(r0, min(ql.N, r0 + rows))
        b = f32_to_bf16(w)
        nz = w != 0
        if nz.any():
            back = bf16_to_f32(b)
            rel = max(rel, float(np.max(np.abs(back[nz] - w[nz]) / np.abs(w[nz]))))
        yield b
    if stats is not None:
        stats["rel"] = rel


def target_dequant(packed, scale, scale_dtype, bits):
    """fp32 [N, K] from target tensors (the engine's formula: (u - 2^(bits-1)) * scale[k // 128])"""
    u = unpack_rows(packed, bits).astype(np.float32) - np.float32(1 << (bits - 1))
    return u * np.repeat(to_f32(scale, scale_dtype), 128, axis=1)


def verify_linear(ql, out, scale_dtype, rows=4096):
    """read-back of one written matrix: (ok, detail). Codes word for word; the dequantized target equals the source
    dequantization bit for bit when the scale dtype is kept; otherwise it equals codes x the source scale rounded
    independently to the target dtype, and no value moves by more than half a step of that dtype"""
    w, sc = out[".weight_packed"][0], out[".weight_scale"][0]
    if not np.array_equal(w, ql.words()):
        return False, "words differ from the source"
    same = ql.scale_dtype == scale_dtype
    if not same:  # an independent rounding of the source scales (not the writer's output) to compare against
        f = to_f32(ql.scales, ql.scale_dtype)
        want = bf16_to_f32(f32_to_bf16(f)) if scale_dtype == "BF16" else f.astype(np.float16).astype(np.float32)
        if not np.array_equal(to_f32(sc, scale_dtype).view(np.uint32), want.view(np.uint32)):
            return False, "scales differ from a round-to-nearest of the source scales"
    rel, bound = 0.0, HALF_STEP.get(scale_dtype, 0.0)
    for r0 in range(0, ql.N, rows):
        r1 = min(ql.N, r0 + rows)
        t = target_dequant(w[r0:r1], sc[r0:r1], scale_dtype, ql.bits)
        s = ql.source_dequant(r0, r1)
        if same:
            if not np.array_equal(t.view(np.uint32), s.view(np.uint32)):
                return False, "dequant differs"
            continue
        nz = s != 0
        if (t[~nz] != 0).any():
            return False, "a zero weight became nonzero"
        if nz.any():
            rel = max(rel, float(np.max(np.abs(t[nz] - s[nz]) / np.abs(s[nz]))))
    if same:
        return True, "bit-exact"
    if rel > bound:
        return False, f"a value moved by {rel:.3g}, more than half a {scale_dtype} step"
    return True, f"codes exact, values = source x rounded scale (max rel {rel:.3g})"


SLOTS = {
    "gguf": "GGUF block formats for the GLM-5.3-Flash / DeepSeek-V4.1-Flash engines (see the module doc)",
    "nvfp4": "NVFP4 / MXFP8 for the Inkling 2 Mini engine (see the module doc)",
}


def slot(name):
    raise NotImplementedError(f"target {name!r}: {SLOTS[name]}; not implemented")


__all__ = ["convert_scales", "qengine_int4", "qengine_int8", "write_linear", "dequant_bf16", "target_dequant",
           "verify_linear", "SLOTS", "slot", "SCALE_DTYPES", "HALF_STEP"]
