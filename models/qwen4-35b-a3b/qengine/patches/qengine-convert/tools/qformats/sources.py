"""Source readers: a quantized checkpoint's format -> one intermediate form (`QLinear`) per quantized Linear.

Implemented and checked on real packs:
* GPTQ v1 packing (`gptq_v1`): AutoRound `auto_round:auto_gptq` / `auto_round:gptq` and plain GPTQ (quant_method
  gptq, checkpoint_format gptq): qweight int32 [K/8, N] packed along K (nibble j of word r = k 8r + j, LSB first),
  qzeros int32 [K/g, N/8] stored zero - 1, scales [K/g, N] (fp16 / bf16 / fp32), optional g_idx. Read: 4 bit, symmetric
  (every qzeros word 0x77777777, i.e. zero 8), group 128, g_idx absent or k // 128 (static groups).
* compressed-tensors `pack-quantized` (`ct_pack`): weight_packed int32 [N, K * bits / 32] packed along K, stored value
  q + 2^(bits - 1); weight_scale [N, K/g]; optional weight_shape int64 [2]. Read: int4 or int8, symmetric (no
  weight_zero_point), group 128, no weight_g_idx other than k // 128; single file or sharded (index.json).

Refused by name with the reason (the interface is ready for them; no implementation is guessed without a real pack):
AWQ packing (AutoAWQ GEMM, packed along N with an interleaved order), GPTQ v2 (zero stored without the -1), act-order
(a g_idx that is not k // g), asymmetric weights (zero points), group sizes other than 128 (32 / 64 / 256 / channel),
2 / 3 / 8-bit GPTQ, compressed-tensors float-quantized (FP8), nvfp4-pack-quantized, mxfp4 / mxfp8, int-quantized /
naive-quantized, marlin-24, ModelOpt (NVFP4 / FP8 with weight_scale_2 / input_scale), bitsandbytes, HQQ, EXL2, GGUF.

The intermediate form keeps the source's integer grid and scale values as they are; the conversion of the scale
dtype (fp16 -> bf16 for the 27B engine) is the target writer's business and is reported there. `exact_check` compares
the intermediate form against a second, independent decoding of the source tensors (the source format's own
dequantization formula, written separately from the reader), value for value in fp32.
"""
import json
import os
import re

import numpy as np

from .st import FormatError, Source, bf16_to_f32, to_f32


class Refused(Exception):
    """the source (a tensor, a module or the whole format) cannot be converted exactly; the message says why"""


SUPPORTED = ("gptq_v1", "ct_pack")
# formats recognised and refused (format -> reason); the readers raise Refused with these texts
REFUSED = {
    "awq": "AWQ packing (AutoAWQ GEMM: qweight [K, N/8] packed along N with an interleaved nibble order) has no reader "
           "yet (no real pack has been checked)",
    "gptq_v2": "GPTQ v2 packing (zero points stored without the -1 offset) has no reader yet",
    "act_order": "act-order GPTQ (a g_idx that is not k // group) cannot be repacked into contiguous groups exactly",
    "asym": "asymmetric weights (zero points other than the symmetric midpoint) have no target in the engines",
    "group": "group size {g}: the engines read group 128 (32 / 64 cannot be stored exactly; 256 / channel have no "
             "checked reader yet)",
    "bits": "{b}-bit weights: the readers take 4-bit (GPTQ, compressed-tensors) and 8-bit (compressed-tensors)",
    "fp8": "FP8 weights (compressed-tensors float-quantized / FP8 dynamic) have no target in the 27B engine",
    "nvfp4": "NVFP4 (nvfp4-pack-quantized, ModelOpt NVFP4: U8 codes, F8_E4M3 per-16 scales, global scales) has no "
             "reader yet; its target slot (Inkling) is documented in targets.py",
    "mxfp": "MXFP4 / MXFP8 (E8M0 per-32 scales) has no reader yet",
    "modelopt": "ModelOpt checkpoints (weight_scale_2 / input_scale naming, per-tensor FP8 scales) have no reader yet",
    "int_quantized": "compressed-tensors int-quantized / naive-quantized (unpacked int8 weight + scale) has no reader yet",
    "marlin": "marlin-24 (2:4 sparse) packing has no reader",
    "other": "quantization method {m!r} has no reader",
}


def refuse(key, **kw):
    raise Refused(REFUSED[key].format(**kw))


# ---------------------------------------------------------------- intermediate form
class QLinear:
    """one quantized Linear [N, K] (nn.Linear orientation): w[n, k] = (u[n, k] - zero) * scale[n, k // group]

    fmt          source format (SUPPORTED)
    bits, group  bits per weight, group size along K (128)
    zero         the stored midpoint 2^(bits - 1) (symmetric: one value for the whole matrix)
    scales       raw scale values [N, K / group] in `scale_dtype` (F16 / BF16 / F32; BF16 as uint16 bits)
    words()      int32 [N, K * bits / 32]: u packed along K, LSB first (value j of word c = k (32 / bits) c + j); for
                 the supported formats this is the source's own words (GPTQ: transposed, CT: as stored)
    """

    def __init__(self, name, fmt, bits, group, N, K, scales, scale_dtype, words_fn, ref_fn):
        self.name, self.fmt, self.bits, self.group, self.N, self.K = name, fmt, bits, group, N, K
        self.zero = 1 << (bits - 1)
        self.scales, self.scale_dtype = scales, scale_dtype
        self._words_fn, self._ref_fn, self._words = words_fn, ref_fn, None
        self.note = None

    def words(self):
        if self._words is None:
            self._words = np.ascontiguousarray(self._words_fn())
        return self._words

    def scales_f32(self):
        return to_f32(self.scales, self.scale_dtype)

    def codes(self):
        """uint8 [N, K]: the stored values u (0 .. 2^bits - 1)"""
        return unpack_rows(self.words(), self.bits)

    def dequant(self, r0=0, r1=None):
        """fp32 [r1 - r0, K] (rows r0..r1, default all) from the intermediate form (one fp32 product per weight)"""
        r1 = self.N if r1 is None else r1
        u = unpack_rows(self.words()[r0:r1], self.bits).astype(np.float32) - np.float32(self.zero)
        return u * np.repeat(self.scales_f32()[r0:r1], self.group, axis=1)

    def source_dequant(self, r0=0, r1=None):
        """fp32 [r1 - r0, K] by the source format's own formula, decoded independently from the source tensors"""
        return self._ref_fn(r0, self.N if r1 is None else r1)

    def release(self):
        self._words = None


def unpack_rows(words, bits):
    """int32 [N, K * bits / 32] -> uint8 [N, K] (LSB first along K)"""
    per = 32 // bits
    w = np.ascontiguousarray(words).view(np.uint32)
    sh = (np.arange(per, dtype=np.uint32) * bits)
    u = (w[:, :, None] >> sh) & np.uint32((1 << bits) - 1)
    return u.reshape(w.shape[0], w.shape[1] * per).astype(np.uint8)


def pack_rows(u, bits):
    """uint8 [N, K] values 0 .. 2^bits - 1 -> int32 [N, K * bits / 32] (LSB first along K)"""
    per = 32 // bits
    N, K = u.shape
    v = u.reshape(N, K // per, per).astype(np.uint32)
    w = np.zeros((N, K // per), dtype=np.uint32)
    for j in range(per):
        w |= v[:, :, j] << np.uint32(bits * j)
    return w.view(np.int32)


def exact_check(ql, rows=4096):
    """(ok, detail): the intermediate form equals the independent source decoding in every fp32 value (row chunks)"""
    bad = 0
    for r0 in range(0, ql.N, rows):
        r1 = min(ql.N, r0 + rows)
        a, b = ql.dequant(r0, r1), ql.source_dequant(r0, r1)
        if a.shape != b.shape:
            return False, f"shape {a.shape} vs source {b.shape}"
        bad += int((a.view(np.uint32) != b.view(np.uint32)).sum())
    return bad == 0, "bit-exact" if bad == 0 else f"{bad} of {ql.N * ql.K} values differ"


# ---------------------------------------------------------------- format of a checkpoint
def load_qconfig(src_dir):
    """the source's quantization_config: config.json's, merged over quantization_config.json (AutoRound writes both)"""
    q = {}
    p = os.path.join(src_dir, "quantization_config.json")
    if os.path.exists(p):
        q.update(json.load(open(p)))
    c = os.path.join(src_dir, "config.json")
    if os.path.exists(c):
        q.update(json.load(open(c)).get("quantization_config") or {})
    return q


def method_of(qc):
    """(reader key, detail) from a quantization_config; Refused for the known formats without a reader"""
    if not qc:
        return None, "no quantization_config"
    m = str(qc.get("quant_method", "")).lower().replace("_", "-")
    fmt = str(qc.get("packing_format") or qc.get("checkpoint_format") or qc.get("format") or "").lower()
    if m in ("auto-round", "autoround", "intel/auto-round"):
        dt = str(qc.get("data_type", "int")).lower()
        if "nv_fp" in dt or "nvfp" in dt:
            refuse("nvfp4")
        if "mx" in dt:
            refuse("mxfp")
        if "fp8" in dt or dt.startswith("fp"):
            refuse("fp8")
        if fmt.endswith("auto_awq") or fmt == "awq":
            refuse("awq")
        if fmt.endswith("auto_gptq"):  # the packing checked on real packs (Intel Flash-Next, Frozenlock 27B)
            return "gptq_v1", fmt
        raise Refused(f"AutoRound packing_format {fmt or '(none)'!r}: only auto_round:auto_gptq is read (no other "
                      "AutoRound packing has been checked on a real pack)")
    if m == "gptq":
        if fmt in ("gptq_v2",):
            refuse("gptq_v2")
        if fmt not in ("", "gptq"):
            refuse("other", m=f"gptq / {fmt}")
        return "gptq_v1", fmt or "gptq"
    if m == "awq":
        refuse("awq")
    if m == "compressed-tensors":
        fmts = {str(qc.get("format", "")).lower()}
        fmts |= {str(g.get("format") or qc.get("format") or "").lower() for g in (qc.get("config_groups") or {}).values()}
        fmts.discard("")
        for f in fmts:
            if f in ("float-quantized",):
                refuse("fp8")
            if "nvfp4" in f:
                refuse("nvfp4")
            if "mxfp" in f:
                refuse("mxfp")
            if f in ("int-quantized", "naive-quantized"):
                refuse("int_quantized")
            if "marlin" in f:
                refuse("marlin")
            if f not in ("pack-quantized", "mixed-precision"):
                refuse("other", m=f"compressed-tensors / {f}")
        return "ct_pack", "pack-quantized"
    if m in ("modelopt",):
        refuse("modelopt")
    if m in ("fp8", "fbgemm-fp8"):
        refuse("fp8")
    if m == "mxfp4":
        refuse("mxfp")
    refuse("other", m=m)


class Resolver:
    """per-module bits / group / sym from the config (AutoRound extra_config, GPTQModel dynamic, compressed-tensors
    config_groups + ignore). The tensors decide in the end (zero points, g_idx, shapes); this is the cross-check."""

    def __init__(self, qc, kind):
        self.qc, self.kind = qc, kind

    def _ar(self, name):
        q = self.qc
        o = {"bits": q.get("bits"), "group_size": q.get("group_size"), "sym": q.get("sym", True),
             "desc_act": bool(q.get("desc_act") or q.get("act_order"))}
        blocks = q.get("block_name_to_quantize")
        if blocks:
            bl = blocks.split(",") if isinstance(blocks, str) else list(blocks)
            if not any(name.startswith(b.strip()) for b in bl if b.strip()):
                o["bits"] = 16
        ec = q.get("extra_config") or {}
        hit = ec.get(name)  # an exact key, then suffix keys, then patterns (the order vLLM resolves AutoRound in)
        if hit is None:
            hit = next((v for p, v in ec.items() if not _is_re(p) and name.endswith("." + p)), None)
        if hit is None:
            hit = next((v for p, v in ec.items() if _is_re(p) and _search(p, name)), None)
        if isinstance(hit, dict):
            o.update(hit)
        for key in ("dynamic",):  # GPTQModel per-module overrides: "+:re" / "-:re" (skip)
            for pat, v in (q.get(key) or {}).items():
                if pat.startswith("-:") and re.match(pat[2:], name):
                    o["bits"] = 16
                elif isinstance(v, dict) and re.match(pat[2:] if pat.startswith("+:") else pat, name):
                    o.update(v)
        return o

    def _ct(self, name):
        q = self.qc
        for ig in q.get("ignore") or []:
            if (ig.startswith("re:") and re.match(ig[3:], name)) or ig == name:
                return {"bits": 16}
        for g in (q.get("config_groups") or {}).values():
            for t in g.get("targets") or []:
                if t == "Linear" or (t.startswith("re:") and re.match(t[3:], name)) or t == name:
                    w = g.get("weights") or {}
                    return {"bits": w.get("num_bits"), "group_size": w.get("group_size"), "sym": w.get("symmetric"),
                            "strategy": w.get("strategy"), "type": w.get("type"), "actorder": w.get("actorder"),
                            "format": g.get("format") or q.get("format")}
        return {"bits": 16}

    def module(self, name):
        return self._ct(name) if self.kind == "ct_pack" else self._ar(name)


def _is_re(p):
    return any(c in p for c in "*+?[](){}^$|\\")


def _search(p, name):
    try:
        return re.search(p, name) is not None
    except re.error:
        return False


# ---------------------------------------------------------------- readers
def _scales(S, k):
    d = S.dtype(k)
    if d not in ("F16", "BF16", "F32"):
        raise Refused(f"{k}: scales are {d} {list(S.shape(k))}; the readers take F16 / BF16 / F32 group scales")
    return S.get(k), d


def read_gptq_v1(S, base, bits_cfg=4, dequant_only=False, desc_act=False):
    """GPTQ v1 module `base` (base.qweight / qzeros / scales / g_idx) -> QLinear; Refused with the reason.
    dequant_only: any group size (a multiple of 8) and any zero points, for a caller that only dequantizes
    (source_dequant(); words() is not available): tools/convert_flash_next.py's dense W4A16 path"""
    qn, zn, sn = base + ".qweight", base + ".qzeros", base + ".scales"
    for t in (qn, zn, sn):
        if t not in S:
            raise Refused(f"{base}: {t.rsplit('.', 1)[1]} missing (GPTQ needs qweight, qzeros, scales)")
    if S.dtype(qn) != "I32" or S.dtype(zn) != "I32" or len(S.shape(qn)) != 2 or len(S.shape(zn)) != 2 \
            or len(S.shape(sn)) != 2:
        raise Refused(f"{base}: qweight {S.dtype(qn)} {list(S.shape(qn))}, qzeros {S.dtype(zn)} {list(S.shape(zn))}, "
                      f"scales {S.dtype(sn)} {list(S.shape(sn))}: not GPTQ int32 packing")
    (Kp, N), (G, Ns), (Gz, Nz) = S.shape(qn), S.shape(sn), S.shape(zn)
    if N * 8 == Ns and Kp != Ns:  # AutoAWQ: qweight [K, N/8], scales [K/g, N]
        refuse("awq")
    if N and Nz * 32 % N == 0 and Nz * 32 // N != 4:  # the tensors decide the width (qzeros [K/g, N * bits / 32])
        refuse("bits", b=Nz * 32 // N)
    note = None if bits_cfg in (None, 4) else f"{base}: the config says {bits_cfg}-bit, the tensors are 4-bit; the tensors win"
    K = Kp * 8
    if Ns != N or Gz != G or Nz * 8 != N or G == 0 or K % G:
        raise Refused(f"{base}: qweight {list(S.shape(qn))}, qzeros {list(S.shape(zn))}, scales {list(S.shape(sn))}: "
                      "not 4-bit GPTQ shapes (qweight [K/8, N], qzeros [K/g, N/8], scales [K/g, N])")
    g = K // G
    if dequant_only:  # the formula below holds for any group and zero point; only the shapes are checked
        if g % 8:
            raise Refused(f"{base}: group {g} is not a multiple of 8")
        if (S.get(zn).view(np.uint32) == 0x88888888).all():  # v1 would read zero 9: every weight one step off
            raise Refused(f"{base}: qzeros 0x88888888 (zero 8 stored as is): GPTQ v2 packing under a v1 config")
    else:
        if desc_act and gi_missing(S, base):
            raise Refused(f"{base}: the config says desc_act / act-order but the export has no g_idx: the group of each "
                          "column is unknown")
        if g != 128:
            refuse("group", g=g)
        z = S.get(zn).view(np.uint32)
        if not (z == 0x77777777).all():
            if (z == 0x88888888).all():
                raise Refused(f"{base}: qzeros 0x88888888 (zero 8 stored as is): GPTQ v2 packing under a v1 config")
            raise Refused(f"{base}: {REFUSED['asym']} (qzeros not all 0x77777777)")
        gi = base + ".g_idx"
        if gi in S:
            idx = S.get(gi).astype(np.int64).reshape(-1)
            if idx.shape[0] != K or not np.array_equal(idx, np.arange(K) // g):
                raise Refused(f"{base}: {REFUSED['act_order']}")
    sc, sd = _scales(S, sn)

    def words():  # [K/8, N] -> [N, K/8]: the same words, transposed
        return S.get(qn).T

    def ref(r0=0, r1=N):  # GPTQ's own dequantization: (q - (z + 1)) * s along K of the [K, N] weight, transposed;
        # output rows r0..r1 = weight columns r0..r1 (the zero words hold 8 columns each)
        z0, z1 = r0 // 8, (r1 + 7) // 8
        q = S.get(qn)[:, r0:r1].view(np.uint32)
        sh = np.arange(8, dtype=np.uint32) * 4
        u = ((q[:, None, :] >> sh[None, :, None]) & 15).reshape(K, r1 - r0).astype(np.int32)
        zz = S.get(zn)[:, z0:z1].view(np.uint32)
        zu = ((zz[:, :, None] >> sh) & 15).reshape(G, (z1 - z0) * 8)[:, r0 - 8 * z0:r1 - 8 * z0].astype(np.int32) + 1
        w = (u - np.repeat(zu, g, axis=0)).astype(np.float32) * np.repeat(to_f32(S.get(sn)[:, r0:r1], sd), g, axis=0)
        return np.ascontiguousarray(w.T)

    ql = QLinear(base, "gptq_v1", 4, g, N, K, np.ascontiguousarray(sc.T), sd, words, ref)
    ql.note = note
    return ql


def gi_missing(S, base):
    return base + ".g_idx" not in S


def read_ct_pack(S, base, cfg=None):
    """compressed-tensors pack-quantized module `base` -> QLinear; Refused with the reason"""
    cfg = cfg or {}
    pn, sn, shn = base + ".weight_packed", base + ".weight_scale", base + ".weight_shape"
    if base + ".weight_zero_point" in S:
        raise Refused(f"{base}: {REFUSED['asym']} (weight_zero_point)")
    for extra in (".weight_scale_2", ".input_scale", ".weight_global_scale"):
        if base + extra in S:
            raise Refused(f"{base}{extra}: {REFUSED['nvfp4'] if 'global' in extra else REFUSED['modelopt']}")
    if pn not in S or sn not in S:
        raise Refused(f"{base}: weight_packed / weight_scale missing")
    if S.dtype(pn) != "I32" or len(S.shape(pn)) != 2:
        raise Refused(f"{pn} is {S.dtype(pn)} {list(S.shape(pn))}: pack-quantized int packs are int32 [N, K*bits/32] "
                      f"({REFUSED['nvfp4'] if S.dtype(pn) == 'U8' else 'unknown packing'})")
    if len(S.shape(sn)) != 2:
        raise Refused(f"{sn} is {S.dtype(sn)} {list(S.shape(sn))}: per-tensor / per-channel scales have no reader")
    if cfg.get("sym") is False:
        refuse("asym")
    if cfg.get("type") not in (None, "int"):
        refuse("fp8" if cfg.get("type") == "float" else "other", m=cfg.get("type"))
    if cfg.get("strategy") not in (None, "group"):
        refuse("group", g=cfg.get("strategy"))
    (N, W), (Ns, G) = S.shape(pn), S.shape(sn)
    if Ns != N or G == 0:
        raise Refused(f"{base}: weight_packed {list(S.shape(pn))} and weight_scale {list(S.shape(sn))} rows differ")
    if shn in S:
        if S.dtype(shn) not in ("I64", "I32") or S.shape(shn) != (2,):
            raise Refused(f"{shn} is {S.dtype(shn)} {list(S.shape(shn))}")
        Nt, K = (int(x) for x in S.get(shn))
        if Nt != N:
            raise Refused(f"{shn} [{Nt}, {K}] for {N} rows")
    else:
        K = None
    bits = cfg.get("bits")
    if K is None:
        if bits not in (4, 8):
            refuse("bits", b=bits)
        K = W * 32 // bits
    if W * 32 % K or (W * 32 // K) not in (4, 8):
        refuse("bits", b=f"{W * 32 / K:g}")
    b = W * 32 // K
    if bits not in (None, b):
        raise Refused(f"{base}: config says {bits}-bit, weight_packed {list(S.shape(pn))} for K {K} holds {b}-bit")
    if K % G:
        raise Refused(f"{base}: weight_scale {list(S.shape(sn))} does not divide K {K}")
    g = K // G
    if g != 128 or cfg.get("group_size") not in (None, 128):
        refuse("group", g=g if g != 128 else cfg.get("group_size"))
    gi = base + ".weight_g_idx"
    if gi in S:
        idx = S.get(gi).astype(np.int64).reshape(-1)
        if idx.shape[0] != K or not np.array_equal(idx, np.arange(K) // g):
            raise Refused(f"{base}: {REFUSED['act_order']}")
    sc, sd = _scales(S, sn)

    def words():
        return S.get(pn)

    def ref(r0=0, r1=N):  # compressed-tensors unpack_from_int32 + dequantize: (u - 2^(b-1)) * scale, along K
        w = S.get(pn)[r0:r1].view(np.uint32)
        per, m = 32 // b, (1 << b) - 1
        sh = np.arange(per, dtype=np.uint32) * b
        u = ((w[:, :, None] >> sh) & m).reshape(r1 - r0, K).astype(np.int32) - (1 << (b - 1))
        return u.astype(np.float32) * np.repeat(to_f32(S.get(sn)[r0:r1], sd), g, axis=1)

    return QLinear(base, "ct_pack", b, g, N, K, sc, sd, words, ref)


def quantized_modules(S):
    """{module: reader key} for every quantized Linear in the tensors (GPTQ .qweight, compressed-tensors
    .weight_packed); other quantized-looking tensors (NVFP4 / FP8 / int8 unpacked) are reported by `foreign`"""
    out = {}
    for k in S.where:
        if k.endswith(".qweight"):
            out[k[:-len(".qweight")]] = "gptq_v1"
        elif k.endswith(".weight_packed"):
            out[k[:-len(".weight_packed")]] = "ct_pack"
    return out


def foreign(S):
    """names of tensors that carry a quantization no reader takes (ModelOpt / NVFP4 / FP8 / unpacked int8 weights)"""
    bad = []
    for k in S.where:
        d = S.dtype(k)
        if k.endswith((".weight_scale_2", ".input_scale", ".weight_global_scale")) \
                or (k.endswith(".weight") and d in ("F8_E4M3", "F8_E5M2", "I8", "U8")):
            bad.append(k)
    return bad


def read(S, base, kind, cfg=None):
    """the reader of `kind` for module `base`; a config that calls a packed module 16-bit is overruled by the tensors"""
    cfg = dict(cfg or {})
    if cfg.get("bits") == 16:
        cfg = {}
    if kind == "gptq_v1":
        return read_gptq_v1(S, base, cfg.get("bits"), desc_act=bool(cfg.get("desc_act")))
    if kind == "ct_pack":
        return read_ct_pack(S, base, cfg)
    raise Refused(f"{base}: no reader for {kind}")


def open_source(src_dir):
    """(Source over the safetensors of src_dir, quantization_config, reader key)"""
    qc = load_qconfig(src_dir)
    kind, _ = method_of(qc)
    try:
        S = Source(src_dir)
    except FormatError as ex:
        raise Refused(str(ex)) from None
    return S, qc, kind


__all__ = ["Refused", "QLinear", "gi_missing", "Resolver", "SUPPORTED", "REFUSED", "exact_check", "load_qconfig", "method_of",
           "open_source", "pack_rows", "unpack_rows", "quantized_modules", "foreign", "read", "read_gptq_v1",
           "read_ct_pack", "bf16_to_f32"]
