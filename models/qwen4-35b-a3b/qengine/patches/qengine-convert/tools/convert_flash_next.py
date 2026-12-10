#!/usr/bin/env python3
# ruff: noqa: E401, E702, E731, E741  -- club-3090: QEngine's own code, vendored unchanged (../README.md); this line is the only addition
"""Convert Intel/Qwen3.8-Flash-Next-W4A16-AutoRound into the qengine INT4 checkpoint.

  python tools/convert_flash_next.py [--src DIR] [--dst DIR] [--workers N] [--layers 0,1,..] [--verify-only]

Output (row-major "compressed-tensors pack-quantized" layout, the one repack_w4 / load_w4 consume):
  <name>.weight_packed  int32 [N, K/8]   nibble j of word c = k = 8c + j, stored u = w + 8 (sym, LSB first)
  <name>.weight_scale   [N, K/128]        group scale along K (g128)
  w = (u - 8) * scale

* Routed experts (AutoRound INT4, auto_gptq v1 packing: qweight [K/8, N] packed along K, qzeros = 7 -> zero 8,
  fp16 scales [K/128, N]) are repacked losslessly: weight_packed = qweight.T (the int32 words are identical,
  only transposed), weight_scale = scales.T kept in **fp16** (bf16 would round the scale). Stacked per layer:
    layers.L.mlp.experts.gate_up_proj.weight_packed [512, 1280, 320] (rows 0..639 gate, 640..1279 up), scale f16
    layers.L.mlp.experts.down_proj.weight_packed    [512, 2560, 80], scale f16 [512, 2560, 5]
* BF16 dense matrices on the decode critical path are RTN-quantized here (sym INT4 g128, per-group scale search
  over the clip ratio minimizing the squared error): GDN in_proj_qkv / in_proj_z / out_proj, QSA q/k/v/o,
  PLE key/value proj, shared expert (scales f16, it runs in the expert kernel), MTP experts + shared (f16),
  MTP q/k/v/o and fc_embedding / fc_hidden (bf16 scales).
* Kept BF16 (the engine decides INT8 at load): hyper-connection matrices,
  router, lm_head, embed_tokens, indexer, gates (shared_expert_gate, in_proj_a/b, block_inject), norms, conv,
  A_log / dt_bias, vision. The n-gram table shard is symlinked, not copied.
Files: base.safetensors (embed, lm_head, final mixer, vision), layer-LL.safetensors, mtp.safetensors, n-gram
symlink, model.safetensors.index.json, config/tokenizer copies, convert_report.json (RTN error stats).

Other W4A16 exports (auto_gptq v1 packing, 4 bit, no act-order g_idx; checked, anything else is refused):
* dense GDN / QSA projections shipped as .qweight: GDN in/out with sym g128 INT4 are repacked onto their own grid
  (bf16 scales), otherwise dequantised and RTN-requantised (warning: prefer --int8); with --int8 / --keep-bf16 and for
  QSA q/k/v/o they are dequantised to BF16 and take the BF16 path.
* 8-bit dense GDN / QSA projections (auto-round extra_config bits 8, auto_gptq v1: qweight [K/4, N]) are dequantised
  and kept BF16 for the engine's INT8 g128 at load (club-3090 addition, 2026-12-10; not in bpx03/QEngine#76).
* fused MTP experts (mtp.layers.0.mlp.experts.gate_up_proj [NE, 2I, H] / down_proj [NE, H, I]) are split per expert.
* an FP8 n-gram table: convert it first with tools/convert_ngram_fp8.py --out DST/ngram_int8.safetensors, then run
  this converter with QE_NGRAM_EXTERNAL=1 (see the environment variables below).

Environment:
  QE_NGRAM_EXTERNAL=1  the n-gram table is DST/ngram_int8.safetensors (written beforehand by tools/convert_ngram_fp8.py
                       or tools/convert_ngram_int8.py; checked: 128 shards U8 [2500012, 162]); it is indexed, the source
                       shards are not linked. Needed for a non-BF16 (e.g. FP8) n-gram source.
  QE_CONV_THREADS=N    torch threads per layer worker (default 6)
"""
import argparse, glob, json, os, re, shutil, sys, time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qformats import families, sources, st as qst  # noqa: E402  (the quantization-format layer: readers, writer, Flash-Next adapter)
from qformats.targets import qengine_int4  # noqa: E402

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-W4A16-AutoRound")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-QE-INT4")
def _src_arg():
    """--src of the command line (before argparse: the family's dims are module constants the workers inherit)"""
    for i, x in enumerate(sys.argv):
        if x == "--src" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if x.startswith("--src="):
            return x[len("--src="):]
    return SRC


# [qwen4-35b] the family by the source's model_type: qwen4_moe -> Qwen4-35B-A3B dims, else Flash-Next (as before)
FAM = families.flash_family(_src_arg()) if __name__ == "__main__" else families.QwenFlashNext()
P = FAM.P
NE, H, I = FAM.NE, FAM.H, FAM.I
GPTQ_DENSE = FAM.GPTQ_DENSE

# QSA q/k/v/o stay BF16 (engine: INT8 at load): RTN INT4 of them lengthened reasoning ~2.9x in a community
# W4A16 (community report); MTP stays BF16 (fp8 MTP halved acceptance, HF #47)
RTN_BF16 = FAM.RTN_BF16
QSA_PROJS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
PLE_PROJS = ("ple.key_proj", "ple.value_proj")  # Qwen4-35B: --keep-bf16 keeps them BF16 (engine: INT8 g128 at load)


def header(path):
    h, _, _ = qst.read_header(path)
    return h


_TORCH = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I32": torch.int32, "I64": torch.int64,
          "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "F64": torch.float64, "BOOL": torch.bool,
          "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}


def to_torch(a, d):
    """a numpy tensor of the layer (raw bits for BF16 / F8) -> torch tensor of safetensors dtype d"""
    if d == "BF16":
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if d.startswith("F8_"):
        return torch.from_numpy(a).view(_TORCH[d])
    return torch.from_numpy(a)


def to_np(t):
    """torch tensor -> (numpy array, safetensors dtype) for the layer's writer"""
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(np.uint16), "BF16"
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return t.view(torch.uint8).numpy(), "F8_E4M3" if t.dtype == torch.float8_e4m3fn else "F8_E5M2"
    return qst._dt(t.numpy())


def save_file(out, path):
    """safetensors.torch.save_file's byte layout through the layer's writer"""
    qst.save_file({k: to_np(v) for k, v in out.items()}, path)


class Src:
    """tensor name -> file over every *.safetensors of the directory (the layer's checked, memory-mapped reader);
    get() returns torch tensors, q() the layer's view for its readers"""
    def __init__(self, d):
        self.d = d
        self.q = qst.Source(d, files=sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "*.safetensors"))))
        self.where = {k: os.path.join(d, f) for k, f in self.q.where.items()}

    def get(self, k):
        return to_torch(self.q.get(k), self.q.dtype(k))

    def keys(self, prefix):
        return [k for k in self.where if k.startswith(prefix)]


# ---------------------------------------------------------------- INT4 helpers
def pack_rows(u):
    """u: uint8-valued int32 [N, K] in 0..15 -> int32 [N, K/8], nibble j of word c = column 8c + j"""
    N, K = u.shape
    u = u.reshape(N, K // 8, 8).to(torch.int64)
    w = torch.zeros(N, K // 8, dtype=torch.int64)
    for j in range(8):
        w |= u[:, :, j] << (4 * j)
    w = torch.where(w >= 2**31, w - 2**32, w)
    return w.to(torch.int32)


def unpack_rows(q):
    """int32 [..., N, K/8] -> int32 [..., N, K] values 0..15"""
    q = q.to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(8, dtype=torch.int64) * 4
    u = (q.unsqueeze(-1) >> sh) & 15
    return u.reshape(*q.shape[:-1], q.shape[-1] * 8).to(torch.int32)


def dequant_ours(q, s):
    """our layout -> fp32 [..., N, K]"""
    u = unpack_rows(q).float() - 8.0
    sc = s.float().repeat_interleave(128, dim=-1)
    return u * sc


def gptq_group(S, base):
    """4-bit auto_gptq shapes of S's base.qweight / qzeros / scales -> (K, group size) (any group; the layer's reader)"""
    try:
        g = sources.read_gptq_v1(S.q, base, None, dequant_only=True)
    except sources.Refused as ex:
        raise SystemExit(str(ex))
    return g.K, g.group


def check_gidx(S, base, K, gs):
    """refuse act-order (desc_act) exports: a .g_idx that is not k // gs (the dequant / repack assume it)"""
    if base + ".g_idx" in S.where and not np.array_equal(S.q.get(base + ".g_idx").astype(np.int64), np.arange(K) // gs):
        raise SystemExit(f"{base}.g_idx: act-order (desc_act) GPTQ is not supported; export without desc_act / "
                         "with static groups, or convert from the BF16 checkpoint")


def dequant_gptq(S, base):
    """auto_gptq v1 (zero stored minus 1) -> fp32 [N, K] (nn.Linear orientation); group size from the shapes"""
    try:
        return torch.from_numpy(sources.read_gptq_v1(S.q, base, None, dequant_only=True).source_dequant())
    except sources.Refused as ex:
        raise SystemExit(str(ex))


def gptq_bits(S, base):
    """bit width of an auto_gptq v1 module from its tensors (qzeros [K/g, N * bits / 32], scales [K/g, N])"""
    N, Nz = S.q.shape(base + ".scales")[1], S.q.shape(base + ".qzeros")[1]
    return Nz * 32 // N if N and Nz * 32 % N == 0 else None


def dequant_gptq8(S, base):
    """8-bit auto_gptq v1 (qweight [K/4, N] int32, byte j of word c = row k = 4c + j; qzeros [K/g, N/4] stored zero
    minus 1; scales [K/g, N]) -> fp32 [N, K] (nn.Linear orientation); group size from the shapes, g_idx must be k // g"""
    qw = torch.from_numpy(S.q.get(base + ".qweight").view(np.uint32).astype(np.int64))
    qz = torch.from_numpy(S.q.get(base + ".qzeros").view(np.uint32).astype(np.int64))
    sc = S.get(base + ".scales").float()
    (Kp, N), (G, Nz) = qw.shape, qz.shape
    K = Kp * 4
    if Nz * 4 != N or sc.shape != (G, N) or G == 0 or K % G:
        raise SystemExit(f"{base}: qweight {list(qw.shape)}, qzeros {list(qz.shape)}, scales {list(sc.shape)}: "
                         "not 8-bit GPTQ shapes (qweight [K/4, N], qzeros [K/g, N/4], scales [K/g, N])")
    g = K // G
    check_gidx(S, base, K, g)
    sh = torch.arange(4, dtype=torch.int64) * 8
    q = ((qw.unsqueeze(1) >> sh.view(1, 4, 1)) & 255).reshape(K, N)
    z = ((qz.unsqueeze(-1) >> sh) & 255).reshape(G, N) + 1
    if (z == 129).all():  # zero 128 stored as is: GPTQ v2 packing under a v1 config, every weight one step off
        raise SystemExit(f"{base}: qzeros 0x80808080 (zero 128 stored as is): GPTQ v2 packing under a v1 config")
    w = (q - z.repeat_interleave(g, 0)).float() * sc.repeat_interleave(g, 0)
    return w.T.contiguous()


def gptq_v1_format(qc, names):
    """refuse a W4A16 dense source the dequant would read wrong: only 4-bit auto_gptq v1 packing (zero stored minus 1).
    qc: the source quantization_config; names: the dense tensors that arrive as .qweight"""
    meth = str(qc.get("quant_method", "")).lower().replace("_", "-")
    fmt = str(qc.get("packing_format") or qc.get("checkpoint_format") or qc.get("format") or "").lower()
    if not ((meth == "gptq" and fmt in ("", "gptq")) or (meth == "auto-round" and fmt.endswith("auto_gptq"))):
        raise SystemExit(f"dense .qweight tensors in a {meth or '?'} / {fmt or '?'} export: only auto_gptq v1 packing "
                         "(quant_method gptq + checkpoint_format gptq, or auto-round + packing_format auto_round:auto_gptq) "
                         "is supported")
    bits = {qc.get("bits")}
    for key in ("extra_config", "dynamic"):  # per-layer overrides (auto-round extra_config, gptqmodel dynamic)
        for pat, o in (qc.get(key) or {}).items():
            if pat.startswith("-:") or not isinstance(o, dict) or "bits" not in o:
                continue
            pat = pat[2:] if pat.startswith("+:") else pat
            if any(re.search(pat, n) for n in names):
                bits.add(o["bits"])
    if not bits <= {4, 8}:
        raise SystemExit(f"dense .qweight tensors with bits {sorted(map(str, bits))} in quantization_config: only 4-bit "
                         "(8-bit only for the GDN / QSA projections)")
    if 8 in bits:  # 8-bit is read for the trunk's GDN / QSA projections only (dequantised, INT8 at load)
        for pat, o in (qc.get("extra_config") or {}).items():
            if isinstance(o, dict) and o.get("bits") == 8 and not (pat.startswith("model.") and
                                                                    pat.split(".", 4)[-1] in GPTQ_DENSE):
                raise SystemExit(f"{pat}: 8-bit outside the trunk's GDN / QSA projections is not supported")


def repack_gptq_sym(S, base):
    """sym g128 auto_gptq v1 -> our layout on the source grid (qweight.T, bf16 scales: the engine's GDN scales are bf16),
    or None when the source is not sym g128 (the layer's reader + INT4 target)"""
    try:  # structural refusals (group, zero points, g_idx): not sym g128, the caller dequantises
        ql = sources.read_gptq_v1(S.q, base, None)
    except sources.Refused:
        return None
    try:  # a scale that does not fit bf16 stops the conversion (master: rounded to inf by .to(torch.bfloat16))
        t, _ = qengine_int4(ql, "BF16", shape=False)
    except sources.Refused as ex:
        raise SystemExit(str(ex))
    return to_torch(t[".weight_packed"][0], "I32"), to_torch(t[".weight_scale"][0], "BF16")


def assert_no_gptq(out, fn):
    left = [k for k in out if k.endswith((".qweight", ".qzeros", ".g_idx"))]
    if left:
        raise SystemExit(f"{fn}: W4A16 tensors this converter does not handle: {left[:8]}{' ...' if len(left) > 8 else ''}")


def rtn_int4(w, scale_dtype, search=True):
    """w [N, K] float -> (packed int32 [N, K/8], scale [N, K/128] scale_dtype, stats). Symmetric INT4 g128,
    stored u = q + 8, q in [-8, 7]. Scale = absmax / 7 * c, c from a small grid minimizing the group's
    squared error (c = 1: plain absmax RTN)."""
    N, K = w.shape
    g = w.float().reshape(N, K // 128, 128)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    cands = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75] if search else [1.0]
    best_err, best_s = None, None
    for c in cands:
        s = (amax / 7.0 * c).to(scale_dtype).float().clamp_min(1e-30)
        qv = torch.clamp(torch.round(g / s), -8, 7)
        err = ((qv * s - g) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_s = torch.where(m, s, best_s)
    qv = torch.clamp(torch.round(g / best_s), -8, 7)
    deq = (qv * best_s).reshape(N, K)
    u = (qv + 8).to(torch.int32).reshape(N, K)
    wf = w.float()
    rel = ((deq - wf).norm() / wf.norm().clamp_min(1e-12)).item()
    # plain absmax RTN for comparison
    s0 = (amax / 7.0).to(scale_dtype).float()
    d0 = (torch.clamp(torch.round(g / s0), -8, 7) * s0).reshape(N, K)
    rel0 = ((d0 - wf).norm() / wf.norm().clamp_min(1e-12)).item()
    return pack_rows(u), best_s.reshape(N, K // 128).to(scale_dtype), {"rel_err": rel, "rel_err_absmax": rel0}


# ---------------------------------------------------------------- per-unit conversion
QE_W8Q = os.environ.get("QE_W8Q", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "qe_w8q"))


def int8_engine(w):
    """w [N, K] bf16 -> (int8 [N, K], bf16 scales [N, K/128]) computed by the engine's own quantize_w8 kernel
    (build/qe_w8q, GPU): the values load_w8 would produce at load, bit for bit"""
    import subprocess, tempfile
    N, K = w.shape
    with tempfile.TemporaryDirectory() as td:
        fi, fq, fs = (os.path.join(td, x) for x in ("w.bf16", "q.i8", "s.bf16"))
        w.contiguous().view(torch.int16).numpy().tofile(fi)
        subprocess.run([QE_W8Q, fi, fq, fs, str(N), str(K)], check=True)
        import numpy as np
        q = torch.from_numpy(np.fromfile(fq, dtype=np.int8).reshape(N, K).copy())
        sc = torch.from_numpy(np.fromfile(fs, dtype=np.int16).reshape(N, K // 128).copy()).view(torch.bfloat16)
    return q, sc


def load_gptq(d, fn):
    """precomputed calibrated tensors (tools/qfn_quant/qfn_gptq.py) or {}"""
    if not d or not os.path.exists(os.path.join(d, fn)):
        return {}
    Q = qst.Source(os.path.join(d, fn))
    out = {k: to_torch(Q.get(k), Q.dtype(k)) for k in sorted(Q.where)}  # sorted, as safe_open().keys() lists them
    Q.close()
    return out


def conv_layer(args):
    L, src_dir, dst_dir, nverify, dense_dir, exp_dir, keep16, int8 = args
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("QE_CONV_THREADS", "6")))
    S = Src(src_dir)
    pre = f"{P}layers.{L}."
    out, stats = {}, {}
    dense = load_gptq(dense_dir, f"dense_L{L:02d}.safetensors")
    # classes kept in BF16 (the engine stores them as INT8 g128 at load): drop their calibrated INT4 tensors
    keep = {c if "." in c else "linear_attn." + c for c in keep16} | {"linear_attn." + c for c in int8}
    dense = {k: v for k, v in dense.items() if k[len(pre):].rsplit(".", 1)[0] not in keep}
    expg = load_gptq(exp_dir, f"experts_L{L:02d}.safetensors")
    ln = os.path.join(dst_dir, f"experts-{L:02d}.safetensors")
    if os.path.lexists(ln):  # a link of an earlier run would duplicate the expert tensors of this layer file
        os.remove(ln)
    if expg:
        want = {"gate_up_proj.weight_packed": ((NE, 2 * I, H // 8), torch.int32), "gate_up_proj.weight_scale": ((NE, 2 * I, H // 128), torch.float16),
                "down_proj.weight_packed": ((NE, H, I // 8), torch.int32), "down_proj.weight_scale": ((NE, H, I // 128), torch.float16)}
        assert sorted(expg) == sorted(pre + "mlp.experts." + k for k in want), sorted(expg)
        for k, (shp, dt) in want.items():
            t = expg[pre + "mlp.experts." + k]
            assert tuple(t.shape) == shp and t.dtype == dt, (k, t.shape, t.dtype)
        # the experts file is linked into the checkpoint as is (relative link: the engine opens every .safetensors of
        # the directory; names are unique), not copied into the layer file
        os.symlink(os.path.relpath(os.path.join(exp_dir, f"experts_L{L:02d}.safetensors"), dst_dir), ln)
        stats["experts"] = "linked " + os.path.basename(os.path.normpath(exp_dir))
    # routed experts: lossless repack (unless calibrated GPTQ experts are given)
    gu_q = torch.empty(NE, 2 * I, H // 8, dtype=torch.int32)
    gu_s = torch.empty(NE, 2 * I, H // 128, dtype=torch.float16)
    dn_q = torch.empty(NE, H, I // 8, dtype=torch.int32)
    dn_s = torch.empty(NE, H, I // 128, dtype=torch.float16)
    for e in range(NE if not expg else 0):  # (linked expert files: nothing to repack; a BF16 source has no .qweight)
        b = f"{pre}mlp.experts.{e}."
        for nm, (qd, sd, r0) in (("gate_proj", (gu_q, gu_s, 0)), ("up_proj", (gu_q, gu_s, I)), ("down_proj", (dn_q, dn_s, 0))):
            # the layer's GPTQ v1 reader (Flash-Next adapter): 4-bit sym g128, g_idx k // 128; refuses by name a 16-bit
            # routed expert, asymmetric zero points, act-order, another group size
            try:
                ql = FAM.expert(S.q, L, e, nm)
            except sources.Refused as ex:
                raise SystemExit(str(ex))
            if ql.scale_dtype != "F16":
                raise SystemExit(f"{b}{nm}.scales: {ql.scale_dtype}, the expert repack keeps fp16 scales as they are")
            n = ql.N
            qd[e, r0:r0 + n] = torch.from_numpy(ql.words())  # qweight.T: the same int32 words
            sd[e, r0:r0 + n] = torch.from_numpy(ql.scales)  # scales.T, fp16 as stored
    if not expg:
        out[pre + "mlp.experts.gate_up_proj.weight_packed"] = gu_q
        out[pre + "mlp.experts.gate_up_proj.weight_scale"] = gu_s
        out[pre + "mlp.experts.down_proj.weight_packed"] = dn_q
        out[pre + "mlp.experts.down_proj.weight_scale"] = dn_s
    # bit-exactness check on sample experts (dequantized repack == dequantized original, fp32 exact)
    g = torch.Generator().manual_seed(L)
    ver = []
    for e in (torch.randperm(NE, generator=g)[:nverify].tolist() if not expg else []):
        b = f"{pre}mlp.experts.{e}."
        for nm, qd, sd, r0 in (("gate_proj", gu_q, gu_s, 0), ("up_proj", gu_q, gu_s, I), ("down_proj", dn_q, dn_s, 0)):
            ref = dequant_gptq(S, b + nm)
            n = ref.shape[0]
            mine = dequant_ours(qd[e, r0:r0 + n], sd[e, r0:r0 + n])
            ver.append(bool(torch.equal(ref, mine)))
    stats["experts_verified"] = len(ver) if not expg else 0
    stats["experts_bitexact"] = all(ver) if not expg else None  # the AutoRound repack is not used with linked experts
    # shared expert: RTN (or calibrated GPTQ), fp16 scales (runs in the expert kernel); gate_up stacked like the experts
    sh = {}
    for nm in ("gate_proj", "up_proj", "down_proj"):
        w = S.get(f"{pre}mlp.shared_expert.{nm}.weight")
        q, s, st = rtn_int4(w, torch.float16)
        sh[nm] = (q, s)
        stats[f"shared_expert.{nm}"] = st
    out[pre + "mlp.shared_expert.gate_up_proj.weight_packed"] = torch.cat([sh["gate_proj"][0], sh["up_proj"][0]])
    out[pre + "mlp.shared_expert.gate_up_proj.weight_scale"] = torch.cat([sh["gate_proj"][1], sh["up_proj"][1]])
    out[pre + "mlp.shared_expert.down_proj.weight_packed"] = sh["down_proj"][0]
    out[pre + "mlp.shared_expert.down_proj.weight_scale"] = sh["down_proj"][1]
    for k, v in dense.items():  # calibrated GDN / shared expert / PLE replace the RTN tensors of the same names
        base = k[len(pre):].rsplit(".", 1)[0]
        if k in out:  # shared expert: same shape / dtype as the RTN tensors
            assert out[k].shape == v.shape and out[k].dtype == v.dtype, (k, out[k].shape, v.shape, out[k].dtype, v.dtype)
        else:  # GDN / PLE: shape from the BF16 source, bf16 scales, int32 packs
            assert base in RTN_BF16, k
            if pre + base + ".weight" in S.where:
                N, K = S.get(pre + base + ".weight").shape
            else:  # W4A16 source: auto_gptq qweight [K/8, N]
                qw = S.get(pre + base + ".qweight")
                N, K = qw.shape[1], qw.shape[0] * 8
            if k.endswith(".weight_packed"):
                assert tuple(v.shape) == (N, K // 8) and v.dtype == torch.int32, (k, v.shape, v.dtype)
            else:
                assert tuple(v.shape) == (N, K // 128) and v.dtype == torch.bfloat16, (k, v.shape, v.dtype)
        out[k] = v
    if dense:
        stats["dense"] = "gptq: " + ",".join(sorted({k.split(pre)[-1].rsplit(".", 1)[0] for k in dense}))
    # everything else of the layer
    for k in S.keys(pre):
        rest = k[len(pre):]
        if rest.startswith("mlp.experts.") or rest.startswith("mlp.shared_expert.") or "ngram_embedding" in rest \
                or "ngram_q8" in rest:  # an INT8 n-gram table in the source dir is not copied (51.8 GB)
            continue
        base = rest[:-len(".weight")] if rest.endswith(".weight") else None
        w = None
        if base is None and rest.endswith(".qweight") and rest[:-len(".qweight")] in GPTQ_DENSE:
            # W4A16 exports (ukisai etc.): some dense projections arrive already INT4 (auto_gptq .qweight). Dequantise
            # to BF16 and take the same path as a BF16 source (INT8 g128 via the engine kernel, or BF16 kept).
            base = rest[:-len(".qweight")]
            if gptq_bits(S, pre + base) == 8:
                # INT8 source (e.g. AutoRound W4A16 with W8A16 GDN / QSA projections): dequantise and keep BF16, which
                # the engine quantizes to INT8 g128 at load, so the source's 8-bit precision survives (an INT4 repack
                # or RTN here would throw it away)
                out[pre + base + ".weight"] = dequant_gptq8(S, pre + base).to(torch.bfloat16).contiguous()
                stats[base] = "int8 source: bf16 (INT8 at load)"
                continue
            check_gidx(S, pre + base, *gptq_group(S, pre + base))
            k = pre + base + ".weight"
            if base in RTN_BF16 and base not in keep:
                if pre + base + ".weight_packed" in dense:
                    continue  # calibrated GPTQ tensors replace it
                rp = repack_gptq_sym(S, pre + base)
                if rp is not None:  # sym g128: the source INT4 grid as is (only the scales round to bf16)
                    out[pre + base + ".weight_packed"], out[pre + base + ".weight_scale"] = rp
                    stats[base] = "int4 repack of the source grid (bf16 scales)"
                    continue
                print(f"warning: {pre}{base}: source INT4 is not sym g128, RTN-requantising the dequantised weights "
                      "(a second rounding); --int8 in_proj_qkv,in_proj_z,out_proj avoids it", flush=True)
            w = dequant_gptq(S, pre + base).to(torch.bfloat16)
        elif base is None and (rest.endswith(".qzeros") or rest.endswith(".scales") or rest.endswith(".g_idx")) \
                and rest.rsplit(".", 1)[0] in GPTQ_DENSE:
            continue  # consumed with the .qweight above
        if base is None:  # A_log, dt_bias, norms, ...
            out[k] = S.get(k).contiguous()
            continue
        if w is None:
            w = S.get(k)
        if base in keep and base.split(".")[-1] in int8:  # stored INT8 g128: the values the engine computes at load
            q, sc = int8_engine(w)
            out[pre + base + ".weight"] = q
            out[pre + base + ".weight_scale"] = sc
            stats[base] = "int8 g128 (engine quantize_w8)"
            continue
        if base in keep:
            out[k] = w.contiguous()
            stats[base] = "bf16 (INT8 at load)"
            continue
        if base in RTN_BF16 and pre + base + ".weight_packed" in dense:
            continue
        if base in RTN_BF16:
            q, s, st = rtn_int4(w, torch.bfloat16)
            out[pre + base + ".weight_packed"] = q
            out[pre + base + ".weight_scale"] = s
            stats[base] = st
        else:
            out[k] = w.contiguous()
    fn = f"layer-{L:02d}.safetensors"
    assert_no_gptq(out, fn)
    save_file(out, os.path.join(dst_dir, fn))
    return L, fn, list(out.keys()), stats, time.time() - t0


def conv_mtp_bf16(args):
    src_dir, dst_dir = args
    t0 = time.time()
    S = Src(src_dir)
    pre = "mtp.layers.0."
    out, stats = {}, {"mtp": "bf16 passthrough"}
    for k in S.keys("mtp."):
        if k.startswith(pre + "mlp.experts.") and k.endswith((".qweight", ".qzeros", ".scales", ".g_idx")):
            continue  # quantized MTP experts go to mtp-int4.safetensors (conv_mtp); the engine reads them only there
        if k.endswith(".qweight"):  # other quantized MTP tensors: the engine reads q/k/v/o and fc_* here as BF16
            base = k[:-len(".qweight")]
            if base[len(pre):] in QSA_PROJS or base in ("mtp.fc_embedding", "mtp.fc_hidden"):
                check_gidx(S, base, *gptq_group(S, base))
                out[base + ".weight"] = dequant_gptq(S, base).to(torch.bfloat16)
                stats[base] = "dequantized to bf16 (INT8 at load)"
                continue
            raise SystemExit(f"mtp.safetensors: quantized {base} is not handled by this converter")
        if k.endswith((".qzeros", ".scales", ".g_idx")):
            continue  # consumed with the .qweight above
        if k == pre + "mlp.experts.gate_up_proj":     # fuse -> per-expert (QEngine reads per-expert)
            gu = S.get(k)
            assert tuple(gu.shape) == (NE, 2 * I, H), (k, tuple(gu.shape), "expected [NE, 2I, H]")
            for e in range(NE):
                out[f"{pre}mlp.experts.{e}.gate_proj.weight"] = gu[e, :I].contiguous()
                out[f"{pre}mlp.experts.{e}.up_proj.weight"] = gu[e, I:].contiguous()
        elif k == pre + "mlp.experts.down_proj":
            dn = S.get(k)
            assert tuple(dn.shape) == (NE, H, I), (k, tuple(dn.shape), "expected [NE, H, I]")
            for e in range(NE):
                out[f"{pre}mlp.experts.{e}.down_proj.weight"] = dn[e].contiguous()
        else:
            out[k] = S.get(k).contiguous()
    assert_no_gptq(out, "mtp.safetensors")
    save_file(out, os.path.join(dst_dir, "mtp.safetensors"))
    return "mtp.safetensors", list(out.keys()), stats, time.time() - t0


def conv_mtp(args):
    src_dir, dst_dir, nverify = args
    t0 = time.time()
    torch.set_num_threads(16)
    S = Src(src_dir)
    out, stats = {}, {}
    pre = "mtp.layers.0."
    gu_q = torch.empty(NE, 2 * I, H // 8, dtype=torch.int32)
    gu_s = torch.empty(NE, 2 * I, H // 128, dtype=torch.float16)
    dn_q = torch.empty(NE, H, I // 8, dtype=torch.int32)
    dn_s = torch.empty(NE, H, I // 128, dtype=torch.float16)
    errs = {"gate_proj": [], "up_proj": [], "down_proj": []}
    errs0 = {"gate_proj": [], "up_proj": [], "down_proj": []}
    qexp = pre + "mlp.experts.0.gate_proj.qweight" in S.where
    fused = pre + "mlp.experts.gate_up_proj" in S.where
    if qexp:  # W4A16 exports that quantized the MTP experts (auto_gptq v1): the source grid as is, like the trunk
        for e in range(NE):
            b = f"{pre}mlp.experts.{e}."
            for nm, qd, sd, r0 in (("gate_proj", gu_q, gu_s, 0), ("up_proj", gu_q, gu_s, I), ("down_proj", dn_q, dn_s, 0)):
                try:
                    ql = sources.read_gptq_v1(S.q, b + nm, 4)
                except sources.Refused as ex:
                    raise SystemExit(str(ex))
                if ql.scale_dtype != "F16":
                    raise SystemExit(f"{b}{nm}.scales: {ql.scale_dtype}, the expert kernels read fp16 scales")
                qd[e, r0:r0 + ql.N] = torch.from_numpy(ql.words())
                sd[e, r0:r0 + ql.N] = torch.from_numpy(ql.scales)
        ver = []
        for e in torch.randperm(NE, generator=torch.Generator().manual_seed(999))[:nverify].tolist():
            b = f"{pre}mlp.experts.{e}."
            for nm, qd, sd, r0 in (("gate_proj", gu_q, gu_s, 0), ("up_proj", gu_q, gu_s, I), ("down_proj", dn_q, dn_s, 0)):
                ref = dequant_gptq(S, b + nm)
                ver.append(bool(torch.equal(ref, dequant_ours(qd[e, r0:r0 + ref.shape[0]], sd[e, r0:r0 + ref.shape[0]]))))
        stats["mtp.experts_source"] = "auto_gptq v1 lossless repack"
        stats["mtp.experts_verified"], stats["mtp.experts_bitexact"] = len(ver), all(ver)
    elif fused:   # fused MTP experts (W4A16 exports): [NE,2I,H] / [NE,H,I] bf16, RTN per expert on slices
        gu, dn = S.get(pre + "mlp.experts.gate_up_proj"), S.get(pre + "mlp.experts.down_proj")
        assert tuple(gu.shape) == (NE, 2 * I, H) and tuple(dn.shape) == (NE, H, I), \
            ("fused MTP experts: expected gate_up_proj [NE, 2I, H] and down_proj [NE, H, I]", tuple(gu.shape), tuple(dn.shape))
        part = {"gate_proj": lambda e: gu[e, :I], "up_proj": lambda e: gu[e, I:], "down_proj": lambda e: dn[e]}
        stats["mtp.experts_source"] = "fused gate_up_proj / down_proj"
    for e in range(NE if not qexp else 0):
        b = f"{pre}mlp.experts.{e}."
        for nm, qd, sd, r0 in (("gate_proj", gu_q, gu_s, 0), ("up_proj", gu_q, gu_s, I), ("down_proj", dn_q, dn_s, 0)):
            q, s, st = rtn_int4(part[nm](e) if fused else S.get(b + nm + ".weight"), torch.float16)
            qd[e, r0:r0 + q.shape[0]] = q
            sd[e, r0:r0 + q.shape[0]] = s
            errs[nm].append(st["rel_err"])
            errs0[nm].append(st["rel_err_absmax"])
    for nm in errs if not qexp else ():
        v = torch.tensor(errs[nm]); v0 = torch.tensor(errs0[nm])
        stats[f"mtp.experts.{nm}"] = {"rel_err_mean": v.mean().item(), "rel_err_max": v.max().item(),
                                      "rel_err_absmax_mean": v0.mean().item()}
    out[pre + "mlp.experts.gate_up_proj.weight_packed"] = gu_q
    out[pre + "mlp.experts.gate_up_proj.weight_scale"] = gu_s
    out[pre + "mlp.experts.down_proj.weight_packed"] = dn_q
    out[pre + "mlp.experts.down_proj.weight_scale"] = dn_s
    sh = {}
    if f"{pre}mlp.shared_expert.gate_proj.qweight" in S.where:
        raise SystemExit(f"{pre}mlp.shared_expert: quantized in the source, not handled by this converter")
    for nm in ("gate_proj", "up_proj", "down_proj"):
        q, s, st = rtn_int4(S.get(f"{pre}mlp.shared_expert.{nm}.weight"), torch.float16)
        sh[nm] = (q, s)
        stats[f"mtp.shared_expert.{nm}"] = st
    out[pre + "mlp.shared_expert.gate_up_proj.weight_packed"] = torch.cat([sh["gate_proj"][0], sh["up_proj"][0]])
    out[pre + "mlp.shared_expert.gate_up_proj.weight_scale"] = torch.cat([sh["gate_proj"][1], sh["up_proj"][1]])
    out[pre + "mlp.shared_expert.down_proj.weight_packed"] = sh["down_proj"][0]
    out[pre + "mlp.shared_expert.down_proj.weight_scale"] = sh["down_proj"][1]
    rtn = QSA_PROJS
    for k in S.keys("mtp."):
        if ".mlp.experts." in k or ".mlp.shared_expert." in k:
            continue
        if k.endswith(".qweight"):  # quantized q/k/v/o / fc_*: the source grid as is (sym g128), never RTN on top
            base = k[:-len(".qweight")]
            if base[len(pre):] in rtn or base in ("mtp.fc_embedding", "mtp.fc_hidden"):
                check_gidx(S, base, *gptq_group(S, base))
                rp = repack_gptq_sym(S, base)
                if rp is None:
                    raise SystemExit(f"{base}: source INT4 is not sym g128, not handled by this converter")
                out[base + ".weight_packed"], out[base + ".weight_scale"] = rp
                stats[base] = "int4 repack of the source grid (bf16 scales)"
                continue
            raise SystemExit(f"mtp-int4.safetensors: quantized {base} is not handled by this converter")
        if k.endswith((".qzeros", ".scales", ".g_idx")):
            continue  # consumed with the .qweight above
        nm = k[len(pre):-len(".weight")] if k.startswith(pre) and k.endswith(".weight") else None
        top = k[len("mtp."):-len(".weight")] if k.endswith(".weight") else None
        if nm in rtn or top in ("fc_embedding", "fc_hidden"):
            base = k[:-len(".weight")]
            q, s, st = rtn_int4(S.get(k), torch.bfloat16)
            out[base + ".weight_packed"] = q
            out[base + ".weight_scale"] = s
            stats[base] = st
        else:
            out[k] = S.get(k).contiguous()
    assert_no_gptq(out, "mtp-int4.safetensors")
    save_file(out, os.path.join(dst_dir, "mtp-int4.safetensors"))
    return "mtp-int4.safetensors", list(out.keys()), stats, time.time() - t0


def conv_base(args):
    src_dir, dst_dir = args
    t0 = time.time()
    S = Src(src_dir)
    out = {}
    for k in S.where:
        if k.startswith(P + "layers.") or k.startswith("mtp."):
            continue
        out[k] = S.get(k).contiguous()
    assert_no_gptq(out, "base.safetensors")
    save_file(out, os.path.join(dst_dir, "base.safetensors"))
    return "base.safetensors", list(out.keys()), time.time() - t0


def qengine_config(cfg, a, keep16, int8):
    """the source config.json with AutoRound's quantization_config replaced by a description of these files.
    quant_method "qengine": descriptive only (no loader should claim it; QEngine itself reads the formats from the
    tensors), every quantised tensor class with its storage, scale dtype and layout"""
    cfg.pop("quantization_config", None)
    old_id = None
    try:
        old_id = json.load(open(os.path.join(a.dst, "config.json"))).get("qengine_checkpoint")
    except Exception:
        pass
    if a.checkpoint_id:  # identity for steering-vector sidecars (compatibility.model; src/steer.h)
        cfg["qengine_checkpoint"] = a.checkpoint_id
    elif old_id:
        cfg["qengine_checkpoint"] = old_id
        print(f"keeping qengine_checkpoint {old_id} of the existing config.json (--checkpoint-id sets another)")
    cfg["qengine_quant_calibrated"] = {"dense_gptq": bool(a.dense_gptq), "experts_gptq": bool(a.experts_gptq),
                                       "bf16_int8_at_load": a.keep_bf16}
    gdn = [c for c in ("in_proj_qkv", "in_proj_z", "out_proj")]
    dense4 = [c for c in ("linear_attn." + g for g in gdn) if c.split(".")[-1] not in keep16 + int8]
    ple4 = [c for c in PLE_PROJS if c not in keep16]
    cfg["qengine_quant"] = {
        "experts": ("linked per-layer files from " + os.path.basename(os.path.normpath(a.experts_gptq))) if a.experts_gptq
                   else "Intel AutoRound INT4, lossless repack" if FAM.name == "qwen38-flash-next"
                   else "AutoRound / GPTQ v1 INT4, lossless repack",
        ("dense_gptq_int4" if a.dense_gptq else "dense_rtn_int4"): dense4 + ple4 + ["mlp.shared_expert"],
        "int8_g128": ["linear_attn." + c for c in int8],
        "bf16_in_files_int8_at_load": [c if "." in c else "linear_attn." + c for c in keep16] +
                                      ["self_attn.q/k/v/o_proj", "lm_head", "mlp.gate (router)", "hyper_connection mix matrices",
                                       "mtp self_attn / fc (BF16 copies in mtp.safetensors)"],
        "bf16": "embed_tokens, norms, gates, linear_attn in_proj_a/b / conv1d / A_log / dt_bias, indexer, vision",
        "ngram_table": f"ngram_int8.safetensors: per row {FAM.PLE_DIM} x int8 then an fp16 scale (x = q * scale)",
    }
    if "mtp.layers.0.mlp.experts.0.gate_proj.qweight" in Src(a.src).where:
        cfg["qengine_quant"]["mtp_experts"] = "AutoRound / GPTQ v1 INT4, lossless repack (mtp-int4.safetensors)"
    g = lambda bits, sdt: {"num_bits": bits, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128,
                           "dynamic": False, "scale_dtype": sdt}
    groups = {
        "int4_experts": {"targets": ["re:model\\.language_model\\.layers\\.\\d+\\.mlp\\.experts\\.(gate_up|down)_proj$"],
                         "weights": g(4, "float16"),
                         "layout": f"{FAM.NE} experts stacked per layer: int32 [{FAM.NE}, N, K/8] (u = q + 8, LSB first) + "
                                   f"fp16 scales [{FAM.NE}, N, K/128]; gate_up = gate rows then up rows"},
        "int4_shared_expert": {"targets": ["re:.*\\.mlp\\.shared_expert\\.(gate_up|down)_proj$"], "weights": g(4, "float16"),
                               "layout": "int32 [N, K/8] + fp16 scales [N, K/128]; gate_up = gate rows then up rows "
                                         "(trunk and MTP block)"},
        "int4_dense": {"targets": ["re:model\\.language_model\\.layers\\.\\d+\\.(" + "|".join(c.replace(".", "\\.") for c in dense4 + ple4) + ")$"],
                       "weights": g(4, "bfloat16"), "layout": "int32 [N, K/8] (u = q + 8, LSB first) + bf16 scales [N, K/128]"},
        "int4_mtp": {"targets": ["re:mtp\\.(layers\\.0\\.self_attn\\.(q|k|v|o)_proj|fc_embedding|fc_hidden)$"], "weights": g(4, "bfloat16"),
                     "layout": "mtp-int4.safetensors, int32 [N, K/8] + bf16 scales [N, K/128] (QEngine runs the BF16 copies "
                               "of these from mtp.safetensors as INT8)"},
        "int8_ngram": {"targets": ["re:.*\\.ple_embedding\\.ngram_q8\\.shard_\\d+$"],
                       "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False,
                                   "scale_dtype": "float16"},
                       "layout": f"uint8 rows of {FAM.PLE_DIM + 2} bytes: {FAM.PLE_DIM} x int8 then the row's fp16 scale"},
    }
    if int8:
        groups["int8_gdn"] = {"targets": ["re:.*\\.linear_attn\\.(" + "|".join(int8) + ")$"], "weights": g(8, "bfloat16"),
                              "layout": "int8 [N, K] (levels -127..127) + bf16 scales [N, K/128]"}
    cfg["quantization_config"] = {
        "quant_method": "qengine",
        "note": "descriptive only: these files are for QEngine (github.com/bpx03/QEngine), which reads the formats from the "
                "tensors; group naming follows compressed-tensors where it fits",
        "config_groups": groups,
        "ignore": ["lm_head", "re:.*\\.self_attn\\.(q|k|v|o)_proj$", "re:.*hyper_connection.*", "re:.*\\.mlp\\.gate$",
                   "re:.*embed_tokens$"],
    }
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__[__doc__.index("Environment:"):],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--layers", default="")
    ap.add_argument("--verify", type=int, default=4, help="sample experts per layer checked bit-exact")
    ap.add_argument("--skip-mtp", action="store_true")
    ap.add_argument("--mtp-int4", action="store_true", help="also write mtp-int4.safetensors: RTN INT4 MTP experts/shared (fp16 "
                    "scales, stacked like the trunk) + attention/fc (default: only the BF16 passthrough mtp.safetensors)")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--dense-gptq", default="", help="dir of dense_L<l>.safetensors (tools/qfn_quant/qfn_gptq.py dense): "
                    "calibrated GPTQ INT4 GDN in/out, shared expert, PLE k/v instead of RTN")
    ap.add_argument("--keep-bf16", default="", help="comma list of dense tensors kept BF16 (engine: INT8 g128 at load), "
                    "e.g. out_proj or in_proj_qkv,in_proj_z,out_proj (the engine takes in_proj_qkv and in_proj_z together); "
                    "Qwen4-35B also ple.key_proj,ple.value_proj (together)")
    ap.add_argument("--int8", default="", help="comma list of GDN projections stored as INT8 g128 (int8 .weight + bf16 "
                    ".weight_scale [N, K/128], symmetric, levels -127..127): out_proj and / or in_proj_qkv,in_proj_z; the values "
                    "are computed with the engine's quantize_w8 kernel (build/qe_w8q, needs a GPU), so they equal what the "
                    "engine would compute at load from BF16")
    ap.add_argument("--checkpoint-id", default="", help="config.json qengine_checkpoint: the identity steering-vector "
                    "sidecars name in compatibility.model (e.g. bpx03/Qwen3.8-Flash-Next-QEngine@1.3.4.1)")
    ap.add_argument("--config-only", action="store_true", help="only rewrite DST/config.json (description of the files)")
    ap.add_argument("--index-from", default="", help="checkpoint dir whose index entries for the files not written here "
                    "(base, vision, MTP, n-gram; with --skip-base / --skip-mtp) are merged into this index (server/vision.py "
                    "resolves tensors through it)")
    ap.add_argument("--token-rank", default="", help="token_rank.bin to copy (the MTP draft vocabulary, first 65,536 "
                    "rows of the rank-permuted lm_head); Qwen4-35B default: the Flash-Next checkpoint's (identical "
                    "tokenizer). Without one the engine drafts with the full 248,320-row head ([q35-draftv]: -21 %% speed)")
    ap.add_argument("--experts-gptq", default="", help="dir of experts_L<l>.safetensors (qfn_gptq.py experts): calibrated "
                    "GPTQ INT4 routed experts from the BF16 checkpoint instead of the AutoRound repack")
    a = ap.parse_args()
    keep16 = tuple(c for c in a.keep_bf16.split(",") if c)
    int8 = tuple(c for c in a.int8.split(",") if c)
    ple_ok = set(PLE_PROJS) if FAM.name == "qwen4-35b" else set()  # the Qwen4 engine loads BF16 PLE k / v as INT8
    for lst, nm, extra in ((keep16, "--keep-bf16", ple_ok), (int8, "--int8", set())):
        assert set(lst) <= {"out_proj", "in_proj_qkv", "in_proj_z"} | extra and (("in_proj_qkv" in lst) == ("in_proj_z" in lst)) \
            and (("ple.key_proj" in lst) == ("ple.value_proj" in lst)), \
            f"{nm} {','.join(lst)}: allowed: out_proj, in_proj_qkv + in_proj_z (together)" + \
            (", ple.key_proj + ple.value_proj (together)" if extra else "")
    assert not set(keep16) & set(int8), "a tensor in both --keep-bf16 and --int8"
    os.makedirs(a.dst, exist_ok=True)
    S = Src(a.src)
    ngram_files = sorted({f for k, f in S.where.items() if "ngram_embedding" in k})
    ng_ext = os.environ.get("QE_NGRAM_EXTERNAL") == "1"
    if not ng_ext:  # the engine reads the linked shards as BF16 without a dtype check
        bad = sorted({h[k]["dtype"] for f in ngram_files for h in [header(f)] for k in h
                      if "ngram_embedding.shard_" in k and h[k]["dtype"] != "BF16"})
        if bad:
            raise SystemExit(f"n-gram table in {'/'.join(bad)}, the engine links only BF16 shards: convert it with "
                             "tools/convert_ngram_fp8.py --model SRC --out DST/ngram_int8.safetensors, then rerun with "
                             "QE_NGRAM_EXTERNAL=1")
    dense_q = sorted(k[:-len(".qweight")] for k in S.where if k.startswith(P + "layers.") and k.endswith(".qweight")
                     and k.split(".", 4)[-1][:-len(".qweight")] in GPTQ_DENSE)
    mtp_q = sorted(k[:-len(".qweight")] for k in S.where if k.startswith("mtp.") and k.endswith(".qweight"))
    if dense_q or mtp_q:
        gptq_v1_format(sources.load_qconfig(a.src), dense_q + mtp_q)
    gdn8 = {n.rsplit(".", 1)[-1] for n in dense_q if ".linear_attn." in n and gptq_bits(S, n) == 8}
    if gdn8:  # 8-bit GDN projections in the source: kept BF16 (INT8 at load), recorded like --keep-bf16
        gdn_all = {n.rsplit(".", 1)[-1] for n in dense_q if ".linear_attn." in n}
        mixed = [n for n in dense_q if ".linear_attn." in n and n.rsplit(".", 1)[-1] in gdn8 and gptq_bits(S, n) != 8]
        if gdn8 != gdn_all or mixed:
            raise SystemExit(f"8-bit GDN projections {sorted(gdn8)} but 4-bit {sorted(gdn_all - gdn8) or mixed[:3]}: "
                             "the converter takes INT8 sources for in_proj_qkv, in_proj_z and out_proj together, every layer")
        if set(int8) & gdn8:
            raise SystemExit(f"--int8 {','.join(sorted(set(int8) & gdn8))}: the source is already 8-bit there (kept BF16, "
                             "the engine quantizes INT8 g128 at load)")
        add = tuple(sorted(gdn8 - set(keep16)))
        keep16 = keep16 + add
        a.keep_bf16 = ",".join(keep16)
        print(f"8-bit GDN projections in the source: {','.join(sorted(gdn8))} kept BF16 (INT8 at load)", flush=True)
    if mtp_q and any(".mlp.experts." in k for k in mtp_q) and not (a.skip_mtp or a.mtp_int4 or a.config_only):
        raise SystemExit("the source's MTP experts are quantized (.qweight): pass --mtp-int4 (the engine reads them from "
                         "mtp-int4.safetensors) or --skip-mtp")
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(FAM.LAYERS))
    rep_path = os.path.join(a.dst, "convert_report.json")
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {"layers": {}}
    wmap = {}
    idx_path = os.path.join(a.dst, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
    NG_PRE = "model.language_model.layers.1.ple.ple_embedding."
    if ng_ext:
        # n-gram provided as ngram_int8.safetensors (built by tools/convert_ngram_fp8.py):
        # index it here; do NOT symlink the source shards the FP8 table lives in.
        ng = os.path.join(a.dst, "ngram_int8.safetensors")
        if not os.path.exists(ng):
            raise SystemExit(f"QE_NGRAM_EXTERNAL=1: {ng} missing (tools/convert_ngram_fp8.py --out {ng})")
        h = header(ng)
        bad = [i for i in range(128) if h.get(f"{NG_PRE}ngram_q8.shard_{i}", {}).get("shape") != [FAM.NGRAM_ROWS, FAM.PLE_DIM + 2]
               or h[f"{NG_PRE}ngram_q8.shard_{i}"]["dtype"] != "U8"]
        if bad:
            raise SystemExit(f"{ng}: expected 128 tensors {NG_PRE}ngram_q8.shard_<i> U8 [{FAM.NGRAM_ROWS}, {FAM.PLE_DIM + 2}]; wrong / missing "
                             f"shards {bad[:8]}")
        for k in [k for k in wmap if "ngram_embedding" in k]:  # a rerun into a DST of a linked-shard conversion
            f = os.path.join(a.dst, wmap.pop(k))
            if os.path.islink(f):
                os.remove(f)
        for i in range(128):
            wmap[f"{NG_PRE}ngram_q8.shard_{i}"] = "ngram_int8.safetensors"
    else:
        for f in ngram_files:  # n-gram table: symlink
            dst = os.path.join(a.dst, os.path.basename(f))
            if not os.path.exists(dst):
                os.symlink(f, dst)
            for k in header(f):
                wmap[k] = os.path.basename(f)
    for fn in ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
               "tokenizer_config.json", "preprocessor_config.json", "processor_config.json"):
        if os.path.exists(os.path.join(a.src, fn)):
            shutil.copy(os.path.join(a.src, fn), os.path.join(a.dst, fn))
        elif os.path.exists(os.path.join(a.src, "tokenizer-compat", fn)):  # [qwen4-35b] HF tokenizer files live there
            shutil.copy(os.path.join(a.src, "tokenizer-compat", fn), os.path.join(a.dst, fn))
    # the AutoRound repo ships the 27B tokenizer.json (pre-tokenizer \p{L}+ instead of Flash-Next's [\p{L}\p{M}]+):
    # use the official one when it is in the HF cache
    off = os.path.expanduser("~/.cache/qengine/hf/Qwen3.8-Flash-Next/tokenizer.json")
    if os.path.exists(off) and FAM.name == "qwen38-flash-next":
        shutil.copy(os.path.join(a.src, "tokenizer.json"), os.path.join(a.dst, "tokenizer.autoround.json"))
        shutil.copy(off, os.path.join(a.dst, "tokenizer.json"))
    tr = a.token_rank or (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "flash-next", "token_rank.bin") if FAM.name == "qwen4-35b" else "")
    if tr and os.path.exists(tr) and not os.path.exists(os.path.join(a.dst, "token_rank.bin")):
        shutil.copy(tr, os.path.join(a.dst, "token_rank.bin"))
    cfg = qengine_config(json.load(open(os.path.join(a.src, "config.json"))), a, keep16, int8)
    if a.config_only:
        json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=1)
        print("config.json rewritten")
        return
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=1)

    t0 = time.time()
    # [q35-rev-l4] fork: the workers inherit FAM (a spawn / forkserver start would re-import with the Flash-Next default)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        futs = [ex.submit(conv_layer, (L, a.src, a.dst, a.verify, a.dense_gptq, a.experts_gptq, keep16, int8)) for L in layers]
        fb = None if a.skip_base else ex.submit(conv_base, (a.src, a.dst))
        fm = None if a.skip_mtp else (ex.submit(conv_mtp, (a.src, a.dst, a.verify)) if a.mtp_int4
                                       else ex.submit(conv_mtp_bf16, (a.src, a.dst)))
        fm2 = ex.submit(conv_mtp_bf16, (a.src, a.dst)) if (a.mtp_int4 and not a.skip_mtp) else None
        for fu in futs:
            L, fn, keys, st, dt = fu.result()
            for k in keys:
                wmap[k] = fn
            if st.get("experts", "").startswith("gptq"):
                for k in ("gate_up_proj.weight_packed", "gate_up_proj.weight_scale", "down_proj.weight_packed", "down_proj.weight_scale"):
                    wmap[f"{P}layers.{L}.mlp.experts.{k}"] = f"experts-{L:02d}.safetensors"
            report["layers"][str(L)] = st
            print(f"layer {L:2d} {dt:6.1f}s bitexact={st['experts_bitexact']} ({st['experts_verified']} matrices) {st.get('experts', '')} {st.get('dense', '')}", flush=True)
        if fb:
            fn, keys, dt = fb.result()
            for k in keys:
                wmap[k] = fn
            print(f"base {dt:.1f}s", flush=True)
        if fm:
            fn, keys, st, dt = fm.result()
            for k in keys:
                wmap[k] = fn
            report["mtp"] = st
            print(f"mtp {dt:.1f}s", flush=True)
        if fm2:
            fn, keys, _, dt = fm2.result()
            for k in keys:
                wmap.setdefault(k, fn)
    if a.index_from:
        for k, f in json.load(open(os.path.join(a.index_from, "model.safetensors.index.json")))["weight_map"].items():
            if k not in wmap and not f.startswith("layer-"):
                wmap[k] = f
    json.dump({"metadata": {}, "weight_map": wmap}, open(idx_path, "w"), indent=1)
    json.dump(report, open(rep_path, "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
