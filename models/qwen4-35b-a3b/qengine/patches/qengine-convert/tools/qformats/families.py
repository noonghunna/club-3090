# ruff: noqa: E741  -- club-3090: QEngine's own code, vendored unchanged (../README.md); this line is the only addition
"""Family adapters: per model family the tensor-name map, the modules the engine runs quantized, the 16-bit rule, the
config checks and the tuned extras, plus the import pipeline that joins readers and writers.

Rules (user decisions 2026-11-29, issue #35):
* A module the engine runs in INT4 / INT8 that the source left in 16 bits is refused by name; nothing is
  RTN-quantized behind the user's back. (tools/convert_flash_next.py keeps its own documented, logged recipe for the
  Flash-Next dense classes; its adapter only refuses 16-bit routed experts, which have no other route.)
* A module the source quantized but the engine reads in 16 bits (lm_head, embeddings, MTP, vision, in_proj_a/b ...)
  is dequantized and rounded once to bf16; every such module is listed in qengine_import.json with the largest change.
* Tuned extras (fine-tuned MTP head, token_rank.bin, the DFlash2 drafter, the LSA map) are picked by shape
  compatibility with the imported checkpoint, never by the model card's base_model; each choice is logged.
"""
import hashlib
import json
import math
import os
import shutil
import time

import numpy as np

from .sources import (Refused, Resolver, exact_check, foreign, load_qconfig, method_of, quantized_modules, read)
from .st import ESIZE, NP, FormatError, Source, Writer, bf16_to_f32, f32_to_bf16, read_header, to_f32
from .targets import convert_scales, dequant_bf16, verify_linear, write_linear

# tensors the engine reads as F32 when they are F32 (model.cpp load_f32 / scalar): kept as stored, not rounded
F32_OK = (".A_log", ".dt_bias", ".k_scale", ".v_scale")
# the files an import writes (removed first with --force; a non-empty --out is refused otherwise)
OUT_FILES = ("model.safetensors", "model_mtp.safetensors", "model_mtp_ft.safetensors", "token_rank.bin", "config.json",
             "qengine_import.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "chat_template.jinja", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
             "vocab.json", "merges.txt")
# the DFlash2 drafter the 27B engine runs (src/dflash.cpp kTapLayers, kDflHid)
DFLASH_TAPS, DFLASH_HIDDEN = [5, 19, 33, 47, 61], 5120


def _json(path):
    with open(path) as f:
        return json.load(f)


QUANT_ART = (".qweight", ".qzeros", ".scales", ".g_idx", ".weight_packed", ".weight_scale", ".weight_shape",
             ".weight_zero_point", ".weight_g_idx")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- Qwen3.8-27B (dense, src/model.cpp)
class Qwen38_27B:
    name = "qwen38-27b"
    LM = "model.language_model."
    # the layer projections the engine runs INT4 (or INT8 for an INT8 checkpoint), per layer kind
    ATTN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    GDN = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
    MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    QUANT = ATTN + GDN + MLP
    # source name prefixes -> engine names (text-only exports name the trunk model.layers / model.embed_tokens)
    PREFIX = (("model.layers.", "model.language_model.layers."),
              ("model.embed_tokens.", "model.language_model.embed_tokens."),
              ("model.norm.", "model.language_model.norm."))

    def to_engine(self, n):
        for a, b in self.PREFIX:
            if n.startswith(a):
                return b + n[len(a):]
        return n

    def check_config(self, cfg):
        """the checks of the engine's Config::load (src/config.cpp), up front; returns the text config"""
        t = cfg.get("text_config") or cfg
        mt = str(t.get("model_type") or cfg.get("model_type") or "")
        if "moe" in mt or t.get("num_experts"):
            raise Refused(f"model_type {mt!r} with experts: a MoE checkpoint is not a 27B-family dense model "
                          "(Flash-Next: tools/convert_flash_next.py)")
        need = {"hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "linear_num_key_heads", "linear_num_value_heads",
                "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "layer_types"}
        miss = sorted(need - set(t))
        if miss:
            raise Refused(f"config.json: {', '.join(miss)} missing (not a Qwen3.8 hybrid dense config)")
        rp = t.get("rope_parameters")
        if not isinstance(rp, dict) or "rope_theta" not in rp or "partial_rotary_factor" not in rp:
            raise Refused("config.json: rope_parameters with rope_theta / partial_rotary_factor missing (an older config "
                          "layout: the engine reads text_config.rope_parameters)")
        for k in ("rms_norm_eps", "eos_token_id"):
            if k not in t:
                raise Refused(f"config.json: {k} missing in text_config")
        if type(t["eos_token_id"]) is not int:
            raise Refused(f"config.json: eos_token_id {t['eos_token_id']!r}: the engine reads one integer there "
                          "(more stop ids go in generation_config.json)")
        rot = round(t["head_dim"] * float(rp.get("partial_rotary_factor", 0)))
        bad = []
        if t["head_dim"] != 256 or rot != 64:
            bad.append("head_dim 256 / rotary 64")
        if t["linear_key_head_dim"] != 128 or t["linear_value_head_dim"] != 128:
            bad.append("linear head dims 128")
        if t["linear_conv_kernel_dim"] != 4:
            bad.append("conv kernel 4")
        if t["hidden_size"] % 128 or t["intermediate_size"] % 128 or t["vocab_size"] % 128:
            bad.append("dims % 128")
        if t["num_attention_heads"] % t["num_key_value_heads"] or t["linear_num_value_heads"] % t["linear_num_key_heads"]:
            bad.append("head grouping")
        if not t.get("attn_output_gate"):
            bad.append("attn_output_gate")
        if len(t["layer_types"]) != t["num_hidden_layers"]:
            bad.append("layer_types")
        if bad:
            raise Refused(f"config.json: unsupported by the 27B engine: {', '.join(bad)}")
        return t

    def modules(self, t):
        """engine names of every module the engine runs quantized"""
        out = []
        for i, lt in enumerate(t["layer_types"]):
            p = f"{self.LM}layers.{i}."
            out += [p + m for m in (self.ATTN if lt == "full_attention" else self.GDN) + self.MLP]
        return out

    def full_layers(self, t):
        return [i for i, lt in enumerate(t["layer_types"]) if lt == "full_attention"]


# ---------------------------------------------------------------- Qwen3.8-Flash-Next (MoE, src/flash)
class QwenFlashNext:
    """names and quantized classes of the Flash-Next checkpoint (tools/convert_flash_next.py builds it)"""
    name = "qwen38-flash-next"
    P = "model.language_model."
    NE, H, I = 512, 2560, 640
    # dense projections W4A16 exports may ship as GPTQ .qweight (dequantised or repacked by the converter)
    GPTQ_DENSE = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"}
    # BF16 dense classes the converter RTN-quantizes by its documented recipe (convert_report.json logs the error)
    RTN_BF16 = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                "ple.key_proj", "ple.value_proj")
    EXPERT_MATS = ("gate_proj", "up_proj", "down_proj")

    def expert(self, S, L, e, nm):
        """routed expert e / matrix nm of layer L as QLinear: the engine runs routed experts only in INT4, so a
        16-bit expert in the source is refused by name (no RTN)"""
        b = f"{self.P}layers.{L}.mlp.experts.{e}.{nm}"
        if b + ".qweight" not in S:
            if b + ".weight" in S:
                raise Refused(f"{b}: 16-bit in the source, the Flash-Next engine runs routed experts in INT4 only "
                              "(no RTN of routed experts; give an AutoRound / GPTQ export or --experts-gptq)")
            raise Refused(f"{b}: missing (no .qweight)")
        return read(S, b, "gptq_v1", {"bits": 4})


class Qwen4_35B(QwenFlashNext):
    """[qwen4-35b] Qwen4-35B-A3B (qwen4_moe): the Flash-Next layout with smaller dims; routed experts come only as
    calibrated / bootstrap per-layer files (--experts-gptq), the BF16 source has no INT4 export to repack"""
    name = "qwen4-35b"
    NE, H, I = 256, 2048, 512
    LAYERS, NGRAM_ROWS, PLE_DIM = 40, 1250028, 128


QwenFlashNext.LAYERS, QwenFlashNext.NGRAM_ROWS, QwenFlashNext.PLE_DIM = 48, 2500012, 160

FAMILIES = {"qwen38-27b": Qwen38_27B, "qwen38-flash-next": QwenFlashNext, "qwen4-35b": Qwen4_35B}


def flash_family(src_dir):
    """the Flash-engine family of a source checkpoint by its config.json model_type (qwen4_moe: Qwen4-35B-A3B)"""
    try:
        cfg = _json(os.path.join(src_dir, "config.json"))
    except (OSError, ValueError):
        return QwenFlashNext()
    t = cfg.get("text_config") or cfg
    mt = str(cfg.get("model_type") or t.get("model_type") or "")
    return Qwen4_35B() if mt.startswith("qwen4_moe") else QwenFlashNext()


# ---------------------------------------------------------------- extras by shape
def _st_shapes(path):
    h, _, _ = read_header(path)
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in h.items()}


def pick_extras(out_dir, t, ref_dirs, mtp_shapes, tok_same, dflash=None, copy=True):
    """the tuned extras that fit this checkpoint by shape (module doc); copies the files into out_dir.
    Returns {extra: description} for qengine_import.json"""
    got = {}
    dims = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")
    ref_t = None
    for d in ref_dirs:
        try:
            rc = _json(os.path.join(d, "config.json"))
            ref_t = rc.get("text_config") or rc
            break
        except (OSError, ValueError):
            pass
    same_dims = ref_t is not None and all(ref_t.get(k) == t.get(k) for k in dims)
    if not mtp_shapes:
        # no MTP layer in the source: the reference's stock head fits when the trunk dimensions are the same
        st = next((os.path.join(d, "model_mtp.safetensors") for d in ref_dirs
                   if os.path.exists(os.path.join(d, "model_mtp.safetensors"))), None)
        if st is None:
            got["mtp"] = "the source has no MTP layer and no reference head was found: the engine drafts without MTP"
        elif not same_dims:
            got["mtp"] = f"the source has no MTP layer; {st} not used (trunk dimensions differ from the reference's)"
        else:
            if copy:
                shutil.copyfile(st, os.path.join(out_dir, "model_mtp.safetensors"))
            mtp_shapes = _st_shapes(st)
            got["mtp"] = (f"{'used' if copy else 'fits'}: {st} (the source has no MTP layer; trunk dimensions "
                          f"{', '.join(f'{k} {t[k]}' for k in dims)} = the reference's)")
    # fine-tuned MTP head: same tensor names / shapes as this checkpoint's MTP layer
    ft = next((os.path.join(d, "model_mtp_ft.safetensors") for d in ref_dirs
               if os.path.exists(os.path.join(d, "model_mtp_ft.safetensors"))), None)
    if ft is None:
        got["mtp_ft"] = "none found (the server fetches its own; the engine checks it at load)"
    elif not mtp_shapes:
        got["mtp_ft"] = f"skipped: this checkpoint has no MTP layer to compare {ft} with"
    else:
        s = _st_shapes(ft)
        diff = [k for k in s if k not in mtp_shapes or mtp_shapes[k][1] != s[k][1]]
        if diff:
            got["mtp_ft"] = f"not used: {len(diff)} tensors of {ft} differ in name / shape (e.g. {diff[0]})"
        else:
            if copy:
                shutil.copyfile(ft, os.path.join(out_dir, "model_mtp_ft.safetensors"))
            got["mtp_ft"] = f"{'used' if copy else 'fits'}: {ft} ({len(s)} tensors, shapes = this checkpoint's MTP layer)"
    # draft vocabulary: token ids of this vocabulary (same size; ids in range); a ranking from another tokenizer only
    # costs acceptance, drafting stays lossless
    tr = next((os.path.join(d, "token_rank.bin") for d in ref_dirs if os.path.exists(os.path.join(d, "token_rank.bin"))),
              None)
    if tr is None:
        got["token_rank"] = "none found"
    else:
        ids = np.fromfile(tr, dtype=np.int32) if os.path.getsize(tr) % 4 == 0 else None
        ref_v = ref_t.get("vocab_size") if ref_t else None
        need = min(98304, t["vocab_size"])  # the engine reads min(QE_DRAFT_VOCAB 98,304, vocab) ids (engine.cpp)
        if ids is None or ids.size == 0 or ids.min() < 0 or ids.max() >= t["vocab_size"] \
                or np.unique(ids).size != ids.size:
            got["token_rank"] = f"not used: {tr} is not a list of distinct ids < {t['vocab_size']}"
        elif ids.size < need:
            got["token_rank"] = f"not used: {tr} holds {ids.size} ids, the engine reads {need}"
        elif ref_v is not None and ref_v != t["vocab_size"]:
            got["token_rank"] = f"not used: vocabulary {t['vocab_size']} vs {ref_v} of {tr}"
        else:
            if copy:
                shutil.copyfile(tr, os.path.join(out_dir, "token_rank.bin"))
            got["token_rank"] = (f"{'used' if copy else 'fits'}: {tr} ({ids.size} ids < {t['vocab_size']}"
                                 + ("" if tok_same else "; the tokenizer differs from the reference's: acceptance may "
                                    "drop, output does not change") + ")")
    # DFlash2 drafter (fetched by the server, not copied): its target width / depth / vocabulary must match
    dc = None
    cands = [dflash, os.environ.get("QE_DFLASH")] + [os.path.join(x, "dflash2") for x in [out_dir] + list(ref_dirs)] + \
        [os.path.join(os.path.dirname(os.path.abspath(x)), "Qwen3.8-27B-DFlash2") for x in [out_dir] + list(ref_dirs)] + \
        [os.path.expanduser("~/.cache/qengine/dflash2")]
    for d in cands:
        if d and os.path.isfile(d):
            d = os.path.dirname(d)
        if d and os.path.exists(os.path.join(d, "config.json")):
            dc = d
            break
    if dc is None:
        got["dflash2"] = "no local drafter config to compare (the server fetches the pinned drafter)"
    else:
        c = _json(os.path.join(dc, "config.json"))
        tl = (c.get("dflash_config") or {}).get("target_layer_ids") or []
        # the engine's drafter is fixed (src/dflash.cpp): hidden 5120, taps 5 / 19 / 33 / 47 / 61 of the target
        ok = (c.get("hidden_size") == t["hidden_size"] == DFLASH_HIDDEN and tl == DFLASH_TAPS
              and c.get("num_target_layers") == t["num_hidden_layers"] and max(tl) < t["num_hidden_layers"]
              and c.get("vocab_size") == t["vocab_size"])
        got["dflash2"] = (f"compatible: {dc} (target hidden {c.get('hidden_size')}, {c.get('num_target_layers')} layers, "
                          f"taps {tl}, vocabulary {c.get('vocab_size')})" if ok else
                          f"not compatible: {dc} targets hidden {c.get('hidden_size')} / {c.get('num_target_layers')} "
                          f"layers / vocabulary {c.get('vocab_size')}: run with QE_DRAFTER=mtp")
    # LSA index map: the server's own shape rule (server/lsa_map.py map_for)
    full = tuple(i for i, x in enumerate(t["layer_types"]) if x == "full_attention")
    lsa_ok = (t["num_hidden_layers"], t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]) == (64, 24, 4, 256) \
        and full == tuple(range(3, 64, 4))
    got["lsa_map"] = ("compatible: the released 27B map (64 layers, 24 q / 4 kv heads of 256, full attention on 3, 7, .., 63)"
                      if lsa_ok else "not compatible (attention shape differs from Qwen3.8-27B): the server runs without it")
    return got


# ---------------------------------------------------------------- 27B import pipeline
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _same_tok(a, b):
    """same tokenizer file: byte-identical, or the same JSON apart from download bookkeeping (is_local)"""
    if _sha(a) == _sha(b):
        return True
    try:
        ja, jb = _json(a), _json(b)
    except (OSError, ValueError):
        return False
    if isinstance(ja, dict) and isinstance(jb, dict):
        for j in (ja, jb):
            j.pop("is_local", None)
    return ja == jb


def _hf_revision(src):
    """repo / revision recorded by `hf download --local-dir` (.cache/huggingface/download/*.metadata), if any"""
    d = os.path.join(src, ".cache", "huggingface", "download")
    try:
        for f in sorted(os.listdir(d)):
            if f.endswith(".metadata"):
                return open(os.path.join(d, f)).read().split("\n")[0].strip()
    except OSError:
        pass
    return None


def plan_27b(src, fam=None, mtp_from=None):
    """read and check everything before any byte is written: (plan dict) or Refused"""
    fam = fam or Qwen38_27B()
    cfg_p = os.path.join(src, "config.json")
    if not os.path.exists(cfg_p):
        raise Refused(f"{src}: no config.json")
    cfg = _json(cfg_p)
    t = fam.check_config(cfg)
    if os.path.exists(os.path.join(src, "hf_quant_config.json")):
        raise Refused(f"{src}: hf_quant_config.json: a ModelOpt checkpoint (NVFP4 / FP8) has no reader yet")
    try:
        S = Source(src)
    except FormatError as ex:
        raise Refused(str(ex)) from None
    bad = foreign(S)
    if bad:
        raise Refused(f"{len(bad)} tensors carry a quantization no reader takes, e.g. {bad[0]} "
                      f"({S.dtype(bad[0])} {list(S.shape(bad[0]))})")
    qc = load_qconfig(src)
    kind, kdetail = method_of(qc)
    if kind is None:
        raise Refused(f"{src}: no quantization_config: a 16-bit checkpoint (tools/quant_int8.py makes the INT8 one; the "
                      "importer quantizes nothing itself)")
    qm = quantized_modules(S)
    kinds = set(qm.values())
    if kinds - {kind}:
        raise Refused(f"quantization_config says {kind}, the tensors carry {sorted(kinds)}")
    R = Resolver(qc, kind)
    eng_of = {m: fam.to_engine(m) for m in qm}
    src_of = {v: k for k, v in eng_of.items()}
    want = fam.modules(t)
    left16, mats, notes = [], {}, []
    for em in want:
        sm = src_of.get(em)
        if sm is None:
            plain = next((n for n in S.where if fam.to_engine(n) == em + ".weight"), None)
            left16.append((em, S.dtype(plain) if plain else "missing"))
            continue
        c = R.module(sm)
        if c.get("bits") == 16:
            notes.append(f"{sm}: the config calls it 16-bit, the tensors are quantized ({kind}); the tensors win")
        mats[em] = (sm, c)
    if left16:
        names = ", ".join(f"{m} ({d})" for m, d in left16[:6])
        raise Refused(f"{len(left16)} module(s) the 27B engine runs quantized are 16-bit or missing in the source: "
                      f"{names}{' ...' if len(left16) > 6 else ''}. Refused: the importer quantizes nothing itself; "
                      "quantize them in the source (AutoRound / GPTQ), or use the INT4 / INT8 checkpoints")
    # read every module now (refusals name the tensor); bits must be uniform (the engine's INT8 mode is per checkpoint)
    qls, bits = {}, set()
    scale_rel = 0.0
    for em, (sm, c) in mats.items():
        ql = read(S, sm, kind, c)
        if ql.note:
            notes.append(ql.note)
        scale_rel = max(scale_rel, convert_scales(sm, ql.scales, ql.scale_dtype, "BF16")[1])  # refusals before writing
        qls[em] = ql
        bits.add(ql.bits)
    if len(bits) != 1:
        raise Refused(f"mixed weight bits {sorted(bits)} across the layer projections: the 27B engine reads one "
                      "width per checkpoint (INT4 or INT8)")
    # the 16-bit-in-engine side: quantized source modules outside `want` are dequantized to bf16
    deq = {}
    for sm, k in qm.items():
        em = eng_of[sm]
        if em in qls:
            continue
        deq[em] = read(S, sm, kind, R.module(sm))
        if deq[em].note:
            notes.append(deq[em].note)
    # every other tensor (quantization artefacts of the modules above excluded)
    plain = {}
    for n in S.where:
        base = next((n[:-len(s)] for s in QUANT_ART if n.endswith(s)), None)
        if base is not None and base in qm:
            continue
        plain[fam.to_engine(n)] = n
    # MTP: in the shards, else a model_mtp.safetensors beside them (our layout); outside the index both may exist
    mtp_src = None
    if not any(n.startswith("mtp.") for n in plain) and not any(m.startswith("mtp.") for m in deq):
        p = mtp_from or os.path.join(src, "model_mtp.safetensors")
        if os.path.exists(p) and os.path.realpath(p) not in {os.path.realpath(os.path.join(S.d, f)) for f in S.base}:
            try:
                mtp_src = Source(p)
            except FormatError as ex:
                raise Refused(str(ex)) from None
            if quantized_modules(mtp_src) or foreign(mtp_src):
                raise Refused(f"{p}: quantized MTP file (a 16-bit model_mtp.safetensors is expected beside the shards)")
    return {"fam": fam, "cfg": cfg, "t": t, "qc": qc, "kind": kind, "kdetail": kdetail, "S": S, "qls": qls,
            "bits": bits.pop(), "deq": deq, "plain": plain, "mtp_src": mtp_src, "notes": notes, "scale_rel": scale_rel}


def _bf16_chunks(name, S, conv, rows=8192):
    """a tensor the engine reads in 16 bits: BF16 (and the F32 the engine reads as F32) as stored; F16 / F32 rounded
    to bf16 in row chunks (logged in conv)"""
    d = S.dtype(name)
    if d not in ("F16", "F32") or (d == "F32" and name.endswith(F32_OK)):
        yield S.raw(name)
        return
    shp = S.shape(name)
    a = np.frombuffer(S.raw(name), dtype=NP[d]).reshape(shp if shp else (1,))
    a2 = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(1, -1)
    rel = 0.0
    for r0 in range(0, a2.shape[0], rows):
        f = to_f32(a2[r0:r0 + rows], d)
        b = f32_to_bf16(f)
        nz = f != 0
        if nz.any():
            back = bf16_to_f32(b)
            rel = max(rel, float(np.max(np.abs(back[nz] - f[nz]) / np.abs(f[nz]))))
        yield b
    conv[name] = f"{d} -> BF16 (max rel {rel:.3g})"


def _out_dtype(name, d):
    return d if d not in ("F16", "F32") or (d == "F32" and name.endswith(F32_OK)) else "BF16"


def _prepare_out(out, force):
    if os.path.isdir(out) and os.listdir(out):
        if not force:
            raise Refused(f"{out} is not empty (an earlier import's files would mix with this one): pick a new --out, "
                          "or --force to remove the files an import writes there first")
        for f in OUT_FILES:
            for p in (os.path.join(out, f), os.path.join(out, f + ".part")):
                if os.path.lexists(p):
                    os.remove(p)
    os.makedirs(out, exist_ok=True)


def import_27b(src, out, kv_from=None, extras_from=None, tokenizer_from="auto", verify=8, source_id=None,
               dflash=None, scale_dtype="BF16", copy_extras=True, force=False):
    """the whole 27B import (see tools/import_checkpoint.py); returns the qengine_import.json record"""
    t0 = time.time()
    P = plan_27b(src)
    fam, S, t, qls, deq, plain = P["fam"], P["S"], P["t"], P["qls"], P["deq"], P["plain"]
    for n in P["notes"][:5]:
        log("note:", n)
    log(f"source {src}: {P['kind']} ({P['kdetail']}), {len(qls)} {P['bits']}-bit layer projections, "
        f"{len(deq)} quantized modules the engine reads in 16 bits (dequantized to bf16)")
    _prepare_out(out, force)
    try:
        kv = Source(kv_from) if kv_from and os.path.exists(os.path.join(kv_from, "model.safetensors")) else None
    except FormatError as ex:
        raise Refused(f"--kv-from: {ex}") from None
    # ---- plan model.safetensors (trunk + vision) and model_mtp.safetensors
    main, mtp = [], []  # (engine name, kind, payload)
    for em, ql in qls.items():
        for suf, d, shp in ((".weight_packed", "I32", (ql.N, ql.K * ql.bits // 32)), (".weight_scale", scale_dtype,
                            (ql.N, ql.K // 128)), (".weight_shape", "I64", (2,))):
            main.append((em + suf, d, shp, ("q", em, suf)))
    for em, ql in deq.items():
        (mtp if em.startswith("mtp.") else main).append((em + ".weight", "BF16", (ql.N, ql.K), ("d", em, None)))
    for en, sn in plain.items():
        (mtp if en.startswith("mtp.") else main).append((en, _out_dtype(sn, S.dtype(sn)), S.shape(sn), ("p", sn, None)))
    if P["mtp_src"] is not None:
        for n in P["mtp_src"].where:
            mtp.append((n, _out_dtype(n, P["mtp_src"].dtype(n)), P["mtp_src"].shape(n), ("m", n, None)))
    have = {n for n, *_ in main}
    kv_src = {}
    for i in fam.full_layers(t):
        for s in ("k_scale", "v_scale"):
            n = f"{fam.LM}layers.{i}.self_attn.{s}"
            if n in have:
                kv_src[n] = "source"
            elif kv is not None and n in kv:
                main.append((n, kv.dtype(n), kv.shape(n), ("k", n, None)))
                kv_src[n] = "kv-from"
    kv_note = ("source" if kv_src and set(kv_src.values()) == {"source"} else
               f"copied from {kv_from}" if kv_src else "none: the server runs a bf16 KV cache (QE_KV_SCALES sets a file)")
    # safetensors' own order (dtype largest first, then name): every tensor starts aligned to its element size
    order = {d: i for i, d in enumerate(["BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16", "F16", "BF16", "I32",
                                         "U32", "F32", "F64", "I64", "U64"])}
    main.sort(key=lambda p: (-order[p[1]], p[0]))
    mtp.sort(key=lambda p: (-order[p[1]], p[0]))
    rep = {"scale_rel_max": 0.0, "verified": [], "dequant_bf16": {}, "dtype_converted": {}}
    conv = rep["dtype_converted"]

    def chunks(kind, a):
        """the bytes of one planned non-INT tensor, as row chunks"""
        if kind == "d":
            st_ = {}
            yield from dequant_bf16(deq[a], stats=st_)
            rep["dequant_bf16"][a] = f"{deq[a].fmt} {deq[a].bits}-bit -> bf16 (max rel {st_['rel']:.3g})"
            deq[a].release()
        elif kind == "p":
            yield from _bf16_chunks(a, S, conv)
        elif kind == "m":
            yield from _bf16_chunks(a, P["mtp_src"], conv)
        elif kind == "k":
            yield kv.raw(a)

    pick = set()
    if verify:
        names = sorted(qls)
        step = 1 if verify < 0 or verify >= len(names) else max(1, len(names) // verify)
        pick = set(names[::step][: (len(names) if verify < 0 else verify)])
    for fn, plan in (("model.safetensors", main), ("model_mtp.safetensors", mtp)):
        if not plan:
            continue
        w = Writer(os.path.join(out, fn), [(n, d, list(s), math.prod(s) * ESIZE[d]) for n, d, s, _ in plan],
                   {"format": "pt", "qengine": "tools/import_checkpoint.py"})
        try:
            for i, (n, d, s, (kind, a, b)) in enumerate(plan):
                if kind == "q":  # each part on its own (the dtype order puts all packs first): no module stays in RAM
                    ql = qls[a]
                    if b == ".weight_packed":
                        tens, r = write_linear(ql, scale_dtype)
                        rep["scale_rel_max"] = max(rep["scale_rel_max"], r["scale_rel_max"])
                        rep.setdefault("scales", set()).add(r["scales"].split(" (")[0])
                        if a in pick:
                            ok, det = exact_check(ql)
                            ok2, det2 = verify_linear(ql, tens, scale_dtype)
                            rep["verified"].append({"module": a, "source_vs_intermediate": det, "target_readback": det2})
                            if not (ok and ok2):
                                raise Refused(f"{a}: exactness check failed: {det} / {det2}")
                        w.put(n, tens[b])
                        ql.release()
                    elif b == ".weight_scale":
                        w.put(n, (np.ascontiguousarray(convert_scales(a, ql.scales, ql.scale_dtype, scale_dtype)[0]),
                                  scale_dtype))
                    else:
                        w.put(n, (np.array([ql.N, ql.K], dtype=np.int64), "I64"))
                else:
                    w.put_chunks(n, chunks(kind, a))
                if i % 200 == 199:
                    log(f"{fn}: {i + 1}/{len(plan)} tensors")
            w.close()
        except BaseException:
            w.abort()
            raise
        log(f"{fn}: {len(plan)} tensors")
    # ---- config: the source's, quantization_config in the compressed-tensors form the server reads
    cfg = json.loads(json.dumps(P["cfg"]))
    grp = {"targets": ["Linear"], "input_activations": None, "output_activations": None, "format": "pack-quantized",
           "weights": {"num_bits": P["bits"], "type": "int", "symmetric": True, "strategy": "group", "group_size": 128,
                       "dynamic": False, "actorder": None, "observer": None, "observer_kwargs": {},
                       "block_structure": None, "scale_dtype": None, "zp_dtype": None}}
    ign = ["lm_head", "re:.*embed_tokens$", "re:.*linear_attn\\.in_proj_[ab]$", "re:^mtp\\..*", "re:.*visual.*"]
    cfg["quantization_config"] = {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                  "quantization_status": "compressed", "config_groups": {"group_0": grp},
                                  "ignore": ign, "kv_cache_scheme": None}
    if kv_src:
        cfg["quantization_config"]["kv_cache_scheme"] = {"num_bits": 8, "type": "float", "symmetric": True,
                                                         "strategy": "tensor", "dynamic": False}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    # ---- tokenizer / template / generation config: "auto" takes the reference's files (the ones the server is tested
    # with) only when the source's tokenizer.json / tokenizer_config.json are the same or missing; a fine-tune with its own
    # tokenizer keeps its own files (and its chat template when it ships one)
    ref = [d for d in (kv_from, extras_from) if d]
    tok_files = ("tokenizer.json", "tokenizer_config.json")
    tok_same = all(not os.path.exists(os.path.join(src, f)) or (ref and os.path.exists(os.path.join(ref[0], f))
                   and _same_tok(os.path.join(src, f), os.path.join(ref[0], f))) for f in tok_files)
    if tokenizer_from == "auto":
        tokenizer_from = "ref" if tok_same else "src"
        if not tok_same:
            log(f"the source's tokenizer files differ from {ref[0] if ref else 'the reference'}'s: the source's are used")
    elif not tok_same:
        log(f"warning: the source's tokenizer files differ from the reference's; --tokenizer-from {tokenizer_from}")
    tok_dirs = (ref + [src]) if tokenizer_from == "ref" else ([src] + ref)
    copied = {}
    for f in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "vocab.json",
              "merges.txt"):
        for d in tok_dirs:
            p = os.path.join(d, f)
            if os.path.exists(p):
                shutil.copyfile(p, os.path.join(out, f))
                copied[f] = d
                break
    if copied.get("tokenizer.json") == src and copied.get("chat_template.jinja") not in (None, src):
        log(f"note: chat_template.jinja from {copied['chat_template.jinja']} (the source ships none as a file; its "
            "tokenizer_config.json template, if any, is in the copied tokenizer_config.json)")
    # ---- extras by shape
    mtp_shapes = {n: (d, tuple(s)) for n, d, s, _ in mtp}
    extras = pick_extras(out, t, [d for d in (extras_from, kv_from) if d], mtp_shapes, tok_same, dflash, copy_extras)
    for k, v in extras.items():
        log(f"extra {k}: {v}")
    rec = {
        "tool": "tools/import_checkpoint.py (tools/qformats)",
        "source": {"dir": os.path.abspath(src), "id": source_id or _hf_revision(src), "format": P["kind"],
                   "packing": P["kdetail"], "quant_method": P["qc"].get("quant_method")},
        "target": f"27B {'INT4' if P['bits'] == 4 else 'INT8'} single file (weight_packed int32, {scale_dtype} scales, group 128)",
        "layer_projections": len(qls),
        "scales": sorted(rep.get("scales", ())), "scale_rel_max": rep["scale_rel_max"],
        "verified": rep["verified"],
        "dequantized_to_bf16": rep["dequant_bf16"],
        "dtype_converted_to_bf16": conv,
        "kv_scales": kv_note,
        "tokenizer_files": copied,
        "extras": extras,
        "config_notes": P["notes"],
        # read by server/assets.py: an extra the import ruled out (or did not copy) is not fetched at start either
        "use_release_assets": {"mtp_ft": extras.get("mtp_ft", "").startswith(("used", "fits")),
                               "token_rank": extras.get("token_rank", "").startswith(("used", "fits"))},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out, "qengine_import.json"), "w") as f:
        json.dump(rec, f, indent=1)
    S.close()
    if P["mtp_src"] is not None:
        P["mtp_src"].close()
    if kv is not None:
        kv.close()
    log(f"done: {out} ({rec['seconds']} s)")
    return rec


def check_27b(out, src, n=8):
    """--check: read the output back and compare every (or n sampled) converted matrices with the source reader"""
    P = plan_27b(src)
    O = Source(os.path.join(out, "model.safetensors"))
    names = sorted(P["qls"])
    if 0 < n < len(names):
        names = names[:: max(1, len(names) // n)][:n]
    res = []
    for em in names:
        ql = P["qls"][em]
        d = O.dtype(em + ".weight_scale")
        tens = {".weight_packed": (O.get(em + ".weight_packed"), "I32"), ".weight_scale": (O.get(em + ".weight_scale"), d)}
        ok1, d1 = exact_check(ql)
        ok2, d2 = verify_linear(ql, tens, d)
        res.append((em, ok1 and ok2, d1, d2))
        log(f"{em}: source {d1}; output {d2}")
        ql.release()
    ks = [k for k in O.where if k.endswith("k_scale")]
    log(f"{len(res)} matrices checked, {sum(r[1] for r in res)} exact; {len(ks)} k_scale tensors")
    return res
