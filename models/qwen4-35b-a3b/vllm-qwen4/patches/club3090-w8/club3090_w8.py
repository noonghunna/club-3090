# SPDX-License-Identifier: Apache-2.0
# The W8 kernel below (everything above "club-3090 Qwen4 hooks") is from lulakien/inkling2-mini-3090-recipe,
# patches/w8_gemm.py at commit 9f246b3a (2026-11-25), Apache-2.0, https://github.com/lulakien/inkling2-mini-3090-recipe,
# as already vendored in club-3090's vllm-inkling r2 (its 5-line attribution header replaced by this one).
# club-3090 adds the Qwen4 hooks at the end: an int8 per-channel LM head (VLLM_QWEN4_W8 contains "head") and the
# input embedding in pinned host memory read through a UVA view (VLLM_EMBED_HOST=1), both applied once after loading.
"""W8A16 skinny GEMM for decode / spec-verify batches on Ampere: out[M, N] = (x[M, K] @ q[N, K]^T) * scale[N] (+ bias).
q int8 symmetric per output channel (scale = amax/127), exactly representable in bf16; fp32 accumulation; split-K
partials (already scaled) summed in a fixed order (deterministic). M <= 64."""
import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _w8_kernel(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, p_ptr, M, N, K, sxm, swn, som,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
               HAS_BIAS: tl.constexpr, EVEN_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_per = tl.cdiv(K, SPLIT_K * BK) * BK
    k_lo = pid_k * k_per
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N
    for k0 in range(k_lo, tl.minimum(k_lo + k_per, K), BK):
        kk = k0 + rk
        if EVEN_K:
            x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=m_mask, other=0.0)
            w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :], mask=n_mask, other=0)
        else:
            km = kk[None, :] < K
            x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=m_mask & km, other=0.0)
            w = tl.load(w_ptr + rn[:, None] * swn + kk[None, :], mask=n_mask & km, other=0)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    acc = acc * tl.load(s_ptr + rn, mask=rn < N, other=0.0)[None, :]
    omask = m_mask & (rn[None, :] < N)
    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        tl.store(o_ptr + rm[:, None] * som + rn[None, :], acc.to(o_ptr.dtype.element_ty), mask=omask)
    else:
        tl.store(p_ptr + (pid_k * M + rm[:, None]) * N + rn[None, :], acc, mask=omask)


@triton.jit
def _reduce(p_ptr, b_ptr, o_ptr, M, N, som, SPLIT_K: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(p_ptr + s * M * N + idx, mask=mask, other=0.0)
    n = idx % N
    if HAS_BIAS:
        acc += tl.load(b_ptr + n, mask=mask, other=0.0).to(tl.float32)
    tl.store(o_ptr + (idx // N) * som + n, acc.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dequant_kernel(q_ptr, s_ptr, o_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (rn[:, None] < N) & (rk[None, :] < K)
    q = tl.load(q_ptr + rn[:, None] * K + rk[None, :], mask=mask, other=0).to(tl.float32)
    sc = tl.load(s_ptr + rn, mask=rn < N, other=0.0)
    tl.store(o_ptr + rn[:, None] * K + rk[None, :], (q * sc[:, None]).to(tl.bfloat16), mask=mask)


def dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """int8 [N, K] (row-contiguous) * scale[N] -> bf16 [N, K] in one pass (same rounding as the fp32 product)."""
    n, k = q.shape
    out = torch.empty((n, k), dtype=torch.bfloat16, device=q.device)
    _dequant_kernel[(triton.cdiv(n, 32), triton.cdiv(k, 256))](q, s, out, n, k, BN=32, BK=256, num_warps=4)
    return out


@functools.cache
def _num_sms(i: int) -> int:
    return torch.cuda.get_device_properties(i).multi_processor_count


@functools.cache
def _config(M: int, N: int, K: int, dev: int, bn: int | None, bk: int | None):
    bn = bn or (64 if N >= 64 else 32)
    bk = bk or (256 if K >= 256 else max(32, triton.next_power_of_2(K)))
    n_prog = triton.cdiv(N, bn)
    split = 1
    while n_prog * split < 2 * _num_sms(dev) and split < 16 and K // (split * 2) >= bk:
        split *= 2
    return bn, bk, split


MAX_M = 64


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [N, K] -> (int8 [N, K], fp32 scale [N]); symmetric per output channel, round to nearest."""
    q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    s = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for i in range(0, w.shape[0], 4096):  # row chunks: small temporaries (the memory profile sees the peak)
        wf = w[i:i + 4096].float()
        si = (wf.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        q[i:i + 4096] = torch.round(wf / si[:, None]).clamp_(-127, 127).to(torch.int8)
        s[i:i + 4096] = si
    return q, s


def w8_gemm(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, bias: torch.Tensor | None = None,
            out_dtype: torch.dtype | None = None, bn: int | None = None, bk: int | None = None,
            warps: int = 4, stages: int = 3, out: torch.Tensor | None = None) -> torch.Tensor:
    assert x.dim() == 2 and 1 <= x.shape[0] <= MAX_M and x.stride(-1) == 1 and x.dtype == torch.bfloat16
    M, K = x.shape
    N = q.shape[0]
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    bn, bk, split = _config(M, N, K, dev, bn, bk)
    if out is None:
        out = torch.empty((M, N), dtype=out_dtype or x.dtype, device=x.device)
    part = torch.empty((split, M, N), dtype=torch.float32, device=x.device) if split > 1 else out
    _w8_kernel[(triton.cdiv(N, bn), split)](
        x, q, s, bias if bias is not None else out, out, part, M, N, K, x.stride(0), q.stride(0), out.stride(0),
        BM=max(16, triton.next_power_of_2(M)), BN=bn, BK=bk, SPLIT_K=split, HAS_BIAS=bias is not None and split == 1,
        EVEN_K=K % (split * bk) == 0, num_warps=warps, num_stages=stages)
    if split > 1:
        _reduce[(triton.cdiv(M * N, 1024),)](part, bias if bias is not None else out, out, M, N, out.stride(0),
                                             SPLIT_K=split, HAS_BIAS=bias is not None, BLOCK=1024, num_warps=4)
    return out


# --- club-3090 Qwen4 hooks (experiment, 2026-12-04) ---------------------------------------------------------
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402

W8 = {p.strip() for p in _os.environ.get("VLLM_QWEN4_W8", "").split(",") if p.strip()}
EMBED_HOST = _os.environ.get("VLLM_EMBED_HOST") == "1"
_host_tables = []  # keep the pinned host pages behind each UVA view alive


def _log(msg):
    print(f"[club3090-w8] {msg}", file=_sys.stderr, flush=True)


def w8_linear(x: torch.Tensor, w8, out_dtype=None) -> torch.Tensor:
    """x @ dequant(q)^T (lulakien's dispatch): the skinny int8 kernel up to MAX_M rows; above that the LM head runs in
    MAX_M-row chunks written in place (no full-size dequantized temporary), any other weight is dequantized once to
    bf16 for cuBLAS (prefill-sized batches)."""
    q, s = w8
    m = x.shape[0]
    x = x.contiguous()
    if m <= MAX_M:
        return w8_gemm(x, q, s, out_dtype=out_dtype)
    if q.shape[0] > 16384:
        out = torch.empty((m, q.shape[0]), dtype=out_dtype or x.dtype, device=x.device)
        for i in range(0, m, MAX_M):
            w8_gemm(x[i:i + MAX_M], q, s, out=out[i:i + MAX_M])
        return out
    wd = dequant(q, s)
    if out_dtype == torch.float32:
        return torch.mm(x, wd.t(), out_dtype=torch.float32)
    return torch.nn.functional.linear(x, wd)


# An opaque custom op, so vLLM's torch.compile (fullgraph) traces one node instead of the Triton launch logic.
def _club3090_w8_mm(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return w8_linear(x, (q, s))


def _club3090_w8_mm_fake(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], q.shape[0]), dtype=x.dtype, device=x.device)


from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op("club3090_w8_mm", _club3090_w8_mm, fake_impl=_club3090_w8_mm_fake)

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod  # noqa: E402


class _W8LinearMethod(UnquantizedLinearMethod):
    """Replaces an unquantized Linear's GEMM with the int8 per-channel copy (weights quantized at load)."""

    def apply(self, layer, x, bias=None):
        shape = x.shape
        out = torch.ops.vllm.club3090_w8_mm(x.reshape(-1, shape[-1]), layer._w8_q, layer._w8_s)
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], out.shape[-1])


_HC_SUFFIXES = ("input_mix_weight_down_block_inject", "input_mix_weight_up", "input_mix_weight_down")
_SHARED_SUFFIXES = ("shared_expert.gate_up_proj", "shared_expert.down_proj")


def _w8_target(name: str) -> str | None:
    if "hc" in W8 and "hyper_connection" in name and name.endswith(_HC_SUFFIXES):
        return "hc"
    if "shared" in W8 and name.endswith(_SHARED_SUFFIXES):
        return "shared"
    return None


def club3090_post_load(model: torch.nn.Module) -> None:
    """Runs at the end of process_weights_after_loading, before the memory profile."""
    if not (W8 or EMBED_HOST):
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    counts, saved = {}, 0
    for name, m in model.named_modules():
        tgt = _w8_target(name)
        if tgt is None or not isinstance(m, LinearBase) or type(m.quant_method) is not UnquantizedLinearMethod:
            continue
        w = m.weight
        if w.dim() != 2 or w.dtype != torch.bfloat16 or w.numel() == 0:
            continue
        q, s = quantize(w.data)
        m.register_buffer("_w8_q", q, persistent=False)
        m.register_buffer("_w8_s", s, persistent=False)
        m.weight.data = w.data.new_empty((0, w.shape[1]))
        m.quant_method = _W8LinearMethod()
        counts[tgt] = counts.get(tgt, 0) + 1
        saved += q.numel()
    if counts:
        _log(f"int8 per channel at load: {counts} linear layers ({saved / 2**30:.3f} GiB saved)")
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.numel() < (1 << 26) or w.dtype != torch.bfloat16:
            continue
        if "head" in W8 and isinstance(m, ParallelLMHead) and getattr(m, "_club3090_w8", None) is None:
            q, s = quantize(w.data)
            m._club3090_w8 = (q, s)
            m.weight.data = w.data.new_empty((0, w.shape[1]))
            _log(f"{name}: LM head {tuple(q.shape)} -> int8 per channel ({q.numel() / 2**30:.2f} GiB)")
        elif EMBED_HOST and type(m) is VocabParallelEmbedding and w.is_cuda and not getattr(m, "_club3090_host", False):
            host = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
            host.copy_(w.data)
            _host_tables.append(host)
            m.weight.data = get_accelerator_view_from_cpu_tensor(host)
            m._club3090_host = True
            _log(f"{name}: input embedding {tuple(w.shape)} -> pinned host memory, UVA view "
                 f"({host.numel() * host.element_size() / 2**30:.2f} GiB freed on the GPU)")
    torch.cuda.empty_cache()
