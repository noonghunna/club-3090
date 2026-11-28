# 2026-11-28 — bench vs real agentic workload (Qwen3.8-27B, 2×3090, QEngine 1.6.x)

**Question** (from eddie's report in the club: bench.sh shows 100-120 tok/s but real OMP
work feels like 30-60 tok/s — is the engine slow on real work?): measure the gap on
**our** rig with model time only.

**Method** (`~/dc3090/bench/bench_vs_real.py`, hit live engine `192.168.1.98:8197`,
OpenAI-compat, 12/12 turns OK, 39 s total):

- **Pure decode baseline**: short prompt, 700-token generation, 3 runs → 172 / 201 / 267 tok/s
- **Realistic agentic session**: 12-turn coding-agent pattern (read/grep/edit tool traffic,
  prompt grew to 15,039 tokens), per-turn effective tok/s = completion_tokens / wall

**Results**

| Metric | Value |
|---|---|
| Clean single-stream decode | **213.3 tok/s** avg |
| Agentic session effective | **151.1 tok/s** avg (per-turn range 78–321) |
| **Gap (bench vs real, model-side)** | **1.41x** |

Raw data: `2026-11-28-bench-vs-real.json`.

**Interpretation**

1. On this rig, real agentic work costs ~41% less than clean decode — **not** the 3-4x
   eddie saw. His gap is mostly non-model time (tool round-trips, orchestration) plus
   weaker prefill on his hardware; our dual-3090 prefill (~1300 tok/s) absorbs the
   growing context.
2. The 77-89 tok/s shown in live `/api/stats` is the 10-second **production** average
   (big KV, concurrency, long-context requests) — not comparable to clean numbers.
3. Rule of thumb for this rig: quote **~210 tok/s clean decode / ~150 tok/s agentic**.
