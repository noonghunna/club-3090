# 2026-11-29 — bench vs real agentic workload (Qwen3.8-27B, 2×3090, QEngine)

**Question**: follow-up to 2026-11-28 — is the rig holding its baseline? Measured at
06:32 CET (quiet morning, no heavy fleet load), same method, power caps still active
(250 W both cards).

**Method** (`~/dc3090/bench/bench_vs_real.py`, hit live engine `192.168.1.98:8197`,
OpenAI-compat, 12/12 turns OK):

- **Pure decode baseline**: short prompt, 700-token generation, 3 runs → 192.3 / 174.5 / 192.6 tok/s
- **Realistic agentic session**: 12-turn coding-agent pattern, prompt grew to 15,150 tokens,
  per-turn effective tok/s = completion_tokens / wall

**Results**

| Metric | Value | 11-28 baseline |
|---|---|---|
| Clean single-stream decode | **186.5 tok/s** avg | 213.3 tok/s |
| Agentic session effective | **114.7 tok/s** avg (per-turn 54.6–225.8) | 151.1 tok/s |
| **Gap (bench vs real, model-side)** | **1.63x** | 1.41x |

Raw data: `2026-11-29-bench-vs-real.json`.

**Interpretation**

1. ~12–15% below the 11-28 baseline on both legs. Single-day delta; same caps, same
   model. Most likely run-to-run variance (thermal, clock state, background load) — do
   NOT read it as a regression. Re-measure on another quiet day before drawing
   conclusions.
2. The gap ratio widened to 1.63x — the agentic session degraded relatively more
   (long-context turns at 54.6 tok/s on turn 9). Still nowhere near the 3-4x community
   reports; those include non-model time.
3. Rule of thumb for this rig (two samples now): **~185–215 tok/s clean decode,
   ~115–150 tok/s agentic** depending on day/state.
