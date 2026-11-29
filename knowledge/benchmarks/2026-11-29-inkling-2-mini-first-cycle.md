# 2026-11-29 — Inkling-2-Mini first full test cycle (2×3090, dual, dspark)

First unattended 3-hour test cycle of `vllm/inkling-2-mini-dual-fast`
(nvfp4-mxfp8 dual, speculative decoding: dspark draft, 7 spec tokens) on the rig.
Cycle: snapshot → switch (port 8197, gateway brain stays alive) → smoke → 4 club legs
(`report.sh --verify --bench --stress --soak --agentic`) → bench-vs-real → stability
window → auto-revert.

**Result: STATUS OK** — all legs passed (rc=0), 50-min stability window ok, clean
revert to `qengine/qwen38-27b-dual` verified at 07:38 CET. Cycle dir:
`~/dc3090/inkling/cycle-20261129-0633-859475/` (raw reports: verify-bench.md,
stress.md, soak.md, agentic.md, stability.jsonl).

**⚠ Power caps active during the run: 250 W on both cards (71% of GPU0's 350 W
default, 59% of GPU1's 420 W). All numbers below are power-limited — not a
stock-power comparison against the qwen baseline.** Measured draw was only
~135–139 W/card, i.e. the workload was far from the cap; the cap is relevant for
stock-vs-capped comparisons, not for this run's absolute speed.

## Numbers (inkling-2-mini, dual 3090)

| Metric | Value |
|---|---|
| Cold start (image pull → ready) | **64 s** (second start same day; first-ever pull was the 02:00 attempt) |
| Smoke turn | pass (see below — the first attempt's abort was a test-harness bug) |
| Prefill @ 10k prompt | **5020.7 tok/s** (CV 0.2%, n=3; TTFT ~1.9 s) |
| Prefill @ 90k prompt | **4023.6 tok/s** (TTFT 23.1 s) |
| Decode @ 10k context depth | **168.75 tok/s** mean (CV 9.6%, n=3; range 150.5–181.4) |
| Speculative decoding | mean acceptance length 2.7–3.4; draft acceptance 24–34% |
| VRAM | ~22.3 GB/card (kv-calc verdict: PASS, within ±1.5 GB band) |
| Club legs | verify-bench ✓, stress ✓, soak ✓, agentic ✓ (all rc=0) |
| Stability window (50 min, VRAM + ping turns) | ok |

## Comparison vs main model (qwen3.8-27b, same rig, same caps)

- qwen clean decode (64-token prompt): 186.5 tok/s (2026-11-29 measurement,
  `2026-11-29-bench-vs-real.json`).
- Inkling decode at 10k context depth: 168.75 tok/s — i.e. a ~9B-class model matching
  the 27B within ~10% at 10k context, with **~5000 tok/s prefill** (the qwen bench
  didn't measure prefill at that scale; see 11-28 note: ~1300 tok/s prefill).
- Not a like-for-like race (different prompt depths, different model classes) — this is
  the first data point, establishing that inkling is *viable* on the dual-3090 with
  headroom (VRAM 22.3/24 GB, power draw ~137 W of 250 W cap).

## The 02:00 abort (and why it was not the model)

The 02:00 cycle attempt aborted at smoke in 9 min. Root cause: the smoke test sent
`max_tokens: 32`, but Inkling is a reasoning model — it spent 30 of the 32 tokens in the
internal `reasoning` stream and hit the cap with `content: null`
(finish_reason=length). The model had loaded fine (108 s cold, probe OK). Harness fix:
smoke budget 32→1024 tokens (dc3090 commit 24c64c3). Related fix:
`bench_vs_real.py` now auto-detects the served model via `/v1/models` instead of the
hardcoded slug (in-cycle bench 404'd on the wrong model name — commit 7431a2d).

**Takeaway for the club**: the first real head-to-head bench (inkling vs qwen at
matched context depth) is still open — the in-cycle bench-vs-real only produced the
main-model number because of the model-name bug; next cycle will get the inkling one.
