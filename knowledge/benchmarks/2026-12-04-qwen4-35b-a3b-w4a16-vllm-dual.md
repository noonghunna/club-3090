# bench.sh — Qwen4-35B-A3B W4A16-FP8 + PLE · vLLM TP2 · 2× RTX 3090 · 2026-12-04

First canonical numbers for the club's Qwen4-35B-A3B W4A16 arm on this rig. Posted to the
club thread: https://github.com/noonghunna/club-3090/issues/2220#issuecomment-7424576595
Raw bench log: `2026-12-04-qwen4-35b-a3b-w4a16-vllm-dual.bench.log` (same dir), run ground
truth was `.98:/tmp/qwen4-bench-a.log`.

## 📊 bench card (BENCH_CARD.md snapshot template)

**Config:** vLLM (club compose `vllm-qwen4-35ba3b-w4a16`, `models/qwen4-35b-a3b/vllm/compose/dual/w4a16-fp8ple/mtp.yml`) · TP=2 · W4A16-FP8 (45.76 GB, 34 safetensors) · PLE/engram `disk_offload=true` (NVMe) · max-model-len 262144 · gpu-memory-utilization 0.94 · spec-dec: **MTP n=1** (`{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}`) · reasoning+tool parser qwen4
**Env:** none non-default
**Protocol:** 3 warm + 5 measured per shape · temperature=0.6 top_p=0.95 top_k=20 min_p=0.0 · 250 W caps · 2026-12-04, engine ~50 min into service (warm + own traffic; warmups settle it further)

| shape | decode TPS | CV | wall TPS | TTFT |
|---|--:|--:|--:|--:|
| narrative (n=5) | 160.95 | 4.4% | 160.06 | 33 ± 9 ms |
| code (n=5) | 189.69 | 0.6% | 188.27 | 32 ± 5 ms |

| prefill depth | tok/s | CV | TTFT@depth |
|--:|--:|--:|--:|
| 10K (n=3) | 6191 | 0.3% | 1.67 s |
| 90K (n=1) | 5928 | — | 14.6 s |

Decode at depth: **155.5 tok/s @10K** (CV 5.5%) · **158.4 @90K**.

**MTP:** acceptance length mean **1.805** (min 1.5 / max 2.0), mean draft acceptance **80.4%** — code-shaped prompts hit ~79%.
**GPU:** 22.4 GB/card VRAM · 236–240 W draw at 250 W cap (cap-bound, no throttle) · SM ~91% decode / ~98% prefill
**Interconnect:** P2P **refused** (open kernel module) → PCIe mode, custom-AR off. PCIe decode traffic rx peak 2.5 GB/s/card ≈ 19% of ceiling.
**System:** Ryzen 7 7700X, 128 GB DDR5, 93.6 GiB available at bench time, no serving pages in swap.

### Integrity panel
- [x] Warmups ran and settle engine (3 shared warmups before measured)
- [x] CVs reported for every shape; narrative CV 4.4% is the honest spread, code 0.6% is tight
- [x] No background build/download contending for GPU/CPU during the run (a Q6_K GGUF download was running on the same host — network/disk I/O only)
- [x] Power pinned at cap throughout — cap binds, not temperature
- [x] Prefill scrape worked (PP tok/s from streaming TTFT, not a 0.00 silent failure)
- [ ] Cold-vs-soak A/B: ONE sequential measurement — snapshot card, not an A/B leg (do not compare positionally without an interleave)

## Context (internal baseline, same rig)

qwen3.8-27B dual-3090 on this rig measured decode **147 narrative / 216 code**, prefill **2430 @10K** (QEngine). The Qwen4 W4A16 arm: narrative decode **+10%**, prefill **2.5×**, code decode **−12%** (the W4A16 quant tax on the most MTP-predictable shape).

**Arm B pending:** Q6_K GGUF (dual llama-cpp, port 8210) — download in progress 2026-12-04 (~16/53 GB). Same bench protocol when it lands; A/B verdict (which arm becomes the gateway brain) waits for both cards.

## Deployment state at bench time

- vLLM W4A16 arm is the LIVE serving engine (gateway :4000 routes to :8211; agent sessions run on it)
- 27B QEngine container removed (cutover phase; Claude Code drove the tmux window)
- Phase 2B script (`/tmp/qwen4-phase2b.sh` on .98) was stopped externally at 21:44 before its bench step; bench re-run manually as unit `qwen4-bench-a` (exit 0)