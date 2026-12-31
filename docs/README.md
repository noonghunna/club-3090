# club-3090 docs index

Two tracks. Pick the one that matches what you're doing.

- **User track** — *"I have GPUs and a model; how do I serve it?"*
- **Contributor / maintainer track** — *"I'm working on the v0.8.0 pull
  pipeline, patches, or the calibration loop."*

Every link below resolves to a file in this repo.

---

## User track

Start here if you want to run a model.

| Doc | What it is |
|---|---|
| [`GETTING_STARTED.md`](GETTING_STARTED.md) | **Start here — 5-minute clone-to-curl path.** No decisions, no menus. |
| [`LOCAL_AI_PRIMER.md`](LOCAL_AI_PRIMER.md) | New to local AI? Plain-English guide to hardware, engines and quantization before you pick anything. |
| [`GLOSSARY.md`](GLOSSARY.md) | TPS, KV cache, MTP, TP, prefill vs decode — every term the other pages assume. |
| [`WSL_SETUP.md`](WSL_SETUP.md) | Windows — running the stack on WSL2 from scratch. |
| [`SINGLE_CARD.md`](SINGLE_CARD.md) | 1× RTX 3090 — every single-card slug (compose + announcement links), what to pick, what to watch for. Long form: [`SINGLE_CARD.history.md`](SINGLE_CARD.history.md). |
| [`DUAL_CARD.md`](DUAL_CARD.md) | 2× RTX 3090 (PCIe / NVLink auto-detected) — every dual-card slug, what to pick, what to watch for. Long form: [`DUAL_CARD.history.md`](DUAL_CARD.history.md). |
| [`MULTI_CARD.md`](MULTI_CARD.md) | 3+ GPUs — the 3-, 4- and 8-card slugs, several copies vs one split, which card counts work. Long form (scaling tables, TP=N recipe): [`MULTI_CARD.history.md`](MULTI_CARD.history.md). |
| [`RUN_EVALS.md`](RUN_EVALS.md) | **Run the evals yourself** — the 8-pack and the health checks for any slug, per-engine thinking switches, and how to post results. |
| [`PODS.md`](PODS.md) | Multiple models on one host — `pod.sh` + the c3 pod view/wizard, GPU pinning, placement, the estate file. |
| [`PULL.md`](PULL.md) | Any HF safetensors repo — evaluate against the KV math, honest about confidence. |
| [`BRING_YOUR_OWN.md`](BRING_YOUR_OWN.md) | Serve + tune + validate **your own** model/compose (any engine, single or dual) without touching the catalog. |
| [`engines/QENGINE.md` → Activation steering](engines/QENGINE.md#activation-steering) | **Run a model uncensored** on QEngine: turn refusal removal on or off, in c3 or with `switch.sh`. Off by default. |
| [`HARDWARE.md`](HARDWARE.md) | Card-class questions — 4090/5090, power caps, NVLink, laptop EC power. |
| [`PCIE_P2P.md`](PCIE_P2P.md) | Two or more cards without NVLink: **turn on P2P step by step**, on a normal PC or in a Proxmox VM, so long prompts are read faster. |
| [`PCIE_P2P_REFERENCE.md`](PCIE_P2P_REFERENCE.md) | The detail behind it: reading `topo -m`, slots and risers, BIOS, virtual machines, every P2P measurement and failure. |
| [`GLOSSARY.md`](GLOSSARY.md) | TPS / KV / MTP / TP and the rest of the vocabulary. |
| [`FAQ.md`](FAQ.md) | Common setup and operational questions. |
| [`CODING_AGENTS.md`](CODING_AGENTS.md) | Use the local models from a coding agent (omp, pi, Hermes Agent, Claude Code) through the LiteLLM gateway: one-command omp, pi and Hermes setup, the settings a local GPU needs (effort per role, compaction, concurrency, timeouts), and which slug to serve for agent work. |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | Generate a paste-ready report (`report.sh`), and boot a compose directly when the launcher won't. |
| [`COMPARISONS.md`](COMPARISONS.md) | Self-host vs cloud APIs — cost crossover and when each wins. |
| [`EXAMPLES.md`](EXAMPLES.md) | Worked end-to-end usage examples. |
| [`ai-studio/`](ai-studio/README.md) | **Club 3090 AI Studio** — chat-driven, all-modality creative studio (text · image · video · audio) on 2× 3090. **Start here** for the architecture + the full 8-lane matrix. |
| [`ai-studio/image.md`](ai-studio/image.md) | **Image** lanes — HiDream-O1 (top-quality/photoreal) · Ideogram-4 (design/logo/text) · Chroma (uncensored). |
| [`ai-studio/video.md`](ai-studio/video.md) | **Video** — LTX-2.3 (video+audio) + Sulphur (uncensored), text/image→video, 60 s+ chaining. |
| [`ai-studio/audio.md`](ai-studio/audio.md) | **Audio** — Step-Audio-EditX (voice clone+edit) · Kokoro (narration) · ACE-Step (music) · Stable Audio (SFX). |

---

## Contributor / maintainer track

### The v0.8.0 pull pipeline (in pipeline order)

A model slug flows through these stages. Read them in order to understand
the whole.

| Stage | Doc | What it owns |
|---|---|---|
| `[D]` | [`COMPOSE_GENERATOR.md`](COMPOSE_GENERATOR.md) | The #141 compose generator — the substrate that owns the arch→patches matrix. |
| Gate | [`PULL_GATE.md`](PULL_GATE.md) | `scripts/pull.sh` — the locked 6-stratum abort taxonomy, `[C0]`/`[C2a]`/`[B]`/`[C1]` gates, §4.1 confidence×verdict table. |
| `[E]` | [`PULL_EMIT_DERIVED.md`](PULL_EMIT_DERIVED.md) | Download → boot → smoke for a download-eligible derived model; writes the §6 capture artifacts. |
| `[F]` | [`LOOP.md`](LOOP.md) | The calibration loop — reads the capture bundle, classifies, runs the inbound-trust pipeline, dedups failures into the tracker. |

### Patch & model contribution

| Doc | What it is |
|---|---|
| [`PATCH_POLICY.md`](PATCH_POLICY.md) | When/how a patch ships, the local-overlay vs upstream rules. |
| [`PATCH_ATTRIBUTION.md`](PATCH_ATTRIBUTION.md) | The Phase-A patch-attribution matrix — arch → engine-pin → required patches. |
| [`ADDING_MODELS.md`](ADDING_MODELS.md) | How a new model or slug gets added to the curated catalog, and which of the three slug cases a change is. |
| [`ADDING_ENGINES.md`](ADDING_ENGINES.md) | How a new inference engine gets added: proposal, lineage, image provenance, the engine profile, and wiring it into the tooling. |
| [`KV_MATH.md`](KV_MATH.md) | The KV-cache math the `[B]` fit verdict is computed from. |

### Stack reference & ops

| Doc | What it is |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Repo/stack architecture overview. |
| [`UPSTREAM.md`](UPSTREAM.md) | Upstream PR / issue tracker for this stack. |
| [`UPSTREAM_ARCHIVE.md`](UPSTREAM_ARCHIVE.md) | Closed rows moved out of `UPSTREAM.md`: history. `deprecate-slug.sh` and `engine-pin-bump.sh` search it too. |
| [`INCIDENTS.md`](INCIDENTS.md) | Dated stories behind rules in AGENTS.md: what happened, and where the rule it produced lives. |
| [`NIGHTLY_BUMP_RUNBOOK.md`](NIGHTLY_BUMP_RUNBOOK.md) | Procedure for bumping an engine's image pin: one slug booted, `bench.sh` then `verify-full`, per-engine notes. |
| [`CONTAINER_RUNTIMES.md`](CONTAINER_RUNTIMES.md) | Docker / container runtime notes. |

---

## Reference matrices & deep dives

These are cross-cutting references both tracks reach for.

| Doc | What it is |
|---|---|
| **`scripts/switch.sh --list`** *(runtime command, not a doc)* | **The authoritative compose × slug matrix.** Derived from the registry (`scripts/lib/profiles/registry.yaml`, loaded by `compose_registry.py`), so it's always current — every launchable slug with its topology, model, engine, KV format, and max ctx (`--all` adds the hidden ones). The slug tables in the per-topology card pages are generated from the same registry, and `test-docs-slug-tables` keeps them in step. |
| [`engines/`](engines/README.md) | The engine index (what each engine in the catalog is for, its profiles and image) and the per-engine deep dives — [vLLM](engines/VLLM.md), [SGLang](engines/SGLANG.md), [llama.cpp](engines/LLAMA_CPP.md), [llamacpp-club3090](engines/LLAMACPP_CLUB3090.md) 🧪 (MoE expert cache — @leloch's, unmerged upstream), [ExLlamaV3](engines/EXLLAMAV3.md) 🐣, [bucko-vllm](engines/BUCKO_VLLM.md) 🐣 (Qwen3.8-Flash-Next, DominikBucko's vLLM derivative), [Strata](engines/STRATA.md) 🐣 (its own engines, for Qwen3.8-Flash-Next, NemoChonk Nano, Hy4.1-Flash and others), [Project Maya](engines/STRATA_MAYA.md) 🐣 (a Strata fork, for GLM-5.3-Flash, DeepSeek-V4.1-Flash, Hy4-Flash and others; we build its image), [HyperQwen](engines/HYPERQWEN.md) 🐣 (Qwen3.8-27B on one card, syv-ai's vLLM derivative), [Inkling-2-Mini on vLLM](engines/VLLM_INKLING.md) 🐣, [Qwen4-35B-A3B on vLLM](engines/VLLM_QWEN4.md) 🐣, [QEngine](engines/QENGINE.md) ⚠️ / 🧪 / 🐣 (its own engines, tuned for RTX 3090s, for Qwen3.8-27B, Qwen4-35B-A3B, NemoChonk Nano and others on one to four cards; MIT), [PrismML llama.cpp](engines/LLAMA_CPP_PRISM.md) 🧪 / 🐣 (ternary quants of Qwen3.8-27B on one card). [ik_llama](engines/IK_LLAMA.md) is kept as a reference; it's out of the catalog. |
| [`ENGINE_FLAGS.md`](ENGINE_FLAGS.md) | **Flag inventory** — every engine flag our composes pass, what the engine's own docs say it does, how many slugs pass it and through which `${ENV:-default}`, and whether its value tracks the detected card or is a hand-tuned 24 GB constant. §2 separates the six hardware-gating mechanisms; §7 lists the flags that are hardware-dependent in reality but hard-coded in practice. |
| [`INFERENCE_ENGINES.md`](INFERENCE_ENGINES.md) | Upstream engine comparison (a 2026-05-07 snapshot) — which engine for which workload, and structural gaps. For what the catalog runs, see [`engines/`](engines/README.md). |
| [`CLIFFS.md`](CLIFFS.md) | The accumulated-context / prefill failure modes (Cliff 2, Cliff 2b) and how to detect them. |
| [`QUANTIZATION.md`](QUANTIZATION.md) | **Quant field guide** — GGUF ladder, the vLLM/safetensors schemes, KLD-by-fidelity (§4a), and the **fast/balanced/max tier trade-space** (§4b). The conceptual home the dtype/kernel matrices support. |
| [`DTYPE_MATRIX.md`](DTYPE_MATRIX.md) | Supported dtype × model × engine matrix. |
| [`TUNING_PLAYBOOK.md`](TUNING_PLAYBOOK.md) | **Symptom-driven tuning** — symptom → probe → root cause → fix for vLLM / SGLang bring-up on sm_86, CPU-offload MoE hosts, multi-GPU interconnect, and spec-decode / sampling / effort traps, each fix citing its evidence. Replaces `KERNEL_MATRIX.md`. |
| [`QUALITY_TEST.md`](QUALITY_TEST.md) | The quality-test harness and what it measures. |
| [`OFFLOAD_MATRIX.md`](OFFLOAD_MATRIX.md) | Sweeping **CPU-offloaded MoE** serving configs (llama.cpp forks only) — the 8 dimensions, the order to tune them in, and the traps that produce plausible wrong numbers. |
| [`BENCH_CARD.md`](BENCH_CARD.md) | The per-run `bench.sh` card — Snapshot (first numbers) and A/B (config change) templates, with the integrity checklist that catches plausible-but-wrong measurements. Also: which card fields `bench.sh` now auto-fills, and its capture knobs (`SERVER_LOG`, `ENDPOINT`, `STREAM_CALIB`). |
| [`RESULTS_CARD.md`](RESULTS_CARD.md) | The standard 3-panel format (Serving · Quality · Takeaways) for sharing a config's measured results. |
| [`ANNOUNCEMENT_TEMPLATE.md`](ANNOUNCEMENT_TEMPLATE.md) | The "we shipped X" Announcements-post skeleton that wraps a Results Card (intro+credits · Results Card · getting it · run it · credits). |
| [`STRUCTURED_COT.md`](STRUCTURED_COT.md) | The bounded-thinking / structured-CoT compose path. |
