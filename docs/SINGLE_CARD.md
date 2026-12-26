# One 3090 — what to run

For **one RTX 3090 (24 GB)**. Pick a slug from the table, launch it, and read the notes below
before you put an agent on it.

> 📣 **Newest first:** new slugs, numbers and caveats are posted in
> [Announcements](https://github.com/noonghunna/club-3090/discussions/categories/announcements)
> before this page catches up. Each slug below links the thread that introduced it.

## Pick a slug

**Quick picks** (2026-09-23):
- **Long context + vision on one card:** `llamacpp/mimo9b-single-vision` (MiMo 9B, ⚠️) or
  `llamacpp/qwen38-27b-single-iq4xs` (Qwen3.8-27B on q4_0 KV, 🧪). Both serve the full 262,144 tokens
  with vision and leave a second card free.
- **Gemma:** `vllm/gemma-12b-single-int8-mtp` (full context) or `vllm/gemma-26ba4b-single` (176K).
- **Qwen3.6-27B** on one card is `vllm/minimal`: 32K, no vision. For long context on Qwen3.6, use two
  cards ([DUAL_CARD.md](DUAL_CARD.md)).
- ⚠️ The **NVFP4** slugs don't run on a 3090: they need Hopper/Blackwell (sm 9.0+), and
  `vllm/qwen38-27b-single-nvfp4` needs a 32 GB card.

<!-- BEGIN GENERATED: slug-table single -->
| Model | Slug | Status | Max ctx | Compose | Announced in | Notes |
|---|---|---|--:|---|---|---|
| **DeepSeek-V4.1-Flash-1214 (MoE with Engram tables, vision)** | `strata-maya/deepseek41-flash-1214-single-maya-m` | 🐣 incubating | 262144 | [single/maya-m/dspark.yml](../models/deepseek-v4.1-flash-1214/strata-maya/compose/single/maya-m/dspark.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 166 GB |
|  | `strata-maya/deepseek41-flash-1214-single-maya-s` | 🐣 incubating | 262144 | [single/maya-s/dspark.yml](../models/deepseek-v4.1-flash-1214/strata-maya/compose/single/maya-s/dspark.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 142 GB |
|  | `strata-maya/deepseek41-flash-1214-single-maya-xs` | 🐣 incubating | 262144 | [single/maya-xs/dspark.yml](../models/deepseek-v4.1-flash-1214/strata-maya/compose/single/maya-xs/dspark.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 117 GB |
| **Gemma 4 12B (unified)** | `vllm/gemma-12b-single-int8-mtp` | ⚠️ caveats | 262144 | [single/autoround-int8/mtp.yml](../models/gemma-4-12b/vllm/compose/single/autoround-int8/mtp.yml) | [#412](https://github.com/noonghunna/club-3090/discussions/412) |  |
|  | `llamacpp/gemma-12b-single-q8kxl` | 🧪 experimental | 262144 | [single/unsloth-q8kxl/base.yml](../models/gemma-4-12b/llama-cpp/compose/single/unsloth-q8kxl/base.yml) | [#412](https://github.com/noonghunna/club-3090/discussions/412) |  |
|  | `vllm/gemma-12b-qat-w4a16-single` | 🧪 experimental | 262144 | [single/qat-w4a16/mtp.yml](../models/gemma-4-12b/vllm/compose/single/qat-w4a16/mtp.yml) | [#412](https://github.com/noonghunna/club-3090/discussions/412) |  |
| **Gemma 4 26B-A4B (MoE)** | `vllm/gemma-26ba4b-single` ⭐ | ⚠️ caveats | 176000 | [single/awq/int8.yml](../models/gemma-4-26b-a4b/vllm/compose/single/awq/int8.yml) | — |  |
| **GLM-5.3-Flash (320.76B MoE, Z.ai)** | `strata-maya/glm53-flash-single-maya-l` | 🐣 incubating | 131072 | [single/maya-l/base.yml](../models/glm-5.3-flash/strata-maya/compose/single/maya-l/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 148 GB |
|  | `strata-maya/glm53-flash-single-maya-m` | 🐣 incubating | 131072 | [single/maya-m/base.yml](../models/glm-5.3-flash/strata-maya/compose/single/maya-m/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 105 GB |
|  | `strata-maya/glm53-flash-single-maya-s` | 🐣 incubating | 131072 | [single/maya-s/base.yml](../models/glm-5.3-flash/strata-maya/compose/single/maya-s/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 87 GB |
| **Hy4-Flash (220B MoE, Tencent)** | `strata-maya/hy4-flash-single-maya-l` | 🐣 incubating | 262144 | [single/maya-l/mtp.yml](../models/hy4-flash/strata-maya/compose/single/maya-l/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 100 GB |
|  | `strata-maya/hy4-flash-single-maya-m` | 🐣 incubating | 262144 | [single/maya-m/mtp.yml](../models/hy4-flash/strata-maya/compose/single/maya-m/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 76 GB |
|  | `strata-maya/hy4-flash-single-maya-s` | 🐣 incubating | 262144 | [single/maya-s/mtp.yml](../models/hy4-flash/strata-maya/compose/single/maya-s/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 64 GB |
|  | `strata-maya/hy4-flash-single-maya-xs` | 🐣 incubating | 262144 | [single/maya-xs/mtp.yml](../models/hy4-flash/strata-maya/compose/single/maya-xs/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 52 GB |
| **Hy4.1-Flash (220B MoE, Tencent)** | `strata-maya/hy41-flash-single-maya-l` | 🐣 incubating | 262144 | [single/maya-l/dfly2.yml](../models/hy4.1-flash/strata-maya/compose/single/maya-l/dfly2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 100 GB |
|  | `strata-maya/hy41-flash-single-maya-m` | 🐣 incubating | 262144 | [single/maya-m/dfly2.yml](../models/hy4.1-flash/strata-maya/compose/single/maya-m/dfly2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 76 GB |
|  | `strata-maya/hy41-flash-single-maya-s` | 🐣 incubating | 262144 | [single/maya-s/dfly2.yml](../models/hy4.1-flash/strata-maya/compose/single/maya-s/dfly2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 64 GB |
|  | `strata-maya/hy41-flash-single-maya-xs` | 🐣 incubating | 262144 | [single/maya-xs/dfly2.yml](../models/hy4.1-flash/strata-maya/compose/single/maya-xs/dfly2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 52 GB |
|  | `strata/hy41-flash-iq2ch-single` | 🐣 incubating | 262144 | [single/angelslim-iq2ch/dfly2.yml](../models/hy4.1-flash/strata/compose/single/angelslim-iq2ch/dfly2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 64 GB |
| **Inkling-2-Mini (26B MoE, looped, Thinking Machines)** | `qengine/inkling-2-mini-single` | 🐣 incubating | 122848 | [single/nvfp4-mxfp8/dspark.yml](../models/inkling-2-mini/qengine/compose/single/nvfp4-mxfp8/dspark.yml) | — |  |
|  | `strata-maya/inkling-2-mini-single-ud-q4kxl` | 🐣 incubating | 262144 | [single/unsloth-ud-q4kxl/dspark.yml](../models/inkling-2-mini/strata-maya/compose/single/unsloth-ud-q4kxl/dspark.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) |  |
|  | `strata/inkling-2-mini-sq20-single` | 🐣 incubating | 262144 | [single/strata-sq20/base.yml](../models/inkling-2-mini/strata/compose/single/strata-sq20/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 12 GB |
|  | `vllm/inkling-2-mini-single-fast` | 🐣 incubating | 150000 | [single/nvfp4-mxfp8/dspark-fp8.yml](../models/inkling-2-mini/vllm-inkling/compose/single/nvfp4-mxfp8/dspark-fp8.yml) | — |  |
|  | `vllm/inkling-2-mini-single-max` | 🐣 incubating | 240000 | [single/nvfp4-mxfp8/fp8.yml](../models/inkling-2-mini/vllm-inkling/compose/single/nvfp4-mxfp8/fp8.yml) | — |  |
| **MiMo V2.6 Distill Qwen 9B (Xiaomi)** | `llamacpp/mimo9b-single-vision` ⭐ | ⚠️ caveats | 262144 | [single/bartowski-q8/full-vision.yml](../models/mimo-v2.6-9b/llama-cpp/compose/single/bartowski-q8/full-vision.yml) | — |  |
| **MiniMax-M3.1-Flash (428B MoE, MiniMax)** | `strata-maya/minimax31-flash-single-maya-s` | 🐣 incubating | 204800 | [single/maya-s/dspark.yml](../models/minimax-m3.1-flash/strata-maya/compose/single/maya-s/dspark.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 124 GB |
| **Muse-Glimmer 1.5 30B (Meta, dense, vision)** | `qengine/muse-glimmer-1.5-30b-single` | 🐣 incubating | 262144 | [single/meta-qat-int4/dflash2.yml](../models/muse-glimmer-1.5-30b/qengine/compose/single/meta-qat-int4/dflash2.yml) | — |  |
|  | `strata/muse-glimmer-1.5-30b-iq3s-single` | 🐣 incubating | 262144 | [single/ista-iq3s/dflash2.yml](../models/muse-glimmer-1.5-30b/strata/compose/single/ista-iq3s/dflash2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) |  |
| **NemoChonk-Nano-95B-A7B (Mistral 5 Nano, 95.2B-A7B MoE)** | `strata-maya/nemochonk-nano-95b-a7b-single-maya-l` | 🐣 incubating | 262144 | [single/maya-l/mtp.yml](../models/nemochonk-nano-95b-a7b/strata-maya/compose/single/maya-l/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 45 GB |
|  | `strata-maya/nemochonk-nano-95b-a7b-single-maya-m` | 🐣 incubating | 262144 | [single/maya-m/mtp.yml](../models/nemochonk-nano-95b-a7b/strata-maya/compose/single/maya-m/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 31 GB |
|  | `strata-maya/nemochonk-nano-95b-a7b-single-maya-s` | 🐣 incubating | 262144 | [single/maya-s/mtp.yml](../models/nemochonk-nano-95b-a7b/strata-maya/compose/single/maya-s/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 22 GB |
|  | `strata/nemochonk-nano-95b-a7b-iq3s-single` | 🐣 incubating | 262144 | [single/ista-iq3s/mtp.yml](../models/nemochonk-nano-95b-a7b/strata/compose/single/ista-iq3s/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 43 GB |
| **Qwen 3.6 27B** | `vllm/minimal` ⭐ | ✅ production | 32768 | [single/autoround-int4/minimal.yml](../models/qwen3.6-27b/vllm/compose/single/autoround-int4/minimal.yml) | [#733](https://github.com/noonghunna/club-3090/discussions/733) |  |
|  | `vllm/qwen-27b-single-nvfp4` | ⚠️ caveats | 65536 | [single/nvfp4/mtp.yml](../models/qwen3.6-27b/vllm/compose/single/nvfp4/mtp.yml) | [#608](https://github.com/noonghunna/club-3090/discussions/608) | needs sm 9.0+ (not a 3090) |
| **Qwen 3.6 35B-A3B (MoE)** | `vllm/qwen-35b-a3b-single-nvfp4` | ⚠️ caveats | 131072 | [single/nvfp4/fp8.yml](../models/qwen3.6-35b-a3b/vllm/compose/single/nvfp4/fp8.yml) | [#608](https://github.com/noonghunna/club-3090/discussions/608) | needs sm 9.0+ (not a 3090) |
|  | `vllm/qwen-a3b-preview-single` | 👁️ preview | 8192 | [single/autoround-int4/preview.yml](../models/qwen3.6-35b-a3b/vllm/compose/single/autoround-int4/preview.yml) | — |  |
| **Qwen 3.8 27B** | `llama-cpp-prism/qwen38-27b-single-ternary-mtp` | 🧪 experimental | 262144 | [single/prism-ternary-mtp/mtp.yml](../models/qwen3.8-27b/llama-cpp-prism/compose/single/prism-ternary-mtp/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) |  |
|  | `llamacpp/qwen38-27b-single-iq4xs` | 🧪 experimental | 262144 | [single/unsloth-iq4xs/q4kv-vision.yml](../models/qwen3.8-27b/llama-cpp/compose/single/unsloth-iq4xs/q4kv-vision.yml) | [#993](https://github.com/noonghunna/club-3090/discussions/993) |  |
|  | `llamacpp/qwen38-27b-swift15-iq3s-mtp` | 🧪 experimental | 262144 | [single/ukisai-swift15-gsq-rco-iq3s-mtp/base.yml](../models/qwen3.8-27b/llama-cpp/compose/single/ukisai-swift15-gsq-rco-iq3s-mtp/base.yml) | [#993](https://github.com/noonghunna/club-3090/discussions/993) |  |
|  | `sgl/qwen38-27b-single-fast` | 🧪 experimental | 262144 | [single/autoround-int4/mtp.yml](../models/qwen3.8-27b/sglang/compose/single/autoround-int4/mtp.yml) | [#1245](https://github.com/noonghunna/club-3090/discussions/1245) |  |
|  | `vllm/qwen38-27b-single-fast` | 🧪 experimental | 262144 | [single/autoround-int4/mtp.yml](../models/qwen3.8-27b/vllm/compose/single/autoround-int4/mtp.yml) | [#1024](https://github.com/noonghunna/club-3090/discussions/1024) |  |
|  | `vllm/qwen38-27b-single-nvfp4` | 🧪 experimental | 65536 | [single/nvfp4/mtp.yml](../models/qwen3.8-27b/vllm/compose/single/nvfp4/mtp.yml) | [#1024](https://github.com/noonghunna/club-3090/discussions/1024) |  |
|  | `llama-cpp-prism/qwen38-27b-single-ternary-pq2` | 🐣 incubating | 262144 | [single/prism-ternary-pq2/ternary.yml](../models/qwen3.8-27b/llama-cpp-prism/compose/single/prism-ternary-pq2/ternary.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) |  |
|  | `vllm-hyperqwen/qwen38-27b-single-ultrafast` | 🐣 incubating | 65536 | [single/hyperqwen-w4a16/dflash2.yml](../models/qwen3.8-27b/vllm-hyperqwen/compose/single/hyperqwen-w4a16/dflash2.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) |  |
| **Qwen3.8-Flash-Next (MoE, Qwen)** | `strata/qwen3.8-flash-next-iq3s-single` | 🐣 incubating | 131072 | [single/ista-iq3s/base.yml](../models/qwen3.8-flash-next/strata/compose/single/ista-iq3s/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 93 GB |
|  | `strata/qwen3.8-flash-next-swift15-abliterated-iq3s-single` | 🐣 incubating | 131072 | [single/sc117-swift15-abliterated-iq3s/base.yml](../models/qwen3.8-flash-next/strata/compose/single/sc117-swift15-abliterated-iq3s/base.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 93 GB |
| **Qwen4 35B A3B (MoE, hyper-connections, QSA indexer, PLE n-gram table)** | `qengine/qwen4-35b-a3b-single` | 🐣 incubating | 262144 | [single/qengine-int4-denseint8/mtp.yml](../models/qwen4-35b-a3b/qengine/compose/single/qengine-int4-denseint8/mtp.yml) | — | host RAM ≥ 30 GB |
|  | `qengine/qwen4-35b-a3b-single-autoround` | 🐣 incubating | 262144 | [single/autoround-int4-fp8ple/mtp.yml](../models/qwen4-35b-a3b/qengine/compose/single/autoround-int4-fp8ple/mtp.yml) | — | host RAM ≥ 30 GB |
|  | `strata-maya/qwen4-35b-a3b-single-ud-q4kxl` | 🐣 incubating | 262144 | [single/unsloth-ud-q4kxl/mtp.yml](../models/qwen4-35b-a3b/strata-maya/compose/single/unsloth-ud-q4kxl/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 10 GB |
|  | `strata/qwen4-35b-a3b-balanced-single` | 🐣 incubating | 262144 | [single/strata-balanced/mtp.yml](../models/qwen4-35b-a3b/strata/compose/single/strata-balanced/mtp.yml) | [#1700](https://github.com/noonghunna/club-3090/discussions/1700) | host RAM ≥ 34 GB |
|  | `vllm/qwen4-35b-a3b-single-fast` | 🐣 incubating | 200192 | [single/autoround-int4-fp8ple/humming-w8-mtp.yml](../models/qwen4-35b-a3b/vllm-qwen4/compose/single/autoround-int4-fp8ple/humming-w8-mtp.yml) | — | host RAM ≥ 8 GB |
| **thinkingcap-qwen4-35b-a3b** | `qengine/thinkingcap-qwen4-35b-a3b-single` | 🐣 incubating | 262144 | [single/autoround-int4-i8proj-fp8ple/mtp.yml](../models/thinkingcap-qwen4-35b-a3b/qengine/compose/single/autoround-int4-i8proj-fp8ple/mtp.yml) | — | host RAM ≥ 30 GB |

52 slugs. ⭐ = the model's default for this topology (`bash scripts/switch.sh <model>/default`). Generated from the registry by `tools/docs/slug_tables.py`; don't edit by hand.
<!-- END GENERATED: slug-table single -->

## Launch

```bash
bash scripts/setup.sh <model>            # first time: downloads the weights
bash scripts/switch.sh <slug>            # ✅ / ⚠️ slugs
bash scripts/switch.sh --force <slug>    # 🧪 / 🐣 slugs
bash scripts/switch.sh --list            # what your machine can run (--all adds retired slugs)
```

New to this? [GETTING_STARTED.md](GETTING_STARTED.md) walks through the first run.

## Before you rely on it

- **Agents that keep their context** (Cline, OpenCode, Roo, hermes and similar): single-card vLLM on
  Qwen3.6-27B (`vllm/minimal`) hits a cliff at ~21–26K accumulated tokens
  ([Cliff 2b](CLIFFS.md)). It's specific to single-card vLLM on Qwen3-Next models; the llama.cpp slugs
  and Gemma don't have it. For long Qwen3.6 agent sessions, use two cards.
- **Idle VRAM isn't peak VRAM.** `nvidia-smi` at boot doesn't show the prefill peak (another
  0.5–1.5 GB). If a slug boots and then dies on the first long prompt, lower `MAX_MODEL_LEN`, or
  `GPU_MEMORY_UTILIZATION` by 0.03.
- **Sharing the card with a desktop:** lower `MAX_MODEL_LEN` first; it's a clean KV cut.
  `GPU_MEMORY_UTILIZATION=0.80` is usually too low for vLLM's startup profiling.
- **Retired slugs still run.** `switch.sh --list --all` shows them and `--force` launches them,
  unmaintained. For example `llamacpp/default`: Qwen3.6-27B at 200K, immune to the cliff above.

## More

- **[Run the evals yourself](RUN_EVALS.md)**: measure a slug on your rig and post the numbers.
- [BENCHMARKS.md](../BENCHMARKS.md) (every measured row) · [CLIFFS.md](CLIFFS.md) ·
  [KV_MATH.md](KV_MATH.md) (predict VRAM before you boot) · [FAQ.md](FAQ.md) ·
  [HARDWARE.md](HARDWARE.md) · [PULL.md](PULL.md) (bring any Hugging Face model) ·
  [PODS.md](PODS.md) (two instances side by side)
- [SINGLE_CARD.history.md](SINGLE_CARD.history.md): the previous long version of this page, with the
  derivations and the numbers for retired slugs.
- Two cards → [DUAL_CARD.md](DUAL_CARD.md) · three or more → [MULTI_CARD.md](MULTI_CARD.md)
