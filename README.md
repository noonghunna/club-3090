# club-3090

**Recipes for serving LLMs locally on RTX 3090s** (and other NVIDIA cards): working compose configs,
patches and measured numbers, across vLLM, SGLang, QEngine, Strata, Project Maya, llama.cpp (mainline,
our moe-cache fork and PrismML's ternary build), ExLlamaV3, and two engines built for one model:
bucko-vllm and HyperQwen ([what each engine is for](docs/engines/README.md)). Pick a model for your card
count, launch it with one command, and get an OpenAI-compatible API.

It began as recipes for one model on vLLM and llama.cpp. As more engines appeared that could run the same
models on the same cards, it grew into an aggregator: one catalog of engines and recipes, launched with the
same commands and measured with the same scripts. **That lets you compare servings apples to apples.** Where
several engines run the same model, as with Qwen3.8-27B or Qwen4-35B-A3B, the speed prompts, the sampling and
the quality scenarios are the same for each, and [`BENCHMARKS.md`](BENCHMARKS.md) names the recipe and the rig
behind every result. Compare results from the same cards at the same power cap, and check the quant: engines
often need different ones.

Our Project Maya image carries Maya's Qwen4 and Mistral 5 Nano engines, under their own attribution licence: Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya · Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

> 📣 **The newest slugs, numbers and caveats are posted in [Announcements](https://github.com/noonghunna/club-3090/discussions/categories/announcements) first.** The repo docs catch up afterwards, so when a page here and an announcement disagree, the announcement is newer. The card pages below link each slug to its announcement thread.

## Pick your path

| You have / want | Start here |
|---|---|
| **1× RTX 3090** | [`docs/SINGLE_CARD.md`](docs/SINGLE_CARD.md): every single-card slug, what to pick, what to watch for |
| **2× RTX 3090** | [`docs/DUAL_CARD.md`](docs/DUAL_CARD.md): every dual-card slug, what to pick, what to watch for |
| **3 or more GPUs** | [`docs/MULTI_CARD.md`](docs/MULTI_CARD.md): the 3-, 4- and 8-card slugs, several copies vs one split |
| **New here** | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md): clone to first reply in about five minutes |
| **New to local AI** | [`docs/LOCAL_AI_PRIMER.md`](docs/LOCAL_AI_PRIMER.md): hardware, engines, model sizes and quants in plain English |
| **Your own model** | [`docs/BRING_YOUR_OWN.md`](docs/BRING_YOUR_OWN.md) (serve and validate it) · [`docs/PULL.md`](docs/PULL.md) (check any Hugging Face repo against your VRAM first) |
| **To measure a slug on your rig** | [`docs/RUN_EVALS.md`](docs/RUN_EVALS.md): quality and health checks, and how to post the results |
| **Something's broken** | [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) and the [`FAQ`](docs/FAQ.md) |
| **Self-host vs cloud APIs** | [`docs/COMPARISONS.md`](docs/COMPARISONS.md) |

Every measured result lives in [`BENCHMARKS.md`](BENCHMARKS.md). Terms like TPS, KV cache and MTP are
explained in the [`GLOSSARY`](docs/GLOSSARY.md); engines in
[`INFERENCE_ENGINES.md`](docs/INFERENCE_ENGINES.md); quant names in
[`QUANTIZATION.md`](docs/QUANTIZATION.md). The full docs index is [`docs/README.md`](docs/README.md).

## Quick start

Needs Linux (on Windows, set up [WSL2](docs/WSL_SETUP.md) first), Docker with the NVIDIA Container
Toolkit, and room on disk for the weights.

```bash
git clone https://github.com/noonghunna/club-3090.git && cd club-3090

bash scripts/setup.sh           # pick a model; downloads and SHA-verifies the weights
bash scripts/launch.sh          # pick a config for your GPUs; boots it and runs a quick check

# the launcher prints a test request for what you booted; for the Qwen3.6-27B dual default:
curl -sf http://localhost:8010/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-27b","messages":[{"role":"user","content":"Capital of France?"}],"max_tokens":200}'

bash scripts/switch.sh --list   # every config this machine can run (--all adds retired ones)
bash scripts/switch.sh <slug>   # switch to another one (🧪 slugs need --force)
bash scripts/update.sh          # later: pull the latest stack and re-run setup
bash scripts/settings.sh show   # your saved settings (model dir, tokens, …) and where each comes from
```

Settings you save (the weights dir, per-slug launch settings) live in `~/.config/club-3090/`, shared by every
checkout: [where settings live](docs/FAQ.md#where-are-my-settings-saved-and-how-do-i-change-one).
Upgrading from before v0.12.0? [What moved, and how to move yours](https://github.com/noonghunna/club-3090/discussions/1501).

Prefer a screen to the CLI? **`c3`** is a terminal cockpit for the same flow: browse the catalog,
serve with one key, watch GPUs and containers, run health checks. Install it with
`uv pip install -e tools/serve-cockpit` and run `c3`; details in
[`tools/serve-cockpit/`](tools/serve-cockpit/).

## Other hardware

The configs are hardware-class aware, and contributors have run them on 4090s, 5090s, A-series
cards and more: [Can I use a 4090?](docs/FAQ.md#can-i-use-a-4090-instead-of-a-3090) ·
[Can I use a 5090?](docs/FAQ.md#can-i-use-a-5090) · [`HARDWARE.md`](docs/HARDWARE.md) (card
classes, power limits, NVLink, PCIe).

## More than chat

**[Club 3090 AI Studio](docs/ai-studio/README.md)** adds open-weight image, video and audio
generation alongside a chat model, driven from Open WebUI. The image bundle is one command:
`bash scripts/setup-image-studio.sh`.

**[Uncensored models](docs/FAQ.md#can-i-run-a-model-uncensored).** On QEngine, a small steering vector stops a model from
refusing. It is off by default; turn it on or off per model in `c3` or with `switch.sh`.

## Where things live

```
models/<model>/<engine>/compose/<topology>/<quant>/<serving>.yml   one compose per slug
models/<model>/<engine>/patches/                                     vendored fixes for that engine
scripts/          setup, launch, switch, verify, bench, quality, report, update
docs/             the guides linked above
tools/            the c3 cockpit, kv-calc, chart and docs generators
BENCHMARKS.md     every measured row · CHANGELOG.md  what changed, dated
```

Engines and hardware are documented once, under `docs/`; everything specific to a model (quants,
quirks, recipes) sits under `models/<name>/`.

## Community

- 💬 **[Discord](https://discord.gg/gzdfjhj5yN)** — casual chat, hardware questions, share what you're running. Use for synchronous Q&A.
- 📋 **[GitHub Discussions](https://github.com/noonghunna/club-3090/discussions)** — async, searchable. Best for cross-rig benchmark drops, "should I tune X" type threads, and anything you want others to find via search.
- 🐛 **[GitHub Issues](https://github.com/noonghunna/club-3090/issues)** — bug reports, regression repros, concrete asks. Triage ladder in [FAQ](docs/FAQ.md#troubleshooting-ladder--boot-the-simplest-stack-first) before filing.

## Community projects

Projects in the club-3090 ecosystem maintained outside this repo:

- **[bpx03/QEngine](https://github.com/bpx03/QEngine)** — bpx03's C++/CUDA inference engines, one per model family, tuned for RTX 3090s (MIT). The club-3090 community is actively working with bpx03 to build and test it: members contribute code, report and trace bugs, measure new releases on their own rigs, and helped bring it to the RTX 40 and 50 series. club-3090's benchmark and quality tests are part of QEngine's own release tests. It is in the catalog too, as the `qengine/` slugs: [`docs/engines/QENGINE.md`](docs/engines/QENGINE.md).
- **[VykosX/club-3090-server](https://github.com/VykosX/club-3090-server)** — single-file installer adding a server-management layer on top of club-3090: browser admin panel on `:8008/admin`, OpenAI-compatible reverse proxy on `:8009` with multi-backend routing, GPU-aware multi-instance orchestration, fan/power controls, audit logs, and per-user API auth/quota. Headless Arch + Debian/Ubuntu friendly. Started 2026-05-05, AGPL-3.0; see [discussion #108](https://github.com/noonghunna/club-3090/discussions/108) for the announcement and current WIP status. **Not yet officially adopted** — listed here as a community pointer until it converges on a stable surface area.

If you've built something that integrates with club-3090 and you'd like a pointer added here, open a discussion.

---

## Credits

The stack stands on a lot of shoulders:

- **Qwen team** ([@Alibaba_Qwen](https://huggingface.co/Qwen)) — for the base models and the MTP head architecture
- **[vLLM project](https://github.com/vllm-project/vllm)** — the engine + active maintenance
- **[llama.cpp](https://github.com/ggerganov/llama.cpp)** — the alternative engine path
- **[@bpx03](https://github.com/bpx03)** — author of [QEngine](https://github.com/bpx03/QEngine), a set of C++/CUDA engines written for the RTX 3090 first, one per model family. Also for working in the open with this community: its fixes, bug reports and measurements go into QEngine's releases, with credit.
- **The other engine authors whose work the catalog serves as it is:** [Niko1221](https://github.com/Niko1221/Strata) (Strata), [mw00](https://github.com/mw00/project-maya) (Project Maya, a Strata fork), [DominikBucko](https://github.com/DominikBucko/qwen38-flash-next-2x3090) (bucko-vllm), [syv-ai](https://github.com/syv-ai/HyperQwen) (HyperQwen), [turboderp](https://github.com/turboderp-org/exllamav3) (ExLlamaV3, served by theroyallab's [TabbyAPI](https://github.com/theroyallab/tabbyAPI)) and [PrismML](https://github.com/PrismML-Eng/llama.cpp) (ternary llama.cpp). We pin their images, or build one from their release where they publish none; the engines are theirs.
- **Intel AutoRound** — quantization framework
- **[@paulp83](https://github.com/paulp83)** — the Blackwell reference rig. First full gate on native FP4 (Qwen3.6-27B NVFP4 TP=2 @262K: 168.0 / 215.7 decode, 91% NIAH at 240K, soak PASS), first NVFP4 validation on the 35B-A3B MoE, first Blackwell DiffusionGemma and Nemotron-75B runs, and the only **mixed-architecture** numbers anyone has contributed (5090 + 3090 Ti in one box) — a rig class we could not otherwise characterise.
- **[@henrykrinkle01](https://github.com/henrykrinkle01)** — raised the bar on how we *report* quality, not just what we measure. The [Results Card](docs/RESULTS_CARD.md) v2 quality table — per-pack dispersion and p50/p95 latency — is his format, adopted wholesale from [#770](https://github.com/noonghunna/club-3090/issues/770). Also the first cross-rig 8-pack on Qwen3.6-27B and still the only one running **both reasoning modes on one rig, one day, with repeats**, the finding that cli-40 variance is mode-dependent, and the custom-all-reduce-ON measurement on a working-P2P rig.
- **[@Hazelhof](https://github.com/Hazelhof)** — the 4× RTX 5080 rig: dozens of measured rows for QEngine and Project Maya on 16 GB Blackwell cards, and the studies of what [PCIe link speed](https://github.com/noonghunna/club-3090/discussions/2113) and [tensor-parallel width](https://github.com/noonghunna/club-3090/discussions/2117) cost on a four-card switch. Also fixes to `bench.sh`, `verify-full.sh` and the concurrency probe that make the numbers here more trustworthy, and code merged into QEngine itself.
- **[@eddietheengineer](https://github.com/eddietheengineer)** — the reasoning-effort data that the gateway and the agent setups read, the `club-live` route that follows whichever model is serving, and new slugs and pin updates for Strata, Project Maya, QEngine and llama.cpp. Also the same-rig [Strata vs QEngine comparisons](https://github.com/noonghunna/club-3090/discussions/1906), run on a mixed 3090 + 3090 Ti box.
- **All cross-rig contributors** — [@ampersandru](https://github.com/ampersandru), [@walmis](https://github.com/walmis), [@3dluvr](https://github.com/3dluvr), and the Reddit / X local-LLM community for benchmark data and bug reports.

---

## License

Apache 2.0. Do what you want with it. If you get better numbers on your rig — open an issue. If you add a new model with working configs — open a PR.
