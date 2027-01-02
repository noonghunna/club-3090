# FAQ

Common questions about club-3090. If your question isn't here, open a [GitHub Discussion](https://github.com/noonghunna/club-3090/discussions) — most things end up in this doc eventually.

## Quick links

- [Hardware](#hardware) — 4090/5090, NVLink, AMD, WSL2, dtype
- [Engine choice](#engine-choice) — Ollama, LM Studio, MTP vs EAGLE, [running a model uncensored](#can-i-run-a-model-uncensored)
- [Performance](#performance) — slow TPS, prefill cliffs
- [Settings](#where-are-my-settings-saved-and-how-do-i-change-one) — where they're saved, `settings.sh`, the old repo `.env`
- [Caches](#where-do-the-compile-caches-and-the-kv-disk-tier-go) — where the compile caches and the KV disk tier go, and how to move them
- [Troubleshooting ladder](#before-symptom-matching--boot-the-simplest-stack-first) — 5-step isolation from minimal to dual-turbo

---

## Hardware

### Can I use a 4090 instead of a 3090?

Yes. The 4090 (Ada, sm_89) is strictly better than 3090 (Ampere, sm_86) for everything we ship — same 24 GB VRAM envelope but better silicon. Cross-rig measurements:

- @laurimyllari Qwen3.6-35B-A3B ik `--fit` (Mudler APEX I-Compact): **205 / 256 TPS** ([discussion #241](https://github.com/noonghunna/club-3090/discussions/241))
- @laurimyllari Qwen3.6-27B `ik-llama/iq4ks-two-stage`: **82.5 / 120.9 TPS** (+39% narr / +24% code over 3090)

vLLM works cleanly on Ada.

**Watch out for the context derate.** A 24 GB 4090 carries more idle desktop + driver VRAM than a headless 3090, so single-card context ceilings land **~15–20% lower**. Observed: `long-text.yml` 180K → 90K, ik two-stage 200K → 160K, `dual-dflash-noviz` 200K → 180K. Start below the 3090 number and verify with `verify-stress.sh` (watch its ceiling VRAM-margin line).

**⚠ UPDATE 2026-07-27: `beellama/dflash` is no longer the default — the beellama engine is retired** (all its slugs deprecated; Anbeeld closed the DFlash VRAM-regression report #98 as won't-fix, and the pin was unmaintained). ⚠️ **Superseded 2026-08-12:** `ik-llama/iq4ks-mtp` has itself been retired, along with every llama.cpp single-card qwen slug. The single-card Qwen3.6-27B slug is now **`vllm/minimal`** (32K ctx, no vision). The Ada gibberish below is still off the default path. Historical context: beellama's DFlash speculative path returns gibberish (`//////`) on sm_89 — reproduced on a 4090 in [#693](https://github.com/noonghunna/club-3090/issues/693) (the same weights serve fine under mainline llama.cpp and ik-llama on the same rig, so it's the DFlash path, not your setup). Until it's fixed, use **`ik-llama/iq4ks-mtp`** (keeps spec-dec via MTP, which works on Ada) or **`llamacpp/default`**, and pin your choice so `launch.sh` doesn't re-select the broken default:

Tracking + status: the beellama row in [`UPSTREAM.md`](UPSTREAM.md).

The composes don't currently inject Ada-specific FP8-native-compute defaults — vLLM auto-detects most of it, but the explicit-flag path is tracked in [#246](https://github.com/noonghunna/club-3090/issues/246).

### Can I use a 5090?

Yes — the 32 GB envelope unlocks single-card configs the 3090 can't fit, and the Blackwell sm_120 Tensor Cores add native FP4 compute (the first consumer arch where 4-bit is a hardware feature, not just storage). Cross-rig measurements:

- @apnar Gemma 4 31B `dual.yml`-shape forced TP=1: **159.67 / 215.10 TPS** (+46% narr / +51% code over 2× 3090 TP=2 on the same model)
- @apnar Gemma 4 31B `dual-dflash.yml` forced TP=1: **150.40 / 261.06 TPS**
- @efschu Qwen3.6-27B `dual-dflash.yml`-shape forced TP=1: **126.53 / 200.11 TPS** (highest single-card code TPS on the matrix)
- @paulp83 Qwen3.6-27B NVFP4 dual TP=2 at 262K: **168.0 / 215.7 decode TPS**, 91% NIAH at 240K, soak PASS (#849, 2026-08-02) — first full gate on native FP4

**What works on Blackwell (sm_120):**

- **AutoRound INT4 / AWQ / GPTQ** — same as every other arch, fully validated. The Marlin pad overlay we retired (upstream #45295 in v0.24.0+) was an sm_86-only fix; Blackwell uses CUTLASS Machete natively.
- **NVFP4 weights** — native Tensor Core path on all Blackwell. We ship `vllm/qwen-27b-single-nvfp4` (single-card, ⚠️ Production w/ caveats) and `vllm/qwen-27b-dual-nvfp4` (dual TP=2, ⚠️ Production w/ caveats) for Qwen3.6-27B. The native CUTLASS path needs sm 9.0+; older cards fall back to the slower Marlin W4A16 route.
- **FP8 weights** — native on sm_89+ via DeepGEMM. FP8 KV is storage-only on consumer Blackwell (no FA3 or trtllm-gen FMHA build for sm_120), same as Ada and Ampere.
- **32 GB headroom** — clears Ampere boot OOMs (e.g. Gemma 4 single-card configs that don't fit on 24 GB).

**What doesn't work on stock vLLM (and workarounds):**

- **NVFP4 KV** crashes on stock vLLM (#43562) — the trtllm-gen FP4 FMHA has no sm_120 build. A community FA2+XQA route reaches real FP4 KV on patched images (#44851, #49011, #46329), measured at 1.6× the fp8 KV pool with no decode cost — but it requires a locally patched image and a V-scale write fix. Stay on `fp8_e4m3` KV for stock pins.
- **MTP × hybrid-GDN spec-decode** has an open crash class (#50021) that hits on 5090 across NVFP4 and W4A8 alike. Mitigation: `SPEC=off` (disables the MTP drafter). v0.26.0 predates the fix.
- **SymmMem communicator** explicitly rejects sm_120 — falls back to PYNCCL. No functional impact on our PCIe-only topologies.
- **DeepGEMM** has no FP4 recipe on consumer Blackwell (sm_120/121) — `VLLM_USE_DEEP_GEMM=0` may be needed for some fp8 paths.

**Known failure modes on dual 5090:**

- NVFP4 compose exit 137 during inference — Marlin GEMM `aten::empty` allocation failure inside compiled graph (likely NVFP4 + Marlin kernel incompatibility on sm_120).
- W4A8 soak test VRAM exhaustion — both cards saturated (32 GB each), engine crash mid-decode. Only ~1.8 GB free per GPU after boot.

**The 5090 is a first-class hardware profile** (`rtx-5090`) in the launcher — it gets its own envelope, concurrency ceiling, and P2P handling. The `dual/nvfp4/mtp.yml` compose was authored blind (on the sm_86 maintainer rig via Marlin fallback) and community-validated on 2× 5090 in August 2026.

The composes don't currently auto-select Blackwell-specific FP4 compute paths on stock pins — the FA2+XQA route and #46329 remain patch-image experiments. Track upstream issues: [#43562](https://github.com/vllm-project/vllm/issues/43562), [#46329](https://github.com/vllm-project/vllm/issues/46329), [#50021](https://github.com/vllm-project/vllm/issues/50021) + [`UPSTREAM.md`](UPSTREAM.md). Numbers from your rig are valuable: use the [Numbers from your rig](https://github.com/noonghunna/club-3090/issues/new?template=numbers-from-your-rig.yml) issue template.

### Do I need NVLink?

No. Our dual-card configs don't depend on it: they run over PCIe, and the vLLM and SGLang ones detect NVLink at boot when a bridge is fitted ([HARDWARE.md → NVLink](HARDWARE.md#nvlink)). NVLink helps dual-card TPS, but requiring it would exclude most consumer rigs. Custom all-reduce isn't fixed in the composes either: `scripts/detect_nvlink.sh` turns vLLM's on over NVLink or a driver-confirmed PCIe P2P grant (SGLang's only over a full NVLink mesh) and keeps it off otherwise, and `DISABLE_CUSTOM_ALL_REDUCE=1` is an opt-in override that drops only the kernel. The reference rig has run two RTX 3090s on a 4-slot NVLink bridge since 2026-11-25 and keeps that override set in its own settings by the maintainer's choice. (If you *do* want to squeeze more out of the PCIe bus without NVLink — enabling P2P on a patched driver — see [PCIE_P2P.md](PCIE_P2P.md).)

### What dtype/quant should I pick for my GPU?

Depends on the arch. The short version:

- **Ampere (3090/A100, sm_80/86)** → AutoRound INT4 weights + TQ3 / INT8 PTH / fp8 KV (fp8 KV works but is software-emulated). The primary target of this stack.
- **Ada (4090/L40, sm_89)** → same as Ampere + you get a real FP8 hardware path for KV.
- **Hopper (H100, sm_90)** → FP8 weights + FP8 KV on the transformer engine.
- **Blackwell consumer (5090, sm_120)** → AutoRound INT4 today; NVFP4 / MXFP* when the kernels mature.
- **Pre-Turing (V100, 10x0)** → llama.cpp only — vLLM needs sm_75+.

Full hardware-acceleration matrix (which dtypes/quants run on Tensor Cores natively vs in software, per GPU class) at [DTYPE_MATRIX.md](DTYPE_MATRIX.md), including the weight-only vs weight+activation axis and the NVFP4 / MXFP4 / FP6 Blackwell additions.

### How do I turn the speculative-decoding drafter off?

`SPEC_N=0`, on every compose that ships a drafter:

```bash
SPEC_N=0 bash scripts/switch.sh vllm/dual    # drafter off
SPEC_N=6 bash scripts/switch.sh vllm/dual    # depth 6 instead of this compose's default
```

`SPEC=off` does the same thing and is kept as an alias, so older notes and
existing `.env` files keep working. A non-numeric `SPEC_N` is a hard boot error
rather than a silent fall back to "off" — a typo can never quietly leave the
drafter running, nor quietly disable it.

It works on **every engine** — vLLM, mainline llama.cpp, ik-llama, beellama and
llamacpp-club3090 — despite each using a different drafter grammar underneath.

On the llama.cpp side `SPEC_N=0` **removes** the drafter flags rather than setting
the count to zero, and that distinction is worth real memory: llama.cpp at
`--spec-draft-n-max 0` stops drafting but still builds the draft context (and still
loads an external draft GGUF when one is named). Measured 2026-08-15 on Qwen3.8-27B
at 131K / q8_0 KV (the then-shipped IQ4_NL artifact — the `llamacpp/qwen38-27b-single-iq4xs`
slug now ships q4_0 / 262K / vision), 1× 3090: **21,444 MiB with the drafter on vs
20,174 MiB with `SPEC_N=0`** — 1,270 MiB that zeroing the count would have left
allocated.

This is worth stating plainly because turning the drafter off is the documented
mitigation for [vllm#50021](https://github.com/vllm-project/vllm/pull/50021), and
until 2026-08-18 the knob was **not** uniform: composes read `SPEC`, `SPEC_N`,
`SPEC_N_MAX`, `NUM_SPEC_TOKENS`, `MTP_DRAFT_N_MAX` or `DRAFT_N_MAX` depending on
vintage, and ten hardcoded the drafter with no runtime escape at all — their header
told you to delete a line from the YAML. Applying the wrong variable produced a
healthy-looking server with the drafter still running.
`scripts/tests/test-spec-toggle-contract.sh` enforces the single contract now, by
running each entrypoint and inspecting the argv the engine would actually receive.


### What is the W4A8 knob and should I turn it on?

W4A8 runs **int8 activations on the int4 weights**. It is **on by default** on the Qwen3.8-27B and
ThinkingCap-Qwen3.8 AutoRound vLLM tiers (`vllm/qwen38-27b-*-fast`, `-superfast`, `-ultrafast` and
the `thinkingcap38-27b-*` twins). Set `W4A8=0` for 16-bit activations:

```bash
W4A8=0 bash scripts/switch.sh --force vllm/qwen38-27b-dual-fast   # --force: the tier is experimental
```

Measured on the reference dual-3090 on vLLM v0.34.0 (`dual-fast`, one boot per arm, 2026-11-17):
prefill **2,555 / 1,626 tok/s** at 10K / 90K with W4A8, against 1,476 / 1,114 without; decode about
level. Leave it on unless you are chasing a quality difference.

From vLLM v0.34.0 W4A8 runs on `--quantization humming`, because that release removed Marlin's
8-bit activations. `VLLM_MARLIN_INPUT_DTYPE` is no longer used, and v0.34.0 refuses to start if it
is set at all. The Qwen3.6-27B composes (`vllm/dual`, `vllm/minimal`) dropped their W4A8 opt-in
with that pin. History: [QUANTIZATION.md](QUANTIZATION.md) "W4A8" and discussion #609.

### My AWQ / FP8 model errors on `--kv-cache-dtype fp8` — why, and what do I use?

You'll see `ValueError: fp8_e5m2 kv-cache is not supported with fp8 checkpoints`. It fires for any **compressed-tensors** checkpoint (AWQ, FP8-weight, INT8-weight): vLLM won't pair fp8 KV with a compressed-tensors-loaded model, and the guard triggers whether you pass `--quantization compressed-tensors` or let it auto-detect (it keys off the *detected* method, not the flag). It is **not** about a real fp8 weight — a pure-int4 AWQ trips it too.

Use **`--kv-cache-dtype int8_per_token_head`** instead: same ~1 byte/token, **native in stock vLLM ≥ v0.22.0** (no overlay) for standard models like Qwen, and it sidesteps the guard. (`auto_round` / GPTQ checkpoints are *not* affected — they take fp8 KV fine, which is why `vllm/dual` runs it.) **Gemma-4** is the one model that *does* need an overlay (#40391) for int8-PTH, because its interleaved head dims break KV page-size unification. Full picker: [DTYPE_MATRIX.md](DTYPE_MATRIX.md).

### Does this work on AMD / Intel / Apple Silicon?

vLLM: NVIDIA-only (CUDA). llama.cpp: yes — pick the right Docker image (`ghcr.io/ggml-org/llama.cpp:server-rocm` for AMD, `:server` for CPU-only, or build from source for Apple Silicon). Update the `image:` line in the compose. The flags (`--ngl`, `-fa on`, `--cache-type-k q4_0`) work identically across backends.

### Does this work on Windows / WSL2?

Yes — both engines work on WSL2. Make sure GPU passthrough is set up (`nvidia-smi` works inside WSL). Native Windows (no WSL): vLLM doesn't support it, and **club-3090's scripts/composes don't run there either** (bash + Docker + Linux paths) — only the *upstream* llama.cpp binary works, by hand. For club-3090's tooling on Windows, use WSL2 (see [WSL_SETUP.md](WSL_SETUP.md)).

> **Setting up from scratch?** Start with the step-by-step [WSL2 setup guide](WSL_SETUP.md) (install → driver → `.wslconfig` RAM → Docker → ext4/CRLF gotchas → weights → boot). The rest of this answer is the **runtime tuning** that guide links back to.

**WSL2 adds ~1.3 GiB of invisible GPU overhead** — the Windows display driver, CUDA runtime, and WDDM reserve VRAM that `nvidia-smi` doesn't report at idle but is locked once a container starts. On a 24 GB card that leaves you with **~22.7 GB usable** instead of 24 GB.

**Dual-card vLLM**: mostly unaffected. Each card runs at ~17 GB with ~7 GB headroom — 1.3 GB overhead is noise.

**Single-card vLLM**: if the compose's `GPU_MEMORY_UTILIZATION` default is above 0.94 (its header says; the higher defaults assume headless Linux), launch it with `GPU_MEMORY_UTILIZATION=0.94 bash scripts/switch.sh <slug>`. Set it per launch rather than saving it: a saved value applies to every vLLM compose, and most default lower. The combined WSL2 settings are below and in the [HARDWARE.md WSL2 section](HARDWARE.md#note-for-wsl2--windows-users).

**Single-card llama.cpp / ik_llama**: this is the gap. llama.cpp composes allocate by fixed sizes, not a utilization ratio, so there's no `GPU_MEMORY_UTILIZATION` knob to dial. The shipped defaults are tight for headless Linux:

| Compose | Default ctx | Total VRAM | Headroom on Linux | Headroom on WSL2 | Status |
|---|---|---|---|---|---|
| `llamacpp/mtp` | 262K | 22.5 GB | ~1.5 GB | **~0.2 GB** | ❌ will OOM |
| `llamacpp/mtp` | **131K** | 20.0 GB | ~4.0 GB | **~2.7 GB** | ✅ safe |
| `llamacpp/mtp-vision` | 160K | 22.3 GB | ~1.7 GB | **~0.4 GB** | ⚠️ marginal |
| `llamacpp/mtp-vision` | **131K** | ~21 GB | ~3.0 GB | **~1.7 GB** | ✅ safe |
| `ik-llama/iq4ks-mtp` | 262K | 20.6 GB | ~3.4 GB | **~2.1 GB** | ✅ safe |
| `ik-llama/iq4ks-mtp-vision` | 160K | ~21 GB | ~3.0 GB | **~1.7 GB** | ✅ safe |

**Fix**: on WSL2, lower the context for the mainline llama.cpp composes:

```sh
# llamacpp/mtp — drop to 131K for WSL2 headroom
CTX_SIZE=131072 UBATCH_SIZE=1024 docker compose -f models/qwen3.6-27b/llama-cpp/compose/single/unsloth-q4km/mtp.yml up -d

# llamacpp/mtp-vision — drop to 131K
CTX_SIZE=131072 UBATCH_SIZE=1024 docker compose -f models/qwen3.6-27b/llama-cpp/compose/single/unsloth-q4km/mtp-vision.yml up -d
```

The ik_llama composes (IQ4_KS quants are smaller, ~15.1 GB weights) fit at defaults on WSL2.

**Other WSL2 gotchas** (all documented in [HARDWARE.md](HARDWARE.md#note-for-wsl2--windows-users)):

1. **TDR timeout** — Windows force-resets the GPU after 2 seconds of kernel time. Long-context prompts trigger this. Fix: extend TDR to 60s via registry.
2. **PyTorch `expandable_segments` crash** — `device not ready` at `gptq_marlin_repack` on some WSL2 drivers. Fix: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, which `setup.sh` saves to your settings when it detects WSL2 (unless you've already set `PYTORCH_CUDA_ALLOC_CONF`).
3. **GDN activation spike** — OOM at ~50-65K tokens on reduced-VRAM rigs. Fix: `VLLM_ENFORCE_EAGER=1` (vLLM only, ~20-30% TPS cost).

The three together for vLLM single-card on WSL2:

```sh
# saved: applies to every vLLM launch on this machine (setup.sh already saves
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False when it detects WSL2)
bash scripts/settings.sh set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,max_split_size_mb:512

# per launch: only for a compose whose default is above 0.94; eager costs ~20-30% TPS
GPU_MEMORY_UTILIZATION=0.94 VLLM_ENFORCE_EAGER=1 bash scripts/switch.sh <slug>
```

Older versions of this answer said to put these in `models/qwen3.6-27b/vllm/compose/.env`, a file nothing reads. If you have one, move its lines into your [settings](#where-are-my-settings-saved-and-how-do-i-change-one) and delete it.

---

## Engine choice

Different trades. vLLM is faster (51-89 TPS depending on config) and has full feature support (vision · tools · MTP spec-decode · streaming · reasoning). As of 2026-04-30 PM **Cliff 1 (25K tool prefills) is closed**. ⚠️ **As of 2026-05-05 Cliff 2 (>50K single-prompts) regressed under Genesis v7.72.2** — PN59 streaming-GDN was advertised as the structural fix but doesn't engage on the chunked-prefill code path that 24 GB single-card configs are forced to take. Filed at [Sandermage/genesis-vllm-patches#22](https://github.com/Sandermage/genesis-vllm-patches/issues/22). For >50K single-prompt or full-262K cold context, **llama.cpp single (~21 TPS, no cliffs at 262K) or vLLM dual TP=2 (88-127 TPS, 262K verified at 237K) are the safe paths**. Current picks per card count: [SINGLE_CARD.md](SINGLE_CARD.md) · [DUAL_CARD.md](DUAL_CARD.md).

### Why not Ollama?

Ollama wraps llama.cpp with a different model registry and slightly easier UX. It's fine for chat. Two reasons we don't ship it:
1. Ollama doesn't expose all llama.cpp flags we need (`--cache-type-k q4_0`, `--mmproj`, `--spec-type ngram-mod`, custom `--parallel`).
2. Ollama's model registry doesn't have the exact Unsloth GGUF quants we ship (UD-Q3_K_XL).
You can run Ollama against an Unsloth GGUF manually, but at that point you've reimplemented our llama.cpp compose with a different wrapper.

### Why not LM Studio?

LM Studio is GUI-driven and great for hobbyist use. We ship CLI/Docker because:
- Reproducibility — pinned image SHAs make exact bench runs across machines possible
- Headless deployment — homelab racks, dev backends
- Tool-call extraction across both engines on this exact model is non-trivial; LM Studio's defaults haven't been validated

Use LM Studio if you prefer a GUI and don't need the engineering. Use this repo if you want a tested config that another club-3090 user can match exactly.

### Why MTP and not EAGLE?

We tried EAGLE — it's blocked on Qwen3-Next (the family Qwen3.5/3.6 belong to) by DeltaNet hybrid attention's lack of KV rollback support in vLLM/SGLang. MTP works because it's a different protocol (multi-token prediction at draft-head level, not a separate draft model). See [INTERNALS.md "Speculative decoding"](../models/qwen3.6-27b/INTERNALS.md) for the full forensic chain. **Re-test triggers:** if vllm#39931 lands or DeltaNet rollback support arrives upstream, EAGLE becomes viable again.

### The model I want isn't in the supported list — can I still run it?

Yes, if it's a **safetensors** repo. As of v0.8.0, `scripts/pull.sh <org/Model> --profile-like vllm/minimal --dry-run` evaluates *any* safetensors HF repo against this stack's KV math — no download — and tells you honestly whether it fits and at what confidence. Drop `--dry-run` (add `--yes`) and, if it passes the gates, it downloads, generates a minimal compose, and boots it. Non-fits stop with a precise reason, not a crash. Full guide: [docs/PULL.md](PULL.md). One heads-up: many common archs (e.g. `Qwen2ForCausalLM`) stop at `needs-trust-remote-code-ack` on the first try even with `--dry-run` — add `--trust-remote-code` (after checking what code the repo runs) to clear it. Limits: safetensors + vLLM only; GGUF / `.bin` repos abort at derive as `unsupported-format` (not a crash) — see next Q.

### Can I run a model uncensored?

Yes. On **QEngine** you don't need another model: a small steering vector (1.4 MB at most) stops the model you already have from refusing, and you can turn it off again. It works on every model we serve there: Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, ThinkingCap-Qwen4, Muse-Glimmer 1.5 30B, Inkling-2-Mini, NemoChonk-Nano-95B-A7B and DeepSeek-V4.1-Flash-1214.

You need the model's QEngine weights and its vector, a separate small download. Then turn the vector on and launch.

**In c3**, on the Catalog tab, with the slug selected:

1. No weights yet? `⏎` opens the download card. Press `v` there to add the vector, then `⏎` to download both.
2. Press `V` for the slug's vectors. `d` downloads one, `⏎` turns it on (and downloads it if you don't have it yet), `o` turns it off.
3. Launch the slug: `⏎`, then `⏎` again.

**With the scripts**, for Qwen4 on one card:

```bash
bash scripts/setup.sh qengine/qwen4-35b-a3b-single                                        # 1. the model, if you don't have it
bash scripts/steering.sh list qengine/qwen4-35b-a3b-single                                # 2. which vector fits, and is it on disk
bash scripts/steering.sh get qengine/qwen4-35b-a3b-single                                 # 3. download the vector
bash scripts/switch.sh --set qengine/qwen4-35b-a3b-single STEERING=qwen4-35b-a3b-refusal  # 4. turn it on
bash scripts/switch.sh --force qengine/qwen4-35b-a3b-single                               # 5. launch

bash scripts/switch.sh --unset qengine/qwen4-35b-a3b-single STEERING                      # off again, from the next launch
```

If you skip step 3, the launch downloads the vector. `setup.sh` also offers it when the model's download ends. It is saved next to your weights, in `$MODEL_DIR/qengine-vectors`. Qwen3.8-Flash-Next needs no download: its vector (`refusal_projection`) comes with QEngine.

c3 and the scripts share one saved setting, and a change applies from the next launch. In our test of 40 harmful prompts, seven of the eight models went from refusing nearly all of them to refusing 0 to 2; Qwen3.8-27B still refused 16. It is off unless you turn it on. It removes a safety behaviour, so you are responsible for what the model writes with it on.

Every option, and how to give only some of your clients the steered model: [QENGINE.md → Activation steering](engines/QENGINE.md#activation-steering). On other engines, use an abliterated version of the model: [BRING_YOUR_OWN.md](BRING_YOUR_OWN.md#c--swap-a-curated-model-for-a-fine-tune--abliterated-variant----reuse-its-compose).

### Why not GGUF on vLLM for this model?

Multiple gates blocked. Qwen3.6-27B GGUF on vLLM hits a chain of "fixed but-not-quite" issues — multimodal config routing, ParallelLMHead skip, the `Qwen35TensorProcessor._reverse_reorder_v_heads` weight loader producing garbage output on the 27B layout (transformers PR #45283 only validated on 0.8B). Tracked in [INTERNALS.md](../models/qwen3.6-27b/INTERNALS.md#qwen36-27b-gguf-on-vllm). Use llama.cpp for GGUF on this model. **Note (v0.8.0):** `pull` evaluates *safetensors* repos only — GGUF→llama.cpp is **not** served via `pull` (it stays the curated/manual path; cross-engine generation is deliberately deferred). A GGUF/`.bin` repo aborts cleanly at the deriver stage as `unsupported-format` (the message is generic — it does not yet say "GGUF, use llama.cpp"; a clearer message is a tracked v0.8.1 follow-up), not a crash.

### Why AutoRound INT4 not GPTQ / AWQ?

AutoRound (Lorbus) gave us +9% TPS over AWQ on this model. GPTQ has a similar quality bar but the AWQ + DFlash path failed (pad-Marlin × aux-layer interaction). AutoRound + Genesis + MTP is the production-validated path. AWQ is documented as a fallback for users who can't use AutoRound.

---

## Image & video generation

### Can I generate images or video on the rig?

Yes — but **not through the LLM stack.** The text models (Qwen3.6 / Gemma) and even **Qwen3-Omni generate text/speech only** (Omni adds *speech*, not images). For image/video **generation**, use **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** — the mature diffusion runtime (GGUF / NF4 / fp8 quants, LoRA, ControlNet, day-0 model support) — on a **free card** (these models want a dedicated 24 GB GPU, not co-residence with an LLM; see the next Q). For a unified UI, **[Open WebUI](https://github.com/open-webui/open-webui)** can drive both: chat against the LLM endpoints **and** trigger image gen via a ComfyUI backend.

Open-weight models that fit one 3090 (run in ComfyUI): **FLUX.1-dev** (Q8 — aesthetic benchmark), **Qwen-Image** (best text-in-image), **FLUX.2-klein-4B** / **Z-Image-Turbo** (lighter/faster), **HiDream-I1**, **Ideogram-4** (top open quality, ~whole card). Video: **Cosmos3-Nano** / **LTX-2** are feasible on one card; **Wan2.2** / **HunyuanVideo-1.5** are tight. Worked-out shortlist + VRAM sizes: [`models/qwen3-omni-30b-a3b/vllm-omni/README.md`](../models/qwen3-omni-30b-a3b/vllm-omni/README.md).

**Turnkey path:** the **[AI Studio](ai-studio/README.md)** bundle wires this up for you — `gpu-mode ai-studio` (or `bash scripts/setup-image-studio.sh`) brings up ComfyUI (both cards) + the qwen director + Open WebUI as the front end. It's **one scene** with image / video / audio **lanes** you pick in OWUI — image/music/SFX render on GPU0, video splits across both cards. See [`ai-studio/README.md`](ai-studio/README.md).

### Why does my image model OOM even though the transformer quant is small?

The **text encoder.** Image models bundle a big one — FLUX.1 → T5-XXL (~5–8 GB), FLUX.2-klein / Z-Image → Qwen3-4B (~8 GB), Ideogram-4 → Qwen3-VL-8B, FLUX.2-*dev* → Mistral-3-24B. A "4 GB" transformer GGUF can still need **12–16 GB** once the encoder + VAE + activations load. **Always size the full pipeline, not just the transformer.** GGUF shrinks only the transformer; the encoder needs separate quant or CPU offload. (For diffusion, GGUF **Q5/Q6 ≈ near-lossless**, and FLUX-class tolerates Q4 well.)

---

## Performance

### Why is single-card TPS lower than I expected?

Look at the measured rows in [BENCHMARKS.md](../BENCHMARKS.md) — single-card vLLM is 51-55 TPS narrative / 67-70 code at 48K, which beats most consumer-3090 numbers we've seen reported. If you're seeing materially lower, the most common causes are:
1. Power cap < 230 W (this rig benches at 230 W; 280 W gives ~+5%, 350 W ~+10%)
2. Wrong compose for your prompt shape (use the `tq3-mtp.yml` 48K single-card default for chat — don't pick `long-vision.yml` if you don't need 198K)
3. Engine-pin drift — bumping the vLLM pin between bench runs can move acceptance length. Pin the engine and re-bench both arms in the same session.

### My TPS is ~5× lower than the table and there is no error — what happened?

You are almost certainly running a **speculative-decoding compose whose draft model was never
downloaded.** vLLM does not fail in this case: it **silently falls back to baseline decode** and
serves normally, just far slower. Reported by
[@lolren in #18](https://github.com/noonghunna/club-3090/discussions/18#discussioncomment-16787831),
where a DFlash compose ran at ~25 TPS instead of ~125.

```bash
# Fetch the draft model the compose expects, then reboot the slug:
WITH_DFLASH_DRAFT=1 bash scripts/setup.sh qwen3.6-27b
```

Confirm the drafter actually attached — the boot log names it, and an accept-length line appears
once it has served traffic:

```bash
docker logs <container> 2>&1 | grep -iE 'speculative|draft|acceptance'
```

⚠️ This failure mode is **generic to any external-drafter config**, not specific to one compose:
a missing draft model produces a working server at a fraction of the advertised throughput with no
error anywhere. If your numbers are off by a large multiple and nothing is logged, check this first.

### Which sampler values matter, and which one will silently ruin output?

Every Qwen3.6-27B compose ships `temperature 0.6 · top_p 0.95 · top_k 20 · min_p 0.0` — Qwen's own
precise-coding profile, and also the MTP-accept-sweep winner (a tighter distribution raises draft
acceptance). For long agentic *reasoning*, the card's general-task profile is `temperature 1.0`
(same top_p/top_k/min_p) — set `TEMP=1.0` or send it per-request.

⚠️⚠️ **`min_p` must stay `0.0` in every mode.** A non-zero min-p floor (e.g. `0.75`) collapses the
distribution and **traps reasoning models in repetition loops**. It looks like a reasonable quality
knob and it is not — never set it.

Best practice is to let the agent/harness set temperature per task rather than relying on the server
default: a coding agent, a planning loop and a summarizer each want different sampling, and only the
calling harness knows which is running. The compose default is a coding-biased fallback for clients
that send nothing.

**Qwen3.8-27B and ThinkingCap** are different: the card has one row for thinking on and one for
thinking off, the composes serve the thinking row, and the thinking-off row's `presence_penalty: 1.5`
can only come from the client. The values, and what omp, pi, Hermes Agent and Claude Code actually
send, are in [CODING_AGENTS.md → Sampling](CODING_AGENTS.md#sampling).

### My TPS dropped after switching to 198K context. Why?

It shouldn't, much — we measured 50.93 TPS narr at 192K vs 50.53 at 32K (within variance) on `long-vision.yml` pre-fix; the new 198K + 0.98 config is in the same range. If it dropped a lot, you're probably actually decoding *into* a long ctx (not just having KV pool reserved). Loaded-context decode is 2-4× cold short-prompt decode on any LLM. The TPS chart number is short-prompt cold; loaded numbers are in [BENCHMARKS.md](https://github.com/noonghunna/club-3090/blob/master/CHANGELOG.md).

### What's a "prefill cliff"?

VRAM-related OOM during prompt processing on single-card vLLM. Two cliffs documented:
- **Cliff 1** — historical: FFN intermediate buffer (`SiluAndMul` output, 138 MiB at `max_num_batched_tokens=4128 × intermediate_size=17408 × 2 bytes`) fresh-allocated per layer. Plus a related FA2 softmax_lse cap-leak ([Dao-AILab/flash-attention#1011](https://github.com/Dao-AILab/flash-attention/issues/1011)). **Closed as of 2026-04-30 PM** on the variants that shipped at the time, via a mix of upstream fixes and a since-retired patch tree. The composes named in that fix history are archived; the mechanism writeup is what carries forward. Full diagnostic: [docs/CLIFFS.md](CLIFFS.md).
- **Cliff 2** — DeltaNet GDN forward OOM at ~50-60K single-prompt regardless of mem-util. ⚠️ **Regressed under Genesis v7.72.2** (2026-05-05): PN59 streaming-GDN was advertised as the structural fix but doesn't engage on the chunked-prefill code path 24 GB single-card configs are forced to take. `long-text.yml` / `long-text-no-mtp.yml` / `long-vision.yml` may OOM at >50K single-prompt context. Filed at [Sandermage/genesis-vllm-patches#22](https://github.com/Sandermage/genesis-vllm-patches/issues/22) with reproducer + 4 fix proposals; pending Sander review. **Workarounds**: dual-card TP=2 (`dual.yml` / `dual-turbo.yml` — verified at 237K) or llama.cpp single-card (262K, different engine, no Cliff 2b). Tracked in [UPSTREAM.md](UPSTREAM.md).

For the full deep dive — empirical bisection, root-cause walk-through, who-can-fix-it landscape, and what we could do at any difficulty level — see [docs/CLIFFS.md](CLIFFS.md).

### vllm#40914 keeps coming up — what is it?

Sandermage's K+1 verify routing PR for TurboQuant spec-decode. We tested a local post-#41434 rebase on 2026-05-11 and it is **not** enough for our Qwen3.6-27B Genesis-free TQ+MTP path: MTP acceptance becomes perfect, but long-context recall corrupts into repeated tokens and tool/multi-turn paths regress. Removing the overlay is better, but TQ3/TQ4/k8v4 + MTP still fail needle recall.

The working paths today are `dual/autoround-int4/tq3-nomtp.yml` without Genesis, or Genesis-backed TQ+MTP with P67/P67b. Treat #40914 as adjacent upstream work, not a shippable closure for this stack.


### INT8 PTH gives me 150 TPS single-stream but doesn't scale with concurrency — is that a bug?

Not a bug — it's the canonical signature of `int8_per_token_head` quantization. INT8 PTH stores a separate scale per (token, head) pair, so at single-stream the dequant is cheap; at concurrency the per-token-head scale-lookup + dequant becomes a serialization point. fp8 has a single global scale, so dequant is essentially free regardless of how many concurrent streams are decoding. This is why INT8 PTH lands high on single-stream throughput but stays flat as you add concurrent requests, while fp8 starts lower per-stream but scales near-linearly.

This shows up clearly in the head-to-head matrix on dual-3090:

- **INT8 PTH** (`dual/autoround-int4/int8.yml`) — 85 narr / 121 code TPS single-stream, 605K KV pool / 2.31× concurrency at 262K, p50 decode TPS stays near baseline at concurrency (no aggregate lift)
- **fp8 default** (`dual/autoround-int4/fp8-mtp.yml`) — lower per-stream but scales to ~9× concurrency at 262K, aggregate throughput goes up almost linearly with stream count

So pick by workload: INT8 PTH if you want max single-stream TPS and don't need many concurrent users; fp8 if you want aggregate throughput across many streams.

⚠️ **The TQ3 + MTP path that used to be the "both" answer is retired.** It reached 89 / 119 TPS single-stream *and* a 1.22M KV pool (4.66× concurrency) on a PCIe dual-3090, but it depended on a third-party patch tree that is no longer used here, and its composes are in `compose/_archive/`. For high concurrency today, use `vllm/qwen-35b-a3b-dual` — the MoE holds flat to N=16 where the dense 27B knees at N=2.

If your numbers on the same compose look different from ours by >15%, the most likely sources of the gap are: power cap (370W vs 290W = ~10-15%), vLLM nightly (pre-#41434 was ~15% slower on Qwen3-Next due to GPU↔CPU syncs in attention), Genesis patches loaded vs not (~10-15% via P67 + PN12 + PN25 on Qwen3-Next), MTP `n` value, or the prompt shape. Run `bash scripts/rebench-full.sh` to capture the canonical 5-phase numbers and we can compare apples-to-apples — see the [Numbers from your rig](https://github.com/noonghunna/club-3090/issues/new?template=numbers-from-your-rig.yml) issue template to share them back.

If you're running an OpenAI-compatible endpoint that **isn't** one of our pre-baked Docker composes — `llama-swap`, `ramalama`, a host-build `llama-server`, `ik_llama.cpp`, raw vLLM, etc. — pass it explicitly:

```bash
bash scripts/rebench-full.sh \
  --url http://HOST:PORT \
  --model 'served-model-name' \
  --engine vllm|llama-cpp|sglang|other
```

The chained scripts run in host-only mode (no `docker logs` / `docker inspect` scrapes) when `--url` is set, so the entire suite works against any OpenAI-API endpoint.

### How do I serve multiple coding agents concurrently — and what total throughput can I expect?

Use **vLLM** (llama.cpp is single-user-oriented: `-np` splits the KV pool statically; vLLM continuous-batches). Two knobs:

1. **`MAX_NUM_SEQS`** — the concurrent-stream cap. Every vLLM compose accepts it as an env override: `MAX_NUM_SEQS=8 bash scripts/switch.sh <slug>`. It's a *cap, not a reservation* — raising it is ~free when streams are idle.
2. **Context vs concurrency** — the KV pool is shared: N streams × per-stream context must fit it. Drop `MAX_MODEL_LEN` if you want more streams instead of depth.

**Pick the model by architecture, not size.** Measured on the reference rig (2× 3090, `concurrency-probe.sh`, 2026-07-10):

| shape | dense 27B (`vllm/qwen-27b-dual-fast`, MTP n=3) | MoE 35B-A3B (`vllm/qwen-35b-a3b-dual`, MTP off) |
|---|---|---|
| agent ctx (16K in / 256 out), decode-aggregate | peaks **~104 tok/s @ N=2**, collapses to ~54 by N=8 | **~250–270 tok/s flat N=2→16** (still clean at 16) |
| generation (0.5K in / 800 out), aggregate | **211 tok/s** @ N=8 | **~1,037 tok/s** @ N=16 (92.8 tok/s *per stream*, 99.4% retention, 0 leak) |

Why: the A3B MoE has **3B active params** (cheap decode → the batching knee sits far higher) and hybrid-attention **tiny KV** (~a fraction of the dense 27B's per token → many more streams fit). The dense 27B stays the single/dual-agent *quality* pick; for **3+ concurrent agents, serve `vllm/qwen-35b-a3b-dual` with `MAX_NUM_SEQS` raised**.

Three caveats: aggregate numbers are **summed across streams** — a single request never sees them (per-stream *falls* as N rises); at long agent contexts throughput becomes **prefill-bound** (end-to-end generated tok/s is nearly flat in N — batching buys utilization/latency-hiding, not more generated tokens); and for agents run **thinking-OFF** (tool-call accuracy) and mind Cliff 2 on single-card vLLM (`docs/CLIFFS.md`).

Measure your own rig (live server, no reboot): `bash scripts/concurrency-probe.sh --sweep`. That walks N × ctx (1K–32K, clipped to your KV pool and served slots), early-stops a ctx row when a rung fails, and prints a club-3090 card. The older reboot-per-N envelope knee is still `SWEEP="2 4 8 16" SLUG=<slug> URL=http://localhost:<port> bash scripts/concurrency-probe.sh`.

### Which KV-cache quant should I use? (`q4_0` / `q5_0` / `turbo3` / `fp8`)

KV-cache quant trades **quality ↔ context ceiling ↔ a little speed**, and the metric that matters is **tail precision** (99.9th-percentile KL divergence), not perplexity — the worst 0.1% of positions are exactly where quantization breaks JSON keys, closing braces, and tool-call grammar. [Anbeeld's KV-quant long-context benchmarks](https://anbeeld.com/articles/kv-cache-quantization-benchmarks-for-long-context) measured this on **Qwen3.6-27B / single RTX 3090 — the same model + GPU as this stack**:

| K / V | % of bf16 KV | tail precision | use |
|---|---:|---:|---|
| `q8_0` / `q6_0` | 47% | 94.3% | best you'd actually run |
| `q5_0` / `q5_0` | 34% | 93.2% | quality default (coding / agents / JSON) |
| `q5_0` / `q4_1` | 33% | 92.7% | VRAM-constrained quality |
| **`q4_0` / `q4_0`** | **28%** | **88.9%** | **shipped default — favors max context** |
| `turbo3_tcq` | 20% | 81.6% | extreme context only — visible loss on structured output |
| `turbo2` | 14% | 54.4% | last resort (no code / JSON / math) |

Two takeaways: **(1) K is the sensitive cache** — keep K higher and starve V (`q5_0`/`q4_1` beats symmetric `q4_1` at the same size); **(2) turbo/TCQ only pays at 2–3 bit** — at 4+ bits scalar `q4_0`/`q5_0` wins, and turbo3 is *not* quality-neutral (the TurboQuant paper's "neutral at 3.5 bits" is a perplexity-average claim; the tail disagrees).

**On this stack:** the llama.cpp / ik_llama composes default to `q4_0` (max context — the per-token loss is small *on average*, but meaningful on the tail for structured output). If you serve **coding / agent / tool-calling** traffic, bump quality with the `KV_TYPE` override (a variable set in your shell wins over your saved settings):

```bash
KV_TYPE=q5_0 bash scripts/switch.sh --force llamacpp/mtp     # ~93% tail vs q4_0's ~89%, at some context cost
```

On vLLM, `turboquant_3bit_nc` is the long-context default; where context allows, prefer `fp8_e5m2` (≈ q8-tier tail) via `KV_CACHE_DTYPE`.

**Caveat:** a `verify-stress` 7/7 pass (incl. the 91K needle) does **not** certify KV-quant tail-safety — synthetic needle retrieval is blind to this drift (see [docs/CLIFFS.md](CLIFFS.md)). The gap also **grows at longer context**, so the choice matters more the bigger your prompts.

---

## Community

### Where can I ask quick questions or hang out with other users?

- **Discord** — [discord.gg/gzdfjhj5yN](https://discord.gg/gzdfjhj5yN). Synchronous, casual; good for "I'm stuck, can someone eyeball this" type questions.
- **GitHub Discussions** — [discussions tab](https://github.com/noonghunna/club-3090/discussions). Searchable, async, links cleanly to issues/PRs. Best for cross-rig bench drops, longer threads worth preserving.
- **GitHub Issues** — [issues tab](https://github.com/noonghunna/club-3090/issues). Bug reports + regression repros only — please use the [triage ladder](#before-symptom-matching--boot-the-simplest-stack-first) before filing.

## Setup

### How do I test my own compose or model on my rig?

You don't need the catalog — serve any safetensors repo (`scripts/pull.sh`) or a GGUF you already have (copy the closest `ik-llama`/`llama.cpp`/`beellama` compose), tune it with the fast scripts (`verify-full` / `verify-stress` / `bench.sh` / `quality-test --full|--medium`), then run the full `rebench-full` gate. Single-or-dual, any engine. Full walkthrough + a tuning guide (context ceiling, NIAH, KV quant, MTP/DFlash n-sweeps): **[Bring your own model or compose](BRING_YOUR_OWN.md)**.

### How do I pick the right model + variant?

For a first install, run `bash scripts/setup.sh` with no model argument in a normal terminal. It opens a hardware-aware model picker, marks Qwen / Gemma / Both as eligible or not for your detected GPUs, then continues into the existing download flow.

After setup, run `bash scripts/launch.sh`. The wizard asks which model (filtered to what you've downloaded), then which GPU(s) to use, auto-picks TP for homogeneous sets (PP for heterogeneous), filters variants by hardware fit, shows a per-card VRAM projection from `tools/kv-calc.py` for the suggested default, then boots and runs `verify-full.sh`. Power-user forms still work: `bash scripts/setup.sh qwen3.6-27b`, `bash scripts/launch.sh --variant vllm/dual`, partial flags like `bash scripts/launch.sh --model qwen3.6-27b --gpus 0,1` (skips prompts), `--tp 4 --pp 2` to override parallelism, plus `setup.sh --help` / `launch.sh --help` for the full flag list. This wizard covers the **curated catalog**; for a model *not* in the catalog (any safetensors HF repo), use `scripts/pull.sh` instead — see [docs/PULL.md](PULL.md).

### How do I switch to / try a different model?

Two parts: *what's available* and *what happens if I don't have it yet.*

**List what your machine can run.** `bash scripts/switch.sh --list` prints the variants runnable on *this* box — generated live from the compose registry (the single source of truth), then filtered to the topologies your GPU count supports (1 GPU → single-card configs only; 2 → single + dual; 4+ → everything) and to the configs your cards are big enough for (a compose's `Requires-min-vram-gb` against your smallest card). It prints a one-line note when it hides anything; add `--all` (`bash scripts/switch.sh --list --all`, or `--list-all`) to see every variant regardless of GPU count or card size. Detection fails open — if it can't tell how many GPUs you have, or how big they are, it shows everything.

**Switch to one you've already downloaded.** Either re-run the wizard (`bash scripts/launch.sh`, which filters the menu to models present in `MODEL_DIR` and verifies the boot), or go direct by slug:

```bash
bash scripts/launch.sh --variant vllm/dual      # boots + runs verify-full.sh
bash scripts/switch.sh vllm/qwen-27b-dual-max    # stateless: down the old, up the new
```

`launch.sh` wraps `switch.sh` and then `verify-full.sh`; `switch.sh` is the bare down-old/up-new if you just want the swap.

**Don't know which slug?** `bash scripts/switch.sh --list` shows what fits your machine. (The wizard you get from a bare `bash scripts/launch.sh` only knows Qwen3.6-27B and Gemma 4 31B.)

(The `vllm/default` and `<model>/default` shortcuts were removed on 2026-12-28, with `--set-default`. They only covered a few older models. A leftover `CLUB3090_DEFAULT_…` setting does nothing; `bash scripts/settings.sh unset <KEY>` removes it.)

**If the weights aren't downloaded, it does NOT auto-pull — by design.** Pointing `launch.sh` / `switch.sh` at a model you don't have stops with a hint instead of silently fetching 20+ GB:

```
[launch] ERROR: <model> is not installed under <MODEL_DIR>.
[launch]        Run: bash scripts/setup.sh <model>
```

Downloading is a deliberate, separate step:

- **Curated catalog model** → `bash scripts/setup.sh <model>` (grabs the right weights + patches, then verifies).
- **A safetensors HF repo our generator can handle** → `bash scripts/pull.sh <org/Model> --profile-like <a-registry-key>`. It evaluates *any* safetensors repo against our arch support + KV math (add `--dry-run` for evaluate-only, no download) and — **only if it clears every gate** (architecture supported → compose-emittable → fits your GPUs) — downloads and boots it. Anything that doesn't clear them stops with a precise reason, not a crash. Full guide: [docs/PULL.md](PULL.md).

**Scope — this is not a "run any weights/quant" runner.** These scripts serve the stack's **supported models**: the curated catalog (`setup` / `switch` / `launch`), plus — via `pull` — **safetensors** repos whose **architecture our generator supports** (vLLM only). Outside that, they won't boot the model; they tell you honestly instead of half-running it:
> - **GGUF / `.bin` repos** are not served by these scripts — use llama.cpp manually (see [The model I want isn't in the supported list](#the-model-i-want-isnt-in-the-supported-list--can-i-still-run-it)). `pull` aborts such repos at the deriver as `unsupported-format`.
> - **Unsupported architectures / quants** (safetensors but outside the patch matrix) stop at a derive/eligibility gate with a structured reason — they are evaluated, never silently run.

See also [How do I pick the right model + variant?](#how-do-i-pick-the-right-model--variant) for the first-install wizard, and [The model I want isn't in the supported list](#the-model-i-want-isnt-in-the-supported-list--can-i-still-run-it) for the pull-gate in depth.

### `bash scripts/setup.sh qwen3.6-27b` is downloading 20+ GB. Where does it go? / Can I put models on a different drive?

Yes. The knob is `MODEL_DIR`, with **four ways** to set it (priority order):

1. **`MODEL_DIR` env var in your shell** — takes precedence over everything:
   ```bash
   export MODEL_DIR=/mnt/your-second-drive/models
   bash scripts/setup.sh qwen3.6-27b
   ```
2. **Your saved settings** — `bash scripts/settings.sh set MODEL_DIR=/mnt/your-second-drive/models` saves it in `~/.config/club-3090/club3090.env`, which the launchers, c3 and every checkout of the repo read ([where settings live](#where-are-my-settings-saved-and-how-do-i-change-one)). c3's **`[S]` Settings** writes the same setting. A `MODEL_DIR` in an old repo-root `.env` still works; it's read after the saved settings.
3. **Interactive prompt** — `bash scripts/setup.sh` with nothing set first asks which model to download, then offers three model-dir choices: in-repo default, `~/models`, or custom path. Then it asks "Save `MODEL_DIR=/your/path` to your club-3090 settings (…/club3090.env) so we skip this next time?" — say `Y` and every later `setup.sh` / `launch.sh` / `switch.sh` run uses it.
4. **Silent fallback** — `<repo>/models-cache/`. Functional but pollutes the git tree; not recommended.

A saved path is used exactly as written, so give the full path (`/data/models`, never `~/models` or `$HOME/models`).

Every script that touches model paths reads from the same `MODEL_DIR` (and from a second folder, if you [set one](#can-i-keep-models-on-two-disks)). The compose YAMLs' volume mount is `${MODEL_DIR:-...}:/root/.cache/huggingface` — once set, every container reads + writes there.

**HF env-var integration** — we don't directly respect `HF_HOME` / `HF_HUB_CACHE` because we mount a host directory INTO the container's `/root/.cache/huggingface`, not the host's HF cache. The internal layout inside `MODEL_DIR` matches HF's repo-cache convention (`<MODEL_DIR>/<repo-subdir>/`), so models downloaded by `setup.sh` are byte-compatible with anything that reads HF's local cache layout. Two clean workarounds if you already have an HF cache you want to reuse:
- Set `MODEL_DIR=$HF_HOME/hub`
- Or symlink between them

**On Windows / WSL2** — same mechanism. Docker Desktop handles path translation. Use Windows paths (`D:\models`) from PowerShell or WSL paths (`/mnt/d/models`) from WSL. If you flip between Linux and Windows on the same rig, point `MODEL_DIR` at a drive both OSes can see — the model files themselves are OS-agnostic.

### Can I keep models on two disks?

Yes. Keep `MODEL_DIR` as it is and name the second folder in `MODEL_DIR_2`:

```bash
bash scripts/settings.sh set MODEL_DIR_2=/mnt/disk2/models   # the full path of a folder that exists
bash scripts/weights.sh folders                              # both folders, free space, and what is where
```

c3 has the same setting: **`[S]` Settings → Second models folder**. To stop using it, `bash scripts/settings.sh unset MODEL_DIR_2`.

**How it works.** Every script and c3 look for a model in `MODEL_DIR` first, then in `MODEL_DIR_2`. At launch the container gets each model from the disk it is on. Nothing records where a model is, so you can move one from one folder to the other and launch it as before. One model's folders can be split over the two disks (the weights on one, the drafter on the other).

| You want to | Do this |
|---|---|
| download a new model | `bash scripts/setup.sh <model>` as always. It goes to `MODEL_DIR`, or to `MODEL_DIR_2` when only that disk has the room |
| choose the disk yourself | `DOWNLOAD_TO=second bash scripts/setup.sh <model>` (or `first`) |
| move a model to the second disk | stop it first, then `mv /your/model-dir/<folder> /mnt/disk2/models/` |
| move it back | stop it first, then `mv /mnt/disk2/models/<folder> /your/model-dir/` |
| delete a model, on either disk | `bash scripts/weights.sh remove <slug> --dry-run` shows what would go and what else uses it; without `--dry-run` it asks, then deletes |

Good to know:
- When both folders have a copy of a model, the one in `MODEL_DIR` is used, unless it is incomplete and the other one isn't.
- Move whole folders. A launch also finds single files of one model on different disks, but `weights.sh` and c3 then show that model as incomplete.
- Nothing is moved for you, and a launch writes nothing into either folder.
- If the second disk isn't mounted, models on it refuse to launch and say so. Models on the first disk still work.
- The two folders must be separate: neither may be inside the other.
- A `docker compose up` you run by hand looks only in `MODEL_DIR`. Start models on the second disk with `switch.sh` or c3.
- A one-off run with another `MODEL_DIR` in the shell doesn't use the saved `MODEL_DIR_2`.

### Where are my settings saved, and how do I change one?

In **`~/.config/club-3090/`** (`$XDG_CONFIG_HOME/club-3090/` if you set `XDG_CONFIG_HOME`, or any directory you name in `CLUB3090_CONFIG_DIR`). `setup.sh`, `launch.sh`, `switch.sh`, `report.sh`, `gpu-mode` and c3 all read the same files, from every checkout of the repo:

| File | Holds | Saved there by |
|---|---|---|
| `club3090.env` | settings: `MODEL_DIR`, `MODEL_DIR_2`, your per-model thinking choice (`CLUB3090_THINKING_<MODEL>`: `on`, `off` or `inherit`, saved by `[T]` in c3's serve dialog), knobs such as `NVLINK_MODE` or `DISABLE_CUSTOM_ALL_REDUCE`, the AI Studio's `LANIP` / `COMFYUI_ROOT` / `COMFYUI_OUTPUT_DIR` / `STUDIO_DIRECTOR_DEVICE` | `settings.sh set`; `setup.sh` (the model-dir prompt, and the [WSL2 fix](#does-this-work-on-windows--wsl2)); `switch.sh --set-default`; c3's `[S]` Settings and `[T]`; the AI Studio setup |
| `secrets.env` (mode 0600) | tokens and keys: `HF_TOKEN`, the gateway key `LITELLM_MASTER_KEY`, the keys your own gateway routes use | `settings.sh set` (a token- or key-like name goes here on its own); c3's `[S]` Settings (the HF token); `gateway-key.sh rotate` ([the gateway key](CODING_AGENTS.md#the-gateway-key)) |
| `slugs.json` | settings for one slug (row 2 of the table below) | `switch.sh --set <slug>`; c3's Launch settings form (`E`) |
| `litellm/config.local.yaml` | your own gateway routes: a cloud endpoint, a private service ([routes of your own](CODING_AGENTS.md#routes-of-your-own)) | you, starting from `services/litellm/config.local.yaml.example` |

```bash
bash scripts/settings.sh show                    # every setting, its value and where it comes from (secrets hidden)
bash scripts/settings.sh get MODEL_DIR           # one setting's effective value
bash scripts/settings.sh set NVLINK_MODE=force_off OFFLINE=1
bash scripts/settings.sh set HF_TOKEN=hf_xxx     # goes to secrets.env
bash scripts/settings.sh unset NVLINK_MODE       # removes it from both files and from the repo .env
bash scripts/settings.sh path                    # where the files are
```

**Which value wins**, highest first:

| | Source | Applies to |
|---|---|---|
| 1 | a variable set in your shell (`KV_TYPE=q5_0 bash scripts/switch.sh …`, or `export`ed), even an empty one | that command, or that shell |
| 2 | the slug's own setting (`switch.sh --set <slug> KEY=VALUE`, saved in `slugs.json`) | that slug's launches through `switch.sh` (so `launch.sh` and c3 too) |
| 3 | the model's thinking pin, `CLUB3090_THINKING_<MODEL>=on` or `off` (c3's `[T]`), which sets `ENABLE_THINKING` | that model's launches through `switch.sh` |
| 4 | `club3090.env` | every launch |
| 5 | `secrets.env` | every launch |
| 6 | the repo-root `.env` (where settings used to live) | launches from that checkout |
| 7 | the compose file's own default (`${VAR:-default}`) | — |

- **Settings for one slug** (row 2): `bash scripts/switch.sh --set <slug> KEY=VALUE` saves one, `--unset <slug> KEY` removes it, and `--explain <slug>` shows every value with the row it came from. In c3, select the slug on the Catalog tab and press **`E`**. Only the launch knobs that slug's compose reads can be set this way (today `KV_OFFLOAD_GB`, `KV_OFFLOAD_DISK`, `KV_OFFLOAD_DISK_GB`, `ENABLE_THINKING`, `REASONING_EFFORT`, `SPEC_N` and, on QEngine, `STEERING`), and a bad value is refused before the running slug is stopped. An empty shell value turns a saved one off for a single launch: `KV_OFFLOAD_GB= bash scripts/switch.sh <slug>`. `gpu-mode`'s model modes run the compose directly, so rows 2 and 3 don't apply to them.

- **A change applies at the next launch.** A running container keeps the values it started with.
- **Values are taken literally.** `$HOME`, `${VAR}` and a leading `~` are not expanded, so write the full path; the launchers warn when a saved value contains one. `set` refuses a value that bash, docker compose and systemd would read differently (quotes, `$`, a backslash, ` #`).
- **Still using the repo-root `.env`?** It keeps working, read last. `bash scripts/settings.sh migrate` copies every setting in it into your settings (`--dry-run` first shows what it would copy). It never changes or deletes `.env`, and skips a key you've already saved. From then on, change those settings with `settings.sh set`: editing `.env` no longer changes a migrated key, because your saved copy wins. Once `settings.sh show` lists nothing from the repo `.env`, you can delete it. The same command copies your own gateway routes (`services/litellm/config.local.yaml`) and the keys they use (`services/litellm/local.env`) out of the checkout; both keep working until you do, and it says which repo files you can then delete. You don't have to remember any of this: while something is still only in the checkout, `switch.sh`, `launch.sh`, `gpu-mode` and c3 say so **once** (and again only if a new key lands there), and re-running `setup.sh` in a terminal offers to copy it for you. The v0.12.0 announcement walks through the whole move: [#1501](https://github.com/noonghunna/club-3090/discussions/1501).
- **A `.env` in `models/<model>/<engine>/compose/` is never read.** Older docs suggested one for WSL2; docker compose only looks for `.env` in the compose file's own directory (`<topology>/<quant>/`). Move its lines with `settings.sh set` and delete it.
- **Running `docker compose` yourself** skips all of this. Pass what you need on the command line (`MODEL_DIR=/path/to/models docker compose -f …`), or hand compose all your settings the way the launchers resolve them: `envf="$(bash scripts/settings.sh compose-env-file)"; docker compose --env-file "$envf" -f … up -d; rm -f "$envf"` (a 0600 temp file, secrets included; `club3090.env` on its own would miss `secrets.env`, the repo `.env` and your shell).
- **One checkout that should run differently, or a `~/.config` you sync between machines?** Export `CLUB3090_CONFIG_DIR=/some/other/dir` for it. `MODEL_DIR` and the GPU knobs belong to one machine, and `secrets.env` shouldn't travel.
- **Filing a bug?** `report.sh` includes a Settings section, with secrets redacted.

### Where do the compile caches and the KV disk tier go?

vLLM compiles kernels the first time it starts (a few minutes) and keeps them, so later starts are quicker. The launchers keep that compile cache in **`~/.cache/club-3090/<engine image>/`**: one folder per engine image, shared by every checkout of the repo and every model that runs that image. A different image, or the same tag pulled again to a new version, gets its own folder. The KV-offload disk tier (`KV_OFFLOAD_DISK=1`) goes in **`~/.local/share/club-3090/kv-offload/`**.

| Setting | Moves | Default |
|---|---|---|
| `CLUB3090_CACHE_DIR` | the compile caches | `$XDG_CACHE_HOME/club-3090`, else `~/.cache/club-3090` |
| `CLUB3090_DATA_DIR` | the KV disk tier's default home | `$XDG_DATA_HOME/club-3090`, else `~/.local/share/club-3090` |
| `KV_OFFLOAD_DIR` | the KV disk tier itself | `<data dir>/kv-offload` |

- **Both are on your home filesystem by default.** One image's compile cache can reach tens of GB (22 GB for the Qwen3.8 composes in one checkout on the reference rig), and vLLM's KV disk tier has no size cap. If your home partition is small, move them to a bigger disk: `bash scripts/settings.sh set CLUB3090_CACHE_DIR=/data/club-3090-cache KV_OFFLOAD_DIR=/data/kv-offload`.
- `bash scripts/settings.sh caches` lists each folder with its size, and the free space where the disk tier is.
- **Older versions kept these inside the repo** (`models/<model>/vllm/cache/` and `kv-offload/`). They are no longer used. `bash scripts/settings.sh caches --remove-legacy` removes them after asking. Folders docker created as root can only be deleted by root; the command prints the `sudo rm -rf` line for those.
- **Running `docker compose up` yourself?** With nothing set, a compose still uses the in-repo folders, as before. To use the shared ones, export the two lines `python3 scripts/lib/engine_cache.py prepare --compose <file>` prints (it creates the folders too), or launch through `switch.sh`.

### How do I keep my install up-to-date?

Run `bash scripts/update.sh`. It does the safe sequence:

1. Refuses if your tree has uncommitted edits — `git status` shows you what to commit/stash first. (We don't clobber the rare user who's tweaked a compose locally.)
2. `git pull --ff-only origin master` — no merge commits, no rebase ambiguity. If your branch has diverged, you'll get a clear pointer to resolve manually.
3. Re-runs `bash scripts/setup.sh <slug>` for the slug each running club-3090 container was launched as (its `club3090.slug` label), which re-fetches any missing weights for that slug and its companions. With nothing running, or only a container started without the label, it skips this step and says so.
4. Tells you the exact `bash scripts/switch.sh <slug>` that restarts what's running — doesn't auto-restart, so you can A/B old-vs-new before bringing the new variant up.
5. Reports any **running support service** (Open WebUI, LiteLLM, Qdrant, SearXNG, spark-dashboard) whose image is behind the version the pull just pinned. Those never move on their own — `switch.sh`, reboots and `docker restart` all keep the old image — so run **`gpu-mode upgrade`**: it recreates only the running services that are behind, and backs up Qdrant's volume and Open WebUI's chats to `backups/` first (both migrate forward and can't be rolled back; `--no-backup` skips that). `gpu-mode status` shows the same drift any time. Any mode that starts Open WebUI or Qdrant on a different version than last time also backs its data up first ([below](#open-webui-changed-version-how-do-i-go-back)).

Flags:
- `--dry-run` — shows what would happen without changing anything.
- `--force` — re-runs `setup.sh` even when up-to-date (e.g. after you hand-edited the Genesis tree and want it re-pinned).
- `bash scripts/update.sh <slug>` (or a model name, or `MODEL=<model>`) — checks that slug's or model's weights instead of what's running.

You'll usually find out you're behind before you ask: `launch.sh` and `switch.sh` both run `preflight_repo_drift` at boot, which soft-warns when your local HEAD is behind `origin/master`, with the commit count + last-fetch age + the one-line fix. Opt out via `PREFLIGHT_NO_FETCH=1` for offline rigs.

⚠️ Historically a second drift mode existed — a vendored patch tree pinned separately from the repo, which produced wispborne's `_register_op_once` crash ([#32](https://github.com/noonghunna/club-3090/issues/32)). That tree is retired and no shipped compose loads it, so `update.sh` is now the only sync you need.

### Open WebUI changed version. How do I go back?

A newer Open WebUI can convert its database the first time it starts, and the older one then refuses to start on it. So `gpu-mode` saves your chats, accounts, settings and uploads to `backups/open-webui-data-<date>.tar.gz` before it starts a different version. The downloaded embedding and speech models are left out; they are fetched again when missing. If the backup fails, the new version isn't started; `GPU_MODE_NO_BACKUP=1 gpu-mode <mode>` starts it anyway.

To go back, set the old version in `services/openwebui/docker-compose.yml`, then replace the converted data with the backup. This deletes everything written since the backup:

```bash
docker rm -f open-webui
docker run --rm -v openwebui_open-webui-data:/data -v "$PWD/backups:/backups:ro" \
  --entrypoint sh ghcr.io/open-webui/open-webui:<old version> -c \
  'find /data -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} + && tar -xzf /backups/<file> -C /data'
```

Run it from the repo root, then start any mode that includes Open WebUI. The backup holds your API keys, so don't share it.

**Qdrant works the same way.** Its storage is saved to `backups/qdrant-data-<date>.tar.gz` before a different version starts. To go back, set the old version in `services/qdrant/docker-compose.yml`, then:

```bash
docker rm -f qdrant
docker run --rm -v qdrant_qdrant-data:/data -v "$PWD/backups:/backups:ro" \
  --entrypoint sh qdrant/qdrant:<old version> -c \
  'find /data -mindepth 1 -maxdepth 1 -exec rm -rf {} +'
gunzip -c backups/<file> | docker run --rm -i -v qdrant_qdrant-data:/data \
  --entrypoint tar qdrant/qdrant:<old version> -xf - -C /data
```

### How do I run fully offline / air-gapped (no Hugging Face access)?

Even with the weights already on disk and `--model` pointed at a local path, vLLM/transformers still reach out to Hugging Face to resolve config/tokenizer metadata — so a sealed network makes startup hang or fail. Two things:

1. **Set `OFFLINE=1`** (or the individual `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`). Every vLLM compose passes these through to the container, default-off, so it's one flag:
   ```bash
   OFFLINE=1 bash scripts/switch.sh <slug>           # one launch
   bash scripts/settings.sh set OFFLINE=1            # every launch from now on
   OFFLINE=1 docker compose -f <compose>.yml up      # running a compose file yourself
   ```
   A compose file you run with `docker compose` yourself doesn't read your saved settings, so pass it on the command line there.
   With it set, vLLM uses local files only and never phones home.

2. **Pre-download everything the compose loads — including gated drafters.** Speculative-decoding composes (`*-mtp.yml`, `dflash.yml`) also load an assistant/MTP drafter, often a **gated** repo (e.g. `google/gemma-4-12B-it-assistant`). If only the main model is local, boot will still try to fetch the drafter. Either grab it too (into `MODEL_DIR`, while you still have network), or drop the `--speculative-config` lines to run the main model alone.

`MODEL_DIR` is the directory *containing* the model folder; the container serves `/root/.cache/huggingface/<MODEL_SUBDIR>`. On WSL2, keep weights on ext4 (not `/mnt/<drive>`) — see [WSL_SETUP.md](WSL_SETUP.md).

### My GPU isn't card 0 — how do I change it?

Use the `--gpus` flag: `bash scripts/launch.sh --gpus 2` (single-card) or `bash scripts/launch.sh --gpus 2,3` (two cards). The wizard exports `CUDA_VISIBLE_DEVICES` for you. The older form `CUDA_VISIBLE_DEVICES=2 bash scripts/launch.sh --variant vllm/minimal` still works if you prefer to set the env yourself.

### Container fails to start: "Free memory ... is less than desired GPU memory utilization"

Looks like:

```
ValueError: Free memory on device cuda:0 (22.76/24.0 GiB) on startup
is less than desired GPU memory utilization (0.97, 23.28 GiB).
```

vLLM's startup check reserves `mem-util × total VRAM` of *currently-free* VRAM before booting. If something else on the GPU is holding memory (X11 / Wayland compositor, leftover container, Python process, browser GPU acceleration), the check fails. Most common on `tools-text.yml` (0.97) and the long-* variants (0.98 / 0.985).

Two fixes:
1. **Free the VRAM** (preferred). `nvidia-smi` shows what's holding it. Common: log out of GUI, stop a leftover container (`docker rm -f $(docker ps -aq --filter "name=vllm-")`), or kill orphaned `python` processes.
2. **Lower mem-util** in the compose. e.g. on `tools-text.yml`: drop `--gpu-memory-utilization 0.97` to `0.94` and reduce `--max-model-len` proportionally (75K → ~70K). Loses ~6K context but works on any rig.

The 0.97 / 0.98 / 0.985 defaults assume a headless rig with ≥23.3 GiB consistently free. If you're running a desktop session on the same card, `0.92`–`0.94` is the safer ceiling.

### Can I run multiple variants at once on the same machine?

You'd need different ports per variant. Pass the port inline, `PORT=9876 bash scripts/switch.sh vllm/minimal` — every shipped compose now reads `${PORT}` for the host-side port mapping. (Saving `PORT` as a setting would move *every* launch to that port.) Watch VRAM — two configs simultaneously typically don't fit on 24 GB.

### Will this work behind Open WebUI?

Yes. Add a connection in Open WebUI's Settings → Connections → OpenAI: base URL `http://localhost:8020/v1`, any non-empty API key, model `qwen3.6-27b`. See [docs/EXAMPLES.md](EXAMPLES.md#open-webui).

### Will this work with VS Code GitHub Copilot LLM Gateway?

Yes — mind three things: context size, streaming tool-calls, and client-side `max_tokens`.

**Context ≥48K.** Copilot's LLM Gateway sends ~20K tokens of tool-schema preamble (50+ VS Code tools enumerated in a structured-outputs JSON schema) on *every* request, so a small context budget is eaten before any real work. The old `vllm/tools-text` compose was **retired (deprecated 2026-05-31)**; use a current functional vLLM compose (both stable v0.22.0, tools + structured outputs):

- **2× 3090 → `vllm/dual`** (262K — the comfortable fit): `bash scripts/switch.sh vllm/dual`
- **1× 3090** — there's no longer a dedicated ≥48K single-card vLLM tools compose; `vllm/minimal` ships 32K. You can raise it (fp8 KV is compact), but a single 24 GB card has tight KV headroom — *cf.* the 180K boot-OOM in [#35](https://github.com/noonghunna/club-3090/issues/35) — so increase cautiously and lower if boot refuses with a KV-cache message: `MAX_MODEL_LEN=49152 bash scripts/switch.sh vllm/minimal`

⚠️ **Streaming tool-calls.** These composes default to `--tool-call-parser qwen3_coder`, which has an **open streaming-tool-call bug** ([#145](https://github.com/noonghunna/club-3090/issues/145)) on reasoning-enabled composes — tool-calls can be silently dropped over a *streaming* connection, and Copilot streams. If tool-calls vanish, edit the compose's `command:` block (`--tool-call-parser qwen3_coder` → `qwen3_xml`) and relaunch. Non-streaming clients are unaffected.

**Low `max_tokens` (client-side).** Copilot's gateway sometimes sends very low `max_tokens` (e.g. 64) on probe-style requests. With `tool_choice: required` (which Copilot enforces via `minItems: 1` on its structured-outputs schema), the model must emit a tool-call JSON that wraps a real argument like a file path — and 64 tokens isn't enough to fit `{"name": "read_file", "parameters": {"filePath": "<a long absolute path>"}}`. The truncated JSON arrives at the gateway as "empty response." That's a client-side limit, not the server — Cline / Continue.dev / Cursor send realistic `max_tokens` by default and don't hit it.

(The old Genesis P68/P69 tool-adherence patches — which used to silently flip `tool_choice: auto → required` and stall greetings past ~8000 chars — are **not** in the current stable v0.22.0 composes, so that class of stall no longer applies.) Also keep temperature ~0.6 (see the agent-stops-mid-task entry above). Background + bisection: [club-3090 #2](https://github.com/noonghunna/club-3090/issues/2#issuecomment-4346345554).

### My agent (Hermes / Cline / OpenHands) stops mid-task with a one-character or empty reply (`finish_reason: stop`)

Almost always **sampling temperature**. Qwen3.6's model card sets `temperature: 1.0`, and at 1.0 the model intermittently emits a stray `<think>` block or a one-character "answer" (e.g. just `.`) and stops — *before* finishing a multi-step tool task. Lower it to **~0.6** (top_p 0.95, top_k 20).

Our composes already default temperature to 0.6 server-side (`--override-generation-config` on vLLM; `--temp 0.6` on llama.cpp / ik_llama / beellama) — **but a `temperature` sent in the request wins over the server default**, and most agent harnesses send their own (often inheriting the model card's 1.0). So set it in your **client/agent config**:

- Hermes-WebUI / OpenHands / Cline / Continue / Cursor → set the model's `temperature` to `0.6` in its provider/model settings.
- Raw API → pass `"temperature": 0.6` in the request body.

Keep thinking **off** for agentic/tool work too (our composes default `enable_thinking: false`; if your client re-enables it, that compounds the stray-`<think>` behavior). Background: [#232](https://github.com/noonghunna/club-3090/issues/232).

---

## Community / contribution

### Can I add my benchmark numbers from a different rig?

Please do — open an issue using the [Numbers from your rig](https://github.com/noonghunna/club-3090/issues/new?template=numbers-from-your-rig.yml) template. We collect cross-rig data points in BENCHMARKS for community signal.

### Found a bug — what should I include?

The [bug report template](https://github.com/noonghunna/club-3090/issues/new?template=bug-report.yml) asks for the data we always need. The fastest way is one of these `report.sh` flag combos depending on bug type:

| Bug type | Command | Time |
|---|---|---|
| Boot crash, wrong output, tool-call regression | `bash scripts/report.sh --verify > my-rig.md` | ~2 min |
| OOM mid-conversation, hermes/openhands/IDE-agent failures (Cliff 2b) | `bash scripts/report.sh --soak > my-rig.md` | ~25 min |
| TPS regression / cross-rig perf | `bash scripts/report.sh --bench > my-rig.md` | ~5 min |
| Not sure / capture everything | `bash scripts/report.sh --full > my-rig.md` | ~35 min |

Each captures hardware, GPU details (incl. power caps), container state, Genesis patch status, KV pool sizing, and engine config in one paste. Skipping these means the first reply will just ask for them, costing you a round-trip.


### My hermes / openhands / OpenCode / Cline / OpenClaw / Cursor session OOMs after a few turns. What do I do?

**Short answer:** route to `bash scripts/switch.sh vllm/dual` (if you have 2× 3090s). ⚠️ **The single-card escape is gone as of 2026-08-12** — `llamacpp/mtp` and every other llama.cpp / ik-llama single-card qwen slug was retired (`--force` only), so on one card there is no longer a cliff-immune qwen path; `vllm/minimal` is functional but is single-card vLLM, which this answer warns about. Single-card vLLM is **not safe** for accumulating-context multi-turn agent traffic on Qwen3.6-27B. We validated this 2026-05-03 across all six shipped single-card vLLM composes; only TP=2 and llama.cpp survive cleanly.

Symptoms users report: "performance degrades after 20 turns", "throughput drops to 0", "engine becomes unresponsive at ~30K tokens", "OOM after 4-5 turns of hermes", `chunk_fwd_o → torch.empty_like(v) → CUDA OOM`. All same root cause — Cliff 2b in [`docs/CLIFFS.md`](CLIFFS.md). Hardware-physical limit; not a tuning issue.

**Things you might try that don't work** (all tested):
- Lowering `--gpu-memory-utilization` (0.95 → 0.93 → 0.90) — buys ~258 MiB headroom, +1 turn buffer, doesn't close the cliff
- Disabling MTP — same +1 turn, doesn't close
- Reducing `--max-num-batched-tokens` below 4128 — blocked by Qwen3-Next Mamba block_size hard floor
- Setting `TRITON_CACHE_AUTOTUNING=1` — no effect on Ampere SM86 (the 5090 recovery others reported was Blackwell TMA-specific)
- `expandable_segments=True` — already on by default in our composes; doesn't fully repack
- `torch.cuda.empty_cache()` between turns — reclaims allocator state but cliff still fires (next kernel needs more than reclaimed)
- Switching between `long-text`, `long-vision`, `tools-text`, `bounded-thinking`, `long-text-no-mtp`, `default` — all six FAIL; same kernel under accumulated KV pressure

**What does work** — verified by [running soak test](https://github.com/noonghunna/club-3090/blob/master/scripts/soak-test.sh) under v2 continuous mode:

```bash
# 2× 3090 — TP=2 splits the failing kernel's working set
bash scripts/switch.sh vllm/dual    # 111+ TPS p50, 0 errors, 0 MiB growth across 5 sessions

# 1× 3090 — different engine, different kernels, different allocator
# ⚠️ RETIRED 2026-08-12 — `--force` only, not in `--list`. Kept for reference:
bash scripts/switch.sh --force llamacpp/mtp          # ~60 code TPS, 131K, MTP, 7/7 verify-stress (incl. 91K needle)
bash scripts/switch.sh --force llamacpp/mtp-vision   # ~66 code TPS, 49K + vision
# Functional single-card qwen path today:
bash scripts/switch.sh vllm/minimal                  # 32K ctx, no vision, ~32/33 TPS
```

**Want to verify your rig hits the same class:**

```bash
git pull origin master    # or: bash scripts/update.sh
SOAK_MODE=continuous SOAK_SESSIONS=5 SOAK_TURNS=5 \
  CONTAINER=vllm-qwen36-27b-long-text \
  bash scripts/soak-test.sh
```

~20 min. Will OOM at session 1 turn 4-5 with `chunk_fwd_o → empty_like(v)` if same class. If it PASSes on your rig, you've found a different signature than what we've tracked — please file an issue with the soak summary.

**What's in flight:** Genesis sidecar streaming refactor of `chunk_gated_delta_rule_fwd` being filed with Sandermage. ETA 2-4 weeks if accepted. Check [#41](https://github.com/noonghunna/club-3090/issues/41) for the canonical fix-tracking thread.

**Why this happens** (one-paragraph): the GDN forward kernel holds ~500 MiB of simultaneous intermediate tensors at T=4128 prefill chunks. With accumulated multi-turn KV cache (~5 GiB at 25K context) + model weights (14 GiB) + MTP draft (5 GiB) + other workspace, the per-card peak exceeds the 24 GiB ceiling. The fix is rewriting the kernel to stream those intermediates segment-by-segment instead of holding them simultaneously — that's upstream work in `vllm/model_executor/layers/fla/ops/`. Detailed mechanism analysis in [`docs/CLIFFS.md`](CLIFFS.md) "Why TP=2 escapes" and "Why llama.cpp escapes" sections.

### Random crashes under sustained load on an AMD platform (Threadripper / Ryzen / EPYC)?

Intermittent crashes during long runs — a `tokenizers` Rust segfault (`free(): invalid next size`), a Triton "unspecified launch failure", or both GPUs dropping out at once — are often the **AMD-Vi IOMMU** faulting under sustained TP=2 DMA, not a model bug. Check the kernel log:

```bash
dmesg | grep -E "AMD-Vi.*IO_PAGE_FAULT|Xid.*154"
```

If you see `AMD-Vi … IO_PAGE_FAULT` + `Xid … 154`, add **`iommu=pt`** to your kernel command line — the IOMMU stays on (isolation / PCIe grouping intact) but device DMA bypasses page-table translation, which clears it. No-op on Intel. Full writeup + kernel-log signature in [HARDWARE.md](HARDWARE.md) ("Note for AMD platforms"). Diagnosed by @mgabor3141 ([#178](https://github.com/noonghunna/club-3090/issues/178)).

## Troubleshooting ladder — boot the simplest stack first

If you're hitting boot OOMs, weird MTP behavior, or memory-budget issues
on TQ3 / long-context configs, validate that your hardware + driver +
container runtime + model files are fundamentally sound by booting the
simplest variant first. Each step adds **one variable** on top of the
previous; if step N works and step N+1 fails, the new variable is the
cause.

| Step | Slug | Adds | Isolates |
|---|---|---|---|
| 1 | `vllm/minimal` | base vLLM, nothing else — 32K, fp8 KV, no drafter | hardware, driver, Docker, NVIDIA Container Toolkit, model files |
| 2 | `vllm/dual` | + TP=2, + MTP n=3, + 262K | NCCL across cards, the multi-GPU memory split, spec-decode |
| 3 | `vllm/qwen-27b-dual-max` | + FP8 weights instead of INT4 | the weight-quant path (Marlin W8A16 vs W4A16) |
| 4 | `vllm/qwen-35b-a3b-dual` | + a different architecture (MoE) | whether the fault is Qwen3-Next/DeltaNet-specific |

⚠️ **This ladder was rebuilt 2026-08-17.** It previously stepped through `vllm/tools-text`,
`vllm/long-text` and `vllm/dual-turbo` — all three are archived and none exist in the registry, so
steps 2, 3 and 5 could not be run as written.

**At-a-glance:** if you're single-card-only, run steps 1-3. If you're
dual-card and step 3 fails, the bug is in single-card; if step 3 works
but step 4 fails, it's TP=2 NCCL specifically; if step 4 works but step
5 fails, it's the TQ3-on-TP=2-with-Genesis intersection.

**Run each step, in order, and stop at the first failure.**

```bash
# 1 — base vLLM. Nothing but weights + the engine.
bash scripts/switch.sh vllm/minimal
bash scripts/verify-full.sh
```
Fails here → the fault is below the stack: driver, Docker, NVIDIA Container Toolkit,
model files, or VRAM. Nothing club-3090-specific is in play yet.

```bash
# 2 — TP=2 + MTP + full context (skip if you have one card)
bash scripts/switch.sh vllm/dual
bash scripts/verify-full.sh && bash scripts/verify-stress.sh
```
Step 1 passes, 2 fails → it's NCCL across cards, the multi-GPU memory split, or
spec-decode. Isolate the drafter with `SPEC_N=0`; if that fixes it you are looking at
[vllm#50021](https://github.com/vllm-project/vllm/pull/50021).

```bash
# 3 — same topology, different weight quant
bash scripts/switch.sh vllm/qwen-27b-dual-max
bash scripts/verify-full.sh
```
2 passes, 3 fails → the weight-quant path. `dual` is AutoRound INT4 (Marlin W4A16),
`dual-max` is FP8 (Marlin W8A16), everything else matched.

```bash
# 4 — different architecture entirely
bash scripts/switch.sh vllm/qwen-35b-a3b-dual
bash scripts/verify-full.sh
```
1–3 pass and 4 also fails → not Qwen3-Next-specific; suspect your rig or the engine
pin. 1–3 fail but 4 passes → it *is* the Qwen3-Next / DeltaNet hybrid path, which is
where the cliffs and the GDN spec-decode bug live. See [`CLIFFS.md`](CLIFFS.md).

Include the step number in any issue you open — it tells us which layer to look at and
usually saves a full round trip.


## Quick recognition guide for common failure modes

- **Container dies at boot with `GPTQ_MARLIN_MIN_THREAD_N (64) > out_features`** — the dual-card vllm#40361 marlin-pad overlay didn't mount. It's vendored in-repo (`models/qwen3.6-27b/vllm/patches/vllm-marlin-pad/`) and mounted by the dual composes — launch via the compose (not a hand-rolled `docker run`) so the overlay is in place.
- **Container dies during DFlash boot** — vllm#40334 dtype mismatch. Verify the compose has `--dtype bfloat16`.
- **Tool calls return `<tool_call>` as plain text** — Genesis didn't apply. Check `Genesis Results: 27 applied` in logs (boot-time).
- **OOM during prefill at 60K+ tokens** — single-card Cliff 2 (DeltaNet GDN forward). 60K is the closed envelope on `long-text.yml` (Balanced MTP) and `long-text-no-mtp.yml` (Max-context); >60K still hits the hardware-physical wall on 24 GB. For larger prompts: switch to dual-card TP=2 or llama.cpp + q4_0 KV.
- **OOM during prefill at 25K+ tool response** — historically Cliff 1 on TQ3 paths. **Closed since 2026-04-30 PM** via PN12 anchor sidecar on `long-vision.yml` / `long-text.yml`. If you're hitting it, check your compose has the sidecar wired in (`patch_pn12_ffn_pool_anchor.py` in entrypoint).
- **WSL2: GPU OOM at model load with `Tried to allocate ~44 MiB` despite ample free VRAM** — misleading error message. Real cause is host RAM constraint at the model loader: WSL2 by default allocates 50% of Windows host RAM (or 8 GB, whichever is smaller). The 17.69 GB checkpoint won't fit if WSL2 has <18 GB available, vLLM disables auto-prefetch, falls back to a slow streaming path, and TP=2 concurrent loading fragments the CUDA allocator. **Fix:** edit `C:\Users\<You>\.wslconfig` to set `[wsl2]\nmemory=24GB\nswap=8GB`, run `wsl --shutdown` from PowerShell, restart your WSL terminal, then `free -h` should show 24Gi total. The smoking-gun log line if you suspect this: `[weight_utils.py:934] Auto-prefetch is disabled because ... checkpoint size (17.69 GiB) exceeds 90% of available RAM`. Captured automatically in `bash scripts/report.sh` boot-log highlights. First documented: [#32](https://github.com/noonghunna/club-3090/issues/32#issuecomment-4364986469) (RossNE99's repro).
- **"Empty response" through VS Code Copilot LLM Gateway** — Copilot sends ~20K tokens of tool schemas + sometimes uses `max_tokens=64` which truncates tool-call JSON. Switch to `tools-text.yml` (75K) and check Copilot's max_tokens setting. See [#2](https://github.com/noonghunna/club-3090/issues/2) for full debug-log analysis.
- **Per-stream TPS lower than expected** — re-run `bench.sh` with 3+ warmups + 5 measured runs first. Run-to-run variance is ~5%.
- **`compose up` fails with `all predefined address pools have been fully subnetted`** — Docker has run out of network addresses. Every compose project gets a network of its own (`<project>_default`), and a container that was stopped or removed without `docker compose down` leaves its network behind; Docker's default pools hold about 30. `docker network prune` frees them. It removes every network no *running* container uses, including one a stopped container is still on, and that container then fails to start with `network … not found`: a club-3090 slug's stopped container is removed by the next `switch.sh` launch (its log saved under `~/.local/share/club-3090/logs/stopped-containers/`), anything else needs `docker compose up -d --force-recreate`. `switch.sh` brings down stopped club-3090 containers and ones whose compose file is gone, so its own launches don't build this up. Reported by paulp83 in [Discussion #1700](https://github.com/noonghunna/club-3090/discussions/1700#discussioncomment-18971548).

If none match, open an issue with `docker logs <container> 2>&1 | tail -200` + `nvidia-smi` — see [`bug-report.yml` template](https://github.com/noonghunna/club-3090/issues/new?template=bug-report.yml).

---

## See also

- [README](../README.md) — top-level overview + quick start
- [docs/SINGLE_CARD.md](SINGLE_CARD.md) — 1× 3090 deployment menu
- [docs/DUAL_CARD.md](DUAL_CARD.md) — 2× 3090 deployment menu
- [models/qwen3.6-27b/README.md](../models/qwen3.6-27b/README.md) — model-specific reference
- [models/qwen3.6-27b/INTERNALS.md](../models/qwen3.6-27b/INTERNALS.md) — engineering deep dive
- [docs/EXAMPLES.md](EXAMPLES.md) — Python / TS / curl client snippets
- [docs/HARDWARE.md](HARDWARE.md) — Ampere notes, NVLink, power caps
- [docs/GLOSSARY.md](GLOSSARY.md) — TPS / KV / MTP / TP / etc. plain-language definitions
