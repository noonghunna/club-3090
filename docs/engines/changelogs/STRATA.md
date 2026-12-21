# Strata: release notes per pin

What each Strata pin changes for the catalog's slugs. The engine page, [STRATA.md](../STRATA.md), keeps the current
state: the pin and its rollback, the settings, the caveats. Pins before 0.2.24 are listed in the engine profile's
`# pin-earlier:` line (`scripts/lib/profiles/engines/strata.yml`); their notes are in their pin PRs.

## 0.2.36 (pinned 2026-12-20; rollback 0.2.29)

`ghcr.io/niko1221/strata:0.2.36-cuda13` at `sha256:2f36b6f4…` (upstream `498e8344`). The image's overall
`com.strata.engine` label is `0.1.84-linux-x86_64-cuda-cuda13`; the bundled `strata-nemochonk` shape component is
`0.1.87`. Those are distinct version scopes, not an overall engine pin of 0.1.87.

**What reaches our slugs:**
- **NemoChonk-Nano-95B-A7B Compact (`strata/nemochonk-nano-95b-a7b-compact-dual`):** the pinned image carries the
  `strata-nemochonk` 0.1.87 shape engine. Contributor [PR #2331](https://github.com/noonghunna/club-3090/pull/2331)
  (`eddietheengineer`) reports a fresh boot ready in 68 s, `verify-full.sh` 11/11 with 2 skipped (vision 4/4,
  DMTP5 acceptance 0.9683), `verify-stress.sh` 8/8, fresh-session soak PASS, and thinking-ON 8-pack 131/150.
  These are contributor-reported results, not a local re-run in this change. Continuous soak and thinking-OFF
  quality remain owed before promotion.
- **Bench:** the same contributor report gives narrative 107.28 decode tok/s / 29 ms TTFT and code 106.18 decode
  tok/s / 34 ms TTFT at context 131072. The compose default is now 262144; the contributor measurements above were at 131072.

## 0.2.29 (pinned 2026-12-09; rollback 0.2.28)

`ghcr.io/niko1221/strata:0.2.29-cuda13` at `sha256:a6a07436…` (release tag `3f72fa28`). Upstream built the image from the release commit on 2026-12-08 at 08:20Z, so it carries:
- Terminal and Control 0.1.77 (`strata --version`);
- the bundled engines: `strata` 0.1.73 (Flash-Next, unchanged), `strata-inkling` 0.1.73 (unchanged), and `strata-q4-lite` **0.1.77** (Qwen4; 0.2.28 had 0.1.75.1).

The release's later Control 0.1.78 update is for Intel Arc only and isn't in this image.

**What reaches our slugs:**
- **Qwen4-35B-A3B (`strata/qwen4-35b-a3b-balanced-single`, `strata/qwen4-35b-a3b-ud-q4kxl-dual`):**
  - **A new MTP draft layer from Qwen (2026-12-07), +6-13% decode in upstream's table. Our Balanced slug doesn't get it yet.** Strata fetches the new file at a start, but the slug mounts our pinned files read-only (`strata-engine/Qwen4-35B-A3B-Strata` at `e41f3637`) and the launcher blocks Strata's download feed. So the boot ran the old `Qwen4-35B-A3B-MTP.strata`. The new file is `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (375 MB), added to the repo at `be0314cb`; taking it is a weights change to the slug, a follow-up. The dual GGUF slug builds its draft layer from Qwen's BF16 `mtp.*` tensors and wasn't booted here.
  - **DFlash2 drafting, opt-in** (`"drafting": "dflash2"`, RadixArk's drafter, 0.8 GB download). Our launcher doesn't set it, so MTP stays.
  - **Empty answers fixed:** a reply that opened a code fence right after its thinking left the whole answer inside the thinking (upstream measured it on the GSQ-RCO builds).
  - **Terminal:** a value set by hand in a profile is never overwritten by a launch, the thinking level saved since the last start is kept, and a launch refuses to write over another model's run config.
- **Qwen3.8-Flash-Next and Inkling-2-Mini:** their engines are the same builds as on 0.2.28.
- **The app, Mac, AMD and Intel Arc:** nothing that runs here.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses.
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, and `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys.
- Setup's `MODELS` `ram_gb`, `rotational_disk()` and the SSD `--ple-io ram` branch are unchanged, so the Flash-Next composes' RAM headers stay.

**Boot**, on the reference rig with a fresh data volume, GPU1 at 390 W:
- **The slug:** `strata/qwen4-35b-a3b-balanced-single` (the one-slug rule's pick).
- **Start:** ready in 100 s. The engine ran `--kv int8 --mtp …/Qwen4-35B-A3B-MTP.strata --spec 2`.
- **`bench.sh`:** 128.02 / 157.04 tok/s narrative / code (wall; decode 129.70 / 160.27), prefill 2,984 / 2,793 tok/s at 10K / 90K.
- **`verify-full`** on the same boot: 9 ✓ / 0 ✗, draft acceptance 0.99.
- **Against 0.2.28's first measurement** of this slug (128.88 / 154.09, GPU0 at 390 W): within 2%, on the other card and with the same draft layer.

## 0.2.28 (pinned 2026-12-06; rollback 0.2.27)

`ghcr.io/niko1221/strata:0.2.28-cuda13` at `sha256:f39099f5…` (release tag `e654c315`). Upstream built the image from main at `209be8e6` on 2026-12-05 at 21:32Z, after the release's two later updates. So it already carries both:
- Terminal and Control 0.1.75.2 (`strata --version`);
- the bundled engines: `strata` 0.1.73 (Flash-Next, unchanged), `strata-inkling` 0.1.73 (unchanged), and `strata-q4-lite` **0.1.75.1** (Qwen4; 0.2.27 had 0.1.74).

**What reaches our slugs:**
- **Qwen3.8-Flash-Next and Inkling-2-Mini:** their engines are the same builds as on 0.2.27. Everything else that changed is in Control and the Terminal:
  - **Downloads:** a background download service, `strata scan` for your own files, and a Hugging Face or ModelScope source switch.
  - **Drafting:** a setup that says nothing about drafting is Drafting Auto. Starting a model you already have never downloads a draft layer.
  - **Settings tuned on an older engine** are no longer applied silently: Strata re-checks them. On our existing data volume, the Inkling start re-ran Strata's drafting probe once (1.50×, so it drafts) and was ready in 40 s.
  - **The thinking level of the last start** survives a bare `strata launch` and a restart from a preset. Our Inkling preset saves none (`effort: null`, `thinking: null`), so the effort stays the request's.
- **Qwen4-35B-A3B's engine 0.1.75.1 (not catalogued here yet):**
  - prompts read 1.5-4× faster, upstream's measurements;
  - several requests at once on NVIDIA;
  - pictures for the Compact / Balanced / Ultra `.strata` builds;
  - a start that sizes the draft layer, the prompt chunk and the requests to the card instead of running out of memory.
- **Mac, Intel Arc and AMD:** nothing that runs here.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses (new: `fp8`, `k8v8`).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, and `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys.

**Boot**, on the reference rig with a fresh data volume, GPU0 at 390 W:
- **The slug:** `strata/inkling-2-mini-sq20-single` (the one-slug rule's pick).
- **Start:** ready in 84 s.
- **`bench.sh`:** 90.22 / 112.50 tok/s narrative / code (wall; decode 90.39 / 113.09), prefill 2,306 / 1,619 tok/s at 10K / 90K, drafts accepted 46.1%.
- **`verify-full`** on the same boot: 9 ✓ / 0 ✗, vision 4/4, draft acceptance 0.97.
- **Against 0.2.27** (same card and power, 2026-12-05): 90.34 / 112.46, prefill 2,291 / 1,601. That is one boot each, and the Inkling engine is the same build.
- **The existing data volume** (set up on earlier releases), one more start: ready in 40 s. The engine ran `--max-context 262144 --kv fp8 --chunk 1024 --draft dflash2`, and `verify.sh` passed.

## 0.2.27 (pinned 2026-12-05; rollback 0.2.24)

`ghcr.io/niko1221/strata:0.2.27-cuda13` at `sha256:b6dd088e…` (upstream `117c554a`). Its Terminal and Control are 0.1.74.4 (`strata --version`), so it already has 0.2.27's "Update, Dec 5" fixes. The engines it bundles:
- `strata` 0.1.73: Flash-Next;
- `strata-inkling` 0.1.73;
- `strata-q4-lite` 0.1.74: Qwen4.

0.2.25 and 0.2.26 published no `-cuda13` image, so they are folded in here. 0.2.28 (2026-12-05) has no image either: upstream's image workflow last ran on 2026-12-04 at 23:18Z.

**What reaches our slugs:**
- **Inkling-2-Mini (0.2.25):**
  - It now starts with a 128K context on every card unless one is asked for. Our slug asks for 262144, and the engine's command line shows `--max-context 262144`.
  - A conversation that leaves memory is now kept on disk (`--conversation-cache-gb 8`, one file per chat, on by default on NVIDIA). In our container it is written to the data volume, `/data/state/strata/conversations/`, so allow up to 8 GB there.
  - The elastic K/V cache and the video-memory guard now also work for a single request slot.
  - Upstream measured decode unchanged on a 3090 (SQ-20 80.8 → 81.0 tok/s) and greedy answers identical to 0.2.24.
- **Qwen3.8-Flash-Next:** the Qwen engine stays 0.1.73. Upstream reports identical greedy answers on NVIDIA; the changes are for Intel Arc and AMD.
- **New in the image, not catalogued here yet:**
  - **Qwen4-35B-A3B (0.2.26)** on its own engine, `strata-q4-lite`: Strata's `.strata` Compact / Balanced / Ultra builds on one card, or Unsloth's GGUFs, which can also split layers over several cards.
  - **Ling-3.2-Air (0.2.25).**
  - Qwen4's support is one day old, and upstream has 30 or more open Qwen4 issues, several on the path our composes would take, with your own model files: the tokenizer isn't fetched (Niko1221/Strata#8090), the PLE table gets re-planned (Niko1221/Strata#8196), and the GGUF packer fails (Niko1221/Strata#8043, on Windows). So no Qwen4 slug comes with this pin.
- **0.2.26-0.2.27 Control fixes** (installs, the Models page, agent configs, Windows): nothing our launcher uses changed.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses (new: `fp8`, `k8v8`).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, and `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys.

**Boot**, on the reference rig with a fresh data volume, GPU0 at 390 W:
- **The slug:** `strata/inkling-2-mini-sq20-single` (the one-slug rule's pick).
- **Start:** ready in 88 s. The engine ran `--max-context 262144 --kv fp8 --chunk 1024 --draft dflash2`, so the DFlash 2 drafter was on.
- **`bench.sh`:** 90.34 / 112.46 tok/s narrative / code (wall; decode 90.51 / 113.04), prefill 2,291 / 1,601 tok/s at 10K / 90K.
- **`verify-full`** on the same boot: 9 ✓ / 0 ✗.
- **Against 0.2.24:** that boot's 75.15 / 92.40 ran at a power cap that wasn't recorded (the rig ran at 230 W that morning), so the two aren't comparable.

## 0.2.24 (pinned 2026-12-04; rollback 0.2.23)

`ghcr.io/niko1221/strata:0.2.24-cuda13` at `sha256:153358bd…` (upstream `70ac2f24`; Control and every engine 0.1.72).
0.2.25 (2026-12-03) is out, but its `-cuda13` image wasn't published when this pin was taken.

**What reaches our slugs:**
- **Inkling-2-Mini:**
  - FP8 KV becomes the engine's default on NVIDIA cards (`--kv auto`). Our slug already defaults to `KV=fp8`, so nothing changes for it, and `KV=fp16` still gives 0.2.23's answers.
  - The first request's KV cache now grows through CUDA virtual memory instead of being sized up front. When a card truly can't hold a prompt, the request is refused with the number of tokens it can hold.
  - With two request slots and a thinking level set, a follow-up request reuses the chat's prompt instead of reading it again.
- **Qwen3.8-Flash-Next:** an opt-in `--deterministic` (`STRATA_DETERMINISTIC=1`), off by default and not forwarded by our composes; upstream measures it at about 2% slower decode.
- **New in the image, not catalogued here:** Hy4-Flash in AngelSlim's GGUF files (terminal only, about 128 GB of free RAM), and a redesigned desktop app, which the container doesn't run.
- ⚠️ The engine binary segfaults (exit 139) partway through printing its own `--help`. `strata-pin-bump.sh` now reads the help up to the crash, and the `--spec` paragraph it checks comes before it.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses (new: `fp8`, `k8v8`).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, and `--spec` still says setup writes 4.
- The entrypoint still reads all nine settings the launcher sets, and the image reads all 12 settings keys.
- Setup's host-RAM rule (`ram_gb` + the n-gram table + 16) and its `MODELS` figures are unchanged, so the Flash-Next composes' `Strata-PLE-*` headers stand.

**Boot**, on the reference rig with a fresh data volume:
- the slug: `strata/inkling-2-mini-sq20-single` (the one-slug rule's pick);
- ready in 104 s, `bench.sh` 75.15 / 92.40 tok/s (narrative / code), then `verify-full` 9 ✓ / 0 ✗;
- 0.2.23 on the same slug: 75.76 / 81.26.
