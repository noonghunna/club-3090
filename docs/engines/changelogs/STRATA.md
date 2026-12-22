# Strata: release notes per pin

What each Strata pin changes for the catalog's slugs. The engine page, [STRATA.md](../STRATA.md), keeps the current
state: the pin and its rollback, the settings, the caveats. Pins before 0.2.24 are listed in the engine profile's
`# pin-earlier:` line (`scripts/lib/profiles/engines/strata.yml`); their notes are in their pin PRs.

## 0.2.38 (pinned 2026-12-22; rollback 0.2.37)

`ghcr.io/niko1221/strata:0.2.38-cuda13` at `sha256:8c1b3e72…` (upstream `91eb3c22`). Every engine our slugs run is
byte-identical to 0.2.37's (compared by SHA-256 of each component's binaries in the two images): the main `strata`
engine 0.1.84, `strata-inkling` 0.1.83, `strata-nemochonk` 0.1.88 and `strata-q4-lite` 0.1.89. The one new engine is
`strata-glimmer` 0.1.90, for Meta Muse-Glimmer 1.5 30B. Terminal and Control are 0.1.90.

**What reaches our slugs:**
- **Qwen4-35B-A3B (both Strata slugs): a reply-parser fix in Control.** "Fixed a Qwen4 thinking-to-code transition
  edge case where fenced code blocks right after thinking could stall." In `serve/frontend.py`, Qwen4's dedicated
  `</think>` token now always ends the thinking, and a ```` ``` ```` fence right after it is read as the answer instead
  of a closing quote; the parser holds one or two backticks until it can tell a fence from an inline quote.
- **Qwen3.8-Flash-Next, Inkling-2-Mini, NemoChonk Compact:** the same engine builds as 0.2.37. Only their image changes.
- **New in the image, not catalogued by the pin:** Meta Muse-Glimmer 1.5 30B on `strata-glimmer` (Meta's DFlash-2
  drafter, vision), and its tool-call dialect in Control. Its slug, `strata/muse-glimmer-1.5-30b-iq3s-single`, came
  after the pin in a PR of its own ([STRATA.md](../STRATA.md), "Muse-Glimmer 1.5 30B").
- **Not for the container:** `strata update` now finishes in one pass, and a warning when an older local server still
  runs after an update.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses (new: `fp8`, `k8v8`).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, and `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys.

**Boot**, on the reference rig with a fresh data volume, GPU0 at 230 W, `bench.sh` then `verify-full` on the same boot:
- **The slug:** `strata/qwen4-35b-a3b-balanced-single` (the one-slug rule's pick, and a model this release changes).
- **Start:** ready in 168 s, the one-time pack preparation included (0.2.37 on a fresh volume: 160 s).
- **`bench.sh`:** 134.76 / 165.46 tok/s narrative / code (decode; wall 134.22 / 164.47), prefill 4,467 / 4,171 tok/s
  at 10K / 90K, decode at 10K / 90K depth 126.6 / 120.9, drafts accepted 64.4%, TTFT 29 ms.
- **`verify-full`** on the same boot: 9 ✓ / 0 ✗ / 2 skipped, vision 4/4, draft acceptance 0.97.
- **Against 0.2.37** on the same slug, card and fresh-volume path: 133.88 / 166.73, prefill 4,438 / 4,156, 64.0%.

## 0.2.37 (pinned 2026-12-21; rollback 0.2.36)

`ghcr.io/niko1221/strata:0.2.37-cuda13` at `sha256:ad71fd6c…` (upstream `7c98495a`). The image's overall
`com.strata.engine` label is still `0.1.84`, and the main `strata` engine (Flash-Next, and Qwen4 on two cards) and
`strata-inkling` are byte-identical to 0.2.36's. Terminal and Control are 0.1.89. Two bundled engines changed:
- `strata-q4-lite` (Qwen4-35B-A3B on one card): **0.1.89** (0.2.36 had 0.1.84).
- `strata-nemochonk`: **0.1.88** (0.2.36 had 0.1.87). The release notes say NemoChonk has no code changes, but the
  build between the two (upstream `55396fbd` → `5e99cab0`, "NemoChonk pp-pool hotfix") changes two things. The
  prompt-reading expert pool now records the staging slots it writes and releases them on a reset or a stopped
  request. The sampler now skips non-finite scores.

**What reaches our slugs:**
- **Qwen4-35B-A3B Balanced (`strata/qwen4-35b-a3b-balanced-single`): a mount change, or it doesn't start.**
  - **The cause:** at the first start, setup prepares a pack from the `.strata` file. For files in its own models
    folder it writes the pack beside them. The slug mounted its weights read-only in that folder, so setup stopped with a
    read-only error (launch code 6), on our existing data volume and on a fresh one.
  - **The fix:** the slug now mounts the folder at `/gguf`, and the launcher hands it to Strata as `MODEL_PATH`, as
    the dual already does with its GGUFs. Setup then writes the pack to the data volume (6.0 GB under
    `Strata-data/packs/qwen4-35b-a3b/main/`), once. Upstream's notes credit the change as "`--model-path` data isolation".
  - **0.2.36 has the same failure:** booted again on 2026-12-21 from the 0.2.36 pin's compose (the old mount), it
    stops the same way, on our existing data volume and on a fresh one. So this slug hasn't started since the 0.2.36
    pin, whose pin-bump boot ran the NemoChonk slug, and rolling back to 0.2.36 doesn't make it start. The last pin it
    started on is 0.2.29.
  - **The launcher's reader still matches:** the run config 0.2.37 writes still names the `qwen4exp_q4_lite` arch and
    the `strata-q4-lite` component, which the launcher's config reader keys on, with `--kv int8`, the MTP draft layer
    and `--spec 2`.
  - **No Hugging Face access needed:** the container still has none, and the `tokenizer/` folder beside the files serves.
- **DFlash 2 is now upstream's default drafting for Qwen4.** The Qwen4 composes name `DRAFTING=mtp`, so both Qwen4
  slugs keep MTP. Trying DFlash 2 on them is a follow-up; until then, the launcher's hint that DFlash 2 is for
  Qwen3.8-Flash-Next only is out of date.
- **Vision:** on NVIDIA cards under 23 GB, vision now runs on the CPU by default. A 3090 keeps it on the GPU.
- **An existing data volume:** 0.2.37 refreshes a launch config nobody edited by hand (`state_epoch=2`) and keeps its
  `user_args`. Our volume's Qwen4 Balanced run config was rewritten at the first 0.2.37 start, which was ready in 140 s.
- **NemoChonk-Nano-95B-A7B Compact (`strata/nemochonk-nano-95b-a7b-compact-dual`):** carries the 0.1.88 hotfix above.
  It wasn't booted on 0.2.37 (one slug per pin bump).
- **Qwen4-35B-A3B UD-Q4_K_XL dual, Qwen3.8-Flash-Next and Inkling-2-Mini:** the same engine builds as 0.2.36. Only their image changes.

**Boot**, on the reference rig, GPU0 at 230 W, `bench.sh` then `verify-full` on the same boot:

| Data volume | Ready | `bench.sh` narrative / code (decode; wall) | Prefill 10K / 90K | Decode @10K / @90K | `verify-full` |
|---|---|---|---|---|---|
| fresh | 160 s | 133.88 / 166.73 (133.36 / 165.72); drafts accepted 64.0% | 4,438 / 4,156 | 135.1 / 112.0 | 9 ✓ / 0 ✗ / 2 skipped; vision 4/4 |
| existing, last used by 0.2.29–0.2.36 | 140 s | 133.61 / 165.84 (133.09 / 164.83); drafts accepted 64.3% | 4,428 / 4,161 | 131.7 / 119.6 | 9 ✓ / 0 ✗ / 2 skipped; vision 4/4 |

Both start times include the one-time pack preparation. The card peaked at 23,460 MiB on the fresh boot.
The closest earlier boot is 0.2.29 with the same draft layer (2026-12-09, GPU1 at 390 W, so not like-for-like):
decode 132.05 / 166.12, prefill 2,930 / 2,812, drafts accepted 72.4% at `--spec 2`. On 0.2.37 the engine runs the
model from the prepared pack (`--pack`, `--native`): acceptance is about 8 points lower, decode about the same, and
prefill about 50% higher.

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
