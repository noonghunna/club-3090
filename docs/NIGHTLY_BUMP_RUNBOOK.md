# Nightly / image pin bump runbook

This is the procedure for moving a club-3090 compose to a newer engine image
(vLLM nightly hash, llama.cpp tag, SGLang variant, etc.) — and especially for
**collapsing** pin drift, where one engine has multiple distinct tags pinned
across composes.

It exists because:

- Each pinned image is **~30 GB on disk** for vLLM nightly builds (and several
  GB for other engines). Three distinct vLLM nightly hashes = ~100 GB of cached
  images on this rig before any sandbox / one-off images.
- Each compose mounts **patches** that target specific files inside the engine
  image. Patches written against nightly A may break against nightly B — files
  move, function signatures change, hunks fail to apply.
- **Bumping blindly** can succeed at boot but produce incorrect output at
  runtime (e.g., a spec-decode patch silently degrading), so we don't.
- We bump by **process**, with a verify gate, so we catch regressions before
  they ship.

When to consider a bump:

- A new vLLM nightly fixes a bug we depend on (track via `docs/UPSTREAM.md`).
- We have **pin drift** — `bash scripts/maintenance/list-image-pins.sh --pins` shows
  several engine profiles pinning different tags of the same image. Goal: fewer tags to keep.
- Disk pressure on the docker partition (`docker system df` shows multiple
  large nightlies cached with low reclaimable).

When NOT to bump:

- During an active bench / paper / cross-rig validation cycle. Wait until the
  cycle ends.
- If the current pin is a stable production target with known TPS / quality
  numbers and no upstream signal demanding the move.

---

## The procedure

### 0. Identify scope

```bash
bash scripts/maintenance/list-image-pins.sh --pins               # every engine's pin and its rollback
bash scripts/engine-pin-bump.sh <engine-id> <new-ref> --check    # what a bump would move; writes nothing
```

Decide:

- **Which engine are you bumping, and to which pin?** (usually the newest, or the
  one required by an active bug fix)
- **Which composes does that move?** All of the engine's non-deprecated composes move
  together (step 1); `--check` lists them.
- **What patches do those composes mount?** (drives migration cost;
  `scripts/lib/profiles/patches.yml` is the source of truth)

When several engines are due, bump the one with the **lowest patch surface first** —
an engine whose composes mount no patch or only `vllm-marlin-pad` (small) is a quick
win; one whose composes mount `vllm-gemma4-dflash-int8` (~13 patched files) is
higher-risk.

### 1. Branch + bump one engine's pin

Work in a worktree on its own branch, never on `master`:

```bash
git fetch origin
git worktree add -b pin/<engine>-<new-tag> ../club-3090-pin-<engine> origin/master
cd ../club-3090-pin-<engine>
bash scripts/engine-pin-bump.sh <engine-id> <new-ref> --check   # the would-be diff + what needs hands; writes nothing
bash scripts/engine-pin-bump.sh <engine-id> <new-ref>
```

`engine-pin-bump.sh` moves the engine profile's `install.spec` and the `image:` default of every non-deprecated
compose of that engine together, and reports the fixtures and prose that still need hands. Don't hand-edit a
compose's `image:` line: the launchers inject the engine profile's image, so every slug of the engine runs the
profile's pin whatever its compose says. Bump one engine per branch — keep blast radius small.

### 2. Patch survival check

For each patch the compose mounts:

```bash
docker pull <new-image>
# For each patched file, fetch the upstream version and diff against our patch
docker run --rm <new-image> cat /path/to/patched/file > /tmp/upstream-new.py
diff -u /tmp/upstream-new.py <repo>/models/<model>/<engine>/patches/<patch-dir>/<file>
```

Verdict per patch:

- **Hunks land cleanly** → no rebase needed.
- **Context shifted, hunks land with offset** → no rebase needed but verify
  carefully (line numbers in our patch may now be off if anyone reads them).
- **Hunks fail / structural change** → manual rebase. Use Codex / agent help if
  the patch is large (e.g., DFlash with 13 files touching `gpu_model_runner`).

If any patch fails to rebase, **stop**: file an issue documenting which file
changed in upstream, why our patch broke, and link the upstream commit. Decide
whether to:

- Wait for upstream to absorb the patch (preferred — see `docs/UPSTREAM.md`).
- Rebase the patch against the new internals (effort cost).
- Stay on the old pin (status quo — document the reason in the tracker).

### 3. Boot one slug on the new pin

A bump boots **one slug per engine**. Every slug of an engine runs the same image, so one boot shows the image
serves. The slug is picked by rule, not by what the release notes touch:

1. **The latest single-GPU slug whose weights are already on the rig's disk.** A bump downloads no weights, and
   multi-GPU paths get no boot of their own, even when the release notes touch tensor parallelism, NVLink or a
   split across cards.
2. **"Latest"** is the compose added most recently at its current path,
   `git log --diff-filter=A --format=%cs -- <compose_path>`, run **without** `--follow` (which would date a moved
   compose by its old path). A tie goes to the slug name that sorts first.
3. **Weights on disk only for the engine's dual or multi-GPU slugs:** boot the latest dual/multi slug the rig has
   the GPUs for instead. A dual slug needs two GPUs and a `multi<N>` slug needs N, the count its compose's topology
   directory names; the rig's count is the cards `launch.sh` enumerates (`compose_hw_detect_gpus` in
   `scripts/lib/compose-meta.sh`), and only those `CUDA_VISIBLE_DEVICES` selects (your shell's, else a saved one,
   parsed with preflight's selector functions). `NVIDIA_VISIBLE_DEVICES` doesn't narrow it. When that count can't
   be read, or the selection matches no card, no dual/multi slug is picked. Preflight's own hardware check (vLLM
   slugs whose compose declares its hardware) reads `CLUB3090_GPU`, then `NVIDIA_VISIBLE_DEVICES`, then
   `CUDA_VISIBLE_DEVICES`, so a selection in one of the first two can still make it refuse a vLLM dual/multi pick.
4. **No slug of the engine has its weights on disk, or only dual/multi slugs that rule 3 leaves out:** skip the
   boot and say why in the `booted` field of the engine profile's `# pin-current:` line. The picker words the
   reason, the GPU count included.

The candidates are the engine's curated slugs that are neither 🗑️ deprecated nor ⏸️ upstream-gated, and "on disk"
means every folder the slug mounts reads `complete` in `bash scripts/weights.sh show <slug>`. You don't have to work
it out: `bash scripts/weights.sh coverage` prints every engine's pick on this rig, and `engine-pin-bump.sh` puts the
engine's pick, with `--force` when it needs it, in its checklist. A `weights.sh remove` that leaves an engine no slug
it can pick says so in a note, since that engine's next bump then has nothing to boot.

Name the booted slug and its model in the PR body, so a reader sees which model family the boot covered: a release
that touches only another model's path is still boot-tested on this one.

```bash
bash scripts/switch.sh <slug>            # a 🧪 / 🐣 slug: bash scripts/switch.sh --force <slug>
docker logs -f <container-name>
docker inspect <container-name> --format '{{.Config.Image}}'   # must be the new pin
```

`switch.sh` refuses every status but ✅ / ⚠️ without `--force`, so a 🧪 or 🐣 pick needs it. `--force` also skips
the hardware and free-VRAM preflights; `bash scripts/diagnose-profile.sh <slug>` checks the fit without booting.
`switch.sh` reads your settings and injects the engine profile's image. To run `docker compose` yourself, hand it
the same settings without `sudo` (which drops your environment); the compose default is already the new pin, since
`engine-pin-bump.sh` moved it:

```bash
envf="$(bash scripts/settings.sh compose-env-file)"   # 0600 temp file; it holds your secrets too
docker compose --env-file "$envf" -f <compose-file> up -d; rm -f "$envf"
```

Watch for tracebacks during model load. If anything looks off, **stop** and
revert the bump.

### 4. Bench, then verify-full, on that boot

In this order, on the fresh boot from step 3, with nothing run against it first:

```bash
bash scripts/bench.sh > /tmp/bench-after-bump.txt 2>&1   # 3 warm-ups + 5 measured runs, then the 10K / 90K prefill probes
bash scripts/verify-full.sh                               # ~1-2 min — reachability, tools, streaming, spec-decode
```

`bench.sh` goes first because a bench run after other tests on the same boot reads low (decode 25–27% low, measured:
[RUN_EVALS.md](RUN_EVALS.md)); its warm-up requests also settle the engine before `verify-full` judges output. A bump
runs no `verify-stress.sh` and no `quality-test.sh`.

`verify-full` must be GREEN. If it fails, **stop**: revert the bump, file an issue
linking the failing check + the new pin, document in `docs/UPSTREAM.md`.

### 5. Bench delta

Compare the step-4 numbers with the slug's `BENCHMARKS.md` rows and confirm TPS within ~5% of the pre-bump pin:

- **A row for that slug on the same card exists:** compare against it. If TPS drops >5% with no obvious cause (e.g.,
  the new image removed a Marlin optimization), file an upstream issue and decide if the bump is still worth it.
- **No such row yet** (common: the latest single-GPU slug is often too new to have one): report the numbers without a
  delta and add them as the slug's first `BENCHMARKS.md` row. Don't boot the old pin to make a baseline.
- **Either way, record the GPU power cap and which card ran the slug.** Two cards in one rig can run at different
  clocks (on the reference rig GPU0 runs about 20 °C hotter than GPU1), so a delta means something only on the same
  card at the same cap.

### 6. Land the bump

Record the pin in the engine profile, beside `install.spec`: the old `# pin-current:` line becomes the first entry
of `# pin-earlier:` (it is the rollback), and a new `# pin-current:` says what is pinned now (the release, its source
commit, the date and what was booted, or why nothing was). `docs/UPSTREAM.md`'s Pinned images table says why an
image is pinned and carries no pin, so leave it; `bash scripts/maintenance/list-image-pins.sh --pins` shows the result.

Write the release's notes (what it changes for our slugs, what the composes newly forward or leave out, the boot) at
the end of `docs/engines/changelogs/<ENGINE>.md`, not on the engine page; for an engine without one, start the file
with a link back to its page and `git add` it. The engine page, `docs/engines/<ENGINE>.md`, keeps the current state:
the pin and its rollback, the settings, the caveats. Document a setting the composes newly forward on the page as well.
When the bump replaces a pin whose own notes are still on the page (QENGINE.md keeps 1.6.2's), move that block to the
end of the changelog verbatim.

```bash
git add -u                                  # the engine profile, the compose defaults, the BENCHMARKS.md row
git commit -m "<engine>: pin <new-tag>"
# Open PR — the booted slug and its model, the bench.sh numbers and the verify-full result in the description
```

### 7. Pin retirement (when no engine pins the old image any more)

An engine's composes move together (step 1), so once its bump lands the launchers no longer run the old image for it
(a deprecated compose keeps its old `image:` default, but the launchers inject the profile's pin). Before deleting
the old image, check that no other engine still pins it: `bash scripts/maintenance/list-image-pins.sh --pins` lists
every engine's image. When none does:

1. Delete the now-cached image from local docker:
   ```bash
   docker image rm <old-image>:<old-tag>
   ```
2. Add an entry to `docs/UPSTREAM.md` under "Retired pins" documenting the
   retirement date + the reason (e.g., "consolidated to nightly-X after PR
   #41745 merged").

This is the "free 30 GB of disk" moment.

---

## Anti-patterns

- **Bumping several engines in one PR.** If anything breaks, you don't know which
  one. Bump one engine at a time; its composes move together because they run one image.
- **Skipping the verify gate** because "it booted, looks fine." Spec-decode
  regressions are silent. Always run `bench.sh`, then `verify-full.sh`, on the booted slug.
- **Bumping during an active bench cycle.** TPS deltas pollute your numbers.
- **Forgetting to update `docs/UPSTREAM.md`.** Future you will thank present
  you for documenting which pin was retired and why.

---

## Engine-specific notes

### vLLM

- Nightly tag format: `vllm/vllm-openai:nightly-<8-char-commit-hash>`.
- Most volatile internal: `vllm/v1/worker/gpu_model_runner.py`. DFlash and
  speculator patches both touch it.
- Marlin kernel (`vllm/model_executor/kernels/linear/mixed_precision/`) changes
  rarely but breaks completely when it does.
- Bumping a vLLM nightly often requires Genesis pin re-evaluation too — check
  `docs/UPSTREAM.md` for the current Genesis pin compatibility.

### llama.cpp

- Stable tag `ghcr.io/ggml-org/llama.cpp:server-cuda` shifts under us — no
  hash. To get a deterministic pin, capture the digest:
  ```bash
  docker pull ghcr.io/ggml-org/llama.cpp:server-cuda
  docker inspect --format='{{index .RepoDigests 0}}' ghcr.io/ggml-org/llama.cpp:server-cuda
  ```
  Use the `@sha256:...` form in the compose if reproducibility matters.

### SGLang

- Variant tags (`cu13`, `cu13-gemma4`, etc.) — different from version tags.
  Variant naming changes more often than version numbers. Document the variant
  reason in the compose header.

### bucko-vllm

- Pinned by digest to DominikBucko's official `ghcr.io/dominikbucko/qwen38-flash-next-2x3090` release image
  (`engines/bucko-vllm.yml`). Bump by moving the digest to a newer release; check the image's OCI labels
  (`revision`, `base.name`) and update `lineage:` with them.
- The volatile part for us is `vllm/sampling_params.py`: `bucko-default-thinking-budget` anchors on its
  `validate_thinking_token_budget` call and refuses the boot when that moves. The core
  `vllm-default-thinking-budget` does NOT load on bucko's base (no `trace_decode_token_ids`), so don't switch to it
  without checking the new base.
- The composes set bucko's own launcher environment (`MTP_DEPTH`, `CPU_OFFLOAD_GB`, `QWEN38_*`,
  `VLLM_WNA16_STATIC_HOT_CACHE_*`): re-read the release notes for renamed or retired variables.

### Strata and Project Maya: the bump rule

Both engines release often, so a bump of either one has the same short shape. The two sections after this one say
what is specific to each. `scripts/strata-pin-bump.sh <engine> <release>` runs steps 2–5 and prints the PR summary,
with the releases the bump skipped and the booted model; the steps say what it does, and what to do by hand when it
refuses. It boots the slug step 3 picks (`--slug <slug>` boots another), runs `bench.sh` and then `verify-full` on that
boot, and writes the `booted` field, or, with no slug it can pick, skips the boot and writes why.

1. **Take a release only when it touches us.** Read the release notes and, for Maya, the commits since our pin (it
   releases several times a day). Take the release when they touch Linux CUDA serving (Strata) or a model we serve on
   Maya (five today: GLM-5.3-Flash, MiniMax-M3.1-Flash, DeepSeek-V4.1-Flash-1017, Hy4-Flash, Inkling-2-Mini), the
   server or the launch path, or a bug that affects us. Otherwise skip it, and name the skipped releases in the next
   bump's PR.
2. **In the pin worktree,** pull the image and pin its digest everywhere: `scripts/engine-pin-bump.sh <engine>
   <repo>@sha256:<digest>` (the spec and the compose defaults), `lineage.source_ref`, the engine profile's two `pin-`
   lines and, for Strata, the "Pinned" line of `docs/engines/STRATA.md`. `docs/UPSTREAM.md` carries no pin, so a
   bump never edits it. The
   launchers inject the profile's image, so a boot from that worktree runs the new digest. Before that, check in the
   new image what the launchers rely on: for Strata, that `strata launch --kv` still offers `KV_FORMATS`, the `--spec`
   help still says setup writes `SETUP_SPEC` (both in `launcher/strata_config.py`) and the entrypoint still reads the
   settings the launcher sets; for Maya, that `maya.py`'s `MODELS` still has the quants `maya_prepare.py` names.
3. **Boot one slug** through `switch.sh`, picked by the rule in [step 3 of the procedure](#3-boot-one-slug-on-the-new-pin):
   the latest single-GPU slug whose weights are on disk, else the latest dual or multi-GPU one the rig has the GPUs
   for, else no boot. Every slug of an engine runs the same image, so one boot shows the image serves. The pick
   doesn't follow the release notes: when they touch only another model (GLM for Maya, Flash-Next for Strata), the
   boot still covers the picked slug's model, so name that model in the PR.
4. **Run `bench.sh`, then `verify-full`, on that boot** ([step 4 of the procedure](#4-bench-then-verify-full-on-that-boot);
   `bench.sh`'s warm-ups come first).
5. **Never skip these:**
   - check that the running container's image is the pinned digest
     (`docker inspect <container> --format '{{.Config.Image}}'`);
   - re-record the settings evidence, `python3 scripts/lib/profiles/engine_config_reads.py verify <engine> --record`
     (`test-engine-config-reads-check` stays red until it's re-checked on the new image);
   - for Maya, the image build's GPU-free checks, which catch a flag the launcher passes being renamed.

### Strata

- Pinned by digest to upstream's own image, `ghcr.io/niko1221/strata:<release>-cuda13`, which Strata's
  `docker-images` workflow builds from the release's signed engine packages (from 0.2.1 on; until 2026-10-20 we built
  `strata-club3090` ourselves). The workflow is run by hand and was run several times for 0.2.1, so resolve the tag
  to a digest just before pinning and pin the digest you booted. The checks are the
  [bump rule](#strata-and-project-maya-the-bump-rule) above; `lineage.source_ref` is the release's commit.
- The volatile parts are the image's own entrypoint (`/opt/strata/entrypoint.sh` and the settings it reads:
  `MODEL`, `FAMILY`, `MODEL_PATH`, `CONTEXT`, `KV`, `VISION`, `GPUS`, `PRESET`, `API_KEY`), the run config setup writes
  (`/data/install/strata-<family>.json`, where `launcher/strata_config.py` puts the launch settings) and how setup
  keeps an option it doesn't choose itself (`user_args`). Re-read the release notes for those.
- The host-RAM check copies two numbers from setup (#1975). Every Strata Flash-Next compose declares
  `Strata-PLE-Table-GB` (the n-gram table, 28) and `Strata-PLE-Setup-Pins-From-GiB`: the MemTotal from which setup
  writes `--ple-io ram` on an SSD by itself, which is the model's `ram_gb` in setup's `MODELS` + the table + 16 (92
  for the Unsloth sets, 106 for IQ3_S in 0.2.12). Below it, `STRATA_PLE_AUTO_RAM=0` on an SSD keeps the table on disk
  and `preflight_cpu_offload_ram` leaves it out. At each bump, read in the new image the `MODELS` entries' `ram_gb` and
  `rotational_disk()` in `/opt/strata/terminal/setup.py`, and the SSD branch after `rotational_disk(ple)` (its `+ 16`),
  which 0.2.13 moved, unchanged, to `/opt/strata/terminal/strata_control/setup_config.py`. Update the headers in the same PR when any of them moved; a header set too high lets a box through that
  setup will pin the table on.
- The composes forward a short list of Strata's own engine switches (docs/engines/STRATA.md, "Engine switches",
  lists them). When a release turns on a new default that reaches our slugs and names the variable that turns it off,
  add that variable to all five composes and to `ENGINE_EXACT` in `test-compose-env-declared-unused.sh`, once
  `strings` on the image's `/opt/strata/components/engine/<version>/strata` shows the engine reads it. Take the
  per-feature names, not a release-wide switch such as `STRATA_DEFAULTS=026`, which goes back further than the one
  change. A listed name the engine no longer reads comes out the same way.
- The data volume (`strata-data-v2`) carries one pack per model family and the shared MTP layer between versions,
  in a folder every topology shares; a release that changes the pack format re-prepares a family's pack at its first
  start in each topology.

### strata-maya

- Pinned by digest to `ghcr.io/noonghunna/strata-maya-club3090`, which the maintainer builds on the reference
  rig from each Project Maya release we take, with our own Dockerfile (`build.sh --tag <vX.Y.Z> --push` from a
  clean master checkout; recipe in `models/glm-5.3-flash/strata-maya/image/`). A published image is not a pin: the
  checks are the [bump rule](#strata-and-project-maya-the-bump-rule) above (`verify-full`'s MTP check reads Maya's
  drafts from the engine log through `strata_metrics.py --container`), and `lineage.source_ref` is the image's
  `club3090.upstream.revision` label.
- The volatile parts are Maya's own interfaces, which the launcher leans on: the `serve/server.py` and
  `tools/iq_pack.py` flags (the image build fails when one disappears), the pack layout (`sources.json`, the
  pack next to the shards), `maya.py`'s `MODELS` table (the launcher's SHA-256 check reads it; a quant renamed
  there stops the first start with the reason) and the `glm spec:` log line our draft count parses. Maya
  releases several times a day, so read the commits between the two pins for any of those.
- The data volume keeps one pack per quant between versions. A release that changes the pack format needs
  `REPACK=1` once (the launcher rebuilds a pack only when a shard changed).
- The release's notes go at the end of [engines/changelogs/STRATA_MAYA.md](engines/changelogs/STRATA_MAYA.md)
  ([step 6](#6-land-the-bump)).

### vllm-hyperqwen

- Pinned by digest to syv-ai's official `ghcr.io/syv-ai/hyperqwen`, which their CI builds on every push to
  main (`:sha-<7>`; there are no versioned releases). A new image is not a pin: boot
  `vllm-hyperqwen/qwen38-27b-single-ultrafast` (its only slug) on the new digest when its weights are on disk, run
  `bench.sh`, then `verify-full` ([steps 3–4](#3-boot-one-slug-on-the-new-pin)), then
  `scripts/engine-pin-bump.sh vllm-hyperqwen ghcr.io/syv-ai/hyperqwen@sha256:<digest>`, and update
  `lineage.source_ref` (the commit behind `:sha-<7>`) and `base_version` (`vllm.__version__` in the image).
- The volatile parts are HyperQwen's own interfaces, which the compose leans on: its launcher's env names
  (`SPEC`, `CTX`, `DFLASH_TOKENS`, `GPU_UTIL`, `EXTRA_ARGS`, `PORT`, `BIND_HOST`), the image's
  `docker/entrypoint.sh`, the model-directory layout prepare expects (`Qwen3.8-27B-W4A16-AutoRound`, its
  `-fast` sibling, `Qwen3.8-27B-DFlash2-W4A16`) with its `HF_REPO`, and the efforts its template accepts
  (`low|medium|xhigh`). Read the commits between the two pins for any of those.
- Prepare runs at every start and is idempotent: a new image that adds a preparation step applies it in
  place, in the model directory, at the first start after the bump.

### vllm-inkling

- Pinned by digest to our own `ghcr.io/noonghunna/vllm-inkling-club3090`, built on vLLM's Inkling launch image
  (`vllm/vllm-openai:inkling-2-mini`, by digest). There's no upstream release stream: the pin moves only when the
  recipe in `models/inkling-2-mini/vllm-inkling/image/` changes (a fix to `inkling2-sm86.diff`, or a new launch
  image). Then bump `REV` in `build.sh` in the same PR, merge it, build from master (`build.sh`), boot one
  `vllm/inkling-2-mini-*` slug on the local image through `switch.sh`, picked by the rule in
  [step 3](#3-boot-one-slug-on-the-new-pin), and run `bench.sh`, then `verify-full`, on that boot; push that same
  image (`build.sh --push`), and pin the digest it prints in
  `scripts/lib/profiles/engines/vllm-inkling.yml` and the three composes' `image:` defaults.
- The volatile parts: the diff applies to the launch image's `vllm/models/inkling2` and is checked against
  `inkling2-sm86.sha256`, so a new launch image that touches those files stops the build at `patch` or the hash
  check, on purpose. The two op libraries are built from `VLLM_SRC_COMMIT`, which must match the commit the launch
  image's Python came from.
- **The two-card slug's move, not a bump:** when a vLLM release carries Inkling-2-Mini with sm_86 ops (0.35.0 is the
  first candidate), boot `vllm/inkling-2-mini-dual-fast`'s flags on `vllm-stable`; it moves if the release also carries
  vllm#69165. The one-card slugs **stay on this engine, on FP8 KV, for now** (maintainer decision, 2026-11-22): stock
  vLLM gates Inkling's FP8 KV to SM12x, and #69165's software E4M3 decode was 3.6–8× slower in prefill than ours.
  Re-check both on each release; the engine retires only when a release runs FP8 KV on sm_86 at our prefill speed.

### qengine

- Pinned by digest to the author's own `ghcr.io/bpx03/qengine:<release>-vision` (the engine plus PyTorch for the vision
  encoder, which the slugs' `VISION` default needs; `:<release>` is the same build without PyTorch).
  Each image's `org.opencontainers.image.revision` label is its source commit, which `lineage.source_ref` records.
  A bump is `scripts/engine-pin-bump.sh qengine ghcr.io/bpx03/qengine@sha256:<digest>` and `source_ref`, then one
  boot on the new digest, picked by the rule in [step 3](#3-boot-one-slug-on-the-new-pin), with `bench.sh`, then
  `verify-full`. A release that changes only the Flash-Next engine is still boot-tested on the picked slug's model;
  name it in the PR.
- The volatile parts are QEngine's own interfaces: the image's entrypoint and its `QE_*` variables (`QE_GPUS`,
  `QE_MODEL`, `QE_MAX_SEQS`, `QE_RESERVE_GB`, `QE_EXTRA_ARGS`) and Flash-Next's `FLASH_*` ones, `server/app.py`'s flags
  (`--think`, `--mtp-k`) and `QE_REASONING_EFFORT`, the model directories it expects (`Qwen3.8-27B-INT4`, RedHatAI's layout, plus
  the `token_rank.bin` and `model_mtp_ft.safetensors` release assets, which the 27B composes take from release v2.4.0
  (`QE_ASSETS_URL`; look in the new release's files for newer ones); `Qwen3.8-Flash-Next-QE-INT4`, the author's HF
  folder, which a new release may re-convert), and `/v1/models` `owned_by: "qengine"`, which engine-kind.sh reads.
- The composes set the default effort with `QE_REASONING_EFFORT` (from 1.3.1) and refuse to start on an image whose
  `server/app.py` doesn't read it: a new image that drops or renames it stops the boot there, on purpose. Read its
  `--reasoning-effort` help before adapting the compose; the template's own default is `xhigh`.
  MIT license from 1.3.5.8 (PolyForm Noncommercial up to 1.3.5.7).
- The release's notes go at the end of [engines/changelogs/QENGINE.md](engines/changelogs/QENGINE.md), and the
  outgoing pin's block (1.6.2's, at the next bump) moves there from QENGINE.md ([step 6](#6-land-the-bump)).

### Luce DFlash / xtransformers / future engines

- When adding a new engine, add an "Engine-specific notes" subsection here
  documenting its pinning convention + which files in its image are most
  volatile across versions.
