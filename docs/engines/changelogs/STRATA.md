# Strata: release notes per pin

What each Strata pin changes for the catalog's slugs. The engine page, [STRATA.md](../STRATA.md), keeps the current
state: the pin and its rollback, the settings, the caveats. Pins before 0.2.24 are listed in the engine profile's
`# pin-earlier:` line (`scripts/lib/profiles/engines/strata.yml`); their notes are in their pin PRs.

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
