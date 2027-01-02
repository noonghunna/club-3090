# Strata: release notes per pin

What each Strata pin changes for the catalog's slugs. The engine page, [STRATA.md](../STRATA.md), keeps the current
state: the pin and its rollback, the settings, the caveats. Pins before 0.2.24 are listed in the engine profile's
`# pin-earlier:` line (`scripts/lib/profiles/engines/strata.yml`); their notes are in their pin PRs.

## 0.2.49 (pinned 2027-01-02; rollback 0.2.47)

`ghcr.io/niko1221/strata:0.2.49-cuda13` at `sha256:11dd986c…` (upstream `3a78c82f`), over 0.2.48. Compared by SHA-256 of
each component's binaries against 0.2.47's image:
- **Changed:** `strata-glimmer`, `strata-inkling`, `strata-nemochonk` and `strata-q4-lite` (0.1.99 to 0.1.101), `strata-hy4`
  (both of its programs, 0.1.99 to 0.1.100).
- **Byte-identical:** the main `strata` engine (0.1.97) and its picture reader, `strata-dsv41`, `strata-ling32`, and the image's
  entrypoint. The Flash-Next slugs run the engine they ran, under a newer server; none was booted.

**What reaches our slugs** (NVIDIA Linux; from the release notes and the source, measured here only where "Boot" says so).
Every workaround of 0.2.47 is kept, each until its slug is tested without it (`docs/UPSTREAM.md`, Strata):
- **One-card Qwen4 no longer keeps chats across restarts**
  ([#12619](https://github.com/Niko1221/Strata/issues/12619)). It still writes idle ones to the data volume while it runs and
  removes them at the stop. ⚠️ What 0.2.47 saved stays there, up to 32 GiB, until you delete it:
  [STRATA.md](../STRATA.md) has the folder. Hy4.1-Flash and Inkling keep theirs as before.
- **A request can turn Muse-Glimmer's thinking off:** `reasoning_effort: none` now starts the answer directly, where it ran as
  low. The launcher still writes a server-wide `none` as low.
- **Two-card NemoChonk places its experts another way** (an expert pool over both cards) and reads prompts faster (Boot).
- **Strata's new two-card mode for Qwen4 and NemoChonk (TP=2) stays off on our slugs.** Qwen4's takes one request at a time
  and the two-card slug runs `--batch 3`; NemoChonk's needs a start without the picture reader. Other users report slow
  prompts and broken text with it on some cards.
- **Fixed upstream, our workaround kept:** the wrong program for a Hy4.1-Flash GGUF
  ([#12611](https://github.com/Niko1221/Strata/issues/12611)).
- **Fixed upstream, not tested here:** Qwen4's slow prompts while it answers another chat
  ([#12598](https://github.com/Niko1221/Strata/issues/12598)).

**Open faults upstream, checked against our slugs:**
- Doesn't reach the slug as shipped: Muse-Glimmer hangs when a request drops a long answer and the engine's RAM cache for chats is on (`--slot-cache-mib`,
  [#13217](https://github.com/Niko1221/Strata/issues/13217), open). The slug leaves it off, so don't set `slot_cache_mib` in
  Strata's run config.
- Not seen here: Hy4.1-Flash on engine 0.1.100 stops near token 161,911 of a long prompt on another user's Windows machine, at a 512K
  context and with another build ([#13011](https://github.com/Niko1221/Strata/issues/13011), open). The
  report's failure came in a drafted step at that position. Here a 166,943-token prompt was read past it and answered: the
  fact hidden in it was found and 60 of its lines came back with none wrong. No answer was written across that position.

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0, k8v4, fp8 and k8v8; `strata-inkling --kv` and Muse-Glimmer's KV formats
  are unchanged; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).

**Boot** on the reference rig (RTX 3090s at 230 W, a data volume made for this pin), one slug per changed engine and both
layouts of NemoChonk and Qwen4, each on its own boot, `bench.sh` then `verify-full`; one boot each, so a few percent either
way is noise:

| | NemoChonk IQ3_S, two cards, 0.2.45 (2026-12-29) | 0.2.49 | NemoChonk IQ3_S, one card, 0.2.47 | 0.2.49 | Hy4.1-Flash, one card, 0.2.47 | 0.2.49 |
|---|---|---|---|---|---|---|
| Decode narrative / code (tok/s) | 147.19 / 187.45 | 154.00 / 194.34 | 113.61 / 139.15 | 115.00 / 135.41 | 42.28 / 50.08 | 42.65 / 50.00 |
| Decode at 10K / 90K depth (tok/s) | 148.2 / 123.7 | 142.8 / 136.9 | 110.7 / 111.2 | 110.2 / 100.4 | 37.3 / 35.7 | 41.8 / 34.9 |
| Prefill at 10K / 90K (tok/s) | 3,778 / 3,409 | 4,372 / 3,889 | 2,673 / 2,565 | 2,692 / 2,671 | 1,057 / 1,040 | 1,060 / 1,049 |
| Drafts kept | 58% | 59% | 70% | 69% | 72% | 71% |
| On the cards (MiB) | 18,548 / 23,646 | 18,574 / 23,650 | 23,994 | 23,746 | 23,584 | 23,552 |

| | Qwen4 UD-Q4_K_XL, two cards, 0.2.47 | 0.2.49 | Qwen4 Balanced, one card, 0.2.47 (2026-12-31) | 0.2.49 | Inkling-2-Mini, one card, 0.2.47 | 0.2.49 |
|---|---|---|---|---|---|---|
| Decode narrative / code (tok/s) | 238.69 / 289.58 | 238.49 / 292.61 | 152.73 / 183.95 | 150.95 / 185.16 | 74.15 / 92.19 | 84.04 / 130.03 |
| Decode at 10K / 90K depth (tok/s) | 214.6 / 185.7 | 220.2 / 199.6 | 141.3 / 134.3 | 139.4 / 128.0 | 65.3 / 43.2 | 71.7 / 43.0 |
| Prefill at 10K / 90K (tok/s) | 5,520 / 7,032 | 5,401 / 6,989 | 4,344 / 4,016 | 4,309 / 3,984 | 1,605 / 1,122 | 1,730 / 1,200 |
| Drafts kept | 69% | 69% | 70% | 69% | 47% | 59% |
| On the cards (MiB) | 19,018 / 22,290 | 19,022 / 22,294 | 23,622 | 23,622 | 22,722 | 22,740 |

| Muse-Glimmer IQ3_S, one card | 0.2.47, `none` (ran as low) | 0.2.49, `none` (thinking off) | 0.2.49, low (a second start) |
|---|---|---|---|
| Decode narrative / code (tok/s) | 51.80 / 87.66 | 47.60 / 98.70 | 48.75 / 118.35 |
| Decode at 10K / 90K depth (tok/s) | 49.2 / 52.6 | 56.6 / 39.5 | 53.2 / 55.4 |
| Prefill at 10K / 90K (tok/s) | 1,072 / 991 | 1,081 / 984 | 1,065 / 993 |
| Drafts kept | 12% | 12% | 13% |
| On the card, before / after a picture (MiB) | 20,548 / 22,968 | 20,548 / 20,562 | 20,548 / 20,556 |

`bench.sh` asks for effort `none`, so its text on Muse-Glimmer changed with this release; the last column is the like-for-like
one. At low, code is faster than on 0.2.47 and prose 6% slower.

- **`verify-full`:** no failure on any of the seven. Draft acceptance 0.88 to 1.00, vision 4/4 on Inkling and on both slugs of
  NemoChonk and Qwen4. On Muse-Glimmer the picture step was inconclusive: at the default effort the model spent the step's 400
  tokens thinking. With room to finish it named all four things in the picture, and at `low` and `none` too.
- **Repeating 90 lines of code with a rename** (the test for
  [#12302](https://github.com/Niko1221/Strata/issues/12302)) after a prompt of 46,733 to 69,942 tokens by the model's own count: 0 lines
  wrong on both NemoChonk slugs, both Qwen4 slugs, Hy4.1-Flash and Inkling.
- **Chats on disk, one-card Qwen4:** 525 MB in that start's own folder after the bench, nothing after the stop.

## 0.2.47 (pinned 2026-12-30; rollback 0.2.45)

`ghcr.io/niko1221/strata:0.2.47-cuda13` at `sha256:3e046a99…` (upstream `03bfd7fa`), over 0.2.46, which fixed AMD and Mac
faults and shipped 0.2.45's NVIDIA engines. Compared by SHA-256 of each component's binaries against 0.2.45's image:
- **Changed, all to 0.1.99:** `strata-glimmer`, `strata-q4-lite`, `strata-nemochonk`, `strata-hy4` and `strata-dsv41` (from
  0.1.97), `strata-inkling` and `strata-ling32` (from 0.1.83).
- **Byte-identical:** the main `strata` engine (0.1.97) and its picture reader. The Flash-Next slugs run what they ran.

**What reaches our slugs** (NVIDIA Linux; from the release notes and the source, not measured here unless "Boot" says so).
Every workaround of 0.2.45 is kept, each until its slug is tested without it (`docs/UPSTREAM.md`, Strata):
- **Hy4.1-Flash would no longer start.** Its package now holds two programs, and Strata starts a GGUF with the wrong one
  ([#12611](https://github.com/Niko1221/Strata/issues/12611)). The launcher names the right one (`STRATA_BIN`).
- **NemoChonk's wrong answers with the KV cache split over card and RAM are fixed**
  ([#12302](https://github.com/Niko1221/Strata/issues/12302)), and Strata no longer splits it by itself at 256K on a 24 GB
  card. The release's "67 to 150 tok/s" on one RTX 3090 is that split going away: the slugs never had it, so they don't
  gain it (Boot).
- **NemoChonk keeps its drafter** when its run config is made again
  ([#12332](https://github.com/Niko1221/Strata/issues/12332)).
- **Pictures are read on the card whatever its size**, some experts moving to host RAM for the time it takes. For
  NemoChonk the launcher keeps them on the CPU below 40 GB.
- **`GPU_ROLES` leaves other models' run configs alone** ([#12331](https://github.com/Niko1221/Strata/issues/12331)). The
  two-card Qwen4 slug keeps its own folder.
- **Qwen4's GGUF read directly starts again, but isn't safe yet:** a user had a 75,234-token prompt refused that way
  ([#12320](https://github.com/Niko1221/Strata/issues/12320)). The launcher keeps the trunk view.
- **Qwen4 on one card keeps chats on disk**, at most 32 GiB in the data volume, across restarts
  ([#12619](https://github.com/Niko1221/Strata/issues/12619)). [STRATA.md](../STRATA.md) has the folder, the limits
  and the setting that turns it off (`SAVE_CHATS=off`, added 2026-12-31). The two-card slug writes none.
- **Qwen4 may read prompts slowly while it answers another chat**
  ([#12598](https://github.com/Niko1221/Strata/issues/12598), open). The two-card slug takes up to three requests at once;
  the boot below sent one at a time.
- **Hy4.1-Flash locks more of its experts in RAM:** 40.4 of 41.4 GiB, where 0.2.45 stopped after 30 seconds, at 30.5. Free RAM fell
  46.3 GiB instead of 33.2 on the reference rig, within the 64 GB the slug declares.
- **Not catalogued:** Strata's smaller n-gram file for Hy4.1-Flash (33.2 GiB, IQ4_NL), and that model on two cards.

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0 and k8v4 (new: fp8 and k8v8); `strata-inkling --kv` and Muse-Glimmer's
  KV formats are unchanged; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).
- Setup's `ram_gb` values for Flash-Next, its RAM rule for the n-gram table and `rotational_disk()` are unchanged.

**Boot** on the reference rig (RTX 3090s at 230 W, a data volume made for this pin), one slug per engine, each on its own
boot, `bench.sh` then `verify-full`; one boot each, so a few percent either way is noise. 0.2.45's figures are from
2026-12-29, same cards and limit. Decode at 10K depth read lower on NemoChonk and Qwen4: NemoChonk's is within that
figure's usual spread (110 to 125 over earlier boots, two answers each), Qwen4's 8% has one boot on either side:

| | Hy4.1-Flash, one card, 0.2.45 | 0.2.47 | NemoChonk, one card, 0.2.45 | 0.2.47 | Qwen4 UD-Q4_K_XL, two cards, 0.2.45 | 0.2.47 |
|---|---|---|---|---|---|---|
| Decode narrative / code (tok/s) | 39.70 / 46.00 | 42.28 / 50.08 | 115.89 / 135.12 | 113.61 / 139.15 | 238.29 / 289.37 | 238.69 / 289.58 |
| Decode at 10K / 90K depth (tok/s) | 35.1 / 36.9 | 37.3 / 35.7 | 124.5 / 111.1 | 110.7 / 111.2 | 234.3 / 188.2 | 214.6 / 185.7 |
| Prefill at 10K / 90K (tok/s) | 1,053 / 1,036 | 1,057 / 1,040 | 2,548 / 2,452 | 2,673 / 2,565 | 4,540 / 6,912 | 5,520 / 7,032 |
| Drafts kept | 69% | 72% | 68% | 70% | 69% | 69% |
| On the cards (MiB) | 23,456 | 23,584 | 23,994 | 23,994 | 21,210 / 22,298 | 19,018 / 22,290 |

| | Muse-Glimmer, one card, 0.2.42 (2026-12-24) | 0.2.47 | Inkling-2-Mini, one card, 0.2.23 (2026-11-28) | 0.2.47 | Flash-Next UD-IQ4_XS, two cards, 0.2.47 |
|---|---|---|---|---|---|
| Decode narrative / code (tok/s) | 51.22 / 86.74 | 51.80 / 87.66 | 74.67 / 91.72 | 74.15 / 92.19 | 114.82 / 156.07 |
| Decode at 10K / 90K depth (tok/s) | 49.6 / 53.5 | 49.2 / 52.6 | 62.6 / 42.3 | 65.3 / 43.2 | 88.9 / 94.1 |
| Prefill at 10K / 90K (tok/s) | 1,052 / 972 | 1,072 / 991 | 1,730 / 1,181 | 1,605 / 1,122 | 2,418 / 3,619 |
| Drafts kept | 12.3% | 12.3% | 47.1% | 47.0% | 56.7% |
| On the cards (MiB) | 20,548 | 20,548 | 22,892 | 22,722 | 23,440 / 23,552 |

- **`verify-full`:** no failure on any of the six. NemoChonk, Qwen4, Muse-Glimmer and Inkling 9 ✓ / 2 skipped, all with
  vision 4/4; Hy4.1-Flash and Flash-Next 8 ✓ / 3 skipped (text only). None decoded slower after its picture; Muse-Glimmer
  holds 2,420 MiB more on the card from then on (not recorded on earlier pins, so perhaps not new).
- **The test for #12302** (repeat 90 lines of code with a rename after a 46,733-token prompt) on NemoChonk, with the whole
  cache on the card: 0 lines wrong.
- **Inkling's** earlier figures are 24 releases old, so its 5 to 7% slower prefill can't be put down to this pin.
- **Flash-Next** was last measured on 0.2.11, on other cards, so it has no column to compare with.
- **Qwen4 on one card** was booted a day later (2026-12-31, a new pack, 230 W): decode 152.73 / 183.95 tok/s narrative /
  code, prefill 4,344 / 4,016 tok/s at 10K / 90K, decode at depth 141.3 / 134.3, 70.3% of drafts kept, 23,622 MiB;
  `verify-full` 9 ✓ / 2 skipped, vision 4/4. On 0.2.37 (2026-12-21, same card and limit): 133.88 / 166.73, prefill 4,438 /
  4,156, depth 135.1 / 112.0. After a restart its chats were found again on the disk.
- **`SAVE_CHATS=off`** was launched once on one-card Qwen4 and once on Hy4.1-Flash (2026-12-31), on a data volume that already
  held chats of both: a 45,555- and a 39,000-token chat, 45 idle seconds, `verify-full` (no failure) and a stop wrote no chat
  to the volume, and the files saved before were unchanged. The same day it was added for Inkling-2-Mini and launched once
  there: three chats of 48,000 tokens (one replaced in its slot, one still loaded at the stop) and `verify-full` (9 ✓ / 2
  skipped, vision 4/4) wrote none either. Turning saving back on was checked with Strata's own start code on the files that
  launch left, not by a launch.
- **Settings that didn't take effect, fixed 2026-12-31 (our launcher, not this pin):** a changed or removed `SERVED_NAME`,
  `THINKING_BUDGET`, `TEMP`, `TOP_P`, `TOP_K` or `MIN_P` was overridden by the last start's value, which Strata copies into
  each new start ([STRATA.md](../STRATA.md)). One launch of the Muse-Glimmer slug on files as the old launcher leaves them
  (another name, a budget of 256, temperature 1.0): with `TEMP=0.7`, a new name and no budget, the file the server starts
  from held exactly those, and `verify-full` passed (9 ✓ / 2 skipped, vision 4/4). A `top_p` saved through the Settings
  page's own request went into that file alone. That it stays over later starts and loses to a given `TOP_P`, and the
  other models, were checked with Strata's own start code, not by launches.
- **Not booted on this pin:** two-card NemoChonk (IQ3_S and Compact) and the other Flash-Next slugs.

## 0.2.45 (pinned 2026-12-29; rollback 0.2.44)

`ghcr.io/niko1221/strata:0.2.45-cuda13` at `sha256:e0828cfb…` (upstream `233fe3b3`), no release skipped. Most of the
release is a rewrite of the Hy4.1-Flash engine and a new desktop app. Compared by SHA-256 of each component's binaries
against 0.2.44's image:
- **Changed, all to 0.1.97:** the main `strata` engine, `strata-glimmer`, `strata-q4-lite` and `strata-dsv41` (from
  0.1.94), `strata-nemochonk` (from 0.1.96) and `strata-hy4` (from 0.1.95).
- **Byte-identical:** `strata-inkling` and `strata-ling32` (0.1.83). The Inkling slug runs the engine it ran on 0.2.44.

**What reaches our slugs** (NVIDIA Linux; from the release notes and the source, not measured here unless "Boot" says so):
- **Hy4.1-Flash is about 1.5 times as fast and reads prompts twice as fast** (Boot). In the source, four of the five faults
  our launcher works around are fixed; the workarounds stay until the slug is tested without them.
  Strata now passes on the thinking levels a GGUF's template takes (`low`, `high`, `max` for ours).
- **Hy4.1-Flash saves conversations to disk**, up to 32 GiB in the data volume, so a chat picked up after a restart isn't read
  again. [STRATA.md](../STRATA.md) has the folder and the limits. Our warm-up request comes back from there too on
  later starts, so it reads nothing then; the fault it guards against is fixed in 0.2.45's source.
- **NemoChonk reads prompts faster** (Boot), and the two-card freeze with a GGUF
  ([#11547](https://github.com/Niko1221/Strata/issues/11547)) is listed as fixed. The two-card slug keeps `NCX_IQ_DEDUP=0`
  until it is tested without.
- **Pictures on 24 GB cards would move to the card for NemoChonk.** The launcher sets `VISION=cpu` below 40 GB, as before,
  because 1.6 GiB less room can push two cards' experts back to one ([#12150](https://github.com/Niko1221/Strata/issues/12150)).
- **NemoChonk's KV cache goes to host RAM** at a 256K context on a 24 GB card, but for 32,768 positions a layer. With
  drafting on, that gives wrong answers in long chats without an error (`docs/UPSTREAM.md`, Strata #12302), and it slows
  decoding at 90K depth: 67.9 tok/s instead of 123.7 on two cards, 74.7 instead of 111.1 on one, one run each. The
  launcher turns it off (`kv_resident: 0`), on two cards from the pin and on one card since a follow-up the same day.
- **Qwen4's GGUF is prepared differently.** Setup reads it directly instead of writing a trunk view, and on a fresh volume
  the engine then stops while it loads on two cards. The launcher sets `STRATA_QWEN4_DIRECT_GGUF=0`, Strata's switch back.
- **`GPU_ROLES` deletes other models' run configs.** The image's entrypoint drops every saved run config in the folder that
  lacks the roles it is given. The two-card Qwen4 slug is the only one that names roles, so it got a folder of its own
  (`dual-qwen4`).
- **NemoChonk could lose its drafter without a word.** Strata saves `drafting: off` for that model and takes it for a
  person's choice once the run config is gone (another card, or the deletion above). 0.2.44 has the same code. The three
  slugs now name the drafter (`DRAFTING=mtp`).
- **Vision on the CPU** uses at most 70% of the CPU threads, at a lower priority.
- **Not catalogued:** ISTA-DASLab's GSQ-RCO builds of Hy4.1-Flash, which Strata now offers.
- **Still open upstream:** see `docs/UPSTREAM.md`, Strata.

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0 and k8v4 (new: fp8 and k8v8); `strata-inkling --kv` and Muse-Glimmer's
  KV formats are unchanged; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).
- Setup's `ram_gb` values for Flash-Next, `rotational_disk()` and the pinned weights are unchanged.

**Boot** on the reference rig (RTX 3090s at 230 W, a data volume made for this pin; NemoChonk on two cards had started on it
before, without the two launcher changes), each slug on its own boot, `bench.sh` then `verify-full`. 0.2.44's figures are from 2026-12-26, same cards and limit; one boot each:

| | Hy4.1-Flash, one card, 0.2.44 | 0.2.45 | NemoChonk, one card, 0.2.44 | 0.2.45 | NemoChonk, two cards, 0.2.44 | 0.2.45 |
|---|---|---|---|---|---|---|
| Decode narrative / code (tok/s) | 25.38 / 30.40 | 39.70 / 46.00 | 117.47 / 137.17 | 115.89 / 135.12 | 142.89 / 188.09 | 147.19 / 187.45 |
| Decode at 10K / 90K depth (tok/s) | 26.4 / 27.4 | 35.1 / 36.9 | 110.4 / 95.2 | 124.5 / 111.1 | 167.5 / 115.7 | 148.2 / 123.7 |
| Prefill at 10K / 90K (tok/s) | 566 / 518 | 1,053 / 1,036 | 1,724 / 1,677 | 2,548 / 2,452 | 2,995 / 2,794 | 3,778 / 3,409 |
| Drafts kept | 69% | 69% | 68% | 68% | 61% | 58% |
| On the cards (MiB) | 23,556 | 23,456 | 24,006 | 23,994 | 18,420 / 23,646 | 18,548 / 23,646 |

- **Qwen4-35B-A3B on two cards** (last measured on 0.2.28, at 390 W, so not comparable): decode 238.29 / 289.37, prefill
  4,540 / 6,912 at 10K / 90K, 69% of drafts kept, 21,210 / 22,298 MiB.
- **`verify-full`:** no failure on any of the four. NemoChonk 9 ✓ / 2 skipped on one card and on two, Qwen4 the same,
  all with vision 4/4; Hy4.1-Flash 8 ✓ / 3 skipped (text only).
- **NemoChonk on one card was first pinned with Strata's new default**, most of the KV cache in host RAM: 116.25 / 134.41
  tok/s, 120.5 / 74.7 at depth, prefill 2,554 / 2,445. Its answers were wrong (above), so the table has the second boot,
  with the whole cache on the card. A test for Strata #12302 (repeat 90 lines of code with a rename): 26, 88 and 88 lines
  wrong after a 46,733-token prompt with Strata's default, then 75 after a 29,768-token one that reused
  the start of the prompt before it; 0 in all four with the cache on the card, and 0 after prompts of 114,593 and 239,005
  tokens on another boot. `verify-stress` there, on a boot of its own: all checks passed, recall up to 240,895 tokens.
- **Started and `verify-full` only, no speeds:** one-card Qwen4 (`strata/qwen4-35b-a3b-balanced-single`) and
  Muse-Glimmer, 9 ✓ / 0 ✗ / 2 skipped each, the drafter working and vision 4/4.
- **Not booted on this pin:** the Flash-Next and Inkling slugs and NemoChonk Compact, which also gets `DRAFTING=mtp` and
  `kv_resident: 0`.
- **Upstream's own RTX 3090 rows** (other builds than ours) show some slower decoding than on 0.2.44: one-card Qwen4 (IQ2_S)
  202 → 195 tok/s at 8K, 181 → 155 at 64K and 169 → 157 at 128K, and one-card NemoChonk (IQ2_XXS) 129 → 118 at 8K, 55 → 39
  at 64K, but 10 → 18 at 128K. Prompts are read 5–10% and 19–41% faster.

## 0.2.44 (pinned 2026-12-26; rollback 0.2.42)

`ghcr.io/niko1221/strata:0.2.44-cuda13` at `sha256:c6a2b2c6…` (upstream `464a7bde`), with 0.2.43 skipped on the way.
Compared by SHA-256 of each component's binaries against 0.2.42's image:
- **Changed:** `strata-nemochonk` 0.1.94 → 0.1.96 (0.2.44) and `strata-hy4` 0.1.83 → 0.1.95 (0.2.43).
- **Byte-identical:** the main `strata` engine, `strata-glimmer`, `strata-q4-lite` and `strata-dsv41` (all 0.1.94), and
  `strata-inkling` and `strata-ling32` (0.1.83). The Flash-Next, Qwen4, Muse-Glimmer and Inkling slugs run the engine they
  ran on 0.2.42; the changes to setup, `strata launch` and the server are for Hy4 and NemoChonk, plus a plain-words
  message when an engine reports `context_memory`.

**What reaches our slugs** (NVIDIA Linux, the three NemoChonk ones; from the release notes and the source, not measured
here unless "Boot" says so):
- **Drafting on sampled requests is upstream's default** on Ampere, Ada and Blackwell cards from 22 GiB. The two IQ3_S
  slugs already set it (`NCX_SPEC_SAMPLED=1`), so for them nothing changes; the Compact slug doesn't set it and gets it
  from this pin on. `NCX_SPEC_SAMPLED=0` turns it off.
- **Faster decode:** the expert-cache eviction, the input projections, the token filter and the overlap of the shortcut
  experts are reworked. Long prompts are read in larger batches ([#10579](https://github.com/Niko1221/Strata/pull/10579)).
- **Conversations are parked in host RAM by default:** at most 40% of the RAM left after the model is loaded and at most
  8 GiB, off when that comes to under 1 GiB. Switching back to an earlier conversation then skips reading it again. The
  composes don't forward a setting for it.
- **The two-card freeze with a GGUF ([#11547](https://github.com/Niko1221/Strata/issues/11547)) is off the default path.** The expert dedup behind it is now off by default
  on a 24 GB Ampere card; its code is unchanged. With `NCX_IQ_DEDUP=1` the two-card
  slug still froze on every request here, so the compose keeps `NCX_IQ_DEDUP=0`.
- A full context memory now ends the one request with an error instead of the engine, and an expert pool that could hang
  with a GGUF and the drafter is fixed ([#11440](https://github.com/Niko1221/Strata/pull/11440)).
- Strata now pins the IQ3_S GGUF at revision `e9144389`, the one our weights entry already uses: same file, same SHA-256.
- **New, not catalogued by the pin:** 0.2.43's Hy4.1-Flash GGUF engine (AngelSlim's builds, `strata-hy4`). IQ2_CH got a
  one-card slug in a PR of its own, `strata/hy41-flash-iq2ch-single`, with workarounds for five faults of 0.2.44
  ([STRATA.md](../STRATA.md), "Hy4.1-Flash"). Project Maya's one-card slugs of the model are two to three times as fast.
- **Still open upstream:** [#11547](https://github.com/Niko1221/Strata/issues/11547) and [#8112](https://github.com/Niko1221/Strata/issues/8112), Qwen4's tool-markup retry (`docs/UPSTREAM.md`).

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0 and k8v4; `strata-inkling --kv` and Muse-Glimmer's KV formats are
  unchanged; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).
- Setup's `ram_gb` values for Flash-Next, `rotational_disk()` and `setup_config.py` are unchanged.
- The new `strata-nemochonk` still reads `NCX_SPEC_SAMPLED` and `NCX_IQ_DEDUP`.

**Boot** on the reference rig (RTX 3090s at 230 W, fresh data volume), `bench.sh` then `verify-full` on the same boot.
`strata/nemochonk-nano-95b-a7b-iq3s-single` is the one-slug rule's pick; the two-card slug was booted too, because of its
freeze workaround. 0.2.42's figures are from 2026-12-25, same cards and limit, on the regular data volume:

| | One card, 0.2.42 | One card, 0.2.44 | Two cards, 0.2.42 | Two cards, 0.2.44 |
|---|---|---|---|---|
| Decode narrative / code (tok/s) | 100.92 / 122.68 | 117.47 / 137.17 | 128.42 / 163.26 | 142.89 / 188.09 |
| Decode at 10K / 90K depth (tok/s) | 92.5 / 86.7 | 110.4 / 95.2 | 116.7 / 106.2 | 167.5 / 115.7 |
| Prefill at 10K / 90K (tok/s) | 1,769 / 1,703 | 1,724 / 1,677 | 3,041 / 2,836 | 2,995 / 2,794 |
| TTFT narrative / code (ms) | 103 / 28 | 90 / 27 | 60 / 20 | 54 / 17 |
| Experts on the cards | 7,603 of 14,336 | 7,479 of 14,336 | all | all |
| On the cards (MiB) | 24,006 | 24,006 | 18,278 / 23,646 | 18,420 / 23,646 |
| Drafts kept | 67% | 68% | 58% | 61% |
| MemAvailable fell (GB) | 41.9 | 45.6 | 7.5 | 9.7 |

- **One card is 16% faster on narrative and 12% on code**, and reads prompts 1.5–2.5% slower; one boot each.
- **Two cards are 11% faster on narrative and 15% on code**, and also read prompts 1.5% slower; one boot each. One of the
  five narrative replies on 0.2.44 stopped after 25 tokens; without it the mean is 144.6. The 10K-depth decode there
  varied between 145 and 190.
- **`verify-full`:** one card 9 ✓ / 0 ✗ / 2 skipped (Genesis, the QEngine-only thinking counters), vision 4/4, draft
  acceptance 0.90; two cards the same count, vision 4/4, draft acceptance 0.92.
- The extra RAM is the parked conversations. The slugs' declared host RAM doesn't include them: the engine sizes that part
  by what is free.

## 0.2.42 (pinned 2026-12-24; rollback 0.2.41)

`ghcr.io/niko1221/strata:0.2.42-cuda13` at `sha256:ad485eaf…` (upstream `64056e7d`). Most of the release is for Intel
Arc, AMD, Macs and NemoChonk's GSQ-RCO GGUF builds, which got their slugs after the pin (below). Compared by SHA-256 of each component's binaries against
0.2.41's image:
- **Changed, 0.1.93 → 0.1.94:** the main `strata` engine, `strata-glimmer`, `strata-nemochonk`, `strata-q4-lite` and
  `strata-dsv41`.
- **Byte-identical:** `strata-inkling` 0.1.83 (and the uncatalogued hy4 / ling32 0.1.83).

**What reaches our slugs** (NVIDIA Linux; from the release notes and the source, not measured here unless "Boot" says so):
- **Muse-Glimmer 1.5 30B (`strata-glimmer`):** a follow-up turn no longer falls back to reading the whole prompt again
  after a DFlash-2 rollback or once the conversation holds an image ([#11186](https://github.com/Niko1221/Strata/issues/11186), [#10996](https://github.com/Niko1221/Strata/issues/10996); upstream measured an 18K
  rollback at 69 ms instead of 1,399 on an RTX 5090). `number` tool arguments keep their digits ([#11144](https://github.com/Niko1221/Strata/issues/11144)),
  `<function name="…">` in a normal answer stays text ([#11237](https://github.com/Niko1221/Strata/issues/11237)), and `/metrics` reports the drafter ([#11191](https://github.com/Niko1221/Strata/pull/11191)).
- **NemoChonk Compact (`strata-nemochonk`):**
  - a sampled request without a `seed` gets a random one; before, the engine used 42 every time, so a retry repeated
    the same answer;
  - a thinking budget now closes the reasoning with the model's own `[/THINK]` token, and the reasoning-loop recovery
    sees NemoChonk's reasoning;
  - a tool call with an unclosed array is repaired and the calls after it are kept ([#11230](https://github.com/Niko1221/Strata/pull/11230)), and an
    expert-promotion race is fixed ([#11187](https://github.com/Niko1221/Strata/pull/11187)).
- **Qwen3.8-Flash-Next (main `strata`):** every expert slot lent to a prompt is restored in the partial layout
  ([#11210](https://github.com/Niko1221/Strata/pull/11210)), saved conversations survive restarts better ([#10986](https://github.com/Niko1221/Strata/pull/10986), [#11228](https://github.com/Niko1221/Strata/pull/11228)), and a draft window priced too high by
  a cold start is tried again after 16 rounds instead of 300 ([#11211](https://github.com/Niko1221/Strata/pull/11211)). Not booted on this pin.
- **Every slug:** streamed replies use HTTP/1.1 chunked framing ([#10350](https://github.com/Niko1221/Strata/pull/10350)); an answer stays in `content` when the
  template already closed the thinking ([#11216](https://github.com/Niko1221/Strata/pull/11216)); a tool argument that holds XML `<parameter>` elements stays whole
  ([#11220](https://github.com/Niko1221/Strata/pull/11220)).
- **New in this release, not catalogued by the pin:** ISTA-DASLab's five GSQ-RCO GGUFs of NemoChonk-Nano-95B-A7B, with their
  expert placement and a two-card fix. IQ3_S got two slugs in a PR of its own,
  `strata/nemochonk-nano-95b-a7b-iq3s-single` and `-dual` ([STRATA.md](../STRATA.md), "NemoChonk-Nano-95B-A7B").
- **Not for our slugs:** DeepSeek's opt-in `--decode-graphs` and `--gpu-mode peer`, and the opt-in
  `STRATA_EXPERT_I8_KQUANTS`, the only new engine switch (off by default; it can change answers).
- **Still open upstream:** [#8112](https://github.com/Niko1221/Strata/issues/8112), Qwen4's tool-markup retry (`docs/UPSTREAM.md`).

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0 and k8v4 (plus fp8 / k8v8); `strata-inkling --kv` and Muse-Glimmer's
  KV formats are unchanged; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).
- Setup's `ram_gb` values and `setup_config.py`, which the Flash-Next host-RAM headers copy from, are unchanged.

**Boot** on the reference rig (GPU0, RTX 3090, 230 W, fresh data volume), `bench.sh` then `verify-full` on the same boot of
`strata/muse-glimmer-1.5-30b-iq3s-single` (the one-slug rule's pick):

| | 0.2.41, fresh data volume | 0.2.42, fresh data volume |
|---|---|---|
| Decode narrative / code (tok/s) | 51.41 / 87.17 | 51.22 / 86.74 |
| Prefill at 10K / 90K (tok/s) | 1,075 / 952 | 1,052 / 972 |
| On the card | 20,528 MiB | 20,548 MiB |
| Ready | 44 s | 36 s |
| DFlash-2 drafts accepted | 12.3% (regular volume) | 12.3% |

- **Same speed as 0.2.41**, one boot each. TTFT 69 / 70 ms, server RSS 3.3 GiB, no serving pages in swap.
- **`verify-full`:** 9 ✓ / 0 ✗ / 2 skipped (Genesis, the QEngine-only thinking counters). Vision passes 4/4; its skip on
  0.2.41 was the check's token cap, which #2382 widened, not the engine.

## 0.2.41 (pinned 2026-12-23; rollback 0.2.40)

`ghcr.io/niko1221/strata:0.2.41-cuda13` at `sha256:c68fb8af…` (upstream `b931c306`). Refreshed engines across every
platform. Compared with 0.2.40's image:
- **Changed:** the main `strata` engine 0.1.91 → 0.1.93, `strata-glimmer` 0.1.91 → 0.1.93, `strata-nemochonk`
  0.1.91 → 0.1.93, `strata-dsv41` 0.1.91 → 0.1.93 and `strata-q4-lite` 0.1.89 → 0.1.93.
- **Byte-identical:** `strata-inkling` 0.1.83 (and the uncatalogued hy4 / ling32 0.1.83).

**What reaches our slugs** (NVIDIA Linux):
- **Muse-Glimmer 1.5 30B (`strata-glimmer`):** RTX 30/40/50-series quantized-KV long-context generation speedups
  ([#10799](https://github.com/Niko1221/Strata/pull/10799)), optional `--draft-k 7` (up to +13% on lower-acceptance
  coding workloads, [#11093](https://github.com/Niko1221/Strata/pull/11093)), multi-GPU setup now writes the matching
  GPU list into the run config ([#10990](https://github.com/Niko1221/Strata/issues/10990) — the bug that broke a
  two-card `--gpus 2` install, which this pin is required for), concurrent response mixing fixed
  ([#10851](https://github.com/Niko1221/Strata/issues/10851),
  [#10917](https://github.com/Niko1221/Strata/pull/10917)), aspect-ratio-preserving vision
  ([#11109](https://github.com/Niko1221/Strata/issues/11109)), nullable string tool parameters
  ([#10918](https://github.com/Niko1221/Strata/pull/10918)), invisible-character tool-name hardening
  ([#10919](https://github.com/Niko1221/Strata/pull/10919)) and the spurious startup flag warning removed
  ([#10921](https://github.com/Niko1221/Strata/pull/10921)). Kujirachan CHiPS-Abliterated builds join the catalog
  (no slug here).
- **Qwen4-35B-A3B (`strata-q4-lite`, both slugs):** the Qwen4 engine reaches 0.1.93 everywhere; the 6–16 GB
  prefill-crash and crash fixes, and the AMD / Apple fixes, don't apply to our 3090s.
- **NemoChonk Compact (`strata-nemochonk`):** short-prompt startup crash fixed
  ([#11047](https://github.com/Niko1221/Strata/issues/11047)), pinned-RAM sizing polish
  ([#10948](https://github.com/Niko1221/Strata/issues/10948)), async transfer race fixed
  ([#10476](https://github.com/Niko1221/Strata/pull/10476)); the Windows CPU-assisted decode +86% does not apply.
- **Qwen3.8-Flash-Next (main `strata`):** refreshed to 0.1.93; the notes name no Flash-Next-specific change, so not
  booted on this pin (the one-slug pick is Glimmer).
- **Every slug:** single-pass startup loading (~7 s faster, [#11036](https://github.com/Niko1221/Strata/pull/11036)),
  raw-prompt `POST /v1/completions`, run-config `max_tokens` as the server's default answer cap (advertised in
  `/v1/models` and `/props`), and the 0.2.41 Control / app changes.
- **Not for the container:** the redesigned standalone Web UI, TUI / desktop changes, and OpenCC
  Simplified↔Traditional conversion (opt-in wiring).

**Checked:**
- `strata launch --kv` still offers fp16, int8, q4_0 and k8v4 (plus fp8 / k8v8).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4; Muse-Glimmer's KV formats still include auto, fp16,
  q8_0, q5_0, q4_1 and q4_0; `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys
  (`engine_config_reads verify strata --record`).
- `strata-glimmer --help` now offers `--draft-k 4|7|8|15`; the launcher does not pass a draft-k flag.

**Boot**, on a contributor rig (RTX 3090, 260 W power limit, existing data volume), `bench.sh` then `verify-full` on the same boot:
- **The slug:** `strata/muse-glimmer-1.5-30b-iq3s-single` (the one-slug rule's pick, and an engine this release changes).
- **Start:** ready in 16 s.
- **`bench.sh`:** 66.28 / 108.26 tok/s narrative / code (decode, CV 2.3 / 0.4%; wall 66.03 / 107.07), TTFT 57 / 58 ms,
  prefill 1,304 / 1,122 tok/s at 10K / 90K, decode at 10K / 90K depth 61.3 / 42.3 (prompted), DFlash-2 drafts accepted
  12.2% (engine decode 77.32, engine prefill 1,157.61), 20,528 MiB on the card, server RSS 3.4 GiB.
- **`verify-full`**: 8 ✓ / 0 ✗ / 3 skipped (Genesis, the QEngine-only thinking counters, and vision: the probe's reply
  came back empty while the model reasons). The first attempt failed step 6 (streaming tool-call, thinking-on:
  `NONE:finish=length` at its 256-token cap) and passed when re-run on the same boot. That is the step's cap, not the
  parser: Glimmer, which always reasons, answers step 6's request with one of two replies, about 120 or about 287
  tokens, and the long one doesn't fit in 256. On the reference rig ten tries of the request passed 1 of 10 at 256
  tokens on 0.2.41 (9 of 10 on 0.2.40) and 10 of 10 at 512, each with the call parsed and `finish_reason=tool_calls`.
  #2376 raises the step's cap to 512.
- **Against 0.2.40:** the 0.2.40 figures (36.97 / 72.70 decode, prefill 886–894 / 797, 17,586 MiB on the card) come
  from the reference rig at 230 W, so against this boot they cross rigs and power limits. The reference-rig boots below
  are the like-for-like comparison.

**Reference-rig boots** (GPU0, RTX 3090, 230 W: the card and limit of the 0.2.40 figures), `bench.sh` on each:

| | 0.2.40 (two boots) | 0.2.41, fresh data volume | 0.2.41, regular data volume |
|---|---|---|---|
| Decode narrative / code (tok/s) | 36.97 / 72.70, 36.98 / 72.83 | 51.41 / 87.17 | 51.35 / 86.75 |
| Prefill at 10K / 90K (tok/s) | 886–902 / 797 | 1,075 / 952 | 1,086 / 966 |
| Decode at 10K / 90K depth (prompted) | 38.8–41.2 / 36.2–39.4 | 55.8 / 48.2 | 59.7 / 46.0 |
| On the card | 17,586 MiB | 20,528 MiB | 20,528 MiB |
| Ready | 44 s | 44 s | 20 s |
| DFlash-2 drafts accepted | 12.0–12.1% | 12.3% | 12.3% |

- **Like for like:** +39% narrative, +20% code and +20% prefill. The +2.9 GiB on the card is the engine's: both
  0.2.41 boots, and the contributor boot, read 20,528 MiB.
- **`verify-full`** on the fresh-volume boot: 7 ✓ / 1 ✗ / 3 skipped, the failure step 6 at its 256-token cap as above.
  On a third boot, from `master` after this pin merged, with #2376's 512-token cap: 8 ✓ / 0 ✗ / 3 skipped on three runs,
  while the 256-token step failed on the same boot.

## 0.2.40 (pinned 2026-12-23; rollback 0.2.38; 0.2.39 not pinned on its own)

`ghcr.io/niko1221/strata:0.2.40-cuda13` at `sha256:64495e6e…` (upstream `715c2c3b`). 0.2.39 carries the engine
changes; 0.2.40 is a hotfix of the app and Control (0.1.92) that keeps 0.2.39's engines. Compared by SHA-256 of each
component's binaries against 0.2.38's image:
- **Changed:** the main `strata` engine 0.1.84 → 0.1.91 (archs now 75;80;86;89;90;120), `strata-nemochonk`
  0.1.88 → 0.1.91, `strata-glimmer` 0.1.90 → 0.1.91.
- **Byte-identical:** `strata-inkling` 0.1.83 and `strata-q4-lite` 0.1.89 (and the uncatalogued hy4 / ling32 0.1.83).
- **New:** `strata-dsv41` 0.1.91, DeepSeek-V4.1-Flash-1214. Its catalog in 0.2.40 is ISTA's GSQ-RCO IQ1_S / IQ1_M /
  IQ2_XXS five-shard GGUFs with an IQ4_NL Engram table, an MXFP4 DSpark-3 drafter and a Q8_0 projector. Not catalogued.
- **Removed:** the main engine's two-card split binaries `strata-split-2-sm86` and `-sm120`. Control still has the
  split rules and now declines with "this engine package has no strata-split-2", so a two-card start runs the normal
  `strata` binary on a layer split. The Qwen4 and NemoChonk dual slugs (262K) were above the rule's 131072 limit.
  The four Flash-Next dual slugs run at 131072, so they could have met it; which binary they ran on 0.2.38 was not
  read (the one dual boot read, `ud-iq3xxs-dual` on 0.2.17, ran the layer split), and none was booted on this pin.

**What reaches our slugs** (0.2.39's notes, NVIDIA Linux):
- **Muse-Glimmer 1.5 30B (`strata-glimmer`):** a ~150 ms pause per short request removed on NVIDIA
  ([#10790](https://github.com/Niko1221/Strata/issues/10790)); Stop cancels image encoding and generation at once.
  The Windows CPU vision, Mac long-context and Intel Arc sampling fixes don't apply here.
- **NemoChonk Compact (`strata-nemochonk`):** memory-growth crashes past 8K / 32K / 112K / 500K tokens with a Q8_0 cache
  and multi-GPU peer pooling ([#10619](https://github.com/Niko1221/Strata/issues/10619),
  [#10667](https://github.com/Niko1221/Strata/issues/10667), [#10711](https://github.com/Niko1221/Strata/issues/10711),
  [#10922](https://github.com/Niko1221/Strata/issues/10922)); tool-call arguments stream; non-greedy sampling on the GPU;
  `--kv` wired; `--vram-reserve-mib` no longer subtracted twice; better multi-turn caching. Its download list gains a
  GSQ-RCO GGUF entry, switched off (`gsqrco_released: false`).
- **Qwen4-35B-A3B (both Strata slugs): no engine change.** Its `q4_lite` component, every binary in it, is
  byte-identical to 0.2.38's (0.1.89), so the notes' "Qwen4 engine fixes" are either already in our pin or in
  components we don't run. What reaches it is Control's: Qwen4's DFlash-2 pack has a new SHA-256
  ([#10718](https://github.com/Niko1221/Strata/issues/10718): packs built before 0.2.37 lack a header line), and Control
  still accepts the old one, so an installed pack stays valid.
- **Qwen3.8-Flash-Next (main `strata`, 0.1.84 → 0.1.91):** a new build of the engine its seven slugs run. The notes name
  no Flash-Next change; the binary differs, so the speed and the drafting split on two cards (above) are not measured
  on this pin.
- **Every slug (Control):** the `/v1` request body limit rises from 12 MiB to 128 MiB (`STRATA_MAX_BODY_MIB`), with an
  HTTP 413 beyond it ([#10675](https://github.com/Niko1221/Strata/issues/10675)).
- **Inkling-2-Mini:** the same engine build as 0.2.38. Only the image changes.
- **Not for the container:** the TUI's model delete, Hugging Face cache reuse, the display-aware GPU reserve, the
  Desktop badges, and 0.2.40's download and setup fixes for the app.

**Checked:**
- `strata launch --kv` still offers every format our launcher uses (new: `fp8`, `k8v8`).
- `strata-inkling --kv` still takes fp16, fp8, k8v8 and k8v4, Muse-Glimmer's KV formats still include auto, fp16,
  q8_0, q5_0, q4_1 and q4_0, and `--spec` still says setup writes 4.
- The entrypoint still reads the nine settings the launcher sets, and the image reads all 12 settings keys.

**Boot**, on the reference rig with a fresh data volume, GPU0 at 230 W, `bench.sh` then `verify-full` on the same boot:
- **The slug:** `strata/muse-glimmer-1.5-30b-iq3s-single` (the one-slug rule's pick, and an engine this release changes).
- **Start:** ready in 44 s on the fresh volume (0.2.38: 36 s).
- **`bench.sh`:** 36.97 / 72.70 tok/s narrative / code (decode, CV 0.4 / 0.1%; wall 36.84 / 71.76), TTFT 94 / 97 ms,
  prefill 886-894 / 797 tok/s at 10K / 90K, decode at 10K / 90K depth 38.8 / 39.4 (prompted), DFlash-2 drafts accepted
  12.0%, 17,586 MiB on the card (as on 0.2.38).
- **`verify-full`** on the same boot: 8 ✓ / 0 ✗ / 3 skipped (Genesis, the QEngine-only thinking counters, and vision:
  the probe's reply came back empty while the model reasons, as on 0.2.38).
- **Against 0.2.38** on the same slug and card (its first boot, 2026-12-22): 39.97 / 73.14, TTFT 98 ms, prefill 893 /
  787, drafts accepted 14.0%. Code, prefill and TTFT match; narrative is 7.5% lower with fewer drafts accepted. One boot
  each, and between-boot spread on this rig has reached 10% on one metric, so this is not attributed to the release.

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
