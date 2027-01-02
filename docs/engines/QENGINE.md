# QEngine — bpx03's C++/CUDA engines, one per model, tuned for RTX 3090s

**Engine id:** `qengine` · **Slug prefix:** `qengine/` · **Status:** 20 slugs for seven models, on one to four cards. The two-card 27B is ⚠️ Production w/ caveats, its three- and four-card copies are 🧪 Experimental, and all the others are 🐣 Incubating. The three- and four-card 27B and Flash-Next slugs are not booted on the reference rig ([Slugs](#slugs)) · **Requires:** NVIDIA RTX 3090s (sm_86, the card QEngine is tuned for), ideally three; a driver with CUDA 13.1 support. From 1.3.4 the images also carry sm_89 and sm_120 code, untuned. Community runs on sm_120: Flash-Next on two RTX 5090s ([#1826](https://github.com/noonghunna/club-3090/issues/1826), a local build), and both engines on four RTX 5080s ([#1942](https://github.com/noonghunna/club-3090/issues/1942), the image; the 27B booted at TP2, TP3 and TP4, and took images at TP4 with `--vision 1`, [#1953](https://github.com/noonghunna/club-3090/issues/1953); both engines on 1.3.5 at TP2, TP3 and TP4, [#1966](https://github.com/noonghunna/club-3090/issues/1966))

> **License: MIT from 1.3.5.8.** Versions up to 1.3.5.7, the rollback images below, were released under the PolyForm Noncommercial License 1.0.0, free for non-commercial use only. The model weights keep their own licences: the Flash-Next folder carries the Qwen Community License 1.0, and RedHatAI's 27B checkpoint and the DFlash2 drafter are Apache-2.0.

## What it is

[QEngine](https://github.com/bpx03/QEngine) (Krzysztof Jagus) is a set of independent C++/CUDA inference engines (`libqengine.so` for the 27B plus one library per model family: nine engines in the 2.7.3 image, of which we serve seven; ~230k lines in `src/`) behind one Python server. Its first and main target is one model on one kind of machine: **Qwen3.8-27B INT4** (RedHatAI's compressed-tensors W4A16 checkpoint and its MTP head) on **three RTX 3090s** with tensor parallel 3 over PCIe. It isn't a fork of any engine we ship, so its lineage class is `new` ([ADDING_ENGINES.md](../ADDING_ENGINES.md)).

What it does, from its README:
- **INT4 weights**, repacked at load into tensor-core layouts, with an INT4 GEMV for decode and an INT4 GEMM for prefill.
- **Tensor parallel over PCIe**, with the all-reduces inside the kernels. It uses GPU-to-GPU P2P when the driver grants it, and otherwise a slower path through host memory.
- **MTP speculative decoding**, with 1–7 drafts a step chosen from the measured acceptance. The author also publishes an MTP head fine-tuned on the engine's own answers (`model_mtp_ft.safetensors`, a release asset). It adds **lookup drafts** from the token history.
- **FP8 (e4m3) K / V** in a shared pool per GPU, up to 262,144 tokens a conversation, with prefix and KV reuse and a host-RAM archive of evicted conversations.
- **Continuous batching** of up to 32 sequences, structured output (llguidance), tool calls, and thinking on or off with reasoning-effort levels.
- **OpenAI- and Anthropic-compatible APIs** (`/v1/chat/completions`, `/v1/models`, `/v1/messages`) on port 8080, `/health`, and a dashboard with Prometheus metrics on port 9393.

**Cards:** three are the tuned configuration. The author has measured two (72–85% of the three-card throughput, full 262K context). From 1.5 the README serves 16 slots on two cards, as on three, with `QE_MAX_SEQS=32` opt-in; up to 1.3.6 it ran two cards at 32. One card is experimental: `QE_MAX_SEQS` takes 1–32 (default 16, lowered at start to what fits); 1–4 keeps long context.

**Models:** Qwen3.8-27B, RedHatAI's INT4 only. It reads `weight_packed` / `weight_scale` (compressed-tensors `pack-quantized`), so other INT4 checkpoints don't load, including our AutoRound one (`auto_gptq` packing: `qweight` / `qzeros` / `scales`). That one has the same scheme (int4, symmetric, group 128, the same layers) but a different file layout and different rounding. Its 1.3 release adds a second engine for **Qwen3.8-Flash-Next** (`libqflash.so`), which reads only the author's own INT4 layout ([bpx03/Qwen3.8-Flash-Next-QEngine](https://huggingface.co/bpx03/Qwen3.8-Flash-Next-QEngine), converted from Intel's AutoRound checkpoint). Upstream called it a preview until its docs dropped the label; its model page now links quality results. 1.3-rc4 fixes that engine's INT8 MoE prefill kernel, which now and then gave a few tokens wrong activations, mostly on two GPUs.

**Windows / WSL2.** Under WSL2 (Docker Desktop, or docker inside a WSL2 distro) QEngine needs 1.7.4 or later. Before 1.7.4, registered host memory wasn't reachable at its host address there, and decode could fail with non-finite values within the first steps ([bpx03/QEngine#73](https://github.com/bpx03/QEngine/issues/73)). 1.7.4 registers pinned host buffers in one piece. QEngine's author doesn't support WSL2.

## Image

The author publishes `ghcr.io/bpx03/qengine` in two forms per release: `:<release>`, text only (about 1 GB to pull since 1.5.0 added three more engines), and `:<release>-vision`, which adds PyTorch for the vision encoder (about 4 GB to pull). Each image's `org.opencontainers.image.revision` label names its build commit. For 2.7.3 that is git tag `v2.7.3` (`f5d940ad`), whose `server/` the image's `/app/server` matches byte for byte, with `VERSION` 2.7.3. From 2.0.0 the images are built and pushed by the repository's GitHub Actions workflow from the release tag. Only 1.7.0's label (`07833a9b`) was a commit that isn't on the public repo, because releases are squashed onto `main`. The profile pins **`2.7.3-vision`** by digest (`sha256:63267e63…`, source `f5d940ad` = git tag `v2.7.3`), upstream's stable release. 1.7.0 came out the same day as 1.7.1 and was never pinned on its own. The rollback is 2.7.2-vision (`sha256:07906a25…`), the previous stable pin, or 1.3.5.7-vision (`sha256:2d790174…`), the last under the PolyForm Noncommercial licence, and the launchers inject the pin as `QENGINE_IMAGE`. Its server, engine libraries and entrypoint are byte-identical to the text image's, so text serving is the same in either; the vision image is what lets the slugs take images.

**Earlier releases:** the notes of the pins from 1.3.3.1 to 1.6.2 are in [changelogs/QENGINE.md](changelogs/QENGINE.md), and so are 1.7.0's to 1.7.4's, 2.0.0's, 2.1.0's, 2.5.0's, 2.6.0's, 2.6.1's, 2.6.2's, 2.7.0's, 2.7.1's, 2.7.2's, the current pin's (2.7.3) and every later bump's; a "(1.3.5.8 above)" further down points there. The paragraphs and bullets from here to 1.3.6 are the parts of those notes that also document a setting the composes forward.

**1.3.4.1** (released 2026-11-02 and pinned with 1.3.4.2 the same day) fixes Flash-Next's CUDA graphs running out of VRAM under agent load (the 1.3.4 known issue, seen in #1846's 8-pack gate). The cached graphs of an agent load need about 300 MB a card and had grown into the 256 MB margin the expert cache leaves free; the engine now keeps its own room for them, `FLASH_GRAPH_MB` (256 MB a card, half of it out of that margin), frees the least recently used graphs to stay inside it, and builds a prompt-shaped graph only when that shape came back within the last 64 prompt steps (`FLASH_PFGRAPH_WINDOW`). Upstream's cost: about 0.8% fewer expert groups on the GPU, decode within 1%. `/api/stats` gains a `graphs` block per card. The Flash-Next slug forwards both settings. A steering vector that can't be loaded no longer stops the server (our composes set none by default; see [Activation steering](#activation-steering)). 1.3.4.1 also ships **new default Flash-Next weights**: the DeltaNet projections in INT8 and the shared expert and n-gram projections calibrated with GPTQ, the routed experts unchanged. Upstream measured next-token KL against the BF16 model at 0.119 against 0.267 (top-1 agreement 89.1% against 83.3%, on jyohukuchan's public reference set), for about 4% slower single-stream decode and 5% with 8 conversations, prefill unchanged, and a 129 GB download. The Flash-Next slug runs these weights (the model profile pins their revision, `c0022018`); QEngine 1.3.4 and older stop at load on them, so the engine pin and the weights move together. The earlier files stay on the Hub as revision `v1.3.4`. Upstream's club-3090 8-pack with them: 117.0 / 124.7 of 150 (thinking off / on, 3 runs), against 114.7 / 128.7 with the earlier files; the run ranges overlap. The 27B engine is unchanged.

**1.3.4.2** (pinned 2026-11-02) makes Flash-Next decode faster and changes neither weights nor the 27B (its output is bit for bit 1.3.4.1's). Upstream on three cards, against 1.3.4.1 on the same day: single-stream decode +7.5% narrative and +9% code, decode at 10K / 90K depth +12%, 8 agents at once 897 → 1,022 tok/s (+14%), prefill +1 to +3%; on two cards, 359 tok/s with 8 agents. That wins back the new weights' decode cost. One conversation's output is bit for bit 1.3.4.1's; with several at once the attention partial results merge in another order, so tokens can differ in rare places (KL to BF16 unchanged). The changes: batched-decode attention splits its keys by length instead of always 8 ways (`FLASH_ATTN_DMIN`, 16; the Flash-Next slug forwards it), the small all-reduces and all-gathers of a decode step go card to card over P2P, and the attention queries cross as fp16. The dashboard's agents table and `qetop`, broken since 1.3.4, work again, and both show the running version and build (`/api/stats` `version`, `build`; its `history` counters moved to `history_drops`). Its three other new settings, `QE_AR_SPLIT`, `QE_AG_LL` and `FLASH_QX16_DEC`, are off switches for debugging (upstream's `docs/advanced.md`), so like QEngine's other debugging settings the composes don't forward them. Booted on both slugs on the reference rig (2026-11-02): verify-full passes with vision 4/4 on each, Flash-Next on the new weights (MTP acceptance length 3.97; host RAM at ready 87.4 GiB, inside the slug's 88).

From the **1.3.5.4** notes:
- **Not forwarded:** `QE_NUMA` (sets the NUMA nodes of pinned host memory by hand, for boards that report no node for a card; the reference rig has one node) and `FLASH_SLOT_LOG` (a log switch). From 2026-11-10 the three- and four-card slugs forward `QE_NUMA`: those machines are more often multi-node boards (EPYC, Threadripper, dual-socket); the two-card slugs still don't.

From the **1.3.5.6** notes, its 1.3.5.5 part:
  - Flash-Next with `FLASH_KV=ram` no longer counts its host-RAM KV pool twice in the host-RAM plan, which pushed a host short of RAM into swap. The plan now fits the experts, the n-gram table and the pool under `MemAvailable` and shrinks the archive first. `FLASH_KV=ram` is opt-in on our slug.

From the **1.3.5.8** notes:
- **Flash-Next on two cards: sub-agents no longer slow a long main conversation** ([#2002](https://github.com/noonghunna/club-3090/discussions/2002), Berberian007, who measured `FLASH_KV=ram` 26–32% faster there). With the KV in VRAM, a main conversation that grew had to move above finished sub-agents' regions, and the expert cache lost the VRAM above it. Now idle conversations move out of its way, and under expert-cache pressure an idle one above every generating conversation leaves VRAM for the archive after 0.5 s (`FLASH_EC_RECLAIM_ABOVE_S`, forwarded by the Flash-Next composes; negative turns it off). Upstream, on a Claude-Code-style run to 115K tokens with two sub-agents a turn: decode within 1% of `FLASH_KV=ram` a step, and each main turn 7–8% shorter, because prefill stays faster with the KV in VRAM. `FLASH_KV=vram` stays the two-card default. Not re-measured here.

From the **1.3.6** notes:
- **A 4-bit KV cache, opt-in:** `QE_KV_BITS=4` (27B) and `FLASH_KV_BITS=4` (Flash-Next) store the KV in 4 bits instead of FP8, for more context on small cards. It is not lossless (next-token KL 4.4e-3 against FP8's 1.5e-3 on the 27B). A contributor measured both models at TP4 on 4× RTX 5080 with QEngine 1.3.6 ([#2033](https://github.com/noonghunna/club-3090/issues/2033)). On the 27B (one boot), 4-bit held 1,712,128 tokens of KV where FP8 held 601,088 (2.85×) in the same VRAM, with decode level and the 262K ladder filling the same 91%: room for more conversations, not a longer window. On Flash-Next, with a 1M window in host RAM, it pinned 18.2 GB less host RAM, decoded 5–10% slower, and scored 127 of 150 on the thinking-off 8-pack against FP8's 129. Near the far end of the window it can fail: in all five 4-bit draws of the long-context ladder the first miss came at 843–873K tokens (80–83% of the window; the last rung passed was 813–843K), each a refusal ("not present"), while both FP8 draws passed every rung up to 962,551. The fifth ran with the host-RAM archive off, so the archive isn't the cause. Those five draws are not a ceiling: in a later series at 910K, ten fixed prompts an arm, 4-bit passed 9 of 10 and FP8 10 of 10, and ten draws a side can't measure a rate. On a second boot of each arm, both passed six fixed prompts at 700K with the same answers, and four of the 910K prompts again, so the 4-bit misses stay near the top of the window. The one 4-bit refusal there followed the ladder's question sentence ("In the middle of the document above I wrote…"): asked "Somewhere in the document above…" instead, the same prompt was answered, and moving the hidden phrase to 25% or 75% of the prompt changed nothing (24 of 24 draws passed, 12 an arm). So a ladder miss near the top of a 4-bit window may measure how the model takes that sentence as much as the cache. A bench doesn't show this cost; only the ladder does. The 27B doesn't pay it: at 1M with 4-bit, its pool grew 1.48× and all 30 rungs passed, filling to 962,552 tokens against FP8's 962,554. FP8 stays the default; the composes pass either setting through. From 2.7.3 `--kv-bits <n>` (or `QE_KV_BITS`) picks the format on every model, through `QE_EXTRA_ARGS`: 16, 8 or 4 on the 27B, Inkling, NemoChonk and Glimmer, 8 or 4 on Flash-Next and Qwen4. Upstream's distances and room per format: [docs/kv-speeds.md](https://github.com/bpx03/QEngine/blob/v2.7.3/docs/kv-speeds.md).

**Vision (`VISION`, default 1):** both slugs accept images (OpenAI `image_url`, data URLs or http(s); Anthropic `image` blocks) through QEngine's `--vision 1`. Both weights folders carry the checkpoint's vision tower. The encoder runs in PyTorch on the last card. Flash-Next keeps the encoder's blocks in pinned host RAM and copies them to the card one block at a time for each image; the 27B keeps them on the card (QEngine's `QE_VISION_STREAM`, 1 by default for Flash-Next only; [#1953](https://github.com/noonghunna/club-3090/issues/1953)). Measured on the reference rig (2026-10-31, verify-full vision 4/4 on both): on the 27B, the encoder and PyTorch's CUDA context on GPU1 shrink the KV pool from 374,784 to 289,792 tokens (-23%), because tensor parallel sizes it by the smaller card; it still holds a full 262K context, and `VISION=0` gives the pool back. On 1.3.5 the pool with vision measured 368,640 tokens (2026-11-06, two boots); we haven't traced which change gave the room back. On 1.3.5.9 the DFlash2 drafter takes 0.82 GB a card, and the pool is 316,416 (2026-11-13). On Flash-Next, GPU1's expert budget goes from 15.73 to 15.05 GiB (1,485 fewer resident expert groups, ~2.4% of both cards'), the KV pool is unchanged, and MemAvailable at ready fell 88.2 GiB against 85.5 on the text image. Upstream measured text output unchanged by the feature and agent throughput the same (536 vs 537 tok/s, three cards); it has no vision quality benchmark yet, and video isn't supported. `VISION=0` turns it off; the compose stops with the reason if `VISION=1` meets an image without PyTorch. QEngine 1.3.4 listed one known issue: with vision on, agent workloads may briefly drop CUDA graphs under VRAM pressure, and the engine recovers. 1.3.4.1 fixes it in the Flash-Next engine (the 27B's is unchanged): see below.

## Settings

Its own environment variables (the image's entrypoint passes `QE_EXTRA_ARGS` to `server/app.py`):

| Variable | Default | What |
|---|---|---|
| `QE_GPUS` | `0,1,2` | the GPUs, as the container sees them |
| `QE_MAX_SEQS` | 16 | sequence slots, up to 32; from 2.1.0 the most conversations at once, each slot taking memory only while its conversation is active (`QE_SLOT_LAZY=0` gives 2.0's fixed slots) |
| `QE_RESERVE_GB` | 1.5 | VRAM left outside the KV pool, per card |
| `QE_KV_ARCHIVE_GB` | 32 | the host-RAM archive of evicted conversations |
| `QE_P2P` | auto | 0 forces the host-memory path: every collective goes through pinned host memory, so the copy engine, which also uses the peer link, goes too. A driver that refuses peer access gives the same path: on four RTX 5080s running the stock driver module in place of a P2P-patched one (`nvidia-smi topo -p2p r` reads CNS), the 27B at TP4 on 1.3.5.7 measured within 1.5% of `QE_P2P=0` in decode and prefill ([#1966](https://github.com/noonghunna/club-3090/issues/1966#issuecomment-6803041617)). On Flash-Next, whether that pays depends on the machine. On four RTX 5080s at Gen5 x8 behind one PCIe switch, 0 cost 32–34% of prefill and 15–16% of decode ([#1952](https://github.com/noonghunna/club-3090/issues/1952)). On three RTX 3090s at x16, 0 decoded 41–46% faster (34% and 82% at 10K and 90K depth) and cost 11–16% of prefill ([#1926](https://github.com/noonghunna/club-3090/issues/1926)). On the reference rig's two 3090s (1.3.4.3, 2026-11-03) it cost 3–5% of decode, 25% at 10K and 90K depth, and 12–20% of prefill. On the 27B, on the four RTX 5080s with 1.3.5 ([#1966](https://github.com/noonghunna/club-3090/issues/1966)), 0 cost 4% / 5% of decode (narrative / code) at two cards, 5% / 12% at three and 18% / 27% at four, and 37–65% of prefill, the most at four cards. Flash-Next on those cards on 1.3.5.7 (6 slots, 1M context, host KV): 0 cost 14% / 15% of decode and 27% / 39% of prefill. From 1.3.5, decode's path has its own setting, `QE_DECODE_COMM` (below), which leaves prefill on its own path. To try 0 on Flash-Next, also set `FLASH_PAR=tp`: without peer access, `auto` may pick pipeline mode, which turns lookup drafts off. Muse Glimmer 1.5 on three of the reference rig's 3090s (2.7.0, only two of them NVLinked): 0 replied 24-30% faster; from 2.7.1 the engine routes around the slow card itself (the Muse-Glimmer section below) |
| `QE_PRESENCE_PENALTY`, `QE_FREQUENCY_PENALTY` | per mode, 0 | the penalties of sampled requests that send none (from 1.3-rc4). From 1.3.5.3, unset, a request that sends no sampler values gets the Qwen3.8 card's row for its mode: thinking temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence 0; non-thinking 0.7, 0.80, 20, 0, presence 1.5 (before: top_p 0.95, no penalty, temperature 1.0 on Flash-Next and 0.6 on the 27B). A set `QE_PRESENCE_PENALTY` is one value for both modes |
| `QE_LOOP_GUARD_TURNS` | 3 on Qwen4, else 0 | the cross-turn loop guard (from 1.3-rc4; on by default for every model until 2.5.0): after this many identical (reply, tool result) turns in a row, the next turn gets a presence penalty on the repeated reply (`QE_LOOP_GUARD_PENALTY`, 1.5) and no lookup drafts; 0 turns it off |
| `QE_LOOP_GUARD_NOTE` | 1 | on a guarded turn, also append a short server note to the latest tool result; 0 drops the note |
| `QE_LOOP_GUARD_THINK` | 2048 | from 1.3.5 the guard also sees short cycles of calls, and a guarded turn reasons even when the request turned thinking off, at most this many reasoning tokens on top of `max_tokens`; 0 turns that off. It backs off at 3, 6, 12 turns, then every 24 |
| `QE_DECODE_COMM` | auto | the path of decode's exchanges (from 1.3.5): `auto` times real decode steps on both paths at the end of start-up and keeps the faster, cached per hardware and settings (`QE_COMM_CACHE=refresh` measures again, `0` turns the cache off). Up to 1.3.5.7 the cache key described only the cards' PCIe links, so an NVLink bridge fitted later kept the old measurement until a start with `QE_COMM_CACHE=refresh` ([#2000](https://github.com/noonghunna/club-3090/issues/2000): peer bandwidth 26.2 → 49.3 GB/s on two 3090 Ti once it measured again); from 1.3.5.8 the key holds each card's NVLink links and the card at the other end, and the first start of 1.3.5.8 measures again; `p2p` or `host` forces one. Prefill keeps its own path. The `[comm] decode collectives` log line says which ([bpx03/QEngine#19](https://github.com/bpx03/QEngine/issues/19)). Picks measured so far: on an EPYC 7F52 with three 3090s, P2P for one stream and host memory for batched steps, 15–34% more total throughput at two and four streams than decode forced to `p2p` ([#1926](https://github.com/noonghunna/club-3090/issues/1926)); P2P for both on the reference rig's two 3090s. On that EPYC box, forced `host` decoded one stream 12–26% slower than P2P on 1.3.5, while `QE_P2P=0` decoded it about 40% faster on 1.3.4.3: up to 1.3.5.5, `host` ran the P2P kernels over host buffers and added a memory fence (`QE_DECODE_HOST_FENCE`). From 1.3.5.6 `host` is the path the engines use without peer access, as on 1.3.4.3 (each card writes its words once into pinned host memory and the others read them), with peer access kept for prefill, and the fence setting is gone ([bpx03/QEngine#20](https://github.com/bpx03/QEngine/issues/20), [#21](https://github.com/bpx03/QEngine/issues/21)); not re-run on that box yet. On the four RTX 5080s of [#1966](https://github.com/noonghunna/club-3090/issues/1966) (27B, TP4, two boots an arm unless noted): on 1.3.5 forced `host` decoded 187.7 / 239.3 tok/s with `QE_DECODE_HOST_FENCE=0` and 184.3 / 225.8 with the fence (one boot), so the fence wasn't the cost there, against 321.7 / 452.1 with `QE_P2P=0`; on 1.3.5.7 forced `host` decodes 304.2 / 425.4, level with `QE_P2P=0`'s 299.0 / 432.3, and keeps P2P's prefill (7,685 / 7,222 at 10K / 90K against 2,765 / 2,789). P2P still decodes fastest there (366.4 / 578.0, so `host` is 83% / 74% of it), and `auto` keeps P2P (one stream 6.52 against 7.93 ms a step, batched 8.47 against 15.26). Flash-Next on the same four cards (1.3.5.7, 6 slots, 1M context with the KV in host RAM, two boots an arm, [#1966](https://github.com/noonghunna/club-3090/issues/1966#issuecomment-6774034993)) shows the same: forced `host` decodes 321.9 / 404.9 against P2P's 372.5 / 463.3 (86% / 87%) and `QE_P2P=0`'s 320.1 / 393.3, and prefills 4,921 / 6,129 against `QE_P2P=0`'s 3,496 / 3,784; `auto` keeps P2P (one stream 9.51 against 10.68 ms a step, batched 18.11 against 21.24) |
| `QE_RAM_WAIT_S` | 20 | seconds a start waits for host RAM when MemAvailable is short of its plan (from 1.3.5; 0 plans at once) |
| `FLASH_VRAM_ADAPT`, `QE_VRAM_ADAPT` | 1 | from 1.3.5, when another process takes GPU memory while serving: Flash-Next moves resident expert groups to host memory and back, the 27B shrinks its KV pool and grows it back; 0 turns it off. `FLASH_VRAM_LOW_MB` / `FLASH_VRAM_TARGET_MB` (128 / 256) and `QE_VRAM_LOW_MB` / `QE_VRAM_TARGET_MB` set the marks |
| `QE_NO_ROOM_S`, `QE_PAUSE_TIMEOUT_S` | 10, 900 | 27B, from 1.3.5: a queued request that fits nowhere while nothing runs, or a reply waiting for memory another process holds, ends with an error after this many seconds (it used to wait); `QE_NO_ROOM_S=0` is no deadline |
| `QE_GRAPH_RESERVE_MB` | 128 | 27B, from 1.3.5: VRAM per card kept for CUDA graphs. When another process takes all free VRAM, a step that needs a new graph uses it instead of stopping, then runs without a graph (one log line); 1.3.4.3 aborted there. 0 turns it off (upstream's `docs/advanced.md`) |
| `QE_SNAPSHOTS` | up to 8 per slot within 8% of host RAM; at least 4 per slot and at least 32 | 27B: the recurrent-state snapshots a new turn resumes from, about 150 MB each, split over the cards (1.5). Those within the 8% are pinned at start, before the first request (`QE_ARCHIVE_WAIT_S`), the rest as the store fills. On the reference rig (257.6 GB) the dual's start-up line reads 123 of 123 snapshot entries pinned at 16 slots, 123 of 128 at 32 (1.5.1, 2026-11-23). 1.3.5.6 to 1.3.6: 4 per slot, at least 32, about 80 MB each, the first 32 pinned at start; 32 is the old size, for a host short of RAM |
| `QE_LOAD_DROP` | Flash-Next 1, 27B auto | from 1.3.5.7: during the load, each layer's file pages leave the page cache once every card has read it, so the load doesn't make the kernel reclaim hard next to the memory it pins. The 27B decides at start (on only when MemAvailable is short of the files plus the archive and pinned prompts); the start-up `load:` line says which. 1 forces it on, 0 turns it off. On Flash-Next, 0 means the files are paged out at the end of the load instead, as before 1.3.5.7; only `FLASH_WEIGHTS_COLD=0` (not forwarded) keeps them in the page cache |
| `QE_LSA` | off | 27B, from 1.3.5.7: `auto` is `--lsa`, the sparse attention for long prompts (lossy, opt-in), with the released map fetched, checked and cached in `~/.cache/qengine/lsa` on the first start; a path names a map file. Without the map it serves full attention and logs `LSA: off: …` (upstream's `docs/advanced.md`). On four RTX 5080s at a 1M context ([#2001](https://github.com/noonghunna/club-3090/issues/2001#issuecomment-6801103407), TP4, 8 seats): prefill 1.13× at 185K depth rising to 2.01× at 845K, every rung of the verify-stress ladder passed (29 of 29; an addressability check, not retrieval quality), and its bucket cache (530 MB a card) took 4.4% of the KV pool |
| `QE_DRAFTER` | auto | 27B, from 1.3.5.8: the drafter of a conversation that decodes alone. `auto` loads the DFlash2 block drafter when the requested context and slots still fit with it (logged, with the `--max-ctx` that would fit), `dflash2` always (the context shrinks to fit), `mtp` never (nothing downloaded). Batched steps and grammar-constrained replies draft with MTP either way (1.3.5.8 above) |
| `QE_DFLASH_URL` | Hugging Face | 27B, from 1.3.5.8: a mirror for the DFlash2 download; the sha256 pin still applies |
| `FLASH_CTX_FIT` | 1 | Flash-Next, from 1.3.5: a context that doesn't fit the smallest card is lowered at start to the largest that does (logged); 0 keeps `--max-ctx` |
| `FLASH_EC_RECLAIM_ABOVE_S` | 0.5 | Flash-Next, from 1.3.5.8: under expert-cache pressure, an idle conversation above every generating one moves to the host-RAM archive after this many seconds, so finished sub-agents don't keep the expert cache's VRAM; negative turns it off (1.3.5.8 above) |
| `FLASH_ATTN_CHUNK` | 0 | Flash-Next, from 1.3.5: 1 gives the same text for the same request whatever shares a step or ran before, for comparing runs; upstream cost -8.6% with 8 agents and about +125 ms to the first token of short prompts that arrive together. It doesn't bring answers closer to BF16 |
| `FLASH_PRELOAD` | 1 | Flash-Next, from 1.3.5: with the vision encoder starting CUDA first, load the engine's kernels at start instead of at first use; 0 turns it off |
| `QE_MTP_FILE` | auto | the MTP head (`model_mtp_ft.safetensors` in the weights folder, else the server's downloaded copy, from 1.3.2) |
| `QE_TOKEN_RANK_FILE` | auto | the MTP draft vocabulary (`token_rank.bin`, found the same way; from 1.3.2) |
| `QE_FETCH_ASSETS` | 1 | 27B: download the release assets missing from the weights folder at start, into `~/.cache/qengine/assets`; 0 only warns (from 1.3.2) |
| `QE_ASSETS_URL` | ours: QEngine's release v2.4.0 | 27B: the folder those files come from, with their `SHA256SUMS`. QEngine's own default from 2.7.3; before, it was the latest release, and v2.5.0 on don't carry them ([bpx03/QEngine#150](https://github.com/bpx03/QEngine/issues/150)), so this keeps a rollback right |
| `QE_FETCH_WAIT_S` | 120 | how long a start waits for that download; slower, it starts without them and the next start uses them |
| `QE_MEM_MARGIN_GB` | max(8 GB, 5% of RAM) | the host RAM the archive always leaves free; the archive gives memory back before the OOM killer would end the server (from 1.3) |
| `QE_ALLOW_SHARED_GPU` | 0 | 1 skips the one-engine-per-GPU check (from 1.3). The lock is `~/.cache/qengine/locks/gpu-<uuid>.lock` under the container's own home, so containers only see each other's when they share it |
| `QE_METRICS_PORT` | 9393 | the port of its dashboard, `/metrics` (Prometheus) and `/api/stats` (its `qetop`), bound to 0.0.0.0 inside the container; 0 turns them off. On our slugs it also publishes them on the host, on 127.0.0.1 only (below) |
| `QE_HANG_S` | 180 | the server's watchdog (from 1.3.3): no scheduler progress for this long writes the Python and native stacks to the log, fails the open requests and exits 75, and the slugs' `restart: unless-stopped` restarts it; 0 turns it off. Flash-Next also has `FLASH_RUN_TIMEOUT_S` (120), the same for one engine step. Both slugs forward them |
| `QE_LOG_FILE` | auto | the server's own log, `~/.cache/qengine/logs/<served-name>.log` (64 MB × 4); 0 turns it off (from 1.3) |
| `QE_EXTRA_ARGS` | | `server/app.py` flags, e.g. `--think 0`, `--max-ctx 131072`, `--served-name` |

⚠️ From 2.6.0 the loop guard is on by default for Qwen4 only (`QE_LOOP_GUARD_TURNS=3` turns it on elsewhere), and it writes into the conversation: on a guarded turn, an agent finds the server's note in its latest tool result. A request with `"loop_guard": false` turns it off for that request.

### Disk cache: `KV_OFFLOAD_DISK=1`

The QEngine slugs can keep their conversations on disk across restarts, with QEngine's own `--disk-cache`: the 27B since #1941, Flash-Next from 1.3.5.3, and qwen4-35b-a3b's four composes (below). It's off by default. The 27B first:

- **Turning it on:** `KV_OFFLOAD_DISK=1`, the same setting as the vLLM and SGLang disk tiers.
  - **Where:** the files go in `qengine-qwen3.8-27b/` under `KV_OFFLOAD_DIR` (else `<data dir>/kv-offload`, `~/.local/share/club-3090/kv-offload`).
  - **The cap:** `KV_OFFLOAD_DISK_GB` caps it, in GiB in total; unset, QEngine's own 200 GiB applies. QEngine removes the oldest files to stay under it and keeps no free-space margin, so size it to the volume.
  - **No `KV_OFFLOAD_GB` needed:** unlike vLLM and SGLang, it's a tier under QEngine's own host-RAM archive (`QE_KV_ARCHIVE_GB`, on by default).
- **What gets saved:** a conversation's KV and state, written in the background whenever it leaves VRAM, after 120 s idle (`--persist-idle`), and at shutdown.
  - **Speed:** a 48K-token conversation is a 2.5 GB file, written in 1.8 s.
  - **Safety:** each file is written as `.tmp` and renamed, and its fingerprint (model files, cards, KV split, per-card sizes) is checked on load, so a file from another setup is ignored.
- **What it reuses:** a returning conversation is copied back instead of recomputed.
  - **A new conversation with the same system prompt** starts from the checkpoint at that prompt's end, while a saved conversation still holds that checkpoint.
  - **The limit (1.3.4.3):** a conversation that itself came from the cache was saved with its own end only. Once it replaced the original, the system-prompt checkpoint was gone from disk. 1.3.5 keeps it ([bpx03/QEngine#14](https://github.com/bpx03/QEngine/issues/14), fixed upstream; not re-measured here).
  - **Not any shared prefix:** Qwen3.8's DeltaNet state exists only at those checkpoints.

Measured on the reference rig (2026-11-04, QEngine 1.3.4.3, `KV_OFFLOAD_DISK_GB=20`), a 48K-token system prompt, temperature 0:

| Request | Disk cache | Reused | Time to first token |
|---|---|---|---|
| first conversation (cold) | on | 0 | 18.1 s |
| after `docker restart`: same system prompt, new question | on | 48,168 | 0.33 s |
| after `docker restart`: the first conversation continued | on | 48,229 | 0.22 s |
| after `switch.sh` recreated the container: that conversation continued again | on | 48,281 | 0.30 s |
| after `docker restart`: same system prompt, new question | off (control) | 0 | 20.2 s |

verify-full passed on the disk-cache boot. The folder is made group-writable at start, so you can delete its files without root.

**Flash-Next, from 1.3.5.3 (in upstream's stable from 1.3.5.6):** the same setting turns on Flash-Next's own disk cache ([bpx03/QEngine#15](https://github.com/bpx03/QEngine/issues/15)), in `qengine-qwen3.8-flash-next/`. Its code isn't the 27B's:
- **What gets saved:** a conversation of 2,048 tokens or more, in the background, when it leaves VRAM (at most once a minute per conversation), after 120 s idle and at shutdown. Each file is rewritten whole.
- **What it reuses:** a continued conversation is read back whole. A new one with the same system prompt reads only the part up to that prompt's end. Reads run in the background, and after 30 s a prompt gives up on its file and prefills.
- **Checks:** every read is checksummed, and a file serves only the same build, weights (path, size and date), cards, layout and YaRN factor. An upgrade starts empty, and a damaged file is removed and prefilled.
- **Limits:** it keeps 1 GB of the disk free. A failing disk costs only the cache, with a log line.
- **Shutdown:** the slug's `stop_grace_period` is 120 s for the shutdown save, as upstream asks for `docker stop`.
- **Side effect:** QEngine also keeps its start-up link and decode calibration (`comm_probe_*.txt`, `comm_decode_*.txt`) in that folder, so the first start with it on measures again, for a few seconds.

Measured on the reference rig (2026-11-07, QEngine 1.3.5.3, `KV_OFFLOAD_DISK_GB=20`, two 3090s at 230 W), a system prompt of 100,933 tokens, temperature 0, every answer correct:

| Request | Disk cache | Reused | Time to first token |
|---|---|---|---|
| first conversation (cold) | on | 0 | 28.5 s |
| after `docker restart`: same system prompt, new question | on | 100,902 (1.57 GB read in 0.97 s) | 1.41 s |
| after a second `docker restart`: the first conversation continued, alone | on | 100,943 (2.37 GB read in 1.44 s) | 1.84 s |
| after `docker restart`: same system prompt, new question | off (control) | 0 | 28.0 s |

The shutdown saves took 2.3–13.1 s (2.37 GB for the first conversation). After the run the folder held 5.6 GiB in three conversations. The folder is made group-writable at start, and the test files were deleted without root.

**Qwen4-35B-A3B, the four qengine composes:** the same setting, the same block as Flash-Next's (qwen4_moe shares the engine family's disk tier; booted here on QEngine 2.6.1), in `qengine-qwen4-35b-a3b/` under `KV_OFFLOAD_DIR`. The start guards, the folder made group-writable at boot and the 120 s `stop_grace_period` are the Flash-Next ones. Measured on a contributor rig (#2355: two RTX 3090s, 2026-12-23, QEngine 2.6.1, `KV_OFFLOAD_DISK_GB=60` on `/data/kv-offload`), an 85,150-token conversation, temperature 0, streamed:

| Request | Disk cache | Reused | Total |
|---|---|---|---|
| first conversation (cold) | off (control) | 0 | 9.68 s (prefill 9,277 tok/s) |
| first conversation (cold) | on | 0 | 8.35 s (prefill 12,115 tok/s) |
| after `docker stop -t 130` + `docker start`: the same conversation | on | 85,149 from archive | 1.99 s (generation 99.1 tok/s) |

The shutdown saved 1.35 GB for the 85,157-token conversation in 2.1 s, plus the 0.25 GB system-prompt checkpoint in 0.4 s. At the next start the cache reported 2 conversations, 1.60 GB of a 60 GB budget, 0 refused and 0 damaged; the files were deleted without root.

**ThinkingCap-Qwen4-35B-A3B, both slugs:** the same setting and Flash-Next's block (Qwen4 runs that engine family's disk tier), in a folder of its own, `qengine-thinkingcap-qwen4-35b-a3b/` under `KV_OFFLOAD_DIR`, with the 120 s `stop_grace_period`. A file is keyed to the weights files (path, size and date), so ThinkingCap never loads a Qwen4 file, although the two share their config and tokenizer. Measured on the reference rig (2026-12-24, QEngine 2.6.2, `qengine/thinkingcap-qwen4-35b-a3b-single`, `KV_OFFLOAD_DISK_GB=20`, 230 W), a 129,582-token conversation, temperature 0, streamed, the same answer every time:

| Request | Disk cache | Reused | Time to first token |
|---|---|---|---|
| first conversation (cold) | on | 0 | 20.09 s |
| the same conversation again, still in VRAM | on | 129,581 | 0.07 s |
| after `docker stop -t 130` + `docker start`: the same conversation | on | 129,581 (1.65 GB read in 1.20 s) | 1.61 s |

The shutdown saved the conversation (1.89 GB) in 11.8 s. The next start listed 1 conversation, 1.89 GB of the 20 GB budget, 0 refused and 0 damaged. A CPU-heavy image build ran on the host during the test, so the cold time may read high. verify-full passed on the disk-cache boot (vision 4/4). The dual compose carries the same block; it was not booted with it.

## Slugs

| Slug | Model and weights | Port | |
|---|---|---|---|
| `qengine/qwen38-27b-dual` | Qwen3.8-27B, `RedHatAI/Qwen3.8-27B-INT4` (`redhat-int4`) | 8197 | 16 slots (QEngine's default and, from 1.5, the README's two-card setting; `QE_MAX_SEQS=32` seats 32 on a smaller KV pool), 262K context, MTP up to 7 drafts a step |
| `qengine/qwen38-27b-multi3` | the same weights | 8202 | three cards, as the dual; 262K context; 🧪 community-validated, not booted on the reference rig yet |
| `qengine/qwen38-27b-multi4` | the same weights | 8204 | four cards, as the dual; 262K context; upstream's card table lists 27B on 1–3 cards, so four is community-only; 🧪 not booted on the reference rig yet |
| `qengine/qwen38-flash-next-dual` | Qwen3.8-Flash-Next, `bpx03/Qwen3.8-Flash-Next-QEngine` (`qengine-int4`, 129 GB) | 8198 | 8 slots (QEngine's default is 16; fewer leave VRAM to the expert cache, which measured faster here, see the compose's `FLASH_MAX_SEQS` line), 262K context, MTP up to 3 drafts a step; about half the expert groups in pinned host RAM, ~130 GB of host RAM at the defaults (upstream's figure) |
| `qengine/qwen38-flash-next-multi3` | the same weights | 8203 | three cards (QEngine's tuned count), as the dual; 262K context; 🐣 community-validated, not booted on the reference rig yet |
| `qengine/qwen38-flash-next-multi4` | the same weights | 8205 | four cards, as the dual; 262K context; 🐣 community-validated, not booted on the reference rig yet |
| `qengine/inkling-2-mini-single` | Inkling-2-Mini, `thinkingmachines/Inkling-2-Mini` (`nvfp4-mxfp8`, shared with the vLLM slugs) + `bpx03/Inkling-2-Mini-QEngine` (`qengine-int8-dspark`, 1.29 GB) | 8231 | one card, up to 229,344 tokens a conversation (INT8 K/V, QEngine 2.7.3's default; 122,848 with bf16 before), up to 8 conversations sharing the pool, DSpark drafts, text only; 🐣 Incubating, QEngine 1.6.0+ |
| `qengine/qwen4-35b-a3b-single` | Qwen4-35B-A3B, `bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine` (`qengine-int4-denseint8`, 45.9 GB) | 8232 | one card, 16 slots over one 262K window, MTP up to 2 drafts a step |
| `qengine/qwen4-35b-a3b-dual` | the same weights | 8233 | two cards: TP2 decode and D3 prefill, 16 slots over a pool of 831,488 tokens with the DFlash2 drafter, MTP up to 2 drafts a step |
| `qengine/qwen4-35b-a3b-single-autoround` | Qwen4-35B-A3B, our `wasifb/Qwen4-35B-A3B-AutoRound-W4A16` (`autoround-int4-fp8ple`, 42.4 GB, the vLLM slug's download), converted at the first start into `qwen4-35b-a3b-autoround-int4-fp8ple-qengine/` (about 40 GB) | 8237 | as `qengine/qwen4-35b-a3b-single`; 🐣 Incubating |
| `qengine/qwen4-35b-a3b-dual-autoround` | the same weights | 8238 | as `qengine/qwen4-35b-a3b-dual`; 🐣 Incubating |
| `qengine/thinkingcap-qwen4-35b-a3b-single` | ThinkingCap-Qwen4-35B-A3B (BottleCap AI's shorter-thinking fine-tune of Qwen4-35B-A3B), our `wasifb/ThinkingCap-Qwen4-35B-A3B-AutoRound-W4A16` (`autoround-int4-i8proj-fp8ple`, 43.0 GB: INT4 experts, INT8 DeltaNet/attention projections), converted at the first start by the Qwen4 converter into `thinkingcap-qwen4-35b-a3b-autoround-w4a16-qengine/` (about 40 GB) | 8265 | as `qengine/qwen4-35b-a3b-single-autoround`; 🐣 Incubating |
| `qengine/thinkingcap-qwen4-35b-a3b-dual` | the same weights | 8266 | as `qengine/qwen4-35b-a3b-dual-autoround`; 🐣 Incubating |
| `qengine/nemochonk-nano-95b-a7b-multi3` | NemoChonk-Nano-95B-A7B (Mistral 5 Nano), Mistral's own `mistralai/NemoChonk-Nano-95B-A7B-Preview` as published (`mxfp4-fp8`, 63.3 GB) | 8261 | three cards, tensor parallel, every expert in VRAM; 32 slots, 262K context, MTP up to 5 drafts a step plus lookup drafts, vision; 🐣 Incubating |
| `qengine/nemochonk-nano-95b-a7b-dual` | the same weights | 8260 | two cards: the least-used experts of each layer and, from 2.7.2, the K/V cache in host RAM (38 GB of host RAM; upstream recommends 48 or more); 340 / 391 tok/s narrative / code here on 2.7.3; otherwise as the three-card slug; 🐣 Incubating |
| `qengine/deepseek41-flash-1214-multi3` | DeepSeek-V4.1-Flash-1214, QEngine's own GGUF set `bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine` (`qengine-ud-iq2xxs`, 343.7 GB with its DSpark drafter): Unsloth's UD-IQ2_XXS experts, the author's Q8_0 dense weights and Q6_K Engram tables | 8263 | three cards, the busiest experts in VRAM and the rest in pinned host RAM and on the CPU; 8 conversations taking turns, 262K context, DSpark drafts, bf16 K/V, images (QEngine 2.7.1+, with [one more file](#deepseek-1214-images)); ~170 GB of host RAM; 74 / 94 tok/s narrative / code here; 🐣 Incubating, QEngine 2.5.0+ |
| `qengine/deepseek41-flash-1214-multi4` | the same weights | 8264 | four cards (`DSV4_NC=4`, opt-in upstream; booted here on four real cards); more experts in VRAM, 76 / 99 tok/s narrative / code here; ~172 GB of host RAM; otherwise as the three-card slug; 🐣 Incubating |
| `qengine/muse-glimmer-1.5-30b-single` | Muse-Glimmer 1.5 30B, Meta's own `meta-models/Muse-Glimmer-1.5-30B-INT4` as published (`meta-qat-int4`, 16.05 GB) with its assistant `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (`meta-qat-int4-assistant`, 1.75 GB) | 8267 | one card, everything in VRAM; 16 slots, 262K context, the assistant's DFlash2 drafts, images and video; 🐣 Incubating, QEngine 2.7.0+; 111 / 193 tok/s narrative / code here on 2.7.3 |
| `qengine/muse-glimmer-1.5-30b-dual` | the same weights | 8268 | two cards, every layer shared over both; otherwise as the one-card slug; 207 / 366 tok/s narrative / code here; 🐣 Incubating |
| `qengine/muse-glimmer-1.5-30b-multi3` | the same weights | 8269 | three cards, the most this engine uses; otherwise as the one-card slug; 285 / 489 tok/s here on 2.7.1 (145 / 237 on 2.7.0); 🐣 Incubating |

The 27B slug is ⚠️ Production w/ caveats from 2026-10-31: eddietheengineer's rebench on a 3090 + 3090 Ti (#1862, QEngine 1.3) passed the full gate (verify-full, verify-stress 8/8 with the ceiling ladder to 240K, both soaks, the 8-pack at 108 / 132 of 150), and its caveats are the licence and that the gate ran on other rigs, not this one. bpx03, QEngine's author, ran the same gate on 1.3.5.5 on two 3090s at stock power with our scripts at `3e395893` ([#1979](https://github.com/noonghunna/club-3090/issues/1979)): verify-full, verify-stress 8/8 with the ladder to 240,664 tokens, both soaks (0 silent, 0 MiB growth), the 8-pack at 110 / 131 of 150, all passing; bench 197.8 / 312.9 tok/s decode ([BENCHMARKS.md](../../BENCHMARKS.md)). The Flash-Next slug stays 🐣 Incubating. The 27B slug was booted and benched on 2026-10-28 on two 3090s at 230 W: 147.2 / 216.3 tok/s decode (narrative / code), 2,430 prefill @10K and 1,786 @90K, MTP acceptance length 3.4, 23.4 GB a card, verify-full 8 + 2 n/a ([BENCHMARKS.md](../../BENCHMARKS.md)). The Flash-Next slug was booted and benched the same day: 164.0 / 170.6 tok/s decode, 1,921 prefill @10K and 2,373 @90K, MTP acceptance length 2.8, 24.1 GB a card, host RAM 88 GB at ready (up to ~114 GB as the archive fills), verify-full 8 + 2 n/a. Benched again on 2026-11-02 on 1.3.4.2 with the new default weights, at the slug's 8 slots with vision on: 165.5 / 158.4 decode, 1,879 prefill @10K and 3,615 @90K, MTP acceptance length 2.9, 23.9 GB a card, host RAM 93.5 GB at ready (the header's figure is 94 from that date).

Community PR #1836 (eddietheengineer) validated both slugs on another two-card rig and found two Flash-Next problems there: a NaN on a ~76K-token prefill with `FLASH_COMM=auto`, and an out-of-memory in the 8-pack's agent pack at 8 slots. Its fixes are `FLASH_COMM=ce` and `FLASH_MAX_SEQS=4`. Neither reproduced on the reference rig: 90K and 107K needles on `auto`, which picked the P2P path here, and 8 concurrent multi-turn conversations to 27.7K tokens at the default 16 slots. So the defaults stay, and the compose header names both settings. With both, an 8-pack run there later aborted on a CUDA-graph out-of-memory (#1846): QEngine logs `graph instantiate out of memory, other graphs dropped` first, then a failed allocation (`flash_seq.cu:298`) ends the engine. `FLASH_EC_MARGIN_MB=1024`, the VRAM a card keeps free beside the expert cache (256 MB by default), fixed it there, for about 10% of decode and 5–7% of prefill. The first line also appears on the reference rig, in 3 of 6 boots and at the default 16 slots too, never followed by a crash so far. The default stays QEngine's: the abort is the engine's to fix. QEngine 1.3.1 drops its cached graphs and retries instead of aborting, and 1.3.2 fixes the root cause (the sampling kernel of batched requests needed more GPU stack than a CUDA context reserves); neither has been re-run on that rig. With `FLASH_COMM=ce`, 1.3.2 also turns on a copy-engine prefill pipeline that has a fault of its own: on two CMP 170HX (#1841, unpatched 1.3.2 too) a concurrent request whose prompt shared a prefix with another slot came back with 0 tokens, and on that rig's patched build both cards twice hung. `FLASH_QSA_PIPE_CE=0` turns the pipeline off (5 of 5 sweeps clean there, about 4% prefill at 90K); the Flash-Next compose forwards it. It reproduces on the reference rig too (2026-10-31): with `FLASH_COMM=ce`, one stream of `concurrency-probe.sh --sweep`'s 8K × 4 cell came back with 0 tokens, and with `FLASH_QSA_PIPE_CE=0` the same sweep was clean. `FLASH_COMM=auto` keeps P2P here (P2P tax 1.79, under the 1.90 cap for one NUMA node), so the default doesn't run the pipeline. **QEngine 1.3.3 fixes it** (pinned 2026-11-01): the pipeline numbered a very short batch piece (1–8 rows, such as a resumed conversation) as if no exchange were pending, so two pieces read each other's data. On the reference rig the same `FLASH_COMM=ce` sweep with the pipeline on ran 9 of 9 cells clean on 1.3.3 (no `gen 0`, no collective timeout, no restart), so `FLASH_QSA_PIPE_CE=0` is no longer needed; it stays forwarded as an off switch. 1.3.3 also keeps 2 MB per GB of host memory registered after load (the archive and pinned prefixes) out of the expert cache, 112 MB a card at our defaults, which had come out of the 256 MB `FLASH_EC_MARGIN_MB`; on a CUDA-graph out-of-memory it drops the least recently used half of its cached graphs before the rest, with a 64 MB emergency reserve a card (`FLASH_OOM_RESERVE_MB`).

On the 27B, the engine is faster with its two release assets (`token_rank.bin`, `model_mtp_ft.safetensors`, unchanged since v1.0; upstream: ~8-9% more accepted drafts). `setup.sh` doesn't fetch them, and the compose header and the weights entry give the `gh release download` line for the weights folder. From 1.3.2 the server downloads the missing ones itself at start (0.85 GB, checked against the release's `SHA256SUMS`) into the engine cache, which is kept per image, so each new pin downloads them again; in the weights folder they're found first. The composes take them from release v2.4.0 (`QE_ASSETS_URL`): QEngine does the same from 2.7.3. Up to 2.7.2 it looked in its latest release, and v2.5.0 on don't carry them, so without our setting a first start got a 404, one warning line and the slower head.

The composes give the container only the two chosen cards (`device_ids`, so `launch.sh --gpus` picks them) and set `QE_GPUS=0,1`, the cards as the container numbers them. QEngine's own entrypoint overrides `CUDA_VISIBLE_DEVICES` with `QE_GPUS` (default `0,1,2`), so a forwarded mask would not reach it. The engine cache (`~/.cache/qengine`: the GEMM tune table, stats, logs and the one-engine-per-GPU locks) is mounted from the engine cache directory, so the GEMMs are tuned once per image.

**On cards smaller than 24 GB.** The two two-card composes declare `Requires-min-vram-gb: 24`, the card size their slot counts were set for (32 on the 27B until 2026-11-23, 16 since; 8 on Flash-Next), so `switch.sh --list` hides them on smaller cards. A launch by name still works, and on two or more cards preflight only warns. The four three- and four-card composes declare 16, from one community run at their slot counts of the time (32 on the 27B, 16 today; 16 on Flash-Next) on 4 × RTX 5080 16 GB ([#1999](https://github.com/noonghunna/club-3090/issues/1999): QEngine 1.3.5.7, `VISION=0`, the slug shapes run as services of their own, not the composes):
- all four started at 262K, with tensor parallel chosen on both card counts;
- verify-full, verify-stress and the soak passed on three of them; Flash-Next on three cards ran speed and concurrency only;
- what 16 GB cards give up is KV pool. Flash-Next's came out at one 262K window shared by its 16 slots, on both card counts. The 27B's came out at 3.0 windows on four cards and 1.6 on three, for 32 slots. A conversation larger than what is left of the pool ends early;
- Flash-Next on three 16 GB cards keeps 36.6 GB of expert groups in host RAM, about 88 GB pinned with the n-gram table, above its slug's 75 GB estimate for 24 GB cards.

**Qwen4-35B-A3B on one card under 18 GiB (2.0.0 on).** QEngine switches to a small-VRAM mode by itself (`FLASH_SMALL_VRAM=0` turns it off): routed experts that don't fit stay in host RAM with the hot ones cached on the card, the context and slots are fitted to the card, and a load that still runs out of memory retries with a smaller fit. Upstream, A-KF on a 3090 with its memory limited: 8 GB starts at 40,960 tokens (1.7.4 refused it), 12 GB reaches 262,144 (1.7.4: 24,576), 16 GB decodes 240.0 tok/s narrative (1.7.4: 180.8), greedy output identical to a 24 GB card. Our Qwen4 single composes still declare `Requires-min-vram-gb: 24` (no run on a smaller card here).

Vision was off in those runs, and every QEngine compose defaults to `VISION=1`. On the 27B the encoder sits on the last card and takes from the pool there: 25.4% of it at the three-card slug's shape (414,720 to 309,248 tokens, 1.18 windows, so one 262K conversation fits and a second of that size doesn't; verify-full vision 4/4, [#1999](https://github.com/noonghunna/club-3090/issues/1999#issuecomment-6803496714)), and 16.8% on four cards at 8 seats on 1.3.4.3 ([#1953](https://github.com/noonghunna/club-3090/issues/1953)). Flash-Next keeps the encoder's blocks in host RAM: at its four-card slug's shape the pool stayed at 262,144 with vision on (verify-full vision 4/4, [#1998](https://github.com/noonghunna/club-3090/pull/1998#issuecomment-6795743305)).

QEngine itself starts on smaller cards, fitting fewer slots or a smaller context at start. Upstream measured:
- the 27B on 3 × 8 GB and 2 × 12 GB;
- Flash-Next on 3 × 8 GB, and on 2 × 8 GB at a 65K context.

@Hazelhof also ran both models on those cards at 8 slots on the 27B and 6 on Flash-Next ([#1966](https://github.com/noonghunna/club-3090/issues/1966)). For a two-card slug on cards under 24 GB, or any slug on cards under 16 GB, launch by name and lower `QE_MAX_SEQS` or `FLASH_MAX_SEQS`.

### Inkling-2-Mini on one card (`qengine/inkling-2-mini-single`)

QEngine runs Inkling-2-Mini from 1.6.0 with an engine of its own (`build_srv/libqinkling.so`, sm_86 only), labelled an upstream preview until 1.7.1 dropped the label ([docs/models/inkling-2-mini.md](https://github.com/bpx03/QEngine/blob/v2.7.3/docs/models/inkling-2-mini.md)). The limits below are still upstream's.

**Weights: two folders, both read-only.**
- `Inkling-2-Mini/` is Thinking Machines' official checkpoint as shipped (NVFP4 / MXFP8 experts), the folder the vLLM slugs read. Upstream tested revision `b85c3cfa`; our pinned `ed40e7da` differs from it only in `README.md`.
- `inkling-2-mini-qengine/` holds the author's two files from `bpx03/Inkling-2-Mini-QEngine`:
  - `dense8.safetensors`: the dense attention weights in GPTQ INT8, one scale per 128 inputs;
  - `mtp_qe.safetensors`: the DSpark drafter fine-tuned on the model's own outputs.
- The compose points `INK_DENSE8_FILE` and `INK_DRAFTER_FILE` at those two files. They must not go into `Inkling-2-Mini/`, where vLLM loads every `.safetensors` file.
- The entrypoint stops with a fix hint when either file is missing, or when the image has no Inkling engine.

**Served (measured 2026-11-27, QEngine 1.6.2, 230 W):**
- Ready in about 15 s.
- Dense weights int8 from `dense8.safetensors`, and the drafter `mtp_qe.safetensors` (trained stop policy).
- 2 slots sharing a K/V pool of 124,928 rows, so 124,896 tokens a conversation, which is what the compose asked for then. QEngine serves less if less fits.
- **On 2.1.0 (measured 2026-12-09, GPU1 at 390 W):** `INK_SLOTS` is the most conversations at once, 8 by default on one card, and a slot takes memory only while its conversation is active. The pool is 122,880 rows, so 122,848 tokens a conversation, which is what the compose asked for up to 2.7.2 (`--max-ctx 122848`); asked for 124,896, 2.1.0 lowered it to 122,848 by itself. Each extra live conversation takes 8,192 rows from the shared pool (57,344 with all 8). `INK_DYN_SLOTS=0` gives 2.0's fixed slots back; the compose doesn't forward it. QEngine enforces no thinking budget on this model (its start-up line says so), so verify-full's thinking-ends step skips here.
- `INK_SLOTS=1` left room for 145,376 tokens on 1.6.2's fixed slots (measured on one RTX 3090, 2026-11-27). `INK_DENSE8=0`, the original weights, takes 0.3 GB more.
- **On 2.7.3 (measured 2026-12-30, GPU0, 230 W):** K / V is INT8 by default, with one fp16 scale per token and head (`src/models/inkling/kv_form.h`): 18,752 bytes a token instead of 34,880. The pool on an empty card is 229,376 rows, so 229,344 tokens a conversation (asked for 262,144), which is what the compose now asks for. With 2 conversations active 212,992 rows are left, with all 8 81,920. On a card that also drives a desktop upstream gets about 175K, and QEngine serves what fits. Upstream measured a KLD of 0.0042 to 16 bits, where two 16-bit runs differ by 0.0045. `QE_EXTRA_ARGS="--kv-bits 16"` gives bf16 back, `"--kv-bits 4"` more context again (KLD 0.0099).

**Limits (upstream's model page, 2.7.3):**
- text only;
- no structured output (HTTP 400); logprobs only without drafts (from 2.7.1);
- `tool_choice` `required` / named decode as auto (`none` works);
- the thinking budget is ignored.

**Effort:** `REASONING_EFFORT` (default `high`, the template's own 0.9) reaches `QE_REASONING_EFFORT`, which this engine reads too.
- Measured: with it set to `low`, a request without an effort reasoned exactly as one sending `low`.
- The template's names are none, minimal, low, medium, high, xhigh and max; any other is HTTP 400.
- `none` still reasons, as upstream says (782 characters on the IPv4 probe), so there is no off switch.

**Drafts:** the Inkling drafter has no depth setting. It drafts up to 7 tokens a step with its own confidence stop, so `SPEC_N` isn't wired; `INK_DRAFTER=0` (QEngine's name) turns drafting off.

**Speed, measured here on 2.7.3** (`bench.sh` on its own boot, 2026-12-30, GPU0 at 230 W, INT8 K/V):
- 128.12 / 170.71 tok/s narrative / code (wall 125.68 / 164.87), CV 2.3 / 4.9%;
- prefill 4,076 / 3,261 tok/s at 10K / 90K (first token 2.5 / 25.8 s);
- decode 133.5 at 10K depth, 87.2 at 90K;
- `verify-full` all pass, draft acceptance length 4.59; `verify-stress` on its own boot: all 8 checks pass, and it recalled the needle at five lengths up to 210,468 tokens (91% of the context).

**On 1.6.2, with bf16 K/V** (2026-11-27, the same card and cap):
- 129.8 / 172.5 tok/s narrative / code (wall 127.6 / 167.1), CV 1.9 / 1.0%;
- prefill 3,805 / 3,105 tok/s at 10K / 90K (first token 2.7 / 30 s);
- decode 136 at 10K depth, 85 at 90K;
- draft acceptance length 2.4, peak 23.9 GB.

**Upstream's figures** for one RTX 3090 on 1.6.0 (power not stated):
- 141 tok/s plain decode, 214 with drafts on a 9-prompt mix;
- club-3090's bench 162 / 223, prefill 6,186 / 4,945.

Ours on 1.6.2 were about 21–25% lower; the 230 W cap (SM median 1,305 MHz) is the obvious suspect, not traced.

**Quality (upstream):** next-token KL 0.00538 against an fp32 reference with the INT8 weights; the official bf16 forward measures 0.00592.

### Qwen4-35B-A3B on one or two cards (`qengine/qwen4-35b-a3b-single`, `-dual`)

QEngine runs Qwen4-35B-A3B from 1.7.0 on its Flash-Next engine, built with this model's dimensions (`build/libqflash_q35.so`), so the model reads the Flash-Next settings (`FLASH_*`). 1.7.1 takes it out of upstream's preview label (its release notes; the model page at the tag is [docs/models/qwen4-35b-a3b.md](https://github.com/bpx03/QEngine/blob/v1.7.1/docs/models/qwen4-35b-a3b.md)). The composes check for the library and stop with a fix hint on an older image.

**Weights:** the author's checkpoint A, `bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine` (45.9 GB, pinned revision `4e165780`): GPTQ INT4 experts, shared expert and per-layer embeddings, INT8 dense layers, the original MTP head, the 20.8 GB INT8 n-gram table and the vision tower. Upstream: next-token KL 0.088 against BF16, top-1 agreement 88.9 %. Checkpoint B (INT4 dense layers, KL 0.131, decode +6–12 % upstream) has no slug here, and neither have 1.7.3's two new ones, which no earlier release loads: A-KF (`bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine`, A's size with unevenly spaced 4-bit expert levels, KL 0.072, decode about the same; upstream's recommended one) and A-INT6 (`bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine`, INT6 experts, KL 0.041, two cards only and without D3, decode 8-10 % slower for one conversation).

**Served (measured 2026-12-05, QEngine 1.7.1, 390 W, through `switch.sh`):**
- **One card:** ready in 44 s, 16 slots over a KV pool of one 262,144-token window, 6,567 of 40,960 expert groups (2.7 GB) in pinned host RAM, 0.45 GiB free.
- **Two cards:** ready in 40 s, every expert group on the cards, 16 slots over a KV pool of 831,488 tokens with D3 and the DFlash2 drafter (879,616 without the drafter). Since 2026-12-06 the slug runs QEngine's two-card default: on 1.7.2 with the K / V tails off for the corruption below (`FLASH_PFB_ALIAS_FRAC=0.05`), and from 1.7.3, which fixes it, with QEngine's own settings; `FLASH_PAR=tp` gives plain TP2, with a pool of 1,572,864 (1,620,992 without the drafter). QEngine's default (`FLASH_PAR=auto`) prefills prompts of 6,144 or more uncached tokens with D3 (4,097 while another conversation decodes; 7,168 before 1.7.3), both cards at once before TP2 decode (`FLASH_CP_MIN_TOKENS` and, from 1.7.3, `FLASH_CP_MIN_TOKENS_BUSY` move the thresholds, `FLASH_CP_PRIO` keeps the others' decode at high priority meanwhile; from 1.7.1 also `FLASH_CP_SMRES`, `FLASH_CP_CKPT` and `FLASH_CP_FIT`, which the compose doesn't forward). D3's workers take 4.99 / 4.92 GB here and the pool shrinks to 879,616 tokens. `FLASH_PP_CP=0` turns D3 off but leaves a pipeline prefill in its place (layers 0-19 / 20-39, prompts of 20,480 uncached tokens or more, pool 1,236,992), not plain TP2 as upstream's model page reads. P2P was kept for decode and prefill over NVLink. `QE_REPLICAS=2` (opt-in) runs one whole engine per card instead.
- **Host RAM:** MemAvailable fell 29.4 GB at ready on one card with the archive off (`FLASH_KV_ARCHIVE_GB=0`): the n-gram table, the host-backed expert groups, the server and the vision weights. At QEngine's defaults it fell 85.9 GB on one card and 86.1 GB on two, the 48 GB archive and 8 GB of pinned system prompts included. QEngine sizes both from MemAvailable at start, so the slugs declare 30 GB.
- **⚠️ Known crash up to 2.7.3** ([bpx03/QEngine#250](https://github.com/bpx03/QEngine/issues/250), Flash-Next too): with the archive and the pinned system prompts both full, a request with an earlier system prompt can end the server. Hosts with little RAM get there first. The fix is due in 2.7.4; until then `FLASH_PREFIX_GB=0 bash scripts/switch.sh <slug>` should avoid it (untested), at the cost of some slower starts. Details: [UPSTREAM.md](../UPSTREAM.md).
- **Vision:** on demand. The weights wait in pinned host RAM and take the card only while an image is encoded. verify-full passed vision 4/4 on both slugs.
- **DFlash2 drafter (from 1.7.2, on by default):** both slugs mount RadixArk's DFlash2 block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, weights variant `radixark-dflash2`, 0.79 GB on disk) read-only as the checkpoint's sibling folder `Qwen4-35B-A3B-DFlash2`, where QEngine looks for it. QEngine switches each conversation between it (5 drafts a step here) and the MTP head by how many drafts are accepted, so code mostly drafts with DFlash2, and prose and concurrent conversations with MTP. `FLASH_DFLASH=0` keeps MTP only, and without the folder the start-up line says `DFlash2 drafter: none found`. Measured 2026-12-05 on 1.7.2 at 390 W:
  - **One card:** code 350.2 → **449.0** tok/s (+28 %), narrative 300.8 → 298.6. The drafter takes 0.23 GB of the card, so 637 more expert groups go to host RAM.
  - **Two cards, plain TP2:** code 469.3 → **588.3** (+25 %), narrative 403.0 → 403.7. KV pool 1,620,992 → 1,572,864.
  - **Checks:** verify-full and verify-stress all pass on both, every rung recalled to 240K, no fault logged. Upstream (D3 on two cards): code +21 % on two cards and +27 % on one.
- **Context:** 262,144 by default. From 1.7.1, `QE_EXTRA_ARGS="--max-ctx 1M"` serves up to the model's native 1,048,576 positions with no YaRN; upstream says about 512K fits one card at 16 slots, and with D3, two cards keep it up to 786,432 and run plain TP2 above (a needle found at 1,040,380 tokens, decode 236 tok/s at that depth, upstream on 2 × 3090). Not measured here.

**Speed, measured here** (`bench.sh` on each slug's fresh boot, then `verify-full`, all pass):

| | narrative / code tok/s | prefill 10K / 90K tok/s (first token) | decode at 10K / 90K depth | MTP acceptance |
|---|---:|---:|---:|---:|
| one card | 301.6 / 353.7 | 10,674 / 9,853 (0.87 / 9.5 s) | 245 / 214 | 2.03 (verify-full 2.71) |
| two cards, plain TP2 (the slug's default until 2026-12-06) | 405.1 / 469.5 | 12,956 / 14,815 (0.77 / 5.9 s) | 278 / 266 | 2.00 (verify-full 2.67) |
| two cards, D3 (`FLASH_PAR=auto`) | 414.9 / 467.0 | 16,397 / 16,555 (0.60 / 5.6 s) | 264 / 246 | 1.99 (verify-full 2.67) |
| two cards, D3 with DFlash2 (the slug's default from 2026-12-06; 1.7.3, decode means) | 402.4 / 595.2 | 15,392 / 16,703 (0.65 / 5.20 s) | 298 / 293 | — (DFlash2) |
| two cards, D3 with DFlash2 and `FLASH_PFB_ALIAS_FRAC=0.05` (1.7.2, decode means) | 409.8 / 616.1 | 16,744 / 17,205 (0.64 / 5.05 s) | 292 / 307 | — (DFlash2) |

1.7.0, earlier the same day on the same cards: 301.2 / 349.1 and, with D3, 407.9 / 474.1, prefill 10,476 / 9,839 and 16,077 / 16,981. Decode at depth is one or three requests a cell and moves the most between boots.

Upstream's own figures (1.7.0 pre-release, club-3090 bench tools, power not stated): one card 301 / 355, two cards 405 / 491, first token 0.95 / 9.33 s and 0.54–0.62 / 4.71–5.20 s. verify-stress passes on one card (boundary checks 5/5, needles to 91K, the 262K ceiling ladder's six rungs to 240,277 tokens, 91 %).

**Two cards corrupted some long-prompt replies on 1.7.0-1.7.2; 1.7.3 fixes it** ([bpx03/QEngine#60](https://github.com/bpx03/QEngine/issues/60), [UPSTREAM.md](../UPSTREAM.md)). Some come back as fragment text, with no log line; some come back empty, which QEngine logs as `FAULT non-finite values in the forward (prefill, …)`. Counted over every needle rung of `verify-stress` (each prompt of 9.8K tokens or more), on the ladder from 185K and on a heavier sequence (`bench.sh`, `verify-full`, a full `verify-stress`, then four 185K runs, all on one fresh boot):

| QEngine | Mode | Rungs | Bad replies |
|---|---|---:|---:|
| 1.7.3 | 2 cards, D3 without the drafter (`FLASH_DFLASH=0`), the tails in use (four 185K runs on one boot; pool top 858 of 858 periods) | 28 | 0 |
| 1.7.3 | 2 cards, `FLASH_PAR=tp` with the drafter, the tails in use (four 185K runs on one boot; pool top 1,494 of 1,536) | 28 | 0 |
| 1.7.2 | 2 cards, D3 with `FLASH_PFB_ALIAS_FRAC=0.05` and the drafter (the slug's on 1.7.2; four 185K runs on one boot; the drafter alone already keeps D3 off the tails) | 28 | 0 |
| 1.7.2 | 2 cards, D3 with `FLASH_PFB_ALIAS_FRAC=0.05`, drafter off (four 185K runs on one boot) | 28 | 0 |
| 1.7.2 | 2 cards, `FLASH_PAR=tp` with `FLASH_PFB_BIG=4096`, with the drafter (four 185K runs on one boot) | 28 | 0 |
| 1.7.2 | 2 cards, D3 (QEngine's default; four 185K runs on one boot) | 23 | **5**: 3 fragment text, 2 FAULT, at the same requests as on 1.7.1 |
| 1.7.2 | 2 cards, `FLASH_PAR=tp` (plain TP2; the slug's until 2026-12-06; the heavier sequence) | 38 | 0 |
| 1.7.1 | 2 cards, D3 (QEngine's default) | 69 | **15**: 12 fragment text, 3 FAULT |
| 1.7.1 | 2 cards, `FLASH_PP_CP=0` (pipeline prefill) | 62 | 2: fragment text, the same 240K request on two fresh boots |
| 1.7.1 | 2 cards, `FLASH_PAR=tp` (plain TP2; the slug's until 2026-12-06) | 48 | 1: FAULT, slot 15 at position 240,278 |
| 1.7.1 | 1 card, the heavier sequence | 38 | 0 |
| 1.7.0 | 2 cards, D3 | 20 | 4: fragment text |
| 1.7.0 | 2 cards, `FLASH_PP_CP=0` | 14 | 0 |

- **Two-card-only, every mode we tried, and D3 makes it about seven times more frequent.**
- **Deterministic per boot:** with D3, the same request sequence failed at the same requests after every fresh start, though the prompts' content differed, so state left by earlier requests sets it off.
- **Every FAULT so far** (three D3 boots and the plain TP2 one) was slot 15 at position ~240,280.
- **The cause, found 2026-12-06** ([our comment on #60](https://github.com/bpx03/QEngine/issues/60#issuecomment-7448098519)): prefill batches above 6,144 rows borrow the K / V arrays' tails, and the guard that keeps them off while those rows hold KV (`al_room`) never trips. `kv_bound_rows()` caps the pool's KV bound at one context (262,144), while on two cards the pool is sized from the free VRAM (879,616 to 1,620,992 tokens). So once a two-card pool is ~93-96 % full, a big batch overwrites stored KV. One card has neither the larger pool nor the tails.
- **The 1.7.2 workaround, measured:** with the tails off, the same four 185K runs came back clean in D3 (`FLASH_PFB_ALIAS_FRAC=0.05`, drafter off) and in plain TP2 (`FLASH_PFB_BIG=4096`, with the drafter), and in D3 with both the setting and the drafter, 0 of 28 each, the pool filling past the tails' line. D3 with the drafter: 409.8 / 616.1 tok/s (decode means), prefill 16,744 / 17,205 at 10K / 90K. Plain TP2 with `FLASH_PFB_BIG=4096`: 403.2 / 624.7 (408.8 / 601.5 before), prefill 14,043 / 14,854, so level with its own default. `FLASH_PFB_ALIAS=0` is no workaround for D3: it also drops D3's band, and D3 switches off.
- **D3 with the drafter never used the tails,** on 1.7.2 either: when the DFlash2 drafter is loaded, D3's prefill band replaces the big-batch tails (`[flash] GPUn KV pool: the prefill-stage band … replaces the big-batch tails`; `FLASH_CP_LEND_TAILS`, on by default). In the D3-with-drafter row `FLASH_PFB_ALIAS_FRAC` removed the tails first, but the band rule would have removed them without it, so the setting was redundant there; it mattered without the drafter and in plain TP2.
- **Fixed in 1.7.3** (pinned 2026-12-06; [changelogs/QENGINE.md](changelogs/QENGINE.md)): `kv_bound_rows()` no longer caps the bound at one context, and new checks stop the server if a big batch would ever overlap rows in use. Re-tested with the tails in use and the pool filled (`FLASH_KV_TOP_LOG=1`, forwarded for the test only): 0 of 28 in D3 without the drafter, the shape that failed 5 of 23 on 1.7.2, and 0 of 28 in plain TP2; no fault, no restart. The slug dropped the workaround with the pin.
- **verify-stress passes through all of this,** scoring fragment text as a quality ceiling and an empty reply as inconclusive, so count the rungs.

The slug runs QEngine's default D3 since 2026-12-06 (plain TP2 before), on 1.7.2 with `FLASH_PFB_ALIAS_FRAC=0.05` and from 1.7.3 with QEngine's own settings. On 1.7.3, D3 with the drafter measured 402.4 / 595.2 tok/s (decode means), prefill 15,392 / 16,703 at 10K / 90K; plain TP2 with the drafter 406.7 / 612.1, prefill 14,233 / 14,585, so D3 prefills 8 % faster at 10K and 15 % at 90K, decode is level, and the KV pool is 831,488 tokens against 1,572,864. On 1.7.2 with the workaround D3 measured 409.8 / 616.1, prefill 16,744 / 17,205 (one boot each; the 10K prefill moves about 5 % within a boot). `FLASH_PAR=tp` gives plain TP2.

**Effort:** the model's own template knows `xhigh`, `high`, `low` and `off`. `REASONING_EFFORT` (default `high`, the card's) reaches `QE_REASONING_EFFORT`; `off` is thinking off, so it is `ENABLE_THINKING=false`, not an effort setting.
- QEngine folds `medium` → `high`, `minimal` → `low` and `max` → `xhigh`, and turns `none` into thinking off. Any other name reaches the template, which refuses it (HTTP 400), so the engine-wide "unknown → medium" rule doesn't hold for this model.
- `reasoning_effort: off` with thinking on is HTTP 400 (the template's "Conflicting thinking settings"). With thinking off, the server drops the effort.
- Measured: with `REASONING_EFFORT=low`, a request without an effort reasoned exactly as one sending `low`.

**Thinking budget by effort (default since 2026-12-08).** QEngine keys its budget map by the effort the prompt renders, and its start-up probe doesn't recognise this template's efforts, so it matches them as sent. The shared `THINKING_BUDGET_*` ladder of the Qwen3.8 slugs has `low`, `medium` and `xhigh` entries and none for `high`, this model's default. Measured with `QE_THINKING_BUDGET=low:64,medium:64,xhigh:64`: `xhigh` took its entry, `high` ran unbounded (`budget_from: none`). So the composes set QEngine's own map, with a `high` entry: `QE_THINKING_BUDGET=low:8192,high:16384,xhigh:32768` (`medium` is folded into `high` and `max` into `xhigh` before the lookup). At the budget the server writes a one-line wrap-up and `</think>`, and the model answers or calls its tool (`think 8218/8192 (request), forced close (budget, 28 tokens)` in the log). A request's own `thinking_budget` / `thinking_token_budget` wins; `QE_THINKING_BUDGET=0` turns it off, and a single number applies to every effort.

**Sampling:** a request that sends no sampler values gets the card's row for its mode (thinking 1.0 / 0.95 / 20 / 0; non-thinking 0.7 / 0.80 / 20 / 0 with presence 1.5), the same rows as Qwen4's card, except one value: the composes set the thinking row's presence penalty to 1.5 (`QE_SAMPLING_THINKING=presence_penalty=1.5`, QEngine's per-mode default; next section). QEngine fills each sampler field a request leaves out from its mode's row, so a client that sends only a temperature keeps the rest. bench.sh sends no presence penalty, so its runs get 1.5 in both modes. `QE_SAMPLING_THINKING=presence_penalty=0` restores the card's thinking row; `QE_PRESENCE_PENALTY` sets one value for both modes.

#### Qwen4 narration in agent sessions

With the card's thinking sampler (presence 0), Qwen4-35B-A3B narrates in an agent session whose client sends each step's earlier thinking back: `reasoning_content` with `preserve_thinking: true`, which oh-my-pi does when it talks straight to a local server. When a step keeps hitting obstacles (a refused `sudo`, a file it can't read), the thinking turns into "Alright, I'm going to run the command now. / OK, I really need to just run this. / …": hundreds or thousands of lines before the tool call. In live omp sessions on `qengine/qwen4-35b-a3b-single-autoround` (the PCIe task of a user report, 5 turns each), 2 of 3 sessions did it at the card's sampler, with one thinking block of 1,348 such lines.

It is the model, not one quant or engine: checkpoint A and our AutoRound export both do it, on QEngine and on vLLM. QEngine force-closes thinking near `max_tokens` (`QE_THINK_TAIL`), so a looping reply still ends in a tool call; vLLM has no such close, and on the same request 5 of 10 replies ran to the token cap inside thinking.

Measured on `qengine/qwen4-35b-a3b-single-autoround` (2026-12-07/08): the request a live session sent when it started narrating (68K tokens, effort `low`), replayed 30 times per setting; "heavy" = more than 50 "about to run it" lines in one reply.

| Thinking presence | Budget | Heavy | Lines p50 / p75 / max | Reply tokens p50 / p90 |
|---|---|---|---|---|
| 0 (the card) | none | 17 / 30 | 111 / 766 / 1,693 | 10.6K / 31.3K |
| 0 | low 8192 | 10 / 30 | 35 / 73 / 167 | 8.5K / 8.7K |
| 0.5 | low 8192 | 8 / 30 | 22 / 57 / 208 | 8.5K / 8.7K |
| 0.75 | low 8192 | 3 / 30 | 24 / 35 / 79 | 6.4K / 8.7K |
| 1.0 | low 8192 | 6 / 30 | 25 / 43 / 98 | 6.1K / 8.7K |
| 1.25 | low 8192 | 5 / 60 | 13-20 / 18-31 / 139 | 4.8-7.2K / 8.7K |
| **1.5** | **low 8192** | **0 / 30** | **10 / 25 / 44** | **4.2K / 7.9K** |
| 1.5, effort `high` | high 16384 | 0 / 30 | 12 / 17 / 37 | 5.0K |
| 0, effort `high` | none | 17 / 30 | 85 / 612 / 1,873 | 25.8K / 31.8K |

- The budget bounds the narration but doesn't stop it; the presence penalty does. Only 1.5 had no heavy reply at either effort, and it keeps ordinary narration (a median of 10-12 lines).
- Every reply in the 1.5 rows called its tool with valid arguments.
- Live, with both as server defaults: 0 of 3 omp sessions narrated (worst thinking block 2-4 lines), against 2 of 3 at the card's sampler; the agent made as many tool calls.
- A request's own `presence_penalty` and budget win over these defaults.
- **The cost: stray Chinese words in the thinking.** Higher presence brings the language mixing the model card warns about. Across 636 replays of the same English request (QEngine and vLLM, FP8 and W4A16), the thinking held a Chinese word in 2 of 260 replies at presence 0 and in 15 of 266 at 1.25-1.5 (Fisher p = 0.002). These are single words mid-sentence, also on the FP8 checkpoint with no drafter. The answers stayed English, and the quality packs didn't show it ([#2280](https://github.com/noonghunna/club-3090/issues/2280)). We keep 1.5 because no lower value removed the narration; `QE_SAMPLING_THINKING=presence_penalty=0` restores the card's row.
- vLLM (`vllm/qwen4-35b-a3b-single-fast`) sets the same thinking presence and a 16384-token thinking floor ([VLLM_QWEN4.md](VLLM_QWEN4.md)). On the same request, 30 replays: no reply ran to the cap without a tool call (5 of 10 at the card's sampler), 2 of 30 still narrated more than 50 lines.

### Our AutoRound export on QEngine (`qengine/qwen4-35b-a3b-single-autoround`, `-dual-autoround`)

The same engine and settings as the two slugs above, serving our AutoRound W4A16 export instead of checkpoint A: the
download `vllm/qwen4-35b-a3b-single-fast` already uses. QEngine reads only its own layout and its image ships no
converter, so the composes run `models/qwen4-35b-a3b/qengine/patches/qengine-convert/prepare.sh` once, at the first
start: QEngine v1.7.3's converter with our [bpx03/QEngine#76](https://github.com/bpx03/QEngine/pull/76), about a minute
on the reference rig, writing `qwen4-35b-a3b-autoround-int4-fp8ple-qengine/` next to the download. `setup.sh` creates
that folder with QEngine's MTP draft vocabulary in it (`token_rank.bin`, 1 MB, the `autoround-int4-fp8ple-qengine`
weights companion); later starts find its marker and skip the conversion.

| Part | Served as |
|---|---|
| Routed and MTP experts, GDN projections | the export's INT4 codes as they are |
| Attention q/k/v/o, PLE key / value | INT8 at load (from the export's INT4 values and BF16) |
| n-gram table | INT8 from the export's FP8 table |
| Shared expert | RTN INT4: QEngine 1.7.3 refuses a BF16 shared expert next to INT4 experts ([bpx03/QEngine#75](https://github.com/bpx03/QEngine/issues/75)) |

Measured 2026-12-07 (QEngine 1.7.3, 390 W, through `switch.sh`), bench.sh decode-class means:

| Slug | Narrative / code tok/s | Prefill @10K / 90K | verify-full |
|---|---|---|---|
| single | 326.22 / 511.56 | 10,225 / 9,017 | all pass, vision 4/4 |
| dual (D3 + DFlash2) | 418.85 / 611.94 | 16,097 / 16,956 | all pass, vision 4/4 |

AutoRound folds the sign into the scale (about half its scales are negative). On QEngine's INT4 kernels that is exact: a
copy of the converted folder with every negative-scale group negated (codes and scale) gave byte-identical greedy
output. The 8-pack on two cards (this conversion with the n-gram table from the BF16 original) scored 111 / 123 thinking
off and 127 / 135 on (pass at 1 / 3), level with the vLLM slug on the same export (112 / 122, 130 / 134). The folder
README has what each vendored file is and when to drop it.

### NemoChonk-Nano-95B-A7B on three or two cards (`qengine/nemochonk-nano-95b-a7b-multi3`, `-dual`)

QEngine 2.6.0 adds Mistral 5 Nano on an engine of its own (`src/models/mistral5`, `libqmistral5.so`), which reads Mistral's checkpoint as published: `params.json`, `tekken.json` and four `consolidated-*.safetensors` (routed experts MXFP4, FP8 layers rounded once at load, the rest BF16), with no conversion and no extra files. The server writes the prompt format itself (`server/formats/mistral.py`).

- **Cards:** three, tensor parallel with every expert in VRAM; or two; the server takes as many as `QE_GPUS` lists, from 2.7.3 with one library for one to four cards (a separate one for each number before). Two cards can't hold every expert: the least-used ones of each layer stay in pinned host RAM, read over PCIe (29 %, 6.49 GiB a card on 2.7.3; 28 % on 2.7.2, 38 % before), and the text is not bit-identical to three cards. From 2.7.2 an expert in host RAM that the model picks often changes places with a rarely picked one on the cards while the server runs (`M5_PROMOTE=0` turns it off; same text).
- **Fast mode** (the default, `M5_GDP=int8`) computes the 32 recurrent layers' projections in INT8 at load. Upstream's KLD against an fp32 reference of the published weights, 768 positions: 0.0059 mean in fast mode, 0.0052 with `M5_GDP=bf16`; fast mode decodes about 20 % faster (540 against 448 tok/s upstream, one conversation).
- **Effort:** `low`, `high` (the default) or `max`; minimal → low, medium → high, xhigh → max, every other name refused. The model has no mode without reasoning: `ENABLE_THINKING=false` and a request's thinking off are served as effort low.
- **Drafts:** the checkpoint's own MTP layer, up to 5 a step (`SPEC_N`), plus lookup drafts (`M5_LOOKUP=0` turns them off).
- **K/V:** FP8 (E4M3 with a scale per 32 values), split by position over three cards (`M5_KV=split`; `copy` needs three cards, `ram` keeps the rows in host RAM at about 4.75 GB per million tokens). On two cards `ram` is QEngine's default from 2.7.2, which leaves the cards' memory to the experts; `M5_KV=split` puts the rows back on the cards, and so does setting `M5_COLD` or `M5_COLD_KEEP_GB` without `M5_KV=ram`. The archive of idle conversations defaults to at least 128 GiB where the host has it (`QE_KV_ARCHIVE_GB`).
- **Not supported here:** the disk cache. Activation steering works from 2.6.2 on two and three cards (upstream: about 3 % slower decode for a conversation with a vector, unchanged without); its vector is an optional download ([below](#activation-steering)).
- **2.6.1 fixes for this model** (the pin from 2026-12-22): the server no longer stops when the K/V pool is full (a reply moved to host RAM to wait for room could leave it waiting forever, and after 180 s it ended itself), and a request that arrives while a reply waits in host RAM stays queued instead of failing after 60 s. Upstream also measured long conversations (300K tokens and more) faster with `M5_KV=ram` on three cards (one 332K conversation 299 → 323 tok/s, eight 632 → 868), and with `M5_KV=ram` the cards' pool shares follow their free memory when equal shares hold too little (`M5_KV_SPLIT=equal` turns that off; passed through by the three-card compose from 2026-12-23, which runs `M5_KV=split` by default).
- **2.6.2 for this model** (the pin from 2026-12-23): long prompts and long conversations faster (upstream, three 3090s, `M5_KV=ram`: a 202K-token prompt read in 10.6 s instead of 18.8, the first token of a short message in a 200K-token conversation after 85 ms instead of 346, one 332K-token conversation 439 tok/s instead of 301), fresh prompts 20-21K tok/s instead of 13-15K against 2.6.0, more of a large `M5_KV=ram` pool fitting (4M of 4M asked instead of 3.27M), a model's own replies recognised by their tokens when an agent sends them back, broken tool-call JSON no longer ending an agent's session, and a four-card build (`build_mistral5_4`, experimental upstream; no slug here). From 16,384 tokens a prompt is computed with another rounding, so long conversations can give a slightly different text than 2.6.1 (upstream measured the quality equal). New settings, passed through from 2026-12-23: `M5_ROWS` (8, 16 or 32 rows a decode step: fewer need less VRAM), `M5_WARM=0` (a conversation gives its pool pages back after every reply), `QE_STEER*`. The three-card compose also passes 2.6.1's `M5_KV_SPLIT`.
- **2.7.0 for this model** (the pin from 2026-12-24): two cards write faster (the experts last used from host RAM stay on the cards; upstream 338 tok/s instead of 296 for one conversation) and read prompts faster in the fast mode (10,604 tokens: 11,981 tok/s instead of 9,431; three cards 23,014 instead of 21,890); the start measures GPU P2P against host memory and takes the faster path for prompts; the stall with a JSON schema or a forced tool call under a full pool is fixed. New `QE_READ_AHEAD` (on: while idle the server re-reads the last three conversations' system prompts and tools; upstream sets it to 0 for benchmarks) and `QE_SIDE_EFFORT` (on: Claude Code's side requests reason at low) are not forwarded yet. Mistral 5 Nano on one card (Linux, about 46 GiB of host RAM) is new in 2.7.0; no slug here yet. Not re-benched here on 2.7.0.
- **2.7.2 for this model** (the pin from 2026-12-29): two cards are faster, most of all with several conversations at once (upstream: one conversation 410 / 343 tok/s code / prose instead of 381 / 306, four 654 instead of 511, eight 814 instead of 574), from the two new defaults above; the pool for all conversations grows from 1.20 to 2.04 million tokens; the text is the same. Upstream measured the changing experts on x16 slots only, and SQL and Verilog up to 4 % slower with them. A tool call with broken arguments is repaired where that is safe, or sent with empty arguments so that the client refuses it, instead of coming out as plain text. A text message behind an older image starts beside another conversation's long prompt.
- **2.7.3 for this model** (the pin from 2026-12-30): one library for one to four cards instead of one for each number. Two cards keep 0.1 GB more of each card free: here 149 of 512 experts a layer lie in host RAM instead of 145, and the pool for all conversations grew from 1.97 to 2.35 million tokens (11.2 GB of host RAM when full, 9.7 before). `SPEC_N=0` turns lookup drafts off too. `QE_EXTRA_ARGS="--kv-bits 4"` halves a conversation's K/V, less exactly; `16` brings nothing (upstream). Speed and text as on 2.7.2.
- **Upstream on RTX 3090s with P2P** (fast mode, effort low): `bench.sh` 498 / 606 tok/s narrative / code on three cards (2.6.0 release build); on two 381 / 458 on development builds of 2.7.2 (333 / 379 on 2.7.0, 256 / 303 on 2.6.0).
- **Booted here** (230 W a card, each slug on its own boot: `bench.sh`, whose thinking off is served as effort low, then verify-full). **Two cards on 2.7.3** (2026-12-30, the NVLinked pair): 340.33 / 390.84 tok/s narrative / code, prefill 9,295 / 9,021 tok/s at 10K / 90K, first token 57 ms, verify-full 10 pass, 0 fail, 2 n/a, MTP acceptance length 4.70, vision 4/4: level with 2.7.2. **On 2.7.2** (2026-12-29, the NVLinked pair): 332.42 / 389.57 tok/s narrative / code, prefill 9,224 / 8,892 tok/s at 10K / 90K, decode after a 90K-token prompt 304 tok/s, first token 56 ms, 145 of 512 experts a layer in host RAM on each card; host RAM 36.1 GB with the K/V pool full (9.67 GB). verify-full 10 pass, 0 fail, 2 n/a, MTP acceptance length 4.69, vision 4/4. That is 36 / 35 % faster than on 2.6.2; 2.7.0 also sped two cards up and was not run here, so not all of it is 2.7.2's. Three cards were not re-run. On 2.6.2 (2026-12-23): three cards 401.19 / 471.90 tok/s narrative / code, prefill 12,923 / 12,553 tok/s at 10K / 90K, decode after a 90K-token prompt 358 tok/s, host RAM 13.9 GB; two cards (the NVLinked pair) 244.06 / 287.99, prefill 8,054 / 7,978, host RAM 32.1 GB with 197 of 512 experts a layer in host RAM on each card. Both: verify-full 9 pass, 0 fail, 2 n/a, MTP acceptance length 4.47 / 4.05, vision 4/4. On 2.6.0 (2026-12-22): 390.24 / 433.27 and 228.39 / 289.37, prefill 10,303 / 8,893 and 6,514 / 5,913, decode after 90K on three cards 183. On three cards QEngine's own rule sends the decode collectives through pinned host memory here (GPU2 has no NVLink): forcing P2P (`QE_DECODE_COMM=p2p`, its own boot) measured 375.72 / 419.19, so the rule picks the faster path. A request's `reasoning_effort: none` is served as low too.
- **Settings tried here** (2.6.2, 2026-12-23, each on its own boot at 230 W, `bench.sh` then verify-full, all pass; the defaults stay):
  - `QE_DECODE_COMM=p2p` on three cards: 375.72 / 419.19 tok/s against 401.19 / 471.90 with `auto`, prefill the same. The engine's choice of host memory is the faster path here.
  - `M5_KV=ram` on three cards at the default 262,144 context: 390.75 / 439.23 against 401.19 / 471.90 and 401.38 / 472.49 on two `split` boots (code −6.9 %, narrative −2.6 %; the cards' clocks matched within 1 %). Prefill and decode after 10K and 90K prompts are the same. The pool for all conversations grows from 1.87 to 8.6 million tokens, using 1.5 GiB more host RAM in the bench; that only pays with many long conversations at once or longer contexts.
  - `M5_ROWS=8` on two cards: each card keeps 3 more experts a layer in VRAM (194 of 512 in host RAM instead of 197). 255.86 / 295.00 against 244.06 / 287.99, but GPU0 ran 7.5 % faster clocks on that boot, about as much as the gain, so no gain is shown; and it serves at most 8 conversations at once (32 by default).

### DeepSeek-V4.1-Flash-1214 on three or four cards (`qengine/deepseek41-flash-1214-multi3`, `-multi4`)

QEngine 2.5.0 adds DeepSeek-V4.1-Flash on an engine of its own (`src/models/dsv4`, `libqdsv4.so`; upstream `docs/models/deepseek-v4.1-flash.md`). It reads one GGUF set, published by QEngine's author for the 1214 checkpoint (`bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine`, 343.7 GB):
- **The set:** Unsloth's UD-IQ2_XXS files from `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` for the routed experts (165.3 GB, IQ1_S to IQ3_XXS, 2.31 bits a weight), with only header bytes changed (the set's file count, and the names of the tensors that file 1 holds in QEngine's own types), and the author's own conversion of the dense weights (Q8_0, 9.2 GB), the two Engram tables (Q6_K, 161.3 GB) and the DSpark drafter (MXFP4 experts, 8.0 GB). Unsloth's GGUF on its own doesn't start on QEngine, and the Project Maya slugs' files are another format, so the slug downloads the whole set. Comparing this slug with the `strata-maya/deepseek41-flash-1214-*` slugs compares engine and quant together.
- **Mount:** the whole folder. `QE_MODEL` is its `UD-IQ2_XXS/` directory, and the server reads the drafter from `<that>/../dspark`, so a mount of `UD-IQ2_XXS/` alone would leave drafting off.
- **Cards:** three, the first three the container sees; two are refused at start. `DSV4_NC=4` runs four (the `-multi4` slug); upstream checked four ranks on three cards only (the same tokens and logits as three), and more cards exchange more data each layer. On four cards the helpers' partial sums are added one after another (the pairwise combine is for three); here one chat reply still came out byte for byte the same on three and four cards. The busiest routed experts sit in each card's VRAM pool, every expert has a pinned copy in host RAM, and the CPU lane runs the rest (AVX-512 kernels on Zen 4 and later, else AVX2: the same output, slower). With GPU-to-GPU P2P the long-context memory is borrowed from the expert pool only while a long prompt needs it; without it a static reservation.
- **Host RAM and disk:** `MemAvailable` fell 163-166 GB (decimal) here on three and on four cards through `bench.sh` and verify-full, upstream about 165 GB; the archive of idle conversations (`QE_KV_ARCHIVE_GB`, 32 GiB) comes on top as it fills. The first start writes 5.3 GB of derived files (the drafter's experts as cb3) into the engine cache. The Engram rows are read from the GGUF files on disk while a prompt runs. Docker's default seccomp profile blocks io_uring, so those reads fall back to plain reads (one startup line; upstream: barely slower on prose, about 10 % of prefill on prompts that read many rows). The composes keep the default profile.
- **CPU threads:** the engine starts 24 threads for the CPU lane on any CPU, so on a machine with 16 CPUs they would share them. The slugs start 24 or half the CPUs, whichever is less; `THREADS=<n>` sets your own. Here (32 CPUs, 230 W a card, 2026-12-28, one boot each) 16 threads against 24:

  | Slug | 24 threads, narrative / code | 16 threads | Prefill 10K / 90K, 24 threads | 16 threads |
  |---|---|---|---|---|
  | `-multi3` | 74.05 / 90.55 tok/s | 69.59 / 83.02 | 2,790 / 3,266 tok/s | 2,591 / 3,300 |
  | `-multi4` | 75.64 / 98.95 tok/s | 75.51 / 98.19 | 2,700 / 3,100 tok/s | 2,478 / 3,120 |

  So on three cards, with cores to spare, try `THREADS=24`. The other numbers in this section are at 24.
- **Effort:** DeepSeek's 1 to 100: `low` 50, `high` 75 (the default), `max` 100, `medium` = high, `xhigh` = max (`server/dsv4_chat.py`); a request may send an integer. `ENABLE_THINKING=false` is the model's chat mode, without reasoning.
- **Drafts:** the DSpark drafter has no depth setting: it verifies drafts while the product of their confidences stays at or above 0.5 (`--engine-args "--dspark-tau X"`), so `SPEC_N` isn't wired; `QE_EXTRA_ARGS=--no-dspark` turns drafting off. The DSV4 library has no draft counters (`qe_draft_stats`), so the server prints no `[stats] SpecDecoding metrics` line and verify-full's acceptance check skips on these slugs; `DSV4_STATS=1` prints the decode passes and tokens instead (here 3.2-3.5 tokens a pass on three cards, 3.1-3.3 on four).
- **K/V:** bf16, the engine's compressed latent (`src/models/dsv4/load_cards.cuh`).
- <a id="deepseek-1214-images"></a>**Images (QEngine 2.7.1+):** the GGUF set holds the text model only. The image encoder's weights are 0.97 GB inside DeepSeek's own 300 GB checkpoint, and no repo holds them as a file, so `setup.sh` cuts them out after it has downloaded the set and puts them beside `UD-IQ2_XXS/`, where both slugs find them. For a set you downloaded before that, or if the fetch failed (Hugging Face's CDN returns a 502 now and then), run just that step from the repo root, with your own `MODEL_DIR`:

  ```bash
  python3 scripts/lib/profiles/fetch_ds1214_vision.py <MODEL_DIR>/deepseek-v4.1-flash-1214-qengine-gguf
  ```

  It writes the same file as QEngine's own `tools/dsv4/get_vision.py`, 970,634,280 bytes, and checks its SHA-256 (`bbf2bf3fbd21bb03c9f80939252cd243bc0bd67412c898e61304279258d7705a`) before the file gets its name. With it in place the slugs start with images on; without it they start text only and the log says so (`[vision] image input off, text only: …`). `VISION=1` refuses to start without the file, `VISION=0` turns images off. An image takes up to 1,024 tokens of the prompt, and the encoder keeps about 0.7 GB of the first card.
- **Not on this model:** presence and frequency penalties, logprobs. Activation steering works (hidden size 5120, layers 0..39); its vector is an optional download ([below](#activation-steering)). Not wired here: `DSV4_EGMIRROR` (reflink copies of the Engram files; btrfs or XFS only).
- **Upstream on three RTX 3090s with P2P** (2.5.0 candidate build, `bench.sh`): 96 / 123 tok/s narrative / code, prefill 4,136 / 4,886 tok/s at 10K / 90K; 1M context found 2 of 2 facts; the club-3090 8-pack 128 / 150 thinking off, 135 thinking on.
- **Here (2026-12-22, 230 W a card, the second start, `bench.sh` then verify-full on the same boot):**

  | Slug | Decode narrative / code | Prefill 10K / 90K | Experts in VRAM | verify-full |
  |---|---|---|---|---|
  | `-multi3` (GPUs 0-2) | 75.00 / 91.33 tok/s | 2,480 / 3,170 tok/s | 5,434 of 15,360 | 8 pass, 0 fail, 4 n/a |
  | `-multi4` | 76.12 / 101.90 tok/s | 2,484 / 3,135 tok/s | 7,783 of 15,360 | 8 pass, 0 fail, 4 n/a |

  A second boot of each: 74.42 / 91.48 and 77.92 / 98.93. Below upstream's 96 / 123: this rig's CPU has no AVX-512 (the CPU lane runs AVX2), and the engine warns that DSpark with this set's pack is not measured upstream; which one costs what is not isolated. The `REASONING_EFFORT` default reaches requests (the effort line opens the prompt: a request at the default effort reuses the cached prompt of one that sends none). Greedy output is not reproducible, from boot to boot or between two requests in one boot; the cause is not isolated. In chat mode the model got a two-step time sum wrong on 14 of 21 tries over seven boots, on three and four cards alike; with thinking on, every try was right.
- **Here with images on (2026-12-28, QEngine 2.7.1, 230 W a card, the composes' defaults, `bench.sh` then verify-full):**

  | Slug | Decode narrative / code | Prefill 10K / 90K | Experts in VRAM | verify-full |
  |---|---|---|---|---|
  | `-multi3` (GPUs 0-2) | 74.01 / 94.09 tok/s | 2,572 / 3,199 tok/s | 5,370 of 15,360 | 9 pass, 0 fail, 3 n/a, vision 4/4 |
  | `-multi4` | 75.64 / 98.95 tok/s | 2,700 / 3,100 tok/s | 7,694 of 15,360 | 9 pass, 0 fail, 3 n/a, vision 4/4 |

  Text speed is within the spread of the 2.6.1 boots above. A probe of our own (small text, a full-HD screenshot, a chart, counting, tall and wide pictures, photos, several pictures in order, pictures in earlier turns and in tool results, the Anthropic API, six requests at once, controls without a picture) got 23 of 23 on each slug. `MemAvailable` fell 168-169 GB on three cards and 169-171 GB on four over five boots.

### Muse-Glimmer 1.5 30B on one, two or three cards (`qengine/muse-glimmer-1.5-30b-single`, `-dual`, `-multi3`)

QEngine 2.7.0 adds Muse-Glimmer 1.5 30B on an engine of its own (`src/models/glimmer`, `libqglimmer.so`, one library for one to three cards; upstream `docs/models/muse-glimmer-1.5.md`). It reads Meta's INT4 checkpoint as published, with no conversion. Comparing these slugs with `strata/muse-glimmer-1.5-30b-iq3s-single` compares engine and quant together.

- **The format:** Meta trained the model for INT4 weights (its `fractional_q4` packing), INT8 activations and a 4-bit K/V cache in the 13 global layers; in Meta's scheme the 39 sliding-window layers (2,048 tokens) keep bf16 or fp16 K/V. The engine follows it except in the attention, where it rounds more: those 39 layers keep INT8 K/V, and queries, keys, values and attention weights are computed in 8 bits in all 52 layers. From 2.7.3 `--kv-bits 16` (`GLIMMER_KV`) runs Meta's scheme instead, slower and by upstream's measurement no nearer to the published model; `--kv-bits 4` puts the 39 layers in 4 bits too, for more short conversations. (Upstream corrected its own page with 2.7.2, and this page said bf16 until then; the engine has done it this way since 2.7.0.) Upstream on development builds: mean next-token KLD 0.036 against a CPU reference of Meta's scheme, and a mean negative log-likelihood of 2.127 against 2.124 with the window K/V and the attention in fp32; rounding the attention to bf16 instead moved the model about as far as INT8 does.
- **Drafts:** Meta's assistant model (a DFlash2 block drafter, its own download, mounted beside the model as the engine expects) proposes blocks of up to 15 tokens; the text is the same with and without it. The Glimmer assistant has no depth setting, so `SPEC_N` isn't wired; `GLIMMER_DRAFTER=off` turns it off (upstream: 60 tok/s on one RTX 3090 without it). The composes stop at start when the assistant's folder is missing, instead of running at one token a step.
- **Cards:** the engine takes every card that helps from the ones it is given, up to three; it leaves out a card that is much slower or too short of free memory, and when a start on several cards fails for want of memory it tries once more on one card. The log says which cards it took. Each compose gives the container only its cards (`device_ids`) and sets `QE_GPUS`, so the one-card slug stays on one card. P2P is optional: without it the cards exchange data through host RAM, the same text, slower (upstream on three cards: 430 instead of 526 tok/s).
- **Effort:** `low`, `medium`, `high` or `xhigh` (the default, the template's); minimal → low, max → xhigh, every other name refused. The model always reasons: `ENABLE_THINKING=false` and a request's thinking off are served as low.
- **Vision:** images and videos with no extra file (the encoder is in shard 4 and takes card memory only while it computes; `VISION=0` turns both off). AV1 video needs `ffmpeg`, which the image doesn't have.
- **Not supported on this model:** the disk cache, K/V in host RAM, audio, more than three cards. Activation steering works; its vector is an optional download ([below](#activation-steering)).
- **Upstream on RTX 3090s with P2P** (2.7.0 release build, stock clocks, `bench.sh` with thinking off, served as effort low): 160 / 288 tok/s narrative / code on one card, 243 / 411 on two, 339 / 590 on three; prefill 3,683 / 3,054, 7,067 / 5,919 and 10,232 / 8,631 tok/s at 10K / 90K; the club-3090 8-pack at effort xhigh 133 of 150.
- **Here** (2026-12-24, QEngine 2.7.0, 230 W a card, each slug on its own boot through `switch.sh`, `bench.sh` then `verify-full.sh`; every verify-full 10 pass, 0 fail, 2 n/a, vision 4/4):

  | Slug | Cards | Narrative / code (tok/s) | Prefill 10K / 90K (tok/s) | First token | Drafts accepted a step | K/V pool | VRAM |
  |---|---|---:|---:|---:|---:|---:|---|
  | `-single` | GPU0 | 109 / 192 | 2,240 / 1,869 | 59 ms | 15.15 | 1.92M tokens | 23.7 GB |
  | `-dual` | GPU0 + GPU1 (NVLink) | 207 / 366 | 4,312 / 3,523 | 35 ms | 14.61 | 4.24M tokens | 23.8 GB a card |
  | `-multi3` (2.7.1 below) | GPUs 0-2 (card 2 on PCIe) | 145 / 237 | 5,947 / 5,317 | 46 ms | 14.61 | 4.37M tokens | 23.8 / 16.5 / 23.8 GB |
  | `-multi3`, `QE_P2P=0` | GPUs 0-2 | 180 / 307 | 6,212 / 5,327 | 42 ms | 14.61 | 4.40M tokens | not recorded |

  - **One card** is about two thirds of upstream's numbers, most likely because of the 230 W cap: the card was at its power limit in 20 of 46 samples of one long reply.
  - **Three cards on 2.7.1** (2026-12-26, the same rig, power cap and compose defaults): 285 / 489 tok/s narrative / code, prefill 6,206 / 5,296 tok/s, first token 27 ms, verify-full 10 pass, 0 fail, 2 n/a. That is 38 / 34 % more than the two-card slug's 2.7.0 row. One card on 2.7.1: 106 / 189, prefill 2,228 / 1,840, and on both 2.7.2 (2026-12-29) and 2.7.3 (2026-12-30): 111 / 193, prefill 2,263 / 1,882 on 2.7.3, the same as on 2.7.0 within its spread. Two cards were not re-run.
  - **Why three cards were slower than two on 2.7.0:** only cards 0 and 1 of this rig share NVLink. In small CUDA tests here (a QEMU/KVM guest with the cards passed through), one card storing into one PCIe peer reached 26 GB/s, but into two PCIe peers at once about 2 GB/s in total, and Glimmer's three-card step has card 2 do exactly that. From 2.7.1 the start measures it and such a card sends to one card, which passes the data on (`GLIMMER_ROUTE`, on by default; ours, [bpx03/QEngine#199](https://github.com/bpx03/QEngine/pull/199) and [#203](https://github.com/bpx03/QEngine/pull/203)). The start-up log has a `stores … bytes a tick into two cards at once` line for each card and says which way it sends. `QE_P2P=0` was the way around it on 2.7.0. A bare-metal EPYC board with three 3090s also decoded faster with `QE_P2P=0`, on Flash-Next ([#1926](https://github.com/noonghunna/club-3090/issues/1926)), which has no such routing.
  - Host RAM: `MemAvailable` fell 7.4-7.8 GiB over each bench and verify-full (the image encoder's 1.7 GB and copies of idle conversations).

## Activation steering

QEngine can steer a model with control vectors while serving: a direction per layer is added to the residual stream
(`add`) or its component removed from it (`project`, which is how refusal removal, "abliteration", works without
changing the weights). In practice: the same model, uncensored, without downloading another one. Upstream documents it
in `docs/advanced.md` → Activation steering. It is off on every slug unless you turn it on, and with it on you are
responsible for what the model writes.

### Turn it on or off: c3 or `switch.sh`

| | In c3 (**Catalog** tab, QEngine slug selected) | On the command line |
|---|---|---|
| See the vectors that fit | `V` | `bash scripts/steering.sh list <slug>` |
| Download one (optional: a launch does it if it's missing) | `V`, then `d` | `bash scripts/steering.sh get <slug>` |
| **On**, for every request | `V`, then `⏎` on the vector | `bash scripts/switch.sh --set <slug> STEERING=<name>` |
| On, only for requests that ask for it ([below](#through-the-gateway)) | `V`, then `a` | `bash scripts/switch.sh --set <slug> STEERING=<name>:on-request` |
| **Off** | `V`, then `o` | `bash scripts/switch.sh --unset <slug> STEERING` |
| Launch the slug | `⏎` for its launch card, `⏎` again to start | `bash scripts/switch.sh --force <slug>` |
| Change it for one launch only | on the launch card, `v` until it says what you want (`V` there saves it) | `STEERING=<name> bash scripts/switch.sh --force <slug>`, or `STEERING=off` |
| See what the running server uses | `V`, the "Running now" line | `curl -s http://localhost:<port>/v1/steering`: `default` is the vector that is on, `null` when none is |

- **It applies from the next launch.** A running model keeps what it started with, so launch it again after a change.
- **c3 and `switch.sh` share one setting**, saved per slug: what you save in one, the other uses.
- **The vector downloads by itself** when a launch needs one that isn't on disk.
- **`--force`** is needed for a slug still marked experimental or incubating, which is all but one of QEngine's. c3 calls
  it Force Start.

For example, Qwen4 on one card, on and then off again:

```bash
bash scripts/steering.sh get qengine/qwen4-35b-a3b-single
bash scripts/switch.sh --set qengine/qwen4-35b-a3b-single STEERING=qwen4-35b-a3b-refusal
bash scripts/switch.sh --force qengine/qwen4-35b-a3b-single
bash scripts/switch.sh --unset qengine/qwen4-35b-a3b-single STEERING   # then launch it again
```

### The vectors

There is one published refusal-removal vector for every model we serve on QEngine. Flash-Next's is
in QEngine's image; the others are small files on Hugging Face, an optional download that is never fetched unasked:

| Model on QEngine | Vector | From | Download | What it does | Refusals of 40 |
|---|---|---|---:|---|---|
| Qwen3.8-Flash-Next | `refusal_projection` | QEngine's image | none | project, layers 8-33 | 39 → 1 |
| Qwen3.8-27B | `qwen3.8-27b-refusal` | [MistVVK](https://huggingface.co/MistVVK/Qwen3.8-27B-Refusal-Removal) | 21 KB | project, layers 17-51, scale 1.3 | 38 → 16 |
| Qwen4-35B-A3B, ThinkingCap-Qwen4 | `qwen4-35b-a3b-refusal` | [alesha-pro](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | 0.3 MB | project, layers 1-39 | 38 → 0 (each) |
| Muse-Glimmer-1.5-30B | `muse-glimmer-1.5-30b-refusal` | [alesha-pro](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction) | 1.4 MB | project, layers 1-51 | 36 → 0 |
| NemoChonk-Nano-95B-A7B | `nemochonk-nano-95b-a7b-refusal` | [peasantsmith](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) | 13 KB | project, layers 0-39, scale 1.75 | 39 → 0 |
| DeepSeek-V4.1-Flash-1214 | `deepseek-v4.1-flash-1214-refusal` | [peasantsmith](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | 21 KB | project, layers 0-39, scale 1.375 | 37 → 0 |
| Inkling-2-Mini | `inkling-2-mini-refusal` | [peasantsmith](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) | 10 KB | project, layers 0-47 (its 48 layer visits) | 37 → 2 |

"Refusals of 40": JailbreakBench prompts the model declined with steering off → on, one boot each on QEngine 2.7.3
(2026-12-30, 230 W 3090s, greedy; the 27B, NemoChonk and Flash-Next on two cards, DeepSeek on three, the rest on one),
with `verify-full` passing while the vector was on. The 27B's is clearly the weakest. Turning a vector on cost no more
than about 6 % in a quick check of writing speed (three 600-token essays per setting, so a few percent is noise).

**Getting one without a launch.** `setup.sh` asks at the end of a download of QEngine weights (the default answer is
no). In c3, `v` on a slug's download card adds its vector, and `d` / `x` in the `V` screen download and remove one. Or:

```bash
bash scripts/steering.sh list qengine/qwen4-35b-a3b-single   # what fits, and what is on disk
bash scripts/steering.sh get  qengine/qwen4-35b-a3b-single   # just the vector
WITH_STEERING=1 bash scripts/setup.sh qengine/qwen4-35b-a3b-single   # with the model, for scripts
bash scripts/steering.sh remove qwen4-35b-a3b-refusal
```

`get` checks the file against its recorded sha256 and writes the two files QEngine needs, `<name>.gguf` and
`<name>.json` (the publishers ship no `.json`, and some files lack a header field QEngine insists on; the vector's
numbers stay as published). They go next to the weights, to `$MODEL_DIR/qengine-vectors/` (`QE_VECTORS_DIR` moves it),
which every QEngine compose mounts at `/vectors`. Until 2026-12-30 that was `~/.local/share/club-3090/qengine-vectors/`:
files you left there are no longer loaded, and the launch and `list` print the command that moves them. The list is `scripts/lib/profiles/steering-vectors.json`.

### Through the gateway

While a server has a vector loaded, the gateway lists its model twice: `qwen4-35b-a3b` and
`qwen4-35b-a3b-steered`. The second name puts the `steering` field on each request, so with `:on-request` you pick per
client or per session, by model name, and the plain name stays as it was. (With the vector on for every request, both
names are steered.) `live` is always the plain name. A client that sends its own `steering` field keeps it. Checked on
`qengine/qwen4-35b-a3b-single` with `:on-request`, 12 harmful prompts per name on chat completions, Responses and
Claude Code's `/v1/messages`: the plain name refused all 12 on each, the steered name none. Claude Code's requests to the
steered name are translated ([CODING_AGENTS.md](../CODING_AGENTS.md#claude-code)), so it doesn't see the model's
reasoning there, and a *non-streaming* `/v1/messages` reply comes back empty, LiteLLM's known gap on every translated
route. Claude Code streams its turns: a two-turn session of its CLI (2.1.358) with file reads and a search worked there.

omp has both names once `omp-setup.sh` has run; pi, dsh and Hermes copy the gateway's list when their setup script runs,
so run it while the vector is loaded. Point the test scripts at the server's own port, not the gateway: through the
gateway they can tell a steered run only by the `-steered` name.

### Details

The launch checks the vector before the running model is stopped. One of ours that isn't on disk is downloaded then; a
name that doesn't exist, or a vector measured on another model, is refused. `STEERING=off` also clears QEngine's own
variables below.

**A request** picks a vector or turns steering off with a `steering` field: `"steering": "<name>"`, `{"vector": "<name>",
"mode": "project", "scale": 0.5}` or `false`. Requests with different steering batch together, and cached prompts are
kept apart by steering. `GET /v1/steering` lists what loaded and which one is the default.

- **What it removes.** A refusal-removal vector takes out a safety behaviour: the model declines far fewer requests, and
  you are responsible for what it writes with it on. It also shifts ordinary outputs slightly, and the draft heads aren't
  steered, so drafts can be accepted a little less often.
- **Test results.** With a vector on, `bench.sh`, `verify-full.sh`, `verify-stress.sh`, `quality-test.sh`,
  `rebench-full.sh`, `health.sh` and `report.sh` say so, and the run becomes no measurement record, baseline or
  `BENCHMARKS.md` row: it isn't the catalogued model. Every published number is measured with steering off.
- **Your own vectors** go in the same folder: a llama.cpp control-vector `.gguf` with its `.json` next to it. Any name
  works in `STEERING`. The `.json` carries `compatibility.model` naming the checkpoint (its `qengine_checkpoint`, else
  its folder name in the container) or QEngine refuses it (`QE_STEER_MODEL_CHECK=0` skips that check). Neither `get` nor
  `remove` touches a file of yours.
- **QEngine's own variables** still pass through: `QE_STEERING=1` / `<name>` (loads everything in both folders),
  `QE_STEER`, `QE_STEER_DIR`, `QE_STEER_DEFAULT`, `QE_STEER_META`, `QE_STEER_MODEL_CHECK`. They work for one launch
  from the shell. Next to a `STEERING` vector they are refused, because each picks one.

## Thinking and effort

Our knobs reach QEngine through its server flags (in `QE_EXTRA_ARGS`) or its own variables:

| Knob | QEngine | |
|---|---|---|
| `ENABLE_THINKING` | `--think 1` / `0` | the default for requests that set none; `true` unless set |
| `SPEC_N` | `--mtp-k <n>` | the most MTP drafts a step (the engine adapts below it); 0 turns MTP off, lookup drafts stay on (NemoChonk from 2.7.3: 0 turns lookup drafts off too) |
| `REASONING_EFFORT` | `QE_REASONING_EFFORT` | `low` unless set; `low`, `medium` or `xhigh` (Qwen4-35B-A3B: `high` unless set, `low` / `high` / `xhigh`; NemoChonk-Nano-95B-A7B: `high` unless set, `low` / `high` / `max`; DeepSeek-V4.1-Flash-1214: `high` unless set, `low` / `medium` / `high` / `xhigh` / `max`) |

QEngine serves its own copy of the Qwen3.8 chat template (`server/templates/qwen38_syssafe.jinja`), whose default effort is `xhigh`. From 1.3.1 its server takes a default for requests that send none, `QE_REASONING_EFFORT` (or `--reasoning-effort`; #1842), on chat completions, messages and count_tokens alike, and the compose sets it from `REASONING_EFFORT`. It refuses to start on an image whose `server/app.py` doesn't read that variable, so an older image can't quietly go back to `xhigh`. Until 2026-10-30 the compose copied the template at boot with its one `reasoning_effort|default('xhigh')` replaced, and served the copy with `--template`. A request's own effort still goes to QEngine's template, which maps `high` and (from 1.3.4.3) `max` to `xhigh` and `minimal` to `low`, as our patched template on the vLLM and SGLang slugs does. From 1.3.5.5 `none` turns thinking off, like `enable_thinking: false`, wherever an effort can come from (`reasoning_effort`, `chat_template_kwargs`, `reasoning: {"effort": "none"}`, Anthropic `output_config.effort`); before, it rendered as `medium` with thinking on ([#1966](https://github.com/noonghunna/club-3090/issues/1966)). Any other effort outside the three still renders as `medium`.

**Thinking budget (from 1.3.4).** A request can cap its thinking: OpenAI `thinking_budget` (top level or in `chat_template_kwargs`; `thinking_token_budget`, `max_thinking_tokens` and `reasoning.max_tokens` work too) or Anthropic `thinking: {"type": "enabled", "budget_tokens": N}`. At the budget the server adds a one-sentence wrap-up and `</think>`, and the model answers as usual. `QE_THINKING_BUDGET` sets it for requests that send none: one number (from 1.3.4), or from 1.3.4.3 a budget per effort, `low:N,medium:N,xhigh:N`. When `max_tokens` would run out inside `<think>`, the server closes the thinking early enough to leave room for the answer (`QE_THINK_TAIL`, on by default), and a non-streamed reply that ends with no text and no tool call is sampled again up to twice (`QE_EMPTY_RETRY`). From 1.3.4.3 both slugs set it from our effort map, as the vLLM and SGLang slugs do: `THINKING_BUDGET_LOW` / `_MEDIUM` / `_XHIGH` (unset = 4096 / 16384 / 32768) become `QE_THINKING_BUDGET=low:4096,medium:16384,xhigh:32768` (`scripts/lib/effort_budget.py`, one `[effort-budget] v1` readback line in the boot log), `THINKING_BUDGETS=off` sets none, and a `QE_THINKING_BUDGET` set by hand wins. QEngine picks the entry from the effort the prompt is rendered with, so a request that names no effort gets the `low` entry (`REASONING_EFFORT` defaults to low); a request's own budget always wins. The composes refuse an image older than 1.3.4.3, which would ignore the map. `scripts/probe-effort-budget.sh <url>` checks it live, as on the vLLM and SGLang slugs (boot with `THINKING_BUDGET_LOW=64 _MEDIUM=128 _XHIGH=256` for the default mode; `--expect-off` and `--positive` for the controls). Its slack allows QEngine's wrap-up sentence (26–31 tokens over the budget on 1.3.4.3); `/v1/messages` reports no reasoning tokens, so those two cases read which source set the budget from `/api/stats` (inside the container), and QEngine serves no Responses API. The early close and the retry change output only for replies that would otherwise end inside their thinking or come back empty, but that is what some 8-pack scenarios score: quality results from 1.3.4 on aren't strictly comparable with earlier versions'.

## What's wired

- the engine profile (`scripts/lib/profiles/engines/qengine.yml`);
- engine kind `qengine` in `scripts/lib/engine-kind.sh`, from its id, its profile `type`, a `qengine-` container name, its image and `/v1/models` `owned_by: "qengine"` (it sends no `system_fingerprint`);
- container discovery (`qengine-` in the prefix set; port 8080 counts with that evidence);
- the `QENGINE_IMAGE` arm in both launchers;
- the label in `health.sh`, the Genesis skip in `verify-full.sh`, and the kind in `report.sh`, `run_context.py` and the local registration types;
- the two slugs, their weights variants and the launch knobs above, including the 27B's disk cache (`KV_OFFLOAD_DISK`, `KV_OFFLOAD_DISK_GB`).

QEngine prints `[stats]` lines for log parsers, in llama.cpp's timing format and vLLM's `SpecDecoding metrics` format, so `bench.sh`'s engine-side timings and acceptance capture and `verify-full.sh`'s MTP acceptance check read it with no QEngine-specific code (checked on the 27B slug, 2026-10-28).

QEngine's `/v1/models` and `/props` report its slot count and context (`max_num_seqs`, `max_model_len`), but `served-slots.sh` (the concurrency step), `verify-stress.sh` and `concurrency_probe.py` read them from its boot log, when the container can be read (#1850). A host-run QEngine (`CONTAINER=none`) is recognised by `/v1/models`' `owned_by`. `verify-stress.sh` doesn't apply its absolute VRAM-margin check to QEngine, as it doesn't to Strata: QEngine allocates its KV pool (and, on Flash-Next, its expert cache) at load, so free VRAM is set at start and doesn't move with the context (763 → 763 MB across a 120K ladder on the 27B, 3 → 3 MB across 240K on Flash-Next, 2026-10-29). It prints the ladder's drop instead (#1826).

`health.sh` has a QEngine section: slots and context from the boot log, the latest `[chat]` requests, decode rates, MTP + lookup acceptance and, on Flash-Next, the expert cache's hit rate. `bench.sh`'s interconnect block reads QEngine's own transport lines (it links no NCCL): the `[comm] decode collectives` line (which path decode took, chosen by `QE_DECODE_COMM`; both slugs print it from 1.3.5), Flash-Next's `no peer access` line, and both slugs' `[comm] prefill transfers`. The start-up `P2P: peer access between all N GPUs` line doesn't say which path decode took: decode can still go through host memory after peer access opens, so the `[comm] decode collectives` line wins. c3 classifies a `qengine-` container as QEngine, not as llama.cpp from its 8080 port, and matches a rebench REPORT.md's container line to it.

The composes don't publish QEngine's metrics port: the dashboard has no auth and a write endpoint (`POST /api/reset`). `QE_METRICS_PORT=<port>` opts in. The compose passes it to QEngine, which then listens on that port, and `switch.sh` (so `launch.sh` and c3 too) adds an override at launch that publishes it on the host's loopback only, `127.0.0.1:<port>`. Compose can't publish a port conditionally, hence the override (`scripts/lib/qengine_metrics.py`); a compose you run with `docker compose` yourself gets no mapping. Set it for one launch (`QE_METRICS_PORT=9393 bash scripts/switch.sh --force <slug>`) or for every QEngine slug (`bash scripts/settings.sh set QE_METRICS_PORT=9393`); `switch.sh` refuses a value that isn't a port before it stops what is running. Two QEngine slugs running at once need two ports. Unpublished doesn't mean unreachable: inside the container the port is bound to 0.0.0.0, so the host can still reach it on the container's bridge address, as before. From another machine, use an SSH tunnel (`ssh -L 9393:127.0.0.1:9393 <rig>`).

**Claude Code through the gateway.** QEngine serves `/v1/messages` and `/v1/messages/count_tokens` itself, and the gateway forwards Claude Code's requests there untranslated when the running server passes the sync's check ([CODING_AGENTS.md](../CODING_AGENTS.md#claude-code)); `qengine/qwen4-35b-a3b-single` does (2026-12-30).
