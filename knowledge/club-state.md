---
tags: [ai, club3090, discord, llm, gpu]
created: 2026-11-28
updated: 2026-11-29
---

# Club-3090 — Discord Archive & Brief

Guild **club-3090** (id `1502722975206740028`) — community around the `noonghunna/club-3090`
GitHub repo: serving LLMs (Qwen3.8-27B, DeepSeek, GLM, Inkling, Hy4-Flash…) on RTX 3090/4090/5090
multi-GPU rigs. Alexpolo is a member (not owner). Full message history archived in
`/home/alex/dc3090/dc3090.db` (SQLite, 305 msgs, all 6 channels down to channel top as of 2026-11-28).
Daily auto-brief runs from that DB (see [[#Pipeline]] at bottom).

## Key people

| Who | Role |
|---|---|
| **Wasif** (noonghunna) | Main maintainer. Ships engines + "slugs" (model configs) in #announcements. Runs 2→4×3090 (NVLink), procures PCIe risers in Shenzhen/Taipei. Published the vLLM inkling-2-mini dual-fast recipe + concurrency sweep. |
| **unkn0wn** | **QEngine author** (the engine this rig runs). QEngine 1.6.x is a paid "preview" release (subscription; 1.6 dedicated to a member who covered 50% of cost). Next release teased: prefill + decode at the same time. |
| **xtj7** | Owns 2× **CMP 170HX** (8GB HBM datacenter card) for $7k total, now worth ~2× that; planning 4× = 128GB. Wants 80GB CMPs, NAS-dedicated 256GB RAM. |
| **shaxs** | 6×3090 (all VBIOS-flashed, 32GB BAR1 each); building **V100 NVLink box** (2×32GB + 2×16GB V100s, bought 2 more @ $650 each on eBay); watercooling the SXM2 V100s. |
| **paul_p9524** | Currently in Asia (Taipei area) hunting GPUs; did the "Flash-Next on 2×5090" roundup; CMP mod thread follower. |
| **voidwalker** | Runs **QEngine 3×3090** (crash-free a week; XID on GPU2 with 4K image task, fixed by P2P off). Posts QEngine improvement ideas (DFly2 harness adapters, HF models). |
| **Bitcoin** | EPYC box, 2×3090 + NVLink (+22% from NVLink observed), 230W capped. |
| **L2892** | 4×3090, happy with it; researching next project. |
| **Haze** | Quality/bench contributor (QEngine 1.6.2 + Inkling-2-Mini TP2/3/4 on 5080s); planning 8×5080 switch next year. |
| **HenryKrinkle** | Forwarded a below-market card listing (title "8GB", gpcprobe "80gb max", 126 SM, $3,000 via third-party "Dream's Escrow"); the community flagged the listing + the escrow service as suspect — see the Pipeline note. |
| **eddie** | QEngine slow in real OMP work (30 tok/s) vs bench (100-120) — unkn0wn asked him to file an issue. |
| **pahi** | 3×3090+1×4090 on PCIe4 x16 P2P; GPU load imbalance between pairs on strata/maya. |

## Timeline

### Phase 0 — the repo era (May–Oct 2026)
- **May 10** — Alexpolo suggests adding the Discord logo to the repo resources page (Wasif: "oh ty buds"). Earliest archived message.
- **Aug 30–Sep 5** — new members (vnm: 4090+NixOS, beast: 3×3090+4090, Plop38: TRX40 5-GPU mining-frame rig).
- **Sep 11–18** — Qwen3.8-27B **part 4: SGLang lands** (171 tok/s code, stock config); vLLM 0.29.0 / llama b10930; exllamav3 + PrismML ternary engines debut.
- **Sep 24–25** — **ThinkingCap-Qwen3.8-27B** (AutoRound W4A16) + composes across all tiers; dual-fast tiers hold 2×262K concurrent sessions; KV offload to host RAM/disk.
- **Sep 27–29** — CODING_AGENTS.md; **v0.12.0 release** (settings/secrets/caches move out of the checkout to `~/.config/club-3090/`).
- **Oct 2–16** — benchlocal-cli v0.11.0; Strata + Project Maya engines; 21 new slugs across three models; abliterated quants.
- **Oct 28** — **QEngine engine debut** (2 dual-card slugs: qwen38-27b, qwen38-flash-next) + DeepSeek-V4.1-Flash, MiniMax, nanbeige slugs.
- **Nov 3–14** — more QEngine slugs (multi3/multi4); paul_p9524's Flash-Next 2×5090 cost/speed roundup; Qwen beta invite eval; blender-mcp added to containers.
- **Nov 19–20** — **Hy4-Flash** (Tencent) + 16 slugs on Project Maya's maya-hy4 engine.

### Phase 1 — the active wave (Nov 24–28, 2026)

**Nov 24 (Tue)**
- 15:58 #news — hardware thread: CMP 170HX pricing est. $20-35k (xtj7), AMD MI210 64GB HBM floated as alternative (Bitcoin), 4× CMP → GLM 5.3 flash int4 at 35-50 tok/s.
- 19:51 — **SenseNova-Loop-9B** (9B) beats Qwen3.8-27B on GAIA via looping 24 middle layers twice (56 layer-computes/forward).
- 20:43 — **Ternary Bonsai 2.5 27B** released (PrismML): 5.9GB footprint, 9× smaller than FP, agentic coding upgraded.
- 21:01 — club ships **inkling 2 mini** slugs.
- 23:29 — prism slugs updated to Bonsai 2.5.

**Nov 25 (Wed)**
- NVIDIA reportedly cutting consumer GPU supply **20-30%** (wccftech) — 5090 price swings, budget cards near $800.
- 22:35 — **Inkling 2 Mini** story builds: looped architecture (24 layers: 12 run once + 12 run 3× with shared KV cache via new Transformers `last_loop` PR) → half the KV cache; swarm of small Inkling-2-Mini agents beat one DeepSeek V4.1 (67 vs 57 solved, 30% energy per task).
- 22:40 — asm-llm-os viral post (Qwen3-0.6B in a 24KB x86-64 assembly OS).

**Nov 26 (Thu)**
- 14:25 — **Alexpolo** in #news: on asm-llm-os "That is CPU only. Not saying you can't get something like this running on GPUs if you have a few billion tokens to spare. But yeah..." → "I was thinking using a 'AI first' OS to optimize".
- 17:31 — TypeSafe "Jev" identified as Qwen3.5-35B-A3B (modaic.dev).
- 21:34 — Reuters: US chip curbs + distillation crackdown threaten Chinese AI releases (Z.AI behind schedule; Moonshot gaps could double to a year). "5.5 is gonna be 3.33t".
- 21:49-23:00 — Wasif pushes **Inkling 2 Mini on QEngine** ("qengine just rolled out support", "fastest indeed" for parallelism); dual-fast vLLM recipe published; concurrency sweep shared; Wasif reveals he's now **4×3090** (2 new + 2 old, awaiting risers).
- 23:59 — voidwalker: QEngine 3×3090 XID error on GPU2 with 6 sub-agents + 4K images; P2P off fixes it.
- Hardware: Intel pays AMD $1.25B antitrust settlement thread; shaxs flashing VBIOS on 6×3090 overnight; CMP 170HX 80GB mod orders opening (¥/~$1000 per mod, paul_p9524: wait for Jan/Feb, "no soldering").

**Nov 27 (Fri)**
- 08:43 — xtj7 got his 2nd CMP 170HX (128GB HBM once risers arrive); shaxs: 6×3090 VBIOS flash complete (32GB BAR1 each).
- 12:43-15:26 — Inkling wave: **GSQ-RCO looped MoE quant** (26B on 12GB GPU, 99% quality at 3.5 bpw); Luke's Dev Lab "Inkling 2 Mini vs Qwen 3.8 27B coding battle" (head-to-head); Wasif: "same intelligence at better speed than 27b for being an MoE"; **local RSI claim** — Inkling-2-Mini recursively self-improved +20.3pp blind math in 10 min, no teacher; Wasif's key insight: **looping = compute-bound, not memory-bound → big win for multi-3090 rigs**.
- 21:12-22:21 — Wasif↔shaxs plan: shaxs will have 7×3090 (168GB) + 96GB V100 NVLink box; move 27B/Inkling to the V100 box, keep strata flash on the 3090s; Haze benchmarks **QEngine 1.6.2 + Inkling-2-Mini TP2/3/4 on 5080s** (massive prefill); QEngine: 180k context doable on a single 3090 without drafter.
- 22:21 — V100 unlock: tool bypasses driver lock, HBM2 877.5→1053 MHz = **+20% bandwidth (~1.1 TB/s), beats a 3090**, reversible, no VBIOS flash.
- 22:22 — **Tess-4.5-26B-A3B** released (Inkling-2-Mini fine-tune): SWE-Bench Pro v2 Hard 82.4% vs 77.9% base.

**Nov 28 (Sat, today)**
- 01:29 — paul_p9524: **DeepSeek 4.2 spotted in the wild**.
- 02:36-03:07 — eddie: QEngine bench 100-120 tok/s but real OMP work only 30-45 tok/s → unkn0wn asks for a GH issue.
- 03:33 — shaxs accepted $650×2 offer for more 32GB V100s (eBay).
- 03:49 — Unbiased Bob's "Recommended Inkling 2 Mini Setup (I was wrong; it's amazing)" video; Smashy: strata was "hot garbage" for him → maya UD-Q4_K_XL now matches QFN.
- 04:20-04:57 — unkn0wn/L2892/eddie QEngine thread: 1.6.x adoption, next release = **prefill + decode simultaneously**, L2892's PCIe gen3 lane-mixing expert-placement sweep, eddie's slowness issue.
- 05:43 — Cyberia: Inkling doesn't support mixed GPU (Ampere+Blackwell) well in qengine.
- 08:56-10:28 — V100 bandwidth Reddit thread debate: works but ECC-error risk (pages may get disabled permanently).
- 12:44 — voidwalker: HF `AngelSlim/DS-V4.1-Flash-DFly2-B6` + "harness adapters" — potential future QEngine improvements, but no Qwen DFly2 yet and adapters don't target opencode.
- 13:50 — a below-market card listing (title "8GB", gpcprobe "80gb max", 126 SM, $3,000 via "Dream's Escrow") forwarded to off-topic — the community flagged the listing + the escrow service as suspect (below-market rate, specs that don't add up).
- 14:01-14:12 — thread about the escrow server (claims of cheating in speedrun vids, "buy 3 free 2" joke).

## What's most important right now

1. **Inkling 2 Mini is the week's defining event** — 26B looped MoE, ~27B quality at better speed, runs on 12GB cards. **VERIFIED 2026-11-28 (user asked to be kept posted):** this rig is already on QEngine 1.6.2 build 380e3c7 — the exact build Haze benched in issue #2165 (TP2 2×5080: 253/365 tok/s, 92K ctx, soak PASS). Club's QEngine slug is single-card `qengine/inkling-2-mini-single` (1×3090, 124K ctx, 127/167 tok/s @230W, text-only, 🐣 incubating); also available: `vllm/inkling-2-mini-dual-fast` (2×3090, Wasif's recipe), strata-maya UD-Q4_K_XL (Smashy's "on par with QFN" path). Tess-4.5-26B-A3B = Inkling fine-tune (maintainer: SWE-Bench Pro v2 Hard 82.4% vs 77.9% base; club quality bench not yet run). **WATCH active:** nightly planner tracks #2165 results, Tess quality bench, slug status; test plan staged in `dc3090/nightly/plans/2026-11-28.md` (Stage 1 dual-fast is safe; Stage 2 main-swap needs explicit GO, loses vision/structured output). **FIRST FULL CYCLE RUN 2026-11-29 (user-approved daytime rerun 06:33):** `vllm/inkling-2-mini-dual-fast` → STATUS OK — all 4 club legs rc=0, 50-min stability ok, clean auto-revert verified. Numbers (250W caps, draw only ~137W/card): prefill 10k **5020 tok/s** (CV 0.2%), prefill 90k 4024 tok/s, decode @10k depth **168.75 tok/s**, spec-decode (dspark) acceptance 24–34%, VRAM 22.3GB/card. Vs qwen clean decode 186.5 → 9B-class model within ~10% at 10k context with ~5k tok/s prefill. In-cycle bench-vs-real WARN (model-name bug, fixed 7431a2d) → matched-depth inkling bench still open. Data: `gitea: knowledge/benchmarks/2026-11-29-inkling-2-mini-first-cycle.md` + cycle dir `dc3090/inkling/cycle-20261129-0633-859475/`. The 02:00 attempt aborted at smoke — harness bug (max_tokens 32 starved the reasoning stream; fixed 24c64c3), model was fine.
2. **QEngine 1.6.x is this rig's engine** — next release teased: prefill+decode simultaneously. Known open issues: real-work slowness vs bench (eddie reports 3-4x gap on his rig; on OUR rig measured 2026-11-28 it's only 1.41x model-side — his gap is mostly non-model time, see "bench-vs-real measured" below), mixed Ampere/Blackwell not well supported, XID on multi-agent 4K-image workloads (P2P off helps). Watch unkn0wn's GH for the 1.6.x issue tracker.
3. **Qwen3.8-27B (the current main model)** — next-gen delayed: RL on Qwen Max not finished; smaller models expected after that. "Qwen 4 flash" is community speculation. DeepSeek 4.2 already spotted in the wild.
4. **GPU market heating up** — NVIDIA consumer supply cut 20-30%; CMP 170HX doubled in value (2× for $7k → ~$14k now); V100 +20% BW unlock makes 32GB V100s (now ~$650 ea) effectively faster than a 3090 for decode — cheap-VRAM arbitrage window is closing fast.
5. **US chip curbs / distillation crackdown** (Reuters, Nov 26) — Chinese release cadence may slow to yearly; relevant to the supply of the models this club runs.

## Knowledge layer in the git project (weekly)

- Private Gitea mirror `gitea.alw.dk/alex/club-3090` = internal project mirror + `knowledge/` (weekly files, club-state sync, benchmarks). Old pre-rebase master preserved in branch `backup/pre-knowledge-sync-20261128`. Weekly combine: cron `club3090-weekly-knowledge`, Sunday 18:00 CET (snapshot → ff-only sync → write week → ff-only push → verify on .96 bare). First combine: commit e9e0e0e0 (W48).

## What we are working on (this rig / user)

- **Running**: QEngine 1.6.x serving **Qwen3.8-27B** on 2×3090 (litellm gateway :4000, engine :8197, relay.alw.dk → .98).
- **Bench-vs-real measured 2026-11-28 + 2026-11-29** (`~/dc3090/bench/bench_vs_real.py` → `bench/2026-11-28-bench-vs-real.json`, `bench/2026-11-29-bench-vs-real.json`; both in `gitea: knowledge/benchmarks/`): 11-28: clean single-stream decode ≈ **213 tok/s** (3 runs 172–267); realistic 12-turn agentic session (prompt grew to 15k) ≈ **151 tok/s effective**; gap 1.41x. 11-29 (quiet morning, same caps): **186.5 clean / 114.7 agentic**, gap 1.63x — ~12-15% below 11-28, single-day variance, not a regression signal (re-measure before concluding). The 77–89 tok/s in live /api/stats is the 10s production average (big KV, concurrency) — not comparable to clean numbers. Rule of thumb for this rig (two samples): quote **~185–215 clean decode / ~115–150 agentic** depending on day/state. `bench_vs_real.py` now auto-detects the served model via /v1/models (hardcoded slug 404s during a test cycle).
- **Immediate try**: `qengine/inkling-2-mini` slugs (club catalog) — MoE 26B on the same rig; Wasif says it's the 27B replacement at better speed. QEngine 1.6.x supports it (Haze's TP2/3/4 benches on 5080s confirm multi-card).
- **Watch**: QEngine next release (prefill+decode simultaneous); DFly2 harness adapters (voidwalker: no Qwen DFly2 model yet, adapters don't target opencode); 180k-context single-3090 mode (drop drafter).
- **Model watch**: Qwen 3.8 flash-next successor (post-RL-on-Qwen-Max), DeepSeek 4.2 (spotted, unreleased), Inkling 2 Mini family (Tess-4.5 fine-tune already +4.5pp SWE-Bench).
- **Not relevant to us right now**: CMP 170HX mods (no CMPs owned), V100 NVLink builds (would be a future second-box play — 96GB @ ~$1.3k is tempting), Taipei GPU trip (paul_p9524 is the sourcing contact if wanted).

## Related knowledge

- [[2026-11-06 club3090-monthly-contribution-60-second-command-timeout]] — run-time pitfall learned for club3090 jobs (remote probes must not block 60s).
- [[2026-11-11 aipc-98-kernel-soft-lockup-crash-lost-tmp-maintenance-log]] — the .98 host that runs the harvest; /tmp volatile after its kernel lockup.
- Sibling AI-project notes: [[Twoface]], [[James-Assistant]] (DM-export history of the user's AI assistants).
- This note **is** the agent's project knowledge: the club-3090 Discord archive + daily brief + tracker site are "me" — keep it current as the pipeline runs.

## Pipeline (how the daily brief works)

- **Archive**: `dc3090.db` (SQLite: messages(id, channel, ts_ms, author, body)); dumps in `out/`.
- **Harvest** (runs on .98, no tunnel needed): headless Chrome on `Xvfb :99` logged in as alexpolo; per channel: navigate `location.href` → DOM dump via DevTools console (`dump.js` extracts `[data-list-item-id]` innerText) → JSON to `out/<cid>.json`.
- **Ingest** (local): `ingest.py` — snowflake→timestamp (`(id>>22)+1420070400000`), dedupes by snowflake id, upserts.
- **Daily**: `daily.sh` → ssh .98 harvest all 6 channels (10 ticks back) → scp → ingest → print messages newer than last-run watermark (state.json) → delivered as DM. **Cron**: `club3090-daily-brief` (job 583a236f2eff), 07:30 Europe/Copenhagen. The throwaway cloudflared quick tunnel is dead; Xvfb :99 + logged-in Chrome must stay up on .98 (if it dies: restart `Xvfb :99` + Chrome, user re-login needed).
- **Evening digest** (separate from the morning brief, per user 2026-11-28): `evening_digest.py` reads dc3090.db (last 24h) + live QEngine stats (docker exec qengine-qwen38-27b-dual :9393/api/stats + /metrics on .98) and prints a dated digest — project pulse, auto-tagged highlights, best-engine-per-community, our-rig-vs-the-field comparison. **Cron**: `club3090-evening-digest` (job 3ea966db1c0f), 21:00 Europe/Copenhagen. Read-only (does not advance the state.json watermark).
- **Tracker website**: http://192.168.1.96:8792 (nginx static on .96, root `/var/www/club3090`; port 8792 LAN-only by ufw policy). Self-contained single-page app: Feed (searchable/filterable timeline), Highlights (auto-tagged: model/engine/slug/hw/perf/money/news), Stats (bars + 35-day activity sparkline), People (roster). Credibility layer (positive-only, by deliberate policy — we never auto-attach a negative/scam label to a real person's name, public or private): `ROLES` in gen_site.py (derived from the "Key people" table above) adds role chips — gold = expert (Wasif, unkn0wn, Haze, xtj7, shaxs), blue = notable (L2892, Bitcoin, voidwalker, paul_p9524, eddie, pahi) — to Feed, Highlights, Stats top-posters and People; evening_digest.py imports the same map and sorts by credibility (⭐ expert first, ◆ next). Private context only: 11-28 a GPU listing sold via "Dream's escrow" (below-market, specs that don't add up) was shared in off-topic and the community flagged it as scam territory; the seller/escrow is the suspect part, and no single poster is declared a scammer. If such a listing recurs, mention it in the digest in one careful sentence, attributed to community suspicion, about the listing not the person. Generator: `gen_site.py` + `template.html` in `~/dc3090/`, runs + rsyncs to .96 inside daily.sh after ingest. Highlight tagging = keyword scoring in gen_site.py (edit CATS there). Upgrade path (declined by user 2026-11-28 — keep LAN-only, do not re-ask): add CF DNS `c3090.alw.dk → 62.66.145.89` + nginx 80/443 block + LE cert.
- **AI Summary tab** (site, default view): per-channel digests generated by the local model — `summarize.py` sends each channel's full transcript to QEngine (`http://192.168.1.98:8197/v1/chat/completions`, model `qwen3.8-27b`, no key, ~20-30s total) and writes `site/summaries.json` {by_channel: {summary, key_points, themes, ok}}; gen_site.py merges it into data.json (meta.summaries); template.html renders one card per channel (paragraph + bullets + theme chips). Runs as step 2a in daily.sh (best-effort; on LLM failure the site keeps the last good summaries.json). LLM is a thinking model: it burns ~300-500 reasoning tokens, so max_tokens must be ≥2000 or the JSON truncates (finish_reason=length). Prompt policy: factual/specific, no invented claims, suspicious sales mentioned as community-flagged about the listing — never a person-label.
- **Nightly planner** (self-directed, 01:30 Europe/Copenhagen, job `75518d5e4055`): reads the 24h digest + `summaries.json` + live QEngine stats + this note, writes a dated plan (`~/dc3090/nightly/plans/YYYY-MM-DD.md`) with learned takeaways, rig implications, and prioritized improvements. Applies AT MOST ONE small sandboxed change (~/dc3090 files + this note only); rig/model/gateway/fleet changes are PROPOSALS needing user go. Ironclad rollback: `~/dc3090` is a git repo; `nightly/snapshot.sh` (git baseline + raw db copy + live-site tar from .96 + jobs.json + sha256 MANIFEST, keep 7) runs before any change; `nightly/rollback.sh <label>` verifies snapshot integrity FIRST (corrupted snapshot aborts before touching .96), restores git + site tar + jobs.json, then verifies checksums, script syntax, and live data.json hash match → ROLLBACK_OK. Verified by drill 2026-11-28 (corrupt script/db/live site → full restore; corrupted-snapshot path aborted safely).
- **Channels** (guild 1502722975206740028): welcome-and-rules `1502722976020173034`, announcements `…3035`, resources `…3036`, general `…3038`, off-topic `…3040`, news `1524803724269191281`.
- **Caveats**: DOM innerText has residual UI noise (attachment/edited footers); reaction-only messages show empty body; the VNC/Chrome session on .98 must stay alive (re-login needed if it dies).
