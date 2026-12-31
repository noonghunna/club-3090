# Quality testing on club-3090

Operational tests (`verify` / `verify-full` / `verify-stress` / `bench` / `soak-test`) tell you whether a compose **serves** correctly. They don't tell you whether the model **behaves** correctly — whether tool calls land on the right functions, whether instruction-follow constraints hold, whether structured-output stays valid JSON. A compose can pass every operational layer and still ship with degraded behavioral quality from quantization drift, a sampler mismatch, or an engine pin bump.

`scripts/quality-test.sh` closes this gap. It wraps [`benchlocal-cli`](https://github.com/noonghunna/benchlocal-cli) — a CLI port of [BenchLocal](https://github.com/stevibe/BenchLocal) bench packs — and runs verifier-backed scenarios against the running compose endpoint.

## Where it sits in the pipeline

```
verify.sh         — fast smoke (15s,        "does it serve")
verify-full.sh    — functional (1-2min,     "does everything work")
verify-stress.sh  — boundary (5-10min,      "does it survive stress")
bench.sh          — throughput (3-5min,     "what's the TPS")
quality-test.sh   — behavioral (10-90min,   "does it produce useful output")  ← THIS
soak-test.sh      — stability (30-60min,    "does it stay healthy over time")
```

Each layer has a different question. Quality testing is the one that catches "passed every other gate but produces wrong tool calls or violates format constraints."

## The serving test scripts

What each serving test answers, and how they find the model. The summary stays in AGENTS.md → "Tests".

- `verify.sh` — fast smoke (~15s). Confirms the stack is responding; runs after `setup.sh`.
- `verify-full.sh` — functional (~1-2 min). Runs on every compose change.
- `verify-stress.sh` — boundary cases (longctx ladder + tool-prefill OOM, ~5-40 min: the ceiling ladder grows with the context size). Runs on cliff-related changes.
- `bench.sh` — canonical TPS bench (~5-15 min). Run when you change anything that could move TPS (compose flags, Genesis env vars, vLLM pin). It exits 91 when a measured prompt failed, and 90 when the engine restarted during the run; a depth that doesn't fit the served context is skipped, not failed.
- `quality-test.sh` — behavioral quality (`--quick` a few minutes; `--full` ~20 min with reasoning off on a model that fits in VRAM, up to ~3.5 h with reasoning on: measured times in [`docs/QUALITY_TEST.md`](QUALITY_TEST.md) "Modes"). Wraps [`benchlocal-cli`](https://github.com/noonghunna/benchlocal-cli) — runs verifier-backed bench packs (ToolCall-15, InstructFollow-15, StructOutput-15, etc) against the running endpoint. Catches what operational tests miss: a compose can pass verify + stress + bench + soak and still ship with degraded tool-call accuracy or instruction-follow drift from quantization or Genesis env-flips. Run before promoting `Status: ✅ Production` (a pin bump doesn't run it: [`docs/NIGHTLY_BUMP_RUNBOOK.md`](NIGHTLY_BUMP_RUNBOOK.md)). **Run via this wrapper, not raw `benchlocal-cli`** — it auto-detects endpoint/model and, for localhost URLs, sets `BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1` so the sandboxed HermesAgent can reach the host model (direct `benchlocal-cli` skips that → hermes silently scores ~0/20). **Live per-scenario `[N/M]` progress is on by default** (the wrapper forwards `--progress` to benchlocal-cli) so long runs don't go dark; pass `--no-progress` only for CI / log-volume contexts. **Timeout sizing:** benchlocal auto-scales per-scenario timeouts (startup decode-TPS probe × token-budget multiplier, on both arms), deliberately over-budgeting — the fix for the thinking-on spurious-timeout class (benchlocal-cli #54/#59). **Don't hand-set `--timeout-per-case` to "fix" a slow run unless you've confirmed the probe measured wrong.** **Budgets default to the published recipe** (since 2026-10-02): 4,096 completion tokens, 16,384 on thinking packs, 900 s per sandbox model call, 600 s per hermes episode — benchlocal's per-pack ~1,024 tokens cut long answers into `token_limit` rows that read as wrong answers. Each is overridable; `--pack-budgets` restores benchlocal's own. The per-case timeout is deliberately not defaulted, because benchlocal scales it with the token budget. Quality results from before that date used whatever budgets their command named, so check before diffing across it. A planned opt-in tier will size from a soak-derived per-depth TPS curve (#114). Full precedence + flags → [`docs/QUALITY_TEST.md`](QUALITY_TEST.md) "Per-scenario timeouts".
- `soak-test.sh` — stability (30-60 min). Run before shipping config / Genesis / memory-policy changes — catches Cliff 2b.
- `rebench-full.sh` — **the canonical full-eval orchestrator: use this instead of hand-sequencing the scripts above.** verify-full preflight (fail-fast) + the measured steps in the `docs/QUALITY_TEST.md` pipeline order (bench, agentic curve, concurrency, stress, soak, and the 8-pack when asked for), with the recurring manual-run mistakes guarded (wrong cwd, missing `--save-json`, forgotten `MODEL=` override, missing hermes localhost env, wrong port) and `--resume` idempotency so an interrupt doesn't redo the matrix.

**Long-running tests: redirect full output to a log file — NEVER pipe through `tail`/`head`/`grep`.** A pipe buffers until the process exits, so a `--full` quality run piped to `tail -12` is a ~2 h black box: no live `[N/M]` progress, no partial scores, and an interrupt leaves nothing readable (benchlocal also writes its results JSON only at completion — noonghunna/benchlocal-cli#82 tracks scenario-level resume). Do `bash scripts/quality-test.sh --full ... > /path/run.log 2>&1` (or `| tee`) and summarize from the file; `tail -f` the file for live progress. Learned 2026-07-11 on a template A/B.

**Model resolution (all serving tests): they auto-detect — don't hand-pass `MODEL=` out of superstition.** Every serving script resolves the served-model id from the endpoint when `MODEL` is unset: `verify.sh`, `verify-full.sh`, `verify-stress.sh`, `bench.sh` (via `preflight_autodetect_model`), plus `quality-test.sh`, `rebench-full.sh`, `bench-agentic.sh` and `switch.sh`'s ready probe — all through `club_served_model_id` (`scripts/lib/served-model.sh`). It asks **`GET /v1/model` first and trusts only a genuine model card**, because TabbyAPI (exllamav3) answers `/v1/models` with *every folder in its model directory* — a report resolved a folder called `modules` ([#1360](https://github.com/noonghunna/club-3090/issues/1360)); vLLM / llama.cpp / SGLang 404 there and get `data[0].id` exactly as before. `soak-test.sh`, `concurrency-probe.sh`, `spec-sweep.sh` and `compaction-probe.sh` resolve it the same way since 2026-11-03 (they used to read `data[0].id` inline). The endpoint itself is found the same way for every engine, including TabbyAPI's internal port 5000 (`club_engine_port_lines` in `scripts/lib/club-containers.sh`; 5000 and 8080 count only with evidence of an engine — ours by name, or an engine image — since unrelated apps use them too: SearXNG on 8088→8080 used to be picked as the inference container, [#1584](https://github.com/noonghunna/club-3090/issues/1584)). With `URL=` set, the container is the one that publishes that URL here (`club_container_for_url` — soak-test.sh, concurrency-probe.sh, report.sh and spec-sweep.sh ask it too, #1590), and none means `CONTAINER=none` (host-only); with `CONTAINER=` set, the URL is that container's own port. c3's `detect.py` keeps its own picker, but it takes no `URL=` and admits only registry-claimed or engine-named containers, so neither the 8080 nor the remote-URL trap applies to it. `bench.sh` announces it: `[autodetect] served model='…'`. An explicit `MODEL=` **always wins and is never clobbered**. The `qwen3.6-27b` literal in some of them is a last-resort fallback, and since [#1330](https://github.com/noonghunna/club-3090/issues/1330) it is **refused exactly where it would mislead**: when the endpoint is unreachable, or when we autodetected the container ourselves and it reports no model, those four scripts stop with *"could not resolve which model to request, and guessing would be worse"* rather than 404-ing every request against a name the server never heard of. That fallback used to fire on a server that was merely still **loading**, and the result — `rc=8`, 8/8 red — read exactly like the config under test being broken. A user-supplied URL that reports no model still keeps the literal, because llama.cpp ignores the request's model field entirely. `PREFLIGHT_MODEL_WAIT_S` (default 10) bounds a short readiness wait, since mid-boot is the common case. ([Why this was rewritten](INCIDENTS.md#2026-08-04--a-stale-model-claim-in-agentsmd-gave-a-wrong-support-answer-873).)

The pipeline is layered: each script has a different question it answers ("does it serve / work / survive / fast / behave correctly / stay healthy"). Skipping any layer can mask regressions.

## What the packs measure

Five **deterministic** packs (verifier-backed, no LLM-as-judge — these run without Docker):

| Pack | Dimension | Why it matters for club-3090 users |
|---|---|---|
| **ToolCall-15** | Tool selection + argument correctness | IDE-agent traffic (Cline / OpenCode / Cursor) is 100% tool calls. Server-side request rewriting (tool_choice overrides, injected reminder text) causes silent tool-call degradation that operational tests never see|
| **InstructFollow-15** | Constraint-heavy instruction compliance | Catches "ignore the format constraint" drift from cudagraph mode changes or sampling tweaks. |
| **StructOutput-15** | JSON / YAML / markdown structure validity | Bounded-thinking, JSON tool args, FSM-constrained reasoning. |
| **ReasonMath-15** | Numeric reasoning | Code-reasoning correctness; Q4-quant drift surfaces here first. |
| **DataExtract-15** | Field-level extraction accuracy | RAG / document-Q&A workloads. |

Three **sandboxed** packs add execution-backed verification via Docker sandboxes. They're included in `--full` (need Docker; `--no-sandboxed` skips them):

| Pack | Verifier | Why it matters for club-3090 users |
|---|---|---|
| **BugFind-15** | Candidate-fix execution sandbox | Code-repair quality + trap-scenario discipline (no false "found a bug"). |
| **HermesAgent-20** | Multi-tool agent harness (browser / cron / memory / artifact mocks) | Multi-step agentic workflows — chained tool calls, recall, delegation. Closest proxy for IDE-agent stacks. |
| **CLI-40** | Linux command-exec sandbox | Shell/CLI agent tasks (terminal agents like Claude Code / opencode). |

A separate eval-expansion pack, **AiderPolyglot-30** (multi-language code editing across cpp/go/java/js/python/rust), runs *independently* — not bundled into `--quick`/`--medium`/`--full`. Drive it via `benchlocal-cli run --pack aider-polyglot-30 --enable-sandboxed-packs`, or as the `aider` leg of [`rebench-full.sh`](../scripts/rebench-full.sh).

The **reasoning suite** is also separate from `--full`; run it with `--reasoning` when you specifically want code/math/science reasoning signal under thinking-on pack defaults:

| Pack | Verifier | Why it matters for club-3090 users |
|---|---|---|
| **HumanEval+-30** | Code execution sandbox over HumanEval+ functional tests | Small Python coding tasks; catches code-reasoning regressions quickly. |
| **LiveCodeBench-v6-30** | Code execution sandbox over public LCB functional tests | Harder post-2025 coding tasks; exposes budget runaway and algorithmic failures. |
| **GSM-Symbolic-30** | Deterministic `answer_match` exact numeric scoring | Symbolic grade-school math without LLM-as-judge. |
| **GPQA-Diamond** | Deterministic `answer_match` exact letter scoring | Science QA placeholder; gated metadata-only until dataset access is materialized, so it reports `dataset-unavailable` instead of committing restricted data. |

## Modes

| Mode | Packs | Budget | When to run |
|---|---|---|---|
| `--quick` | ToolCall + InstructFollow (2) | ~1-5 min | Per-commit gate; pre-push smoke. The two packs that catch the highest-value regressions for IDE-agent users. No Docker. |
| `--medium` (default) | + StructOutput + DataExtract + ReasonMath (5) | ~4-40 min | Pre-release; new compose authoring. Generates the `Quality:` line for the compose schema. No Docker. |
| `--full` | + BugFind + HermesAgent + CLI (8) | ~20 min to 3.5 h | Cross-rig comparison; quality A/B vs another quant. **The 3 added packs are Docker-sandboxed — needs Docker.** |
| `--reasoning` | HumanEval+ + LiveCodeBench v6 + GSM-Symbolic + GPQA-Diamond metadata (4) | ~30-90+ min | Dedicated reasoning/code suite. Thinking defaults on for all 4 packs; HumanEval+ and LCB need Docker. |

How long a mode takes depends mostly on two things: whether the model reasons, and whether it fits in VRAM. Wall times on the reference rig (2× RTX 3090), with the budgets in force since 2026-10-02:

| Model and engine | Reasoning | `--full` | its first 2 packs (`--quick`) | its first 5 packs (`--medium`) |
|---|---|---|---|---|
| Qwen3.8-27B, vLLM (fits in VRAM) | off | 17–19 min (4 runs) | 0.4 min | 3.5 min |
| Qwen3.8-Flash-Next Swift-1.5, bucko-vllm | on, xhigh | 101–108 min (2 runs) | 3 min | 13 min |
| DeepSeek-V4.1-Flash UD-IQ3_S, Project Maya (CPU offload) | off | 81 min | 2 min | 10 min |
| DeepSeek-V4.1-Flash UD-IQ3_S, Project Maya (CPU offload) | on | 213 min | 5 min | 35 min |

The `--quick` and `--medium` columns are those packs' times inside the `--full` run. A run of its own adds the startup probe. With no thinking flag, each pack uses its own default: InstructFollow, ReasonMath, BugFind and HermesAgent reason, and the other four don't. Most of a `--full` run goes to hermesagent-20 and cli-40: 12 of the 17 minutes on Qwen3.8-27B, and 84 of the 101 on Swift-1.5.

`--full` runs the sandbox packs by default. `--no-sandboxed` drops `--full` back to the 5-pack deterministic scope (no Docker); `--sandboxed-only` runs just the 3 sandbox packs. `--reasoning` is independent of `--full`; use it for the four reasoning packs, with GPQA skipped until gated data is available.

> ⚠️ **`--full` needs the sandbox images built first — "needs Docker" isn't enough.** The 3 sandboxed packs run inside pre-built `benchlocal-sandbox-*` Docker images that are **not auto-pulled**, and the build tooling is **not in the `pip install`** — it lives in a benchlocal-cli *checkout*. Build them once:
> ```bash
> git clone https://github.com/noonghunna/benchlocal-cli
> bash benchlocal-cli/tools/build-sandboxes.sh        # ~30 GB free; the aider image is biggest — `docker system prune` if tight
> ```
> Then `--full` works. Without the images, `quality-test.sh` warns up front and runs the deterministic packs only; for a clean no-Docker run use **`--medium`** (or `--no-sandboxed`). (club-3090 #492 — benchlocal-cli's own mid-run hint pointed at a relative path that's wrong outside a checkout.)

## Install (one-time)

benchlocal-cli needs **Python 3.11 or newer** (benchlocal-cli #200: its StructOutput SO-04 scorer parses TOML with the standard library's `tomllib`, so an older Python would score that scenario differently).

```bash
pip install git+https://github.com/noonghunna/benchlocal-cli.git
```

If your system `python3` is older (Ubuntu 22.04 ships 3.10), `pip` refuses with `requires a different Python`. Install it with uv instead, which brings its own interpreter and puts `benchlocal-cli` on your `PATH` (`~/.local/bin`):

```bash
uv tool install --python 3.12 git+https://github.com/noonghunna/benchlocal-cli.git
uv tool upgrade benchlocal-cli      # later, to update
```

Or for development from a local clone of benchlocal-cli:

```bash
pip install -e /path/to/benchlocal-cli
```

## Run

> **Live progress is on by default.** The wrapper forwards `--progress` to
> benchlocal-cli, so per-scenario `[N/M] <pack> <id> …` lines stream to stderr
> as the run advances. Long modes (`--full` ~30–40 min, `--reasoning`
> similar, `--pack aider-polyglot-30` ~25–30 min) otherwise go dark for the
> whole duration with no signal whether anything is wrong mid-run. Pass
> `--no-progress` (or `PROGRESS=0`) for CI / log-volume-sensitive contexts.

## Pass-through (`--`) and promoted flags

The wrapper names the flags it adds logic to (modes, pack sets, thinking,
sampling, timeout). **Everything else benchlocal-cli supports goes after `--`**
and is forwarded verbatim — appended after the wrapper's own args, so a
pass-through flag can override a wrapper one:

```bash
# any benchlocal-cli run flag the wrapper doesn't name:
bash scripts/quality-test.sh --full --no-thinking -- --model-turn-timeout 900 --timeout-ceiling-s 1200
```

Three of benchlocal's flags are promoted to first-class wrapper flags (help
text + validation), per maintainer decision in [#1023](https://github.com/noonghunna/club-3090/issues/1023)/[#987](https://github.com/noonghunna/club-3090/issues/987):

| Flag | Default | What it does |
|---|---|---|
| `--retry-runaways` | **off (opt-in)** | Also retry `timeout` / `token_limit` runaway failures. benchlocal retries model verdicts 3× but never runaways — each attempt is a full generation. Opt in when slow-rig `timeout` rows (a single sample against a clock, not a model verdict) are polluting the score. |
| `--strict-thinking` | off | Exit code 4 when the thinking-validity check finds a contaminated arm (e.g. the "no-thinking" leg secretly reasoned). CI-friendly; pairs with the canonical two-leg run above. |
| `--report FMT` + `--report-out PATH` | off | Emit benchlocal's paste-ready Results Card v2 report instead of relying on the compact one-liner: `--report md --report-out card.md`. |

The drift is guarded: every flag named for `quality-test.sh` in this doc or
CLAUDE.md must be either forwarded by the wrapper or appear after `--`
(`scripts/tests/test-quality-passthrough.sh`). If you document a new flag in a
wrapper invocation, wire it or route it through `--`.

## ⭐ The canonical two-leg run

> **All four thinking-on packs degrade gracefully with `--no-thinking`** —
> including `hermesagent-20`, contrary to the original #1269 premise (retracted).
> Across 150 full 20-scenario `hermesagent-20` entries in the saved results
> (filtered on per-pack `thinking_enabled`, run-level as fallback):
>
> | | n | median | mean | range | runs at 0/20 |
> |---|--:|--:|--:|--:|--:|
> | thinking OFF | 74 | 11/20 | 10.3 | 0-15 | 4 |
> | thinking ON | 76 | 12/20 | 11.1 | 0-16 | 6 |
>
> Structural zeros occur on **both** arms and slightly more often with thinking
> ON, and paired per model the off arm costs ~1-2 scenarios of 20. So a `0/20`
> on an off-leg is **not** evidence about thinking — treat it as a structural
> failure and find the real cause (the one investigated incident was a
> sandboxed-agent constructor mismatch reported as 20 × `verifier_fail`). The
> structural-zero guard above is deliberately cause-agnostic for that reason.

This is the recipe every announcement quotes and the one to copy if you're producing a number
anyone else will read. Substitute your slug.

⚠️ **Each leg needs its OWN boot, in both directions.** The container persists between runs, so going
*back* to instruct after a thinking run needs a reboot too. Skip it and the "instruct" leg is
silently a second thinking leg — both arms score alike and the A/B reads as a clean null. benchlocal
flags it: per-pack `thinking_validity` in the saved JSON, or `--strict-thinking` for a CI exit code.

```bash
# ---- leg A: thinking (the shipped default since 2026-09-01) ----
bash scripts/switch.sh --force vllm/qwen38-27b-dual-fast
REASONING_EFFORT=low bash scripts/quality-test.sh --full --enable-thinking

# ---- leg B: instruct (one var — the compose derives the card's instruct
#      sampler from it, except presence_penalty; see docs/RUN_EVALS.md) ----
ENABLE_THINKING=false bash scripts/switch.sh --force vllm/qwen38-27b-dual-fast
bash scripts/quality-test.sh --full --no-thinking
```

The completion budgets and sandbox clocks are the wrapper's defaults (4,096 / 16,384 tokens, 900 s
per sandbox model call, 600 s per hermes episode): see *Budgets: set for you* in
[`RUN_EVALS.md`](RUN_EVALS.md). `--pack-budgets` runs benchlocal's own per-pack budgets instead.
On SGLang the instruct leg needs its sampler sent per request: [`RUN_EVALS.md`](RUN_EVALS.md) has the
command.

**`ENABLE_THINKING` now flips BOTH the chat template and the sampler on models with per-mode card
rows (qwen3.8-27b)**: the compose entrypoint picks the matching model-card row (`:=` defaults, so an
explicit `TEMP`/`TOP_P`/`PRESENCE_PENALTY` still wins). The old four-variable ritual is obsolete —
[#1014](https://github.com/noonghunna/club-3090/issues/1014), guarded by
`scripts/tests/test-compose-sampler-profiles.sh`. Single-row models are unaffected: there, setting
the three sampler vars by hand remains the only way to change them.

**Why each flag** — none is decoration; each exists because its absence produced a wrong number:

| Flag | Why |
|---|---|
| *(no sampling flag)* | The server's sampler is the default since 2026-10-09 (#1579): the compose's card-correct sampler, not the packs' fixed one (greedy on the instruct leg, benchlocal's generic temperature 1.0 / top_p 0.95 / top_k 20 thinking sampler on the thinking leg). `--pack-sampling` opts into the latter, the reproducible baseline; the `Quality:` line says which ran (`sampling=server` vs `sampling=pack:…`, see [Sampling & temperature](#sampling--temperature)). |
| `REASONING_EFFORT=` | Env only — forwarded as the per-request OpenAI `reasoning_effort`, on every leg but `--no-thinking` (from 2026-11-09): given an effort, benchlocal's off switch is `reasoning_effort: "none"` with no `enable_thinking: false`, which QEngine's template rendered as `medium`, thinking on, before 1.3.5.5 ([#1966](https://github.com/noonghunna/club-3090/issues/1966)), so the wrapper leaves the off switch to benchlocal's template detection. The qwen3.8 composes default to `low` server-side since #1029; pin it anyway so the run records what it measured. ⚠️ Effort is **not** comparable across runs. ⚠️ Qwen3.8's own rungs are `xhigh`/`medium`/`low` — there is no `high`. On the vLLM and SGLang slugs the vendored template (`qwen38-reasoning-effort-template`) maps `high` → `xhigh`; anything else still raises. Elsewhere `high` **raises**. ⚠️ On SGLang before 2026-09-27 the per-request effort was **ignored** — the server default (the compose's `REASONING_EFFORT`, `low` unless set at launch) rendered instead ([sglang#38104](https://github.com/sgl-project/sglang/issues/38104)); an SGLang run that set `REASONING_EFFORT` only for the runner measured the boot default. |
| `--repeat 3` | Add it for anything you'll quote. Under the server's sampler (the default) both legs are sampled, so single draws aren't quotable. |

⚠️⚠️ **Read the failure modes before reading the score.** `timeout` and `token_limit` are **harness
artifacts**; only `verifier_fail` / `wrong_answer` are the model. A score that looks catastrophic is
usually a budget that was too small. And benchlocal retries **model verdicts** 3× by default but
**does not retry timeouts** — so a `timeout` row is a single sample against a clock.
Opt into runaway retries with **`--retry-runaways`** (default off; each attempt is a
full generation) when the clock, not the model, is the suspect.

### Operational health is a separate pass — don't conflate them

Behavioural quality (above) and operational health split cleanly. Run one of each and you've covered
everything with nothing run twice:

```bash
bash scripts/report.sh --full     # ~48 min: verify + stress + soak + bench + agentic + concurrency, redacted
```

⚠️ **Don't pair `rebench-full.sh` with `report.sh --full`** — rebench re-runs the same operational
gates, so it *replaces* that command rather than complementing it. Pick by goal: `rebench-full
--with-8pack-thinking=both` for one synthesized `REPORT.md` (quant A/B, BENCHMARKS row); the two-pass
split above for the paste-ready cross-rig bundle.

⚠️ **Long runs: redirect to a file, never pipe through `tail`/`head`/`grep`.** A pipe buffers until
the process exits, so a `--full` run piped to `tail` is a ~2 h black box with no live `[N/M]`
progress and nothing readable if you interrupt it. Do
`bash scripts/quality-test.sh --full … > run.log 2>&1` and `tail -f` the file.

---

## Running a full eval — two non-overlapping passes

**Behavioral quality** (the 8-pack) and **operational health** (verify / stress / soak / bench / agentic / concurrency) split cleanly. Run one of each — together they cover everything with nothing run twice:

**One-time setup (quality):** the suite wraps `benchlocal-cli`; three of the eight packs (bugfind-15, cli-40, hermesagent-20) run inside Docker sandboxes that build once:

```bash
pip install git+https://github.com/noonghunna/benchlocal-cli.git   # Python 3.11+; older system python3 → uv tool install --python 3.12 git+…
git clone https://github.com/noonghunna/benchlocal-cli
bash benchlocal-cli/tools/build-sandboxes.sh   # ~30 GB free; `docker system prune` if tight
```

(Without the images the 5 deterministic packs still run; the 3 sandboxed ones skip with a warning.)

1. **Behavioral quality — the 8-pack, both reasoning modes:**
   ```bash
   bash scripts/quality-test.sh --full --no-thinking       # reasoning OFF
   bash scripts/quality-test.sh --full --enable-thinking   # reasoning ON
   ```
   ⚠️ **Match the reasoning mode to the leg — in both directions.** Reasoning-ON leg: boot the compose with reasoning parsing on (`REASONING=on` for llama.cpp composes, `--reasoning-parser` for vLLM) so `<think>` lands in `reasoning_content`, not the graded answer. Reasoning-OFF leg: boot with reasoning parsing off — leaving `REASONING=on` up makes the server force reasoning on every request, so the "no-thinking" leg silently becomes a second thinking leg (both arms score alike and the A/B reads as a clean, legitimate null). benchlocal-cli flags both failure modes automatically: per-pack `thinking_validity` in the saved JSON, and `--strict-thinking` for a CI exit code (a first-class wrapper flag — `quality-test.sh --full --no-thinking --strict-thinking`; any other benchlocal-cli flag the wrapper doesn't name goes after `--`, e.g. `-- --retry-runaways`).
2. **Operational health:** `bash scripts/report.sh --full` (~48 min; redacted, paste-ready bundle — verify + stress + soak + bench + agentic + concurrency).

**Don't pair `rebench-full.sh` with `report.sh --full`** — rebench re-runs the same operational gates (verify/bench/agentic/concurrency/stress/soak), so it *replaces* `report.sh --full` rather than complementing it. Pick by goal: `rebench-full --with-8pack-thinking=both` when you want one synthesized `REPORT.md` (quant A/B, BENCHMARKS row); the two-pass split above when you want the paste-ready cross-rig bundle. Since #805, rebench runs the **agentic curve and the concurrency rungs itself** (steps 1b/1c), so there is nothing left to top up with `report.sh --agentic` — it would just re-measure. The user-facing version is [`docs/RUN_EVALS.md`](RUN_EVALS.md) (per-engine thinking switches, the SGLang instruct-leg trap, why each flag); announcements link it via [`docs/ANNOUNCEMENT_TEMPLATE.md`](ANNOUNCEMENT_TEMPLATE.md) §7 "Run the evals". Keep the three in step when the recipe changes.

---

## Other invocations

```bash
# default --medium against the auto-detected running compose
bash scripts/quality-test.sh

# faster mode (per-commit gate)
bash scripts/quality-test.sh --quick

# full mode (cross-rig comparison)
bash scripts/quality-test.sh --full

# dedicated reasoning suite (thinking-on pack defaults; code packs need Docker)
bash scripts/quality-test.sh --reasoning

# explicit endpoint override
URL=http://localhost:8011 bash scripts/quality-test.sh --quick

# suppress live [N/M] progress for CI / log-volume contexts
bash scripts/quality-test.sh --full --no-progress

# --full includes the 3 Docker-sandboxed packs by default (BugFind/HermesAgent/CLI) — needs Docker
bash scripts/quality-test.sh --full

# skip the sandbox packs (drops --full to the 5-pack deterministic scope, no Docker)
bash scripts/quality-test.sh --full --no-sandboxed

# run ONLY the 3 sandbox packs
bash scripts/quality-test.sh --sandboxed-only

# run individual reasoning packs
bash scripts/quality-test.sh --pack humaneval-plus-30 --enable-thinking --thinking-max-tokens 16384 --timeout-per-case 300
bash scripts/quality-test.sh --pack lcb-v6-30 --enable-thinking --thinking-max-tokens 16384 --timeout-per-case 300
bash scripts/quality-test.sh --pack gsm-symbolic-30
bash scripts/quality-test.sh --pack gpqa-diamond
```

Output:

1. **Markdown table to stdout** — paste-ready for BENCHMARKS quality rows
2. **JSON to `results/quality/quality-<timestamp>.json`** — full per-scenario detail for delta tracking
3. **One-liner suitable for the compose `Quality:` schema field** — paste into compose YAML header

Example output:

```
=== benchlocal-cli --medium  (endpoint: http://localhost:8020, model: qwen3.6-27b) ===

Pack                       | Pass / Total | Score | p50 latency | p95 latency | Status
ToolCall-15 (v1.0.1)       |   14 / 15    |  93%  |     8.2s    |     12.1s   | ✅
InstructFollow-15 (v1.0.0) |   13 / 15    |  87%  |    11.4s    |     17.8s   | ✅
StructOutput-15 (v1.0.0)   |   15 / 15    | 100%  |     6.9s    |      9.2s   | ✅
DataExtract-15 (v1.0.0)    |   12 / 15    |  80%  |     7.3s    |     10.5s   | ✅
ReasonMath-15 (v1.0.0)     |   11 / 15    |  73%  |    14.2s    |     22.6s   | ✅
─────────────────────────|──────────────|───────|─────────────|─────────────|──────
TOTAL                      |   65 / 75    |  87%  |             |             |

Failure breakdown:
- toolcall-15 TC-07: verifier_fail (wrong arg value for "filename": expected report.pdf, got output.pdf)
- instructfollow-15 IF-03: verifier_fail (word count 247, target 250 ±5)
- dataextract-15 DE-05: verifier_fail (7/14 atomic fields correct (50%). product_name: mismatch | product_price_paid: expected number)
- reasonmath-15 RM-09: verifier_fail (expected 42, got 45)

==========================================================================
Quality: line for compose schema field (paste into compose YAML header):
==========================================================================
Quality:   ToolCall-15 14/15 (93%) · InstructFollow-15 13/15 (87%) · StructOutput-15 15/15 (100%) · DataExtract-15 12/15 (80%) · ReasonMath-15 11/15 (73%) (--medium, thinking OFF, sampling=server, validity=valid, packs tc1.0.1·if1.0.0·so1.1.0·de1.2.0·rm1.0.0, 2026-05-09)
```

## Cloud / proxy endpoints

`quality-test.sh` runs the same 8-pack against any **cloud or proxied OpenAI-compatible endpoint** — a managed API (DashScope, OpenRouter, together, DeepInfra), a router, or your own hosted model — for a like-for-like local-vs-cloud comparison (identical prompts, identical verifiers). Cloud support shipped in [#746](https://github.com/noonghunna/club-3090/pull/746); the underlying knobs live in [benchlocal-cli → Running against a cloud / managed endpoint](https://github.com/noonghunna/benchlocal-cli#running-against-a-cloud--managed-endpoint).

Three env vars (or flags) point the wrapper at a remote endpoint:

| Knob | Flag | Purpose |
|---|---|---|
| `URL` | `--endpoint` | The endpoint's OpenAI-compatible base (`https://…/v1`). |
| `API_KEY` | `--api-key` | Bearer token (`Authorization: Bearer <key>`); falls back to `BENCHLOCAL_API_KEY`. |
| `MODEL` | `--model` | The model id the endpoint serves (overrides the local auto-detect default). |

```bash
# thinking-ON arm against a cloud endpoint
URL=https://your-endpoint/v1 API_KEY="$YOUR_KEY" MODEL=your-model-id \
  bash scripts/quality-test.sh --full --enable-thinking --incremental --save-json cloud-on.json
# thinking-OFF arm
URL=https://your-endpoint/v1 API_KEY="$YOUR_KEY" MODEL=your-model-id \
  bash scripts/quality-test.sh --full --no-thinking --incremental --save-json cloud-off.json
```

**Reachability probe is cloud-tolerant.** Proxies (a LiteLLM master key) answer `401` without the key, and some cloud endpoints (DashScope MaaS) serve only `/chat/completions` and `404` on `/v1/models`. The wrapper treats **any** HTTP response as reachable (only `http_code 000` = no connection fails fast), so cloud/proxy references pass the preflight without a `/v1/models` route.

**Match the thinking state explicitly.** Most managed endpoints ignore the vLLM-side `chat_template_kwargs.enable_thinking` field — use the provider's native controls. The `cli-40` / `hermesagent-20` adapters send Qwen-compatible `enable_thinking` + `thinking_budget` automatically; for a thinking-only endpoint the off arm is `enable_thinking=true` clamped to `thinking_budget=1`. DashScope **rejects** `enable_thinking=false`, so its off arm uses that clamp (worked example below). Run **both** arms for a fair comparison and verify the saved request payloads.

**Pacing + spend.** Pass `-- --request-delay <sec>` (env `BENCHLOCAL_REQUEST_DELAY`) to stay under the endpoint's RPM ceiling, and `-- --max-total-tokens <N>` as a cost ceiling (the agentic packs spend the most) — both are benchlocal-cli flags the wrapper reaches via the [`--` pass-through](#pass-through---and-promoted-flags). 429s auto-retry (`--max-transient-retries`, default 3) — see [benchlocal-cli #106](https://github.com/noonghunna/benchlocal-cli/issues/106) for the minute-window backoff caveat.

### Worked example — Qwen3.8-Max-Preview (DashScope)

Our first cloud reference ([Discussion #753](https://github.com/noonghunna/club-3090/discussions/753)): `qwen3.8-max-preview` via a LiteLLM proxy that normalizes auth + thinking controls into two routes — `qwen3.8-max` (thinking-on) and `qwen3.8-max-nothink` (`thinking_budget=1`). Result: **125/150 think-off · 134/150 think-on** (n=1) — see the [cloud references table](../BENCHMARKS.md#cloud-references). Those two routes were the measuring rig's own: a cloud route belongs in your own routes file, `~/.config/club-3090/litellm/config.local.yaml` (see `services/litellm/config.local.yaml.example`), with its key saved by `bash scripts/settings.sh set` — never in the tracked catalog.

```bash
# via this rig's own routes (~/.config/club-3090/litellm/config.local.yaml)
URL=http://localhost:4000 API_KEY="$LITELLM_KEY" MODEL=qwen3.8-max \
  bash scripts/quality-test.sh --full --enable-thinking --save-json qwen38max-on.json
URL=http://localhost:4000 API_KEY="$LITELLM_KEY" MODEL=qwen3.8-max-nothink \
  bash scripts/quality-test.sh --full --no-thinking --save-json qwen38max-off.json
```

## Scenario-level probes (selection, incremental, resume)

Since benchlocal-cli [#84](https://github.com/noonghunna/benchlocal-cli/pull/84)/[#85](https://github.com/noonghunna/benchlocal-cli/pull/85) the wrapper passes through scenario-granular runs:

```bash
# one or more specific scenarios (pack-qualified, repeatable)
bash scripts/quality-test.sh --scenario cli-40/CLI-31 --scenario reasonmath-15/RM-04 --no-thinking

# a curated probe set from a file (newline PACK_ID/SCENARIO_ID, # comments),
# BOTH reasoning modes — same pairing as a full eval:
bash scripts/quality-test.sh --scenarios-file scripts/scenario-sets/tess4-model-floor.txt --no-thinking
# ⚠ ON leg: boot the compose with reasoning parsing on FIRST (REASONING=on for
#   llama.cpp composes, --reasoning-parser for vLLM) so <think> lands in
#   reasoning_content, not the graded answer — then:
bash scripts/quality-test.sh --scenarios-file scripts/scenario-sets/tess4-model-floor.txt \
    --enable-thinking --repeat 3

# journal each scored scenario (fsynced sidecar) so an interrupt is resumable
bash scripts/quality-test.sh --full --no-thinking --incremental

# resume an interrupted (or inspect-then-continue) run — restores the original
# pack-set/selection/thinking/sampling/timeout config; only missing arms run
bash scripts/quality-test.sh --resume results/quality/quality-<ts>.json.partial.jsonl
```

**Probe discipline (the tool enforces most of this):**

- A selection result is **PARTIAL** — the JSON carries top-level `selection` + per-pack `catalog_scenario_count`, human output says `PARTIAL SELECTION`, and history ingestion / `rescore` refuse it without `--allow-partial`. **It is never a `/150` claim** — full 8-pack both modes remains the bar for BENCHMARKS rows, `Quality:` lines, and promotions.
- Thinking-ON probes sample at temp 1.0 by pack contract → single ON probes are draws; pass `--repeat 3` (cheap at scenario granularity) when a number gates a decision.
- `--resume` is mutually exclusive with mode/pack/selection/thinking/sampling/timeout flags — it restores those from the saved run; the wrapper refuses the combination rather than fork the config.

**Curated probe sets** live in `scripts/scenario-sets/` with provenance headers:

| file | what | when to run |
|---|---|---|
| `tess4-model-floor.txt` | 14 fails-everywhere (+2 thinking-only) across 2 rigs / 2 drafters / 2 engine builds — the Tess retrain-target list (#665 intersection) | before/after a Tess fine-tune or retrained drafter head; quantifying a "did the model move" claim. **Measured (Tess dual, b9967, 2026-07-12): OFF ~3.5 min · ON ~11 min single draw** (ON ×3 ≈ 30 min — still ⅓ of one full 8-pack leg) |
| `tess4-engine-window.txt` | CLI-25/31/32 — the b9932→b9967 engine-window flips | first probe on any new engine build/pin arm, before paying for a full 8-pack. **Measured: ~40 s OFF** |

**`scripts/rerun-failed-packs.sh`** now re-runs a prior run's failures as ONE selection run (was: whole-pack loops) — 6 failures over 5 packs = 6 scenarios, with `--incremental` durability and a REPRODUCED/FIXED verdict per original failure. `RERUN_DRY=1` previews the plan.

## Which probe for which question — cheap comparison before a full eval

A full 8-pack (both modes) is ~1–2 h and the bar for any *published* number. But most day-to-day questions — "is this quant better?", "did the retrain move?", "did the engine bump help?" — don't need it. They need the *right* cheap probe, because **the discriminating scenarios depend on what you're comparing**, and a targeted probe runs in minutes.

The principle that makes this work: **same-family checkpoints tie on the deterministic packs and diverge only on specific fragile ones.** So you don't re-measure what won't move — you probe where the difference lives, and only "earn" the full eval when the probe moves.

| You're asking… | Probe | "Better" means | Why it discriminates |
|---|---|---|---|
| Is this a better **quant / recipe** of the *same* model? | **cli-40** (`--pack cli-40`, ~15 min) | higher cli-40 (precision preserved) | Quant differences concentrate in agentic behavior; deterministic packs (TC/IF/SO/DE/RM) tie across recipes, so cli-40 is where 4-bit-vs-8-bit-vs-GGUF actually separates. Proven 2026-07-12 (recipe arms below). |
| Did a **retrain / new fine-tune** of *this model line* crack its known-hard scenarios? | the model's **floor set** (e.g. `scenario-sets/tess4-model-floor.txt`, ~15 min) | more floor scenarios pass (capability added) | The floor is the model's hardest scenarios; quant can't move them (it preserves/degrades, doesn't add capability) — only real *training* does. |
| Did an **engine build / pin bump** help? | the **engine-window set** (e.g. `tess4-engine-window.txt`, ~40 s) | the flip scenarios pass | Isolates the handful of scenarios a build version is known to move; the rest are engine-invariant. |
| Is a **new / different** model worth a full eval at all? | `--medium` (5 deterministic packs, ~15–25 min) | overall lift | A different model has its *own* floor — the Tess floor won't gauge a Qwen. A broad slice is the right first screen. |
| Are last run's failures **real or flaky**? | `scripts/rerun-failed-packs.sh <result.json>` | REPRODUCED vs FIXED | Re-runs only the failed scenarios as one selection. |

**The gate rule (this is the whole method):** a probe is a **cheap positive trigger**, not a verdict. Probe *moves* → run the full 8-pack for the real number. Probe *doesn't* move → you've saved ~2.5 h, *and that's the call for quant/engine comparison* (they either move the fragile pack or they don't). It is the exact rule the recipe arms used: cli-40-OFF ≥ 21 earned a full run; huginnfork's 18 didn't, FP8's 22 did.

**Two rules to not over-apply it:**
- **The floor is model-line-specific and a *one-way* trigger.** A retrain that lifts the *mid-tier* churny scenarios (the ones that pass 1-in-4) can leave the floor flat — so a flat floor is ambiguous, not a "skip." Floor-moved is a strong yes; floor-flat means fall back to `--medium` or the full run, don't conclude "no gain."
- **OFF is the clean discriminator; ON is churny.** Gate on the greedy OFF leg — `--pack-sampling`, deterministic and reproducible. ON legs, and every leg under the default server sampler, are sampled — a single probe is a draw; use `--repeat 3` if the number is load-bearing.

**Free pre-screen where you have it: KLD.** If the checkpoints ship KL-divergence self-reports (many quant exports do), they predict the quant ranking at *zero* GPU cost — 2026-07-12 the reports (fp8 0.013 < NVFP4A16 0.042 < NVFP4-W4A4) called the cli-40 order exactly. Sort by KLD, then cli-40-probe only the top candidate.

**Worked example (2026-07-12 recipe arms).** Comparing four Tess checkpoints (migtissera NVFP4 / huginnfork NVFP4A16 / FP8 / GGUF) the naive way = four full 8-packs ≈ 10 h. Instead: KLD pre-screened the order, a cli-40 probe (~15 min each) ranked all four and gated the full runs, and only the two that cleared the gate got a full 8-pack. Total ≈ 2 h, same conclusion (precision is the lever, FP8 111/117 ties the GGUF-ON) — see `learnings/tess-4-27b.md` 2026-07-12 and [#662](https://github.com/noonghunna/club-3090/discussions/662).

## pass@1 vs pass@N — the churn-harvest ceiling (and why we don't report it)

Every `/150` total in this repo is **pass@1** — one draw per scenario — under the sampler its `sampling=` stamp states. Until 2026-10-09 the default was the pack sampler (think-OFF greedy and deterministic, think-ON a *single draw* at temp 1.0 / top-p 0.95 / top-k 20); since then it is the server's sampler ([#1579](https://github.com/noonghunna/club-3090/issues/1579)), under which both legs are draws. A shared sampler is what makes totals comparable across rigs, engines and dates, so compare only across matching stamps.

**The observation** (from the #665 cross-rig work, 2026-07-12): at temp 1.0, many "failing" scenarios aren't failures — they're **churners** with a per-draw pass probability. Measured examples on Tess-4-27B: scenarios that read as hard-0 on any single run pass 1-in-7 to ~2-in-5 across repeated draws (`tess4-model-floor.txt` Tier 2 documents six of them with evidence). Take the union of passes across enough draws and the effective ceiling rises sharply: a 7-draw window on a single 4090 reached ~139/150-equivalent coverage, and across every stack we've measured only **10 scenarios sit at p≈0** (Tier 1). The gap between a model's pass@1 total (~116–118) and its churn-harvest ceiling (~139) is ~20 points of *probability*, not capability.

**Two consequences, deliberately kept apart:**

### 1. As a serving technique, harvesting is legitimate — and now cheap to size

If the **caller owns a verifier** — tests pass, JSON validates against a schema, an archive hash matches, a migration applies cleanly — then verifier-guided best-of-N (rejection sampling) converts probability gaps into successes at predictable cost:

| per-draw p | N for ≥90% | N for ≥99% |
|---:|---:|---:|
| 0.15 | 15 | 29 |
| 0.30 | 7 | 13 |
| 0.40 | 5 | 10 |

(`P = 1 − (1−p)^N`; cost ≈ N× tokens plus the verifier, and draws parallelize — see the concurrency numbers in FAQ.) Agent harnesses already do a degenerate version of this via retry-on-error; doing it *deliberately*, with the validator run before accepting, is strictly better. Measuring a scenario's p is now a minutes-scale task: `--scenarios-file <set> --repeat N` returns per-scenario pass rates directly.

**When it applies:** only where verification is cheaper than generation and mechanical (schema/tests/hashes). It does nothing for open-ended prose, and nothing for Tier-1 capability gaps — no N rescues p≈0.

**What it is not (yet):** a stack feature. It's a client-side pattern; if it graduates, it would be a retry-with-validator wrapper in front of the endpoint, never an engine or compose change. Structured-output constrained decoding remains the first choice where the check is expressible as a grammar — best-of-N is the fallback for checks that only a verifier can run.

### 2. As a benchmark number, harvesting is laundering — and the tooling refuses it

pass@N and pass@1 are different metrics, and mixing them inflates a model's number with the *verifier's* work. This is why the guardrails are shaped the way they are:

- Selection results are labeled `PARTIAL SELECTION` and refuse history/`rescore` ingestion without `--allow-partial`.
- `--repeat N` aggregates at ≥50% per scenario — a *majority* vote, not a best-of harvest.
- The sampler is recorded per run (`sampling=` stamp; `sampling_source` / `sampling_overrides` in the JSON), so totals under different samplers are never pooled unnoticed.

**Reporting rules:** BENCHMARKS `/150` columns are pass@1 under the stated sampler, always (`sampling=server` since 2026-10-09; the pack sampler before). If you publish a harvested number, label it `pass@k` with k and the verifier stated (e.g. "pass@7, pack verifiers as oracle") — and never in the same column as pass@1 totals. Scenario-level claims ("X now passes") follow the same discipline: a churner observed once is `1/N draws`, not "passes".

*Credit: the ceiling observation and the "probability lifted vs capability trained in" framing come from @seanyourhighness's 7-draw b9967 window in #665.*

## Diagnosing failures

Failure reasons are surfaced in three places, cheapest first:

| Need | Where |
|---|---|
| Why a scenario failed (reason + detail), run just finished | The **`Failure breakdown:`** block at the end of every run — `pack scenario: failure_mode (detail)`, full detail string. No extra command. |
| Same, but the run scrolled away / an older run | `results/quality/quality-<ts>.json` (raw), or `benchlocal-cli inspect <json> --failed` |
| The full prompt / response / verifier trace behind a failure | `benchlocal-cli inspect <json> --scenario <ID> --full` |
| Filter by failure type · compare two runs · per-scenario tokens + latency | `benchlocal-cli inspect <json> --mode timeout` · `--diff prev.json` |

`failure_mode` is one of: `verifier_fail` (answer wrong / below threshold) · `timeout` · `agent_runner_timeout` / `agent_runner_crashed` (sandboxed agentic packs) · `server_error` / `http_error` / `model_endpoint_unreachable` (serving problem, not a quality signal) · `result_json_malformed` · `wrong_answer` · `verifier_not_implemented` (stub, excluded from scoring).

The breakdown is **terminal-only** — `quality-test.sh` does not tee it to a log file, but the same data persists in the saved JSON.

### A whole pack at `0 / N` — the structural-zero guard (#1270)

A pack that scores `0 / N` is almost never a model score: it is the harness, the
config or the endpoint. But the TOTAL counts those N as model failures, and the
result is plausible enough to publish — @paulp83's #1253 leg A read **102/150
(68%)** where the valid subset was **102/130 (78%)**, ten points of apparent
instruct deficit from one zeroed pack.

`quality-test.sh` therefore checks the **outcome** after every run, whatever
caused it, and refuses to leave the bare TOTAL standing:

```
⚠️  STRUCTURAL-ZERO GUARD (#1270) — a pack scored 0/N, so the bare TOTAL
    printed above is NOT citable.
  hermesagent-20 scored 0/20 (p50 2.40s, status=ok) — excluded from the TOTAL …
  TOTAL (valid subset)  102 / 130 (78%)
  TOTAL (all packs)     102 / 150 (68%)   <- do not cite
```

- **The `0/N` is the trigger.** Latency is printed as corroboration only: a p50
  far below that pack's own healthy figure means it failed *fast* (returned
  without attempting) rather than *hard*. It never gates the warning.
- **Not the same as `verifier_fail`.** An individual `verifier_fail` row is the
  MODEL being wrong, not the grader — those keep counting toward both figures.
  Only a whole pack scoring zero trips the guard.
- A pack with `total == 0` (sandbox unavailable, stubbed metadata gate) never
  ran. That is a skip, not a zero, and does not trip the guard.
- The run's **exit code is unchanged** — a genuine 0/N is possible, so the guard
  reports rather than fails. What it does refuse is *publication*: the per-rig
  quality record (whose 8pk field is a bare TOTAL) is not written for that run.
- Causes seen so far: endpoint not reachable from the sandbox container (#960,
  also caught by a preflight); a sandboxed pack whose agent harness failed to
  initialise — returns in ~1.5s and reports every scenario as `verifier_fail`,
  with `agent_exit_code=1` / `tool_events=0` in the trace; Docker dying mid-run;
  sandbox image build or pull failure; sandbox OOM; pack version mismatch.
- The guard lists candidates and does **not** guess. In particular it is not
  thinking-aware: forced thinking-off was proposed as a cause in #1269 and the
  saved results refute it (zeros appear on both thinking arms — see the two-leg
  section), so pointing triage at thinking would send it the wrong way.
- A whole pack of `verifier_fail` rows is the one case where that failure mode
  is **not** a model verdict — a sandboxed agent that dies in its constructor
  reports exactly that shape.

## Per-scenario timeouts

`quality-test.sh` forwards to `benchlocal-cli`, which sizes each scenario's timeout automatically — you rarely need to set one. Precedence (highest wins):

1. **Manual** — `--timeout-per-case N` (or `TIMEOUT_PER_CASE=N`): used verbatim.
2. **Auto-scaling (default)** — the budget scales by the endpoint's measured decode speed and by the completion-token budget on both arms (`--max-tokens`, 4,096 by default; `--thinking-max-tokens`, 16,384, on thinking packs). This is why the wrapper defaults the token budgets but not `--timeout-per-case`: a fixed per-case value switches the scaling off. A one-shot startup probe measures the rig's decode TPS (and fails fast if the endpoint is unreachable, rather than hanging). The scaling deliberately **over-budgets** — a timeout is a safety ceiling, not a target — which is what keeps thinking-on packs from spuriously timing out. Exact formula + tuning flags (`--measured-tps` / `--reference-tps` / `--retry-on-timeout` — reach them through the [`--` pass-through](#pass-through---and-promoted-flags)): [benchlocal-cli README → Per-case timeouts](https://github.com/noonghunna/benchlocal-cli#per-case-timeouts).
3. **Static default** — the pack's built-in `default_max_seconds`.

**Don't hand-set `--timeout-per-case` to "fix" a slow run** unless you've confirmed the auto-probe measured wrong — the over-budget is intentional.

> **Planned (not yet built):** an *opt-in* tier that sizes timeouts from a **soak-derived per-context-depth TPS curve** — a real "how fast at depth X" measurement for your exact rig/config, captured into the runtime measurement-record — instead of the single empty-context startup probe. It would be strictly opt-in and fall back to the auto-probe/default when no curve exists; measured data is never required. Tracked at [#114](https://github.com/noonghunna/club-3090/pull/114).

## Sampling & temperature

**The default is the server's sampler** (since 2026-10-09, [#1579](https://github.com/noonghunna/club-3090/issues/1579)). A quality number measures the model *as it is served*: requests carry no sampling params, so the server applies the compose's model-card sampler (vLLM `--override-generation-config`, SGLang's generation config, llama.cpp `--temp` / `--top-p` / …), and the values are recorded with the results. The composes ship those model-recommended defaults (Qwen3.6 `0.6`, Qwopus3.6 `0.8`, Gemma `1.0`; set via `TEMP` / `TEMPERATURE` / `TOP_P` / `TOP_K` / `MIN_P` / `REPEAT_PENALTY`), so "serve at the recommended sampler" and "evaluate at it" stay in sync from one source. ⚠️ vLLM and SGLang cannot apply a compose's `presence_penalty` server-side (both chat endpoints hard-default it to 0) — [`RUN_EVALS.md`](RUN_EVALS.md) has the per-request workaround.

**The reproducible baseline is `--pack-sampling`** (`SAMPLING_FROM_SERVER=0`; `rebench-full.sh` takes the env var) — each pack's own fixed sampler, the same for every model:

- **thinking OFF:** every pack's `sampling_defaults` is **temperature 0 / top_p 1** (greedy) — deterministic, so two runs of the same artifact give the same answers.
- **thinking ON:** benchlocal's thinking sampler, **temperature 1.0 / top_p 0.95 / top_k 20 / min_p 0** (benchlocal-cli `DEFAULT_THINKING_SAMPLER`), unless a pack pins its own — `hermesagent-20` stays at temperature 0.

Use it where reproducibility is the point: regression gates (`quality-baseline.sh` uses it, and benchlocal refuses `--exit-on-regression` under server sampling, since sampled runs are not deterministic) and apples-to-apples ranking of different models under one sampler. It is nobody's model card, though — for Qwen3.8, whose cards prescribe a non-greedy instruct sampler, its thinking-OFF leg is off-card.

| You pass | Sampler (`Quality:` stamp) |
|---|---|
| nothing | the server's (`sampling=server`) |
| `--pack-sampling` / `SAMPLING_FROM_SERVER=0` | the packs' fixed one (`sampling=pack:greedy` / `pack:thinking` / `pack`) |
| `-- --temperature N` (+ `--top-p` / `--top-k` / `--min-p` / `--repeat-penalty`) | your values (`sampling=explicit …`) — server sampling is switched off for you, since benchlocal refuses explicit values alongside it |
| `--resume` | the resumed run's (benchlocal restores it; an explicit sampling flag with `--resume` is refused) |
| `-- --retry-failed` | its baseline run's |
| `-- --exit-on-regression` | the packs' fixed one — a regression gate needs reproducible runs, and benchlocal refuses it on server sampling |

```bash
# the default: the served sampler
bash scripts/quality-test.sh --full
bash scripts/rebench-full.sh --with-8pack-thinking=both

# the reproducible baseline
bash scripts/quality-test.sh --full --pack-sampling
SAMPLING_FROM_SERVER=0 bash scripts/rebench-full.sh --with-8pack-thinking=both

# or an explicit sampler, via benchlocal-cli directly.
# NB: invoking benchlocal-cli directly BYPASSES the wrapper's localhost guard. With a
# localhost endpoint + a sandboxed *agentic* pack (HermesAgent-20 runs the agent INSIDE
# the sandbox), you must set BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 yourself — otherwise the
# in-sandbox agent can't reach the host model and hermes silently scores ~0/20.
# quality-test.sh sets this automatically for localhost URLs (see Limitations).
BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1 \
  benchlocal-cli run --full --endpoint http://localhost:8020 --model <name> --temperature 0.8
# …or keep the wrapper (and its guard) and pass the flags through:
bash scripts/quality-test.sh --full -- --temperature 0.8 --top-p 0.95
```

⚠️ **Before 2026-10-09 the default was the pack sampler**, so a plain `quality-test.sh` / `rebench-full.sh` run from before then is `sampling=pack:…` and one from after is `sampling=server`. Compare totals only across matching stamps.

### Which sampler a `Quality:` line was measured with ([#1579](https://github.com/noonghunna/club-3090/issues/1579))

Every `Quality:` line carries a `sampling=` stamp. Before #1579 only `sampling=server` was stamped, so a run with explicit `--temperature`/`--top-p` overrides printed the same line as a canonical one. The stamp follows the precedence benchlocal applies to each request:

| Stamp | Meaning |
|---|---|
| `sampling=server` | The default (or `--sampling-from-server`): no sampler sent; the server's defaults apply. The values are on the Results Card when they could be read (llama.cpp `/props`, or the vLLM / SGLang boot log of the container serving `URL`). |
| `sampling=explicit temperature=0.7/top_p=0.8/…` | `--temperature` / `--top-p` / `--top-k` / `--min-p` / `--repeat-penalty` overrides. They win on both thinking legs. |
| `sampling=pack+extra-body …` | The pack contract plus sampler keys from `--extra-body`. On a thinking leg, the thinking sampler still overrides temperature / top_p / top_k / min_p. |
| `sampling=pack+thinking-sampler …` | The pack contract with `--thinking-sampler` replacing the thinking sampler. |
| `sampling=pack:greedy` | `--pack-sampling`, thinking OFF (greedy). |
| `sampling=pack:thinking` | `--pack-sampling`, thinking ON (the thinking sampler above; `hermesagent-20` greedy). |
| `sampling=pack` | `--pack-sampling`, pack-default thinking (mixed legs). |
| *(no stamp)* | A results JSON from before 2026-05-24, when benchlocal didn't record its sampler yet. |

- `max_tokens` is a length budget, not a sampler. The wrapper's default 4,096 rides in `sampling_overrides` on every run, and it never turns a run into `explicit`.
- **Both "both legs" entry points use the server's sampler** — `quality-test.sh --both-modes` and `rebench-full.sh --with-8pack-thinking=both` — since 2026-10-09 (until then rebench ran the pack sampler unless `SAMPLING_FROM_SERVER=1`). `--pack-sampling` / `SAMPLING_FROM_SERVER=0` move either to the reproducible baseline. ⚠️ Both run their two legs against **one boot**, so each leg gets the sampler the compose booted with. Where that follows the thinking switch (Qwen3.8: `ENABLE_THINKING` picks the card's row at boot), run each leg on its own boot, as [the two-leg run](#-the-canonical-two-leg-run) does; rebench warns when `=both` meets server sampling.
- **`URL=` another machine.** The server's sampling defaults and the rig are read only from a container that publishes `URL` on this host through an engine port. When none does, `CONTAINER=none` (host-only), with a notice — since [#1584](https://github.com/noonghunna/club-3090/issues/1584) for every script that uses the shared endpoint autodetect (verify, bench, health, rebench-full, quality-test, power-cap-sweep) and for soak-test.sh; for this wrapper since #1579. Before that, a remote run could carry the local container's defaults and `tp` as its own. Set `CONTAINER=<name>` when the URL is served by a container the check can't see (e.g. through a proxy): an explicit `CONTAINER=` is trusted.

### Reasoning-on evals

Serving with a model's reasoning flag enabled is necessary but not sufficient: the request also has to send `chat_template_kwargs.enable_thinking=true`. `benchlocal-cli` honors each pack's `default_thinking` metadata, so the dedicated `--reasoning` suite defaults thinking on for all four packs while many format/extraction packs stay answer-only. Use `--enable-thinking` only when you want to force thinking on for every pack in a broader mode such as `--full`:

```bash
# dedicated reasoning suite; default thinking is on for these packs
bash scripts/quality-test.sh --reasoning --thinking-max-tokens 16384

# force thinking on for every full-suite pack
bash scripts/quality-test.sh --full --enable-thinking --thinking-max-tokens 16384

# full rebench incl. the 8-pack in both reasoning modes (off + on — the promotion gate).
# The 8-pack thinking is driven by --with-8pack-thinking (=off forces --no-thinking,
# =on forces --enable-thinking), NOT ENABLE_THINKING (which now only affects bench.sh). #338
THINKING_MAX_TOKENS=16384 bash scripts/rebench-full.sh --with-8pack-thinking=both

# TPS bench only
ENABLE_THINKING=1 bash scripts/bench.sh
```

If `/props` or the running container suggests reasoning is enabled but the wrapper is not forcing thinking on globally, `quality-test.sh` / `bench.sh` print a warning; pack defaults still apply, and `--enable-thinking` forces every pack on. `--thinking-max-tokens` now passes through independently and only affects packs whose thinking gate resolves on. The default is 16K; hard LiveCodeBench items may still exhaust that budget, so compare with `benchlocal-cli run --reasoning --no-thinking` when diagnosing budget runaway.

#### Bounding runaway reasoning — `--thinking-budget N` (opt-in, [#1383](https://github.com/noonghunna/club-3090/issues/1383))

A thinking model can reason until the per-case wall clock: on a MiMo-V2.6-9B thinking-on 8-pack, 2 of the
first 7 scenarios hit the 900 s cap and scored `timeout fail` — a harness artifact that lands in the score as
a capability miss. `--thinking-budget N` bounds the *reasoning* at N tokens in whatever spelling the serving
engine uses, and **verifies the budget can take effect before running**. It is opt-in and never a default:
every published BENCHMARKS row was measured unbounded, and a default would silently break comparability with
all of them.

| engine | server prerequisite (boot) | what the wrapper sends | how it verifies |
|---|---|---|---|
| llama.cpp | `--reasoning-budget N` — the shipped composes read `REASONING_BUDGET=N` | nothing (server-wide) | `docker inspect` of the serving container, resolving the flag's **value** through the container env. The composes always emit `--reasoning-budget "${REASONING_BUDGET:--1}"`, so a *present* flag with the env unset boots **unbounded (-1)** — presence proves nothing, the value must be exactly N. |
| vLLM v0.31.0 | `--reasoning-parser <name>` | `thinking_token_budget: N` (via benchlocal's `--extra-body`) | the container command carries a parser — or, for an image that starts vLLM through its own launcher (bucko's `qwen38-serve`), vLLM's boot log reports one in `non-default args`. Without one vLLM rejects the field per request (`VLLMValidationError`), so every scenario would 400 |
| SGLang v0.5.22 | `--enable-strict-thinking` + `--reasoning-parser <name>` | `custom_params: {"thinking_budget": N}` — nothing else | `/server_info` (the resolved server args) first, container command second. **Without strict thinking SGLang ignores the field silently** (no error), so off = refused. A parser that blocks no tokens while thinking (anything outside `THINKING_BUDGET_SGLANG_FILTER_PARSERS` in `scripts/lib/thinking-budget.sh` — qwen3 / qwen3-thinking / glm45 / … are in it) also needs `SGLANG_MAX_THINK_TOKENS >= 0` at boot, seen in the container env or the compose's `[effort-budget] v1` boot line |

SGLang used to get a `custom_logit_processor` (its `Qwen3ThinkingBudgetLogitProcessor`). That route is gone: the class
hard-codes Qwen3's think ids 151667/151668 while Qwen3.5/3.6/3.8 use 248068/248069, so it was silently inert on
those models, and the processor path is bypassed under NEXTN/EAGLE-v2 spec decode (sglang#26330). Strict thinking
takes the think-end ids from the reasoning parser through the tokenizer, so they are right for every model.

Refusals are loud and carry the fix — a budget that is accepted and ignored is worse than none, because
success is then indistinguishable from failure. Positive evidence that the budget would *not* take effect is
never bypassed. When there is **no** evidence at all (no container, no readback) the wrapper refuses too;
`THINKING_BUDGET_UNVERIFIED=1` runs anyway and labels the run unverified.

Two things the flag does that a bare engine flag does not:

1. **The matched client cap.** A reasoning cap alone *relocates* the overrun: with `--reasoning-budget 8192`
   and no total cap, one request still reached 13,238 tokens — reasoning stopped at 8192 and the model
   rambled on in content. The wrapper derives `--thinking-max-tokens` = N + `THINKING_BUDGET_HEADROOM`
   (default 4096) unless you set one *above* N; a cap at or below N is refused (no answer headroom). Note
   that `--thinking-max-tokens` overrides `--max-tokens` on thinking-enabled packs, so `--max-tokens` alone
   never caps them.
2. **Per pack class.** `hermesagent-20` and `aider-polyglot-30` make their model calls from an agent *inside*
   the sandbox. A server-wide budget (llama.cpp) governs those calls for free; a per-request budget (vLLM /
   SGLang) never crosses the sandbox protocol, so those packs would run unbounded while every other pack was
   bounded. On vLLM / SGLang a selection that includes them is refused — drop them (`--no-sandboxed`, or
   `--pack <id>` per pack) or serve on llama.cpp.

```bash
# llama.cpp: the budget is a BOOT flag — set it, reboot, then run
REASONING_BUDGET=8192 bash scripts/switch.sh --force <slug>
bash scripts/quality-test.sh --full --enable-thinking --thinking-budget 8192
#   → verifies the container resolves --reasoning-budget 8192, caps at 12288 total,
#     hermesagent-20 governed by the boot flag

# vLLM: per-request — needs --reasoning-parser at boot; the in-sandbox agentic packs must be out
bash scripts/quality-test.sh --full --no-sandboxed --enable-thinking --thinking-budget 8192
```

#### Server-side budgets by effort — read back, not sent

A vLLM / SGLang compose wired for it (the qwen3.8 and ThinkingCap composes, from their effort-budget PRs) caps
reasoning **server-side**, with a budget chosen by the request's effort (`scripts/lib/effort_budget.py`;
`THINKING_BUDGETS=off` turns it off). It applies to every request the server serves — the in-sandbox agentic
packs' own calls included — and the wrapper sends nothing for it. The wrapper reads it back instead, from the
serving container's boot log (`docker logs`, the last `[effort-budget] v1` line, since the log spans restarts),
for the run's `REASONING_EFFORT` or the server's default effort.

A **llama.cpp** server has no budget by effort: `--reasoning-budget N` is one value for every request that sets
none (the qwen3.8 llama.cpp composes default to 32768; a request's own `reasoning_budget_tokens` overrides it on
current builds, but the wrapper sends none). The wrapper reads that value from the container's `docker inspect`,
resolving `${REASONING_BUDGET:-…}` the way the shell does — the same evidence `--thinking-budget` verifies against.
`-1` or no flag is unrestricted and reads as `off`. No effort is stamped, since the budget does not depend on it:

| Readback | Thinking cap (`--thinking-max-tokens`) | Recorded |
|---|---|---|
| budget N | default 16384 raised to N + `THINKING_BUDGET_HEADROOM` (4096) when that is larger, so the answer after the server's forced close is not cut off | `budget=server N (effort E)` on the Quality: line (`budget=server N` on llama.cpp); benchlocal `--server-thinking-budget N` when the installed benchlocal-cli has it |
| `off` (incl. llama.cpp `-1` / no flag) | unchanged | `budget=server off` |
| unknown (no line, no container) | unchanged | nothing — the line is unchanged |

Never applied on a `--no-thinking` leg or `--resume` (benchlocal restores the original record). Never overrides a
choice: `--thinking-max-tokens` / `THINKING_MAX_TOKENS` and `--pack-budgets` keep their caps (the budget is still
recorded), and `--thinking-budget N` wins outright — its per-request budget overrides the server's, so the server's
is not recorded.

Reading a bounded run: a capped scenario still fails — as `token_limit` rather than `timeout` — so the budget
bounds cost and makes wall-time estimable; it does not rescue a score. The latency distribution under a budget
is bimodal (either well under the cap or pinned exactly at it), which is itself a diagnostic that the
unbounded run destroys. Reporting `token_limit` / `timeout` apart from `verifier_fail` is
noonghunna/benchlocal-cli#148.

**Why it matters:** a reasoning / exploratory fine-tune (e.g. Qwopus3.6, whose author recommends temp 0.75–1) is *under-represented* at temp 0 or with thinking disabled — greedy, thinking-off decoding collapses the path-exploration the fine-tune was trained for. But high temp and reasoning also *hurt* deterministic packs (DataExtract / StructOutput want exact, repeatable output), so read **per-pack deltas**, not just the total — and keep the reproducible baseline (`--pack-sampling`: temp-0 thinking-off) as the bar for any apples-to-apples ranking of different models.

## Compose `Quality:` schema field

Each compose's `Profile` header (per [`AGENTS.md`](../AGENTS.md)) can carry an optional `Quality:` line:

```yaml
# Profile (at-a-glance):
#   Model:     Qwen3.6-27B (Lorbus AutoRound INT4 + BF16 mtp.fc preserved)
#   Topology:  Dual 3090 PCIe (TP=2, no NVLink)
#   ...
#   Status:    ✅ Production
#   Quality:   ToolCall-15 14/15 (93%) · InstructFollow-15 13/15 (87%) · StructOutput-15 15/15 (100%) · DataExtract-15 12/15 (80%) (--medium, thinking OFF, sampling=server, validity=valid, packs tc1.0.1·if1.0.0·so1.1.0·de1.2.0·rm1.0.0, 2026-05-09)
#   Best for:  General-purpose dual-card vision + tools + long-ctx default ⭐
```

The line documents what the compose was tested on — **against which pack versions** (#981). The same model responses score 4/15 or 9/15 on DataExtract depending only on the pack version, so a number without version provenance is untraceable. quality-test.sh generates the line from the results JSON at end of run: paste it VERBATIM. Each stamp appears only when the JSON carries it:

| Stamp | Meaning |
|---|---|
| `thinking OFF / ON` | reasoning gate forced off/on for every pack (absent = pack defaults) |
| `sampling=…` | which sampler produced the scores — `server` (the default since #1579), `pack:greedy` / `pack:thinking` / `pack` (`--pack-sampling`), `explicit …`; see [Sampling & temperature](#sampling--temperature) |
| `budget=server N (effort E)` / `budget=server N` / `budget=server off` | the server-side reasoning budget in effect for the run's effort, read from the compose's boot log (llama.cpp: its `--reasoning-budget`, the same for every effort); absent when unknown or on a thinking-off leg — see [Server-side budgets by effort](#server-side-budgets-by-effort--read-back-not-sent) |
| `tp=N` | tensor-parallel size the scores were measured at (#1396) — from the engine's own startup dump; absent on llama.cpp and on results that predate it |
| `validity=valid / CONTAMINATED` | [benchlocal-cli#126](https://github.com/noonghunna/benchlocal-cli/issues/126) thinking-validity check: CONTAMINATED means a requested arm did not reason as asked — do not trust that leg. `valid except <pack> (its agent reasoned: N tokens in k/n scenarios)` is a thinking-off leg where a pack whose agent calls the model from inside its sandbox (hermesagent-20) reported reasoning tokens (benchlocal-cli's `agent-reasoning`, a warning): the other packs are clean, and that pack's score is partly a thinking score (#2011) |
| `packs tc1.0.1·if1.0.0·…` | exact per-pack versions, compact ids (`tc`=toolcall-15, `if`=instructfollow-15, `so`=structoutput-15, `de`=dataextract-15, `rm`=reasonmath-15, `bf`=bugfind-15, `hm`=hermesagent-20, `cli`=cli-40) |

**The rig and the sampling in effect are recorded with the results (#1396).** When the wrapper can see the serving container, `scripts/lib/run_context.py` reads what the engine *applied* — not the flags we passed it — and passes it to benchlocal-cli itself, as run metadata (plus the server's sampling defaults under server sampling, the default). The results JSON gains `run_meta` + `server_defaults_source`, and the summary header and Results Card gain a `Rig:` line (engine, TP/PP, quant, KV, spec, max ctx, GPUs × model, power cap, PCIe, NVLink) and a `Sampling:` line. It reads the engine's post-processing log lines deliberately: vLLM silently drops `presence_penalty` from its generation-config override, and SGLang's preferred-sampling-params boot flag is inert on `/v1/chat/completions` (sglang#39096) — reporting either flag would record sampling that never ran. llama.cpp is untouched (benchlocal-cli reads `GET /props`). Needs a benchlocal-cli that accepts run metadata; an older one gets a one-line upgrade warning and the run proceeds unchanged.

Never hand-write a `packs v1.0.x` wildcard — the eight packs span six distinct versions. For richer provenance (per-pack latency p50/p95, variance under `--repeat`, benchlocal-cli version), pass `--report md --report-out card.md` and link the generated Results Card v2 next to the Quality line.

**Supported two-leg workflow (#983):** run thinking OFF and ON with `--both-modes`, or by hand with `--no-thinking` then `--enable-thinking` — both on the server's sampler, the default. The compose is the single source of truth for per-mode sampler rows (the `ENABLE_THINKING=1` env/flag couples the request-level gate to the serving config's sampler block); never pass explicit sampler numbers (`--temperature` etc.) — they duplicate the model card into a second place that drifts, and leg A vs leg B must differ ONLY in the thinking gate to be a valid A/B.

Compact format (one line) so the schema header doesn't bloat. Full per-scenario detail lives in the JSON saved by quality-test.sh, which can be diffed against past runs for regression tracking.

## What "passing" means

`quality-test.sh` does NOT enforce a hard pass/fail threshold. The script always exits 0 if the runner completes; you decide whether the scores are acceptable.

Suggested gates (informal, not enforced):

| Pack | Suggested floor | Notes |
|---|---|---|
| ToolCall-15 | ≥80% | Below this, IDE-agent users will report regressions |
| InstructFollow-15 | ≥80% | Below this, format-constraint workflows break |
| StructOutput-15 | ≥90% | JSON shape failures are visible immediately to users |
| DataExtract-15 | ≥75% | Slightly more tolerant; field-level scoring is granular |
| ReasonMath-15 | ≥60% | Reasoning quality varies more by quant; treat as informational |

For comparing a new pin / quant / config A/B against the previous version: a >10pp drop on any pack vs the previous baseline is a signal worth investigating before promoting `Status: ✅ Production`.

### Rescoring saved results — MATERIALIZE, don't just read

When a harness fix changes how saved runs score (e.g. the benchlocal-cli #79/#81
fairness + reasoning-channel fixes), re-score the SAVED result JSONs with the
`rescore` subcommand — and **write the corrected results back into the artifact**:

```bash
benchlocal-cli rescore results/rebench/<tag>/quality-full-thinking.json --in-place
```

`rescore` re-runs the deterministic scorers against each run's saved
`raw_response` (sandbox packs like hermes/cli-40 are skipped — those need a live
re-run). Printing the corrected totals to stdout and publishing them **without
`--in-place`/`--output` leaves the tag artifact stale** — anything that later
reads the tag (the `catalog-baseline.sh` induction tool, `rebench-report.py`,
the measurement-record corpus) silently resurrects the pre-fix numbers. This
bit the Agents-A1 gate: the published thinking-on 110/150 was rescore-corrected,
but the tag JSON read 108/150 until the rescore was materialized on 2026-07-04.

**Rule: a rescore that changes a number you publish must be materialized into
the tag artifact in the same session** (keep a copy of the pre-rescore JSON
elsewhere if you want the history; the tag carries the accepted truth).

### Regression baselines (the curated corpus)

Rather than hunt down "the previous baseline" by hand each time, the curated corpus in
[`results/baselines/`](../results/baselines/README.md) holds committed `n≥3` aggregates per
`(registry-slug, thinking-mode)`. [`scripts/quality-baseline.sh`](../scripts/quality-baseline.sh)
captures and diffs against them:

```bash
# capture / refresh a baseline (n=3 aggregate; needs a live endpoint)
bash scripts/quality-baseline.sh --slug vllm/qwen-35b-a3b-dual --capture
# diff a fresh run vs the committed baseline — the regression check
bash scripts/quality-baseline.sh --slug vllm/qwen-35b-a3b-dual
# thinking-on companion baseline
bash scripts/quality-baseline.sh --slug vllm/qwen-35b-a3b-dual --mode enable-thinking
```

`no-thinking` is the gate mode — greedy under `--pack-sampling`, which the baseline uses, so it is reproducible (diff against this for a CI-style gate);
`enable-thinking` is the reasoning-on companion. It's a thin wrapper over `quality-test.sh --full`
(`--repeat` → `--save-json`/`--previous-result`); extra args pass through (e.g.
`--exit-on-regression` for a hard CI gate). `--dry-run` prints the resolved command.

## What it doesn't replace

- **`bench.sh`** measures throughput, not quality. They're complementary.
- **`soak-test.sh`** measures stability over time. Quality + soak together catch "fast + correct + healthy."
- **NIAH (needle-in-haystack)** tests in `verify-stress.sh` measure long-context retrieval correctness — a different axis than tool-call / instruction-follow.

## Limitations

1. **Sandboxed packs need Docker** — BugFind / HermesAgent / CLI-40 run in Docker-hosted verifier sandboxes. On a host without Docker, run `--medium` (or `--full --no-sandboxed`) for the 5 deterministic packs.
2. **Sandboxed *agentic* packs need a container-reachable model URL** — HermesAgent-20 runs the agent *inside* the sandbox, so it calls the model over the network. A `localhost` / `127.x` / `[::1]` endpoint is the *container's* own loopback, not the host. `quality-test.sh` auto-detects this and exports `BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=1` (rewrites the URL → `host.docker.internal` + adds `--add-host`). **If you bypass the wrapper and run `benchlocal-cli` directly against a localhost endpoint, set that env var yourself** — otherwise the in-sandbox agent never reaches the model and hermes silently scores ~0/20. Failure signature: uniform ~timeout-length per-scenario latencies + flat GPU (*not* `turn_count`, which is `0` for hermes regardless of engagement). **Server-side corollary (2026-07-20, [#741](https://github.com/noonghunna/club-3090/issues/741)):** the URL rewrite only helps if the *server* accepts non-loopback connections. Engines that bind `127.0.0.1` by default (common for non-compose/BYO engines — every compose we ship binds `0.0.0.0`) refuse the sandbox's connection: hermes scores 0/20 with `Connection refused ... host.docker.internal` in the per-scenario detail. Fix is server-side — start it with `--host 0.0.0.0` (or equivalent). **The wrapper checks this before the run (#960) and names the actual cause (#1578):** when a throwaway container can't reach `host.docker.internal:<port>`, it reads what the port listens on (`ss`) and says which of these it is — **loopback only** (a server on `127.0.0.1`, a container published as `-p 127.0.0.1:…`, or `BIND_HOST=127.0.0.1` on a club compose, which publishes on `${BIND_HOST:-0.0.0.0}`): bind or publish on `0.0.0.0`; **listening on `0.0.0.0` yet unreachable**: the bind is fine and a host firewall is dropping Docker-bridge traffic (ufw: `sudo ufw allow in on docker0 to any port <port> proto tcp`); **a LAN address only**: run against that address (a non-loopback URL is used as-is). To keep the server off the LAN, bind it to the Docker bridge address (e.g. `172.17.0.1`) **and** use `URL=http://172.17.0.1:<port>` — once it listens only there, the host's loopback stops answering. Bypass (hermes scores will then be wrong): `--no-sandboxed`, or `BENCHLOCAL_HERMES_RESOLVE_LOCALHOST=0` — unsetting it is not a bypass, the wrapper sets it again.
3. **Verifier translation is lossy in places** — the upstream BenchLocal evaluators have partial-credit branches we collapsed to pass/fail. See benchlocal-cli's [`docs/EXTRACTOR_NOTES.md`](https://github.com/noonghunna/benchlocal-cli/blob/master/docs/EXTRACTOR_NOTES.md) for the specific surfaces.
4b. **cli-40 variance is MODE-DEPENDENT (2026-07-20, [#662](https://github.com/noonghunna/club-3090/discussions/662#discussioncomment-17703413)).** @henrykrinkle01 ran cli-40 at 4 draws per scenario in both modes on one artifact: **thinking-OFF is near-deterministic — 1 flaky scenario of 40** (everything else 4/4 or 0/4) — while **thinking-ON is genuinely churny (~9 flaky of 40)**. Consequences for reading scores: a think-off cli-40 difference between artifacts is *not* explainable by draw variance and should be treated as signal; a think-on cli-40 difference from single draws should not. `--repeat 3` (and @seanyourhighness's 7-draw thawed-vs-flipped resolution) is worth the time on the **think-on** leg specifically. Thinking also redistributes rather than lifts uniformly: some scenarios go 0/4 → 4/4, others 4/4 → 1/4, and some think-on failures are `token_limit` (budget) rather than capability.

4. **One draw per scenario** — each scenario runs once by default, and under the default server sampler every answer is sampled, so a single run is one draw; `--pack-sampling` makes the thinking-OFF leg greedy and repeatable (see [Sampling & temperature](#sampling--temperature)). For non-determinism, use `--repeat N`.

For the full pipeline architecture + JSONL pack format, read [benchlocal-cli's docs](https://github.com/noonghunna/benchlocal-cli/tree/master/docs).

## Filing quality regressions

If `quality-test.sh` shows a meaningful regression (e.g., ToolCall-15 drops from 14/15 to 8/15 after an engine pin bump), file an issue with:

1. The compose name + the change that triggered it (engine pin bump? new quant? cudagraph mode?)
2. The full JSON output from `results/quality/`
3. The pre-change baseline JSON for diff
4. Output of `bash scripts/report.sh --bench` for context (vLLM image SHA, hardware)

The JSON blobs include enough per-scenario detail to reproduce specific failing scenarios via `benchlocal-cli reproduce` (post-v0.2 subcommand) for upstream debugging.
