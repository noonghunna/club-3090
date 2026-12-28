# Adding a model to the club-3090 stack

End-to-end workflow for onboarding a new model into club-3090's **central registry** — `scripts/lib/profiles/registry.yaml` (the single source of truth; `compose_registry.py` is its loader + API surface) plus the profile / engine / drafter / calibration YAMLs it points at. Registering a model here is what makes it a first-class catalog citizen: **`launch.sh` and `switch.sh` both resolve it by slug** (both are registry-derived — you never edit the launchers), the VRAM/KV projection (`kv-calc`) knows it, and the guard tests cover it. Pairs with [KV_MATH.md](KV_MATH.md) (math reference) and [ARCHITECTURE.md](ARCHITECTURE.md) (current stack state).

> **Adding a model? Four paths — pick the lightest that fits:**
>
> 1. **Serve any safetensors repo locally (no catalog).** `scripts/pull.sh <org/Model> --profile-like vllm/minimal --dry-run` evaluates *any* safetensors HF repo against this stack's KV math (no download) and tells you whether it fits + at what confidence; drop `--dry-run` and add `--yes` to download + generate a minimal compose + boot. vLLM / safetensors only. See [PULL.md](PULL.md).
> 2. **Run your own GGUF locally (no catalog).** `pull.sh` doesn't take GGUF — use the [local-GGUF recipe](#run-a-local-gguf-without-the-catalog) below (copy an existing compose, 3 steps, llama.cpp / ik-llama).
> 3. **Catalog it on YOUR rig — the LOCAL layer (no PR, nothing tracked).** `bash scripts/catalog.sh register --compose <your-compose>.yml` reads the compose you already have and fills in what it can, then prints every value it resolved before writing. Slugs take the same `<engine>/<name>` shape as curated ones (provenance is the entry's `origin` field, not the name), so **an engine we do not ship is a first-class case**: pass `--engine my-build --engine-type llama.cpp` and a local engine profile is written from evidence. `switch.sh --local` lists what you registered. The hand-authored `promote.py --spec-file` path still works and is what `register` builds underneath. Walked end-to-end in [BRING_YOUR_OWN.md](BRING_YOUR_OWN.md).
> 4. **Promote a model into the curated catalog — i.e. register it in the central `registry.yaml`** — *this page*. The heavier task: validated composes, a registry entry per compose (the SoT that `launch.sh`/`switch.sh` derive from), profile-compat coverage, calibration anchors, real benchmarks, per-model gotchas. The high-confidence backbone — **not** a prerequisite for serving.
>
> Paths 1–3 (serve + **tune** + **validate** + **catalog** your own model without touching core files) are walked end-to-end in [BRING_YOUR_OWN.md](BRING_YOUR_OWN.md) — start there if you're not yet cataloging. This page is the promotion step *after* you've validated a config there.

## Which case is this?

A **model** is the weights and their profile (`scripts/lib/profiles/models/<id>.yml`). A **slug** is one way of serving it: one model, on one engine, in one topology, with one compose and one registry entry. A model is usually served by several engines, each through its own slugs (`vllm/…`, `sgl/…`, `llamacpp/…`). Every curated slug PR is one of three cases:

| Case | Example | What's new besides the compose and registry entry | Start with |
|---|---|---|---|
| **1. The lightweight path:** a new slug for a model and engine we already pair | another quant, topology or KV format of `qwen3.8-27b` on vLLM | maybe a `weights:` entry for a new quant | the PR (`?template=slug.md`) |
| **2. A model we serve, on an engine that doesn't serve it yet** | `qwen3.8-27b` on an engine with no `qwen3.8-27b` slugs | the engine has to cover the model, and the model has to behave the same on it | the PR (`?template=slug.md`) |
| **3. A model we don't have** | the first slug of a new model | the whole model profile | a [model proposal](https://github.com/noonghunna/club-3090/issues/new?template=model-proposal.yml), then the PR |

An engine we don't ship yet is a fourth case: see [ADDING_ENGINES.md](ADDING_ENGINES.md). If a new model also needs a new engine, open both proposals, then send one PR for each, engine first.

**Every case: a user must be able to set it up.**
- **The weights download.** `bash scripts/setup.sh <slug>` downloads the weights and every companion from Hugging Face on a machine that doesn't have them; hand-placed weights don't count. A gated repo is allowed, but the status note says so and names the license users must accept.
- **The engine image pulls without credentials.** `DOCKER_CONFIG=$(mktemp -d) docker buildx imagetools inspect <install.spec>` succeeds on a machine with no registry login.

Both are machine-checked, together with the naming and compose rules every slug must meet:
`python3 scripts/lib/profiles/catalog_rules.py --slug <slug> --network --strict`. From the local
layer, `export_pr.py --network` runs the same rules and records them in the PR body
([BRING_YOUR_OWN.md §5](BRING_YOUR_OWN.md#5-share-it--contribute-it-back)).

**Case 1** needs the [checklist](#the-checklist-whats-actually-left-to-do) steps for a compose and registry entry: 3–7, 9 and 10.

**Case 2** adds these on top of case 1:
- **The engine covers the model.** The engine profile lists the model's `family` in `supported_model_families`, its weights `format` in `supported_weight_formats`, the slug's KV format in `supported_kv_formats`, and its drafter's `spec_method` in `supported_drafters`. `diagnose-profile.sh <slug>` shows which check fails.
- **The weights are reachable.** Weights shared with the model's other slugs stay as they are; qwen3.8's SGLang slugs, for example, reuse the `fp8` entry, which says `engine: vllm`. A *new* `weights:` entry names its engine directory in `engine:`. `weights_companions` lists any drafter or mmproj the compose mounts.
- **The compose starts from this engine's sibling.** Copy the nearest validated compose *for this engine* (usually another model's) into `models/<model>/<engine-dir>/compose/…`, not the model's compose for a different engine. Engines differ in flags, entrypoints and env names.
- **Same model, same behaviour.** The model's other slugs set the expectations. Match them, or say why not in `Caveats:`:
  - the chat template (the registry `chat_template` plus the template patch's `load_bearing_when` slugs in `patches.yml`);
  - the default reasoning effort and thinking budgets, and a request's own `reasoning_effort` is honoured (on SGLang it once was silently overridden, #1439);
  - `sampler_profiles`;
  - the tool-call parser and the served model name.
- **Quality against the model's existing slug.** Run the 8-pack at the same reasoning effort as the model's existing slug on another engine. A large gap is a finding, not a footnote.
- **No gateway or default changes by accident.** `gateway=True` belongs to one slug per model, and a `DEFAULTS` row changes only as a stated proposal.

**Case 3** is the rest of this page: the ModelProfile contract, kv-calc and calibration, and the full checklist. Also run `CLUB3090_CHECK_HF_REPOS=1 bash scripts/tests/test-hf-repos-resolve.sh`: it confirms every `hf_repo` exists, and it's opt-in, so the normal sweep skips it. A new model starts at 🐣 Incubating. Send one model per PR ([CONTRIBUTING.md](../CONTRIBUTING.md)), and add the model's family to each engine profile its slugs use.

## Which registry: local layer, PR bundle or core

Three destinations, not interchangeable; AGENTS.md → "Adding a model" has an agent ask which one first.

- **This rig only** — the default, and right for nearly all BYOM. `python3 scripts/lib/profiles/promote.py --spec-file <spec>` writes the **gitignored** `scripts/lib/profiles-local/` layer (`models.d/<id>.yml` + `composes/<id>/…` + `registry.local.json`; slugs are `<engine>/<name>` like curated ones, marked local by their `origin` field — the old `local/` prefix was removed in #1202). Nothing tracked is touched, so `git pull` and branch switches can never conflict with it. `get_registry()` merges it into the catalog every launcher reads, and a local entry can never become a curated default.
- **Into the club catalog** — promote LOCAL first, validate on the rig, then `python3 scripts/lib/profiles/export_pr.py --spec-file <spec> --network --out <dir>` emits the ready-to-commit bundle, writing only under `--out`. The spec is `{"model_id": …}` for a new model (case 3: `models/<id>.yml` + core-layout composes + `registry-entry.yaml`) or for slugs attached to a curated model via `extends.d` (cases 1–2: composes + entries + a weights snippet), or `{"engine_id": …}` for an engine (its profile + first slugs). Every bundle carries a filled `PR_BODY.md` from the repo's own PR template. It **refuses (exit 3)** on what a maintainer would bounce a PR for — required profile/registry fields, the required catalog rules (`scripts/lib/profiles/catalog_rules.py`), and with `--network` the Hugging Face download and the anonymous image pull; `--check` validates and writes nothing. Walkthrough: [`docs/BRING_YOUR_OWN.md`](BRING_YOUR_OWN.md) §5. **The local layer is the staging ground for a contribution, not a dead end.**
- **Maintainer, on the canonical rig** — `promote.py --layer core`, gated on **both** `--layer core` and `C3_ALLOW_CORE_PROMOTE=1`. That gate is a plain setting: `promote.py` reads it from the shell or, failing that, from the saved settings (`~/.config/club-3090/`, then a legacy repo `.env`) through the one loader, and prints where it came from when a file set it. `export` it or pass it per-invocation; a saved `C3_ALLOW_CORE_PROMOTE=1` leaves the gate open for every run from every checkout. `promote.py --layer core` writes a NEW model from a spec (and regenerates the card pages' slug tables, refusing first if they are already stale); to land work already validated in a local layer (slugs on a curated model, an engine, or a model) use `export_pr.py --spec-file <spec> --apply --into <checkout>` under the same gate. The target is a separate checkout on the PR branch (a worktree): it adds the files, merges the entries with the bundle's own command, adds the weights snippet to the model profile as text, regenerates the card pages' slug tables, and runs the fast catalog guards there, comparing them with how they stood before. **The curated-catalog steps below are this row only.**

## Run a local GGUF without the catalog

Want to serve a GGUF you grabbed yourself (a community quant, your own conversion) on llama.cpp or ik-llama, *without* the full catalog workflow? Three steps:

1. **Drop the GGUF** at `/mnt/models/huggingface/<your-name>-gguf/<file>.gguf` (weights live on `/mnt/models` — disk-hygiene rule).
2. **Copy an existing compose** for the engine as a starting point:
   - llama.cpp: `models/qwen3.6-27b/llama-cpp/compose/single/unsloth-q4km/mtp.yml`
   - ik-llama:  `models/qwen3.6-27b/ik-llama/compose/single/ubergarm-iq4ks/mtp.yml`

   Copy it **outside the repo tree** (e.g. `/tmp/my-model.yml`) so you don't have to re-figure the `../` mount depth, point its `--model` / `GGUF_FILE` default at your `.gguf`, and tune `CTX_SIZE`, `KV_TYPE` (`q4_0` = max ctx · `q8_0` = higher fidelity, ~half the ctx), container name + port.
3. **Boot it directly:** `MODEL_DIR=/mnt/models/huggingface docker compose -f /tmp/my-model.yml up`.

No registry entry, no profile YAML, no calibration. You give up `launch.sh`/`switch.sh` discovery, the VRAM projection, and the guard tests — but you get a one-off local serve in minutes. When you want it discoverable + measured, do the full workflow below.

## What's automatic now

A large fraction of this workflow used to be hand-edited boilerplate. It isn't anymore — **each row below is machinery you must NOT hand-edit**, guarded by its own test:

| Concern | How it's automatic | You write | Guard |
|---|---|---|---|
| Profile-key typos | **Strict-key loader** (`compat.py → _check_profile_keys`): any YAML key outside the dataclass fields + deliberate `*_EXTRA_KEYS` allowlist is rejected loudly at load — with a did-you-mean suggestion — instead of being silently ignored. Covers `models/ hardware/ engines/ drafters/ workloads/ calibration/` **and** `profiles-local/models.d/`, including the nested `weights.<variant>` dicts and the `setup:` block. | nothing — a typo fails fast | load-time, every consumer |
| Download front door | **`setup.sh` is registry-derived**: usage list, labels, picker, dispatch, `WEIGHTS=` aliases, and the `"Supported: …"` error are all generated from `weights.py catalog --json`; per-model "next steps" come from `registry-emit.sh --json`. A new `models/<id>.yml` gets its front door free. | optional `setup:` block, ONLY when dispatch differs from default (see [ModelProfile schema](#contract--the-modelprofile-schema)) | `test-setup-registry-derived` |
| Launchers | `launch.sh` / `switch.sh` derive variants, defaults, topology-autodetect, and `--list` from the registry (since v0.8.x). Defaults live in the registry's `DEFAULTS` map, never a `default.yml`. | nothing | `test-launch-registry-parity` · `test-switch-registry-parity` · `test-default-resolver` |
| Gateway + URLs | `litellm-emit.sh` derives `services/litellm/config.yaml` routes from the registry's **`gateway=True`** entries (#1078) — no more hand-written `:<port>` route stanzas to forget (#1062). Extra served-names ride `serve_aliases`. | set `gateway=True` on the ONE slug LAN clients should hit | `test-litellm-ports-resolve` · `test-default-url-gateway` |
| Weight-shard integrity | `scripts/preflight.sh` (sourced by `setup.sh` **and** `launch.sh`) runs the #1042 **shard check**: diffs each sharded-safetensors `index.json` weight_map against disk and hard-fails on absent shards *before* boot surfaces it as a 53 KB vLLM traceback. Bypassed by `FORCE=1` / `PREFLIGHT_NO_SHARD_CHECK=1`. | nothing | runs on every setup/launch |
| Reasoning-mode sampler | Models whose card publishes per-mode sampler rows declare `sampler_profiles={"instruct": {…}, "thinking": {…}}` on their `_entry`. Composes DERIVE the sampler from that data: `ENABLE_THINKING=true` (vLLM) / `THINKING=1` (llama.cpp) alone selects the card's thinking row; explicit env still wins. Discussion #993's four-variable ritual is retired. | the `sampler_profiles` kwarg (see [_entry kwargs reference](#contract--compose_registry-entry-kwargs)) | `test-compose-sampler-profiles` |
| Local (community) layer | `scripts/lib/profiles-local/` is a gitignored layer (except its README) loaded with the SAME schema/factories as core: `models.d/<id>.yml` + `composes/<id>/…` + plain-dict `registry.local.json` entries. Slugs are `<engine>/<name>` like core ones, marked local by the `origin` field (the `local/` prefix was removed in #1202). Nothing core is ever touched; delete the files to revert. | run `promote.py --layer local` (the default) | loader refuses the old `local/` prefix and a malformed entry; a curated slug of the same name wins and marks yours shadowed; invalid local profiles raise loudly (`test-local-slug-shape`) |
| PR export | Validated LOCAL work → ready-to-commit CORE bundle via `export_pr.py`, written only under `--out`. A new model (`{"model_id"}`, case 3) gets `models/<id>.yml`, core-layout composes and a `registry-entry.yaml` entry file (the `entries:` map in exactly the registry.yaml data subset — **not** a `compose_registry.py` source patch). Slugs attached to a model we ship (cases 1 and 2) get composes, entries and a weights snippet, and an engine (`{"engine_id"}`) gets its profile plus its first slugs. Every bundle carries a filled `PR_BODY.md`. It refuses on the required catalog rules, and `--network` adds the Hugging Face download and the anonymous image pull. Walkthrough: [BRING_YOUR_OWN.md §5](BRING_YOUR_OWN.md#5-share-it--contribute-it-back). A maintainer can add `--apply --into <checkout>` (`C3_ALLOW_CORE_PROMOTE=1`) to put the bundle into a separate PR-branch checkout: files added, entries merged, the weights snippet added to the model profile as text, the disk-guard counts raised, and the target restored if its catalog no longer loads. | run it after LOCAL validation | `--check` mode; `test_export_pr.py` |

And the **c3 Bring→Promote lane** ties the whole producer path together: the cockpit's Bring & Validate pipeline (**① Bring** fit-check → ② Serve → ③ Tune → ④ Validate → **⑤ Promote**) computes the promotion scaffold from your measured config, writes the chosen layer via `promote.py`, then chains `diagnose-profile` + `preflight-add-model.sh` automatically as one confirmed action plan. Scaffold→write→diagnose→preflight is one button press; the *judgment* that remains is exactly what the MANUAL sections below mark.

Everything else in this doc is either a **CONTRACT** (machine-checked shapes you must satisfy) or a **MANUAL judgment call** (things no test can decide for you).

## CONTRACT — the ModelProfile schema

Drop the file at `scripts/lib/profiles/models/<id>.yml` (core) or `scripts/lib/profiles-local/models.d/<id>.yml` (local layer). Loaded automatically by `load_profiles()`; cross-references validated at startup. Live schema: `scripts/lib/profiles/compat.py → ModelProfile`.

**Strict-key rule (read before inventing a field).** The loader validates every key against the dataclass fields plus a deliberate `*_EXTRA_KEYS` allowlist (`compat.py`, "Strict profile-key validation"). A typo like `verify_glb` next to `verify_glob` is **rejected loudly with a closest-match suggestion**, not silently dropped — and adding any new key means extending the matching `*_EXTRA_KEYS` set in code first. That friction is the point. The nested `weights.<variant>` dicts and the `setup:` block get the same treatment.

The block below is ILLUSTRATIVE, not a universal required set — **the architecture fields are FAMILY-SPECIFIC.** Copy the closest *current* profile and adapt, never this verbatim:

- `gemma-4-12b.yml` / `gemma-4-31b.yml` — dense-SWA: use `num_attn_heads`, `num_full_attn_layers`, `num_sliding_attn_layers`, `head_dim_sliding`, `global_head_dim`, `sliding_window` — NOT a flat `head_dim`/`attention_type`.
- `qwen3.6-27b.yml` — DeltaNet hybrid: `num_gdn_layers`, `linear_*`.
- `qwen3.6-35b-a3b.yml` — MoE.

Family tags are the real ones (`gemma4-swa-dense`, `gemma4-unified`, `qwen3-next-hybrid`, `qwen3-next-moe`), not `gemma-4`/`qwen3-next`. Generic skeleton:

```yaml
schema_version: 1
id: <model-id>                          # e.g. "qwen3.6-35b-a3b"
display_name: <Human-readable name>
family: <family-tag>                    # e.g. "qwen3-next-moe"

# Architecture (drives kv-calc.py + fits() C2/C10/C11)
num_hidden_layers: <int>
num_growing_layers: <int>               # the KV-growing subset (== num_hidden_layers for non-hybrid)
num_kv_heads: <int>
num_attention_heads: <int>
head_dim: <int>
max_position_embeddings: <int>
valid_tp: [1, 2, 4]                     # which TP values the architecture supports (head divisibility)

# Hybrid quirks (omit when not applicable)
sliding_window: <int>                   # SWA only
global_head_dim: <int>                  # when global layers use a different head_dim
k_v_tensors: <1 | 2>                    # 1 when K=V tied, 2 otherwise
recurrent_state_dim: <int>              # DeltaNet/Mamba models

# MoE quirks (omit when not applicable)
num_experts: <int>
num_experts_per_tok: <int>
active_params_b: <float>                # documentation only; NOT in fits()

# Weight variants — a MAP keyed by quant-slug, NOT a list. The slug is the SAME
# string in three places: this map key == the compose `<quant>/` dir ==
# compose_registry `weights_variant`. A provider repo with N quant files → N
# sibling slugs sharing one hf_repo, differing by `files:`.
weights:
  autoround-int4:
    path: <id>-autoround-int4           # relative to /mnt/models/huggingface
    local_subdir: <id>-autoround-int4
    size_gb: <float>                    # honest size — setup.sh's disk gate is sized from it
    format: autoround                   # autoround | awq | gguf | …
    status: production                  # production | experimental | community-experimental
    hf_repo: <Org/Repo>
    revision: <sha-or-tag>              # OPTIONAL (#319): pin the fetch; unset = track HEAD.
                                        #   Set it to reproduce the bytes a BENCHMARKS row measured.
    files: ["*.safetensors"]            # REQUIRED — see "Two silent traps"
    engine: vllm                        # vllm | ik-llama | llama-cpp | beellama (filesystem dir name)
    kind: main                          # main | draft | mmproj | gguf
    verify_glob: "*.safetensors"        # REQUIRED on GGUF ("*.gguf") — default is safetensors

default_weight_variant: autoround-int4
compatible_drafters: [<drafter-id>, …]  # drives fits() C7-C9; must exist as drafter YAMLs
vision_capable: <bool>                  # drives fits() workload matching

# Effort ladder (#1951) — REQUIRED on thinking models; see the contract below.
effort:
  levels: [low, medium, xhigh]          # OR: status: unprobed | no-string-ladder | no-thinking
  template_kwarg: <bool>                # OPTIONAL — effort arrives via chat_template_kwargs
  budget_map: <bool>                    # OPTIONAL — the effort_budget.py patch consumes rungs
  evidence: <file:line / probe note>    # REQUIRED — what proved this ladder
```

### Two silent traps in `files:` and `verify_glob`

Both fields are **well-formed YAML when wrong**, so nothing downstream complains — and both burned real users on the DeepSeek-Flash ship (#910, #911).

**1. `verify_glob` defaults to `*.safetensors`.** In a GGUF directory that matches nothing, and the two consumers then blame the *weights*: c3's `weights_state_for()` reports `PARTIAL` (offering a pointless re-download) while every shard is present, and `setup.sh` post-download verify exits 1 with *"download may have failed"* after the pull **succeeded**. A user's rational response is to delete and re-pull hundreds of GB. **Declare `verify_glob: "*.gguf"` on every GGUF entry.**

**2. No `files:` means the fetch is the WHOLE repo.** Correct for a single-artifact bucket; catastrophic for one quant of a multi-quant repo — the DeepSeek GGUF repo holds 13 quants / 1,537 GB, and asking for the 85 GB tier started pulling all of it on a real user's machine.

And `hf download --local-dir` **preserves repo folder structure**, so if the artifact lives in a repo subfolder: `local_subdir` must be the **bucket** (not the quant dir — otherwise it nests twice), `files:` carries the subfolder prefix, and `verify_glob` carries it too (it globs relative to `local_subdir`). A repo-root artifact lands flat — that's how the DSpark drafter gets its own directory. `test-model-weights-registry` guards all of it.

### Cross-reference validation

Every `compatible_drafters` entry must have a matching `scripts/lib/profiles/drafters/<id>.yml`; otherwise you get `CrossReferenceError: models/<your-id>.yml references unknown drafter '<id>'.` Fix by adding the drafter YAML or removing the reference.

### CONTRACT — the `effort:` block (thinking models) — #1951

One source for the reasoning-effort facts, so the gateway's `/model_group/info`
advertise and the `omp-setup.sh` overrides can be **generated** instead of
hand-copied per surface ([#1951](https://github.com/noonghunna/club-3090/issues/1951)).
The **model** profile holds the ladder (a model fact); the **engine** profile
holds what the engine does with a rung (also `effort:`) — but only what holds
for EVERY model it serves: `off_switch` / `supports_none` / `unknown_name`
(engine-level `refuses` is refused by the loader — which rungs a server 400s
as request names is pair-scoped, #2055 review it7-5). What a request gets when
it names no effort, and how an out-of-ladder name folds, are properties of the
**(model, engine) pair**, so they go under `by_model: <model_id>:` — the fold
facts are `default_when_unset` / `maps` / `refuses`, and an entry may also
carry its OWN `supports_none` / `off_switch` measurement (the engine-level
claim is "the wire accepts none"; whether THIS model's template then closes
the thinking block is the pair's contract). Each entry cites its own source in
its own `evidence:`; an engine-level `default_when_unset` / `maps` / `refuses`
is refused by the loader rather than inherited by a model it was never
measured on. The **compose** keeps only the default — `REASONING_EFFORT:-<rung>`
is a serving choice, not a model fact.

Three shapes, and the loader (`compat.py → _effort`) rejects anything else:

|Shape|When|Example|
|---|---|---|
|`levels: [...]`|a **wire probe** pinned what the template accepts|`qwen3.8-27b.yml`: `[low, medium, xhigh]`|
|`status: unprobed`|the gate fires (thinking sampler profile or an effort knob in a compose) but no probe exists yet|`mimo-v2.6-9b.yml`|
|`status: no-string-ladder` / `no-thinking`|the model thinks on a non-string dial (e.g. a float), or doesn't think|`inkling-small.yml`|

Rules the guards enforce (`scripts/tests/test-effort-profiles.sh` over the
whole catalog; the `effort-block` finding in `catalog_rules.py` on the
PR-bundle/cockpit paths):

- **Probe, don't copy.** `evidence:` is required and must cite the probe or
  the template/knob source. A sibling model's ladder is a hypothesis, not
  evidence — GLM-5.3's is `[low, high, max]` while every Qwen3.8 is
  `[low, medium, xhigh]`, and llama.cpp's `none` silently becomes the top
  rung on some templates and 500s on others.
- **The vocabulary is litellm's.** Every rung must be a member of the pinned
  gateway image's `REASONING_EFFORT` Literal (`none minimal low medium high
  xhigh max` as of v1.100.3) — `declared_reasoning_efforts()` silently DROPS
  anything else from the advertise. Re-check on every gateway pin bump.
- **`budget_map: true` only over `effort_budget.py`'s own ladder** (the patch
  only knows the Qwen rungs); a pair's `maps:` must fold onto rungs the
  served model accepts, and inside `effort_budget.ALIASES` for budget-map
  models.
- **A fold fact names its pair.** `default_when_unset` and `maps` live under
  `by_model.<model_id>:` because they differ per pair in BOTH directions:
  Project Maya's three launchers default to `max` / `high` / `auto` and only two
  of them fold (`maya_settings.py:44,46`, `ds4_settings.py:51,54`,
  `mm3_settings.py:54,57`), and `qwen3.8-flash-next` gets a `minimal→low` fold
  on vLLM but none on strata. A model the engine does not list gets NO fold
  facts — unknown, never its sibling's.
- **A pair fact cites its own source.** Each `by_model.<model_id>:` entry needs
  its own `evidence:`: the engine block's `evidence:` cites the engine-wide
  facts (wire behaviour, server code), which say nothing about why *this* model
  folds this way on it. A new entry without one is refused by the loader —
  otherwise adding an entry is an uncited copy, the failure this block exists to
  prevent (#1951 review r6).
- **Unknown stays unknown.** `status: unprobed` renders NOTHING downstream —
  never invent a ladder, never emit `supports_reasoning: false` for a
  thinking model, never an empty `reasoning_effort_levels`.

`status: unprobed` is honest but temporary: the block becomes `levels:` the
day someone probes the endpoint (send each candidate rung + `none`, read back
reasoning presence and length — the M10 probe shape).

### CONTRACT — the `setup:` block (only when dispatch differs from default)

Default policy = primary fetch is `default_weight_variant`, no aliases, no drafters — **add nothing**. Add a `setup:` block ONLY when the model needs something else. Its keys are strict-key validated too:

```yaml
setup:
  primary: fp8                            # ONLY when setup.sh's default fetch must differ from default_weight_variant
  weights_aliases: {gguf: unsloth-q4km}   # WEIGHTS=<alias> → weight-variant key
  alias_extras: {gguf: [gguf_mmproj_f16]} # EXTRA_WEIGHT_KEYS fetched alongside an alias primary
  alias_resets_genesis: true              # a matching alias forces NEEDS_GENESIS=0 (GGUF paths never clone Genesis)
  always_draft: dspark                    # mandatory drafter (fetched on every run)
  assistant_draft: assistant              # WITH_ASSISTANT_DRAFT=1 target
  dflash: dflash2                         # WITH_DFLASH_DRAFT=1 target
  vision: gguf_mmproj_f16                 # WITH_VISION=1 target
  prism_eagle3: prism_eagle3              # WITH_PRISM_EAGLE3=1 target
```

Reference blocks: `qwen3.6-27b.yml` (aliases + extras + drafters), `qwen3.8-27b.yml` (primary override + dflash + vision), `deepseek-v4-flash-0731.yml` (primary override + always-draft), `gemma-4-31b.yml` / `gemma-4-26b-a4b.yml` (assistant + awq alias).

## CONTRACT — compose layout & header

One compose per validated config at `models/<id>/<engine>/compose/<topology>/<quant-slug>/<serving>.yml`:

- **Engine dirs** (filesystem): `vllm` · `llama-cpp` · `ik-llama` · `beellama`. ⚠️ Slug prefixes differ for llama.cpp-family: `llamacpp` / `ik-llama` / `beellama` — never `llama-cpp`.
- **Topologies**: `single` · `dual` · `multi4`. **Quant-slug dir** == the ModelProfile `weights:` map key exactly.
- **Serving filename** = the feature delta from a plain boot (`base.yml`, `fp8.yml`, `mtp.yml`, `fp8-mtp-vision.yml`; drafter→KV→vision order). Never `docker-compose.yml` / `default.yml` — defaults are registry pointers. Workload tunings keep descriptive names (`long-text.yml`). Grandfathered names stay.
- **Relative mounts need one more `../` than flat layouts** (6× for `single/<quant>/`) — `test-compose-mounts-resolve` catches wrong depth.
- **Env hooks mandatory**: `${ESTATE_GPUS:-…}`, `${ESTATE_PORT:-${PORT:-NNNN}}`, `${ESTATE_CONTAINER:-…}` with single-mode fallbacks — estate mode breaks without them.
- **Profile header mandatory**: the `# Profile (at-a-glance):` block with `Status:` — exactly one of ✅ Production · ⚠️ Production w/ caveats · 🧪 Experimental · 🐣 Incubating · 👁️ Preview · ⏸️ Upstream-gated · 🗑️ Deprecated, plus a `Caveats:` line unless it is ✅ or 🧪. **New models start at 🐣 Incubating** (`status="incubating"`, hidden from `--list`, launch needs `--force`) and graduate up as they clear gates. `test-compose-status-drift` fails CI on header↔registry mismatch.

**Why this enum exists**: the previous "Status optional, only when not production" convention left readers guessing whether absence-of-status meant "validated production" or "author forgot to fill it in." Making Status required + enumerated removes that ambiguity. Users picking a config can scan to one field and know the lifecycle stage instantly; new contributors must consciously declare it when authoring.

## Compose layout reference

The compose layout in full. The summary stays in AGENTS.md → "Compose layout".

The directory hierarchy encodes model, engine, topology, and the weights artifact. The filename encodes only the serving stack. No level repeats information from another.

| Path level | Encodes | Examples |
|---|---|---|
| `models/<model>/` | Model | `qwen3.6-27b` · `gemma-4-31b` |
| `models/<model>/<engine>/` | Inference engine | `vllm` · `llama-cpp` · `sglang` |
| `compose/<topology>/` | Hardware topology | `single` · `dual` · `multi3` · `multi4` · `multi8` |
| `<quant>/` | Weights artifact / `weights_variant` slug | `autoround-int4` · `ubergarm-iq4ks` · `awq` |
| `<serving>.yml` (filename) | Serving stack | `fp8-mtp.yml` · `turbo.yml` · `dflash.yml` · `int8.yml` |

**Topology rule**: `single` (TP=1) and `dual` (TP=2) have no count ambiguity. `multi<N>` requires the count because N varies (3 / 4 / 5 / 6 / 8). Aligns with `docs/SINGLE_CARD.md` / `DUAL_CARD.md` / `MULTI_CARD.md` doc framing.

**Default rule**: there is no filesystem default and no `default.yml`. Defaults live in `scripts/lib/profiles/registry.yaml` (`defaults:`; flattened to the `DEFAULTS` map by the `compose_registry.py` loader) and are selected by registry tag (`scripts/launch.sh`, `scripts/switch.sh`, estate planner). Direct Docker use must pass `-f <path>`.

**Feature suffix order** (when stacking): interconnect → drafter → KV → vision modifier. Examples:
- `dual/autoround-int4/turbo.yml` — TP=2 + AutoRound INT4 weights + TurboQuant KV
- `dual/autoround-int4/dflash.yml` — TP=2 + AutoRound INT4 weights + DFlash drafter
- _(the `nvlink-` interconnect prefix is reserved but currently unused — NVLink is auto-detected at boot via `NVLINK_MODE`, not encoded in the filename)_
- `dual/autoround-int4/int8.yml` — TP=2 + AutoRound INT4 weights + INT8 PTH KV
- `dual/awq/bf16-mtp.yml` — TP=2 + AWQ weights + BF16 KV + MTP
- `multi4/autoround-int4/dflash.yml` — TP=4 + DFlash

**Plain / default cases**: a compose with the engine-**default** KV and no drafter is `base.yml` — do NOT name the default KV (no `bf16.yml` when bf16 is the default; that's `base.yml`); name only a **non-default** KV (`int8.yml`, `fp8.yml`, `tq3.yml`). **Workload-tuned** variants (use-case ctx/sampling, not a feature delta) keep a descriptive name (`long-text.yml`, `tools-text.yml`, `bounded-thinking.yml`, `minimal.yml`). Names predating this are grandfathered — don't rename (it re-paths the registry `compose_path`). Full filename + registry-slug conventions: [`docs/ADDING_MODELS.md`](ADDING_MODELS.md) → "CONTRACT — compose layout & header".

Concrete examples (checked against the tree 2026-09-28 — `switch.sh --list` is the live list):
- `models/qwen3.6-27b/vllm/compose/single/autoround-int4/minimal.yml` — Qwen single-card default (`vllm/minimal`)
- `models/qwen3.6-27b/vllm/compose/dual/autoround-int4/fp8-mtp.yml` — Qwen dual default (`vllm/dual`, fp8 KV + MTP)
- `models/qwen3.6-27b/vllm/compose/dual/fp8/mtp.yml` — Qwen dual, FP8 weights + MTP
- `models/qwen3.6-27b/vllm/compose/multi4/autoround-int4/mtp.yml` — Qwen 4-card + MTP
- `models/gemma-4-31b/vllm/compose/dual/qat-awq-int4/base.yml` — Gemma dual default (`vllm/gemma-31b-dual`)
- `models/gemma-4-31b/vllm/compose/dual/autoround-int4/int8.yml` — Gemma dual + INT8 PTH KV

Filename collisions across topology and quant dirs (e.g. `dual/autoround-int4/dflash.yml` vs `multi4/autoround-int4/dflash.yml`) are fine — the path disambiguates. Registry tags in `scripts/switch.sh` decouple from filesystem paths; rename only the file path in the registry / VARIANTS map and keep tags backward-compatible.

**Fine-tune convention**: model-specific fine-tunes that share the canonical model's compose directory get their own quant slug (for example a `dual/<finetune>-bf16mtp/bf16-mtp.yml` under `models/qwen3.6-27b/`, as the Carnice and Qwopus fine-tunes once had). Long-term those fine-tunes can graduate to their own model directories (`models/carnice-v2-27b/`, `models/qwopus3.6-27b/`) when their variant set warrants it.

When testing a new model, create the directory hierarchy from the start: `models/<new-model>/<engine>/compose/<topology>/<quant-slug>/<serving>.yml`. The quant slug must match the `weights_variant` key in `scripts/lib/profiles/models/<model>.yml` and `scripts/lib/profiles/weights.py`. When the model isn't Qwen3-Next, write `Genesis: N/A — Genesis is Qwen3-Next-specific` in the profile schema so readers don't expect Genesis-style perf folds where they don't apply.

### Patches and caches stay engine-level (NOT under a topology)

`<model>/<engine>/patches/` and `<model>/<engine>/cache/` sit parallel to `compose/`, not under any topology subdirectory (`cache/` is now only the raw-compose fallback — see 3). Three reasons:

1. **Patches are reused across topologies and quant variants.** `vllm-marlin-pad/` is mounted by dual and multi-card AutoRound composes. Putting it under one topology or quant dir would force the others to symlink or duplicate.
2. **Patches are scoped by (model, engine), not by topology.** A vLLM source override doesn't change based on TP=1 vs TP=4; it's an in-container engine-internal patch that applies the same way regardless of mount layout.
3. **Caches (`torch_compile/`, `triton/`) warm-start across composes** — and since #1466 phase 4 they no longer live in the checkout. The launchers (`switch.sh`/`launch.sh`, `gpu-mode`, the estate planner, c3's generated-compose serve) mount them from `${CLUB3090_CACHE_DIR:-${XDG_CACHE_HOME:-~/.cache}/club-3090}/<engine image key>/`, shared by every checkout and every model on that image; `<engine>/cache/` is only what a raw `docker compose up` with nothing set falls back to. Write a cache mount as `${CLUB3090_ENGINE_CACHE_DIR:-../../../cache}/<subdir>:<container path>` (with `user: "0:${DOCKER_GID:-1000}"` and `umask 0002` at the top of the entrypoint), and the KV disk tier as `${KV_OFFLOAD_DIR:-${CLUB3090_DATA_DIR:-../../../../../..}/kv-offload}:/kv-offload`; `test-compose-cache-ownership` holds every compose to both. Why the launcher and not the compose: the key is the image ID, which compose can't compute, and a missing bind-mount source is created by docker as root:root, so the launcher creates each mounted dir as the user first. Mechanism, key format and fallbacks: `scripts/lib/engine_cache.py`.

Relative paths from a compose to its sibling patches/caches: `../../../patches/...` and `../../../cache/...` (one `..` from `<quant>/` to `<topology>/`, second to `compose/`, third to the engine dir, then `patches/` or `cache/` — for caches, as the fallback inside `${CLUB3090_ENGINE_CACHE_DIR:-…}`). Repo-root mounts such as `scripts/` and `models-cache/` need one extra `../` for the quant layer too.

**If a future patch is genuinely topology-specific** (e.g., a kernel rewrite that only applies to TP=2), keep it at `<engine>/patches/<patch-name>/` and document the topology constraint in the patch's README. Discoverability ("one `patches/` per engine, search there") trumps the marginal benefit of a topology partition.

## CONTRACT — `compose_registry._entry` kwargs reference

```python
"vllm/<slug>": _entry(
    model="<model-id>",                # matches models/<id>.yml
    weights_variant="autoround-int4",  # == weights map key == <quant>/ dir
    workload="long-ctx-single",        # long-ctx-single | multi-stream-tenant |
                                       # tool-heavy | vision-coding | fast-chat
    engine="vllm-stable",              # EngineProfile id (supported_model_families must cover the family!)
    drafter="qwen-mtp-builtin",        # or None — display label only
    kv_format="fp8_e5m2",              # must be in hardware profile supported_kv_formats
    tp=2,
    max_ctx=180000,
    max_num_seqs=1,
    mem_util=0.92,
    compose_path="models/<id>/vllm/compose/dual/autoround-int4/<serving>.yml",
    default_port=8050,                 # MUST equal the compose ${PORT:-NNNN} fallback
    kvcalc_key="<model>:<kvcalc-profile>",  # vLLM only; llama family uses "SKIP"
    weights_companions=("<id>:mmproj",),    # REQUIRED when the compose mounts a drafter/mmproj;
                                            # `setup.sh <slug>` + the cockpit Download fetch these
    status="incubating",               # NEW MODELS START HERE
    status_note=None,                  # REQUIRED string when caveats/preview/upstream-gated/deprecated
    # ── newer kwargs ──
    served_name=None,                  # override; else parsed from the compose (--served-model-name)
    vision=False,                      # True when the compose serves images under a non-vision-coding workload
    gateway=False,                     # opt-in: LiteLLM gateway route generated for this slug (#1078)
    serve_aliases=(),                  # extra stable served-names on the same route (#1073)
    sampler_profiles=None,             # {"instruct": {…}, "thinking": {…}} — enables sampler coupling + c3 toggle
    weights_companions=(),
)
```

Policy maps live beside the entries and are **core-only**: `DEFAULTS` (one functional row per `(model, engine, topology)` you want `<model>/default` to resolve), `ENGINE_PREFERENCE`, `RECOMMENDED_DEFAULT_MODELS`. Local-layer entries can never appear in them.

### Default-resolver knobs

**Default-resolver knobs** (maintainer-owned, in `registry.yaml`'s `defaults:` / `engine_preference:` / `recommended_default_models:` sections):
- `DEFAULTS[(model, engine, topology)] → slug` — the `<engine>/default` map (club-3090's recommended config per engine; reason can evolve, edited by PR).
- `ENGINE_PREFERENCE[topology] → [engine, …]` — the curated `<model>/default` policy. The resolver walks this list and picks the first engine with a **functional** (`status ∉ {experimental, preview, upstream-gated, deprecated}`) `DEFAULTS` entry. **Reorder a row to change a recommendation — no code change, any topology.** single = `[llamacpp, vllm]`; dual/multi = `[vllm, llamacpp]`. **`beellama` was removed from every walk 2026-07-27** (engine retired: Anbeeld #98 won't-fix; all 10 slugs `deprecated`, launchable by name with `--force`), and **`ik-llama` later** (its `qwen3.6-27b` slugs are `deprecated`). The single-card default for `qwen3.6-27b` is `vllm/minimal` (the only `DEFAULTS` entry the single walk finds); **`gemma-4-31b` single-card has NO functional default** (resolver honestly degrades to "pick explicitly") until a mainline Gemma single compose lands — see the retire plan in the stack tracker.
- `RECOMMENDED_DEFAULT_MODELS` — a **short opt-in shortlist** (today `["gemma-4-31b"]`; read `recommended_default_models:` in `registry.yaml` rather than trusting this line) of models eligible to be the *bare-`launch.sh`* default (first installed → its `<model>/default`). **NOT** an exhaustive ranking; absent models are runnable by name but never auto-default; **new models are NOT auto-added** — promote one explicitly.
- The shared resolver `model_default_target(root, model, topology)` (in `registry-emit.sh`) is the single injection point for both launchers. Precedence: `--variant` → user pin (`CLUB3090_DEFAULT_<MODELID, non-alnum→_>`, read from the environment the settings loader filled: shell > `~/.config/club-3090/club3090.env` > `secrets.env` > legacy repo `.env`) → community seam (`community_default_target` → `None` today) → curated walk → degradation (nearest-lower topology, else "pick explicitly"). `X/default` dispatch: `X ∈ engine-set` → engine rec; `X ∈ model-set` → model default; else error. Users pin/clear via `switch.sh --set-default <slug>` / `--clear-default <model>` (saved in `club3090.env`; clear also drops a legacy copy from the repo `.env`).

**Check a `defaults:` / `engine_preference:` change** from the checkout, in a shell where no `CLUB3090_DEFAULT_<MODEL>` is exported (an exported pin wins, and you want the curated result):

```bash
source scripts/lib/registry-emit.sh
model_default_target "$PWD" <model> <topology>                   # <model>/default: the curated walk
x_default_dispatch   "$PWD" <engine>/default <topology> <model>  # <engine>/default: the defaults: row as written
x_default_dispatch   "$PWD" <model>/default <topology> <model>   # the token as the launchers parse it
```

`<engine>/default` returns the `defaults:` row whatever the slug's status (`registry_default_target` in `scripts/lib/registry-emit.sh` reads `DEFAULTS` directly); only the `<model>/default` walk skips non-functional slugs. So a row left pointing at a deprecated slug still hands users that dead config through `<engine>/default`: repoint it to a functional sibling (`deprecate-slug.sh --repoint`) or remove it (`--drop-default`). Where no functional default exists, both calls exit 1: the `<model>/default` walk says "pick a config explicitly", and `<engine>/default` says "no default for model=…" and lists the available defaults. Guards: `test-model-default-resolver`, `test-default-resolver`.

## CONTRACT — moe-cache / CPU-offload models (extra gates)

Applies to any model served with `-ot …ffn_(gate|up|down)_exps\.weight=CPU` on the
`llamacpp-club3090` engines. These are gates only — the **mechanism** for every one lives in
[`learnings/moe-cache-engine.md`](../../learnings/moe-cache-engine.md); do not restate it here.

| # | Gate | Why it exists |
|---|---|---|
| M1 | `kv_calc_supported: false` in the model YAML **and** `kvcalc_key: "SKIP"` on every entry | kv-calc has no model for per-layer hybrids, MLA compression, or a DSA indexer budget. Precedent: `deepseek4-moe`, `inkling-moe`, `glm5next-moe` |
| M2 | **The KV-growing layer count must be COUNTED, not assumed** | On hybrids `attention.head_count_kv` is a PER-LAYER ARRAY. GLM-5.3-Flash: 12 growing of 46 blocks — using `block_count` over-predicts the pool ~3.8× |
| M3 | **Expert byte-size READ from the GGUF tensor table**, never inferred from the quant name | Unsloth *Dynamic* quants mix expert types (GLM UD-IQ4_XS carries five: `iq3_s`/`iq4_xs`/`q6_K`/`q3_K`/`q4_K`). "IQ4_XS" does not give you a byte size |
| M4 | **Pool census captured at `LLAMA_ARG_LOG_VERBOSITY=4`, slots SUMMED per device** | `pool[i]` lines print at NO lower verbosity, and a device holds 2-3 pools. Reading one pool's `used=N/N` as the device total under-reported GLM ~4× (518 vs 2,143) |
| M5 | **Drafter placement (`-devd`) MEASURED for this model, never inherited** | It inverts between models: DeepSeek needs `none` (host), GLM needs `CUDA1` (+18.4% code; host is −11%). Takes a device NAME — `1` is invalid |
| M6 | `RESERVE_MB` **re-derived for this card's VRAM** | 1536 was derived against a MEASURED 1,128 MiB compute-buffer swing on 2×24 GB. Too low is NOT an OOM — it is *slower* |
| M7 | **Never benchmark the first request after boot** | Cold-start pool fill. Steady state arrives after one generation |
| M8 | **Tune on wall-clock; cache counters are diagnostics** | Hit rate is not the objective function — three independent sightings, incl. a 27%-smaller pool with a HIGHER hit rate and 9% LOWER throughput |
| M9 | **New engine profile file when the image changes — never repoint an existing one** | The launchers resolve the image from `engines/<engine>.yml` and INJECT it, overriding the compose's `image:` line. Repointing silently migrates every model on that profile onto a build it was not validated on |
| M10 | **Thinking control VERIFIED, not assumed** | A template that NAMES a switch may not honour it, and an unsupported enum value fails silently. `preflight_detect_thinking_control` probes behaviourally under `THINK_PROBE=1`; an unverified switch cost verify-full 4 false failures on GLM |
| M11 | **Host THP verified by COVERAGE (`ShmemHugePages ÷ Shmem`), not by the knob** | Offloaded experts are CUDA pinned host memory, accounted as **Shmem** — so `transparent_hugepage/enabled` does nothing for them and `shmem_enabled` is the governing knob. Setting `enabled=always` alone LOOKS like it worked (AnonHugePages climbs, the heap) while the model stays on 4 KiB pages. ⚠️ **Latency only:** measured −56% short-prompt TTFT; decode and prefill are unchanged, so never quote it as tok/s. `scripts/hugepages.sh` checks and applies; `report.sh` captures it; `preflight` warns (never blocks). |

⚠️ **Multi-shard GGUFs may ship a METADATA-ONLY shard 1** (GLM's is 9,429,859 B with
`tensor_count = 0`; all tensors are in shards 2-5). A probe that reads shard 1 for tensor info
finding nothing is **not** evidence of a broken download.

⚠️ **`-ot` force-disables pipeline parallelism, silently** — so prefill is GPU-asymmetric and
`n_copies`/TurboPrefill are unavailable. Do not plan prefill-overlap work on the assumption they
exist; it was closed NO-GO. This is an engine property, not a per-model defect.

## CONTRACT — per-engine onboarding gates

The moe-cache gates above cover llama.cpp CPU-offload slugs. The four tables below do the same
for the engines that have traps of their own. Every slug, on any engine, also clears the
[GATES](#gates--which-guard-proves-what) table, gets an entry in `scripts/lib/profiles/baselines.yml`
(a measured row, a `submissions:` row or a `boot_verified:` entry:
[`test-new-slug-baseline`](../scripts/tests/test-new-slug-baseline.sh)), and adds BENCHMARKS rows that
pass the structural lint ([`test-benchmarks-new-rows`](../scripts/tests/test-benchmarks-new-rows.sh)).

In the **Kind** column, *guard* is a test in `scripts/tests/` that fails when the gate isn't met,
*script* is a command you run that fails the same way, and *manual* is a check a person makes, as
the row says.

### G-vLLM — vLLM and its derivatives

Slugs on a vLLM-type engine: `vllm-stable`, the other `vllm-*` profiles and `bucko-vllm`.

| # | Gate | Checked by | Kind |
|---|---|---|---|
| GV1 | The model YAML's architecture facts match the checkpoint | [`scripts/check-model-facts.py`](../scripts/check-model-facts.py) `--strict` compares them with the `config.json` on Hugging Face; `preflight-add-model.sh` runs it ([`test-check-model-facts`](../scripts/tests/test-check-model-facts.sh)). A `!` line (facts unverified: Hugging Face unreachable, exit 3) is not a pass | script |
| GV2 | kv-calc's split of the architecture is right, and its anchors are measured | `kvcalc_key` `"<model>:<profile>"` on each entry, anchors in [`scripts/lib/profiles/calibration/`](../scripts/lib/profiles/calibration/). `python3 tools/kv-calc.py --calibration` exits 0 whatever its accuracy, so preflight records it as a pass: read its `Overall:` line yourself (≥80% within ±1.5 GB for a new model). The guard is [`test-kv-calc-llama`](../scripts/tests/test-kv-calc-llama.sh), which fails when the matrix drops below 100%. The growing-layer split, K=V tying and head dims are judgment calls ([MANUAL](#manual-judgment-calls--no-test-decides-these)), and the anchors need ≥4 measured boots | guard + manual |
| GV3 | Every flag the compose passes to `vllm serve` exists in the pinned image | [`engine_flags.py`](../scripts/lib/profiles/engine_flags.py) `check` ([`test-engine-flags-snapshot`](../scripts/tests/test-engine-flags-snapshot.sh)) reads `scripts/lib/profiles/engine-flags/<engine-id>.json`, which every vLLM-type engine with a live compose needs. Only a `snapshot` file compares the flags with the image; `engine_flags.py record <engine-id>`, with the image local, writes one ([ENGINE_FLAGS.md](ENGINE_FLAGS.md)). The other modes list their live composes, so a new slug on one fails until its compose is added there: `launcher-delegated` (bucko-vllm, vllm-hyperqwen: the image's own launcher builds the command line, so check its tokens by hand), `pending-image` (the image wasn't local when the snapshots were recorded) and `excluded` (vllm-lmcache) | guard (snapshot) + manual (other modes) |
| GV4 | The chat template and every patch the compose mounts are attributed, and the patches still apply | the registry `chat_template`; a `patches.yml` entry for each vendored template or patch, whose `load_bearing_when` names the slug ([`test-patch-attribution`](../scripts/tests/test-patch-attribution.sh): no patch file without an entry, each listed slug really mounts it, a template carries its `.jinja` and a behavioural drift guard). With the pinned image local, [`check-patches-on-image.py`](../scripts/check-patches-on-image.py) `<engine-id>` runs each code patch against it; `SKIPPED (needs GPU)` is not a pass | guard + script |
| GV5 | The effort ladder is probed on this engine, not copied | the model's [`effort:` block](#contract--the-effort-block-thinking-models--1951) ([`test-effort-profiles`](../scripts/tests/test-effort-profiles.sh); the `effort-block` catalog rule). The probe itself (each rung plus `none`, the M10 shape) is run by hand | guard + manual |
| GV6 | The sampler defaults come from the model card's per-mode rows | registry `sampler_profiles`, which the composes derive from ([`test-compose-sampler-profiles`](../scripts/tests/test-compose-sampler-profiles.sh)). The guard checks the field once it is declared: declaring it is by hand, and nothing fails a slug that omits it | guard + manual |

### G-StrataMaya — Strata and Project Maya

Slugs on `strata` or `strata-maya`. Both run a launcher of ours that writes the engine's own
config, and both keep model weights in host RAM.

| # | Gate | Checked by | Kind |
|---|---|---|---|
| GS1 | Every file the compose mounts besides the main weights (a drafter, an n-gram table, a vision file) downloads with the slug | `weights_companions` on the registry entry: `setup.sh <slug>` queues each one ([`test-setup-slug-companions`](../scripts/tests/test-setup-slug-companions.sh)), and `catalog_rules.py --slug <slug> --network` checks that each resolves on Hugging Face. Both check the field once it is declared: declaring it is by hand, and nothing compares the compose's mounts with it, so nothing fails a slug that omits one | guard + script + manual |
| GS2 | Every key a setting writes into the engine's config is one the pinned engine reads | an entry in [`engine-config-reads.json`](../scripts/lib/profiles/engine-config-reads.json) for the launcher (a second launcher on the same engine gets its own, such as `strata-maya:ds4`). `engine_config_reads.py check` ([`test-engine-config-reads-check`](../scripts/tests/test-engine-config-reads-check.sh)) fails a key with no evidence, and a launcher listed in `launch_knobs.MOUNTED_READERS` with no entry; `engine_config_reads.py verify <engine> --record` reads the evidence out of the image | guard + script |
| GS3 | The host has the RAM the slug needs | the compose header `CPU-Offload-Host-RAM-GB` (the worst case: `preflight_cpu_offload_ram` in `scripts/preflight.sh` refuses a host with less) and the registry `host_ram_gb` (the figure shown, never above the header). [`test-preflight-cpu-offload`](../scripts/tests/test-preflight-cpu-offload.sh) fails a slug with `host_ram_gb` and no compose mapping in the test. Strata only: the `Strata-PLE-Table-GB` and `Strata-PLE-Setup-Pins-From-GiB` headers (the n-gram table's share, and the RAM at which setup locks it in RAM). The same test checks them only on Flash-Next's Strata composes (it globs `models/qwen3.8-flash-next/strata/compose/`), so a new model whose Strata compose loads an n-gram table must add its path to that test; `STRATA_PLE_AUTO_RAM` is in [STRATA.md](engines/STRATA.md). Writing the figures is manual: a compose with no header gets no RAM check at all | guard + manual |
| GS4 | Host transparent hugepages (`ShmemHugePages ÷ Shmem`) | Not a gate on these engines yet. Preflight's THP hint looks for llama.cpp's offload flags (`-ot …=CPU`, `--cpu-moe`), which no Strata or Maya compose passes, so it never fires for them, and M11's first-token figure was measured on the moe-cache engine. Whether these engines' host weights count as Shmem at all hasn't been measured; `bash scripts/hugepages.sh` reads the coverage with the model serving | manual |
| GS5 | The effort contract is probed on this engine, for this model | an `effort.by_model.<model_id>` entry in `engines/strata.yml` or `engines/strata-maya.yml`, with its own `evidence:` (the loader refuses one without; [`test-effort-profiles`](../scripts/tests/test-effort-profiles.sh)). Each launcher sets its own default and folds, so probe each rung plus `none` on this engine; a model with no entry gets no fold facts | guard + manual |

### G-QEngine

Slugs on `qengine`.

| # | Gate | Checked by | Kind |
|---|---|---|---|
| GQ1 | The API is on container port 8080 and the dashboard on 9393 | the compose publishes 8080 under a `qengine-` container name. 8080 counts as an engine port only with that evidence: the `discoverable` and `container-family` catalog rules, [`test-engine-port-set-drift`](../scripts/tests/test-engine-port-set-drift.sh), [`test-catalog-detectability`](../scripts/tests/test-catalog-detectability.sh). 9393 stays unpublished unless `QE_METRICS_PORT` is set, and then only on 127.0.0.1 ([`test-qengine-metrics-port`](../scripts/tests/test-qengine-metrics-port.sh)) | guard |
| GQ2 | The weights are a layout QEngine reads | the weights entry's `format` is in `supported_weight_formats` of `engines/qengine.yml` (compat check C14: [`test-profiles-compat`](../scripts/tests/test-profiles-compat.sh), `diagnose-profile.sh <slug>`). The tag is coarse: `compressed-tensors` covers several schemes, and the 27B engine reads only `pack-quantized` W4A16 (`weight_packed` / `weight_scale`), while Flash-Next reads only the author's own layout. Check the checkpoint's tensor names, then boot | guard + manual |
| GQ3 | QEngine runs this model on this many cards | `valid_tp_by_family.<family>` in `engines/qengine.yml`, which replaces the model's `valid_tp` (compat check C2: [`test-profiles-compat`](../scripts/tests/test-profiles-compat.sh)) | guard |
| GQ4 | The slot count and the host-RAM archive fit the cards and the host | `QE_MAX_SEQS` (16 by default, up to 32; one card starts only at 1–4) and the host-RAM archive in the compose: `QE_KV_ARCHIVE_GB` for the 27B ([QENGINE.md → Settings](engines/QENGINE.md#settings)), `FLASH_KV_ARCHIVE_GB` for Flash-Next (documented in the header of [its QEngine compose](../models/qwen3.8-flash-next/qengine/compose/dual/qengine-int4/mtp.yml) and in [ENGINE_FLAGS.md](ENGINE_FLAGS.md)'s QEngine section). No guard sizes them (`scripts/lib/served-slots.sh` only reads the slot count back for the benches); read the slot count and KV pool in the start-up log | manual |

### G-CustomImage — an image we build

Only for an [image-provenance exception](ADDING_ENGINES.md#contract--image-provenance): an engine
whose image we build and push ourselves. A new engine pins the image its own maintainer publishes,
and none of this applies to it.

| # | Gate | Checked by | Kind |
|---|---|---|---|
| GI1 | The exception is recorded, with its reason | a bullet under "Images we build ourselves are exceptions" in [ADDING_ENGINES.md](ADDING_ENGINES.md#contract--image-provenance) and the engine's row in its image-pinning table. It is the maintainer's decision | manual |
| GI2 | A pushed image's labels name the code that built it | the recipe (`models/<model>/<engine>/image/build.sh`) sources [`scripts/lib/image-push-guard.sh`](../scripts/lib/image-push-guard.sh) and has the `IMAGE_PUSH_GUARD_ONLY` test seam. [`test-image-push-guard`](../scripts/tests/test-image-push-guard.sh) runs every recipe and fails one without the seam; an image folder with no `build.sh` must be a listed exemption | guard |
| GI3 | The image carries sm_86 code | the recipe's own checks on the built image, before the push: [vllm-inkling's `build.sh`](../models/inkling-2-mini/vllm-inkling/image/build.sh) runs `cuobjdump --list-elf` on each op library it rebuilds, and [Maya's](../models/glm-5.3-flash/strata-maya/image/build.sh) checks the arch list the engine was configured with. No guard requires a recipe to have such a check | manual |
| GI4 | The engine's lineage names its source and commit | `lineage:` in the engine profile ([`test-engine-lineage`](../scripts/tests/test-engine-lineage.sh)) | guard |
| GI5 | A retirement trigger is written down, and retirement leaves nothing live on the engine | the engine's row in [UPSTREAM.md → Pinned images](UPSTREAM.md#pinned-images) says when the pin can retire. When it does, the profile moves to `scripts/lib/profiles/engines/_archived/` and every slug on it is deprecated: [`test-archived-engines`](../scripts/tests/test-archived-engines.sh) fails a live slug on an archived engine, and `engine-pin-bump.sh` refuses to bump one | manual + guard |

## GATES — which guard proves what

| Guard | Proves |
|---|---|
| `test-compose-registry-disk` | every compose_path exists · descriptive filenames · quant-slug ↔ weights_variant · no unregistered compose on disk beyond the allowlist, and no stale allowlist entry |
| `test-compose-mounts-resolve` | relative mount depth resolves |
| `test-model-weights-registry` | every weights_variant has a profile entry · files:/verify_glob contract |
| `test-switch-registry-parity` · `test-launch-registry-parity` | variant launchable from both launchers · default_port parity |
| `test-default-resolver` · `test-model-default-resolver` | `<engine>/default` + `<model>/default` resolve |
| `test-profiles-compat` | every entry fits a canonical scenario (strict loader active here too) |
| `test-compose-status-drift` | header Status emoji ↔ registry status |
| `test-docs-slugs-resolve` | every slug named in docs exists (non-functional carry `--force`) |
| `test-docs-slug-tables` | the card pages' generated slug tables match the registry (regenerate with `python3 tools/docs/slug_tables.py`) |
| `test-setup-registry-derived` | setup.sh output ≡ catalog for EVERY model+alias |
| `test-compose-sampler-profiles` | shipped sampler defaults == instruct row; THINKING render == thinking row |
| `test-litellm-generate` · `test-litellm-ports-resolve` | gateway block ≡ registry derivation; ports resolve |
| `test-preflight-shards` | absent shards refuse before boot |
| `python3 tools/kv-calc.py --calibration` | VRAM predictions ≥80% within ±1.5 GB — read its `Overall:` line: it exits 0 at any percentage. `test-kv-calc-llama` fails when the matrix drops below 100% |

Run the scoped triage via `bash scripts/preflight-add-model.sh <slug>` (it includes the catalog rules, required for a curated slug, without their network checks; it also runs `scripts/check-model-facts.py --strict`, which reads the model's `config.json` from Hugging Face and warns "facts unverified" when HF can't be reached); the FULL `for t in scripts/tests/*.sh; do bash "$t"; done` stays authoritative before any commit.

## MANUAL judgment calls — no test decides these

| Call | How |
|---|---|
| Growing-attention layer split | README pattern / model code — NOT `num_hidden_layers`. Wrong split ⇒ KV pool off 3–6× |
| K=V tying (`k_v_tensors`) | Boot log vs prediction; 2× delta ⇒ tying suspect. Wrong ⇒ 2× error |
| Asymmetric head dims | Gemma-style global-vs-sliding splits need `global_head_dim` etc. |
| Calibration anchors | ≥4 measured boots per model, varying KV/ctx/TP; tune the coefficient in the profile YAML, never kv-calc itself |
| Status honesty | Start 🐣 Incubating; promote up ONLY as gates clear (verify-full → stress → soak → bench → quality) |
| Benchmarks + learnings | `rebench-full --with-8pack-thinking=both`; BENCHMARKS.md row (TPS/ctx/VRAM/KV/drafter/engine pin/date) same session; `learnings/<id>.md` per template |

## The checklist (what's actually left to do)

1. ☐ Architecture-facts table filled (config.json + README + model code)
2. ☐ `scripts/lib/profiles/models/<id>.yml` (+ optional `setup:` block)
3. ☐ First compose under `models/<id>/<engine>/compose/...` with ESTATE hooks + honest Status header
4. ☐ Registry `_entry(...)` (+ `DEFAULTS` row per engine×topology ONLY when promoting a default)
5. ☐ `bash scripts/preflight-add-model.sh <slug>` → GREEN
5b. ☐ **moe-cache models only:** gates M1-M11 above cleared, and the pool census captured at
    `LLAMA_ARG_LOG_VERBOSITY=4` with slots summed per device (record it in the `status_note`)
5c. ☐ **vLLM, Strata, Project Maya or QEngine slugs, or an image we build:** the engine's table in
    [per-engine onboarding gates](#contract--per-engine-onboarding-gates) cleared
6. ☐ Run `bash scripts/setup.sh <id>` FOR REAL (hand-placed weights don't count)
7. ☐ Boot via `launch.sh --variant` → `verify-full.sh` → capture boot log → compare vs prediction
7b. ☐ **Gateway and agent clients.** The live gateway needs nothing: `litellm-sync.sh` renders a route for
    whatever is serving on every `switch.sh` (`gateway=True` is only a promoted slug's catalog route, step 4).
    For a **thinking model**:
    - probe the effort ladder (the M10 shape: each rung plus `none`, reasoning presence and length, directly and
      through the gateway) and record `levels:` in the model profile. `status: unprobed` renders nothing, so omp
      sends the model no effort and the engine runs its own default;
    - add the model to `MODEL_FAMILIES` in `scripts/omp-setup.sh`, and its route ids to `test-omp-setup.sh`'s
      per-id table. `test-omp-setup.sh` fails on a probed model with no family, and lists the unprobed ones;
    - once it's merged, re-run `omp-setup.sh`, `hermes-setup.sh`, `dsh-setup.sh` and `pi-setup.sh` on the rig.
      Hermes, dsh and pi keep a snapshot of the gateway's routes, so run them with the model serving
      ([CODING_AGENTS.md](CODING_AGENTS.md)).
8. ☐ Calibration rows (vLLM) + `kv-calc.py --calibration` ≥80%
9. ☐ FULL guard suite green (baseline pre-existing failures against last release tag)
10. ☐ `rebench-full --with-8pack-thinking=both` → BENCHMARKS row + `learnings/<id>.md`
11. ☐ CLAUDE.md / ARCHITECTURE.md cross-references

**No `models/<id>/CHANGELOG.md` for a new model.** A model's history is its commit messages: say
what changed and why, with the numbers, in the commit body. git-cliff builds the root
`CHANGELOG.md` from the commits on every tag, so don't edit that file by hand. The models that
already have a `models/<id>/CHANGELOG.md` keep it as append-only history, and a change to one of
them adds a dated entry there.

**Or do steps 2–5 from the c3 app:** Bring & Validate lane → ⑤ Promote writes the scaffold for real and chains diagnose + preflight automatically.

### Catalog steps the compose alone doesn't cover

- **Catalog steps the compose alone doesn't cover:** (1) `scripts/lib/profiles/models/<id>.yml` — `weights:` is a **map keyed by quant-slug**, not a list; (2) a `scripts/lib/profiles/registry.yaml` entry under `entries:` (`weights_variant`=slug · `kvcalc_key` — vLLM `"<model>:<profile>"`, ik/llama `"SKIP"` · `default_port` == the compose's `${PORT:-NNNN}`); (3) launchers **auto-derive** from the registry — never edit `launch.sh`/`switch.sh`; promote a default via the `defaults:` map. After any hand edit run `python3 scripts/lib/profiles/migrate_registry_to_yaml.py --check`.
- **Profile-catalog compatibility (easy to miss — hotfix #236):** the new `(model, engine, KV-format)` combo must validate or `test-profiles-compat` / `diagnose-profile` go red. Add the model's `family` to the engine's `supported_model_families` (`scripts/lib/profiles/engines/*.yml`), the KV format to the hardware profiles' `supported_kv_formats` (`scripts/lib/profiles/hardware/*.yml`); register any vendored chat-template in `scripts/lib/profiles/patches.yml` (with the symmetric-protocol `drift_guard`).

## Experimental, incubating and retired composes

**Same directory as shipped composes, tracked in git and registered from its first commit.** Don't create a separate `experimental/` subdirectory — the relative paths to `../patches/...` and `../cache/...` are calibrated to the compose dir, and promoting an experiment from a sub-folder would require re-pathing every mount. The `Status:` line says how far a compose has been validated, not whether git tracks it: every experimental and incubating slug is tracked, and `test-compose-registry-disk` fails on a compose that is on disk but not registered.

Workflow:

1. **Author the compose** in `models/<model>/<engine>/compose/<topology>/<quant-slug>/<serving>.yml` with the standard profile schema header. Mark `Status: 🧪 Experimental` (`🐣 Incubating` for a new model's first slugs, `👁️ Preview` if quality issues are known), the same value as its registry entry's `status`: `test-compose-status-drift` holds the two together, and it reads any `⚠️` header as `caveats`.
2. **Commit it with its registry entry**, on a branch, once it meets the checklist in [`docs/ADDING_MODELS.md`](ADDING_MODELS.md). An experiment you aren't ready to commit stays in the gitignored local layer ([`docs/BRING_YOUR_OWN.md`](BRING_YOUR_OWN.md)), not as an untracked file under `models/`.
3. **Validation gates** before promoting: `verify-full.sh` and `verify-stress.sh` with no failures (or documented failures with rationale; a check that doesn't apply skips), `bench.sh` (numbers added to BENCHMARKS.md), `soak-test.sh SOAK_MODE=continuous` (catches Cliff 2b), `quality-test.sh --quick` (no major regression on ToolCall / InstructFollow). For new quants, run `quality-test.sh --medium` and add the result line to the compose's `Quality:` schema field. (A pin bump runs `bench.sh`, then `verify-full.sh`, on one slug: [`docs/NIGHTLY_BUMP_RUNBOOK.md`](NIGHTLY_BUMP_RUNBOOK.md).)
4. **Promote**: update `Status:` to `✅ Production` or `⚠️ Production w/ caveats` (never drop `Status:` — `test-compose-status-drift` requires it; `⚠️` also needs its `Caveats:` line) and the registry entry's `status` in the same commit. Cross-rig validation can come later via the `numbers-from-your-rig` issue template.

For **entirely new models** under validation (e.g. "let's try MiniMax-M2.7"): stage them in the local layer until at least one compose boots, then land them as `🐣 Incubating`. Avoid pushing `models/<new-model>/README.md` etc. before there's a working compose to back it up — empty model directories on master signal capability we don't actually have.

**Retired composes → `compose/_archive/`.** A compose that's fully superseded but still referenced by history (CHANGELOG entries, learnings, old discussions) moves to `models/<model>/<engine>/compose/_archive/<topology>/...` instead of being deleted: it keeps old links resolving while staying **out of the registry** (no slug, not launchable, invisible to `switch.sh --list`). This is one step beyond `🗑️ Deprecated` (which keeps the registry entry — see the Status enum): deprecate when users may still reference the slug; archive when nothing but history points at it.

## Deprecating a curated slug

**Deprecating a curated slug:** `bash scripts/deprecate-slug.sh <slug> --reason "<why>"` (maintainer-gated, `C3_ALLOW_CORE_PROMOTE=1`; `--dry-run` shows the diff without it). It changes the compose header (Status + Caveats), the registry entry (status + a dated note; the entry and its hardware fields stay) and, when they apply, the `defaults:` row (`--repoint <functional sibling>` or `--drop-default`) and the gateway route (`--keep-gateway` / `--drop-gateway`), all together, regenerates the card pages' slug tables, and puts every file back if the catalog no longer checks out. Slugs that run the same compose share its one Status line, so they go together (`--with-aliases`). What it can't change it lists: hand-written mentions of the slug in launcher hints, docs and tests, the `docs/UPSTREAM.md` row, and a dated entry in the model's own CHANGELOG when it has one (a model without one needs none: the commit message is the record).

Then check what `<engine>/default` and `<model>/default` resolve to: [Default-resolver knobs](#default-resolver-knobs).

## Common pitfalls (each shipped a real gap)

| Pitfall | Symptom | Fix |
|---|---|---|
| `num_hidden_layers` instead of `num_growing_layers` | KV pool predicted 3–6× large | encode the split in YAML |
| Missed K=V tying | prediction 2× large | `k_v_tensors: 1` |
| Flat `head_dim` on asymmetric model | 2× error on global layers | `global_head_dim` + split formula |
| Activation coefficient copied from another model | wrong across all KV formats | own anchors, own coefficient |
| Missing `default_port` | estate wizard can't suggest | add it; next free 20-slot block |
| Missing ESTATE hooks | single-mode fine, estate broken | audit with grep |
| Drafter referenced but no YAML | CrossReferenceError at load | add drafter YAML or drop ref |
| MoE active params counted as loaded budget | ~3 GB predicted, ~22 GB real | TOTAL params for budget |

## Worked example

Qwen 3.6 35B-A3B (MoE) is the canonical walkthrough: 40 layers, 10 growing (README pattern), 2 KV heads × 256 head dim, K/V untied, 128 experts @ 8 active — predicted dual-card peak ~19.7 GB at fp8 TP=2. See [KV_MATH.md](KV_MATH.md) §per-card budget components for the arithmetic and `learnings/qwen3.6-35b-a3b.md` for the as-shipped result.
