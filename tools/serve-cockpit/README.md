# club-3090 serve cockpit (`c3`)

A **lazydocker-style terminal UI** for the club-3090 AI inference stack — the front door for
*discover → serve → operate → validate* on a consumer NVIDIA rig. Wraps the same registry, launchers,
and scripts you'd run by hand (`switch.sh`, `launch.sh`, `gpu-mode`, `health.sh`, the verify/bench
suite) behind one keyboard-driven screen.

> **Status:** working — read paths (catalog, estate, containers, health) are live; write paths
> (serve / scene-switch / downloads) are guarded by a confirm + a single-writer reconcile lease.

## What's inside

Two modes, shown as a tab bar; the producer mode is hidden in the lean view.

- **`1` Run & Operate** *(always shown)*
  - **Catalog** — the full registry of model variants; filter, inspect, and **serve** one (`⏎`).
  - **Orchestration** — live GPU cards (VRAM, power and cap, temperature, utilisation, and the SM clock against its maximum with a `power cap` / `thermal` tag when a busy card is held back), the `gpu-mode` scenes (incl. `ai-studio`), and supporting services; switch scene / stop.
  - **Containers** — running/stopped services with engine + port; drill into **Logs / Top / Config**, start a stopped one.
  - **Doctor** — "is it serving correctly?" — six checks you can arrow through and run with `⏎` (or by hotkey): `health.sh` live, `verify` / `verify-full`, basic / full reports, and the power-cap sweep.
- **`2` Bring & Validate** *(producer lane — hidden in lean view)*
  - The add-a-model pipeline: **① Bring** (fit-check an HF repo) → **② Serve** (generate a compose + serve untested) → … → **⑤ Promote**.

Launch shows both modes by default; **`c3 --lean`** (or **`[C]`** in-app) gives the consumer view
(Run & Operate only).

## How to run

The cockpit depends on an in-repo sibling package, **`club3090-tui-core`** (`tools/tui-core/`), which
is **not on PyPI** — install both from the checkout.

**With [uv](https://docs.astral.sh/uv/) (recommended — one command; the local path is wired in `pyproject.toml`):**

```bash
uv pip install -e tools/serve-cockpit
c3
```

**With plain pip (install the core first, then the cockpit):**

```bash
pip install -e tools/tui-core
pip install -e tools/serve-cockpit
c3
```

Either way the launch is `c3` (or `python -m club3090_cockpit`). The app finds the repo root from its
own location; override with **`C3_REPO_ROOT=/path/to/club-3090`** if you installed it elsewhere.

**First run — set your Model Dir + HF token:** press **`S`** to open Settings, set your **Model Dir**
(where weights download to) and your **HuggingFace token** (needed for gated / private repos), then
**`Ctrl+S`** to save (`HF_HOME` is auto-derived under the model dir). Then hit **`r`** to browse the catalog.
Both are saved in your club-3090 settings, which `switch.sh`, `setup.sh` and the other launchers read too: the
model dir as `MODEL_DIR` in `~/.config/club-3090/club3090.env`, the token as `HF_TOKEN` in the 0600
`secrets.env` beside it. **Second models folder** is optional: another folder, on another disk
([models on two disks](../../docs/FAQ.md#can-i-keep-models-on-two-disks)) ([where settings live](../../docs/FAQ.md#where-are-my-settings-saved-and-how-do-i-change-one)).
A model dir or token that an older c3 kept in its own `c3-settings.json` is moved there once, on first start (a value already saved there wins).

**Keeping current:** the cockpit moves fast — after a `git pull`, **re-run the install**
(`uv pip install -e tools/serve-cockpit`) to pick up new deps (e.g. PyYAML) and UI changes.

## Keybindings

| Key | Action |
|-----|--------|
| `1` / `2` | Run & Operate · Bring & Validate |
| `↑ ↓ ← →` | move within / between the tab bar and content |
| `⏎` | primary action for the focused row (serve / start / download / confirm / run the selected Doctor check) |
| `↑ ↓` on **Doctor** | pick one of the six checks; `⏎` runs it. The per-check hotkeys (`y` `v` `V` `R` `F` `w`) still jump straight to one. |
| `k` | stop a service / cancel a download |
| `f` | force-start (experimental — skips the fit gate) |
| `f` | Containers — log follow: arm/pause the live log tail for the selected container (Containers tab only; inside the staged-write modal `f` = force-start, which shadows app keys) |
| `r` | refresh the catalog (re-reads the registry) |
| `S` | settings — set Model Dir + HF token (`Ctrl+S` saves) |
| `E` | **launch settings** for the selected Catalog slug — each knob its compose reads (KV offload, thinking, reasoning effort, `SPEC_N`), the value its next launch uses and where it comes from, the allowed values, and what the next launch would refuse. `⏎` saves a value for that slug, `x` removes it — the same resolver and messages as `switch.sh --set/--unset/--explain`. Changes apply on the next launch; a running container of the slug is compared knob by knob (`≠` where it started with something else). |
| `N` | new pod — Operate · Orchestration: compose a model + GPU set (fit-checked, gated) |
| `p` on a **Catalog** serve card | **Add as pod** — serve the slug as a pod next to what's running (on a slug that's already serving: a second copy), on the free GPUs and port the card names; creates and boots it in one gated write (`pod.sh create … --up`) |
| `⏎` on **Models** | Operate · Orchestration: the model's card — `u` up · `k` down / stop · `b` restart · `l` logs · `x` remove a down pod · `t` make it the target |
| `V` | **steering vectors** of the selected Catalog slug (QEngine only; on Doctor `V` is verify-full) — which vectors fit, which are on disk, which one the next launch uses, and what the running server has loaded. `⏎` uses one (and downloads it if it is missing), `a` loads it for the requests that ask for it only (the gateway adds a second model name ending in `-steered`), `o` turns steering off, all saved for that slug as `switch.sh --set <slug> STEERING=…` does; `d` downloads, `x` removes. The `⏎` launch card shows the same setting: `v` changes it for that launch only, `V` saves it. On a download card `v` adds the vector to the download. Nothing is downloaded or turned on by itself: a refusal-removal vector makes the model refuse far less ([`docs/engines/QENGINE.md`](../../docs/engines/QENGINE.md#activation-steering)) |
| `W` | **weights folders** of the selected Catalog slug (the `⏎` card shows the folder too, and its `x` opens this view straight into the dry run) — each folder its compose mounts (its own weights, a drafter, a vision projector): the path with symlinks resolved, its state and size, and the other slugs that use it. `x` shows exactly what a removal would delete (a dry run) and `⏎` hands it to the confirm gate. It deletes only the recipe's `files:`, and refuses files another slug needs (`A` overrides that one), a folder a running container mounts, and paths outside the model dir — the rules of `bash scripts/weights.sh`, which c3 runs. |
| `c` | **view the compose** behind the focused row — Catalog (what the slug will run), Containers, or a lane stage. Read-only; shows the profile header, the file's actual image/port/ctx/KV, and the raw YAML. *(On Orchestration `c` is power-cap.)* |
| `Y` | copy the focused context to the clipboard |
| `.` | toggle the left rail (full-width content) |
| `C` | toggle lean view (hide / restore the Bring & Validate mode) |
| `?` | help · `q` quit |

## Pods (multiple models on one host)

A **pod** = one model pinned to a chosen GPU set + port (an estate instance). The **Operate · Orchestration** tab's **Models** table lists every model on the rig — each pod (up or down, with a placement health badge: `✓ placed` / `⚠ PLACEMENT MISMATCH`, so you see where models *actually* landed) and any model started another way, marked *not a pod* — with its GPUs, port and state. `⏎` on a row opens that model's card (up / down / restart / logs / remove / make it the target); `[N]` opens a **New-pod** modal (name · slug · GPU set, prefilled with the cards no model holds, and a port no model uses); `p` on a Catalog serve card does the same for that slug and boots it right away (**Add as pod**). Every write is fit-checked or reconcile-gated on that model's own cards and routed through the confirm gate, which names what stops and what stays up. A Catalog **Start** next to other models names its own cards (the slug's TP count, free or held by the Catalog model it replaces) and passes them to `switch.sh` as `CLUB3090_GPU`, so it replaces only the Catalog model; the serve card says which cards, or why it has to check every card.

With several models up, Stop / Restart, Doctor, the Run ladder and Evaluate act on **the target**: the one picked with `t` on its card, else the model `switch.sh` started.

Same capability headless via the CLI: `bash scripts/pod.sh create/list/status/up/down/rm` (`--json` on reads). Full guide → [`docs/PODS.md`](../../docs/PODS.md).

## Running tests

Fully headless — no TTY, GPU, Docker, or script calls (a conftest blocks any real spawn).

```bash
uv pip install -e "tools/serve-cockpit[dev]"   # or: pip install pytest pytest-asyncio
cd tools/serve-cockpit && pytest
```
