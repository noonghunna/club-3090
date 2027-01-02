"""club3090 serve cockpit — main Textual application.

The two modes (Run & Operate · Bring & Validate) are wired to the real data layer
(``services.CockpitData`` + ``data.py`` shapes), reusing the shared core
(``club3090_tui_core``) for detect / streaming / widgets.  (R1 folded the former
Discover + Serve + Benchmarks modes into a single Run mode; R2a renamed the
Estate mode to Operate and moved the Doctor surface into it.)

  - Run / Catalog        : real enriched rows from ``CockpitData.load_catalog``;
                          ``e`` opens ``explain`` (incl. the folded-in cross-rig
                          benchmark rows), ``/`` filters, ``⏎`` builds the GATED
                          ``serve(slug)`` plan and opens the reconcile-gated
                          ConfirmActionScreen — on confirm the boot streams into
                          the transient Run LivePane (#serve-live).
  - Run / BYO            : ``CockpitData.byo_check`` → fit verdict + swap_path.
  - Operate / Orch       : ``estate_state`` live (GPU cards, scenes, services,
                          power-cap); scene-switch → confirm modal that FIRST calls
                          ``reconcile_before_write`` then ``scene_switch``; ``c``
                          opens the power-cap menu (default 230W / clear / custom
                          W), each gated.  (prune removed; cap-sweep → Doctor.)
  - Operate / Containers : ``containers`` real list; drill into Logs/Top/Config;
                          restart/stop/rm behind the reconcile-gated confirm.
  - Operate / Doctor     : "is it serving correctly?" — health.sh (live) + verify
                          ([v] verify.sh test query) + verify-full ([V]) cards, all
                          READ-only; [R] basic report, [F] full battery (warned);
                          ``w`` power-cap sweep (gated tuning bench).
  - Validate / Run       : launchable ladder + extra tools (``run_validation``,
                          confirm-gated, streamed into a LivePane) + §3.5 *tune*
                          gotchas inline.
  - Validate / Evidence  : ``evidence_list()`` run tags; ``⏎`` opens the
                          ``evidence_report()`` modal; ``s`` stages the gated
                          submit-to-localmaxxing (outward NETWORK write, never auto).

EVERY GPU-claiming write (serve / scene-switch / estate-down / container
restart|stop|rm) goes through ``CockpitData.execute_action``, which re-runs the
reconcile gate first and refuses when unsafe (unless an explicit, reasoned force
override).  Heavy/destructive non-GPU writes (validation launches, submit-bench
POST, power-cap, cap-sweep) are confirm-gated too.  The write runner / network are
NEVER executed live — tests inject fakes and conftest blocks the real spawn.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections import OrderedDict
from textual.containers import (
    Container,
    Horizontal,
    Vertical,
    VerticalScroll,
    ScrollableContainer,
)
from typing import Any, NamedTuple, Optional

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    Tabs,
)
# ContentSwitcher is the inner pane host of a TabbedContent.  Reading a
# TabbedContent's DIRECT ContentSwitcher children gives ONLY its own TabPanes —
# unlike the recursive ``tc.query(TabPane)``, which also returns the panes of a
# NESTED TabbedContent (e.g. the Containers drill Logs/Top/Config sub-tabs).
from textual.widgets._tabbed_content import ContentSwitcher, ContentTabs
from textual import work
from textual.coordinate import Coordinate
from textual.events import Click
from textual.message import Message

from rich.markup import escape as _markup_escape
from rich.text import Text

from club3090_tui_core.detect import throttle_tag
from club3090_tui_core.registry import VariantRow
from club3090_tui_core.widgets.live_pane import LivePane

from .data import (
    ActionPlan,
    ArtifactInventory,
    BenchRow,
    ByoResult,
    CatalogEntry,
    ContainerInfo,
    DoctorRead,
    EstateState,
    EstateTelemetry,
    EvidenceReport,
    EvidenceTag,
    GATE_STEPS,
    Measurement,
    MeasureVsBar,
    KvOption,
    ModelRow,
    OptimizerReport,
    POD_UUID_INCOMPATIBLE_ENGINES,
    PodOffer,
    StartCards,
    PowerCapState,
    PromoteScaffold,
    ReconcileResult,
    Scene,
    SceneServiceState,
    WEIGHTS_ABSENT,
    WEIGHTS_DOWNLOADING,
    WEIGHTS_PARTIAL,
    WEIGHTS_PRESENT,
    _bench_row_matches,
    _canon_engine_family,
    _ctx_label,
    _human_gb,
    busy_cards,
    downgrade_fit_glyph,
    measurement_from_explain_columns,
    parse_ctx_label,
    pod_card_block,
    start_cards,
    pod_name_for,
    pod_port,
    rig_models,
    variant_quant,
)
from .services import CockpitData

# ── Status glyph mapping ──────────────────────────────────────────────────────

_STATUS_GLYPH: dict[str, str] = {
    "production": "✅",
    # ⚠️ 👁️ ⏸️ 🗑️ carry a U+FE0F variation selector — Rich's cell_len reserves
    # 2 cols but many terminals render them 1-wide, shifting every column after
    # the status cell.  These replacements are Emoji_Presentation=Yes (no VS16),
    # so cell_len == terminal width == 2 everywhere.  (Status is also the LAST
    # catalog column now, so any residual slop has nothing to misalign.)
    # caveats = an ORANGE text-presentation checkmark (U+2714 — colorable,
    # unlike the ✅ emoji whose green is baked into the color font): reads as
    # "works, with caveats" instead of the error-adjacent ❗ (user call
    # 2026-07-11). Markup-wrapped — glyph consumers must render via markup
    # (the DataTable cell wraps with Text.from_markup).
    "caveats": "[orange1]✔[/orange1]",
    "experimental": "🧪",
    "incubating": "🐣",
    "preview": "👀",
    "upstream-gated": "🚧",
    "deprecated": "🚫",
}


def _error_headline(err: str) -> str:
    """MUST-FIX 3: condense an estate READ error to a short headline for the rail
    / Containers strip.  ``state.error`` has multiple producers — a docker failure
    ("docker unreachable — daemon running? …"), a detect failure ("detect failed:
    …", docker fine), and an nvidia-smi failure — so a HARDCODED "docker
    unreachable" mislabels the others.  Render the ACTUAL text, truncated to the
    part before " — " (the OrchPane error strip renders the full text)."""
    head = (err or "").strip().split(" — ", 1)[0].strip()
    return head[:80] if head else "read failed"


def _status_glyph(status: str) -> str:
    return _STATUS_GLYPH.get(status.lower(), status)


_KV_LABELS = {
    "int8_per_token_head": "int8-PTH", "fp8_e4m3": "fp8/e4m3",
    "fp8_e5m2": "fp8/e5m2", "fp8": "fp8", "turboquant_3bit_nc": "tq3",
    "turboquant_4bit_nc": "tq4", "bf16": "bf16", "fp16": "fp16",
    "q4_0": "q4_0", "q4_1": "q4_1", "q5_0": "q5_0", "q8_0": "q8_0",
}


# Weights column — the label is DERIVED from the weights_variant token (the
# compose <quant>/ dir name) by PATTERN, not by a hand-map keyed on full tokens:
# the hand-map drifted immediately (18/30 catalog tokens fell to a naive
# first-segment fallback that showed the PROVIDER prefix — "beellama",
# "unsloth", "deepreinforce" — instead of the quant).  Precedence: an explicit
# GGUF quant segment (q4km / q8kxl / iq4ks / q6kp …) wins; then the known
# safetensors formats; else the model profile's `format:` (threaded through the
# emit as row.weights_format) — the honest answer for fine-tune artifact slugs
# whose token carries no quant segment (mudler-apex-compact → "gguf").
_GGUF_SEG = re.compile(r"^i?q\d[a-z0-9_]*$")


def _weights_label(e: "CatalogEntry") -> str:
    """Compact weights-quant token for the catalog Weights column."""
    wv = (e.weights_variant or "").lower()
    if not wv:
        return "—"
    segs = wv.split("-")
    for s in segs:
        if _GGUF_SEG.match(s):
            return s
    if "nvfp4" in segs:
        return "nvfp4"
    if "w4a16" in segs:
        return "w4a16"
    if "awq" in segs:  # awq · awq-bf16-int4 · qat-awq-int4 — all int4 weights
        return "awq4"
    if "autoround" in segs:
        return "int8·AR" if "int8" in segs else "int4·AR"
    if "fp8" in segs:  # fp8 · fp8-dynamic
        return "fp8"
    if "bf16" in segs:
        return "bf16"
    # No quant segment in the token (custom-named mixed-quant packs like
    # PRISM-PRO-DQ / APEX-MTP-I-*): prefer the entry's explicit quant_label
    # (GGUF-header ground truth baked into the model YAML), then the coarse
    # format ("gguf"), then the raw token.
    return (
        (getattr(e.row, "weights_quant_label", "") or "")
        or (getattr(e.row, "weights_format", "") or "")
        or wv
    )


def _kv_label(e: "CatalogEntry") -> str:
    """Compact KV-cache-format token for the catalog KV column (from the registry)."""
    kv = (getattr(e.row, "kv_format", "") or "").lower()
    return _KV_LABELS.get(kv, kv or "—")


def _provider_label(e: "CatalogEntry") -> str:
    """Weights author/org for the catalog provider column (#723) — the org
    segment of the joined ``WeightsMeta.hf_repo`` (``weights.py list --json``,
    set by ``enrich_weights``).  "—" when the slug has no joined meta (e.g. a
    self-grabbed GGUF compose) or the entry hasn't been enriched yet."""
    meta = getattr(e, "weights", None)
    repo = (getattr(meta, "hf_repo", "") or "").strip()
    if "/" in repo:
        return repo.split("/", 1)[0]
    return repo or "—"


def _size_label(e: "CatalogEntry") -> str:
    """Weights artifact size for the catalog GB column (#723) — the joined
    ``WeightsMeta.size_gb``; "—" when unknown/unjoined."""
    meta = getattr(e, "weights", None)
    gb = getattr(meta, "size_gb", None)
    if gb is None:
        return "—"
    return f"{gb:g}G"


def _act_label(e: "CatalogEntry") -> str:
    """Activation compute format for the catalog act column (#723) — the
    registry ``act_format`` facet (emitted like ``kv_format``): "16bit"
    (fp16/bf16 engine-native) / "int8" (W4A8/W8A8 class) / "fp8"; "—" when the
    contract didn't carry it (older emit)."""
    return (getattr(e.row, "act_format", "") or "") or "—"


def _host_ram_label(e: "CatalogEntry") -> str:
    """Minimum HOST RAM for a weight-offload slug, from the registry ``host_ram_gb``
    facet. This is the number that decides whether a user can run the slug AT ALL —
    below it preflight refuses — so it belongs in the catalog next to VRAM, not buried
    in status_note prose where the user only meets it at launch refusal. "—" for
    VRAM-resident slugs, which have nothing to warn about."""
    v = getattr(e.row, "host_ram_gb", None)
    return f"{v} GB" if v else "—"


def _offload_label(e: "CatalogEntry") -> str:
    """Catalog offload column: how expert weights are PLACED, in one word.

    Shows the axis that actually differs between CPU-offload slugs:

      * ``static``   — the compose STATICALLY PINS expert bundles into VRAM:
                       it declares the residency contract (CPU-Offload-Bundle-MiB
                       + MoE-Layers + GPU-Reserve-MiB) and carries ``OT_G`` slots
                       that the launcher fills in at boot. Registry ``offload``
                       == "residency".
      * ``dynamic``  — no static pinning; expert placement is left to the engine
                       (the moe-cache moves them at runtime where enabled).

    ⚠️ NOT derived from ``moe_cache``. That agrees for 13 of 14 slugs and is
    WRONG on the one that matters: inkling-small-dual-iq4xs-residency pins
    statically AND runs the cache, so a cache-derived label called the stack's
    only hand-tuned residency config "dynamic".

    ⚠️ This deliberately does NOT show the registry ``offload`` value. That
    field records whether the compose is RESIDENCY-CAPABLE ("residency" =
    declares CPU-Offload-Bundle-MiB, so the launcher injects OT_G pin rules;
    "tensor-override" = plain -ot) — a real distinction, but every CPU-offload
    compose on this stack passes ``-ot``, so surfacing the mechanism here
    distinguished nothing while hiding the cache axis entirely.

    Non-CPU-offload backends ("uva" / "prefetch") still render their own value.

      * ``kv opt``   — weights are resident, but the compose exposes an OPTIONAL
                       KV-cache offload tier (registry ``kv_offload`` == "opt-in":
                       KV_OFFLOAD_GB host RAM, KV_OFFLOAD_DISK=1 adds disk). Off by
                       default. A different axis from weight placement, shown here
                       because no slug has both and a second column would be empty
                       for all but five rows.

    "—" for a fully-resident slug or when the contract didn't carry it.
    """
    raw = (getattr(e.row, "offload", "") or "")
    if raw in ("residency", "tensor-override"):
        return "static" if raw == "residency" else "dynamic"
    if not raw and (getattr(e.row, "kv_offload", "") or "") == "opt-in":
        return "kv opt"
    return raw or "—"


def _rig_tps_cell(e: "CatalogEntry") -> str:
    """c3 — the TPS (rig) catalog cell: THIS RIG's own measured TPS (the #249
    corpus written by bench.sh / rebench-full), with the shipped baseline kept
    as a DIM, clearly-labelled parenthetical.  Render rules:
      1. rig record WITH a TPS number → ``"<tps> ▸ rig (<bar> base)"``;
      2. rig record WITHOUT a TPS (quality-only run) → the ⏵ run bench nudge;
      3. NO rig record (baseline-only row) → the nudge, unchanged in spirit —
         the shipped baseline never masquerades as a rig number in the column
         (it stays the labelled "base" reference + the detail-panel "bar").
    One LINE per cell — DataTable clips multi-line cells at row height 1, so a
    stacked reference would render invisibly.
    """
    lm = e.local_measurement
    if lm is None or lm.tps_label == "—":
        return "[dim]⏵ run bench[/dim]"
    cell = f"{lm.tps_label} ▸ rig"
    bar = getattr(e, "measurement", None)
    if bar is not None and bar.source == "baseline" and bar.tps_label not in ("", "—"):
        cell += f" [dim]({bar.tps_label} base)[/dim]"
    return cell


def _rig_8pk_cell(e: "CatalogEntry") -> str:
    """c3 — the 8pk (rig) catalog cell: the same per-rig contract as
    :func:`_rig_tps_cell` for the quality 8-pack.  A bench that ran without the
    quality battery leaves an honest "—" (no pack was measured here), never a
    fabricated pass count."""
    lm = e.local_measurement
    if lm is None:
        return "[dim]⏵ run bench[/dim]"
    if not lm.quality_8pk:
        return "[dim]—[/dim]"
    cell = f"{lm.quality_8pk} ▸ rig"
    bar = getattr(e, "measurement", None)
    if bar is not None and bar.source == "baseline" and bar.quality_8pk:
        cell += f" [dim]({bar.quality_label} base)[/dim]"
    return cell


def _sort_tps_value(e: "CatalogEntry") -> Optional[float]:
    """Numeric TPS for the [s] sort — the SAME per-rig number the TPS column
    shows (the #249 corpus via local_measurement), as the mean of the present
    narr/code figures.  None when this rig hasn't measured the slug (the ⏵ run
    bench row): a sort never ranks a number the row doesn't display."""
    lm = getattr(e, "local_measurement", None)
    if lm is None:
        return None
    code = lm.code_tps if lm.code_tps is not None else lm.decode_tps
    vals = [v for v in (lm.narr_tps, code) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _sort_gb_value(e: "CatalogEntry") -> Optional[float]:
    """Numeric weights size for the [s] sort — the joined WeightsMeta.size_gb
    behind the GB column; None when unjoined ("—")."""
    return getattr(getattr(e, "weights", None), "size_gb", None)


def _sort_ctx_value(e: "CatalogEntry") -> Optional[int]:
    """Configured ctx for the [s] sort — the exact registry int when the emit
    carried it, else the compact label parsed back ("262K" → 262000); None
    when neither parses."""
    if e.configured_ctx is not None:
        return e.configured_ctx
    return parse_ctx_label(e.ctx_label)


# ── Catalog column picker (#724) ─────────────────────────────────────────────
# The CANONICAL catalog column set — the ONE source for the header build, the
# row-cell build and the [|] columns picker.  (key, header) pairs in DEFAULT
# order; the picker persists a {"order": [...], "hidden": [...]} dict under
# the "catalog_columns" settings key (c3-settings.json), applied at launch by
# __main__.apply_persisted_settings (same hermetic hook as [S] settings — an
# app constructed directly, e.g. in tests, always starts canonical).
_CATALOG_COLUMNS: "list[tuple[str, str]]" = [
    ("model", "model"),
    ("slug", "slug"),
    ("provider", "provider"),
    ("weights", "weights"),
    ("gb", "GB"),
    ("kv", "kv"),
    ("act", "act"),
    ("offload", "offload"),
    ("host_ram", "host RAM"),
    ("spec", "spec"),
    ("ctx", "ctx"),
    ("tps", "TPS (rig)"),
    ("8pk", "8pk (rig)"),
    ("topo", "topo"),
    ("engine", "engine"),
    ("status", "status"),
]
_CATALOG_HEADERS = dict(_CATALOG_COLUMNS)
_CATALOG_PINNED = {"slug"}  # identity — never hideable

# #22 — narrow-terminal column default.  With all 16 columns on, an 80-col
# terminal shows `model · slug · provider · we…` and nothing else: the table
# needs 151 columns and gets 46, so the columns you actually PICK on (status,
# ctx, TPS) sit ~100 columns off-screen right, reachable only by horizontal
# scroll that nothing advertises.  Below _CATALOG_NARROW_COLS the config and
# topology facets fold away by default, leaving identity + the decision columns.
# This is a DEFAULT, not a lock: it applies only when the user has no persisted
# [|] picker preference, and picking columns overrides it permanently.
# Two tiers, because 80 and 120 are very different budgets.  Measured against
# the rendered table width, not guessed:
#   < 120 : fold the config + topology facets  → model · slug · ctx · TPS · status
#   < 100 : also fold `model`  → slug · ctx · TPS · status  (the model is still
#           named by the \\[\\] model-scope dropdown, the preview strip under the
#           table, and the default group-by-model sort)
_CATALOG_NARROW_COLS = 120
_CATALOG_VERY_NARROW_COLS = 100
_CATALOG_NARROW_HIDDEN = {
    "provider", "weights", "gb", "kv", "act", "offload", "host_ram", "spec",
    "8pk", "topo", "engine",
}
_CATALOG_VERY_NARROW_HIDDEN = _CATALOG_NARROW_HIDDEN | {"model"}
_CATALOG_SORTS: "list[tuple[str, str]]" = [
    # The [s] catalog sort cycle, in order.  "model" is the DEFAULT — the
    # stable group-by-model registry view (switch.sh --list look); the other
    # modes rank GLOBALLY across models.  The label is what the status line
    # shows while the mode is active ("sort: TPS ↓").
    ("model", ""),
    ("tps", "TPS ↓"),
    ("gb", "GB ↑"),
    ("ctx", "ctx ↓"),
]
_CATALOG_SORT_KEYS = {k for k, _ in _CATALOG_SORTS}


def _sanitize_catalog_sort(saved: Any) -> str:
    """Normalise a persisted ``catalog_sort`` value (a bare key string) into a
    safe mode: anything unknown / malformed → the group-by-model default."""
    key = saved.get("sort") if isinstance(saved, dict) else saved
    key = str(key or "")
    return key if key in _CATALOG_SORT_KEYS else "model"


def _sanitize_catalog_columns(
    saved: Any, *, width: Optional[int] = None
) -> tuple[list[str], set[str]]:
    """Normalise a persisted ``{"order": [...], "hidden": [...]}`` into a safe
    ``(order, hidden)`` pair: unknown keys dropped, canonical keys missing from
    a saved order inserted next to their canonical neighbour (a NEWLY-shipped
    column appears, visible, without wiping the user's layout), pinned keys
    forced visible.  Tolerant of any malformed shape → canonical defaults.

    ``width`` is the terminal width and applies ONLY when there is no persisted
    preference: below ``_CATALOG_NARROW_COLS`` the default hidden set becomes
    ``_CATALOG_NARROW_HIDDEN`` so the pick-decision columns are on screen
    instead of scrolled off the right edge.  A user who has touched the [|]
    picker keeps exactly what they chose, at every width."""
    default_order = [k for k, _ in _CATALOG_COLUMNS]

    def _default_hidden() -> set[str]:
        if width is None:
            return set()
        if width < _CATALOG_VERY_NARROW_COLS:
            return set(_CATALOG_VERY_NARROW_HIDDEN) - _CATALOG_PINNED
        if width < _CATALOG_NARROW_COLS:
            return set(_CATALOG_NARROW_HIDDEN) - _CATALOG_PINNED
        return set()

    if not saved:
        return list(default_order), _default_hidden()
    try:
        raw_order = [str(k) for k in (saved or {}).get("order", [])]
        raw_hidden = [str(k) for k in (saved or {}).get("hidden", [])]
    except (AttributeError, TypeError):
        return list(default_order), _default_hidden()
    order = [k for k in raw_order if k in _CATALOG_HEADERS]
    # de-dup, first occurrence wins
    seen: set[str] = set()
    order = [k for k in order if not (k in seen or seen.add(k))]
    hidden = {k for k in raw_hidden if k in _CATALOG_HEADERS}
    if not order:
        return list(default_order), hidden - _CATALOG_PINNED
    for i, k in enumerate(default_order):
        if k in seen:
            continue
        pos = 0
        for prev in reversed(default_order[:i]):
            if prev in order:
                pos = order.index(prev) + 1
                break
        order.insert(pos, k)
        seen.add(k)
    return order, hidden - _CATALOG_PINNED


# Spec Dec column — DERIVED from the registry `drafter` id (already in-app as
# row.drafter; emitted at registry-emit.sh, threaded in services.py) → a compact
# method[·mechanism] token, by PATTERN on the id (zero emit/guard change; the id
# reliably encodes the mechanism).  DFlash is ALWAYS an external drafter, so it
# needs no suffix; the built-in-vs-external split exists only WITHIN MTP, so the
# suffix names the actual mechanism (`gguf` external GGUF drafter · `asst`
# external assistant draft-model) — the "drafter type matters" distinction — not
# a vague "ext".  The bare `MTP` = built-in head (the common qwen case).  The
# slug detail card carries the full form (n= count + source).
def _spec_token(drafter: str, spec_method: str = "") -> str:
    """``drafter``-id (or drafter-less ``spec_method``) → compact spec-dec label.

    ``spec_method`` exists because the ngram-* spec-types need NO drafter GGUF —
    those slugs keep ``drafter`` null BY DESIGN, so deriving the label from the
    drafter id alone printed "no speculation" while speculation was running.
    """
    dr = (drafter or "").strip().lower()
    if not dr:
        sm = (spec_method or "").strip().lower()
        if sm.startswith("ngram"):
            return "ngram"      # ngram-mod / -map-k / -simple / -cache
        # ⚠️ The drafter-less branch must speak the SAME vocabulary as the
        # drafter branch below, or the column renders the same speculation two
        # different ways depending on which field carries it.  It used to
        # `return sm.split("-")[0]`, i.e. the RAW registry token — so a slug with
        # drafter=null + spec_method="mtp" printed lowercase "mtp" while every
        # drafter-keyed MTP row printed "MTP".  Caught 2026-09-18 with three
        # rows diverging (bucko-vllm/qwen3.8-flash-next-ple and both
        # exllamav3/…-cpumoe slugs) against ~130 core rows — all of them
        # BUILT-IN heads that need no external drafter artifact, which is
        # exactly why they keep drafter=null and fell down this path.
        if sm.startswith("mtp"):
            # mtp_assistant / mtp-assistant → the gemma-style assistant head
            return "MTP·asst" if "assistant" in sm else "MTP"
        if "dflash2" in sm:         # must precede the generic dflash check
            return "DFlash2"
        if "dflash" in sm:
            return "DFlash"
        if "dfly2" in sm:
            return "DFly2"
        if "dspark" in sm:
            return "DSpark"
        return sm.split("-")[0] if sm else ""
    if "dflash2" in dr:       # DFlash2 external block-drafter (must precede the
        return "DFlash2"          # generic dflash check — "dflash2" contains "dflash")
    if "dflash" in dr:
        return "DFlash"
    if "dfly2" in dr:          # DFly2 / DFly2.1, Tencent's external drafter for Hy4.1-Flash
        return "DFly2"
    if "dspark" in dr:
        # Like DFlash, DSpark is ALWAYS an external drafter — the DeepSeek-V4-Flash
        # GGUF carries no embedded nextn head (unsloth's conversion drops it), so there
        # is no built-in-vs-external split to disambiguate and it needs no suffix.
        return "DSpark"
    if "ngram" in dr:
        return "ngram"
    if "assistant" in dr:      # gemma *-it-assistant → spec_method mtp_assistant
        return "MTP·asst"
    if "mtp" in dr:            # builtin head vs external gguf drafter
        return "MTP·gguf" if "gguf" in dr else "MTP"
    return "spec"              # unknown non-empty drafter — safety fallback


def _spec_label(e: "CatalogEntry") -> str:
    """Compact spec-dec method token for the catalog Spec Dec column ('—' = none)."""
    return _spec_token(getattr(e.row, "drafter", ""),
                       getattr(e.row, "spec_method", "")) or "—"


def _weights_glyph(e: CatalogEntry) -> str:
    """Download-state prefix for the catalog slug cell (Download UX).  ⏳NN%
    downloading · ⬇ absent (not on disk) · ⚠ partial (interrupted/wrong).
    present / unknown → "" (no clutter: present needs no badge, unknown means we
    can't tell — e.g. a self-grabbed GGUF compose)."""
    st = getattr(e, "weights_state", "") or ""
    if st == WEIGHTS_DOWNLOADING:
        pct = getattr(e, "download_pct", None)
        return f"[yellow]⏳{pct}%[/yellow]" if pct is not None else "[yellow]⏳[/yellow]"
    if st == WEIGHTS_ABSENT:
        return "[dim]⬇[/dim]"
    if st == WEIGHTS_PARTIAL:
        return "[yellow]⚠[/yellow]"
    return ""


# ── Profile-template derivation (#6 / A12) ──────────────────────────────────────
#
# The BYO / ① Bring profile-like inputs are a SELECT of (engine, topology)
# "template" slugs derived from the loaded registry variants (one representative
# latest compose per (engine, topology)) so the user PICKS rather than free-types
# a profile-like.  The selected value is the SAME profile-like string byo_check
# consumes — the dropdown is a typo-proof front door, not a behaviour change.

_TOPO_ORDER = {"single": 0, "dual": 1, "multi3": 2, "multi4": 3, "multi8": 4}

# FIX 2 (escape hatch) — the curated (family, topology) dropdown is the primary
# affordance, but it deliberately lists only ~7-12 representatives, not all 53
# slugs.  A trailing sentinel option reveals a companion free-text Input so ANY
# registry slug stays expressible (validated by the existing byo_check
# unknown-profile path).  The sentinel value is a fixed marker, NOT a real slug.
PROFILE_CUSTOM_SENTINEL = "__custom__"


def _variant_topology(row: "VariantRow") -> str:
    """Extract the topology token (single/dual/multiN) from a variant's compose
    path — the path encodes it as ``…/compose/<topology>/<quant>/<file>``."""
    path = (getattr(row, "compose_path", "") or getattr(row, "compose_dir", "") or "")
    for part in path.replace("\\", "/").split("/"):
        if part in _TOPO_ORDER:
            return part
    return ""


class ProfileOption(NamedTuple):
    """One profile-template dropdown option.

    A 4-field NamedTuple so it still unpacks as ``(label, value)``-compatible
    in 2-element contexts is NOT assumed; callers that need the Select's
    ``(label, value)`` pairs use :func:`profile_select_options`.  ``topology``
    is carried THROUGH from the registry variant (NOT re-derived by splitting
    the label) so the default picker can filter by topology directly.  ``status``
    is the registry status word of the chosen representative slug (FIX-2
    status-aware pick) so :func:`default_profile_template` can apply the
    functional-status floor without re-walking the variant rows."""

    label: str
    slug: str
    topology: str
    status: str = "production"


# FIX 2 — functional-status floor (mirrors compose_registry.FUNCTIONAL_STATUSES,
# kept local so the cockpit data layer has no import dep on the scripts/ tree).
# A slug is "functional" (launches without --force) iff its status is one of
# these; experimental / incubating / preview / upstream-gated / deprecated are
# NON-functional (incubating needs --force).  Used to keep the profile-template
# representatives + the rig default off non-launchable slugs.
_FUNCTIONAL_STATUSES = frozenset({"production", "caveats"})


def _status_is_functional(status: str) -> bool:
    return (status or "").strip().lower() in _FUNCTIONAL_STATUSES


def profile_select_options(
    options: list["ProfileOption"],
) -> list[tuple[str, str]]:
    """Project ``ProfileOption``s down to the ``(label, value)`` pairs a Textual
    ``Select`` consumes, with the FIX-2 escape-hatch sentinel appended last so any
    non-curated registry slug stays reachable via a companion free-text Input.
    Pure."""
    pairs = [(o.label, o.slug) for o in options]
    pairs.append(("✎ custom slug…", PROFILE_CUSTOM_SENTINEL))
    return pairs


# ── Bring funnel (design §2b, maintainer UX decisions 2026-07-05) ─────────────
# §2b-3 — artifact→engine compat is ABSOLUTE: a GGUF pick never sees a vLLM
# slug; a safetensors repo never sees the llama.cpp family.  Tokens are the
# _canon_engine_family space (which collapses ik-llama + llamacpp to ONE
# "llama-cpp" family — both are GGUF engines, so the filter doesn't care;
# the display label uses the precise switch_engine / slug prefix instead).
_GGUF_ENGINE_FAMILIES = frozenset({"llama-cpp", "beellama"})
_SAFETENSORS_ENGINE_FAMILIES = frozenset({"vllm", "sglang"})
_TOPO_CARDS = {"single": 1, "dual": 2, "multi3": 3, "multi4": 4, "multi8": 8}
# The weights may claim at most this fraction of a topology's TOTAL VRAM in
# the DISPLAY filter — KV + runtime overhead need the rest.  Deliberately
# generous: the funnel only HIDES what clearly cannot fit; borderline stays
# visible and the real fit-check adjudicates.
_FUNNEL_WEIGHTS_VRAM_FRAC = 0.90


def funnel_slug_options(
    variants: list["VariantRow"],
    artifact_format: str,
    *,
    artifact_gb: Optional[float] = None,
    vram_gb: Optional[float] = None,
    gpu_count: Optional[int] = None,
) -> list["ProfileOption"]:
    """§2b-4/5 — the staged Bring funnel's slug options: EVERY catalog variant
    that passes the artifact→engine compat filter (the filter already shrinks
    the list, so no representative-collapsing here — distinct from
    :func:`profile_templates`, which stays the pre-inspect short list), labeled
    topology-FIRST (``topology/engine/model-quant · serving``) and sorted so
    all models under the same topology/engine appear together.

    Topology floor (maintainer rule, 2026-07-05): when the selected artifact's
    size is known, HIDE topologies whose total VRAM can't hold the weights
    (``artifact_gb > cards × vram_gb × 0.90``) — a 34G Q8 never shows single-
    card slugs on a 24G card.  One-directional by design: larger topologies
    are NEVER hidden (running a small quant across more GPUs for KV/concurrency
    is legitimate).  Topologies needing more cards than the rig has are hidden
    too.  Unknown sizes/rig → no floor (never guess-hide)."""
    fams = (
        _GGUF_ENGINE_FAMILIES if artifact_format == "gguf"
        else _SAFETENSORS_ENGINE_FAMILIES
    )
    raw: list[tuple[str, str, ProfileOption]] = []
    seen: set[str] = set()
    for row in variants:
        slug = (getattr(row, "slug", "") or "").strip()
        if not slug or slug in seen:
            continue
        family = _canon_engine_family(getattr(row, "engine", "") or "")
        if family not in fams:
            continue
        topo = _variant_topology(row) or ""
        cards = _TOPO_CARDS.get(topo)
        if cards is not None:
            if gpu_count is not None and cards > gpu_count:
                continue  # the rig can't host this topology at all
            if (
                artifact_gb is not None
                and vram_gb is not None
                and artifact_gb > cards * vram_gb * _FUNNEL_WEIGHTS_VRAM_FRAC
            ):
                continue  # weights alone exceed the topology's VRAM — floor
        seen.add(slug)
        model = (getattr(row, "model", "") or "").strip() or "—"
        quant = variant_quant(row) or ""
        # basename stem ONLY — some registry rows carry a subpath in `file`
        # (dogfood r2: `dual/piehsoft-q6k/mtp.yml` rendered a duplicated tail)
        stem = (getattr(row, "file", "") or "").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        # Display engine = the PRECISE token (switch_engine, else the slug's
        # own prefix) — the canon family is filter-only (it can't tell
        # ik-llama from llamacpp, which the label must).
        eng = (
            (getattr(row, "switch_engine", "") or "").strip()
            or slug.split("/", 1)[0]
        )
        tail = f"{model}-{quant}" if quant else model
        label = f"{topo or '—'}/{eng}/{tail}"
        # Spec-dec facet (the Catalog Spec Dec column, mirrored into the funnel —
        # a producer picks partly by which drafter a candidate enables).  Folded
        # into the LABEL, not just appended, so two slugs identical on
        # topology/engine/quant but differing only by drafter (e.g. fp8-mtp vs a
        # no-drafter fp8) get disambiguated by `· MTP` instead of falling to the
        # serving-stem tail.  Skipped for no-drafter slugs (keeps them clean).
        spec = _spec_token(getattr(row, "drafter", ""),
                           getattr(row, "spec_method", ""))
        if spec:
            label = f"{label}  ·  {spec}"
        status = (getattr(row, "status", "") or "").strip().lower()
        raw.append((label, stem, ProfileOption(label=label, slug=slug, topology=topo or "—", status=status)))
    # §2b dogfood r2 (maintainer): the label is topology/engine/model-quant
    # (+ the spec-dec facet above) — a serving-stem tail duplicated the path axes
    # and read as a second slug.  The stem is appended SOLELY to disambiguate
    # genuine collisions that survive even the spec facet (two slugs sharing all
    # axes AND drafter, e.g. fp8-mtp vs turbo).
    counts: dict[str, int] = {}
    for label, _stem, _o in raw:
        counts[label] = counts.get(label, 0) + 1
    out = [
        ProfileOption(
            label=(f"{label}  ·  {stem}" if (counts[label] > 1 and stem) else label),
            slug=o.slug, topology=o.topology, status=o.status,
        )
        for (label, stem, o) in raw
    ]
    out.sort(key=lambda o: (_TOPO_ORDER.get(o.topology, 99), o.label))
    return out


def funnel_recommended(
    options: list["ProfileOption"], defaults: Optional[list[dict]] = None
) -> Optional[str]:
    """§2b follow-up (live dogfood 2026-07-05): the funnel surfaces ONE
    visible recommendation — the old rig-topology default picked a DUAL slug
    for a 5 GiB gguf on a 2-card rig, which reads as 'the UI wants me on two
    cards'.  Rule: the SMALLEST fitting topology wins (options are already
    size-floored + topology-sorted, so that's the first group — the cheapest
    config that holds the artifact); within it, prefer the registry's own
    curated default for the (family, topology), else the first functional-
    status option, else the group's first.  Pure."""
    if not options:
        return None
    topo = options[0].topology
    group = [o for o in options if o.topology == topo]
    curated = _curated_default_map(defaults)
    for o in group:
        prefix = o.slug.split("/", 1)[0]
        fam = _canon_engine_family(prefix) or prefix
        if curated.get((fam, topo)) == o.slug:
            return o.slug
    for o in group:
        if _status_is_functional(o.status):
            return o.slug
    return group[0].slug


def _curated_default_map(
    defaults: Optional[list[dict]],
) -> dict[tuple[str, str], str]:
    """Project the registry's top-level ``defaults`` array (from
    ``registry-emit.sh --json``) down to ``{(family, topology): slug}`` — the
    registry's OWN curated recommendation per (engine-family, topology).  Engine
    is collapsed to a FAMILY (so ``vllm`` covers vllm-stable / vllm-gemma-stable),
    matching :func:`profile_templates`' grouping.  Empty when ``defaults`` is
    absent (the raw-tab fallback load path doesn't carry it) — callers then fall
    back to the status floor.  Pure."""
    out: dict[tuple[str, str], str] = {}
    for d in defaults or []:
        engine = (d.get("engine") or "").strip()
        topo = (d.get("topology") or "").strip() or "—"
        slug = (d.get("slug") or "").strip()
        if not slug:
            continue
        family = _canon_engine_family(engine) or (engine or "—")
        out.setdefault((family, topo), slug)
    return out


def profile_templates(
    variants: list["VariantRow"],
    defaults: Optional[list[dict]] = None,
) -> list["ProfileOption"]:
    """#6 — derive the profile-template dropdown options from the loaded variants.

    FIX 2 (maintainer directive) — ONE representative option per UNIQUE
    (engine-FAMILY, topology) pair — a short curated list (~7-12 entries), NOT one
    per slug.  The maintainer's call: "profile-like was meant to have only the
    unique and latest engine/topology composes and not all the list."  The escape
    hatch (a trailing "✎ custom slug…" sentinel + companion Input) keeps every
    other registry slug reachable, so the short dropdown doesn't strand them.

    Grouping is by canonical engine FAMILY (``_canon_engine_family``) so
    ``vllm-stable`` and ``vllm-gemma-stable`` collapse to ONE "vllm" per topology
    (otherwise "vllm / dual" would appear twice).

    **Representative resolution (FIX-2 status-aware — the earlier rule was
    status-BLIND, so 4 of 7 reps were non-functional, e.g. (vllm, single) →
    vllm/vibethinker-3b-single [incubating]).** Per (family, topology), in order:
      a. the slug literally named ``<family>/<topology>`` if present (the
         canonical/recommended template, e.g. ``vllm/dual``);
      b. else the registry's curated ``defaults`` slug for that (family,
         topology) if available (its literal recommendation — exactly the
         "latest/recommended" the maintainer wants);
      c. else the LAST variant in registry order whose status is FUNCTIONAL
         (production / ⚠️ caveats);
      d. else ``slugs[-1]`` — the group is ENTIRELY non-functional (e.g.
         (vllm, multi4) and (beellama, dual) on the live registry: every member
         is experimental), so there is no functional rep to choose; the escape
         hatch still reaches every member.

    Sorted by (topology order, family).  ``topology`` + the chosen slug's
    ``status`` are carried THROUGH on the option (status feeds the default
    picker's floor).  Pure — no I/O."""
    curated = _curated_default_map(defaults)
    # Group by (family, topology), preserving registry order within each group.
    groups: "OrderedDict[tuple[str, str], list[tuple[str, str]]]" = OrderedDict()
    for row in variants:
        engine = (getattr(row, "engine", "") or "").strip()
        slug = (getattr(row, "slug", "") or "").strip()
        if not slug:
            continue
        family = _canon_engine_family(engine) or (engine or "—")
        topo = _variant_topology(row) or "—"
        status = (getattr(row, "status", "") or "").strip().lower()
        groups.setdefault((family, topo), []).append((slug, status))
    out: list[ProfileOption] = []
    for (family, topo), members in groups.items():
        slugs = [s for (s, _st) in members]
        status_by_slug = {s: st for (s, st) in members}
        canonical = f"{family}/{topo}"
        if canonical in slugs:
            rep_slug = canonical                                  # (a) literal
        elif curated.get((family, topo)) in status_by_slug:
            rep_slug = curated[(family, topo)]                    # (b) curated default
        else:
            functional = [s for (s, st) in members if _status_is_functional(st)]
            rep_slug = functional[-1] if functional else slugs[-1]  # (c) / (d)
        rep_status = status_by_slug.get(rep_slug, "")
        # family + topology is the prominent, readable part; the chosen slug shows.
        label = f"{family} / {topo}  ·  {rep_slug}"
        out.append(
            ProfileOption(label=label, slug=rep_slug, topology=topo, status=rep_status)
        )
    out.sort(key=lambda o: (_TOPO_ORDER.get(o.topology, 99), o.label))
    return out


# Card counts the default path walks, smallest first.  Scanned from the registry
# 2026-09-08: single 34 · dual 52 · multi4 17 · multi8 9, and no multi3.  Since
# 2026-11-10 the only multi3 composes are QEngine's two (`qengine/qwen38-*-multi3`).
# Until 2026-11-13 multi3 was left out of this ladder because QEngine was PolyForm
# Noncommercial: once a multi3 slug was promoted, the rung would have made a
# non-commercial-licence slug every 3-card rig's default.  QEngine is MIT from 1.3.5.8
# (pinned 1.3.5.9 in #2014), so 3 cards now try multi3 first.  Both multi3 slugs are
# 🧪 / 🐣 today, so the status floor still lands a 3-card rig on a functional dual slug;
# a promoted multi3 slug becomes its default.
_TOPO_BY_CARDS: tuple[tuple[int, str], ...] = (
    (1, "single"), (2, "dual"), (3, "multi3"), (4, "multi4"), (8, "multi8"),
)


def _topology_ladder(num_gpus: int) -> list[str]:
    """Topologies to try for a rig with ``num_gpus`` cards, BEST FIT FIRST.

    The rule is *the largest topology that fits, then degrade*.  A topology needing
    MORE cards than the rig has cannot run at all; one needing fewer always can.  So
    3 cards → multi3, dual, single; 4 → multi4, multi3, dual, single; 8 → multi8,
    multi4, multi3, dual, single; 1 → single.

    Counts with no exact topology take the largest that fits rather than inventing a
    slug: **5-7 → multi4**.  (multi3 joined the ladder 2026-11-13, when QEngine, the
    only engine with multi3 slugs, became MIT: see `_TOPO_BY_CARDS`.)

    The DEGRADING half matters as much as the exact fit.  Before this, a ≥2-card rig
    asked only for "dual" and, when no dual option existed, fell through to "the first
    option" — which sorts by ``_TOPO_ORDER``, i.e. a SINGLE-card slug.  A 4-card rig
    with no multi4 default now lands on dual, which is both launchable and closer to
    the hardware, instead of a one-card slug chosen by sort order.
    """
    n = max(1, int(num_gpus or 1))
    fits = [topo for cards, topo in _TOPO_BY_CARDS if cards <= n]
    return list(reversed(fits)) or ["single"]


def default_profile_template(
    options: list["ProfileOption"], num_gpus: int
) -> Optional[str]:
    """A12 — pick the dropdown's default value for the rig's own topology.

    Rule (deterministic, meaningful): prefer the registry's CANONICAL slug for
    the rig topology — a slug literally named ``<engine>/<topo>`` (``vllm/multi4``
    on 4 cards, ``vllm/dual`` on 2, ``vllm/single`` on 1), preferring a
    ``vllm/``-prefixed slug; then any literal ``<engine>/<topo>`` slug; then any
    slug whose topology matches; finally the first option.  NEVER an arbitrary
    alphabetical (e.g. Gemma/beellama) slug.  Topology comes from the
    carried-through ``ProfileOption.topology`` — never re-derived from the label.

    The rig topology is the largest that FITS the card count, degrading when it has
    no option — see ``_topology_ladder``.

    **FIX 2 status floor — a Select default MUST be launchable.** The earlier
    rule returned the FIRST vllm-single option for a 1-card rig, which (since the
    reps were status-blind) was ``vllm/vibethinker-3b-single`` [incubating] — a 3B
    that needs ``--force`` to launch.  Now the picker is restricted to FUNCTIONAL
    options (production / ⚠️ caveats) FIRST; with the status-aware reps that lands
    the rig default on ``vllm/minimal`` for a single-card rig (the registry's own
    curated single default) and keeps ``vllm/dual`` for ≥2 cards.  Only if NO
    functional option exists at all does it fall back to the prior order over the
    full option set — and the return is ALWAYS one of ``options`` (a Select can't
    default to an absent value)."""
    if not options:
        return None
    # ≥4-card rigs (#David412, 2026-09-08): this asked only for "single" or "dual",
    # so a 4- or 8-GPU rig was offered DUAL templates and the multi4/multi8 slugs it
    # actually wanted were reachable only through the custom escape hatch.  The
    # ladder is best-fit-first with degradation — see _topology_ladder.
    ladder = _topology_ladder(num_gpus)

    def _pick(pool: list["ProfileOption"], want: str) -> Optional[str]:
        """The original topology-preference order, applied to a pre-filtered
        option pool (functional-only, then the full set) for ONE topology."""
        same_topo = [o for o in pool if o.topology == want]
        # 1. the canonical vllm slug literally named "vllm/<topo>".
        canonical_vllm = f"vllm/{want}"
        for o in same_topo:
            if o.slug == canonical_vllm:
                return o.slug
        # 2. any slug literally named "<engine>/<topo>", vllm-prefixed first.
        literal = [o for o in same_topo if o.slug.endswith(f"/{want}")]
        for o in literal:
            if o.slug.startswith("vllm/"):
                return o.slug
        if literal:
            return literal[0].slug
        # 3. any slug of the right topology, vllm-prefixed first.
        for o in same_topo:
            if o.slug.startswith("vllm/"):
                return o.slug
        if same_topo:
            return same_topo[0].slug
        return None

    # Status floor: a functional default first.  Fall back to the full set, then
    # to the first option, so the return is always a real (selectable) value.
    #
    # ORDER MATTERS: the whole ladder is walked over the FUNCTIONAL pool before any
    # of it is walked over the full set.  A launchable dual slug beats an
    # incubating multi4 one on a 4-card rig — that is the FIX 2 status floor
    # (a Select default MUST be launchable), and degrading topology is the cheaper
    # concession of the two.
    functional = [o for o in options if _status_is_functional(o.status)]
    for pool in (functional, options):
        for want in ladder:
            hit = _pick(pool, want)
            if hit:
                return hit
    return functional[0].slug if functional else options[0].slug


def _set_select_options(
    select: "Select", options: list[tuple[str, str]], default: Optional[str]
) -> None:
    """Replace a Select's options and select ``default`` (or the first option).
    A pure widget update — no I/O.  Shared by Run · BYO and the producer ① Bring
    stage so both pick from the SAME registry-derived templates."""
    if not options:
        return
    values = {v for (_l, v) in options}
    chosen = default if (default in values) else options[0][1]
    # NICE-TO-HAVE 2 — suppress Select.Changed for this PROGRAMMATIC update so the
    # app-level on_select_changed only ever sees GENUINE user picks (set_options
    # momentarily selects the first option, which would otherwise false-flag the
    # "user touched the profile" guard and block the rig-default reapply).
    try:
        with select.prevent(Select.Changed):
            select.set_options(options)
            select.value = chosen
    except Exception:
        # Fallback (no prevent available): best-effort update without the guard.
        try:
            select.set_options(options)
            select.value = chosen
        except Exception:
            pass


# NOTE (R3b-2): _canon_engine_family / _bench_row_matches moved to data.py (pure)
# so the data layer's measure_vs_bar can reuse them without a services→app import
# cycle.  They are re-exported here (imported above) so existing app-level callers
# and tests that reference app._bench_row_matches keep working.


# ── Help modal ────────────────────────────────────────────────────────────────


class HelpScreen(ModalScreen):
    """Help overlay showing keybindings and current phase status."""

    DEFAULT_CSS = """
    HelpScreen {
        align: center middle;
    }
    /* Scrollable: one giant Static at height:auto clipped on <50-row terminals —
       the box now takes a fixed fraction of the screen and the body SCROLLS
       (content identical). */
    HelpScreen > Vertical {
        /* Fixed 76 on ANY terminal: on a wide screen the help wrapped and lost
           its indentation for no reason, on a narrow one it overflowed. */
        width: 100;
        max-width: 90%;
        height: 85%;
        max-height: 90%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    HelpScreen VerticalScroll {
        height: 1fr;
    }
    HelpScreen .help-title {
        text-style: bold;
        color: $accent;
        text-align: center;
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("question_mark", "dismiss", "Close"),
    ]

    # Surface-threaded: the LEAN help OMITS every producer-lane token (the [2]
    # Bring & Validate mode, [P] Promote, [v] Evaluate, the lane section) so it
    # shows only the consumer affordances (Run & Operate + share-back).  The FULL
    # (default) help INCLUDES the lane section.

    # The mode line: lean sees only the merged mode; full additionally sees [2].
    _MODE_LINE_CONSUMER = "  [cyan]1[/cyan]  Run & Operate"
    _MODE_LINE_PRODUCER = (
        "  [cyan]1[/cyan]  Run & Operate    "
        "[cyan]2[/cyan]  Bring & Validate"
    )

    # The producer Bring & Validate lane section — rendered ONLY on producer.
    _LANE_SECTION = """\
[bold]Bring & Validate[/bold] (producer lane — the ① → ⑤ pipeline)
  ① Bring:   [cyan]f[/cyan] search HF (fills the repo field)   fit-check an HF model   [cyan]s[/cyan] Continue → ② Serve (weights on disk)   [cyan]D[/cyan] download weights
  ①ᴋ Bring:  paste a COMPOSE PATH (*.yml) instead of a repo → Route-K: serves YOUR file, ⑤ registers it (no download, no HF call)
  ② Serve:   [cyan]⏎[/cyan]/[cyan]g[/cyan] serve untested (Route-C = your weights · else catalog reproduction)
  ③ Gate:    [cyan]⏎[/cyan] launch validation step (gated)   [cyan]F[/cyan] full battery report.sh --full (~43-min · confirm · uses serving model)   [cyan]K[/cyan] boot-log KV back-solve vs kv-calc (read)
  ④ Measure: [cyan]⏎[/cyan] open report   [cyan]m[/cyan] vs catalog bar (read)   [cyan]s[/cyan] submit to localmaxxing (gated · never auto)
  ⑤ Promote:  [cyan]P[/cyan] scaffold the registry entry — slug + port are yours to edit; ⏎ writes the LOCAL layer (confirm-gated)
  [cyan]v[/cyan] ▸ Evaluate via c3t [yellow](confirm-gated · RUNS against the serving model)[/yellow]
  [cyan]Ctrl+n[/cyan] New bring — clear ①/② state and start over
  Happy path: [cyan]2[/cyan] → paste repo → Inspect → Fit-check → [cyan]D[/cyan]? → [cyan]s[/cyan] → ⏎ Serve → ③ Gate → ④ Measure → [cyan]P[/cyan]
"""

    def __init__(self, *, surface: str = "consumer", **kwargs):
        super().__init__(**kwargs)
        self._surface = surface if surface in ("consumer", "producer") else "consumer"

    @property
    def help_text(self) -> str:
        producer = self._surface == "producer"
        mode_line = self._MODE_LINE_PRODUCER if producer else self._MODE_LINE_CONSUMER
        parts: list[str] = [
            "[bold]Keybindings[/bold]",
            "",
            mode_line,
            "  [cyan]r[/cyan]  Refresh (re-reads the live data layer for the active mode)",
            "  [cyan]/[/cyan]  Filter (Catalog tab)",
            "  [cyan]e[/cyan]  Explain selected slug (Catalog tab — incl. cross-rig benchmarks)",
            "  [cyan]⏎[/cyan]  Primary action (serve / switch scene / run step / open report)",
            "  [cyan]?[/cyan]  This help        [cyan]q[/cyan]  Quit",
            "",
            # A5: the navigation keys that are otherwise undiscoverable — the
            # sub-tab cycle has show=False bindings (so it never reaches the
            # footer) and [C] (the lean toggle) is show=False too.  This help is
            # their ONLY teaching surface; surface BOTH on lean AND full ([C] is
            # always-on — a lean-view user needs it to restore the full view).
            "[bold]Navigation[/bold]",
            "  [cyan]\\[[/cyan] / [cyan]][/cyan]  previous / next sub-tab (the only no-mouse tab move)",
            "  [cyan]Tab[/cyan]      cycle focus (tables · inputs · the footer keys)",
            "  [cyan].[/cyan]        toggle the left rail (Modes + Estate) — full-width content",
            "  [cyan]C[/cyan]        toggle lean view (hide / restore the Bring & Validate mode)",
            "  [cyan]Ctrl+p[/cyan]   command palette — fuzzy-search + run any action",
            "  [cyan]S[/cyan]        download Settings — model dir (where weights live) + HuggingFace token",
            "  [cyan]Y[/cyan] / right-click  copy the highlighted slug / open report / selection to the clipboard",
            "  [dim]    (for arbitrary on-screen text: Shift-drag — or Option-drag on macOS — to use the[/dim]",
            "  [dim]     terminal's OWN selection, bypassing the app's mouse capture, then your terminal's copy)[/dim]",
            "  [cyan]Shift+←/→[/cyan] page-scroll a wide table sideways (faster than the ←/→ column cursor)",
            "",
            "[bold]Run & Operate · Catalog[/bold]",
            "  [cyan]⏎[/cyan] serve selected slug (reconcile-gated confirm; F to Force the teardown) — the card shows where its weights are; x removes them",
            "  [cyan]e[/cyan] explain   [cyan]i[/cyan] model info (metadata popup for the selected slug)",
            "  [cyan]E[/cyan] launch settings — what the slug's next launch uses, per-slug edits, a running container's drift",
            "  [cyan]V[/cyan] steering — a QEngine slug's steering vectors (refusal removal, off by default): use, turn off, download, remove",
            "  [cyan]W[/cyan] weights folders — where the slug's weights are, who shares them; x removes them (dry run first)",
            "  [cyan]O[/cyan] ▸ Optimize for my card (kv-calc recs, advisory)",
            # These six are show=False bindings whose ONLY other teaching surface
            # is the pane's own hint line — which is itself clipped on a narrow
            # terminal.  Help is where they have to be findable.
            "  [cyan]\\ [/cyan]model scope (dropdown)   [cyan]/[/cyan] filter   "
            "[cyan]s[/cyan] sort — group-by-model → TPS ↓ → GB ↑ → ctx ↓",
            "  [cyan]h[/cyan] reveal 🗑️ deprecated + hardware-incompatible slugs and those needing more GPUs than this rig   "
            "[cyan]w[/cyan] downloaded-only (on by default; remembered)",
            "  [cyan]|[/cyan] columns picker (show/hide + reorder; persisted)   "
            "[cyan]u[/cyan] copy the serving API URL",
            "",
            "[bold]Run & Operate · Orchestration[/bold]",
            "  [cyan]⏎[/cyan] switch scene   [cyan]k[/cyan] stop THIS model   [cyan]b[/cyan] restart serving   [cyan]n[/cyan] switch model (→ Catalog tab)   (writes gated)",
            "  [cyan]o[/cyan] stop ALL (tears down the whole estate)   [cyan]c[/cyan] power cap… (default 230W / clear / custom W)   (all gated)",
            "  [cyan]N[/cyan] new pod (run several models on GPU subsets — name · slug · GPU set, fit-checked + gated)",
            "[bold]Run & Operate · Containers[/bold]",
            "  [cyan]l[/cyan] logs   [cyan]t[/cyan] top   [cyan]c[/cyan] compose   [cyan]f[/cyan] follow (arm/pause the live tail)   (all read)",
            "  [cyan]s[/cyan] restart · start if stopped   [cyan]x[/cyan] stop   [cyan]X[/cyan] rm   (writes gated)",
            "[bold]Run & Operate · Doctor[/bold]  — is it serving correctly?",
            "  [cyan]y[/cyan] health (read)   [cyan]v[/cyan] verify   [cyan]V[/cyan] verify-full   [cyan]R[/cyan] report   [cyan]F[/cyan] report --full   [cyan]w[/cyan] power-cap sweep (gated)",
        ]
        # Producer-only lane section — OMITTED on the lean surface (clean help).
        if producer:
            parts.append(self._LANE_SECTION.rstrip("\n"))
        parts.extend([
            "",
            "[bold]Share back[/bold] (Run & Operate — lightweight, no surface switch)",
            "  [cyan]R[/cyan] rig report — paste-ready rig/bench snapshot (read · no network)",
            "  [cyan]B[/cyan] submit bench — submit the latest benched result (gated · never auto)",
            "  [cyan]![/cyan] report a problem — paste-ready issue from the failure context (read · surfaced at a failed serve)",
            "",
            "[bold]Safety — the reconcile gate[/bold]",
            "",
            "  Every write (serve, scene-switch, estate-down, container restart/stop/rm,",
            "  power-cap, cap-sweep, submit-bench) goes through a confirm modal.  GPU-claiming",
            "  writes re-run a FRESH detect immediately before executing and refuse if a",
            "  running container / busy GPU / active estate claim would collide; the modal",
            "  shows exactly what a write would tear down.  Validation launches and the",
            "  outward submit are heavy / network — confirmed, never auto-fired.  Nothing is",
            "  ever forced silently — F surfaces the override with its reason.",
            "",
            "[bold]Status glyphs[/bold]",
            "",
            "  ✅ production   [orange1]✔[/orange1] caveats   🧪 experimental",
            "  🐣 incubating  👀 preview   🚧 upstream-gated   🚫 deprecated",
            "  [cyan]★[/cyan] registry default for this model × topology   👤 shape-match serving guess",
            "",
            "[bold]Spec Dec column[/bold] (default drafter)",
            "",
            "  MTP built-in head · MTP·gguf ext GGUF drafter · MTP·asst ext assistant",
            "  DFlash ext drafter · ngram · — none",
            "",
            "[bold]Fit glyphs (local card)[/bold]",
            "",
            "  ● fits-clean   ◐ fits-constrained   ○ won't-fit   · skip / unknown",
            "",
            "[bold]Mouse & copy[/bold]",
            "",
            "  click row = select + preview   double-click row = model info (\\[i])",
            "  click column header = column picker ([|])",
            "  \\[Y] copies the context-relevant text (OSC52 — needs an OSC52 terminal;",
            "  works over SSH). To drag-select raw text, hold SHIFT while dragging —",
            "  the terminal bypasses the app's mouse capture and selects natively.",
         ])
        return "\n".join(parts)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("club3090 cockpit — Help", classes="help-title")
            with VerticalScroll():
                yield Static(self.help_text)

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Run · Catalog ─────────────────────────────────────────────────────────


# Catalog model-scope dropdown — a "model name only" filter (toggle-hidden, [\\]).
# The model→slugs grouping the flat variant table drops is restored ALWAYS by the
# table's "model" column + group-by-model sort (the switch.sh --list view); this
# dropdown just narrows to one model.  The sentinel = "no scope" (all lanes show).
_ALL_MODELS_VALUE = "__all_models__"
_ALL_MODELS_LABEL = "All models"


class CatalogTable(DataTable):
    """Catalog DataTable whose click-on-ALREADY-highlighted-row inspects.

    Stock DataTable posts RowSelected when a click lands on the highlighted
    row, and the app routes RowSelected → primary action (⏎ = serve confirm).
    For a mouse-driven "look at this row again" gesture that is a mis-click
    trap: users clicking to inspect get a serve dialog.  This subclass
    intercepts exactly that case and posts HighlightClicked instead; the app
    opens the model-info popup ([i] twin).  Serving stays keyboard-first
    (⏎ / [s] / buttons).  Clicks on non-highlighted rows keep the stock
    move-cursor behavior."""
    # Row-cursor mode makes stock ←/→ a column-crawl with no visible effect
    # (one invisible cell per press — the "slow horizontal scroll" complaint).
    # Rebind them to the SAME animated page-scroll as shift+←/→; the whole-row
    # highlight loses nothing. Subclass BINDINGS replace the stock key map for
    # these keys (most-derived wins), ↑/↓ row navigation is untouched.
    BINDINGS = [
        Binding("right", "page_right", "Scroll ▶", show=False),
        Binding("left", "page_left", "Scroll ◀", show=False),
    ]

    def action_page_right(self) -> None:
        self.app._hscroll(1)

    def action_page_left(self) -> None:
        self.app._hscroll(-1)

    async def _on_mouse_scroll_right(self, event) -> None:
        """Horizontal trackpad/touchpad pan (terminals that deliver it — bare
        ghostty does, zellij's passthrough is unreliable): animated page-scroll.
        prevent_default() halts the MRO walk so the stock handler (which would
        ignore the event anyway) doesn't also run."""
        event.stop()
        event.prevent_default()
        self.app._hscroll(1)

    async def _on_mouse_scroll_left(self, event) -> None:
        event.stop()
        event.prevent_default()
        self.app._hscroll(-1)

    class HighlightClicked(Message):
        """A click landed on the currently-highlighted row (inspect intent)."""

        def __init__(self, table: "CatalogTable") -> None:
            super().__init__()
            self.table = table

    async def _on_click(self, event: Click) -> None:
        """Intercept ONLY the click-on-highlighted-row case.

        ⚠️ Textual dispatches private `_on_click` handlers from EVERY class in
        the MRO that defines one (message_pump._get_dispatch_methods has no
        first-hit-wins for naming-convention handlers) — so calling super()
        here would run the stock handler a SECOND time, whose highlight_click
        check then sees the cursor we just moved and posts RowSelected (the
        serve-confirm mis-click trap this class exists to fix).  Instead:
        handle the highlight-click case and prevent_default() — which halts
        the MRO walk before DataTable._on_click — and for every other case do
        NOTHING so the stock handler runs untouched."""
        meta = getattr(event.style, "meta", {}) or {}
        if "row" not in meta or "column" not in meta:
            return
        if self.show_header and meta["row"] == -1:
            return  # header clicks → stock HeaderSelected path
        if not (self.show_cursor and self.cursor_type != "none"):
            return
        try:
            clicked = Coordinate(int(meta["row"]), int(meta["column"]))
        except Exception:
            return
        if clicked == self.cursor_coordinate:
            event.stop()
            event.prevent_default()
            self.post_message(self.HighlightClicked(self))


class CatalogPane(Container):
    """Catalog tab: DataTable populated from the enriched registry catalog."""

    DEFAULT_CSS = """
    CatalogPane {
        height: 1fr;
    }
    CatalogPane #catalog-status {
        /* `width: auto` computed a 112-col region against a 46-col viewport, so
           the line was truncated horizontally at every realistic width — the
           "run bench.sh / quality-test.sh" nudge never finished rendering below
           ~170 cols.  1fr + auto height makes it wrap instead of vanish. */
        width: 1fr;
        height: auto;
        color: $text-muted;
        padding: 0 1;
    }
    CatalogPane #catalog-model-select {
        height: 3;
        width: 1fr;
        margin: 0 1;
        display: none;
    }
    CatalogPane #catalog-model-select.visible {
        display: block;
    }
    CatalogPane #catalog-filter {
        height: 3;
        display: none;
        margin: 0 1;
    }
    CatalogPane #catalog-filter.visible {
        display: block;
    }
    CatalogPane DataTable {
        height: 1fr;
        /* The table is the pane.  With `height: 1fr` alone it lost every row to
           its auto-height siblings (status / preview / hint) plus the 12-row
           #serve-live that appears after a Start: at 80x24 it collapsed to
           height 1 — not even the header — so starting a model made the list
           you started it from vanish.  Floor it; the preview strip already has
           `overflow-y: auto` and is the right thing to squeeze. */
        min-height: 6;
    }
    CatalogPane #catalog-preview {
        height: auto;
        /* F2 — the border eats 2 rows, so max-height 6 capped content at 4
           lines and a WRAPPING caveat line clipped (the dual-fast case).
           8 fits the 3 base lines + a caveat wrapped to 2-3; anything
           pathological scrolls instead of silently clipping. */
        max-height: 8;
        overflow-y: auto;
        border: solid $primary;
        padding: 0 1;
        margin: 0 1;
        color: $text;
    }
    CatalogPane #catalog-hint {
        /* This one IS in the app-level `width: 1fr` list, so it wraps — but
           `height: 1` then clipped every wrapped row but the first.  At 80 cols
           that cut the line at "[c]", so `[s] sort` and `[|] columns` never
           rendered at ANY width below ~159.  Those two keys have no other
           teaching surface, which is why they read as nonexistent. */
        height: auto;
        color: $text-muted;
        padding: 0 1;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("Loading catalog…", id="catalog-status")
        # Model-scope dropdown — a "model name only" filter.  TOGGLE-HIDDEN like
        # the text filter ([\\] reveals it) so it stays out of the Tab/focus chain;
        # an always-visible focusable Select destabilised the suite.  The model
        # grouping is shown ALWAYS via the table's "model" column + group-by-model
        # sort (the switch.sh --list view); this dropdown is just the scope filter.
        # Seeded with "All models"; populate() refills it in registry order.
        yield Select(
            [(_ALL_MODELS_LABEL, _ALL_MODELS_VALUE)],
            id="catalog-model-select",
            value=_ALL_MODELS_VALUE,
            allow_blank=False,
        )
        yield Input(placeholder="filter slug / topology / engine / model / status… (space = AND)", id="catalog-filter")
        table: DataTable = CatalogTable(id="catalog-table", zebra_stripes=True)
        table.cursor_type = "row"
        yield table
        # #9/A8 — a compact preview strip for the highlighted row.  All LOCAL
        # reads off the CatalogEntry (status_note caveat + fit + ctx + measured
        # row) — the pick-decision input, updated on every cursor move (mirrors
        # the Operate·Containers·Config highlight pattern).  The full cross-rig
        # fold stays behind Explain ([e]).
        yield Static(
            "[dim]highlight a variant (move cursor) to preview it[/dim]",
            id="catalog-preview",
        )
        yield Label(
            "[dim]\\[\\] model   \\[/] filter   \\[⏎] serve   \\[c] compose   "
            "\\[e] explain   "
            "\\[s] sort   \\[|] columns[/dim]",
            id="catalog-hint",
        )

    def on_mount(self) -> None:
        table = self.query_one("#catalog-table", DataTable)
        # Fold 3: the TPS / 8-pack columns are OUR-RIG measurements (cross-rig
        # rows live in the explain drill-down) — label them so cross-rig ambiguity
        # is gone now that the standalone Benchmarks tab is retired.
        # The Fit column moved OUT of the table into the serve confirm pop-up (the
        # fit verdict is a pick-the-serve decision input, shown when you ⏎ a row).
        # Fit is STILL computed (it feeds the pop-up + the serving-row exemption);
        # it just no longer occupies a Catalog column.
        # Column budget, left→right: identity (model · slug) → config the user
        # picks by (provider · weights · GB · kv · act · spec) → money (ctx ·
        # TPS · 8pk) → topology/engine (largely slug-redundant, fold first on a
        # narrow terminal) → status.
        # #723 additions: `provider` (weights author/org, before weights), `GB`
        # (artifact size, before kv), `act` (activation compute format, before
        # spec) — provider/GB join from the enriched WeightsMeta, act from the
        # registry act_format facet (same plumbing as kv_format).
        # `spec` groups with weights/kv (the serving-config facets): which drafter
        # (MTP / MTP·gguf / MTP·asst / DFlash / — none) the slug enables by default.
        # Status is deliberately LAST: its glyph is the one emoji-width column, so
        # putting it at the tail means nothing follows it to misalign (belt +
        # braces with the VS16-free glyphs in _STATUS_GLYPH).
        # "(rig)" keeps the our-rig provenance at 4 chars ("our rig" cost 8 more).
        # #724: the header set is DYNAMIC — _CATALOG_COLUMNS order filtered by
        # the user's picker state ([|]), applied at launch from the persisted
        # "catalog_columns" settings key via apply_persisted_settings (an app
        # constructed directly — tests — starts canonical).
        # `width` folds the config/topology facets away on a narrow terminal —
        # but ONLY when there is no persisted [|] preference (see #22 above).
        self._col_order, self._col_hidden = _sanitize_catalog_columns(
            getattr(self.app, "catalog_columns_pref", None),
            width=getattr(getattr(self.app, "size", None), "width", None),
        )
        self._apply_columns_to_table(table)
        # Full enriched catalog, and the current filter substring.
        self._entries: list[CatalogEntry] = []
        self._filter: str = ""
        # Model-scope dropdown selection ("" = all models); AND-combined with _filter.
        self._model_filter: str = ""
        # [h] toggle: hide 🗑️ deprecated slugs by default (mirrors `switch.sh --list`).
        self._show_deprecated: bool = False
        # [w] toggle (#963): narrow to slugs whose weights are already on disk.
        # ON by default since 2026-10-05 (maintainer: pressing w on every launch
        # was the common path) and REMEMBERED — the last choice is persisted as
        # "catalog_downloaded_only" in c3-settings.json, read here from the app
        # attribute __main__ sets (a directly-constructed app starts ON). A rig
        # with NOTHING downloaded falls back to showing everything
        # (_downloaded_fallback), so a fresh install never opens on an empty list.
        _dl_pref = getattr(self.app, "catalog_downloaded_only_pref", None)
        self._downloaded_only: bool = _dl_pref if isinstance(_dl_pref, bool) else True
        # [s] sort cycle: group-by-model (default) → TPS ↓ → GB ↑ → ctx ↓.
        # Seeded from the persisted "catalog_sort" pref (same launch plumbing
        # as the [|] picker's "catalog_columns" — an app attribute the pane
        # reads on mount, so a directly-constructed app starts canonical).
        self._sort_mode: str = _sanitize_catalog_sort(
            getattr(self.app, "catalog_sort_pref", None)
        )
        # Distinct model names (registry order) backing the dropdown — refreshed on load.
        self._models: list[str] = []
        # N3: the slug currently live-serving (from the estate's matched_slug),
        # so its Run-catalog row carries a "● serving" badge.  "" → none serving.
        self._serving_slug: str = ""
        # F9: the match grade for _serving_slug ("identity" | "shape" | "").
        self._serving_confidence: str = ""
        # A6: live per-GPU free-VRAM (GB) from the last estate poll, used to
        # DOWNGRADE a "● fits-clean" glyph that would actually OOM right now (e.g.
        # GPU0 holding ComfyUI).  None → unknown (the fit column is then labelled
        # "vs empty card" so the glyph is never read as a live verdict).
        self._free_gb_by_index: Optional[dict[int, float]] = None
        # Download UX banner: a non-empty note (set by the app when the model dir
        # is unset / missing) is prepended to the status line so the user is
        # prompted to set it (\\[S]).
        self._model_dir_note: str = ""
        # Degraded-catalog notice (C6): a non-empty note means the --json emit
        # failed but the raw-tab fallback still produced rows — they render with
        # reduced columns and the reason shows as a yellow one-liner.
        self._degraded_note: str = ""
        # refresh_enriched() gate: no re-render before the first populate (the
        # status line still says "Loading catalog…") or over a hard load error.
        self._populated: bool = False
        self._load_error: str = ""

    # ── Column picker (#724) ─────────────────────────────────────────────────

    def _visible_columns(self) -> list[str]:
        return [k for k in self._col_order if k not in self._col_hidden]

    def _apply_columns_to_table(self, table: DataTable) -> None:
        table.clear(columns=True)
        table.add_columns(*[_CATALOG_HEADERS[k] for k in self._visible_columns()])

    def set_columns(self, order: list[str], hidden: list[str]) -> None:
        """Apply a new column order/visibility (the [|] picker result), persist
        it to c3-settings.json ("catalog_columns"), and re-render."""
        self._col_order, self._col_hidden = _sanitize_catalog_columns(
            {"order": list(order or []), "hidden": list(hidden or [])}
        )
        pref = {"order": list(self._col_order), "hidden": sorted(self._col_hidden)}
        try:
            setattr(self.app, "catalog_columns_pref", pref)  # in-session remounts
        except Exception:
            pass
        try:
            from .__main__ import load_settings, save_settings

            s = load_settings()
            s["catalog_columns"] = pref
            save_settings(s)
        except Exception:
            pass
        try:
            self._apply_columns_to_table(self.query_one("#catalog-table", DataTable))
            self._render_rows()
        except Exception:
            pass

    def open_columns_picker(self) -> None:
        """Open the [|] columns picker; applies via set_columns on ⏎."""
        def _done(res: Optional[dict]) -> None:
            if res:
                self.set_columns(res.get("order", []), res.get("hidden", []))

        try:
            self.app.push_screen(
                CatalogColumnsScreen(self._col_order, self._col_hidden), _done
            )
        except Exception:
            pass

    def on_data_table_header_selected(self, event) -> None:
        """Clicking the catalog table header opens the columns picker (#724)."""
        if getattr(getattr(event, "data_table", None), "id", "") == "catalog-table":
            self.open_columns_picker()

    # ── Sort cycle ([s]) ──────────────────────────────────────────────────────

    def _sorted_entries(self, entries: list[CatalogEntry]) -> list[CatalogEntry]:
        """Order the (already FILTERED) rows per the [s] cycle's active mode.
        "model" → the default stable group-by-model registry view; the measured
        modes rank GLOBALLY across models (a ranking, not a grouping).  Rows
        with no value for the active key (unmeasured / unjoined weights) sink
        to the bottom regardless of direction — an unknown is never "fastest"
        nor "smallest".  The sort is stable, so ties keep registry order."""
        if self._sort_mode == "model":
            return self._grouped_by_model(entries)
        keyf = {
            "tps": _sort_tps_value,
            "gb": _sort_gb_value,
            "ctx": _sort_ctx_value,
        }[self._sort_mode]
        reverse = self._sort_mode in ("tps", "ctx")
        present = [e for e in entries if keyf(e) is not None]
        absent = [e for e in entries if keyf(e) is None]
        return sorted(present, key=keyf, reverse=reverse) + absent

    def _sort_label(self) -> str:
        """The status-line label for the active sort mode ("" on the default)."""
        return dict(_CATALOG_SORTS).get(self._sort_mode, "")

    def cycle_sort(self) -> None:
        """[s] on Catalog — group-by-model (default) → TPS ↓ → GB ↑ → ctx ↓
        → back.  Persists the choice ("catalog_sort" in c3-settings.json, the
        same pattern as the [|] picker's "catalog_columns") and re-renders with
        the cursor preserved."""
        keys = [k for k, _ in _CATALOG_SORTS]
        self._sort_mode = keys[(keys.index(self._sort_mode) + 1) % len(keys)]
        try:
            setattr(self.app, "catalog_sort_pref", self._sort_mode)  # in-session remounts
        except Exception:
            pass
        try:
            from .__main__ import load_settings, save_settings

            s = load_settings()
            s["catalog_sort"] = self._sort_mode
            save_settings(s)
        except Exception:
            pass
        try:
            self.refresh_enriched()  # cursor-preserving re-render
        except Exception:
            self._render_rows()

    def set_model_dir_note(self, note: str) -> None:
        """Set/clear the model-dir banner (e.g. '⚠ model dir not found — [S]')."""
        new = (note or "").strip()
        if new != self._model_dir_note:
            self._model_dir_note = new
            try:
                self.refresh_enriched()
            except Exception:
                pass

    # ── data ────────────────────────────────────────────────────────────────────

    def populate(self, entries: list[CatalogEntry], error: Optional[str]) -> None:
        """Fill the table with enriched catalog entries."""
        status_label = self.query_one("#catalog-status", Label)
        table = self.query_one("#catalog-table", DataTable)

        self._populated = True
        if error and not entries:
            self._degraded_note = ""
            self._load_error = error
            self._entries = []
            table.clear()
            status_label.update(f"[red]Catalog error:[/red] {error}")
            table.add_row(*(["—"] * len(self._visible_columns())))
            return

        # Rows + a note = the degraded-catalog path: render the rows, surface
        # the note (yellow) on the status line instead of failing the pane.
        self._degraded_note = (error or "").strip() if entries else ""
        self._load_error = ""
        self._entries = list(entries)
        self._refresh_model_options()
        self._render_rows()


    def _refresh_model_options(self) -> None:
        """Refill the model-scope dropdown with the DISTINCT model names in
        registry order (first-seen — same source switch.sh --list groups by), an
        "All models" sentinel first.  Uses _set_select_options so the programmatic
        refill doesn't fire Select.Changed (which would re-trigger the filter).
        Preserves the current scope if that model still exists, else falls to All."""
        models: list[str] = []
        for e in self._entries:
            if e.model and e.model not in models:
                models.append(e.model)
        self._models = models
        options = [(_ALL_MODELS_LABEL, _ALL_MODELS_VALUE)] + [(m, m) for m in models]
        keep = self._model_filter if self._model_filter in models else _ALL_MODELS_VALUE
        if self._model_filter and self._model_filter not in models:
            self._model_filter = ""  # the scoped model vanished from the catalog
        try:
            _set_select_options(
                self.query_one("#catalog-model-select", Select), options, default=keep
            )
        except Exception:
            pass

    def _render_rows(self) -> None:
        status_label = self.query_one("#catalog-status", Label)
        table = self.query_one("#catalog-table", DataTable)
        table.clear()

        rows = self._filtered_entries()
        serving = (self._serving_slug or "").strip()
        # ★ default marker (C6): the registry's curated default slug(s) for each
        # (model, topology) — from CockpitData.catalog_defaults (the --json
        # `defaults` array).  A row whose slug is one of them gets a star.
        try:
            defaults = getattr(self.app._data, "catalog_defaults", None) or []
        except Exception:
            defaults = []
        default_slugs = {
            str(d.get("slug")) for d in defaults if isinstance(d, dict) and d.get("slug")
        }
        prev_model: Optional[str] = None  # blank-on-repeat → the switch.sh --list grouped look
        for e in rows:
            # Per-rig honesty (c3): the perf columns (TPS / 8pk) show THIS RIG's
            # OWN measured numbers — the #249 corpus written by the user's
            # bench.sh / quality-test.sh — with the shipped baseline demoted to
            # a dim, labelled reference line ("… base"). "(rig)" must mean the
            # user's rig, so an unmeasured slug renders the ⏵ run bench nudge;
            # baseline-only rows keep that nudge render — the baseline never
            # masquerades as a column number.
            tps = _rig_tps_cell(e)
            # N3: mark the live-serving row so the running model is visible at a
            # glance in Run.  Driven by the estate's matched_slug.
            slug_cell = e.slug
            is_default_row = e.slug in default_slugs
            if is_default_row:
                slug_cell = f"[cyan]★[/cyan] {slug_cell}"
            is_serving_row = bool(serving and e.slug == serving)
            if is_serving_row:
                if (self._serving_confidence or "") == "shape":
                    # F9: port/substring match — what's serving merely has this
                    # row's SHAPE (its port / a name fragment); it is NOT verified
                    # to BE this slug.  Never claim "serving" for a guess.
                    slug_cell = f"[yellow]👤[/yellow] {e.slug} [yellow]port in use[/yellow]"
                else:
                    slug_cell = f"[green]●[/green] {e.slug} [green]serving[/green]"
            else:
                # Download UX — a glyph for the on-disk state: ⏳NN% downloading,
                # ⬇ absent (not downloaded), ⚠ partial.  present/unknown → clean.
                dg = _weights_glyph(e)
                if dg:
                    slug_cell = f"{dg} {e.slug}"
            # Model cell — in the DEFAULT group-by-model mode it shows on the
            # FIRST row of each model group only (rows are grouped by model,
            # registry order), blank on the repeats → the switch.sh --list
            # "model header, then its slugs" look.  In a sorted ([s]) mode rows
            # rank globally across models, so blank-on-repeat would strip most
            # rows of their identity — every row names its model there.
            if self._sort_mode == "model":
                model_cell = f"[cyan]{e.model}[/cyan]" if e.model != prev_model else ""
            else:
                model_cell = f"[cyan]{e.model}[/cyan]"
            prev_model = e.model
            # The fit glyph is NO LONGER a Catalog column (it moved into the serve
            # confirm pop-up — see ConfirmActionScreen._render_serve_card).  Fit is
            # STILL computed here for the serving-row exemption + the pop-up; we
            # just don't emit a fit cell.
            # #724: build the FULL cell set once, emit in the user's column
            # order/visibility (keys = _CATALOG_COLUMNS keys).
            cells = {
                "model": model_cell,
                "slug": slug_cell,
                "provider": _provider_label(e),
                "weights": _weights_label(e),
                "gb": _size_label(e),
                "kv": _kv_label(e),
                "act": _act_label(e),
                "offload": _offload_label(e),
                "host_ram": _host_ram_label(e),
                "spec": _spec_label(e),
                "ctx": e.ctx_label or "—",
                "tps": tps,
                # per-rig: the user's own 8-pack (from quality-test.sh → corpus)
                # over a dim baseline reference; "—" when their bench ran
                # without the quality battery.
                "8pk": _rig_8pk_cell(e),
                "topo": e.topology,
                "engine": e.engine,
                "status": Text.from_markup(_status_glyph(e.status)),
            }
            table.add_row(*(cells[k] for k in self._visible_columns()))

        banner = ""
        if self._degraded_note:
            banner += f"[yellow]{self._degraded_note}[/yellow]  ·  "
        if self._model_dir_note:
            banner += f"[yellow]{self._model_dir_note}[/yellow]  ·  "
        # Surface an active model scope (dropdown) the same way the text filter is shown.
        scope = f"model: [cyan]{self._model_filter}[/cyan]  ·  " if self._model_filter else ""
        # [h] hint: N 🗑️ deprecated + M hardware-incompatible slugs hidden
        # (both 0 when revealed — one toggle, one bucket).
        dep_n = self._deprecated_hidden_count()
        inc_n = self._incompatible_hidden_count()
        gpu_n = self._gpu_hidden_count()
        _hidden_bits = []
        if dep_n:
            _hidden_bits.append(f"+{dep_n} deprecated")
        if inc_n:
            _hidden_bits.append(f"+{inc_n} incompatible-hw")
        if gpu_n:
            _hidden_bits.append(f"+{gpu_n} need more GPUs")
        dep_note = (
            f"  ·  [dim]{' · '.join(_hidden_bits)} hidden — h[/dim]"
            if _hidden_bits else ""
        )
        # [w] gets its OWN hint, not a third bit in the [h] list: it is a
        # separate toggle, so folding it in would tell the user to press h to
        # reveal rows that only w can bring back (#963).
        #
        # The hint renders in BOTH states, which is what makes the toggle
        # discoverable at all — [h] gets this for free (it always has deprecated
        # rows to report), but an OFF [w] with nothing on screen is invisible:
        # there is no way to learn the filter exists without already knowing.
        #   OFF → "+N not on disk — w"   (an invitation to narrow)
        #   ON  → "downloaded only (+N hidden) — w"  (state + how to undo)
        abs_n = self._absent_count_in_pool()
        if self._downloaded_only and self._downloaded_fallback():
            dep_note += "  ·  [dim]nothing downloaded yet — showing all — w[/dim]"
        elif self._downloaded_only:
            dep_note += (
                f"  ·  [dim]downloaded only (+{abs_n} not on disk hidden) — w[/dim]"
                if abs_n else "  ·  [dim]downloaded only — w[/dim]"
            )
        elif abs_n:
            dep_note += f"  ·  [dim]+{abs_n} not on disk — w[/dim]"
        # [s] sort state: shown ONLY when a non-default mode is active (the
        # default group-by-model view needs no announcement), same visibility
        # rule as the filter tail below.
        sort_note = (
            f"  ·  [dim]sort: {self._sort_label()}[/dim]"
            if self._sort_mode != "model" else ""
        )
        if self._filter or self._model_filter:
            tail = f"  ·  filter: {self._filter!r}" if self._filter else ""
            status_label.update(
                f"{banner}{scope}{len(rows)} / {len(self._entries)} variants{tail}{sort_note}{dep_note}"
            )
        else:
            # Per-rig honesty: the TPS/8pk columns are THIS RIG's own measured
            # numbers. A "⏵ run bench" cell means the rig hasn't measured that
            # slug yet — run bench.sh / quality-test.sh to fill it. The shipped
            # baseline "bar" appears only as a dim "base" reference UNDER the
            # user's numbers, and lives in full in the slug detail panel — it
            # never masquerades as this rig's number.
            nudge_note = (
                "  ([dim]⏵ run bench = not measured on this rig yet — run "
                "bench.sh / quality-test.sh[/dim])"
            )
            status_label.update(
                f"{banner}{len(self._entries)} variants loaded from registry{nudge_note}{sort_note}{dep_note}"
            )

        # #9/A8 — keep the preview strip in sync with the cursor after a (re-)render
        # (enrichment mutates fit/measurement in place; the preview must reflect it).
        try:
            self.render_preview(self.selected_entry())
        except Exception:
            pass

    def refresh_enriched(self) -> None:
        """Re-render after background enrichment mutated the shared entries in
        place (fit / measurement), preserving the cursor row + active filter.

        A no-op before the first populate and over a hard load error: the
        early GPU-count sync and the Operate poll both call this, and a
        re-render there would replace "Loading catalog…" / the red error with
        "0 variants loaded"."""
        if not self._populated or self._load_error:
            return
        table = self.query_one("#catalog-table", DataTable)
        saved = table.cursor_row
        self._render_rows()
        if table.row_count:
            try:
                table.move_cursor(row=max(0, min(saved, table.row_count - 1)))
            except Exception:
                pass

    def set_serving_slug(self, slug: str, confidence: str = "") -> None:
        """N3: set (or clear, with "") the live-serving slug + re-render so the
        Run-catalog row badge stays fresh.  Cheap: only re-renders when the slug
        actually changed (so the periodic Operate poll doesn't churn the Run
        table on every tick).  Cursor + filter preserved via refresh_enriched.

        F9: ``confidence`` is the match grade ("identity" | "shape" | "") — a
        shape match renders the row badge as a guess, never as "serving"."""
        new = (slug or "").strip()
        new_conf = (confidence or "").strip()
        if new == (self._serving_slug or "").strip() and new_conf == (
            self._serving_confidence or ""
        ):
            return
        self._serving_slug = new
        self._serving_confidence = new_conf
        # Re-render only if rows are present (mount-order safe).
        if self._entries:
            self.refresh_enriched()

    def set_live_free_vram(self, free_gb_by_index: Optional[dict[int, float]]) -> None:
        """A6: feed the live per-GPU free-VRAM (GB) from the estate poll so the
        fit column reflects what actually fits RIGHT NOW.  Re-renders only when
        the value meaningfully changed (so the periodic Operate poll doesn't churn
        the Run table every tick).  Cursor + filter preserved via refresh_enriched."""
        new = free_gb_by_index or None

        def _key(d: Optional[dict[int, float]]) -> Optional[tuple]:
            if not d:
                return None
            # Round to whole GB so sub-GB jitter doesn't trigger a re-render.
            return tuple(sorted((i, round(v)) for i, v in d.items()))

        if _key(new) == _key(self._free_gb_by_index):
            return
        self._free_gb_by_index = new
        if self._entries:
            self.refresh_enriched()

    def _has_stale_baseline(self) -> bool:
        return any(e.measurement.stale is True for e in self._entries)

    def _has_submission_measurement(self) -> bool:
        """Any loaded row whose numbers came from a community submission (the
        ⑂-marked cells) — drives the ⑂ legend in the status line."""
        return any(
            getattr(e.measurement, "submission_rig", None) for e in self._entries
        )

    def _filtered_entries(self) -> list[CatalogEntry]:
        # Hide 🗑️ deprecated slugs by default (mirrors `switch.sh --list`); [h]
        # reveals them. Hardware-INCOMPATIBLE slugs (fit verdict incompatible-hw —
        # the registry's required_sm exceeds this rig's card, e.g. NVFP4 on
        # Ampere, or the card's SM isn't in the slug's supported_sm list, e.g.
        # an sm_80-only slug on a 3090) share the SAME bucket: hidden by
        # default, [h] reveals. The
        # verdict lands with async fit enrichment, so such rows may be visible
        # briefly on first paint, then fold away on refresh_enriched.
        # Slugs needing MORE GPUS than this rig has (multi4 / multi8 on a 2-card
        # rig) join the same bucket — `switch.sh --list` hides them too, and
        # `--list --all` is its [h]. The GPU count arrives with the first estate
        # poll, which re-renders the catalog (_poll_estate), so they fold away
        # the same way. See _h_hidden.
        pool = self._h_pool()
        # [w] downloaded-only (#963): an INDEPENDENT narrowing, AND-combined with
        # the [h] bucket above — the two answer different questions, so neither
        # subsumes the other. Hides ONLY `absent`; `partial` and `downloading`
        # stay (bytes exist on disk, and a broken/half download is exactly what
        # you want visible), and `unknown` stays because it means "we could not
        # tell" — most often a self-grabbed GGUF that IS present. Hiding on a
        # guess is the worse failure here: a false hide looks like the slug
        # vanished from the catalog.
        # Nothing on disk at all (a fresh install) → show everything rather than an
        # empty catalog; the status line says so (_downloaded_fallback).
        if self._downloaded_only and not self._downloaded_fallback():
            pool = [e for e in pool if not self._weights_absent(e)]
        # Model-scope dropdown first — AND-combined with the text filter below.
        base = (
            [e for e in pool if e.model == self._model_filter]
            if self._model_filter
            else pool
        )
        # The [s] sort applies AFTER filtering (and after the model scope):
        # _sorted_entries dispatches on the active mode — the group-by-model
        # default here, a global ranking in the TPS / GB / ctx modes.
        if not self._filter:
            return self._sorted_entries(base)
        # Multi-word filter is AND-of-substrings: split the query on whitespace and
        # keep a row only when EVERY term is a (case-insensitive) substring of the
        # row's searchable text.  A single word reduces to the old contiguous
        # substring test; "gemma dual" now matches a gemma dual row (it did not
        # before, when the whole query was tested as one contiguous substring).
        terms = self._filter.lower().split()
        if not terms:
            return self._sorted_entries(base)
        out: list[CatalogEntry] = []
        for e in base:
            # Search across EVERYTHING the table can display (#724 cell set +
            # the chat_template facet) — built from the SAME label helpers the
            # renderer uses, so search coverage can never drift from the
            # visible columns again. Raw status word (not the glyph) so
            # "production"/"caveats"/"experimental" match; measurement labels
            # degrade to em-dashes pre-enrichment (harmless in the haystack).
            hay = " ".join([
                e.slug, e.topology, e.engine, e.model,
                str(e.status or ""), str(e.source or ""),
                _provider_label(e), _weights_label(e), _size_label(e),
                # display label AND raw registry value for the facet columns —
                # the table shows "fp8/e4m3" but docs/registry say "fp8_e4m3";
                # both must match.
                _kv_label(e), str(getattr(e.row, "kv_format", "") or ""),
                _act_label(e), str(getattr(e.row, "act_format", "") or ""),
                _spec_label(e), str(getattr(e.row, "drafter", "") or ""),
                str(e.ctx_label or ""),
                str(e.measurement.tps_label or ""),
                str(e.measurement.quality_label or ""),
                str(getattr(e.row, "chat_template", "") or ""),
            ]).lower()
            if all(t in hay for t in terms):
                out.append(e)
        return self._sorted_entries(out)

    def _grouped_by_model(self, entries: list[CatalogEntry]) -> list[CatalogEntry]:
        """Stable group-by-model: a model's lanes sit together, models in registry
        (first-seen) order — the switch.sh --list view.  Intra-model order kept,
        so it stays consistent with the dropdown options and the cursor mapping."""
        rank = {m: i for i, m in enumerate(self._models)}
        return sorted(entries, key=lambda e: rank.get(e.model, len(rank)))

    def set_filter(self, text: str) -> None:
        self._filter = (text or "").strip()
        self._render_rows()

    def set_model_filter(self, model: str) -> None:
        """Scope the catalog to one model name ("" / the All sentinel = all models).
        AND-combines with the text filter.  Re-renders (cursor resets to the top of
        the now-narrowed set)."""
        new = (model or "").strip()
        if new in ("", _ALL_MODELS_VALUE):
            new = ""
        if new == self._model_filter:
            return
        self._model_filter = new
        self._render_rows()

    def toggle_deprecated(self) -> None:
        """[h] show/hide what this rig can't or shouldn't run — 🗑️ deprecated,
        incompatible-hw, and slugs needing more GPUs than the rig has (hidden by
        default, mirroring `switch.sh --list`; [h] is its `--list --all`).
        Re-renders (cursor resets to the top of the now-widened / narrowed set)."""
        self._show_deprecated = not self._show_deprecated
        self._render_rows()

    def toggle_downloaded_only(self) -> None:
        """[w] show only slugs whose weights are already on disk (#963).  ON by
        default; the choice persists ("catalog_downloaded_only" in
        c3-settings.json, the same pattern as the [s] sort).  Re-renders (cursor
        resets to the top of the narrowed set)."""
        self._downloaded_only = not self._downloaded_only
        try:
            setattr(self.app, "catalog_downloaded_only_pref", self._downloaded_only)  # in-session remounts
        except Exception:
            pass
        try:
            from .__main__ import load_settings, save_settings

            s = load_settings()
            s["catalog_downloaded_only"] = self._downloaded_only
            save_settings(s)
        except Exception:
            pass
        self._render_rows()

    @staticmethod
    def _weights_absent(e: CatalogEntry) -> bool:
        """Weights are known-missing (the ⬇ glyph).  Deliberately NOT true for
        partial / downloading / unknown — see the [w] filter note in
        _filtered_entries for why those stay visible."""
        return (getattr(e, "weights_state", "") or "") == WEIGHTS_ABSENT

    def _absent_hidden_count(self) -> int:
        """How many not-downloaded slugs [w] is currently HIDING (0 when off, and
        0 when the nothing-downloaded fallback is showing everything)."""
        if not self._downloaded_only or self._downloaded_fallback():
            return 0
        return self._absent_count_in_pool()

    def _downloaded_fallback(self) -> bool:
        """[w] is ON but NOTHING in the [h] pool has weights on disk (a fresh
        install): the filter would empty the catalog, so it shows everything
        instead and the status line says so. `unknown` / `partial` /
        `downloading` count as on disk here, exactly as in the filter."""
        if not self._downloaded_only:
            return False
        pool = self._h_pool()
        return bool(pool) and all(self._weights_absent(e) for e in pool)

    def _h_pool(self) -> list[CatalogEntry]:
        """The entries [h] leaves visible — everything when revealed."""
        if self._show_deprecated:
            return list(self._entries)
        return [e for e in self._entries if not self._h_hidden(e)]

    def _h_hidden(self, e: CatalogEntry) -> bool:
        """The [h] bucket, ONE predicate for the filter and every count: 🗑️
        deprecated, a card this slug's kernels can't run on (incompatible-hw), or
        more GPUs than this rig has."""
        return (
            (e.status or "").strip().lower() == "deprecated"
            or self._hw_incompatible(e)
            or self._needs_more_gpus(e)
        )

    def _rig_gpu_count(self) -> Optional[int]:
        """This rig's GPU count from the last estate poll (None until polled, or
        on a pane mounted outside the cockpit app)."""
        try:
            n = self.app._known_gpu_count()
        except Exception:
            return None
        return n if isinstance(n, int) and n > 0 else None

    def _needs_more_gpus(self, e: CatalogEntry) -> bool:
        """The slug's topology needs more GPUs than this rig has (multi4 on 2
        cards). Unknown GPU count or topology → False: never hide on a guess."""
        n = self._rig_gpu_count()
        cards = _TOPO_CARDS.get((getattr(e, "topology", "") or "").strip())
        return n is not None and cards is not None and cards > n

    def _gpu_hidden_count(self) -> int:
        """How many slugs [h] hides ONLY for needing more GPUs (rows already
        hidden as deprecated / incompatible-hw are counted there, not here)."""
        if self._show_deprecated:
            return 0
        return sum(
            1 for e in self._entries
            if self._needs_more_gpus(e)
            and (e.status or "").strip().lower() != "deprecated"
            and not self._hw_incompatible(e)
        )

    def _absent_count_in_pool(self) -> int:
        """How many not-downloaded slugs are in the [h]-filtered pool, regardless
        of whether [w] is on.  Counted over the SAME pool the filter narrows — i.e.
        excluding rows already hidden by [h] — so the two hints never double-count
        one row.  Drives the hint in BOTH states (see _render_rows)."""
        return sum(1 for e in self._h_pool() if self._weights_absent(e))

    @staticmethod
    def _hw_incompatible(e: CatalogEntry) -> bool:
        """This rig's card can't run the slug's kernels (kv-calc fit verdict
        incompatible-hw — required_sm above the local card's SM, or the card's
        SM missing from the slug's supported_sm list)."""
        try:
            return getattr(e.fit, "verdict", "") == "incompatible-hw"
        except Exception:
            return False

    def _incompatible_hidden_count(self) -> int:
        """How many hardware-incompatible slugs are currently hidden (0 once
        revealed via [h]; deprecated slugs are counted by their own counter,
        not double-counted here)."""
        if self._show_deprecated:
            return 0
        return sum(
            1 for e in self._entries
            if self._hw_incompatible(e)
            and (e.status or "").strip().lower() != "deprecated"
        )

    def _deprecated_hidden_count(self) -> int:
        """How many 🗑️ deprecated slugs are currently hidden (0 once revealed)."""
        if self._show_deprecated:
            return 0
        return sum(
            1 for e in self._entries if (e.status or "").strip().lower() == "deprecated"
        )

    def toggle_model_select(self) -> None:
        """[\\] toggle the model-scope dropdown (hidden by default, like the text
        filter): reveal + focus, or hide + refocus the table.  Hidden → out of the
        Tab/focus chain.  Hiding keeps the scope (it shows in the model column +
        status line); re-open and pick "All models" to clear it."""
        sel = self.query_one("#catalog-model-select", Select)
        if "visible" in sel.classes:
            sel.remove_class("visible")
            self.query_one("#catalog-table", DataTable).focus()
        else:
            sel.add_class("visible")
            sel.focus()

    def selected_entry(self) -> Optional[CatalogEntry]:
        """The CatalogEntry under the table cursor, or None."""
        table = self.query_one("#catalog-table", DataTable)
        rows = self._filtered_entries()
        idx = table.cursor_row
        if 0 <= idx < len(rows):
            return rows[idx]
        return None

    def render_preview(self, entry: Optional[CatalogEntry]) -> None:
        """#9/A8 — render the compact preview strip for the highlighted entry.

        A pure LOCAL read off the CatalogEntry (no I/O — no kv-calc / explain
        re-run): the caveat ``status_note``, the fit (~VRAM/band/glyph) folded
        with the live-vs-empty-card note from B3, the max-ctx, and the last
        measured row.  Updated on every cursor move — the pick-decision input."""
        try:
            body = self.query_one("#catalog-preview", Static)
        except Exception:
            return
        if entry is None:
            body.update("[dim]highlight a variant (move cursor) to preview it[/dim]")
            return
        # Fit line — the B3 live-downgrade (now that the Catalog table has no fit
        # column, this preview strip + the serve pop-up are its only surfaces), so
        # the preview never reads "fits-clean" for a row that would OOM right now.
        serving = (self._serving_slug or "").strip()
        is_serving_row = bool(serving and entry.slug == serving)
        if is_serving_row:
            fit_glyph, fit_note = entry.fit.glyph, ""
        else:
            fit_glyph, fit_note = downgrade_fit_glyph(
                entry.fit, entry.row, self._free_gb_by_index
            )
        fit_line = f"{fit_glyph} {entry.fit.verdict}"
        vram = entry.fit.vram_est_gb
        if vram is not None:
            fit_line += f"  ~{float(vram):.1f} GiB"
            band = entry.fit.band_gb
            if band is not None:
                fit_line += f" / {float(band):.1f} GiB band"
        # N3 — only append the inline fit_note on a GENUINE live downgrade
        # (⚠/✗).  The "vs empty card" basis note is already shown by the trailing
        # "({fit_basis})" below, so appending it here too doubled it ("… vs empty
        # card (vs empty card)") when live free-VRAM is unknown.
        if fit_note and fit_glyph in ("⚠", "✗"):
            color = "yellow" if fit_glyph == "⚠" else "red"
            fit_line += f"  [{color}]{fit_note}[/{color}]"
        # B3 basis label so the glyph is never silently read as a live verdict.
        fit_basis = "vs live free-VRAM" if self._free_gb_by_index else "vs empty card"
        lines = [
            f"  [bold]{entry.slug}[/bold]  [dim]·[/dim]  {entry.engine}"
            f"  [dim]·[/dim]  {_status_glyph(entry.status)} {entry.status or '—'}",
            f"  [bold]fit[/bold]  {fit_line}  [dim]({fit_basis})[/dim]",
        ]
        # Slice 2b — the measured line is the shipped BAR with its provenance;
        # a stale bar gets an explicit detail line; THIS RIG's newest corpus
        # record renders as "yours" for the at-a-glance rig-vs-bar read.
        m = entry.measurement
        bar_line = (
            f"  [bold]ctx[/bold]  {entry.ctx_label or '—'}"
            f"   [bold]bar[/bold]  {m.tps_label} TPS  ·  8pk {m.quality_label}"
        )
        b = getattr(entry.row, "baseline", None) or {}
        if m.source == "baseline" and b:
            prov = " · ".join(
                str(x) for x in (b.get("date"), b.get("rig"), b.get("submitted_by")) if x
            )
            if prov:
                bar_line += f"  [dim]({prov})[/dim]"
        lines.append(bar_line)
        if m.stale is True and b:
            lines.append(
                f"  [yellow]† bar measured on {b.get('engine_pin')} — "
                f"current pin {b.get('current_pin')}; re-bench owed[/yellow]"
            )
        lm = entry.local_measurement
        if lm is not None:
            dec = f"{lm.decode_tps:.0f}" if lm.decode_tps is not None else "—"
            yours = f"  [bold]yours[/bold]  ~{dec} decode"
            if lm.quality_8pk:
                yours += f"  ·  8pk {lm.quality_8pk}"
            if lm.quality_8pk_think_on:
                yours += f"  [dim]· on {lm.quality_8pk_think_on}[/dim]"
            yours += f"  [dim]({lm.date} · this rig)[/dim]"
            lines.append(yours)
        # Slice 3 — cross-rig submissions: rig-labeled, tier-badged, NEVER
        # merged into the bar (a 5090 number is not this rig's bar). A
        # submission-only entry shows bar "—" with only these lines.
        for rc, s in sorted((b.get("submissions") or {}).items()):
            n = s.get("narr_tps")
            c = s.get("code_tps")
            tps = (f"{n:.0f}" if n is not None else "—") + "/" + (
                f"{c:.0f}" if c is not None else "—")
            sub = f"  [bold]⑂ {rc}[/bold]  {tps} TPS"
            if s.get("quality_8pk"):
                sub += f"  ·  8pk {s['quality_8pk']}"
            sub += (
                f"  [dim]({s.get('tier')} · {s.get('date')} · {s.get('submitted_by')})[/dim]"
            )
            if s.get("stale") is True:
                sub += "  [yellow]†[/yellow]"
            lines.append(sub)
        note = (entry.status_note or "").strip()
        if note:
            lines.append(f"  [bold]caveat[/bold]  [yellow]{note}[/yellow]")
        body.update("\n".join(lines))

    def toggle_filter(self) -> None:
        inp = self.query_one("#catalog-filter", Input)
        if "visible" in inp.classes:
            inp.remove_class("visible")
            self.query_one("#catalog-table", DataTable).focus()
        else:
            inp.add_class("visible")
            inp.focus()

    def close_filter_if_open(self) -> bool:
        """Esc/cancel: hide the text filter and/or the model dropdown overlay and
        refocus the table. Returns True if one was open (so the app swallows the
        Esc). Hiding the model dropdown KEEPS the scope (only hides the control)."""
        closed = False
        sel = self.query_one("#catalog-model-select", Select)
        if "visible" in sel.classes:
            sel.remove_class("visible")
            closed = True
        inp = self.query_one("#catalog-filter", Input)
        if "visible" in inp.classes:
            inp.remove_class("visible")
            inp.value = ""
            self.set_filter("")
            closed = True
        if closed:
            self.query_one("#catalog-table", DataTable).focus()
        return closed


# ── Copy-to-clipboard support (Batch 4) ──────────────────────────────────────────


class _CopyableModal:
    """Mixin — a modal that holds paste-ready text exposes it to the global
    ``[Y]`` copy action via ``copyable_text()``.  The subclass stashes the RAW
    (markup-free) text in ``_copy_payload`` when its body is rendered.  This is
    how the report / explain / evidence overlays become one-keystroke copyable
    (their bodies are ``Static`` which CAN be drag-selected, but a context copy
    that doesn't depend on a mouse selection is more reliable).

    NOTE: a ``ModalScreen`` caps the binding chain at the modal (the whole point
    of a modal), so the app-level ``[Y]`` never reaches an open modal — each
    copyable modal binds ``Y`` → ``app.copy_context`` EXPLICITLY in its own
    BINDINGS (Textual does not merge BINDINGS from a non-DOMNode mixin)."""

    _copy_payload: str = ""

    def copyable_text(self) -> str:
        return self._copy_payload or ""


# ── Compose viewer (READ) ────────────────────────────────────────────────────


class ComposeViewScreen(_CopyableModal, ModalScreen):
    """The compose behind whatever the user is looking at — READ-ONLY.

    Catalog rows, container drills and lane stages all name a config the user has
    only ever seen summarised. The serve confirm shows the CATALOG'S CLAIMS (ctx,
    measured TPS, fit) — not the file — and a Route-K / generated serve shows the
    docker command and nothing else, so the user commits a compose they have not
    read and cannot reopen. This is that missing last look.

    Two layers, in this order:
      1. the `Profile (at-a-glance)` header + the mechanical facts derived from
         the file (image / port / ctx / KV / TP), because the header is 15-40
         lines of prose and `command:` sits ~100 lines down;
      2. the raw YAML, pygments-highlighted via rich.syntax (present already —
         no new dependency), wrapped so the page never scrolls sideways.

    READ-ONLY BY DESIGN in this increment: no edit verb exists yet on any
    provenance. The provenance line still states editability, because that is the
    fact a reader needs before they go and change the file in their own editor —
    and for a CURATED file the honest answer is "don't, it is git-tracked and
    shared; a change here diverges your checkout from upstream".
    """

    DEFAULT_CSS = """
    ComposeViewScreen {
        align: center middle;
    }
    ComposeViewScreen > Vertical {
        width: 92%;
        max-width: 120;
        height: 96%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ComposeViewScreen .compose-title {
        text-style: bold;
        color: $accent;
    }
    ComposeViewScreen #compose-path {
        color: $text-muted;
    }
    ComposeViewScreen #compose-provenance {
        margin-bottom: 1;
    }
    ComposeViewScreen #compose-facts {
        height: auto;
        max-height: 12;
        overflow-y: auto;
        margin-bottom: 1;
    }
    ComposeViewScreen #compose-rule {
        color: $text-muted;
    }
    ComposeViewScreen #compose-scroll {
        height: 1fr;
        /* NO border here, and a right gutter instead.
           A compose is arbitrary user text: the inkling-small moecache header
           alone carries 27 U+FE0F (VS16) characters plus ambiguous-width ones
           (— → ≥ ─ • …). Rich reserves 2 cells for those; many terminals draw 1
           — the documented misalignment class in this repo's AGENTS.md. Any
           fixed-width chrome to the RIGHT of that text lands in the wrong column
           on exactly the rows that contain them, so the border appeared to break
           up as you scrolled. Sanitising the text is not an option in a viewer
           whose job is to show the file faithfully, so the fragile element goes
           instead: the rule line above already separates the YAML from the facts,
           and the gutter absorbs a one-cell overrun before it reaches the modal's
           own border. */
        padding: 0 2 0 0;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("c", "dismiss", "Close"),
        Binding("h", "toggle_header", "Header", show=True),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    # Provenance kind → the accent colour of its banner.
    _KIND_STYLE = {
        "curated":   "yellow",
        "local":     "green",
        "generated": "cyan",
        "external":  "green",
        "missing":   "red",
    }

    def __init__(self, path: str, *, title: str = "", **kwargs):
        super().__init__(**kwargs)
        self._path = path
        self._title = title or "Compose"
        self._show_header = True

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Compose · {self._title}", classes="compose-title")
            yield Static("", id="compose-path")
            yield Static("", id="compose-provenance")
            yield Static("", id="compose-facts")
            yield Static("", id="compose-rule")
            with ScrollableContainer(id="compose-scroll"):
                yield Static("", id="compose-body")
            yield Footer()

    def on_mount(self) -> None:
        # Size the facts strip to the TERMINAL, not a fixed 12 rows. On an 80x24
        # the modal is ~21 rows, and a fixed strip plus the header lines pushed
        # the YAML — the thing the viewer exists to show — entirely below the
        # fold, reachable only by pressing [h]. A third of the height keeps both
        # visible; the strip scrolls when the header is long.
        try:
            avail = int(self.app.size.height)
            self.query_one("#compose-facts", Static).styles.max_height = max(
                4, min(12, avail // 4)
            )
        except Exception:
            pass
        self._load()

    def action_toggle_header(self) -> None:
        """[h] hides the facts strip — more rows of YAML on a short terminal."""
        self._show_header = not self._show_header
        for wid in ("#compose-facts", "#compose-provenance", "#compose-path"):
            try:
                self.query_one(wid).display = self._show_header
            except Exception:
                pass

    def _load(self) -> None:
        from pathlib import Path

        from club3090_cockpit.data import (
            classify_compose_provenance,
            derive_compose_facts,
            parse_profile_header,
        )

        root = getattr(self.app, "_repo_root", None) or Path(".")
        prov = classify_compose_provenance(self._path, root)
        colour = self._KIND_STYLE.get(prov.kind, "white")
        try:
            self.query_one("#compose-path", Static).update(prov.rel or prov.path)
            self.query_one("#compose-provenance", Static).update(
                f"[{colour}]┃ {prov.reason}[/{colour}]"
            )
        except Exception:
            pass

        if prov.kind == "missing":
            try:
                self.query_one("#compose-body", Static).update(
                    "[red]file not found[/red]"
                )
                self.query_one("#compose-facts", Static).update("")
            except Exception:
                pass
            return

        try:
            text = Path(prov.path).read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            try:
                self.query_one("#compose-body", Static).update(
                    f"[red]could not read:[/red] {exc}"
                )
            except Exception:
                pass
            return

        self._copy_payload = text   # [Y] copies the RAW file, not the rendering
        facts = derive_compose_facts(text, prov.path)
        header = parse_profile_header(text)
        try:
            self.query_one("#compose-facts", Static).update(
                self._facts_markup(header, facts)
            )
            self.query_one("#compose-rule", Static).update(
                f"── yaml · {len(text.splitlines())} lines · "
                f"[dim]h header · Y copy · Esc close[/dim] ──"
            )
        except Exception:
            pass

        # rich.syntax gives pygments highlighting with no new dependency, and
        # word_wrap keeps a long `volumes:` line inside the modal instead of
        # forcing a horizontal scroll.
        try:
            from rich.syntax import Syntax

            body = Syntax(
                text, "yaml", line_numbers=True, word_wrap=True, theme="ansi_dark"
            )
        except Exception:
            body = text
        try:
            self.query_one("#compose-body", Static).update(body)
        except Exception:
            pass

    def _facts_markup(self, header, facts) -> str:
        """The header fields first, then what the file mechanically states.

        Status is rendered with the catalog's own glyph so one status means one
        symbol app-wide, and a REQUIRED-but-missing Caveats line is called out —
        that combination reds `test-compose-status-drift` on the user's checkout,
        so it is worth seeing here rather than at commit time.
        """
        from rich.markup import escape

        from club3090_cockpit.data import COMPOSE_STATUS_EMOJI

        rows: list[str] = []
        if header.present:
            status = header.status_word
            glyph = _STATUS_GLYPH.get(status, "") if status else ""
            shown = header.fields.get("Status", "")
            # We render the catalog's own glyph, so drop the header's leading
            # emoji rather than printing two symbols for one status.
            if glyph:
                for emoji in COMPOSE_STATUS_EMOJI:
                    if shown.startswith(emoji):
                        shown = shown[len(emoji):].strip()
                        break
            rows.append(f"[bold]Status[/bold]    {glyph} {escape(shown)}".rstrip())
            if header.caveats_missing:
                rows.append(
                    "[yellow]Caveats   ⚠ REQUIRED for this status — missing[/yellow]"
                )

        # The mechanical facts go HIGH — above the prose fields. "What will this
        # actually run" is the question the viewer exists to answer, and a long
        # multi-line Caveats (675 chars is real, and 84 of 112 composes carry one)
        # would otherwise push port/ctx/image below the fold of the facts box.
        def shown(value: str) -> str:
            """`${MAX_MODEL_LEN:-262144}` reads as `262144 ($MAX_MODEL_LEN)`.

            The token is faithful to the file, but a strip of raw `${VAR:-x}` is
            unreadable at a glance — and the effective value IS the default
            unless the user overrides it, which is exactly what the reader is
            here to learn. The variable name is kept, dimmed, because it is how
            they would override it."""
            m = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*)\}", value.strip())
            if not m:
                return f"[bold]{escape(value)}[/bold]"
            var, default = m.group(1), m.group(2)
            if not default:
                return f"[dim]unset (${var})[/dim]"
            return f"[bold]{escape(default)}[/bold] [dim](${var})[/dim]"

        mech = []
        for label, val in (
            ("image", facts.image), ("port", facts.port), ("ctx", facts.max_ctx),
            ("kv", facts.kv_dtype), ("tp", facts.tp), ("served-as", facts.served_name),
        ):
            if val:
                mech.append(f"{label} {shown(str(val))}")
        if mech:
            rows.append("[dim]" + "  ·  ".join(mech) + "[/dim]")

        if header.present:
            # Caveats LAST: it is by far the longest field, so leading with it
            # would bury everything else behind a scroll.
            for key in ("Model", "Topology", "Drafter", "KV", "Vision",
                        "Max ctx", "Genesis", "Best for", "Caveats"):
                val = header.fields.get(key, "").strip()
                if val:
                    rows.append(f"[bold]{key}[/bold]{' ' * max(1, 10 - len(key))}{escape(val)}")
        else:
            rows.append("[dim]no `Profile (at-a-glance)` header in this file[/dim]")
        return "\n".join(rows)

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Explain detail modal ────────────────────────────────────────────────────────


class ExplainScreen(_CopyableModal, ModalScreen):
    """Tier-3 detail overlay for one slug (switch.sh --explain --json)."""

    DEFAULT_CSS = """
    ExplainScreen {
        align: center middle;
    }
    ExplainScreen > Vertical {
        width: 84;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ExplainScreen .explain-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    ExplainScreen #explain-body {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("e", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, slug: str, *, model: str = "", engine: str = "",
                 status: str = "", **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        # (model, engine) drive the cross-rig benchmark fold (Fold 3).  They —
        # and `status` — are ALSO the fallback for the identity rows: see
        # `_rerender`.  The caller already holds these on the CatalogEntry, so
        # the modal never has to show "—" for a fact the row behind it displays.
        self._model = model
        self._engine = engine
        self._status = status
        # Cached detail (our-rig story) so the cross-rig benchmark rows folded in
        # from the retired Benchmarks tab can be appended once they arrive.
        self._detail: Optional[dict] = None
        self._detail_error: Optional[str] = None
        self._cross_rig: list[BenchRow] = []

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Explain · {self._slug}", classes="explain-title")
            yield Static("Loading detail…", id="explain-body")

    def on_mount(self) -> None:
        # Load detail + cross-rig AFTER mount (so the body query resolves) —
        # mirrors ConfirmActionScreen / EvidenceReportScreen.  Avoids the race
        # where a worker's set_detail runs before compose() mounts #explain-body.
        self.app.run_explain(self, self._slug)  # type: ignore[attr-defined]
        self.app.load_cross_rig_for_explain(  # type: ignore[attr-defined]
            self, self._model, self._engine
        )

    def set_detail(self, detail: Optional[dict], error: Optional[str]) -> None:
        self._detail = detail
        self._detail_error = error
        self._rerender()

    def set_cross_rig(self, rows: list[BenchRow]) -> None:
        """Fold the cross-rig benchmark rows (from the retired Validate ·
        Benchmarks tab / ``benchmarks_explorer``) for this slug's (model, engine)
        into the drill-down so that cross-rig data is never silently dropped."""
        self._cross_rig = list(rows)
        # Only re-render once detail has loaded (set_detail drives the body); if
        # cross-rig arrives first this is a no-op until set_detail fires.
        if self._detail is not None or self._detail_error is not None:
            self._rerender()

    def _rerender(self) -> None:
        body = self.query_one("#explain-body", Static)
        detail, error = self._detail, self._detail_error
        if error or detail is None:
            # Even a hard failure should not hide what the caller already knows —
            # the catalog row behind this modal is displaying these three fields.
            known = [
                f"  [bold]{label}[/bold]  {value}"
                for label, value in (
                    ("Model ", self._model),
                    ("Engine", self._engine),
                    ("Status", self._status),
                )
                if value
            ]
            head = f"[red]explain failed:[/red] {error or 'no data'}"
            body.update("\n".join([head, "", *known]) if known else head)
            return
        reg = detail.get("registry", {}) or {}
        fit = detail.get("fit", {}) or {}
        benches = detail.get("benchmarks", []) or []
        # `switch.sh --explain` can answer without a `registry` block (or with an
        # empty one).  Reading it with a "—" default then rendered "Model — /
        # Engine — / Status —" directly on top of a catalog row that was showing
        # the real values — the modal contradicting the screen behind it.  The
        # CatalogEntry's fields are the SAME registry facts, already in hand, so
        # use them whenever explain doesn't carry its own.
        model = reg.get("model") or self._model or "—"
        engine = reg.get("engine") or self._engine or "—"
        status = str(reg.get("status") or self._status or "")
        lines: list[str] = []
        lines.append(f"  [bold]Model[/bold]   {model}")
        lines.append(f"  [bold]Engine[/bold]  {engine}")
        lines.append(
            f"  [bold]Status[/bold]  {_status_glyph(status)} {status or '—'}"
        )
        if reg.get("status_note"):
            lines.append(f"  [bold]Caveat[/bold]  [yellow]{reg.get('status_note')}[/yellow]")
        lines.append(f"  [bold]Card[/bold]    {detail.get('card', '—')}")
        verdict = str(fit.get("verdict", "—"))
        vram = fit.get("vram_est_gb")
        band = fit.get("band_gb")
        fit_line = verdict
        if vram is not None:
            fit_line += f"  ~{float(vram):.2f} GiB"
            if band is not None:
                fit_line += f" / {float(band):.1f} GiB band"
        lines.append(f"  [bold]Fit[/bold]     {fit_line}")
        if fit.get("max_ctx"):
            lines.append(f"  [bold]Max ctx[/bold] {fit.get('max_ctx')}")
        if benches:
            lines.append("")
            lines.append("  [bold]Measured (our rig)[/bold]")
            # Fix 3: the REAL shape is [{"row","columns"}]; TPS lives in
            # columns[4] — NOT invented {"narr_tps":…} keys.  Parse each
            # record via measurement_from_explain_columns so the modal shows
            # real numbers and never literal 'None/None'.
            for b in benches[-3:]:
                if not isinstance(b, dict):
                    continue
                m = measurement_from_explain_columns(b)
                n = f"{m.narr_tps:.0f}" if m.narr_tps is not None else "—"
                c = f"{m.code_tps:.0f}" if m.code_tps is not None else "—"
                q = m.quality_8pk or "—"
                d = m.date or ""
                lines.append(f"    {n}/{c} TPS · 8pk {q}  [dim]{d}[/dim]")
        else:
            lines.append("")
            lines.append("  [dim]no structured benchmarks for this slug[/dim]")
        # Cross-rig benchmark rows folded in from the retired Benchmarks tab — the
        # explorer corpus + BENCHMARKS.md scrapes for this (model, engine).  These
        # are NOT our-rig numbers; label them so cross-rig data isn't mistaken for
        # the local measurement.
        if self._cross_rig:
            lines.append("")
            lines.append("  [bold]Cross-rig benchmarks[/bold] [dim](other rigs / scrapes)[/dim]")
            for r in self._cross_rig[:6]:
                topo = r.topology or "—"
                ctx = r.max_ctx or "—"
                q = r.quality_label
                src = "md" if r.source == "benchmarks.md" else (r.source or "—")
                d = r.date or ""
                lines.append(
                    f"    {topo}: {r.tps_label} TPS · {ctx} · 8pk {q}  "
                    f"[dim]{src} {d}[/dim]"
                )
        lines.append("")
        lines.append("  [dim]Esc / e to close[/dim]")
        body.update("\n".join(lines))
        # Stash a markup-free copy of the detail for the global [Y] copy action.
        self._copy_payload = "\n".join(Text.from_markup(ln).plain for ln in lines[:-2])

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Weights folders modal (Catalog · [W], #1814) ──────────────────────────────────


def _gib_label(n: Any) -> str:
    try:
        return f"{float(n) / 1024 ** 3:,.2f} GiB"
    except (TypeError, ValueError):
        return "—"


def _weights_user_label(u: dict) -> str:
    status = str(u.get("status") or "")
    tag = f" [dim]({_markup_escape(status)})[/dim]" if status and status != "production" else ""
    return f"{_markup_escape(str(u.get('slug') or '?'))}{tag}"


def _weights_show_lines(d: dict) -> list[str]:
    """``weights.sh show --json`` → the modal body.  Display only — every rule
    (what's a folder, who shares it, its state) was decided by the script."""
    lines = [f"  [bold]MODEL_DIR[/bold]  {_markup_escape(str(d.get('model_dir') or '—'))}"]
    folders = d.get("folders") or []
    if not folders:
        lines += ["", "  [dim]this slug's compose mounts no weights folder under MODEL_DIR[/dim]"]
    for f in folders:
        state = str(f.get("state") or "")
        color = {"complete": "green", "incomplete": "yellow", "missing": "red"}.get(state, "dim")
        lines.append("")
        lines.append(f"  [bold]{_markup_escape(str(f.get('role') or '')):<6}[/bold] {_markup_escape(str(f.get('path') or ''))}")
        if f.get("linked"):
            lines.append(f"         [dim]→[/dim] {_markup_escape(str(f.get('resolved') or ''))}")
        meta = f"[{color}]{_markup_escape(state) or '—'}[/{color}]"
        if f.get("note"):
            meta += f" [dim]({_markup_escape(str(f['note']))})[/dim]"
        meta += f" · {_gib_label(f.get('size_bytes'))} · {int(f.get('file_count') or 0)} file(s)"
        if (f.get("recipe_bytes") is not None
                and float(f["recipe_bytes"]) < 0.99 * float(f.get("size_bytes") or 0)):
            meta += f" [dim](this recipe's files: {_gib_label(f.get('recipe_bytes'))})[/dim]"
        if f.get("recipes"):
            meta += f" · [dim]{_markup_escape(', '.join(str(r) for r in f['recipes']))}[/dim]"
        lines.append("         " + meta)
        users = f.get("users") or []
        need = [u for u in users if u.get("needs_files")]
        beside = [u for u in users if not u.get("needs_files")]
        if need:
            lines.append(f"         [yellow]also used by {len(need)}:[/yellow] "
                         + ", ".join(_weights_user_label(u) for u in need))
        if beside:
            lines.append(f"         [dim]other weights in this folder: {len(beside)} slug(s) — "
                         + ", ".join(_markup_escape(str(u.get("slug") or "?")) for u in beside) + "[/dim]")
        if not users:
            lines.append("         [dim]no other slug uses it[/dim]")
    for w in d.get("warnings") or []:
        lines.append(f"  [dim]note: {_markup_escape(str(w))}[/dim]")
    return lines


def _weights_plan_lines(p: dict) -> list[str]:
    """``weights.sh remove --dry-run --json`` → exactly what goes, what it frees,
    and every refusal.  Nothing here decides anything."""
    lines: list[str] = []
    by_folder: dict[str, list[dict]] = {}
    for t in p.get("targets") or []:
        by_folder.setdefault(str(t.get("folder") or ""), []).append(t)
    for folder, ts in by_folder.items():
        lines.append(f"  [bold]{_markup_escape(folder)}[/bold]")
        for t in ts:
            if t.get("bookkeeping"):
                continue
            name = str(t.get("path") or "")
            if folder and name.startswith(folder.rstrip("/") + "/"):
                name = name[len(folder.rstrip("/")) + 1:]
            note = f"  [dim]({_markup_escape(str(t['note']))})[/dim]" if t.get("note") else ""
            lines.append(f"    [red]delete[/red]  {_markup_escape(name)}  {_gib_label(t.get('bytes'))}{note}")
            if t.get("resolved") and t["resolved"] != t.get("path"):
                lines.append(f"            [dim]→ {_markup_escape(str(t['resolved']))}[/dim]")
        bk = sum(1 for t in ts if t.get("bookkeeping"))
        if bk:
            lines.append(f"    [red]delete[/red]  {bk} bookkeeping file(s) [dim](hf download records, setup.sh's verify marker)[/dim]")
    for d in p.get("dirs") or []:
        lines.append(f"  [red]rmdir[/red]   {_markup_escape(str(d))}  [dim](empty once the files go)[/dim]")
    for lk in p.get("links") or []:
        lines.append(f"  [red]unlink[/red]  {_markup_escape(str(lk.get('path') or ''))}  "
                     f"[dim](→ {_markup_escape(str(lk.get('target') or ''))}, empty once the files go)[/dim]")
    if not p.get("targets") and not p.get("links") and not p.get("dirs"):
        lines.append("  [dim]nothing to delete[/dim]")
    n = sum(1 for t in p.get("targets") or [] if not t.get("bookkeeping"))
    lines += ["", f"  [bold]total[/bold]  {n} weight file(s), {_gib_label(p.get('total_bytes'))} — "
                  f"frees [bold]{_gib_label(p.get('freed_bytes'))}[/bold]"]
    for note in p.get("notes") or []:
        lines.append(f"  [dim]note: {_markup_escape(str(note))}[/dim]")
    refusals = p.get("refusals") or []
    if refusals:
        lines.append("")
    for r in refusals:
        overridden = r.get("overridable") and p.get("allow_shared")
        head = "[yellow]⚠ overridden[/yellow]" if overridden else "[red]✗ refused[/red]"
        lines.append(f"  {head} [dim]\\[{_markup_escape(str(r.get('code') or ''))}][/dim] {_markup_escape(str(r.get('message') or ''))}")
        slugs = r.get("slugs") or []
        if slugs:
            lines.append("      " + ", ".join(_weights_user_label(s) for s in slugs))
    return lines


class WeightsScreen(_CopyableModal, ModalScreen):
    """[W] on the Catalog tab — the selected slug's weights folders (#1814).

    Shows each folder the slug's compose mounts (its own weights and companions
    such as a drafter or vision projector): path, where a symlink really points,
    state, size, and every other slug with weights there.  [x] shows exactly what
    a removal would delete (``weights.sh remove --dry-run``); ⏎ then hands that
    plan, pinned by its digest, to the standard confirm gate.  Every rule —
    shared files, running containers, paths outside the model dir — is enforced
    by scripts/weights.sh, which re-checks all of it when the removal runs; this
    screen only displays its answers.  The serve card's [x] opens it with
    ``plan_first``: straight into the dry run once the folders have loaded.
    """

    DEFAULT_CSS = """
    WeightsScreen {
        align: center middle;
    }
    WeightsScreen > Vertical {
        width: 110;
        max-width: 95%;
        height: auto;
        max-height: 85%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    WeightsScreen .weights-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    WeightsScreen #weights-scroll {
        height: auto;
        max-height: 40;
    }
    WeightsScreen #weights-body {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("W", "dismiss", "Close", show=False),
        Binding("x", "plan", "Remove…", show=True),
        Binding("A", "allow_shared", "Delete shared too", show=True),
        Binding("enter", "remove", "Remove", show=True, priority=True),
        Binding("b", "back", "Back", show=True),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, slug: str, *, status: str = "", plan_first: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        self._status = status
        self._plan_first = plan_first        # the serve card's [x]: dry run on arrival
        self._view = "show"                  # show | plan
        self._show: Optional[dict] = None
        self._show_err: Optional[str] = None
        self._plan: Optional[dict] = None
        self._plan_err: Optional[str] = None
        self._allow_shared = False
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Weights · {self._slug}", classes="weights-title", id="weights-title")
            with VerticalScroll(id="weights-scroll"):
                yield Static("Reading this slug's weights folders… (scripts/weights.sh show)",
                             id="weights-body")
            yield Footer()

    def on_mount(self) -> None:
        self._busy = True
        self.app.run_weights_show(self, self._slug)  # type: ignore[attr-defined]

    def check_action(self, action: str, parameters: tuple) -> Optional[bool]:
        if action == "plan":
            return self._view == "show" and self._show is not None and not self._busy
        if action == "back":
            return self._view == "plan" and not self._busy
        if action == "allow_shared":
            return (self._view == "plan" and not self._busy and not self._allow_shared
                    and bool(self._plan) and self._plan.get("exit") == 3)
        if action == "remove":
            return self._view == "plan" and not self._busy and self._removable()
        return True

    def _removable(self) -> bool:
        p = self._plan or {}
        # dirs too: a folder left with nothing in it (weights already gone) is still
        # removable, or its slug stays a "partial download" with nothing to remove.
        return (p.get("exit") == 0 and bool(p.get("targets") or p.get("links") or p.get("dirs"))
                and bool(p.get("digest")))

    # ── worker callbacks ─────────────────────────────────────────────────────────

    def set_show(self, data: Optional[dict], error: Optional[str]) -> None:
        self._busy = False
        self._show, self._show_err = data, error
        self._view = "show"
        self._render_body()
        if self._plan_first and data is not None:   # (a failed show stays on its error)
            self._plan_first = False
            self.action_plan()

    def set_plan(self, data: Optional[dict], error: Optional[str]) -> None:
        self._busy = False
        self._plan, self._plan_err = data, error
        self._view = "plan"
        self._render_body()

    # ── actions ──────────────────────────────────────────────────────────────────

    def action_plan(self) -> None:
        if not self.check_action("plan", ()):
            return
        self._busy = True
        self._allow_shared = False
        self.query_one("#weights-body", Static).update(
            "Working out exactly what a removal would delete… (weights.sh remove --dry-run)")
        self.refresh_bindings()
        self.app.run_weights_plan(self, self._slug, allow_shared=False)  # type: ignore[attr-defined]

    def action_allow_shared(self) -> None:
        if not self.check_action("allow_shared", ()):
            return
        self._busy = True
        self._allow_shared = True
        self.refresh_bindings()
        self.app.run_weights_plan(self, self._slug, allow_shared=True)  # type: ignore[attr-defined]

    def action_back(self) -> None:
        if not self.check_action("back", ()):
            return
        self._view = "show"
        self._plan = None
        self._allow_shared = False
        self._render_body()

    def action_remove(self) -> None:
        if not self.check_action("remove", ()):
            return
        p = self._plan or {}
        n = sum(1 for t in p.get("targets") or [] if not t.get("bookkeeping"))
        if n:
            summary = (f"remove {n} weight file(s) of {self._slug} — frees "
                       f"{_gib_label(p.get('freed_bytes'))}"
                       + (" (INCLUDING files other slugs need)" if self._allow_shared else ""))
        else:   # the weights are already gone: only bookkeeping / empty folders are left
            bk = len(p.get("targets") or [])
            summary = (f"clear what is left of {self._slug}'s weights folder — {bk} bookkeeping "
                       f"file(s), {len(p.get('dirs') or [])} empty folder(s); no weights left to free")
        plan = self.app._data.weights_remove(  # type: ignore[attr-defined]
            self._slug, digest=str(p.get("digest") or ""), allow_shared=self._allow_shared,
            summary=summary)
        self.app.pop_screen()
        self.app.push_screen(ConfirmActionScreen(plan))

    def action_dismiss(self) -> None:
        self.app.pop_screen()

    # ── render ───────────────────────────────────────────────────────────────────

    def _render_body(self) -> None:
        try:
            body = self.query_one("#weights-body", Static)
            title = self.query_one("#weights-title", Label)
        except Exception:
            return
        if self._view == "plan":
            title.update(f"Remove weights · {self._slug}  (dry run — nothing deleted yet)")
            if self._plan_err or self._plan is None:
                lines = [f"[red]dry run failed:[/red] {_markup_escape(self._plan_err or 'no data')}"]
            else:
                lines = _weights_plan_lines(self._plan)
                lines.append("")
                if self._removable():
                    lines.append("  [bold]⏎[/bold] remove — asks once more · [bold]b[/bold] back · Esc close")
                elif self._plan.get("exit") == 3:
                    lines.append("  Other slugs need these files.  [bold]A[/bold] delete them anyway "
                                 "(those slugs stop working until re-downloaded) · [bold]b[/bold] back")
                else:
                    lines.append("  [dim]Nothing can be removed here — see above.  b back · Esc close[/dim]")
        else:
            title.update(f"Weights · {self._slug}" + (f"  ({self._status})" if self._status else ""))
            if self._show_err or self._show is None:
                lines = [f"[red]weights.sh show failed:[/red] {_markup_escape(self._show_err or 'no data')}"]
            else:
                lines = _weights_show_lines(self._show)
                lines += ["", "  [bold]x[/bold] remove… (dry run first) · Esc close"]
        body.update("\n".join(lines))
        self._copy_payload = "\n".join(Text.from_markup(ln).plain for ln in lines)
        self.refresh_bindings()


# ── Boot-log KV back-solve modal (producer ③ Gate · [K]) ───────────────────────


def _bootlog_verdict_lines(res: dict) -> tuple[list[str], str]:
    """Build the boot-log back-solve verdict card: (markup lines, plain copy).

    Pure render of the ``CockpitData.bootlog_solve`` result.  Honest failures
    (no container / docker unavailable / solver error) render the reason —
    numbers are NEVER fabricated; an ``insufficient-log`` report lists exactly
    which fields the log (or registry) could not supply."""
    report = res.get("report") or {}
    if not res.get("ok") or not isinstance(report, dict) or not report:
        first = f"[red]unavailable:[/red] {res.get('message') or 'no report'}"
        lines = [
            first,
            "",
            "[dim]The back-solve needs a serving catalog slug + its live container "
            "(docker logs). Nothing was guessed — fix the target and press K again.[/dim]",
        ]
        return lines, Text.from_markup(first).plain

    verdict = str(report.get("verdict", "insufficient-log"))
    glyph, color = {
        "match": ("✓", "green"),
        "half": ("⚠", "yellow"),
        "mismatch": ("✗", "red"),
    }.get(verdict, ("·", "yellow"))

    def num(v: Any) -> str:
        return f"{v:,.2f}" if isinstance(v, (int, float)) else "—"

    src = report.get("field_sources") or {}
    lines = [f"[bold {color}]{glyph} {verdict.upper()}[/bold {color}]", ""]
    lines += [
        f"  measured  per-token KV (TP1-equiv): {num(report.get('measured_per_token_bytes_tp1'))} B/tok"
        f"   (per-card {num(report.get('measured_per_token_bytes'))})",
        f"  predicted per-token KV (TP1-equiv): {num(report.get('predicted_per_token_bytes_tp1'))} B/tok"
        f"   (per-card {num(report.get('predicted_per_token_bytes'))})",
        f"  ratio: {num(report.get('ratio'))}  [dim](±10% → match · ~2× → K=V tying)[/dim]",
        "",
        f"  pool: Available KV cache / card = {num(report.get('available_kv_gib'))} GiB"
        + (f" · {report.get('kv_pool_tokens'):,} tokens" if report.get("kv_pool_tokens") else ""),
        f"  config: max_ctx {report.get('max_ctx') or '—'} · max_num_seqs "
        f"{report.get('max_num_seqs') or '—'} · TP {report.get('tp') or '—'}"
        f"  [dim]({'/'.join(v for v in src.values() if v) or 'no source'})[/dim]",
    ]
    bits = [report.get("solve_path"), report.get("kv_format"), report.get("model")]
    if any(bits):
        lines.append(
            "  solve: " + " · ".join(str(b) for b in bits if b)
            + f"  [dim]({report.get('slug', '')})[/dim]"
        )
    cause = report.get("suspected_cause")
    if cause:
        lines += ["", f"  [bold]suspected cause:[/bold] {cause}"]
    missing = report.get("missing_fields") or []
    if missing:
        lines += ["", "  [yellow]fields not in the log (never guessed):[/yellow]"]
        lines += [f"    - {m}" for m in missing]
    ev = report.get("evidence") or {}
    ev_lines = [
        v for v in (
            ev.get("available_kv_line"), ev.get("pool_tokens_line"),
            ev.get("model_length_line"), ev.get("max_num_seqs_line"),
            ev.get("tensor_parallel_line"),
        ) if v
    ]
    if ev_lines:
        lines += ["", "  [dim]evidence from the boot log:[/dim]"]
        lines += [f"    [dim]{ln}[/dim]" for ln in ev_lines]
    plain = "\n".join(Text.from_markup(ln).plain for ln in lines)
    return lines, plain


class BootlogSolveScreen(_CopyableModal, ModalScreen):
    """[K] — the ADDING_MODELS.md Step-5 boot-log back-solve, automated.

    READ-only: the app worker (``run_bootlog_solve``) pulls the serving
    container's boot log (docker logs via the runner seam) and classifies the
    measured per-token KV bytes against the kv-calc prediction — match / half
    (K=V tying suspect) / mismatch (growing-layer miscount suspect) /
    insufficient-log.  Honest failures render as such; numbers are never
    guessed.  [Y] copies the card for the calibration write-up."""

    DEFAULT_CSS = """
    BootlogSolveScreen {
        align: center middle;
    }
    BootlogSolveScreen > Vertical {
        width: 92;
        height: 70%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    BootlogSolveScreen .bootlog-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    BootlogSolveScreen #bootlog-scroll {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, title: str, slug: str, container: str, **kwargs):
        super().__init__(**kwargs)
        self._title = title
        self.slug = slug
        self.container = container

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title, classes="bootlog-title")
            with ScrollableContainer(id="bootlog-scroll"):
                yield Static(
                    "[dim]reading docker logs + back-solving against kv-calc…[/dim]",
                    id="bootlog-body",
                )
            yield Label(
                "[dim]Esc to close · [cyan]Y[/cyan] copies the verdict card[/dim]"
            )

    def set_result(self, res: dict) -> None:
        """Render the service result into the card (called by the app worker).

        The worker can finish BEFORE this screen finishes mounting (fake
        runners answer in ~0 ms), so if the body widget isn't queryable yet
        the result is stashed and on_mount applies it — the placeholder is
        never left on screen."""
        self._pending_result = res
        try:
            self._apply_result(res)
        except Exception:
            pass  # not mounted yet — on_mount applies the stashed result

    _pending_result: dict | None = None

    def on_mount(self) -> None:
        if getattr(self, "_pending_result", None) is not None:
            try:
                self._apply_result(self._pending_result)
            except Exception:
                pass

    def _apply_result(self, res: dict) -> None:
        body = self.query_one("#bootlog-body", Static)
        lines, plain = _bootlog_verdict_lines(res)
        body.update("\n".join(lines))
        self._copy_payload = plain

    def action_dismiss(self) -> None:
        self.app.pop_screen()


class ModelInfoScreen(_CopyableModal, ModalScreen):
    """[i] — lightweight metadata popup for the focused catalog row.

    Sibling of ExplainScreen but with ZERO I/O: every line is built from
    data the cockpit already holds in memory (the CatalogEntry's row/fit/
    measurement/weights join + the registry's model-profile metadata from
    ``registry-emit.sh --json``).  Dismissal returns data (None) and never
    touches the panes — the plain modal rule."""

    DEFAULT_CSS = """
    ModelInfoScreen {
        align: center middle;
    }
    ModelInfoScreen > Vertical {
        width: 76;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ModelInfoScreen .model-info-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    ModelInfoScreen #model-info-body {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("i", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(
        self,
        entry: "CatalogEntry",
        model_profile: Optional[dict] = None,
        *,
        is_default: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._entry = entry
        self._profile = model_profile if isinstance(model_profile, dict) else {}
        self._is_default = bool(is_default)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Model info · {self._entry.slug}", classes="model-info-title")
            yield Static("", id="model-info-body")

    def on_mount(self) -> None:
        self._rerender()

    def _rerender(self) -> None:
        e = self._entry
        p = self._profile
        lines: list[str] = []
        display = str(p.get("display_name") or e.model or "—")
        # "qwen3.6-27b (qwen3.6-27b)" — the id is only worth showing when it
        # differs from the display name.
        lines.append(
            f"  [bold]Model[/bold]   {display}"
            + (f" [dim]({e.model})[/dim]" if display != e.model else "")
        )
        family = str(p.get("family") or "—")
        lines.append(f"  [bold]Family[/bold]  {family}")
        apb = p.get("active_params_b")
        apb_s = f"{float(apb):g}B active (MoE)" if apb is not None else "—"
        lines.append(f"  [bold]Params[/bold]  {apb_s}")
        vision = p.get("vision_capable")
        vision_s = "yes" if vision else ("no" if vision is not None else "—")
        lines.append(f"  [bold]Vision[/bold]  {vision_s}")
        hf = p.get("hf_repo")
        lines.append(f"  [bold]HF[/bold]      {hf or '—'}")
        status = _status_glyph(e.status)
        lines.append(f"  [bold]Status[/bold]  {status} {e.status or '—'}")
        if e.status_note:
            lines.append(f"  [bold]Caveat[/bold]  [yellow]{e.status_note}[/yellow]")
        ws = e.weights_state or "unknown"
        meta = e.weights
        size_s = f"{meta.size_gb:g} GB" if meta is not None and meta.size_gb else "—"
        lines.append(f"  [bold]Weights[/bold] {ws} · {size_s}")
        comps = e.weights_companions
        lines.append(
            f"  [bold]Extras[/bold]  {', '.join(comps) if comps else '— (single artifact)'}"
        )
        fit = e.fit
        fit_line = str(fit.verdict or "unknown")
        if fit.vram_est_gb is not None:
            fit_line += f"  ~{float(fit.vram_est_gb):.2f} GiB"
            if fit.band_gb is not None:
                fit_line += f" / {float(fit.band_gb):.1f} GiB band"
        lines.append(f"  [bold]Fit[/bold]     {fit_line}")
        m = e.measurement
        bar = "—"
        if m is not None and (m.narr_tps is not None or m.code_tps is not None):
            bar = f"{m.tps_label} TPS · 8pk {m.quality_8pk or '—'}"
            if m.date:
                bar += f"  [dim]{m.date}[/dim]"
        lines.append(f"  [bold]Baseline[/bold] {bar}")
        if self._is_default:
            lines.append("  [cyan]★[/cyan] registry default for this model × topology")
        lines.append("")
        lines.append("  [dim]Esc / i to close[/dim]")
        body = self.query_one("#model-info-body", Static)
        body.update("\n".join(lines))
        # Markup-free copy payload for the global [Y] copy action.
        self._copy_payload = "\n".join(
            Text.from_markup(ln).plain for ln in lines[:-2]
        )

    def action_dismiss(self) -> None:
        self.app.pop_screen()



def _hf_fmt_count(n: Any) -> str:
    """Compact download/like counts for the search table (1234567 → 1.2M)."""
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


class SearchHFScreen(ModalScreen):
    """[f] — search Hugging Face for a repo, then fill the ① Bring field.

    Discovery front-end for ① Bring: type terms, ⏎ searches, ⏎ on a result
    row (or the Fill button) dismisses returning the repo id; Esc dismisses
    returning None.  Modal rule: dismissal returns DATA and never touches the
    panes — the app-side callback fills ``#lane-bring-url-input`` and
    refocuses it.  The modal does NO network I/O itself: the query goes
    through the CockpitData Runner seam (``hf_search`` →
    ``scripts/lib/profiles/hf_search.py``).  A failed search notifies and
    leaves manual entry exactly as it was."""

    DEFAULT_CSS = """
    SearchHFScreen {
        align: center middle;
    }
    SearchHFScreen > Vertical {
        width: 96;
        height: auto;
        max-height: 85%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    SearchHFScreen .hf-search-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    SearchHFScreen #hf-search-table {
        height: 1fr;
        min-height: 8;
        margin-top: 1;
    }
    SearchHFScreen .hf-search-hint {
        color: $text-muted;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("f", "dismiss", "Close"),
        # Non-priority: the search Input consumes ⏎ (Input.Submitted → search)
        # and the results DataTable consumes ⏎ (RowSelected) first — this only
        # fires when focus is elsewhere, where "pick the highlighted row" is a
        # safe no-op with a nudge.
        Binding("enter", "pick", "Fill repo", show=True),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, data: "CockpitData", initial_query: str = "", **kwargs):
        super().__init__(**kwargs)
        self._data = data
        self._row_ids: list[str] = []
        # #1153: the modal used to open EMPTY even when ① already held a term,
        # so the user retyped what they had just typed. Carry it in.
        self._initial_query = (initial_query or "").strip()

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Search Hugging Face", classes="hf-search-title")
            # The search box had NO search button: the only way to run a query
            # was ⏎, while the one button on screen ("Fill repo") did something
            # else entirely and sat below the results. Put Search next to the
            # thing it searches.
            with Horizontal(classes="hf-search-query-row"):
                yield Input(
                    value=self._initial_query,
                    placeholder="org/Model or keywords",
                    id="hf-search-input",
                )
                yield Button("Search", id="hf-search-go-btn", variant="primary")
            yield Static("", id="hf-search-status")
            yield DataTable(id="hf-search-table")
            with Horizontal(classes="hf-search-actions"):
                yield Button("Use this model", id="hf-search-fill-btn")
            yield Static(
                "[dim]⏎ in the box searches · ⏎ on a result row uses it · Esc close[/dim]",
                classes="hf-search-hint",
            )

    def on_mount(self) -> None:
        table = self.query_one("#hf-search-table", DataTable)
        table.cursor_type = "row"
        table.add_columns("model", "downloads", "likes", "updated", "fmt")
        self.query_one("#hf-search-input", Input).focus()
        # Opening seeded and then waiting for ⏎ makes the user confirm a query
        # they already typed — and when we open this panel FOR them (a bare term,
        # or a failed inspect) there is nothing to confirm. Search on open.
        if self._initial_query:
            self.run_search(self._initial_query)

    @work(exclusive=True, group="hf-search")
    async def run_search(self, query: str) -> None:
        """The search worker: status line → Runner-seam query → table rows."""
        query = (query or "").strip()
        status = self.query_one("#hf-search-status", Static)
        if not query:
            status.update("[yellow]Type a search term first.[/yellow]")
            return
        status.update(
            f"[dim]Searching Hugging Face for[/dim] [cyan]{query}[/cyan] [dim]…[/dim]"
        )
        # 20 was an arbitrary floor, not a constraint: the results table SCROLLS,
        # so it is not bounded by panel height, and hf_search.py accepts up to
        # _MAX_LIMIT=100 (the hub API's own page ceiling). Ask for the ceiling —
        # a search that hides the model you wanted at rank 21 is a worse default
        # than one row of scrolling.
        rows, err = await self._data.hf_search(query, limit=100)
        # The modal may have been dismissed while the search ran.
        try:
            if self.app.screen is not self:
                return
        except Exception:
            pass
        if err:
            status.update("")
            self.app.notify(
                f"HF search failed: {err}", title="Search HF", severity="error", timeout=5
            )
            return
        table = self.query_one("#hf-search-table", DataTable)
        table.clear()
        self._row_ids = []
        for r in rows:
            rid = str(r.get("id") or "")
            self._row_ids.append(rid)
            fmt = "/".join(
                f for f in (
                    "safetensors" if r.get("safetensors") else "",
                    "GGUF" if r.get("gguf") else "",
                ) if f
            )
            table.add_row(
                rid,
                _hf_fmt_count(r.get("downloads")),
                _hf_fmt_count(r.get("likes")),
                (str(r.get("last_modified") or "")[:10] or "—"),
                fmt or "—",
            )
        if rows:
            status.update(
                f"[dim]{len(rows)} result(s), best-downloaded first — scroll for "
                f"more · ⏎ on a row uses it · GGUF rows pre-warn route-G[/dim]"
            )
            table.focus()
        else:
            status.update(
                "[yellow]No results — refine the query, or type the repo manually.[/yellow]"
            )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "hf-search-input":
            self.run_search(event.value)

    def _selected_repo(self) -> Optional[str]:
        if not self._row_ids:
            return None
        try:
            row = self.query_one("#hf-search-table", DataTable).cursor_row
        except Exception:
            return None
        return self._row_ids[row] if 0 <= row < len(self._row_ids) else None

    def action_pick(self) -> None:
        """⏎ / [Fill repo] — dismiss returning the highlighted repo id."""
        repo = self._selected_repo()
        if repo:
            self.dismiss(repo)
        else:
            self.app.notify(
                "No result selected — search first.",
                title="Search HF",
                severity="warning",
                timeout=3,
            )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        # ⏎ on a focused results row (the DataTable consumes the key first).
        self.action_pick()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "hf-search-go-btn":
            try:
                self.run_search(self.query_one("#hf-search-input", Input).value)
            except Exception:
                pass
        elif event.button.id == "hf-search-fill-btn":
            self.action_pick()

    def action_dismiss(self) -> None:
        """Esc / f — dismiss returning None (no pane is ever touched)."""
        self.dismiss(None)



# Phase R-realign: the standalone Run · Bring-your-own tab (ByoPane) is REMOVED.
# The producer lane's ① Bring (LaneBringPane, defined below) is now the SINGLE
# bring-an-arbitrary-repo entry point.  The underlying ``byo_check`` data method +
# the shared verdict renderer (_byo_result_text) + the curated profile dropdown
# stay — ① Bring reuses them.


# ── Serve context (state-aware SERVE confirm) ────────────────────────────────────


class ServeContext(NamedTuple):
    """The state-aware context for a SERVE-of-a-catalog-slug confirm.

    Built by the app (``_serve_context_for``) when ⏎ stages a registry slug, this
    tells the confirm modal which controls to present:

      - ``mode == "stop"``   — the TARGET slug is the one ALREADY serving → the
        modal offers **Stop** (tear down THIS model, via ``stop_plan``) + Cancel.
        NO Start, NO Force.
      - ``mode == "start"``  — the target is NOT serving → the modal offers
        **Start** (the gated serve ``plan``) + Cancel.  Whether a CONFLICTING
        model holds the GPU is learned from the reconcile result once it lands:
        a conflict turns Start into a **warned Start** ("Starting this will STOP
        <model> on GPU N"), which performs teardown-then-serve — this is the old
        Force semantics FOLDED INTO Start (the maintainer's call), so there is no
        separate Force control.

    ``entry`` is the staged CatalogEntry (drives the card summary + fit verdict —
    rendered immediately from cached fields, BEFORE the background detect lands).
    ``stop_plan`` is the targeted-stop ActionPlan (``docker stop <container>``),
    present only for ``mode == "stop"``.
    """

    mode: str                                   # "stop" | "start" | "download" | "downloading"
    entry: Optional[CatalogEntry] = None
    stop_plan: Optional[ActionPlan] = None
    serving_container: str = ""                 # the container Stop tears down
    # Download UX modes (when the slug's weights aren't present):
    #   "download"    — weights ABSENT/partial + downloadable (hf_repo) → the modal
    #                   offers **Download** (Enter) instead of Start.  No reconcile
    #                   gate (a disk write, not a GPU claim).
    #   "downloading" — a download is already in flight for this slug → the modal
    #                   shows live ⏳NN% progress + **Cancel** (Esc closes, leaving
    #                   it running in the background).
    # Start is gated OFF until the weights are present.
    # force_required — the staged slug is NON-functional (experimental / preview /
    # incubating / upstream-gated / deprecated), which ``switch.sh`` REFUSES to
    # launch without ``--force``.  So a plain Start would just fail; the modal
    # presents a **Force Start** (passes ``--force``) with an "unvalidated config"
    # warning instead.  Production / caveats slugs leave this False (plain Start;
    # ``--force`` folds in only on a GPU conflict, per the warned-Start path).
    force_required: bool = False
    weights_state: str = ""                     # present|partial|absent|downloading|unknown
    # #1939 §4: what [p] "Add as pod" would do — cards, port, name, or why it
    # can't (start and stop modes; None elsewhere, and the key stays hidden).
    pod_offer: Optional[PodOffer] = None
    # #1939: the cards Start names when other models run (the serve plan carries
    # them), or why it names none. None outside start mode.
    start_cards: Optional[StartCards] = None


# ── Confirm modal (used for serve + scene + container writes) ────────────────────


def _stays_up_text(rec: Optional[ReconcileResult], limit: int = 6) -> str:
    """#1939: one line naming the running GPU containers a write leaves alone, so
    a confirm says which models stay up, not only which ones stop. "" when none."""
    ups = [c for c in (getattr(rec, "stays_up", None) or []) if getattr(c, "is_running", True)]
    if not ups:
        return ""
    names = [f"{c.slug or c.name}" + (f" (GPU {c.gpus})" if c.gpus else "") for c in ups]
    more = f" +{len(names) - limit} more" if len(names) > limit else ""
    return "  [green]stays up:[/green] " + ", ".join(names[:limit]) + more


class ConfirmActionScreen(ModalScreen):
    """The reconcile-gated confirm modal (design §7 #8 / §3.2).

    Shows the plan + the FRESH reconcile result (what this write would collide
    with / tear down), and only on confirm dispatches the write through the
    app's gated executor.

    Two presentations share ONE reconcile gate:

      - **SERVE of a catalog slug** (``serve_ctx`` set): a state-aware card
        (slug summary · fit verdict · reconcile/teardown status) with
        Start/Stop + Cancel as FOOTER key-hints — no on-screen button row, no
        phantom placeholder, no separate Force.  The card paints IMMEDIATELY
        from the staged entry's cached fields; the destructive Start/Stop key is
        disabled until the background detect (the dual-writer gate) resolves.
      - **Every other write** (scene-switch / estate-off / container / default /
        validation / generated serve — ``serve_ctx`` None): the original
        Confirm/Force/Cancel semantics, UNCHANGED.  When the gate is unsafe the
        primary action is disabled and the explicit Force override (routed back
        with a reason) is the only path.
    """

    DEFAULT_CSS = """
    ConfirmActionScreen {
        align: center middle;
    }
    ConfirmActionScreen > Vertical {
        width: 80;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ConfirmActionScreen .confirm-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    ConfirmActionScreen #confirm-body {
        height: auto;
        margin-bottom: 1;
    }
    ConfirmActionScreen #confirm-btn-row {
        height: 3;
        align: left middle;
    }
    ConfirmActionScreen Button {
        margin-right: 1;
    }
    """

    # The commit affordances live ONLY in the modal footer (show=True BINDINGS),
    # gated per-state by check_action — there is no duplicate on-screen button row
    # and no phantom/empty placeholder.  priority=True so these win over any
    # focused widget's own ``enter``→press.
    #
    # SERVE (serve_ctx set):
    #   - mode "stop"  → ``Stop`` (k) + Cancel.  No start/confirm, no force.
    #   - mode "start" → ``Start`` (enter) + Cancel.  When the reconcile result
    #     shows a CONFLICT the Start is a WARNED start (teardown-then-serve, the
    #     old force semantics folded in) — still the SAME ``start`` action, just
    #     relabelled "Start (stops <model>)" in the footer (set_reconcile swaps
    #     this instance's per-instance ``start`` Binding description, so the
    #     destructive affordance is visible in the footer, not only the card).
    # NON-SERVE (serve_ctx None): the original ``confirm`` / ``force`` / Cancel.
    #
    # SAFETY: the destructive keys (confirm/start/stop/force) are gated off until
    # reconcile RESOLVES (rec is not None) — Enter/Stop on an unresolved or unsafe
    # gate never fires a write (check_action False + the on_key guard).
    BINDINGS = [
        Binding("enter", "confirm", "Confirm", show=True, priority=True),
        Binding("enter", "start", "Start", show=True, priority=True),
        # Download UX: a 3rd ``enter`` (Download — weights absent) + ``k`` Cancel
        # for a download in flight.  Disjoint with start/stop via check_action
        # (mode-gated), same proven pattern as the dual confirm/start enter.
        Binding("enter", "download", "Download", show=True, priority=True),
        # #1814 follow-up: [x] this slug's weights → WeightsScreen's dry run (only
        # while they're on disk and not serving; see _weights_removable).
        Binding("x", "remove_weights", "Remove weights", show=True),
        Binding("k", "stop", "Stop", show=True, priority=True),
        Binding("k", "cancel_download", "Cancel download", show=True, priority=True),
        Binding("f", "force", "Force", show=True, priority=True),
        # W4A8 int8-activation opt-in (#609) — shown only for act8-capable serve slugs.
        Binding("a", "toggle_act8", "int8 acts", show=True),
        # Tri-state thinking toggle (#1014 L3) — shown only for slugs whose
        # registry row carries a 'thinking' sampler profile.  [t] cycles
        # inherit → force-on → force-off; [r] resets the sampler to the card
        # row (offered while thinking resolves ON); [T] persists the CURRENT
        # choice as the model's saved default (#1014 follow-up — the pin
        # switch.sh resolves into ENABLE_THINKING on later launches).  Keys
        # checked against this modal's existing set (enter/k/f/a/escape):
        # t, r and shift-t are free.
        Binding("t", "cycle_thinking", "thinking", show=True),
        Binding("r", "reset_sampler", "reset sampler", show=True),
        Binding("T", "persist_thinking", "save as default", show=True),
        # QEngine steering vectors: [v] changes THIS launch only (on the download card:
        # also get the vector), [V] saves the shown choice for the slug.
        Binding("v", "cycle_steering", "steering", show=True),
        Binding("v", "add_steering", "steering vector", show=True),
        Binding("V", "save_steering", "save steering", show=True),
        # #1939 §4: [p] serves the slug as a POD next to what's running, on the
        # free cards the card names, instead of replacing the Catalog model. Start
        # and stop (the serving slug: a second copy) modes, only when the card has
        # an offer (see _render_serve_card).
        Binding("p", "add_as_pod", "Add as pod", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self, plan: ActionPlan, *, on_confirm=None, serve_ctx=None,
                 repo_root=None, **kwargs):
        super().__init__(**kwargs)
        self._plan = plan
        self._reconcile: Optional[ReconcileResult] = None
        # Optional alternate commit path.  Default (None) → the app's gated
        # ``dispatch_action`` (execute_action).  Set for launches that don't go
        # through execute_action — notably validation runs, which stream via
        # ``run_validation`` into the Run LivePane and never claim a GPU.  The
        # callback receives the (possibly force-reissued) plan.
        self._on_confirm = on_confirm
        # The state-aware SERVE context (None → the legacy Confirm/Force modal).
        self._serve_ctx: Optional[ServeContext] = serve_ctx
        # Repo tree root (for reading the slug's compose at render time, #1010).
        self._repo_root = repo_root
        self._act8_gate: Optional[bool] = None   # memoized compose-gate sniff
        # W4A8 int8-activation toggle (#609; #1010 split) — a per-launch [a] shown
        # only for act8-capable slugs. Opt-in slugs (act_format 16bit) default from
        # the "prefer_int8_activations" Settings pref; ship-int8 slugs default ON
        # (int8 IS the shipped state). Env semantics live in _act8_env_prefix.
        _cap = self._act8_capable()
        self._act8_on: bool = (
            True if (_cap and self._act8_ships_int8())
            else _cap and self._act8_pref_default()
        )
        # Tri-state thinking toggle (#1014 L3) — per-launch choice, defaulting
        # to inherit (the entrypoint's own ENABLE_THINKING=false default).
        # [T] can PERSIST the choice as CLUB3090_THINKING_<MODEL> in the
        # club-3090 settings (#1466); switch.sh resolves that pin into
        # ENABLE_THINKING=true/false on every later launch of the model
        # (#1014 follow-up), so the persistence outlives this session.
        self._steering = None                    # steering_store.SteeringView, once loaded
        self._steer_choice: Optional[str] = None  # this launch's STEERING; None = as saved
        self._steer_add: bool = False            # download card: get the vector too
        self._steer_status: str = ""             # the last [V]'s result, in markup
        self._thinking: str = "inherit"          # inherit | on | off
        self._sampler_reset: bool = False        # [r] card-defaults pin (below)

    def _act8_ships_int8(self) -> bool:
        """True iff this slug SHIPS int8 activations (registry act_format ==
        "int8", #1010) — the serve-default already turns them on, so an 'enable'
        opt-in would be a no-op labelled backwards."""
        row = getattr(getattr(self._serve_ctx, "entry", None), "row", None)
        return str(getattr(row, "act_format", "") or "") == "int8"

    def _act8_gate_capable(self) -> bool:
        """True iff the slug's compose wires the #1008 `W4A8=${W4A8:-…}` gate,
        i.e. OFF is expressible as an env var. A ship-int8 slug whose compose
        hardcodes int8 activations instead (vllm/thinkingcap-dual-w4a8 sets
        --quantization humming and its int8 input config outright) renders int8
        as a FIXED property. Sniffs the compose once off the repo tree;
        unreadable/unknown → False."""
        if self._act8_gate is None:
            self._act8_gate = False
            rel = str(
                getattr(
                    getattr(getattr(self._serve_ctx, "entry", None), "row", None),
                    "compose_path",
                    "",
                )
                or ""
            )
            if self._repo_root is not None and rel:
                from pathlib import Path as _Path

                try:
                    text = (_Path(self._repo_root) / rel).read_text(
                        encoding="utf-8"
                    )
                except OSError:
                    text = ""
                # The #1008 gate shape: a `- W4A8=${W4A8:…}` env assignment.
                self._act8_gate = bool(re.search(r"(?m)^\s*-\s*W4A8=\$\{W4A8:", text))
        return self._act8_gate

    def _act8_mode(self) -> str:
        """Which card line + env semantics this slug's int8 knob uses (#1010):
        "optin"    act_format 16bit + capable → the classic enable toggle (#609);
        "inverted" ships int8 AND carries the W4A8 gate → ON by default, OFF
                   injects W4A8=0;
        "fixed"    ships int8, hardcoded compose → property line, no [a] binding;
        "none"     no knob (not capable / not a START launch)."""
        if not self._act8_capable():
            return "none"
        if self._act8_ships_int8():
            return "inverted" if self._act8_gate_capable() else "fixed"
        return "optin"

    # ── tri-state thinking toggle (#1014 L3) ──────────────────────────────────────
    #
    # For slugs whose registry row carries a 'thinking' sampler profile (L2),
    # the serve-confirm offers inherit / force-on / force-off.  Injection rides
    # the SAME env-prefix path as the int8 knob (#609): `env K=V bash
    # scripts/switch.sh …` → compose passthrough (`- ENABLE_THINKING=${ENABLE_THINKING:-false}`)
    # → the entrypoint picks the matching model-card sampler row (#984/#1014 L1).
    #   inherit → NO env injected: the entrypoint's own default applies.
    #   on      → ENABLE_THINKING=true  (thinking row: temp/top_p/presence).
    #   off     → ENABLE_THINKING=false — EXPLICIT, per the #1010 lesson: if the
    #             user's shell exports ENABLE_THINKING=true, inherit would ride
    #             it in; force-off pins the instruct row regardless.
    # No model ships think-default today, so "resolved thinking" == force-on;
    # an inherit+think-default model would slot in here without shape change.

    _THINKING_CYCLE = ("inherit", "on", "off")
    # The sampler vars the qwen3.8 composes pass through and the entrypoint's
    # `:=` row-defaults key on.  A non-empty value in the cockpit's OWN shell
    # rides the passthrough and WINS over both card rows — that is the explicit
    # override [r] clears.
    _SAMPLER_OVR_VARS = ("TEMP", "TEMPERATURE", "TOP_P", "TOP_K", "PRESENCE_PENALTY")

    def _thinking_profiles(self) -> Optional[dict]:
        """The slug's 'thinking' sampler row from the registry (L2 emit join);
        None when absent → no toggle rendered (#1014: profile-less slugs are
        unchanged)."""
        row = getattr(getattr(self._serve_ctx, "entry", None), "row", None)
        prof = getattr(row, "sampler_profiles", None)
        if not isinstance(prof, dict):
            return None
        trow = prof.get("thinking")
        return trow if isinstance(trow, dict) and trow else None

    def _thinking_capable(self) -> bool:
        """True iff this is a START-mode serve of a slug WITH a thinking
        profile.  STOP/download modes never offer launch knobs."""
        ctx = self._serve_ctx
        return bool(
            ctx is not None
            and ctx.mode == "start"
            and ctx.entry is not None
            and self._thinking_profiles() is not None
        )

    def _thinking_resolved_on(self) -> bool:
        """True iff the RESOLVED mode is thinking.  No registry entry ships
        think-default today, so this is force-on only; an inherit state on a
        hypothetical think-default model would resolve here too."""
        return self._thinking_capable() and (
            self._thinking == "on"
            or (self._thinking == "inherit" and self._ships_think_default())
        )

    @staticmethod
    def _ships_think_default() -> bool:
        """Whether any current registry entry defaults thinking ON: none do
        (every shipped compose pins enable_thinking:false).  Kept as a named
        seam so the resolved-mode predicate reads honestly."""
        return False

    def action_cycle_thinking(self) -> None:
        """[t] → cycle inherit → force-on → force-off → inherit.  No-op where
        the card binds no [t] (check_action hides the key there)."""
        if not self._thinking_capable():
            return
        i = self._THINKING_CYCLE.index(self._thinking)
        nxt = self._THINKING_CYCLE[(i + 1) % len(self._THINKING_CYCLE)]
        self._thinking = nxt
        if nxt != "on":
            self._sampler_reset = False   # the reset line only shows while ON
        self._render_serve_card()

    def action_reset_sampler(self) -> None:
        """[r] → pin the launch to the card's sampler row by clearing inherited
        TEMP/TOP_P/PRESENCE overrides (offered while thinking resolves ON)."""
        if not self._thinking_resolved_on():
            return
        self._sampler_reset = True
        self._render_serve_card()

    # ── persisted thinking pin (#1014 follow-up) ────────────────────────────────
    #
    # [T] stores the CURRENT tri-state choice as CLUB3090_THINKING_<MODEL> in the
    # club-3090 settings (club3090.env, through the one writer — #1466), the
    # store switch.sh reads: its launch path resolves the pin (the shell wins)
    # and injects ENABLE_THINKING accordingly, so the modal choice survives the
    # session. An old pin in the repo .env is read last, so the stored one wins.

    def _thinking_model(self) -> str:
        """The MODEL-id this serve belongs to (the pin is per-model, not per-slug)."""
        row = getattr(getattr(self._serve_ctx, "entry", None), "row", None)
        return str(getattr(row, "model", "") or "")

    def _thinking_pin_key(self) -> str:
        """CLUB3090_THINKING_<MODELID uppercased, non-alnum→_> — mirrors
        compose_registry.model_thinking_pin_key, which switch.sh resolves the
        pin with (qwen3.6-27b → CLUB3090_THINKING_QWEN3_6_27B)."""
        suffix = "".join(c if c.isalnum() else "_" for c in self._thinking_model()).upper()
        return f"CLUB3090_THINKING_{suffix}"

    def _pin_notify(self, message: str, severity: str = "information") -> None:
        """Toast via the app when mounted (tests build this modal bare)."""
        try:
            self.app.notify(message, title="Thinking default", severity=severity, timeout=6)
        except Exception:
            pass

    def _save_thinking_pin(self, key: str, value: str) -> bool:
        """Store KEY=VALUE in club3090.env through the one writer (replaces any
        existing assignment, keeps every other line). False — with the reason
        shown — when the store refuses or can't be written, or when there is no
        repo root (a bare modal)."""
        from rich.markup import escape

        from . import settings_store as _ss

        if self._repo_root is None:
            return False
        try:
            _ss.save({key: value})
        except _ss.SettingsError as e:
            self._pin_notify(f"Not saved: {escape(str(e))}", "error")
            return False
        if _ss.source(key, self._repo_root) == "shell":
            self._pin_notify(
                f"Saved, but {key} is also set in your shell, which wins for this "
                "session and for launches from it.", "warning")
        return True

    def _thinking_persisted_source(self) -> str:
        """Where the effective pin comes from (shell / club3090.env / secrets.env
        / repo .env), '' when unset or without a repo root."""
        from . import settings_store as _ss

        if self._repo_root is None:
            return ""
        return _ss.source(self._thinking_pin_key(), self._repo_root) or ""

    def _thinking_persisted(self) -> str:
        """The model's thinking pin as switch.sh resolves it (the loader: the
        shell, the club-3090 settings, then the repo .env): 'on' | 'off' | ''
        (absent / unparseable → none; no repo root → none)."""
        from . import settings_store as _ss

        key = self._thinking_pin_key()
        if not key.startswith("CLUB3090_THINKING_") or self._repo_root is None:
            return ""
        val = (_ss.get(key, self._repo_root) or "").strip().lower()
        return val if val in ("on", "off") else ""

    def action_persist_thinking(self) -> None:
        """[T] → persist the CURRENT thinking choice as the model's default
        (#1014 follow-up).  inherit offers nothing to persist (check_action
        hides the key); on/off store the pin and refresh the card so the
        persisted line reflects the new value.  A no-op when the repo root is
        unknown — never a silent fake success."""
        if not self._thinking_capable() or self._thinking not in ("on", "off"):
            return
        if self._save_thinking_pin(self._thinking_pin_key(), self._thinking):
            self._render_serve_card()

    def _thinking_env_pairs(self) -> list[str]:
        """ENABLE_THINKING pairs per toggle state: [] for inherit (no env — the
        entrypoint's own false default applies), true/false for the forced
        states (both EXPLICIT — see the #1010 note above)."""
        if not self._thinking_capable():
            return []
        if self._thinking == "on":
            return ["ENABLE_THINKING=true"]
        if self._thinking == "off":
            return ["ENABLE_THINKING=false"]
        return []

    def _sampler_overrides(self) -> dict:
        """Non-empty sampler env INHERITED from the cockpit's own shell — these
        ride the compose passthrough into the container and beat both card rows
        (`:=` only fills unset/null).  {} when nothing is exported."""
        if not self._thinking_capable():
            return {}
        import os as _os

        out: dict = {}
        for var in self._SAMPLER_OVR_VARS:
            val = str(_os.environ.get(var, "") or "").strip()
            if val:
                out[var] = val
        return out

    def _sampler_reset_pairs(self) -> list[str]:
        """Empty-string pins neutralising inherited sampler overrides for THIS
        launch: compose passes `TEMP=` through as empty and the entrypoint's
        `${TEMP:=…}` treats empty as null → the card row applies.  Only emitted
        when the reset is armed AND something was actually inherited (pinning
        empties with nothing inherited would just be noise)."""
        ovr = self._sampler_overrides()
        if not (self._sampler_reset and self._thinking_resolved_on() and ovr):
            return []
        return [f"{var}=" for var in ovr]

    def _fmt_sampler_val(self, v: Any) -> str:
        """Compact numeric for a card sampler cell ('1' / '0.95'); '?' when the
        registry row carries something non-numeric (never fabricate)."""
        try:
            return f"{float(v):g}"
        except (TypeError, ValueError):
            return "?"

    def _thinking_card_lines(self) -> list[str]:
        """The serve-card lines for the thinking knob — pure over modal state,
        so tests assert the rendered contract directly.  [] where the knob is
        not offered (profile-less slug / non-START mode) → no toggle rendered.
        The trailing line surfaces the PERSISTED pin (#1014 follow-up) as
        switch.sh resolves it, and where it comes from."""
        if not self._thinking_capable():
            return []
        prof = self._thinking_profiles() or {}
        lines: list[str] = []
        if self._thinking == "inherit":
            lines.append(
                "  [bold]thinking[/bold] [dim]inherit[/dim] — no env injected "
                "(entrypoint default: off → instruct row) · \\[t] force-on"
            )
        elif self._thinking == "on":
            lines.append(
                "  [bold]thinking[/bold] [green]FORCE-ON[/green] "
                "([green]ENABLE_THINKING=true[/green]) · \\[t] cycle"
            )
            lines.append(
                f"  [bold]sampler[/bold] thinking row: temp "
                f"{self._fmt_sampler_val(prof.get('temperature'))} · top_p "
                f"{self._fmt_sampler_val(prof.get('top_p'))} · presence "
                f"{self._fmt_sampler_val(prof.get('presence_penalty'))}"
                "  [dim](model card)[/dim]"
            )
            ovr = self._sampler_overrides()
            if self._sampler_reset or not ovr:
                lines.append(
                    "  [bold]sampler[/bold] card defaults apply"
                    + (" — inherited overrides cleared" if self._sampler_reset else "")
                    + " · \\[r] reset to card defaults"
                )
            else:
                shown = ", ".join(f"{k}={v}" for k, v in sorted(ovr.items()))
                lines.append(
                    "  [yellow]⚠ shell overrides beat the card row:[/yellow] "
                    f"{shown} · \\[r] reset to card defaults"
                )
        else:
            lines.append(
                "  [bold]thinking[/bold] FORCE-OFF "
                "([yellow]ENABLE_THINKING=false[/yellow] — pins the instruct row even "
                "if the shell exports true) · \\[t] cycle"
            )
        # Persisted default (#1014 follow-up) — what switch.sh will resolve on
        # later launches. inherit has nothing to save ([T] is gated off there).
        persisted = self._thinking_persisted()
        disp = persisted if persisted else "none"
        src = self._thinking_persisted_source() if persisted else ""
        where = f" from {src}" if src else ""
        suffix = (
            f" · \\[T] save '{self._thinking}' as default"
            if self._thinking != "inherit"
            else ""
        )
        lines.append(f"  [dim]persisted default: {disp} ({self._thinking_pin_key()}){where}{suffix}[/dim]")
        return lines

    # ── steering (QEngine) ────────────────────────────────────────────────────────
    #
    # A refusal-removal vector is optional and off unless the user turns it on. The
    # launch card shows what THIS launch would use: the saved STEERING (switch.sh
    # reads the same one), or a choice made here with [v], which goes in front of the
    # serve command like the other knobs and is saved nowhere. [V] saves it for the
    # slug. A vector that isn't on disk is fetched by switch.sh before it stops the
    # running model, so [v] works without downloading first.

    def set_steering(self, view, status: str = "") -> None:
        """The slug's vectors have been read (or a [V] save came back)."""
        self._steering = view
        self._steer_status = status
        self._render_serve_card()
        self.refresh_bindings()

    def _steering_ready(self, mode: str) -> bool:
        ctx, v = self._serve_ctx, self._steering
        return bool(ctx is not None and ctx.mode == mode and v is not None
                    and v.supported and v.usable)

    def _steer_value(self) -> str:
        """The STEERING this launch uses."""
        return self._steering.value if self._steer_choice is None else self._steer_choice

    def _steering_card_lines(self) -> list[str]:
        """The launch card's steering lines; [] for a slug that has no vector."""
        from . import steering_store as _st

        if not self._steering_ready("start"):
            return []
        v, value = self._steering, self._steer_value()
        name, asked = _st.split(value)
        words = _st.value_words(value)
        where = "this launch only" if self._steer_choice is not None else _st.source_words(v.source)
        head = f"[green]{words}[/green]" if name else f"[dim]{words}[/dim]"
        line = f"  [bold]steering[/bold] {head}" + (f", {where}" if where else "")
        row = v.row(name)
        keys = "\\[v] change" if name or len(v.usable) > 1 else "\\[v] on"
        if self._steer_choice is not None:
            keys += " · \\[V] save for this slug"
        if not name:
            lines = [f"{line} · {keys}"]
        else:
            lines = [f"{line} [dim]({_markup_escape(name)})[/dim]",
                     f"           [dim]{_markup_escape(_st.short_note(row))}[/dim] · {keys}"]
            if asked:
                lines.append("           [dim]the gateway adds a second model name ending in -steered; "
                             "the plain name stays unsteered[/dim]")
            if row is not None and row.missing:
                lines.append(f"           [dim]not on disk: the launch downloads it first ({row.size})[/dim]")
        if self._steer_choice is None:
            lines += [f"  [red]✗ {_markup_escape(e)}[/red]" for e in v.errors]
        if self._steer_status:
            lines.append(self._steer_status)
        return lines

    def _steering_download_line(self) -> str:
        """The download card's steering line; "" for a slug that has no vector."""
        from . import steering_store as _st

        if not self._steering_ready("download"):
            return ""
        row = self._steering.offer
        if row is None:
            have = next((r for r in self._steering.rows if r.default_pick), None)
            if have is None:
                return ""
            return f"  steering [dim]{_markup_escape(have.name)}: {have.disk}, off unless you turn it on[/dim]"
        box = "[green]\\[x][/green]" if self._steer_add else "\\[ ]"
        verb = "leave it out" if self._steer_add else "add"
        return (f"  steering {box} also get the {row.effect.lower()} vector ({row.size}) · \\[v] {verb}\n"
                f"           [dim]{_markup_escape(_st.short_note(row))} with it on; it stays off until "
                "you turn it on[/dim]")

    def action_cycle_steering(self) -> None:
        """[v] on the launch card → the next choice, for this launch only. Back at the
        saved one it says so again (and nothing is added to the command)."""
        from . import steering_store as _st

        if not self._steering_ready("start"):
            return
        nxt = _st.next_value(self._steering, self._steer_value())
        self._steer_choice = None if nxt == self._steering.value else nxt
        self._steer_status = ""
        self._render_serve_card()
        self.refresh_bindings()

    def action_add_steering(self) -> None:
        """[v] on the download card → also get the vector, or not."""
        if self._steering_ready("download") and self._steering.offer is not None:
            self._steer_add = not self._steer_add
            self._render_serve_card()

    def action_save_steering(self) -> None:
        """[V] → save this launch's choice for the slug (``switch.sh --set``)."""
        if self._steering_ready("start") and self._steer_choice is not None:
            value, self._steer_choice = self._steer_choice, None
            self.app.save_steering(self, self._serve_slug(), value)  # type: ignore[attr-defined]

    # ── presentation predicates ───────────────────────────────────────────────────

    def _act8_capable(self) -> bool:
        """True iff this serve targets a slug wired for the W4A8 int8-activation
        knob (registry act8_capable). START mode only — the knob is a launch flag."""
        ctx = self._serve_ctx
        if ctx is None or ctx.mode != "start" or ctx.entry is None:
            return False
        return bool(getattr(getattr(ctx.entry, "row", None), "act8_capable", False))

    @staticmethod
    def _act8_pref_default() -> bool:
        """The 'prefer int8 activations where capable' Settings default (else OFF)."""
        try:
            from .__main__ import load_settings

            return bool(load_settings().get("prefer_int8_activations"))
        except Exception:
            return False

    @property
    def _is_serve(self) -> bool:
        """True iff this is a state-aware SERVE-of-a-catalog-slug confirm."""
        return self._serve_ctx is not None

    @property
    def _is_stop_mode(self) -> bool:
        return bool(self._serve_ctx is not None and self._serve_ctx.mode == "stop")

    @property
    def _serve_mode(self) -> str:
        return self._serve_ctx.mode if self._serve_ctx is not None else ""

    @property
    def _is_download_modal(self) -> bool:
        """Download UX mode — 'download' (offer Download) or 'downloading' (show
        progress + Cancel).  A DISK action: NO reconcile gate (claims no GPU)."""
        return self._serve_mode in ("download", "downloading")

    @property
    def _has_conflict(self) -> bool:
        """Reconcile landed AND it is unsafe (a live model holds the GPU)."""
        rec = self._reconcile
        return bool(rec is not None and not rec.safe)

    def compose(self) -> ComposeResult:
        if self._is_serve:
            ctx = self._serve_ctx
            verb = {
                "stop": "Stop", "download": "Download", "downloading": "Downloading",
            }.get(ctx.mode, "Start")
            slug = getattr(ctx.entry, "slug", "") or self._serve_slug()
            with Vertical():
                yield Label(f"{verb} · {slug}", classes="confirm-title")
                yield Static("", id="confirm-body")
                # Controls live ONLY in the footer (no on-screen button row, no
                # phantom placeholder) — matches the rest of the app.
                yield Footer()
            return
        with Vertical():
            yield Label(f"Confirm · {self._plan.description}", classes="confirm-title")
            yield Static("Re-running reconcile gate (fresh detect)…", id="confirm-body")
            # Controls live ONLY in the footer (Confirm / the override / Cancel),
            # gated per-state by check_action — same as the serve modal.  No
            # duplicate on-screen button row (the old buttons + footer showed the
            # same keys twice).
            yield Footer()

    def on_mount(self) -> None:
        # FASTER PAINT: render the card IMMEDIATELY from cached fields, THEN run
        # the fresh reconcile detect in the BACKGROUND (run_reconcile_for_modal is
        # a @work worker).  The card never blocks on the detect; only the
        # destructive Start/Stop is disabled until the detect lands (set_reconcile
        # enables it).  The WRITE still waits for the detect — paint un-blocks, the
        # write never does.
        if self._is_serve:
            self._render_serve_card()
            entry = self._serve_ctx.entry
            if getattr(entry, "engine", "") == "qengine" and self._serve_mode in ("start", "download"):
                self.app.load_steering(self, entry.slug)  # type: ignore[attr-defined]
        # Download modes are a DISK action — no GPU claim, so NO reconcile gate.
        # Render the card + (while downloading) tick live ⏳NN% progress; the
        # Download/Cancel keys are enabled immediately (no detect to wait for).
        if self._is_download_modal:
            if self._serve_mode == "downloading":
                self._dl_timer = self.set_interval(1.0, self._render_serve_card)
            self.refresh_bindings()
            return
        # Re-run the gate (fresh detect) before enabling any commit affordance.
        self._set_force_binding_label(self._force_label())   # footer override label
        # Gate the plan this card would DISPATCH: in stop mode that is the targeted
        # Stop (#1939), so the card can say which models stay up.
        gate_plan = self._plan
        ctx = self._serve_ctx
        if self._is_serve and ctx is not None and ctx.mode == "stop" and ctx.stop_plan is not None:
            gate_plan = ctx.stop_plan
        self.app.run_reconcile_for_modal(self, gate_plan)  # type: ignore[attr-defined]
        self.refresh_bindings()

    def _serve_slug(self) -> str:
        ctx = self._serve_ctx
        if ctx is not None and ctx.entry is not None:
            return getattr(ctx.entry, "slug", "") or ""
        return ""

    def _download_card_text(self, entry) -> str:
        """The Download-UX card body — what fetching this slug's weights entails
        (mode 'download') or live progress (mode 'downloading')."""
        w = getattr(entry, "weights", None) if entry is not None else None
        slug = getattr(entry, "slug", "") or self._serve_slug()
        if self._serve_mode == "downloading":
            pct = getattr(entry, "download_pct", None)
            # Prefer the slug-keyed tracker: it survives a catalog refresh that
            # rebuilt `entry` (whose download_pct is briefly None until the worker's
            # next tick re-stamps it), so the card never falls back to "starting…".
            try:
                info = self.app._active_downloads().get(slug)  # type: ignore[attr-defined]
                if info is not None and info.get("pct") is not None:
                    pct = info["pct"]
            except Exception:
                pass
            bar = ""
            if pct is not None:
                fill = max(0, min(20, round(pct / 5)))
                bar = f"  [{'█' * fill}{'░' * (20 - fill)}] {pct}%"
            repo = (w.hf_repo if w else "") or "?"
            return (
                f"  [bold]{slug}[/bold]\n"
                f"  downloading [dim]{repo}[/dim]\n"
                f"{bar or '  ⏳ starting…'}\n\n"
                "  [dim]⏳ runs in the background — Esc closes this (download "
                "continues) · [cyan]k[/cyan] cancels the download[/dim]"
            )
        # mode "download"
        # Hardware-incompatibility interstitial (still proceedable): the slug's
        # kernels can't run on THIS rig's card (required_sm gate) — say so
        # BEFORE the size/disk pitch so nobody downloads 20 GB expecting it to
        # boot here. Download stays allowed (staging for another rig / a future
        # GPU is legitimate).
        _hw_warn = ""
        fv = getattr(entry, "fit", None) if entry is not None else None
        if fv is not None and getattr(fv, "verdict", "") == "incompatible-hw":
            got = getattr(fv, "card_sm", None)
            got_s = f" — this rig's card is sm_{got:g}" if got is not None else ""
            _hw_warn = (
                f"  [red]⊘ no compatible hardware detected[/red] — this slug "
                f"[bold]{fv.hw_requirement()}[/bold]{got_s}.\n"
                "  [yellow]It will NOT boot on this machine.[/yellow] You can still "
                "download the weights\n"
                "  (e.g. to stage them for another rig), but serving here will be refused.\n\n"
            )
        if w is None or not w.hf_repo:
            return (
                f"  [bold]{slug}[/bold]\n\n"
                f"{_hw_warn}"
                "  [yellow]⚠ no direct download recipe[/yellow] — these weights are "
                "manual (no HF repo wired).\n  See the model profile's manual_note."
            )
        size = f"~{w.size_gb:.0f} GB" if w.size_gb else "size unknown"
        fits, free_gb, need_gb = self.app._data.download_fits_disk(w)  # type: ignore[attr-defined]
        disk = (
            f"  [green]● fits[/green] — {free_gb:.0f} GB free / ~{need_gb:.0f} GB needed"
            if fits else
            f"  [red]✗ may not fit[/red] — {free_gb:.0f} GB free / ~{need_gb:.0f} GB needed"
        )
        warn = ""
        if (getattr(entry, "weights_state", "") or "") == WEIGHTS_PARTIAL:
            warn = ("  [yellow]⚠ partial download on disk — Download resumes it[/yellow]"
                    "  [dim]· \\[x] removes it instead[/dim]\n")
        dest = self._weights_location(w)
        steer = self._steering_download_line()
        return (
            f"  [bold]{slug}[/bold]   [dim]weights not on disk[/dim]\n"
            f"{_hw_warn}"
            f"  repo   [dim]{w.hf_repo}[/dim]   ({size})\n"
            + (f"  to     [dim]{dest}[/dim]\n" if dest else "")
            + f"{disk}\n"
            + (f"{steer}\n" if steer else "")
            + f"{warn}\n"
            "  [dim]⏎ Download (streams in the background, progress in the list) · "
            "Esc Cancel[/dim]"
        )

    # ── the slug's weights on this disk (#1814 follow-up) ─────────────────────────

    def _weights_location(self, meta: Any) -> str:
        """The folder the catalog's on-disk check reads for ``meta``: the model dir
        + the recipe's subdir (+ the glob's own folder when it names one, the
        shared-parent layout weights_state_for probes).  Escaped for markup; ""
        when there's no recipe or no model dir to join."""
        from pathlib import Path as _Path, PurePosixPath as _PPath
        if meta is None or not getattr(meta, "subdir", ""):
            return ""
        try:
            p = _Path(self.app._data.weights_model_dir()) / meta.subdir  # type: ignore[attr-defined]
        except Exception:
            return ""
        sub = str(_PPath(getattr(meta, "verify_glob", "") or "").parent)
        if sub not in ("", "."):
            p = p / sub
        return _markup_escape(str(p))

    def _weights_removable(self) -> bool:
        """[x] Remove weights — offered while the slug's weights (or part of them)
        are on disk and the card isn't for the slug that's serving them: Start mode
        with them present, or Download mode over a partial download.  Not while
        serving (stop mode) or downloading; weights.sh refuses those anyway."""
        ctx = self._serve_ctx
        if ctx is None or ctx.entry is None:
            return False
        ws = getattr(ctx.entry, "weights_state", "") or ""
        return ((ctx.mode == "start" and ws == WEIGHTS_PRESENT)
                or (ctx.mode == "download" and ws == WEIGHTS_PARTIAL))

    def _weights_card_lines(self, entry: Any) -> list[str]:
        """Where this slug's weights live on this disk, from cached fields: the
        recipe's folder with its state and size, and each companion the registry
        lists (a drafter, a vision projector).  [x] opens the full view
        (weights.sh show), which is the authority on what a removal touches."""
        w = getattr(entry, "weights", None)
        ws = getattr(entry, "weights_state", "") or ""
        loc = self._weights_location(w)
        if not loc:
            return ["  [bold]weights[/bold] [dim]not in the weights catalog — "
                    "the compose names its own files[/dim]"]
        state = {
            WEIGHTS_PRESENT: "[green]● on disk[/green]",
            WEIGHTS_PARTIAL: "[yellow]⚠ partial[/yellow]",
            WEIGHTS_ABSENT: "[dim]not on disk[/dim]",
        }.get(ws, "")
        size = f"  [dim]~{w.size_gb:.0f} GB[/dim]" if getattr(w, "size_gb", None) else ""
        lines = [f"  [bold]weights[/bold] {loc}  {state}{size}".rstrip()]
        index = getattr(self.app._data, "_weights_index_cache", None) or {}  # type: ignore[attr-defined]
        for ck in getattr(entry, "weights_companions", None) or []:
            cvar = ck.split(":", 1)[1] if ":" in ck else ck
            cloc = self._weights_location(index.get((entry.model, cvar)))
            if cloc:
                lines.append(f"          + {cloc}  [dim]({_markup_escape(cvar)})[/dim]")
        if self._weights_removable():
            lines.append("          [dim]\\[x] remove weights — a dry run first lists "
                         "exactly what goes[/dim]")
        elif self._serve_mode == "stop" and ws == WEIGHTS_PRESENT:
            lines.append("          [dim]serving now — stop it before removing its weights[/dim]")
        return lines

    # ── SERVE card (immediate, then reconcile-enriched) ───────────────────────────

    def _render_serve_card(self) -> None:
        """Render the 'what am I about to do' card from the staged CatalogEntry's
        CACHED fields (model · quant/engine · KV/ctx · measured TPS/8-pack · status
        · fit verdict).  Painted on mount — does NOT wait for the detect.  The
        reconcile/teardown line is filled in by set_reconcile once it lands."""
        try:
            body = self.query_one("#confirm-body", Static)
        except Exception:
            return
        ctx = self._serve_ctx
        entry = ctx.entry if ctx is not None else None
        if self._is_download_modal:
            body.update(self._download_card_text(entry))
            return
        lines: list[str] = []
        if entry is not None:
            lines.append(
                f"  [bold]{entry.slug}[/bold]   "
                f"{_status_glyph(entry.status)} {entry.status or '—'}"
            )
            lines.append(
                f"  [bold]model[/bold]  {entry.model or '—'}"
                f"   [bold]engine[/bold] {entry.engine or '—'}"
                f"   [bold]topo[/bold] {entry.topology or '—'}"
            )
            lines.append(
                f"  [bold]ctx[/bold]    {entry.ctx_label or '—'}"
                f"   [bold]measured[/bold] {entry.measurement.tps_label} TPS"
                f"  ·  8pk {entry.measurement.quality_label}"
            )
            # Fit verdict — the fit that moved OUT of the Catalog column now lives
            # here.  Glyph + verdict + ~VRAM/band for THIS rig.
            fv = entry.fit
            fit_line = f"{fv.glyph} {fv.verdict}"
            if fv.vram_est_gb is not None:
                fit_line += f"  ~{float(fv.vram_est_gb):.1f} GiB"
                if fv.band_gb is not None:
                    fit_line += f" / {float(fv.band_gb):.1f} GiB band"
            lines.append(f"  [bold]fit[/bold]    {fit_line}")
            if fv.verdict == "incompatible-hw":
                got = fv.card_sm
                got_s = f" — this rig's card is sm_{got:g}" if got is not None else ""
                lines.append(
                    f"  [red]⊘ no compatible hardware detected[/red] — "
                    f"{fv.hw_requirement()}{got_s}. "
                    "[yellow]Serving here will NOT boot.[/yellow]"
                )
            # Where the weights live on this disk, and [x] to remove them (#1814).
            lines.extend(self._weights_card_lines(entry))
            # int8-activation knob (#609/#1010) — three shapes by slug class:
            # "optin" (16bit + capable, the classic enable), "inverted" (ships
            # int8 + W4A8 gate → ON default, [a] disables via W4A8=0), "fixed"
            # (ships int8, hardcoded compose → property line, no binding).
            # Figures are per-model and drift — pointed at the learnings note
            # instead of a hardcoded % that goes stale (#1010).
            mode = self._act8_mode()
            _model = str(getattr(entry.row, "model", "") or "")
            learn = f" · figures in learnings/{_model}.md" if _model else ""
            if mode == "optin":
                if self._act8_on:
                    lines.append(
                        "  [bold]int8 acts[/bold] [green]ON[/green] "
                        "([green]W4A8=1[/green] — W4A8 prefill "
                        f"win, quality-tied ⚑{learn}) · \\[a] toggle"
                    )
                else:
                    lines.append(
                        "  [bold]int8 acts[/bold] [dim]off[/dim] "
                        f"(W4A8 int8 activations ⚑ experimental{learn}) · \\[a] enable"
                    )
            elif mode == "inverted":
                if self._act8_on:
                    lines.append(
                        "  [bold]int8 acts[/bold] [green]ON[/green] "
                        "(shipped default — W4A8 int8 activations, quality-tied ⚑"
                        f"{learn}) · \\[a] disable"
                    )
                else:
                    lines.append(
                        "  [bold]int8 acts[/bold] [dim]off[/dim] "
                        "(W4A16 via [green]W4A8=0[/green] — gives up the int8 prefill "
                        f"win{learn}) · \\[a] enable"
                    )
            elif mode == "fixed":
                lines.append(
                    "  [bold]int8 acts[/bold] [green]ON[/green] (shipped — compose "
                    "hardcodes [green]int8 activations[/green], no launch "
                    f"knob ⚑{learn})"
                )
            # Tri-state thinking toggle (#1014 L3) — rendered ONLY for slugs
            # whose registry row carries a 'thinking' sampler profile.
            if self._thinking_capable():
                lines.extend(self._thinking_card_lines())
            lines.extend(self._steering_card_lines())
            note = (entry.status_note or "").strip()
            if note:
                lines.append(f"  [bold]caveat[/bold] [yellow]{note}[/yellow]")
        else:
            lines.append(f"  [bold]{self._serve_slug() or self._plan.description}[/bold]")
        # Non-functional slug → Force Start serves an UNVALIDATED config (switch.sh
        # refuses it without --force).  Make that explicit, not just implied by the
        # status badge.
        ctx = self._serve_ctx
        if ctx is not None and ctx.force_required and ctx.mode == "start":
            lines.append(
                "  [yellow]⚠ experimental — Force Start serves an UNVALIDATED "
                "config (not gate-passed).[/yellow]"
            )
        # #1939 §4: the other way to serve it — a pod next to what's running. The
        # reconcile line below says what Start stops; this says what a pod would.
        off = ctx.pod_offer if ctx is not None and ctx.mode in ("start", "stop") else None
        if off is not None:
            if off.blocked:
                lines.append(f"  [bold]p[/bold] Add as pod  [dim]unavailable: {off.blocked}[/dim]")
            else:
                cards = ",".join(str(c) for c in off.cards)
                lines.append(
                    f"  [bold]p[/bold] Add as pod  runs alongside as pod [bold]{off.name}[/bold] "
                    f"on GPU {cards}, port {off.port}; stops nothing"
                )
        # #1939: the cards Start serves on when other models run (the gate and
        # switch.sh's preflight check only those), or why it checks every card.
        sc = ctx.start_cards if ctx is not None and ctx.mode == "start" else None
        if sc is not None and sc.cards:
            lines.append(f"  [bold]⏎[/bold] Start  on GPU {','.join(str(c) for c in sc.cards)}")
        elif sc is not None and sc.note:
            lines.append(f"  [bold]⏎[/bold] Start  [dim]checks every GPU: {sc.note}[/dim]")
        # The reconcile / teardown line — a placeholder until the detect lands.
        lines.append("")
        lines.append(self._reconcile_line())
        body.update("\n".join(lines))

    def _reconcile_line(self) -> str:
        """The reconcile/teardown status line for the SERVE card.

        - before reconcile resolves: "checking rig state…" (Start/Stop disabled).
        - STOP mode: the running container being torn down.
        - START · gate clear: nothing to tear down.
        - START · conflict: the conflicting model(s) Start would stop, with GPU.
        """
        rec = self._reconcile
        ctx = self._serve_ctx
        if rec is None:
            return "  [dim]checking rig state…[/dim]"
        stays = _stays_up_text(rec)
        if ctx is not None and ctx.mode == "stop":
            con = ctx.serving_container or self._serve_slug() or "the running model"
            frees = f"GPU {', '.join(map(str, rec.pending_gpus))}" if (
                rec.target and rec.pending_gpus) else "its GPUs"
            return (f"  [yellow]⏹ stops[/yellow] container [red]{con}[/red] (frees {frees})"
                    + (f"\n{stays}" if stays else ""))
        replaced = [
            f"[red]{c.slug or c.name}[/red]" + (f" on GPU {c.gpus}" if c.gpus else "")
            for c in (getattr(rec, "replaces", None) or [])
        ]
        if rec.safe and replaced:
            # #1939: a Start on named cards. switch.sh stops the Catalog model it
            # last started, wherever it runs, then checks the named cards.
            return (f"  [yellow]⏹ replaces[/yellow] {', '.join(replaced)} (the Catalog model);"
                    f" nothing else in the way."
                    + (f"\n{stays}" if stays else ""))
        if rec.safe:
            return ("  [green]● gate clear[/green] — GPU free, nothing to tear down."
                    + (f"\n{stays}" if stays else ""))
        # START with a conflict → warn that Start performs teardown-then-serve.
        parts: list[str] = list(replaced)
        for c in rec.conflicts:
            g = f" on GPU {c.gpus}" if c.gpus else (
                "" if rec.card_map_ok else " (cards unknown)")
            parts.append(f"[red]{c.slug or c.name}[/red]{g}")
        for gc in rec.gpu_conflicts:
            parts.append(f"[red]GPU{gc.gpu_index}[/red] ({gc.mem_used_mib} MiB)")
        for inst in rec.estate_claims:
            parts.append(f"estate [red]{inst.get('name', '?')}[/red] (GPU {inst.get('gpus', [])})")
        who = ", ".join(parts) if parts else "the running model"
        return (f"  [yellow]⚠ Starting this will STOP[/yellow] {who} — then serve."
                + (f"\n{stays}" if stays else ""))

    def _primary_conflict_name(self) -> str:
        """A SHORT, markup-free name for the model a warned-Start would stop —
        for the footer relabel (the card's _reconcile_line carries the full,
        marked-up list).  Same source order: container slug/name → estate name →
        bare GPU → generic."""
        rec = self._reconcile
        if rec is None:
            return "running model"
        for c in rec.conflicts:
            if c.slug or c.name:
                return c.slug or c.name
        for inst in rec.estate_claims:
            name = inst.get("name")
            if name:
                return name
        for gc in rec.gpu_conflicts:
            return f"GPU{gc.gpu_index}"
        return "running model"

    def _set_start_binding_label(self, label: str) -> None:
        """Relabel THIS modal's footer Start key in place.

        ``self._bindings`` is a per-instance copy of the class BINDINGS (DOMNode
        copies it at init), so swapping the frozen ``start`` Binding for one with
        a new ``description`` affects ONLY this short-lived modal — never the
        class or a sibling modal.  The Footer renders ``binding.description``, so
        this is how the warned conflict-Start surfaces "Start (stops <model>)" in
        the footer.  Caller must refresh_bindings() afterwards (set_reconcile
        does)."""
        for bindings in self._bindings.key_to_bindings.values():
            for i, b in enumerate(bindings):
                if b.action == "start" and b.description != label:
                    bindings[i] = dataclasses.replace(b, description=label)
                    return

    def set_reconcile(self, rec: ReconcileResult) -> None:
        """Render the reconcile verdict + enable the appropriate commit path.

        Two presentations:
          - SERVE card → refresh the teardown line + enable Start/Stop now that
            the dual-writer detect has resolved.
          - legacy Confirm/Force modal → the original safe/unsafe rendering.
        """
        self._reconcile = rec
        if self._is_serve:
            self._render_serve_card()
            # Surface the teardown in the FOOTER too (not only the card body): on a
            # conflicting Start, relabel the footer key "Start (stops <model>)" so
            # the destructive affordance is visible where the user reads controls.
            ctx = self._serve_ctx
            if ctx is not None and ctx.mode == "start":
                # "Force Start" when the slug is non-functional (experimental →
                # switch.sh needs --force); "(stops <model>)" appended when a live
                # model holds the GPU.  Both are the SAME --force re-issue.
                verb = "Force Start" if ctx.force_required else "Start"
                rep = [c.slug or c.name for c in (getattr(rec, "replaces", None) or [])]
                if self._has_conflict:
                    label = f"{verb} (stops {self._primary_conflict_name()})"
                elif rep:
                    label = f"{verb} (replaces {rep[0]})"
                else:
                    label = verb
                self._set_start_binding_label(label)
            # The destructive Start/Stop is now safe to ENABLE (the fresh detect
            # landed).  Footer reflects it via check_action.
            self.refresh_bindings()
            # Focus nothing destructive: there is no button row.  The footer keys
            # (Start/Stop/Cancel) carry the affordance; a stray Enter on an
            # unresolved gate is already guarded (check_action False before rec).
            return

        body = self.query_one("#confirm-body", Static)
        force_label = self._force_label()

        lines: list[str] = [f"  [bold]Command[/bold]  {' '.join(self._plan.cmd)}"]
        wanted = ", ".join(str(g) for g in rec.pending_gpus) if rec.pending_gpus else "—"
        lines.append(f"  [bold]GPUs[/bold]     {wanted}")
        stays = _stays_up_text(rec)

        if rec.safe:
            lines.append("")
            if rec.target:
                # A stop / restart of ONE container (#1939): say what it does to
                # that one, and that the rest stay up.
                op = self._plan.cmd[1] if len(self._plan.cmd) > 1 else ""
                verb = {"stop": "⏹ stops", "restart": "↻ restarts"}.get(op, "acts on")
                lines.append(f"  [yellow]{verb}[/yellow] container [red]{rec.target}[/red] only.")
            else:
                lines.append("  [green]● gate clear[/green] — nothing live overlaps the requested GPUs.")
            if stays:
                lines.append(stays)
        else:
            lines.append("")
            lines.append("  [yellow]⚠ this will tear down / collide with:[/yellow]")
            for c in rec.conflicts:
                g = f" (GPU {c.gpus})" if c.gpus else (
                    "" if rec.card_map_ok else " (cards unknown)")
                slug = f"  [{c.slug}]" if c.slug else ""
                lines.append(f"    • container [red]{c.name}[/red]{g}{slug}")
            for gc in rec.gpu_conflicts:
                lines.append(
                    f"    • GPU{gc.gpu_index} busy ([red]{gc.mem_used_mib} MiB[/red])"
                )
            for inst in rec.estate_claims:
                name = inst.get("name", "?")
                gpus = inst.get("gpus", [])
                lines.append(f"    • estate instance [red]{name}[/red] (GPU {gpus})")
            if rec.note:
                lines.append(f"  [dim]{rec.note}[/dim]")
            if stays:
                lines.append(stays)
            lines.append("")
            lines.append(
                f"  [dim]Confirm is disabled — press [cyan]f[/cyan] to "
                f"[yellow]{force_label}[/yellow] (stops the above).[/dim]"
            )

        body.update("\n".join(lines))
        # Footer-only controls (no button row): relabel the override key per plan
        # ('Switch anyway' / 'Stop everything' / 'Force') + refresh so check_action
        # shows Confirm/override/Cancel for the resolved safe/unsafe verdict.  A
        # stray Enter on an unsafe gate is inert (check_action False + the on_key
        # guard); the override is the explicit `f` key.
        self._set_force_binding_label(force_label)
        self.refresh_bindings()

    # ── key handlers (footer-only — no buttons) ───────────────────────────────────

    def _force_label(self) -> str:
        """Context-appropriate label for the override key (was always 'Force').

        A scene switch tears down what's running, so 'Switch anyway' reads
        clearer; the comprehensive 'off'/stop_all → 'Stop everything'; estate-down
        → 'Stop anyway'; anything else keeps 'Force'."""
        desc = (self._plan.description or "").lower()
        if "stop all" in desc:
            return "Stop everything"
        if self._plan.kind == "scene":
            return "Switch anyway"
        if self._plan.kind == "estate_down":
            return "Stop anyway"
        return "Force"

    def _set_force_binding_label(self, label: str) -> None:
        """Relabel THIS modal's footer override key in place (per-instance copy,
        same mechanism as _set_start_binding_label)."""
        for bindings in self._bindings.key_to_bindings.values():
            for i, b in enumerate(bindings):
                if b.action == "force" and b.description != label:
                    bindings[i] = dataclasses.replace(b, description=label)
                    return

    def on_key(self, event) -> None:
        """SAFETY belt-and-suspenders: stop a stray ``enter`` whenever the
        destructive primary (``confirm`` / ``start``) is gated off (gate unsafe in
        the legacy modal, or not yet resolved).

        check_action returning False for the destructive action makes its
        run_action a no-op but does NOT stop the key event, so Enter would
        otherwise propagate to whatever is focused (in the legacy modal that could
        be the Force button → forcing the very teardown the gate guards).  We stop
        it here so an unresolved/unsafe-gate Enter is genuinely inert.  The
        explicit `f` (legacy force) / `k` (serve stop) keys are untouched."""
        if event.key != "enter":
            return
        # Stop Enter iff NO enter-bound action is currently enabled.  In the serve
        # modal the active enter-action depends on mode (start | download); the
        # legacy modal uses confirm.  Stop/downloading modes have NO enter-action
        # (their key is `k`), so Enter is correctly inert there too.
        enter_actions = ("confirm", "start", "download") if self._is_serve else ("confirm",)
        if not any(self.check_action(a, ()) is True for a in enter_actions):
            event.stop()
            event.prevent_default()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Gate the footer visibility + run_action of every commit key on state.

        SERVE (serve_ctx set) — only the right one verb shows, and ONLY after the
        dual-writer detect resolves (rec is not None):
          - mode "stop"  → ``stop`` shown; confirm/start/force hidden.
          - mode "start" → ``start`` shown; stop/confirm/force hidden.  (The
            conflict warned-Start is the SAME ``start`` action — the teardown is
            folded into _commit, so there is no separate Force.)
        LEGACY (serve_ctx None) — the original Confirm/Force gating:
          - rec None: neither commit key shown (buttons disabled too).
          - gate SAFE   → ``confirm`` shown, ``force`` hidden.
          - gate UNSAFE → ``confirm`` hidden, ``force`` shown.
        Esc/Cancel is always shown.  Inertness on an unresolved/unsafe gate is NOT
        free: it relies on (1) the legacy unsafe branch focusing Cancel (not
        Force), and (2) the on_key guard stopping a stray ``enter`` whenever the
        destructive primary is gated off."""
        rec = self._reconcile
        resolved = rec is not None
        if self._is_serve:
            ctx = self._serve_ctx
            mode = ctx.mode if ctx is not None else ""
            # Download UX modes are a DISK action (no reconcile gate) — enabled
            # immediately, no ``resolved`` requirement.
            if action == "download":
                return mode == "download"
            if action == "cancel_download":
                return mode == "downloading"
            # A DISK read first (the dry run), never a GPU write — no reconcile gate.
            if action == "remove_weights":
                return self._weights_removable()
            # Start/Stop need the fresh detect to have resolved (GPU writes).
            if action == "stop":
                return bool(resolved and mode == "stop")
            if action == "start":
                return bool(resolved and mode == "start")
            # #1939 §4: [p] opens the pod's own modal and then its own gated
            # confirm on the pod's cards, so it needs no resolved detect here.
            # On the serving slug's card (stop) it adds a second copy as a pod.
            if action == "add_as_pod":
                off = ctx.pod_offer if ctx is not None else None
                return bool(mode in ("start", "stop") and off is not None and not off.blocked)
            # W4A8 int8-activation toggle — only where the card binds [a]:
            # the classic opt-in OR the inverted ship-int8 toggle (#609/#1010).
            if action == "toggle_act8":
                return self._act8_mode() in ("optin", "inverted")
            # Tri-state thinking toggle (#1014 L3): [t] only on a START-mode
            # serve of a slug WITH a 'thinking' sampler profile; [r] only while
            # the resolved mode is thinking (the reset line's home).
            if action == "cycle_thinking":
                return self._thinking_capable()
            if action == "reset_sampler":
                return self._thinking_resolved_on()
            # [T] persists the CURRENT choice — nothing to persist at inherit
            # (and per the acceptance contract it neither writes nor removes).
            if action == "persist_thinking":
                return self._thinking_capable() and self._thinking != "inherit"
            # Steering (QEngine): one [v] per card, [V] only with something to save.
            if action == "cycle_steering":
                return self._steering_ready("start")
            if action == "add_steering":
                return self._steering_ready("download") and self._steering.offer is not None
            if action == "save_steering":
                return self._steering_ready("start") and self._steer_choice is not None
            # confirm/force never apply in serve mode.
            if action in ("confirm", "force"):
                return False
            return True
        if action == "toggle_act8":
            return False
        if action in ("cycle_thinking", "reset_sampler", "persist_thinking", "add_as_pod",
                      "cycle_steering", "add_steering", "save_steering"):
            return False
        if action == "confirm":
            return bool(resolved and rec.safe)
        if action == "force":
            return bool(resolved and not rec.safe)
        # stop/start/download/cancel_download/remove_weights never apply in the legacy modal.
        if action in ("stop", "start", "download", "cancel_download", "remove_weights"):
            return False
        return True

    def action_confirm(self) -> None:
        """Enter → commit (legacy modal; only reachable when the gate is safe —
        check_action disables this binding otherwise)."""
        self._commit(force=False)

    def action_force(self) -> None:
        """f → FORCE the teardown (legacy modal; only reachable when the gate is
        unsafe — check_action disables this binding otherwise).  Routes through
        the SAME _commit(force=True) path the old raw on_key handler used."""
        self._commit(force=True)

    def action_start(self) -> None:
        """Enter → START the serve (serve mode).  Only reachable once the
        dual-writer detect RESOLVES (check_action gates it off until then).

        ``--force`` is added in TWO cases: (1) a conflicting model holds the GPU →
        teardown-then-serve (the old Force semantics folded into Start), and
        (2) the slug is NON-functional (experimental/…) → switch.sh refuses it
        without --force, so a Force Start is the only way to launch it (the card +
        footer warn it's an unvalidated config).  Both are the SAME --force
        re-issue; on a clear gate for a functional slug this is a plain serve."""
        ctx = self._serve_ctx
        force_required = bool(ctx is not None and ctx.force_required)
        self._commit(force=self._has_conflict or force_required)

    def action_stop(self) -> None:
        """k → STOP the targeted serving model (serve mode, stop-context only).
        Dispatches the targeted-stop ActionPlan (``docker stop <container>``) — the
        SAME reconcile-gated B3 serving-panel stop path.  Only reachable once the
        detect resolves (check_action gates it off until then)."""
        ctx = self._serve_ctx
        if ctx is None or ctx.stop_plan is None:
            return
        self.app.pop_screen()
        self.app.dispatch_action(ctx.stop_plan)  # type: ignore[attr-defined]

    def action_download(self) -> None:
        """⏎ in download mode → start the weights download (DISK action, no GPU
        gate).  Closes the modal; progress shows live in the catalog listing."""
        ctx = self._serve_ctx
        if ctx is None or ctx.entry is None:
            return
        self.app.pop_screen()
        row = self._steering.offer if self._steer_add and self._steering is not None else None
        self.app.start_download(ctx.entry, steering=row.name if row else "")  # type: ignore[attr-defined]

    def action_add_as_pod(self) -> None:
        """p → serve the slug as a pod next to what's running (#1939 §4). Closes
        this card and opens the pod modal pre-filled from the offer; the write
        then goes through its own confirm, gated on the pod's cards."""
        ctx = self._serve_ctx
        off = ctx.pod_offer if ctx is not None else None
        if ctx is None or ctx.mode not in ("start", "stop") or off is None or off.blocked:
            return
        self.app.pop_screen()
        self.app.open_add_as_pod(off)  # type: ignore[attr-defined]

    def action_cancel_download(self) -> None:
        """k in downloading mode → cancel the in-flight download (Esc just closes,
        leaving it running)."""
        ctx = self._serve_ctx
        if ctx is None or ctx.entry is None:
            return
        self.app.pop_screen()
        self.app.cancel_download(ctx.entry.slug)  # type: ignore[attr-defined]

    def action_remove_weights(self) -> None:
        """[x] → this slug's weights view, straight into its dry run (#1814): what
        a removal would delete, what it frees, every refusal; ⏎ there hands the
        plan to the confirm gate.  The card closes first, so the confirm doesn't
        open over a card that still says the weights are on disk."""
        if not self._weights_removable():
            return
        entry = self._serve_ctx.entry  # type: ignore[union-attr]
        self.app.pop_screen()
        self.app.push_screen(WeightsScreen(entry.slug, status=entry.status, plan_first=True))

    def action_toggle_act8(self) -> None:
        """[a] → flip the int8-activation toggle (#609/#1010). No-op where the
        card shows no binding (check_action hides the key there)."""
        if self._act8_mode() not in ("optin", "inverted"):
            return
        self._act8_on = not self._act8_on
        self._render_serve_card()   # reflect ON/OFF in the card

    @staticmethod
    def _with_act8_env(cmd: list[str], pairs: list[str]) -> list[str]:
        """Prepend `env K=V …` to a serve cmd (#609/#1010). switch.sh runs
        `docker compose`, which reads the env for the compose's passthrough
        variables (`- W4A8=${W4A8:-1}`) → the container boots with them.
        Idempotent per pair."""
        if all(p in cmd for p in pairs):
            return cmd
        return ["env", *pairs, *cmd]

    def _act8_env_prefix(self) -> list[str]:
        """Env pairs to inject per the toggle state (#609/#1010): opt-in ON →
        W4A8=1; ship-int8 OFF → W4A8=0. Both ride the #1008 gate. Never
        VLLM_MARLIN_INPUT_DTYPE: vLLM v0.34.0 removed that path and refuses to
        start if the variable is set at all. [] → launch with the slug's own
        shipped defaults."""
        mode = self._act8_mode()
        if mode == "optin" and self._act8_on:
            return ["W4A8=1"]
        if mode == "inverted" and not self._act8_on:
            return ["W4A8=0"]
        return []

    def _commit(self, *, force: bool) -> None:
        plan = self._plan
        # Launch-knob env (#609/#1010 int8 · #1014 L3 thinking): when a toggle
        # deviates from the slug's shipped default, inject its env into the
        # serve cmd BEFORE the force re-issue (so _with_force still finds the
        # switch.sh positional last).  All three sources share ONE `env …`
        # prefix; _with_act8_env is idempotent per pair.
        pairs: list[str] = []
        tags: list[str] = []
        if plan.kind == "serve":
            act8 = self._act8_env_prefix()
            if act8:
                pairs += act8
                tags.append("+int8-acts" if act8[0].startswith("VLLM_") else "-int8-acts")
            think = self._thinking_env_pairs()
            if think:
                pairs += think
                tags.append("+thinking" if think[0].endswith("true") else "-thinking")
            reset = self._sampler_reset_pairs()
            if reset:
                pairs += reset
                tags.append("card-defaults-sampler")
            if self._steering_ready("start") and self._steer_choice is not None:
                from . import steering_store as _st

                pairs += _st.launch_pairs(self._steer_choice)
                tags.append("+steering" if _st.split(self._steer_choice)[0] else "-steering")
        if pairs:
            # dataclasses.replace keeps every other field: the plan's cards and
            # target (#1939), its env, its confirm / network flags.
            plan = dataclasses.replace(
                plan, cmd=self._with_act8_env(plan.cmd, pairs),
                description=plan.description + " " + " ".join(tags),
            )
        if force and not plan.force:
            # Re-issue the plan as a forced one (with a surfaced reason) so the
            # executor's force path is taken explicitly — never silently.  In serve
            # mode this is the warned-Start teardown-then-serve; in the legacy
            # modal it is the Force override.
            reason = (
                "user accepted teardown via warned Start (stop conflicting model, then serve)"
                if self._is_serve
                else "user accepted teardown via Force override"
            )
            # dataclasses.replace, not a fresh ActionPlan: a rebuilt plan lost
            # its cards and target (#1939), so a forced pod up gated on EVERY
            # card and its teardown stopped every model on the rig.
            plan = dataclasses.replace(
                plan,
                cmd=_with_force(plan),
                description=plan.description + " (FORCED)",
                force=True,
                force_reason=reason,
            )
        self.app.pop_screen()
        if self._on_confirm is not None:
            # Alternate commit path (e.g. a validation launch that streams via
            # run_validation rather than the gated execute_action).
            self._on_confirm(plan)
            return
        # Hand the actual (gated, mocked-in-test) execution back to the app.
        self.app.dispatch_action(plan)  # type: ignore[attr-defined]

    def action_cancel(self) -> None:
        self.app.pop_screen()


def _gpu_clock_text(gpu: Any) -> str:
    """The GPU card's clock line: ``clock: 1,665 / 2,115 MHz`` (#1813).

    A value the driver doesn't report is ``—`` — never 0, which would read as a
    stalled card.  A busy card the driver is holding back gets a short tag,
    ``(power cap)`` / ``(thermal)``, from ``clocks_event_reasons.active``.
    """
    def _mhz(v: Any) -> str:
        return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else "—"

    cur = getattr(gpu, "clock_sm_mhz", None)
    peak = getattr(gpu, "clock_max_sm_mhz", None)
    text = f"clock: {_mhz(cur)} / {_mhz(peak)} MHz"
    tag = throttle_tag(getattr(gpu, "clock_event_reasons", None),
                       busy=(getattr(gpu, "utilization", 0) or 0) > 0)
    if tag:
        text += f" [yellow]({tag})[/yellow]"
    return text


def _with_force(plan: ActionPlan) -> list[str]:
    """Insert --force into a serve switch.sh command for the forced re-issue.

    Only the serve (switch.sh) plan supports --force; for other kinds the
    command is unchanged (the force flag just relaxes the gate refusal)."""
    cmd = list(plan.cmd)
    if plan.kind == "serve" and "scripts/switch.sh" in cmd and "--force" not in cmd:
        # switch.sh --force <slug>: insert before the slug (last positional).
        cmd.insert(len(cmd) - 1, "--force")
    return cmd


# ── Operate · Orchestration ───────────────────────────────────────────────────────


class OperateOrchPane(Container):
    """Operate / Orchestration tab: GPU cards, Doctor, scene table, services."""

    DEFAULT_CSS = """
    OperateOrchPane {
        height: 1fr;
    }
    OperateOrchPane #orch-scroll {
        height: 1fr;
    }
    OperateOrchPane .gpu-card {
        border: solid $primary;
        padding: 0 1;
        margin: 0 1 1 1;
        height: auto;
    }
    OperateOrchPane .gpu-card-title {
        text-style: bold;
        color: $accent;
    }
    OperateOrchPane #estate-error-strip {
        display: none;
        padding: 0 1;
        margin: 0 1 0 1;
        color: $error;
        text-style: bold;
    }
    OperateOrchPane #estate-error-strip.visible {
        display: block;
    }
    OperateOrchPane #serving-line {
        padding: 0 1;
        margin: 0 1 0 1;
        text-style: bold;
    }
    OperateOrchPane #doctor-line {
        padding: 0 1;
        margin: 0 1 1 1;
        color: $text;
    }
    OperateOrchPane #models-box {
        height: auto;
    }
    OperateOrchPane #scene-heading {
        text-style: bold;
        padding: 0 1;
        margin: 0 1 0 1;
    }
    OperateOrchPane DataTable {
        height: auto;
        margin: 0 1 1 1;
    }
    OperateOrchPane #scene-preview {
        height: auto;
        border: solid $primary;
        padding: 0 1;
        margin: 0 1 1 1;
        color: $text;
    }
    OperateOrchPane #orch-hint {
        padding: 0 1;
        margin: 0 1;
        color: $text-muted;
    }
    """

    def compose(self) -> ComposeResult:
        # FOLD 3 — the scroll wrapper must NOT be a Tab stop: with can_focus left at
        # its ScrollableContainer default (True), descending into Orchestration via
        # Tab lands on the scroll container first (a dead stop needing a 2nd Tab to
        # reach #scene-table).  can_focus=False removes it from the Tab chain so a
        # single Tab from the tab bar reaches the scene list; it still scrolls via
        # its inner content / the mouse wheel.
        orch_scroll = ScrollableContainer(id="orch-scroll")
        orch_scroll.can_focus = False
        with orch_scroll:
            # A2/N2: a one-line red strip that only shows when the estate READ
            # hit a docker / nvidia-smi failure (state.error).  DISTINCT from the
            # calm "○ no model serving" idle line below — a read failure is not an
            # idle rig.  Hidden (display:none) until populate() finds an error.
            yield Static("", id="estate-error-strip")
            with Container(classes="gpu-card", id="gpu0-card"):
                yield Label("GPU0", classes="gpu-card-title")
                yield Static("[dim]querying nvidia-smi…[/dim]", id="gpu0-bar")
            with Container(classes="gpu-card", id="gpu1-card"):
                yield Label("GPU1", classes="gpu-card-title")
                yield Static("[dim]querying nvidia-smi…[/dim]", id="gpu1-bar")
            yield Static("[dim]reading estate…[/dim]", id="serving-line")
            # #1939: every model on the rig — the estate's pods (up or down) and
            # any engine started another way (switch.sh / the Catalog) — one row
            # each, with its cards, port, state and (pods) placement badge.  ⏎ on
            # a row opens its action card (up / down / restart / logs / remove /
            # make it the target).  #pod-view is the header line above it.
            yield Static("", id="pod-view")
            models_table: DataTable = DataTable(
                id="models-table", zebra_stripes=True, show_cursor=True
            )
            models_table.cursor_type = "row"
            models_table.display = False
            # Its own box, so it is never a SIBLING of #scene-table: when this
            # pane hides, Textual moves a focused table's focus to a focusable
            # sibling, and focus landing in a hidden TabPane makes TabbedContent
            # switch back to it (leaving Orchestration snapped back to it).
            with Container(id="models-box"):
                yield models_table
            yield Static("[dim]reading health.sh…[/dim]", id="doctor-line")
            yield Label("Scenes  [dim](⏎ to switch — gated)[/dim]", id="scene-heading")
            scene_table: DataTable = DataTable(
                id="scene-table", zebra_stripes=True, show_cursor=True
            )
            scene_table.cursor_type = "row"
            yield scene_table
            # #11 — a compact preview of the highlighted scene (what switching to
            # it brings up): its description + services + ports + GPUs.  A pure
            # LOCAL read off the Scene the gpu-mode --list-modes poll carried —
            # mirrors the catalog/containers highlight-preview pattern.
            yield Static(
                "[dim]highlight a scene (move cursor) to preview what it brings up[/dim]",
                id="scene-preview",
            )
            yield Label(
                "[dim]\\[k] stop this model   \\[b] restart serving   \\[n] switch model   "
                "\\[⏎] a model: its card · a scene: switch   \\[o] stop all   \\[c] power cap… "
                "(default / clear / custom) — all writes confirm-gated   "
                "(per-service start/stop → Containers tab)[/dim]",
                id="orch-hint",
            )
            # FIX 3 — the host disk-usage bars + system-RAM line MOVED out of this
            # sub-tab to the global left-rail (HostStatsRail / #host-stats-rail),
            # per the maintainer's "estate column on the left" directive.

    def on_mount(self) -> None:
        t = self.query_one("#scene-table", DataTable)
        t.add_columns("Scene", "Group", "GPUs", "Services")
        self._scenes: list[Scene] = []
        mt = self.query_one("#models-table", DataTable)
        mt.add_columns(" ", "Model", "Kind", "Slug", "GPUs", "Port", "State")
        # #1939: the rows behind #models-table, the selected target's container,
        # and the last rendered signature (skip-if-unchanged keeps the cursor).
        self._model_rows: list[ModelRow] = []
        self._target_container: str = ""
        self._models_sig: Optional[tuple] = None
        # #11-ext — per-service running states for the HIGHLIGHTED scene, so the
        # preview can render a live status bullet (● running · ○ stopped) per
        # service.  Read-only for now (per-service actions live in the Containers
        # tab); kept on the pane in case an interactive surface is added later.
        self._scene_svc_states: list[SceneServiceState] = []
        # FIX 1 — last-rendered scene-row signature (skip-if-unchanged guard).
        self._scene_rows_sig: Optional[tuple] = None
        # #10: GPU-index → active cap (W) so the GPU cards can show "(cap NNNW)".
        # Populated from the power-cap READ; only set when a card is below its
        # default (genuinely capped) so an uncapped card shows no spurious cap.
        self._gpu_cap: dict[int, float] = {}
        # Cache the last estate state so a later power-cap read can re-render the
        # GPU cards with the cap note (power-cap is read AFTER the estate poll).
        self._last_state: Optional[EstateState] = None
        # #12/N5 + attribution: the last Batch-5 telemetry (disk / RAM / GPU-VRAM
        # owners).  Cached so a re-render (e.g. after the power-cap read) keeps the
        # GPU-card "held by:" line, which is derived from this not the estate poll.
        self._last_telemetry: Optional[EstateTelemetry] = None
        # A7: matched catalog slug's claimed ctx (set by populate()).
        self._catalog_ctx_label: str = ""
        self._catalog_ctx: Optional[int] = None

    # ── data ────────────────────────────────────────────────────────────────────

    def populate(
        self,
        state: EstateState,
        *,
        catalog_ctx_label: str = "",
        catalog_ctx: Optional[int] = None,
    ) -> None:
        self._last_state = state
        # A7: the matched catalog slug's CLAIMED ctx — both a display label (e.g.
        # "262K") and the NUMERIC claim (e.g. 262144).  The numeric one drives the
        # divergence comparison so a colloquial label doesn't trip a false badge;
        # the label is for display only.
        self._catalog_ctx_label = catalog_ctx_label or ""
        self._catalog_ctx = catalog_ctx
        self._populate_error(state)
        self._populate_gpus(state)
        self._populate_serving(state)
        self._populate_pods(state)
        self._populate_doctor(state)
        self._populate_scenes(state.scenes)
        # #11-ext — re-render the scene preview every poll (NOT only when the scene
        # list changes, which _populate_scenes guards): the per-service status
        # bullets track live container state, so they must refresh off each estate
        # read.  (The global Services strip was removed as a duplicate of this
        # scene-scoped view — the full running list lives in the Containers tab.)
        try:
            self.render_scene_preview(self.selected_scene())
        except Exception:
            pass

    def _populate_error(self, state: EstateState) -> None:
        """A2/N2: render the estate READ error (docker / nvidia-smi failure) as a
        distinct red strip — NOT the calm idle line.  Hidden when there's no
        error so a healthy rig shows no scary strip."""
        try:
            strip = self.query_one("#estate-error-strip", Static)
        except Exception:
            return
        err = (getattr(state, "error", "") or "").strip()
        if err:
            strip.update(f"[red]⚠ {err}[/red]")
            strip.add_class("visible")
        else:
            strip.update("")
            strip.remove_class("visible")

    def _populate_serving(self, state: EstateState) -> None:
        """#1 (Batch 1): surface WHAT'S SERVING — the captured serving target
        (matched slug + model + port).  When nothing is matched, say so plainly.

        This reads from the estate snapshot the pane is populated with (the same
        ``matched_slug`` / ``target`` the app captures into ``_target_*``); it
        does NOT fabricate — a non-LLM GPU user (ComfyUI / studio) is correctly
        NOT a served model and surfaces only as the container holding the VRAM."""
        line = self.query_one("#serving-line", Static)
        slug = (state.matched_slug or "").strip()
        tgt = state.target
        model = (getattr(tgt, "model", "") or "").strip()
        url = (getattr(tgt, "url", "") or "").strip()
        port = getattr(tgt, "host_port", 0) or 0
        if not (slug or model):
            # Do NOT print the calm "nothing is serving" while the Doctor line one
            # row below says "● serving". Both lines render side by side from two
            # unreconciled sources: this one from the estate detect (needs a
            # registry slug match), Doctor's from health.sh (just probes the
            # port). Anything served via `docker compose -f <path>` — every
            # Route-K and generated serve — has no slug, so detect finds nothing
            # while the endpoint is plainly up. Say the honest thing instead.
            dr = getattr(state, "doctor", None)
            if dr is not None and getattr(dr, "reachable", False) and getattr(dr, "serving", False):
                line.update(
                    "[green]●[/green] serving — [dim]not a catalog slug "
                    "(started outside c3, or a Route-K / generated compose)[/dim]"
                )
                return
            line.update("[dim]○ no model serving[/dim]")
            return
        parts: list[str] = []
        conf = (getattr(tgt, "match_confidence", "") or "").strip()
        if model:
            parts.append(f"[green]{model}[/green]")
        if slug:
            if conf == "shape":
                # F9: port/substring match — the slug is the matched SHAPE, not
                # the verified identity of what's serving.  Say so.
                parts.append(f"[yellow]👤[/yellow] [dim]on {slug} shape[/dim]")
            else:
                parts.append(f"[dim]{slug}[/dim]")
        if port:
            # F3: the USABLE endpoint — full LAN URL + auth status, not a bare
            # port. Same derivation as switch.sh's ready-line (services.lan_ip).
            try:
                lan = self.app._data.lan_ip()
            except Exception:
                lan = "localhost"
            parts.append(f"http://{lan}:{port}/v1 [dim]· no auth · \\[u] copy[/dim]")
        elif url:
            parts.append(f"[dim]{url}[/dim]")
        head = "[green]▶[/green] Serving: " + "  ·  ".join(parts)
        # A7: render the ACTUAL probed running config (ctx + engine image), NOT
        # the catalog slug's claim — and BADGE a divergence when the probed ctx
        # differs from the matched slug's claimed ctx.  A field the probe did not
        # return falls back to the catalog claim, clearly labelled "(per catalog
        # slug)"; we NEVER present a claim as a measured value.
        line.update(head + self._serving_config_suffix(state))

    def _serving_config_suffix(self, state: EstateState) -> str:
        """A7: the second line of the serving panel — the PROBED running config
        (ctx + image) with a divergence badge vs the catalog slug's claim.

        Honesty rules:
          - PROBED ctx is shown as a measured value; the catalog ctx is shown
            only as a fallback labelled "(per catalog slug)" when the probe gave
            nothing.
          - a divergence badge fires only when BOTH a probed ctx AND a catalog
            claim exist and they differ — never on a missing probe."""
        served = getattr(state, "served", None)
        probed_ctx = getattr(served, "max_model_len", None) if served else None
        image = (getattr(served, "image", "") or "").strip() if served else ""
        claim_label = (self._catalog_ctx_label or "").strip()
        # Prefer the NUMERIC catalog claim (fit.max_ctx) for the comparison; fall
        # back to parsing the display label only when no numeric claim was passed.
        claim_ctx = self._catalog_ctx
        if claim_ctx is None:
            claim_ctx = parse_ctx_label(claim_label)

        bits: list[str] = []
        # ── context ──────────────────────────────────────────────────────────
        if probed_ctx is not None:
            bits.append(f"ctx [cyan]{_ctx_label(probed_ctx)}[/cyan] [dim](running)[/dim]")
            # Divergence badge — only when there's a real NUMERIC claim to compare
            # to AND the probed running ctx genuinely differs from it (within a
            # small tolerance so a 1-token rounding artefact doesn't fire a false
            # badge).  Comparing the exact ints (not the colloquial labels) means
            # a slug labelled "262K" for a 262144 ctx does NOT trip divergence.
            if claim_ctx is not None and abs(int(claim_ctx) - int(probed_ctx)) > 1024:
                bits.append(
                    f"[yellow]⚠ config differs from catalog slug "
                    f"{state.matched_slug or '?'}[/yellow] "
                    f"[dim](slug claims {claim_label or _ctx_label(claim_ctx)})[/dim]"
                )
        elif claim_label:
            # No probe value — show the claim, clearly labelled as the claim.
            bits.append(f"ctx [dim]{claim_label} (per catalog slug)[/dim]")
        # ── engine image (ground truth — vllm.__version__ lags the tag) ────────
        if image:
            bits.append(f"image [dim]{image}[/dim]")
        if not bits:
            return ""
        return "\n   " + "  ·  ".join(bits)

    def card_map(self) -> dict[str, set[int]]:
        """container -> the cards it holds, from the last telemetry read (#1939).
        {} until telemetry has been read (or when its attribution failed)."""
        tel = getattr(self, "_last_telemetry", None)
        out: dict[str, set[int]] = {}
        for idx, apps in (getattr(tel, "gpu_apps", None) or {}).items():
            if idx is None:
                continue
            for app in apps or []:
                name = getattr(app, "container", "") or ""
                if name:
                    out.setdefault(name, set()).add(int(idx))
        return out

    def set_target(self, container: str) -> None:
        """Mark the selected target's row (#1939)."""
        if container != getattr(self, "_target_container", ""):
            self._target_container = container
            if getattr(self, "_last_state", None) is not None:
                try:
                    self._populate_pods(self._last_state)
                except Exception:
                    pass

    def selected_model(self) -> Optional[ModelRow]:
        try:
            t = self.query_one("#models-table", DataTable)
        except Exception:
            return None
        rows = getattr(self, "_model_rows", []) or []
        idx = t.cursor_row
        if t.display and 0 <= idx < len(rows):
            return rows[idx]
        return None

    _MODEL_STATE_CELL: dict[str, str] = {
        "serving": "[green]● serving[/green]",
        "booting": "[yellow]◐ booting[/yellow]",
        "down": "[dim]○ down[/dim]",
        "crashed": "[red]✗ crashed[/red]",
        "unknown": "[yellow]? liveness unknown[/yellow]",
    }

    def _populate_pods(self, state: EstateState) -> None:
        """#1939 (was C1, #610 Phase C): every model on the rig in one list — the
        estate's pods (name · slug · cards · :port · state · placement badge),
        then each engine container that isn't a pod, marked as such.  A header
        line counts them and names the FREE cards: a card held by any model is
        not free, whether or not a pod claims it.  With nothing on the rig it
        still shows the create key ([N] new pod) so the feature is discoverable."""
        view = self.query_one("#pod-view", Static)
        rows = rig_models(state, self.card_map())
        self._model_rows = rows
        try:
            table = self.query_one("#models-table", DataTable)
        except Exception:
            table = None
        total_gpus = len(getattr(state, "gpus", []) or [])
        if not rows:
            view.update("[bold]Models[/bold]  [dim]none yet — [/dim][cyan]N[/cyan][dim] new pod "
                        "(run several models on GPU subsets)[/dim]")
            if table is not None:
                table.clear()
                table.display = False
            self._models_sig = None
            return
        pods = [r for r in rows if r.is_pod]
        claimed = {c for r in pods for c in r.cards}
        taken = claimed | busy_cards(rows)
        free = sorted(i for i in range(total_gpus) if i not in taken) if total_gpus else []
        up = sum(1 for r in rows if r.is_up)
        free_s = ("GPU" + " GPU".join(map(str, free))) if free else "(none)"
        target = getattr(self, "_target_container", "") or ""
        trow = next((r for r in rows if target and r.container == target), None)
        if up > 1:
            # #1939: with several up, say which one the verbs act on.
            tline = (f"\n  [cyan]▸ target:[/cyan] [bold]{trow.name}[/bold] [dim](:{trow.port}"
                     f"{' · GPU ' + trow.cards_label if trow.cards else ''}) — k / b, Doctor, "
                     f"the Run ladder and Evaluate act on it; ⏎ another model → t to change[/dim]"
                     if trow is not None else
                     "\n  [yellow]▸ no target[/yellow] [dim]— ⏎ a model → t makes it the one "
                     "k / b, Doctor, the Run ladder and Evaluate act on[/dim]")
        else:
            tline = ""
        view.update(
            f"[bold]Models[/bold]  [dim]({len(rows)} · {up} up · {len(pods)} pod"
            f"{'' if len(pods) == 1 else 's'} · free: {free_s})   "
            f"⏎ act on a model · N new pod · o stop all[/dim]" + tline
        )
        if table is None:
            return
        sig = tuple((r.container, r.state, r.cards_label, r.port, r.placement, r.slug,
                     r.container == target) for r in rows)
        table.display = True
        if sig == self._models_sig:
            return
        self._models_sig = sig
        keep = table.cursor_row
        table.clear()
        for r in rows:
            badge = ""
            if r.is_pod and r.is_up:
                badge = {"ok": "  [green]✓ placed[/green]",
                         "mismatch": "  [red]⚠ PLACEMENT MISMATCH[/red]"}.get(r.placement, "")
            table.add_row(
                "[cyan]▸[/cyan]" if r.container == target else "",
                r.name,
                "pod" if r.is_pod else "[dim]not a pod[/dim]",
                r.slug or "[dim]—[/dim]",
                " ".join(f"GPU{c}" for c in r.cards) or "[dim]?[/dim]",
                f":{r.port}" if r.port else "[dim]—[/dim]",
                self._MODEL_STATE_CELL.get(r.state, r.state) + badge,
            )
        if 0 <= keep < len(rows):
            try:
                table.move_cursor(row=keep)
            except Exception:
                pass

    def populate_power_cap(self, st: PowerCapState) -> None:
        # #10(a): cache the active cap per GPU so the GPU cards can annotate it.
        # Only a card BELOW its default counts as capped.  (The dedicated power-cap
        # strip was removed — the cap shows on the GPU cards at the TOP of the pane,
        # so a bottom strip just duplicated it; the [c] menu still adjusts it.)
        cap_map: dict[int, float] = {}
        for g in st.gpus:
            capped = (
                g.limit_w is not None and g.default_w is not None and g.limit_w < g.default_w
            )
            if capped:
                cap_map[g.index] = g.limit_w  # type: ignore[assignment]
        self._gpu_cap = cap_map
        # Re-render the GPU cards now that the cap is known (power-cap is read
        # AFTER the estate poll, so the first card paint had no cap note).
        if getattr(self, "_last_state", None) is not None:
            try:
                self._populate_gpus(self._last_state)
            except Exception:
                pass

    def populate_telemetry(self, tel: EstateTelemetry) -> None:
        """#12 / N5 + attribution: re-render the GPU cards with the VRAM-owner line.

        FIX 3 — the host disk bars + system-RAM line MOVED to the left-rail
        ``HostStatsRail`` (the "estate column"); this pane only owns the GPU-card
        "held by:" attribution now.  The telemetry is read by ``load_estate``
        piggybacked on the Operate tick (no new timer).  Cached so a later GPU-card
        re-render (e.g. after the power-cap read) keeps the "held by:" attribution."""
        self._last_telemetry = tel
        # Re-render the GPU cards now that the attribution map is known (telemetry
        # is read AFTER the estate poll, so the first card paint had no owner line).
        if getattr(self, "_last_state", None) is not None:
            try:
                self._populate_gpus(self._last_state)
            except Exception:
                pass
            # #1939: the same map places models that aren't pods on their cards.
            try:
                self._populate_pods(self._last_state)
            except Exception:
                pass

    def refresh_gpu_cards(self, gpus) -> None:
        """Fast GPU-only repaint: swap a fresh docker-free nvidia-smi read into the cached
        estate state and re-render just the GPU cards (the App's _refresh_gpu_bars calls
        this every poll tick). No-op until the first full estate poll has seeded _last_state
        — and the 'held by: <container>' attribution stays on the slower estate batch."""
        st = getattr(self, "_last_state", None)
        if st is None or not gpus:
            return
        st.gpus = gpus
        try:
            self._populate_gpus(st)
        except Exception:
            pass

    @staticmethod
    def _gpu_slot_count(gpus) -> int:
        """How many card widgets a GPU snapshot needs.

        Driven by the HIGHEST index present, not by ``len(gpus)``: with a gap in the
        indices (card 1 fell off the bus, 0 and 2 remain) the slot count must still
        cover index 2, so the surviving cards keep their real GPU numbers instead of
        sliding down a slot.  Floors at 1 so an EMPTY read still has a card 0 for the
        "nvidia-smi returned nothing" message to live on.
        """
        idxs = [
            int(getattr(g, "index", -1)) for g in (gpus or [])
            if isinstance(getattr(g, "index", None), int)
        ]
        return max(1, (max(idxs) + 1) if idxs else 0, len(gpus or []))

    def _sync_gpu_cards(self, want: int) -> None:
        """Mount/remove GPU cards so exactly ``want`` slots exist.

        The panel used to compose exactly two cards, so a 4-GPU rig read all four and
        rendered two — reported from the field as "c3 only detects 2 GPU of 4 while
        nvtop detects everyone" (2026-09-08).  Detection was never the problem; these
        widgets were.

        Idempotent, and converges in BOTH directions so a count that changes between
        polls (a card dropping off the bus, or appearing) does not leave stale cards.
        Newly mounted cards carry the same "querying nvidia-smi…" placeholder they
        would have had at startup and are filled by the caller on this same pass when
        Textual has already processed the mount, otherwise on the next poll tick —
        never left blank.
        """
        try:
            scroll = self.query_one("#orch-scroll")
        except Exception:
            return
        have = len(self.query(".gpu-card"))
        want = max(1, int(want))
        if want == have:
            return
        if want > have:
            cards = [
                Container(
                    Label(f"GPU{i}", classes="gpu-card-title"),
                    Static("[dim]querying nvidia-smi…[/dim]", id=f"gpu{i}-bar"),
                    classes="gpu-card",
                    id=f"gpu{i}-card",
                )
                for i in range(have, want)
            ]
            try:
                # Anchored BEFORE #serving-line: the cards belong at the top of the
                # pane, and a bare mount() would append them under the scene table.
                scroll.mount_all(cards, before=scroll.query_one("#serving-line"))
            except Exception:
                pass
            return
        for i in range(want, have):
            try:
                self.query_one(f"#gpu{i}-card").remove()
            except Exception:
                pass

    def _populate_gpus(self, state: EstateState) -> None:
        # N2: when nvidia-smi returned NOTHING at all (no cards in the snapshot),
        # say so honestly on the first card rather than a calm "not present" per
        # slot — a totally-empty GPU read usually means nvidia-smi failed, not a
        # GPU-less rig.  A per-index gap (one card present, the other not) still
        # uses the calm "not present".
        no_gpus_at_all = not state.gpus
        slots = self._gpu_slot_count(state.gpus)
        self._sync_gpu_cards(slots)
        for i in range(slots):
            bar_id = f"#gpu{i}-bar"
            # A card mounted THIS pass may not be in the DOM yet (mount is async);
            # it keeps its startup placeholder and fills on the next tick rather
            # than raising and aborting the cards that ARE present.
            try:
                bar = self.query_one(bar_id, Static)
            except Exception:
                continue
            gpu = next((g for g in state.gpus if getattr(g, "index", -1) == i), None)
            if gpu is None:
                if no_gpus_at_all and i == 0:
                    bar.update("[red]no GPUs — nvidia-smi returned nothing[/red]")
                else:
                    bar.update("[dim]not present[/dim]")
                continue
            used = getattr(gpu, "mem_used_mib", 0)
            total = getattr(gpu, "mem_total_mib", 0) or 1
            util = getattr(gpu, "utilization", 0)
            pwr = getattr(gpu, "power_draw_w", 0.0)
            pwr_lim = getattr(gpu, "power_limit_w", 0.0)
            temp = getattr(gpu, "temp_c", 0)
            pct = int(used / total * 100) if total else 0
            filled = max(0, min(20, round(pct / 5)))
            color = "green" if pct < 80 else "yellow" if pct < 95 else "red"
            bar_str = f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (20 - filled)}[/dim]"
            # #10(a): show power draw + the cap on the card.
            cap_note = ""
            cap_w = self._gpu_cap.get(i) if getattr(self, "_gpu_cap", None) else None
            if cap_w is not None:
                cap_note = f" (cap {cap_w:.0f}W)"
            lines = [
                f"  {bar_str}  {used / 1024:.1f} / {total / 1024:.1f} GiB · {pct}%",
                f"  power: {pwr:.0f} / {pwr_lim:.0f} W{cap_note} · {temp}°C · util {util}%",
                # #1813: its own line, straight under power: — appended to the power
                # line it ran 87-96 cells against an 82-cell card at 120 columns and
                # wrapped mid-number ("… 2,115" / "MHz (power cap)").
                f"  {_gpu_clock_text(gpu)}",
            ]
            # Batch 5 (GPU-VRAM → container attribution): WHO holds this card's
            # VRAM — closes the Batch-1 "GPU0's 22GB owner is invisible" loop.
            # Derived from the cached telemetry (nvidia-smi --query-compute-apps +
            # pid→cgroup→docker), NOT the estate poll.  Best-effort: a holder whose
            # container couldn't be resolved shows "pid <N>" (never a fabricated
            # owner); an empty card shows nothing extra.
            attrib = self._gpu_attribution_line(i)
            if attrib:
                lines.append(attrib)
            # Holders whose physical card couldn't be resolved (uuid→index read
            # skewed) bucket under the None key — render them on GPU0's card under
            # a NEUTRAL heading (NOT pinned to a specific card), never mis-pinned.
            if i == 0:
                unpinned = self._gpu_attribution_line(None)
                if unpinned:
                    lines.append(unpinned)
            bar.update("\n".join(lines))

    def _gpu_attribution_line(self, index: Optional[int]) -> str:
        """Batch 5: the "held by: <container> (<vram>)" line for GPU ``index``.

        ``index`` is a physical GPU index, or ``None`` for holders whose card the
        uuid→index read couldn't resolve — those render under a neutral "VRAM held
        (card unknown)" heading rather than being mis-pinned to GPU0.

        Reads the cached telemetry's per-card compute-apps.  Honest degradation:
        a holder whose pid→container map failed renders as ``pid <N>`` (no
        fabricated name), and if ANY holder on the card is nameless the line
        appends ``(names unavailable)`` so the user knows the *VRAM total* is
        honest even when a name is missing.  Returns '' when no holder is known
        (an idle card shows no spurious owner line)."""
        tel = getattr(self, "_last_telemetry", None)
        if tel is None:
            return ""
        apps = (tel.gpu_apps or {}).get(index, [])
        if not apps:
            return ""
        bits: list[str] = []
        any_nameless = False
        for app in apps:
            vram = f"{app.used_mib / 1024:.1f}G" if app.used_mib else "—"
            if app.container:
                bits.append(f"{app.container} ({vram})")
            else:
                bits.append(f"pid {app.pid} ({vram})")
                any_nameless = True
        heading = "held by:" if index is not None else "VRAM held (card unknown):"
        line = f"  [dim]{heading}[/dim] " + ", ".join(bits)
        if any_nameless:
            line += " [dim](names unavailable)[/dim]"
        return line

    def _populate_doctor(self, state: EstateState) -> None:
        dr = state.doctor
        line = self.query_one("#doctor-line", Static)
        if getattr(dr, "pick_target", False):
            line.update("[yellow]▸[/yellow] several models up — Doctor checks the target (⏎ a model → t)")
            return
        if not dr.reachable:
            if dr.booting:
                line.update("[yellow]⏳[/yellow] API booting — model loading")
            else:
                line.update("[red]○[/red] API not reachable")
            return
        glyph = "[green]●[/green]" if dr.serving else "[yellow]○[/yellow]"
        line.update(f"{glyph} {dr.summary}")

    def _scene_rows_signature(self, scenes: list[Scene]) -> tuple:
        """FIX 1 — a cheap "did the data change?" signature for the scene set.
        When the next poll's scenes are byte-identical to what's already rendered
        we skip the whole clear/re-add (removes both flicker AND the cursor churn
        on the periodic Operate refresh)."""
        return tuple(
            (s.name, s.group, s.gpus or "—",
             ", ".join(s.services[:3]) + ("…" if len(s.services) > 3 else ""))
            for s in scenes
        )

    def _populate_scenes(self, scenes: list[Scene]) -> None:
        t = self.query_one("#scene-table", DataTable)
        new_sig = self._scene_rows_signature(scenes)
        # FIX 1 (skip-if-unchanged guard) — the B2 periodic refresh re-populates
        # every 4s; when nothing changed, leave the table (and its cursor) alone.
        if new_sig == getattr(self, "_scene_rows_sig", None):
            self._scenes = list(scenes)
            return
        # FIX 1 (cursor preserve) — capture the selected row's STABLE KEY (scene
        # name) BEFORE the clear, so a re-populate that changes the row set (a
        # scene appears/disappears) restores the cursor to the same scene, not a
        # bare index.  Do NOT call .focus() (must not steal focus from another
        # widget).  Guarded — a 0-row table must not raise.
        sel_name = ""
        old_idx = 0
        try:
            old_idx = max(0, t.cursor_row)
            sel = self.selected_scene()
            if sel is not None:
                sel_name = sel.name
        except Exception:
            pass
        self._scenes = list(scenes)
        self._scene_rows_sig = new_sig
        t.clear()
        for s in scenes:
            svc = ", ".join(s.services[:3]) + ("…" if len(s.services) > 3 else "")
            t.add_row(s.name, s.group, s.gpus or "—", svc or "—")
        # FIX 1 — restore the cursor by key: if the selected scene still exists,
        # move to its new index; if it's gone, clamp the OLD index; if the table
        # was at row 0 / unselected, leave it.  animate=False so no visible jump.
        try:
            if t.row_count and (sel_name or old_idx > 0):
                new_idx = next(
                    (i for i, s in enumerate(scenes) if s.name == sel_name), None
                )
                if new_idx is None:
                    new_idx = min(old_idx, t.row_count - 1)
                if new_idx > 0:
                    t.move_cursor(row=new_idx, animate=False)
        except Exception:
            pass
        # #11 — keep the preview in sync with the cursor after a (re-)populate.
        try:
            self.render_scene_preview(self.selected_scene())
        except Exception:
            pass

    def selected_scene(self) -> Optional[Scene]:
        t = self.query_one("#scene-table", DataTable)
        idx = t.cursor_row
        if 0 <= idx < len(self._scenes):
            return self._scenes[idx]
        return None

    def _scene_running_names(self) -> list[str]:
        """The running-container names from the LAST estate poll (sync, no I/O) —
        the match source for the scene-preview service bullets, so the highlight
        path never shells docker."""
        st = self._last_state
        if st is None:
            return []
        return [c.name for c in st.containers if getattr(c, "is_running", True)]

    def render_scene_preview(self, scene: Optional[Scene]) -> None:
        """#11/#11-ext — render the highlighted scene's preview: name · group ·
        GPUs · ACTIVE/inactive · description · its services each with a LIVE status
        bullet (● green = running · ○ red = stopped) · ports.  A pure LOCAL read off
        the Scene the gpu-mode poll carried + the running-container set from the last
        estate poll — no per-keystroke I/O.  Read-only (per-service start/stop lives
        in the Containers tab)."""
        try:
            body = self.query_one("#scene-preview", Static)
        except Exception:
            return
        if scene is None:
            body.update("[dim]highlight a scene (move cursor) to preview what it brings up[/dim]")
            self._scene_svc_states = []
            return
        from rich.markup import escape

        states = CockpitData.scene_service_states_sync(scene, self._scene_running_names())
        self._scene_svc_states = states
        active = any(s.running for s in states)
        tag = "[green]● ACTIVE[/green]" if active else "[dim]○ inactive[/dim]"
        lines = [
            f"  [bold]{escape(scene.name)}[/bold]"
            + (f"  [dim]·[/dim]  {escape(scene.group)}" if scene.group else "")
            + f"  [dim]·[/dim]  GPUs {escape(scene.gpus or '—')}"
            + f"  [dim]·[/dim]  {tag}",
        ]
        if scene.description:
            lines.append(f"  [dim]{escape(scene.description)}[/dim]")
        if states:
            # Show every service (running first so active ones lead). The preview box
            # auto-grows (no max-height) — a busy scene like ai-studio (~7 services) wraps
            # across rows without clipping; the pane scrolls if it ever needs to.
            ordered = sorted(states, key=lambda s: not s.running)
            svcs = "   ".join(
                (f"[green]●[/green] {escape(s.name)}" if s.running
                 else f"[red]○[/red] {escape(s.name)}")
                for s in ordered
            )
            lines.append(f"  [bold]services[/bold]  {svcs}")
        else:
            lines.append("  [bold]services[/bold]  [dim]— none (frees GPUs)[/dim]")
        if scene.ports:
            lines.append(f"  [bold]ports[/bold]  {', '.join(escape(p) for p in scene.ports)}")
        body.update("\n".join(lines))


# ── Operate · Containers ──────────────────────────────────────────────────────────


class OperateContainersPane(Container):
    """Operate / Containers tab: container list + drill-down area."""

    DEFAULT_CSS = """
    OperateContainersPane {
        height: 1fr;
    }
    OperateContainersPane #containers-heading {
        text-style: bold;
        padding: 0 1;
        margin: 0 1 0 1;
    }
    OperateContainersPane #containers-table {
        height: auto;
        margin: 0 1 0 1;
        max-height: 12;
    }
    OperateContainersPane #drill-tabs {
        height: 1fr;
        margin: 1 1 0 1;
        border: solid $primary;
    }
    OperateContainersPane #drill-logs {
        height: 1fr;
    }
    OperateContainersPane #drill-stats {
        padding: 1;
        color: $text;
    }
    OperateContainersPane #drill-config {
        padding: 1;
        color: $text-muted;
    }
    OperateContainersPane #containers-hint {
        padding: 0 1;
        margin: 0 1;
        color: $text-muted;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("Containers", id="containers-heading")
        ct: DataTable = DataTable(
            id="containers-table", zebra_stripes=True, show_cursor=True
        )
        ct.cursor_type = "row"
        yield ct
        with TabbedContent(id="drill-tabs"):
            with TabPane("Logs", id="drill-tab-logs"):
                # F8 — pane-specific idle copy (the shared LivePane default once
                # leaked test-runner wording into this docker-logs drill).
                yield LivePane(
                    id="drill-logs",
                    placeholder="Select a running container — its docker logs stream here.",
                )
            with TabPane("Top", id="drill-tab-stats"):
                yield Static("[dim]highlight a container (move cursor) or press \\[t] — docker top loads[/dim]", id="drill-stats")
            with TabPane("Config", id="drill-tab-config"):
                yield Static("[dim]highlight a container (move cursor) to load its config[/dim]", id="drill-config")
        # Two deliberate lines, not one long wrap.  At 80x24 this pane gets 46
        # columns, and the old single run-on hint wrapped to FOUR of the 24 rows
        # — which is what squeezed the Logs RichLog down to two lines.  Reads /
        # writes are split so the gating fact is stated once, and the full
        # per-key detail lives in ? (Help), which carries all seven keys.
        yield Label(
            "[dim]\\[l] logs  \\[t] top  \\[c] compose  \\[f] follow\n"
            "\\[s] restart  \\[x] stop  \\[X] rm  · gated[/dim]",
            id="containers-hint",
        )

    def on_mount(self) -> None:
        t = self.query_one("#containers-table", DataTable)
        t.add_columns("Name", "Kind", "Engine", "Port", "Slug")
        self._containers: list[ContainerInfo] = []
        # FIX 1 — last-rendered container-row signature (skip-if-unchanged guard).
        self._container_rows_sig: Optional[tuple] = None
        # FIX 1 (clamp echo) — set by populate(): True when the prior selection was
        # CLAMPED to a DIFFERENT container (the selected one vanished), so the
        # caller can swallow the spurious move_cursor RowHighlighted echo.
        self.last_populate_clamped: bool = False

    def _container_rows_signature(
        self, containers: list[ContainerInfo], error: str
    ) -> tuple:
        """FIX 1 — a cheap "did the data change?" signature for the container set
        (incl. the error/empty sentinel rows) so an unchanged periodic poll skips
        the clear/re-add — removing flicker AND the cursor snap-to-row-0 churn."""
        if not containers:
            return ("__sentinel__", (error or "").strip())
        return tuple(
            (
                c.name,
                getattr(c, "kind", ""),
                getattr(c, "status", "running"),
                getattr(c, "engine", "") or "—",
                getattr(c, "host_port", 0) or 0,
                getattr(c, "slug", "") or "—",
            )
            for c in containers
        )

    def populate(self, containers: list[ContainerInfo], error: str = "") -> bool:
        """Re-render the container table.  Returns True when the table was actually
        cleared + rebuilt (the row set changed), False when an unchanged poll was
        skipped — the caller uses this to avoid re-arming the row-0 suppression on
        a no-op poll (which would otherwise drop a pending user drill).

        FIX 1 (clamp echo) — also sets ``self.last_populate_clamped`` to record
        whether the prior selection was PRESERVED (the same container name still
        present → the cursor moved to follow it) or CLAMPED to a DIFFERENT
        container (the selected container vanished → the cursor landed on a row
        the user never picked).  The caller reads this to suppress the spurious
        ``move_cursor`` RowHighlighted echo on the CLAMP case (which would
        otherwise auto-load a docker drill for a container the user didn't
        select).  Reset to False every call; only True on a CLAMP-to-different."""
        t = self.query_one("#containers-table", DataTable)
        self.last_populate_clamped = False
        new_sig = self._container_rows_signature(containers, error)
        # FIX 1 (skip-if-unchanged guard) — the B2 periodic refresh re-populates
        # every 4s; when the container set is byte-identical, leave the table (and
        # its cursor) untouched.  This also means the [r]-re-jump suppression in
        # load_estate is a no-op on an unchanged poll (the cursor never moved).
        if new_sig == getattr(self, "_container_rows_sig", None):
            self._containers = list(containers)
            return False
        # FIX 1 (cursor preserve) — capture the selected row's STABLE KEY (container
        # name) BEFORE the clear so a re-populate whose row set changed (a container
        # started/stopped) restores the cursor to the same container, not a bare
        # index.  Do NOT .focus() (must not steal focus).  Guarded — 0-row safe.
        sel_name = ""
        old_idx = 0
        try:
            old_idx = max(0, t.cursor_row)
            sel = self.selected_container()
            if sel is not None:
                sel_name = sel.name
        except Exception:
            pass
        self._containers = list(containers)
        self._container_rows_sig = new_sig
        t.clear()
        if not containers:
            # N2: a READ failure must NOT read as a calm empty estate.
            err = (error or "").strip()
            if err:
                # MUST-FIX 3: surface the ACTUAL error headline, not a hardcoded
                # "docker unreachable" — a detect failure (docker fine) or an
                # nvidia-smi failure would otherwise be mislabeled.
                t.add_row(f"[red]{_error_headline(err)}[/red]", "—", "—", "—", "—")
            else:
                t.add_row("[dim]no stack containers[/dim]", "—", "—", "—", "—")
            return True
        for c in containers:
            stopped = getattr(c, "status", "running") == "stopped"
            if stopped:
                # Known-but-not-running supporting service — greyed, ○ red status
                # bullet.  Engine (e.g. "web") is still shown so you can tell what
                # the down service is; the port is unknown while it's down.
                t.add_row(
                    f"[red]○[/red] [dim]{c.name}[/dim]",
                    f"[dim]{c.kind}[/dim]",
                    f"[dim]{c.engine or '—'}[/dim]",
                    "[dim]—[/dim]",
                    "[dim]stopped[/dim]",
                )
            else:
                # Running — ● green status bullet so a live service reads clearly
                # as running (the slug column carries the registry match / —).
                t.add_row(
                    f"[green]●[/green] {c.name}",
                    c.kind,
                    c.engine or "—",
                    str(c.host_port) if c.host_port else "—",
                    # F9: badge a port/substring (shape) match — the slug is a
                    # guess for this container, not a verified identity.
                    (f"👤 {c.slug}" if getattr(c, "match_confidence", "") == "shape" and c.slug else (c.slug or "—")),
                )
        # FIX 1 — restore the cursor by key: if the selected container still
        # exists, move to its new index; if it's gone, clamp the OLD index; if the
        # table was at row 0 / unselected, leave it.  animate=False so no visible
        # jump.  Guarded — 0-row safe.  When the selection was CLAMPED to a
        # DIFFERENT container (the original vanished), record it so the caller can
        # swallow the move_cursor echo (else a docker drill auto-loads for a
        # container the user never selected — the re-introduced [r]-re-jump
        # footgun, now firing on every periodic tick).
        try:
            if t.row_count and (sel_name or old_idx > 0):
                new_idx = next(
                    (i for i, c in enumerate(containers) if c.name == sel_name), None
                )
                preserved = new_idx is not None
                if new_idx is None:
                    new_idx = min(old_idx, t.row_count - 1)
                # CLAMP-to-different = the user HAD a selection (sel_name set) that
                # is now gone, and the cursor lands on a non-zero row that is NOT
                # that container.  (Row 0 / unselected keeps the existing behavior.)
                if (not preserved) and sel_name and new_idx > 0:
                    self.last_populate_clamped = True
                if new_idx > 0:
                    t.move_cursor(row=new_idx, animate=False)
        except Exception:
            pass
        return True

    def populate_top(self, top) -> None:
        """Render a ContainerTop into the Top drill tab (READ)."""
        body = self.query_one("#drill-stats", Static)
        if top.error:
            body.update(f"[red]docker top failed:[/red] {top.error}")
            return
        from rich.markup import escape

        lines = ["  " + "  ".join(escape(h) for h in top.header)]
        for row in top.rows[:30]:
            lines.append("  " + "  ".join(escape(c) for c in row))
        if not top.rows:
            lines.append("  [dim](no processes)[/dim]")
        body.update("\n".join(lines))

    def populate_config(self, con: Optional[ContainerInfo], variant) -> None:
        """Render the selected container's registry/compose info into Config
        (a local READ — uses the cached registry row matched to the container)."""
        body = self.query_one("#drill-config", Static)
        if con is None:
            body.update("[dim]select a container to read its config[/dim]")
            return
        lines = [
            f"  [bold]Container[/bold]  {con.name}",
            f"  [bold]Kind[/bold]       {con.kind}",
            f"  [bold]Port[/bold]       {con.host_port or '—'} → {con.internal_port or '—'}",
            f"  [bold]Engine[/bold]     {con.engine or '—'}",
            f"  [bold]Slug[/bold]       "
            + (
                f"👤 {con.slug} [dim](shape match — port/substring, not an exact container)[/dim]"
                if getattr(con, "match_confidence", "") == "shape" and con.slug
                else (con.slug or "[dim]unmatched[/dim]")
            ),
        ]
        if variant is not None:
            lines.append(f"  [bold]Compose[/bold]    [dim]{getattr(variant, 'compose_path', '') or '—'}[/dim]")
            if getattr(variant, "status", ""):
                lines.append(f"  [bold]Status[/bold]     {variant.status}")
        body.update("\n".join(lines))

    def selected_container(self) -> Optional[ContainerInfo]:
        t = self.query_one("#containers-table", DataTable)
        idx = t.cursor_row
        if 0 <= idx < len(self._containers):
            return self._containers[idx]
        return None

    def select_container(self, name: str) -> bool:
        """Move the cursor onto ``name``'s row (#1939: a model card's Logs)."""
        for i, c in enumerate(self._containers):
            if c.name == name:
                try:
                    self.query_one("#containers-table", DataTable).move_cursor(row=i)
                except Exception:
                    return False
                return True
        return False


# ── Validate panes (Phase 4 — wired to the data layer) ───────────────────────────


# The §3.5 *tune* gotchas surfaced inline on the Run pane.  These are the
# "judge the numbers right" warnings the maintainer learned the slow way; they
# are advisory text, NOT data — shown so a launch isn't misread.
_TUNE_GOTCHAS = (
    "[bold]Reading the results — gotchas[/bold]\n"
    "  • [yellow]Cliffs[/yellow]: single-card long-ctx configs degrade at ~21-26K accumulated "
    "ctx (Cliff 2) — soak-continuous catches it, a one-shot bench won't.\n"
    "  • [yellow]NIAH ≠ allocation[/yellow]: a passing needle at depth D does not prove the KV "
    "pool fits D tokens of real traffic — verify-stress ladders the allocation.\n"
    "  • [yellow]Spec-dec[/yellow]: judge MTP/DFlash on the bench TPS [italic]delta[/italic] (on vs off), "
    "never the accept-rate alone — a high accept can still net-regress on this MoE.\n"
    "  • [yellow]A/B at matched power[/yellow]: the rig systemd-caps to 230W; compare two configs "
    "only at the SAME power cap, or a power artifact masquerades as a config win."
)


# The launchable ladder + extra tools, in display order.  Each row is
# (kind, label, blurb).  ``kind`` is the CockpitData.run_validation kind.
_RUN_LADDER: list[tuple[str, str, str]] = [
    # Each blurb says what the button's command (services._VALIDATION_KINDS) runs.
    # No check counts: they drifted (verify-full grew from 8 checks to 10, and
    # several skip where they don't apply).
    ("verify-full", "verify-full", "functional smoke — does it serve + work"),
    ("verify-stress", "verify-stress", "boundary matrix — long-ctx + tool-prefill OOM"),
    ("bench", "bench", "canonical TPS bench (3 warm + 5 measured)"),
    ("quality-test", "quality-test", "behavioral --quick — ToolCall + InstructFollow (2 packs)"),
    ("soak-test", "soak-test", "continuous soak, 5 × 5 turns to ~25K ctx — catches Cliff 2b"),
    ("rebench-full", "rebench-full", "verify→bench→agentic→concurrency→stress→soak (no 8-pack)"),
]
_RUN_EXTRAS: list[tuple[str, str, str]] = [
    ("quality-baseline", "quality-baseline", "regression diff vs the curated baseline (#252)"),
    ("bench-agentic", "bench-agentic", "multi-turn prefill stress"),
    ("stream-toolcall-probe", "stream-toolcall-probe", "silent-streaming tool-call check"),
]


class ValidateRunPane(Container):
    """Validate / Run tab: launchable ladder steps + extra tools + a live
    output pane, with the §3.5 *tune* gotchas inline.

    Each step launches a heavy validation script via ``CockpitData`` —
    confirm-gated (these stress / hit a serving model).  In this phase the
    write runner is NEVER executed live; tests inject a fake.  Output streams
    into the core LivePane below.
    """

    DEFAULT_CSS = """
    ValidateRunPane {
        height: 1fr;
    }
    ValidateRunPane #run-heading {
        text-style: bold;
        padding: 0 1;
        margin: 0 1 0 1;
    }
    ValidateRunPane #run-ladder-table {
        height: auto;
        max-height: 14;
        margin: 0 1 1 1;
    }
    ValidateRunPane #run-target-banner {
        padding: 0 1;
        margin: 0 1 1 1;
        color: $text;
        text-style: bold;
    }
    ValidateRunPane #run-step-preview {
        height: auto;
        max-height: 5;
        border: solid $primary;
        padding: 0 1;
        margin: 0 1 1 1;
        color: $text;
    }
    ValidateRunPane #run-gotchas-wrap {
        margin: 0 1 1 1;
        height: auto;
    }
    ValidateRunPane #run-gotchas {
        padding: 0 1;
        height: auto;
        color: $text-muted;
    }
    ValidateRunPane LivePane {
        height: 1fr;
        margin: 0 1;
    }
    ValidateRunPane #run-hint {
        padding: 0 1;
        margin: 0 1;
        color: $text-muted;
    }
    """

    def compose(self) -> ComposeResult:
        # Phase 2 hierarchy: target → ladder → preview → LivePane → gotchas last.
        yield Label(
            "Gate  [dim](⏎ launches the selected step — confirm-gated)[/dim]",
            id="run-heading",
        )
        yield Static(
            "[dim]Target: (no serving model yet — finish ② Serve or start a catalog slug)[/dim]",
            id="run-target-banner",
        )
        t: DataTable = DataTable(id="run-ladder-table", zebra_stripes=True, show_cursor=True)
        t.cursor_type = "row"
        yield t
        yield Static(
            "[dim]highlight a step (move cursor) to preview what it runs[/dim]",
            id="run-step-preview",
        )
        yield LivePane(
            id="run-output",
            placeholder="Ready. Launch a validation run (⏎ on a step) — output streams here.",
        )
        from textual.widgets import Collapsible

        with Collapsible(title="Reading the results — gotchas", collapsed=True, id="run-gotchas-wrap"):
            yield Static(_TUNE_GOTCHAS, id="run-gotchas")
        yield Label(
            "[dim]\\[⏎] launch selected (heavy — confirm) · streams above[/dim]",
            id="run-hint",
        )

    def set_target_banner(self, text: str) -> None:
        """Phase 2 — validation target line (model @ url · source)."""
        try:
            self.query_one("#run-target-banner", Static).update(text)
        except Exception:
            pass

    # A9: outcome glyph vocabulary — reuses DoctorPane's step_glyph language so a
    # cleared gate reads the same everywhere.  ·(unrun) / ⟳(running) / ✓ / ✗ / ⚠.
    _OUTCOME_GLYPH: dict[str, str] = {
        "unrun": "[dim]·[/dim]",
        "running": "[cyan]⟳[/cyan]",
        "passed": "[green]✓[/green]",
        "failed": "[red]✗[/red]",
        "warn": "[yellow]⚠[/yellow]",
    }

    def on_mount(self) -> None:
        t = self.query_one("#run-ladder-table", DataTable)
        # A9: leading "last" column shows each step's last-run outcome glyph so the
        # producer can answer "have I cleared the gate?" without scrolling the log.
        t.add_columns("last", "step", "kind", "what it checks")
        # (kind) in cursor order — the selected row maps back to a run kind.
        self._kinds: list[str] = []
        # A9: per-kind last-run outcome, cached in the pane (decision input for
        # ⑤ Promote).  Defaults to "unrun" until a run reports an outcome.
        self._outcomes: dict[str, str] = {}
        self._rows: list[tuple[str, str, str]] = list(_RUN_LADDER) + [
            (k, l, b) for (k, l, b) in _RUN_EXTRAS
        ]
        self._render_ladder()

    def _render_ladder(self) -> None:
        t = self.query_one("#run-ladder-table", DataTable)
        # Preserve the cursor across the re-render (outcome updates don't move it).
        saved = t.cursor_row
        t.clear()
        self._kinds = []
        for kind, label, blurb in _RUN_LADDER:
            t.add_row(self._outcome_glyph(kind), f"[cyan]▷[/cyan] {label}", "ladder", blurb)
            self._kinds.append(kind)
        for kind, label, blurb in _RUN_EXTRAS:
            t.add_row(self._outcome_glyph(kind), f"[cyan]▷[/cyan] {label}", "extra", blurb)
            self._kinds.append(kind)
        if t.row_count:
            try:
                t.move_cursor(row=max(0, min(saved, t.row_count - 1)))
            except Exception:
                pass
        # N8 — keep the step preview in sync with the cursor after a (re-)render
        # (outcome updates re-render the ladder; the preview must reflect them).
        try:
            self.render_step_preview(self.selected_kind())
        except Exception:
            pass

    def _outcome_glyph(self, kind: str) -> str:
        return self._OUTCOME_GLYPH.get(self._outcomes.get(kind, "unrun"), self._OUTCOME_GLYPH["unrun"])

    def set_run_outcome(self, kind: str, status: str) -> None:
        """A9: record (and render) the last-run outcome for a ladder kind.

        ``status`` ∈ {unrun, running, passed, failed, warn}.  Cached per kind so
        the leading glyph survives across re-renders; the decision input for ⑤
        Promote ("have I cleared the gate?")."""
        if status not in self._OUTCOME_GLYPH:
            return
        self._outcomes[kind] = status
        try:
            self._render_ladder()
        except Exception:
            pass

    def selected_kind(self) -> Optional[str]:
        t = self.query_one("#run-ladder-table", DataTable)
        idx = t.cursor_row
        if 0 <= idx < len(self._kinds):
            return self._kinds[idx]
        return None

    def render_step_preview(self, kind: Optional[str]) -> None:
        """N8 — render the compact preview for the highlighted validation step:
        what it runs (label + ladder/extra classification) + its blurb + the
        last-run outcome.  A pure LOCAL read off the ladder rows — no I/O."""
        try:
            body = self.query_one("#run-step-preview", Static)
        except Exception:
            return
        if kind is None:
            body.update("[dim]highlight a step (move cursor) to preview what it runs[/dim]")
            return
        meta = {
            k: (l, b, "ladder") for (k, l, b) in _RUN_LADDER
        }
        meta.update({k: (l, b, "extra") for (k, l, b) in _RUN_EXTRAS})
        if kind not in meta:
            body.update("[dim]—[/dim]")
            return
        label, blurb, cls = meta[kind]
        outcome = self._outcomes.get(kind, "unrun")
        lines = [
            f"  [bold]{label}[/bold]  [dim]·[/dim]  {cls}"
            f"  [dim]·[/dim]  last: {self._OUTCOME_GLYPH.get(outcome, self._OUTCOME_GLYPH['unrun'])} {outcome}",
            f"  [dim]{blurb}[/dim]",
        ]
        body.update("\n".join(lines))


class DoctorScroll(ScrollableContainer):
    """Doctor's scroll box, which is also its check LIST.

    Arrows are handled in this widget's OWN ``on_key`` — the same scoping the
    ModeSwitcher uses, and for the same reason: a focused widget sees key events
    first, so ↑/↓ move the selection ONLY while Doctor's list holds focus and
    reach the app's arrow model unchanged everywhere else.  Stopping the event
    also suppresses ScrollableContainer's inherited ↑/↓ = scroll-a-line, which
    this replaces: moving the selection scrolls it into view, so a line-scroll
    that could strand the selection off-screen is not wanted.  PgUp/PgDn/Home/End
    keep their inherited scrolling.

    ⏎ is deliberately NOT handled here — it bubbles to the app's `primary_action`,
    which dispatches per tab, so Doctor's ⏎ is declared the same way as Catalog's
    and shows in the footer through the same path.
    """

    def on_key(self, event) -> None:
        if event.key not in ("up", "down"):
            return
        pane = None
        try:
            pane = self.query_ancestor(DoctorPane)
        except Exception:
            return
        if pane is None:
            return
        event.stop()
        event.prevent_default()
        # ↑ at the first check ascends to the tab bar, matching what a primary
        # DataTable at cursor row 0 does (action_ascend_to_tabbar) — Doctor is not
        # a DataTable, so that priority binding is gated off here and the same
        # affordance has to be provided explicitly.
        if event.key == "up" and pane.selected_index == 0:
            try:
                bar = self.app._active_tab_bar()   # type: ignore[attr-defined]
            except Exception:
                bar = None
            if bar is not None:
                bar.focus()
            return
        pane.move_selection(-1 if event.key == "up" else 1)


class DoctorPane(Container):
    """Operate / Doctor tab: "is the running model serving correctly?".

    Six cards.  The first three render a parsed verdict back INTO the pane:
      - **health.sh** — live reachable/serving line (updates from the Operate
        estate poll via ``populate``, and on the [y] re-run via ``populate_health``);
      - **verify** ([v]) — verify.sh sends a real test query to the serving model
        (reachable → Genesis patch → completion → tool-call, ~15s);
      - **verify-full** ([V]) — verify-full.sh, the ~1-2 min functional battery.

    The last three are descriptive LAUNCHER cards — same visual treatment, but
    their output lands elsewhere (not a Doctor-pane verdict):
      - **report** ([R]) — report.sh ~2s snapshot → paste-ready copy modal;
      - **report --full** ([F]) — report.sh --full ~43-min battery (confirm-gated,
        uses the serving GPUs) → streams into ③ Gate / artifact in results/;
      - **power-cap sweep** ([w]) — power-cap-sweep.sh (gated · mutates the cap +
        benches each) → finds the TPS-per-watt knee.

    diagnose-estate / diagnose-profile moved to the producer Bring & Validate
    lane (they triage a validation target, not the live consumer rig)."""

    DEFAULT_CSS = """
    DoctorPane {
        height: 1fr;
    }
    DoctorPane #doctor-scroll {
        height: 1fr;
        padding: 1 2;
    }
    DoctorPane #doctor-heading {
        text-style: bold;
        margin-bottom: 1;
    }
    /* Six cards at `padding: 1 2` + border + a title margin = 7 rows each for
       two lines of content, so at 46 rows the last two cards AND the key hint
       were below the fold — and ↓/PgDn did nothing because nothing had focus.
       Trim the chrome; the cards still read as cards. */
    DoctorPane .doctor-card {
        border: solid $primary;
        padding: 0 1;
        margin-bottom: 1;
        height: auto;
    }
    /* The ↑/↓ selection. Doctor is a list of runnable checks, so the selected
       one must be unmistakable — same accent-ring language as Button:focus. */
    DoctorPane .doctor-card.-selected {
        border: tall $accent;
    }
    DoctorPane .doctor-card.-selected .doctor-card-title {
        text-style: bold reverse;
    }
    DoctorPane .doctor-card-title {
        text-style: bold;
        color: $accent;
    }
    DoctorPane #doctor-hint {
        color: $text-muted;
        margin-top: 1;
    }
    """

    # ── Check selection (↑/↓ navigate · ⏎ runs) ──────────────────────────────
    # Doctor is a list of six runnable checks. Before this it was reachable only
    # by hotkey: the arrows scrolled and ⏎ did nothing, so a user who did not
    # already know v/V/R/F/w/y could read the cards and not run any of them.
    selected_index: int = 0

    def on_mount(self) -> None:
        self.paint_selection()

    def move_selection(self, delta: int) -> None:
        """Move the selection by ``delta``, CLAMPED (no wrap).

        Clamped, not wrapping: the last two cards are `report --full` (~43 min,
        uses the serving GPUs) and the power-cap sweep (mutates the GPU cap).
        Wrapping past the end would land the cursor on those by holding ↓, which
        is the wrong thing to make effortless.
        """
        target = max(0, min(self.selected_index + delta, len(_DOCTOR_CHECKS) - 1))
        if target == self.selected_index:
            return
        self.selected_index = target
        self.paint_selection()

    def paint_selection(self) -> None:
        """Apply the -selected class and scroll the selected card into view."""
        for idx, (card_id, _action, _label) in enumerate(_DOCTOR_CHECKS):
            try:
                card = self.query_one(f"#{card_id}")
            except Exception:
                continue
            card.set_class(idx == self.selected_index, "-selected")
            if idx == self.selected_index:
                try:
                    card.scroll_visible(animate=False)
                except Exception:
                    pass
        # The footer's ⏎ label names the SELECTED check, so it has to resync.
        # Both halves are required and the pairing is the one the tab-activation
        # handler uses: _sync_footer_labels mutates the binding description, and
        # refresh_bindings fires the `bindings_changed` signal that lets the
        # footer decide to recompose. Without the second call nothing re-renders
        # and the label silently keeps the previous check's name.
        try:
            self.app._sync_footer_labels()   # type: ignore[attr-defined]
            self.app.refresh_bindings()
        except Exception:
            pass

    def selected_check(self) -> tuple[str, str, str]:
        idx = max(0, min(self.selected_index, len(_DOCTOR_CHECKS) - 1))
        return _DOCTOR_CHECKS[idx]

    def compose(self) -> ComposeResult:
        # #1153: a ScrollableContainer defaults to can_focus=True, so it sits in
        # the Tab chain as a DEAD STOP — one extra Tab before every real control.
        # Orchestration fixed this (orch_scroll) and the fix was never propagated.
        # It still scrolls via its content and the mouse wheel.
        # Doctor is the ONE exception to the non-focusable-scroll rule above: it
        # has no table or list to Tab to — the scroll box IS the content, and
        # without focus ↓/PgDn do nothing on a page that overflows at 46 rows.
        # The lane panes keep can_focus=False because they have real controls.
        with DoctorScroll(id="doctor-scroll"):
            yield Label(
                "Doctor  [dim]— is the running model serving correctly?[/dim]",
                id="doctor-heading",
            )
            with Container(classes="doctor-card", id="doctor-card-health"):
                yield Label("health.sh  [dim](live)[/dim]", classes="doctor-card-title")
                yield Static("[dim]reading health.sh…[/dim]", id="doctor-health-body")
            with Container(classes="doctor-card", id="doctor-card-verify"):
                yield Label(
                    "verify  [dim]— send a test query to the serving model[/dim]",
                    classes="doctor-card-title",
                )
                yield Static(
                    "[dim]press [cyan]v[/cyan] — verify.sh (~15s): reachable → Genesis "
                    "patch → completion → tool-call[/dim]",
                    id="doctor-verify-body",
                )
            with Container(classes="doctor-card", id="doctor-card-verifyfull"):
                yield Label(
                    "verify-full  [dim]— functional battery[/dim]",
                    classes="doctor-card-title",
                )
                yield Static(
                    "[dim]press [cyan]V[/cyan] — verify-full.sh (~1-2 min): 9 steps "
                    "(streaming / thinking / cascade / MTP)[/dim]",
                    id="doctor-verifyfull-body",
                )
            with Container(classes="doctor-card", id="doctor-card-report"):
                yield Label(
                    "report  [dim]— paste-ready rig/stack snapshot[/dim]",
                    classes="doctor-card-title",
                )
                yield Static(
                    "[dim]press [cyan]R[/cyan] — report.sh (~2s): redacted rig + "
                    "stack snapshot; opens a paste-ready copy modal (no network, "
                    "no GPU)[/dim]",
                    id="doctor-report-body",
                )
            with Container(classes="doctor-card", id="doctor-card-fullreport"):
                yield Label(
                    "report --full  [dim]— full validation battery[/dim]",
                    classes="doctor-card-title",
                )
                yield Static(
                    "[dim]press [cyan]F[/cyan] — report.sh --full "
                    "([yellow]~43 min · uses the serving GPUs · confirm-gated[/yellow]): "
                    "streams into the ③ Gate; the artifact lands in results/ "
                    "(viewable in Bring & Validate · ④ Measure)[/dim]",
                    id="doctor-fullreport-body",
                )
            with Container(classes="doctor-card", id="doctor-card-sweep"):
                yield Label(
                    "power-cap sweep  [dim]— benches at each power cap[/dim]",
                    classes="doctor-card-title",
                )
                yield Static(
                    "[dim]press [cyan]w[/cyan] — power-cap-sweep.sh "
                    "([yellow]gated · mutates the GPU cap + benches each[/yellow]): "
                    "finds the TPS-per-watt knee for this rig[/dim]",
                    id="doctor-sweep-body",
                )
            yield Label(
                "[dim][cyan]↑↓[/cyan] pick a check   ·   [cyan]⏎[/cyan] run it   "
                "[dim]— or jump straight to one:[/dim]   [cyan]y[/cyan] health   ·   "
                "[cyan]v[/cyan] verify   ·   [cyan]V[/cyan] verify-full   ·   "
                "[cyan]R[/cyan] report   ·   [cyan]F[/cyan] report --full   ·   "
                "[cyan]w[/cyan] cap sweep[/dim]",
                id="doctor-hint",
            )

    def populate(self, state: EstateState) -> None:
        """Live health line from the Operate estate poll (the cheap per-poll probe)."""
        self._render_health(state.doctor)

    def _render_health(self, dr) -> None:
        body = self.query_one("#doctor-health-body", Static)
        if getattr(dr, "pick_target", False):
            body.update(
                "[yellow]▸[/yellow]  several models are up — pick the one Doctor checks\n"
                "   [dim]Orchestration → ⏎ a model → [cyan]t[/cyan] makes it the target.[/dim]"
            )
            return
        if not dr.reachable:
            if dr.booting:
                # A model container is up but hasn't bound its port yet — mid-boot,
                # NOT down. Soft message + a re-check pointer (no remediation needed).
                body.update(
                    "[yellow]⏳[/yellow]  API booting — the model is loading\n"
                    "   [dim]engines bind the port only AFTER loading weights "
                    "(~10s-3min, longest on vLLM). Give it a moment, then "
                    "[cyan]y[/cyan] to re-check.[/dim]"
                )
                return
            # N7: OFFER the obvious remediation, not just the symptom.  No write
            # here — a navigation pointer to the gated serve path.
            body.update(
                "[red]✗[/red]  API not reachable\n"
                "   [dim]→ fix: serve a model — Run & Operate · Catalog ([cyan]1[/cyan]), pick a "
                "variant, [cyan]⏎[/cyan] (reconcile-gated)[/dim]"
            )
            return
        glyph = "[green]✓[/green]" if dr.serving else "[yellow]○[/yellow]"
        line = f"{glyph}  {dr.summary}"
        if not dr.serving:
            # Reachable endpoint but nothing served — point at the serve path.
            line += (
                "\n   [dim]→ fix: serve a model — Run & Operate · Catalog ([cyan]1[/cyan]) "
                "[cyan]⏎[/cyan][/dim]"
            )
        body.update(line)

    def populate_health(self, dr) -> None:
        """Refresh the live health card from a dedicated health.sh read (the
        on-demand [y] re-run + the per-poll Operate refresh both land here)."""
        self._render_health(dr)

    # ── verify (the "is it serving correctly?" smoke) ─────────────────────────────

    def set_verify_running(self) -> None:
        self.query_one("#doctor-verify-body", Static).update(
            "[dim]running verify.sh — sending a test query to the model (~15s)…[/dim]"
        )

    def populate_verify(self, vs) -> None:
        body = self.query_one("#doctor-verify-body", Static)
        if vs.error:
            body.update(
                f"[red]✗[/red]  {vs.error}\n"
                "   [dim]→ fix: serve a model — Run & Operate · Catalog ([cyan]1[/cyan]) "
                "[cyan]⏎[/cyan] (reconcile-gated)[/dim]"
            )
            return
        glyph = "[green]✓[/green]" if vs.ok else "[red]✗[/red]"
        color = "green" if vs.ok else "red"
        verdict = "serving correctly" if vs.ok else "NOT serving correctly"
        lines = [f"  {glyph} [{color}]{verdict}[/{color}]  ({vs.passed}/{vs.total} checks)"]
        step_glyph = {"passed": "[green]✓[/green]", "failed": "[red]✗[/red]"}
        for c in vs.checks:
            lines.append(f"    {step_glyph.get(c.status, '·')} {c.name}")
            if c.status == "failed" and c.hint:
                lines.append(f"        [dim]→ {c.hint}[/dim]")
        if not vs.reachable:
            lines.append(
                "   [dim]→ fix: serve a model — Run & Operate · Catalog ([cyan]1[/cyan]) "
                "[cyan]⏎[/cyan][/dim]"
            )
        body.update("\n".join(lines))

    # ── verify-full (the ~1-2 min functional battery) ─────────────────────────────

    def set_verify_full_running(self) -> None:
        self.query_one("#doctor-verifyfull-body", Static).update(
            "[dim]running verify-full.sh — functional battery (~1-2 min)…[/dim]"
        )

    def populate_verify_full(self, vf) -> None:
        body = self.query_one("#doctor-verifyfull-body", Static)
        if vf.error:
            body.update(f"[red]✗[/red]  {vf.error}")
            return
        glyph = {"●": "[green]✓[/green]", "◐": "[yellow]◐[/yellow]", "○": "[red]✗[/red]"}.get(
            vf.verdict_glyph, "·"
        )
        color = "green" if vf.ok else "yellow"
        head = f"  {glyph} [{color}]{vf.passed}/{vf.total} checks passed[/{color}]"
        if not vf.ok and any(c.status == "failed" for c in vf.checks):
            head += "  [dim](step 4 tool-calling fails on the default compose — expected)[/dim]"
        lines = [head]
        step_glyph = {"passed": "[green]✓[/green]", "failed": "[red]✗[/red]"}
        for c in vf.checks:
            lines.append(f"    {step_glyph.get(c.status, '·')} {c.name}")
            if c.status == "failed" and c.hint:
                lines.append(f"        [dim]→ {c.hint}[/dim]")
        body.update("\n".join(lines))


def _age_label(secs: int) -> str:
    """Compact 'how long ago' label for the F10 live/stale evidence rows."""
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m"
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m"


def _gate_ladder(et: EvidenceTag) -> str:
    """F10 — one-line gate ladder for a live/incomplete run.

    ``✓`` done (with duration) · ``▶`` the step running now · ``·`` not yet
    reached.  Steps rendered positionally from GATE_STEPS; a step that was
    skipped (--skip/--resume) simply never turns ✓ — the ▶ marker carries the
    truth of what is actually executing."""
    done = {s: secs for s, secs in et.steps_done}
    parts: list[str] = []
    for s in GATE_STEPS:
        if s in done:
            parts.append(f"[green]✓[/green]{s} [dim]{_age_label(int(done[s]))}[/dim]")
        elif s == et.live_step:
            parts.append(f"[yellow]▶{s}[/yellow]")
        else:
            parts.append(f"[dim]·{s}[/dim]")
    return "  ".join(parts)


class ValidateEvidencePane(Container):
    """Validate / Evidence tab: real ``results/rebench/<tag>/`` run list from
    ``evidence_list()``; ``⏎`` opens the paste-ready report (``evidence_report``)
    in a modal (reuses the history_view pattern), ``s`` stages the gated
    submit-to-localmaxxing for the selected tag (confirm modal; never auto).

    F10 — doubles as the live gate-run OBSERVER: a tag dir with no REPORT.md is
    a run in flight (badged ▶, ladder + live tail in the preview, 4s self
    refresh) or an aborted one (⚠ incomplete).  Renders script-owned artifacts
    only (timings.json + step logs) — works for CLI-launched runs, never
    executes anything."""

    DEFAULT_CSS = """
    ValidateEvidencePane {
        height: 1fr;
    }
    ValidateEvidencePane #evidence-heading {
        text-style: bold;
        padding: 0 1;
        margin: 0 1 0 1;
    }
    ValidateEvidencePane #evidence-status {
        height: 1;
        color: $text-muted;
        padding: 0 1;
        margin: 0 1;
    }
    ValidateEvidencePane #evidence-table {
        height: 1fr;
        margin: 0 1 0 1;
    }
    ValidateEvidencePane #evidence-preview {
        height: auto;
        max-height: 6;
        border: solid $primary;
        padding: 0 1;
        margin: 0 1;
        color: $text;
    }
    ValidateEvidencePane #evidence-hint {
        padding: 0 1;
        margin: 0 1;
        color: $text-muted;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label(
            "Measure  [dim]— compare evidence to the catalog bar[/dim]",
            id="evidence-heading",
        )
        yield Label("Loading run tags…", id="evidence-status")
        et: DataTable = DataTable(id="evidence-table", zebra_stripes=True, show_cursor=True)
        et.cursor_type = "row"
        yield et
        yield Static(
            "[dim]highlight a run tag (move cursor) to preview its artifacts + TL;DR[/dim]",
            id="evidence-preview",
        )
        yield Label(
            "[dim]\\[⏎] open report   ·   "
            "[bold]\\[m][/bold] vs catalog bar   ·   "
            "[bold]\\[s][/bold] submit (gated · never auto)[/dim]",
            id="evidence-hint",
        )

    def on_mount(self) -> None:
        t = self.query_one("#evidence-table", DataTable)
        t.add_columns("tag", "date", "report", "internal", "soak", "TL;DR")
        self._tags: list[EvidenceTag] = []
        # F10 — live gate-run observer: while a run is in flight the list
        # re-reads itself so the ladder + tail stay fresh (a producer facing a
        # silent 3-hr gate otherwise assumes a hang).  Paused whenever nothing
        # is live — populate() resumes/pauses it from the data, so CLI-launched
        # runs picked up by any refresh start the ticking too.
        self._live_timer = self.set_interval(4.0, self._live_tick, pause=True)

    def _live_tick(self) -> None:
        """F10 — periodic re-read while a run is live (READ; observer only)."""
        try:
            self.app.load_evidence()  # type: ignore[attr-defined]
        except Exception:
            pass

    def populate(self, tags: list[EvidenceTag]) -> None:
        status = self.query_one("#evidence-status", Label)
        t = self.query_one("#evidence-table", DataTable)
        saved_row = t.cursor_row  # F10: periodic refresh must not yank the cursor
        t.clear()
        self._tags = list(tags)
        # F10 — tick only while a run is in flight.
        try:
            if any(et.live for et in tags):
                self._live_timer.resume()
            else:
                self._live_timer.pause()
        except Exception:
            pass
        if not tags:
            status.update("[dim]no runs under results/rebench/[/dim]")
            t.add_row("[dim]—[/dim]", "—", "—", "—", "—", "—")
            return
        for et in tags:
            yn = lambda b: "[green]✓[/green]" if b else "[dim]·[/dim]"
            tag_cell = et.tag
            tldr = (et.tldr[:48] + "…") if len(et.tldr) > 49 else (et.tldr or "—")
            if et.live:
                # F10 — a run in flight: badge the row + say what's running now.
                tag_cell = f"[green]▶[/green] {et.tag}"
                step = et.live_step or "starting"
                tldr = f"[green]running[/green] — {step} · {len(et.steps_done)}/{len(GATE_STEPS)} steps done"
            elif et.stale:
                tag_cell = f"[yellow]⚠[/yellow] {et.tag}"
                tldr = f"[yellow]incomplete[/yellow] [dim](no REPORT.md · quiet {_age_label(et.age_secs)})[/dim]"
            t.add_row(tag_cell, et.date or "—", yn(et.has_report), yn(et.has_internal), yn(et.has_soak), tldr)
        status.update(f"{len(tags)} run tag(s) under results/rebench/")
        try:
            if t.row_count and saved_row > 0:
                t.move_cursor(row=min(saved_row, t.row_count - 1), animate=False)
        except Exception:
            pass
        # N8 — keep the preview in sync with the cursor after a (re-)populate.
        try:
            self.render_preview(self.selected_tag())
        except Exception:
            pass

    def selected_tag(self) -> Optional[EvidenceTag]:
        t = self.query_one("#evidence-table", DataTable)
        idx = t.cursor_row
        if 0 <= idx < len(self._tags):
            return self._tags[idx]
        return None

    def render_preview(self, tag: Optional[EvidenceTag]) -> None:
        """N8 — render the compact preview for the highlighted run tag: which
        artifacts are present + the scraped TL;DR.  A pure LOCAL read off the
        EvidenceTag — no I/O (the full report generation stays behind ⏎)."""
        try:
            body = self.query_one("#evidence-preview", Static)
        except Exception:
            return
        if tag is None:
            body.update("[dim]highlight a run tag (move cursor) to preview its artifacts + TL;DR[/dim]")
            return
        from rich.markup import escape

        if tag.live:
            # F10 — a run in flight: the ladder + the active step's live tail.
            lines = [
                f"  [green]▶ RUNNING[/green]  [bold]{escape(tag.tag)}[/bold]"
                f"  [dim]· last write {_age_label(tag.age_secs)} ago[/dim]",
                f"  {_gate_ladder(tag)}",
            ]
            for tl in (tag.live_tail or "").splitlines()[-4:]:
                lines.append(f"  [dim]│[/dim] {escape(tl)}")
            if not tag.live_tail:
                lines.append("  [dim]│ (no step output yet)[/dim]")
            body.update("\n".join(lines))
            return
        if tag.stale:
            lines = [
                f"  [yellow]⚠ INCOMPLETE[/yellow]  [bold]{escape(tag.tag)}[/bold]"
                f"  [dim]· no REPORT.md · quiet {_age_label(tag.age_secs)}[/dim]",
                f"  {_gate_ladder(tag)}",
                "  [dim]aborted or orphaned — re-run with --resume to continue from its artifacts[/dim]",
            ]
            body.update("\n".join(lines))
            return
        yn = lambda b: "[green]✓[/green]" if b else "[dim]·[/dim]"
        lines = [
            f"  [bold]{escape(tag.tag)}[/bold]"
            + (f"  [dim]·[/dim]  {escape(tag.date)}" if tag.date else ""),
            f"  [bold]artifacts[/bold]  REPORT.md {yn(tag.has_report)}"
            f"   _internal.json {yn(tag.has_internal)}   soak {yn(tag.has_soak)}",
        ]
        tldr = (tag.tldr or "").strip()
        lines.append(
            f"  [bold]TL;DR[/bold]  {escape(tldr)}" if tldr else "  [bold]TL;DR[/bold]  [dim]—[/dim]"
        )
        body.update("\n".join(lines))


# ── Evidence report modal (reuses the history_view read pattern) ─────────────────


class EvidenceReportScreen(_CopyableModal, ModalScreen):
    """Paste-ready report overlay for one rebench tag (READ — reads results)."""

    DEFAULT_CSS = """
    EvidenceReportScreen {
        align: center middle;
    }
    EvidenceReportScreen > Vertical {
        width: 96;
        height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    EvidenceReportScreen .evidence-report-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    EvidenceReportScreen #evidence-report-scroll {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, tag: str, **kwargs):
        super().__init__(**kwargs)
        self._tag = tag

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Report · {self._tag}", classes="evidence-report-title")
            with ScrollableContainer(id="evidence-report-scroll"):
                yield Static("Generating report (rebench-report.py — reads results)…", id="evidence-report-body")
            yield Label("[dim]Esc to close · Y to copy[/dim]")

    def on_mount(self) -> None:
        # Load the report once the modal is mounted (so set_report's query
        # resolves) — mirrors ConfirmActionScreen's reconcile-on-mount.
        self.app.run_evidence_report(self, self._tag)  # type: ignore[attr-defined]

    def set_report(self, report: EvidenceReport) -> None:
        body = self.query_one("#evidence-report-body", Static)
        if report.error and not report.body:
            body.update(f"[red]report unavailable:[/red] {report.error}")
            return
        # Render the markdown body verbatim (escape Rich markup so [..] in the
        # report text isn't parsed as a tag).
        # It is Markdown — `# Rebench report`, `**150.0**`, `| Pack | passed |`
        # were rendered as literal text with their syntax showing. Rich renders
        # Markdown properly; escaping was only ever protecting against Rich
        # markup in the body, which Markdown() also avoids.
        from rich.markdown import Markdown

        body.update(Markdown(report.body))
        self._copy_payload = report.body   # raw markdown (the [Y] copy target)

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Phase R / R3b-2 · ④ Measure-vs-curated-bar modal (design §3.3 ④) ──────────────


class MeasureVsBarScreen(ModalScreen):
    """The ④ Measure "vs catalog bar" view for a selected evidence tag (READ).

    Shows the producer's MEASURED numbers next to the curated catalog's published
    bar for the same class — measured-vs-bar side by side + deltas + the honest
    verdict + the protocol caveats.  READ-only: it loads on mount via a worker
    (mirrors EvidenceReportScreen) and renders the comparison.  NO GPU / network /
    write — the cockpit FLAGS the protocol, it does not fabricate "catalog-grade"."""

    DEFAULT_CSS = """
    MeasureVsBarScreen {
        align: center middle;
    }
    MeasureVsBarScreen > Vertical {
        width: 92;
        height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    MeasureVsBarScreen .vsbar-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    MeasureVsBarScreen #vsbar-scroll {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
    ]

    def __init__(self, tag: str, **kwargs):
        super().__init__(**kwargs)
        self._tag = tag

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Measure vs catalog bar · {self._tag}", classes="vsbar-title")
            with ScrollableContainer(id="vsbar-scroll"):
                yield Static("Comparing measured numbers to the curated bar (local read)…", id="vsbar-body")
            yield Label("[dim]Esc to close · this FLAGS the protocol — it is not a catalog-grade certification[/dim]")

    def on_mount(self) -> None:
        # Load once mounted (so set_result's query resolves) — mirrors
        # EvidenceReportScreen's load-on-mount.
        self.app.run_measure_vs_bar(self, self._tag)  # type: ignore[attr-defined]

    def set_result(self, vsbar: MeasureVsBar) -> None:
        body = self.query_one("#vsbar-body", Static)
        if vsbar.error:
            body.update(f"[red]unavailable:[/red] {vsbar.error}")
            return
        m = vsbar.measured
        bar = vsbar.bar
        lines: list[str] = []

        verdict_color = {
            "within tolerance of the bar": "green",
            "under the bar": "yellow",
            "insufficient data": "dim",
        }.get(vsbar.verdict, "dim")
        lines.append(f"  Verdict: [{verdict_color}]{vsbar.verdict}[/{verdict_color}]")
        if m.model:
            lines.append(f"  Model:   [bold]{m.model}[/bold]")
        lines.append("")

        # Side-by-side table.
        bar_src = vsbar.bar_source or "—"
        lines.append("  [bold]Metric        Measured        Catalog bar      Δ[/bold]")
        lines.append("  " + "─" * 56)
        m_tps = m.tps_label
        b_tps = bar.tps_label if bar else "—"

        def _d(v):
            if v is None:
                return "—"
            sign = "+" if v >= 0 else ""
            color = "green" if v >= 0 else "red"
            return f"[{color}]{sign}{v:.0f}[/{color}]"

        lines.append(
            f"  Narr TPS      {self._cell(m.narr_tps)}{self._cell(bar.narr_tps if bar else None)}{_d(vsbar.narr_tps_delta)}"
        )
        lines.append(
            f"  Code TPS      {self._cell(m.code_tps)}{self._cell(bar.code_tps if bar else None)}{_d(vsbar.code_tps_delta)}"
        )
        lines.append(
            f"  8-pack        {m.quality_label:<16}{(bar.quality_label if bar else '—'):<17}—"
        )
        lines.append("")
        # Surface WHICH bar was matched (engine + topology) so the comparison is
        # legible — and whether the run's engine actually drove the selection.
        bar_eng = (bar.engine if bar else "") or "—"
        bar_topo = (bar.topology if bar else "") or "—"
        match_note = "engine-matched" if vsbar.engine_resolved else "[yellow]engine NOT matched[/yellow]"
        lines.append(
            f"  Bar:          [dim]{bar_eng} · {bar_topo}[/dim] ({match_note})"
        )
        lines.append(f"  Bar source:   [dim]{bar_src}[/dim]   Measured from: [dim]{m.source or '—'}[/dim]")
        lines.append("")

        # Protocol caveats — the honesty section.
        lines.append("  [bold yellow]What the cockpit cannot verify (flags, not a grade):[/bold yellow]")
        if vsbar.protocol_caveats:
            for c in vsbar.protocol_caveats:
                lines.append(f"    [yellow]•[/yellow] {c}")
        else:
            lines.append("    [dim](none)[/dim]")
        body.update("\n".join(lines))

    @staticmethod
    def _cell(v: Optional[float]) -> str:
        return f"{v:.0f}".ljust(16) if v is not None else "—".ljust(16)

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Phase R / R2b · Share-back paste-ready report modal (design §3.2 / §9.4 R2) ───


class ShareBackReportScreen(_CopyableModal, ModalScreen):
    """Generic paste-ready report overlay for the consumer share-back affordances
    (rig report [R] / problem report [!]).  READ-only — it loads its body on
    mount via a worker (mirrors EvidenceReportScreen) and renders it verbatim for
    the user to copy.  NO ConfirmActionScreen, NO network: these are reads that
    gather LOCAL context; the user copies the text and posts it themselves.

    ``loader`` is an async callable returning ``{"report", "error"}`` (e.g.
    ``CockpitData.rig_report`` / ``problem_report``); the app's worker invokes it
    and pushes the result back via ``set_report``."""

    DEFAULT_CSS = """
    ShareBackReportScreen {
        align: center middle;
    }
    ShareBackReportScreen > Vertical {
        width: 96;
        height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ShareBackReportScreen .share-report-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    ShareBackReportScreen #share-report-scroll {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy", show=True),
    ]

    def __init__(self, title: str, kind: str, **kwargs):
        super().__init__(**kwargs)
        self._title = title
        self._kind = kind  # "rig" | "problem" — selects the loader in the app

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title, classes="share-report-title")
            with ScrollableContainer(id="share-report-scroll"):
                yield Static("Generating report (local read — no network)…", id="share-report-body")
            yield Label("[dim]Esc to close · [cyan]Y[/cyan] to copy the report for sharing[/dim]")

    def on_mount(self) -> None:
        # Load once the modal is mounted (so set_report's query resolves) —
        # mirrors EvidenceReportScreen's load-on-mount.
        self.app.run_share_back_report(self, self._kind)  # type: ignore[attr-defined]

    def set_report(self, report: str, error: Optional[str]) -> None:
        body = self.query_one("#share-report-body", Static)
        if error and not report:
            body.update(f"[red]report unavailable:[/red] {error}")
            return
        from rich.markup import escape

        body.update(escape(report))
        self._copy_payload = report   # raw, paste-ready (the [Y] copy target)

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Settings modal (Download UX · MODEL_DIR + HF_TOKEN) ───────────────────────────


class SettingsScreen(ModalScreen):
    """Edit the download settings — the MODEL DIR (weights live under
    ``<dir>/huggingface/``) and the HF TOKEN (gated/private repos).  Saved to the
    club-3090 settings (MODEL_DIR → club3090.env, HF_TOKEN → secrets.env, 0600 —
    #1466), which switch.sh and setup.sh read too, and applied LIVE (re-stats the
    catalog against the new dir).  HF_HOME is auto-derived under the model dir —
    not a user field."""

    DEFAULT_CSS = """
    SettingsScreen {
        align: center middle;
    }
    SettingsScreen > Vertical {
        width: 84;
        /* An 80-col terminal is narrower than the card: without max-width the
           right edge (and the Select's ▼) rendered off-screen. */
        max-width: 100%;
        height: auto;
        /* ~27 rows of fields on a 24-row terminal pushed BOTH the hint line and
           the `^s Save / esc Cancel` Footer off the bottom of the screen — a
           first-run user on a small terminal had no visible way to save.  Cap
           the card at the viewport and let the fields scroll INSIDE it, so the
           Footer stays pinned and reachable at every size. */
        max-height: 100%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    SettingsScreen #settings-scroll {
        height: auto;
    }
    SettingsScreen .settings-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    SettingsScreen .settings-field {
        margin-top: 1;
    }
    SettingsScreen Input {
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+s", "save", "Save", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(
        self,
        model_dir: str,
        hf_token_set: bool,
        director_device: str = "gpu0",
        *,
        log_enabled: bool = False,
        log_path: str = "",
        log_env_override: bool = False,
        model_dir_source: str = "",
        hf_token_source: str = "",
        model_dir_2: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._model_dir = model_dir or ""
        self._model_dir_2 = model_dir_2 or ""
        self._hf_token_set = hf_token_set
        # Where each effective value comes from (shell / club3090.env /
        # secrets.env / repo .env) — "" when unset or unknown.
        self._model_dir_source = model_dir_source
        self._hf_token_source = hf_token_source
        self._director_device = director_device if director_device in ("gpu0", "gpu1", "cpu") else "gpu0"
        self._log_enabled = log_enabled
        self._log_path = log_path
        self._log_env_override = log_env_override

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Settings", classes="settings-title")
            # The fields scroll; the title and the Footer do not.  See the
            # max-height note in DEFAULT_CSS.
            with VerticalScroll(id="settings-scroll"):
                yield Label("Model dir  [dim](weights live under <dir>/huggingface/)[/dim]",
                            classes="settings-field")
                yield Input(value=self._model_dir, placeholder="/mnt/models/huggingface",
                            id="set-model-dir")
                if self._model_dir_source:
                    yield Label(self._source_note(self._model_dir_source, "club3090.env"))
                yield Label("Second models folder  [dim](optional, on another disk · empty = none)[/dim]",
                            classes="settings-field")
                yield Input(value=self._model_dir_2, placeholder="/mnt/disk2/models",
                            id="set-model-dir-2")
                tok_ph = ("hf_…  (leave blank to keep the current token)"
                          if self._hf_token_set else "hf_…  (for gated / private repos)")
                yield Label("HuggingFace token", classes="settings-field")
                yield Input(value="", password=True, placeholder=tok_ph, id="set-hf-token")
                if self._hf_token_set and self._hf_token_source:
                    yield Label(self._source_note(self._hf_token_source, "secrets.env"))
                yield Label("Director placement  [dim](ai-studio prompt-crafter · :8090)[/dim]",
                            classes="settings-field")
                yield Select(
                    [("GPU 0 — fast craft, ~4.6 GB (default)", "gpu0"),
                     ("GPU 1 — only when free, not during video", "gpu1"),
                     ("CPU — frees GPU0 for long video, slow craft", "cpu")],
                    value=self._director_device, allow_blank=False, id="set-director-device",
                )
                yield Label(
                    "Master logging  [dim](app + non-download commands · downloads always log)[/dim]",
                    classes="settings-field",
                )
                log_switch = Switch(value=self._log_enabled, id="set-c3-log")
                log_switch.disabled = self._log_env_override
                yield log_switch
                if self._log_path:
                    yield Label(f"[dim]Active log: {self._log_path}[/dim]",
                                classes="settings-field")
                elif self._log_env_override:
                    yield Label(
                        "[dim]C3_LOG controls this launch; change the shell override to "
                        "alter it.[/dim]",
                        classes="settings-field",
                    )
                # The "Ctrl+S save · Esc cancel" half of this line was a duplicate
                # of the Footer directly below it, and duplicating it is what
                # pushed the Footer off a 24-row screen.  Keep only what the
                # Footer cannot say.
                yield Label(
                    "[dim]HF_HOME auto-derived under the model dir · "
                    "director change applies on next ai-studio start[/dim]",
                    classes="settings-field",
                )
            yield Footer()

    @staticmethod
    def _source_note(source: str, saves_to: str) -> str:
        """One dim line under a field: where its current value comes from, and —
        when the shell sets it — that a saved value won't apply over it."""
        if source == "shell":
            return (f"[dim]from your shell, which wins over the saved value · "
                    f"saving writes {saves_to}[/dim]")
        return f"[dim]from {source} · saving writes {saves_to}[/dim]"

    def action_save(self) -> None:
        mdir = self.query_one("#set-model-dir", Input).value.strip()
        second = self.query_one("#set-model-dir-2", Input).value.strip()
        tok = self.query_one("#set-hf-token", Input).value.strip()
        dev = str(self.query_one("#set-director-device", Select).value)
        log_enabled = self.query_one("#set-c3-log", Switch).value
        self.app.pop_screen()
        self.app.apply_settings(  # type: ignore[attr-defined]
            model_dir=mdir,
            hf_token=tok,
            director_device=dev,
            log_enabled=log_enabled,
            model_dir_2=second,
        )

    def action_cancel(self) -> None:
        self.app.pop_screen()


class LaunchSettingsScreen(ModalScreen):
    """[E] Launch settings for ONE slug (club-3090#1465, phase 3d).

    The c3 twin of ``switch.sh --explain / --set / --unset``: every catalogued
    launch knob the slug's compose reads, the value its NEXT launch uses and the
    layer that value comes from, the values it allows, and what the next launch
    would refuse. Rows come from the one resolver (scripts/lib/launch_settings.py,
    via ``launch_settings_store``) — nothing here validates or writes a value.
    Per the modal rule the screen only expresses intent: ⏎ hands a new value to
    the app (``save_launch_setting``), x a removal (``remove_launch_setting``);
    the app runs the resolver's own save / remove and pushes the fresh view back.
    A refusal is shown in the resolver's words.

    Writes are PER SLUG (slugs.json). The value for every slug stays a global
    setting (``bash scripts/settings.sh set KEY=VALUE``), which this form shows
    as a source but doesn't write.

    A running container of the slug (found by its compose label) is compared,
    knob by knob, with the next launch: ≠ where it was started with something
    else. Knobs the compose only puts on the command line can't be read back
    from the container and say so.
    """

    DEFAULT_CSS = """
    LaunchSettingsScreen {
        align: center middle;
    }
    LaunchSettingsScreen > Vertical {
        width: 108;
        max-width: 100%;
        height: auto;
        max-height: 100%;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    LaunchSettingsScreen .ls-title {
        text-style: bold;
        color: $accent;
    }
    LaunchSettingsScreen #ls-table {
        height: auto;
        max-height: 10;
        margin-top: 1;
    }
    LaunchSettingsScreen #ls-scroll {
        height: auto;
        max-height: 14;
    }
    LaunchSettingsScreen #ls-input {
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True),
        Binding("x", "remove", "Remove this slug's value", show=True),
        Binding("delete", "remove", "Remove", show=False),
        Binding("r", "reload", "Reload", show=True),
    ]

    # The running-column glyphs: same / differs / can't be read / unknown.
    _RUN_GLYPH = {"same": "=", "differs": "≠", "unchecked": "·", "unknown": "?"}

    def __init__(self, slug: str, **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        self._view = None                 # launch_settings_store.LaunchView
        self._editing: str = ""           # the knob being edited ("" = none)
        self._status: str = ""            # the last save / removal, in markup

    # ── layout ──────────────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Launch settings · {self._slug}", classes="ls-title")
            yield Static(
                "[b]Changes apply on the next launch of this slug.[/b] A running "
                "container keeps the settings it started with.",
                id="ls-banner",
            )
            yield Static("Loading…", id="ls-running")
            table: DataTable = DataTable(id="ls-table", zebra_stripes=True)
            table.cursor_type = "row"
            yield table
            inp = Input(placeholder="", id="ls-input")
            inp.display = False           # revealed only while editing a value
            yield inp
            # Refusals and the last save first: on a short terminal they are what
            # must not scroll away; then the highlighted knob; then how it works.
            with VerticalScroll(id="ls-scroll"):
                yield Static("", id="ls-notes")
                yield Static("", id="ls-detail")
                yield Static("", id="ls-hints")
            yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#ls-table", DataTable)
        table.add_columns("setting", "next launch", "from", "running", "allowed")
        self.app.load_launch_settings(self, self._slug)  # type: ignore[attr-defined]

    # ── data in ─────────────────────────────────────────────────────────────

    def set_view(self, view, status: str = "") -> None:
        """The resolver's answer (a ``LaunchView``), plus an optional line about
        the save / removal that produced it."""
        self._view = view
        if status:
            self._status = status
        keep = self._current_knob()
        table = self.query_one("#ls-table", DataTable)
        table.clear()
        running = self._first_running()
        for row in (view.knobs if view is not None and view.available else []):
            name = Text(row.knob)
            if row.errors:
                name.append(" ✗", style="bold red")
            table.add_row(
                name,
                Text(row.value),
                Text(row.source),
                self._running_cell(running, row.knob),
                Text(row.allowed or "—"),
                key=row.knob,
            )
        if keep and view is not None:
            for i, row in enumerate(view.knobs):
                if row.knob == keep:
                    try:
                        table.move_cursor(row=i)
                    except Exception:
                        pass
        self.query_one("#ls-running", Static).update(self._running_text())
        self._render_detail()
        self._render_notes()
        if not self._editing:
            table.focus()

    def show_status(self, status: str) -> None:
        self._status = status
        self._render_notes()

    # ── pieces ──────────────────────────────────────────────────────────────

    def _first_running(self):
        v = self._view
        if v is None or not getattr(v, "running", None):
            return None
        return v.running[0]

    def _running_cell(self, running, knob: str) -> Text:
        if running is None:
            return Text("")
        if running.error:
            return Text("?", style="yellow")
        r = running.knobs.get(knob)
        if r is None:
            return Text("")
        glyph = self._RUN_GLYPH.get(r.status, "?")
        if r.status == "unchecked":
            return Text(f"{glyph} can't check", style="dim")
        if r.status == "unknown":
            return Text(f"{glyph} not in its env", style="yellow")
        style = {"same": "green", "differs": "bold yellow", "unknown": "yellow"}.get(r.status, "")
        return Text(f"{glyph} {r.shown}", style=style)

    def _running_text(self) -> str:
        from rich.markup import escape

        v = self._view
        if v is None:
            return "Loading…"
        if not v.available or not v.knobs:
            return ""
        if v.running_error:
            return f"[yellow]{escape(v.running_error)}[/yellow]"
        if not v.running:
            return "[dim]Not running — nothing to compare.[/dim]"
        lines = []
        for rc in v.running:
            when = f" (started {escape(rc.started_at[:19].replace('T', ' '))})" if rc.started_at else ""
            head = f"Running: [b]{escape(rc.name)}[/b]{when}"
            if rc.error:
                lines.append(f"{head} — [yellow]{escape(rc.error)}[/yellow]")
                continue
            diff = rc.differing
            unchecked = sorted(k for k, r in rc.knobs.items() if r.status == "unchecked")
            unknown = sorted(k for k, r in rc.knobs.items() if r.status == "unknown")
            if diff:
                n = len(diff)
                part = (f"[bold yellow]≠ {n} setting{'s' if n != 1 else ''} differ"
                        f"{'s' if n == 1 else ''} from the next launch[/bold yellow] "
                        f"({escape(', '.join(diff))}) — relaunch to apply")
            else:
                part = "[green]= started with the next launch's values[/green]"
            if unchecked:
                part += (f" · [dim]can't check {escape(', '.join(unchecked))} (passed on the "
                         f"command line, not in the container's environment)[/dim]")
            if unknown:
                part += f" · [yellow]? {escape(', '.join(unknown))}[/yellow]"
            lines.append(f"{head} — {part}")
        if len(v.running) > 1:
            lines.append("[dim]The running column shows the first container.[/dim]")
        return "\n".join(lines)

    def _current_knob(self) -> str:
        v = self._view
        if v is None or not v.available or not v.knobs:
            return ""
        try:
            i = int(self.query_one("#ls-table", DataTable).cursor_row or 0)
        except Exception:
            i = 0
        return v.knobs[max(0, min(i, len(v.knobs) - 1))].knob

    def _current_row(self):
        v = self._view
        name = self._current_knob()
        return v.knob(name) if (v is not None and name) else None

    def _render_detail(self) -> None:
        from rich.markup import escape

        det = self.query_one("#ls-detail", Static)
        row = self._current_row()
        if row is None:
            det.update("")
            return
        lines = [f"[b]{escape(row.knob)}[/b] — {escape(row.description)}"]
        src = row.source + (f": {row.detail}" if row.detail else "")
        over = "; ".join(f"{s}={val}" for s, val in row.overrides)
        lines.append(f"  next launch  {escape(row.value)}  [dim]({escape(src)}"
                     + (f"; overrides {escape(over)}" if over else "") + ")[/dim]")
        lines.append(f"  allowed      {escape(row.allowed or 'not validated (no single catalogued domain)')}")
        lines.append(f"  unset        {escape(row.unset_means)}")
        saved = (f"{escape(row.saved)}  [dim](⏎ change · x remove)[/dim]" if row.saved is not None
                 else "[dim]nothing — ⏎ to set a value for this slug[/dim]")
        lines.append(f"  this slug    {saved}")
        running = self._first_running()
        r = running.knobs.get(row.knob) if (running is not None and not running.error) else None
        if r is not None:
            if r.status == "same":
                lines.append(f"  running      [green]= started with {escape(r.shown)}[/green]")
            elif r.status == "differs":
                lines.append(f"  running      [bold yellow]≠ {escape(r.why)}[/bold yellow]")
            else:
                lines.append(f"  running      [dim]{escape(r.why)}[/dim]")
        if row.source == "shell":
            lines.append(f"  [yellow]⚠ your shell exports {escape(row.knob)}, which wins over saved values "
                         "for launches from this c3 — a value saved here applies once it is unset there.[/yellow]")
        for e in row.errors:
            lines.append(f"  [red]✗ {escape(e)}[/red]")
        det.update("\n".join(lines))

    def _render_notes(self) -> None:
        from rich.markup import escape

        notes = self.query_one("#ls-notes", Static)
        v = self._view
        lines: list[str] = []
        if self._status:
            lines.append(self._status)
        if v is None:
            notes.update("\n".join(lines))
            return
        if not v.available:
            lines.append(f"[red]Launch settings unavailable:[/red] {escape(v.reason)}")
            notes.update("\n".join(lines))
            return
        if not v.knobs:
            lines.append(
                "This slug's compose reads none of the catalogued launch settings "
                f"([dim]{escape(', '.join(v.catalogued))}[/dim]) — there is nothing to set for it."
            )
        refused = [e for k in v.knobs for e in k.errors]
        other = v.general_errors
        if refused or other:
            lines.append("[red]✗ The next launch would be REFUSED (before the running slug is taken down):[/red]")
            for e in list(dict.fromkeys(refused)) + other:
                lines.append(f"  [red]- {escape(e)}[/red]")
        if v.unread:
            lines.append("Saved but not read by this slug (no effect here):")
            for u in v.unread:
                lines.append(f"  {escape(u.get('knob', ''))}={escape(u.get('value', ''))}  "
                             f"[dim]({escape(u.get('source', ''))})[/dim]")
        for w in v.warnings:
            lines.append(f"[yellow]⚠ {escape(w)}[/yellow]")
        notes.update("\n".join(lines))
        self.query_one("#ls-hints", Static).update(
            f"[dim]Precedence: {escape(' > '.join(v.order))}\n"
            "⏎ saves a value for THIS slug (slugs.json). The value for every slug: "
            "bash scripts/settings.sh set KEY=VALUE[/dim]" if v.order else "")

    # ── events / actions ────────────────────────────────────────────────────

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "ls-table":
            self._render_detail()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "ls-table":
            return
        event.stop()
        row = self._current_row()
        if row is None:
            return
        self._editing = row.knob
        inp = self.query_one("#ls-input", Input)
        inp.placeholder = f"{row.knob} for {self._slug} — allowed: {row.allowed or 'any'}"
        inp.value = row.saved or ""
        inp.display = True
        inp.focus()
        self.show_status(f"[dim]New value for {row.knob} on this slug — ⏎ save · esc cancel[/dim]")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "ls-input" or not self._editing:
            return
        event.stop()
        knob = self._editing
        val = event.value
        if val == "":
            self.show_status(f"[yellow]Empty value — to go back to the lower layers, press x on "
                             f"{knob} to remove this slug's value.[/yellow]")
            return
        self._end_edit()
        self.app.save_launch_setting(self, self._slug, {knob: val})  # type: ignore[attr-defined]

    def _end_edit(self) -> None:
        self._editing = ""
        inp = self.query_one("#ls-input", Input)
        inp.value = ""
        inp.display = False
        self.query_one("#ls-table", DataTable).focus()

    def action_remove(self) -> None:
        if self._editing:
            return
        row = self._current_row()
        if row is None:
            return
        if row.saved is None:
            self.show_status(f"[dim]Nothing is saved for {row.knob} on this slug — its value comes "
                             f"from {row.source}.[/dim]")
            return
        self.app.remove_launch_setting(self, self._slug, [row.knob])  # type: ignore[attr-defined]

    def action_reload(self) -> None:
        if self._editing:
            return
        self.app.load_launch_settings(self, self._slug)  # type: ignore[attr-defined]

    def action_cancel(self) -> None:
        # esc leaves an edit first, then closes the form.
        if self._editing:
            self._end_edit()
            self.show_status("")
            return
        self.dismiss(None)


class SteeringScreen(ModalScreen):
    """[V] the steering vectors for ONE slug (QEngine).

    Which vectors fit, which are on disk, which one the slug's next launch uses, and
    what the running server has loaded. ⏎ / a / o save STEERING for the slug, exactly as
    ``switch.sh --set`` does (it applies from the next launch); d / x download and
    remove files, as ``steering.sh`` does. The screen only asks: the app runs the
    tools and hands the fresh view back, with a refusal in the tool's words.
    """

    DEFAULT_CSS = """
    SteeringScreen {
        align: center middle;
    }
    SteeringScreen > Vertical {
        width: 108;
        max-width: 100%;
        height: auto;
        max-height: 100%;
        border: thick $accent;
        background: $surface;
        padding: 0 1;
    }
    SteeringScreen .st-title {
        text-style: bold;
        color: $accent;
    }
    SteeringScreen #st-table {
        height: auto;
        max-height: 10;
        margin-top: 1;
    }
    SteeringScreen #st-scroll {
        height: auto;
        max-height: 14;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True),
        Binding("enter", "use", "Use", show=True, priority=True),
        Binding("a", "use_when_asked", "Only when asked", show=True),
        Binding("o", "off", "Off", show=True),
        Binding("d", "download", "Download", show=True),
        Binding("x", "remove", "Remove", show=True),
        Binding("r", "reload", "Reload", show=True),
    ]

    def __init__(self, slug: str, **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        self._view = None                 # steering_store.SteeringView
        self._status: str = ""            # the last action's result, in markup

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(f"Steering · {self._slug}", classes="st-title")
            yield Static("Loading…", id="st-now")
            table: DataTable = DataTable(id="st-table", zebra_stripes=True)
            table.cursor_type = "row"
            yield table
            with VerticalScroll(id="st-scroll"):
                yield Static("", id="st-status")
                yield Static("", id="st-detail")
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#st-table", DataTable).add_columns(
            "vector", "size", "on disk", "next launch", "running now")
        self.app.load_steering(self, self._slug, running=True)  # type: ignore[attr-defined]

    # ── data in ─────────────────────────────────────────────────────────────

    def set_steering(self, view, status: str = "") -> None:
        from . import steering_store as _st

        keep = self._row()
        self._view = view
        if status:
            self._status = status
        table = self.query_one("#st-table", DataTable)
        table.clear()
        chosen, _ = _st.split(view.value)
        default, loaded = view.running or (None, [])
        for r in view.rows:
            table.add_row(
                Text(r.name) if not r.problem else Text(f"{r.name} ✗", style="red"),
                Text(r.size or "—"),
                Text(r.disk),
                Text(_st.value_words(view.value), style="green") if r.name == chosen else Text("—", style="dim"),
                Text("ON", style="green") if r.name == default
                else Text("only when asked") if r.name in loaded else Text("—", style="dim"),
                key=r.name,
            )
        want = keep.name if keep is not None else chosen
        for i, r in enumerate(view.rows):
            if r.name == want:
                table.move_cursor(row=i)
        self._render_text()
        table.focus()
        self.refresh_bindings()

    def show_status(self, status: str) -> None:
        self._status = status
        self._render_text()

    # ── pieces ──────────────────────────────────────────────────────────────

    def _row(self):
        v = self._view
        if v is None or not v.rows:
            return None
        try:
            i = int(self.query_one("#st-table", DataTable).cursor_row or 0)
        except Exception:
            i = 0
        return v.rows[max(0, min(i, len(v.rows) - 1))]

    def _now_text(self) -> str:
        from . import steering_store as _st

        v = self._view
        if v is None:
            return "Loading…"
        if not v.supported:
            return f"This slug can't be steered: {_markup_escape(v.reason)}."
        name, asked = _st.split(v.value)
        where = _st.source_words(v.source)
        line = f"[b]Next launch:[/b] {_st.value_words(v.value)}" + (
            f" with {_markup_escape(name)}" if name else "") + (f" [dim]({where})[/dim]" if where else "")
        if v.running is None:
            line += "\n[b]Running now:[/b] [dim]this slug isn't running[/dim]"
        else:
            default, loaded = v.running
            line += "\n[b]Running now:[/b] " + (
                f"ON with {_markup_escape(default)}" if default
                else f"only when asked ({_markup_escape(', '.join(loaded))})" if loaded else "off")
        if asked:
            line += ("\n[dim]Only when asked: the gateway adds a second model name ending in -steered; "
                     "the plain name stays unsteered.[/dim]")
        return line + "\n[dim]A change applies from the next launch of this slug, from c3 or switch.sh.[/dim]"

    def _render_text(self) -> None:
        self.query_one("#st-now", Static).update(self._now_text())
        v = self._view
        lines = [self._status] if self._status else []
        if v is not None:
            lines += [f"[red]✗ The next launch would be refused: {_markup_escape(e)}[/red]" for e in v.errors]
        self.query_one("#st-status", Static).update("\n".join(lines))
        r = self._row()
        det: list[str] = []
        if r is not None:
            det.append(f"[b]{_markup_escape(r.name)}[/b]"
                       + (f" — {_markup_escape(r.effect)}" if r.effect else "")
                       + (f"  [dim]({_markup_escape(r.detail)})[/dim]" if r.detail else ""))
            if r.warning:
                det.append(f"  [yellow]{_markup_escape(r.warning)}[/yellow]")
            if r.problem:
                det.append(f"  [red]✗ can't be used: {_markup_escape(r.problem)}[/red]")
            if r.source:
                det.append(f"  [dim]from huggingface.co/{_markup_escape(r.source)}, licence {_markup_escape(r.license)}[/dim]")
        if v is not None and v.supported:
            det.append(f"  [dim]folder {_markup_escape(v.folder)} · your own vectors go there too "
                       "(docs/engines/QENGINE.md)[/dim]")
        self.query_one("#st-detail", Static).update("\n".join(det))

    # ── events / actions ────────────────────────────────────────────────────

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "st-table":
            self._render_text()
            self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        r = self._row()
        if action in ("use", "use_when_asked"):
            return r is not None and not r.problem
        if action == "off":
            return self._view is not None and self._view.supported
        if action == "download":
            return r is not None and r.missing
        if action == "remove":
            return r is not None and r.state in ("ready", "stale")
        return True

    def action_use(self) -> None:
        r = self._row()
        if r is not None:
            self.app.save_steering(self, self._slug, r.name,  # type: ignore[attr-defined]
                                   fetch=r.missing, running=True)

    def action_use_when_asked(self) -> None:
        """Loaded, but only requests to the gateway's -steered name (or ones that name
        the vector themselves) use it."""
        from . import steering_store as _st

        r = self._row()
        if r is not None:
            self.app.save_steering(self, self._slug, _st.on_request(r.name),  # type: ignore[attr-defined]
                                   fetch=r.missing, running=True)

    def action_off(self) -> None:
        self.app.save_steering(self, self._slug, "off", running=True)  # type: ignore[attr-defined]

    def action_download(self) -> None:
        r = self._row()
        if r is not None:
            self.show_status(f"[dim]Downloading {_markup_escape(r.name)} ({r.size})…[/dim]")
            self.app.fetch_steering(r.name, slug=self._slug, screen=self)  # type: ignore[attr-defined]

    def action_remove(self) -> None:
        r = self._row()
        if r is not None:
            self.app.remove_steering(self, self._slug, r.name)  # type: ignore[attr-defined]

    def action_reload(self) -> None:
        self._status = ""
        self.app.load_steering(self, self._slug, running=True)  # type: ignore[attr-defined]

    def action_cancel(self) -> None:
        self.dismiss(None)


class LocalLayerScreen(ModalScreen):
    """[L] Manage the LOCAL layer (#1153) — list, rename, edit, remove.

    ⑤ Promote owned the WRITE half and nothing owned the rest: the layer was
    write-only from the UI, so changing an entry meant hand-editing
    registry.local.json — the exact friction the layer exists to remove.

    Reads ``local_entries()``, NOT ``get_registry()``. The lookup view lets core
    win a collision, so a SHADOWED row is absent from it by design — and that is
    precisely the row a user needs to act on (registered, but unreachable by slug
    until renamed). A management view that hides it would omit the one entry that
    cannot be fixed any other way.

    Per the modal rule this screen never mutates: it hands an intent back to the
    caller, which routes it through ConfirmActionScreen like every other repo
    write. The executor is scripts/catalog.sh, so the UI inherits the CLI's
    refusals rather than re-implementing them — a curated slug is unreachable
    from here for the same reason it is from the shell.
    """

    BINDINGS = [
        Binding("r", "remove", "Remove", show=True),
        Binding("n", "rename", "Rename", show=True),
        Binding("e", "edit", "Edit field", show=True),
        Binding("escape", "cancel", "Close", show=True),
    ]

    def __init__(self, entries: list, *, on_amend=None, **kwargs):
        super().__init__(**kwargs)
        self._entries = list(entries or [])
        self._on_amend = on_amend
        self._pending = ""          # "" | "rename" | "edit"

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Local layer — models you registered", classes="settings-title")
            table: DataTable = DataTable(id="local-table")
            table.cursor_type = "row"
            yield table
            inp = Input(placeholder="", id="local-input")
            inp.display = False          # revealed only for rename / edit
            yield inp
            yield Label("", id="local-hint")
            yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#local-table", DataTable)
        table.add_columns("slug", "engine", "port", "max_ctx", "status", "")
        self._refill()
        self._set_hint()

    def _refill(self) -> None:
        table = self.query_one("#local-table", DataTable)
        table.clear()
        for e in self._entries:
            # A shadowed row is registered but unreachable by slug: say so here,
            # because nothing else in the UI can.
            flag = "[yellow]shadowed[/yellow]" if e.get("shadowed") else ""
            table.add_row(
                str(e.get("slug") or ""),
                str(e.get("engine") or ""),
                str(e.get("port") or ""),
                str(e.get("max_ctx") or ""),
                str(e.get("status") or ""),
                flag,
                key=str(e.get("slug") or ""),
            )

    def _set_hint(self, msg: str = "") -> None:
        if msg:
            text = msg
        elif not self._entries:
            text = ("[dim]nothing registered yet — ⑤ Promote writes here, or "
                    "`catalog.sh register --compose <path>`[/dim]")
        else:
            text = ("[dim]r remove · n rename · e edit field · esc close   "
                    "(every action is confirm-gated; core is never touched)[/dim]")
        try:
            self.query_one("#local-hint", Label).update(text)
        except Exception:
            pass

    def _selected(self):
        if not self._entries:
            return None
        try:
            i = int(self.query_one("#local-table", DataTable).cursor_row or 0)
        except Exception:
            i = 0
        return self._entries[max(0, min(i, len(self._entries) - 1))]

    def _prompt(self, kind: str, placeholder: str) -> None:
        row = self._selected()
        if row is None:
            return
        self._pending = kind
        inp = self.query_one("#local-input", Input)
        inp.placeholder = placeholder
        inp.value = ""
        inp.display = True
        inp.focus()
        self._set_hint(f"[dim]{kind} {row['slug']} — ⏎ to confirm, esc to cancel[/dim]")

    def action_remove(self) -> None:
        row = self._selected()
        if row is not None:
            self._emit("remove", row["slug"])

    def action_rename(self) -> None:
        self._prompt("rename", "new <engine>/<name>")

    def action_edit(self) -> None:
        self._prompt("edit", "KEY=VALUE  (workload, max_ctx, default_port, …)")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        row = self._selected()
        val = (event.value or "").strip()
        if row is None or not val:
            return
        if self._pending == "rename":
            self._emit("rename", row["slug"], to=val)
        elif self._pending == "edit":
            self._emit("update", row["slug"], sets=[val])

    def _emit(self, kind: str, slug: str, **kw) -> None:
        """Hand the intent back; the caller confirms and runs it (modal rule)."""
        self.app.pop_screen()
        if self._on_amend is not None:
            self._on_amend(kind, slug, kw)

    def action_cancel(self) -> None:
        # esc backs out of a prompt first, then closes the screen — otherwise a
        # mistyped rename would need the whole screen reopened.
        if self._pending:
            self._pending = ""
            inp = self.query_one("#local-input", Input)
            inp.value = ""
            inp.display = False
            self.query_one("#local-table", DataTable).focus()
            self._set_hint()
            return
        self.dismiss(None)


class CatalogColumnsScreen(ModalScreen):
    """[|] Catalog columns picker (#724) — show/hide + reorder the catalog
    table's columns.  Per the modal rule, this screen never touches the pane:
    it ``dismiss``es ``{"order": [...], "hidden": [...]}`` (or ``None`` on
    cancel) and the caller applies + persists via ``CatalogPane.set_columns``."""

    DEFAULT_CSS = """
    CatalogColumnsScreen {
        align: center middle;
    }
    CatalogColumnsScreen > Vertical {
        width: 56;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    CatalogColumnsScreen .settings-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    CatalogColumnsScreen #columns-table {
        height: auto;
        max-height: 18;
    }
    """

    BINDINGS = [
        Binding("space", "toggle", "Show/Hide", show=True),
        Binding("shift+up", "move_up", "Move ↑", show=True),
        Binding("shift+down", "move_down", "Move ↓", show=True),
        Binding("r", "reset", "Reset", show=True),
        Binding("enter", "apply", "Apply", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self, order: list[str], hidden: set[str], **kwargs):
        super().__init__(**kwargs)
        # sanitize on the way IN so the picker always shows a coherent set
        self._order, self._hidden = _sanitize_catalog_columns(
            {"order": list(order or []), "hidden": list(hidden or [])}
        )

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Catalog columns", classes="settings-title")
            table: DataTable = DataTable(id="columns-table")
            table.cursor_type = "row"
            yield table
            yield Label(
                "[dim]space show/hide · shift+↑/↓ move · r reset · ⏎ apply · "
                "esc cancel · slug is pinned[/dim]"
            )
            yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#columns-table", DataTable)
        table.add_columns("shown", "column")
        self._refill(cursor=0)

    def _refill(self, cursor: int) -> None:
        table = self.query_one("#columns-table", DataTable)
        table.clear()
        for k in self._order:
            shown = "✓" if k not in self._hidden else "·"
            pin = "  (pinned)" if k in _CATALOG_PINNED else ""
            table.add_row(shown, f"{_CATALOG_HEADERS[k]}{pin}", key=k)
        try:
            table.move_cursor(row=max(0, min(cursor, len(self._order) - 1)))
        except Exception:
            pass

    def _cursor(self) -> int:
        try:
            return int(self.query_one("#columns-table", DataTable).cursor_row or 0)
        except Exception:
            return 0

    def action_toggle(self) -> None:
        i = self._cursor()
        if not (0 <= i < len(self._order)):
            return
        k = self._order[i]
        if k in _CATALOG_PINNED:
            self.app.bell()
            return
        if k in self._hidden:
            self._hidden.discard(k)
        else:
            self._hidden.add(k)
        self._refill(cursor=i)

    def _move(self, delta: int) -> None:
        i = self._cursor()
        j = i + delta
        if not (0 <= i < len(self._order) and 0 <= j < len(self._order)):
            return
        self._order[i], self._order[j] = self._order[j], self._order[i]
        self._refill(cursor=j)

    def action_move_up(self) -> None:
        self._move(-1)

    def action_move_down(self) -> None:
        self._move(1)

    def action_reset(self) -> None:
        self._order = [k for k, _ in _CATALOG_COLUMNS]
        self._hidden = set()
        self._refill(cursor=0)

    def action_apply(self) -> None:
        self.dismiss({"order": list(self._order), "hidden": sorted(self._hidden)})

    def action_cancel(self) -> None:
        self.dismiss(None)


class PodCreateScreen(ModalScreen):
    """C2 (#610 Phase C): compose a new pod (a model on a GPU set + port).
    Collects name · slug · GPU set, then ``dismiss``es the params — the app
    routes them through pod.sh create (which runs the D1 fit-vs-set +
    validate_estate gates and refuses a bad set), matching the codebase rule
    that a modal never touches the rig itself. dismiss: ``{"name","slug",
    "gpus"}`` or ``None`` on cancel."""

    DEFAULT_CSS = """
    PodCreateScreen {
        align: center middle;
    }
    PodCreateScreen > Vertical {
        width: 84;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    PodCreateScreen .cc-title { text-style: bold; color: $accent; margin-bottom: 1; }
    PodCreateScreen .cc-field { margin-top: 1; }
    PodCreateScreen Input { margin-bottom: 1; }
    """

    BINDINGS = [
        Binding("ctrl+s", "save", "Create", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self, free_gpus: list[int], slugs: list[str], *, title: str = "New pod",
                 name: str = "", slug: str = "", cards: Optional[list[int]] = None,
                 port: Optional[int] = None, boot: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._free_gpus = free_gpus or []
        self._slugs = slugs or []
        # #1939 §4: the Catalog's "Add as pod" opens this pre-filled (its name, the
        # slug, the cards and a free port) and with boot=True: the app then creates
        # AND boots the pod (pod.sh create … --up) instead of only creating it.
        self._title = title
        self._name = name
        self._slug = slug
        self._cards = list(cards) if cards else list(self._free_gpus)
        self._port = port
        self._boot = boot

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self._title, classes="cc-title")
            yield Label("Name", classes="cc-field")
            yield Input(value=self._name, placeholder="e.g. coder", id="cc-name")
            yield Label("Model / slug", classes="cc-field")
            preset = {"value": self._slug} if self._slug in self._slugs else {}
            yield Select(
                [(s, s) for s in self._slugs],
                allow_blank=True, id="cc-slug", **preset,
            )
            free = ",".join(str(g) for g in self._free_gpus)
            yield Label(
                f"GPUs  [dim](comma-separated indices; count must match the slug's TP. "
                f"free now: {free or 'none'})[/dim]",
                classes="cc-field",
            )
            yield Input(value=",".join(str(g) for g in self._cards),
                        placeholder="e.g. 1,2", id="cc-gpus")
            yield Label("Port  [dim](blank: one no pod or running model uses)[/dim]",
                        classes="cc-field")
            yield Input(value=str(self._port) if self._port else "",
                        placeholder="e.g. 8114", id="cc-port")
            if self._boot:
                hint = ("[dim]Ctrl+S add · Esc cancel · the pod is created and booted next "
                        "to what's running, after a confirm checked on these GPUs only[/dim]")
            else:
                hint = ("[dim]Ctrl+S create · Esc cancel · the create is fit-checked against the "
                        "selected GPUs and confirmed before it writes[/dim]")
            yield Label(hint, classes="cc-field")
            yield Footer()

    def action_save(self) -> None:
        name = self.query_one("#cc-name", Input).value.strip()
        slug_val = self.query_one("#cc-slug", Select).value
        slug = "" if slug_val is Select.BLANK else str(slug_val).strip()
        gpus = self.query_one("#cc-gpus", Input).value.strip()
        port = self.query_one("#cc-port", Input).value.strip()
        if not (name and slug and gpus):
            self.app.notify(
                "Name, slug and GPUs are all required.",
                title=self._title, severity="warning", timeout=4,
            )
            return
        if port and not port.isdigit():
            self.app.notify("The port must be a number, or blank.",
                            title=self._title, severity="warning", timeout=4)
            return
        self.dismiss({"name": name, "slug": slug, "gpus": gpus, "port": port,
                      "boot": self._boot})

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelActionScreen(ModalScreen):
    """#1939: ⏎ on a row of Orchestration's models table — one model's card.

    Says what the model is (pod or not, slug, cards, port, state, the id it
    serves) and offers only the verbs that apply to it, as footer keys:
      - ``u`` Up (a pod that is down or crashed — ``pod.sh up``);
      - ``k`` Down (a pod, ``pod.sh down``) / Stop (anything else, docker stop);
      - ``b`` Restart (an up model);
      - ``l`` Logs (an up or crashed model);
      - ``x`` Remove from the estate file (a pod that is down);
      - ``t`` Make it the target (an up model that isn't the target yet).
    Like every modal here it never touches the rig: it ``dismiss``es the chosen
    verb and the app routes it through the confirm gate. dismiss: one of
    ``"up" "down" "restart" "logs" "rm" "target"``, or None."""

    DEFAULT_CSS = """
    ModelActionScreen {
        align: center middle;
    }
    ModelActionScreen > Vertical {
        width: 84;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    ModelActionScreen .ma-title { text-style: bold; color: $accent; margin-bottom: 1; }
    """

    BINDINGS = [
        Binding("u", "pick('up')", "Up", show=True, priority=True),
        Binding("k", "pick('down')", "Down", show=True, priority=True),
        Binding("b", "pick('restart')", "Restart", show=True, priority=True),
        Binding("l", "pick('logs')", "Logs", show=True, priority=True),
        Binding("x", "pick('rm')", "Remove", show=True, priority=True),
        Binding("t", "pick('target')", "Make target", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self, row: ModelRow, *, is_target: bool = False, others: int = 0, **kwargs):
        super().__init__(**kwargs)
        self._row = row
        self._is_target = is_target
        self._others = others        # how many OTHER models are up

    def verbs(self) -> list[str]:
        """The verbs that apply to this model, in footer order."""
        r = self._row
        out: list[str] = []
        if r.is_pod and r.state in ("down", "crashed"):
            out.append("up")
        if r.is_up:
            out += ["down", "restart"]
        if r.is_up or r.state == "crashed":
            out.append("logs")
        if r.is_pod and r.state in ("down", "crashed"):
            out.append("rm")
        if r.is_up and not self._is_target:
            out.append("target")
        return out

    def compose(self) -> ComposeResult:
        r = self._row
        kind = "pod" if r.is_pod else "not a pod (started with switch.sh, the Catalog or by hand)"
        lines = [
            f"  [bold]Kind[/bold]     {kind}",
            f"  [bold]Slug[/bold]     {r.slug or '—'}",
            f"  [bold]GPUs[/bold]     {r.cards_label or 'not known yet'}",
            f"  [bold]Endpoint[/bold] {r.url or '—'}",
            f"  [bold]State[/bold]    {OperateOrchPane._MODEL_STATE_CELL.get(r.state, r.state)}",
        ]
        if r.model:
            lines.append(f"  [bold]Serves[/bold]   {r.model}")
        if r.is_pod and r.placement == "mismatch":
            lines.append("  [red]⚠ placement mismatch: not on the cards the estate file gives it[/red]")
        if self._is_target:
            lines.append("")
            lines.append("  [cyan]▸ the target[/cyan] — Stop/Restart on Orchestration, Doctor, "
                         "the Run ladder and Evaluate act on it.")
        elif r.is_up and self._others:
            lines.append("")
            lines.append("  [dim]t makes it the target: Stop/Restart on Orchestration, Doctor, "
                         "the Run ladder and Evaluate then act on it.[/dim]")
        lines.append("")
        lines.append("  [dim]Each write opens a confirm that names what stops and what stays up.[/dim]")
        if r.is_pod:
            down_label = "Down"
        else:
            down_label = "Stop"
        with Vertical():
            yield Label(f"{r.name}", classes="ma-title")
            yield Static("\n".join(lines))
            yield Footer()
        self._set_binding_label("down", down_label)

    def _set_binding_label(self, action_arg: str, label: str) -> None:
        for bindings in self._bindings.key_to_bindings.values():
            for i, b in enumerate(bindings):
                if b.action == f"pick('{action_arg}')" and b.description != label:
                    bindings[i] = dataclasses.replace(b, description=label)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "pick":
            return bool(parameters) and parameters[0] in self.verbs()
        return True

    def action_pick(self, verb: str) -> None:
        if verb in self.verbs():
            self.dismiss(verb)

    def action_cancel(self) -> None:
        self.dismiss(None)


class PowerCapMenuScreen(ModalScreen):
    """[c] power-cap menu (Orchestration): apply the default 230W cap · clear the
    cap (uncap to hardware default) · set a custom wattage.  The choice is returned
    via ``dismiss`` and routed through the standard confirm gate by the app — this
    modal never touches the rig itself.  dismiss value: ``("on"|"off", None)`` or
    ``("custom", <watts:int>)``; ``None`` on cancel."""

    DEFAULT_CSS = """
    PowerCapMenuScreen {
        align: center middle;
    }
    PowerCapMenuScreen > Vertical {
        width: 80;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    PowerCapMenuScreen .pc-title {
        text-style: bold;
        color: $accent;
    }
    PowerCapMenuScreen .pc-row { margin-top: 1; }
    PowerCapMenuScreen Input { margin-top: 1; }
    """

    # Don't auto-focus the wattage Input — otherwise it would swallow the d/u/m
    # shortcut keys.  Nothing is focused on open, so d/u/m reach the screen
    # bindings; [m] (or clicking) focuses the Input for custom-wattage entry.
    AUTO_FOCUS = None

    BINDINGS = [
        # priority so the menu keys fire on the screen even when nothing is
        # focused; check_action below frees d/u/m to be typed once the Input is.
        Binding("d", "apply_default", "Default 230W", show=True, priority=True),
        Binding("u", "clear_cap", "Clear", show=True, priority=True),
        Binding("m", "focus_custom", "Custom", show=True, priority=True),
        Binding("enter", "apply_custom", "Apply custom", show=True, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self, status_summary: str = "", **kwargs):
        super().__init__(**kwargs)
        self._status_summary = status_summary or ""

    def on_mount(self) -> None:
        # A focused Input swallows printable keys (d/u/m) before any binding sees
        # them, so blur it on open — the menu shortcuts then reach the screen, and
        # [m] focuses the Input when the user actually wants a custom wattage.
        self.call_after_refresh(self.set_focus, None)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Power cap", classes="pc-title")
            yield Static(f"  [dim]{self._status_summary}[/dim]", classes="pc-row")
            yield Label(
                "  [cyan]d[/cyan] apply default cap (230W)    "
                "[cyan]u[/cyan] clear cap (uncap to hw default)",
                classes="pc-row",
            )
            yield Label("  [cyan]m[/cyan] custom — focus the field, type a wattage, then [cyan]Enter[/cyan]:",
                        classes="pc-row")
            yield Input(placeholder="watts, e.g. 280", id="pc-watts")
            yield Label(
                "  [dim]each choice is confirmed before it touches the rig · Esc cancel[/dim]",
                classes="pc-row",
            )
            yield Footer()

    def action_apply_default(self) -> None:
        self.dismiss(("on", None))

    def action_clear_cap(self) -> None:
        self.dismiss(("off", None))

    def action_focus_custom(self) -> None:
        try:
            self.query_one("#pc-watts", Input).focus()
        except Exception:
            pass

    def action_apply_custom(self) -> None:
        raw = self.query_one("#pc-watts", Input).value.strip()
        if raw.isdigit() and int(raw) > 0:
            self.dismiss(("custom", int(raw)))
        else:
            self.app.notify("Enter a positive integer wattage (e.g. 280).",
                            title="Power cap", severity="warning", timeout=4)

    def action_cancel(self) -> None:
        self.dismiss(None)


# ── Phase 5 · Promote-to-catalog scaffold preview modal (design §3.5b) ────────────


class StudioSetupScreen(ModalScreen):
    """ai-studio first-install setup — lists the MISSING studio models (grouped by
    modality, with sizes + total) and offers [d] "download all missing", launched
    DETACHED with polled progress (close it and the download keeps going).  Models
    only; if the comfyui-local IMAGE isn't built it also points at setup-*.sh (which
    builds it).  Reached from ⏎ on the ai-studio scene when it isn't set up."""

    BINDINGS = [
        Binding("d", "download", "Download all missing", show=True, priority=True),
        Binding("escape", "dismiss", "Close", show=True),
    ]

    DEFAULT_CSS = """
    StudioSetupScreen { align: center middle; }
    StudioSetupScreen #studio-setup-card {
        width: 86; max-width: 90%; height: auto; max-height: 80%;
        border: round $primary; background: $surface; padding: 1 2;
    }
    StudioSetupScreen #studio-setup-title { text-style: bold; color: $accent; margin-bottom: 1; }
    StudioSetupScreen #studio-setup-progress { margin-top: 1; }
    StudioSetupScreen #studio-setup-foot { margin-top: 1; color: $text-muted; }
    """

    _MOD_ORDER = ("director", "image", "video", "audio")
    _MOD_LABEL = {"director": "Director", "image": "🖼️ Image", "video": "🎬 Video", "audio": "🔊 Audio"}

    def __init__(self, missing, image_built: bool, data) -> None:
        super().__init__()
        self._missing = list(missing)
        self._image_built = image_built
        self._data = data
        self._downloading = False
        self._poll = None

    def compose(self) -> ComposeResult:
        total = sum(m.size_gb for m in self._missing)
        with Container(id="studio-setup-card"):
            yield Label(
                f"AI-Studio setup — {len(self._missing)} model(s) missing (~{total:.0f} GB)",
                id="studio-setup-title",
            )
            yield Static(self._body_text(), id="studio-setup-body")
            yield Static("", id="studio-setup-progress")
            yield Label(
                "[cyan]d[/cyan] download all missing   ·   [cyan]escape[/cyan] close",
                id="studio-setup-foot",
            )

    def _body_text(self) -> str:
        lines: list[str] = []
        if not self._image_built:
            lines.append(
                "[yellow]⚠ ComfyUI image not built — run [b]bash scripts/setup-image-studio.sh[/b] "
                "(builds it, then downloads).[/yellow]\n"
            )
        if not self._missing:
            lines.append("[green]✓ all ai-studio models present.[/green]")
            return "\n".join(lines)
        for mod in self._MOD_ORDER:
            ms = [m for m in self._missing if m.modality == mod]
            if not ms:
                continue
            sub = sum(m.size_gb for m in ms)
            lines.append(f"[b]{self._MOD_LABEL.get(mod, mod)}[/b]  [dim](~{sub:.0f} GB)[/dim]")
            for m in ms:
                lines.append(f"   ○ {m.label}  [dim](~{m.size_gb:.1f} GB)[/dim]")
        return "\n".join(lines)

    def action_download(self) -> None:
        if self._downloading or not self._missing:
            return
        self._downloading = True
        self.app.run_studio_download_worker()
        self.query_one("#studio-setup-progress", Static).update(
            "[yellow]⏳ downloading… (runs in the background — you can close this)[/yellow]"
        )
        self._poll = self.set_interval(2.0, self._refresh)

    def _refresh(self) -> None:
        try:
            self._missing = self._data.studio_missing_models()
            pct = self._data.studio_models_progress()
        except Exception:
            return
        prog = self.query_one("#studio-setup-progress", Static)
        if not self._missing:
            prog.update("[green]✓ all ai-studio models present — ready to launch ai-studio.[/green]")
            if self._poll is not None:
                self._poll.stop()
                self._poll = None
        else:
            prog.update(
                f"[yellow]⏳ downloading… {pct}%  ({len(self._missing)} model(s) remaining)[/yellow]"
            )
        try:
            self.query_one("#studio-setup-body", Static).update(self._body_text())
        except Exception:
            pass

    def action_dismiss(self) -> None:
        if self._poll is not None:
            self._poll.stop()
            self._poll = None
        self.dismiss()



# ── First-run guide (fresh-rig onboarding overlay) ───────────────────────────────


class FirstRunScreen(ModalScreen):
    """One-time first-run welcome for a FRESH rig (no weights on disk, no local
    measurements): a dismissable 3-step guide — ① pick a model (the SAME
    hw-aware profile-template options the ① Bring setup picker derives, top 3
    functional fits for the detected GPUs) → ② Download → ③ Launch.

    THIN BY DESIGN: every step routes to an EXISTING app action — [d] →
    ``CockpitApp.start_download`` (the same disk-checked streamed setup.sh
    WEIGHT_KEY worker as [D]), [l] → the SAME reconcile-gated ConfirmActionScreen
    ⏎ on a catalog row opens.  Zero new write paths.  [s] "Skip — I know what
    I'm doing" persists ``first_run_seen`` in c3-settings.json so the overlay
    never nags again; plain Esc just closes it for this session."""

    AUTO_FOCUS = None   # nothing focused on open → the priority keys fire

    BINDINGS = [
        Binding("1", "pick_one", "Pick 1", show=False, priority=True),
        Binding("2", "pick_two", "Pick 2", show=False, priority=True),
        Binding("3", "pick_three", "Pick 3", show=False, priority=True),
        Binding("d", "download", "Download weights", show=True, priority=True),
        Binding("l", "launch", "Launch", show=True, priority=True),
        Binding("enter", "launch", "Launch", show=False, priority=True),
        Binding("s", "skip", "Skip — I know what I'm doing", show=True, priority=True),
        Binding("question_mark", "help", "Help", show=True),
        Binding("escape", "dismiss", "Close", show=True),
    ]

    DEFAULT_CSS = """
    FirstRunScreen { align: center middle; }
    FirstRunScreen #first-run-card {
        width: 92; max-width: 90%; height: auto; max-height: 80%;
        border: round $primary; background: $surface; padding: 1 2;
    }
    FirstRunScreen #first-run-title { text-style: bold; color: $accent; margin-bottom: 1; }
    FirstRunScreen #first-run-foot { margin-top: 1; color: $text-muted; }
    """

    def __init__(
        self,
        options: "list[ProfileOption]",
        *,
        recommended: Optional[str] = None,
        gpu_count: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._options = list(options)[:3]
        self._recommended = recommended
        self._gpu_count = gpu_count
        # Pre-select the hw-aware recommendation when it is among the shown fits.
        self._sel = 0
        if recommended:
            for i, o in enumerate(self._options):
                if o.slug == recommended:
                    self._sel = i
                    break

    def compose(self) -> ComposeResult:
        with Container(id="first-run-card"):
            yield Label(
                "Welcome — get a model serving in 3 steps", id="first-run-title"
            )
            yield Static(self._body_text(), id="first-run-body")
            yield Label(self._foot_text(), id="first-run-foot")

    def _body_text(self) -> str:
        gpus = f"{self._gpu_count} GPU" if self._gpu_count else "your"
        plural = "s" if self._gpu_count and self._gpu_count != 1 else ""
        lines: list[str] = [
            f"Fresh rig detected ({gpus} card{plural}, no weights downloaded yet).",
            "",
        ]
        for i, o in enumerate(self._options):
            mark = "[cyan]▶[/cyan]" if i == self._sel else " "
            rec = (
                "  [green]★ best fit for your GPUs[/green]"
                if o.slug == self._recommended else ""
            )
            lines.append(f" {mark} [{i + 1}] {o.label}{rec}")
        lines += [
            "",
            " [cyan]1 · Pick[/cyan]     keys [1-3] choose the model above.",
            " [cyan]2 · Download[/cyan] \\[d] — fetch its weights (resumable; the normal \\[D] action).",
            " [cyan]3 · Launch[/cyan]   \\[l] — the usual reconcile-gated serve confirm.",
        ]
        return "\n".join(lines)

    @staticmethod
    def _foot_text() -> str:
        return (
            "[cyan]1-3[/cyan] pick · [cyan]d[/cyan] download · [cyan]l[/cyan] launch · "
            "[cyan]s[/cyan] skip — I know what I'm doing · [cyan]?[/cyan] help · "
            "[cyan]esc[/cyan] close"
        )

    def _selected_slug(self) -> Optional[str]:
        if not self._options:
            return None
        return self._options[min(self._sel, len(self._options) - 1)].slug

    def _pick(self, idx: int) -> None:
        if 0 <= idx < len(self._options):
            self._sel = idx
            try:
                self.query_one("#first-run-body", Static).update(self._body_text())
            except Exception:
                pass

    def action_pick_one(self) -> None:
        self._pick(0)

    def action_pick_two(self) -> None:
        self._pick(1)

    def action_pick_three(self) -> None:
        self._pick(2)

    def action_download(self) -> None:
        """② Download — route to the EXISTING download action for the pick."""
        slug = self._selected_slug()
        if slug is None:
            return
        self.dismiss()
        self.app.first_run_download(slug)  # type: ignore[attr-defined]

    def action_launch(self) -> None:
        """③ Launch — deep-link the EXISTING reconcile-gated serve confirm."""
        slug = self._selected_slug()
        if slug is None:
            return
        self.dismiss()
        self.app.first_run_launch(slug)  # type: ignore[attr-defined]

    def action_skip(self) -> None:
        """'Skip — I know what I'm doing' — persist the seen-flag so the guide
        NEVER nags again (c3-settings.json, merged — other keys preserved)."""
        from .__main__ import save_first_run_seen

        save_first_run_seen()
        self.dismiss()

    def action_help(self) -> None:
        """[?] pointer — the standard help overlay opens OVER this guide."""
        try:
            self.app.action_help()  # type: ignore[attr-defined]
        except Exception:
            pass


class PromoteScaffoldScreen(_CopyableModal, ModalScreen):
    """Preview the computed catalog-promotion scaffold (SCAFFOLD + GATE, C4-rev).

    Shows the ModelProfile YAML skeleton + the registry entry (a JSON block for
    the default LOCAL layer) COMPUTED from the BYO arch facts + Evidence
    numbers.  The two facts the scaffold cannot know — ``display_name`` and
    ``family`` — are REQUIRED inline edits (the stage buttons stay disabled
    until both are filled with real values).  ``⏎`` stages the GATED write plan
    for the LOCAL layer (the gitignored ``scripts/lib/profiles-local/``
    community layer — no core file is touched); ``C`` is the distinctly-labeled
    WRITE CORE REGISTRY secondary action, which additionally asserts the
    maintainer gate ``C3_ALLOW_CORE_PROMOTE=1``.  Both route through the
    standard confirm gate and NEVER auto-fire."""

    DEFAULT_CSS = """
    PromoteScaffoldScreen {
        align: center middle;
    }
    PromoteScaffoldScreen > Vertical {
        width: 100;
        max-width: 100%;
        height: 84%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    PromoteScaffoldScreen .promote-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    PromoteScaffoldScreen #promote-scroll {
        height: 1fr;
    }
    PromoteScaffoldScreen #promote-edits {
        height: auto;
        margin-top: 1;
    }
    PromoteScaffoldScreen #promote-edits Horizontal {
        height: 3;
    }
    PromoteScaffoldScreen #promote-edits Label {
        width: 16;
        padding-top: 1;
    }
    PromoteScaffoldScreen #promote-edits Input {
        width: 1fr;
    }
    PromoteScaffoldScreen #promote-btn-row {
        height: 3;
        margin-top: 1;
    }
    PromoteScaffoldScreen Button {
        margin-right: 1;
    }
    """

    # FIX 3 — the Enter verb is a DECLARED binding (Help parity; this modal
    # renders no Footer of its own).  ``stage_write`` is gated in check_action
    # on computed + the required edits (mirroring the disabled stage button);
    # priority=True so it wins over the focused button's own enter→press.
    BINDINGS = [
        Binding("enter", "stage_write", "Write LOCAL layer", show=True, priority=True),
        Binding("c", "stage_core", "WRITE CORE REGISTRY", show=True, priority=True),
        # NOTE: deliberately NOT priority=True — unlike enter/c, ``e`` is a
        # printable that MUST reach the display_name/family Inputs while they
        # are focused (a priority binding would hijack typing it).
        Binding("e", "export_pr", "Export PR bundle", show=True),
        Binding("y", "app.copy_context", "Copy YAML", show=True),
        Binding("escape", "dismiss", "Close"),
    ]

    def __init__(self, scaffold: PromoteScaffold, *, on_stage_write=None,
                 on_export_pr=None, **kwargs):
        super().__init__(**kwargs)
        self._scaffold = scaffold
        # on_stage_write(layer, spec) — the app builds the ActionPlan for the
        # chosen layer with the user's inline edits applied.
        self._on_stage_write = on_stage_write
        # on_export_pr(spec) — the community-loop completion: hand the edited
        # spec to the app, which confirm-gates ``export_pr.py`` (the LOCAL →
        # CORE PR-bundle translator).  Only meaningful for layer=="local".
        self._on_export_pr = on_export_pr
        # [Y] copy payload: the raw (markup-free) YAML + registry entry.
        if not getattr(scaffold, "error", ""):
            self._copy_payload = (
                f"# {scaffold.profile_path}\n{scaffold.profile_yaml}\n\n"
                f"# {scaffold.registry_slug}\n{scaffold.registry_entry}\n"
            )

    def compose(self) -> ComposeResult:
        s = self._scaffold
        badge = (
            "[yellow]writes LOCAL layer (gitignored) — core is a separate gated action[/yellow]"
            if s.layer == "local"
            else "[red]MAINTAINER CORE WRITE — double-gated[/red]"
        )
        with Vertical():
            yield Label(
                f"⑤ Promote · {s.model_id or s.repo or '—'}  {badge}",
                classes="promote-title",
            )
            with ScrollableContainer(id="promote-scroll"):
                yield Static(self._body_text(), id="promote-body")
            with Vertical(id="promote-edits"):
                with Horizontal():
                    yield Label("display_name")
                    yield Input(
                        placeholder="REQUIRED — human-readable name",
                        id="promote-display-input",
                    )
                with Horizontal():
                    yield Label("family")
                    yield Input(
                        placeholder="REQUIRED — real family tag (not inferred)",
                        id="promote-family-input",
                    )
                # #1153: the slug and the port were GENERATED and never shown —
                # the user could not choose, could not avoid a collision, and
                # only learned of one when promote.py refused. Pre-fill and let
                # them edit; the taken-slug list sits underneath.
                with Horizontal():
                    yield Label("slug")
                    yield Input(
                        value=str((self._scaffold.spec.get("registry_entry") or {})
                                  .get("slug", "") or ""),
                        placeholder="local/<name>",
                        id="promote-slug-input",
                    )
                with Horizontal():
                    yield Label("port")
                    yield Input(
                        value=str(((self._scaffold.spec.get("registry_entry") or {})
                                   .get("kwargs") or {}).get("default_port", "") or ""),
                        placeholder="202xx for LOCAL models",
                        id="promote-port-input",
                    )
                yield Static(self._taken_slugs_text(), id="promote-taken")
            # The screen's bindings are all show=True, but without a Footer none
            # of them render: e (export PR bundle), y (copy YAML) and c (write
            # core) were reachable and completely undiscoverable.
            yield Footer()
            with Horizontal(id="promote-btn-row"):
                yield Button(
                    "⏎ Write LOCAL layer",
                    id="promote-stage-btn",
                    variant="warning",
                    disabled=not self._can_stage(),
                )
                yield Button(
                    "WRITE CORE REGISTRY",
                    id="promote-core-btn",
                    variant="error",
                    disabled=not self._can_stage(),
                )
                yield Button("Esc Close", id="promote-close-btn")

    def _body_text(self) -> str:
        from rich.markup import escape

        s = self._scaffold
        if s.error:
            return f"[red]cannot scaffold:[/red] {escape(s.error)}"
        lines: list[str] = []
        lines.append(
            "[dim]Design §3.5b — a SCAFFOLD + GATE, not a YAML IDE.  Arch dims are"
        )
        lines.append(
            "[dim]auto-filled from the deriver facts; display_name + family are"
        )
        lines.append(
            "[dim]required edits below.  The write runs diagnose + preflight after.[/dim]"
        )
        lines.append("")
        lines.append(f"  [bold]ModelProfile[/bold]  [cyan]{escape(s.profile_path)}[/cyan]")
        lines.append("")
        for ln in s.profile_yaml.splitlines():
            lines.append("    " + escape(ln))
        lines.append("")
        target = "registry.local.json" if s.layer == "local" else "compose_registry.py"
        lines.append(
            f"  [bold]{escape(target)}[/bold]  entry "
            f"[green]{escape(s.registry_slug)}[/green]"
        )
        lines.append("")
        for ln in s.registry_entry.splitlines():
            lines.append("    " + escape(ln))
        lines.append("")
        lines.append("  [bold]After the write[/bold] (chained, never auto):")
        lines.append("    [yellow]" + escape(" ".join(s.guard_suite_cmd)) + "[/yellow]")
        if s.notes:
            lines.append("")
            lines.append("  [bold]Notes[/bold]")
            for n in s.notes:
                lines.append(f"    • [dim]{escape(n)}[/dim]")
        lines.append("")
        lines.append(
            "  [dim]⏎ Write LOCAL layer · C WRITE CORE REGISTRY "
            "(needs C3_ALLOW_CORE_PROMOTE=1) · E Export as PR bundle "
            "(local only) · Esc Close[/dim]"
        )
        return "\n".join(lines)

    # ── Required inline edits ────────────────────────────────────────────────

    def on_mount(self) -> None:
        """Focus the first REQUIRED field, not the scroll box.

        Both stage buttons stay disabled until display_name and family are
        filled, so landing focus on a scroll container asked the user to Tab
        into the only thing they can usefully do."""
        try:
            self.query_one("#promote-display-input", Input).focus()
        except Exception:
            pass

    def _edited_values(self) -> tuple[str, str]:
        try:
            display = self.query_one("#promote-display-input", Input).value.strip()
            family = self.query_one("#promote-family-input", Input).value.strip()
        except Exception:
            return "", ""
        return display, family

    def _edits_valid(self) -> bool:
        """Both required edits filled with REAL values (no leftover <...>
        placeholder, no empty string) — the scaffold never fabricates."""
        display, family = self._edited_values()
        return bool(display) and "<" not in display and bool(family) and "<" not in family

    def _can_stage(self) -> bool:
        return bool(self._scaffold.computed) and self._edits_valid()

    def _edited_spec(self) -> dict:
        """The executor spec with the inline edits applied (a copy — the
        scaffold's own spec stays the pristine preview source)."""
        import copy

        display, family = self._edited_values()
        spec = copy.deepcopy(self._scaffold.spec or {})
        spec["display_name"] = display
        spec["family"] = family
        # #1153: the slug/port the user actually chose — not the generated ones
        entry = spec.setdefault("registry_entry", {})
        kwargs = entry.setdefault("kwargs", {})
        try:
            slug = self.query_one("#promote-slug-input", Input).value.strip()
            if slug:
                entry["slug"] = slug
            port = self.query_one("#promote-port-input", Input).value.strip()
            if port.isdigit():
                kwargs["default_port"] = int(port)
        except Exception:
            pass
        return spec

    def _taken_slugs_text(self) -> str:
        """Slugs already registered locally — shown so a collision is AVOIDED,
        not discovered when promote.py refuses (#1153)."""
        try:
            from scripts.lib.profiles.compose_registry import load_local_registry

            taken = sorted(load_local_registry() or {})
        except Exception:
            return ""
        if not taken:
            return "[dim]no local models registered yet[/dim]"
        shown = ", ".join(taken[:6]) + ("…" if len(taken) > 6 else "")
        return f"[dim]already taken: {shown}[/dim]"

    def on_input_changed(self, event: Input.Changed) -> None:
        # Enable/disable BOTH stage buttons live as the required edits fill.
        try:
            stage = self.query_one("#promote-stage-btn", Button)
            core = self.query_one("#promote-core-btn", Button)
        except Exception:
            return
        stage.disabled = not self._can_stage()
        core.disabled = not self._can_stage()
        # Enabling the buttons is only HALF the state change: ``check_action``
        # gates ⏎ / C on the same ``_can_stage()``, and the Footer caches that
        # verdict.  Without this the footer keeps showing only "esc Close"
        # after the required edits are filled, so the ⏎ that just became valid
        # is invisible.  Mutating state never repaints the footer on its own —
        # ``refresh_bindings()`` is the other half.
        self.refresh_bindings()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "promote-stage-btn":
            self._stage_write(layer="local")
        elif event.button.id == "promote-core-btn":
            self._stage_write(layer="core")
        elif event.button.id == "promote-close-btn":
            self.action_dismiss()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Gate ⏎ on computed + the required edits (mirrors the disabled stage
        buttons); gate [E] CONTEXTUALLY — an entry is exportable ONLY when it
        targets the LOCAL layer (a core write already IS the PR's content)."""
        if action == "stage_write":
            return self._can_stage()
        if action == "export_pr":
            return (
                getattr(self._scaffold, "layer", "") == "local"
                and bool(self._scaffold.computed)
            )
        return True

    def action_stage_write(self) -> None:
        """⏎ — stage the LOCAL-layer write plan (only reachable when staging is
        possible; check_action gates the binding otherwise)."""
        if self._can_stage():
            self._stage_write(layer="local")

    def _stage_write(self, *, layer: str) -> None:
        """Hand the GATED write plan for the chosen layer back to the app's
        confirm gate.  The core action ASSERTS the maintainer env gate here —
        promote.py re-asserts it independently (defense in depth).  The write
        NEVER auto-fires; both routes go through ConfirmActionScreen."""
        import os

        if not self._can_stage():
            return
        if layer == "core" and os.environ.get("C3_ALLOW_CORE_PROMOTE") != "1":
            self.notify(
                "WRITE CORE REGISTRY is maintainer-gated: set C3_ALLOW_CORE_PROMOTE=1 "
                "in the environment first (or use the default LOCAL layer).",
                title="Promote",
                severity="error",
                timeout=6,
            )
            return
        spec = self._edited_spec()
        # #1156: refuse BEFORE pop_screen, next to the maintainer gate above and
        # for the same reason — promote.py rejects an empty spec.compose.content
        # (exit 3), and that refusal reached only the RunLog, so a doomed write
        # read as "dispatched". Refusing here keeps the user's filled-in
        # display_name/family instead of dropping them with the screen.
        if not ((spec.get("compose") or {}).get("content") or "").strip():
            self.notify(
                "Nothing to register: ⑤ writes the compose that was actually "
                "served — serve the model at ② first, then promote.",
                title="Promote",
                severity="error",
                timeout=7,
            )
            return
        self.app.pop_screen()
        if self._on_stage_write is not None:
            self._on_stage_write(layer, spec)

    def action_stage_core(self) -> None:
        """C — the WRITE CORE REGISTRY secondary action (maintainer-gated; same
        path the #promote-core-btn press takes)."""
        self._stage_write(layer="core")

    def action_dismiss(self) -> None:
        self.app.pop_screen()

    def action_export_pr(self) -> None:
        """E — Export as PR bundle: run scripts/lib/profiles/export_pr.py via
        the app's write-runner seam (confirm-gated there), producing the three
        ready-to-commit CORE artifacts under an output dir.  Context-gated to
        LOCAL-layer scaffolds by check_action; re-asserted here."""
        if (
            getattr(self._scaffold, "layer", "") != "local"
            or not self._scaffold.computed
        ):
            return
        spec = self._edited_spec()
        self.app.pop_screen()
        if self._on_export_pr is not None:
            self._on_export_pr(spec)


class ExportPrBundleScreen(_CopyableModal, ModalScreen):
    """Result of a confirmed ``export_pr.py`` run: the ready-to-commit CORE
    PR bundle location.  [Y] copies the bundle root + artifact paths so the
    contributor can paste them straight into their branch/PR flow."""

    DEFAULT_CSS = """
    ExportPrBundleScreen {
        align: center middle;
    }
    ExportPrBundleScreen > Vertical {
        width: 90;
        max-width: 100%;
        height: auto;
        max-height: 70%;
        border: thick $success;
        background: $surface;
        padding: 1 2;
    }
    ExportPrBundleScreen .export-title {
        text-style: bold;
        color: $success;
        margin-bottom: 1;
    }
    ExportPrBundleScreen #export-body {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
        Binding("Y", "app.copy_context", "Copy paths", show=True),
    ]

    def __init__(self, out_dir: str, *, lines: Optional[list[str]] = None, **kwargs):
        super().__init__(**kwargs)
        self._out_dir = out_dir
        self._lines = list(lines or [])

    def compose(self) -> ComposeResult:
        from rich.markup import escape

        with Vertical():
            yield Label(
                f"PR bundle exported · {escape(self._out_dir)}",
                classes="export-title",
            )
            yield Static(self._body_text(), id="export-body")
            yield Label(
                "[dim]\\[Y] copy bundle paths · Esc Close[/dim]",
            )

    def _body_text(self) -> str:
        from rich.markup import escape

        artifacts = [
            "models/<id>.yml",
            "models/<id>/<engine>/compose/<topology>/<quant>/<serving>.yml",
            "compose_registry.patch  (the _entry kwargs + setup-block notes)",
        ]
        lines = ["  [bold]Ready-to-commit core layout:[/bold]"]
        lines += [f"    [cyan]{self._out_dir}/{escape(a)}[/cyan]" for a in artifacts]
        tail = [ln for ln in self._lines if ln.strip()][-8:]
        if tail:
            lines.append("")
            lines.append("  [bold]export_pr.py output (tail):[/bold]")
            lines += [f"    [dim]{escape(ln)}[/dim]" for ln in tail]
        return "\n".join(lines)

    def on_mount(self) -> None:
        self._copy_payload = (
            f"{self._out_dir}\n"
            f"{self._out_dir}/models/\n"
            f"{self._out_dir}/compose_registry.patch\n"
        )

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Phase 5 · Optimize-for-my-card — the kv-calc brain (design §5.2 seam 1, P4) ─────


class OptimizeScreen(ModalScreen):
    """▸ Optimize-for-my-card — AWAKE: the brain is ``tools/kv-calc.py``.

    On open it runs (via the Runner seam) ``kv-calc --fit <slug> --card <card>
    --json`` for the recommendation at the slug's own config, then one
    ``--solve-max-ctx`` pricing per hardware-legal KV dtype (engine ∩ card
    supported sets).  Renders the recommended max-model-len, projected VRAM ±
    band, and the per-dtype option table; APPLY stages the SAME gated
    ``switch.sh`` serve plan with MAX_MODEL_LEN / KV_CACHE_DTYPE riding
    ``plan.env`` (the ② Serve override-editor mechanism — no new write path).

    NEVER-repair spirit: every number is a kv-calc PREDICTION (±band), the
    recs are advisory, and Apply routes through the reconcile-gated
    ConfirmActionScreen — the user confirms.  Honesty: a kv-calc failure shows
    an error card (no fake numbers); kvcalc_key=SKIP engines get an explicit
    unsupported message."""

    DEFAULT_CSS = """
    OptimizeScreen {
        align: center middle;
    }
    OptimizeScreen > Vertical {
        width: 84;
        height: auto;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    OptimizeScreen .optimize-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    OptimizeScreen #optimize-body {
        height: auto;
        margin-bottom: 1;
    }
    OptimizeScreen .optimize-row {
        height: auto;
        align: left middle;
    }
    OptimizeScreen #optimize-kv {
        width: 1fr;
    }
    OptimizeScreen #optimize-btn-note {
        margin-left: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "dismiss", "Close"),
    ]

    # Fit-vocabulary glyph per option verdict (same family as the catalog's).
    _OPT_GLYPH = {"fits-clean": "●", "fits-constrained": "◐", "wont-fit": "○"}

    def __init__(self, slug: str = "", entry: Optional[CatalogEntry] = None, **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        self._entry = entry
        self._report: Optional[OptimizerReport] = None

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(
                f"Optimize for my card{(' · ' + self._slug) if self._slug else ''}",
                classes="optimize-title",
            )
            yield Static("Querying kv-calc…", id="optimize-body")
            with Horizontal(classes="optimize-row"):
                yield Label("KV cache ", classes="optimize-kv-lbl")
                yield Select([], id="optimize-kv", allow_blank=True, disabled=True)
            with Horizontal(classes="optimize-row"):
                yield Button(
                    "Apply · stage tuned serve",
                    id="optimize-apply",
                    variant="warning",
                    disabled=True,
                )
                yield Label(
                    "[dim]advisory — confirm via the standard gate[/dim]",
                    id="optimize-btn-note",
                )

    def on_mount(self) -> None:
        self.app.run_optimize_for_modal(self, self._slug, self._entry)  # type: ignore[attr-defined]

    @staticmethod
    def _gb(v: Optional[float]) -> str:
        return f"{v:.1f}G" if v is not None else "—"

    @staticmethod
    def _ctx(v: Optional[int]) -> str:
        return f"{v:,}" if v is not None else "—"

    def set_report(self, report: OptimizerReport) -> None:
        self._report = report
        body = self.query_one("#optimize-body", Static)
        sel = self.query_one("#optimize-kv", Select)
        btn = self.query_one("#optimize-apply", Button)
        if not report.available:
            # Hide the controls (absent, not merely greyed) and their rows, so
            # the card is just the honest message — the KV label and advisory
            # note go too, and ~6 rows of inert widgets don't sit under it.
            sel.display = False
            btn.display = False
            for row in self.query(".optimize-row"):
                row.display = False
            # Honest error / unsupported-engine card — never a fabricated rec.
            body.update(
                f"  [red]{report.message}[/red]\n"
                "\n"
                "  [dim]No recommendation is shown rather than a guessed one:\n"
                "  this screen only renders real kv-calc output.[/dim]\n"
                "\n  [dim]Esc to close[/dim]"
            )
            return

        # A later available report must bring everything back (a screen that
        # first showed an unavailable one must not render with no controls).
        sel.display = True
        btn.display = True
        for row in self.query(".optimize-row"):
            row.display = True
        lines = [
            f"  [bold]{report.slug}[/bold] · {report.engine or '—'} · card {report.card}",
            "",
            f"  [bold]Recommended max-model-len[/bold] "
            f"[green]{self._ctx(report.recommended_max_ctx)}[/green]"
            + (
                f" at KV [green]{report.recommended_kv_format}[/green]"
                if report.recommended_kv_format else ""
            ),
            f"  projected [bold]{self._gb(report.fit_vram_est_gb)}[/bold]/card "
            f"± {self._gb(report.band_gb)}  "
            f"[dim](kv-calc prediction, not a promise)[/dim]",
            "",
            "  [bold]KV dtype options (hardware-legal)[/bold]",
        ]
        for o in report.options:
            glyph = self._OPT_GLYPH.get(o.verdict, "·")
            if o.solved_max_ctx is None:
                lines.append(f"  {glyph} {o.kv_format:<22} [red]unpriced: {o.note}[/red]")
                continue
            row = (
                f"  {glyph} {o.kv_format:<22} ctx≤{self._ctx(o.solved_max_ctx):>9}   "
                f"est {self._gb(o.vram_est_gb):>6}   headroom {self._gb(o.headroom_gb):>6}"
            )
            if o.note:
                row += f"  [yellow]{o.note}[/yellow]"
            lines.append(row)
        if not report.options:
            lines.append("  [dim](no per-dtype pricing — registry kvcalc_key not decomposable)[/dim]")
        lines += [
            "",
            "  [dim]Pick a KV dtype → Apply stages switch.sh with MAX_MODEL_LEN /\n"
            "  KV_CACHE_DTYPE overrides · Esc to close[/dim]",
        ]
        body.update("\n".join(lines))

        priced = [(o.kv_format, o) for o in report.options if o.solved_max_ctx is not None]
        if priced:
            sel.set_options([
                (f"{fmt} · ctx≤{self._ctx(o.solved_max_ctx)} · est {self._gb(o.vram_est_gb)}", fmt)
                for fmt, o in priced
            ])
            default = report.recommended_kv_format or priced[0][0]
            sel.value = default if default in [p[0] for p in priced] else priced[0][0]
            sel.disabled = False
        btn.disabled = False

    def _selected_option(self) -> Optional["KvOption"]:
        """The KV option row matching the dropdown selection (None → apply the
        recommended ctx alone, keeping the compose's own dtype)."""
        try:
            fmt = self.query_one("#optimize-kv", Select).value
        except Exception:
            return None
        if not fmt:
            return None
        for o in (self._report.options if self._report else []):
            if o.kv_format == fmt and o.solved_max_ctx is not None:
                return o
        return None

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "optimize-apply" or not self._report:
            return
        if not self._report.available:
            return
        opt = self._selected_option()
        plan = self.app._data.optimize_apply_plan(  # type: ignore[attr-defined]
            self._slug,
            max_model_len=(
                opt.solved_max_ctx if opt else self._report.recommended_max_ctx
            ),
            kv_dtype=(opt.kv_format if opt else None),
        )
        # Standard gate — the user confirms; nothing auto-fires.
        self.app.push_screen(ConfirmActionScreen(plan))  # type: ignore[attr-defined]

    def action_dismiss(self) -> None:
        self.app.pop_screen()


# ── Producer lane ② Serve — untested-compose preview modal (R3b-1) ─────────────────


class UntestedComposePreviewScreen(_CopyableModal, ModalScreen):
    """Preview a GENERATED compose VERBATIM, then confirm to serve it (② Serve).

    Used for the **catalog-reproduction** path (non–Route-C / no swap compose):
    an untested copy of the resolved CATALOG profile ``<slug>``'s compose —
    brought weights are NOT mounted.  Route-C swap serves the brought weights
    via apply-swap and does **not** open this modal.

    Mission (generate-compose.sh): reproduce + flag, NEVER repair — compose shown
    exactly as generated.  ``⏎`` → reconcile-gated serve; ``Esc`` closes (and
    unlinks the temp compose if not served)."""

    DEFAULT_CSS = """
    UntestedComposePreviewScreen {
        align: center middle;
    }
    UntestedComposePreviewScreen > Vertical {
        width: 100;
        max-width: 100%;
        height: 84%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    UntestedComposePreviewScreen .untested-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    UntestedComposePreviewScreen #untested-scroll {
        height: 1fr;
    }
    UntestedComposePreviewScreen #untested-btn-row {
        height: 3;
        margin-top: 1;
    }
    UntestedComposePreviewScreen Button {
        margin-right: 1;
    }
    """

    # FIX 3 — the Enter verb is a DECLARED binding (was a raw on_key("enter")), so
    # Help / binding-introspection advertise it.  NOTE this modal renders no Footer
    # of its own — the visible affordance is the "Serve" button label + body; show=True
    # just keeps the binding in active_bindings (Help parity).  priority=True so it
    # wins over the focused button's own enter→press (both route through the SAME
    # _serve path).
    BINDINGS = [
        Binding("enter", "serve_untested", "Serve untested", show=True, priority=True),
        Binding("y", "app.copy_context", "Copy compose", show=True),
        Binding("escape", "dismiss", "Close"),
    ]

    def __init__(self, slug: str, compose_path: str, compose_yaml: str, *,
                 on_serve=None, **kwargs):
        super().__init__(**kwargs)
        self._slug = slug
        self._compose_path = compose_path
        self._compose_yaml = compose_yaml
        self._on_serve = on_serve
        self._copy_payload = compose_yaml  # [Y] — paste-ready generated compose

    def compose(self) -> ComposeResult:
        from rich.markup import escape

        with Vertical():
            yield Label(
                f"② Serve · [yellow]untested catalog reproduction of "
                f"{self._slug}[/yellow]  [dim]· brought weights NOT mounted[/dim]",
                classes="untested-title",
            )
            with ScrollableContainer(id="untested-scroll"):
                header = (
                    f"[yellow]⚠ Untested reproduction of catalog profile "
                    f"{escape(self._slug)}[/yellow]\n"
                    "[yellow]Brought weights are NOT mounted — this tests the "
                    "recipe, not your model.[/yellow]\n"
                    "[dim]Generated VERBATIM by generate-compose.sh — reproduce +\n"
                    "flag, NEVER repair.  Serving claims the GPU → reconcile gate\n"
                    "on confirm (same path as every serve).[/dim]\n"
                    f"\n[dim]path:[/dim] {escape(self._compose_path)}\n\n"
                )
                yield Static(header + escape(self._compose_yaml), id="untested-body")
            with Horizontal(id="untested-btn-row"):
                yield Button(
                    "⏎ Serve (untested · reconcile-gated)",
                    id="untested-serve-btn",
                    variant="warning",
                )
                yield Button("Esc Close", id="untested-close-btn")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "untested-serve-btn":
            self._serve()
        elif event.button.id == "untested-close-btn":
            self.action_dismiss()

    def action_serve_untested(self) -> None:
        """⏎ — hand the serve_generated plan to the app's reconcile gate.  Same
        path the #untested-serve-btn press takes (NEVER auto-fired / live)."""
        self._serve()

    def _serve(self) -> None:
        """Hand the serve_generated plan to the app's reconcile gate.  Routes
        through the standard ConfirmActionScreen — NEVER auto-fired, NEVER live.
        Does NOT unlink the temp compose: a served plan's `docker compose -f
        <path>` references it, so it must persist (it's gitignored)."""
        self.app.pop_screen()
        if self._on_serve is not None and self._compose_path:
            self._on_serve(self._compose_path)

    def _cleanup_temp(self) -> None:
        """Unlink the generated temp compose — DECLINE path only (Esc / Close).
        A serve keeps the file (see _serve)."""
        import os
        if self._compose_path:
            try:
                os.unlink(self._compose_path)
            except OSError:
                pass

    def action_dismiss(self) -> None:
        # Declined without serving → remove the stray c3-genc temp compose so it
        # doesn't accumulate on disk (git-pollution is already handled by
        # .gitignore; this is the disk-cleanup tail of the temp-file fix).
        self._cleanup_temp()
        self.app.pop_screen()


# ── Producer "Bring & Validate" lane stage panes (R3b-1) ──────────────────────────
#
# The producer lane (mode 1) presents the ADDING_MODELS stage machine as an
# ORDERED, numbered pipeline: ① Bring → ② Serve → ③ Gate → ④ Measure → ⑤ Promote.
# It reuses the existing TabbedContent pattern (lighter than a full wizard widget)
# with numbered tab labels so it reads as an ordered pipeline.  ① Bring REUSES the
# byo_check fit-check; ③ Gate is the existing ValidateRunPane ladder; ④ Measure is
# the existing ValidateEvidencePane; ⑤ Promote hosts the [P] promote action.


class LaneBringPane(Container):
    """① Bring — the producer lane's STAGED artifact-first funnel (design §2b,
    maintainer UX 2026-07-05), and (since the 2-mode merge) the SINGLE
    bring-an-arbitrary-repo entry point in the app.

    Staged reveal — nothing template-side shows until the artifact is known:
      1. repo input + [Inspect] → deriver artifact inventory (READ; a
         GGUF-only repo is a first-class bring, never unsupported-format);
      2. GGUF discovered → ALL quant variants presented for the pick FIRST;
      3. only then the slug Select appears — every catalog option passing the
         artifact→engine compat filter (GGUF never sees vLLM; safetensors
         never sees the llama.cpp family), labeled topology-first
         (``topology/engine/model-quant · serving``), topology-floored by the
         picked artifact's size vs the rig's VRAM;
      4. Fit-check (the existing ``byo_check``) → ② Serve / ⑤ Promote arm.
    The cached ``_last_byo`` it produces feeds ② Serve and ⑤ Promote."""

    DEFAULT_CSS = """
    LaneBringPane {
        height: 1fr;
        padding: 1 2;
    }
    LaneBringPane #lane-bring-heading {
        text-style: bold;
        margin-bottom: 1;
    }
    LaneBringPane #lane-bring-input-row {
        /* was `height: 4` — exactly label(1) + input(3). When the action row
           moved inside this container it was clipped out of existence: Textual
           still reported valid button regions, so a region check said "visible"
           while nothing drew. Size to content. */
        height: auto;
        margin-bottom: 1;
    }
    LaneBringPane #lane-bring-stage2-row {
        height: auto;
        margin-bottom: 1;
    }
    LaneBringPane .funnel-field {
        width: auto;
        height: auto;
    }
    LaneBringPane .funnel-field-grow {
        width: 1fr;
    }
    LaneBringPane .funnel-field-title {
        color: $text-muted;
        height: 1;
    }
    LaneBringPane #lane-bring-url-input {
        width: 1fr;
        /* The one editable control on this pane had NO border, while the
           read-only #lane-bring-result-card below has `border: solid $primary`.
           The result: the field looked like plain text and the card looked like
           the field. Give the input the stronger affordance — it is the only
           thing here you type into. */
        border: tall $accent;
    }
    LaneBringPane #lane-bring-url-input:focus {
        border: tall $success;
    }
    LaneBringPane #lane-bring-actions {
        height: auto;
        margin-top: 1;
    }
    /* The three buttons were fixed at 16 / 20 / auto with `margin-left: 2` each
       — 58 columns of demand in the 42 the pane gets at 80 wide.  The third
       button overflowed the screen edge and "Validate compose" rendered as
       "Va": still clickable, unreadable, and invisible as a control.  Share the
       row instead (1fr each) with a floor that keeps every label legible, and
       halve the gutters. */
    LaneBringPane #lane-bring-actions Button {
        width: 1fr;
        min-width: 12;
        margin-left: 1;
    }
    LaneBringPane #lane-bring-gguf-select {
        width: 36;
    }
    LaneBringPane #lane-bring-profile-input {
        width: 1fr;
        margin-left: 1;
    }
    LaneBringPane #lane-bring-profile-custom {
        width: 40;
        margin-left: 1;
    }
    LaneBringPane #lane-bring-slug-card {
        border: solid $secondary;
        padding: 0 2;
        margin-top: 1;
        height: auto;
    }
    LaneBringPane .profile-custom-hidden {
        display: none;
    }
    LaneBringPane .funnel-hidden {
        display: none;
    }
    LaneBringPane #lane-bring-fit-btn {
        width: 14;
        margin-left: 1;
    }
    LaneBringPane #lane-bring-result-card {
        border: solid $primary;
        padding: 1 2;
        margin-top: 1;
        height: auto;
    }
    LaneBringPane #lane-bring-weights-line {
        padding: 0 2;
        margin-top: 1;
        height: auto;
    }
    LaneBringPane #lane-bring-hint {
        color: $text-muted;
        margin-top: 1;
    }
    LaneBringPane #lane-bring-scroll {
        height: 1fr;
    }
    LaneBringPane #lane-bring-continue-btn {
        width: auto;
        min-width: 20;
        margin-top: 1;
    }
    LaneBringPane #lane-bring-gguf-select {
        width: 1fr;
        min-width: 20;
    }
    LaneBringPane #lane-bring-profile-input {
        width: 1fr;
        min-width: 28;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label(
            "① Bring — inspect an HF model, or bring a compose you already have",
            id="lane-bring-heading",
        )
        # Phase 2: scrollable dense post-fit state; stage-2 stacks vertically so
        # GGUF + catalog config don't crush each other at ~100 cols.
        # #1153: a ScrollableContainer defaults to can_focus=True, so it sits in
        # the Tab chain as a DEAD STOP — one extra Tab before every real control.
        # Orchestration fixed this (orch_scroll) and the fix was never propagated.
        # It still scrolls via its content and the mouse wheel.
        bring_scroll = ScrollableContainer(id="lane-bring-scroll")
        bring_scroll.can_focus = False
        with bring_scroll:
            # #1153: the actions used to live in a narrow column pinned to the
            # RIGHT edge — at 100 cols they sat at x=77-98, stacked vertically,
            # the third one ending two characters from the screen edge. They
            # rendered and were still missed. Put the field first, then the
            # choice directly under it, left-aligned, in reading order.
            with Vertical(id="lane-bring-input-row"):
                yield Label("HF repo or compose path", classes="funnel-field-title")
                yield Input(
                    placeholder="org/Model  (e.g. unsloth/Qwen3-27B-abliterated-GGUF)  — or a compose path",
                    id="lane-bring-url-input",
                )
                # One field, TWO verbs: the field alone cannot say what you meant.
                with Horizontal(id="lane-bring-actions"):
                    # Search comes FIRST: you search to FIND a repo, then inspect
                    # the one you found. The reverse order asked people to inspect
                    # something they did not have yet.
                    yield Button(
                        "Search HF…", id="lane-bring-search-btn", classes="lane-bring-search-btn"
                    )
                    yield Button(
                        "Inspect HF", id="lane-bring-inspect-btn"
                    )
                    yield Button(
                        "Validate compose", id="lane-bring-validate-compose-btn"
                    )
            # Stage 2/3 — HIDDEN until Inspect; Vertical stack (not cramped row).
            with Vertical(id="lane-bring-stage2-row", classes="funnel-hidden"):
                with Vertical(classes="funnel-field"):
                    yield Label(
                        "GGUF quant",
                        id="lane-bring-gguf-title",
                        classes="funnel-field-title funnel-hidden",
                    )
                    yield Select(
                        [],
                        prompt="— pick a GGUF quant —",
                        allow_blank=True,
                        id="lane-bring-gguf-select",
                        classes="funnel-hidden",
                    )
                with Vertical(classes="funnel-field funnel-field-grow"):
                    yield Label(
                        "catalog config  (topology/engine/model-quant · ⭐ recommended)",
                        id="lane-bring-profile-title",
                        classes="funnel-field-title funnel-hidden",
                    )
                    yield Select(
                        [("vllm/dual  ·  loading templates…", "vllm/dual")],
                        value="vllm/dual",
                        allow_blank=False,
                        id="lane-bring-profile-input",
                        classes="funnel-hidden",
                    )
                yield Input(
                    placeholder="profile-like slug — e.g. ik-llama/iq4ks-mtp",
                    id="lane-bring-profile-custom",
                    classes="profile-custom-hidden",
                )
                with Horizontal(classes="funnel-field"):
                    yield Button(
                        "Fit-check",
                        id="lane-bring-fit-btn",
                        variant="primary",
                        classes="funnel-hidden",
                    )
            # Verdict / next-action first after fit (phase 2 hierarchy).
            yield Static(
                "[dim]Type an HF repo above, then [b]Inspect[/b] — metadata only, no "
                "download. [b]Search HF…[/b] fills the field for you.\n"
                "Already have a working compose? Paste its PATH instead "
                "(*.yml): Route-K serves YOUR file, no download or HF call.[/dim]",
                id="lane-bring-result-card",
            )
            yield Static("", id="lane-bring-weights-line", classes="funnel-hidden")
            yield Button(
                # Rich reads "[s]" as a strikethrough tag and EATS it; the label
                # rendered as "Continue → ② Serve  ". Escape the bracket.
                "Continue → ② Serve  \\[s]",
                id="lane-bring-continue-btn",
                variant="success",
                classes="funnel-hidden",
            )
            yield Static("", id="lane-bring-slug-card", classes="funnel-hidden")
            yield Label(
                "[dim]next: ⏎ Inspect  ·  [b]f[/b] Search HF  ·  a compose path takes Route-K straight to ② Serve[/dim]",
                id="lane-bring-hint",
            )

    def set_checking(self, repo: str) -> None:
        self.query_one("#lane-bring-result-card", Static).update(
            f"[dim]Checking[/dim] [cyan]{repo}[/cyan] [dim](pull.sh --dry-run --json)…[/dim]"
        )
        self.set_next_hint("[dim]next: fit-check running…[/dim]")

    def set_inspecting(self, repo: str) -> None:
        self.query_one("#lane-bring-result-card", Static).update(
            f"[dim]Inspecting[/dim] [cyan]{repo}[/cyan] "
            "[dim](deriver --inventory — HF metadata only, no download)…[/dim]"
        )
        self.set_next_hint("[dim]next: inspecting HF metadata…[/dim]")

    def set_profile_options(
        self, options: list[tuple[str, str]], default: Optional[str]
    ) -> None:
        """#6/A12 — fill the ① Bring profile-template Select (same registry-derived
        templates + rig-topology default as Run · BYO)."""
        _set_select_options(
            self.query_one("#lane-bring-profile-input", Select), options, default
        )

    def show_inventory(self, inv: "ArtifactInventory") -> None:
        """Stage-1 verdict: render the inventory + reveal the matching stage-2
        widgets.  GGUF → the quant Select (slugs stay hidden until the pick);
        safetensors → straight to the slug stage (the app repopulates it)."""
        card = self.query_one("#lane-bring-result-card", Static)
        row = self.query_one("#lane-bring-stage2-row", Vertical)
        gsel = self.query_one("#lane-bring-gguf-select", Select)
        if inv.error:
            card.update(f"[red]Inspect failed:[/red] {inv.error}")
            row.add_class("funnel-hidden")
            self.set_next_hint(
                f"[red]next:[/red] [dim]fix Inspect "
                f"({inv.error[:60]}{'…' if len(inv.error) > 60 else ''}) · "
                f"check the repo id or \\[S] HF token[/dim]"
            )
            return
        lines = [f"  [bold]{inv.repo}[/bold]   formats: [cyan]{', '.join(inv.formats) or '—'}[/cyan]"]
        if inv.has_safetensors:
            lines.append(
                f"  [bold]safetensors[/bold]  {inv.safetensors_files} file(s), "
                f"{inv.safetensors_size_gb:.1f} GiB"
            )
        if inv.has_gguf:
            lines.append(
                f"  [bold]gguf[/bold]  {len(inv.gguf_variants)} quant(s) discovered — "
                "pick one below to see the matching slugs"
            )
        if inv.gguf_mmproj:
            lines.append(f"  [dim]mmproj (vision projector): {', '.join(inv.gguf_mmproj)}[/dim]")
        if inv.lineage_base_model:
            lines.append(f"  [dim]base_model: {inv.lineage_base_model}[/dim]")
        card.update("\n".join(lines))
        row.remove_class("funnel-hidden")
        if inv.has_gguf:
            self.set_next_hint(
                "[dim]next: pick a GGUF quant · then a catalog config · Fit-check[/dim]"
            )
        else:
            self.set_next_hint(
                # This said "Fit-check (⏎)" while ⏎ in the Input re-ran INSPECT
                # (a second HF call). Name the key that actually fit-checks.
                "[dim]next: pick a catalog config below, then [b]Fit-check[/b] "
                "(Tab to it, or ⏎ on the config)[/dim]"
            )
        gtitle = self.query_one("#lane-bring-gguf-title", Label)
        if inv.has_gguf:
            opts = [
                (f"{v.quant}  ·  {v.size_gb:.1f} GiB" + (f" ({v.parts} parts)" if v.parts > 1 else ""), v.quant)
                for v in inv.gguf_variants
            ]
            # Start BLANK — the pick is the USER's stage-2 decision (§2b-2);
            # pre-selecting would fire the slug reveal without a genuine pick.
            try:
                with gsel.prevent(Select.Changed):
                    gsel.set_options(opts)
                    gsel.value = Select.BLANK
            except Exception:
                gsel.set_options(opts)
            gsel.remove_class("funnel-hidden")
            gtitle.remove_class("funnel-hidden")
        else:
            gsel.add_class("funnel-hidden")
            gtitle.add_class("funnel-hidden")

    def reveal_slug_stage(
        self, options: list[tuple[str, str]], default: Optional[str]
    ) -> None:
        """Stage-3: populate + reveal the artifact-filtered slug Select and the
        Fit-check button (§2b-3/4/5 — only now do engine/topology slugs show)."""
        sel = self.query_one("#lane-bring-profile-input", Select)
        _set_select_options(sel, options, default)
        sel.remove_class("funnel-hidden")
        self.query_one("#lane-bring-profile-title", Label).remove_class("funnel-hidden")
        self.query_one("#lane-bring-fit-btn", Button).remove_class("funnel-hidden")
        # Bug B (2026-07-09): when the §2b size floor leaves ONLY the ✎ custom-slug
        # sentinel, _set_select_options pre-selects it under prevent(Select.Changed)
        # — so the Changed-gated custom-Input reveal never fires and the escape
        # hatch is unreachable (re-picking the already-selected sentinel is a no-op).
        # Reveal the Input eagerly iff the sentinel is the sole option; keep it
        # hidden (until a genuine pick) whenever real slugs exist.
        real = [v for (_l, v) in options if v != PROFILE_CUSTOM_SENTINEL]
        custom = self.query_one("#lane-bring-profile-custom", Input)
        if real:
            custom.add_class("profile-custom-hidden")
        else:
            custom.remove_class("profile-custom-hidden")

    def hide_slug_stage(self) -> None:
        self.query_one("#lane-bring-profile-input", Select).add_class("funnel-hidden")
        self.query_one("#lane-bring-profile-title", Label).add_class("funnel-hidden")
        self.query_one("#lane-bring-fit-btn", Button).add_class("funnel-hidden")
        self.show_slug_details("")

    def show_slug_details(self, markup: str) -> None:
        """Dogfood r2 — the selected slug's detail card (ctx / status / port /
        drafter / the bar).  Empty markup hides it."""
        card = self.query_one("#lane-bring-slug-card", Static)
        if markup:
            card.update(markup)
            card.remove_class("funnel-hidden")
        else:
            card.update("")
            card.add_class("funnel-hidden")

    def set_weights_line(self, markup: str) -> None:
        """§2b-6/7 — the weights-state / download / handoff line under the
        verdict card.  Empty markup hides it."""
        line = self.query_one("#lane-bring-weights-line", Static)
        if markup:
            line.update(markup)
            line.remove_class("funnel-hidden")
        else:
            line.update("")
            line.add_class("funnel-hidden")

    def set_next_hint(self, markup: str) -> None:
        """Stateful bottom ``next:`` line (phase 1.3) — one honest next action."""
        try:
            self.query_one("#lane-bring-hint", Label).update(markup)
        except Exception:
            pass

    def set_continue_visible(self, visible: bool) -> None:
        """Phase 2 — focusable Continue → ② Serve after weights are on disk."""
        try:
            btn = self.query_one("#lane-bring-continue-btn", Button)
            if visible:
                btn.remove_class("funnel-hidden")
            else:
                btn.add_class("funnel-hidden")
        except Exception:
            pass

    def populate(self, res: ByoResult, weights_present: Optional[bool] = None,
                 downloading: bool = False) -> None:
        card = self.query_one("#lane-bring-result-card", Static)
        card.update(_byo_result_text(res, weights_present, downloading))
        # At 80x24 the verdict lands below the fold — the answer to the question
        # the user just asked would be off-screen with nothing saying so.
        try:
            card.scroll_visible(animate=False)
        except Exception:
            pass
        # Stateful next-hint: failure → repair; success → single valid next key.
        can_continue = False
        if getattr(res, "error", ""):
            self.set_next_hint(
                f"[red]next:[/red] [dim]fix the fit-check "
                f"({res.error[:60]}{'…' if len(res.error) > 60 else ''}) · "
                f"re-Inspect or pick another catalog config[/dim]"
            )
        elif downloading:
            self.set_next_hint(
                "[dim]next: wait for download · \\[k] cancels · then \\[s] → ② Serve[/dim]"
            )
        elif weights_present and (
            getattr(res, "sibling_slug", "") or getattr(res, "profile_like", "")
        ):
            can_continue = True
            self.set_next_hint(
                "[green]next:[/green] [bold]\\[s][/bold] Continue → ② Serve  "
                "[dim]·  \\[P] promotion preview[/dim]"
            )
        elif getattr(res, "sibling_slug", "") or getattr(res, "profile_like", ""):
            self.set_next_hint(
                "[green]next:[/green] [bold]\\[D][/bold] download weights  "
                "[dim]· then \\[s] → ② Serve[/dim]"
            )
        else:
            self.set_next_hint(
                "[dim]next: no servable target resolved — try another catalog "
                "config or route[/dim]"
            )
        self.set_continue_visible(can_continue)


def _byo_result_text(res: ByoResult, weights_present: Optional[bool] = None,
                     downloading: bool = False) -> str:
    """Render a ByoResult into the verdict card text (shared by Run · BYO + the
    producer lane's ① Bring stage).

    ``weights_present`` (probed once by the caller) makes the Route-C next-step
    honest: on disk → point at ② Serve (no download); absent → the [D] download
    affordance.  ``None`` = unknown → keep the download prompt (safe default)."""
    if res.error:
        return f"[red]Fit-check failed:[/red] {res.error}"
    # GGUF redirect (services.byo_check intercept): the safetensors evaluate leg
    # can't score a GGUF-only repo — route the user to the quant picker instead
    # of a dead-end verdict.  NOT an error (red) and NOT servable-yet (green).
    if res.fit_verdict == "gguf-pick-quant":
        return "\n".join([
            f"  [bold]{res.repo}[/bold]",
            "  [yellow]◆ GGUF-only repo[/yellow] — the profile fit-check is "
            "safetensors-only.",
            f"  {res.note}",
            "",
            "  [green]→ Pick a quant in the GGUF table above, then re-run the "
            "fit-check[/green]",
            "  [dim]route-G serves it via a GGUF-engine sibling clone "
            "(size-fit only)[/dim]",
        ])
    # Route-C swap (a curated-arch fine-tune → serve via the sibling's recipe with
    # the brought weights): the engine verdict is "no-fit-model" because the generic
    # fit-math can't PRICE a curated-hybrid arch — but the OUTCOME is servable. A red
    # "not eligible / no-fit-model" headline + "② Serve armed with <sibling>" read as
    # a self-contradicting dead-end (and named the wrong model). Reframe: green
    # "✓ Servable", the [D] next-step names the BROUGHT model, raw verdict dimmed for
    # debugging. Non-swap cases (eligible / Route A / B / plain no-fit) fall through.
    if str(res.route).upper() == "C" and res.sibling_slug:
        brought = res.repo.rsplit("/", 1)[-1]
        mtp = ("[dim]MTP dropped — no head in this checkpoint[/dim]"
               if res.drop_spec_config
               else "[dim]MTP kept — head present[/dim]")
        # Presence-aware next-step: [D] emits the serve compose, so when the
        # weights are already on disk it must NOT read as "download" — point
        # straight at ② Serve (which emits the compose itself, no download).  And
        # while a [D] download is IN FLIGHT, suppress the re-offer entirely (#617).
        if downloading:
            next_step = (
                f"  [cyan]⏳ downloading {brought}…[/cyan] "
                f"[dim](in progress — \\[k] cancels)[/dim]"
            )
        elif weights_present:
            next_step = (
                f"  [green]✓ weights on disk[/green] — [green]press[/green] "
                f"[bold]\\[s][/bold] [green]to continue to ② Serve[/green] "
                f"[dim](serves {brought} — no download)[/dim]"
            )
        else:
            # [D] downloads only — serve is a separate stage ([s] / ②). Never
            # attach "serve" to the download key (UI/UX phase 1.3).
            next_step = (
                f"  [green]→ Press[/green] [bold]\\[D][/bold] "
                f"[green]to download weights[/green] [bold]{brought}[/bold] "
                f"[dim]· then \\[s] for ② Serve[/dim]"
            )
        return "\n".join([
            f"  [bold]{res.repo}[/bold]",
            f"  [green]✓ Servable[/green] — a fine-tune of [green]{res.sibling_slug}[/green]",
            f"  [bold]arch[/bold]  [cyan]{res.arch or '—'}[/cyan]",
            "",
            f"  [dim]How it serves:[/dim] reuses [green]{res.sibling_slug}[/green]'s proven "
            "recipe (chat template, tools, spec-dec) with your weights.",
            f"  {mtp}",
            "",
            next_step,
            f"  [dim]engine verdict: {res.fit_verdict or 'no-fit-model'} → Route-C swap "
            "(generic fit-math can't price a curated-hybrid arch)[/dim]",
        ])
    lines: list[str] = []
    elig = "[green]eligible[/green]" if res.eligible else "[red]not eligible[/red]"
    lines.append(f"  [bold]{res.repo}[/bold]   {elig}")
    lines.append(f"  [bold]arch[/bold]     [cyan]{res.arch or '—'}[/cyan]")
    fitc = {
        "fits-clean": "[green]● fits-clean[/green]",
        "fits-constrained": "[yellow]◐ fits-constrained[/yellow]",
        "wont-fit": "[red]○ won't-fit[/red]",
    }.get(res.fit_verdict, res.fit_verdict or "—")
    lines.append(f"  [bold]fit[/bold]      {fitc}")
    if res.route:
        # Phase 3 — outcome-first headings; A/B/C kept as dim metadata.
        route_u = str(res.route).upper()
        route_label = {
            "A": "Needs a catalog profile",
            "B": "Local-only serve",
            "C": "Can serve now (reuse sibling recipe)",
            "G": "Can serve now (GGUF · llama.cpp family)",
        }.get(route_u, f"Route {res.route}")
        lines.append("")
        lines.append(f"  [bold]{route_label}[/bold]  [dim](route {route_u})[/dim]")
        if res.sibling_slug:
            lines.append(f"    • reuse compose for [green]{res.sibling_slug}[/green]")
        if res.quant_match:
            lines.append(f"    • match [yellow]--quantization[/yellow] → {res.quant_match}")
        if res.drop_spec_config:
            lines.append("    • drop [yellow]--speculative-config[/yellow] (no MTP head in fine-tune)")
    if res.note:
        lines.append("")
        lines.append(f"  [dim]{res.note}[/dim]")
    # N9 — point the producer forward: a successful fit-check that resolved a
    # servable catalog target hands straight off to ② Serve (now pre-armed).
    if not res.error and (res.sibling_slug or res.profile_like):
        target = res.sibling_slug or res.profile_like
        lines.append("")
        lines.append(
            f"  [green]→ ② Serve[/green] is armed with [green]{target}[/green] "
            "[dim](no re-entry needed)[/dim]"
        )
    return "\n".join(lines)


# ② Serve override-editor dropdown presets (dropdowns to prevent typos — the
# resolved slug's own default is folded in at arm-time if it's not here; a trailing
# "✎ custom…" sentinel reveals a free-text Input for any value not in the list).
_OV_CTX = ["16384", "32768", "65536", "81920", "98304", "131072", "196608", "262144"]
# The FULL vLLM 0.24.0 --kv-cache-dtype set (ground truth from EngineArgs), ordered
# by relevance: fp8 family · int8/nvfp4 · turboquant family · raw dtypes.
_OV_KV = [
    "fp8_e5m2", "fp8_e4m3", "fp8", "fp8_per_token_head", "fp8_inc", "fp8_ds_mla",
    "int8_per_token_head", "nvfp4",
    "turboquant_4bit_nc", "turboquant_3bit_nc", "turboquant_k3v4_nc", "turboquant_k8v4",
    "bfloat16", "float16", "auto",
]
_OV_UTIL = ["0.80", "0.85", "0.88", "0.90", "0.92", "0.95"]
# SPEC value stays on/off (the compose's ${SPEC} gate); the label shows the real
# drafter (set at arm-time from SPEC_DRAFTER) so it's not an uninformative "on".
_OV_SPEC = ["on", "off"]
_OV_CUSTOM = "__ov_custom__"   # sentinel: reveals the companion free-text Input


class LaneServePane(Container):
    """② Serve — serve the fit-checked target untested (reconcile-gated).

    Two paths after ① Bring:
      · **Route-C** — brought weights via the sibling recipe (apply-swap /
        emit-only); override editor may show.
      · **Other routes** — untested catalog-compose reproduction (generate-compose
        → preview modal); brought weights are NOT mounted.

    ⏎ / [g] → ``action_serve_untested``.  Mission: reproduce + flag, never repair."""

    DEFAULT_CSS = """
    LaneServePane {
        height: 1fr;
        padding: 1 2;
    }
    LaneServePane #lane-serve-scroll {
        height: 1fr;
    }
    LaneServePane #lane-serve-heading {
        text-style: bold;
        margin-bottom: 1;
    }
    LaneServePane #lane-serve-body {
        border: solid $primary;
        padding: 1 2;
        margin-top: 0;
        height: auto;
        max-height: 12;
    }
    LaneServePane #lane-serve-actions {
        height: auto;
        margin-top: 1;
    }
    LaneServePane #lane-serve-btn {
        width: auto;
        min-width: 18;
    }
    LaneServePane #lane-serve-hint {
        color: $text-muted;
        margin-top: 1;
    }
    LaneServePane #lane-serve-ov-wrap {
        margin-top: 1;
        height: auto;
    }
    LaneServePane #lane-serve-overrides {
        height: auto;
        padding: 0 1;
    }
    LaneServePane #lane-serve-ov-title { margin-bottom: 1; }
    LaneServePane #lane-serve-ov-preview { color: $text-muted; margin-bottom: 1; }
    LaneServePane .ov-row { height: 3; margin-bottom: 0; }
    LaneServePane .ov-lbl { width: 12; content-align: left middle; height: 3; }
    LaneServePane .ov-row Input, LaneServePane .ov-row Select { width: 1fr; }
    LaneServePane .ov-custom-hidden { display: none; }
    LaneServePane .funnel-hidden { display: none; }
    LaneServePane #lane-serve-details {
        color: $text-muted;
        margin-top: 1;
        height: auto;
    }
    """

    def compose(self) -> ComposeResult:
        from textual.widgets import Collapsible

        # Phase 2 wireframe: target card → primary Serve → collapsed overrides → details.
        # #1153: a ScrollableContainer defaults to can_focus=True, so it sits in
        # the Tab chain as a DEAD STOP — one extra Tab before every real control.
        # Orchestration fixed this (orch_scroll) and the fix was never propagated.
        # It still scrolls via its content and the mouse wheel.
        serve_scroll = ScrollableContainer(id="lane-serve-scroll")
        serve_scroll.can_focus = False
        with serve_scroll:
            yield Label(
                "② Serve — arm from ① Bring, then serve untested",
                id="lane-serve-heading",
            )
            yield Static(
                "[dim]Run ① Bring first to fit-check a model.\n"
                "Route-C → your weights via sibling recipe · "
                "other routes → catalog-compose reproduction.[/dim]",
                id="lane-serve-body",
            )
            with Horizontal(id="lane-serve-actions", classes="funnel-hidden"):
                yield Button(
                    "Serve  ⏎",
                    id="lane-serve-btn",
                    variant="warning",
                )
                yield Label(
                    "  [dim]reconcile-gated · claims the GPU · 👤 untested[/dim]",
                    id="lane-serve-btn-note",
                )
            with Collapsible(
                title="Overrides (optional · sibling defaults)",
                collapsed=True,
                id="lane-serve-ov-wrap",
                classes="funnel-hidden",
            ):
                yield Vertical(
                    Label(
                        "[dim]defaults from the resolved slug · ✎ custom… for any value[/dim]",
                        id="lane-serve-ov-title",
                    ),
                    Static("", id="lane-serve-ov-preview"),
                    Horizontal(Label("served as", classes="ov-lbl"),
                               Input(id="ov-served-name"), classes="ov-row"),
                    Horizontal(Label("ctx", classes="ov-lbl"),
                               Select([(v, v) for v in _OV_CTX] + [("✎ custom…", _OV_CUSTOM)],
                                      id="ov-ctx", allow_blank=False),
                               Input(placeholder="custom ctx", id="ov-ctx-custom",
                                     classes="ov-custom-hidden"),
                               classes="ov-row"),
                    Horizontal(Label("KV cache", classes="ov-lbl"),
                               Select([(v, v) for v in _OV_KV] + [("✎ custom…", _OV_CUSTOM)],
                                      id="ov-kv", allow_blank=False),
                               Input(placeholder="custom KV dtype", id="ov-kv-custom",
                                     classes="ov-custom-hidden"),
                               classes="ov-row"),
                    Horizontal(Label("spec-dec", classes="ov-lbl"),
                               Select([(v, v) for v in _OV_SPEC], id="ov-spec", allow_blank=False),
                               classes="ov-row"),
                    Horizontal(Label("VRAM util", classes="ov-lbl"),
                               Select([(v, v) for v in _OV_UTIL] + [("✎ custom…", _OV_CUSTOM)],
                                      id="ov-util", allow_blank=False),
                               Input(placeholder="custom util", id="ov-util-custom",
                                     classes="ov-custom-hidden"),
                               classes="ov-row"),
                    id="lane-serve-overrides",
                )
            yield Static(
                "[dim]untested config — reproduce + flag, never repair[/dim]",
                id="lane-serve-details",
            )
            yield Label(
                "[dim]\\[⏎] / Serve button · reconcile-gated · 👤 untested[/dim]",
                id="lane-serve-hint",
            )

    def set_status(self, text: str) -> None:
        self.query_one("#lane-serve-body", Static).update(text)

    def set_armed(
        self, byo: "Optional[ByoResult]",
        overrides_defaults: Optional[dict] = None,
        *,
        host_port: Optional[int] = None,
    ) -> None:
        """N9 — pre-arm ② Serve from the cached ① Bring fit-check.

        Phase 2: target card (name · recipe · port · 👤) on top; Serve button
        revealed when armed; overrides collapsed under Collapsible (Route-C only).
        ``host_port`` is the sibling/catalog default (honest current emit port —
        B19 free-port isolation is deferred)."""
        body = self.query_one("#lane-serve-body", Static)
        heading = self.query_one("#lane-serve-heading", Label)
        try:
            actions = self.query_one("#lane-serve-actions")
            ov_wrap = self.query_one("#lane-serve-ov-wrap")
        except Exception:
            actions = ov_wrap = None
        port_s = f":{host_port}" if host_port else ":?"
        if byo is None or getattr(byo, "error", ""):
            if actions is not None:
                actions.add_class("funnel-hidden")
            if ov_wrap is not None:
                ov_wrap.add_class("funnel-hidden")
            heading.update("② Serve — arm from ① Bring, then serve untested")
            body.update(
                "[dim]Run ① Bring first to fit-check a model.  Then Serve / ⏎ "
                "boots the resolved target (reconcile-gated · 👤 untested).[/dim]"
            )
            return
        if actions is not None:
            actions.remove_class("funnel-hidden")
        route = str(getattr(byo, "route", "") or "").upper()
        sibling = getattr(byo, "sibling_slug", "")
        repo = getattr(byo, "repo", "") or "—"
        brought = repo.rsplit("/", 1)[-1]
        if route == "C" and sibling and overrides_defaults:
            self._populate_overrides(overrides_defaults)
            if ov_wrap is not None:
                ov_wrap.remove_class("funnel-hidden")
        else:
            if ov_wrap is not None:
                ov_wrap.add_class("funnel-hidden")
        if route == "K":
            # Route-K has no sibling_slug and no profile_like — it does not need
            # one, the compose IS the target. Without this branch it fell to the
            # final else, which HID the Serve button and said "no servable target
            # yet" while ⏎ served the file correctly: the pane contradicted the
            # action.
            compose = getattr(self, "_route_k_compose", "") or "your compose"
            heading.update("② Serve · your compose · 👤 untested")
            lines = [
                f"[green]Serving[/green]  [bold]{compose}[/bold]  "
                "[dim]· 👤 untested[/dim]",
                f"  [dim]runs THIS file verbatim"
                + (f" · port {port_s}" if host_port else "")
                + "[/dim]",
                "  [dim]no catalog recipe involved — ⑤ registers this compose"
                "[/dim]",
            ]
        elif route == "C" and sibling:
            heading.update("② Serve · 👤 untested")
            lines = [
                f"[green]Serving[/green]  [bold]{brought}[/bold]  "
                "[dim]· 👤 untested[/dim]",
                f"  [bold]recipe[/bold]   [green]{sibling}[/green]  "
                f"[dim]· port {port_s}[/dim]",
                f"  [bold]repo[/bold]     [cyan]{repo}[/cyan]",
                "  [dim]your weights via sibling recipe "
                "(chat-template · tools · spec-dec)[/dim]",
            ]
        else:
            slug = sibling or getattr(byo, "profile_like", "")
            if slug:
                heading.update("② Serve · catalog reproduction · 👤 untested")
                lines = [
                    f"[yellow]Serving[/yellow]  catalog reproduction of "
                    f"[bold]{slug}[/bold]",
                    f"  [yellow]⚠ brought weights NOT mounted[/yellow]  "
                    f"[dim]· port {port_s}[/dim]",
                    f"  [bold]brought[/bold]  [cyan]{repo}[/cyan]",
                    "  [dim]tests the recipe, not your model[/dim]",
                ]
            else:
                if actions is not None:
                    actions.add_class("funnel-hidden")
                heading.update("② Serve — no servable target yet")
                lines = [
                    f"  [bold]brought[/bold]  [cyan]{repo}[/cyan]",
                    "  [yellow]no servable catalog target resolved[/yellow]",
                ]
        body.update("\n".join(lines))

    def _populate_overrides(self, d: dict) -> None:
        """Pre-fill the editor from the resolved slug's defaults + engine.  KV
        options come from the ENGINE (not a generic vLLM list); SPEC shows the
        real drafter; a "✎ custom…" tail reaches anything else.  Each dropdown
        folds in the slug's own value if it isn't already a preset."""
        try:
            self.query_one("#ov-served-name", Input).value = str(d.get("SERVED_NAME", ""))
        except Exception:
            pass
        # Preview: engine + the values this serve can override (the slug's defaults).
        try:
            drafter = d.get("SPEC_DRAFTER") or (
                "on" if str(d.get("SPEC")) == "on" else "off")
            self.query_one("#lane-serve-ov-preview", Static).update(
                f"[dim]engine[/dim] [cyan]{d.get('ENGINE') or '—'}[/cyan]   "
                f"[dim]· ctx[/dim] {d.get('MAX_MODEL_LEN', '?')}   "
                f"[dim]· KV[/dim] {d.get('KV_CACHE_DTYPE', '?')}   "
                f"[dim]· spec[/dim] {drafter}   "
                f"[dim]· util[/dim] {d.get('GPU_MEMORY_UTILIZATION', '?')}"
            )
        except Exception:
            pass
        kv_opts = list(d.get("KV_OPTIONS") or _OV_KV)               # engine-declared
        for wid, key, presets, custom in (
            ("#ov-ctx", "MAX_MODEL_LEN", [(v, v) for v in _OV_CTX], True),
            ("#ov-kv", "KV_CACHE_DTYPE", [(v, v) for v in kv_opts], True),
            ("#ov-util", "GPU_MEMORY_UTILIZATION", [(v, v) for v in _OV_UTIL], True),
        ):
            try:
                sel = self.query_one(wid, Select)
                val = str(d.get(key, "")).strip()
                opts = list(presets)
                if val and val not in [o[1] for o in opts]:
                    opts = [(val, val)] + opts          # fold in the slug's default
                if custom:
                    opts = opts + [("✎ custom…", _OV_CUSTOM)]
                sel.set_options(opts)
                sel.value = val if val in [o[1] for o in opts] else opts[0][1]
            except Exception:
                pass
        # spec-dec: the dropdown lists the ENGINE's supported drafters + off; the
        # VALUE is the drafter METHOD (or "off").  collect maps method→SPEC=on +
        # DRAFTER_METHOD, off→SPEC=off (the swap entrypoint parameterizes the method).
        try:
            drafters = list(d.get("DRAFTER_OPTIONS") or [])
            # fallback (engine not resolvable) → a plain on/off "on" option
            cur = d.get("SPEC_METHOD") or (drafters[0] if drafters else "on")
            spec_n = d.get("SPEC_N") or ""
            spec_opts = [
                ((f"{m} n={spec_n}" if (m == cur and spec_n) else m), m)
                for m in drafters
            ] or [("on", "on")]
            spec_opts.append(("off — no spec-dec", "off"))
            sel = self.query_one("#ov-spec", Select)
            sel.set_options(spec_opts)
            method_vals = [o[1] for o in spec_opts]
            sel.value = (cur if (str(d.get("SPEC")) == "on" and cur in method_vals)
                         else "off")
        except Exception:
            pass

    def collect_overrides(self) -> dict:
        """Read the editor fields → env overrides for the serve.  Only non-empty
        values are returned (empty = keep the compose's own default).  A dropdown
        on "✎ custom…" reads its companion free-text Input.  Returns ``{}`` when
        the editor is hidden (non-Route-C serve — no override surface)."""
        out: dict = {}
        try:
            wrap = self.query_one("#lane-serve-ov-wrap")
            if wrap.has_class("funnel-hidden"):
                return {}
        except Exception:
            try:
                if self.query_one("#lane-serve-overrides", Vertical).has_class(
                    "funnel-hidden"
                ):
                    return {}
            except Exception:
                return {}
        try:
            name = self.query_one("#ov-served-name", Input).value.strip()
            if name:
                out["SERVED_NAME"] = name
        except Exception:
            pass
        for wid, key, custom_id in (
            ("#ov-ctx", "MAX_MODEL_LEN", "#ov-ctx-custom"),
            ("#ov-kv", "KV_CACHE_DTYPE", "#ov-kv-custom"),
            ("#ov-util", "GPU_MEMORY_UTILIZATION", "#ov-util-custom"),
        ):
            try:
                v = self.query_one(wid, Select).value
                if v == _OV_CUSTOM and custom_id:
                    cv = self.query_one(custom_id, Input).value.strip()
                    if cv:
                        out[key] = cv
                elif v not in (None, Select.BLANK, _OV_CUSTOM):
                    out[key] = str(v)
            except Exception:
                pass
        # spec-dec: the dropdown value is the drafter METHOD (or "off").  off →
        # SPEC=off; a method → SPEC=on + DRAFTER_METHOD (the swap entrypoint's
        # ${DRAFTER_METHOD} rebuilds --speculative-config for that drafter).
        try:
            sv = self.query_one("#ov-spec", Select).value
            if sv == "off":
                out["SPEC"] = "off"
            elif sv not in (None, Select.BLANK):
                out["SPEC"] = "on"
                out["DRAFTER_METHOD"] = str(sv)
        except Exception:
            pass
        return out


class LanePromotePane(Container):
    """⑤ Promote — checklist + the scaffold/write action.

    Hosts [P] / the Preview button → PromoteScaffoldScreen.  The write is
    real: it runs promote.py to register the served compose into the LOCAL
    layer, confirm-gated like every other write (the preview badge is
    persistent)."""

    DEFAULT_CSS = """
    LanePromotePane {
        height: 1fr;
        padding: 1 2;
    }
    LanePromotePane #lane-promote-scroll { height: 1fr; }
    LanePromotePane #lane-promote-heading {
        text-style: bold;
        margin-bottom: 1;
    }
    LanePromotePane #lane-promote-badge {
        color: $warning;
        margin-bottom: 1;
    }
    LanePromotePane #lane-promote-prereqs {
        border: solid $primary;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
    }
    LanePromotePane #lane-promote-will {
        border: solid $primary-darken-2;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
        color: $text-muted;
    }
    LanePromotePane #lane-promote-actions {
        height: auto;
        margin-bottom: 1;
    }
    LanePromotePane #lane-promote-btn {
        width: auto;
        min-width: 22;
    }
    LanePromotePane #lane-promote-hint {
        color: $text-muted;
        margin-top: 1;
    }
    """

    def compose(self) -> ComposeResult:
        # #1153: a ScrollableContainer defaults to can_focus=True, so it sits in
        # the Tab chain as a DEAD STOP — one extra Tab before every real control.
        # Orchestration fixed this (orch_scroll) and the fix was never propagated.
        # It still scrolls via its content and the mouse wheel.
        promote_scroll = ScrollableContainer(id="lane-promote-scroll")
        promote_scroll.can_focus = False
        with promote_scroll:
            yield Label(
                "⑤ Promote — register this model",
                id="lane-promote-heading",
            )
            yield Static(
                "[yellow]scaffold first — the write is confirm-gated[/yellow]",
                id="lane-promote-badge",
            )
            yield Static(
                "[bold]Prerequisites[/bold]\n"
                "  [dim]·[/dim] fit-checked\n"
                "  [dim]·[/dim] weights on disk\n"
                "  [dim]·[/dim] served (②)\n"
                "  [dim]·[/dim] gated (③)\n"
                "  [dim]·[/dim] measured vs bar (④)",
                id="lane-promote-prereqs",
            )
            yield Static(
                "[bold]Will scaffold[/bold]\n"
                "  [dim]models/&lt;model&gt;/… profile YAML · compose_registry entry · "
                "compat rows[/dim]\n"
                "  [dim](run ① Bring fit-check first)[/dim]",
                id="lane-promote-will",
            )
            with Horizontal(id="lane-promote-actions"):
                yield Button(
                    "Preview scaffold  P",
                    id="lane-promote-btn",
                    variant="warning",
                    disabled=True,
                )
            yield Label(
                "[dim]\\[P] / button — scaffold, then ⏎ writes the LOCAL layer (confirm-gated)[/dim]",
                id="lane-promote-hint",
            )

    def set_prereqs(
        self,
        *,
        fit: bool,
        weights: bool,
        served: bool,
        gated: bool,
        measured: bool,
        byo=None,
    ) -> None:
        """Phase 2 — green/grey checklist + enable Preview when fit is present."""
        def g(ok: bool, label: str) -> str:
            return (
                f"  [green]✓[/green] {label}"
                if ok
                else f"  [dim]○[/dim] {label}"
            )
        lines = [
            "[bold]Prerequisites[/bold]",
            g(fit, "fit-checked"),
            g(weights, "weights on disk"),
            g(served, "served (②)"),
            g(gated, "gated (③)"),
            g(measured, "measured vs bar (④)"),
        ]
        try:
            self.query_one("#lane-promote-prereqs", Static).update("\n".join(lines))
        except Exception:
            pass
        will = ["[bold]Will scaffold[/bold]"]
        if byo is not None and not getattr(byo, "error", ""):
            repo = getattr(byo, "repo", "") or "—"
            sib = getattr(byo, "sibling_slug", "") or getattr(byo, "profile_like", "") or "—"
            will.append(f"  [dim]from[/dim] [cyan]{repo}[/cyan]")
            will.append(f"  [dim]recipe-like[/dim] [green]{sib}[/green]")
            will.append(
                "  [dim]models/&lt;id&gt;.yml · compose_registry _entry · "
                "compat rows[/dim]"
            )
        else:
            will.append("  [dim](run ① Bring fit-check first)[/dim]")
        try:
            self.query_one("#lane-promote-will", Static).update("\n".join(will))
        except Exception:
            pass
        try:
            btn = self.query_one("#lane-promote-btn", Button)
            btn.disabled = not fit
        except Exception:
            pass


# ── Mode switcher (left rail) ─────────────────────────────────────────────────────


# Phase R-realign (2-mode merge): the app serves BOTH consumers and producers,
# and every producer is a consumer.  Mode 0 MERGES the old Run + Operate (Catalog
# · Orchestration · Containers · Doctor in one TabbedContent); mode 1 is the
# producer "Bring & Validate" lane.  BOTH modes are visible by DEFAULT (the "full"
# surface); the LEAN surface hides mode 1 for a consumer who wants the minimal
# rig view (the C toggle).
MODES = [
    ("Run & Operate", "1"),
    # Mode 1 is the producer "Bring & Validate" lane (key 2, producer-gated so the
    # lean surface hides it).  Renumbered 2→1 in the 2-mode merge.
    ("Bring & Validate", "2"),
]

# Per-mode primary action (what ⏎ does), by mode index.  Mode 0's ⏎ is
# context-specific PER TAB (serve on Catalog, switch-scene on Orchestration, …);
# "Serve" is the headline hint.
PRIMARY_ACTIONS = ["Serve", "Run stage"]


class RailStatus(Static):
    """Persistent left-rail status card — mirrors c3t's TargetPane.

    Wired in Phase 3: shows the live detect / doctor read.  Until the first
    estate poll completes it shows a 'detecting…' placeholder."""

    PLACEHOLDER = (
        "[bold]Estate[/bold]\n"
        "\n"
        "[dim]detecting…[/dim]\n"
        "\n"
        # Was "open the Orchestration tab to poll" — untrue: the estate poll runs
        # mode-wide within ~3 s of start (15 s startup burst) and on every mode-0
        # entry, and this placeholder renders ON the Orchestration tab too. It
        # told the user to do something that was already happening.
        "[dim](first poll in a moment)[/dim]"
    )

    def __init__(self, **kwargs):
        super().__init__(self.PLACEHOLDER, **kwargs)
        # #1118 -- the parsed VRAM component split (CockpitData.vram_breakdown)
        # and which slice the card shows: "estate" (aggregate) or a device name.
        self._vram: Optional[dict] = None
        self._vram_at: float = 0.0
        self._vram_view: str = "estate"
        self._last_state: Optional[EstateState] = None
        self._last_as_of: str = ""

    def set_vram_split(self, vram: Optional[dict]) -> None:
        """Store the parsed VRAM split (#1118) and re-render.  ``vram`` is the
        ok-payload of CockpitData.vram_breakdown, or None to fall back to the
        plain used/total card (nothing serving / parse failed)."""
        import time as _t

        self._vram = vram or None
        self._vram_at = _t.monotonic() if self._vram else 0.0
        names = [d.get("device", "") for d in (self._vram or {}).get("devices", [])]
        if self._vram_view != "estate" and self._vram_view not in names:
            self._vram_view = "estate"
        self._render_card()

    def cycle_vram_view(self) -> None:
        """[G] — estate-wide -> per-GPU -> back, over the devices the log named."""
        names = [d.get("device", "") for d in (self._vram or {}).get("devices", [])]
        if not names:
            return
        order = ["estate"] + names
        i = order.index(self._vram_view) if self._vram_view in order else 0
        self._vram_view = order[(i + 1) % len(order)]
        self._render_card()

    def update_from_state(self, state: EstateState, *, as_of: str = "") -> None:
        self._last_state = state
        self._last_as_of = as_of
        self._render_card()

    def _vram_lines(self) -> list[str]:
        """The #1118 breakdown block: aggregate across devices by default,
        one card's slice after [G] cycles to it.  Empty when there is no
        split (degrades to the plain used/total card)."""
        vram = self._vram or {}
        devices = vram.get("devices") or []
        if not devices:
            return []
        import time as _t

        age_min = max(0, int((_t.monotonic() - self._vram_at) // 60))
        clamped = any("staler than the card" in w for w in vram.get("warnings", []))
        lines: list[str] = []

        def _dev_row(d: dict) -> None:
            title = f"VRAM split · {self._vram_view}"
            lines.append(f"[bold]{title}[/bold]")
            if d.get("used") is not None and d.get("total"):
                pct = int(d["used"] / d["total"] * 100)
                lines.append(
                    f"  used     {_human_gb(int(d['used']) * 1024 * 1024)} / "
                    f"{_human_gb(int(d['total']) * 1024 * 1024)} ({pct}%)")
            for label in ("model", "pool", "compute", "kv", "state"):
                v = d.get(label)
                if v is not None:
                    lines.append(f"  {label:<8} {_human_gb(int(v) * 1024 * 1024)}")
            raw = d.get("unaccounted")
            if raw is not None:
                # Never a negative `other`: the parser clamps, and the rail
                # clamps again defensively; "≥" marks the clamp.
                shown = max(0, int(raw))
                ge = "≥ " if (int(raw) < 0 or clamped) else ""
                lines.append(f"  other    {ge}{_human_gb(shown * 1024 * 1024)} ⚠")
            lines.append(f"[dim]  split from boot log · {age_min}m old · \\[G] cycle[/dim]")

        if self._vram_view == "estate":
            agg: dict[str, float] = {}
            used = total = 0
            for d in devices:
                for k in ("model", "pool", "compute", "kv", "state"):
                    if d.get(k) is not None:
                        agg[k] = agg.get(k, 0.0) + d[k]
                if d.get("used") is not None and d.get("total"):
                    used += int(d["used"])
                    total += int(d["total"])
            other = sum(max(0, d.get("unaccounted") or 0) for d in devices)
            agg_row = dict(agg)
            agg_row["device"] = "estate"
            agg_row["unaccounted"] = other
            agg_row["used"] = used
            agg_row["total"] = total
            _dev_row(agg_row)
        else:
            d = next((x for x in devices if x.get("device") == self._vram_view), None)
            if d is not None:
                _dev_row(d)
        if clamped:
            lines.append("[dim]  ⚠ components exceed the live total — split is from a staler boot log[/dim]")
        if vram.get("warnings"):
            # Full text -- Textual wraps to the rail width; a 60-char slice
            # chopped the moe-cache warning mid-sentence.
            for w in vram.get("warnings", []):
                lines.append(f"[dim]  ⚠ {w}[/dim]")
        return lines

    def _render_card(self) -> None:
        state, as_of = self._last_state, self._last_as_of
        lines: list[str] = ["[bold]Estate[/bold]", ""]
        if state is None:
            # set_vram_split before the first estate poll: breakdown-only card
            # (nothing else is known yet).
            self.update("\n".join(lines + self._vram_lines()))
            return
        # A2/N2: a READ error (docker / nvidia-smi failure) shows as a distinct
        # red line at the top of the rail — the always-visible card must not
        # quietly read as a healthy idle rig when the read actually failed.
        err = (getattr(state, "error", "") or "").strip()
        if err:
            # MUST-FIX 3: render the ACTUAL error text (truncated to the part
            # before " — "), NOT a hardcoded "docker unreachable".  state.error
            # has two producers — a docker failure ("docker unreachable — …") AND
            # a detect failure ("detect failed: …", docker fine) AND an nvidia-smi
            # failure — so the literal "docker unreachable" mislabels the others.
            lines.append(f"[red]⚠ {_error_headline(err)}[/red]")
            lines.append("")
        for i in (0, 1):
            gpu = next((g for g in (state.gpus or []) if getattr(g, "index", -1) == i), None)
            if gpu is None:
                continue
            used = getattr(gpu, "mem_used_mib", 0) / 1024
            total = (getattr(gpu, "mem_total_mib", 0) or 1) / 1024
            pct = int(used / total * 100) if total else 0
            filled = max(0, min(10, round(pct / 10)))
            color = "green" if pct < 80 else "yellow" if pct < 95 else "red"
            bar = f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (10 - filled)}[/dim]"
            lines.append(f"{bar} GPU{i} {used:.0f}/{total:.0f}G")
        # c3 estate bar: the serving target's KV pool, from the SAME estate
        # poll (health.sh parses the engine log's "GPU KV cache usage" line →
        # doctor.kv_pool_pct).  Honest "—" when the poll couldn't read it
        # (engine down / non-vLLM / no recent log line) — never a guess.
        dr = state.doctor
        if dr.kv_pool_pct is not None:
            lines.append(f"[dim]kv pool {dr.kv_pool_pct}%[/dim]")
        else:
            lines.append("[dim]kv pool —[/dim]")

        # #1118 -- the VRAM component split, parsed from the serving
        # container's boot log on a long stride.  Aggregate by default; [G]
        # collapses to one card.  Degrades to the plain used/total card when
        # there is no split (non-llama engine, nothing serving, parse failed).
        lines += self._vram_lines()
        lines.append("")
        if state.matched_slug:
            # F9: a port/substring registry match is a SHAPE guess, not a verified
            # identity — a brought model on a sibling's port masquerades as the
            # sibling otherwise.  Lead with the PROBED served id + 👤 badge and
            # demote the slug to "shape"; only an exact-container match may claim
            # the slug as the identity.
            _conf = (getattr(state.target, "match_confidence", "") or "") if state.target is not None else ""
            _served = (getattr(state.target, "model", "") or "").strip() if state.target is not None else ""
            if _conf == "shape":
                lines.append(f"model   {_served or state.matched_slug} 👤")
                if _served:
                    lines.append(f"[dim]shape   {state.matched_slug}[/dim]")
            else:
                lines.append(f"model   {state.matched_slug}")
        elif state.target is not None and getattr(state.target, "model", ""):
            lines.append(f"model   {state.target.model}")
        if dr.reachable:
            glyph = "[green]●[/green]" if dr.serving else "[yellow]○[/yellow]"
            lines.append(f"{glyph} {dr.summary}")
            # F3: the endpoint, compactly (the rail is ~30 cols — the FULL URL
            # lives on the Orchestration serving card; [u] copies it anywhere).
            _port = getattr(state.target, "host_port", 0) or 0
            if _port:
                lines.append(f"[dim]api :{_port}/v1 · \\[u] copy[/dim]")
        elif dr.booting:
            lines.append("[yellow]⏳[/yellow] booting…")
        else:
            lines.append("[red]○[/red] not reachable")
        # A3: stamp the freshness so the always-visible card is honest between
        # the periodic polls ("as of <Nm/Ns ago>").
        if as_of:
            lines.append("")
            lines.append(f"[dim]as of {as_of}[/dim]")
        self.update("\n".join(lines))


class HostStatsRail(Static):
    """FIX 3 — host disk + RAM usage in the LEFT RAIL (the "estate column").

    The maintainer's directive: "host repo/models disk and ram usage was meant to
    show in the estate column on the left but appears in the Orchestration tab."
    B5 rendered these into ``#disk-rail`` INSIDE the Orchestration sub-tab; this
    widget moves them to the global left rail (below RailStatus) where they persist
    across Run/Operate/Validate.  Telemetry is still FETCHED only on the Operate
    (mode-1) tick (no new subprocess churn elsewhere); the rail simply shows the
    last-known values — host disk/RAM move slowly, matching RailStatus's
    persist-last-state pattern.

    The bar-rendering math is the SAME as the former orch-pane ``_populate_disk_rail``
    (moved verbatim, not rewritten) so the disk/RAM bars are pixel-identical."""

    PLACEHOLDER = "[bold]Host[/bold]\n[dim]reading disk / RAM…[/dim]"

    def __init__(self, **kwargs):
        super().__init__(self.PLACEHOLDER, **kwargs)

    def populate_telemetry(self, tel: EstateTelemetry) -> None:
        """Render the disk bars (repo + /mnt/models) and the RAM line into the rail.

        A read failure surfaces an honest cue (the B2 "A2" rule) rather than a
        silent false-zero."""
        lines: list[str] = ["[bold]Host[/bold]"]

        def _bar_markup(pct: int) -> str:
            color = "green" if pct < 80 else "yellow" if pct < 95 else "red"
            full = max(0, min(10, round(pct / 100 * 10)))
            return f"▕[{color}]{'█' * full}[/{color}][dim]{'░' * (10 - full)}[/dim]▏"

        bar_lines: list[str] = []
        for d in tel.disks or []:
            bar_lines.append(
                f"[bold]{d.mount_label:<7}[/bold] {_bar_markup(d.pct)} "
                f"{d.pct:>3}%  {_human_gb(d.used)}/{_human_gb(d.total)}"
            )
        ram = tel.ram
        if ram and ram.total > 0 and not ram.error:
            bar_lines.append(
                f"[bold]{'RAM':<7}[/bold] {_bar_markup(ram.pct)} "
                f"{ram.pct:>3}%  {_human_gb(ram.used)}/{_human_gb(ram.total)}"
            )
        elif ram and ram.error:
            bar_lines.append(f"[dim]RAM: {ram.error}[/dim]")
        if not tel.disks and not (ram and ram.total > 0):
            # Honest failure cue — never a silent blank/false-zero (A2 rule).
            err = (tel.error or "host telemetry unavailable").strip()
            self.update(f"[bold]Host[/bold]\n[dim]{err}[/dim]")
            return
        if tel.error and (not tel.disks or (ram and ram.error)):
            bar_lines.append(f"[dim]⚠ {tel.error}[/dim]")
        self.update("\n".join(lines + bar_lines))


class ModeSwitcher(Static):
    """Left-rail mode selector — the 1/2 digit bindings still jump modes
    directly, AND (BUG 2) the widget is now keyboard-navigable: it is a focus
    stop (the FIRST stop in the Tab chain, being first in the left-rail DOM), and
    when FOCUSED its arrow keys switch the active mode.

    Focus model (vertical: Modes (rail) ↕ tab bar ↕ list):
      • Focusable with a VISIBLE focus style (the :focus accent border below).
      • ``↑``/``↓`` SELECT the active mode (prev / next visible mode), clamped to
        the modes VISIBLE on the current surface (the lean view has one mode, so
        ↑/↓ are inert there).  Focus STAYS on the ModeSwitcher so the user can keep
        arrowing.  Switching reuses the app's real mode-switch path so content +
        highlight + bindings update exactly as 1/2 do.
      • ``→`` (and ``Enter`` / ``Tab``) DESCEND into the selected mode's content —
        "go operate the mode you picked".  ``→``/``Enter`` route to descend; ``Tab``
        descends via the natural focus chain to the tab bar.
      • ``←`` is INERT (round-4 — left/right are no longer mode-switchers).
    The arrows act ONLY while the ModeSwitcher is focused (key events reach the
    focused widget first), so they never leak to the app from a list/tab bar."""

    # BUG 2 — a focus stop (and the FIRST one: it is first in the left-rail DOM).
    can_focus = True

    DEFAULT_CSS = """
    ModeSwitcher {
        width: 1fr;
        height: auto;
        border: solid $primary;
        padding: 0 1;
    }
    /* BUG 2 — a VISIBLE focus ring so the Modes rail is an obvious focus stop
       (focus must never be stranded invisibly). */
    ModeSwitcher:focus, ModeSwitcher:focus-within {
        border: solid $accent;
    }
    ModeSwitcher .mode-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    ModeSwitcher .mode-item {
        color: $text;
    }
    ModeSwitcher .mode-item-active {
        color: $accent;
        text-style: bold;
    }
    ModeSwitcher .mode-action-hint {
        color: $text-muted;
        margin-top: 1;
    }
    ModeSwitcher .mode-hidden {
        display: none;
    }
    """

    def __init__(self, *, surface: str = "producer", **kwargs):
        super().__init__("", **kwargs)
        self._active = 0
        # Surface-aware (2-mode merge — inverted default): the FULL/default
        # ("producer") surface renders BOTH modes (Run & Operate + Bring &
        # Validate); the LEAN ("consumer") surface renders only mode 0.  Both mode
        # Labels are always composed; the lean surface just HIDES the producer-only
        # second (.mode-hidden) so the runtime [C] lean toggle can show it again
        # without an async re-mount (set_surface flips the class only).
        self._surface = surface if surface in ("consumer", "producer") else "producer"

    @property
    def _modes(self) -> list[tuple[str, str]]:
        """The modes VISIBLE for this surface — BOTH on the full/default surface,
        only the merged Run & Operate on the lean surface.  (Both Labels are always
        mounted; this is the visible slice — see set_surface.)"""
        return list(MODES) if self._surface == "producer" else list(MODES[:1])

    def compose(self) -> ComposeResult:
        yield Label("Modes", classes="mode-title")
        # Always compose BOTH mode Labels; hide the producer-only second on the
        # lean surface so the runtime [C] toggle can reveal it class-only.
        for i, (name, digit) in enumerate(MODES):
            classes = "mode-item-active" if i == 0 else "mode-item"
            if i >= len(self._modes):
                classes += " mode-hidden"
            yield Label(f"▸ {name} [{digit}]" if i == 0 else f"  {name} [{digit}]",
                        id=f"mode-{i}", classes=classes)
        yield Label(f"⏎ {PRIMARY_ACTIONS[0]}", id="mode-action-hint",
                    classes="mode-action-hint")

    def set_active(self, index: int) -> None:
        self._active = index
        for i, (name, digit) in enumerate(MODES):
            try:
                lbl = self.query_one(f"#mode-{i}", Label)
                lbl.remove_class("mode-item-active")
                lbl.add_class("mode-item")
                if i == index:
                    lbl.remove_class("mode-item")
                    lbl.add_class("mode-item-active")
                    lbl.update(f"▸ {name} [{digit}]")
                else:
                    lbl.update(f"  {name} [{digit}]")
            except Exception:
                pass
        try:
            self.query_one("#mode-action-hint", Label).update(
                f"⏎ {PRIMARY_ACTIONS[index]}"
            )
        except Exception:
            pass

    def set_surface(self, surface: str) -> None:
        """Re-render the rail for a runtime surface change (the [C] lean toggle).

        The full/default ("producer") surface shows BOTH modes; the lean
        ("consumer") surface shows only the merged Run & Operate.  Both mode Labels
        are always mounted, so this is a pure class flip — show/hide the
        producer-only second Label via ``.mode-hidden`` (no async re-mount, which
        raced the pilot under the headless harness)."""
        new = surface if surface in ("consumer", "producer") else "producer"
        if new == self._surface:
            return
        self._surface = new
        for i in range(len(MODES)):
            try:
                lbl = self.query_one(f"#mode-{i}", Label)
                if i >= len(self._modes):
                    lbl.add_class("mode-hidden")
                else:
                    lbl.remove_class("mode-hidden")
            except Exception:
                pass

    # BUG 2 — keyboard navigation while the ModeSwitcher is focused.  Handled in
    # the widget's OWN on_key so these arrows reach the app ONLY when this widget
    # holds focus (a focused widget sees key events first); when focus is on a
    # list / tab bar / Input / Select / modal the app's existing arrow model runs
    # unchanged.
    def on_key(self, event) -> None:
        key = event.key
        # Maintainer round-4 — the Modes arrow map is now AXIS-SPLIT:
        #   ↑/↓  → SELECT the active mode (prev / next visible mode), clamped.
        #          Focus STAYS here so the user can keep arrowing.
        #   →    → DESCEND into the selected mode's content (Enter alias).
        #   ←    → INERT (consumed so it doesn't leak, but does nothing).
        # The old behaviour switched the mode on ←/→ too — removed: in Modes you
        # pick with ↑/↓ and step INTO the flow with → (or Enter / Tab).
        if key in ("up", "down"):
            visible = len(self._modes)
            # LEAN surface (one visible mode) → arrows are inert (nothing to switch).
            if visible <= 1:
                event.stop()
                event.prevent_default()
                return
            delta = -1 if key == "up" else 1
            target = self._active + delta
            if target < 0 or target >= visible:
                # Clamp: already at the first/last visible mode → no-op.
                event.stop()
                event.prevent_default()
                return
            event.stop()
            event.prevent_default()
            # Reuse the app's REAL mode-switch path so content + highlight +
            # bindings update exactly as the 1/2 digit keys do, then re-home focus
            # on the ModeSwitcher (the switch focuses the mode's primary widget).
            app = self.app
            switch = getattr(app, "_switch_mode_keep_modes_focus", None)
            if switch is not None:
                switch(target)
            return
        # ← is INERT — consumed (so it never leaks to the app) but does nothing.
        if key == "left":
            event.stop()
            event.prevent_default()
            return
        # → (right) and Enter both DESCEND into the selected mode's content (Tab
        # also descends via the natural focus chain — the tab bar is the next
        # focusable).  ↓ is NOT overloaded to exit downward (it switches mode above).
        if key in ("right", "enter"):
            event.stop()
            event.prevent_default()
            app = self.app
            descend = getattr(app, "_descend_from_modes", None)
            if descend is not None:
                descend()
            return


# ── Keyboard-traversable footer (#5) ───────────────────────────────────────────────


class FocusableFooter(Footer):
    """The main-screen footer — a HINT BAR, deliberately OUT of the Tab focus chain.

    Stock ``Footer`` is ``can_focus_children=False`` and its ``FooterKey`` items
    are mouse-only (``on_mouse_down`` → ``simulate_key``).  An earlier batch made
    every footer key Tab-focusable so a keyboard user could Tab onto a footer
    affordance — but footer keys render NO visible focus ring, so Tab-stepping
    through ~10 of them created an invisible-focus black hole between the tab bar
    and the lists.  The footer's actions are already reachable via their
    advertised HOTKEYS (app/screen BINDINGS, independent of footer focus) and via
    mouse click (stock ``Footer`` behaviour), so footer keys add no value to the
    Tab chain.  We therefore keep the stock ``can_focus_children=False`` and do
    NOT mark any ``FooterKey`` focusable — Tab cycles only the VISIBLE, meaningful
    stops (the tab bar + the active list).

    Recompose guard (retained): the stock Footer recomposes on EVERY
    ``bindings_changed`` signal, even when the DISPLAYED key set is unchanged
    (e.g. a pure focus move between tables re-fires the signal).  We suppress the
    redundant rebuild when the displayed binding signature (the ordered
    (key, action, enabled) tuples) is UNCHANGED — a real mode/context change
    flips the signature and DOES recompose, so the footer re-renders correctly;
    only no-op rebuilds are skipped."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._last_binding_sig: Optional[tuple] = None

    def _binding_signature(self) -> tuple:
        try:
            active = self.screen.active_bindings
        except Exception:
            return ()
        # `description` is part of the signature: the footer RENDERS it, so a
        # recompose-suppression that ignored it made every `_relabel_binding`
        # invisible whenever the visible key set was unchanged (③ Gate kept
        # showing "⏎ Serve" from ② Serve indefinitely, and Doctor's ⏎ label could
        # not follow the ↑/↓ selection at all).
        return tuple(
            (binding.key, binding.action, enabled, binding.description)
            for (_node, binding, enabled, _tooltip) in active.values()
            if binding.show
        )

    def compose(self) -> ComposeResult:
        # Snapshot the signature we are composing for, so bindings_changed can
        # skip a redundant recompose that wouldn't change the rendered key set.
        self._last_binding_sig = self._binding_signature()
        yield from super().compose()

    def bindings_changed(self, screen) -> None:
        # Only recompose when the DISPLAYED key signature actually changed; a pure
        # focus move (which also fires this signal) leaves the signature identical
        # and must not trigger a rebuild.  A genuine mode/context change flips the
        # signature → super().bindings_changed runs → footer re-renders correctly.
        self._bindings_ready = True
        if self._binding_signature() == self._last_binding_sig:
            return
        super().bindings_changed(screen)


# ── Command palette (N6) ──────────────────────────────────────────────────────────


# N6: the user-facing actions exposed in the Textual command palette (Ctrl+P).
# Each entry is (action_method, title, help) — title is what the user fuzzy-types,
# help is the secondary line.  These invoke the SAME ``action_*`` methods the key
# bindings call, so the palette is a discoverability layer, never a parallel code
# path.  Producer-only actions (``_palette_is_producer_only``) are FILTERED OUT on
# the consumer surface — the palette respects the same surface gate as
# ``check_action`` (no producer action runnable on the consumer surface).  Mode-
# gated actions stay listed: invoking one out of its mode no-ops EXACTLY as the
# binding does (the ``action_*`` methods guard internally on ``_active_mode``), so
# the palette behaviour is consistent with the keyboard.
_PALETTE_COMMANDS: tuple[tuple[str, str, str], ...] = (
    # Always-on navigation / global verbs.
    ("mode_run", "Run & Operate mode", "Catalog · Orchestration · Containers · Doctor"),
    ("mode_operate", "Operate (Orchestration tab)", "Jump to the live estate in the merged mode"),
    ("mode_validate", "Bring & Validate mode", "Producer lane ① Bring → ⑤ Promote"),
    ("toggle_contribute", "Toggle lean view", "Hide / restore the Bring & Validate mode"),
    ("toggle_rail", "Toggle left rail", "Collapse / restore Modes + Estate rail"),
    ("copy_context", "Copy current view", "Copy the highlighted slug / open report / selection to the clipboard (\\[Y])"),
    ("settings", "Settings (model dir · HF token)", "Edit where weights download to + the HuggingFace token (\\[S])"),
    ("refresh", "Refresh", "Re-read the live data layer for the active mode"),
    ("help", "Help", "Show the keybindings + phase help overlay"),
    # Run & Operate · Catalog tab.
    ("primary_action", "Serve selected / primary action", "⏎ — serve the selected slug (reconcile-gated)"),
    ("explain", "Explain selected slug", "Catalog — detail + cross-rig benchmarks"),
    ("catalog_weights", "Weights folders…", "Catalog — where the selected slug's weights are, who shares them, and remove them (\\[W])"),
    ("launch_settings", "Launch settings…", "Catalog — see and change what the selected slug's next launch uses (\\[E])"),
    ("steering", "Steering vectors…", "Catalog — a QEngine slug's steering vectors: use, turn off, download, remove (\\[V])"),
    ("model_info", "Model info", "Catalog — metadata popup for the selected slug (\\[i])"),
    ("filter_catalog", "Filter catalog", "Catalog — filter by slug / engine / status"),
    ("toggle_catalog_model", "Model scope (Catalog)", "Catalog — narrow to one model (\\[\\] dropdown)"),
    ("catalog_columns", "Catalog columns…", "Catalog — show/hide + reorder columns (\\[|] · persisted)"),
    ("toggle_catalog_deprecated", "Show/hide deprecated", "Catalog — reveal 🗑️ deprecated, hardware-incompatible and needs-more-GPUs slugs (hidden by default)"),
    ("toggle_catalog_downloaded", "Show only downloaded", "Catalog — narrow to slugs whose weights are already on disk (on by default; remembered)"),
    ("copy_endpoint", "Copy the serving API URL", "Run & Operate — copy http://<lan>:<port>/v1 for your agent/client (no auth by default)"),
    ("optimize_card", "Optimize for my card", "Catalog — kv-calc recommendations (advisory, gated apply)"),
    # Run & Operate · Orchestration / Containers / Doctor tabs.
    ("serving_stop", "Stop this model", "Orchestration — stop JUST the serving container (gated)"),
    ("serving_restart", "Restart serving", "Orchestration — restart the serving container (gated)"),
    ("serving_switch", "Switch model", "Orchestration — flip to the Catalog tab to pick another"),
    ("estate_off", "Stop ALL (estate down)", "Orchestration — tear down the whole estate (gated)"),
    ("new_pod", "New pod…", "Orchestration — compose a new pod (model + GPU set), fit-checked + gated"),
    ("power_cap", "Power cap…", "Orchestration — power-cap menu: default 230W / clear / custom W (gated)"),
    ("power_cap_sweep", "Power cap sweep", "Doctor — sweep power caps + bench at each (gated)"),
    ("container_logs", "Container logs", "Containers — stream the selected container's logs"),
    ("container_follow", "Container log follow", "Containers — \\[f] arm/pause the live log tail for the selected container"),
    ("doctor_rerun", "Re-run Doctor health", "Doctor — re-run the live health read (read-only)"),
    ("doctor_verify", "Verify serving", "Doctor — send a test query to the model (verify.sh · read)"),
    ("doctor_verify_full", "Verify-full battery", "Doctor — functional battery (verify-full.sh · ~1-2 min · read)"),
    ("full_report", "Full system report (report.sh --full)", "Doctor / ③ Gate — ~43-min battery (uses the serving GPUs · gated)"),
    ("bootlog_solve", "Boot-log KV back-solve", "③ Gate — classify the serving container's boot log vs the kv-calc prediction (\\[K] · read)"),
    # Share-back (consumer-resident — NOT producer-gated).
    ("rig_report", "Rig report", "Paste-ready rig/bench snapshot (read · no network)"),
    ("submit_bench", "Submit bench", "Submit the latest benched result (gated · never auto)"),
    ("report_problem", "Report a problem", "Paste-ready issue from the failure context (read)"),
    # Producer lane (Bring & Validate) — filtered out on the lean surface.
    ("serve_untested", "Serve untested (② Serve)", "Producer lane — generate a compose + serve it untested"),
    ("measure_vs_bar", "Compare vs catalog bar (④ Measure)", "Producer lane — read · flags protocol"),
    ("evaluate_target", "Evaluate running target", "Producer lane — c3t evaluate (confirm-gated · runs against the serving model)"),
    ("promote_catalog", "Promote this model (⑤)", "Producer lane — scaffold the registry entry; the write is confirm-gated"),
    ("search_hf", "Search Hugging Face repos (① Bring)", "Producer lane — search HF and fill the repo field (\\[f])"),
)

# The producer-only subset — kept in sync with ``CockpitApp._PRODUCER_ONLY`` (a
# guard test asserts the two agree).  Used to FILTER the palette on consumer.
_PALETTE_PRODUCER_ONLY: frozenset[str] = frozenset({
    "search_hf", "mode_validate", "promote_catalog", "evaluate_target",
    "serve_untested", "measure_vs_bar", "bootlog_solve",
})

# Single source of truth: each mode-level tab → the CSS id of its PRIMARY content
# list (the DataTable focus descends into / ascends out of).  The single map read
# by ALL THREE focus consumers — tab-activation focus (on_tabbed_content_tab_activated),
# mode-switch focus (_focus_mode_primary via _primary_list_for_active_tab), and the
# arrow-key focus-descent actions (action_descend_to_content / action_ascend_to_tabbar)
# — so the tab→list association never drifts.  Tabs absent from this map have NO primary
# list (mode 0 · Doctor; lane ① Bring / ② Serve / ⑤ Promote) — descend is a no-op
# there and there is nothing to ascend from.
_TAB_PRIMARY_LIST: dict[str, str] = {
    "tab-catalog":       "#catalog-table",
    "tab-run":           "#run-ladder-table",
    "tab-evidence":      "#evidence-table",
    "tab-orchestration": "#scene-table",
    "tab-containers":    "#containers-table",
}
# Doctor deliberately has NO entry above: _TAB_PRIMARY_LIST is the map of primary
# DATATABLES and is shared with the ↓ descend / ↑ ascend gates, which need a list.
# Doctor's scroll container is focused on tab activation instead (see
# on_tabbed_content_tab_activated) so ↓/PgDn work on its overflowing page.
# Operate · Doctor — the six check cards, in the order `compose` yields them.
# ONE source of truth for three things that must never drift apart: the ↑/↓
# navigation order, the ⏎ dispatch target, and the footer label.  A card added to
# `DoctorPane.compose` without a row here is unreachable by keyboard; a row here
# without a card raises on selection.  `test_doctor_registry_matches_compose_order`
# asserts both directions against the rendered DOM.
_DOCTOR_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("doctor-card-health",     "doctor_rerun",      "Re-run health"),
    ("doctor-card-verify",     "doctor_verify",     "Verify serving"),
    ("doctor-card-verifyfull", "doctor_verify_full", "Verify-full"),
    ("doctor-card-report",     "rig_report",        "Rig report"),
    ("doctor-card-fullreport", "full_report",       "Full report"),
    ("doctor-card-sweep",      "power_cap_sweep",   "Cap sweep"),
)

_TAB_FOCUS_FALLBACK: dict[str, str] = {
    "tab-doctor": "#doctor-scroll",
}


class CockpitCommands(Provider):
    """N6 — fuzzy command-palette provider for the cockpit's user-facing actions.

    Surface-gated: producer-only actions are NOT offered on the consumer surface
    (mirrors ``CockpitApp._PRODUCER_ONLY`` / ``check_action``'s surface gate).
    Selecting a command dispatches the SAME ``action_*`` method the key binding
    would — so the palette is a pure discoverability layer.
    """

    def _available(self) -> list[tuple[str, str, str]]:
        app = self.app
        producer = getattr(app, "_surface", "consumer") == "producer"
        out: list[tuple[str, str, str]] = []
        for action, title, help_text in _PALETTE_COMMANDS:
            if not producer and action in _PALETTE_PRODUCER_ONLY:
                continue
            out.append((action, title, help_text))
        return out

    def _run(self, action: str):
        app = self.app

        def _do() -> None:
            method = getattr(app, f"action_{action}", None)
            if method is not None:
                method()

        return _do

    async def discover(self) -> Hits:
        """Surface a sensible default set when the palette opens (no query yet)."""
        for action, title, help_text in self._available():
            yield DiscoveryHit(title, self._run(action), help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for action, title, help_text in self._available():
            score = matcher.match(title)
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(title),
                    self._run(action),
                    help=help_text,
                )


# ── Main application ──────────────────────────────────────────────────────────────

# Footer width policy (#16): at/above this many columns the footer shows the
# redundant global keys (r Refresh · S Settings); below it they are hidden so the
# pane's own context key is not the one that gets clipped.  120 is the width at
# which the WORST case — Doctor, the only pane with two context keys ("v Verify
# serving" + "y Re-run health") — still fits alongside them; at 100 it did not.
_FOOTER_WIDE_COLS = 120

# Containers log-follow (\\[f]) — docker-logs poll cadence while armed.  2s is
# imperceptible for a log tail and keeps the read-runner calls cheap.
_LOG_FOLLOW_PERIOD = 2.0
# Display-model cap for the follow pane — mirrors LivePane's own 2000-line
# [Y]-copy buffer cap so a log-spammy container can't grow the model without
# bound (the pane re-render trims to this too).
_LOG_FOLLOW_ENTRIES_MAX = 2000


class CockpitApp(App):
    """club3090 serve cockpit — both modes (Run & Operate · Bring & Validate) wired to the live data layer."""

    TITLE = "club3090 cockpit"
    # "wired" was a development artefact (it meant "the data layer is connected
    # now"), shown to every user in the header forever. Say something the reader
    # can use instead.
    SUB_TITLE = "local LLM cockpit"

    # N6 — register the cockpit's action provider alongside Textual's built-in
    # system commands so Ctrl+P fuzzy-searches our verbs too.
    COMMANDS = App.COMMANDS | {CockpitCommands}

    BINDINGS = [
        Binding("q", "quit", "Quit", show=True),
        Binding("question_mark", "help", "Help", show=True),
        # r / S are width-gated in the footer by _apply_footer_width_policy:
        # shown at >= _FOOTER_WIDE_COLS, hidden below it.  See that method.
        Binding("r", "refresh", "Refresh", show=True),
        # Sub-tab cycle — shown when the mode has sub-tabs (check_action gates).
        # Both brackets show=True so [ and ] are symmetric in the footer (the
        # old show=False hid [ while ] was visible — an unexplained asymmetry).
        Binding("left_square_bracket", "prev_subtab", "Prev tab", show=True),
        Binding("right_square_bracket", "next_subtab", "Next tab", show=True),
        # Arrow-key focus descent (keyboard-nav enhancement):
        #   [down] on the tab bar → descend INTO the active tab's primary list.
        #     A NON-priority binding: the tab bar (ContentTabs) does NOT consume
        #     `down`, so the key bubbles to this app binding; the DataTable DOES
        #     consume `down` for its row cursor, so when focus is already on the
        #     list this binding's check_action returns falsey and the list keeps it.
        #   [up] at row 0 of a primary list → ascend back UP to the tab bar.
        #     PRIORITY so it's checked BEFORE the focused DataTable (which consumes
        #     `up` even at row 0).  check_action returns True ONLY at cursor_row==0
        #     on a primary list; above row 0 it's inert → the DataTable moves the
        #     cursor up as normal.  (Same priority+check_action shape the confirm
        #     modal uses for enter/f.)
        Binding("down", "descend_to_content", show=False),
        Binding("up", "ascend_to_tabbar", show=False, priority=True),
        # #8 — collapse / restore the left rail (Modes + Estate) so the content
        # area uses the full terminal width.  Always-on (no mode/surface gate).
        Binding("full_stop", "toggle_rail", "Rail", show=False),
        # Batch 4 — [Y] yank the contextually-relevant text to the system clipboard
        # (DataTable cells can't be drag-selected — ALLOW_SELECT is False — so a
        # context-aware copy is the reliable path).  shift+←/→ page-scroll a wide
        # table horizontally (faster than the per-column ←/→ cursor).
        Binding("Y", "copy_context", "Copy", show=False),
        Binding("shift+left", "hscroll_left", "Scroll ◀", show=False),
        Binding("shift+right", "hscroll_right", "Scroll ▶", show=False),
        # Download UX — [S] edit the model dir + HF token (where weights are
        # fetched to / gated-repo auth).  Always-on, persisted.  show=True: it's a
        # setup prerequisite for downloads, so it earns a permanent footer slot —
        # the "press [S]" banner only appears when the model dir is MISSING, which
        # leaves it invisible on a rig where the dir is already set.
        Binding("S", "settings", "Settings", show=True),
        # Context-sensitive — check_action enables/shows them only in the right mode.
        Binding("slash", "filter_catalog", "Filter", show=False),
        Binding("backslash", "toggle_catalog_model", "Model", show=False),
        Binding("h", "toggle_catalog_deprecated", "Deprecated", show=False),
        # #963 — [w] narrow the catalog to slugs whose weights are already on disk.
        Binding("w", "toggle_catalog_downloaded", "Downloaded", show=False),
        # #724 — [|] catalog column picker (show/hide + reorder, persisted).
        Binding("vertical_line", "catalog_columns", "Columns", show=False),
        Binding("u", "copy_endpoint", "API URL", show=False),
        Binding("e", "explain", "Explain", show=False),
        # #1814 — [W] the selected slug's weights folders (and removing them).
        Binding("W", "catalog_weights", "Weights", show=False),
        # #1465 — [E] Launch settings for the selected slug: e explains a slug,
        # E edits what its next launch uses (the switch.sh --set twin).
        Binding("E", "launch_settings", "Launch settings", show=False),
        # [V] a QEngine slug's steering vectors. Shares its key with Doctor's
        # verify-full: disjoint tabs (_CONTEXT_KEYS), like the two [v]s.
        Binding("V", "steering", "Steering", show=False),
        # [i] model-info popup (C6) — local-data metadata modal, sibling of Explain.
        Binding("i", "model_info", "Model info", show=False),
        # 2-mode merge: [1] = merged Run & Operate, [2] = Bring & Validate lane.
        # The footer renders global keys FIRST, so on a 100-120 col terminal the
        # only keys that DIFFER per screen — the context ones (⏎, s, D, k, v) —
        # were the ones clipped off the right edge. The Modes rail two inches to
        # the left already teaches 1/2 permanently, so they do not need a second
        # permanent home in the scarcest space on screen. Still bound, just not
        # spending footer width.
        Binding("1", "mode_run", "Run & Operate", show=False),
        Binding("2", "mode_validate", "Bring & Validate", show=False),
        # Footer description is rewritten live by `_sync_footer_labels` (Fit-check /
        # Serve / Launch step / …) — "Select" is only the class default.
        #
        # show=False DELIBERATELY.  A focused DataTable declares its own
        # `enter → select_cursor (show=False)`, and the deepest focused node
        # wins the footer — so ⏎ silently vanished from the footer on every
        # table-focused pane, which is the BOOT state of Catalog, Orchestration
        # and ③ Gate.  The key itself always worked (RowSelected routes to
        # `action_primary_action`); only the advertisement was inconsistent,
        # present in some panes and absent in others for the same key.
        #
        # Rather than fight DataTable for the slot in the four primary tables,
        # ⏎ is advertised in ONE consistent place instead: `#mode-action-hint`
        # in the Modes rail, which `_sync_footer_labels` already writes with the
        # SAME computed label ("⏎ Serve", "⏎ Fit-check", "⏎ Re-run health"), plus
        # each pane's own hint line.  That is honest in every pane and frees
        # ~14 columns of footer at 80 wide, where the footer is the scarcest
        # space on screen.  `_relabel_binding` is still useful: it keeps the
        # command-palette/tooltip text truthful.
        Binding("enter", "primary_action", "Select", show=False),
        # Operate · Containers — logs (read) + restart/stop (gated writes).
        # [s] is context-sensitive: restart (Containers) · Continue → ② Serve
        # (① Bring) · submit (④ Measure) — routed in action_s_key; description
        # rewritten by `_sync_footer_labels`.  show=True so check_action can surface
        # it when the action is live (phase 1.3).
        Binding("l", "container_logs", "Logs", show=False),
        # [f] = log-follow toggle (Containers tab).  The modal force-start 'f' lives on the staged-write modal screen, which owns its keys — no conflict.
        Binding("f", "container_follow", "Follow", show=False),
        Binding("s", "s_key", "Restart / Submit", show=True),
        Binding("x", "container_stop", "Stop", show=False),
        Binding("X", "container_rm", "Remove", show=False),
        # Operate · Orchestration — stop all (estate down, gated write).
        Binding("o", "estate_off", "Stop all", show=False),
        Binding("N", "new_pod", "New pod", show=False),
        # Operate · Orchestration — power-cap menu (default / clear / custom W).
        Binding("c", "power_cap", "Power cap", show=False),
        # [c] view the compose behind the focused thing. A SECOND `c`, gated to a
        # disjoint (mode, tab) set from power_cap above — the same dual-binding
        # idiom v/k/f/D/w already use. Orchestration keeps power-cap; everywhere
        # a compose is identifiable, `c` opens it.
        Binding("c", "view_compose", "View compose", show=False),
        # Operate · Doctor — power-cap sweep (heavy A/B bench; gated rig write).
        Binding("w", "power_cap_sweep", "Cap sweep", show=False),
        # Operate · Containers / Validate — context-sensitive read keys.
        Binding("t", "context_t", "Top / Sort", show=False),
        # Phase 5 — the three v2 hooks:
        #   [v] Evaluate via c3t (confirm-gated; the launch is REAL)
        #   [P] Promotion scaffold preview (no live catalog write this phase)
        #   [O] Optimize for my card (kv-calc brain; apply = gated stage)
        Binding("v", "evaluate_target", "Evaluate via c3t", show=False),
        Binding("P", "promote_catalog", "Scaffold preview", show=False),
        # [ctrl+l] — manage what you registered (#1153). ⑤ Promote owns the write
        # half; this is the rest of it.
        # ⚠️ NOT a bare "L". `l` is already bound at app level (container_logs),
        # and adding the uppercase twin HANGS the headless suite — verified by
        # bisection: "L" hangs test_force_button_reissues_forced_plan, "Z" and
        # "ctrl+l" pass. Only `a` and `j` are free in both cases app-wide, and
        # neither reads as "local layer".
        Binding("ctrl+l", "local_layer", "Local layer", show=True),
        # R3b-1 — producer lane ② Serve: generate a compose + serve it untested
        # (also reachable via ⏎ on the ② Serve stage).
        Binding("g", "serve_untested", "Serve untested", show=False),
        Binding("O", "optimize_card", "Optimize (soon)", show=False),
        # Phase 3 — start over / new bring (clear ① cache + disarm ②).
        Binding("ctrl+n", "new_bring", "New bring", show=False),
        # R3b-2 — producer lane ④ Measure: compare the selected tag's measured
        # numbers to the curated catalog bar (READ · producer-only).
        Binding("m", "measure_vs_bar", "vs catalog bar", show=False),
        # Funnel §2b-6 — ① Bring: download the fit-checked repo's weights.
        # show=True — check_action surfaces it only when a fit-check is ready.
        Binding("D", "bring_download", "Download weights", show=True),
        # [k] cancels an in-flight ① Bring download.  Shares "k" with serving_stop;
        # check_action gates it to mode 1 + a live download so they're disjoint
        # (same duplicate-key + check_action pattern as the modal's k=stop /
        # k=cancel_download).
        Binding("k", "bring_cancel_download", "Cancel download", show=True),
        # ① Bring HF search front-end (\\[f]) — opens SearchHFScreen; a picked
        # result fills the repo field.  Context-gated to mode 1 · tab-bring via
        # _CONTEXT_KEYS (show=False like the other lane verbs — taught by Help).
        Binding("f", "search_hf", "Search HF", show=False),
        # R3b-2 — producer lane: the ~43-min FULL validation battery
        # (report.sh --full) — confirm-gated, bg-streamed, producer-only, uses the
        # serving model (claims no GPU); NEVER auto-fired.
        Binding("F", "full_report", "Full report", show=False),
        # Phase R / R2b — consumer share-back affordances (NOT producer-gated):
        # P4 Step-5 — producer lane ③ Gate: back-solve the serving container's
        # boot log against kv-calc (READ — docker logs + the bootlog_solve.py
        # --json contract; renders a verdict card in BootlogSolveScreen).
        Binding("K", "bootlog_solve", "KV back-solve", show=False),
        #   [R] rig report (READ · paste-ready)     — Run + Operate
        #   [B] submit bench (OUTWARD write · gated) — Operate
        #   [!] report a problem (READ · paste-ready, surfaced at a failed serve)
        Binding("R", "rig_report", "Rig report", show=False),
        Binding("B", "submit_bench", "Submit bench", show=False),
        Binding("exclamation_mark", "report_problem", "Report problem", show=False),
        # 2-mode merge: [C] = the LEAN-view toggle.  Both modes show by default;
        # [C] hides the Bring & Validate mode (the minimal rig view) + back.
        # Persists the choice for next launch.  Always available — NOT in
        # _PRODUCER_ONLY (it's how a lean-view user restores the full view).
        Binding("C", "toggle_contribute", "Lean view", show=False),
        # A4 — TARGETED serving verbs on Operate · Orchestration's #serving-line
        # (the most-looked-at panel).  Unlike [o] stop-ALL (which tears the whole
        # estate down, killing co-resident ComfyUI / studio), these act on JUST
        # the serving model's container.  All three writes are CONFIRM-gated
        # through ConfirmActionScreen → the reconcile gate (never auto-fired):
        #   [k] stop just this model        (resolve container by matched slug)
        #   [b] restart the serving container
        #   [n] switch — jump to Run · Catalog to pick another
        Binding("k", "serving_stop", "Stop this model", show=False),
        Binding("b", "serving_restart", "Restart serving", show=False),
        Binding("n", "serving_switch", "Switch model", show=False),
        # #4 — Operate · Doctor: RE-RUN the live health read on demand (READ-only).
        # [r] also refreshes Doctor (via load_estate→load_doctor), but [y] is the
        # discoverable, Doctor-resident re-run verb.
        # FIX 2 — show=True so the real Doctor verb surfaces in the footer (the
        # OLD ⏎ "Select" no-op on Doctor is now hidden by check_action).  It is
        # context-gated to mode 0 · Doctor in _CONTEXT_KEYS, so it only renders
        # there.
        Binding("y", "doctor_rerun", "Re-run health", show=True),
        # #1118 — the estate VRAM split: estate-wide -> per-GPU -> back.
        Binding("G", "estate_vram_cycle", "VRAM breakdown", show=True),
        # Batch 3 — Operate · Doctor: "is the model serving correctly?".  [v] sends
        # a test query (verify.sh), [V] runs the ~1-2 min functional battery
        # (verify-full.sh).  Both READ-only.  [v] DELIBERATELY shares its key with
        # the producer-lane [v] evaluate_target — the contexts are disjoint (mode 0
        # Doctor vs mode 1 ② Serve), so check_action activates exactly one (the
        # same proven pattern as the confirm modal's dual ``enter`` bindings).
        Binding("v", "doctor_verify", "Verify serving", show=True),
        Binding("V", "doctor_verify_full", "Verify-full", show=False),
    ]

    CSS = """
    /* Keyboard focus on a Button was INVISIBLE app-wide — there was not a single
       `Button:focus` rule, so tabbing between actions moved focus with no visual
       change at all. The only button that looked different was whichever carried
       `variant="primary"`, which reads as "the active one" and makes the rest
       look inert. Give focus an unmistakable ring; it applies to every button in
       the app, not just the lane. */
    Button:focus {
        border: tall $accent;
        text-style: bold;
    }

    /* Per-pane control/hint lines must stay WITHIN the viewport — a Label is
       `width: auto` (sizes to its content), so a long control hint runs off the
       right edge and pushes the page into horizontal scroll, hiding the controls.
       Constrain every hint to the available width so it WRAPS (all controls stay
       visible, no h-scroll).  An id selector beats Label's type-level default. */
    /* #pod-view was the only block in Orchestration rendered flush-left while
       every sibling line is indented 2 — a ragged edge the eye catches
       immediately. */
    #pod-view {
        padding: 0 1;
        margin: 0 1;
    }
    #catalog-hint, #orch-hint, #containers-hint, #run-hint, #doctor-hint,
    #evidence-hint, #lane-bring-hint, #lane-serve-hint, #lane-promote-hint {
        width: 1fr;
    }
    /* Pane HEADINGS have exactly the same problem and were never added here:
       being `width: auto` Labels they were TRUNCATED (not wrapped) at 80 cols —
       "① Bring — inspect an HF model, or bring a co", "Doctor — is the running
       model serving cor", "Gate (⏎ launches the selected step — confirm-".
       Each loses the clause that says what the pane is for. */
    #doctor-heading, #lane-bring-heading, #lane-serve-heading, #run-heading {
        width: 1fr;
    }
    #main-layout {
        height: 1fr;
    }
    #left-rail {
        width: 32;
        height: 1fr;
        padding: 0 0;
    }
    /* #8 — collapsed rail: the content area then claims the full width. */
    #left-rail.rail-hidden {
        display: none;
    }
    #rail-status {
        width: 1fr;
        height: 1fr;
        border: solid $primary;
        padding: 0 1;
        margin-top: 1;
        color: $text;
    }
    /* FIX 3 — host disk/RAM card at the rail bottom (auto-height, below status). */
    #host-stats-rail {
        width: 1fr;
        height: auto;
        border: solid $primary;
        padding: 0 1;
        margin-top: 1;
        color: $text;
    }
    #content-area {
        width: 1fr;
        height: 1fr;
    }
    .mode-panel {
        width: 1fr;
        height: 1fr;
        display: none;
    }
    .mode-panel.active {
        display: block;
    }
    /* The TabbedContent had NO height rule, so its `1fr` children expanded to
       the whole panel and pushed #serve-live to y=49 on a 46-row terminal — the
       boot log was OFF-SCREEN at every height. You started a model, got a
       4-second toast, and never saw whether it booted. Constrain the tabs so the
       revealed log has somewhere to live. */
    #operate-tabs {
        height: 1fr;
    }
    /* Transient Run boot-output pane — hidden until a serve commits, then
       revealed (and given height) so the boot log streams below the catalog. */
    #panel-run > #serve-live {
        display: none;
    }
    #panel-run > #serve-live.serving {
        display: block;
        /* Was a fixed `height: 12`.  On a 24-row terminal that 13-row sibling
           squeezed #operate-tabs until the catalog DataTable collapsed to
           height 1 — not even its header row survived, so starting a model made
           the list you started it from disappear.  Take the space only when
           there is space: `1fr` up to the old 12, with a min-height on the tabs
           so the table always keeps a usable number of rows. */
        height: 1fr;
        max-height: 12;
        min-height: 5;
        margin: 0 1 1 1;
    }
    #panel-run > #operate-tabs {
        min-height: 12;
    }
    /* FIX 1 — while a ModalScreen is topmost, suppress the BASE FocusableFooter
       (the main screen's footer renders UNDER/around the modal otherwise, showing
       global keys + "Enter Select" that are NOT active).  A modal either renders its
       own Footer (only ConfirmActionScreen does) or advertises its keys in-body —
       either way the BASE footer's hints are stale.  Toggled by the screen-stack
       watcher (_sync_base_footer_visibility), restored when the modal pops. */
    FocusableFooter.base-footer-hidden {
        display: none;
    }
    """

    # ── Dynamic binding visibility ─────────────────────────────────────────────────

    # Actions that are always active regardless of mode or focused widget.
    _ALWAYS_ON: frozenset[str] = frozenset({
        "quit", "help", "refresh",
        "mode_run", "mode_operate", "mode_validate",
        # FIX 2 — ``primary_action`` (⏎) was always-on, so the footer ALWAYS
        # advertised "Enter Select" even on tabs where ⏎ is a no-op (Doctor /
        # Containers).  It is now context-gated in check_action (only the surfaces
        # whose action_primary_action does real work show it).  NOT in _ALWAYS_ON.
        # #8 — the left-rail toggle is a pure view control (no write, no mode
        # dependency), reachable everywhere.
        "toggle_rail",
        # The lean-view toggle [C] must stay reachable on BOTH surfaces — always-on,
        # NOT in _PRODUCER_ONLY (a lean-view user that can't toggle could never
        # restore the full view).
        "toggle_contribute",
        # Batch 4 — [Y] copy the contextually-relevant text (highlighted row's
        # slug / the open report's body / any active selection) to the system
        # clipboard (OSC52).  Reachable everywhere; no-ops with a notify when
        # there's nothing copyable.  shift+←/→ page-scroll the active wide table.
        "copy_context", "hscroll_left", "hscroll_right",
        # [S] download Settings (MODEL_DIR + HF_TOKEN) — reachable everywhere.
        "settings",
    })

    # Context key → (modes, subtabs) where it should be enabled.
    # modes: set of _active_mode integers.  subtabs: set of active tab IDs, or
    # None meaning "any sub-tab in those modes" (used for whole-mode keys).
    # The sub-tab cycle keys are handled separately below.
    # Phase R-realign (2-mode merge): the OLD Operate mode (was 1) folded into the
    # merged mode 0.  So every context key that used to gate to mode 1 now gates to
    # mode 0 + its (still-present) Operate sub-tab; the Catalog keys gate to mode 0
    # + tab-catalog so they don't leak into the Orchestration/Containers/Doctor
    # tabs that now share the merged mode.  The producer lane (was 2) is now 1.
    _CONTEXT_KEYS: dict[str, tuple[set[int], Optional[set[str]]]] = {
        # Merged mode 0 · Catalog tab
        "filter_catalog":   ({0}, {"tab-catalog"}),  # Catalog
        "toggle_catalog_deprecated": ({0}, {"tab-catalog"}),  # Catalog — [h] hide/show deprecated / incompatible / needs-more-GPUs
        "toggle_catalog_downloaded": ({0}, {"tab-catalog"}),  # Catalog — [w] downloaded-only (#963)
        # [u] copy the serving API URL — the endpoint is rig-global, so it's
        # live on EVERY merged-mode tab (F3; guards inside the action when
        # nothing is serving).
        "copy_endpoint":    ({0}, {"tab-catalog", "tab-orchestration", "tab-containers", "tab-doctor"}),
        "explain":          ({0}, {"tab-catalog"}),  # Catalog (guards inside action)
        "catalog_weights":  ({0}, {"tab-catalog"}),  # #1814 weights folders / remove
        "launch_settings":  ({0}, {"tab-catalog"}),  # Catalog — [E] form (guards inside action)
        "steering":         ({0}, {"tab-catalog"}),  # Catalog — [V] vectors (guards inside action)
        "model_info":       ({0}, {"tab-catalog"}),  # Catalog — [i] popup (guards inside action)
        "optimize_card":    ({0}, {"tab-catalog"}),  # Catalog
        # Producer Bring & Validate lane (mode 1 in the 2-mode merge).  Both
        # producer-gated (hidden on the lean surface).
        "promote_catalog":  ({1}, None),          # Bring & Validate lane (⑤ Promote)
        "search_hf":        ({1}, {"tab-bring"}),  # ① Bring — [f] HF repo search
        "evaluate_target":  ({1}, None),          # Bring & Validate lane (the c3t hook)
        "serve_untested":   ({1}, {"tab-serve"}), # Bring & Validate lane (② Serve)
        # [m] vs-bar on ④ Measure (tab-evidence); [F] full battery on the lane's
        # ③ Gate (tab-run) AND on Operate · Doctor (Batch 3 — a consumer can run
        # the full system battery from Doctor; it's warned + confirm-gated).
        "measure_vs_bar":   ({1}, {"tab-evidence"}),
        "full_report":      ({0, 1}, {"tab-doctor", "tab-run"}),
        # Merged mode 0 · Orchestration tab
        # [K] KV back-solve on the lane's ③ Gate (tab-run) — producer-only.
        "bootlog_solve":    ({1}, {"tab-run"}),
        "estate_off":       ({0}, {"tab-orchestration"}),
        "new_pod":      ({0}, {"tab-orchestration"}),
        "power_cap":        ({0}, {"tab-orchestration"}),
        # Disjoint from power_cap by construction: every tab here is one where a
        # compose path is resolvable, and none of them is tab-orchestration.
        "view_compose":     ({0, 1}, {"tab-catalog", "tab-containers",
                                      "tab-bring", "tab-serve", "tab-promote"}),
        # power-cap sweep lives on Doctor now (a tuning/diagnostic bench, not a
        # live-estate control) — prune was removed from the cockpit entirely.
        "power_cap_sweep":  ({0}, {"tab-doctor"}),
        # A4 — targeted serving verbs on the #serving-line (Orchestration).
        "serving_stop":     ({0}, {"tab-orchestration"}),
        "serving_restart":  ({0}, {"tab-orchestration"}),
        "serving_switch":   ({0}, {"tab-orchestration"}),
        # Merged mode 0 · Doctor tab (#4 — re-run the READ-only health read;
        # Batch 3 — [v] verify / [V] verify-full test queries to the serving model)
        "doctor_rerun":     ({0}, {"tab-doctor"}),
        "doctor_verify":    ({0}, {"tab-doctor"}),
        "doctor_verify_full": ({0}, {"tab-doctor"}),
        # Merged mode 0 · Containers tab
        "container_logs":   ({0}, {"tab-containers"}),
        "container_follow": ({0}, {"tab-containers"}),
        # [s] is handled by a DEDICATED branch in check_action (FIX 2) — Containers
        # (restart) on mode 0 + the lane's ④ Measure (submit) on mode 1 — so it is
        # NOT listed here (the old `({0, 1}, None)` entry was over-broad: it showed
        # [s] on every mode-0 tab and every lane stage).
        "container_stop":   ({0}, {"tab-containers"}),
        "container_rm":     ({0}, {"tab-containers"}),
        # [t] = docker top on the Containers tab.
        "context_t":        ({0}, {"tab-containers"}),
        # Phase R / R2b — consumer share-back (CONSUMER-resident — NOT producer-
        # gated; absent from _PRODUCER_ONLY so they work on the lean surface too).
        # All three live in the merged mode 0 (the whole consumer rig surface):
        #   rig_report     — any merged-mode tab (catalog OR the live estate).
        #   submit_bench   — merged mode (you submit measured results once a bench
        #                    exists; the live estate / evidence is here).
        #   report_problem — any merged-mode tab (surfaced AT a failed serve in
        #                    Catalog, and reachable while operating).
        "rig_report":       ({0}, None),
        # #1118 — [G] cycles the estate-bar VRAM split; the rail is visible on
        # every merged-mode tab, so no subtab restriction.
        "estate_vram_cycle": ({0}, None),
        "submit_bench":     ({0}, None),
        "report_problem":   ({0}, None),
    }

    # Producer-only actions — hidden on the LEAN surface (the 2-mode merge keeps
    # the gate machinery, just inverts the default: the FULL/default surface shows
    # everything, the lean surface hides the producer "Bring & Validate" lane).
    # The gate fires in check_action BEFORE _ALWAYS_ON, so listing ``mode_validate``
    # here hides the ENTIRE producer lane (its mode switch + ladder + evidence) on
    # the lean surface; the default/full surface falls through to the normal
    # context result.
    #   NOT gated: the consumer share-back (rig_report / submit_bench /
    #   report_problem) is consumer-resident and stays reachable on the lean
    #   surface too.
    #   Lane-resident producer verbs: [v] evaluate_target + [serve_untested]
    #   (② Serve) + [P] promote_catalog (⑤ Promote) + [m] measure_vs_bar
    #   + [f] search_hf (① Bring).
    #   NOT producer-only: [F] full_report — Batch 3 surfaced the ~43-min battery
    #   on the consumer Operate · Doctor too (context-gated to tab-doctor + the
    #   lane's ③ Gate tab-run), so it must stay reachable on the lean surface.
    _PRODUCER_ONLY: frozenset[str] = frozenset({
        "search_hf", "mode_validate", "promote_catalog", "evaluate_target",
        "serve_untested", "measure_vs_bar", "bootlog_solve",
    })

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Return True (enabled + shown in footer), False (disabled + hidden in footer).

        Rules (in priority order):
        0. Surface gate — producer-only actions are hidden on the consumer
           surface, checked BEFORE the always-on set so it wins for EVERY action
           class (including mode_* switches, which live in _ALWAYS_ON; R3a hides
           the producer Bring & Validate MODE (mode_validate) + [P] promote on
           consumer this way).
        1. Always-on set — True unconditionally.
        2. A filter Input is focused — Textual's Input.is_printable already calls
           event.stop() for letter/digit keys, so they never reach app bindings.
           We still return False for all context keys here to hide them from the
           footer (avoids misleading `e Explain` hint while typing a query).
           Mode-switch keys (1–4) and sub-tab keys are kept visible/active because
           digits are printable and are stopped by Input, making this safe.
        3. Context key — True only in the (mode, subtab) set defined above;
           False otherwise (hidden from footer so the footer is mode-accurate).
        4. Sub-tab cycle keys — True only in modes that have sub-tabs.
        5. Everything else — True (pass-through; modals handle their own capture).
        """
        # [ctrl+l] is advertised only when the local layer has something in it —
        # a footer entry that opens an empty table is noise on every rig that has
        # never registered a model.
        if action == "local_layer":
            return self._has_local_entries()

        from textual.widgets import Input as _Input

        # Surface gate (R3a): producer-only actions are hidden on the consumer
        # surface — checked BEFORE _ALWAYS_ON so it wins for EVERY action class,
        # including mode_* switches (which live in _ALWAYS_ON). R3a hides the
        # producer Bring & Validate MODE (mode_validate) + [P] promote on
        # consumer via this gate, so it MUST beat _ALWAYS_ON.
        if self._surface != "producer" and action in self._PRODUCER_ONLY:
            return False

        # [k] cancels an in-flight ① Bring download — enabled ONLY in mode 1 with
        # a live download, so the shared "k" falls through to serving_stop
        # everywhere else (mode 1 is producer-only, so no surface leak).
        # [G] VRAM breakdown view — only in the merged mode WITH a parsed
        # split to cycle (no split -> nothing to show, key hidden).
        if action == "estate_vram_cycle":
            return self._active_mode == 0 and bool(self._vram_split)

        if action == "bring_cancel_download":
            # Cancelable when this session started a download (tracker) OR a
            # disk-truth download lock is live for the fit-checked repo (a
            # prior session / bare pull.sh — the tracker can't see it). #617.
            return self._active_mode == 1 and (
                bool(self._active_bring_download())
                or self._bring_disk_download()[1] is not None
            )

        # [D] Bring download — only on ① Bring after a successful fit-check
        # (and not while already downloading).  Phase 1.3: show=True + this gate.
        if action == "bring_download":
            if self._active_mode != 1 or self._active_validate_tab() != "tab-bring":
                return False
            byo = self._last_byo
            if byo is None or getattr(byo, "error", ""):
                return False
            repo = getattr(byo, "repo", "") or ""
            if repo and (
                repo in self._active_bring_download()
                or self._data.bring_download_in_progress(repo) is not None
            ):
                return False
            # Offer [D] when weights are absent/unknown; hide when already on disk
            # (next step is [s] Continue).
            if repo and self._data.bring_weights_present(repo):
                return False
            return True

        # Arrow-key focus descent (tab bar ↔ primary list).  These are gated here —
        # BEFORE _ALWAYS_ON — so the result is fully controlled (neither is in
        # _ALWAYS_ON / _PRODUCER_ONLY).  show=False, so the bool only governs whether
        # the binding FIRES, never footer visibility.
        if action in ("descend_to_content", "ascend_to_tabbar"):
            # Under a modal (screen_stack deeper than the main screen): NEVER fire —
            # modals own their own keys, including arrow keys inside their widgets.
            if len(self.screen_stack) > 1:
                return False
            focused = self.focused
            if action == "descend_to_content":
                # [down] descends ONLY when focus is the active mode's tab bar AND
                # the active tab maps to a primary list.  When focus is the list
                # itself (or an Input/Select in the lane), return False so [down]
                # reaches the DataTable cursor / the widget's own handler.
                bar = self._active_tab_bar()
                if bar is None or focused is not bar:
                    return False
                return self._descend_target_for_active_tab() is not None
            # ascend_to_tabbar: [up] ascends in EXACTLY ONE case (priority binding):
            #   focus is the active tab's PRIMARY DataTable at cursor row 0 →
            #   ascend to the tab bar (above row 0 / off a primary list → the
            #   binding is inert and the DataTable handles [up] = cursor up).
            #
            # Maintainer round-4: [up] on the TAB BAR is now INERT — it must NOT
            # jump to the ModeSwitcher (that round-3 behaviour is removed).  Return
            # False when focus is the tab bar so the key is not consumed / no-ops;
            # the ModeSwitcher stays reachable via Shift+Tab (focus chain).
            bar = self._active_tab_bar()
            if bar is not None and focused is bar:
                return False
            table = self._primary_list_for_active_tab()
            if table is None or focused is not table:
                return False
            try:
                return table.cursor_row == 0
            except Exception:
                return False

        if action in self._ALWAYS_ON:
            return True

        # When ANY text Input is focused, hide the context-key bindings from the
        # footer.  The Input's own _on_key stops printable characters before they
        # reach app bindings, but we hide them for footer accuracy (the filter +
        # the lane repo inputs share letters with hotkeys q/e/s/w/c/p/o, so
        # a stale `e Explain` hint while typing a query is misleading).
        #
        # R4 (folds R3b-1 LOW item b): reverted to the blanket "any Input focused"
        # gate.  The R3b-1-era scoping to catalog-filter ONLY guarded against the
        # producer lane's ① Bring auto-focusing its HF-repo Input — but the lane
        # was deliberately built to land on the tab bar (NOT its input — see
        # _focus_mode_primary / test_switch_to_validate_lands_on_bring_stage), so
        # the lane's own context keys ([P]/[v]/② serve_untested) are only hidden
        # if the user explicitly TABs into the input, which is the correct
        # footer-accuracy behaviour (the digit/bracket keys still route fine).
        focused = self.focused
        if isinstance(focused, _Input):
            if action in self._CONTEXT_KEYS:
                return False
            if action in ("prev_subtab", "next_subtab"):
                return False

        # FIX 2 — ⏎ (primary_action) is shown ONLY on surfaces whose
        # action_primary_action does real work: merged mode 0 · Catalog (serve) +
        # Orchestration (scene switch), and EVERY Bring & Validate stage (mode 1).
        # On Doctor / Containers (mode 0) ⏎ is a no-op → hide it so the footer never
        # advertises a key that does nothing.
        if action == "primary_action":
            return self._primary_action_enabled()

        # FIX 2 — [s] is context-sensitive (action_s_key routes restart vs submit)
        # but the binding was over-broad ({0,1}, no sub-tab).  Constrain it to the
        # ONLY two surfaces it acts on: merged mode 0 · Containers (docker restart)
        # and the Bring & Validate lane's ④ Measure stage (submit-to-localmaxxing).
        if action == "s_key":
            if self._active_mode == 0:
                # Containers (docker restart) + Catalog ([s] sort cycle)
                return self._current_subtab() in ("tab-containers", "tab-catalog")
            if self._active_mode == 1:
                # ① Bring (advance → ② Serve) + ④ Measure (submit-to-localmaxxing).
                # ① is offered ONLY when something is actually servable — see
                # _bring_is_servable for why the two used to disagree.
                tab = self._active_validate_tab()
                if tab == "tab-bring":
                    return self._bring_is_servable()
                return tab == "tab-evidence"
            return False

        # Sub-tab cycle keys: both modes have sub-tabs (merged 0 = 4 tabs; lane 1
        # = the ①→⑤ stages).
        if action in ("prev_subtab", "next_subtab"):
            return self._active_mode in (0, 1)

        # Context keys.
        if action in self._CONTEXT_KEYS:
            modes, subtabs = self._CONTEXT_KEYS[action]
            if self._active_mode not in modes:
                return False
            if subtabs is not None:
                active_tab = self._current_subtab()
                if active_tab not in subtabs:
                    return False
            return True

        return True

    @staticmethod
    def _direct_pane_ids(tc: TabbedContent) -> list[str]:
        """The DIRECT TabPane ids of a TabbedContent, in display order.

        MUST-FIX 2 — the recursive ``tc.query(TabPane)`` also returns the panes of
        any NESTED TabbedContent (the Containers drill Logs/Top/Config sub-tabs),
        which leaks ``drill-tab-*`` ids into the mode-level ``[`` / ``]`` cycle and
        into ``_current_subtab``.  Reading the TabbedContent's OWN ContentSwitcher
        child returns only its direct panes, so the cycle / current-subtab stay
        scoped to the 4 real Operate tabs (or the 5 lane stages)."""
        try:
            switcher = tc.get_child_by_type(ContentSwitcher)
        except Exception:
            # Fallback: recursive query (pre-fix behaviour) if the switcher can't be
            # located — better a leaky cycle than a crash.
            return [p.id for p in tc.query(TabPane) if p.id]
        return [c.id for c in switcher.children if isinstance(c, TabPane) and c.id]

    def _current_subtab(self) -> str:
        """Return the active tab ID for the current mode's TabbedContent, or ''."""
        tab_ids = {
            0: "#operate-tabs",   # merged Run & Operate (Catalog · Orch · … · Doctor)
            1: "#validate-tabs",  # Bring & Validate lane
        }
        tc_id = tab_ids.get(self._active_mode, "")
        if not tc_id:
            return ""
        try:
            tc = self.query_one(tc_id, TabbedContent)
        except Exception:
            return ""
        active = tc.active
        # MUST-FIX 2 — never report a NESTED drill pane (drill-tab-*) as the mode's
        # current sub-tab: if the active pane isn't one of the TabbedContent's DIRECT
        # panes (a transient mid-activation read), fall back to '' rather than a
        # garbage id the context-key / primary-action gates would mis-evaluate.
        if active and active not in self._direct_pane_ids(tc):
            return ""
        return active

    # FIX 2 — the (mode, tab) surfaces where ⏎ (action_primary_action) does real
    # work.  Kept in lock-step with action_primary_action / _validate_primary:
    #   mode 0 · tab-catalog        → serve the selected slug (reconcile-gated)
    #   mode 0 · tab-orchestration  → scene switch (confirm-gated)
    #   mode 1 · ANY stage          → per-stage lane verb (fit-check … promote)
    # Doctor / Containers (mode 0) have NO ⏎ primary, so ⏎ is hidden there.
    def _primary_action_enabled(self) -> bool:
        if self._active_mode == 0:
            # tab-doctor joined this set when Doctor's cards became ↑/↓ selectable
            # and ⏎-runnable. It was excluded while Doctor was read-only — and the
            # Modes rail said "⏎ Select" there anyway, which was simply untrue.
            return self._current_subtab() in (
                "tab-catalog", "tab-orchestration", "tab-doctor",
            )
        if self._active_mode == 1:
            # Per-stage, not a blanket True. The lane used to advertise ⏎ on every
            # stage and then refuse: ② Serve with nothing armed said "Run ① Bring
            # fit-check first"; ⑤ Promote offered "⏎ Scaffold preview" while its
            # Preview button was disabled and answered "No model to promote"; ③
            # Gate opened a dialog with an empty target. Each of those is now
            # gated on the same condition its handler checks.
            tab = self._active_validate_tab()
            if tab == "tab-bring":
                return True                      # ⏎ = fit-check, always available
            if tab == "tab-serve":
                return self._bring_is_servable()
            if tab == "tab-run":
                return bool(self._target_model or self._target_url)
            if tab == "tab-evidence":
                return True                      # ⏎ = open report; empty list is a no-op
            if tab == "tab-promote":
                return self._last_byo is not None
            return True
        return False

    def _relabel_binding(self, action: str, description: str) -> None:
        """Rewrite a BINDING description in place (footer label). Same pattern as
        ConfirmActionScreen's Start/Stop relabel — per-instance copy only."""
        import dataclasses

        try:
            for bindings in self._bindings.key_to_bindings.values():
                for i, b in enumerate(bindings):
                    if b.action == action and b.description != description:
                        bindings[i] = dataclasses.replace(b, description=description)
                        return
        except Exception:
            pass

    def _set_binding_show(self, action: str, show: bool) -> bool:
        """Flip a BINDING's footer visibility in place; True if it changed.

        Per-instance copy, same pattern as `_relabel_binding`.  Note this is the
        only way to hide a key WITHOUT disabling it: returning False from
        `check_action` would also stop the key firing, and None would grey it
        out — neither of which is wanted for keys that must keep working."""
        import dataclasses

        changed = False
        try:
            for bindings in self._bindings.key_to_bindings.values():
                for i, b in enumerate(bindings):
                    if b.action == action and b.show != show:
                        bindings[i] = dataclasses.replace(b, show=show)
                        changed = True
        except Exception:
            pass
        return changed

    def _apply_footer_width_policy(self, width: Optional[int] = None) -> None:
        """Width-gate the two redundant global keys so the CONTEXT key survives.

        The footer renders bindings in declaration order and the six globals are
        declared first, so at 80 columns the key that is actually about the pane
        you are looking at is the one that gets cut — measured: "s Sort" → "s
        So", "s Restart" → "s Re", "v Verify serving" → "v Ve", and on ④ Measure
        "s Submit" lost its description entirely.  That is exactly backwards.

        `r` (Refresh) and `S` (Settings) are the two globals with a full fallback
        elsewhere — both are in the ? Help overlay AND in the ^p command palette —
        so they are the right ~23 columns to reclaim below _FOOTER_WIDE_COLS.
        The KEYS keep working at every width; only the footer advertisement is
        gated.  Above the threshold everything is shown as before."""
        try:
            # `width` comes from the Resize EVENT.  `self.size` is not updated
            # yet while the event is being handled, so reading it here gated on
            # the PREVIOUS width — the footer lagged one resize behind (verified:
            # 140 → 80 still showed r/S, 80 → 140 then hid them).
            if width is None:
                width = self.size.width
            wide = width >= _FOOTER_WIDE_COLS
        except Exception:
            return
        changed = False
        for action in ("refresh", "settings"):
            if self._set_binding_show(action, wide):
                changed = True
        if changed:
            # Flipping `show` is only half of it — the Footer caches the
            # displayed-binding signature and will not repaint on its own.
            self.refresh_bindings()

    def on_resize(self, event) -> None:
        self._apply_footer_width_policy(
            getattr(getattr(event, "size", None), "width", None)
        )

    def _sync_footer_labels(self) -> None:
        """Phase 1.3 — mirror the live meaning of context keys in the footer.

        Relabels ``primary_action`` (⏎) and ``s_key`` (s) for the current mode/tab.
        Visibility still comes from check_action + Binding.show; this only updates
        the description strings."""
        # ── ⏎ primary ────────────────────────────────────────────────────────
        enter_label = "Select"
        if self._active_mode == 0:
            tab = self._current_subtab()
            if tab == "tab-catalog":
                enter_label = "Serve"
            elif tab == "tab-orchestration":
                enter_label = "Switch scene"
            elif tab == "tab-doctor":
                # Name the SELECTED check, so ⏎ says what it will actually run
                # rather than a generic verb — the whole point of a list you
                # arrow through is that the commit key tracks the cursor.
                try:
                    enter_label = self.query_one(
                        "#doctor-pane", DoctorPane
                    ).selected_check()[2]
                except Exception:
                    enter_label = "Run check"
        elif self._active_mode == 1:
            tab = self._active_validate_tab()
            enter_label = {
                "tab-bring": "Fit-check",
                "tab-serve": "Serve",
                "tab-run": "Launch step",
                "tab-evidence": "Open report",
                "tab-promote": "Scaffold preview",
            }.get(tab or "", "Select")
        self._relabel_binding("primary_action", enter_label)
        # The Modes rail showed a STATIC "⏎ Run stage" on every lane stage while
        # the real ⏎ was Fit-check / Serve / Launch step / Open report / Scaffold.
        # The correct label is already computed right here — use it.
        try:
            self.query_one("#mode-action-hint", Label).update(f"⏎ {enter_label}")
        except Exception:
            pass

        # ── s (Continue / Submit / Restart) ───────────────────────────────────
        s_label = "Restart / Submit"
        if self._active_mode == 0 and self._current_subtab() == "tab-containers":
            s_label = "Restart"
        elif self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            s_label = "Sort"
        elif self._active_mode == 1:
            vtab = self._active_validate_tab()
            if vtab == "tab-bring":
                s_label = "Continue → ② Serve"
            elif vtab == "tab-evidence":
                s_label = "Submit"
        self._relabel_binding("s_key", s_label)

        # ── ] next tab (producer-friendly label on the lane) ──────────────────
        if self._active_mode == 1:
            self._relabel_binding("next_subtab", "Next stage")
        else:
            self._relabel_binding("next_subtab", "Next tab")

    def __init__(self, repo_root: Path, *, data: Optional[CockpitData] = None,
                 surface: str = "producer", **kwargs):
        super().__init__(**kwargs)
        self._repo_root = repo_root
        # Audience surface (2-mode merge — surface INVERSION).  The app serves BOTH
        # consumers and producers; every producer is a consumer; so BOTH modes show
        # by DEFAULT.  Internal values are kept ("producer"/"consumer") to reuse the
        # existing _PRODUCER_ONLY gate machinery, but the MEANING is inverted:
        #   "producer" = FULL  (default — Run & Operate + Bring & Validate, all verbs)
        #   "consumer" = LEAN  (the minimal rig view — hides Bring & Validate + the
        #                       producer-only verbs; opt-in via the [C] lean toggle)
        # The lean surface carries a sub-title indicator; full is the unmarked norm.
        self._surface = surface if surface in ("consumer", "producer") else "producer"
        if self._surface == "consumer":
            self.sub_title = f"{self.SUB_TITLE} · ▸ LEAN"
        # Injectable service layer — defaults to the real (live-read) impl.
        self._data: CockpitData = data or CockpitData(repo_root)
        self._session_log = None
        self._c3_log_enabled = False
        self._c3_log_env_override = False
        # (severity, text) toasts queued before mount — e.g. the one-time move of
        # c3-settings.json's model dir / HF token into the settings (#1466).
        self._startup_notices: list[tuple[str, str]] = []
        self._active_mode = 0  # 0=Run & Operate (merged) · 1=Bring & Validate
        # Containers log-follow (\\[f]) — three states: off / following / paused.
        #   _log_follow_armed   True in BOTH following and paused
        #   _log_follow_paused  True only in paused
        #   _log_follow_timer   set_interval handle (None while paused)
        #   _log_follow_anchor  last displayed line of the current tail (dedupe)
        #   _log_follow_name    container the anchor belongs to
        #   _log_follow_entries the follow pane's display model: (kind, text)
        #       with kind "line" (plain, in the [Y] copy) / "fresh" (the
        #       LATEST tick's lines — underlined) / "note" (state note,
        #       display-only).  Each tick promotes fresh→line, so the
        #       underline tracks only the newest batch; the pane is
        #       re-rendered from this while the user sits at the tail.
        self._log_follow_armed = False
        self._log_follow_paused = False
        self._log_follow_timer = None
        self._log_follow_anchor: Optional[str] = None
        self._log_follow_name = ""
        self._log_follow_entries: list[tuple[str, str]] = []
        # Cache the last-loaded variants so detect/match + containers can match
        # running engines back to registry slugs.
        self._variants: list[VariantRow] = []
        # The slug staged for serve (selected from the catalog).
        self._staged_entry: Optional[CatalogEntry] = None
        # The live target (running engine), captured from the last estate poll,
        # used to point Doctor's profile-triage + the validation launches at the
        # currently-serving model.  None until a poll resolves a running engine.
        self._target_slug: str = ""
        self._target_model: str = ""
        self._target_url: str = ""
        # #1939: the target's container (passed to the scripts as CONTAINER=, so
        # their own autodetect never picks among several models), the container
        # the user made the target (t on a model card; "" = automatic), the
        # Catalog-served slug (switch.sh's model, which the Catalog marks running),
        # and the models list from the last poll.
        self._target_container: str = ""
        self._picked_target: str = ""
        self._catalog_serving_slug: str = ""
        self._model_rows: list[ModelRow] = []
        # F9: the slug match GRADE ("identity" | "shape" | "") from the last
        # estate poll — a shape match must never be presented as an identity.
        self._target_confidence: str = ""
        # Phase 5: the SHARED ServingTarget OBJECT from the last estate poll —
        # held by identity so the c3t Evaluate hand-off passes the SAME dataclass
        # instance c3t speaks (design §4/§6.6), not a reconstructed copy.
        self._target_obj = None
        # #3/NH1: the Containers tab must be CALM on entry AND on [r]-refresh —
        # no forced selection / auto-load of the first row's drill detail.  This
        # flag is load-bearing: True means "settled — a RowHighlighted that
        # reaches the handler is a genuine USER cursor move → load the drill".
        # It is re-armed to False by the populate path ONLY when an [r]-refresh
        # repopulates WHILE the Containers tab is active (the one case where the
        # programmatic row-0 echo reaches the handler past its tab guard); that
        # one echo is then consumed (flag→True, no load) and subsequent real user
        # moves load again.  On tab-ENTRY the row-0 echo fires while Orchestration
        # is active and is guarded out, so no arming is needed there — the tab is
        # calm without a flag flip.  See on_data_table_row_highlighted.
        self._containers_user_navigated: bool = True
        # FIX 1 (clamp echo) — a one-shot to swallow the SECOND RowHighlighted echo
        # that a CLAMP-to-different populate emits (the move_cursor that lands on a
        # container the user never selected).  The row-0 re-arm above swallows the
        # first echo (the t.clear() reset); this swallows the follow-up move echo so
        # a periodic poll NEVER auto-loads a docker drill for an unselected
        # container.  Set True by load_estate on a clamped re-render; consumed once.
        self._containers_suppress_clamp_echo: bool = False
        # Studio guard — is the studio bundle set up (comfyui-local image built AND
        # the director GGUF on disk)?  Cached off each estate poll (load_estate).
        # Defaults True so an action before the first poll never false-blocks; the
        # first poll sets the real value.  When False, starting comfyui / switching
        # to a studio scene guides the user to setup-image-studio.sh.
        self._studio_ready: bool = True
        # Phase 5: the last BYO fit-check result (Run · BYO) — the arch facts
        # the Promote-to-catalog scaffold computes from.
        self._last_byo: Optional[ByoResult] = None
        # Bring funnel (§2b): the last stage-1 inventory + the user's GGUF pick
        # — drive the staged reveal + the artifact→engine/topology filters.
        self._last_inventory: Optional[ArtifactInventory] = None
        self._funnel_gguf_pick: str = ""
        # Phase R / R2b: failure context for the [!] problem report — captured AT
        # a failed serve in dispatch_action (the slug + the boot-log lines that
        # were streamed into the serve-live pane) so problem_report can assemble
        # a paste-ready issue with the readily-available context.
        self._problem_slug: str = ""
        self._problem_boot_log: str = ""
        # A3: monotonic timestamp of the last completed estate poll (for the
        # rail "as of <ago>" freshness stamp).  None until the first poll.
        self._last_estate_poll_mono: Optional[float] = None
        # Adaptive estate-poll state (see _docker_poll_due). _last_activity_mono seeded
        # "ancient" (0.0); on_mount stamps it to now so a fresh launch starts in steady.
        self._last_activity_mono: float = 0.0
        self._estate_tick: int = 0
        self._docker_burst_until: float = 0.0   # monotonic deadline of the post-action burst
        # A3: the periodic-refresh interval handle (created once on mount, gated
        # at fire time to Operate + the main screen so it never churns elsewhere).
        self._estate_interval = None
        # A1/A10: the serve-pending watcher.  When a serve is dispatched the boot
        # is ASYNC, so we DEFER the re-poll: poll the estate every few seconds
        # until the booted slug matches (✓) or we run out of attempts (still
        # booting).  These fields drive _resolve_pending_serve.
        self._pending_serve_slug: str = ""        # slug we're waiting to come up
        self._pending_serve_model: str = ""       # human label for the ✓ line
        self._pending_serve_port: int = 0
        self._pending_serve_timer = None          # the deferred re-poll timer
        self._pending_serve_attempts: int = 0     # polls done so far
        # MUST-FIX 1: a GENERATED/BYO serve (`docker compose -f <path> up -d`) has
        # NO registry slug — `cmd[-1]` is `-d`, not a slug.  So instead of a
        # slug-match we resolve its terminal state from a NEW container appearing
        # in the estate.  These two fields drive that container-appearance path
        # (set only for the generated lane; empty/false for a registry serve).
        self._pending_serve_generated: bool = False   # generated/BYO serve?
        # Container names present BEFORE the generated launch.  ``None`` = not yet
        # seeded → the FIRST post-launch poll establishes the true baseline (so a
        # stale/empty cached snapshot can't false-✓ a pre-existing container).
        self._pending_serve_baseline: Optional[set[str]] = None
        # A3: the last estate snapshot, cached so the periodic as-of re-render can
        # re-stamp the rail's freshness WITHOUT a fresh subprocess poll.
        self._last_estate_state: Optional[EstateState] = None

        self._vram_split: Optional[dict] = None          # #1118 parsed --json payload
        self._vram_split_at: float = 0.0                 # monotonic ts of the last parse
        self._vram_split_container: str = ""            # container the split was parsed for
        self._estate_vram_view: str = "estate"               # rail view cycle state
        # Last GPU/host telemetry (cached for the video⊕voice guard — read in the
        # sync container-write path without a fresh async poll).
        self._last_telemetry: Optional[EstateTelemetry] = None
        # #6/A12: the registry-derived profile-template options + whether the
        # rig-topology default has already been applied (so a later estate poll
        # re-defaults the dropdown only ONCE — never clobbering a user's pick).
        self._profile_options: list["ProfileOption"] = []
        self._profile_default_applied: bool = False
        self._profile_topology_defaulted: bool = False
        # NICE-TO-HAVE 2: once the user manually picks a profile in either Select,
        # the estate-poll rig-default reapply must not silently clobber it.
        self._profile_user_touched: bool = False
        self._last_applied_profile_default: Optional[str] = None

    # A1/A10 deferred-serve re-poll knobs.
    _SERVE_REPOLL_SECS = 3.0
    _SERVE_REPOLL_MAX_ATTEMPTS = 10               # ~30s before "still booting"

    # Adaptive estate poll (perf: the docker `ps`/`inspect` batch is the daemon-CPU sink;
    # nvidia-smi GPU reads are cheap + the only thing worth watching live). The timer fires
    # at _POLL_TICK_SECS; every tick refreshes the GPU bars (docker-free), but the heavy
    # docker+host batch runs only every Nth tick by REGIME (see _docker_poll_due):
    #   • burst  — within _DOCKER_BURST_SECS of a docker-affecting action → every tick (live)
    #   • steady — normal → _DOCKER_STEADY_STRIDE ticks (~20s)
    #   • idle   — no input for _ESTATE_IDLE_AFTER_SECS → _DOCKER_IDLE_STRIDE ticks (~30s)
    # Any input snaps idle→steady (_note_activity); a docker-affecting action snaps→burst.
    _POLL_TICK_SECS = 3.0            # base tick = the live GPU cadence
    _DOCKER_STEADY_STRIDE = 7       # 3s × 7 ≈ 21s
    _DOCKER_IDLE_STRIDE = 10        # 3s × 10 = 30s
    _ESTATE_IDLE_AFTER_SECS = 90.0  # no input this long → idle regime
    _DOCKER_BURST_SECS = 90.0       # fast-docker window after a docker-affecting action
    # ActionPlan kinds that change what's running (→ trigger the burst). NOT
    # download / power_cap (those don't start/stop containers).
    _DOCKER_BURST_KINDS = frozenset(
        {"serve", "scene", "estate_down", "container", "container_rm", "service-up"}
    )

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main-layout"):
            with Vertical(id="left-rail"):
                yield ModeSwitcher(id="mode-switcher", surface=self._surface)
                yield RailStatus(id="rail-status")
                # FIX 3 — host disk + RAM usage lives in the LEFT RAIL (the "estate
                # column"), BELOW RailStatus — not inside the Orchestration sub-tab.
                yield HostStatsRail(id="host-stats-rail")
            with Container(id="content-area"):
                # Mode 0 — Run & Operate (MERGED).  ONE TabbedContent (#operate-tabs)
                # hosts the consumer's whole rig surface in four tabs, in order:
                #   Catalog       — discover + serve (was Run · Catalog)
                #   Orchestration — live estate / scene switch (was Operate)
                #   Containers    — docker drill (was Operate)
                #   Doctor        — health + diagnose reads (was Operate)
                # Serving from Catalog streams into the re-homed LivePane below the
                # tabs, and the user flips to the Orchestration tab IN THE SAME MODE
                # to watch the estate.  (The panel keeps the id #panel-run — it is
                # already the first + active panel and already hosts #serve-live —
                # and the TabbedContent keeps the id #operate-tabs so the ~30
                # Operate write-gates / focus-map entries keep resolving.)
                with Container(id="panel-run", classes="mode-panel active"):
                    with TabbedContent(id="operate-tabs"):
                        with TabPane("Catalog", id="tab-catalog"):
                            yield CatalogPane(id="catalog-pane")
                        with TabPane("Orchestration", id="tab-orchestration"):
                            yield OperateOrchPane(id="operate-orch-pane")
                        with TabPane("Containers", id="tab-containers"):
                            yield OperateContainersPane(id="operate-containers-pane")
                        with TabPane("Doctor", id="tab-doctor"):
                            yield DoctorPane(id="doctor-pane")
                    # Transient boot-output pane — re-homed here so a serve staged
                    # from the Catalog tab streams its boot log below the tabs, and
                    # the user can flip to Orchestration (SAME mode) to watch.
                    # Hidden until ⏎ on a Catalog row stages a serve and the
                    # reconcile-gated confirm commits.
                    # Hidden until a serve streams — no idle placeholder.
                    yield LivePane(id="serve-live", placeholder="")

                # Mode 1 — Bring & Validate (producer lane).  Renumbered 2→1 in the
                # 2-mode merge.  An ORDERED, numbered pipeline reusing the
                # TabbedContent pattern:
                #   ① Bring  → LaneBringPane (reuses byo_check fit-check)
                #   ② Serve  → LaneServePane (generate compose + serve untested)
                #   ③ Gate   → ValidateRunPane (the existing 9-step ladder)
                #   ④ Measure→ ValidateEvidencePane (the existing evidence list)
                #   ⑤ Promote→ LanePromotePane (hosts the [P] promote action)
                # Tab IDs encode the ordinal so the focus map / sub-tab cycle read
                # the stages in pipeline order.
                with Container(id="panel-validate", classes="mode-panel"):
                    with TabbedContent(id="validate-tabs"):
                        with TabPane("① Bring", id="tab-bring"):
                            yield LaneBringPane(id="lane-bring-pane")
                        with TabPane("② Serve", id="tab-serve"):
                            yield LaneServePane(id="lane-serve-pane")
                        with TabPane("③ Gate", id="tab-run"):
                            yield ValidateRunPane(id="validate-run-pane")
                        with TabPane("④ Measure", id="tab-evidence"):
                            yield ValidateEvidencePane(id="validate-evidence-pane")
                        with TabPane("⑤ Promote", id="tab-promote"):
                            yield LanePromotePane(id="lane-promote-pane")
        # #5 — a Tab-traversable footer so keyboard users can reach the footer
        # affordances (in addition to the hotkeys).
        yield FocusableFooter()

    # ── Mount / startup ────────────────────────────────────────────────────────────

    def on_mount(self) -> None:
        import time as _t
        self._note_activity()                              # fresh launch = user present
        self._docker_burst_until = _t.monotonic() + 15.0   # 15s startup burst → immediate + live
        for severity, text in self._startup_notices:
            self.notify(text, title="Settings", severity=severity, timeout=12)
        self._startup_notices = []
        self.load_catalog()
        # One fast, docker-free GPU read now (it otherwise waits for the first
        # 3 s tick): the catalog hides slugs needing more GPUs than the rig has,
        # and needs the count to do it.
        self._refresh_gpu_bars()
        # A3: ONE periodic refresh interval, created once.  It is GATED at fire
        # time (_periodic_estate_refresh) to the MERGED Run & Operate mode
        # (_active_mode == 0 — the live estate tabs + host-stats rail + catalog
        # live-VRAM all live here now) AND the main screen (no modal) — so it never
        # churns subprocesses behind the Bring & Validate lane or a confirm modal.
        # set_interval is the only timer.
        self._estate_interval = self.set_interval(
            self._POLL_TICK_SECS, self._periodic_estate_refresh, pause=False
        )
        # A3: a lightweight as-of re-stamp timer.  The full poll (above) resets
        # the freshness clock every tick → the rail would always read "just now".
        # This SEPARATE, more-frequent timer re-renders ONLY the rail's as-of line
        # from the CACHED last EstateState (a pure read — NO subprocess), so the
        # "Ns/Nm ago" branches actually surface between/behind polls (e.g. when a
        # poll is skipped behind a modal).  Same merged-mode gating as the poll.
        self._asof_interval = self.set_interval(
            1.0, self._refresh_rail_as_of, pause=False
        )
        # FIX 1 — sync the base-footer suppression to the initial (modal-free)
        # stack so it starts visible.
        self._sync_base_footer_visibility()
        # Phase 1.3 — seed footer labels (Serve / etc.) for the boot mode/tab.
        self._sync_footer_labels()
        # MUST-FIX 1 — boot with focus on mode 0's primary list (#catalog-table),
        # NOT the tab bar.  Textual auto-focuses the ContentTabs (a Tabs subclass)
        # at startup BEFORE the startup tab-catalog TabActivated fires, and FIX B's
        # ``isinstance(self.focused, Tabs)`` guard then short-circuits the auto
        # focus-into-the-list — so without this the app would boot focused on the
        # tab bar.  ``_focus_mode_primary`` focuses the table DIRECTLY (it doesn't
        # route through on_tabbed_content_tab_activated), so the guard never sees it;
        # call_after_refresh ensures it lands AFTER the startup TabActivated.
        self._focus_mode_primary(0)

    # ── FIX 1 · base-footer suppression under a modal ────────────────────────────
    #
    # The main screen docks ONE FocusableFooter (compose()).  When a ModalScreen is
    # topmost, that base footer still renders under/around the modal advertising
    # global keys + "Enter Select" — misleading, because ONLY the modal's own
    # bindings are live.  (A modal either yields its own Footer — only
    # ConfirmActionScreen does — or advertises its keys in-body via button labels;
    # either way the BASE footer's hints are stale.)  We suppress the base
    # footer whenever the screen stack is deeper than the main screen, and restore
    # it when the last modal pops.  ``screen_stack`` mutates SYNCHRONOUSLY in
    # push_screen / pop_screen (verified), so toggling right after super() is
    # correct; ``dismiss`` also routes through App.pop_screen, so it's covered too.

    def _sync_base_footer_visibility(self) -> None:
        """Show the base FocusableFooter ONLY when no modal is topmost.

        Toggles the ``base-footer-hidden`` class (CSS ``display:none``) so that a
        modal's own footer is the single source of footer truth while it is up,
        and the base footer comes back the instant the stack returns to the main
        screen.  Never strands focus: the suppressed footer is a docked,
        non-focused widget — modals manage their own focus, and on restore the
        main screen's existing focus is untouched."""
        try:
            footer = self.query_one(FocusableFooter)
        except Exception:
            return
        modal_topmost = len(self.screen_stack) > 1
        footer.set_class(modal_topmost, "base-footer-hidden")

    def push_screen(self, *args, **kwargs):
        screen = args[0] if args else kwargs.get("screen")
        logging.getLogger("club3090_cockpit").info(
            "push screen %s", type(screen).__name__ if screen is not None else "unknown"
        )
        result = super().push_screen(*args, **kwargs)
        self._sync_base_footer_visibility()
        return result

    def pop_screen(self, *args, **kwargs):
        logging.getLogger("club3090_cockpit").info("pop screen")
        result = super().pop_screen(*args, **kwargs)
        self._sync_base_footer_visibility()
        return result

    def _refresh_rail_as_of(self) -> None:
        """A3: re-stamp the rail's freshness line from CACHED state — no poll.

        Gated to the merged Run & Operate mode + the main screen (same as the
        periodic poll) and a PURE read of self._last_estate_state, so it never
        spawns a subprocess and never runs outside the live panel.  This is what
        makes _estate_as_of()'s "Ns/Nm ago" branches reachable (the full poll
        resets the clock every tick, so on its own the rail would read 'just now'
        forever)."""
        if self._active_mode != 0:
            return
        try:
            if len(self.screen_stack) > 1:
                return
        except Exception:
            pass
        state = self._last_estate_state
        if state is None:
            return
        try:
            self.query_one("#rail-status", RailStatus).update_from_state(
                state, as_of=self._estate_as_of()
            )
        except Exception:
            pass

    def _periodic_estate_refresh(self) -> None:
        """A3: the gated periodic poll.  Fires ONLY while the user is in the merged
        Run & Operate mode and looking at the main screen — otherwise it's a no-op
        (no read churn behind the Bring & Validate lane or a modal).  The live
        estate tabs + host-stats rail + catalog live-VRAM all live in this mode now,
        so firing across the whole merged mode keeps them all fresh."""
        if self._active_mode != 0:
            return
        # Don't poll behind a modal (confirm gate / help / explain) — the live
        # panel isn't visible and a re-poll could race the gate's own reads.
        try:
            if len(self.screen_stack) > 1:
                return
        except Exception:
            pass
        self._estate_tick += 1
        # GPU bars refresh EVERY tick (cheap, docker-free) → live at _POLL_TICK_SECS.
        self._refresh_gpu_bars()
        # The heavy docker+host batch runs only on a due tick (burst/steady/idle).
        if self._docker_poll_due():
            self.load_estate()
        # #1118 -- the VRAM component split re-parses on a LONG stride (600s)
        # or when the serving container changes; the rail's totals stay per-tick.
        self._maybe_reparse_vram_split()

    _VRAM_REPARSE_SECS = 600       # #1118: boot-log re-parse stride (10 min)

    def _maybe_reparse_vram_split(self) -> None:
        """Re-parse the serving container's boot log only on a long stride or
        when the serving container changed (#1118) -- the component split moves
        at container-start and as the moe-cache pool grows, never per poll."""
        import time as _t

        con = self._serving_container()
        name = con.name if con is not None else ""
        if not name:
            return
        if (self._vram_split_container == name
                and (_t.monotonic() - self._vram_split_at) < self._VRAM_REPARSE_SECS):
            return
        self._vram_split_container = name
        self._vram_split_at = _t.monotonic()
        self.run_vram_breakdown_worker(name)

    @work(exclusive=True, group="vram-split")
    async def run_vram_breakdown_worker(self, container: str) -> None:
        try:
            res = await self._data.vram_breakdown(container)
        except Exception as exc:  # pragma: no cover - defensive
            res = {"ok": False, "container": container, "devices": [],
                   "warnings": [], "error": str(exc)}
        # Cache the result either way: an ok=False payload renders the rail's
        # degraded used/total card (the caller checks .ok for the view).
        self._vram_split = res
        import time as _t
        self._vram_split_at = _t.monotonic()
        try:
            self.query_one("#rail-status", RailStatus).set_vram_split(
                res if res.get("ok") else None)
        except Exception:
            pass

    def action_estate_vram_cycle(self) -> None:
        """[G] — cycle the estate-bar VRAM split: estate-wide -> per-GPU."""
        if not self._vram_split:
            return
        try:
            self.query_one("#rail-status", RailStatus).cycle_vram_view()
        except Exception:
            pass

    def _note_activity(self) -> None:
        """Reset the idle clock — any key/mouse/action keeps the docker poll out of the
        idle regime (snaps idle→steady); it backs off when the cockpit is left idle."""
        import time as _t
        self._last_activity_mono = _t.monotonic()

    @work(exclusive=True, group="gpu-rail")
    async def _refresh_gpu_bars(self) -> None:
        """Fast, docker-FREE GPU refresh (nvidia-smi only) — runs every tick so the GPU
        cards stay live between the slower docker+host polls. The docker-dependent
        'held by: <container>' attribution still rides the slow batch."""
        try:
            gpus = await self._data.gpu_info()
        except Exception:
            return
        if not gpus:
            return
        # The GPU COUNT for the catalog's needs-more-GPUs filter — known here, on
        # the first fast tick, long before the first estate poll (~20 s).
        self._fast_gpu_count = len(gpus)
        self._sync_catalog_gpu_count()
        try:
            self.query_one("#operate-orch-pane", OperateOrchPane).refresh_gpu_cards(gpus)
        except Exception:
            pass
        # F3b: readiness fast-flip. api_booting only clears when the HEAVY
        # docker+health batch re-runs — so "⏳ booting" outlived actual readiness
        # by a poll cycle (audit: ≥25s stale). While booting, piggyback a CHEAP
        # direct /v1/models probe on this fast tick; on 200, pull the next heavy
        # poll forward (burst regime) so every "booting" surface flips promptly.
        # Bounded: fires ONLY in the booting state, 1.5s timeout, best-effort.
        state = getattr(self, "_last_estate_state", None)
        if state is not None and getattr(state.doctor, "booting", False):
            url = (getattr(state.target, "url", "") or "").strip()
            if not url:
                port = getattr(state.target, "host_port", 0) or 0
                url = f"http://localhost:{port}" if port else ""
            if url:
                try:
                    import httpx
                    from club3090_tui_core.engine_auth import get_with_engine_key
                    async with httpx.AsyncClient(timeout=1.5) as client:
                        # with the engine's API key once it asks (Strata 0.2+)
                        r = await get_with_engine_key(
                            client, f"{url.rstrip('/')}/v1/models",
                            getattr(state.target, "container", "") or "",
                            repo_root=getattr(self._data, "repo_root", None))
                    if r.status_code == 200:
                        import time as _t
                        self._docker_burst_until = _t.monotonic() + 6.0
                except Exception:
                    pass

    def _docker_poll_due(self) -> bool:
        """Whether THIS tick runs the heavy docker+host batch, by regime: burst (within
        _DOCKER_BURST_SECS of a docker-affecting action) → every tick; idle (no input for
        _ESTATE_IDLE_AFTER_SECS) → _DOCKER_IDLE_STRIDE; else steady → _DOCKER_STEADY_STRIDE.
        Pure (reads _estate_tick, no I/O) → unit-testable."""
        import time as _t
        now = _t.monotonic()
        if now < self._docker_burst_until:
            return True
        stride = (
            self._DOCKER_IDLE_STRIDE
            if (now - self._last_activity_mono) > self._ESTATE_IDLE_AFTER_SECS
            else self._DOCKER_STEADY_STRIDE
        )
        return (self._estate_tick % stride) == 0

    def _estate_as_of(self) -> str:
        """A3: a human "N s/m ago" string for the last estate poll, or "just now".
        Empty when no poll has completed yet (rail shows its placeholder)."""
        import time as _time
        t = getattr(self, "_last_estate_poll_mono", None)
        if t is None:
            return "just now"
        delta = max(0.0, _time.monotonic() - t)
        if delta < 5:
            return "just now"
        if delta < 90:
            return f"{int(delta)}s ago"
        return f"{int(delta // 60)}m ago"

    # ── Catalog loading ──────────────────────────────────────────────────────────────

    @work(exclusive=True, group="catalog")
    async def load_catalog(self) -> None:
        """Load the catalog (real read): paint the registry rows immediately,
        then enrich fit + TPS in the background so the table appears in ~1s
        instead of blocking on the full enrichment."""
        rows, error = await self._data.load_catalog_rows()
        if not error and not rows:
            error = "No variants returned — registry may be empty"
        # Cache variants for detect/match + container slug-matching.
        self._variants = [e.row for e in rows]
        # #6/A12 — derive the profile-template dropdown options from the variants
        # now that the registry has loaded (default applied with whatever GPU count
        # is known so far; the first estate poll re-defaults to the rig topology).
        if self._variants:
            self._refresh_profile_templates()
        try:
            pane = self.query_one("#catalog-pane", CatalogPane)
        except Exception:
            return
        pane.populate(rows, error)          # instant first paint (rows+error = degraded banner)
        if not rows:
            return
        # Progressive enrichment — re-render after each phase (cursor preserved).
        # rows are the SAME CatalogEntry objects the pane holds, so in-place
        # mutation of e.fit / e.measurement is visible to refresh_enriched().
        await self._data.enrich_fits(rows)
        pane.refresh_enriched()
        await self._data.enrich_measurements(rows)
        pane.refresh_enriched()
        # Download UX — which slugs' weights are on disk (one weights.py call +
        # a stat per row).  Last enrichment phase; feeds the Download-vs-Start
        # control + the listing's download glyph.
        await self._data.enrich_weights(rows)
        # In-flight downloads must survive a refresh: enrich_weights just re-stat'd
        # the rebuilt rows (a downloading slug would read partial/absent), so
        # re-apply the live DOWNLOADING state from the slug-keyed tracker.
        self._reapply_active_downloads(rows)
        pane.refresh_enriched()
        # Prompt to set the model dir if it's missing (weights-state can't be
        # trusted otherwise) — a banner on the catalog status line ([S] to set).
        from pathlib import Path as _Path
        mdir = self._data.weights_model_dir()
        note = "" if _Path(mdir).is_dir() else f"⚠ model dir not found ({mdir}) — press \\[S] to set it"
        pane.set_model_dir_note(note)
        # First-run guide (fresh-rig onboarding): AFTER the weights join, an
        # all-absent catalog + no local measurements → the ONE-TIME dismissable
        # overlay.  Never blocks, never re-fires within a session; best-effort.
        try:
            self._maybe_first_run(rows)
        except Exception:
            pass


    # ── First-run guide (fresh-rig onboarding overlay) ──────────────────────────

    def _first_run_fresh(self, entries: "list[CatalogEntry]") -> bool:
        """Fresh-rig detection via the EXISTING weights_state join: at least one
        slug's weights are ABSENT and NONE are on disk (present / partial /
        downloading), plus no local measurement corpus (results/
        measurement-records/ empty — this rig has never benched anything).

        An all-UNKNOWN catalog (the weights index failed or is empty) can't tell
        → NO trigger (this also keeps hermetic tests without a canned weights.py
        response trigger-free)."""
        states = [(getattr(e, "weights_state", "") or "") for e in entries]
        if WEIGHTS_ABSENT not in states:
            return False
        if any(
            s in (WEIGHTS_PRESENT, WEIGHTS_PARTIAL, WEIGHTS_DOWNLOADING)
            for s in states
        ):
            return False
        try:
            if self._data.local_measurements():
                return False
        except Exception:
            pass
        return True

    def _first_run_options(self) -> "list[ProfileOption]":
        """The guide's model picks — the SAME hw-aware profile-template options
        the ① Bring setup picker derives (profile_templates over the loaded
        variants + the registry's curated defaults), floored to FUNCTIONAL
        slugs, rig-topology-first, top 3."""
        defaults = list(getattr(self._data, "catalog_defaults", None) or [])
        options = [
            o for o in profile_templates(self._variants or [], defaults)
            if _status_is_functional(o.status)
        ]
        n = self._known_gpu_count()
        want = {1: "single", 2: "dual"}.get(n or 0)
        options.sort(key=lambda o: 0 if o.topology == want else 1)  # stable
        return options[:3]

    def _maybe_first_run(self, entries: "list[CatalogEntry]") -> None:
        """Show the one-time first-run guide when the rig looks fresh.  Guards:
        once per app instance, main screen only, persisted skip-flag honored,
        fresh-state detection passed, and at least one functional pick exists."""
        if getattr(self, "_first_run_shown", False):
            return
        try:
            if len(self.screen_stack) > 1:
                return
        except Exception:
            return
        from .__main__ import first_run_seen

        if first_run_seen():
            return
        if not self._first_run_fresh(entries):
            return
        options = self._first_run_options()
        if not options:
            return
        self._first_run_shown = True
        n = self._known_gpu_count()
        recommended = default_profile_template(options, n or 2)
        self.push_screen(
            FirstRunScreen(options, recommended=recommended, gpu_count=n)
        )

    def _first_run_entry(self, slug: str) -> Optional[CatalogEntry]:
        """The rendered catalog entry for a first-run pick (None when gone)."""
        try:
            pane = self.query_one("#catalog-pane", CatalogPane)
        except Exception:
            return None
        for e in pane._entries:
            if e.slug == slug:
                return e
        return None

    def first_run_download(self, slug: str) -> None:
        """Guide step ② — route to the EXISTING download action (start_download:
        the same disk pre-check + streamed setup.sh WEIGHT_KEY worker as [D];
        its own notify covers a manual-only slug / full disk)."""
        entry = self._first_run_entry(slug)
        if entry is not None:
            self.start_download(entry)

    def first_run_launch(self, slug: str) -> None:
        """Guide step ③ — deep-link the EXISTING reconcile-gated serve confirm
        (the SAME ConfirmActionScreen ⏎ on the catalog row opens)."""
        entry = self._first_run_entry(slug)
        if entry is not None:
            self._serve_confirm_for(entry)

    # ── Download UX · fetch a slug's weights (setup.sh WEIGHT_KEY=…, streamed) ────────

    def _active_downloads(self) -> dict:
        """slug → {entry, meta, pct} for in-flight downloads (lazy).  Slug-keyed so
        the in-flight state SURVIVES a catalog refresh that rebuilds the entry
        objects; ``pct`` is the live aggregate %, ``entry`` is re-pointed to the
        rendered entry by _reapply_active_downloads on each reload."""
        d = getattr(self, "_downloads", None)
        if d is None:
            d = {}
            self._downloads = d
        return d

    def _reapply_active_downloads(self, rows: "list[CatalogEntry]") -> None:
        """Re-apply in-flight download state onto freshly-rebuilt catalog rows.

        A refresh (``r`` → load_catalog) builds NEW CatalogEntry objects, which
        would orphan a running download — its DOWNLOADING state + ⏳% live on the
        OLD entry, so the rebuilt row re-stats to partial/absent (⏳ vanishes) and
        the pop-up shows 'starting…' (the new entry's download_pct is None) while
        the worker keeps mutating the orphan.  ``_active_downloads`` is slug-keyed
        and survives the rebuild, so re-stamp the new entries from it and re-point
        the tracker at the rendered entry (run_download reads ``info['entry']``
        each tick → its next update lands on THIS one, and the % keeps moving)."""
        dls = self._active_downloads()
        if not dls:
            return
        by_slug = {e.slug: e for e in rows}
        for slug, info in dls.items():
            e = by_slug.get(slug)
            if e is None:
                continue
            e.weights_state = WEIGHTS_DOWNLOADING
            e.download_pct = info.get("pct")
            info["entry"] = e

    def _refresh_catalog_rows_safe(self) -> None:
        try:
            self.query_one("#catalog-pane", CatalogPane).refresh_enriched()
        except Exception:
            pass

    def start_download(self, entry: CatalogEntry, *, steering: str = "") -> None:
        """Begin downloading ``entry``'s weights.  Disk pre-check + manual-only
        gate, then launch the streamed worker; the listing shows ⏳NN% live.
        No-op if already downloading this slug.  ``steering``: also get this
        vector (under 2 MB, so at once and beside the weights)."""
        slug = entry.slug
        dls = self._active_downloads()
        if slug in dls:
            return
        meta = entry.weights
        if meta is None or not meta.hf_repo:
            self.notify(
                "No direct download recipe for this variant (manual weights).",
                title="Download", severity="warning", timeout=4,
            )
            return
        fits, free_gb, need_gb = self._data.download_fits_disk(meta)
        if not fits:
            self.notify(
                f"Not enough disk for {slug}: need ~{need_gb:.0f} GB, {free_gb:.0f} GB free "
                "on the model dir.",
                title="Download", severity="error", timeout=6,
            )
            return
        entry.weights_state = WEIGHTS_DOWNLOADING
        entry.download_pct = 0
        dls[slug] = {"entry": entry, "meta": meta, "pct": 0}
        self._refresh_catalog_rows_safe()
        size = f" (~{meta.size_gb:.0f} GB)" if meta.size_gb else ""
        self.notify(f"Downloading {meta.hf_repo}{size}…", title="Download", timeout=4)
        self.run_download(entry)
        if steering:
            self.fetch_steering(steering, slug=slug)

    @work(group="weights-download", exclusive=False)
    async def run_download(self, entry: CatalogEntry) -> None:
        """Stream the download; poll bytes-on-disk for ⏳NN% until the process
        completes; then re-stat to confirm 'present' (authoritative over rc)."""
        import asyncio
        slug = entry.slug
        meta = entry.weights
        try:
            run = await self._data.run_weights_download(
                entry.model, entry.weights_variant, companions=entry.weights_companions
            )
        except Exception as exc:  # pragma: no cover - defensive
            self._active_downloads().pop(slug, None)
            entry.weights_state = WEIGHTS_ABSENT
            entry.download_pct = None
            self._refresh_catalog_rows_safe()
            self.notify(f"Download failed to start: {exc}", title="Download",
                        severity="error", timeout=6)
            return
        # Aggregate progress over the WHOLE download set (core + companions) so the
        # ⏳NN% MOVES even when the core is already on disk and only a companion is
        # being fetched — a core-only signal would sit at a static ~99% off the
        # core subdir while the companion lands in its own subdir uncounted.
        try:
            _index = await self._data.weights_index()
            dl_metas = self._data.download_set_metas(entry, _index)
        except Exception:
            dl_metas = [meta] if meta is not None else []
        # Artifacts already on disk at the start stay out of the %, so a present core
        # can't pin the bar at 98-99 % while its companions land (#1508).
        try:
            done_at_start = self._data.download_complete_at_start(dl_metas)
        except Exception:
            done_at_start = frozenset()
        # Progress loop: refresh ⏳NN% every ~2s until the run signals done.  Read
        # the CURRENT entry from the tracker each tick — a catalog refresh rebuilds
        # entries and _reapply_active_downloads re-points info['entry'] at the
        # rendered one, so updates always land on what's on screen (not the orphan).
        while not run.done.is_set():
            info = self._active_downloads().get(slug)
            if info is None:
                return  # cancelled — cancel_download already reset + re-stat'd
            if dl_metas:
                pct = self._data.weights_download_progress_set(
                    dl_metas, complete_at_start=done_at_start)
                if pct is not None:
                    info["pct"] = pct                        # slug-keyed → survives refresh
                    cur = info.get("entry", entry)
                    if cur.download_pct != pct:
                        cur.download_pct = pct
                        self._refresh_catalog_rows_safe()
            try:
                await asyncio.wait_for(run.done.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                continue
        info = self._active_downloads().get(slug)
        if info is None:
            return  # cancelled at the tail
        # Done — re-stat (verify_glob) is authoritative over the exit code.  Re-stat
        # the CURRENT (rendered) entry, not the possibly-orphaned original.
        cur = info.get("entry", entry)
        self._active_downloads().pop(slug, None)
        cur.download_pct = None
        await self._data.enrich_weights([cur])
        self._refresh_catalog_rows_safe()
        if cur.weights_state == WEIGHTS_PRESENT:
            offer = await self._steering_offer(cur)
            self.notify(f"✓ {slug} weights downloaded." + (
                " Steering vector available: press V." if offer else ""),
                title="Download", timeout=8 if offer else 4)
        else:
            self.notify(
                f"✗ {slug} download incomplete ({cur.weights_state}) — "
                "check disk / HF_TOKEN, then retry.",
                title="Download", severity="warning", timeout=7,
            )

    def cancel_download(self, slug: str) -> None:
        """Cancel an in-flight download: stop the poll worker, kill the process
        group, reset + re-stat the entry."""
        info = self._active_downloads().pop(slug, None)
        if info is None:
            return
        try:
            self.workers.cancel_group(self, "weights-download")
        except Exception:
            pass
        self._kill_download()
        entry = info["entry"]
        entry.download_pct = None
        self._restat_after_cancel(entry)
        self.notify(f"Cancelled download of {slug}.", title="Download", timeout=3)

    @work(group="weights-download-ctl")
    async def _kill_download(self) -> None:
        await self._data.cancel_weights_download()

    @work(group="weights-download-restat")
    async def _restat_after_cancel(self, entry: CatalogEntry) -> None:
        await self._data.enrich_weights([entry])   # → partial / absent
        entry.download_pct = None
        self._refresh_catalog_rows_safe()

    # ── #6/A12 · profile-template dropdown ───────────────────────────────────────────

    def _known_profile_likes(self) -> list[str]:
        """A12 — the known profile-like slugs (every loaded registry variant slug),
        for the unknown-profile guard + its "known: …" hint.  Pure (cached
        variants); empty before the registry loads."""
        out: list[str] = []
        seen: set[str] = set()
        for row in (self._variants or []):
            slug = (getattr(row, "slug", "") or "").strip()
            if slug and slug not in seen:
                seen.add(slug)
                out.append(slug)
        return out

    def _known_gpu_count(self) -> Optional[int]:
        """Best-known live GPU count: the last estate poll's, else the fast
        docker-free nvidia-smi read (_refresh_gpu_bars), else None. The fast read
        matters: the first estate poll lands ~20 s after launch (docker + host
        batch), and the catalog's needs-more-GPUs filter waited for it, so a 2-GPU
        rig showed every multi4/multi8 slug for those 20 s (#1552 follow-up)."""
        st = self._last_estate_state
        if st is not None and getattr(st, "gpus", None):
            return len(st.gpus)
        n = getattr(self, "_fast_gpu_count", None)
        return n if isinstance(n, int) and n > 0 else None

    def _sync_catalog_gpu_count(self) -> None:
        """Re-render the catalog when the known GPU count changes — its [h] bucket
        hides slugs needing more GPUs than the rig has. Called from BOTH the fast
        GPU read and the estate poll, so whichever learns the count first wins."""
        n = self._known_gpu_count()
        if n != getattr(self, "_catalog_gpu_count_seen", None):
            self._catalog_gpu_count_seen = n
            try:
                self.query_one("#catalog-pane", CatalogPane).refresh_enriched()
            except Exception:
                pass

    def _refresh_profile_templates(self, *, reapply_default: bool = False) -> None:
        """#6/A12 — (re)derive the profile-template options from the loaded variants
        and push them into the producer lane's ① Bring profile-template Select,
        defaulting to the rig's own topology.  (The standalone Run · BYO pane was
        removed in the 2-mode merge — ① Bring is the single bring-a-repo entry.)

        The default is applied ONCE (first time options become available, or when
        ``reapply_default`` forces a re-default after the estate poll first learns
        the GPU count) so a later poll never clobbers a user's manual pick.  Pure —
        no I/O (reads cached variants + cached estate gpu-count)."""
        # FIX 2 — pass the registry's curated `defaults` array (surfaced by the
        # catalog load) so each (family, topology) representative is the
        # registry's own recommendation when available, never a status-blind
        # last-in-insertion-order slug.  Empty on the raw-tab fallback load path
        # → profile_templates degrades to the status floor.
        defaults = list(getattr(self._data, "catalog_defaults", None) or [])
        options = profile_templates(self._variants or [], defaults)
        if not options:
            return
        self._profile_options = options
        # NICE-TO-HAVE 2 — once a user manually picks a profile (Run/BYO or ①
        # Bring), the rig-default reapply (estate-poll re-default) must NOT
        # clobber it.  Skip the re-default when the user has touched the Select.
        apply_default = reapply_default or not self._profile_default_applied
        if apply_default and reapply_default and getattr(self, "_profile_user_touched", False):
            apply_default = False
        select_opts = profile_select_options(options)
        default = (
            default_profile_template(options, self._known_gpu_count() or 2)
            if apply_default
            else None
        )
        if apply_default:
            self._last_applied_profile_default = default
        try:
            self.query_one("#lane-bring-pane", LaneBringPane).set_profile_options(
                select_opts, default
            )
        except Exception:
            pass
        if apply_default:
            self._profile_default_applied = True

    # ── Estate polling ───────────────────────────────────────────────────────────────

    def _catalog_entry_for(self, slug: str) -> Optional[CatalogEntry]:
        """A7: the enriched CatalogEntry for a slug (for its numeric fit.max_ctx
        claim), or None.  Reads the already-loaded catalog pane entries."""
        try:
            entries = self.query_one("#catalog-pane", CatalogPane)._entries
        except Exception:
            return None
        for e in entries:
            if getattr(e, "slug", "") == slug:
                return e
        return None

    @staticmethod
    def _live_free_gb_by_index(state: EstateState) -> Optional[dict[int, float]]:
        """A6: derive live per-GPU FREE VRAM (GB) from the estate poll's GpuInfo.

        free = (mem_total_mib − mem_used_mib) / 1024.  Returns None when no GPU
        was read (nvidia-smi gave nothing) — the honest "unknown" signal so the
        catalog labels the fit column "vs empty card" rather than fabricating a
        free figure."""
        gpus = getattr(state, "gpus", None) or []
        out: dict[int, float] = {}
        for g in gpus:
            idx = getattr(g, "index", None)
            total = getattr(g, "mem_total_mib", 0) or 0
            used = getattr(g, "mem_used_mib", 0) or 0
            if idx is None or total <= 0:
                continue
            out[int(idx)] = max(0.0, (total - used) / 1024.0)
        return out or None

    @work(exclusive=True, group="estate")
    async def load_estate(self, *, explicit_refresh: bool = False) -> None:
        """Poll the live estate snapshot + push into the orch/doctor panes + rail.

        Also captures the live target (matched slug / model / url) so Doctor's
        profile-triage and the validation launches point at the running model,
        and reads the power-cap status (a safe READ) for the orch pane.

        ``explicit_refresh`` is True only for the [r]-driven action_refresh (a
        deliberate user re-read) — NOT the 4s periodic Operate tick.  FIX 1 uses it
        to decide whether to re-arm the containers row-0 suppression + cancel a
        pending drill timer even when the container set was unchanged: an explicit
        [r] should kill a stale drill timer (the [r]-re-jump footgun), but the
        periodic tick must leave the user's selection + pending drill alone."""
        state = await self._data.estate_state(variants=self._variants or None)
        # A3: stamp the poll time so the rail can render "as of <ago>".
        import time as _time
        self._last_estate_poll_mono = _time.monotonic()
        # A3: cache the snapshot so the periodic as-of re-render can re-stamp the
        # rail's freshness from CACHED state (a pure read, no subprocess).  Also
        # feeds the generated-serve container-appearance baseline (MUST-FIX 1).
        self._last_estate_state = state
        # Studio guard — refresh the studio-ready flag each poll (comfyui-local
        # image + director GGUF), so the user can run setup-image-studio.sh while
        # the cockpit is open and have the guard clear within a tick.
        try:
            self._studio_ready = await self._data.studio_ready()
        except Exception:
            pass
        # #6/A12 — the first estate poll that learns the real GPU count re-defaults
        # the profile-template dropdown to the rig topology (1 card → single, ≥2 →
        # dual).  reapply_default=True forces the re-default exactly once; a later
        # poll won't fire it again (the flag below), so a user's manual pick stands.
        if not getattr(self, "_profile_topology_defaulted", False) and getattr(state, "gpus", None):
            self._profile_topology_defaulted = True
            try:
                self._refresh_profile_templates(reapply_default=True)
            except Exception:
                pass
        # The catalog's [h] bucket hides slugs needing more GPUs than the rig has;
        # re-render if this poll changed the count (refresh_enriched keeps the cursor).
        self._sync_catalog_gpu_count()
        # Capture the live target for profile-triage / validation launches.
        # #1939: with several models up it is the one the user picked (t on a
        # model card), or the detected engine; with one, that one.
        self._catalog_serving_slug = state.matched_slug or ""
        self._catalog_confidence = getattr(state.target, "match_confidence", "") or ""
        self._apply_target(state)
        if self._needs_pick():
            # The poll's health.sh read had no model to aim at and autodetected
            # one: don't show a script's own pick as "the" model (#1939).
            state.doctor = self._pick_target_read()
        # A7: look up the matched slug's CONFIGURED ctx so the serving panel can
        # badge a divergence between the probed running ctx and the catalog slug's
        # CONFIGURED ctx.  Both a display label (ctx_label, e.g. "262K") and the
        # NUMERIC configured ctx (the registry max_ctx int, e.g. 262144) are passed
        # — the numeric one drives the divergence comparison so a colloquial label
        # ("262K" for 262144) doesn't trip a false divergence.
        #
        # MUST-FIX 2: this is the slug's CONFIGURED ctx (registry max_ctx), NOT the
        # kv-calc CAPACITY ceiling (fit.max_ctx, e.g. ~295K for a 262K-configured
        # qwen).  Comparing the probe against the capacity ceiling false-fired the
        # badge on an honest 262144 serve (|295000−262144|>1024).  "" / None when
        # unmatched or the registry row didn't carry the int.
        catalog_ctx_label = ""
        catalog_ctx = None
        # The serving panel probes the DETECTED engine, so compare it with that
        # engine's slug — not the target's, which may be a pod (#1939).
        serving_slug = self._catalog_serving_slug
        if serving_slug:
            mrow = next(
                (v for v in (self._variants or []) if getattr(v, "slug", "") == serving_slug),
                None,
            )
            if mrow is not None:
                catalog_ctx_label = getattr(mrow, "ctx_label", "") or ""
                catalog_ctx = getattr(mrow, "configured_ctx", None)
            # The enriched catalog entry is the authoritative source for the
            # configured int (it carries the registry row); prefer it when present.
            mentry = self._catalog_entry_for(serving_slug)
            if mentry is not None:
                ent_cfg = mentry.configured_ctx
                if ent_cfg is not None:
                    catalog_ctx = ent_cfg
                if not catalog_ctx_label:
                    catalog_ctx_label = mentry.ctx_label or ""
        try:
            self.query_one("#operate-orch-pane", OperateOrchPane).populate(
                state, catalog_ctx_label=catalog_ctx_label, catalog_ctx=catalog_ctx
            )
        except Exception:
            pass
        try:
            containers_pane = self.query_one(
                "#operate-containers-pane", OperateContainersPane
            )
            rerendered = containers_pane.populate(
                state.containers, getattr(state, "error", "") or ""
            )
            # FIX 1 (clamp echo) — did this re-render CLAMP the cursor to a
            # DIFFERENT container (the user's selection vanished)?  The benign
            # case (selection PRESERVED, index merely shifted) re-loads the SAME
            # container and is harmless; the CLAMP case would auto-load a docker
            # drill for a container the user never picked.
            clamped_to_other = bool(getattr(containers_pane, "last_populate_clamped", False))
            # #3/NH1: a (re)populate clears the table and resets the cursor to
            # row 0, firing a PROGRAMMATIC RowHighlighted.  That echo only REACHES
            # on_data_table_row_highlighted (past its tab guard) when the populate
            # ran while the Containers tab was already active — i.e. an [r]-refresh
            # ON the tab.  Re-arm the suppression in exactly that case so the echo
            # does NOT auto-load row 0 (the [r]-re-jump footgun); a later real user
            # arrow-move re-sets the flag and DOES load.  (On tab-ENTRY the echo
            # fires while Orchestration is active → guarded out → no arming needed,
            # and the tab-focus handler re-arms separately for the calm-entry case.)
            # FIX 1: the row-0 suppression + drill-timer cancel are split now.
            #  • Re-arm the row-0 suppression (flag→False) ONLY when the table was
            #    actually RE-RENDERED — that re-render resets the cursor to row 0 and
            #    fires the PROGRAMMATIC echo that consumes the False flag.  Doing it
            #    on a SKIPPED poll (cursor preserved, no echo) would wrongly swallow
            #    the user's NEXT genuine move (nothing consumes the flag).
            #  • Cancel a stale drill timer on a re-render OR an explicit [r]-refresh
            #    (kills a pending drill from a prior move — the [r]-re-jump footgun),
            #    but NOT on an unchanged periodic tick (that must leave the user's
            #    in-flight drill alone — the whole point of preserving the cursor).
            on_containers = self._active_operate_tab() == "tab-containers"
            if rerendered and on_containers:
                self._containers_user_navigated = False
                # FIX 1 (clamp echo) — when the cursor was CLAMPED onto a DIFFERENT
                # container, the re-arm above swallows the t.clear() row-0 echo, but
                # the follow-up move_cursor echo would still arrive with the flag
                # already True and auto-load a drill the user never asked for.  Arm
                # the one-shot so that SECOND echo is swallowed too — the net
                # invariant: a periodic poll never starts a docker logs/top for a
                # container the user didn't actively select.
                self._containers_suppress_clamp_echo = clamped_to_other
            if (rerendered or explicit_refresh) and on_containers:
                timer = getattr(self, "_drill_timer", None)
                if timer is not None:
                    try:
                        timer.stop()
                    except Exception:
                        pass
                    self._drill_timer = None
        except Exception:
            pass
        try:
            self.query_one("#doctor-pane", DoctorPane).populate(state)
        except Exception:
            pass
        try:
            self.query_one("#rail-status", RailStatus).update_from_state(
                state, as_of=self._estate_as_of()
            )
        except Exception:
            pass
        # N3: tell the Run Catalog which slug is live-serving so the running row
        # is marked.  Driven by the SAME matched_slug the estate poll captured
        # (cleared to "" when nothing serves) — refreshed every load_estate, so
        # Operate entry / the periodic refresh / the post-serve re-poll all keep
        # the Run marker fresh.
        try:
            cat = self.query_one("#catalog-pane", CatalogPane)
            # The Catalog marks what switch.sh serves (the detected engine), not
            # the target: with pods up those differ (#1939).
            cat.set_serving_slug(self._catalog_serving_slug,
                                 getattr(self, "_catalog_confidence", ""))
            # A6: feed the Run catalog the LIVE per-GPU free-VRAM so a
            # "fits-clean" row that would OOM right now (e.g. GPU0 holding
            # ComfyUI) is downgraded.  Derived from THIS poll's GpuInfo
            # (free = total - used); empty/none when nvidia-smi gave nothing
            # (→ the column honestly reads "vs empty card").
            cat.set_live_free_vram(self._live_free_gb_by_index(state))
        except Exception:
            pass
        # A1/A10: if a serve is awaiting confirmation that the booted model came
        # up, resolve the serve LivePane terminal state from THIS poll's match.
        self._resolve_pending_serve(state)
        # Power-cap status (READ) for the orch pane.
        st = await self._data.power_cap_get()
        try:
            self.query_one("#operate-orch-pane", OperateOrchPane).populate_power_cap(st)
        except Exception:
            pass
        # Batch 5 (#12 / N5 / attribution): host telemetry (disk bars + RAM line +
        # GPU-VRAM → container owners).  Read AFTER the power-cap read so the final
        # GPU-card paint carries BOTH the cap note and the "held by:" line (both
        # re-render the cards; telemetry runs last so it has the cap map too).  All
        # reads are batched in ONE estate_telemetry() call — no per-tick storm.
        # Confined to the merged Run & Operate mode (mode 0, same guard as the
        # adjacent load_doctor read): the full host-telemetry battery (df, meminfo,
        # 2× nvidia-smi, docker ps, per-pid cgroup cats) renders to the
        # #operate-orch-pane + #host-stats-rail, both of which are hidden behind the
        # Bring & Validate lane (mode 1) — no point firing it there.
        if self._active_mode == 0:
            try:
                tel = await self._data.estate_telemetry()
                self._last_telemetry = tel   # cache for the video⊕voice start guard
                # FIX 3 — disk + RAM bars render into the LEFT RAIL (estate column),
                # NOT the Orchestration sub-tab.  The GPU-VRAM "held by:" attribution
                # stays on the orch GPU cards (populate_telemetry re-renders those).
                self.query_one("#host-stats-rail", HostStatsRail).populate_telemetry(tel)
                self.query_one("#operate-orch-pane", OperateOrchPane).populate_telemetry(tel)
            except Exception:
                pass
        # Doctor lives in the merged Run & Operate mode (the Doctor tab) and its
        # profile-triage consumes the _target_slug/_target_url THIS poll just
        # captured — so chain the doctor read here rather than racing it as a
        # sibling worker off the mode switch (which read _target_slug before this
        # wrote it → empty profile card on first entry). Guarded to mode 0; this
        # also means action_refresh ([r], which re-runs load_estate) refreshes the
        # Doctor cards too.
        if self._active_mode == 0:
            self.load_doctor()

    # ── Validate-mode loaders ──────────────────────────────────────────────────────

    @work(exclusive=True, group="doctor")
    async def load_doctor(self) -> None:
        """Refresh the live Doctor health card (health.sh — READ-only).  The
        heavier verify / verify-full reads are on-demand ([v] / [V]); the
        estate + profile triage moved to the producer Bring & Validate lane."""
        if self._needs_pick():
            dr = self._pick_target_read()
        else:
            dr = await self._data.doctor_read(url=self._target_url or None,
                                              container=self._target_container or None)
        try:
            self.query_one("#doctor-pane", DoctorPane).populate_health(dr)
        except Exception:
            pass

    def action_doctor_verify(self) -> None:
        """[v] on Operate · Doctor: send a test query to the serving model
        (verify.sh) and render the per-check verdict.  READ-only (no GPU claim);
        no confirm gate — like [y] doctor_rerun, it only reads."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-doctor":
            return
        if self._refuse_without_target("Verify"):
            return
        try:
            self.query_one("#doctor-pane", DoctorPane).set_verify_running()
        except Exception:
            pass
        self.run_doctor_verify()
        self.notify(
            "Sending a test query to the serving model (verify.sh)…",
            title="Verify", severity="information", timeout=3,
        )

    @work(exclusive=True, group="doctor-verify")
    async def run_doctor_verify(self) -> None:
        vs = await self._data.verify_smoke(url=self._target_url or None,
                                           container=self._target_container or None)
        try:
            self.query_one("#doctor-pane", DoctorPane).populate_verify(vs)
        except Exception:
            pass

    def action_doctor_verify_full(self) -> None:
        """[V] on Operate · Doctor: run the ~1-2 min functional battery
        (verify-full.sh) and render the per-step verdict.  READ-only."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-doctor":
            return
        if self._refuse_without_target("Verify-full"):
            return
        try:
            self.query_one("#doctor-pane", DoctorPane).set_verify_full_running()
        except Exception:
            pass
        self.run_doctor_verify_full()
        self.notify(
            "Running the functional battery (verify-full.sh · ~1-2 min)…",
            title="Verify-full", severity="information", timeout=4,
        )

    @work(exclusive=True, group="doctor-verify-full")
    async def run_doctor_verify_full(self) -> None:
        vf = await self._data.verify_full(url=self._target_url or None,
                                          container=self._target_container or None)
        try:
            self.query_one("#doctor-pane", DoctorPane).populate_verify_full(vf)
        except Exception:
            pass

    @work(group="benchmarks")
    async def load_cross_rig_for_explain(
        self, screen: ExplainScreen, model: str, engine: str
    ) -> None:
        """Load cross-rig benchmark rows (corpus → BENCHMARKS.md fallback) and
        fold the ones matching this slug's (model, engine) into the open Explain
        modal.  This is the home of the data the retired Validate · Benchmarks tab
        used to show (Fold 3) — surfaced per-slug in the explain drill-down."""
        rows, _error = await self._data.benchmarks_explorer()
        matched = [r for r in rows if _bench_row_matches(r, model, engine)]
        try:
            screen.set_cross_rig(matched)
        except Exception:
            pass

    @work(exclusive=True, group="evidence")
    async def load_evidence(self) -> None:
        """Enumerate the rebench run tags for the Evidence pane (filesystem READ)."""
        tags = await self._data.evidence_list()
        try:
            self.query_one("#validate-evidence-pane", ValidateEvidencePane).populate(tags)
        except Exception:
            pass

    # ── BYO fit-check ────────────────────────────────────────────────────────────────

    def _trigger_lane_inspect(self) -> None:
        """[Inspect] / ⏎ on the ① Bring repo input: stage-1 of the funnel —
        the deriver artifact inventory (§2b-1).  Nothing template-side shows
        until this succeeds."""
        try:
            repo = self.query_one("#lane-bring-url-input", Input).value.strip()
        except Exception:
            return
        if not repo:
            self.notify(
                "Enter an HF repo (org/Model) — or paste the path to a compose "
                "you already have (*.yml).",
                title="① Bring", severity="warning", timeout=4,
            )
            return
        # #1153: either ① key must accept a compose. Inspect hits the HF API, so
        # a pasted path would fail with an HF error about something that was
        # never an HF repo — route it to Route-K exactly as the fit-check does.
        if self._looks_like_path_shape(repo):
            # path-SHAPED: validate it as a compose. If it does not exist the
            # validator says so — far better than an HF lookup failing on
            # something that was never an HF id.
            self._validate_compose_in_field()
            return
        # A bare term ("deepseek") is NOT a repo id — HF ids are provider/model.
        # Inspecting one is guaranteed to fail, so treat it as what it plainly
        # is: a search. Opens the search panel seeded with what was typed.
        if "/" not in repo.strip("/"):
            self.notify(
                f"'{repo}' is not a full repo id (provider/model) — searching "
                f"Hugging Face instead.",
                title="① Bring", timeout=4,
            )
            self.action_search_hf()
            return
        self.run_bring_inspect(repo)

    def _known_gpu_vram_gb(self) -> Optional[float]:
        """Best-known per-card VRAM (GiB) from the last estate poll — the MIN
        across cards (heterogeneous rigs: the smallest card dictates the pool,
        mirroring the launcher's het-clamp).  None before the first poll —
        the funnel then applies NO size floor (never guess-hide)."""
        st = self._last_estate_state
        gpus = getattr(st, "gpus", None) if st is not None else None
        if not gpus:
            return None
        totals = [g.mem_total_mib for g in gpus if getattr(g, "mem_total_mib", 0) > 0]
        return (min(totals) / 1024.0) if totals else None

    def _funnel_options_for(
        self, artifact_format: str, artifact_gb: Optional[float]
    ) -> list[tuple[str, str]]:
        """The stage-3 slug options for the current artifact (§2b-3/4/5):
        compat-filtered, topology-floored by size vs the rig, topology-first
        labels, sentinel appended."""
        opts = funnel_slug_options(
            self._variants or [],
            artifact_format,
            artifact_gb=artifact_gb,
            vram_gb=self._known_gpu_vram_gb(),
            gpu_count=self._known_gpu_count(),
        )
        return profile_select_options(opts)

    def _focus_if_present(self, selector: str) -> None:
        """Focus a widget if it exists and is displayed; silent no-op otherwise."""
        try:
            w = self.query_one(selector)
            if w.display:
                w.focus()
        except Exception:
            pass

    def _scroll_bring_result_into_view(self) -> None:
        """Bring ① Bring's verdict card on screen.

        At 80x24 the result card sits below the fold after both Inspect and
        Fit-check — the pane answers the user's question off-screen and nothing
        indicates there is more to read.  Best-effort: a silent no-op when the
        pane is not mounted."""
        try:
            self.query_one("#lane-bring-result-card", Static).scroll_visible(
                animate=False
            )
        except Exception:
            pass

    def _reveal_funnel_slugs(
        self, artifact_format: str, artifact_gb: Optional[float]
    ) -> None:
        vram = self._known_gpu_vram_gb()
        gpus = self._known_gpu_count()
        opts = funnel_slug_options(
            self._variants or [],
            artifact_format,
            artifact_gb=artifact_gb,
            vram_gb=vram,
            gpu_count=gpus,
        )
        # ONE visible recommendation (§2b follow-up): smallest fitting
        # topology + curated engine preference — starred AND pre-selected;
        # the full filtered list stays reachable below it.
        rec = funnel_recommended(
            opts, list(getattr(self._data, "catalog_defaults", None) or [])
        )
        pairs = [
            ((f"⭐ {label}" if value == rec else label), value)
            for (label, value) in profile_select_options(opts)
        ]
        try:
            pane = self.query_one("#lane-bring-pane", LaneBringPane)
            pane.reveal_slug_stage(pairs, rec)
            # Dogfood r2 — the pre-selected recommendation's details show
            # immediately (updates ride on_select_changed thereafter).
            pane.show_slug_details(self._funnel_slug_details(rec) if rec else "")
            # Focus what was just revealed, and focus the thing ⏎ actually does.
            #
            # This used to focus #lane-bring-profile-input (the config Select).
            # That put the user in a keyboard trap: the footer and the Modes rail
            # both say "⏎ Fit-check", but ⏎ on a focused Select opens its
            # dropdown, so the advertised primary action was unreachable from the
            # focus the app itself had just set.  The Fit-check button is the
            # correct target — the Select is one Shift+Tab away and is already
            # pre-set to the ⭐ recommendation, so the common path (accept the
            # recommendation, fit-check it) is now zero keys instead of a trap.
            # Deferred: the widgets are not visible this cycle.
            def _focus_and_reveal() -> None:
                self._focus_if_present("#lane-bring-fit-btn")
                self._scroll_bring_result_into_view()

            self.call_after_refresh(_focus_and_reveal)
            # Bug A (2026-07-09): the §2b size floor can hide EVERY slug — a 54G
            # bf16 repo on a 48G rig — leaving only the ✎ sentinel with NO
            # explanation.  Surface an honest verdict, distinguishing "too big for
            # the rig" (compat slugs exist but all exceed VRAM) from "no compatible
            # recipe" (artifact→engine compat matched nothing at all).
            if not opts:
                unfloored = funnel_slug_options(self._variants or [], artifact_format)
                if unfloored and artifact_gb:
                    total = (vram or 0) * (gpus or 0)
                    rig = (
                        f"{gpus}×{vram:.0f}={total:.0f} GB total"
                        if (vram and gpus) else "your rig's VRAM"
                    )
                    pane.set_next_hint(
                        f"[yellow]⚠ won't fit[/yellow] — these weights "
                        f"(~{artifact_gb:.0f} GB) exceed every topology on {rig}. "
                        f"Bring a smaller quant (an FP8 build, or a GGUF) — "
                        f"or ✎ custom slug to point at one by hand."
                    )
                else:
                    pane.set_next_hint(
                        "[yellow]no catalog recipe matches this artifact[/yellow] "
                        "— use ✎ custom slug to point at one by hand."
                    )
        except Exception:
            pass

    def _funnel_slug_details(self, slug: str) -> str:
        """Dogfood r2 — the SELECTED catalog slug's key facts for the Bring
        pane's detail card: status · ctx · port · drafter · vision · the
        shipped bar (with the staleness dagger).  Pure read of the cached
        variants (the baseline dict rides each row via the emit join)."""
        row = next(
            (v for v in (self._variants or []) if getattr(v, "slug", "") == slug),
            None,
        )
        if row is None:
            return ""
        status = (getattr(row, "status", "") or "").strip()
        lines = [
            f"  [bold]{slug}[/bold]  [dim]·[/dim]  {_status_glyph(status)} {status or '—'}"
            f"  [dim]·[/dim]  ctx {getattr(row, 'ctx_label', '') or '—'}"
            f"  [dim]·[/dim]  port {getattr(row, 'port', '') or '—'}"
        ]
        drafter = str(getattr(row, "drafter", "") or "")
        vision = bool(getattr(row, "vision", False))
        facets = []
        if drafter:
            facets.append(f"drafter {drafter}")
        if vision:
            facets.append("vision")
        if facets:
            lines.append(f"  [dim]{' · '.join(facets)}[/dim]")
        b = getattr(row, "baseline", None) or {}
        n, c = b.get("narr_tps"), b.get("code_tps")
        if n is not None or c is not None:
            tps = (f"{n:.0f}" if n is not None else "—") + "/" + (
                f"{c:.0f}" if c is not None else "—")
            bar = f"  [bold]bar[/bold]  {tps} TPS"
            if b.get("quality_8pk"):
                bar += f"  ·  8pk {b['quality_8pk']}"
            prov = " · ".join(str(x) for x in (b.get("date"), b.get("rig")) if x)
            if prov:
                bar += f"  [dim]({prov})[/dim]"
            if b.get("stale") is True:
                bar += "  [yellow]† re-bench owed[/yellow]"
            lines.append(bar)
        # Cross-rig submissions — rig-labeled, NEVER merged into the bar (a 4-card /
        # 5090 number isn't this rig's bar). This is what surfaces submission-only
        # slugs (e.g. multi-fast: 4-card, no on-rig bar) in the detail card.
        for rc, s in sorted((b.get("submissions") or {}).items()):
            sn, sc = s.get("narr_tps"), s.get("code_tps")
            stps = (f"{sn:.0f}" if sn is not None else "—") + "/" + (
                f"{sc:.0f}" if sc is not None else "—")
            sub = f"  [bold]⑂ {rc}[/bold]  {stps} TPS"
            if s.get("quality_8pk"):
                sub += f"  ·  8pk {s['quality_8pk']}"
            sub += (
                f"  [dim]({s.get('tier')} · {s.get('date')} · {s.get('submitted_by')})[/dim]"
            )
            lines.append(sub)
        note = (getattr(row, "status_note", "") or "").strip()
        if note:
            lines.append(f"  [yellow]caveat: {note}[/yellow]")
        return "\n".join(lines)

    @work(exclusive=True, group="byo")
    async def run_bring_inspect(self, repo: str) -> None:
        """Stage-1 INSPECT worker: deriver artifact inventory → staged reveal.
        GGUF present → quant pick first (slugs stay hidden); safetensors →
        straight to the compat-filtered slug stage."""
        lane_pane = None
        try:
            lane_pane = self.query_one("#lane-bring-pane", LaneBringPane)
            lane_pane.set_inspecting(repo)
        except Exception:
            lane_pane = None
        inv = await self._data.bring_inspect(repo)
        self._last_inventory = inv
        self._funnel_gguf_pick = ""
        if lane_pane is not None:
            lane_pane.show_inventory(inv)
        if inv.error:
            # A failed inspect used to be a dead end: the error rendered and the
            # user was left holding a repo id that does not resolve. The next
            # useful action is almost always "find the right one" — offer it.
            self.notify(
                f"Inspect failed for '{repo}'. Opening Hugging Face search — "
                f"pick the right repo from the results.",
                title="① Bring", severity="warning", timeout=6,
            )
            self.action_search_hf()
            return
        if inv.has_safetensors:
            # §2b-1: the safetensors set is the artifact — slugs reveal now.
            self._reveal_funnel_slugs("safetensors", inv.safetensors_size_gb or None)
        elif lane_pane is not None:
            # GGUF-only: slugs stay hidden until the quant pick (§2b-2).
            lane_pane.hide_slug_stage()

    @work(exclusive=True, group="byo")
    async def run_byo_check(self, repo: str, profile_like: str) -> None:
        # The fit-check is the producer lane's ① Bring stage (the standalone Run ·
        # BYO tab was removed in the 2-mode merge).  Render the verdict into the
        # lane pane via the shared byo_check + verdict text.
        lane_pane = None
        try:
            lane_pane = self.query_one("#lane-bring-pane", LaneBringPane)
            lane_pane.set_checking(repo)
        except Exception:
            lane_pane = None
        # A12 — a free-text / legacy profile-like that isn't a known registry slug
        # gets a precise "unknown profile <X> — known: <list>" instead of a generic
        # pull.sh dry-run error.  Only enforced once we have a non-empty known set
        # (the registry loaded); an empty catalog falls through to the live check.
        known = self._known_profile_likes()
        if known and profile_like and profile_like not in known:
            shown = ", ".join(known[:12]) + ("…" if len(known) > 12 else "")
            res = ByoResult(
                repo=repo,
                profile_like=profile_like,
                error=f"unknown profile {profile_like} — known: {shown}",
            )
            self._last_byo = res
            if lane_pane is not None:
                lane_pane.populate(res)
            # N9 — a failed re-Bring must clear any STALE "● armed …" left by a
            # prior valid ① Bring: mirror the success path's set_armed so ② Serve
            # restores the "run ① Bring first" placeholder, consistent with the
            # error _last_byo (the serve ACTION is already gate-safe).
            try:
                self.query_one("#lane-serve-pane", LaneServePane).set_armed(None)
            except Exception:
                pass
            return
        # Phase 4 route-G: GGUF pick → bypass vLLM/safetensors deriver.
        # Budget = 24 GiB × topology cards of the chosen sibling (dual/multi).
        gguf_quant, gguf_gb = self._funnel_gguf_selection()
        if gguf_quant:
            cards = self._data.topology_cards_for_profile(profile_like)
            # P3 / ModelSpec M3: the typed GGUF header spec (on-disk pull
            # dir, else a bounded range probe) — route-G scaffolds auto-fill
            # arch dims instead of staying pure-template. None on any
            # failure → placeholders stay.
            gguf_facts = await self._data.gguf_header_facts(
                repo,
                self._funnel_gguf_files(),
                size_gb=gguf_gb,
            )
            res = self._data.byo_check_gguf(
                repo,
                profile_like,
                quant=gguf_quant,
                size_gb=gguf_gb or 0.0,
                card_vram_gb=24.0 * max(1, cards),
                spec=gguf_facts,
            )
        else:
            res = await self._data.byo_check(repo, profile_like)
        # Cache the arch facts for the lane ② Serve + the Promote scaffold (Phase 5).
        self._last_byo = res
        # Probe on-disk ONCE (skip on a fit-check error) — feeds BOTH the verdict
        # card's presence-aware next-step and the weights-line below, so they can't
        # disagree (the [D]-when-already-present contradiction).
        weights_present = bool(
            not getattr(res, "error", "")
            and self._data.bring_weights_present(repo)
        )
        # #617: a re-run fit-check (or refresh) must SEE an in-flight [D] download
        # for this repo — render "⏳ downloading" + suppress the [D] re-offer,
        # rather than the stale disk verdict that invites a second 20+ GB fetch.
        # Two sources: the in-memory tracker (this session) OR disk truth (the
        # pull-dir download lock) — the latter survives a c3 restart AND sees a
        # download started outside this session (a bare pull.sh --apply-swap).
        disk_dl = self._data.bring_download_in_progress(repo)
        downloading = (repo in self._active_bring_download()) or bool(disk_dl)
        if lane_pane is not None:
            lane_pane.populate(res, weights_present, downloading=downloading)
        # N9 — carry the fit-check result forward: pre-arm ② Serve with the
        # resolved target so the producer pipeline flows ① → ② without re-entry.
        try:
            armed_byo = (
                res
                if not getattr(res, "error", "")
                and getattr(res, "fit_verdict", "") != "gguf-pick-quant"
                else None
            )
            self._arm_serve_pane(armed_byo)
        except Exception:
            pass
        # §2b-6/7 — weights state after a successful fit-check: on disk → the
        # ② Serve handoff is explicit; absent → the [D] download affordance.
        if lane_pane is not None:
            if getattr(res, "error", ""):
                lane_pane.set_weights_line("")
            elif downloading:
                pct = (disk_dl or {}).get("pct")
                pcts = f" (resuming {pct}%)" if isinstance(pct, int) else ""
                lane_pane.set_weights_line(
                    f"  [cyan]⏳ downloading{pcts}…[/cyan] [dim](in progress — leave "
                    "it running; \\[k] cancels)[/dim]"
                )
            elif weights_present:
                lane_pane.set_weights_line(
                    "  [green]✓ weights on disk[/green] — "
                    "[green]→ ② Serve[/green] [dim](press \\[s] to continue)[/dim]"
                )
            else:
                lane_pane.set_weights_line(
                    "  [yellow]weights not on disk[/yellow] — press [bold]\\[D][/bold] "
                    "to download via pull.sh [dim](SHA-verified, streams here; "
                    "disk write only, no GPU claim)[/dim]"
                )
        # Footer: surface [s] Continue / [D] Download after a fit-check (1.3).
        try:
            self._sync_footer_labels()
            self.refresh_bindings()
        except Exception:
            pass

    def _active_bring_download(self) -> dict:
        """repo → {handle, profile_like, apply_swap} for an in-flight ① Bring
        [D] download (lazy).  Repo-keyed so a re-run fit-check / refresh can SEE
        the download in flight — the parity gap with the catalog
        ``_active_downloads`` that produced BOTH #617 dogfood bugs: the
        'apply-swap did not complete' false-negative (verdict raced the marker)
        and the re-offer-[D] double-download (fit-check was blind to the run)."""
        d = getattr(self, "_bring_downloads", None)
        if d is None:
            d = {}
            self._bring_downloads = d
        return d

    def _bring_disk_download(self):
        """``(repo, info)`` when a disk-truth download lock is live for the
        CURRENTLY fit-checked repo, else ``(None, None)``.  Lets [k] cancel a
        download this session's in-memory tracker can't see — one started
        before a c3 restart or by a bare ``pull.sh --apply-swap`` (#617)."""
        byo = self._last_byo
        repo = getattr(byo, "repo", "") if byo is not None else ""
        if not repo:
            return None, None
        info = self._data.bring_download_in_progress(repo)
        return (repo, info) if info is not None else (None, None)

    def _kill_bring_pid(self, pid) -> None:
        """Best-effort kill of a disk-detected download holder (its PID from
        the pull-dir lock).  Tries the process GROUP first (takes the `hf`
        child too), then the bare PID.  A leaked lock self-heals via the
        downloader's stale-reclaim regardless."""
        import os as _os
        import signal as _sig
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return
        if pid <= 0:
            return
        try:
            _os.killpg(_os.getpgid(pid), _sig.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                _os.kill(pid, _sig.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    def action_bring_download(self) -> None:
        """[D] — §2b-6: download the fit-checked repo's weights (the REAL
        pull.sh run — Path B fetch into the pull dir).  Guarded on a successful
        fit-check; a disk write with no GPU claim, so the key press is the
        confirm (same discipline as the catalog Download)."""
        if self._active_mode != 1:
            return
        byo = self._last_byo
        if byo is None or getattr(byo, "error", ""):
            self.notify(
                "Run ① Bring fit-check first — nothing to download.",
                title="Download", severity="warning", timeout=4,
            )
            return
        repo = getattr(byo, "repo", "")
        # No-op if a download for this repo is already in flight — mirrors the
        # catalog Download's "No-op if already downloading this slug"; stops a
        # second 20+ GB fetch of the same repo (#617).  [k] cancels.
        if repo in self._active_bring_download():
            self.notify(
                f"Already downloading {repo} — press \\[k] to cancel.",
                title="Download", timeout=4,
            )
            return
        # Disk-truth guard: a download from a PRIOR c3 session or a bare
        # pull.sh holds the pull-dir lock but isn't in this session's tracker —
        # still must not stack a duplicate (#617).  [k] cancels it.
        _disk = self._data.bring_download_in_progress(repo)
        if _disk is not None:
            self.notify(
                f"Already downloading {repo} (pid {_disk.get('pid')}) — "
                "press \\[k] to cancel.",
                title="Download", timeout=4,
            )
            return
        if self._data.bring_weights_present(repo):
            self.notify("Weights already on disk.", title="Download", timeout=3)
            return
        # Phase 3 B23 — disk-fit + size preflight (reuse catalog weights_fits_disk).
        size_gb = self._bring_expected_size_gb()
        fits, free_gb, need_gb = True, 0.0, 0.0
        if size_gb and size_gb > 0:
            from club3090_cockpit.data import WeightsMeta

            meta = WeightsMeta(hf_repo=repo, size_gb=float(size_gb))
            fits, free_gb, need_gb = self._data.weights_fits_disk(meta)
        try:
            pane = self.query_one("#lane-bring-pane", LaneBringPane)
            size_s = f"~{size_gb:.0f} GB" if size_gb else "size unknown"
            if size_gb and size_gb > 0:
                disk_s = (
                    f"[green]● fits[/green] {free_gb:.0f} free / ~{need_gb:.0f} need"
                    if fits else
                    f"[red]✗ may not fit[/red] {free_gb:.0f} free / ~{need_gb:.0f} need"
                )
            else:
                disk_s = "[dim]disk check skipped (size unknown)[/dim]"
            pane.set_weights_line(
                f"  [cyan]↓ downloading[/cyan] [bold]{repo}[/bold]  ({size_s})\n"
                f"  {disk_s}  [dim]· \\[k] cancels · \\[S] HF token if gated[/dim]"
            )
        except Exception:
            pass
        if size_gb and size_gb > 0 and not fits:
            self.notify(
                f"Disk may be tight ({free_gb:.0f} GB free / ~{need_gb:.0f} needed) "
                "— starting anyway; free space or change Model Dir \\[S] if it fails.",
                title="Download", severity="warning", timeout=8,
            )
        # One download at a time (shared runner + exclusive worker): starting a
        # new repo supersedes any prior in-flight entry (the old worker's await is
        # cancelled), so clear stale keys — otherwise an abandoned repo could stick
        # as "already downloading" and block a later re-download of it.
        self._active_bring_download().clear()
        # Register synchronously so a fast re-press / re-fit-check sees it at once
        # (the worker fills in the real handle).  Popped on terminal completion or
        # [k] cancel.
        self._active_bring_download()[repo] = {
            "handle": None,
            "profile_like": getattr(byo, "profile_like", ""),
            "apply_swap": bool(getattr(byo, "route", "") == "C"),
            "size_gb": size_gb,
        }
        self.run_bring_download_worker(repo, getattr(byo, "profile_like", ""))
        self._sync_jobs_chip()

    def _funnel_gguf_selection(self) -> tuple[str, Optional[float]]:
        """``(quant, size_gb)`` for the ① Bring GGUF pick, or ``("", None)``."""
        inv = getattr(self, "_last_inventory", None)
        if inv is None or not getattr(inv, "has_gguf", False):
            return "", None
        try:
            pane = self.query_one("#lane-bring-pane", LaneBringPane)
            sel = pane.query_one("#lane-bring-gguf-select", Select)
            q = sel.value
            if q in (None, Select.BLANK):
                return "", None
            for v in inv.gguf_variants:
                if v.quant == q:
                    return str(q), float(v.size_gb or 0) or None
            return str(q), None
        except Exception:
            return "", None

    def _funnel_gguf_files(self) -> list[str]:
        """Repo-relative ``.gguf`` file list for the ① Bring GGUF pick — the
        main quant files ONLY (no mmproj / MTP companions). Feeds
        ``gguf_header_facts`` (P3): exact-match local read / remote header
        probe. Empty when this isn't a GGUF bring."""
        quant, _ = self._funnel_gguf_selection()
        inv = getattr(self, "_last_inventory", None)
        if not quant or inv is None:
            return []
        for v in getattr(inv, "gguf_variants", []):
            if v.quant == quant:
                return [str(f) for f in getattr(v, "files", []) or []]
        return []

    def _gguf_download_includes(self) -> list[str]:
        """hf-download ``--include`` patterns for the picked GGUF quant: the main
        quant file(s) + the vision mmproj + a quant-matched external MTP drafter (if
        the repo ships one).  Empty when this isn't a GGUF bring (→ pull.sh path).
        A GGUF repo has no config.json, so pull.sh aborts unsupported-format."""
        quant, _ = self._funnel_gguf_selection()
        inv = getattr(self, "_last_inventory", None)
        if not quant or inv is None or not getattr(inv, "has_gguf", False):
            return []
        pats: list[str] = []
        for v in getattr(inv, "gguf_variants", []):
            if v.quant == quant:
                pats += list(getattr(v, "files", []) or [f"*{quant}*.gguf"])
                break
        else:
            pats.append(f"*{quant}*.gguf")
        pats += list(getattr(inv, "gguf_mmproj", []))     # vision projector(s)
        pats.append(f"*mtp*{quant}*.gguf")                # external MTP drafter if present
        seen: set = set()
        return [p for p in pats if p and not (p in seen or seen.add(p))]

    def _bring_expected_size_gb(self) -> Optional[float]:
        """Best-effort size from last Inspect inventory (safetensors total or GGUF pick)."""
        q, gb = self._funnel_gguf_selection()
        if q and gb:
            return gb
        inv = getattr(self, "_last_inventory", None)
        if inv is None:
            return None
        try:
            if getattr(inv, "has_gguf", False) and getattr(inv, "gguf_variants", None):
                sizes = [float(v.size_gb) for v in inv.gguf_variants if v.size_gb]
                return max(sizes) if sizes else None
            if getattr(inv, "safetensors_size_gb", 0):
                return float(inv.safetensors_size_gb)
        except Exception:
            return None
        return None

    def action_bring_cancel_download(self) -> None:
        """[k] — cancel the in-flight ① Bring download (kills the pull.sh / hf
        process group via the runner's SIGINT→TERM→KILL, same path as the catalog
        cancel).  check_action gates this to mode 1 + an active download so the
        shared [k] falls through to serving_stop everywhere else."""
        dls = self._active_bring_download()
        if dls:
            # In-session download → cancel via the runner (SIGINT→TERM→KILL).
            repo = next(iter(dls))
            dls.pop(repo, None)
            self._cancel_bring_download()
        else:
            # Disk-detected download (prior session / bare pull.sh) → kill the
            # lock holder PID directly; the downloader's stale-reclaim frees the
            # lock. (#617)
            repo, info = self._bring_disk_download()
            if info is None:
                return
            self._kill_bring_pid(info.get("pid"))
        try:
            self.query_one("#lane-bring-pane", LaneBringPane).set_weights_line(
                "  [yellow]download cancelled[/yellow] — press [bold]\\[D][/bold] to restart"
            )
        except Exception:
            pass
        self.notify(f"Cancelled download of {repo}.", title="Download", timeout=3)
        self._sync_jobs_chip()

    def action_search_hf(self) -> None:
        """[f] / "Search HF" — the ① Bring HF repo search front-end.  Opens
        SearchHFScreen; a picked repo id fills #lane-bring-url-input and
        refocuses it (manual entry is never touched on Esc or on failure).
        Context-gated to mode 1 · tab-bring (check_action + this guard)."""
        if self._active_mode != 1 or self._active_validate_tab() != "tab-bring":
            return

        def _fill(repo: Optional[str]) -> None:
            if not repo:
                return
            try:
                inp = self.query_one("#lane-bring-url-input", Input)
            except Exception:
                return
            inp.value = repo
            inp.focus()

        # #1153: the modal used to open EMPTY, so anything already typed had to
        # be typed again. Seed it — unless the field holds a path, which is not
        # a search term.
        seed = ""
        try:
            v = self.query_one("#lane-bring-url-input", Input).value.strip()
            if v and not self._looks_like_compose_path(v):
                seed = v
        except Exception:
            pass
        self.push_screen(SearchHFScreen(self._data, initial_query=seed), _fill)

    def action_new_bring(self) -> None:
        """Phase 3 — Ctrl+n: clear ①/② funnel state and start over (no disk wipe)."""
        if self._active_mode != 1:
            return
        self._last_byo = None
        self._bring_swap_compose = ""
        self._last_inventory = None
        try:
            self.query_one("#lane-serve-pane", LaneServePane).set_armed(None)
        except Exception:
            pass
        try:
            pane = self.query_one("#lane-bring-pane", LaneBringPane)
            pane.query_one("#lane-bring-url-input", Input).value = ""
            pane.set_weights_line("")
            pane.set_continue_visible(False)
            pane.show_slug_details("")
            pane.set_next_hint(
                "[dim]next: enter an HF repo and press Inspect[/dim]"
            )
            pane.query_one("#lane-bring-result-card", Static).update(
                "[dim]Enter an HF repo and Inspect — metadata only, no download. "
                "Fit-check unlocks ② Serve.[/dim]"
            )
            try:
                pane.query_one("#lane-bring-stage2-row", Vertical).add_class(
                    "funnel-hidden"
                )
            except Exception:
                pass
        except Exception:
            pass
        try:
            self.query_one("#validate-tabs", TabbedContent).active = "tab-bring"
        except Exception:
            pass
        self._sync_footer_labels()
        self.refresh_bindings()
        self.notify(
            "Bring state cleared — weights on disk kept. Paste a new HF repo.",
            title="New bring", timeout=4,
        )

    def _sync_jobs_chip(self) -> None:
        """Phase 3 B8 — header subtitle for active long jobs (download / full report)."""
        parts: list[str] = []
        dls = self._active_bring_download()
        if dls:
            repo = next(iter(dls))
            short = repo.rsplit("/", 1)[-1]
            parts.append(f"⏳ downloading {short} · [k] cancels")
        if getattr(self, "_full_report_running", False):
            parts.append("⏳ report.sh --full · ③ Gate")
        base = "wired"
        if self._surface == "consumer":
            base = f"{base} · ▸ LEAN"
        self.sub_title = f"{base} · {' · '.join(parts)}" if parts else base

    @work(group="bring-download-ctl")
    async def _cancel_bring_download(self) -> None:
        await self._data.cancel_weights_download()

    @work(exclusive=True, group="bring-download")
    async def run_bring_download_worker(self, repo: str, profile_like: str) -> None:
        """§2b-6/7 — stream the pull.sh download into the weights line, poll to
        TRUE completion, then hand the verdict off an AUTHORITATIVE disk re-stat
        (not the captured apply-swap marker).  Mirrors the catalog run_download's
        robustness so #617's two bugs can't recur: (a) the tracker keeps the run
        visible to a concurrent re-fit-check; (b) the verdict is derived from
        weights-present, so a Route-C download whose weights landed but whose
        marker was missed reads as ✓ (→ ② Serve emit-only), NOT a false failure."""
        import asyncio
        lane_pane = None
        try:
            lane_pane = self.query_one("#lane-bring-pane", LaneBringPane)
        except Exception:
            pass

        from rich.markup import escape

        def _on_line(line: str) -> None:
            if lane_pane is not None:
                clipped = line.strip()[-100:]
                try:
                    lane_pane.set_weights_line(
                        f"  [cyan]⏳ downloading[/cyan] [dim]{escape(clipped)}[/dim] "
                        "[dim](\\[k] cancels)[/dim]"
                    )
                except Exception:
                    pass

        # Route-C fine-tune → apply-swap: pull.sh downloads the brought weights
        # AND emits a serve-locally clone of the sibling compose (--model at the
        # weights). Any other route is the plain Path-B fetch.
        apply_swap = bool(
            self._last_byo is not None
            and getattr(self._last_byo, "route", "") == "C"
        )
        self._bring_swap_compose = ""
        gguf_includes = self._gguf_download_includes()
        handle = await self._data.run_bring_download(
            repo, profile_like, apply_swap=apply_swap,
            gguf_includes=gguf_includes or None, on_line=_on_line,
        )
        # Attach the real handle to the tracker entry (registered synchronously in
        # action_bring_download).  If it's already gone, we were cancelled before
        # the spawn returned — bail without rendering.
        info = self._active_bring_download().get(repo)
        if info is None:
            return
        info["handle"] = handle
        # Poll to true completion (catalog run_download pattern) so the tracker —
        # and thus the "⏳ downloading" fit-check render — stays live for the whole
        # fetch, not just the initial await.
        try:
            while not handle.done.is_set():
                try:
                    await asyncio.wait_for(handle.done.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    continue
        except Exception:
            pass
        # Superseded (exclusive-worker replacement) or [k]-cancelled → the tracker
        # no longer holds this repo.  Do NOT render a stale verdict; the owner of
        # the newer state renders instead.
        if repo not in self._active_bring_download():
            self._sync_jobs_chip()
            return
        self._active_bring_download().pop(repo, None)
        self._sync_jobs_chip()
        if lane_pane is None:
            return
        # AUTHORITATIVE: disk truth (re-stat) wins over the exit code / marker race.
        present = self._data.bring_weights_present(repo)
        swap_compose = self._data.last_swap_compose() if apply_swap else ""
        if apply_swap and swap_compose:
            self._bring_swap_compose = swap_compose
            lane_pane.set_weights_line(
                "  [green]✓ weights + swap compose ready[/green] — "
                "[green]→ ② Serve[/green] [dim](serves the brought model)[/dim]"
            )
        elif present and apply_swap:
            # Weights DID land but no compose was captured — NOT a failure: ② Serve
            # re-emits the swap compose from the present weights (apply-swap
            # --emit-only, no re-download).  #617.
            lane_pane.set_weights_line(
                "  [green]✓ weights downloaded[/green] — [green]→ ② Serve[/green] "
                "[dim](press \\[s]; emits the swap compose from disk — no re-download)[/dim]"
            )
        elif present:
            lane_pane.set_weights_line(
                "  [green]✓ weights downloaded[/green] — "
                "[green]→ ② Serve[/green] [dim](press \\[s] to continue)[/dim]"
            )
        else:
            lane_pane.set_weights_line(
                "  [red]download did not complete[/red] — weights not on disk; "
                "check the pull.sh output [dim](re-press \\[D] to retry)[/dim]"
            )

    # ── Explain ──────────────────────────────────────────────────────────────────────

    @work(group="explain")
    async def run_explain(self, screen: ExplainScreen, slug: str) -> None:
        detail, err = await self._data.explain(slug)
        try:
            screen.set_detail(detail, err)
        except Exception:
            pass

    @work(group="weights-folders")
    async def run_weights_show(self, screen: "WeightsScreen", slug: str) -> None:
        data, err = await self._data.weights_folders(slug)
        try:
            screen.set_show(data, err)
        except Exception:
            pass

    @work(group="weights-folders")
    async def run_weights_plan(self, screen: "WeightsScreen", slug: str, *, allow_shared: bool = False) -> None:
        data, err = await self._data.weights_remove_plan(slug, allow_shared=allow_shared)
        try:
            screen.set_plan(data, err)
        except Exception:
            pass

    @work(group="weights-remove-watch")
    async def _watch_weights_remove(self, plan: ActionPlan, state: Any) -> None:
        """A dispatched removal: wait for weights.sh to finish, say how it went,
        then re-read the catalog so the weights column (⬇ / ⚠) catches up for
        every slug the removal touched.  weights.sh re-checks everything itself;
        a non-zero exit means it refused or stopped, and it deleted nothing it
        hadn't re-verified."""
        import asyncio

        done = getattr(state, "done", None)
        if done is not None:
            try:
                await asyncio.wait_for(done.wait(), timeout=900)
            except asyncio.TimeoutError:
                pass
        slug = plan.cmd[3] if len(plan.cmd) > 3 else ""
        code = getattr(state, "exit_code", None)
        if code == 0:
            self.notify(f"✓ {plan.description}", title="Weights", timeout=6)
        elif code is not None:
            self.notify(
                f"weights.sh exited {code} for {slug} — run `bash scripts/weights.sh remove "
                f"{slug} --dry-run` to see why.",
                title="Weights", severity="warning", timeout=10,
            )
        self.load_catalog()

    # ── The reconcile gate (called by the confirm modal on mount) ────────────────────

    @work(group="reconcile")
    async def run_reconcile_for_modal(self, screen: ConfirmActionScreen, plan: ActionPlan) -> None:
        """Re-run the FRESH reconcile gate for a pending write, push verdict back
        into the confirm modal.  Pending GPUs are inferred from the plan kind
        (None = conservative both-cards for a serve/scene).

        A plan that does NOT claim a GPU (``requires_reconcile=False`` — a
        validation launch, the c3t Evaluate hand-off, submit-bench, power-cap,
        cap-sweep, the promote write) is reported trivially-safe: the reconcile gate
        only models GPU contention, and these actions legitimately run WHILE a
        model is serving (busy GPUs are EXPECTED — gating Evaluate on 'GPU free'
        would wrongly disable it against the very target it evaluates).  These
        still go through the confirm modal (``requires_confirm``), just not the
        GPU gate."""
        if not plan.requires_reconcile:
            try:
                screen.set_reconcile(ReconcileResult(safe=True, action=f"{plan.kind}:{plan.description}"))
            except Exception:
                pass
            return
        pending = self._pending_gpus_for(plan)
        rec = await self._data.reconcile_before_write(
            f"{plan.kind}:{plan.description}",
            pending_gpus=pending,
            variants=self._variants or None,
            target=getattr(plan, "target", "") or "",
            replaces_catalog=bool(getattr(plan, "replaces_catalog", False)),
        )
        try:
            screen.set_reconcile(rec)
        except Exception:
            pass

    def _pending_gpus_for(self, plan: ActionPlan) -> Optional[list[int]]:
        """The GPUs a write wants: the plan's own (a pod's up names its cards).
        None → the gate checks EVERY card, or a target container's own cards
        (#1939: the confirm and execute_action read the same plan fields, so the
        verdict shown is the verdict acted on)."""
        return list(plan.gpus) if getattr(plan, "gpus", None) is not None else None

    # ── Write dispatch (GATED · execution mocked in tests, NEVER live this phase) ────

    @work(exclusive=True, group="dispatch")
    async def dispatch_action(self, plan: ActionPlan) -> None:
        """Execute a confirmed write ActionPlan through the gated executor.

        ⚠️  WRITE PATH.  ``execute_action`` re-runs the reconcile gate itself and
        refuses if unsafe (unless the plan carries an explicit force + reason).
        The actual command is streamed via the core SubprocessRunner — in this
        phase that runner is NEVER executed live; tests inject a fake.

        Serialized two ways: ``exclusive=True`` on this worker group means a
        second dispatch cancels/queues rather than racing; and
        ``execute_action`` holds ``CockpitData._write_lock`` across the
        gate→write window so even direct concurrent calls can't TOCTOU the gate.
        """
        self._note_activity()
        if plan.kind in self._DOCKER_BURST_KINDS:
            import time as _t
            self._docker_burst_until = _t.monotonic() + self._DOCKER_BURST_SECS
        live = self._serve_live_pane()
        executed, rec, _state = await self._data.execute_action(
            plan, variants=self._variants or None
        )
        if not executed:
            summary = rec.conflict_summary if rec else "unknown"
            self.notify(
                f"Refused — gate unsafe (collides with: {summary}). Use Force to override.",
                title="Reconcile gate",
                severity="warning",
                timeout=6,
            )
            if live is not None and plan.kind == "serve":
                self._reveal_serve_live()
                live.append_line(f"[red]✗ refused[/red] — {plan.description} (gate unsafe: {summary})")
                # Surface the problem-report affordance AT the failure (design:
                # "surfaced *at* the failure") and capture the failure context so
                # [!] assembles a paste-ready issue with the readily-available log.
                self._capture_serve_failure(plan, f"✗ refused — {plan.description} (gate unsafe: {summary})")
                live.append_line("[dim]press ! to report this[/dim]")
            return
        self.notify(
            f"{plan.description} dispatched.",
            title="Action",
            severity="information",
            timeout=4,
        )
        if plan.kind == "serve":
            # A successful serve clears any stale failed-serve context so a later
            # [!] reports THIS state, not a PRIOR failure (R2b verify fix).
            self._problem_slug = ""
            self._problem_boot_log = ""
        # A1: re-poll the estate after EVERY successful GPU-mutating write so the
        # Operate panes / rail / GPU bars / the Run catalog marker reflect the new
        # rig state — not just power_cap.  These are READS that run AFTER the
        # reconcile gate passed (execute_action returned executed=True); a REFUSED
        # write returned above and never reaches here.
        #
        #  - SYNCHRONOUS kinds (power_cap, scene-switch, estate-down, container
        #    restart/stop/rm) take effect by the time execute_action returns →
        #    re-poll immediately, like power_cap always has.
        #  - SERVE is ASYNC (the engine boots over ~tens of seconds) → a single
        #    immediate re-poll would still show the OLD/empty state.  Instead arm
        #    a DEFERRED watcher that re-polls every few seconds until the booted
        #    slug matches (or it times out).  See _start_pending_serve_watch.
        _SYNC_REPOLL_KINDS = {
            "power_cap",      # power-cap set/sweep
            "power_cap_sweep",
            "scene",          # gpu-mode scene switch
            "estate_down",    # estate_cli down (stop all)
            "container",      # docker restart/stop <name>
            "container_rm",   # docker rm <name>
        }
        if plan.kind in _SYNC_REPOLL_KINDS:
            self.load_estate()
        # A registry WRITE changes what the CATALOG lists, and nothing re-read
        # it — so after ⑤ Promote registered a slug, or the local-layer view
        # removed/renamed one, the table kept showing the OLD registry until the
        # user pressed [r] themselves (reported on the first real use of the
        # #1153 remove).  The estate re-poll above is the wrong instrument: the
        # rig didn't change, the registry did.  Re-read it on the same
        # successful-write path (a REFUSED write returned above and never
        # reaches here).  load_catalog is @work(exclusive, group="catalog"), so
        # this coalesces with any in-flight load rather than racing it, and it
        # no-ops safely when the pane isn't mounted.
        _REGISTRY_REPOLL_KINDS = {
            "promote_catalog",   # ⑤ registers a NEW local entry
            "local_remove",      # #1153 local-layer management
            "local_rename",
            "local_update",
        }
        if plan.kind in _REGISTRY_REPOLL_KINDS:
            self.load_catalog()
        if plan.kind == "weights_remove":
            # The removal runs in the background; re-read the catalog when it ENDS,
            # not now (an immediate re-read would race the deletion).
            self._watch_weights_remove(plan, _state)
        if plan.kind == "serve":
            if live is not None:
                # Reveal the transient Run boot pane (Fold 2).  Do NOT print the
                # old inert "(boot log streams here)" — nothing actually streams
                # into this pane yet; be honest that we're WATCHING for the model
                # to come up (the deferred re-poll resolves the terminal state).
                self._reveal_serve_live()
                live.clear_log()
                slug = self._serve_slug_for(plan)
                live.append_line(
                    f"[green]▶ launching[/green] {slug or plan.description} — "
                    f"watching for it to come up…"
                )
            # A1/A10: arm the deferred re-poll that resolves the LivePane terminal
            # state (✓ serving / still booting / ✗ did not come up).
            self._start_pending_serve_watch(plan)

    @staticmethod
    def _is_generated_serve(plan: ActionPlan) -> bool:
        """A generated/BYO serve launches via ``docker compose -f <path> up -d``
        (serve_generated), NOT a registry ``switch.sh <slug>``.  Such a plan has
        no registry slug — `cmd[-1]` is `-d`, so we must NOT slug-match it."""
        cmd = getattr(plan, "cmd", None) or []
        return bool(cmd) and cmd[0] == "docker"

    def _serve_slug_for(self, plan: ActionPlan) -> str:
        """Best-effort slug for a REGISTRY serve plan: the staged entry, else the
        last cmd arg of ``switch.sh <slug>`` (handles ``--force <slug>``).

        Returns "" for a generated/BYO serve (``docker compose … up -d``): it has
        no registry slug, and deriving one from `cmd[-1]` would yield `-d` (which
        never matches a registry `matched_slug` → the LivePane would hang forever).
        The generated lane resolves its terminal state from a NEW container
        appearing, not a slug match — see _start_pending_serve_watch."""
        if self._is_generated_serve(plan):
            return ""
        if self._staged_entry is not None:
            s = getattr(self._staged_entry, "slug", "") or ""
            if s:
                return s
        if plan.cmd:
            return plan.cmd[-1]
        return ""

    # ── A1/A10: deferred serve re-poll (the boot is ASYNC) ───────────────────────────

    def _start_pending_serve_watch(self, plan: ActionPlan) -> None:
        """Arm the deferred re-poll for a just-dispatched serve.

        The engine boots asynchronously, so we can't re-poll once and know the
        result.  Record the slug we're waiting for, then schedule a repeating
        re-poll (cheap — one load_estate per tick).  Each poll calls
        _resolve_pending_serve; when the booted slug matches we stamp
        "✓ serving …" and stop, on timeout "… still booting", and the failure
        path (_capture_serve_failure) handles "✗ did not come up".

        Don't stack duplicate watchers: cancel any prior pending-serve timer
        first so a rapid second serve replaces (not duplicates) the watch."""
        self._cancel_pending_serve_timer()
        # MUST-FIX 1: a generated/BYO serve has no registry slug — resolve its
        # terminal state from a NEW container appearing rather than a slug match.
        self._pending_serve_generated = self._is_generated_serve(plan)
        if self._pending_serve_generated:
            self._pending_serve_slug = ""
            # Baseline is seeded from the FIRST post-launch poll (None until then)
            # so a stale/empty cached snapshot can't make a pre-existing container
            # look "new".  The new container coming up is the ✓ launched signal.
            self._pending_serve_baseline = None
        else:
            self._pending_serve_slug = self._serve_slug_for(plan)
            self._pending_serve_baseline = None
        self._pending_serve_model = ""
        self._pending_serve_port = 0
        self._pending_serve_attempts = 0
        # NH5: a generated serve has no slug AND (until the first poll) an empty
        # baseline-relative match — but it IS pending; track that we're watching
        # so the timer-arm-failure path below can honestly bail it out too.
        watching = bool(self._pending_serve_slug) or self._pending_serve_generated
        # Kick an immediate poll (so a fast boot resolves at once), then repeat.
        self.load_estate()
        try:
            self._pending_serve_timer = self.set_interval(
                self._SERVE_REPOLL_SECS, self._poll_pending_serve
            )
        except Exception:
            # NH5: _pending_serve_slug was committed BEFORE the timer armed; if
            # set_interval raised, there's no timer to ever resolve the LivePane
            # → it would hang on "watching…".  Clear the pending state and stamp
            # an honest line so the user knows to refresh manually.
            self._pending_serve_timer = None
            self._pending_serve_slug = ""
            self._pending_serve_generated = False
            self._pending_serve_baseline = None
            if watching:
                live = self._serve_live_pane()
                if live is not None:
                    live.append_line(
                        "[yellow]…[/yellow] could not arm watcher — "
                        "press r to refresh"
                    )

    def _poll_pending_serve(self) -> None:
        """One deferred re-poll tick for a pending serve: bump the attempt count,
        re-poll the estate (which calls _resolve_pending_serve with the fresh
        match), and on timeout stamp the 'still booting' line + stop."""
        # A registry serve is identified by its pending slug; a generated/BYO
        # serve has no slug and is identified by the generated flag.
        if not self._pending_serve_slug and not self._pending_serve_generated:
            self._cancel_pending_serve_timer()
            return
        self._pending_serve_attempts += 1
        if self._pending_serve_attempts > self._SERVE_REPOLL_MAX_ATTEMPTS:
            # Timed out without a match — honest "still booting", offer a refresh.
            live = self._serve_live_pane()
            if live is not None:
                live.append_line(
                    f"[yellow]…[/yellow] still booting — press r to refresh"
                )
            self._pending_serve_slug = ""
            self._pending_serve_generated = False
            self._pending_serve_baseline = None
            self._cancel_pending_serve_timer()
            return
        self.load_estate()

    def _resolve_pending_serve(self, state: EstateState) -> None:
        """A1/A10: called from load_estate with each fresh snapshot.  Resolve the
        serve LivePane terminal state from THIS poll.  A no-op when no serve is
        pending.

        Two lanes:
          - REGISTRY serve (`switch.sh <slug>`): wait for the estate's
            `matched_slug` to equal the served slug → "✓ serving <model> · :<port>".
          - GENERATED/BYO serve (`docker compose … up -d`): there is NO registry
            slug (MUST-FIX 1), so wait for a NEW container — one not present at
            launch — to appear in `state.containers` → "✓ launched <name> · :<port>".
            If it happens to registry-match we still surface the model/port."""
        if self._pending_serve_generated:
            self._resolve_pending_generated_serve(state)
            return
        slug = self._pending_serve_slug
        if not slug:
            return
        matched = (state.matched_slug or "").strip()
        if matched and matched == slug:
            live = self._serve_live_pane()
            if live is not None:
                tgt = state.target
                model = (getattr(tgt, "model", "") or "").strip() or matched
                port = getattr(tgt, "host_port", 0) or 0
                tail = f" · :{port}" if port else ""
                live.append_line(f"[green]✓ serving[/green] {model}{tail}")
            self._pending_serve_slug = ""
            self._cancel_pending_serve_timer()

    def _resolve_pending_generated_serve(self, state: EstateState) -> None:
        """MUST-FIX 1: terminal-state resolver for a generated/BYO serve.  Stamps
        "✓ launched <name>" the moment a container NOT in the launch-time baseline
        appears in the estate.  No registry slug is involved, so a STALE staged
        catalog slug can NEVER drive a false "✓ serving <that model>"."""
        containers = list(getattr(state, "containers", None) or [])
        names = {
            getattr(c, "name", "") for c in containers if getattr(c, "name", "")
        }
        # Seed the baseline from the FIRST post-launch poll: containers already
        # present now are NOT the freshly-launched one.  (A real boot takes
        # seconds, so the engine container won't be up on this first immediate
        # poll — and even if it raced, we'd just need one more tick.)
        if self._pending_serve_baseline is None:
            self._pending_serve_baseline = names
            return
        new = [
            c for c in containers
            if getattr(c, "name", "") and getattr(c, "name", "") not in self._pending_serve_baseline
        ]
        if not new:
            return
        # Prefer an engine container (it's the served model); else the first new.
        cont = next((c for c in new if getattr(c, "kind", "") == "engine"), new[0])
        live = self._serve_live_pane()
        if live is not None:
            name = getattr(cont, "name", "") or "container"
            # If the estate registry-matched the running engine, surface the
            # model + port; otherwise just the container name (honest — a BYO
            # compose may not match any registry slug).
            tgt = state.target
            model = (getattr(tgt, "model", "") or "").strip()
            port = getattr(cont, "host_port", 0) or getattr(tgt, "host_port", 0) or 0
            tail = f" · :{port}" if port else ""
            label = f"{name}" + (f" ({model})" if model else "")
            live.append_line(f"[green]✓ launched[/green] {label}{tail}")
        self._pending_serve_generated = False
        self._pending_serve_baseline = None
        self._pending_serve_slug = ""
        self._cancel_pending_serve_timer()

    def _cancel_pending_serve_timer(self) -> None:
        timer = getattr(self, "_pending_serve_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._pending_serve_timer = None

    def serve_failed(self, plan: ActionPlan, last_line: str) -> None:
        """A10: a detected serve failure → stamp the ✗ terminal line + capture the
        context for the [!] report.  Stops any pending-serve watcher (the boot is
        resolved — it failed).  Reuses _capture_serve_failure for the report
        context.  (Hook for the live SubprocessRunner failure callback in R5;
        tests drive it directly.)"""
        self._pending_serve_slug = ""
        self._pending_serve_generated = False
        self._pending_serve_baseline = None
        self._cancel_pending_serve_timer()
        live = self._serve_live_pane()
        if live is not None:
            self._reveal_serve_live()
            live.append_line(
                f"[red]✗ did not come up[/red] — press ! to report"
            )
        self._capture_serve_failure(plan, last_line)

    def _serve_live_pane(self) -> Optional[LivePane]:
        try:
            return self.query_one("#serve-live", LivePane)
        except Exception:
            return None

    def _reveal_serve_live(self) -> None:
        """Show the transient Run boot-output LivePane (hidden until a serve)."""
        try:
            self.query_one("#serve-live", LivePane).add_class("serving")
        except Exception:
            pass

    def _capture_serve_failure(self, plan: ActionPlan, last_line: str) -> None:
        """Capture a failed serve's context for the [!] problem report (R2b).

        Records the slug being served + the boot-log line(s) that describe the
        failure so ``problem_report`` can assemble a paste-ready issue from the
        readily-available context.  Best-effort: slug from the staged entry, else
        the last cmd arg of the serve plan (``switch.sh <slug>``)."""
        slug = ""
        if self._staged_entry is not None:
            slug = getattr(self._staged_entry, "slug", "") or ""
        if not slug:
            slug = self._target_slug or ""
        if not slug and plan.cmd:
            # The slug is the LAST arg of a serve plan — handles both
            # `switch.sh <slug>` and `switch.sh --force <slug>` (where cmd[2]
            # would wrongly be "--force").
            slug = plan.cmd[-1]
        self._problem_slug = slug
        self._problem_boot_log = last_line

    # ── Mode switching ───────────────────────────────────────────────────────────────

    def _switch_mode(self, index: int) -> None:
        # 2-mode merge: mode 0 = merged Run & Operate (#panel-run), mode 1 = the
        # Bring & Validate lane (#panel-validate).  #panel-operate is gone (its
        # tabs folded into #panel-run).
        panel_ids = ["panel-run", "panel-validate"]
        for i, pid in enumerate(panel_ids):
            try:
                panel = self.query_one(f"#{pid}")
                if i == index:
                    panel.add_class("active")
                else:
                    panel.remove_class("active")
            except Exception:
                pass
        try:
            self.query_one("#mode-switcher", ModeSwitcher).set_active(index)
        except Exception:
            pass
        self._active_mode = index
        if index != 0:
            # Leaving the merged mode — log-follow can only be armed in mode 0;
            # disarm on leave (no background polling; re-entry starts in OFF).
            self._log_follow_disarm()
        # Refresh the footer so bindings shown/hidden update immediately.
        self._sync_footer_labels()
        self.refresh_bindings()
        # Move focus to the mode's primary interactive widget so context
        # keys and ⏎ act on the right thing immediately.
        self._focus_mode_primary(index)
        # The merged Run & Operate mode hosts the live estate (Orchestration /
        # Containers / Doctor tabs) — poll the estate on entry.  load_estate chains
        # the Doctor read at its END (its profile-triage consumes the target the
        # poll captures, so it must run AFTER the poll, not race it).
        if index == 0:
            self.load_estate()
        # Bring & Validate lane is live too — load the evidence read AND prime the
        # live target: [v] Evaluate consumes _target_obj, which only load_estate
        # writes.  Without this, entering the lane directly (key 2) leaves
        # _target_obj=None → "nothing to evaluate" even with a model live.
        # load_estate best-effort-guards every merged-mode pane query_one, so it is
        # safe to call when those panes aren't shown.
        elif index == 1:
            self._load_validate()
            self.load_estate()

    def _focus_mode_primary(self, index: int) -> None:
        """Move focus to the mode's primary interactive widget after a mode switch.

        Deferred via call_after_refresh so this runs AFTER any pending
        call_after_refresh callbacks from on_tabbed_content_tab_activated (which
        are enqueued during mount) — ensuring mode-switch focus wins."""
        def _do() -> None:
            # DRY: resolve the active tab's primary list via the SHARED
            # _TAB_PRIMARY_LIST (the same helper the arrow-descent actions use)
            # rather than a hand-coded tab→table chain.  ``index`` is the mode being
            # entered; _switch_mode / on_mount set self._active_mode = index BEFORE
            # this deferred body runs, so the helpers resolve the right mode.
            try:
                tbl = self._primary_list_for_active_tab()
                if tbl is not None:
                    tbl.focus()
                elif index == 1:
                    # Lane table-less stage (① Bring / ② Serve / ⑤ Promote): focus
                    # the lane tab bar (a ContentTabs — not an Input — so 1/2 + [ ]
                    # still route, and there's always a VISIBLE focus, not None)
                    # rather than leaving a focus black hole now the footer is out of
                    # the Tab chain.
                    bar = self._active_tab_bar()
                    if bar is not None:
                        bar.focus()
                # mode-0 Doctor (also no table) is read-only → leave focus unset.
            except Exception:
                pass
        self.call_after_refresh(_do)

    # ── BUG 2: ModeSwitcher keyboard navigation (Modes rail ↕ tab bar ↕ list) ──────

    def _switch_mode_keep_modes_focus(self, index: int) -> None:
        """Switch the active mode (real path — content + highlight + bindings all
        update as 1/2 do) but KEEP focus on the ModeSwitcher, so the user can keep
        arrowing through modes.  _switch_mode → _focus_mode_primary moves focus to
        the mode's primary widget; we re-home it on the ModeSwitcher afterwards
        (deferred so it wins over _focus_mode_primary's own call_after_refresh)."""
        self._switch_mode(index)

        def _refocus_modes() -> None:
            try:
                self.query_one("#mode-switcher", ModeSwitcher).focus()
            except Exception:
                pass
        self.call_after_refresh(_refocus_modes)

    def _descend_from_modes(self) -> None:
        """Tab/Enter from the focused ModeSwitcher → DESCEND into the content:
        focus the active tab's primary list, or (no list) the tab bar.  Reuses the
        same resolution the mode-switch / arrow-descent paths use so the target
        never drifts."""
        try:
            tbl = self._primary_list_for_active_tab()
            if tbl is not None:
                tbl.focus()
                return
            bar = self._active_tab_bar()
            if bar is not None:
                bar.focus()
        except Exception:
            pass

    def _load_validate(self) -> None:
        """Kick the Validate read workers (evidence).
        Best-effort — a failing leg doesn't block the rest.  The Run pane is
        launch-driven (no background read).  R2a moved Doctor to Operate, so
        Validate no longer kicks load_doctor here (that fires on Operate entry)."""
        self.load_evidence()

    # ── Actions ──────────────────────────────────────────────────────────────────────

    def action_mode_run(self) -> None:
        # Mode 0 is the MERGED Run & Operate (Catalog · Orchestration · Containers
        # · Doctor in one TabbedContent).
        self._switch_mode(0)

    def action_mode_operate(self) -> None:
        # 2-mode merge: Operate folded into the merged mode 0.  Kept as a harmless
        # alias (the palette "Operate mode" command + any edge reference) — lands on
        # the merged mode, then jumps to the Orchestration tab so the verb still
        # means "show me the live estate".
        self._switch_mode(0)
        try:
            self.query_one("#operate-tabs", TabbedContent).active = "tab-orchestration"
        except Exception:
            pass

    def action_mode_validate(self) -> None:
        # Belt-and-suspenders surface guard: Bring & Validate is the producer lane,
        # hidden on the LEAN surface.  The binding is already gated by check_action's
        # surface gate, but guard the action too so no programmatic / edge path can
        # land a lean-surface user in the producer mode.
        if self._surface != "producer":
            return
        self._switch_mode(1)
        # Emphasise the verb that fits the field's CURRENT contents (empty on a
        # fresh entry → Search), so the lane never opens with three
        # identical-looking buttons and no hint where to start.
        try:
            self._sync_bring_action_emphasis(
                self.query_one("#lane-bring-url-input", Input).value
            )
        except Exception:
            pass

    def action_toggle_contribute(self) -> None:
        """[C] — the LEAN-view toggle (surface inversion).

        Both modes show by DEFAULT (the full/"producer" surface).  This toggle
        flips to a LEAN view ("consumer" surface) that HIDES the Bring & Validate
        mode + the producer-only verbs, for a consumer who wants the minimal rig
        view — and back.  The split gates the producer ENGINE, never the consumer
        share-back (rig report / submit bench / report problem stay reachable lean).

        On toggle we (1) flip self._surface, (2) re-render the ModeSwitcher so it
        shows 1↔2 modes (set_surface), (3) refresh_bindings() so the _PRODUCER_ONLY
        actions gate/ungate immediately, (4) persist via save_surface_setting so
        resolve_surface picks it up next launch, and (5) notify the new view.  The
        Bring & Validate lane panel is always mounted (gated by check_action, not
        conditionally composed), so there is nothing to mount/unmount — only the
        gating + the rail change.

        EDGE: switching to LEAN while the user is IN the now-hidden Bring & Validate
        mode (mode 1) would strand them, so we first switch them to the merged mode
        0.  Going back to full from the merged mode just re-reveals mode 1 — no
        forced switch."""
        new_surface = "consumer" if self._surface == "producer" else "producer"
        lean = new_surface == "consumer"
        # EDGE: going lean while stranded in the now-hidden lane → merged mode 0.
        if lean and self._active_mode == 1:
            self._switch_mode(0)
        self._surface = new_surface
        # The LEAN view carries a sub-title indicator; the full view is unmarked.
        if lean:
            self.sub_title = f"{self.SUB_TITLE} · ▸ LEAN"
        else:
            self.sub_title = self.SUB_TITLE
        # Re-render the rail (show/hide mode 1 — a pure .mode-hidden class flip),
        # then re-assert the active highlight on the still-valid current mode
        # (defensive/idempotent — set_surface doesn't touch the active index).
        try:
            ms = self.query_one("#mode-switcher", ModeSwitcher)
            ms.set_surface(new_surface)
            ms.set_active(self._active_mode)
        except Exception:
            pass
        # Re-gate the producer-only actions/modes for the new surface.
        self.refresh_bindings()
        # Persist for next launch (test-injectable via C3_CONFIG_DIR).
        from .__main__ import save_surface_setting
        save_surface_setting(new_surface)
        if lean:
            self.notify(
                "▸ Lean view — Bring & Validate hidden (press C to restore)",
                title="Lean view",
                timeout=4,
            )
        else:
            self.notify(
                "Full view — Bring & Validate restored",
                title="Lean view",
                timeout=3,
            )

    def action_toggle_rail(self) -> None:
        """[.] — collapse / restore the left rail (Modes + Estate).

        When hidden, the content area expands to the full terminal width; when
        shown, the rail returns.  This is a pure view toggle — it never touches
        the active mode, the surface, or any write.  We must NOT strand focus:
        the rail's only focusable child is the ModeSwitcher (a Static — not
        focusable), and the mode keys 1/2 are app-level BINDINGS (not widget
        focus dependent), so hiding the rail can't break mode switching.  But if
        focus happened to land inside the rail subtree we move it back to the
        active mode's primary widget so a hidden-but-focused widget can't swallow
        keys."""
        try:
            rail = self.query_one("#left-rail", Vertical)
        except Exception:
            return
        hide = "rail-hidden" not in rail.classes
        if hide:
            # If focus is somewhere in the rail subtree, re-home it before hiding.
            focused = self.focused
            if focused is not None:
                node = focused
                in_rail = False
                while node is not None:
                    if node is rail:
                        in_rail = True
                        break
                    node = node.parent
                if in_rail:
                    self._focus_mode_primary(self._active_mode)
            rail.add_class("rail-hidden")
        else:
            rail.remove_class("rail-hidden")

    # ── Batch 4 · copy-to-clipboard + horizontal scroll ──────────────────────────

    def _serving_endpoint_url(self) -> str:
        """F3: the serving endpoint URL (``http://<lan>:<port>/v1``) from the
        CACHED estate state — '' when nothing is serving / port unknown. Same
        LAN-IP derivation as switch.sh's ready-line (services.lan_ip)."""
        state = getattr(self, "_last_estate_state", None)
        port = getattr(getattr(state, "target", None), "host_port", 0) or 0
        if not port:
            return ""
        try:
            lan = self._data.lan_ip()
        except Exception:
            lan = "localhost"
        return f"http://{lan}:{port}/v1"

    def action_copy_endpoint(self) -> None:
        """[u] — copy the serving API URL (the "point your agent here" string).
        No-ops with a notify when nothing is serving."""
        url = self._serving_endpoint_url()
        if not url:
            self.notify(
                "No model serving — nothing to point an agent at yet.",
                title="API URL", severity="warning", timeout=3,
            )
            return
        self.copy_to_clipboard(url)
        self.notify(
            f"Copied API URL: {url}  (OpenAI-compatible · no auth)",
            title="API URL", severity="information", timeout=4,
        )

    def action_copy_context(self) -> None:
        """[Y] — yank the contextually-relevant text to the system clipboard.

        DataTable cells can't be drag-selected (Textual ``ALLOW_SELECT`` is False
        on tables), so a context-aware copy is the reliable path.  Priority:
        (1) an active text selection (a Static body the user dragged), (2) the
        open modal's paste-ready body (report / explain / evidence), (3) the
        highlighted row's primary id (catalog slug / scene / container / run tag).
        Uses ``copy_to_clipboard`` (OSC52) — works over SSH on an OSC52-capable
        terminal; no-ops with a notify when there's nothing to copy."""
        text, what = self._resolve_copy_text()
        if not text:
            self.notify(
                "Nothing to copy here — highlight a row or open a report first.",
                title="Copy", severity="warning", timeout=3,
            )
            return
        self.copy_to_clipboard(text)
        preview = " ".join(text.split())
        if len(preview) > 56:
            preview = preview[:55] + "…"
        self.notify(
            f"Copied {what} to clipboard: {preview}",
            title="Copy", severity="information", timeout=3,
        )

    def action_settings(self) -> None:
        """[S] — open Settings (MODEL_DIR + HF_TOKEN + director placement)."""
        hf_src = self._data.setting_source("HF_TOKEN") or ""
        if hf_src == "shell" and getattr(self._data, "_hf_token_injected", False):
            hf_src = self._data.saved_setting_source("HF_TOKEN")
        self.push_screen(
            SettingsScreen(
                self._data.weights_model_dir(),
                bool(self._data.hf_token()),
                self._data.director_device(),
                log_enabled=self._c3_log_enabled,
                log_path=str(getattr(self._session_log, "path", "") or ""),
                log_env_override=self._c3_log_env_override,
                model_dir_source=(
                    "" if getattr(self._data, "_model_dir", None)
                    else self._data.setting_source("MODEL_DIR") or ""),
                hf_token_source=hf_src,
                model_dir_2=(self._data.setting("MODEL_DIR_2") or ""),
            )
        )

    def apply_settings(
        self,
        *,
        model_dir: str,
        hf_token: str,
        director_device: str = "gpu0",
        log_enabled: Optional[bool] = None,
        model_dir_2: Optional[str] = None,
    ) -> None:
        """Persist + apply Settings (club-3090#1466).  MODEL_DIR and the director
        placement (STUDIO_DIRECTOR_DEVICE — applied on the next ai-studio start)
        are stored in club3090.env and the HF token in secrets.env (0600), through
        the one writer: the settings switch.sh, setup.sh and gpu-mode read, so c3
        and the scripts can't disagree about where the weights are.  The master
        logging switch is c3's own and stays in c3-settings.json.

        Empty text fields are no-ops, except the second models folder (MODEL_DIR_2;
        ``None`` = leave it alone), which an empty field turns off.  A value the writer refuses (one bash,
        docker compose and systemd would read differently) is reported — by key
        and reason, never the value — and not saved.  A value the shell also
        sets is saved, and c3 says the shell wins (as it does for every script).
        A model-dir change re-stats the catalog."""
        import os as _os

        from rich.markup import escape

        from .__main__ import load_settings, save_settings
        from .settings_store import SettingsError

        data = self._data
        saved: list[str] = []
        errors: list[str] = []
        shell_wins: list[str] = []

        def _store(label: str, values: dict, *, secret: bool = False) -> bool:
            try:
                data.store_settings(values, secret=secret)
            except SettingsError as e:
                errors.append(f"{label}: {escape(str(e))}")
                return False
            return True

        dir_saved = False
        if model_dir and model_dir != data.weights_model_dir():
            if _store("model dir", {"MODEL_DIR": model_dir}):
                saved.append("model dir")
                dir_saved = True
                # The settings decide from here on (an explicit override would
                # keep showing the old dir — e.g. a pre-#1466 fallback).
                data._model_dir = None
                if data.setting_source("MODEL_DIR") == "shell":
                    shell_wins.append("MODEL_DIR")
        if model_dir_2 is not None and model_dir_2 != (data.setting("MODEL_DIR_2") or ""):
            why = data.check_second_model_dir(model_dir_2) if model_dir_2 else ""
            if why:
                errors.append(f"second models folder: {escape(why)}")
            elif _store("second models folder", {"MODEL_DIR_2": model_dir_2}):
                saved.append("second models folder" if model_dir_2 else "second models folder → none")
                dir_saved = True
                if data.setting_source("MODEL_DIR_2") == "shell":
                    shell_wins.append("MODEL_DIR_2")
        if dir_saved:
            for problem in data.link_second_model_dir():
                self.notify(escape(problem), title="Settings", severity="warning", timeout=12)
        if hf_token:
            if _store("HF token", {"HF_TOKEN": hf_token}, secret=True):
                saved.append("HF token")
                if _os.environ.get("HF_TOKEN") and not getattr(data, "_hf_token_injected", False):
                    shell_wins.append("HF_TOKEN")
                else:
                    # c3's own children (downloads, HF search) inherit it now.
                    _os.environ["HF_TOKEN"] = hf_token
                    data._hf_token_injected = True
        if director_device and director_device != data.director_device():
            if _store("director placement", {"STUDIO_DIRECTOR_DEVICE": director_device}):
                saved.append(f"director → {director_device} (next ai-studio start)")
                if data.setting_source("STUDIO_DIRECTOR_DEVICE") == "shell":
                    shell_wins.append("STUDIO_DIRECTOR_DEVICE")
        s = load_settings()
        if (
            log_enabled is not None
            and not self._c3_log_env_override
            and log_enabled != s.get("logging_enabled")
        ):
            s["logging_enabled"] = bool(log_enabled)
            save_settings(s)
            saved.append("logging")
        if errors:
            self.notify("Not saved — " + " · ".join(errors), title="Settings",
                        severity="error", timeout=12)
        if saved:
            msg = "Saved: " + ", ".join(saved) + "."
            if shell_wins:
                msg += (f" {', '.join(shell_wins)} is also set in your shell, which wins "
                        "for this session and for launches from it.")
            self.notify(msg, title="Settings", severity="warning" if shell_wins else "information",
                        timeout=8 if shell_wins else 4)
        elif not errors:
            self.notify("No changes.", title="Settings", timeout=2)
        if log_enabled is not None and not self._c3_log_env_override:
            self.configure_session_logging(log_enabled)
        if dir_saved:
            self.load_catalog()   # re-stat weights against the (possibly new) dir

    def configure_session_logging(self, enabled: bool) -> None:
        """Apply the master switch without logging settings or environment data."""
        from .session_logging import SessionLog

        enabled = bool(enabled)
        if enabled and self._session_log is None:
            self._session_log = SessionLog()
        elif not enabled and self._session_log is not None:
            self._session_log.close()
            self._session_log = None
        self._c3_log_enabled = enabled
        self._data.set_logging_enabled(enabled)

    async def _dispatch_action(self, namespace, action_name: str, params) -> bool:
        """Log action names only; parameters may contain user-entered values."""
        logger = logging.getLogger("club3090_cockpit")
        logger.info("action %s target=%s", action_name, type(namespace).__name__)
        try:
            return await super()._dispatch_action(namespace, action_name, params)
        except Exception:
            logger.exception("action %s failed", action_name)
            raise

    def _log_unhandled_exception(self, error: Exception) -> None:
        logging.getLogger("club3090_cockpit").error(
            "unhandled exception",
            exc_info=(type(error), error, error.__traceback__),
        )

    def _handle_exception(self, error: Exception) -> None:
        """Capture Textual/asyncio failures before Textual tears down the app."""
        self._log_unhandled_exception(error)
        super()._handle_exception(error)

    def on_unmount(self) -> None:
        if self._session_log is not None:
            self._session_log.close()
            self._session_log = None

    def on_mouse_down(self, event) -> None:
        """RIGHT-CLICK → copy.  A TUI captures the mouse, so the terminal's native
        select-and-right-click-copy is suppressed (the app receives the events).
        We restore the expectation: right-click copies the active Textual selection
        (drag across a card/report/preview — a Static — to select), or, when there
        is none (e.g. over a DataTable, which can't be drag-selected), the
        contextual text — the highlighted row's slug.  The hard, cross-terminal
        path for copying ARBITRARY on-screen text stays the terminal's own
        selection: hold Shift (or Option on macOS) while dragging to bypass the
        app's mouse capture, then the terminal's copy."""
        self._note_activity()
        if getattr(event, "button", 0) != 3:   # 3 = right button
            return
        self.action_copy_context()

    def _resolve_copy_text(self) -> tuple[str, str]:
        """Return ``(text, label)`` for [Y] — '' text means nothing copyable."""
        # 1. an explicit text selection (any selectable Static the user dragged).
        try:
            sel = self.screen.get_selected_text()
        except Exception:
            sel = None
        if sel:
            return sel, "selection"
        # 2. a modal holding paste-ready text (ShareBack / Explain / Evidence).
        getter = getattr(self.screen, "copyable_text", None)
        if callable(getter):
            try:
                payload = getter() or ""
            except Exception:
                payload = ""
            if payload:
                return payload, "details"
        # 2.5 (F4) — the live-log pane the user is looking at (Containers Logs
        # drill / ③ Gate output).  RichLog-family widgets don't implement text
        # selection (Top/Config are selectable Statics), so [Y] copies the
        # pane's streamed tail.  An idle pane has an empty tail (placeholders
        # aren't buffered) → falls through to the row-primary copy below.
        pane, label = self._visible_live_pane()
        if pane is not None:
            tail = pane.tail_text()
            if tail:
                return tail, label
        # 3. the highlighted row's primary id on the active table.
        return self._active_row_primary()

    def _visible_live_pane(self) -> tuple[Optional[LivePane], str]:
        """F4 — the LivePane the user is currently LOOKING at, if any: the
        Containers Logs drill or the ③ Gate run output.  Main screen only (a
        modal on top owns [Y] via its own binding / copyable_text).  The
        transient #serve-live pane is deliberately NOT routed: it shares the
        screen with the primary tables, whose [Y]-copies-the-slug semantics
        are established."""
        if len(self.screen_stack) > 1:
            return None, ""
        try:
            tab = self._current_subtab()
            if tab == "tab-containers" and self._active_drill_tab() == "drill-tab-logs":
                return self.query_one("#drill-logs", LivePane), "log tail"
            if tab == "tab-run":
                return self.query_one("#run-output", LivePane), "run-output tail"
        except Exception:
            pass
        return None, ""

    def _active_row_primary(self) -> tuple[str, str]:
        """The most-pasteable id of the highlighted row on the active primary
        table (clean — via each pane's typed accessor, not a markup-laden cell)."""
        tab = self._current_subtab()
        try:
            if tab == "tab-catalog":
                e = self.query_one("#catalog-pane", CatalogPane).selected_entry()
                if e:
                    return e.slug, "slug"
            elif tab == "tab-orchestration":
                sc = self.query_one("#operate-orch-pane", OperateOrchPane).selected_scene()
                if sc:
                    return sc.name, "scene"
            elif tab == "tab-containers":
                c = self.query_one(
                    "#operate-containers-pane", OperateContainersPane
                ).selected_container()
                if c:
                    return c.name, "container"
            elif tab == "tab-evidence":
                t = self.query_one(
                    "#validate-evidence-pane", ValidateEvidencePane
                ).selected_tag()
                if t:
                    return t.tag, "run tag"
        except Exception:
            pass
        return "", ""

    def action_hscroll_left(self) -> None:
        self._hscroll(-1)

    def action_hscroll_right(self) -> None:
        self._hscroll(1)

    def _hscroll(self, direction: int) -> None:
        """shift+←/→ — page-scroll the active wide table horizontally (faster than
        the per-column ←/→ cursor).  Animated (short ease-out) so repeated or
        held keys GLIDE instead of teleporting; the animator retargets from the
        current offset mid-glide, so key-repeat reads as one continuous scroll.
        A no-op (silently) when nothing scrollable is focused or under a modal."""
        if len(self.screen_stack) > 1:
            return
        table = self._primary_list_for_active_tab()
        if table is None:
            return
        try:
            # ~180ms ease-out: long enough to read as motion, short enough not
            # to lag behind rapid repeats.  Honors TEXTUAL_ANIMATIONS=none.
            kwargs: dict = dict(animate=True, duration=0.18, easing="out_cubic")
            if direction < 0:
                table.scroll_page_left(**kwargs)
            else:
                table.scroll_page_right(**kwargs)
        except Exception:
            pass

    def action_refresh(self) -> None:
        """Re-read the live data layer for the active mode.

        Merged mode 0: re-poll the live estate (feeds the rail + the Orchestration
        / Containers / Doctor tabs + the catalog's live-VRAM column), AND re-read
        the catalog when the Catalog tab is active.  Mode 1 (lane): re-read the
        evidence + re-prime the live target so [v] Evaluate stays wired."""
        if self._active_mode == 0:
            self.load_estate(explicit_refresh=True)
            if self._current_subtab() == "tab-catalog":
                try:
                    self.query_one("#catalog-pane", CatalogPane).query_one(
                        "#catalog-status", Label
                    ).update("Refreshing catalog…")
                except Exception:
                    pass
                self.load_catalog()
        elif self._active_mode == 1:
            self._load_validate()
            # Re-prime the live target so [v] Evaluate stays wired to the
            # currently-serving model on a lane refresh (mirrors _switch_mode).
            self.load_estate(explicit_refresh=True)

    def action_filter_catalog(self) -> None:
        """[/] filters the catalog (merged mode 0 · Catalog tab)."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).toggle_filter()
            except Exception:
                pass

    def action_toggle_catalog_model(self) -> None:
        """[\\] toggles the model-scope dropdown (merged mode 0 · Catalog tab)."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).toggle_model_select()
            except Exception:
                pass

    def action_toggle_catalog_deprecated(self) -> None:
        """[h] show/hide deprecated, incompatible-hw and needs-more-GPUs slugs (merged mode 0 · Catalog tab)."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).toggle_deprecated()
            except Exception:
                pass

    def action_toggle_catalog_downloaded(self) -> None:
        """[w] show only slugs whose weights are on disk (merged mode 0 · Catalog)."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).toggle_downloaded_only()
            except Exception:
                pass

    def action_catalog_columns(self) -> None:
        """[|] catalog column picker (#724) — merged mode 0 · Catalog tab."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).open_columns_picker()
            except Exception:
                pass

    def _active_validate_tab(self) -> str:
        try:
            return self.query_one("#validate-tabs", TabbedContent).active
        except Exception:
            return ""

    def _active_operate_tab(self) -> str:
        try:
            return self.query_one("#operate-tabs", TabbedContent).active
        except Exception:
            return ""

    # ── Arrow-key focus descent (tab bar ↔ primary list) ───────────────────────────
    #
    # The focus chain is `tab bar (ContentTabs) ↔ active content list (DataTable)`.
    # These helpers resolve the active mode's TabbedContent / its tab bar / the
    # active tab's primary list, and back the [down]/[up] descend/ascend actions +
    # their check_action gates.  They reuse the SHARED _TAB_PRIMARY_LIST map so the
    # tab→list association never drifts from the tab-activation focus logic.

    def _active_tabbed_content(self) -> Optional["TabbedContent"]:
        """The TabbedContent for the ACTIVE mode (mode 0 = #operate-tabs, mode 1 =
        #validate-tabs), or None if it can't be resolved."""
        tc_id = {0: "#operate-tabs", 1: "#validate-tabs"}.get(self._active_mode, "")
        if not tc_id:
            return None
        try:
            return self.query_one(tc_id, TabbedContent)
        except Exception:
            return None

    def _active_tab_bar(self) -> Optional[ContentTabs]:
        """The active mode's tab bar (the ContentTabs that holds focus while
        arrow/[ ] cycle tabs), or None."""
        tc = self._active_tabbed_content()
        if tc is None:
            return None
        try:
            return tc.get_child_by_type(ContentTabs)
        except Exception:
            return None

    def _primary_list_for_active_tab(self) -> Optional[DataTable]:
        """The DataTable that is the active mode's active-tab PRIMARY list, or None
        when the active tab has no primary list (mode 0 · Doctor; lane ① Bring /
        ② Serve / ⑤ Promote — none are in _TAB_PRIMARY_LIST)."""
        active_tab = self._current_subtab()
        widget_id = _TAB_PRIMARY_LIST.get(active_tab, "")
        if not widget_id:
            return None
        if active_tab == "tab-orchestration":
            # #1939: the models list leads Orchestration whenever it has rows.
            try:
                mt = self.query_one("#models-table", DataTable)
                if mt.display and mt.row_count:
                    return mt
            except Exception:
                pass
        try:
            return self.query_one(widget_id, DataTable)
        except Exception:
            return None

    def _descend_target_for_active_tab(self):
        """What [down] on the tab bar descends INTO for the active tab.

        The primary DataTable when the tab has one, else the tab's
        _TAB_FOCUS_FALLBACK widget — Doctor has no table, but its scroll box IS
        its check list, so [down] must reach it or the list is keyboard-reachable
        only by Tab.  Kept separate from `_primary_list_for_active_tab`, which is
        typed to DataTable and shared with the ↑-ascend gate.
        """
        table = self._primary_list_for_active_tab()
        if table is not None:
            return table
        tab_id = self._current_subtab() or ""
        selector = _TAB_FOCUS_FALLBACK.get(tab_id, "")
        if not selector:
            return None
        try:
            return self.query_one(selector)
        except Exception:
            return None

    def action_descend_to_content(self) -> None:
        """[down] on the tab bar → move focus INTO the active tab's primary list.

        Does NOT reset the list's cursor — the preserved row stays selected.  A
        no-op when there is no primary list (check_action also gates this away)."""
        target = self._descend_target_for_active_tab()
        if target is not None:
            try:
                target.focus()
            except Exception:
                pass

    def action_ascend_to_tabbar(self) -> None:
        """[up] ascent — focus on a primary list (at cursor row 0) ascends to the
        active mode's tab bar.

        Maintainer round-4: [up] on the TAB BAR no longer jumps to the
        ModeSwitcher (that round-3 branch is removed — check_action returns False
        for that case so this action never fires while focus is the tab bar).  The
        ModeSwitcher stays reachable via Shift+Tab.  This action therefore only
        handles the list-row0 → tab bar ascent."""
        bar = self._active_tab_bar()
        if bar is not None:
            try:
                bar.focus()
            except Exception:
                pass

    def action_explain(self) -> None:
        """Open the explain detail modal for the selected catalog slug (merged
        mode 0 · Catalog tab)."""
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        try:
            entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            entry = None
        if entry is None:
            self.notify(
                "No slug selected.", title="Explain", severity="warning", timeout=3
            )
            return
        # The screen loads its own detail + cross-rig on mount (so the body query
        # resolves against a fully-mounted modal — Fold 3 cross-rig fold included).
        self.push_screen(
            ExplainScreen(
                entry.slug,
                model=entry.model,
                engine=entry.engine,
                status=entry.status,
            )
        )

    def action_catalog_weights(self) -> None:
        """[W] (merged mode 0 · Catalog) → the selected slug's weights folders and
        the removal flow (#1814).  The modal loads its own data on mount."""
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        try:
            entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            entry = None
        if entry is None:
            self.notify("No slug selected.", title="Weights", severity="warning", timeout=3)
            return
        self.push_screen(WeightsScreen(entry.slug, status=entry.status))

    def action_launch_settings(self) -> None:
        """[E] — the Launch settings form for the selected catalog slug (merged
        mode 0 · Catalog tab): what its next launch uses and where each value
        comes from, per-slug edits, and a running container's drift."""
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        try:
            entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            entry = None
        if entry is None:
            self.notify(
                "No slug selected.", title="Launch settings", severity="warning", timeout=3
            )
            return
        self.push_screen(LaunchSettingsScreen(entry.slug))

    @work(group="launch-settings")
    async def load_launch_settings(self, screen: "LaunchSettingsScreen", slug: str,
                                   status: str = "") -> None:
        """Resolve the slug's launch settings (+ the running container) and hand
        them to the form. A resolver that can't run at all shows as unavailable."""
        from . import launch_settings_store as _ls

        try:
            view = await self._data.launch_settings(slug)
        except Exception as exc:          # never take the app down over a read
            view = _ls.LaunchView(slug=slug, available=False,
                                  reason=f"{type(exc).__name__}: {exc}")
        try:
            screen.set_view(view, status)
        except Exception:
            pass

    @staticmethod
    def _launch_change_status(ch, verb: str) -> str:
        """One markup block for a save / removal: the resolver's own words."""
        from rich.markup import escape

        if ch.problems:
            what = "Not saved" if verb == "saved" else "Nothing removed"
            lines = [f"[red]✗ {what} for {escape(ch.slug)}:[/red]"]
            lines += [f"  [red]- {escape(p)}[/red]" for p in ch.problems]
        elif ch.changed:
            lines = [f"[green]✓ {verb.capitalize()} {escape(', '.join(ch.changed))} for "
                     f"{escape(ch.slug)}[/green] [dim]({escape(ch.path)})[/dim] — applies from the "
                     "next launch; a running container keeps the settings it started with."]
        else:
            lines = []
        lines += [f"[dim]{escape(n)}[/dim]" for n in ch.notes]
        lines += [f"[yellow]⚠ {escape(w)}[/yellow]" for w in ch.warnings]
        return "\n".join(lines)

    @work(group="launch-settings-write")
    async def save_launch_setting(self, screen: "LaunchSettingsScreen", slug: str,
                                  values: dict) -> None:
        """Save per-slug values through the resolver (``switch.sh --set``); a
        refusal comes back in its words and nothing is written."""
        from rich.markup import escape

        from . import launch_settings_store as _ls

        try:
            ch = await self._data.save_launch_settings(slug, values)
        except _ls.LaunchSettingsError as exc:
            screen.show_status(f"[red]✗ Not saved: {escape(str(exc))}[/red]")
            return
        self.load_launch_settings(screen, slug, self._launch_change_status(ch, "saved"))

    @work(group="launch-settings-write")
    async def remove_launch_setting(self, screen: "LaunchSettingsScreen", slug: str,
                                    keys: list) -> None:
        """Remove this slug's own values (``switch.sh --unset``)."""
        from rich.markup import escape

        from . import launch_settings_store as _ls

        try:
            ch = await self._data.remove_launch_settings(slug, list(keys))
        except _ls.LaunchSettingsError as exc:
            screen.show_status(f"[red]✗ Nothing removed: {escape(str(exc))}[/red]")
            return
        self.load_launch_settings(screen, slug, self._launch_change_status(ch, "removed"))

    # ── steering vectors (QEngine) ───────────────────────────────────────────────

    def action_steering(self) -> None:
        """[V] — the selected catalog slug's steering vectors (merged mode 0 ·
        Catalog tab). Only QEngine steers, so any other slug gets one line."""
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        try:
            entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            entry = None
        if entry is None:
            self.notify("No slug selected.", title="Steering", severity="warning", timeout=3)
            return
        if entry.engine != "qengine":
            self.notify(f"{entry.slug} can't be steered: only the QEngine slugs can.",
                        title="Steering", timeout=4)
            return
        self.push_screen(SteeringScreen(entry.slug))

    @work(group="steering")
    async def load_steering(self, screen: Any, slug: str, status: str = "",
                            running: bool = False) -> None:
        await self._show_steering(screen, slug, status, running)

    async def _show_steering(self, screen: Any, slug: str, status: str, running: bool) -> None:
        """Read the slug's vectors and hand them to the card or screen that asked."""
        from . import steering_store as _st

        try:
            view = await self._data.steering(slug, running=running)
        except Exception as exc:          # never take the app down over a read
            view = _st.SteeringView(slug, reason=f"{type(exc).__name__}: {exc}")
        if screen.is_attached:            # closed meanwhile: nothing to show it in
            screen.set_steering(view, status)

    @work(group="steering-write")
    async def save_steering(self, screen: Any, slug: str, value: str, *,
                            fetch: bool = False, running: bool = False) -> None:
        """Save STEERING for the slug (``switch.sh --set``); with ``fetch``, get the
        vector now instead of at the next launch."""
        from . import launch_settings_store as _ls
        from . import steering_store as _st

        try:
            ch = await self._data.save_launch_settings(slug, {_st.KNOB: value})
            # The card's own line then reads "saved for this slug": only trouble needs more.
            card = isinstance(screen, ConfirmActionScreen)
            status = "" if card and ch.ok and not ch.warnings else self._launch_change_status(ch, "saved")
            if fetch and ch.ok:
                status += f"\n[green]✓ {_markup_escape(await self._data.steering_get(_st.split(value)[0]))}[/green]"
        except _ls.LaunchSettingsError as exc:
            status = f"[red]✗ Not saved: {_markup_escape(str(exc))}[/red]"
        except _st.SteeringFailed as exc:
            status += (f"\n[red]✗ {_markup_escape(str(exc))}[/red]\n"
                       "[dim]The next launch tries the download again.[/dim]")
        await self._show_steering(screen, slug, status, running)

    @work(group="steering-write")
    async def fetch_steering(self, name: str, *, slug: str, screen: Any = None) -> None:
        """Download one vector. Without a screen (from the download card) the result
        is a notice."""
        from . import steering_store as _st

        try:
            said, ok = await self._data.steering_get(name), True
        except _st.SteeringFailed as exc:
            said, ok = str(exc), False
        if screen is not None:
            colour, mark = ("green", "✓") if ok else ("red", "✗")
            await self._show_steering(
                screen, slug, f"[{colour}]{mark} {_markup_escape(said)}[/{colour}]", True)
        elif ok:
            self.notify(f"✓ Steering vector {name} downloaded. It is off; V turns it on.",
                        title="Steering", timeout=6)
        else:
            self.notify(f"✗ Steering vector not downloaded: {_markup_escape(said)}. Try again with V.",
                        title="Steering", severity="warning", timeout=8)

    @work(group="steering-write")
    async def remove_steering(self, screen: Any, slug: str, name: str) -> None:
        """Delete a downloaded vector; say which slugs are still set to use it."""
        from . import steering_store as _st

        try:
            said, used = await self._data.steering_remove(name)
            status = f"[green]✓ {_markup_escape(said)}[/green]"
            if used:
                status += (f"\n[yellow]⚠ still turned on for {_markup_escape(', '.join(used))}: the next launch "
                           "downloads it again, unless you turn it off (o)[/yellow]")
        except _st.SteeringFailed as exc:
            status = f"[red]✗ {_markup_escape(str(exc))}[/red]"
        await self._show_steering(screen, slug, status, True)

    async def _steering_offer(self, entry: CatalogEntry) -> bool:
        """A finished download's model has a vector that isn't on disk."""
        if entry.engine != "qengine":
            return False
        try:
            return (await self._data.steering(entry.slug)).offer is not None
        except Exception:
            return False

    def action_model_info(self) -> None:
        """[i] — the local-data model-info popup for the selected catalog row
        (merged mode 0 · Catalog tab).  Zero I/O: built from the CatalogEntry +
        the registry's model-profile metadata already in memory."""
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        try:
            pane = self.query_one("#catalog-pane", CatalogPane)
            entry = pane.selected_entry()
        except Exception:
            entry = None
        if entry is None:
            self.notify(
                "No slug selected.", title="Model info", severity="warning", timeout=3
            )
            return
        profile = (getattr(self._data, "catalog_models", None) or {}).get(entry.model)
        try:
            defaults = getattr(self._data, "catalog_defaults", None) or []
            is_default = any(
                isinstance(d, dict) and d.get("slug") == entry.slug for d in defaults
            )
        except Exception:
            is_default = False
        self.push_screen(ModelInfoScreen(entry, profile, is_default=is_default))

    def action_primary_action(self) -> None:
        """⏎ — context-specific per mode AND (in the merged mode 0) per tab.

        Merged mode 0:  Catalog → serve the selected slug (reconcile-gated);
        Orchestration → switch to the selected scene (confirm-gated); Containers /
        Doctor have no ⏎ primary (their verbs are explicit keys).
        Mode 1 (lane):  per-stage (① Bring fit-check … ⑤ Promote scaffold)."""
        if self._active_mode == 0:
            tab = self._current_subtab()
            if tab == "tab-catalog":
                self._run_primary()
            elif tab == "tab-orchestration":
                self._operate_primary()
            elif tab == "tab-doctor":
                self._doctor_primary()
        elif self._active_mode == 1:
            self._validate_primary()

    def action_view_compose(self) -> None:
        """[c] — open the compose behind whatever is focused, READ-ONLY.

        Resolves per surface rather than from one global: Catalog and Containers
        name a catalog slug whose registry row carries `compose_path`; the lane
        stages name the file the user brought or staged. When nothing here
        resolves a path, say which surface has one instead of opening an empty
        modal."""
        path, title = self._compose_target_for_focus()
        if not path:
            self.notify(
                "No compose to show here — open one from Catalog (a slug), "
                "Containers (a running service), or a lane stage after ① Bring.",
                title="Compose", severity="warning", timeout=5,
            )
            return
        self.push_screen(ComposeViewScreen(path, title=title))

    def _compose_target_for_focus(self) -> tuple[str, str]:
        """(compose path, human title) for the focused surface — ("","") if none."""
        from pathlib import Path as _P

        mode = self._active_mode
        tab = self._current_subtab() if mode == 0 else self._active_validate_tab()

        if mode == 0 and tab == "tab-catalog":
            try:
                entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
            except Exception:
                entry = None
            if entry is not None:
                row = getattr(entry, "row", None)
                path = getattr(row, "compose_path", "") or ""
                if path:
                    return path, getattr(entry, "slug", "") or _P(path).name
            return "", ""

        if mode == 0 and tab == "tab-containers":
            con = self._selected_container()
            slug = getattr(con, "slug", "") if con is not None else ""
            if slug:
                row = next(
                    (v for v in self._variants if getattr(v, "slug", "") == slug), None
                )
                path = getattr(row, "compose_path", "") if row is not None else ""
                if path:
                    return path, slug
            return "", ""

        # Lane: the compose in hand (Route-K) or the one staged for ⑤.
        if mode == 1:
            brought = getattr(self, "_bring_swap_compose", "") or ""
            if brought:
                return brought, _P(brought).name
        return "", ""

    def _doctor_primary(self) -> None:
        """⏎ on Operate · Doctor — run the SELECTED check.

        Dispatches to the very same action the check's hotkey fires, so the
        confirm gates come along for free: `full_report` and `power_cap_sweep`
        are confirm-gated at their action, and pressing ⏎ on those cards gets the
        same dialog `F`/`w` would.  Nothing is special-cased here — a check that
        gains a gate later gains it on both paths at once.
        """
        try:
            _card_id, action, _label = self.query_one(
                "#doctor-pane", DoctorPane
            ).selected_check()
        except Exception:
            return
        # check_action gates the hotkeys (e.g. producer-only verbs); honour the
        # same verdict for ⏎ so the two paths can never disagree about whether a
        # check is currently allowed.
        if self.check_action(action, ()) is False:
            return
        handler = getattr(self, f"action_{action}", None)
        if handler is None:
            return
        handler()

    def _validate_primary(self) -> None:
        """⏎ in the Bring & Validate lane — context-specific per stage (R3b-1):
          - ① Bring   : trigger the lane fit-check (byo_check).
          - ② Serve   : generate the compose for the fit-checked slug + serve it
                        untested (reconcile-gated).
          - ③ Gate    : launch the selected ladder/extra step (confirm-gated).
          - ④ Measure : open the paste-ready report for the selected tag.
          - ⑤ Promote : compute + preview the catalog scaffold ([P] also does this).
          (Doctor moved to Operate in R2a — it's a read-only view with no
          primary action.)"""
        tab = self._active_validate_tab()
        if tab == "tab-bring":
            self._trigger_lane_bring()          # ⏎ ALWAYS fit-checks (advance = [s])
        elif tab == "tab-serve":
            self.action_serve_untested()
        elif tab == "tab-run":
            self._run_validation_selected()
        elif tab == "tab-evidence":
            self._open_evidence_report()
        elif tab == "tab-promote":
            self.action_promote_catalog()

    def _bring_is_servable(self) -> bool:
        """Is there a fit-checked target ② Serve could actually take?

        ONE predicate, read by both `check_action("s_key")` and
        `_bring_advance_to_serve`. They used to disagree: the gate returned True
        for ① Bring unconditionally, so the footer advertised "s Continue → ②
        Serve" on a lane that had never been fit-checked, and pressing it only
        then said "Fit-check a model first". A key the UI offers should be a key
        that works."""
        byo = self._last_byo
        return bool(
            byo is not None
            and not getattr(byo, "error", "")
            and (
                getattr(byo, "sibling_slug", "")
                or getattr(byo, "profile_like", "")
                # #1153 Route-K is servable BY ITSELF — the compose in hand is the
                # thing served, so it needs no catalog sibling to reproduce.
                or getattr(byo, "route", "") == "K"
            )
        )

    def _bring_advance_to_serve(self) -> None:
        """[s] on ① Bring — advance to the pre-armed ② Serve, but ONLY when the
        fit-checked target is servable AND its weights are on disk.  ⏎ stays
        fit-check; [s] is the explicit "proceed" (the reported "⏎ re-ran the
        fit-check" fix — a dedicated key, not an overload).  Guards:
          - no servable fit-check yet → ask the user to fit-check (⏎) first;
          - weights absent → [D] download is the next step, not ② Serve."""
        byo = self._last_byo
        if not self._bring_is_servable():
            self.notify(
                "Fit-check a model first (⏎ on ① Bring).",
                title="② Serve", severity="warning", timeout=3,
            )
            return
        # #1153: Route-K brought its OWN compose, which points at its own weights.
        # bring_weights_present only probes c3's pull dir (<HF_HOME>/club3090/pulls),
        # so weights living anywhere else — /mnt/models/huggingface, the rig
        # convention — read as "not on disk" and offer a re-download the user does
        # not need. The probe is meaningless for a compose in hand; skip it.
        if getattr(byo, "route", "") != "K" and not self._data.bring_weights_present(
            getattr(byo, "repo", "")
        ):
            self.notify(
                "Weights not on disk yet — press \\[D] to download first.",
                title="② Serve", severity="warning", timeout=4,
            )
            return
        self._advance_to_serve()

    def _bring_pane_ready(self) -> None:
        """Initial action emphasis — before any keystroke the field is empty, so
        Search is the recommended verb. Without this the pane opens with three
        identical-looking buttons and no hint where to start."""
        self._sync_bring_action_emphasis("")

    def _advance_to_serve(self) -> None:
        """Advance the Bring & Validate lane from ① Bring to the pre-armed
        ② Serve stage (⏎'s "proceed" after a successful fit-check).  ② Serve was
        armed by the fit-check's set_armed, so ⏎ there serves straightaway."""
        try:
            self.query_one("#validate-tabs", TabbedContent).active = "tab-serve"
        except Exception:
            pass

    def _run_validation_selected(self) -> None:
        """Stage the selected Run step as a confirm-gated validation launch."""
        try:
            kind = self.query_one("#validate-run-pane", ValidateRunPane).selected_kind()
        except Exception:
            kind = None
        if kind is None:
            self.notify("No validation step selected.", title="Validate", severity="warning", timeout=3)
            return
        # ③ used to open a full confirm dialog with an empty target — "GPUs —",
        # no model, no URL — and only fail once committed. Say so before the
        # dialog, and name the step that produces a target.
        if self._refuse_without_target("③ Gate"):
            return
        if not (self._target_model or self._target_url):
            self.notify(
                "No serving model to validate — finish ② Serve (or start a "
                "catalog slug from Run & Operate) first.",
                title="③ Gate", severity="warning", timeout=6,
            )
            return
        slug = self._target_slug or (self._staged_entry.slug if self._staged_entry else None)
        plan = self._data.validation_plan(
            kind,
            model=self._target_model or None,
            url=self._target_url or None,
            slug=slug,
        )
        self.push_screen(ConfirmActionScreen(plan, on_confirm=lambda p: self.run_validation_launch(kind)))

    def _open_evidence_report(self) -> None:
        try:
            tag = self.query_one("#validate-evidence-pane", ValidateEvidencePane).selected_tag()
        except Exception:
            tag = None
        if tag is None:
            self.notify("No run tag selected.", title="Evidence", severity="warning", timeout=3)
            return
        if tag.live:
            # F10 — report generation WRITES REPORT.md into the tag dir; doing
            # that mid-run would corrupt the observer's completed/live signal
            # (and the observer never executes against a run in flight).
            self.notify(
                "Run in flight — REPORT.md generates when it completes. "
                "Watch the ladder + live tail in the preview below the list.",
                title="Evidence",
                severity="information",
                timeout=5,
            )
            return
        # The screen loads its own report on mount (run_evidence_report), so the
        # set_report query resolves against a fully-mounted modal.
        self.push_screen(EvidenceReportScreen(tag.tag))

    def _run_primary(self) -> None:
        """⏎ on the merged mode's Catalog tab: stage the selected slug and open the
        reconcile-gated serve confirm directly.  The serve ActionPlan goes through
        the SAME ConfirmActionScreen → run_reconcile_for_modal → dispatch_action
        gate as every other GPU-mutating write; on confirm the boot streams into the
        re-homed LivePane (#serve-live) below the tabs."""
        if self._current_subtab() != "tab-catalog":
            return
        try:
            entry = self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            entry = None
        if entry is None:
            return
        self._serve_confirm_for(entry)

    def _serve_confirm_for(self, entry: CatalogEntry) -> None:
        """Stage ``entry`` and open the reconcile-gated serve confirm — the ONE
        path ⏎ on the catalog row AND the first-run Launch step both use.  The
        serve ActionPlan goes through the SAME ConfirmActionScreen →
        run_reconcile_for_modal → dispatch_action gate as every other
        GPU-mutating write; on confirm the boot streams into the re-homed
        LivePane (#serve-live) below the tabs."""
        self._staged_entry = entry
        ctx = self._serve_context_for(entry)
        # #1939: next to running models, Start names its cards (as many as the
        # slug's TP, free or held by the Catalog model it replaces), so the gate
        # and switch.sh's preflight check only those. Otherwise every card.
        sc = self._start_cards_for(entry) if ctx.mode == "start" else None
        if sc is not None:
            ctx = ctx._replace(start_cards=sc)
        plan = self._data.serve(  # gated, NOT --force
            entry.slug, cards=list(sc.cards) if sc is not None and sc.cards else None)
        self.push_screen(
            ConfirmActionScreen(
                plan,
                serve_ctx=ctx,
                repo_root=self._repo_root,   # for the #1010 compose gate sniff
            )
        )

    def _start_cards_for(self, entry: CatalogEntry) -> StartCards:
        """The cards a Catalog Start of ``entry`` names (#1939): none when nothing
        but the Catalog model it replaces is running, or the rig hasn't been
        read; else ``tp`` cards no other model holds, or why there are none."""
        st = getattr(self, "_last_estate_state", None)
        if st is None:
            return StartCards()
        rows = rig_models(st, self._models_card_map())
        managed = {getattr(v, "container", "") for v in (self._variants or [])} - {""}
        replaced = {
            r.container for r in rows
            if not r.is_pod and r.is_up and (r.container in managed if managed else True)
        }
        return start_cards(
            self._data.slug_tp(entry.slug), len(getattr(st, "gpus", None) or []),
            rows, replaced, engine=entry.engine or "",
        )

    def _serve_context_for(self, entry: CatalogEntry) -> ServeContext:
        """Build the state-aware SERVE context for a staged catalog ``entry``.

        Resolves the mode from the LAST estate poll's matched serving slug:
          - the entry IS the live-serving slug → ``"stop"`` (offer a targeted Stop
            of THIS model, via the SAME ``container_action(stop)`` B3 path); the
            stop_plan tears down the matched serving container.
          - else → ``"start"`` (the conflict warned-Start is decided later from the
            reconcile result the modal runs — we don't pre-judge it here).

        The card itself is rendered from ``entry``'s cached fields; this only picks
        the controls + the stop target.  ALL writes still flow through the modal's
        background detect + the lease (Stop dispatches its own gated plan)."""
        serving = (self._catalog_serving_slug or "").strip()
        if serving and entry.slug == serving:
            con = self._catalog_container()
            if con is not None:
                # A targeted stop of THE SERVING container would otherwise
                # reconcile-UNSAFE against ITSELF (it holds the GPU → the gate
                # reads it as a conflict).  A stop FREES a card, it doesn't claim
                # one, and the user explicitly chose Stop — so build the stop as an
                # explicit, reasoned force: the dual-writer gate still runs its
                # FRESH detect + holds the lease/claim (serialization preserved),
                # it just doesn't refuse the user's named teardown of the very
                # container they targeted.  (A concurrent claim_token is still a
                # HARD block — force can't override an in-flight write.)
                stop_plan = ActionPlan(
                    kind="container",
                    cmd=["docker", "stop", con.name],
                    description=f"docker stop {con.name}",
                    requires_reconcile=True,
                    force=True,
                    force_reason=f"user chose Stop for the serving model {entry.slug}",
                    # #1939: the stop's subject, so its gate checks this
                    # container's cards and its teardown stops nothing else.
                    target=con.name,
                )
                return ServeContext(
                    mode="stop",
                    entry=entry,
                    stop_plan=stop_plan,
                    serving_container=con.name,
                    # #1939 §4: a second copy of the serving model, as a pod.
                    pod_offer=self._pod_offer_for(entry),
                )
            # Serving slug matched but we couldn't resolve the container — fall
            # back to a Start presentation (no stop target to offer).
        # Download UX takes precedence over a (doomed) Start when the weights
        # aren't on disk: a Start with no weights would just boot-fail.
        ws = getattr(entry, "weights_state", "") or ""
        if entry.slug in self._active_downloads():
            return ServeContext(mode="downloading", entry=entry, weights_state=WEIGHTS_DOWNLOADING)
        if ws in (WEIGHTS_ABSENT, WEIGHTS_PARTIAL):
            # Download mode (start_download gates manual/no-hf_repo with a notify).
            return ServeContext(mode="download", entry=entry, weights_state=ws)
        # present / unknown → Start.  A non-functional slug (experimental/preview/…)
        # needs --force to launch (switch.sh refuses it) → the modal presents Force
        # Start; functional (production/caveats) slugs get a plain Start.
        return ServeContext(
            mode="start",
            entry=entry,
            weights_state=ws,
            force_required=not _status_is_functional(entry.status),
            pod_offer=self._pod_offer_for(entry),
        )

    def _operate_primary(self) -> None:
        """⏎ on the merged mode's Orchestration tab: confirm-gated scene switch.

        The 'off' scene routes to the COMPREHENSIVE stop_all (gpu-mode off + estate
        down; a forced 'off' also tears down any other detected running container),
        not the bare ``gpu-mode off`` which can't stop a cockpit-served slug."""
        try:
            scene = self.query_one("#operate-orch-pane", OperateOrchPane).selected_scene()
        except Exception:
            scene = None
        if scene is None:
            self.notify(
                "No scene selected.", title="Scene switch", severity="warning", timeout=3
            )
            return
        # Studio guard — the studio scenes need the comfyui-local image; if it's
        # absent (setup-image-studio.sh not run), guide instead of a doomed switch.
        if scene.name in self._STUDIO_SCENES and not self._studio_ready:
            self.open_studio_setup()       # missing-models setup modal (download all)
            return
        plan = self._data.stop_all() if scene.name == "off" else self._data.scene_switch(scene.name)
        self.push_screen(ConfirmActionScreen(plan))

    # Scenes that require the locally-built comfyui-local image.  Starting one
    # before `setup-image-studio.sh` has built it just fails, so the cockpit
    # intercepts and points the user at the setup script.  (The standalone comfyui
    # scene was removed — comfyui runs via ai-studio; the comfyui SERVICE start in
    # Containers is guarded separately by name.)
    _STUDIO_SCENES: frozenset = frozenset({"ai-studio"})

    def _studio_not_ready_notice(self) -> None:
        """Tell the user the studio bundle isn't set up + how to set it up."""
        self.notify(
            "Image/Video Studio isn't set up yet — the comfyui-local image or the "
            "director model is missing.\nRun in a terminal:  bash scripts/"
            "setup-image-studio.sh\n(builds ComfyUI + downloads the models, then "
            "starts the bundle.)",
            title="Studio setup needed",
            severity="warning",
            timeout=12,
        )

    @work(exclusive=True, group="studio-setup-open")
    async def open_studio_setup(self) -> None:
        """Gather the ai-studio missing-model state (image build + the manifest scan),
        then push the StudioSetupScreen — the first-install "what's missing + download
        all" modal (replaces the bare not-ready notify on the scene switch)."""
        image_built = await self._data.comfyui_image_present()
        missing = self._data.studio_missing_models()
        self.push_screen(StudioSetupScreen(missing, image_built, self._data))

    @work(exclusive=True, group="studio-download")
    async def run_studio_download_worker(self) -> None:
        """Launch the DETACHED 'download all missing ai-studio models' run.  Progress is
        polled by the StudioSetupScreen (disk), not streamed here — so the user can close
        the modal and the download keeps going.  Mock-only in tests (conftest blocks the
        real spawn)."""
        try:
            await self._data.run_studio_download()
        except Exception as exc:  # pragma: no cover - defensive
            self.notify(f"Studio download failed to start: {exc}", title="Studio setup",
                        severity="error", timeout=6)
            return
        self.notify("Downloading ai-studio models in the background…",
                    title="Studio setup", timeout=5)

    def action_help(self) -> None:
        # Thread the surface so the consumer help OMITS the producer lane (R3b-1).
        self.push_screen(HelpScreen(surface=self._surface))

    # ── Accidental-q guard ──────────────────────────────────────────────────────
    #
    # [q] quits instantly when the cockpit is IDLE (unchanged).  While WORK is in
    # flight — a weights download (catalog or ① Bring, either tracker or the
    # disk-truth pull.sh lock) or a serve/boot still resolving (the pending-serve
    # watcher armed) — an accidental q could orphan a 20 GB fetch or hide a boot
    # mid-flight, so q routes through the SAME confirm modal every other gated
    # verb uses (ConfirmActionScreen; the app's established confirm-gate
    # pattern).  The quit plan claims no GPU and executes NOTHING:
    # ``requires_reconcile=False`` makes the gate report clear immediately, and
    # the on_confirm callback exits directly — dispatch_action is never reached.
    # Ctrl+C is untouched (Textual's own handler).

    def _work_in_flight(self) -> bool:
        """True while a download or serve/boot action is ACTIVE — i.e. quitting
        right now would need a confirmation."""
        if self._active_downloads():
            return True
        if self._active_bring_download() or self._bring_disk_download()[1] is not None:
            return True
        return bool(self._pending_serve_slug) or bool(self._pending_serve_generated)

    def action_quit(self) -> None:
        """[q] Quit — instant when idle, confirm-gated while work is in flight."""
        if self._work_in_flight():
            self.push_screen(ConfirmActionScreen(
                ActionPlan(
                    kind="quit",
                    cmd=[],
                    description="Quit the cockpit (work still in flight)",
                    is_write=False,
                    requires_reconcile=False,
                ),
                on_confirm=lambda _plan: self.exit(),
            ))
            return
        self.exit()

    def _selected_catalog_entry(self) -> Optional[CatalogEntry]:
        try:
            return self.query_one("#catalog-pane", CatalogPane).selected_entry()
        except Exception:
            return None

    # ── Containers (Operate · Containers) ──────────────────────────────────────────────

    def action_container_logs(self) -> None:
        """[l] on the merged mode's Containers tab: stream `docker logs` for the
        selected container into the drill Logs LivePane.  This is a READ — safe to
        run live (the conftest blocks an accidental write, not this read)."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        con = self._selected_container()
        if con is None:
            self.notify("No container selected.", title="Logs", severity="warning", timeout=3)
            return
        if self._is_stopped_service(con):
            self.notify(f"{con.name} is not running.", title="Logs", severity="warning", timeout=3)
            return
        try:
            tabs = self.query_one("#drill-tabs", TabbedContent)
            tabs.active = "drill-tab-logs"
        except Exception:
            pass
        self.stream_container_logs(con.name)

    def action_container_follow(self) -> None:
        """[f] on the Containers tab — the log-follow toggle.

        off → following: arm — activate the Logs drill, take the
        `--tail 200` snapshot, start the 2s poll (armed/name are set BEFORE
        the snapshot so the snapshot path's anchor rebase applies).
        following → paused: stop the timer; anchor/name survive so the
        resume can pick up incrementally (paused is NOT the same as off).
        paused → following: one immediate incremental poll + restart."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        if self._log_follow_armed and self._log_follow_paused:
            self._log_follow_resume()
            return
        if self._log_follow_armed:
            self._log_follow_pause()
            return
        con = self._selected_container()
        if con is None:
            self.notify("No container selected.", title="Logs", severity="warning", timeout=3)
            return
        if self._is_stopped_service(con):
            self.notify(f"{con.name} is not running.", title="Logs", severity="warning", timeout=3)
            return
        try:
            tabs = self.query_one("#drill-tabs", TabbedContent)
            tabs.active = "drill-tab-logs"
        except Exception:
            pass
        self._log_follow_armed = True
        self._log_follow_paused = False
        self._log_follow_name = con.name
        self.stream_container_logs(con.name)  # snapshot — rebases the anchor (Task 4)
        self._log_follow_timer = self.set_interval(_LOG_FOLLOW_PERIOD, self._log_follow_tick)
        self._set_log_follow_title()
        self.notify("Log follow armed — \\[f] to pause", title="Logs", timeout=3)

    def _log_follow_pause(self) -> None:
        """following → paused: stop the timer (anchor/name kept)."""
        timer = self._log_follow_timer
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._log_follow_timer = None
        self._log_follow_paused = True
        self._set_log_follow_title()
        # Yellow (intermediate-state color) so the paused state reads at a
        # glance.  Recorded in the display model so a resume-tick re-render
        # re-emits it instead of dropping it.
        self._log_follow_note("[yellow]follow paused — press f to resume[/yellow]")

    def _log_follow_resume(self) -> None:
        """paused → following: one immediate incremental poll against the
        stored anchor (quiet log → no change; lines emitted during the pause
        arrive tinted), then restart the interval."""
        self._log_follow_paused = False
        self._log_follow_note("[green]follow resumed[/green]")
        self._log_follow_tick()
        self._log_follow_timer = self.set_interval(_LOG_FOLLOW_PERIOD, self._log_follow_tick)
        self._set_log_follow_title()

    def _log_follow_disarm(self) -> None:
        """Stop the follow and forget it: timer stopped, both flags cleared,
        anchor/name cleared, title back to `Live` (re-entry starts in OFF)."""
        timer = self._log_follow_timer
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._log_follow_timer = None
        self._log_follow_armed = False
        self._log_follow_paused = False
        self._log_follow_anchor = None
        self._log_follow_name = ""
        self._log_follow_entries = []
        self._set_log_follow_title()

    def _log_follow_death_note(self, name: str) -> None:
        """Display-only note for the followed container dying mid-follow."""
        try:
            live = self.query_one("#drill-logs", LivePane)
            live.append_line(f"[dim]▸ {name} — stopped · follow stopped[/dim]", buffer=False)
        except Exception:
            pass

    def _log_follow_note(self, text: str) -> None:
        """Display-only state note in #drill-logs — recorded in the display
        model too, so a follow-tick re-render re-emits it in place instead of
        dropping it (never enters the [Y]-copy tail)."""
        try:
            live = self.query_one("#drill-logs", LivePane)
            live.append_line(text, buffer=False)
        except Exception:
            return
        self._log_follow_entries.append(("note", text))

    def _log_follow_rerender(self, pane: LivePane) -> None:
        """Re-render #drill-logs from _log_follow_entries: plain history, the
        LATEST tick's lines underlined, state notes in place.  RichLog is
        append-only, so 'the previous batch loses its underline' can only
        mean a rewrite; when the user is reading history (not at the tail)
        the scroll offset is restored so the rewrite doesn't yank them."""
        log = pane.query_one("#live-log", RichLog)
        at_bottom = pane.at_bottom
        y = log.scroll_y if not at_bottom else 0.0
        pane.clear_log()
        for kind, text in self._log_follow_entries:
            if kind == "fresh":
                pane.append_line(f"[underline]{text}[/underline]")
            elif kind == "note":
                pane.append_line(text, buffer=False)
            else:
                pane.append_line(text)
        if not at_bottom:
            log.scroll_to(0, y, immediate=True, animate=False)

    def _set_log_follow_title(self) -> None:
        """#drill-logs' pane title: `Live` (off) · `Live  ●  following`
        (green) · `Live  …  paused` (yellow) — the state colors follow the
        rig's running/intermediate conventions so the follow state reads at a
        glance.  This pane never calls set_run_header, so
        update_elapsed_timer never fights it."""
        try:
            pane = self.query_one("#drill-logs", LivePane)
        except Exception:
            return
        if self._log_follow_armed:
            if self._log_follow_paused:
                pane.set_title("Live  [yellow]…  paused[/yellow]")
            else:
                pane.set_title("Live  [green]●  following[/green]")
        else:
            pane.set_title("Live")

    def _log_follow_tick(self) -> None:
        """Sync interval callback → @work coroutine (same exclusive group as
        the snapshot, so a tick and a manual [l] can never interleave)."""
        self._log_follow_poll()

    @work(group="container-logs", exclusive=True)
    async def _log_follow_poll(self) -> None:
        """One follow tick: re-read the tail, show only the NEW lines
        underlined (the previous batch drops back to plain — the pane is
        re-rendered from the display model while the user is at the tail),
        resync if the anchor is gone.  Guards in order — any miss is a no-op
        (the mode stays armed; see the spec's stopped-row rule)."""
        if not self._log_follow_armed or self._log_follow_paused:
            return
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        if self._active_drill_tab() != "drill-tab-logs":
            return
        con = self._selected_container()
        if con is None:
            return
        # Local liveness check (from the periodic estate poll — no extra
        # docker call).  A stopped selection no-ops while armed (browsing to
        # a different stopped row keeps the mode armed; follow resumes when
        # the next running row is selected) — EXCEPT when the container that
        # was being followed itself stopped: the live indicator would lie
        # about a dead container, so note + disarm.
        if self._is_stopped_service(con):
            if con.name == self._log_follow_name:
                self._log_follow_death_note(con.name)
                self._log_follow_disarm()
            return
        try:
            live = self.query_one("#drill-logs", LivePane)
        except Exception:
            return
        res = await self._data.container_logs(con.name, tail=200)
        if res.get("error"):
            live.append_line(f"[dim]follow stopped: {res['error']}[/dim]", buffer=False)
            self._log_follow_disarm()
            return
        lines = res.get("lines", [])
        if not lines:
            return  # quiet container — keep the anchor, append nothing
        # The anchor must belong to THIS container: navigation re-snapshots +
        # rebases, but a lost race falls back to a full resync ("a new look
        # at the tail" — normal color, the same semantic as a snapshot).
        if con.name != self._log_follow_name or self._log_follow_anchor is None:
            live.clear_log()
            for ln in lines:
                live.append_line(ln)
            self._log_follow_entries = [("line", ln) for ln in lines]
            self._log_follow_anchor = lines[-1]
            self._log_follow_name = con.name
            return
        anchor = self._log_follow_anchor
        idx = -1
        for j in range(len(lines) - 1, -1, -1):  # LAST occurrence
            if lines[j] == anchor:
                idx = j
                break
        if idx < 0:
            # Anchor missing (≥200 new lines / restart / in-place progress-bar
            # line) — resync.
            live.clear_log()
            for ln in lines:
                live.append_line(ln)
            self._log_follow_entries = [("line", ln) for ln in lines]
        else:
            new = lines[idx + 1 :]
            if not new:
                return  # same tail as the last read — the underline stays put
            # The underline tracks ONLY the newest batch: earlier "fresh"
            # lines drop back to plain, the new ones take the underline
            # (display-only: LivePane's [Y]-copy buffer strips the markup).
            self._log_follow_entries = [
                ("line", t) if k == "fresh" else (k, t)
                for k, t in self._log_follow_entries
            ]
            self._log_follow_entries.extend(("fresh", ln) for ln in new)
            if len(self._log_follow_entries) > _LOG_FOLLOW_ENTRIES_MAX:
                del self._log_follow_entries[: -_LOG_FOLLOW_ENTRIES_MAX]
            if live.at_bottom:
                self._log_follow_rerender(live)
            else:
                # Reading history — append the new lines plain (the highlight
                # is a tail affordance); the next at-tail tick re-renders with
                # the underline on the right lines.
                for ln in new:
                    live.append_line(ln)
        self._log_follow_anchor = lines[-1]

    def action_s_key(self) -> None:
        """[s] is context-sensitive:
          - merged mode 0 · Catalog    : cycle the catalog sort ([s] cycle).
          - merged mode 0 · Containers : gated `docker restart <name>`.
          - Bring & Validate · ① Bring  : advance to the armed ② Serve (weights on disk).
          - Bring & Validate · ④ Measure : gated submit-to-localmaxxing for the tag.
        Other contexts ignore it."""
        if self._active_mode == 0 and self._current_subtab() == "tab-catalog":
            try:
                self.query_one("#catalog-pane", CatalogPane).cycle_sort()
            except Exception:
                pass
            return
        if self._active_mode == 1:
            tab = self._active_validate_tab()
            if tab == "tab-bring":
                self._bring_advance_to_serve()
                return
            if tab == "tab-evidence":
                self.action_evidence_submit()
                return
        self.action_container_restart()

    def action_container_restart(self) -> None:
        """Gated `docker restart <name>` (Operate · Containers)."""
        self._container_write("restart")

    def action_container_stop(self) -> None:
        """[x] in Operate · Containers: gated `docker stop <name>`."""
        self._container_write("stop")

    def _container_write(self, op: str) -> None:
        # Merged mode 0 · Containers tab ONLY.  [s] (restart) falls through here
        # from action_s_key without a sub-tab gate, so guard the WRITE itself —
        # Catalog / Orchestration / Doctor are not container-write surfaces, and a
        # stray [s] there must not pop a `docker restart` confirm.
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        con = self._selected_container()
        if con is None:
            self.notify(
                f"No container selected to {op}.", title="Containers", severity="warning", timeout=3
            )
            return
        if self._is_stopped_service(con):
            if op == "restart":
                # Studio guard — starting comfyui needs the bundle set up (image +
                # director GGUF); if not, guide to setup-image-studio.sh, don't fail.
                if con.name == "comfyui" and not self._studio_ready:
                    self._studio_not_ready_notice()
                    return
                # GPU1 video⊕voice mutex — premium voice (step-audio-editx) needs ~14 GB
                # on GPU1; if a video render already holds that card, refuse instead of
                # OOMing.  Telemetry-honest (no telemetry ⇒ allowed).
                if con.name == "studio-step-voice":
                    reason = self._data.studio_voice_blocked(getattr(self, "_last_telemetry", None))
                    if reason:
                        self.notify(reason, title="Premium voice", severity="warning", timeout=8)
                        return
                # [s] on a STOPPED service = bring it UP.  A top-level service dir
                # → compose up (reconcile-gated, GPU-safe); an existing scene-managed
                # container without such a dir (studio-* sidecar) → docker restart.
                plan = self._data.service_start_or_restart(con.name)
                self.push_screen(ConfirmActionScreen(plan))
                return
            self.notify(
                f"{con.name} is not running — nothing to {op}.",
                title="Containers", severity="warning", timeout=3,
            )
            return
        plan = self._data.container_action(con.name, op)
        self.push_screen(ConfirmActionScreen(plan))

    def _selected_container(self) -> Optional[ContainerInfo]:
        try:
            return self.query_one(
                "#operate-containers-pane", OperateContainersPane
            ).selected_container()
        except Exception:
            return None

    def _is_stopped_service(self, con: Optional[ContainerInfo]) -> bool:
        """A known-but-not-running supporting service (#2) — there is no live
        container, so logs / top / restart / stop / rm have nothing to act on."""
        return con is not None and getattr(con, "status", "running") == "stopped"

    @work(group="container-logs", exclusive=True)
    async def stream_container_logs(self, name: str) -> None:
        """Read `docker logs --tail <N> <name>` and push lines into the drill
        Logs LivePane.  READ-only; goes through the injected read runner so
        tests stay subprocess-free."""
        try:
            live = self.query_one("#drill-logs", LivePane)
        except Exception:
            live = None
        if live is not None:
            live.clear_log()
            live.append_line(f"[dim]$ docker logs --tail 200 {name}[/dim]")
        res = await self._data.container_logs(name)
        if live is None:
            return
        if res.get("error"):
            live.append_line(f"[red]logs unavailable:[/red] {res['error']}")
            if self._log_follow_armed:
                # Mirror the pane so a follow-tick re-render keeps the error
                # line (and doesn't resurrect stale tail content).
                self._log_follow_entries = [
                    ("line", f"[dim]$ docker logs --tail 200 {name}[/dim]"),
                    ("line", f"[red]logs unavailable:[/red] {res['error']}"),
                ]
            return
        for ln in res.get("lines", []):
            live.append_line(ln)
        # Follow-awareness: while armed, EVERY successful full-tail render
        # rebases the anchor + name — the arm snapshot, navigation snapshots
        # (row-highlight → _load_active_drill_tab), and a manual [l] while
        # following (= a natural "resync now"; polling continues untouched) —
        # and mirrors the pane's content (command prompt + tail) in the
        # display model so the next tick's re-render matches the [Y] copy.
        if self._log_follow_armed:
            self._log_follow_anchor = res.get("lines")[-1] if res.get("lines") else None
            self._log_follow_name = name
            self._log_follow_entries = [
                ("line", f"[dim]$ docker logs --tail 200 {name}[/dim]")
            ] + [("line", ln) for ln in res.get("lines", [])]

    def action_container_rm(self) -> None:
        """[X] on the merged mode's Containers tab: reconcile-gated `docker rm
        <name>`.

        Removing a container frees a GPU it held → the plan requires_reconcile,
        so it routes through the SAME ConfirmActionScreen → dispatch_action gate
        as stop.  The container is live here, so the plan is ``docker rm -f``,
        targeted at that container: nothing else is torn down."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        con = self._selected_container()
        if con is None:
            self.notify("No container selected to remove.", title="Containers", severity="warning", timeout=3)
            return
        if self._is_stopped_service(con):
            self.notify(f"{con.name} is not running.", title="Containers", severity="warning", timeout=3)
            return
        # The container is running, and docker refuses to rm a running one, so
        # the plan says -f up front (#1939). It used to rely on the gate calling
        # the container a collision with ITSELF, so Force docker-stopped it —
        # and every other container on the wanted cards — before the rm.
        plan = self._data.container_rm(
            con.name, force=True,
            force_reason="the container is running: docker rm -f stops and removes it")
        self.push_screen(ConfirmActionScreen(plan))

    def action_context_t(self) -> None:
        """[t] reads `docker top` for the selected container (merged mode 0 ·
        Containers tab)."""
        if self._active_mode == 0 and self._active_operate_tab() == "tab-containers":
            self._container_top()

    def _container_top(self) -> None:
        con = self._selected_container()
        if con is None:
            self.notify("No container selected.", title="Top", severity="warning", timeout=3)
            return
        if self._is_stopped_service(con):
            self.notify(f"{con.name} is not running.", title="Top", severity="warning", timeout=3)
            return
        try:
            self.query_one("#drill-tabs", TabbedContent).active = "drill-tab-stats"
        except Exception:
            pass
        self.read_container_top(con.name)

    @work(group="container-top", exclusive=True)
    async def read_container_top(self, name: str) -> None:
        """docker top <name> (READ) → the Top drill tab.  Also fills the Config
        tab from the cached registry row matched to the selected container."""
        top = await self._data.container_top(name)
        con = self._selected_container()
        variant = None
        if con is not None and con.slug:
            variant = next((v for v in self._variants if getattr(v, "slug", "") == con.slug), None)
        try:
            pane = self.query_one("#operate-containers-pane", OperateContainersPane)
            pane.populate_top(top)
            pane.populate_config(con, variant)
        except Exception:
            pass

    # ── Validate · Run launch (streams via run_validation — MOCKED in tests) ──────────

    @work(exclusive=True, group="validation-run")
    async def run_validation_launch(self, kind: str) -> None:
        """Launch a confirmed validation step, streamed into the Run LivePane.

        ⚠️  WIRED-BUT-MOCK-ONLY.  These scripts stress / hit a serving model and
        are heavy; the write runner is NEVER executed live this phase — conftest
        blocks the real spawn and tests inject a FakeWriteRunner."""
        live = self._run_output_pane()
        if live is not None:
            live.clear_log()
            live.append_line(f"[green]▶ launching[/green] {kind} (streams below)")
        slug = self._target_slug or (self._staged_entry.slug if self._staged_entry else None)
        # A9: mark the ladder row "running" while the step is in flight.
        self._set_run_outcome(kind, "running")

        def _on_line(text: str) -> None:
            if live is not None:
                live.append_line(text)

        run_state = await self._data.run_validation(
            kind,
            model=self._target_model or None,
            url=self._target_url or None,
            slug=slug,
            on_line=_on_line,
            container=self._target_container or None,
        )
        # A9/MUST-FIX 4: run_validation returns the core run state RIGHT AFTER
        # spawning (verdict=='', exit_code=None) — the real verdict is written only
        # when the detached _read_output task finishes and sets state.done.  Without
        # awaiting that, a COMPLETED real run stays stuck at ⟳ (the spawn-time
        # unknown verdict).  AWAIT the per-run completion (the established pattern,
        # services.py _release_claim_when_done) before reading the verdict.  The
        # worker is async — a long soak just keeps the row at ⟳ while it streams,
        # then resolves; the script owns its own timeout so we use none here.  A
        # mock/stub state with no ``done`` event (the FakeWriteRunner dict) skips
        # the await and resolves immediately via _run_verdict's unknown→running.
        done = getattr(run_state, "done", None)
        if done is not None:
            await done.wait()
        # A9: record the last-run OUTCOME so the ③ Gate ladder shows ✓/✗ per kind
        # (decision input for ⑤ Promote) — read from the core run state's verdict
        # / exit_code.  An unknown outcome (no verdict, no exit_code) leaves the row
        # at "running" rather than claiming a pass it didn't measure.
        self._set_run_outcome(kind, self._run_verdict(run_state))
        self.notify(f"{kind} launched.", title="Validate", severity="information", timeout=4)

    @staticmethod
    def _run_verdict(run_state: Any) -> str:
        """A9: map a core run state to a ladder outcome glyph key.  Honest about
        the unknown case — a mock/None state with no verdict stays 'running' (we
        never fabricate a pass)."""
        verdict = (getattr(run_state, "verdict", "") or "").strip().lower()
        if verdict in ("passed", "failed", "warn"):
            return verdict
        exit_code = getattr(run_state, "exit_code", None)
        if exit_code is not None:
            return "passed" if exit_code == 0 else "failed"
        return "running"

    def _set_run_outcome(self, kind: str, status: str) -> None:
        try:
            self.query_one("#validate-run-pane", ValidateRunPane).set_run_outcome(kind, status)
        except Exception:
            pass

    def _run_output_pane(self) -> Optional[LivePane]:
        try:
            return self.query_one("#run-output", LivePane)
        except Exception:
            return None

    # ── Validate · Evidence report (READ — reads results) ─────────────────────────────

    @work(group="evidence-report")
    async def run_evidence_report(self, screen: EvidenceReportScreen, tag: str) -> None:
        """Generate (reads results) + load the paste-ready report for a tag."""
        report = await self._data.evidence_report(tag)
        try:
            screen.set_report(report)
        except Exception:
            pass

    # ── Phase R / R3b-2 · ④ Measure-vs-curated-bar (READ — producer-only) ──────────

    def action_measure_vs_bar(self) -> None:
        """[m] in the lane's ④ Measure tab: open the "vs catalog bar" view for the
        selected evidence tag.  PRODUCER-only (gated in check_action); READ-only —
        no ConfirmActionScreen, no GPU / network.  Compares the producer's measured
        numbers to the curated catalog bar + flags the protocol it can't verify."""
        if self._active_mode != 1 or self._active_validate_tab() != "tab-evidence":
            return
        try:
            tag = self.query_one("#validate-evidence-pane", ValidateEvidencePane).selected_tag()
        except Exception:
            tag = None
        if tag is None:
            self.notify("No run tag selected.", title="Measure", severity="warning", timeout=3)
            return
        self.push_screen(MeasureVsBarScreen(tag.tag))

    @work(group="measure-vs-bar")
    async def run_measure_vs_bar(self, screen: "MeasureVsBarScreen", tag: str) -> None:
        """Compute the measured-vs-bar comparison for a tag (READ) + push it to
        the modal.  No GPU / network / write — pure filesystem reads + the
        benchmarks explorer.

        Friction #9: when a ① Bring fit-check ran this session, its swap_path
        sibling rides along as the CLASS-bar fallback — a NEW model has no
        same-model bar by definition."""
        byo = self._last_byo
        class_hint = ""
        if byo is not None and not getattr(byo, "error", ""):
            class_hint = getattr(byo, "sibling_slug", "") or ""
        vsbar = await self._data.measure_vs_bar(
            tag, variants=self._variants or None, class_hint=class_hint
        )
        try:
            screen.set_result(vsbar)
        except Exception:
            pass

    # ── Phase R / R3b-2 · Full validation battery (report.sh --full — producer) ────

    def action_full_report(self) -> None:
        """[F] — launch the ~43-min FULL validation battery (report.sh --full).
        Reachable from the lane's ③ Gate tab AND (Batch 3) Operate · Doctor.
        CONFIRM-gated (heavy + long-running, and it needs a model serving), then
        bg-streamed into the ③ Gate LivePane when that pane exists (off-lane —
        e.g. from Doctor on the lean surface — it runs in the background and the
        artifact lands in results/, viewable in Evidence).  It uses the SERVING
        model and does NOT claim a GPU (requires_confirm=True,
        requires_reconcile=False) → NEVER auto-fired."""
        on_gate = self._active_mode == 1 and self._active_validate_tab() == "tab-run"
        on_doctor = self._active_mode == 0 and self._active_operate_tab() == "tab-doctor"
        if not (on_gate or on_doctor):
            return
        # Guard on a resolved serving target — the ~43-min battery hits the
        # SERVING model; with nothing serving it would run against an empty
        # MODEL=/URL=.  Refuse + tell the user, never open the confirm.
        if not self._target_url and not self._target_model:
            self.notify(
                "No serving model — start a model before the full battery.",
                title="Full report",
                severity="warning",
                timeout=4,
            )
            return
        plan = self._data.full_validation_report_plan(
            model=self._target_model or None,
            url=self._target_url or None,
        )
        self.push_screen(ConfirmActionScreen(plan, on_confirm=lambda p: self.run_full_report_launch()))

    @work(exclusive=True, group="full-report")
    async def run_full_report_launch(self) -> None:
        """Launch the confirmed report.sh --full battery, streamed into the ③ Gate
        LivePane.

        ⚠️  WIRED-BUT-MOCK-ONLY.  The ~43-min battery hits the serving model; the
        write runner is NEVER executed live this phase — conftest blocks the real
        spawn and tests inject a FakeWriteRunner.  Uses the serving model; claims
        no GPU."""
        live = self._run_output_pane()
        if live is not None:
            live.clear_log()
            live.append_line(
                "[green]▶ launching[/green] report.sh --full "
                "(~43-min full battery · streams below)"
            )

        def _on_line(text: str) -> None:
            if live is not None:
                live.append_line(text)

        self._full_report_running = True
        self._sync_jobs_chip()
        try:
            await self._data.run_full_validation_report(
                model=self._target_model or None,
                url=self._target_url or None,
                on_line=_on_line,
            )
            self.notify(
                "report.sh --full finished (or mock-returned).",
                title="Full report",
                severity="information",
                timeout=4,
            )
        finally:
            self._full_report_running = False
            self._sync_jobs_chip()

    # ── P4 Step-5 · Boot-log KV back-solve (READ verdict card) ──────────────────

    def action_bootlog_solve(self) -> None:
        """[K] in the lane's ③ Gate: back-solve the serving container's boot log
        against kv-calc (ADDING_MODELS.md Step 5, automated).

        READ-only — docker logs + the ``bootlog_solve.py --json`` contract; no
        confirm gate, no GPU claim, never auto-fired elsewhere.  Needs a
        matched catalog slug + its live container; without either it notifies
        honestly instead of guessing."""
        if self._active_mode != 1 or self._active_validate_tab() != "tab-run":
            return
        state = self._last_estate_state
        slug = ((getattr(state, "matched_slug", "") or "").strip()) or None
        con = self._serving_container()
        if con is None or not slug:
            self.notify(
                "No matched serving model — the KV back-solve needs a live "
                "catalog slug + its container (nothing is guessed).",
                title="KV back-solve",
                severity="warning",
                timeout=4,
            )
            return
        screen = BootlogSolveScreen(
            f"Boot-log KV back-solve · {slug}", slug, con.name
        )
        self.push_screen(screen)
        # The screen mounts a 'reading…' placeholder; the worker fills it via
        # set_result when the docker-logs + solver legs come back.
        self.run_bootlog_solve(screen)

    @work(group="bootlog-solve")
    async def run_bootlog_solve(self, screen: "BootlogSolveScreen") -> None:
        """Load the boot-log back-solve for the modal's (slug, container) — a
        READ via CockpitData.bootlog_solve; renders whatever came back,
        including honest failures."""
        try:
            res = await self._data.bootlog_solve(slug=screen.slug, container=screen.container)
        except Exception as exc:  # pragma: no cover - defensive
            res = {"ok": False, "message": f"back-solve failed: {exc}", "report": None}
        try:
            screen.set_result(res)
        except Exception:
            pass

    # ── Phase R / R2b · Consumer share-back (READ paste-ready + outward submit) ────

    @work(group="share-back-report")
    async def run_share_back_report(self, screen: "ShareBackReportScreen", kind: str) -> None:
        """Load a consumer share-back report (READ — local context, no network).

        ``kind`` selects the loader: ``"rig"`` → rig_report (bare report.sh, a
        ~2 s snapshot); ``"problem"`` → problem_report (boot-log + compose + rig
        snapshot from the failure context the app captured).  Neither touches the
        network or a GPU."""
        if kind == "rig":
            res = await self._data.rig_report()
        elif kind == "problem":
            res = await self._data.problem_report(
                self._problem_slug,
                boot_log=self._problem_boot_log,
                url=self._target_url or None,
                variants=self._variants or None,
            )
        else:  # pragma: no cover - defensive
            res = {"report": "", "error": f"unknown report kind {kind!r}"}
        try:
            screen.set_report(res.get("report", ""), res.get("error"))
        except Exception:
            pass

    def action_rig_report(self) -> None:
        """[R] (Run + Operate): open the paste-ready rig/bench report.

        CONSUMER-resident share-back — NOT producer-gated.  It is a READ (bare
        report.sh generates a redacted ~2 s rig/stack snapshot; no network, no
        GPU write — the heavy --full validation battery is the producer Gate's
        job, R3), so there is NO ConfirmActionScreen: the user copies the text
        and posts it themselves."""
        self.push_screen(ShareBackReportScreen("Rig report · paste-ready", "rig"))

    def action_report_problem(self) -> None:
        """[!] (Run + Operate): open the paste-ready problem report.

        CONSUMER-resident share-back — NOT producer-gated.  READ-only: it gathers
        LOCAL failure context (the last serve's slug + captured boot-log + a rig
        snapshot) into a paste-ready issue; the user copies + opens the issue.
        Surfaced AT a failed serve via the affordance line in dispatch_action."""
        self.push_screen(ShareBackReportScreen("Report a problem · paste-ready", "problem"))

    def action_submit_bench(self) -> None:
        """[B] (merged mode 0): stage the OUTWARD submit-to-localmaxxing for the
        most recent benched run tag.  This is the ONLY outward write of the three
        share-back affordances — it keeps its confirm + network gate (the existing
        submit_bench ActionPlan: requires_confirm + network=True).  The network is
        mocked in tests; NEVER auto-fired."""
        if self._active_mode != 0:
            return
        self.resolve_and_submit_bench()

    @work(group="submit-bench-resolve")
    async def resolve_and_submit_bench(self) -> None:
        """Resolve the most-recent evidence tag, then stage the gated submit."""
        tags = await self._data.evidence_list()
        if not tags:
            self.notify(
                "No benched results to submit — run a bench first.",
                title="Submit bench",
                severity="warning",
                timeout=4,
            )
            return
        tag = tags[0].tag  # evidence_list is newest-first
        plan = self._data.submit_bench(tag)
        self.push_screen(ConfirmActionScreen(plan))

    def action_evidence_submit(self) -> None:
        """[s] in Bring & Validate · ④ Measure: stage the gated submit-to-
        localmaxxing for the selected run tag.  OUTWARD-FACING NETWORK WRITE —
        confirm-gated, NEVER auto-fired; the network is mocked in tests."""
        if self._active_mode != 1 or self._active_validate_tab() != "tab-evidence":
            return
        try:
            tag = self.query_one("#validate-evidence-pane", ValidateEvidencePane).selected_tag()
        except Exception:
            tag = None
        if tag is None:
            self.notify("No run tag selected.", title="Evidence", severity="warning", timeout=3)
            return
        if tag.live or tag.stale:
            # F10 — an in-flight run has incomplete artifacts; an aborted one
            # has no REPORT.md.  Neither is submittable evidence.
            self.notify(
                "This run has no completed REPORT.md — submit when the gate finishes.",
                title="Evidence",
                severity="warning",
                timeout=4,
            )
            return
        plan = self._data.submit_bench(tag.tag)
        self.push_screen(ConfirmActionScreen(plan))

    # ── Operate · Orchestration: power cap (gated rig write) ────────────────────────────

    def _pod_free_gpus(self) -> list[int]:
        """Host GPU indices not already claimed by an estate pod — the hint
        the New-pod modal prefills. Best-effort off the last estate poll."""
        st = getattr(self, "_last_estate_state", None)
        if st is None:
            return []
        total = len(getattr(st, "gpus", []) or [])
        est = (getattr(st, "estate_report", None) or {}).get("active_estate") or {}
        instances = est.get("instances") if isinstance(est, dict) else None
        claimed = {g for inst in (instances or []) for g in (inst.get("gpus") or [])}
        # #1939: a card a switch.sh model holds isn't free either.
        claimed |= busy_cards(rig_models(st, self._models_card_map()))
        return [i for i in range(total) if i not in claimed]

    def action_new_pod(self) -> None:
        """[n] in Operate · Orchestration: open the New-pod modal (C2, #610).
        Collects name · slug · GPU set; the create routes through pod.sh
        create (D1 fit + validate_estate) via the standard confirm gate. NEVER
        auto-fired."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-orchestration":
            return
        slugs = sorted({r.slug for r in (self._variants or []) if getattr(r, "slug", "")})
        if not slugs:
            self.notify("No catalog slugs loaded yet — try again after the estate poll.",
                        title="New pod", severity="warning", timeout=4)
            return
        self.push_screen(
            PodCreateScreen(self._pod_free_gpus(), slugs),
            self._on_pod_create,
        )

    def _on_pod_create(self, result) -> None:
        """Modal dismiss → build the write + route it through the confirm gate.
        ``result`` is ``{"name","slug","gpus","port","boot"}`` or ``None``.
        ``boot`` (the Catalog's "Add as pod", #1939 §4) → create AND boot as one
        write gated on the pod's cards; else the plain pod.sh create of [N]. A
        blank port gets one that no pod or running model holds."""
        if not result:
            return
        name, slug, gpus = result["name"], result["slug"], str(result["gpus"])
        try:
            cards = [int(x) for x in gpus.split(",") if x.strip()]
        except ValueError:
            self.notify("GPUs must be card indices, e.g. 1 or 1,2.",
                        title="Pod", severity="warning", timeout=4)
            return
        port_txt = str(result.get("port") or "").strip()
        port = int(port_txt) if port_txt.isdigit() else self._free_pod_port(slug)
        if result.get("boot"):
            plan = self._data.pod_add_plan(name, cards, slug, port)
        else:
            plan = self._data.pod_create_plan(name, gpus, slug, port=port)
        self.push_screen(ConfirmActionScreen(plan))

    # ── #1939 §4 · the Catalog's "Add as pod" ─────────────────────────────────────────

    def _estate_pods(self) -> list[dict]:
        """The estate's pods (up or down) off the last estate poll."""
        st = getattr(self, "_last_estate_state", None)
        est = ((getattr(st, "estate_report", None) or {}).get("active_estate") or {}) if st else {}
        inst = est.get("instances") if isinstance(est, dict) else None
        return [i for i in (inst or []) if isinstance(i, dict)]

    def _free_pod_port(self, slug: str) -> int:
        """A port for a new pod of ``slug``: estate_cli's default (the slug's port
        + 20 per pod), moved past every pod's port, every running model's and any
        the host holds. estate_cli alone steps around other pods only."""
        pods = self._estate_pods()
        used = {int(p["port"]) for p in pods if str(p.get("port") or "").isdigit()}
        st = getattr(self, "_last_estate_state", None)
        if st is not None:
            used |= {r.port for r in rig_models(st, self._models_card_map()) if r.port}
        base = next((int(r.port) for r in (self._variants or [])
                     if getattr(r, "slug", "") == slug and getattr(r, "port", 0)), 8000)
        return pod_port(base, len(pods), used)

    def _pod_offer_for(self, entry: CatalogEntry) -> PodOffer:
        """What [p] "Add as pod" on ``entry``'s serve card would do: its free cards
        (as many as the slug's TP, a consecutive run first), a free port and a
        unique pod name — or why it can't be offered."""
        slug = entry.slug
        tp = self._data.slug_tp(slug)
        if (entry.engine or "") in POD_UUID_INCOMPATIBLE_ENGINES:
            return PodOffer(slug=slug, tp=tp, blocked=(
                "this engine can't take the GPU UUID a pod pins its cards with "
                "(docs/PODS.md, Known incompatibility); Start serves it"))
        if getattr(self, "_last_estate_state", None) is None:
            return PodOffer(slug=slug, tp=tp, blocked="the rig's cards haven't been read yet")
        free = self._pod_free_gpus()
        cards = pod_card_block(tp, free)
        if not cards:
            have = ",".join(str(c) for c in free) or "none"
            return PodOffer(slug=slug, tp=tp, blocked=(
                f"needs {tp} free GPU{'s' if tp != 1 else ''}; free now: {have}"))
        taken = {str(p.get("name") or "") for p in self._estate_pods()}
        return PodOffer(slug=slug, name=pod_name_for(slug, taken), cards=tuple(cards),
                        port=self._free_pod_port(slug), tp=tp)

    def open_add_as_pod(self, offer: PodOffer) -> None:
        """[p] on the Catalog serve card → the pod modal, pre-filled from the offer
        (its name, this slug, its cards, a free port). Ctrl+S → the create-and-boot
        write through a confirm checked on the pod's cards only."""
        self.push_screen(
            PodCreateScreen(self._pod_free_gpus(), [offer.slug], title="Add as pod",
                            name=offer.name, slug=offer.slug, cards=list(offer.cards),
                            port=offer.port, boot=True),
            self._on_pod_create,
        )

    def action_power_cap(self) -> None:
        """[c] in Operate · Orchestration: open the power-cap MENU — apply the
        default 230W cap / clear the cap (uncap) / set a custom wattage.  The
        chosen WRITE routes through the standard confirm gate; NEVER auto-fired."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-orchestration":
            return
        self._open_power_cap_menu()

    @work(group="power-cap-menu")
    async def _open_power_cap_menu(self) -> None:
        st = await self._data.power_cap_get()
        self.push_screen(PowerCapMenuScreen(self._power_cap_summary(st)),
                         self._on_power_cap_choice)

    @staticmethod
    def _power_cap_summary(st) -> str:
        """One-line current per-GPU cap state for the menu header."""
        if getattr(st, "error", ""):
            return f"[red]{st.error}[/red]"
        parts = []
        for g in getattr(st, "gpus", []) or []:
            lim = f"{g.limit_w:.0f}W" if g.limit_w is not None else "?"
            dflt = f"{g.default_w:.0f}W" if g.default_w is not None else "?"
            capped = (g.limit_w is not None and g.default_w is not None
                      and g.limit_w < g.default_w)
            mark = "capped" if capped else "uncapped"
            parts.append(f"GPU{g.index}: {lim} ({mark}, default {dflt})")
        return "  ·  ".join(parts) if parts else "power-cap state unavailable"

    def _on_power_cap_choice(self, result) -> None:
        """Menu dismiss → build the chosen power-cap WRITE + route through the gate.
        ``result`` is ``("on"|"off", None)`` or ``("custom", <watts:int>)``; ``None``
        on cancel."""
        if not result:
            return
        kind, watts = result
        plan = self._data.power_cap_set(watts if kind == "custom" else kind)
        self.push_screen(ConfirmActionScreen(plan))

    def action_power_cap_sweep(self) -> None:
        """[w] in Operate · Doctor: confirm-gated power-cap sweep (heavy + mutating
        — runs benches at each cap).  A tuning/diagnostic bench, so it lives on
        Doctor (not the live-estate Orchestration tab).  NEVER auto-fired."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-doctor":
            return
        plan = self._data.power_cap_sweep()
        self.push_screen(ConfirmActionScreen(plan))

    # ── Estate stop-all (Operate · Orchestration) ──────────────────────────────────────

    def action_estate_off(self) -> None:
        """[o] on the merged mode's Orchestration tab: gated estate-down (stop
        all)."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-orchestration":
            return
        plan = self._data.estate_down()
        self.push_screen(ConfirmActionScreen(plan))

    # ── A4 · targeted serving verbs (Operate · Orchestration #serving-line) ────────

    # ── #1939 · every model on the rig, and the one the verbs act on ───────────────

    def _models_card_map(self) -> dict[str, set[int]]:
        try:
            return self.query_one("#operate-orch-pane", OperateOrchPane).card_map()
        except Exception:
            return {}

    def _resolve_target_row(self, rows: list[ModelRow], state: EstateState) -> Optional[ModelRow]:
        """The model the verbs act on: the one the user picked while it is up;
        else the only model up; else the detected engine (switch.sh's model) when
        it is up; else none (several up, none picked)."""
        up = [r for r in rows if r.is_up]
        if self._picked_target:
            for r in up:
                if r.container == self._picked_target:
                    return r
            self._picked_target = ""        # it went down: automatic again
        if len(up) == 1:
            return up[0]
        det = (getattr(getattr(state, "target", None), "container", "") or "").strip()
        for r in up:
            if det and r.container == det:
                return r
        return None

    def _apply_target(self, state: EstateState) -> None:
        """Set the ``_target_*`` fields every verb reads (k / b, Doctor, the Run
        ladder, Evaluate) from the models list (#1939).  Nothing up: today's
        detected target, unchanged.  The target IS the detected engine: its
        detected fields (with its match grade) plus its container.  Otherwise a
        target built from the model's row: its port, container, slug and the id
        its /v1/models reported."""
        from club3090_tui_core.detect import ServingTarget as _ST

        tgt = state.target
        rows = rig_models(state, self._models_card_map())
        self._model_rows = rows
        row = self._resolve_target_row(rows, state)
        det_container = (getattr(tgt, "container", "") or "").strip()
        if row is None and any(r.is_up for r in rows):
            # Several models up and none picked: no target, and say so where
            # the verbs are (k / b refuse with a hint instead of guessing).
            self._target_slug = self._target_model = self._target_url = ""
            self._target_confidence = self._target_container = ""
            self._target_obj = None
        elif row is None or row.container == det_container or (
                row.port and row.port == (getattr(tgt, "host_port", 0) or 0)):
            # The target IS the detected engine (same container, or the same
            # published port): keep its detected fields and match grade.
            self._target_slug = state.matched_slug or ""
            self._target_model = getattr(tgt, "model", "") or ""
            self._target_url = getattr(tgt, "url", "") or ""
            self._target_confidence = getattr(tgt, "match_confidence", "") or ""
            self._target_container = row.container if row is not None else det_container
            # Hold the SHARED ServingTarget object (by identity) for the c3t
            # Evaluate hand-off — design §4/§6.6 requires the SAME instance.
            self._target_obj = tgt
        else:
            self._target_slug = row.slug
            self._target_model = row.model
            self._target_url = row.url
            # A pod's slug is what the estate file launched it as: an identity.
            self._target_confidence = "identity" if row.is_pod else ""
            self._target_container = row.container
            self._target_obj = _ST(
                url=row.url, model=row.model, container=row.container,
                host_port=row.port, slug=row.slug,
                match_confidence=self._target_confidence,
                health="serving" if row.state == "serving" else "unreachable",
            )
        try:
            self.query_one("#operate-orch-pane", OperateOrchPane).set_target(
                row.container if row is not None else "")
        except Exception:
            pass

    def _needs_pick(self) -> bool:
        """Several models up and none is the target (#1939)."""
        return self._several_up() and not self._target_container

    def _refuse_without_target(self, title: str) -> bool:
        """With several models up and no target, a check would let the script
        pick a model itself: say how to pick one instead (#1939)."""
        if not self._needs_pick():
            return False
        self.notify("Several models are up — ⏎ one in Orchestration's Models list and "
                    "press t to make it the target.", title=title, severity="warning", timeout=5)
        return True

    @staticmethod
    def _pick_target_read() -> DoctorRead:
        return DoctorRead(pick_target=True,
                          summary="several models are up — pick a target")

    def _target_row(self) -> Optional[ModelRow]:
        c = self._target_container
        return next((r for r in self._model_rows if c and r.container == c), None)

    def _several_up(self) -> bool:
        return sum(1 for r in self._model_rows if r.is_up) > 1

    def _open_model_card(self) -> None:
        """⏎ on a models-table row → that model's action card (#1939)."""
        try:
            row = self.query_one("#operate-orch-pane", OperateOrchPane).selected_model()
        except Exception:
            row = None
        if row is None:
            return
        others = sum(1 for r in self._model_rows if r.is_up and r.container != row.container)
        self.push_screen(
            ModelActionScreen(row, is_target=(row.container == self._target_container
                                              and bool(self._target_container)),
                              others=others),
            lambda verb, _row=row: self._on_model_card(_row, verb),
        )

    def _on_model_card(self, row: ModelRow, verb: Optional[str]) -> None:
        """A model card's verb → its write, through the confirm gate (or a read)."""
        if not verb:
            return
        if verb == "target":
            self._picked_target = row.container
            st = self._last_estate_state
            if st is not None:
                self._apply_target(st)
                self._refresh_gate_target_banner()
                self.load_doctor()
            self.notify(
                f"{row.name} is the target: Stop/Restart here, Doctor, the Run ladder and "
                "Evaluate act on it.", title="Target", timeout=5)
            return
        if verb == "logs":
            self._show_logs_for(row.container)
            return
        if verb == "up":
            plan = self._data.pod_up_plan(row.name, row.cards)
        elif verb == "down":
            plan = (self._data.pod_down_plan(row.name) if row.is_pod
                    else self._data.container_action(row.container, "stop"))
        elif verb == "restart":
            plan = self._data.container_action(row.container, "restart")
        elif verb == "rm":
            plan = self._data.pod_rm_plan(row.name)
        else:
            return
        self.push_screen(ConfirmActionScreen(plan))

    def _show_logs_for(self, container: str) -> None:
        """Open the Containers tab on ``container`` with its logs streaming."""
        try:
            self.query_one("#operate-tabs", TabbedContent).active = "tab-containers"
        except Exception:
            pass
        try:
            pane = self.query_one("#operate-containers-pane", OperateContainersPane)
            pane.select_container(container)
        except Exception:
            pass
        try:
            self.query_one("#drill-tabs", TabbedContent).active = "drill-tab-logs"
        except Exception:
            pass
        self.stream_container_logs(container)

    def _catalog_container(self) -> Optional[ContainerInfo]:
        """The engine container serving the Catalog's running slug (switch.sh's
        model) — the serve card's Stop target, whichever model is the target."""
        state = self._last_estate_state
        if state is None:
            return None
        slug = (getattr(state, "matched_slug", "") or "").strip()
        cons = [c for c in (getattr(state, "containers", []) or [])
                if getattr(c, "kind", "") == "engine" and getattr(c, "is_running", True)]
        for c in cons:
            if slug and (getattr(c, "slug", "") or "").strip() == slug:
                return c
        name = (getattr(getattr(state, "target", None), "container", "") or "").strip()
        return next((c for c in cons if name and c.name == name), None)

    def _serving_container(self) -> Optional[ContainerInfo]:
        """A4: resolve the container running the matched serving model.

        Matches the last estate poll's ``matched_slug`` against the running
        engine containers (``ContainerInfo.slug``) so the targeted stop/restart
        acts on JUST this model — not the whole estate ([o]).  Falls back to the
        detected target's container name when the slug join is empty.  Returns
        None when nothing is serving."""
        state = self._last_estate_state
        if state is None:
            return None
        # #1939: the target's container, whatever started it (a pod is kind
        # "estate", a switch.sh model "engine").
        if self._target_container:
            for c in (getattr(state, "containers", []) or []):
                if getattr(c, "name", "") == self._target_container and getattr(c, "is_running", True):
                    return c
        if self._several_up():
            return None        # several up, none picked: never guess
        slug = (getattr(state, "matched_slug", "") or "").strip()
        cons = [c for c in (getattr(state, "containers", []) or []) if getattr(c, "kind", "") == "engine"]
        if slug:
            for c in cons:
                if (getattr(c, "slug", "") or "").strip() == slug and getattr(c, "is_running", True):
                    return c
        # Fallback: the detected target's container name.
        tgt = getattr(state, "target", None)
        tgt_name = (getattr(tgt, "container", "") or "").strip()
        if tgt_name:
            for c in cons:
                if getattr(c, "name", "") == tgt_name and getattr(c, "is_running", True):
                    return c
        return None

    def _serving_write(self, op: str) -> None:
        """A4: confirm-gated `docker <op> <serving-container>` (op ∈ stop|restart).

        Resolves the serving model's container and routes the write through the
        SAME ConfirmActionScreen → reconcile gate as every other GPU-mutating
        write (NEVER auto-fired).  No-ops with a notify when nothing is serving."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-orchestration":
            return
        con = self._serving_container()
        if con is None:
            msg = ("Several models are up — ⏎ one in the Models list and press t to make it "
                   "the target." if self._several_up() else f"No model serving — nothing to {op}.")
            self.notify(msg, title="Serving", severity="warning", timeout=5)
            return
        row = self._target_row()
        if op == "stop" and row is not None and row.is_pod and row.container == con.name:
            plan = self._data.pod_down_plan(row.name)     # a pod stops via pod.sh down
        else:
            plan = self._data.container_action(con.name, op)
        self.push_screen(ConfirmActionScreen(plan))

    def action_serving_stop(self) -> None:
        """[k] in Operate · Orchestration: stop JUST the serving model's container
        (confirm-gated) — unlike [o] which tears down the whole estate."""
        self._serving_write("stop")

    def action_serving_restart(self) -> None:
        """[b] in Operate · Orchestration: restart the serving model's container
        (confirm-gated)."""
        self._serving_write("restart")

    def action_doctor_rerun(self) -> None:
        """[y] on the merged mode's Doctor tab (#4): re-run the live health read on
        demand (health.sh).  READ-only — no gate (nothing is mutated).  Distinct
        from the global [r] refresh in that it is the Doctor-resident, discoverable
        re-run verb.  (verify / verify-full are the deeper on-demand reads, [v]/[V].)"""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-doctor":
            return
        self.load_doctor()
        self.notify(
            "Re-running Doctor health read (health.sh)…",
            title="Doctor",
            severity="information",
            timeout=3,
        )

    def action_serving_switch(self) -> None:
        """[n] on the merged mode's Orchestration tab: switch model — flip to the
        Catalog tab (SAME mode now) to pick another (the serve itself is the
        existing reconcile-gated ⏎ path).  A pure navigation verb; no write here."""
        if self._active_mode != 0 or self._active_operate_tab() != "tab-orchestration":
            return
        try:
            self.query_one("#operate-tabs", TabbedContent).active = "tab-catalog"
        except Exception:
            pass
        self.notify(
            "Pick a variant and press ⏎ to switch — the serve is reconcile-gated.",
            title="Switch model",
            severity="information",
            timeout=4,
        )

    # ── Phase 5 · Hook 1: Evaluate the running target via c3t (design §4) ──────────────

    def action_evaluate_target(self) -> None:
        """[v] in the Bring & Validate lane: hand the SHARED ServingTarget to c3t
        (▸ Evaluate).  R3b-1 relocated the c3t hook into the lane (design: the c3t
        hook lives here); the live target is captured by the Operate estate poll
        and remains available via ``_target_obj``.

        Confirm-gated and REAL: the commit spawns ``scripts/c3t`` through the
        production write runner and evaluates the live serving model (heavy).
        This used to be labelled "mock this phase" in four places; the only thing
        that made it a mock was ``conftest`` blocking the spawn in TESTS, which
        does nothing in a real run.  The hand-off carries the SAME
        ``ServingTarget`` object the Estate poll detected (design §4/§6.6) and
        streams via ``launch_evaluate``."""
        if self._active_mode != 1:
            return
        handoff = self._data.evaluate_handoff(self._target_obj)
        if not handoff.available:
            self.notify(
                f"Evaluate: {handoff.reason}",
                title="Evaluate",
                severity="warning",
                timeout=4,
            )
            return
        # Confirm-gated; the commit launches c3t scoped to the shared target.
        self.push_screen(
            ConfirmActionScreen(
                handoff.plan,
                on_confirm=lambda _p: self.launch_c3t_evaluate(),
            )
        )

    @work(exclusive=True, group="evaluate")
    async def launch_c3t_evaluate(self) -> None:
        """Launch c3t scoped to the SHARED ServingTarget, streamed.

        ⚠️  THIS RUNS FOR REAL — c3t runs tests against the live serving model
        through the production write runner.  The former "NEVER executed live
        this phase (conftest blocks the spawn)" note described the TEST
        environment only; conftest does not run in a real session.  The SAME
        ``ServingTarget`` the Estate poll captured is passed by identity so c3t
        evaluates exactly what is running."""
        live = self._serve_live_pane()
        if live is not None:
            tgt = self._target_obj
            label = getattr(tgt, "model", "") or getattr(tgt, "url", "") or "target"
            live.append_line(f"[green]▶ c3t evaluate[/green] {label}")

        def _on_line(text: str) -> None:
            if live is not None:
                live.append_line(text)

        await self._data.launch_evaluate(self._target_obj, on_line=_on_line)
        self.notify("c3t evaluate launched.", title="Evaluate", severity="information", timeout=4)

    # ── Phase R / R3b-1 · Bring & Validate lane ① Bring + ② Serve ──────────────────────

    def _trigger_lane_bring(self) -> None:
        """⏎ / Fit-check on the lane's ① Bring stage: run the lane fit-check
        (reuses byo_check) from the lane's own inputs."""
        try:
            repo = self.query_one("#lane-bring-url-input", Input).value.strip()
        except Exception:
            return
        profile = self._selected_profile_like("#lane-bring-profile-input")
        if not repo:
            self.notify(
                "Enter an HF repo (org/Model) — or the path to a compose you "
                "already have.",
                title="① Bring", severity="warning", timeout=4,
            )
            return
        # #1153 Route-K: the most common BYOM position is "weights on disk +
        # a working compose", and the funnel had no door for it. A value that
        # looks like a compose FILE takes the K route; anything else is an HF
        # repo exactly as before.
        if self._looks_like_path_shape(repo):
            self._validate_compose_in_field()
            return
        if "/" not in repo.strip("/"):
            self.notify(
                f"'{repo}' is not a full repo id (provider/model) — searching "
                f"Hugging Face instead.",
                title="① Bring", timeout=4,
            )
            self.action_search_hf()
            return
        self.run_byo_check(repo, profile)

    @staticmethod
    def _looks_like_path_shape(value: str) -> bool:
        """Does this LOOK like a filesystem path? (no disk access)

        Separate from _looks_like_compose_path, which additionally requires the
        file to EXIST — correct for deciding what to DO, wrong for deciding what
        to EMPHASISE: while you are still typing `/mnt/models/foo.yml` the file
        does not exist yet, so an existence test keeps pointing at "Inspect HF"
        for something that is plainly not an HF id.

        An HF repo id is `provider/model` — exactly ONE slash, no extension, no
        leading / ~ or . — so any of these means "path":
          · 2+ slashes            (/mnt/models/x.yml)
          · a .yml/.yaml suffix   (compose.yml)
          · a leading / ~ ./ ../
        """
        v = (value or "").strip().strip('"').strip("'")
        if not v:
            return False
        if v.lower().endswith((".yml", ".yaml")):
            return True
        if v.startswith(("/", "~", "./", "../")):
            return True
        return v.strip("/").count("/") >= 2

    @staticmethod
    def _looks_like_compose_path(value: str) -> bool:
        """A compose path, not an HF repo (#1153). Deliberately narrow: it must
        END in .yml/.yaml AND exist on disk. `org/Model` never matches, and a
        typo'd path falls through to the HF check, whose error names the repo —
        better than a confident 'file not found' about something that was never
        meant to be a file."""
        from pathlib import Path as _Path

        v = (value or "").strip().strip('"').strip("'")
        if not v.lower().endswith((".yml", ".yaml")):
            return False
        try:
            return _Path(v).expanduser().is_file()
        except OSError:
            return False

    def _validate_compose_in_field(self) -> None:
        """[Validate compose] on ① — the explicit compose verb (#1153).

        Validation used to happen implicitly, with its result announced in a
        TOAST: the weakest surface there is, gone in seconds and absent from the
        pane a user is reading. Render what the compose actually states, and what
        it does not, into the result card — then ② unlocks."""
        try:
            raw = self.query_one("#lane-bring-url-input", Input).value.strip()
        except Exception:
            return
        if not raw:
            self.notify(
                "Paste the path to your compose file (*.yml) first.",
                title="① Bring", severity="warning", timeout=4,
            )
            return
        from pathlib import Path as _Path

        p = _Path(raw.strip('"').strip("'")).expanduser()
        if not p.is_file():
            self._set_bring_card(
                f"[red]Not a file:[/red] {p}\n"
                "[dim]Paste a path to a compose YAML. For a HuggingFace model use "
                "[b]Inspect HF[/b] instead.[/dim]"
            )
            return
        if p.suffix.lower() not in (".yml", ".yaml"):
            self._set_bring_card(
                f"[red]Not a compose:[/red] {p.name} is not .yml/.yaml"
            )
            return
        self._bring_compose_in_hand(str(p))

    def _set_bring_card(self, markup: str) -> None:
        """Write into ① Bring's result card — the surface the user is reading."""
        try:
            self.query_one("#lane-bring-result-card", Static).update(markup)
        except Exception:
            pass

    def _bring_compose_in_hand(self, path: str) -> None:
        """① Route-K — ingest a compose the user already wrote (#1153).

        Reads what the compose mechanically states (engine/model/ctx/KV/tp/port)
        and arms ② with it. No download, no HF call, no catalog reproduction: the
        compose IS the thing that will be served, and later the thing ⑤ registers."""
        from pathlib import Path as _Path

        from club3090_cockpit.data import ByoResult, derive_compose_facts

        p = _Path(path.strip().strip('"').strip("'")).expanduser()
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as exc:
            self.notify(f"Cannot read {p}: {exc}", title="① Bring",
                        severity="error", timeout=6)
            return
        facts = derive_compose_facts(text, path=str(p))
        if not facts.ok:
            self.notify(
                f"Not usable as a compose: {facts.error}",
                title="① Bring", severity="error", timeout=6,
            )
            return
        self._bring_swap_compose = str(p)
        self._bring_compose_facts = facts
        res = ByoResult(
            repo=facts.served_name or p.stem,
            profile_like="",
            route="K",
            arch=facts.engine,
            eligible=True,
            fit_verdict="compose in hand",
            note=(
                f"Route-K — your compose: {p.name} · engine {facts.engine or '?'}"
                + (f" · ctx {facts.max_ctx}" if facts.max_ctx else "")
                + (f" · KV {facts.kv_dtype}" if facts.kv_dtype else "")
                + (f" · TP {facts.tp}" if facts.tp else "")
                + (f" · port {facts.port}" if facts.port else "")
                + ". ② Serve runs THIS file; ⑤ registers it."
            ),
        )
        self._last_byo = res
        try:
            self.query_one("#lane-bring-pane", LaneBringPane).populate(res)
        except Exception:
            pass
        # What it states, and what it does NOT — a validation that only says
        # "ok" teaches nothing about what ⑤ will still have to ask for.
        rows = [
            ("engine", facts.engine), ("model", facts.model_path),
            ("served name", facts.served_name), ("ctx", facts.max_ctx),
            ("KV", facts.kv_dtype), ("TP", facts.tp), ("port", facts.port),
        ]
        got = "  ".join(f"[b]{k}[/b] {v}" for k, v in rows if v)
        missing = [k for k, v in rows if not v]
        card = (
            f"[green]✓ compose validated[/green]  {p.name}\n{got}\n"
            + (f"[dim]not stated in the compose: {', '.join(missing)} — "
               f"⑤ Promote will ask.[/dim]\n" if missing else "")
            + "[dim]② Serve runs THIS file. ⑤ Promote registers it "
              "(you choose the slug + port there).[/dim]"
        )
        self._set_bring_card(card)
        self.notify(
            f"Route-K: {p.name} validated — ② Serve will run this compose.",
            title="① Bring", timeout=5,
        )
        # ARM ② before jumping to it — otherwise the pane renders its
        # "arm from ① Bring" empty state while the action serves fine.
        try:
            self._arm_serve_pane(res)
        except Exception:
            pass
        self._advance_to_serve()

    def action_serve_untested(self) -> None:
        """[g] / ⏎ in the Bring & Validate lane ② Serve: serve an untested
        REPRODUCTION of the resolved CATALOG profile's compose (R3b-1).

        Three modes, by route:
        • Route-C with the brought weights on disk — serves the BYO weights via
          the sibling recipe: the [D] weight-swap compose if one was emitted,
          else emitted now with do_download=False.  The brought weights ARE
          served (this path is wired, not deferred).
        • Route-G (brought GGUF) with weights on disk — emits an llama.cpp-family
          compose pointing --model at the downloaded .gguf (mmproj / MTP drafter
          wired when present) and serves that.
        • Otherwise (no brought weights to swap in) — serves an untested verbatim
          reproduction of the *resolved catalog slug*'s compose (the Route-C
          sibling, else the profile-like the fit-check ran against).  Here the
          BYO repo / quant_match / drop_spec_config are NOT applied.

        Requires a successful ① Bring fit-check first (the cached ``_last_byo``).
        If no servable catalog slug resolves we do NOT fall back to a generic
        profile — we notify that this route has no servable target yet.  Otherwise
        we generate the catalog slug's minimal compose via ``generate_compose``
        (reproduce + flag, never repair), preview it VERBATIM badged "untested
        config reproduction", and — on confirm — serve it through the SAME
        reconcile-gated path every serve uses (the generated compose claims the
        GPU)."""
        if self._active_mode != 1:
            return
        if self._last_byo is None or getattr(self._last_byo, "error", ""):
            self.notify(
                "Run ① Bring fit-check first — no fit-checked model to serve.",
                title="② Serve",
                severity="warning",
                timeout=4,
            )
            return
        # Route-C apply-swap: if the [D] download emitted a serve-locally clone of
        # the sibling compose (--model at the BROUGHT weights + MTP per the head),
        # serve THAT directly — not a reproduction of the sibling's own catalog
        # compose. This is the bring-your-own weight-swap, now wired.
        # #1153 Route-K rides the branch Route-C already has: ② serves a compose
        # path verbatim via `docker compose -f <path> up -d`. Nothing else in
        # ②③④ changes — the gate and measure stages are endpoint-driven.
        swap_compose = getattr(self, "_bring_swap_compose", "")
        if swap_compose and getattr(self._last_byo, "route", "") in ("C", "K"):
            self._serve_generated_compose(swap_compose)
            return
        # Route-C with the weights ALREADY on disk but no swap compose emitted yet
        # (the user went straight to ② Serve because [D] was hidden — weights
        # present): emit the serve-locally clone NOW with do_download=False (no
        # download), then serve it.  This is the present-weights path that needs no
        # [D] step — the "② Serve owns the compose emission" half of the UX fix.
        if (
            getattr(self._last_byo, "route", "") == "C"
            and getattr(self._last_byo, "sibling_slug", "")
            and self._data.bring_weights_present(getattr(self._last_byo, "repo", ""))
        ):
            self.run_bring_emit_and_serve(
                getattr(self._last_byo, "repo", ""),
                getattr(self._last_byo, "profile_like", ""),
            )
            return
        # Phase 4 route-G: GGUF weights on disk → emit llama.cpp-family compose.
        if (
            str(getattr(self._last_byo, "route", "") or "").upper() == "G"
            and self._data.bring_weights_present(getattr(self._last_byo, "repo", ""))
        ):
            self.run_gguf_emit_and_serve()
            return
        # Otherwise (non-swap route, or the swap download hasn't run) the CATALOG
        # slug whose compose we reproduce: the Route-C sibling, else the
        # profile-like the fit-check was run against.  We do NOT fall back to a
        # generic profile — if neither resolves, this route has no servable
        # target yet.
        slug = (
            getattr(self._last_byo, "sibling_slug", "")
            or getattr(self._last_byo, "profile_like", "")
        )
        if not slug:
            self.notify(
                "② Serve has no servable target yet — the fit-check resolved "
                "no sibling recipe or catalog profile to serve. Re-run ① Bring "
                "against a repo that matches a catalog profile.",
                title="② Serve",
                severity="warning",
                timeout=5,
            )
            return
        self.generate_and_preview_compose(slug)

    @work(exclusive=True, group="bring-emit-serve")
    async def run_bring_emit_and_serve(self, repo: str, profile_like: str) -> None:
        """② Serve for a Route-C brought model whose weights are ALREADY on disk:
        emit the serve-locally swap compose WITHOUT downloading (pull.sh
        --apply-swap --emit-only), then hand it to the reconcile-gated serve.
        This is the present-weights path — no [D] download step needed."""
        lane_pane = None
        try:
            lane_pane = self.query_one("#lane-serve-pane", LaneServePane)
            lane_pane.set_status(
                "[dim]Emitting serve compose[/dim] "
                "[dim](apply-swap --emit-only — weights on disk, no download)…[/dim]"
            )
        except Exception:
            pass
        from rich.markup import escape

        def _on_line(line: str) -> None:
            if lane_pane is not None:
                try:
                    lane_pane.set_status(f"[dim]{escape(line.strip()[-100:])}[/dim]")
                except Exception:
                    pass

        self._bring_swap_compose = ""
        handle = await self._data.run_bring_download(
            repo, profile_like, apply_swap=True, emit_only=True, on_line=_on_line
        )
        try:
            await handle.done.wait()
        except Exception:
            pass
        swap_compose = self._data.last_swap_compose()
        if not swap_compose:
            self.notify(
                "② Serve: apply-swap --emit-only produced no compose — see the log. "
                "You can still press \\[D] to download + emit.",
                title="② Serve", severity="warning", timeout=6,
            )
            return
        self._bring_swap_compose = swap_compose
        self._serve_generated_compose(swap_compose)

    @work(exclusive=True, group="generate-compose")
    async def generate_and_preview_compose(self, slug: str) -> None:
        """Generate the compose for ``slug`` (read-ish — writes only a temp file)
        and open the untested-compose preview modal.  The preview's confirm serves
        it through the reconcile gate; nothing auto-fires."""
        try:
            self.query_one("#lane-serve-pane", LaneServePane).set_status(
                f"[dim]Generating compose for[/dim] [cyan]{slug}[/cyan] "
                "[dim](generate-compose.sh)…[/dim]"
            )
        except Exception:
            pass
        res = await self._data.generate_compose(slug)
        if res.get("error") or not res.get("compose_yaml"):
            err = res.get("error") or "generator emitted no compose"
            try:
                self.query_one("#lane-serve-pane", LaneServePane).set_status(
                    f"[red]generate-compose failed:[/red] {err}"
                )
            except Exception:
                pass
            self.notify(f"② Serve: {err}", title="② Serve", severity="warning", timeout=5)
            return
        try:
            self.query_one("#lane-serve-pane", LaneServePane).set_status(
                f"[green]✓ generated[/green] compose for [cyan]{slug}[/cyan] — "
                "preview open (👤 untested)"
            )
        except Exception:
            pass
        self.push_screen(
            UntestedComposePreviewScreen(
                slug,
                res["compose_path"],
                res["compose_yaml"],
                on_serve=self._serve_generated_compose,
            )
        )

    def _armed_overrides_defaults(self, byo) -> Optional[dict]:
        """② Serve override-editor pre-fill for a Route-C armed model (else None,
        which keeps the editor hidden — the editor rides the swap compose's env)."""
        if (
            byo is None
            or getattr(byo, "error", "")
            or str(getattr(byo, "route", "") or "").upper() != "C"
            or not getattr(byo, "sibling_slug", "")
        ):
            return None
        try:
            return self._data.serve_override_defaults(
                getattr(byo, "profile_like", ""), getattr(byo, "repo", "")
            )
        except Exception:
            return None

    def _host_port_for_slug(self, slug: str) -> Optional[int]:
        """Sibling/catalog default host port (phase 2 honesty — not a free BYO port)."""
        if not slug:
            return None
        try:
            pane = self.query_one("#catalog-pane", CatalogPane)
            for e in getattr(pane, "_entries", []) or []:
                if e.slug == slug and getattr(e, "port", 0):
                    return int(e.port)
        except Exception:
            pass
        for v in self._variants or []:
            if getattr(v, "slug", "") == slug and getattr(v, "port", 0):
                return int(v.port)
        return None

    def _arm_serve_pane(self, byo) -> None:
        """Arm ② Serve with route-aware card + catalog port (B19 free-port deferred)."""
        port = None
        if byo is not None and not getattr(byo, "error", ""):
            slug = (
                getattr(byo, "sibling_slug", "")
                or getattr(byo, "profile_like", "")
            )
            port = self._host_port_for_slug(slug)
        pane = self.query_one("#lane-serve-pane", LaneServePane)
        # Route-K: the compose IS the target, so give the pane its filename and
        # the port the file itself declares (not a catalog slug's).
        if getattr(byo, "route", "") == "K":
            facts = getattr(self, "_bring_compose_facts", None)
            from pathlib import Path as _P
            pane._route_k_compose = (
                _P(getattr(self, "_bring_swap_compose", "") or "").name or "your compose"
            )
            if facts is not None and getattr(facts, "port", "").isdigit():
                port = int(facts.port)
        pane.set_armed(
            byo,
            self._armed_overrides_defaults(byo),
            host_port=port,
        )

    @work(exclusive=True, group="gguf-emit-serve")
    async def run_gguf_emit_and_serve(self) -> None:
        """Phase 4 route-G: emit a GGUF-engine compose pointing at on-disk .gguf."""
        byo = self._last_byo
        if byo is None:
            return
        repo = getattr(byo, "repo", "")
        profile = getattr(byo, "profile_like", "") or getattr(byo, "sibling_slug", "")
        quant = getattr(byo, "quant_match", "") or ""
        pull = self._data.bring_pull_dir(repo)
        # Prefer a file matching the quant token; else any .gguf.
        weights_file = ""
        try:
            cands = sorted(pull.glob("**/*.gguf"))
            for p in cands:
                if quant and quant.lower() in p.name.lower() and "mmproj" not in p.name.lower():
                    weights_file = str(p)
                    break
            if not weights_file:
                for p in cands:
                    if "mmproj" not in p.name.lower():
                        weights_file = str(p)
                        break
        except Exception:
            weights_file = ""
        if not weights_file:
            self.notify(
                "No .gguf on disk yet — press \\[D] to download the selected quant.",
                title="② Serve", severity="warning", timeout=5,
            )
            return
        mmproj = ""
        mtp_draft = ""
        try:
            for p in pull.glob("**/*mmproj*.gguf"):
                mmproj = str(p)
                break
            # Brought-repo MTP draft (e.g. migtissera Tess: main + mtp-*.gguf).
            from pathlib import Path as _Path
            main_name = _Path(weights_file).name.lower()
            for p in pull.glob("**/*mtp*.gguf"):
                n = p.name.lower()
                if "mmproj" in n:
                    continue
                if n == main_name:
                    continue  # main weights already named *mtp*
                # Prefer files that look like a separate draft head.
                if n.startswith("mtp") or "-mtp-" in n or n.startswith("mtp-"):
                    mtp_draft = str(p)
                    break
                if "mtp" in n and quant and quant.lower() not in n:
                    mtp_draft = str(p)
                    break
            if not mtp_draft:
                for p in pull.glob("**/mtp-*.gguf"):
                    if "mmproj" not in p.name.lower():
                        mtp_draft = str(p)
                        break
        except Exception:
            pass
        served = repo.rsplit("/", 1)[-1]
        # No external drafter? The main gguf may still carry an EMBEDDED MTP head
        # (nextn) — activate it with --spec-type and no draft model.  (bartowski /
        # unsloth builds embed it; migtissera ships an external mtp-*.gguf instead.)
        embedded_mtp = bool(weights_file) and not mtp_draft and \
            self._data.gguf_has_embedded_mtp(weights_file)
        res = self._data.emit_gguf_compose(
            profile,
            weights_file,
            served_name=served,
            mmproj_host_file=mmproj,
            mtp_draft_host_file=mtp_draft,
            embedded_mtp=embedded_mtp,
        )
        if res.get("error") or not res.get("compose_path"):
            self.notify(
                f"GGUF compose emit failed: {res.get('error') or 'no path'}",
                title="② Serve", severity="warning", timeout=6,
            )
            return
        self._bring_swap_compose = res["compose_path"]
        try:
            self.query_one("#lane-serve-pane", LaneServePane).set_status(
                f"[green]✓ GGUF compose[/green] for [cyan]{quant or served}[/cyan] — "
                f"serving via [green]{profile}[/green] recipe"
            )
        except Exception:
            pass
        self._serve_generated_compose(res["compose_path"])

    def _refresh_gate_target_banner(self) -> None:
        """Phase 2 — ③ Gate target line from live estate / BYO context."""
        try:
            pane = self.query_one("#validate-run-pane", ValidateRunPane)
        except Exception:
            return
        model = (self._target_model or "").strip()
        url = (self._target_url or "").strip()
        slug = (self._target_slug or "").strip()
        byo = self._last_byo
        brought = ""
        if byo is not None and not getattr(byo, "error", ""):
            brought = (getattr(byo, "repo", "") or "").rsplit("/", 1)[-1]
        if url or model:
            # `brought` is truthy after ANY fit-check, so this used to claim
            # "from ② Serve" while a completely unrelated catalog slug was the
            # thing serving — mis-attributing the target's provenance on the one
            # screen whose job is to say what is about to be validated. Claim ②
            # only when the serving model actually IS the brought one.
            from_serve = bool(
                brought and self._identity_matches(self._norm_identity(brought), model or url)
            )
            src = "from ② Serve" if from_serve else "Catalog"
            row = self._target_row()
            if row is not None and row.is_pod:
                src = f"pod {row.name}"
            who = model or slug or brought or "serving"
            # #1939: name the container and cards too — with several models up
            # that is what tells them apart, and what the scripts are handed.
            where = ""
            if self._target_container:
                cards = f" · GPU {row.cards_label}" if (row is not None and row.cards) else ""
                where = f" · {self._target_container}{cards}"
            pane.set_target_banner(
                f"Target: [cyan]{who}[/cyan]  @  [green]{url or '—'}[/green]  "
                f"[dim]· {src}{where}[/dim]"
            )
        elif self._several_up():
            pane.set_target_banner(
                "[yellow]Target: none — several models are up.[/yellow] [dim]Orchestration → "
                "⏎ a model → t makes it the target.[/dim]"
            )
        else:
            pane.set_target_banner(
                "[dim]Target: (no serving model yet — finish ② Serve or start a "
                "catalog slug)[/dim]"
            )

    @staticmethod
    def _norm_identity(value: str) -> str:
        """Lowercase alphanumeric core of a model name, for loose matching.

        Served names, HF repo tails and rebench tags spell the same model
        differently (`Qwen3.8-Flash-Next` / `qwen3.8-flash-next` /
        `qwen38_flash_next-20260903`), so compare on the alphanumeric core."""
        return "".join(ch for ch in str(value or "").lower() if ch.isalnum())

    def _brought_identity(self) -> str:
        """Normalised identity of the model ① Bring is holding, or ""."""
        byo = self._last_byo
        if byo is None:
            return ""
        repo = getattr(byo, "repo", "") or ""
        tail = repo.rsplit("/", 1)[-1] if repo else ""
        if not tail:
            # Route-K brought a compose, not a repo — its served name is the
            # only identity it has.
            facts = getattr(self, "_bring_compose_facts", None)
            tail = getattr(facts, "served_name", "") if facts is not None else ""
        return self._norm_identity(tail)

    def _identity_matches(self, brought: str, candidate: str) -> bool:
        """Does `candidate` (a served name, URL or run tag) name the brought model?

        Substring either way: a run tag carries a date suffix, and a served name
        is often the repo tail with the quant dropped. Requires a non-trivial
        `brought` so a short or empty identity cannot match everything."""
        if not brought or len(brought) < 4:
            return False
        cand = self._norm_identity(candidate)
        if not cand:
            return False
        return brought in cand or cand in brought

    def _refresh_promote_prereqs(self) -> None:
        """Phase 2 — ⑤ prerequisites checklist from live funnel state."""
        try:
            pane = self.query_one("#lane-promote-pane", LanePromotePane)
        except Exception:
            return
        byo = self._last_byo
        fit_ok = bool(byo is not None and not getattr(byo, "error", ""))
        weights_ok = False
        if fit_ok:
            try:
                weights_ok = self._data.bring_weights_present(
                    getattr(byo, "repo", "") or ""
                )
            except Exception:
                weights_ok = False
        # ⚠️ These three used to be RIG-GLOBAL: served_ok was true if ANYTHING was
        # serving, measured_ok if ANY rebench tag existed on the rig, gated_ok if
        # ANY step had passed this session against ANY target. On a rig with
        # history ⑤ therefore opened showing ✓ served / ✓ measured / ✓ gated for a
        # model that had earned none of them — and that display is what the user
        # promotes on. They are now scoped to the BROUGHT model, and when identity
        # cannot be established they read ○ rather than ✓: under-claiming is
        # recoverable, a false ✓ is not.
        brought = self._brought_identity()
        served_ok = bool(
            brought
            and self._identity_matches(brought, self._target_model or self._target_url)
        )
        gated_ok = False
        try:
            run = self.query_one("#validate-run-pane", ValidateRunPane)
            # Same scoping: a ladder step gates whatever is SERVING, so a pass
            # only speaks for the brought model when that is what is served.
            gated_ok = served_ok and any(
                st in ("passed", "warn")
                for st in (getattr(run, "_outcomes", {}) or {}).values()
            )
        except Exception:
            pass
        measured_ok = False
        try:
            ev = self.query_one("#validate-evidence-pane", ValidateEvidencePane)
            measured_ok = bool(brought) and any(
                self._identity_matches(brought, getattr(t, "tag", ""))
                for t in (getattr(ev, "_tags", None) or [])
            )
        except Exception:
            pass
        pane.set_prereqs(
            fit=fit_ok,
            weights=weights_ok,
            served=served_ok,
            gated=gated_ok,
            measured=measured_ok,
            byo=byo,
        )

    def _serve_generated_compose(self, compose_path: str) -> None:
        """Stage the serve of a GENERATED compose through the reconcile gate.

        The serve_generated plan claims the GPU (``requires_reconcile=True``), so
        it routes through the SAME ConfirmActionScreen → run_reconcile_for_modal →
        dispatch_action gate as every serve — the dual-writer lease holds."""
        # MUST-FIX 1(b): a generated/BYO serve has NO registry slug.  Clear any
        # entry staged by a PRIOR catalog serve so that stale slug can NEVER drive
        # a false "✓ serving <that model>" via _serve_slug_for / failure capture.
        self._staged_entry = None
        # ② Serve override editor — collect the field values (empty when the editor
        # is hidden / non-Route-C).  They ride on plan.env → the compose's ${VAR}.
        overrides = {}
        try:
            overrides = self.query_one("#lane-serve-pane", LaneServePane).collect_overrides()
        except Exception:
            overrides = {}
        plan = self._data.serve_generated(compose_path, overrides or None)
        self.push_screen(ConfirmActionScreen(plan))

    # ── Phase 5 · Hook 2: Promote the BYO model to the catalog (design §3.5b) ──────────

    def action_promote_catalog(self) -> None:
        """[P] in the Bring & Validate lane (⑤ Promote): compute + preview the
        catalog-promotion scaffold (R3b-1 relocated it out of Run · Catalog).

        Design §3.5b — a SCAFFOLD + GATE, not a YAML IDE.  Computes a ModelProfile
        YAML skeleton + a registry entry from the last BYO fit-check arch facts
        (deriver facts auto-filled) + any measured Evidence numbers, and
        previews them.  C4-rev: the write targets the LOCAL layer by default;
        core is the screen's distinctly-labeled maintainer action.  The gated
        write plan routes through the confirm gate — never auto-fired."""
        if self._active_mode != 1:
            return
        if self._last_byo is None:
            self.notify(
                "No model to promote — run a ① Bring fit-check first.",
                title="Promote",
                severity="warning",
                timeout=4,
            )
            return
        meas = self._measurement_for_promote()
        # #1156: the scaffold's spec.compose.content was NEVER filled — the app
        # called promote_scaffold() without compose_text, data.py defaulted it to
        # "", and promote.py refuses an empty content (exit 3). Every "Write LOCAL
        # layer" from this screen was refused, and the refusal only reached the
        # RunLog, so it read as a success. Pass the compose ②③④ actually served.
        compose_text, _compose_src = self._promote_compose_text()
        scaffold = self._data.promote_scaffold(
            byo=self._last_byo, measurement=meas, compose_text=compose_text,
        )
        # #1153: for Route-K the compose ALREADY declares the port that will be
        # served. The scaffold's deterministic 202xx value would register a
        # different port than the thing actually running — a mismatch the user
        # would only find at launch. The served file wins.
        facts = getattr(self, "_bring_compose_facts", None)
        if (
            getattr(self._last_byo, "route", "") == "K"
            and facts is not None
            and getattr(facts, "port", "")
            and scaffold.computed
        ):
            try:
                kw = (scaffold.spec.setdefault("registry_entry", {})
                      .setdefault("kwargs", {}))
                kw["default_port"] = int(facts.port)
            except (ValueError, AttributeError):
                pass
        if not scaffold.computed:
            self.notify(
                f"Cannot scaffold: {scaffold.error or 'incomplete BYO facts'}",
                title="Promote",
                severity="warning",
                timeout=5,
            )
            return
        # Preview only — the gated write routes through the same confirm gate
        # (mock-only), never auto-fires.
        self.push_screen(
            PromoteScaffoldScreen(
                scaffold,
                on_stage_write=lambda layer, spec: self._stage_promote_write(
                    scaffold, layer, spec
                ),
                on_export_pr=lambda spec: self.push_screen(
                    ConfirmActionScreen(
                        self._data.export_pr_plan(spec),
                        on_confirm=lambda p: self.run_export_pr_launch(p),
                    )
                ),
            )
        )

    def _has_local_entries(self) -> bool:
        """Is there anything in the local layer to manage?

        Drives whether [ctrl+l] is advertised in the footer. A user who has
        registered a model looks for the remove action ON THE ROW and does not
        find it — the affordance existed but only behind a hidden key, which is
        barely shipping it. Showing the binding exactly when it does something is
        the cheap half of that fix."""
        try:
            from scripts.lib.profiles.compose_registry import local_entries

            return bool(local_entries())
        except Exception:
            return False

    def action_local_layer(self) -> None:
        """[L] — list the LOCAL layer and act on it (#1153)."""
        try:
            from scripts.lib.profiles.compose_registry import local_entries

            entries = local_entries()
        except Exception:
            entries = []
        self.push_screen(
            LocalLayerScreen(entries, on_amend=self._stage_local_amend)
        )

    def _stage_local_amend(self, kind: str, slug: str, kw: dict) -> None:
        """Route a local-layer amendment through the SAME confirm gate as every
        other repo write. The screen only expresses intent; nothing mutates until
        the user confirms, and the executor (catalog.sh) re-asserts every refusal
        independently — a curated slug is unreachable from here regardless."""
        try:
            plan = self._data.local_amend_plan(kind, slug, **(kw or {}))
        except ValueError as exc:
            self.notify(str(exc), title="Local layer", severity="warning", timeout=5)
            return
        self.push_screen(ConfirmActionScreen(plan))

    def _stage_promote_write(self, scaffold, layer: str, spec: dict) -> None:
        """Gate the ⑤ write on having a compose to register (#1156).

        The PREVIEW is allowed without one — ⑤ is advertised as a preview and [P]
        must still open after a bare fit-check. The WRITE is not: promote.py
        refuses an empty ``spec.compose.content`` (exit 3), and that refusal used
        to reach only the RunLog, so a doomed write reported as "dispatched".
        Say it here, where the user is looking."""
        if not ((spec.get("compose") or {}).get("content") or "").strip():
            self.notify(
                "Nothing to register: ⑤ writes the compose that was actually "
                "served — serve the model at ② first, then promote.",
                title="⑤ Promote",
                severity="warning",
                timeout=7,
            )
            return
        self.push_screen(
            ConfirmActionScreen(
                self._data.promote_write_plan(scaffold, layer=layer, spec=spec)
            )
        )

    def _promote_compose_text(self) -> tuple[str, str]:
        """The compose ⑤ should register — the one ②③④ actually served (#1156).

        Returns (text, source-path). ("", "") when nothing has been served, which
        the caller turns into a visible refusal rather than a doomed write plan.

        NOTE: only the CONTENT travels. `sibling_compose_path` is deliberately NOT
        passed — it overrides the DESTINATION path, and promote.py requires a local
        write to land under scripts/lib/profiles-local/composes/ (it refuses
        anything outside the layer)."""
        from pathlib import Path as _Path   # module-scope Path is not imported here

        path = getattr(self, "_bring_swap_compose", "") or ""
        if not path:
            return "", ""
        try:
            return _Path(path).read_text(encoding="utf-8"), path
        except OSError:
            return "", path

    def _measurement_for_promote(self) -> Optional[Measurement]:
        """Best-effort Evidence measurement for the Promote scaffold: the matched
        catalog entry's measurement (e.g. when a Route-C sibling already serves),
        else None.  Pure local lookup — no I/O."""
        sib = getattr(self._last_byo, "sibling_slug", "") if self._last_byo else ""
        if not sib:
            return None
        try:
            pane = self.query_one("#catalog-pane", CatalogPane)
        except Exception:
            return None
        for e in getattr(pane, "_entries", []) or []:
            if e.slug == sib:
                return e.measurement
        return None

    @work(group="export-pr", exclusive=True)
    async def run_export_pr_launch(self, plan: Any) -> None:
        """Run the CONFIRMED ``export_pr.py`` bundle export via the write-runner
        seam (mocked in tests — conftest blocks the real spawn), streaming into
        the Run LivePane; on completion push the copyable bundle-location
        modal.  Claims no GPU."""
        live = self._run_output_pane()
        if live is not None:
            live.clear_log()
            live.append_line(
                "[green]▶ exporting[/green] core PR bundle "
                "(scripts/lib/profiles/export_pr.py · streams below)"
            )
        captured: list[str] = []

        def _on_line(text: str) -> None:
            captured.append(text)
            if live is not None:
                live.append_line(text)

        state = await self._data.run_export_pr(plan, on_line=_on_line)
        # The mock write runner returns a bare dict (no .done event); a real
        # run resolves when its detached reader finishes.  Await when present.
        done = getattr(state, "done", None)
        if done is not None:
            await done.wait()
        out_dir = self._export_out_dir(plan, captured)
        self.notify(
            f"PR bundle written under {out_dir}",
            title="Export PR",
            severity="information",
            timeout=5,
        )
        self.push_screen(ExportPrBundleScreen(out_dir, lines=captured))

    @staticmethod
    def _export_out_dir(plan: Any, captured: list[str]) -> str:
        """The exported bundle root: the script's EXPORT_OK line when it ran,
        else the plan's --out value, else the /tmp default."""
        for ln in reversed(captured):
            if "EXPORT_OK" in ln:
                bits = ln.split("EXPORT_OK", 1)
                if len(bits) == 2 and bits[1].strip():
                    return bits[1].strip()
        cmd = getattr(plan, "cmd", None) or []
        joined = [str(c) for c in cmd]
        if "--out" in joined:
            i = joined.index("--out")
            if i + 1 < len(joined):
                return joined[i + 1]
        return "/tmp"

    # ── Phase 5 · Hook 3: Optimize for my card (kv-calc brain, P4) ──────────────────────

    def action_optimize_card(self) -> None:
        """[O] in Run: open the per-card optimizer (the kv-calc brain).

        Available from Run · Catalog (selected slug); falls back to the last
        staged serve slug if no catalog row is selected.  The selected/staged
        CatalogEntry rides along so the brain can decompose the registry
        kvcalc_key + check engine/hardware KV legality."""
        if self._active_mode != 0:
            return
        entry = self._selected_catalog_entry() or self._staged_entry
        slug = entry.slug if entry else ""
        self.push_screen(OptimizeScreen(slug, entry=entry))

    @work(group="optimize")
    async def run_optimize_for_modal(
        self, screen: OptimizeScreen, slug: str, entry: Optional[CatalogEntry] = None
    ) -> None:
        """Run the kv-calc brain via the data seam + push the verdict into the
        modal.  A kv-calc failure renders an honest error card; never
        fabricates output."""
        report = await self._data.optimize_for_card(slug=slug, entry=entry)
        try:
            screen.set_report(report)
        except Exception:
            pass

    # ── Sub-tab cycle actions ─────────────────────────────────────────────────────────

    def action_prev_subtab(self) -> None:
        """[ — cycle to the previous sub-tab in the active mode."""
        self._cycle_subtab(-1)

    def action_next_subtab(self) -> None:
        """] — cycle to the next sub-tab in the active mode."""
        self._cycle_subtab(1)

    def _cycle_subtab(self, direction: int) -> None:
        """Cycle the TabbedContent for the current mode by direction (+1 / -1)."""
        tab_widget_ids = {
            0: "#operate-tabs",   # merged Run & Operate (4 tabs)
            1: "#validate-tabs",  # Bring & Validate lane (①→⑤)
        }
        tc_id = tab_widget_ids.get(self._active_mode, "")
        if not tc_id:
            return
        try:
            tc = self.query_one(tc_id, TabbedContent)
            # MUST-FIX 2 — DIRECT panes only, so the cycle visits the 4 real Operate
            # tabs (catalog→orchestration→containers→doctor) / 5 lane stages and never
            # the nested Containers drill (drill-tab-logs/stats/config) sub-tabs.
            panes = self._direct_pane_ids(tc)
            if not panes:
                return
            current = tc.active
            try:
                idx = panes.index(current)
            except ValueError:
                idx = 0
            new_idx = (idx + direction) % len(panes)
            tc.active = panes[new_idx]
        except Exception:
            pass

    def _focus_tab_primary(self, widget_id: str, origin_screen: object = None) -> None:
        """Deferred body of the tab-activation focus move (see FIX B below).

        Runs one render cycle AFTER ``on_tabbed_content_tab_activated`` decided to
        move focus into the newly active tab's primary widget, so it MUST re-check
        the decision against live state rather than trust the one taken at event
        time.

        FIX B (deferred half) — the "don't yank focus off the TAB BAR" guard is
        evaluated twice: once in the handler (cheap, skips scheduling) and again
        HERE.  Evaluating it only at event time was a real ordering bug: between
        the ``TabActivated`` and this callback, focus can legitimately land on the
        tab bar — the outgoing pane's focused widget is hidden and Textual
        re-homes focus, the user Tab/Shift+Tabs (or clicks) onto the bar while the
        UI is busy, or a caller calls ``.focus()`` (itself deferred via
        ``call_later``, so it can drain either side of this callback).  Whenever
        that happened, this callback overrode it and dragged the user back down
        into the list.  Re-checking here is what makes "the tab bar keeps focus"
        an invariant instead of a race — and it is why the keyboard-economy tests
        (one Tab from the tab bar reaches the primary list) are deterministic
        rather than order-dependent.

        Query WITHOUT a type constraint.  This used to be
        ``query_one(widget_id, DataTable)``, which raised for any non-DataTable
        target and was swallowed by the ``except`` — so the Doctor entry
        (#doctor-scroll, a focusable ScrollableContainer: the scroll box IS the
        content there) silently focused nothing and left ↓/PgDn dead on a page
        that overflows at 46 rows.

        #3/NH1: the Containers tab is CALM on entry — focus the table but do NOT
        auto-load the highlighted row's drill detail.  No arming is needed here:
        the row-0 echo from the entry populate fired while Orchestration was
        active (guarded out of the highlight handler), and focusing the table does
        not re-fire a reaching RowHighlighted.  The flag is managed entirely by
        the populate path ([r]-refresh) + the highlight handler.
        """
        # FIX B (screen half) — bail if a screen was pushed after we were scheduled.
        # ``self.set_focus`` acts on the ACTIVE screen, and ``self.query_one`` will
        # happily find a widget on the screen underneath a modal.  Between the
        # ``TabActivated`` and this callback a modal can be pushed (``?`` help, the
        # first-run screen), and without this guard we reach past it, steal focus
        # from the modal, and its own bindings (``escape`` to dismiss, ``q``
        # suppression) stop receiving keys — the modal is left on screen with no way
        # out.  The focus guard below cannot catch this: focus is legitimately NOT a
        # ``Tabs`` at that moment, it is the modal's own widget.
        if origin_screen is not None and self.screen is not origin_screen:
            return
        if isinstance(self.focused, Tabs):
            return
        try:
            # ``self.set_focus`` (App -> Screen.set_focus), NOT ``widget.focus()``.
            # ``Widget.focus()`` does not focus: it queues ``set_focus`` on the APP
            # message queue via ``call_later``.  That second deferral re-opens the
            # very window the guard above closes — this callback is drained off the
            # SCREEN's post-refresh callback list, so it can run while a
            # ``.focus()`` queued earlier by a caller is still sitting unapplied on
            # the app queue: the guard reads the stale focus, misses the tab bar,
            # and our own queued focus then lands BEHIND the caller's and wins.
            # Setting focus synchronously makes the check and its effect one
            # indivisible step.  Same acceptance rule either way (Screen.set_focus
            # honours ``widget.focusable``), and we are already one render cycle
            # late, so the pane is displayed and the target is focusable.
            # Query from the ACTIVE SCREEN, not the app.  ``App.query_one`` searches
            # the whole DOM and will find the tab's widget on the screen underneath a
            # modal; ``Screen.query_one`` cannot, so a modal that does not contain
            # ``widget_id`` raises NoMatches and we correctly do nothing.  This is the
            # case the screen-identity guard above cannot catch: the first-run screen
            # is pushed BEFORE the tab activation is scheduled, so origin and active
            # screen are the same object and only the query scope distinguishes them.
            self.set_focus(self.screen.query_one(widget_id))
        except Exception:
            pass

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Refresh footer bindings whenever a sub-tab changes so context keys
        show/hide correctly (e.g. [/] appears only on Run·Catalog).  Also move
        focus to the new tab's primary widget.

        Focus is deferred via call_after_refresh because the new TabPane's content
        is not yet visible at the point the event fires, so an immediate .focus()
        call is silently lost.  Deferring one render cycle ensures the widget is
        fully displayed before we ask for focus.

        Note: Textual prefixes the Tab widget's id with `--content-tab-` when the
        TabbedContent creates the tab bar (e.g. the TabPane id `tab-run` becomes
        `--content-tab-tab-run` on the Tab object).  We strip that prefix so the
        focus map can use the clean TabPane IDs.

        We only apply focus for the TabbedContent that belongs to the *active* mode
        panel.  Events from mode panels that are currently hidden (display:none) are
        ignored so startup/background activations don't steal focus."""
        self._sync_footer_labels()
        self.refresh_bindings()
        # Nested Operate·Containers drill-tabs (Logs/Top/Config): load the newly
        # active tab's content for the selected container, then stop — these are
        # NOT mode-level tabs and must not run the mode focus logic below.
        try:
            if event.tabbed_content.id == "drill-tabs":
                self._load_active_drill_tab()
                return
        except Exception:
            pass
        raw_tab_id = event.tab.id if event.tab else ""
        # Strip the Textual internal prefix if present.
        _PREFIX = "--content-tab-"
        tab_id = raw_tab_id[len(_PREFIX):] if raw_tab_id.startswith(_PREFIX) else raw_tab_id
        if tab_id != "tab-containers":
            # Leaving the Containers tab — disarm the log-follow (no background
            # polling).  No-op when the follow is already off (e.g. mode-1 tabs).
            self._log_follow_disarm()
        # N9 — entering ② Serve re-arms it from the cached ① Bring fit-check so the
        # resolved target is shown WITHOUT re-entering ① Bring (the pipeline flows).
        if tab_id == "tab-serve":
            try:
                self._arm_serve_pane(self._last_byo)
            except Exception:
                pass
        if tab_id == "tab-run":
            try:
                self._refresh_gate_target_banner()
            except Exception:
                pass
        if tab_id == "tab-promote":
            try:
                self._refresh_promote_prereqs()
            except Exception:
                pass
        # Only respond to tabs that belong to the current mode's active panel.
        # 2-mode merge: mode 0 is the MERGED Run & Operate (the 4 tabs); mode 1 is
        # the Bring & Validate lane stages ①→⑤.
        _mode_tabs: dict[int, set[str]] = {
            0: {"tab-catalog", "tab-orchestration", "tab-containers", "tab-doctor"},
            1: {"tab-bring", "tab-serve", "tab-run", "tab-evidence", "tab-promote"},
        }
        allowed_tabs = _mode_tabs.get(self._active_mode, set())
        if tab_id not in allowed_tabs:
            return
        # NOTE: the lane's ① Bring / ② Serve / ⑤ Promote stages + the merged mode's
        # Doctor tab are NOT in _TAB_PRIMARY_LIST on purpose — ① Bring's only
        # focusable widget is an Input (which would swallow the global digit (1/2) +
        # bracket ([ ]) keys), and Doctor is read-only.  Leaving focus on the tab bar
        # there keeps those keys routed to the app; the user Tab/clicks into the
        # input.  The map is the shared module constant so the tab-activation focus
        # logic + the arrow-key descend/ascend actions can never drift.
        _focus_map = _TAB_PRIMARY_LIST
        # FIX B — don't yank focus DOWN into the list when the user is browsing
        # the TAB BAR.  When focus is on the tab bar (a Tabs/ContentTabs widget —
        # that is what holds focus while arrow/[ ] cycle tabs; the individual Tab
        # children are not focusable), switching tabs must leave focus ON the tab
        # bar so the user can step Catalog→Orchestration→Containers→Doctor freely.
        # Only when focus is NOT on the tab bar (e.g. on a list, where [/] cycles
        # sub-tabs) do we move focus to the newly active tab's primary list — so
        # the list-operators keep operating lists.
        #
        # BUG 3 — the "don't yank focus while browsing the tab bar" guard applies
        # in BOTH modes now (was scoped to mode 0).  In the mode 1 producer lane,
        # activating ③ Gate / ④ Measure via the tab bar used to auto-focus their
        # list — the exact yank the user wants gone, now in the lane.  With the
        # mode-0 scope dropped, browsing the lane tab bar keeps focus on the tab
        # bar (consistent with Run & Operate).  A [/] cycle FROM a LIST (focus is
        # the DataTable, NOT a Tabs) still falls through and moves to the next
        # list — the table-less lane stages (① Bring / ② Serve / ⑤ Promote) aren't
        # in _focus_map, so a cycle landing there is a no-op below (focus stays
        # wherever it was), and a cycle landing on ③ Gate / ④ Measure focuses
        # their table as before.
        if isinstance(self.focused, Tabs):
            return
        widget_id = _focus_map.get(tab_id, "") or _TAB_FOCUS_FALLBACK.get(tab_id, "")
        if widget_id:
            self.call_after_refresh(self._focus_tab_primary, widget_id, self.screen)
            return

        # No primary list for this tab — the table-less lane stages (① Bring /
        # ② Serve / ⑤ Promote) and mode-0 Doctor.  The comment above says focus
        # should simply STAY on the tab bar here, and that is right whenever the
        # focused widget survives the switch.  It does NOT when the OUTGOING tab
        # owned it: a user typing in ① Bring's repo field who presses [s] to
        # advance to ② Serve has their focused Input hidden, `app.focused` goes
        # None, and the next Tab lands on the ModeSwitcher at the very top of the
        # DOM instead of anywhere in the stage they just opened.  Re-home to the
        # lane tab bar — the same target `_focus_mode_primary` uses for mode 1,
        # and a ContentTabs rather than an Input so 1/2 and [ ] keep routing.
        #
        # Guarded on `focused is None` so this can only ever FILL a hole; it must
        # never yank focus off a widget that is still live.
        def _rehome_focus() -> None:
            if self.focused is not None:
                return
            try:
                bar = self._active_tab_bar()
                if bar is not None:
                    bar.focus()
            except Exception:
                pass

        self.call_after_refresh(_rehome_focus)

    # ── Widget event handlers ─────────────────────────────────────────────────────────

    def on_select_changed(self, event: "Select.Changed") -> None:
        """NICE-TO-HAVE 2 — flag a GENUINE user pick of a profile template so the
        estate-poll rig-default reapply never clobbers it.

        Programmatic default-apply (``_set_select_options`` setting ``.value``)
        also fires ``Select.Changed``; we treat a change as user-driven ONLY when
        the new value differs from the last default we applied — so seeding the
        dropdown with the rig default doesn't count as a touch."""
        try:
            sel_id = event.select.id
        except Exception:
            return
        # ② Serve override editor — the "✎ custom…" sentinel reveals + focuses the
        # companion free-text Input (any value the engine dropdown doesn't list,
        # e.g. turboquant_4bit_nc); any real pick hides it again.
        if sel_id in ("ov-ctx", "ov-kv", "ov-util"):
            try:
                inp = self.query_one(f"#{sel_id}-custom", Input)
                if event.value == _OV_CUSTOM:
                    inp.remove_class("ov-custom-hidden")
                    inp.focus()
                else:
                    inp.add_class("ov-custom-hidden")
            except Exception:
                pass
            return
        if sel_id == "catalog-model-select":
            val = event.value
            try:
                self.query_one("#catalog-pane", CatalogPane).set_model_filter(
                    "" if val in (Select.BLANK, _ALL_MODELS_VALUE) else str(val)
                )
            except Exception:
                pass
            return
        if sel_id == "lane-bring-gguf-select":
            # §2b-2 — the GGUF quant pick: only NOW do the matching slugs
            # appear, topology-floored by THIS variant's size (§2b size rule:
            # hide topologies whose VRAM can't hold the weights; never hide
            # larger ones — small-quant-on-many-GPUs is legitimate).
            val = event.value
            if val is None or val is Select.BLANK:
                return
            self._funnel_gguf_pick = str(val)
            inv = self._last_inventory
            size = None
            if inv is not None:
                for v in inv.gguf_variants:
                    if v.quant == self._funnel_gguf_pick:
                        size = v.size_gb or None
                        break
            self._reveal_funnel_slugs("gguf", size)
            return
        if sel_id != "lane-bring-profile-input":
            return
        new_val = event.value
        # FIX 2 (escape hatch) — the "✎ custom slug…" sentinel reveals + focuses the
        # companion free-text Input so any non-curated registry slug is reachable.
        # Selecting a curated slug again hides it.  (Done BEFORE the default-applied
        # guard so the toggle works on the very first user pick.)
        custom_id = "#lane-bring-profile-custom"
        try:
            custom = self.query_one(custom_id, Input)
            if new_val == PROFILE_CUSTOM_SENTINEL:
                custom.remove_class("profile-custom-hidden")
                custom.focus()
            else:
                custom.add_class("profile-custom-hidden")
        except Exception:
            pass
        # Before the registry-derived default has been applied, any Changed is the
        # initial-mount/placeholder seeding — not a user pick.
        #
        # This guard used to sit BELOW the detail-card update, so seeding the
        # (hidden) Select painted a full catalog slug card — "vllm/dual · ✅
        # production · ctx 262K · port 8010" — onto a blank ① Bring page before
        # the user had typed anything, implying a selection they never made.
        if not getattr(self, "_profile_default_applied", False):
            return
        # Dogfood r2 — the detail card follows the selection (a custom-slug
        # sentinel has no catalog row → hide).
        try:
            pane = self.query_one("#lane-bring-pane", LaneBringPane)
            if new_val == PROFILE_CUSTOM_SENTINEL or new_val in (None, Select.BLANK):
                pane.show_slug_details("")
            else:
                pane.show_slug_details(self._funnel_slug_details(str(new_val)))
        except Exception:
            pass
        # Blank / no-selection sentinel isn't a meaningful pick.
        if new_val is None or new_val is Select.BLANK:
            return
        if new_val != getattr(self, "_last_applied_profile_default", None):
            self._profile_user_touched = True

    def on_catalog_table_highlight_clicked(self, event) -> None:
        """Click (or double-click) on an ALREADY-highlighted catalog row →
        model-info popup — the mouse twin of [i].  CatalogTable intercepts the
        stock RowSelected-on-highlight-click (which used to fire the serve
        confirm — a mis-click trap) and posts HighlightClicked instead."""
        event.stop()
        if self._active_mode != 0 or self._current_subtab() != "tab-catalog":
            return
        self.action_model_info()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """DataTable emits RowSelected when the user presses Enter (select_cursor).
        Route it to the app's primary action so focusing a DataTable doesn't break
        the ⏎ → primary_action contract that the tests (and help text) document.
        Orchestration's models table (#1939) opens the model's card instead."""
        event.stop()
        if getattr(event.data_table, "id", "") == "models-table":
            self._open_model_card()
            return
        self.action_primary_action()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Select → inline preview, consistently across the tables (#9/#11/N8).

        Each preview is a pure LOCAL read (CatalogEntry / Scene / EvidenceTag /
        ladder-step blurb) rendered into a compact strip under its table — the
        same lazydocker-style highlight pattern Operate·Containers·Config uses.
        No I/O is done here (no subprocess per keystroke).  The container drill
        (Logs / Top) below is the ONE exception that does a debounced docker read;
        it stays gated to ``containers-table``."""
        try:
            tid = event.data_table.id
        except Exception:
            return

        # #9/A8 — Run · Catalog preview (consumer surface, READ).
        if tid == "catalog-table":
            try:
                pane = self.query_one("#catalog-pane", CatalogPane)
                pane.render_preview(pane.selected_entry())
            except Exception:
                pass
            return

        # #11 — Operate · Orchestration scene preview (READ).
        if tid == "scene-table":
            try:
                pane = self.query_one("#operate-orch-pane", OperateOrchPane)
                pane.render_scene_preview(pane.selected_scene())
            except Exception:
                pass
            return

        # N8 — Validate · ④ Measure evidence-tag preview (READ).
        if tid == "evidence-table":
            try:
                pane = self.query_one("#validate-evidence-pane", ValidateEvidencePane)
                pane.render_preview(pane.selected_tag())
            except Exception:
                pass
            return

        # N8 — Validate · ③ Gate validation-step preview (READ).
        if tid == "run-ladder-table":
            try:
                pane = self.query_one("#validate-run-pane", ValidateRunPane)
                pane.render_step_preview(pane.selected_kind())
            except Exception:
                pass
            return

        if tid != "containers-table":
            return
        if self._active_mode != 0 or self._active_operate_tab() != "tab-containers":
            return
        # #3/NH1: consult the load-bearing flag.  When an [r]-refresh repopulates
        # WHILE on this tab, the populate path re-arms the flag to False; the
        # immediately-following PROGRAMMATIC row-0 echo reaches here, is consumed
        # (flag→True) and is NOT auto-loaded — this kills the [r]-re-jump footgun
        # (spawning docker logs/top on row 0 off the user's prior selection).  A
        # genuine user arrow-move arrives with the flag already True → it loads,
        # and re-affirms the flag so further moves keep loading.
        if not self._containers_user_navigated:
            self._containers_user_navigated = True
            return
        # FIX 1 (clamp echo) — a CLAMP-to-different populate fires TWO programmatic
        # echoes: the t.clear() row-0 reset (swallowed by the gate above) AND the
        # follow-up move_cursor onto a container the user never selected.  The
        # latter arrives here with the navigated flag already True, so it would
        # auto-load a docker drill for that unselected container — re-introducing
        # the [r]-re-jump footgun on every periodic tick.  Swallow it via the
        # one-shot armed by load_estate; a later GENUINE user move clears nothing
        # (the flag stays True) and loads normally.
        if self._containers_suppress_clamp_echo:
            self._containers_suppress_clamp_echo = False
            return
        self._refresh_container_config()
        timer = getattr(self, "_drill_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        self._drill_timer = self.set_timer(0.25, self._load_active_drill_tab)

    def _active_drill_tab(self) -> str:
        try:
            return self.query_one("#drill-tabs", TabbedContent).active
        except Exception:
            return ""

    def _refresh_container_config(self) -> None:
        """Render the selected container's config tab from the cached registry
        (a local read — safe to run on every highlight)."""
        con = self._selected_container()
        variant = None
        if con is not None and con.slug:
            variant = next((v for v in self._variants if getattr(v, "slug", "") == con.slug), None)
        try:
            self.query_one("#operate-containers-pane", OperateContainersPane).populate_config(con, variant)
        except Exception:
            pass

    def _load_active_drill_tab(self) -> None:
        """Load the live content for whichever drill tab is active + the selected
        container. Logs/Top are docker reads (workers); Config is local (already
        refreshed on highlight)."""
        con = self._selected_container()
        if con is None:
            return
        if self._is_stopped_service(con):
            # No live container — don't spawn a docker logs/top read for a
            # known-but-stopped service (#2).  BUG 1: but DO clear the Logs/Top
            # drill panes to an explicit stopped placeholder so the previously-
            # selected RUNNING container's logs/stats don't stay on screen,
            # mislabeled to this stopped row.  (Config is a local read and is
            # refreshed correctly on highlight — leave it.)
            self._clear_drill_for_stopped(con)
            return
        tab = self._active_drill_tab()
        if tab == "drill-tab-logs":
            self.stream_container_logs(con.name)
        elif tab == "drill-tab-stats":
            self.read_container_top(con.name)

    def _clear_drill_for_stopped(self, con: "ContainerInfo") -> None:
        """BUG 1 — reset the Logs (#drill-logs LivePane) + Top (#drill-stats)
        drill panes to an explicit "stopped · no live logs/stats" placeholder so
        the panes always reflect the SELECTED container, never a stale other one.

        Reuses the existing populate methods (the logs pane's clear+write and the
        Top Static's update) — no new widgets.  Config is untouched: it's a local
        read refreshed on highlight (_refresh_container_config) and CAN show a
        stopped service's registry/compose info."""
        # Cancel any in-flight logs/top read from a PREVIOUSLY-selected running
        # container first: its exclusive worker isn't re-triggered by a stopped
        # row, so without this its slow `docker logs`/`top` result would resolve
        # AFTER the placeholder and append the FOREIGN container's lines below it
        # — the exact "stopped row shows another container's logs" symptom, via a
        # race on a slow real read.
        for grp in ("container-logs", "container-top"):
            try:
                self.workers.cancel_group(self, grp)
            except Exception:
                pass
        placeholder = f"▸ {con.name} — stopped · no live logs/stats"
        try:
            live = self.query_one("#drill-logs", LivePane)
            live.clear_log()
            # buffer=False: a display-only note — [Y] on an idle/stopped drill
            # must fall through to the container name, not copy this line (F4).
            live.append_line(f"[dim]{placeholder}[/dim]", buffer=False)
        except Exception:
            pass
        try:
            self.query_one("#operate-containers-pane", OperateContainersPane).query_one(
                "#drill-stats", Static
            ).update(f"[dim]{placeholder}[/dim]")
        except Exception:
            pass

    def on_key(self, event) -> None:
        """App-level Esc: close an open filter (Run·Catalog) and refocus the
        table. Modal screens capture their own Esc (they have escape→dismiss
        bindings), so this only runs on the main screen — Esc otherwise no-ops
        and NEVER quits."""
        self._note_activity()
        if event.key != "escape":
            return
        if isinstance(self.screen, ModalScreen):
            return
        if self._close_open_filter():
            event.stop()
            event.prevent_default()

    def _close_open_filter(self) -> bool:
        if self._active_mode == 0:
            pane_id, cls = "#catalog-pane", CatalogPane
        else:
            return False
        try:
            return self.query_one(pane_id, cls).close_filter_if_open()
        except Exception:
            return False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "lane-bring-fit-btn":
            self._trigger_lane_bring()
        elif bid == "lane-bring-inspect-btn":
            self._trigger_lane_inspect()
        elif bid == "lane-bring-search-btn":
            self.action_search_hf()
        elif bid == "lane-bring-validate-compose-btn":
            self._validate_compose_in_field()
        elif bid == "lane-bring-continue-btn":
            self._bring_advance_to_serve()
        elif bid == "lane-serve-btn":
            self.action_serve_untested()
        elif bid == "lane-promote-btn":
            self.action_promote_catalog()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "catalog-filter":
            try:
                self.query_one("#catalog-pane", CatalogPane).set_filter(event.value)
                self.query_one("#catalog-pane", CatalogPane).query_one(
                    "#catalog-table", DataTable
                ).focus()
            except Exception:
                pass
        elif event.input.id == "lane-bring-url-input":
            # §2b-1 — ⏎ on the repo input runs stage-1 INSPECT (the funnel's
            # entry), not the fit-check (which needs a slug pick first).
            self._trigger_lane_inspect()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "catalog-filter":
            try:
                self.query_one("#catalog-pane", CatalogPane).set_filter(event.value)
            except Exception:
                pass
        elif event.input.id == "lane-bring-url-input":
            self._sync_bring_action_emphasis(event.value)

    def _sync_bring_action_emphasis(self, value: str = "") -> None:
        """Point at the action that fits what is in the field.

        The three ① actions used to differ in colour for a STATIC reason —
        "Inspect HF" carried variant="primary" and the others did not — so the
        emphasis said nothing about what you should do next, and read as "this
        is the button that works". Keep all three VISIBLE (a hidden action is one
        nobody learns exists) and move the emphasis instead:

            empty / a bare term  -> Search HF…      (you must find it first)
            provider/model       -> Inspect HF
            a *.yml path         -> Validate compose
        """
        v = (value or "").strip()
        if self._looks_like_path_shape(v):
            # SHAPE, not existence — the emphasis must track what you are typing,
            # not whether you have finished typing it.
            want = "lane-bring-validate-compose-btn"
        elif v and "/" in v.strip("/"):
            want = "lane-bring-inspect-btn"
        else:
            want = "lane-bring-search-btn"
        for bid in (
            "lane-bring-search-btn",
            "lane-bring-inspect-btn",
            "lane-bring-validate-compose-btn",
        ):
            try:
                self.query_one(f"#{bid}", Button).variant = (
                    "primary" if bid == want else "default"
                )
            except Exception:
                pass

    def _selected_profile_like(self, select_id: str) -> str:
        """#6 — the profile-like string from a profile-template Select.  Reads the
        Select's value (a registry-derived slug); falls back to "vllm/dual" if the
        widget is blank/unresolved.

        FIX 2 (escape hatch) — when the "✎ custom slug…" sentinel is selected, read
        the companion free-text Input instead so any non-curated registry slug is
        expressible (byo_check then validates it via the unknown-profile path).  A
        blank custom Input falls back to the default (never the sentinel marker)."""
        try:
            val = self.query_one(select_id, Select).value
        except Exception:
            return "vllm/dual"
        if val is None or val is Select.BLANK:
            return "vllm/dual"
        if val == PROFILE_CUSTOM_SENTINEL:
            custom_id = "#lane-bring-profile-custom"
            try:
                typed = self.query_one(custom_id, Input).value.strip()
            except Exception:
                typed = ""
            return typed or "vllm/dual"
        return str(val).strip() or "vllm/dual"
