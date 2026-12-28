"""Profile compatibility helpers for club-3090 v0.7.0.

Requires PyYAML. On Debian/Ubuntu this is usually available from
``python3-yaml``; otherwise install with ``pip install pyyaml``.
"""

from __future__ import annotations

import json
import difflib
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from enum import Enum
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError as exc:  # pragma: no cover - exercised only on missing dep
    raise RuntimeError("scripts.lib.profiles.compat requires PyYAML; install python3-yaml or pip install pyyaml") from exc

# C4-rev: the curated-catalog cross-ref VALIDATION loop below iterates
# COMPOSE_REGISTRY (CORE-ONLY — a local entry references a models.d profile and
# is validated when diagnosed, not here). Runtime slug consumers use
# compose_registry.get_registry() instead.
from .compose_registry import COMPOSE_REGISTRY, get_registry
# The engine `type` values the catalog knows; register_engine owns the list (and the
# aliases it folds into it) so there is one copy.
from .register_engine import ENGINE_TYPES, normalize_type as _normalize_engine_type


SUPPORTED_SCHEMA_VERSIONS = {1}
PROFILE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
CONSTRAINT_IDS = [f"C{i}" for i in range(1, 17)]
ESTATE_CONSTRAINT_IDS = [f"E{i}" for i in range(1, 5)]


class ProfileError(Exception):
    """Base class for profile loading/validation errors."""


class UnsupportedSchemaVersionError(ProfileError):
    """Raised when a profile schema_version is not supported."""


class CrossReferenceError(ProfileError):
    """Raised when a profile references a missing profile id."""


class UnknownProfileKeyError(ProfileError):
    """Raised when a profile YAML declares a key the profile schema does not
    know (the silent-typo class: `verify_glb` next to `verify_glob` would
    otherwise be dropped on the floor by the ``data.get(...)`` factories and
    nothing would ever say so)."""


class TopologyClass(str, Enum):
    SINGLE_CARD = "single_card"
    HOMOGENEOUS = "homogeneous"
    VRAM_MATCHED_COMPUTE_MISMATCHED = "vram_matched_compute_mismatched"
    VRAM_MISMATCHED = "vram_mismatched"
    HETEROGENEOUS_MIXED = "heterogeneous_mixed"


TOPOLOGY_ADVISORY = {
    TopologyClass.SINGLE_CARD: None,
    TopologyClass.HOMOGENEOUS: None,
    TopologyClass.VRAM_MATCHED_COMPUTE_MISMATCHED: (
        "Compute mismatch detected (VRAM matched). TP=N works fine but the faster card "
        "waits at every NCCL allreduce — effective throughput caps at slower card's speed "
        "(~30% of faster card idle at allreduce). Full per-card VRAM capacity preserved. "
        "Alternative: estate planner (--estate) to run different models per card at full speed."
    ),
    TopologyClass.VRAM_MISMATCHED: (
        "VRAM mismatch detected. TP=N would cap to smaller card's usable model size. "
        "Recommended paths: (a) llama.cpp `--tensor-split` for weighted layer split, "
        "(b) PP=N (manual flag flip — `--pipeline-parallel-size N` on a vllm/dual compose; "
        "no shipping PP compose), (c) estate planner (--estate) to run different models per card."
    ),
    TopologyClass.HETEROGENEOUS_MIXED: (
        "Heterogeneous hardware detected (multiple VRAM and compute tiers). Manual selection "
        "recommended. Consider the estate planner (--estate) to put different models on "
        "different card subsets, or run a single model on the largest matched subset."
    ),
}


def _logger() -> logging.Logger:
    logger = logging.getLogger("compat")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[compat] %(message)s"))
        logger.addHandler(handler)
    level = os.environ.get("CLUB3090_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    logger.propagate = False
    return logger


def _tuple(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def _dict(value: Any) -> dict:
    return dict(value or {})


def _number_or_none(value: Any) -> Optional[float]:
    return value if isinstance(value, (int, float)) else None


@dataclass(frozen=True)
class HardwareProfile:
    schema_version: int
    id: str
    display_name: str
    sm: float
    vram_gb: float
    arch: str
    mem_util_safe: float
    supported_kv_formats: tuple[str, ...]
    kv_format_default: dict[str, str]
    cudagraph: str
    driver_pin_recommended: dict[str, Any]
    nvlink_capable: bool
    # Device memory shared with the host CPU/OS (DGX Spark's LPDDR5X). Only such
    # a card makes the launcher lower the compose's memory fraction (#1516).
    unified_memory: bool = False
    power_cap_w_optimal: Optional[int] = None
    power_cap_w_prefill: Optional[int] = None
    power_cap_w_max: Optional[int] = None
    notes: Optional[str] = None


def classify_hardware_topology(hardware: list[HardwareProfile]) -> TopologyClass:
    """Classify selected GPUs for TP-vs-PP/estate advisory output."""
    if not hardware:
        raise ProfileError("classify_hardware_topology requires at least one HardwareProfile")
    if len(hardware) == 1:
        return TopologyClass.SINGLE_CARD

    vrams = sorted(hw.vram_gb for hw in hardware)
    sms = {hw.sm for hw in hardware}

    vram_clusters = 1
    for i in range(1, len(vrams)):
        if vrams[i] - vrams[i - 1] > 1.0:
            vram_clusters += 1

    if vram_clusters == 1 and len(sms) == 1:
        return TopologyClass.HOMOGENEOUS
    if vram_clusters == 1 and len(sms) > 1:
        return TopologyClass.VRAM_MATCHED_COMPUTE_MISMATCHED
    if vram_clusters > 1:
        return TopologyClass.VRAM_MISMATCHED
    return TopologyClass.HETEROGENEOUS_MIXED


@dataclass(frozen=True)
class ModelProfile:
    schema_version: int
    id: str
    display_name: str
    description: str
    family: str
    hidden_size: int
    num_hidden_layers: int
    num_attn_heads: int
    num_kv_heads: int
    max_ctx_supported: int
    attention_k_eq_v: bool
    weights: dict[str, dict[str, Any]]
    default_weight_variant: str
    compatible_drafters: tuple[str, ...]
    valid_tp: tuple[int, ...]
    requires_genesis: bool
    intermediate_size: Optional[int] = None
    num_gdn_layers: Optional[int] = None
    num_attn_layers: Optional[int] = None
    num_full_attn_layers: Optional[int] = None
    num_sliding_attn_layers: Optional[int] = None
    head_dim_attn: Optional[int] = None
    linear_num_v_heads: Optional[int] = None
    linear_num_k_heads: Optional[int] = None
    linear_v_head_dim: Optional[int] = None
    linear_k_head_dim: Optional[int] = None
    linear_conv_kernel_dim: Optional[int] = None
    head_dim_sliding: Optional[int] = None
    global_head_dim: Optional[int] = None
    sliding_window: Optional[int] = None
    # Asymmetric KV head counts for SWA-hybrid models where global layers
    # have a different KV head count than sliding layers (e.g. Gemma 4
    # 26B-A4B: 8 sliding, 2 global). Leave None for symmetric models.
    num_global_kv_heads: Optional[int] = None
    # MoE fields (None for dense models; set for MoE variants)
    num_experts: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    shared_expert_intermediate_size: Optional[int] = None
    active_params_b: Optional[float] = None
    # Optional architectural metadata
    mtp_num_hidden_layers: Optional[int] = None
    attn_output_gate: Optional[bool] = None
    vision_capable: Optional[bool] = None
    # C12 (KV projection via tools/kv-calc.py) only supports models whose
    # architecture has been added to MODEL_SPECS in kv-calc.py. New MoE /
    # hybrid models can set kv_calc_supported=false to skip C12 until
    # kv-calc gains MoE-aware activation/KV formulas.
    kv_calc_supported: bool = True
    # #809 — how this model emits tokens, which decides whether `decode_TPS`
    # means anything for it. "token" (the default, and correct for every
    # autoregressive model) or "canvas" for a block-diffusion dLLM, which
    # denoises a whole canvas in parallel and emits ~one SSE chunk per canvas —
    # so TTFT == wall on a single-canvas response and the decode window is
    # zero-width. Declaring it here is what lets the launchers export
    # DECODE_GRANULARITY instead of the operator remembering the knob.
    decode_granularity: str = "token"
    canvas_tokens: int | None = None
    # #1951 — the reasoning-effort surface this model accepts, written down ONCE
    # here: the ladder the wire accepts, whether the chat-template form of the
    # effort is read, and whether effort_budget.py's map covers the levels. The
    # gateway render (litellm_sync) and the omp overrides both read this instead
    # of restating it; the compose keeps the DEFAULT (principle 1: what a request
    # that names no effort gets stays the compose's call). Shape: `levels:` +
    # flags once probed on the served model, or `status:` for the honest
    # non-ladder cases (no-thinking / unprobed / no-string-ladder). Guard:
    # scripts/tests/test-effort-profiles.sh; contract: docs/ADDING_MODELS.md.
    effort: Optional[dict[str, Any]] = None

    def hf_repos_for(self, variant: str) -> tuple[str, ...]:
        """v0.8.0 Pull-Gate — full HF slugs that resolve to this model's
        ``weights.<variant>``. Empty tuple when the variant declares none.

        Surfaced from ``weights.<variant>.hf_repos`` (a variant-scoped, NOT
        model-level, schema field — Codex-r5 Med-3). ``_model()`` normalizes
        every variant to carry an ``hf_repos`` list so this never KeyErrors;
        consumers that predate v0.8.0 are unaffected (they never read it)."""
        meta = self.weights.get(variant) or {}
        return tuple(meta.get("hf_repos", ()) or ())

    def all_hf_repos(self) -> dict[str, tuple[str, ...]]:
        """Map of weights_variant -> tuple of HF slugs for this model."""
        return {
            variant: tuple(meta.get("hf_repos", ()) or ())
            for variant, meta in self.weights.items()
        }


@dataclass(frozen=True)
class WorkloadProfile:
    schema_version: int
    id: str
    display_name: str
    description: str
    priorities: dict[str, str]
    defaults: dict[str, Any]
    requires_features: tuple[str, ...]


@dataclass(frozen=True)
class EngineProfile:
    schema_version: int
    id: str
    display_name: str
    type: str
    stability: str
    install: dict[str, Any]
    min_sm: float
    supported_model_families: tuple[str, ...]
    features: dict[str, Any]
    supported_kv_formats: tuple[str, ...]
    supported_drafters: tuple[str, ...]
    supported_weight_formats: tuple[str, ...]
    required_overlays: tuple[Any, ...]
    vendored_overlays: tuple[Any, ...]
    required_genesis: bool
    feature_provenance: dict[str, Any] = field(default_factory=dict)
    genesis_pin: Optional[str] = None
    notes: Optional[str] = None
    # #1365: the compose env var this engine's image is injected as. None means
    # the engine has no single image env -- it is not an image pin at all (pip
    # engines, local builds). The resolver returns {} for those rather than
    # raising, so a slug is still resolvable for hardware injection even when its
    # image cannot be pinned. (llama-cpp-local was null too while its live slugs
    # spanned two binaries; it names LLAMACPP_IMAGE since 2026-10-13.)
    image_env: Optional[str] = None
    # Where the engine comes from (docs/ADDING_ENGINES.md, "CONTRACT — engine
    # lineage"): relation stock | patched | derivative | fork | new, its base and
    # version, the public source and commit it was built from. None only for a
    # profile that predates the field (local engines written by `catalog.sh
    # register`); every core profile declares it (test-engine-lineage).
    lineage: Optional[dict[str, Any]] = None
    # Tensor-parallel sizes this engine runs, per model family, when they differ
    # from the model's own `valid_tp` (which records what vLLM accepts). C2 reads
    # the engine's list in place of the model's for that family. QEngine has its
    # own tensor parallel and is tuned for three cards, a size vLLM's list leaves
    # out. Empty for every engine that runs the model's list.
    valid_tp_by_family: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # #1951 — what THIS engine changes about effort: its own default when the
    # compose leaves REASONING_EFFORT unset, how it turns thinking off on the
    # wire, which effort names it remaps or substitutes. Facts with evidence
    # only (PROVENANCE / compose headers / source); absent means unknown, and
    # the render must then render nothing for that fact, never a guess.
    effort: Optional[dict[str, Any]] = None
    # True for a profile under engines/_archived/: a retired engine that no live
    # slug runs. It still loads, so a deprecated slug on it resolves by name
    # (--force); active listings and pin sweeps leave it out, and
    # test-archived-engines.sh fails if a non-deprecated slug points at it. Set
    # from the file's location, never from a YAML key (not in ENGINE_PROFILE_KEYS).
    archived: bool = False


@dataclass(frozen=True)
class DrafterProfile:
    schema_version: int
    id: str
    display_name: str
    spec_method: str
    model_compat: tuple[str, ...]
    n_default: int
    n_max: int
    download: Any
    vram_footprint_gb: Any
    status: str
    engine_compat: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationProfile:
    schema_version: int
    model: str
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Profiles:
    hardware: dict[str, HardwareProfile]
    models: dict[str, ModelProfile]
    workloads: dict[str, WorkloadProfile]
    engines: dict[str, EngineProfile]
    drafters: dict[str, DrafterProfile]
    calibration: dict[str, CalibrationProfile] = field(default_factory=dict)


@dataclass
class FitsResult:
    valid: bool
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    recommended_kv_format: Optional[str] = None
    effective_mem_util: Optional[float] = None
    effective_max_ctx: Optional[int] = None
    effective_max_num_seqs: Optional[int] = None
    effective_cudagraph_mode: Optional[str] = None
    world_size: Optional[int] = None
    bottleneck_vram_gb: Optional[float] = None
    homogeneous: Optional[bool] = None
    topology_class: Optional[TopologyClass] = None
    kv_projection: Optional[dict[str, Any]] = None
    compose_name: Optional[str] = None
    weights_variant: Optional[str] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InstanceSpec:
    """One endpoint in a multi-model estate."""

    name: str
    compose_name: str
    gpu_indices: tuple[int, ...]
    port: int


@dataclass
class EstateResult:
    valid: bool
    per_instance: dict[str, FitsResult]
    cross_instance_failures: list[str]
    notes: list[str]
    diagnostics: dict[str, Any]


# ---------------------------------------------------------------------------
# Strict profile-key validation
#
# Every profile factory below reads its YAML through ``data.get(...)`` — a
# typo'd key (``verify_glb`` next to ``verify_glob``, ``weights_alias`` next
# to ``weights_aliases``) is silently dropped and nothing ever says so. These
# allowlists close that class: each profile group declares the exact set of
# keys it accepts, and any unknown key fails LOUDLY at load time, naming the
# file, the offending key(s), and the closest valid key when one is obvious.
#
# Allowlists are derived from the dataclass fields PLUS keys legitimately
# present in the shipped catalog today (audited across all of
# scripts/lib/profiles/{models,hardware,engines,drafters,workloads,calibration}
# and profiles-local/models.d). Adding a field to a dataclass is NOT enough —
# extend the matching *_EXTRA_KEYS set here or the loader will reject the new
# key. That friction is the point.
# ---------------------------------------------------------------------------


def _dataclass_keys(cls) -> set[str]:
    return {f.name for f in dataclass_fields(cls)}


# ModelProfile fields plus audited catalog extras:
#   setup            — setup.sh dispatch policy consumed by weights.py
#                      (--primary/--dflash/--vision/... aliases; see
#                      _SETUP_KEYS below)
#   num_shared_experts, moe_layers — MoE sizing metadata (deepseek-v4-flash,
#                      inkling-small) read by ops tooling alongside the
#                      dataclass fields
#   offload_residency, vram_sizing — per-variant CPU-offload / VRAM sizing
#                      tables (deepseek-v4-flash, inkling-small); consumed as
#                      raw YAML by compose-meta.sh's residency gate
#   attn_full_layers, attn_swa_layers, swa_window — legacy aliases of
#                      num_full_attn_layers / num_sliding_attn_layers /
#                      sliding_window kept for inkling-small history
#   description, manual_note — free-text annotations accepted on any model
#   architecture_overrides, facts_source — the model-facts check's metadata
#                      (scripts/check-model-facts.py): which dims deliberately
#                      differ from config.json and why, and which repo's
#                      config.json the dims were read from. Shapes checked by
#                      _model_facts_meta() below.
_MODEL_EXTRA_KEYS = {
    "setup",
    "description",
    "manual_note",
    "architecture_overrides",
    "facts_source",
    "num_shared_experts",
    "moe_layers",
    "offload_residency",
    "vram_sizing",
    "attn_full_layers",
    "attn_swa_layers",
    "swa_window",
}
MODEL_PROFILE_KEYS = _dataclass_keys(ModelProfile) | _MODEL_EXTRA_KEYS

# Keys allowed inside a weights.<variant> dict. This is the verify_glob
# silent-typo class: a misspelled verify_glob silently disabled download
# verification. hf_repos is injected by _normalize_weights post-validation,
# but shipped variants declare it explicitly too.
WEIGHTS_VARIANT_KEYS = {
    "path",
    "local_subdir",
    "size_gb",
    "format",
    "status",
    "hf_repo",
    "hf_repos",
    "engine",
    "kind",
    "verify_glob",
    "shards",
    "files",
    "revision",
    "manual_note",
    "setup_weights_key",
    "setup_env",
    "act8_capable",
    "quant_label",
    "extra_fetch",   # a script in this folder, run by setup.sh on the downloaded folder
}

# The model-facts check (scripts/check-model-facts.py → model_facts.py) compares
# these profile keys with the config.json the profile's hf_repo ships. A dim that
# deliberately differs (an extended context, a layer count that includes the MTP
# block) is declared under `architecture_overrides: {<field>: {reason: ...}}`;
# `facts_source: {hf_repo: org/Model}` names the repo to read config.json from
# when no weights variant has one (a GGUF-only model points at its base repo).
MODEL_FACT_FIELDS = (
    "hidden_size", "num_hidden_layers", "num_attn_heads", "num_kv_heads",
    "head_dim_attn", "max_ctx_supported", "num_experts", "num_experts_per_tok",
    "sliding_window",
)
ARCH_OVERRIDE_ENTRY_KEYS = {"reason"}
FACTS_SOURCE_KEYS = {"hf_repo", "note"}

# Keys allowed inside a model profile's `effort:` block (#1951). Exactly one of
# `levels:` (probed ladder) or `status:` must be present — checked by _effort().
# The block is a mapping, never a scalar: `effort:` with NO value parses to null,
# which is exactly what an absent block parses to. A model that cannot think says
# `status: no-thinking` instead of naming a rung.
MODEL_EFFORT_KEYS = {"status", "levels", "template_kwarg", "budget_map", "evidence"}
MODEL_EFFORT_STATUSES = ("no-thinking", "unprobed", "no-string-ladder")

# Keys allowed inside an engine profile's `effort:` block (#1951). What stays
# here is what holds for EVERY model the engine serves: how the wire says "no
# thinking", and whether it honors that. What a request gets when it names no
# effort, and how an out-of-ladder name folds, are per (model, engine) PAIR —
# strata-maya's three launchers default to max / high / auto and fold two of
# them differently, and qwen3.8-flash-next folds differently on strata than on
# vLLM. Those facts live in `by_model:` under the model id; an engine-level
# `default_when_unset`/`maps` is refused rather than silently inherited by a
# model it was never measured on (#1951 review r5).
ENGINE_EFFORT_KEYS = {"off_switch", "supports_none", "unknown_name",
                      "by_model", "evidence"}
ENGINE_EFFORT_OFF_SWITCHES = ("none", "enable-thinking-kwarg")
# Keys allowed inside one `effort.by_model.<model_id>:` entry: the pair-scoped half.
# `supports_none`/`off_switch` are engine-wide by default, but a pair entry may
# carry its OWN measurement — the engine-level claim is "the wire accepts none";
# whether THIS model's template then closes the thinking block is the model's
# contract, and this is the only place that contract can be recorded (#1951
# review r7). A pair value overrides the engine-level one in the emit.
ENGINE_EFFORT_PAIR_KEYS = {"default_when_unset", "maps", "refuses",
                           "supports_none", "off_switch"}
# A pair entry carries its OWN provenance: the engine block's `evidence:` cites the
# engine-wide facts (wire behaviour, server code), which say nothing about why THIS
# model folds THIS way on it. Without it, adding a by_model entry is an uncited
# copy — the exact failure the effort block exists to prevent (#1951 review r6).
ENGINE_EFFORT_PAIR_ENTRY_KEYS = ENGINE_EFFORT_PAIR_KEYS | {"evidence"}

# Keys allowed inside a model's `setup:` dispatch-policy dict (consumed by
# weights.py's catalog derivation for setup.sh).
SETUP_KEYS = {
    "primary",
    "weights_aliases",
    "alias_extras",
    "always_draft",
    "assistant_draft",
    "dflash",
    "vision",
    "prism_eagle3",
}

HARDWARE_PROFILE_KEYS = _dataclass_keys(HardwareProfile)
WORKLOAD_PROFILE_KEYS = _dataclass_keys(WorkloadProfile)
ENGINE_PROFILE_KEYS = _dataclass_keys(EngineProfile) - {"archived"}   # archived: from the path
# Retired engine profiles, one level below engines/ (EngineProfile.archived).
ARCHIVED_ENGINES_SUBDIR = "engines/_archived"
# The nested engine blocks whose keys are fixed, audited across every shipped
# engines/*.yml. `features:` is deliberately NOT here: its keys are feature names,
# open by design (C15 tests them against a slug's required_engine_features).
VALID_ENGINE_STABILITIES = frozenset({"stable", "experimental", "deprecated"})
ENGINE_INSTALL_KEYS = {"method", "spec"}
ENGINE_OVERLAY_ENTRY_KEYS = {
    "id",
    "pr_url",
    "upstream_status",
    "upstream_merged_in_version",
    "local_status",
    "purpose",
    "image_baked",
    "delivery",
    "dropped_on",
    "dropped_reason",
}
# A feature_provenance entry is either a mapping with these keys or a plain
# string naming the patch/overlay that provides the feature (the vllm-nightly-*
# and vllm-gemma-stable profiles use that short form).
ENGINE_PROVENANCE_ENTRY_KEYS = {"author", "source", "status", "upstream"}
# DrafterProfile fields plus keys generate_compose.py reads from the RAW
# drafter YAML (bypassing this module's factories).
DRAFTER_PROFILE_KEYS = _dataclass_keys(DrafterProfile) | {
    "local_model_path",
    "requires_engine_min",
    "speculative_config_template",
}
CALIBRATION_PROFILE_KEYS = _dataclass_keys(CalibrationProfile)


def _closest_key(key: str, allowed: set[str]) -> str:
    match = difflib.get_close_matches(key, allowed, n=1)
    return f" (closest valid key: `{match[0]}`)" if match else ""


def _check_profile_keys(
    path: Path,
    data: dict[str, Any],
    allowed: set[str],
    nested: dict[str, tuple[Any, set[str]]] | None = None,
) -> None:
    """Fail LOUDLY on unknown keys in a profile YAML (CrossReferenceError
    style: load-time, names the file). ``nested`` maps a label like
    ``weights.<variant>`` to (sub-dict, its own allowlist) so typo'd keys one
    level down are caught with the same rigor."""
    top_failures = [
        f"unknown top-level key `{key}`{_closest_key(key, allowed)}"
        for key in sorted(set(data) - allowed)
    ]
    nested_failures: dict[str, list[str]] = {}
    for label, (sub, sub_allowed) in (nested or {}).items():
        if not isinstance(sub, dict):
            continue
        for key in sorted(set(sub) - sub_allowed):
            nested_failures.setdefault(label, []).append(
                f"{label}: unknown key `{key}`{_closest_key(key, sub_allowed)}")
    if not top_failures and not nested_failures:
        return
    rel = (
        path.relative_to(PROFILE_ROOT)
        if path.is_relative_to(PROFILE_ROOT)
        else path
    )
    lines = top_failures + [f for v in nested_failures.values() for f in v]
    msg = f"{rel} declares unknown profile key(s):\n  " + "\n  ".join(lines)
    if top_failures:
        msg += f"\n  Valid top-level keys: {', '.join(sorted(allowed))}"
    for label, sub_allowed in (
        (label, spec[1]) for label, spec in (nested or {}).items()
        if label in nested_failures
    ):
        msg += f"\n  Valid keys in {label}: {', '.join(sorted(sub_allowed))}"
    _logger().error(msg)
    raise UnknownProfileKeyError(msg)


def _check_schema(path: Path, data: dict[str, Any]) -> None:
    version = data.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        _rel = (
            path.relative_to(PROFILE_ROOT)
            if path.is_relative_to(PROFILE_ROOT)
            else path
        )
        msg = (
            f"{_rel} has unsupported schema_version={version}. "
            "Upgrade club-3090 profile tooling or pin older profiles."
        )
        _logger().error(msg)
        raise UnsupportedSchemaVersionError(msg)


def _load_yaml(path: Path) -> dict[str, Any]:
    log = _logger()
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        log.error("failed to load %s: %s", path, exc)
        raise ProfileError(f"failed to load {path}: {exc}") from exc
    _check_schema(path, data)
    log.debug(
        "loaded %s",
        path.relative_to(PROFILE_ROOT) if path.is_relative_to(PROFILE_ROOT) else path,
    )
    return data


def _load_dir(root: Path, subdir: str, factory) -> dict[str, Any]:
    out = {}
    for path in sorted((root / subdir).glob("*.yml")):
        data = _load_yaml(path)
        profile = factory(data, path)
        out[profile.id if hasattr(profile, "id") else profile.model] = profile
    return out


def _hardware(data: dict[str, Any], path: Path) -> HardwareProfile:
    _check_profile_keys(path, data, HARDWARE_PROFILE_KEYS)
    return HardwareProfile(
        schema_version=data["schema_version"],
        id=data["id"],
        display_name=data["display_name"],
        sm=float(data["sm"]),
        vram_gb=float(data["vram_gb"]),
        arch=data["arch"],
        mem_util_safe=float(data["mem_util_safe"]),
        supported_kv_formats=_tuple(data.get("supported_kv_formats")),
        kv_format_default=_dict(data.get("kv_format_default")),
        cudagraph=data.get("cudagraph", "full"),
        driver_pin_recommended=_dict(data.get("driver_pin_recommended")),
        nvlink_capable=bool(data.get("nvlink_capable", False)),
        unified_memory=bool(data.get("unified_memory", False)),
        power_cap_w_optimal=data.get("power_cap_w_optimal"),
        power_cap_w_prefill=data.get("power_cap_w_prefill"),
        power_cap_w_max=data.get("power_cap_w_max"),
        notes=data.get("notes"),
    )


def _normalize_weights(raw: Any) -> dict[str, dict[str, Any]]:
    """v0.8.0 Pull-Gate — preserve ``weights.<variant>.hf_repos`` (P2 owns
    this schema edit). ``_dict()`` already kept nested variant keys by
    reference; here we additionally guarantee every variant carries an
    ``hf_repos`` list (default ``[]``) so ``ModelProfile.hf_repos_for`` and
    the cross-ref invariants never have to special-case absence. Variant
    sub-dicts are shallow-copied so the normalized default does not leak back
    into the YAML-loaded cache. Additive: no existing key is altered."""
    out: dict[str, dict[str, Any]] = {}
    for variant, meta in dict(raw or {}).items():
        meta = dict(meta or {})
        repos = meta.get("hf_repos")
        if repos is None:
            meta["hf_repos"] = []
        else:
            meta["hf_repos"] = [str(r) for r in repos]
        out[variant] = meta
    return out


def _model(data: dict[str, Any], path: Path) -> ModelProfile:
    # Nested gates: every weights.<variant> dict against its own allowlist
    # (the verify_glob silent-typo class) and the setup: dispatch policy
    # against SETUP_KEYS.
    weights = data.get("weights") or {}
    nested: dict[str, tuple[Any, set[str]]] = {
        f"weights.{variant}": (meta, WEIGHTS_VARIANT_KEYS)
        for variant, meta in weights.items()
        if isinstance(meta, dict)
    }
    if data.get("setup") is not None:
        nested["setup"] = (data["setup"], SETUP_KEYS)
    # Same shape as the engine side: pass unconditionally — _check_profile_keys
    # skips non-dict values itself, so both nested wirings stay symmetric.
    nested["effort"] = (data.get("effort"), MODEL_EFFORT_KEYS)
    nested["facts_source"] = (data.get("facts_source"), FACTS_SOURCE_KEYS)
    overrides = data.get("architecture_overrides")
    if isinstance(overrides, dict):
        for field, entry in overrides.items():
            nested[f"architecture_overrides.{field}"] = (entry, ARCH_OVERRIDE_ENTRY_KEYS)
    _check_profile_keys(path, data, MODEL_PROFILE_KEYS, nested)
    _model_facts_meta(data, path)
    return ModelProfile(
        schema_version=data["schema_version"],
        id=data["id"],
        display_name=data["display_name"],
        description=data.get("description", ""),
        family=data["family"],
        hidden_size=int(data["hidden_size"]),
        intermediate_size=data.get("intermediate_size"),
        num_hidden_layers=int(data["num_hidden_layers"]),
        num_gdn_layers=data.get("num_gdn_layers"),
        num_attn_layers=data.get("num_attn_layers"),
        num_full_attn_layers=data.get("num_full_attn_layers"),
        num_sliding_attn_layers=data.get("num_sliding_attn_layers"),
        num_attn_heads=int(data["num_attn_heads"]),
        num_kv_heads=int(data["num_kv_heads"]),
        head_dim_attn=data.get("head_dim_attn"),
        linear_num_v_heads=data.get("linear_num_v_heads"),
        linear_num_k_heads=data.get("linear_num_k_heads"),
        linear_v_head_dim=data.get("linear_v_head_dim"),
        linear_k_head_dim=data.get("linear_k_head_dim"),
        linear_conv_kernel_dim=data.get("linear_conv_kernel_dim"),
        head_dim_sliding=data.get("head_dim_sliding"),
        global_head_dim=data.get("global_head_dim"),
        sliding_window=data.get("sliding_window"),
        num_global_kv_heads=data.get("num_global_kv_heads"),
        num_experts=data.get("num_experts"),
        num_experts_per_tok=data.get("num_experts_per_tok"),
        moe_intermediate_size=data.get("moe_intermediate_size"),
        shared_expert_intermediate_size=data.get("shared_expert_intermediate_size"),
        active_params_b=data.get("active_params_b"),
        mtp_num_hidden_layers=data.get("mtp_num_hidden_layers"),
        attn_output_gate=data.get("attn_output_gate"),
        vision_capable=data.get("vision_capable"),
        max_ctx_supported=int(data["max_ctx_supported"]),
        attention_k_eq_v=bool(data["attention_k_eq_v"]),
        weights=_normalize_weights(data.get("weights")),
        default_weight_variant=data["default_weight_variant"],
        compatible_drafters=_tuple(data.get("compatible_drafters")),
        valid_tp=tuple(int(x) for x in _tuple(data.get("valid_tp"))),
        requires_genesis=bool(data.get("requires_genesis", False)),
        kv_calc_supported=bool(data.get("kv_calc_supported", True)),
        decode_granularity=_decode_granularity(data),
        canvas_tokens=(int(data["canvas_tokens"])
                       if data.get("canvas_tokens") is not None else None),
        effort=_effort(data.get("effort"), path),
    )


def _model_facts_meta(data: dict[str, Any], path: Path) -> None:
    """Shape of `architecture_overrides:` and `facts_source:` (the model-facts
    check's metadata). Whether an override is still NEEDED is a config.json
    question, answered by scripts/check-model-facts.py, not at load time."""
    overrides = data.get("architecture_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict) or not overrides:
            raise ProfileError(
                f"{path}: architecture_overrides must be a non-empty mapping "
                f"{{<field>: {{reason: ...}}}}, got {overrides!r}")
        for field, entry in overrides.items():
            if field not in MODEL_FACT_FIELDS:
                raise ProfileError(
                    f"{path}: architecture_overrides.{field}: not a checked field "
                    f"(one of: {', '.join(MODEL_FACT_FIELDS)})")
            if field not in data:
                raise ProfileError(
                    f"{path}: architecture_overrides.{field}: the profile does not "
                    f"declare `{field}`, so there is nothing to override")
            reason = entry.get("reason") if isinstance(entry, dict) else None
            if not (isinstance(reason, str) and reason.strip()):
                raise ProfileError(
                    f"{path}: architecture_overrides.{field}.reason is REQUIRED — say "
                    f"why the profile's value differs from config.json")
    source = data.get("facts_source")
    if source is not None:
        repo = source.get("hf_repo") if isinstance(source, dict) else None
        if not (isinstance(repo, str) and repo.count("/") == 1 and all(repo.split("/"))):
            raise ProfileError(
                f"{path}: facts_source must be a mapping with hf_repo: <org>/<name> "
                f"(the repo whose config.json the dims come from), got {source!r}")
        note = source.get("note")
        if note is not None and not isinstance(note, str):
            raise ProfileError(f"{path}: facts_source.note must be a string, got {note!r}")


def _decode_granularity(data: dict[str, Any]) -> str:
    """#809. Unknown values FAIL rather than silently degrading to "token":
    a typo'd `canvass` would otherwise re-arm the epsilon divide on the exact
    model class the field exists to protect, and nothing would say so."""
    raw = data.get("decode_granularity", "token")
    value = str(raw).strip().lower()
    if value not in ("token", "canvas"):
        raise ValueError(
            f"model {data.get('id', '?')}: decode_granularity must be "
            f"'token' or 'canvas' (got {raw!r})")
    return value


def _workload(data: dict[str, Any], path: Path) -> WorkloadProfile:
    _check_profile_keys(path, data, WORKLOAD_PROFILE_KEYS)
    return WorkloadProfile(
        schema_version=data["schema_version"],
        id=data["id"],
        display_name=data["display_name"],
        description=data.get("description", ""),
        priorities=_dict(data.get("priorities")),
        defaults=_dict(data.get("defaults")),
        requires_features=_tuple(data.get("requires_features")),
    )


LINEAGE_RELATIONS = ("stock", "patched", "derivative", "fork", "new")
LINEAGE_KEYS = {"relation", "base", "base_version", "source", "source_ref", "chain", "delta"}
_LINEAGE_STRINGS = ("base", "base_version", "source", "source_ref", "delta")


def _lineage(value: Any, path: Path) -> Optional[dict[str, Any]]:
    """Validate an engine profile's `lineage:` block (keys are checked by
    _check_profile_keys). Values are checked here because a wrong one is as
    silent as a typo'd key: an unknown relation, or `base_version: 0.31`, which
    YAML reads as the float 0.31 rather than the version string."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: `lineage` must be a mapping, got {type(value).__name__}")
    relation = value.get("relation")
    if relation not in LINEAGE_RELATIONS:
        raise ProfileError(
            f"{path}: lineage.relation must be one of {', '.join(LINEAGE_RELATIONS)}, got {relation!r}")
    out = dict(value)
    for key in _LINEAGE_STRINGS:
        v = out.get(key)
        if v is not None and not isinstance(v, str):
            hint = " (quote it: YAML reads an unquoted version as a number)" if key == "base_version" else ""
            raise ProfileError(f"{path}: lineage.{key} must be a string, got {v!r}{hint}")
    chain = out.get("chain") or []
    if not isinstance(chain, list) or not all(isinstance(c, str) for c in chain):
        raise ProfileError(f"{path}: lineage.chain must be a list of strings, got {chain!r}")
    out["chain"] = tuple(chain)
    return out


def _valid_tp_by_family(raw: Any, families: tuple[str, ...], path: Path) -> dict[str, tuple[int, ...]]:
    """`valid_tp_by_family:` -> {family: (tp, ...)}. Each family must be one the
    engine lists in supported_model_families, and each size a positive integer."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}: valid_tp_by_family must map a model family to a list of TP sizes, got {raw!r}")
    out: dict[str, tuple[int, ...]] = {}
    for family, sizes in raw.items():
        if family not in families:
            raise ProfileError(
                f"{path}: valid_tp_by_family names family {family!r}, which supported_model_families "
                f"does not list ({list(families)})")
        if (not isinstance(sizes, list) or not sizes
                or not all(isinstance(t, int) and not isinstance(t, bool) and t > 0 for t in sizes)):
            raise ProfileError(
                f"{path}: valid_tp_by_family.{family} must be a non-empty list of positive integers, got {sizes!r}")
        out[family] = tuple(sizes)
    return out


def _effort(value: Any, path: Path) -> Optional[dict[str, Any]]:
    """Validate a model profile's `effort:` block (#1951). Shape only — the
    cross-file invariants (compose default inside the ladder, budget_map vs
    effort_budget.py, the gateway render) live in test-effort-profiles.sh."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ProfileError(
            f"{path}: `effort:` must be a mapping with `levels:` or `status:` "
            f"(a bare scalar is never valid, and `effort:` with no value parses to "
            f"null — indistinguishable from an absent block), got {value!r}")
    levels, status = value.get("levels"), value.get("status")
    # A key that is PRESENT but null is a typo trap: an empty `key:` (or
    # `key: null` / `key: ~`) parses to null, silently turning a measured fact
    # into "absent" — the render then treats it as unknown (#1951 review r1-1).
    # YAML 1.1 does NOT null the word `none`: measured on this rig 2026-11-15,
    # `off_switch: none` loads as the STRING 'none'. The trap is the empty value,
    # not the spelling — quoting that word is style, not a guard.
    for key in MODEL_EFFORT_KEYS - {"evidence"}:
        if key in value and value[key] is None:
            raise ProfileError(
                f"{path}: effort.{key} is explicitly null — an empty value, `null` "
                f"or `~` parses to null (YAML does not null the word `none`: that is "
                f"a string). Give the key a real value or drop it; null means "
                f"UNKNOWN and must never be stored.")
    if (levels is None) == (status is None):
        raise ProfileError(
            f"{path}: effort needs EXACTLY ONE of `levels:` (the probed ladder) "
            f"or `status:` ({' / '.join(MODEL_EFFORT_STATUSES)}); got "
            f"levels={levels!r} status={status!r}")
    if levels is not None:
        if (not isinstance(levels, list) or not levels
                or not all(isinstance(x, str) and x for x in levels)
                or len(set(levels)) != len(levels)):
            raise ProfileError(
                f"{path}: effort.levels must be a non-empty list of unique non-empty "
                f"strings, got {levels!r}")
    else:
        if status not in MODEL_EFFORT_STATUSES:
            raise ProfileError(
                f"{path}: effort.status must be one of {MODEL_EFFORT_STATUSES}, got {status!r}")
    for flag in ("template_kwarg", "budget_map"):
        if value.get(flag) is not None and not isinstance(value[flag], bool):
            raise ProfileError(f"{path}: effort.{flag} must be a bool, got {value[flag]!r}")
    if status is not None and (value.get("template_kwarg") is not None
                               or value.get("budget_map") is not None):
        raise ProfileError(
            f"{path}: effort.template_kwarg/budget_map are meaningless on a "
            f"`status:` block (there is no ladder to wire) — move them to the "
            f"levels block once a probe pins one")
    evidence = value.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ProfileError(
            f"{path}: effort.evidence is REQUIRED — the ladder is verified by probing the "
            "served model (gate M10 class), not copied from its card; name the probe, "
            "the patch, or the measurement that this block records.")
    return dict(value)


def _effort_pair_facts(value: Any, path: Path, where: str) -> dict[str, Any]:
    """Validate one `effort.by_model.<model_id>:` entry (#1951) — the facts
    that are properties of a (model, engine) pair, not of either alone. Same
    shape rules they had at engine level; `where` names the entry in the message."""
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: {where} must be a mapping, got {value!r}")
    for key in value.keys() - ENGINE_EFFORT_PAIR_ENTRY_KEYS:
        raise ProfileError(
            f"{path}: {where} allows only {sorted(ENGINE_EFFORT_PAIR_ENTRY_KEYS)}, got {key!r}")
    if not value:
        raise ProfileError(f"{path}: {where} is empty — drop it or record a fact")
    if value.keys() == {"evidence"}:
        raise ProfileError(
            f"{path}: {where} carries only `evidence:` — record at least one fact "
            f"(default_when_unset, maps, refuses, supports_none, off_switch); a "
            f"citation alone is a typo trap, not a fact (#2055 review it5-2)")
    for key in ENGINE_EFFORT_PAIR_ENTRY_KEYS:
        if key in value and value[key] is None:
            raise ProfileError(
                f"{path}: {where}.{key} is explicitly null — an empty value, `null` or `~` "
                f"parses to null; give it a real value or drop the key")
    default = value.get("default_when_unset")
    if default is not None and (not isinstance(default, str) or not default):
        raise ProfileError(
            f"{path}: {where}.default_when_unset must be a non-empty string, got {default!r}")
    maps = value.get("maps")
    if maps is not None:
        if (not isinstance(maps, dict) or not maps
                or not all(isinstance(k, str) and k and isinstance(v, str) and v
                           for k, v in maps.items())):
            raise ProfileError(
                f"{path}: {where}.maps must be a non-empty {{name: name}} mapping, got {maps!r}")
    # Same shape rules the engine-level block enforces (#1951 review r7): a pair
    # measurement is a bool / a known off-switch, never prose.
    off = value.get("off_switch")
    if off is not None and off not in ENGINE_EFFORT_OFF_SWITCHES:
        raise ProfileError(
            f"{path}: {where}.off_switch must be one of {ENGINE_EFFORT_OFF_SWITCHES}, got {off!r}")
    sn = value.get("supports_none")
    if sn is not None and not isinstance(sn, bool):
        raise ProfileError(f"{path}: {where}.supports_none must be a bool, got {sn!r}")
    refuses = value.get("refuses")
    if refuses is not None:
        if (not isinstance(refuses, list)
                or not all(isinstance(r, str) and r for r in refuses)):
            raise ProfileError(
                f"{path}: {where}.refuses must be a list of rung names — empty records a "
                f"probe that found nothing refused, non-empty the rungs the server 400s "
                f"as request names — got {refuses!r}")
    # Last, so every shape error above keeps its specific message.
    ev = value.get("evidence")
    if not isinstance(ev, str) or not ev.strip():
        raise ProfileError(
            f"{path}: {where}.evidence is REQUIRED — a pair fact cites what was read on "
            f"THIS pair (a launcher/settings file and line, a template, a probe), never "
            f"a sibling model's fact or the engine's own behaviour.")
    return dict(value)


def _engine_effort(value: Any, path: Path) -> Optional[dict[str, Any]]:
    """Validate an engine profile's `effort:` block (#1951). Every fact key is
    optional — absent means UNKNOWN, which the render must render as nothing.
    A block with evidence but no fact is a typo trap, so it fails."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: engine `effort:` must be a mapping, got {value!r}")
    # ONLY the pair facts: an engine-level one would silently hand a sibling's
    # measurement to a model never measured on it (#1951 review r5).
    # `supports_none`/`off_switch` are exempt — engine-wide wire claims a pair
    # entry may override with its own measurement (#1951 review r7).
    for key in ("default_when_unset", "maps", "refuses"):
        if key in value:
            raise ProfileError(
                f"{path}: effort.{key} is a per-(model, engine) fact, not an engine-wide "
                f"one — move it under effort.by_model.<model_id>:. A model that is not "
                f"listed gets no {key}, which the render treats as UNKNOWN (#1951 review r5)")
    # Same present-but-null trap as the model side (#1951 review r1-1).
    for key in ENGINE_EFFORT_KEYS - {"evidence"}:
        if key in value and value[key] is None:
            raise ProfileError(
                f"{path}: effort.{key} is explicitly null — an empty value, `null` "
                f"or `~` parses to null. Give the key a real value or drop it; null "
                f"means UNKNOWN and must never be stored."
                # The YAML-1.1 `none` caveat is specific to off_switch, the only key
                # whose VALUE could be mistaken for a null spelling; quoting it on a
                # null `by_model:` sends the reader to the wrong key (#1951 review r6).
                + (" (YAML does not null the word `none`: `off_switch: none` loads as "
                   "the string 'none'.)" if key == "off_switch" else ""))
    off = value.get("off_switch")
    if off is not None and off not in ENGINE_EFFORT_OFF_SWITCHES:
        raise ProfileError(
            f"{path}: effort.off_switch must be one of {ENGINE_EFFORT_OFF_SWITCHES}, got {off!r}")
    if value.get("supports_none") is not None and not isinstance(value["supports_none"], bool):
        raise ProfileError(f"{path}: effort.supports_none must be a bool, got {value['supports_none']!r}")
    unknown = value.get("unknown_name")
    if unknown is not None and (not isinstance(unknown, str) or not unknown):
        raise ProfileError(f"{path}: effort.unknown_name must be a non-empty string, got {unknown!r}")
    by_model = value.get("by_model")
    if by_model is not None:
        if not isinstance(by_model, dict) or not by_model:
            raise ProfileError(
                f"{path}: effort.by_model must be a non-empty {{model_id: facts}} mapping, "
                f"got {by_model!r}")
        for model_id, facts in by_model.items():
            if not isinstance(model_id, str) or not model_id:
                raise ProfileError(
                    f"{path}: effort.by_model keys must be non-empty model ids, got {model_id!r}")
            _effort_pair_facts(facts, path, f"effort.by_model.{model_id}")
    evidence = value.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ProfileError(
            f"{path}: effort.evidence is REQUIRED — an engine effort fact cites its source "
            "(PROVENANCE.md, the compose header, the engine's own source), never a guess.")
    if not (value.keys() - {"evidence"}):
        raise ProfileError(f"{path}: effort block carries only `evidence:` — record at least one fact")
    return dict(value)


def _engine_fixed_blocks(data: dict[str, Any]) -> dict[str, tuple[Any, set[str]]]:
    """label -> (block, allowlist) for every nested engine block with fixed keys:
    `install:`, each `vendored_overlays[i]` mapping, each mapping-form
    `feature_provenance.<feature>`. Shared by the strict (core) and warn-first
    (local) paths, so the two check exactly the same blocks."""
    blocks: dict[str, tuple[Any, set[str]]] = {"install": (data.get("install"), ENGINE_INSTALL_KEYS)}
    overlays = data.get("vendored_overlays")
    for i, entry in enumerate(overlays if isinstance(overlays, list) else []):
        blocks[f"vendored_overlays[{i}]"] = (entry, ENGINE_OVERLAY_ENTRY_KEYS)
    provenance = data.get("feature_provenance")
    for name, entry in (provenance.items() if isinstance(provenance, dict) else ()):
        if isinstance(entry, dict):
            blocks[f"feature_provenance.{name}"] = (entry, ENGINE_PROVENANCE_ENTRY_KEYS)
    return blocks


def _engine_unreadable(data: dict[str, Any]) -> list[str]:
    """Blocks the engine factory cannot read at all: `install:` and
    `feature_provenance:` are copied with dict(), so a non-mapping there already
    failed the load with a raw ValueError before the schema existed. Reported as a
    ProfileError in BOTH layers; no local profile that loaded before is affected."""
    return [f"`{key}` must be a mapping, got {type(data[key]).__name__}"
            for key in ("install", "feature_provenance")
            if data.get(key) is not None and not isinstance(data[key], dict)]


def _engine_value_problems(data: dict[str, Any]) -> list[str]:
    """One line per engine field whose VALUE or shape the schema refuses: `type`,
    `stability`, `vendored_overlays` that isn't a list, and an overlay or
    provenance entry of the wrong shape."""
    problems = []
    etype = data.get("type")
    if not isinstance(etype, str) or etype not in ENGINE_TYPES:
        canonical = _normalize_engine_type(etype) if isinstance(etype, str) else None
        hint = f" (use `{canonical}`)" if canonical else ""
        problems.append(f"`type: {etype}` is not one of {', '.join(ENGINE_TYPES)}{hint}")
    stability = data.get("stability")
    # isinstance first: a list or mapping here is unhashable, and `in` a frozenset
    # would raise TypeError instead of reporting it.
    if not isinstance(stability, str) or stability not in VALID_ENGINE_STABILITIES:
        problems.append(f"`stability: {stability}` is not one of "
                        f"{', '.join(sorted(VALID_ENGINE_STABILITIES))}")
    overlays = data.get("vendored_overlays")
    if overlays is not None and not isinstance(overlays, list):
        problems.append(f"`vendored_overlays` must be a list, got {type(overlays).__name__}")
    for i, entry in enumerate(overlays if isinstance(overlays, list) else []):
        if not isinstance(entry, dict):
            problems.append(f"vendored_overlays[{i}] must be a mapping, got {type(entry).__name__}")
    provenance = data.get("feature_provenance")
    for name, entry in (provenance.items() if isinstance(provenance, dict) else ()):
        if not isinstance(entry, (str, dict)):
            problems.append(f"feature_provenance.{name} must be a string or a mapping, "
                            f"got {type(entry).__name__}")
    return problems


def _engine_local_problems(data: dict[str, Any]) -> list[str]:
    """Everything a LOCAL engine profile is warned about (not refused, until the
    next minor release): unknown keys in the fixed nested blocks, then the value
    and shape problems. One line each."""
    out = []
    for label, (block, allowed) in _engine_fixed_blocks(data).items():
        if isinstance(block, dict):
            out += [f"{label}: unknown key `{key}`{_closest_key(key, allowed)}"
                    for key in sorted(set(block) - allowed)]
    return out + _engine_value_problems(data)


def _is_local_engine_path(path: Path) -> bool:
    return path.parent.name == "engines.d" and path.parent.parent.name == "profiles-local"


def local_engine_warning_line(path: Path, problem: str) -> str:
    return (f"WARNING {path}: {problem}. A local engine profile still loads with this "
            "today; it will be a load error from the next minor release.")


def local_engine_schema_warnings(root: Path = PROFILE_ROOT) -> list[tuple[Path, Any, str]]:
    """(file, engine id, problem) for each local engine profile that breaks the
    warn-first engine schema. Reads profiles-local/engines.d directly: no
    load_profiles(), no logging, so a launcher that runs the loader at
    CLUB3090_LOG_LEVEL=ERROR can still print these itself. A file the loader
    would refuse outright is skipped here; the loader reports it."""
    local_dir = Path(root).parent / "profiles-local" / "engines.d"
    out: list[tuple[Path, Any, str]] = []
    if not local_dir.is_dir():
        return out
    for path in sorted(local_dir.glob("*.yml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(data, dict) or _engine_unreadable(data):
            continue
        out += [(path, data.get("id"), problem) for problem in _engine_local_problems(data)]
    return out


# Local-layer engine warnings already printed in this process: load_profiles()
# runs many times per launch, and one warning per (file, field) is enough.
_LOCAL_ENGINE_WARNED: set[str] = set()


def _warn_local_engine(path: Path, problem: str) -> None:
    line = local_engine_warning_line(path, problem)
    if line not in _LOCAL_ENGINE_WARNED:
        _LOCAL_ENGINE_WARNED.add(line)
        _logger().warning(line)


def _check_engine_schema(data: dict[str, Any], path: Path) -> None:
    """The engine schema below the top level, plus `type` and `stability`.

    A curated profile (engines/*.yml) that breaks it fails the load:
    UnknownProfileKeyError for an unknown nested key, ProfileError for a bad value
    or shape. A local profile (profiles-local/engines.d/, hand-written on a user's
    rig) gets a one-line warning per field instead, so a `git pull` that brings
    these checks never stops a rig from launching; they become errors in the next
    minor release. The launchers print the same warnings themselves
    (launch_compat.py local-engine-warnings), since they load at log level ERROR.
    Unknown top-level, `lineage:` and `effort:` keys were strict before these
    checks and stay strict for both layers (_engine), and so does a block the
    factory cannot read (_engine_unreadable)."""
    rel = path.relative_to(PROFILE_ROOT) if path.is_relative_to(PROFILE_ROOT) else path
    unreadable = _engine_unreadable(data)
    if unreadable:
        msg = f"{rel}: invalid engine profile shape:\n  " + "\n  ".join(unreadable)
        _logger().error(msg)
        raise ProfileError(msg)
    if _is_local_engine_path(path):
        for problem in _engine_local_problems(data):
            _warn_local_engine(path, problem)
        return
    _check_profile_keys(path, data, set(data), nested=_engine_fixed_blocks(data))   # top level: _engine
    problems = _engine_value_problems(data)
    if problems:
        msg = f"{rel}: invalid engine profile value(s):\n  " + "\n  ".join(problems)
        _logger().error(msg)
        raise ProfileError(msg)


def _engine(data: dict[str, Any], path: Path) -> EngineProfile:
    _check_profile_keys(path, data, ENGINE_PROFILE_KEYS,
                        nested={"lineage": (data.get("lineage"), LINEAGE_KEYS),
                        # The pair-scoped keys stay in the allowlist here so the
                        # specific "move it under by_model:" error from _engine_effort
                        # is what a user sees, not a generic unknown-key.
                                "effort": (data.get("effort"),
                                           ENGINE_EFFORT_KEYS | ENGINE_EFFORT_PAIR_KEYS)})
    _check_engine_schema(data, path)
    families = _tuple(data.get("supported_model_families"))
    return EngineProfile(
        schema_version=data["schema_version"],
        id=data["id"],
        display_name=data["display_name"],
        type=data["type"],
        stability=data["stability"],
        install=_dict(data.get("install")),
        min_sm=float(data["min_sm"]),
        supported_model_families=_tuple(data.get("supported_model_families")),
        features=_dict(data.get("features")),
        feature_provenance=_dict(data.get("feature_provenance")),
        supported_kv_formats=_tuple(data.get("supported_kv_formats")),
        supported_drafters=_tuple(data.get("supported_drafters")),
        supported_weight_formats=_tuple(data.get("supported_weight_formats")),
        required_overlays=_tuple(data.get("required_overlays")),
        vendored_overlays=_tuple(data.get("vendored_overlays")),
        required_genesis=bool(data.get("required_genesis", False)),
        genesis_pin=data.get("genesis_pin"),
        notes=data.get("notes"),
        image_env=data.get("image_env"),
        lineage=_lineage(data.get("lineage"), path),
        valid_tp_by_family=_valid_tp_by_family(data.get("valid_tp_by_family"), families, path),
        effort=_engine_effort(data.get("effort"), path),
        archived=_is_archived_engine_path(path),
    )


def _is_archived_engine_path(path: Path) -> bool:
    return path.parent.name == "_archived" and path.parent.parent.name == "engines"


def _load_engines(root: Path) -> dict[str, Any]:
    """Curated engines: engines/*.yml, then engines/_archived/*.yml (archived=True).

    An archived profile loads like any other, so a deprecated slug on a retired
    engine still resolves by name; an id declared in both places is refused rather
    than letting one copy shadow the other."""
    active = _load_dir(root, "engines", _engine)
    archived = _load_dir(root, ARCHIVED_ENGINES_SUBDIR, _engine)
    both = sorted(set(active) & set(archived))
    if both:
        msg = (f"engine id(s) {', '.join(both)} declared in both engines/ and "
               f"{ARCHIVED_ENGINES_SUBDIR}/: keep one file")
        _logger().error(msg)
        raise ProfileError(msg)
    return {**archived, **active}


def _drafter(data: dict[str, Any], path: Path) -> DrafterProfile:
    _check_profile_keys(path, data, DRAFTER_PROFILE_KEYS)
    return DrafterProfile(
        schema_version=data["schema_version"],
        id=data["id"],
        display_name=data["display_name"],
        spec_method=data["spec_method"],
        model_compat=_tuple(data.get("model_compat")),
        engine_compat=_dict(data.get("engine_compat")),
        n_default=int(data["n_default"]),
        n_max=int(data["n_max"]),
        download=data.get("download"),
        vram_footprint_gb=data.get("vram_footprint_gb"),
        status=data["status"],
    )


def _calibration(data: dict[str, Any], path: Path) -> CalibrationProfile:
    _check_profile_keys(path, data, CALIBRATION_PROFILE_KEYS)
    return CalibrationProfile(
        schema_version=data["schema_version"],
        model=data["model"],
        rows=tuple(dict(row) for row in data.get("rows", [])),
    )


def _known(items: dict[str, Any]) -> str:
    return ", ".join(sorted(items))


def _validate_cross_refs(profiles: Profiles) -> None:
    failures: list[str] = []

    for model in profiles.models.values():
        if model.default_weight_variant not in model.weights:
            failures.append(
                f"models/{model.id}.yml default_weight_variant `{model.default_weight_variant}` "
                f"not in weights. Available variants: {', '.join(sorted(model.weights))}"
            )
        for drafter_id in model.compatible_drafters:
            if drafter_id not in profiles.drafters:
                failures.append(
                    f"models/{model.id}.yml references unknown drafter `{drafter_id}`. "
                    f"Available drafters: {_known(profiles.drafters)}"
                )

    # v0.8.0 Pull-Gate schema invariants (Codex-r5 Med-3):
    #   (1) every hf_repos slug is globally unique across all variants/models;
    #   (2) hf_repos only attaches to safetensors-compatible variants — a
    #       gguf / non-safetensors variant must carry none (the deriver
    #       surfaces a slug→gguf collision as honest stratum-1
    #       `unsupported-format`, never a silent mismatch).
    _NON_SAFETENSORS_FORMATS = {"gguf"}
    seen_slugs: dict[str, str] = {}
    for model in profiles.models.values():
        for variant, meta in model.weights.items():
            repos = meta.get("hf_repos", []) or []
            fmt = str(meta.get("format", "")).lower()
            if repos and fmt in _NON_SAFETENSORS_FORMATS:
                failures.append(
                    f"models/{model.id}.yml weights.{variant}.hf_repos is set "
                    f"but format={fmt!r} is not safetensors-compatible "
                    f"(hf_repos must only attach to safetensors variants)"
                )
            for slug in repos:
                key = str(slug).strip().lower()
                where = f"{model.id}.weights.{variant}"
                if key in seen_slugs:
                    failures.append(
                        f"hf_repos slug `{slug}` is not globally unique: "
                        f"declared on both {seen_slugs[key]} and {where}"
                    )
                else:
                    seen_slugs[key] = where

    for drafter in profiles.drafters.values():
        for model_id in drafter.model_compat:
            if model_id not in profiles.models:
                failures.append(
                    f"drafters/{drafter.id}.yml references unknown model `{model_id}`. "
                    f"Available models: {_known(profiles.models)}"
                )

    for cal in profiles.calibration.values():
        if cal.model not in profiles.models:
            failures.append(
                f"calibration/{cal.model}.yml references unknown model `{cal.model}`. "
                f"Available models: {_known(profiles.models)}"
            )
        for row in cal.rows:
            compose = row.get("compose")
            if compose not in COMPOSE_REGISTRY:
                failures.append(f"calibration/{cal.model}.yml references unknown compose `{compose}`")

    # #1951: an engine's `effort.by_model.<id>:` entry is a PAIR fact the
    # gateway render reads by exactly this lookup — a typo'd id or a rung off
    # the model's ladder silently drops the pair's fold facts from every
    # render, the "unknown" the design forbids. The whole-catalog guard
    # (test-effort-profiles check 5) checks the same shapes, but the cockpit
    # and PR-bundle paths load profiles WITHOUT running the guard suite, so
    # the cross-refs must live here too (#2055 review it10-2). The pair must
    # also be routed by some slug, or the fact is unreachable.
    routed_pairs = {(e.get("model"), e.get("engine"))
                    for e in get_registry().values()
                    if e.get("model") and e.get("engine")}
    for engine_id, eng in profiles.engines.items():
        by_model = (eng.effort or {}).get("by_model") or {}
        for model_id, facts in by_model.items():
            where = f"engines/{engine_id}.yml effort.by_model.{model_id}"
            model = profiles.models.get(model_id)
            if model is None:
                failures.append(
                    f"{where} is not a known model id. "
                    f"Available models: {_known(profiles.models)}")
                continue
            if (model_id, engine_id) not in routed_pairs:
                failures.append(
                    f"{where} names a pair no slug routes — the fact is "
                    f"unreachable, drop it or fix the id")
            levels = (model.effort or {}).get("levels") or []
            if not levels:
                failures.append(
                    f"{where} records pair facts for a model with no probed "
                    f"ladder — a fold has nothing to land on")
                continue
            d = facts.get("default_when_unset")
            if d and d not in levels:
                failures.append(
                    f"{where}: default_when_unset {d!r} is not a rung of "
                    f"the model's ladder {levels}")
            for src, dst in (facts.get("maps") or {}).items():
                if dst not in levels:
                    failures.append(
                        f"{where}: fold {src}->{dst} lands outside the "
                        f"model's ladder {levels}")
            for r in facts.get("refuses") or []:
                if r not in levels:
                    failures.append(
                        f"{where}: refused rung {r!r} is not a rung of the "
                        f"model's ladder {levels}")

    for name, entry in get_registry().items():
        for field_name, table in (
            ("model", profiles.models),
            ("workload", profiles.workloads),
            ("engine", profiles.engines),
        ):
            ref = entry.get(field_name)
            if ref not in table:
                failures.append(f"COMPOSE_REGISTRY[{name!r}].{field_name} references unknown `{ref}`")
        drafter_id = entry.get("drafter")
        if drafter_id is not None and drafter_id not in profiles.drafters:
            failures.append(f"COMPOSE_REGISTRY[{name!r}].drafter references unknown `{drafter_id}`")
        model = profiles.models.get(entry.get("model"))
        if model and entry.get("weights_variant") not in model.weights:
            failures.append(
                f"COMPOSE_REGISTRY[{name!r}].weights_variant references unknown "
                f"`{entry.get('weights_variant')}` for {model.id}"
            )
        if "default_port" not in entry:
            failures.append(f"COMPOSE_REGISTRY[{name!r}] missing default_port")
        if "gpu_assignment_mode" not in entry:
            failures.append(f"COMPOSE_REGISTRY[{name!r}] missing gpu_assignment_mode")

    if failures:
        msg = "cross-reference validation failed:\n  " + "\n  ".join(failures)
        _logger().error(msg)
        raise CrossReferenceError(msg)


def load_profiles(root: Path = PROFILE_ROOT) -> Profiles:
    """Load profile YAML files and validate all cross-references."""

    log = _logger()
    root = Path(root)
    profiles = Profiles(
        hardware=_load_dir(root, "hardware", _hardware),
        models=_merge_models(root),
        workloads=_load_dir(root, "workloads", _workload),
        # Local first, core second: core wins a collision (same precedence as
        # the registry — a user cannot redefine a shipped engine out from under us).
        # engines/_archived/ loads with them (EngineProfile.archived).
        engines={**_load_local_engines(root), **_load_engines(root)},
        drafters=_load_dir(root, "drafters", _drafter),
        calibration=_load_dir(root, "calibration", _calibration),
    )
    _validate_cross_refs(profiles)

    cal_counts = ", ".join(f"{model}={len(cal.rows)}" for model, cal in sorted(profiles.calibration.items()))
    log.info(
        "Loaded %d profiles from %s",
        len(profiles.hardware) + len(profiles.models) + len(profiles.workloads)
        + len(profiles.engines) + len(profiles.drafters) + len(profiles.calibration),
        root,
    )
    log.info(
        "  hardware: %d, models: %d, workloads: %d, engines: %d, drafters: %d",
        len(profiles.hardware),
        len(profiles.models),
        len(profiles.workloads),
        len(profiles.engines),
        len(profiles.drafters),
    )
    log.info("  calibration rows: %s", cal_counts)
    log.info("  compose_registry entries: %d", len(COMPOSE_REGISTRY))
    return profiles


def archived_engine_violations(profiles: Profiles, registry: Optional[dict] = None) -> list[str]:
    """One line per non-deprecated slug whose engine is archived (engines/_archived/).

    Archiving is for engines no live slug runs: a deprecated slug may keep one (it
    launches by name with --force), anything else must move to a live engine or the
    profile must come back to engines/. Not checked at load time, so a local slug on
    a rig keeps launching; test-archived-engines.sh holds the curated catalog to it."""
    registry = registry if registry is not None else get_registry()
    out = []
    for slug, entry in sorted(registry.items()):
        engine = profiles.engines.get(entry.get("engine"))
        if engine is not None and engine.archived and entry.get("status") != "deprecated":
            out.append(f"{slug}: status {entry.get('status')!r} on archived engine "
                       f"{engine.id} ({ARCHIVED_ENGINES_SUBDIR}/{engine.id}.yml)")
    return out


def _merge_models(root: Path) -> dict[str, Any]:
    """Core models + the LOCAL layer: models.d profiles and extends.d additions.

    C4-rev: the gitignored layer's models.d profiles merge in so every profile
    consumer (diagnose-profile, the weights catalog, registry-emit's model facet)
    sees community models. ⚠️ CORE WINS a models.d id collision. This used to merge
    local LAST, so a models.d/<core-id>.yml silently replaced the curated profile;
    only the registry loader's core-collision refusal kept that from happening, and
    a profile file with no registry row slipped past it. To attach local slugs to a
    curated model, use extends.d/<core-id>.yml (local_extensions.py), which can
    only ADD weights variants and valid_tp values. A broken extension raises, like
    a broken core or local profile (a half-loaded catalog is worse than a failure).
    """
    from . import local_extensions as _ext

    core = _load_dir(root, "models", _model)
    local = _load_local_models(root)
    clash = sorted(set(core) & set(local))
    if clash:
        _logger().warning(
            "profiles-local/models.d redefines core model(s) %s: IGNORED, the curated "
            "profile wins. To add a local variant of a curated model, use "
            "profiles-local/extends.d/<id>.yml.", clash,
        )
    merged = {**core, **{k: v for k, v in local.items() if k not in core}}
    repo_root = Path(root).parents[2]
    for path in _ext.extension_paths(repo_root):
        data = _load_yaml(path)
        target = data.get("extends") if isinstance(data, dict) else None
        try:
            ext = _ext.validate(
                data, path, core_model_ids=core,
                core_weights=(core[target].weights if target in core else None),
                allowed_variant_keys=WEIGHTS_VARIANT_KEYS,
            )
        except _ext.ExtensionError as exc:
            raise ProfileError(str(exc)) from exc
        base = core[ext["extends"]]
        tp = tuple(base.valid_tp) + tuple(x for x in ext["valid_tp_add"] if x not in base.valid_tp)
        merged[base.id] = replace(
            base,
            weights={**base.weights, **_normalize_weights(ext["weights"])},
            valid_tp=tp,
        )
    return merged


def _load_local_models(root: Path) -> dict[str, Any]:
    """C4-rev: the LOCAL layer's model profiles (scripts/lib/profiles-local/models.d/).

    Loaded with the SAME schema/factory as core models; an invalid local
    profile raises loudly like a broken core one (a half-loaded catalog is
    worse than a failure). Absent layer → {} (pristine checkout unchanged)."""
    local_dir = Path(root).parent / "profiles-local" / "models.d"
    if not local_dir.is_dir():
        return {}
    return _load_dir(local_dir, ".", _model)


def _load_local_engines(root: Path) -> dict[str, Any]:
    """The LOCAL layer's engine profiles (scripts/lib/profiles-local/engines.d/).

    #1202: a user running their OWN engine build — a fork of something we ship,
    or something we have never seen — could register a model whose `engine`
    referenced nothing, and cross-reference validation refused it *after* the
    write. Engines were core-only while models beside them already merged a local
    layer; this closes that asymmetry.

    Same schema/factory as core engines. What failed a local profile before the
    nested engine schema still fails it (unknown top-level / lineage / effort keys,
    a missing required field); the nested-key, `type` and `stability` checks only
    WARN for a local profile until the next minor release (_check_engine_schema).
    Absent layer → {} (pristine checkout unchanged). Core wins a collision,
    matching the registry's precedence: a user cannot silently redefine a shipped
    engine."""
    local_dir = Path(root).parent / "profiles-local" / "engines.d"
    if not local_dir.is_dir():
        return {}
    return _load_dir(local_dir, ".", _engine)


def _cudagraph_mode(hardware: list[HardwareProfile]) -> Optional[str]:
    if not hardware:
        return None
    rank = {"full": 0, "partial": 1, "enforce-eager": 2, "enforce-eager-required": 2}
    return max((hw.cudagraph for hw in hardware), key=lambda mode: rank.get(mode, 0))


def resolve_kv_format(workload: WorkloadProfile, hardware: list[HardwareProfile]) -> str:
    if not hardware:
        return "bf16"
    if workload.priorities.get("max_ctx") == "high":
        context = "long_context"
    elif workload.priorities.get("concurrency") == "high":
        context = "multi_stream"
    else:
        context = "balanced"

    candidates = [hw.kv_format_default.get(context) for hw in hardware]
    if len(set(candidates)) == 1 and candidates[0]:
        return candidates[0]
    if all("fp8_e5m2" in hw.supported_kv_formats for hw in hardware):
        return "fp8_e5m2"
    return "bf16"


def resolve_weights_variant(model: ModelProfile, engine: EngineProfile, explicit: Optional[str] = None) -> str:
    if explicit is not None:
        return explicit
    default = model.default_weight_variant
    default_format = model.weights.get(default, {}).get("format")
    if default_format in engine.supported_weight_formats:
        return default

    status_rank = {"production": 0, "experimental": 1, "historical": 2}
    variants = sorted(
        model.weights.items(),
        key=lambda item: (status_rank.get(item[1].get("status"), 99), list(model.weights).index(item[0])),
    )
    for name, meta in variants:
        if meta.get("format") in engine.supported_weight_formats:
            return name
    return default


def compatible_kv_formats(hardware: list[HardwareProfile], engine: EngineProfile) -> list[str]:
    supported = set(engine.supported_kv_formats)
    for hw in hardware:
        supported &= set(hw.supported_kv_formats)
    return sorted(supported)


def valid_tp_values(model: ModelProfile, world_size: int) -> list[int]:
    return [tp for tp in model.valid_tp if tp > 0 and world_size % tp == 0]


def compatible_drafters(
    model: ModelProfile,
    engine: EngineProfile,
    profiles: Optional[Profiles] = None,
) -> list[DrafterProfile]:
    profiles = profiles or load_profiles()
    out = []
    for drafter_id in model.compatible_drafters:
        drafter = profiles.drafters[drafter_id]
        if drafter.spec_method not in engine.supported_drafters:
            continue
        engine_type = drafter.engine_compat.get("engine_type")
        if engine_type and engine_type != engine.type:
            continue
        out.append(drafter)
    return out


def compatible_engines(
    hardware: list[HardwareProfile],
    model: ModelProfile,
    profiles: Optional[Profiles] = None,
    include_archived: bool = False,
) -> list[EngineProfile]:
    profiles = profiles or load_profiles()
    out = []
    for engine in profiles.engines.values():
        if engine.archived and not include_archived:
            continue
        if any(hw.sm < engine.min_sm for hw in hardware):
            continue
        if engine.type == "vllm" and model.requires_genesis and not engine.required_genesis:
            continue
        if model.family not in engine.supported_model_families:
            continue
        out.append(engine)
    return out


def _kv_calc_weights_variant(model: ModelProfile, variant: str) -> str:
    # Intel AutoRound INT8 (W8A16) — ~half the bf16 footprint. Keyed on the
    # variant (not family) so gemma4-unified's single-card int8 path resolves to
    # kv-calc's int8 weight size instead of the bf16 fallback (was a false FAIL).
    if variant == "autoround-int8":
        return "int8"
    if model.family == "gemma4-swa-dense":
        if variant == "awq":
            return "awq"
        if variant == "bf16":
            return "bf16"
        return "int4"
    if model.family == "gemma4-swa-moe":
        if variant == "awq":
            return "awq"
        return "int4"
    if model.family == "qwen3-next-moe":
        if variant == "gptq_int4":
            return "gptq"
        return "default"
    return "default"


def _drafter_gb(drafter: Optional[DrafterProfile]) -> float:
    if drafter is None:
        return 0.0
    return float(_number_or_none(drafter.vram_footprint_gb) or 0.0)


def _run_kv_calc(
    *,
    model: ModelProfile,
    drafter: Optional[DrafterProfile],
    kv_format: str,
    max_ctx: int,
    max_num_seqs: int,
    tp: int,
    mem_util: float,
    vram_gb: float,
    weights_variant: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    args = [
        "bash",
        str(REPO_ROOT / "tools/kv-calc.py"),
        "--model",
        model.id,
        "--kv-format",
        kv_format,
        "--max-ctx",
        str(max_ctx),
        "--max-num-seqs",
        str(max_num_seqs),
        "--tp",
        str(tp),
        "--mem-util",
        str(mem_util),
        "--vram",
        str(vram_gb),
        "--weights-variant",
        _kv_calc_weights_variant(model, weights_variant),
        "--json",
    ]
    if drafter and drafter.spec_method in {"mtp", "mtp_assistant"}:
        args.append("--mtp")
    else:
        args.append("--no-mtp")
    drafter_gb = _drafter_gb(drafter)
    if drafter_gb:
        args.extend(["--drafter-gb", str(drafter_gb)])

    proc = subprocess.run(args, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    if not proc.stdout.strip():
        return None, f"kv-calc.py produced no JSON (exit {proc.returncode}): {proc.stderr.strip()}"
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return None, f"kv-calc.py produced invalid JSON: {exc}: {proc.stdout[:200]}"
    if proc.returncode not in (0, 1):
        return data, f"kv-calc.py failed with exit {proc.returncode}: {proc.stderr.strip()}"
    return data, None


def fits(
    hardware: list[HardwareProfile],
    model: ModelProfile,
    workload: WorkloadProfile,
    engine: EngineProfile,
    drafter: Optional[DrafterProfile] = None,
    *,
    tp: int = 1,
    pp: int = 1,
    kv_format: Optional[str] = None,
    max_ctx: Optional[int] = None,
    max_num_seqs: Optional[int] = None,
    mem_util: Optional[float] = None,
    weights_variant: Optional[str] = None,
    nvlink_active: bool = False,
    requires_nvlink: bool = False,
    required_engine_features: Optional[list[str]] = None,
    required_sm: Optional[float] = None,
    supported_sm: Optional[list[float]] = None,
    project_vram: bool = True,
) -> FitsResult:
    start = time.monotonic()
    reasons: list[str] = []
    notes: list[str] = []
    passed: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    kv_projection: Optional[dict[str, Any]] = None
    kv_calc_invoked = False

    def ok(cid: str) -> None:
        passed.append(cid)

    def fail(cid: str, reason: str) -> None:
        failed.append(cid)
        reasons.append(f"{cid}: {reason}")

    def skip(cid: str, note: str) -> None:
        skipped.append(cid)
        notes.append(note)

    required_engine_features = list(required_engine_features or [])
    world_size = tp * pp
    effective_kv = kv_format or resolve_kv_format(workload, hardware)
    effective_mem_util = mem_util if mem_util is not None else min((hw.mem_util_safe for hw in hardware), default=None)
    effective_max_ctx = max_ctx if max_ctx is not None else model.max_ctx_supported
    effective_max_num_seqs = max_num_seqs if max_num_seqs is not None else int(workload.defaults.get("max_num_seqs", 1))
    effective_weights = resolve_weights_variant(model, engine, weights_variant)
    homogeneous = len({hw.id for hw in hardware}) <= 1
    topology_class = classify_hardware_topology(hardware) if hardware else None
    bottleneck = min((hw.vram_gb for hw in hardware), default=None)
    effective_cudagraph = _cudagraph_mode(hardware)

    if not homogeneous and hardware:
        smallest = min(hardware, key=lambda hw: hw.vram_gb)
        notes.append(f"Heterogeneous GPU set; bottleneck is {smallest.id} ({smallest.vram_gb:g} GB)")
        notes.append("Power-cap settings are not unified; tune per card")
        if tp > 1:
            notes.append("Tensor parallel on heterogeneous cards wastes VRAM on larger cards")
    if pp > 1:
        notes.append("Pipeline parallel (PP>1) is allowed but layer split is not benchmarked on this stack")

    if len(hardware) != world_size:
        fail("C1", f"tp={tp} * pp={pp} = {world_size} != {len(hardware)} cards selected")
    else:
        ok("C1")

    engine_tp = engine.valid_tp_by_family.get(model.family)
    if engine_tp:
        if tp not in engine_tp:
            fail("C2", f"tp={tp} not in engine {engine.id}'s valid_tp_by_family.{model.family} "
                       f"{list(engine_tp)} for {model.id}")
        else:
            ok("C2")
    elif tp not in model.valid_tp:
        fail("C2", f"tp={tp} not in model.valid_tp {list(model.valid_tp)} for {model.id}")
    else:
        ok("C2")

    min_sm = max(float(engine.min_sm), float(required_sm or engine.min_sm))
    low_sm = [hw for hw in hardware if hw.sm < min_sm]
    unsupported_sm = [hw for hw in hardware if supported_sm is not None and hw.sm not in supported_sm]
    if low_sm:
        fail("C3", f"engine/compose requires sm >= {min_sm:g}; below floor: " + ", ".join(f"{hw.id}=sm_{hw.sm:g}" for hw in low_sm))
    elif unsupported_sm:
        fail("C3", f"compose supports only SM {supported_sm}; unsupported: " + ", ".join(f"{hw.id}=sm_{hw.sm:g}" for hw in unsupported_sm))
    else:
        ok("C3")

    if effective_kv not in engine.supported_kv_formats:
        fail("C4", f"kv_format={effective_kv} not in {engine.id}.supported_kv_formats {list(engine.supported_kv_formats)}")
    else:
        ok("C4")

    # fp8_e4m3 KV runs on Ampere (sm_86) ONLY for fp8-weights checkpoints: those route
    # to FlashInfer (native fp8 storage on Ampere), whereas non-fp8 weights (e.g. Gemma
    # W4A16) route to Triton, whose fp8e4nv path needs SM89+. `weights_variant` is a
    # validated proxy for that backend split — Qwen fp8 dual/multi-max WORK on the 3090
    # (#594: boot/decode/NIAH/quality/soak all green), while gemma-4-31b + fp8_e4m3 FAILS
    # at KV-init on the same sm_86/v0.24.0 stack (learnings/gemma-4-31b.md 2026-07-01).
    # So bypass the hardware supported_kv_formats gate for fp8_e4m3 + fp8/nvfp4-weights on
    # sm>=8.6 without listing fp8_e4m3 in the Ampere profile (keeps Gemma correctly
    # rejected). See docs/DTYPE_MATRIX.md. Caveat: a future Gemma-*fp8-weights* checkpoint
    # would route to Triton and still fail — this proxy would wrongly allow it; revisit then.
    # nvfp4 weights added 2026-07-13 (#686): tess/qwen NVFP4 run e4m3 KV via FlashInfer
    # on sm_86 — live-validated (A0 8-pack on 2x3090, BENCHMARKS) — while gemma stays rejected.
    # Qwen3-Next family added 2026-07-14: autoround-int4 weights + e4m3 KV ALSO route to
    # FlashInfer on sm_86 (live-verified — dual-fast + 35b-a3b-dual boot: block_size 1600/2096,
    # FlashInfer selected, coherent). The backend split is model-driven (DeltaNet hybrid attn),
    # NOT weight-variant-driven, so key on family here — gemma (gemma4-swa-dense) stays on
    # Triton → correctly rejected regardless of weight variant. See docs/DTYPE_MATRIX.md.
    # bf16/fp16 (full-precision) weights added 2026-07-14: no W4A16 quant kernel to force
    # Triton, so fp8_e4m3 KV routes to FlashInfer on sm_86 — live-verified on vibethinker-3b
    # (bf16 Qwen2-dense: FlashInfer selected, coherent). Only gemma-style W4A16 on a non-
    # qwen3-next family still routes to Triton → stays correctly rejected.
    # qwen35-dense family added 2026-07-17: same DeltaNet-hybrid attention class as
    # qwen3-next (the family label predates the hybrid correction) — Tess-4-27B AutoRound
    # W4A16 + e4m3 KV live-validated on 2x3090 sm_86 @262K (rebench-full: verify-stress
    # 8/8 incl. NIAH ceiling ladder, soak PASS, 8-pack both legs). FlashInfer path.
    # `dense` family added 2026-10-26: a standard GQA decoder (head_dim 128) takes FlashInfer on
    # sm_86 whatever its weights — the Triton fallback that rejects Gemma W4A16 is head-dim
    # driven, not quant driven. Live-verified on nanbeige4.3-33b (AutoRound W4A16, TP=2, vLLM
    # v0.32.0): "Using FLASHINFER attention backend out of potential backends: ['FLASHINFER',
    # 'TRITON_ATTN']", fp8_e4m3 KV pool 207,616 tokens, verify-full all pass.
    _fp8w_ampere_kv = effective_kv == "fp8_e4m3" and (
        str(effective_weights or "").startswith(("fp8", "nvfp4", "bf16", "fp16"))
        or model.family.startswith(("qwen3-next", "qwen35"))
        or model.family == "dense"
    )
    # qwen4exp (Qwen3.8-Flash-Next) added 2026-10-18: its QSA attention kernel is Triton and
    # fails to compile fp8e4nv below SM89, so vllm/qwen38-flash-next-dual mounts the
    # qwen4exp-qsa-fp8kv-ampere overlay (e4m3 decoded in registers), measured on sm_80
    # (2x CMP 170HX: verify-full + verify-stress PASS, club-3090#1736). That compose is the
    # only vLLM path for this family, so the family key is the proxy for the overlay; the
    # overlay also targets sm_86, hence the sm_80 floor here.
    _fp8_ampere_floor = 8.0 if (effective_kv == "fp8_e4m3" and model.family == "qwen4exp") else 8.6
    _fp8w_ampere_kv = _fp8w_ampere_kv or _fp8_ampere_floor == 8.0
    # vllm-inkling added 2026-11-21: its image (models/inkling-2-mini/vllm-inkling/image/) converts E4M3 in
    # software on sm_8x (Triton has no fp8e4nv below SM89), validated on a 3090 through switch.sh on the pinned
    # image 2026-11-22 (one card at 180K, FP8 KV pool 187,450 tokens, verify-full + verify-stress all pass).
    # Keyed on the ENGINE, not the family: the image is what makes it work, and stock vLLM gates Inkling's FP8
    # KV to SM12x. (Its weights key, nvfp4-mxfp8, also matches the nvfp4 prefix above, whose FlashInfer
    # rationale doesn't apply to this model.)
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "vllm-inkling")
    # strata-maya's maya-ik2 (Inkling-2-Mini, Project Maya v1.1.72 on) added 2026-11-23: its own CUDA kernels keep the
    # cache in E4M3 bytes on every card (IK2_KV=fp8, Maya's default: src/ik2/ik2_main.cu), validated on a 3090 through
    # switch.sh. Keyed on the engine AND the family: Maya's other engines (maya, maya-ds4, maya-mm3, maya-hy4) keep
    # their own KV formats and claim no FP8.
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "strata-maya"
                                          and model.family == "inkling2-loop-moe")
    # strata's strata-inkling (Inkling-2-Mini) added 2026-11-29: `--kv fp8` (kv_fmt 1) keeps the cache in E4M3 bytes
    # and converts them in the engine's own code on every card (the 0.2.23 binary names the format fp8_e4m3, has
    # ink2::fp8_e4m3_to_f32 and no E5M2), validated on a 3090 through switch.sh 2026-11-28 (verify-full + verify-stress
    # all pass). Keyed on the engine AND the family: Strata's Qwen engine has no FP8 KV.
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "strata"
                                          and model.family == "inkling2-loop-moe")
    # qengine's Qwen4-35B-A3B (QEngine 1.7.0 on: libqflash_q35.so, its Flash-Next engine built with this model's
    # dimensions) added 2026-12-05: QEngine's own CUDA kernels keep the attention KV in E4M3 bytes on sm_86, as on
    # Flash-Next (whose family passes above for vLLM's reason), validated on a 3090 through switch.sh 2026-12-05 (both
    # qengine/qwen4-35b-a3b-* slugs, verify-full all pass). Keyed on the engine AND the family: no other engine in the
    # catalog claims FP8 KV for qwen4-moe.
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "qengine"
                                          and model.family == "qwen4-moe")
    # vllm-qwen4 (vLLM's day-0 Qwen4 image, vllm-project/vllm#71659) added 2026-12-06: its QSA FP8 path stores the KV
    # as uint8 and decodes the bytes below SM89, validated on a 3090 2026-12-04 (verify-stress to 183.5K) and through
    # switch.sh on the catalogued compose. Keyed on the engine AND the family: the image is what makes it work.
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "vllm-qwen4"
                                          and model.family == "qwen4-moe")
    # qengine's NemoChonk-Nano-95B-A7B (QEngine 2.6.0 on: libqmistral5.so, its Mistral 5 engine) added 2026-12-21: the
    # engine's own CUDA kernels keep the K/V rows as E4M3 bytes with an E8M0 scale per 32 values and decode them on
    # sm_86 (src/models/mistral5/kernels/kv.cuh at v2.6.0: 528 bytes a row against 1,024 in bf16), built and measured by
    # upstream on RTX 3090s only. Keyed on the engine AND the family: no other engine in the catalog claims FP8 KV for
    # nemochonk-moe.
    _fp8w_ampere_kv = _fp8w_ampere_kv or (effective_kv == "fp8_e4m3" and engine.id == "qengine"
                                          and model.family == "nemochonk-moe")
    unsupported_hw = [
        hw.id for hw in hardware
        if effective_kv not in hw.supported_kv_formats
        and not (_fp8w_ampere_kv and hw.sm >= _fp8_ampere_floor)
    ]
    if unsupported_hw:
        fail("C5", f"kv_format={effective_kv} not supported by hardware: {', '.join(unsupported_hw)}")
    else:
        ok("C5")

    if engine.type == "vllm" and model.requires_genesis and not engine.required_genesis:
        fail("C6", f"{model.id}.requires_genesis=true; engine {engine.id}.required_genesis=false")
    else:
        ok("C6")

    if drafter is None:
        ok("C7")
        ok("C8")
        ok("C9")
    else:
        if drafter.spec_method not in engine.supported_drafters:
            fail("C7", f"drafter {drafter.id} has spec_method={drafter.spec_method}; {engine.id}.supported_drafters={list(engine.supported_drafters)} excludes it")
        else:
            ok("C7")
        if model.id not in drafter.model_compat:
            fail("C8", f"drafter {drafter.id}.model_compat={list(drafter.model_compat)} excludes {model.id}")
        else:
            ok("C8")
        engine_type = drafter.engine_compat.get("engine_type")
        if engine_type and engine_type != engine.type:
            fail("C9", f"drafter {drafter.id}.engine_compat.engine_type={engine_type}; selected engine type is {engine.type}")
        else:
            ok("C9")

    if model.family not in engine.supported_model_families:
        fail("C10", f"engine {engine.id} supported_model_families={list(engine.supported_model_families)} excludes {model.family}")
    else:
        ok("C10")

    if effective_max_ctx > model.max_ctx_supported:
        fail("C11", f"max_ctx={effective_max_ctx} > model.max_ctx_supported={model.max_ctx_supported}")
    else:
        ok("C11")

    if requires_nvlink and not nvlink_active:
        fail("C13", "compose requires active NVLink, but nvlink_active=false")
    elif requires_nvlink and any(not hw.nvlink_capable for hw in hardware):
        fail("C13", "compose requires NVLink, but not all selected cards are NVLink-capable")
    else:
        ok("C13")

    weight_meta = model.weights.get(effective_weights)
    # qengine × qwen4-moe × autoround, added 2026-12-07: QEngine's image reads only its own layout, but the
    # qengine/qwen4-35b-a3b-*-autoround composes convert the AutoRound export at their first start
    # (models/qwen4-35b-a3b/qengine/patches/qengine-convert/, QEngine's converter + bpx03/QEngine#76). Keyed on the
    # engine, the family AND the format, so no other model reaches QEngine with AutoRound weights through it (the 27B
    # would need QEngine's own importer, which no slug runs).
    _converted_at_start = (engine.id == "qengine" and model.family == "qwen4-moe"
                           and (weight_meta or {}).get("format") == "autoround")
    if weight_meta is None:
        fail("C14", f"weights_variant={effective_weights} not in model.weights {list(model.weights)}")
    elif weight_meta.get("format") not in engine.supported_weight_formats and not _converted_at_start:
        fail(
            "C14",
            f"model.weights.{effective_weights}.format={weight_meta.get('format')} not in "
            f"{engine.id}.supported_weight_formats {list(engine.supported_weight_formats)}",
        )
    else:
        ok("C14")

    missing_features = [feature for feature in required_engine_features if not engine.features.get(feature)]
    if missing_features:
        fail("C15", f"engine {engine.id} does not satisfy required features {missing_features}")
    else:
        ok("C15")

    if failed:
        skip("C12", "KV projection not run; resolve fast-constraint failures first.")
    elif not project_vram:
        skipped.append("C12")
        notes.append("KV projection skipped because project_vram=false")
    elif engine.type != "vllm":
        skipped.append("C12")
        notes.append("KV projection not available for non-vLLM engines")
    elif not model.kv_calc_supported:
        skipped.append("C12")
        notes.append(f"KV projection skipped: {model.id} not yet wired into tools/kv-calc.py")
    else:
        kv_calc_invoked = True
        if effective_mem_util is None or bottleneck is None:
            fail("C12", "cannot run KV projection without mem_util and bottleneck VRAM")
        else:
            kv_projection, err = _run_kv_calc(
                model=model,
                drafter=drafter,
                kv_format=effective_kv,
                max_ctx=effective_max_ctx,
                max_num_seqs=effective_max_num_seqs,
                tp=tp,
                mem_util=effective_mem_util,
                vram_gb=bottleneck,
                weights_variant=effective_weights,
            )
            if err:
                fail("C12", err)
            else:
                kv_projection = dict(kv_projection or {})
                kv_projection.setdefault("confidence", "HIGH")
                for note in kv_projection.get("notes", []):
                    notes.append(f"kv-calc: {note}")
                verdict = kv_projection.get("verdict")
                if verdict == "FAIL" and pp > 1:
                    kv_projection["verdict"] = "TIGHT"
                    kv_projection["confidence"] = "PP_ESTIMATE"
                    notes.append(
                        "PP>1 is not modelled by kv-calc; demoted C12 FAIL to advisory TIGHT "
                        "because per-card weights are conservatively over-counted"
                    )
                    ok("C12")
                elif verdict == "FAIL":
                    fail("C12", f"KV projection verdict FAIL: predicted total {kv_projection.get('total_gb')} GB/card > budget {kv_projection.get('budget_gb')} GB")
                else:
                    ok("C12")

    if topology_class is None:
        skip("C16", "Topology advisory not run; no hardware profiles provided.")
    else:
        ok("C16")
        advisory = TOPOLOGY_ADVISORY.get(topology_class)
        if advisory:
            notes.append(f"C16 topology={topology_class.value}: {advisory}")

    diagnostics = {
        "constraints_evaluated": list(CONSTRAINT_IDS),
        "constraints_passed": passed,
        "constraints_failed": failed,
        "constraints_skipped": skipped,
        "kv_calc_invoked": kv_calc_invoked,
        "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
    }
    return FitsResult(
        valid=not reasons,
        reasons=reasons,
        notes=notes,
        recommended_kv_format=effective_kv,
        effective_mem_util=effective_mem_util,
        effective_max_ctx=effective_max_ctx,
        effective_max_num_seqs=effective_max_num_seqs,
        effective_cudagraph_mode=effective_cudagraph,
        world_size=world_size,
        bottleneck_vram_gb=bottleneck,
        homogeneous=homogeneous,
        topology_class=topology_class,
        kv_projection=kv_projection,
        weights_variant=effective_weights,
        diagnostics=diagnostics,
    )


def from_compose_name(
    name: str,
    hardware: list[HardwareProfile],
    nvlink_active: bool,
    profiles: Optional[Profiles] = None,
    *,
    project_vram: bool = True,
) -> FitsResult:
    profiles = profiles or load_profiles()
    _reg = get_registry()
    if name not in _reg:
        return FitsResult(
            valid=False,
            reasons=[f"unknown compose `{name}`. Available composes: {', '.join(_reg)}"],
            diagnostics={
                "constraints_evaluated": [],
                "constraints_passed": [],
                "constraints_failed": [],
                "constraints_skipped": list(CONSTRAINT_IDS),
                "kv_calc_invoked": False,
                "elapsed_ms": 0.0,
            },
        )
    entry = _reg[name]
    drafter = profiles.drafters[entry["drafter"]] if entry.get("drafter") else None
    result = fits(
        hardware=hardware,
        model=profiles.models[entry["model"]],
        workload=profiles.workloads[entry["workload"]],
        engine=profiles.engines[entry["engine"]],
        drafter=drafter,
        tp=entry["tp"],
        pp=entry.get("pp", 1),
        kv_format=entry["kv_format"],
        max_ctx=entry["max_ctx"],
        max_num_seqs=entry["max_num_seqs"],
        mem_util=entry.get("mem_util"),
        weights_variant=entry["weights_variant"],
        nvlink_active=nvlink_active,
        requires_nvlink=bool(entry.get("requires_nvlink", False)),
        required_engine_features=list(entry.get("required_engine_features", [])),
        # fallback_sm (weight-only fallback floor, e.g. NVFP4→Marlin W4A16 @7.5)
        # replaces required_sm as the HARD floor when present — the C3 gate then
        # admits fallback-band hardware (sm_86 live-confirmed 2026-07-11).
        required_sm=entry.get("fallback_sm") or entry.get("required_sm"),
        supported_sm=entry.get("supported_sm"),
        project_vram=project_vram,
    )
    result.compose_name = name
    return result


def to_compose_name(
    model: ModelProfile,
    engine: EngineProfile,
    drafter: Optional[DrafterProfile],
    kv_format: str,
    tp: int,
    pp: int,
    *,
    workload: WorkloadProfile,
    weights_variant: str,
    nvlink_active: bool = False,
    max_ctx: Optional[int] = None,
    max_num_seqs: Optional[int] = None,
) -> Optional[str]:
    drafter_id = drafter.id if drafter else None
    for name, entry in COMPOSE_REGISTRY.items():
        if entry["model"] != model.id:
            continue
        if entry["engine"] != engine.id:
            continue
        if entry.get("drafter") != drafter_id:
            continue
        if entry["kv_format"] != kv_format:
            continue
        if entry["tp"] != tp or entry.get("pp", 1) != pp:
            continue
        if entry["workload"] != workload.id:
            continue
        if entry["weights_variant"] != weights_variant:
            continue
        if max_ctx is not None and entry["max_ctx"] != max_ctx:
            continue
        if max_num_seqs is not None and entry["max_num_seqs"] != max_num_seqs:
            continue
        if entry.get("requires_nvlink", False) and not nvlink_active:
            continue
        return name
    return None


def calibration_status(profiles: Profiles, compose_name: str, hardware: list[HardwareProfile], max_ctx: Optional[int] = None) -> tuple[str, Optional[dict[str, Any]]]:
    entry = get_registry().get(compose_name)
    if not entry:
        return "predicted", None
    cal = profiles.calibration.get(entry["model"])
    if not cal:
        return "predicted", None
    vram = min((hw.vram_gb for hw in hardware), default=None)
    for row in cal.rows:
        if row.get("status") != "active":
            continue
        if row.get("compose") != compose_name:
            continue
        if vram is not None and float(row.get("vram_gb", -1)) != float(vram):
            continue
        ctx_override = row.get("ctx_override")
        if ctx_override is not None and max_ctx is not None and int(ctx_override) != int(max_ctx):
            continue
        return "verified", row
    return "predicted", None


def _dummy_instance_result(reason: str) -> FitsResult:
    return FitsResult(
        valid=False,
        reasons=[reason],
        diagnostics={
            "constraints_evaluated": [],
            "constraints_passed": [],
            "constraints_failed": [],
            "constraints_skipped": list(CONSTRAINT_IDS),
            "kv_calc_invoked": False,
            "elapsed_ms": 0.0,
        },
    )


def validate_estate(
    instances: list[InstanceSpec],
    hardware: list[HardwareProfile],
    profiles: Profiles,
    nvlink_active: bool,
    nvlink_pairs: Optional[list[tuple[int, int]]] = None,
) -> EstateResult:
    start = time.monotonic()
    per_instance: dict[str, FitsResult] = {}
    failures: list[str] = []
    notes: list[str] = []
    passed: list[str] = []
    failed: list[str] = []

    claimed: dict[int, list[str]] = {}
    ports: dict[int, list[str]] = {}
    normalized_pairs = {tuple(sorted(pair)) for pair in (nvlink_pairs or [])}

    for inst in instances:
        for idx in inst.gpu_indices:
            claimed.setdefault(idx, []).append(inst.name)
        ports.setdefault(inst.port, []).append(inst.name)

        bad_indices = [idx for idx in inst.gpu_indices if idx < 0 or idx >= len(hardware)]
        if bad_indices:
            per_instance[inst.name] = _dummy_instance_result(
                f"instance {inst.name} references GPU indices outside rig: {bad_indices}"
            )
            continue
        selected = [hardware[idx] for idx in inst.gpu_indices]
        per_instance[inst.name] = from_compose_name(
            inst.compose_name,
            hardware=selected,
            nvlink_active=nvlink_active,
            profiles=profiles,
        )

    e1_failures = []
    for idx, names in sorted(claimed.items()):
        if idx < 0 or idx >= len(hardware):
            e1_failures.append(f"GPU index {idx} is outside rig size {len(hardware)}")
        if len(names) > 1:
            e1_failures.append(f"GPU {idx} claimed by {', '.join(names)}")
    if e1_failures:
        failures.extend(f"E1: {msg}" for msg in e1_failures)
        failed.append("E1")
    else:
        passed.append("E1")

    passed.append("E2")
    notes.append("E2 no-op: all v0.7.0 compose entries use contiguous exclusive GPU assignment")

    e3_failures = []
    for inst in instances:
        entry = get_registry().get(inst.compose_name, {})
        if not entry.get("requires_nvlink"):
            continue
        pair = tuple(sorted(inst.gpu_indices))
        if nvlink_active and len(pair) == 2 and normalized_pairs and pair not in normalized_pairs:
            e3_failures.append(
                f"instance {inst.name} uses {inst.compose_name} on GPUs {pair}, not in nvlink_pairs={sorted(normalized_pairs)}"
            )
        if nvlink_active and len(pair) != 2:
            e3_failures.append(f"instance {inst.name} requires one NVLink pair but has GPUs {pair}")
        if nvlink_active and normalized_pairs:
            for nv_pair in normalized_pairs:
                if set(pair) & set(nv_pair) and not set(nv_pair).issubset(set(pair)):
                    e3_failures.append(f"instance {inst.name} splits NVLink pair {nv_pair}")
    if e3_failures:
        failures.extend(f"E3: {msg}" for msg in e3_failures)
        failed.append("E3")
    else:
        passed.append("E3")

    e4_failures = [f"port {port} claimed by {', '.join(names)}" for port, names in sorted(ports.items()) if len(names) > 1]
    if e4_failures:
        failures.extend(f"E4: {msg}" for msg in e4_failures)
        failed.append("E4")
    else:
        passed.append("E4")

    if any(not result.valid for result in per_instance.values()):
        notes.append("One or more estate instances failed per-instance fits() validation")

    diagnostics = {
        "constraints_evaluated": list(ESTATE_CONSTRAINT_IDS),
        "constraints_passed": passed,
        "constraints_failed": failed,
        "constraints_skipped": [],
        "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
    }
    return EstateResult(
        valid=not failures and all(result.valid for result in per_instance.values()),
        per_instance=per_instance,
        cross_instance_failures=failures,
        notes=notes,
        diagnostics=diagnostics,
    )
