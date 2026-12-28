#!/usr/bin/env python3
"""Weight download recipe reader for shell callers.

The source of truth is ``scripts/lib/profiles/models/*.yml``. This module is
intentionally thin: it prints shell-safe ``KEY=VALUE`` lines for setup.sh and
preflight.sh, and exits non-zero if Python/PyYAML is unavailable so preflight
can fall back to a generic missing-model hint.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover - exercised by shell fallback tests
    yaml = None  # type: ignore[assignment]


PROFILE_ROOT = Path(__file__).resolve().parent


ALIASES = {
    "qwen3.6-27b:autoround_int4": ("qwen3.6-27b", "autoround-int4"),
    "qwen3.6-27b:nvfp4": ("qwen3.6-27b", "nvfp4"),
    "qwen3.6-27b:gguf_q4km": ("qwen3.6-27b", "unsloth-q4km"),
    "qwen3.6-27b:gguf_iq4ks": ("qwen3.6-27b", "ubergarm-iq4ks"),
    "qwen3.6-27b:carnice_bf16mtp": ("qwen3.6-27b", "carnice-bf16mtp"),
    "qwen3.6-27b:qwopus_bf16mtp": ("qwen3.6-27b", "qwopus-bf16mtp"),
    "qwen3.6-35b-a3b:autoround_int4": ("qwen3.6-35b-a3b", "autoround-int4"),
    "qwen3.6-35b-a3b:nvfp4": ("qwen3.6-35b-a3b", "nvfp4"),
    "agents-a1:fp8_dynamic": ("agents-a1", "fp8-dynamic"),
    "gemma-4-31b:autoround_int4": ("gemma-4-31b", "autoround-int4"),
    "gemma-4-26b-a4b:autoround_int4_mixed": ("gemma-4-26b-a4b", "autoround-int4-mixed"),
    "gemma-4-26b-a4b:awq_compressed_tensors": ("gemma-4-26b-a4b", "awq"),
    "qwen3.6-27b-autoround-int4": ("qwen3.6-27b", "autoround-int4"),
    "qwen3.6-27b-nvfp4": ("qwen3.6-27b", "nvfp4"),
    "Qwen3.6-27B-NVFP4": ("qwen3.6-27b", "nvfp4"),
    "qwen3.6-27b-dflash": ("qwen3.6-27b", "dflash"),
    "qwen3.8-27b-dflash2": ("qwen3.8-27b", "dflash2"),
    "qwen3.8-27b-mmproj-f16": ("qwen3.8-27b", "gguf_mmproj_f16"),
    "qwen3.6-27b-prism-eagle3": ("qwen3.6-27b", "prism_eagle3"),
    "qwen3.6-27b-mtp-head": ("qwen3.6-27b", "mtp_head"),
    "qwen3.6-27b-gguf-q4km": ("qwen3.6-27b", "unsloth-q4km"),
    "qwen3.6-27b-mmproj-f16": ("qwen3.6-27b", "gguf_mmproj_f16"),
    "qwen3.6-27b-gguf-iq4ks": ("qwen3.6-27b", "ubergarm-iq4ks"),
    "qwen3.6-35b-a3b-autoround-int4": ("qwen3.6-35b-a3b", "autoround-int4"),
    "qwen3.6-35b-a3b-nvfp4": ("qwen3.6-35b-a3b", "nvfp4"),
    "Qwen3.6-35B-A3B-NVFP4": ("qwen3.6-35b-a3b", "nvfp4"),
    "Agents-A1-FP8-dynamic": ("agents-a1", "fp8-dynamic"),
    "gemma-4-31b-autoround-int4": ("gemma-4-31b", "autoround-int4"),
    "gemma-4-31b-it-AWQ-4bit": ("gemma-4-31b", "awq"),
    "gemma-4-31b-it-assistant": ("gemma-4-31b", "assistant"),
    "gemma-4-31b-it-dflash": ("gemma-4-31b", "dflash"),
    "gemma-4-26b-a4b-autoround-int4-mixed": ("gemma-4-26b-a4b", "autoround-int4-mixed"),
    "gemma-4-26b-a4b-awq-4bit": ("gemma-4-26b-a4b", "awq"),
    "gemma-4-26b-a4b-it-assistant": ("gemma-4-26b-a4b", "assistant"),
    "carnice-v2-27b-int4-recipe-d-bf16mtp": ("qwen3.6-27b", "carnice-bf16mtp"),
    "qwopus3.6-27b-int4-recipe-d-bf16mtp": ("qwen3.6-27b", "qwopus-bf16mtp"),
}


def _die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def _require_yaml() -> None:
    if os.environ.get("CLUB3090_WEIGHTS_READER_DISABLE") == "1":
        _die("weight reader disabled", 2)
    if yaml is None:
        _die("PyYAML unavailable", 2)


def _load_models() -> dict[str, dict[str, Any]]:
    """Every model profile: the curated set, plus the LOCAL layer.

    The local layer was invisible here, and this module feeds `enrich_weights`,
    which is what fills c3's provider and GB columns — so a model a user
    registered showed a blank provider and no size no matter what its profile
    said. Curated wins a collision, matching compose_registry's core-wins rule
    (a local id colliding with core is refused at load anyway, so this is
    belt-and-braces rather than a live case). A broken/absent local layer is not
    an error: this must never take the curated listing down.
    """
    _require_yaml()
    out: dict[str, dict[str, Any]] = {}
    local_dir = PROFILE_ROOT.parent / "profiles-local" / "models.d"
    for root in (local_dir, PROFILE_ROOT / "models"):   # core LAST → core wins
        try:
            paths = sorted(root.glob("*.yml")) if root.is_dir() else []
        except OSError:
            continue
        for path in paths:
            try:
                with path.open("r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
            except (OSError, yaml.YAMLError):
                continue
            model_id = str(data.get("id") or path.stem)
            out[model_id] = data
    # LOCAL extensions of core models (extends.d/<core-id>.yml, local_extensions.py):
    # additive weights variants a local slug attaches with. Applied to the core
    # entry so the variant gets its provider / size like any other. A broken or
    # non-additive extension is SKIPPED with a warning here: this listing must
    # never go down for a local file (compat.load_profiles raises on it instead).
    # weights.py runs as a SCRIPT (setup.sh, preflight.sh, c3's `weights.py list`),
    # where the package import fails but this file's own dir is sys.path[0].
    try:
        from scripts.lib.profiles import local_extensions as _ext
    except ImportError:
        try:
            import local_extensions as _ext  # type: ignore[no-redef]
        except ImportError:  # pragma: no cover
            _ext = None
    if _ext is not None:
        core_ids = set()
        try:
            core_ids = {p.stem for p in (PROFILE_ROOT / "models").glob("*.yml")}
        except OSError:
            pass
        for path in _ext.extension_paths(PROFILE_ROOT.parents[2]):
            try:
                with path.open("r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                target = data.get("extends") if isinstance(data, dict) else None
                ext = _ext.validate(data, path, core_model_ids=core_ids,
                                    core_weights=(out.get(target) or {}).get("weights"))
            except (OSError, yaml.YAMLError, _ext.ExtensionError) as exc:
                print(f"[weights] skipping local extension: {exc}", file=sys.stderr)
                continue
            out[ext["extends"]] = _ext.merge_model_dict(out[ext["extends"]], ext)
    return out


def _label(model: dict[str, Any], variant: str, meta: dict[str, Any]) -> str:
    display = model.get("display_name") or model.get("id")
    kind = str(meta.get("kind") or "weights")
    return f"{display} {kind} ({variant})"


def _recipe(model_id: str, variant: str,
            models: dict[str, dict[str, Any]] | None = None) -> dict[str, str]:
    models = models if models is not None else _load_models()
    model = models.get(model_id)
    if not model:
        _die(f"unknown model: {model_id}")
    weights = model.get("weights") or {}
    meta = weights.get(variant)
    if not isinstance(meta, dict):
        alias = ALIASES.get(f"{model_id}:{variant}") or ALIASES.get(variant)
        if alias and alias[0] == model_id:
            variant = alias[1]
            meta = weights.get(variant)
    if not isinstance(meta, dict):
        _die(f"unknown weight variant: {model_id}:{variant}")

    files = meta.get("files") or []
    if isinstance(files, str):
        files = [files]

    setup_env = str(meta.get("setup_env") or "")
    setup_weights_key = str(meta.get("setup_weights_key") or "")
    if not setup_env and setup_weights_key:
        setup_env = f"WEIGHTS={setup_weights_key}"
    if not setup_env and meta.get("hf_repo"):
        setup_env = f"WEIGHT_KEY={model_id}:{variant}"

    return {
        "WEIGHT_KEY": f"{model_id}:{variant}",
        "WEIGHT_VARIANT": variant,
        "WEIGHT_LABEL": _label(model, variant, meta),
        "WEIGHT_MODEL": model_id,
        "WEIGHT_ENGINE": str(meta.get("engine") or ""),
        "WEIGHT_KIND": str(meta.get("kind") or ""),
        "WEIGHT_REPO": str(meta.get("hf_repo") or ""),
        "WEIGHT_REVISION": str(meta.get("revision") or ""),
        "WEIGHT_SUBDIR": str(meta.get("local_subdir") or meta.get("path") or ""),
        "WEIGHT_FILES": " ".join(str(f) for f in files),
        "WEIGHT_VERIFY_GLOB": str(meta.get("verify_glob") or "*.safetensors"),
        # Declared on-disk footprint in GiB. setup.sh sizes its disk preflight
        # from this instead of a fixed constant — a hardcoded requirement is
        # simultaneously too small for a 151 GiB model (it passes, then the
        # download fills the volume) and too large when nothing needs fetching.
        "WEIGHT_SIZE_GB": str(meta.get("size_gb") or ""),
        "WEIGHT_SETUP_MODEL": model_id,
        "WEIGHT_SETUP_ENV": setup_env,
        "WEIGHT_MANUAL_NOTE": str(meta.get("manual_note") or ""),
        # A script beside this one that setup.sh runs on the downloaded folder.
        "WEIGHT_EXTRA_FETCH": str(meta.get("extra_fetch") or ""),
    }


def _resolve_key(key: str) -> tuple[str, str]:
    if ":" in key:
        model_id, variant = key.split(":", 1)
        return model_id, variant
    if key in ALIASES:
        return ALIASES[key]
    models = _load_models()
    matches: list[tuple[str, str]] = []
    for model_id, model in models.items():
        for variant, meta in (model.get("weights") or {}).items():
            if key == meta.get("path") or key == meta.get("local_subdir"):
                matches.append((model_id, variant))
    if len(matches) == 1:
        return matches[0]
    _die(f"unknown weight key: {key}")


def _lookup_path(rel: str, model_hint: str | None = None,
                 models: dict[str, dict[str, Any]] | None = None) -> tuple[str, str]:
    rel = rel.split(" (", 1)[0].strip()
    rel = rel.removeprefix("./").removeprefix("/")
    rel = rel.removeprefix("models/")
    rel = rel.removeprefix("root/.cache/huggingface/")
    rel = rel.removeprefix("/root/.cache/huggingface/")
    if rel.endswith("/config.json"):
        rel = rel[: -len("/config.json")]
    rel = rel.split(":", 1)[0]

    # Several entries can share one download dir (`local_subdir`): the three Maya quants
    # under glm-5.3-flash-maya-gguf/, the unsloth UD-* quants of one model, a main
    # artifact and the drafter shipped inside it. Matching on that dir alone tied them,
    # and the tie went to the alphabetically LAST variant, so preflight told a Maya-L
    # user to download Maya-S. Each entry also knows a more specific dir of its own —
    # its `path` and the dir its `files` live in — and the longest of those that
    # contains `rel` decides. An exact file match beats any dir.
    #
    # Two models can also declare the same dir: the DFlash2 drafter is a weights entry of
    # both qwen3.8-27b and thinkingcap-qwen3.8-27b. That tie went to the alphabetically
    # last model, so a Qwen3.8-27B slug's fetch ran ThinkingCap's setup, which then said
    # "ThinkingCap downloaded" and suggested an SGLang ThinkingCap slug (#1742). The
    # caller's model (`--model`, from the compose's models/<id>/ dir) now breaks it.
    models = models if models is not None else _load_models()
    matches: list[tuple[int, int, int, str, str]] = []
    # Entries whose dir sits BELOW `rel`, for the parent-mount fallback further down.
    below: list[tuple[int, int, str, str]] = []
    for model_id, model in models.items():
        own = 1 if model_hint and model_id == model_hint else 0
        for variant, meta in (model.get("weights") or {}).items():
            subdir = str(meta.get("local_subdir") or meta.get("path") or "")
            if not subdir:
                continue
            files = meta.get("files") or []
            if isinstance(files, str):
                files = [files]
            exact_files = {f"{subdir}/{name}" for name in files}
            dirs = {subdir}
            if meta.get("path"):
                dirs.add(str(meta["path"]).strip("/"))
            if exact_files:
                files_dir = os.path.dirname(os.path.commonprefix(sorted(exact_files)) + "x") \
                    if len(exact_files) == 1 else os.path.commonpath(sorted(exact_files))
                if files_dir == subdir or files_dir.startswith(f"{subdir}/"):
                    dirs.add(files_dir)
            # On an equal match a model's own weights beat the companions (a drafter or a
            # vision projector) that share their dir.
            primary = 0 if meta.get("kind") in ("draft", "mmproj") else 1
            if rel in exact_files:
                matches.append((len(rel) + 1000, primary, own, model_id, variant))
                continue
            hit = [len(d) for d in dirs if rel == d or rel.startswith(f"{d}/")]
            if hit:
                matches.append((max(hit), primary, own, model_id, variant))
            elif any(d.startswith(f"{rel}/") for d in dirs):
                below.append((own, primary, model_id, variant))
    if matches:
        *_, model_id, variant = sorted(matches, reverse=True)[0]
        return model_id, variant
    # A compose can mount the dir ABOVE the weights: HyperQwen mounts
    # qwen3.8-27b-hyperqwen/ because its prepare step writes a "-fast" copy next to
    # Qwen3.8-27B-W4A16-AutoRound/ inside it. No entry is that dir, so preflight found
    # no recipe and never offered the 19 GB base (#1742). Take the one entry below it,
    # preferring the caller's model and then main weights over companions; if that
    # still leaves several, say there is no recipe rather than guess one.
    for want_own in (1, 0):
        for want_primary in (1, 0):
            pool = [b for b in below if b[0] >= want_own and b[1] >= want_primary]
            if len(pool) == 1:
                return pool[0][2], pool[0][3]
    _die(f"no recipe for path: {rel}")


def lookup_many(items: list[tuple[str, str | None]]) -> list[tuple[dict[str, str], dict[str, Any]] | None]:
    """`lookup` for many mounted paths in one process: [(rel, model_hint)] →
    [(recipe, raw weights entry) | None], in order.

    The same `_lookup_path` + `_recipe` as the CLI, over ONE load of the profiles
    (each CLI call re-reads every model YAML). scripts/weights.sh (#1814) maps
    every slug's mounts to folders through this, so a removal and a launch's
    preflight agree on which recipe a path belongs to. ``None`` = no recipe.
    """
    _require_yaml()
    models = _load_models()
    out: list[tuple[dict[str, str], dict[str, Any]] | None] = []
    for rel, hint in items:
        try:
            model_id, variant = _lookup_path(rel, hint, models)
            recipe = _recipe(model_id, variant, models)
        except SystemExit:
            out.append(None)
            continue
        meta = (models.get(recipe["WEIGHT_MODEL"]) or {}).get("weights", {}).get(
            recipe["WEIGHT_VARIANT"]) or {}
        out.append((recipe, meta if isinstance(meta, dict) else {}))
    return out


def _print_env(recipe: dict[str, str]) -> None:
    for key in sorted(recipe):
        print(f"{key}={shlex.quote(recipe[key])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_entry = sub.add_parser("entry")
    p_entry.add_argument("key")
    p_entry.add_argument("variant", nargs="?")
    p_lookup = sub.add_parser("lookup")
    p_lookup.add_argument("path")
    # The model whose compose mounts the path; breaks a tie between models that share
    # a dir. An id that isn't a model just matches nothing.
    p_lookup.add_argument("--model", default=None)
    # `list --json` — batch static weights metadata for every (model, variant)
    # with a local_subdir, for the TUI's download-state join (it stats the dirs
    # itself against its configured model dir).  Pure profile read, no FS check.
    p_list = sub.add_parser("list")
    p_list.add_argument("--json", action="store_true")
    # `catalog --json` — the setup.sh front door's single derivation source
    # (contract C2): per model, the resolved default weight key plus the
    # optional `setup:` dispatch policy from the profile YAML. Pure profile
    # read — no FS checks, no network. Same _require_yaml contract as `list`.
    p_catalog = sub.add_parser("catalog")
    p_catalog.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "list":
        import json as _json

        rows: list[dict[str, Any]] = []
        for model_id, model in _load_models().items():
            for variant, meta in (model.get("weights") or {}).items():
                if not isinstance(meta, dict):
                    continue
                subdir = str(meta.get("local_subdir") or meta.get("path") or "")
                if not subdir:
                    continue
                rows.append(
                    {
                        "model": model_id,
                        "variant": variant,
                        "subdir": subdir,
                        "hf_repo": str(meta.get("hf_repo") or ""),
                        "size_gb": meta.get("size_gb"),
                        "verify_glob": str(meta.get("verify_glob") or "*.safetensors"),
                        "status": str(meta.get("status") or ""),
                        "kind": str(meta.get("kind") or ""),
                    }
                )
        print(_json.dumps(rows))
        return 0

    if args.cmd == "catalog":
        import json as _json

        rows: list[dict[str, Any]] = []
        for model_id, model in _load_models().items():
            setup = model.get("setup") or {}
            if not isinstance(setup, dict):
                setup = {}
            default_variant = model.get("default_weight_variant") or ""
            primary = str(setup.get("primary") or default_variant)
            weights = model.get("weights") or {}
            default_meta = weights.get(default_variant)
            rows.append(
                {
                    "id": model_id,
                    "display_name": str(model.get("display_name") or model_id),
                    "default_key": f"{model_id}:{primary}" if primary else "",
                    "aliases": dict(setup.get("weights_aliases") or {}),
                    "alias_extras": {
                        k: [str(x) for x in (v or [])]
                        for k, v in (setup.get("alias_extras") or {}).items()
                    },
                    "always_draft": str(setup.get("always_draft") or ""),
                    "assistant_draft": str(setup.get("assistant_draft") or ""),
                    "dflash": str(setup.get("dflash") or ""),
                    "vision": str(setup.get("vision") or ""),
                    "prism_eagle3": str(setup.get("prism_eagle3") or ""),
                    "size_gb": (default_meta or {}).get("size_gb")
                    if isinstance(default_meta, dict)
                    else None,
                }
            )
        print(_json.dumps({"models": rows}))
        return 0

    if args.cmd == "entry":
        if args.variant:
            model_id, variant = args.key, args.variant
        else:
            model_id, variant = _resolve_key(args.key)
    else:
        model_id, variant = _lookup_path(args.path, args.model)

    _print_env(_recipe(model_id, variant))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
