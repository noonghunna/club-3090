#!/usr/bin/env python3
"""Community-loop completion: export what a contributor validated in the LOCAL
layer as a ready-to-commit CORE PR bundle.

The local layer (``scripts/lib/profiles-local/``, gitignored) is where a slug is
staged and validated before it is offered to the curated catalog. This tool reads
it and writes, into an OUTPUT directory (default ``/tmp``), what the PR needs,
translated to the CORE layout. The spec says what to export:

``{"model_id": "<id>"}`` for a model that only the local layer has (case 3 in
docs/ADDING_MODELS.md → "Which case is this?"):

    <out>/models/<id>.yml                       the ModelProfile (models.d/<id>.yml)
    <out>/models/<id>/<engine-dir>/compose/<topology>/<quant>/<serving>.yml
    <out>/registry-entry.yaml                   the registry ENTRY FILE
    <out>/baselines-snippet.yaml                a boot_verified: entry per new slug, to fill
                                                in and paste into baselines.yml
    <out>/PR_BODY.md                            .github/PULL_REQUEST_TEMPLATE/slug.md, filled in

``{"model_id": "<id>"}`` for a CURATED model the local layer attaches slugs to
(cases 1 and 2). The attaching takes an ``extends.d/<id>.yml``
(local_extensions.py), which holds any new weights variants:

    <out>/models/<id>/<engine-dir>/compose/…    one per slug
    <out>/registry-entry.yaml
    <out>/weights-snippet-<id>.yaml             only the NEW variants the slugs use
    <out>/PR_BODY.md                            slug.md, with case 1 or 2 ticked per slug

``{"engine_id": "<id>"}`` for an engine only the local layer has
(``engines.d/``, docs/ADDING_ENGINES.md):

    <out>/scripts/lib/profiles/engines/<id>.yml
    plus the composes, entries and weights snippets of the engine's slugs on
    curated models (its first slugs); slugs on local models are left out, since
    a new model goes in its own PR after the engine's
    <out>/PR_BODY.md                            engine.md, filled in

An optional ``"slugs": [...]`` limits the export to those slugs.

The catalog is DATA (registry.yaml; compose_registry.py is the loader shim), so
the registry artifact is an entry FILE, merged on the PR branch with the command
inside it. Nothing in THIS repo is touched: the export writes only under --out.

Where things land in core. An engine's composes go in the directory core already
uses for that engine id (``vllm-stable`` → ``vllm/``), and its slugs keep the
prefix core uses there; an engine core doesn't have yet keeps the directory the
local layer used. A relative mount is copied as written when it resolves from
the core location; one written for the local layer's depth (three directories
deeper) is re-pointed at the same target and reported, never silently.

``--apply --into <checkout>`` (maintainer-gated: C3_ALLOW_CORE_PROMOTE=1) also
puts the bundle into another club-3090 checkout, on the PR branch: the new files,
registry-entry.yaml merged with the command inside it (run in that checkout), the
weights snippet added to the curated model profile as text (its comments stay).
It refuses this same checkout (the local copies would then define each new
variant twice), a target with uncommitted changes, and anything already there;
checks that the target's catalog loads, puts the target back if not, and runs
the fast catalog guards there. --dry-run prints what it would change.

Refusals (exit 3, nothing written): what a maintainer would bounce the PR for,
the required catalog rules (catalog_rules.py; --network adds the Hugging Face
download and the anonymous image pull, and for a new model the profile's dims vs
its config.json: check-model-facts.py --strict), and anything that would overwrite
curated content. ``--check`` validates and writes nothing; ``--dry-run`` prints
the plan and writes nothing.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

# Repo-root default: this file lives at <root>/scripts/lib/profiles/export_pr.py.
_DEFAULT_ROOT = Path(__file__).resolve().parents[3]

_REGISTRY_YAML_REL = "scripts/lib/profiles/registry.yaml"
_CORE_MODELS_REL = "scripts/lib/profiles/models"
_CORE_ENGINES_REL = "scripts/lib/profiles/engines"
_LOCAL_DIR_REL = "scripts/lib/profiles-local"
_LOCAL_MODELS_REL = f"{_LOCAL_DIR_REL}/models.d"
_LOCAL_EXTENDS_REL = f"{_LOCAL_DIR_REL}/extends.d"
_LOCAL_ENGINES_REL = f"{_LOCAL_DIR_REL}/engines.d"
_LOCAL_COMPOSES_REL = f"{_LOCAL_DIR_REL}/composes"
_LOCAL_REGISTRY_REL = f"{_LOCAL_DIR_REL}/registry.local.json"
_TEMPLATES_REL = ".github/PULL_REQUEST_TEMPLATE"
_LOCAL_SLUG_PREFIX = "local/"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_MODEL_ID_RE = _ID_RE

EXIT_COLLISION = 3   # refusal — nothing written
EXIT_INTERNAL = 2
_CORE_GATE_ENV = "C3_ALLOW_CORE_PROMOTE"   # --apply writes a curated catalog (promote.py's gate)

NEW_MODEL, CORE_MODEL = "new-model", "core-model"


class Refusal(Exception):
    """A bad-shape / incomplete-id refusal → exit 3, nothing written."""


class TemplateDrift(Exception):
    """A PR template no longer has a line this tool fills → exit 2."""


def _info(msg: str) -> None:
    print(f"[export-pr] {msg}")


def _git(target: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(target), *args], capture_output=True, text=True,
                          encoding="utf-8")


def _is_real_str(v: Any) -> bool:
    """A filled-in human value — not empty, not a leftover ``<...>`` scaffold
    placeholder."""
    return isinstance(v, str) and bool(v.strip()) and "<" not in v


def registry_module(root: Path):
    """Import the TARGET repo's compose_registry (the loader surface) — used
    BOTH for the ``_entry`` dry-wrap validation and for rendering the entry
    file with the loader's own YAML-subset emitters (never a second writer
    that can drift)."""
    sys.path.insert(0, str(root))
    try:
        import scripts.lib.profiles.compose_registry as reg_mod  # noqa: E402
    except Exception as exc:  # pragma: no cover - import failure surfaced later
        raise Refusal(f"compose_registry.py did not import: {exc}")
    return reg_mod


def _catalog_rules():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import catalog_rules
    finally:
        sys.path.pop(0)
    return catalog_rules


def _model_facts():
    sys.path.insert(0, str(_DEFAULT_ROOT))
    try:
        from scripts.lib.profiles import model_facts
    finally:
        sys.path.pop(0)
    return model_facts


def _yaml():
    try:
        import yaml  # noqa: E402
    except Exception as exc:  # pragma: no cover - env guard
        raise Refusal(f"PyYAML unavailable, cannot validate the profile: {exc}")
    return yaml


def _load_yaml(path: Path) -> dict:
    try:
        data = _yaml().safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise Refusal(f"unreadable: {path}: {exc}")
    except Exception as exc:
        raise Refusal(f"{path} does not parse as YAML: {exc}")
    if not isinstance(data, dict):
        raise Refusal(f"{path}: expected a YAML mapping")
    return data


def _local_registry(root: Path) -> dict:
    reg_path = root / _LOCAL_REGISTRY_REL
    if not reg_path.exists():
        return {}
    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refusal(f"{reg_path} is unreadable: {exc}")
    if not isinstance(raw, dict):
        raise Refusal(f"{reg_path}: expected a JSON object of {{slug: kwargs}}")
    return raw


def _refuse_local_namespace(entries: list[dict]) -> None:
    for e in entries:
        if str(e["slug"]).startswith(_LOCAL_SLUG_PREFIX):
            # #1205 inverted this condition (the prefix went from REQUIRED to
            # REFUSED) but left the old wording, so the message said "lacks the
            # 'local/' namespace" about a slug that plainly had it. Say what
            # actually happened, and name the fix.
            raise Refusal(
                f"registry slug {e['slug']!r} uses the {_LOCAL_SLUG_PREFIX!r} "
                "namespace, which was removed — local slugs are '<engine>/<name>' "
                f"(provenance is the 'origin' field). Re-register it as "
                f"'<engine>/{str(e['slug'])[len(_LOCAL_SLUG_PREFIX):]}'."
            )


def _select(entries: list[dict], slugs: Optional[list[str]], what: str) -> list[dict]:
    if slugs is None:
        return entries
    have = {e["slug"] for e in entries}
    unknown = [s for s in slugs if s not in have]
    if unknown:
        raise Refusal(f"spec.slugs {unknown} are not local slugs of {what} "
                      f"(it has: {sorted(have) or 'none'})")
    return [e for e in entries if e["slug"] in slugs]


def load_local_state(root: Path, mid: str, slugs: Optional[list[str]] = None) -> dict:
    """Read EVERYTHING the export needs for one model from the LOCAL layer (disk
    truth, not the scaffold preview). A model only the local layer has is case 3;
    a curated model with local slugs attached through extends.d is cases 1 and 2.
    Raises Refusal when there is nothing to export."""
    profile_path = root / _LOCAL_MODELS_REL / f"{mid}.yml"
    core_path = root / _CORE_MODELS_REL / f"{mid}.yml"
    raw = _local_registry(root)
    entries = [{"slug": slug, "kwargs": (kwargs or {})} for slug, kwargs in raw.items()
               if isinstance(kwargs, dict) and kwargs.get("model") == mid]
    reg_name = Path(_LOCAL_REGISTRY_REL).name
    if profile_path.exists():
        try:
            profile_text = profile_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise Refusal(f"unreadable: {profile_path}: {exc}")
        state = {"kind": NEW_MODEL, "model_id": mid, "profile_path": profile_path,
                 "profile_text": profile_text, "profile": _load_yaml(profile_path)}
    elif core_path.exists():
        ext_path = root / _LOCAL_EXTENDS_REL / f"{mid}.yml"
        ext = _load_yaml(ext_path) if ext_path.exists() else {}
        state = {"kind": CORE_MODEL, "model_id": mid, "core_profile": _load_yaml(core_path),
                 "extension": ext, "extension_path": ext_path}
        if not entries:
            raise Refusal(
                f"{mid} is a curated model and no {reg_name} entries attach a slug to "
                f"it — there is nothing local to export. A slug on a curated model "
                f"needs {_LOCAL_EXTENDS_REL}/{mid}.yml and a local registry entry "
                f"(docs/ADDING_MODELS.md → the local layer)."
            )
    else:
        raise Refusal(f"no LOCAL model profile: {profile_path}, and {mid!r} is not a "
                      "curated model either — nothing to export")
    if not entries:
        raise Refusal(
            f"no {reg_name} entries reference model {mid!r} — "
            "promote it into the LOCAL layer first (c3 ⑤ Promote)"
        )
    _refuse_local_namespace(entries)
    state["entries"] = _select(entries, slugs, mid)
    return state


def load_local_engine(root: Path, eid: str, slugs: Optional[list[str]] = None) -> dict:
    """The local engine profile and the local slugs that run on it, grouped by
    model. Slugs on curated models travel with the engine PR; slugs on local
    models need their own (case 3) PR after it."""
    rules = _catalog_rules()
    engines = rules._engine_index(root)
    found = engines.get(eid)
    if found and found[2]:
        raise Refusal(f"engine {eid!r} is already curated ({found[1].name}) — "
                      "nothing local to export")
    if not found:
        raise Refusal(f"no local engine profile with id {eid!r} in {_LOCAL_ENGINES_REL}/")
    profile, path, _ = found
    core_file = root / _CORE_ENGINES_REL / f"{eid}.yml"
    if core_file.exists():
        raise Refusal(f"{_CORE_ENGINES_REL}/{eid}.yml already exists in the curated catalog; "
                      "the export would overwrite it")
    raw = _local_registry(root)
    on_engine = [{"slug": s, "kwargs": kw} for s, kw in raw.items()
                 if isinstance(kw, dict) and kw.get("engine") == eid]
    _refuse_local_namespace(on_engine)
    on_engine = _select(on_engine, slugs, f"engine {eid}")
    models: dict[str, list[str]] = {}
    left_out: list[str] = []
    for e in on_engine:
        mid = str(e["kwargs"].get("model") or "")
        if (root / _CORE_MODELS_REL / f"{mid}.yml").exists():
            models.setdefault(mid, []).append(e["slug"])
        else:
            left_out.append(e["slug"])
    states = [load_local_state(root, mid, sl) for mid, sl in sorted(models.items())]
    return {"engine_id": eid, "path": path, "text": path.read_text(encoding="utf-8"),
            "profile": profile, "states": states, "left_out": sorted(left_out)}


# ── where core keeps things ─────────────────────────────────────────────────

def _layout(reg_mod) -> tuple[dict[str, set], dict[str, set]]:
    """engine id → {(compose dir, slug prefix)}, compose dir → {slug prefix}, from the
    curated registry (core_layout.py, shared with catalog.sh register)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import core_layout
    finally:
        sys.path.pop(0)
    return core_layout.engine_layout(reg_mod.COMPOSE_REGISTRY)


def _local_compose_parts(slug: str, cpath: str) -> tuple[str, str, str]:
    """composes/<model>/<engine-dir>/compose/<rest> → (model, engine-dir, rest)."""
    rel = cpath[len(_LOCAL_COMPOSES_REL):].lstrip("/") if cpath.startswith(
        f"{_LOCAL_COMPOSES_REL}/") else ""
    parts = rel.split("/")
    if len(parts) < 4 or parts[2] != "compose":
        raise Refusal(f"{slug}: compose_path {cpath!r} is not "
                      f"{_LOCAL_COMPOSES_REL}/<model>/<engine-dir>/compose/…")
    return parts[0], parts[1], "/".join(parts[3:])


def core_compose_rel(reg_mod, slug: str, kwargs: dict) -> str:
    """The CORE path for a local compose: models/<model>/<engine-dir>/compose/…,
    in the directory core keeps this engine's composes, and only for a slug whose
    prefix core uses there."""
    mid = str(kwargs.get("model"))
    seg, local_dir, rest = _local_compose_parts(slug, str(kwargs.get("compose_path") or ""))
    if seg != mid:
        raise Refusal(f"{slug}: its compose sits under composes/{seg}/, but the entry's "
                      f"model is {mid!r}")
    engine = str(kwargs.get("engine"))
    prefix = slug.split("/", 1)[0]
    by_engine, by_dir = _layout(reg_mod)
    pairs = by_engine.get(engine, set())
    mismatch = (f"slug {slug!r} does not match the namespace implied by its compose "
                "path")
    if pairs:
        dirs = sorted({d for d, _ in pairs})
        if local_dir in dirs:
            core_dir = local_dir
        elif local_dir in by_dir:
            raise Refusal(f"{mismatch}: the compose sits in {local_dir}/, which core uses "
                          f"for other engines; {engine} composes live in "
                          f"{', '.join(d + '/' for d in dirs)}")
        elif len(dirs) == 1:
            core_dir = dirs[0]
        else:
            raise Refusal(f"{slug}: {engine} composes live in "
                          f"{', '.join(d + '/' for d in dirs)} in core; move the local "
                          "compose under the one it belongs to")
        want = sorted({p for d, p in pairs if d == core_dir})
        if prefix not in want:
            raise Refusal(f"{mismatch}: core slugs on {engine} in {core_dir}/ are "
                          f"{', '.join(p + '/…' for p in want)}")
    else:
        core_dir = local_dir
        if local_dir in by_dir and prefix not in by_dir[local_dir]:
            raise Refusal(f"{mismatch}: core slugs in {local_dir}/ are "
                          f"{', '.join(p + '/…' for p in sorted(by_dir[local_dir]))}")
    return f"models/{mid}/{core_dir}/compose/{rest}"


def _engine_types(root: Path) -> dict[str, str]:
    return {i: str(p.get("type") or "") for i, (p, _, _) in
            _catalog_rules()._engine_index(root).items()}


def translated_entry(state: dict, entry: dict, reg_mod=None, root: Optional[Path] = None) -> dict:
    """One LOCAL registry entry → its CORE ``_entry(...)`` kwargs (pure copy —
    the local JSON is never mutated)."""
    reg_mod = reg_mod or registry_module(root or _DEFAULT_ROOT)
    kw = dict(entry["kwargs"])
    kw["compose_path"] = core_compose_rel(reg_mod, str(entry["slug"]), kw)
    if not kw.get("kvcalc_key"):
        kw["kvcalc_key"] = "SKIP"  # non-vLLM default; vLLM was gated in completeness_gaps
    moved = (state.get("core_ports") or {}).get(str(entry["slug"]))
    if moved is not None:
        kw["default_port"] = moved  # assign_core_ports: out of the local band
    # PUBLISH IS NOT A RENAME (#1202 P3): local slugs already ARE
    # '<engine>/<name>', so the core slug is the slug the user has been running,
    # and every reference they hold survives publication.
    return {"slug": str(entry["slug"]), "kwargs": kw, "local_compose": entry["kwargs"]["compose_path"]}


# ── curated ports ───────────────────────────────────────────────────────────
# The curated catalog's ports are 8010-8299 (8010-8199 until #1839, when three were left free; 8200-8299
# held no slug or service then). 20200-20299 is the LOCAL layer's
# band (promote.py hands every local model 20200 + crc32(id) % 100), which is what
# lets a `git pull` of curated slugs never collide with a user's own. A local slug
# exported as it is carries that 202xx port into core and squats the band: #1668
# shipped bucko's slugs on 20240/20272 that way, and #1674's strata slugs came out
# on 20219/20291 until a local model hashed onto 20291 collided with one. So every
# exported slug whose port is outside the curated band, or already taken there,
# gets the lowest free curated port, and its compose's ${PORT:-N} moves with it.
CURATED_PORTS = range(8010, 8300)
LOCAL_PORTS = range(20200, 20300)

# The ports the repo's own services/ listen on are never handed out either: Open
# WebUI 8080, SearXNG 8088, the studio director 8090, ComfyUI 8188 and the studio
# sidecars 8189-8195 all sit inside the curated band. A slug there can't run beside
# them, and `gpu-mode.sh status` reads its port as theirs; #1674 put strata on
# ComfyUI's and the gallery's. They are read from the services themselves, in the
# three ways those declare a port, so a new service needs no list kept here.
_SERVICE_PORTS_COMPOSE = (
    # a published port: "8188:8188", "${OWUI_PORT:-8080}:8080", "127.0.0.1:4000:4000"
    re.compile(r'^\s*-\s*"?(?:[\d.]+:)?(?:\$\{[A-Za-z0-9_]+:-)?(\d{2,5})\}?:\d{2,5}', re.M),
    # a host-network service's own listen port: PORT=${STUDIO_ORCH_PORT:-8190}, --port ${X_PORT:-8090}
    re.compile(r'\$\{[A-Za-z0-9_]*PORT:-(\d{2,5})\}'),
)
# a server run on the host, with no compose: PORT = int(os.environ.get("STUDIO_PRODUCTION_PORT", "8195"))
_SERVICE_PORTS_PY = re.compile(r"""environ\.get\(\s*["'][A-Za-z0-9_]*PORT["']\s*,\s*["']?(\d{2,5})""")


def service_ports(root: Path) -> set[int]:
    """Every port the repo's services/ listen on (their composes and host-run servers)."""
    ports: set[int] = set()
    services = Path(root) / "services"
    for f in sorted(services.rglob("*")) if services.is_dir() else []:
        if not f.is_file() or "tests" in f.relative_to(services).parts:
            continue
        if f.name.startswith("docker-compose") and f.suffix in (".yml", ".yaml"):
            pats = _SERVICE_PORTS_COMPOSE
        elif f.suffix == ".py":
            pats = (_SERVICE_PORTS_PY,)
        else:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        for pat in pats:
            ports.update(int(n) for n in pat.findall(text))
    return ports


def assign_core_ports(reg_mod, model_states: list[dict], root: Optional[Path] = None
                      ) -> tuple[list[str], list[str]]:
    """Set state[\"core_ports\"] = {slug: new port} on every state, for the slugs
    that need one. Returns (notes, gaps); a full curated band is a gap."""
    curated = {int(e["default_port"]) for e in reg_mod.COMPOSE_REGISTRY.values()
               if str(e.get("default_port") or "").isdigit()}
    services = service_ports(root) if root is not None else set()
    taken = curated | services
    notes: list[str] = []
    gaps: list[str] = []
    for st in model_states:
        st["core_ports"] = {}
        for e in st["entries"]:
            port = e["kwargs"].get("default_port")
            if isinstance(port, int) and port in CURATED_PORTS and port not in taken:
                taken.add(port)
                continue
            new = next((p for p in CURATED_PORTS if p not in taken), None)
            if new is None:
                gaps.append(f"{e['slug']}: no free port left in the curated band "
                            f"{CURATED_PORTS.start}-{CURATED_PORTS.stop - 1}; extend CURATED_PORTS "
                            "in export_pr.py (and the band in docs/BRING_YOUR_OWN.md)")
                continue
            taken.add(new)
            st["core_ports"][str(e["slug"])] = new
            why = ("the local layer's 202xx band" if isinstance(port, int) and port in LOCAL_PORTS
                   else "outside the curated band" if port not in CURATED_PORTS
                   else "one the repo's own services listen on" if port in services
                   else "already a curated slug's" if port in curated
                   else "another exported slug's too")
            notes.append(f"{e['slug']}: port {port} is {why}; the curated slug gets {new}")
    return notes, gaps


_PORT_DEFAULT = re.compile(r"\$\{PORT:-(\d+)\}")


def move_compose_port(text: str, new: int) -> tuple[Optional[str], Optional[int]]:
    """(the compose with its ${PORT:-N} default set to new, the N it had), or
    (None, None) when it has no such default or several different ones, and the
    export refuses rather than guesses. The N can differ from the registry's port:
    a compose copied from a curated sibling keeps the sibling's."""
    found = {int(n) for n in _PORT_DEFAULT.findall(text)}
    if len(found) != 1:
        return None, None
    return _PORT_DEFAULT.sub(f"${{PORT:-{new}}}", text), found.pop()


# ── what a maintainer would bounce the PR for ───────────────────────────────

def _variant_gaps(where: str, w: Any) -> list[str]:
    """A weights variant the PR adds: setup.sh must be able to fetch it."""
    if not isinstance(w, dict):
        return [f"{where}: not a mapping"]
    gaps = []
    if not _is_real_str(w.get("hf_repo")):
        gaps.append(f"{where}: hf_repo must be a real Org/Repo")
    files = w.get("files")
    if not isinstance(files, list) or not files:
        gaps.append(f"{where}: files must be a non-empty list "
                    "(no files: = the WHOLE repo is fetched — ADDING_MODELS 'Two silent traps')")
    if str(w.get("format") or "") == "gguf" and not str(w.get("verify_glob") or "").strip():
        gaps.append(f"{where}: GGUF entries REQUIRE verify_glob ('*.gguf') — "
                    "the safetensors default matches nothing")
    return gaps


def _referenced_variants(kwargs: dict) -> list[str]:
    names = [str(kwargs.get("weights_variant") or "")]
    names += [str(c) for c in (kwargs.get("weights_companions") or [])]
    return [n for n in names if n]


def new_variants(state: dict) -> dict[str, dict]:
    """CORE_MODEL: the extension variants the exported slugs use (what the PR adds
    to models/<id>.yml). NEW_MODEL: none — the whole profile ships."""
    if state["kind"] != CORE_MODEL:
        return {}
    ext_w = state["extension"].get("weights") or {}
    used = {n for e in state["entries"] for n in _referenced_variants(e["kwargs"])}
    return {n: ext_w[n] for n in sorted(used) if n in ext_w}


def new_tp(state: dict) -> list[int]:
    """CORE_MODEL: tp values the slugs need that the curated valid_tp lacks."""
    if state["kind"] != CORE_MODEL:
        return []
    core = set(state["core_profile"].get("valid_tp") or [])
    add = set(state["extension"].get("valid_tp_add") or [])
    need = {int(e["kwargs"]["tp"]) for e in state["entries"]
            if isinstance(e["kwargs"].get("tp"), int)}
    return sorted(t for t in need if t not in core and t in add)


REQUIRED_KWARGS = (
    "model", "weights_variant", "workload", "engine", "kv_format", "tp",
    "max_ctx", "max_num_seqs", "compose_path", "default_port",
    "status",
)
# mem_util is the --gpu-memory-utilization / --mem-fraction-static the compose boots with,
# so only vLLM- and SGLang-type engines have one (launch_compat reads it for those). Every
# llama.cpp, exl3 and beellama entry in core carries None; requiring it everywhere refused
# every such export. Decided by the engine profile's declared `type`, like kvcalc_key below.
MEM_UTIL_TYPES = ("vllm", "sglang")


def completeness_gaps(root: Path, state: dict) -> list[str]:
    """Every reason a maintainer would bounce this PR — the REQUIRED core
    fields. Empty list == exportable."""
    gaps: list[str] = []
    mid = state["model_id"]

    if state["kind"] == NEW_MODEL:
        p = state["profile"]
        for key in ("display_name", "family"):
            if not _is_real_str(p.get(key)):
                gaps.append(
                    f"models/{mid}.yml: {key} must be a real value "
                    f"(got {p.get(key)!r} — fill it before exporting)"
                )
        weights = p.get("weights")
        if not isinstance(weights, dict) or not weights:
            gaps.append(f"models/{mid}.yml: weights must be a non-empty map")
            weights = {}
        dwv = p.get("default_weight_variant")
        if dwv not in weights:
            gaps.append(
                f"models/{mid}.yml: default_weight_variant {dwv!r} is not a weights key"
            )
        for name, w in sorted(weights.items()):
            gaps += _variant_gaps(f"weights.{name}", w)
    else:
        core_w = state["core_profile"].get("weights") or {}
        ext_w = state["extension"].get("weights") or {}
        for e in state["entries"]:
            for name in _referenced_variants(e["kwargs"]):
                if name not in core_w and name not in ext_w:
                    gaps.append(f"{e['slug']}: weights variant {name!r} is in neither "
                                f"models/{mid}.yml nor {_LOCAL_EXTENDS_REL}/{mid}.yml")
        for name, w in new_variants(state).items():
            gaps += _variant_gaps(f"{_LOCAL_EXTENDS_REL}/{mid}.yml: weights.{name}", w)

    reg_mod = registry_module(root)
    types = _engine_types(root)
    for e in state["entries"]:
        slug, kw = e["slug"], e["kwargs"]
        for key in REQUIRED_KWARGS:
            if kw.get(key) in (None, ""):
                gaps.append(f"{slug}: registry kwarg {key!r} is required")
        etype = types.get(str(kw.get("engine")))
        if etype in MEM_UTIL_TYPES and kw.get("mem_util") in (None, ""):
            gaps.append(f"{slug}: registry kwarg 'mem_util' is required on a {etype}-type engine "
                        "(the compose's --gpu-memory-utilization / --mem-fraction-static)")
        if slug in reg_mod.COMPOSE_REGISTRY:
            gaps.append(f"{slug}: the curated catalog already has this slug")
        cpath = str(kw.get("compose_path") or "")
        if not cpath:
            continue
        if not cpath.startswith(f"{_LOCAL_COMPOSES_REL}/"):
            gaps.append(
                f"{slug}: compose_path {cpath!r} does not live under "
                f"{_LOCAL_COMPOSES_REL}/"
            )
            continue
        comp_abs = root / cpath
        if not comp_abs.exists():
            gaps.append(f"{slug}: compose file missing on disk: {comp_abs}")
            continue
        try:
            comp_text = comp_abs.read_text(encoding="utf-8")
        except OSError as exc:
            gaps.append(f"{slug}: unreadable compose {comp_abs}: {exc}")
            continue
        if "# Profile (at-a-glance):" not in comp_text or "Status:" not in comp_text:
            gaps.append(
                f"{slug}: compose lacks the '# Profile (at-a-glance):' header "
                "with a 'Status:' line (test-compose-status-drift fails CI)"
            )
        # vLLM-type engines MUST carry a kvcalc_key (kv-calc projection); the
        # others legitimately default to "SKIP".
        if types.get(str(kw.get("engine"))) == "vllm" and not str(kw.get("kvcalc_key") or "").strip():
            gaps.append(
                f"{slug}: vLLM entries require kvcalc_key \"<model>:<profile>\" "
                "(kv-calc projection; llama-family may omit it → SKIP)"
            )

    # ── Dry-wrap the TRANSLATED kwargs exactly like the loader will — a kwarg
    # missing from _entry's signature (e.g. `pp`) or rejected by its
    # validation refuses HERE, before any bundle is written.
    if not gaps:
        for e in state["entries"]:
            t = translated_entry(state, e, reg_mod)
            if (root / t["kwargs"]["compose_path"]).exists():
                gaps.append(f"{e['slug']}: {t['kwargs']['compose_path']} already exists "
                            "in the curated catalog; the export would overwrite it")
            try:
                reg_mod._entry(**t["kwargs"])
            except TypeError as exc:
                gaps.append(f"{e['slug']}: not valid _entry kwargs: {exc}")
            except ValueError as exc:
                gaps.append(f"{e['slug']}: rejected by _entry: {exc}")
    return gaps


def engine_gaps(root: Path, eng: dict, *, network: bool) -> tuple[list[str], list, list[str]]:
    """(gaps, findings, still-to-do) for an engine export."""
    rules = _catalog_rules()
    eid, prof = eng["engine_id"], eng["profile"]
    gaps: list[str] = []
    sys.path.insert(0, str(root))
    try:
        from scripts.lib.profiles import compat  # noqa: E402
        # Validated as the file it becomes (engines/<id>.yml), not where it sits now:
        # the loader only warns about a local profile's nested keys, type and
        # stability, but refuses them in a curated one.
        compat._engine(prof, root / _CORE_ENGINES_REL / f"{eid}.yml")
    except Exception as exc:
        gaps.append(f"engines/{eid}.yml does not load: {exc}")
    finally:
        sys.path.pop(0)
    install = prof.get("install") or {}
    if install.get("method") != "docker_image":
        gaps.append(f"engines/{eid}.yml: install.method must be docker_image with the "
                    f"maintainer's image as install.spec (got {install.get('method')!r}; "
                    "catalog.sh register wrote `docker` before it learned this)")
    findings = rules.check_engine(root, eid, network=network)
    for f in rules.blocking(findings, network):
        hint = ""
        if f.rule == "engine-lineage":
            hint = (" — fill lineage: relation (stock | patched | derivative | fork | new), "
                    "base, base_version, source, source_ref (docs/ADDING_ENGINES.md → "
                    "CONTRACT — engine lineage)")
        gaps.append(f"engines/{eid}.yml: {f.rule}: {f.message}{hint}")
    todo: list[str] = []
    image_env = prof.get("image_env")
    if not image_env:
        todo.append("set `image_env` so the launchers inject install.spec, and allowlist it "
                    "in both launchers")
    else:
        for launcher, envs in rules.launcher_image_envs(root).items():
            if image_env not in envs:
                todo.append(f"add {image_env} to the case arm in "
                            f"`export_variant_engine_pin()` in {launcher}")
    if not eng["states"]:
        todo.append("an engine PR carries its first slugs: register one on a model we "
                    "serve and export again")
    if "(local" in str(prof.get("display_name") or ""):
        todo.append(f"give engines/{eid}.yml a real display_name (it still says it was "
                    "registered locally)")
    if "Registered by catalog.sh" in str(prof.get("notes") or ""):
        todo.append(f"replace the catalog.sh `notes:` in engines/{eid}.yml with what the "
                    "engine is and where it comes from")
    return gaps, findings, todo


def catalog_rule_gaps(root: Path, state: dict, *, network: bool = False,
                      findings_out: Optional[dict] = None) -> list[str]:
    """The catalog rules (scripts/lib/profiles/catalog_rules.py) as export gaps: a
    required rule that fails, and with --network one that could not be checked.
    Advisory findings print but never refuse."""
    rules = _catalog_rules()
    if rules.yaml is None:
        return ["catalog rules need PyYAML (pip install pyyaml)"]
    registry = registry_module(root).get_registry(str(root))
    gaps: list[str] = []
    for e in state["entries"]:
        try:
            findings = rules.check_slug(root, e["slug"], dict(e["kwargs"]),
                                        network=network, registry=registry)
        except Exception as exc:  # a rule that cannot run refuses; it never passes
            gaps.append(f"{e['slug']}: the catalog rules could not run: {exc}")
            continue
        if findings_out is not None:
            findings_out[e["slug"]] = findings
        for f in rules.blocking(findings, network):
            gaps.append(f"{e['slug']}: {f.rule}: {f.message} ({f.doc})")
        for f in findings:
            if f.level == rules.ADVISORY and f.state == rules.FAIL:
                _info(f"advisory, {e['slug']}: {f.rule}: {f.message}")
    return gaps


def model_facts_gaps(state: dict) -> list[str]:
    """--network, NEW model: the profile's architecture dims vs the config.json of
    its hf_repo (check-model-facts.py --strict). A mismatch, a stale override, or a
    check that could not run refuses the export."""
    mf = _model_facts()
    mid = state["model_id"]
    try:
        rep = mf.check(Path(state["profile_path"]))
    except Exception as exc:  # a check that cannot run refuses; it never passes
        return [f"{mid}: model facts could not be checked: {exc}"]
    for line in rep.lines(strict=True):
        _info(line)
    if rep.outcome(strict=True) == "pass":
        return []
    for why in (rep.source_error, rep.unreachable and f"facts unverified: HF unreachable "
                f"({rep.unreachable}) — export again when it answers", rep.unchecked):
        if why:
            return [f"{mid}: model facts: {why}"]
    if not rep.failures:
        return [f"{mid}: model facts: nothing was compared (config.json from {rep.source})"]
    return [f"{mid}: model facts: {f.field}: profile {f.profile}, config.json {f.config}"
            + (" (stale override: they agree now)" if f.verdict == "STALE" else
               " (fix it, or declare architecture_overrides." + f.field + ".reason)")
            for f in rep.failures]


# ── mounts: the local layer sits three directories deeper than core ─────────

_INNER_DEFAULT = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-([^${}]*)\}")


def _interpolate_unset(source: str) -> str:
    """What a raw `docker compose up` with nothing set mounts (as
    test-compose-mounts-resolve reads it): every ${VAR:-default} → its default."""
    prev = None
    while prev != source:
        prev, source = source, _INNER_DEFAULT.sub(lambda m: m.group(1), source)
    return source


def _volume_source(v: Any) -> str:
    if isinstance(v, dict):
        return str(v.get("source") or "")
    s, depth, i = str(v), 0, 0
    while i < len(s):  # the first ':' outside ${…} ends the source
        if s.startswith("${", i):
            depth, i = depth + 1, i + 2
            continue
        if s[i] == "}" and depth:
            depth -= 1
        elif s[i] == ":" and depth == 0:
            return s[:i]
        i += 1
    return s


def _relative_tokens(source: str) -> list[str]:
    """The relative path tokens a source is built from: the innermost default of a
    ${…} chain, or the source itself."""
    toks = [m.group(1) for m in _INNER_DEFAULT.finditer(source)]
    if not toks and "${" not in source:
        toks = [source]
    return [t for t in toks if t.startswith(".")]


def _resolves(root: Path, model_tree: Path, path: Path) -> str:
    """By test-compose-mounts-resolve's criteria: 'ok'; 'cache' (the engine-cache
    fallback inside the model's tree, a directory the PR adds); 'tree' (anything
    else inside the model's tree that core lacks); or 'bad'."""
    lexical = Path(os.path.abspath(path))
    if not str(lexical).startswith(str(root) + os.sep):
        return "bad"
    local_layer = root / _LOCAL_DIR_REL
    if lexical == local_layer or local_layer in lexical.parents:
        return "bad"   # gitignored: it exists here and on no other user's machine
    if "models-cache" in lexical.parts:
        return "ok" if (lexical == root / "models-cache" or root / "models-cache" in lexical.parents) else "bad"
    if lexical.exists():
        return "ok"
    in_tree = lexical == model_tree or model_tree in lexical.parents
    if "cache" in lexical.parts:
        cache_root = Path(*lexical.parts[:lexical.parts.index("cache") + 1])
        if cache_root.exists():
            return "ok"
        if in_tree:
            return "cache"
    return "tree" if in_tree else "bad"


def rebase_mounts(root: Path, local_rel: str, core_rel: str, text: str
                  ) -> tuple[str, list[tuple[str, str]], list[str], list[str], dict[str, bytes]]:
    """(text for the core location, rebased, must-add, gaps, carried files). A
    source that resolves from the core location is kept. One inside the model's
    tree that core lacks is carried from the local layer (a patch directory, a
    template). One that only resolves from the local location is re-pointed at the
    same target. Anything else is a gap."""
    try:
        data = _yaml().safe_load(text) or {}
    except Exception:
        return text, [], [], [f"{local_rel}: does not parse as YAML"]
    core_dir, local_dir = (root / core_rel).parent, (root / local_rel).parent
    model_tree = root / "/".join(core_rel.split("/")[:2])
    local_tree = root / "/".join(local_rel.split("/")[:5])
    rebased, ships, gaps = [], [], []
    carry: dict[str, bytes] = {}
    replace: dict[str, str] = {}
    for svc in (data.get("services") or {}).values():
        for v in (svc or {}).get("volumes") or []:
            source = _volume_source(v)
            plain = _interpolate_unset(source)
            if not plain.startswith("."):
                continue
            verdict = _resolves(root, model_tree, core_dir / plain)
            if verdict == "ok":
                continue
            core_target = Path(os.path.abspath(core_dir / plain))
            if verdict == "cache":
                cache_root = Path(*core_target.parts[:core_target.parts.index("cache") + 1])
                ships.append(os.path.relpath(cache_root, root) + "/")
                continue
            if verdict == "tree":
                local_target = Path(os.path.abspath(local_dir / plain))
                files = ([local_target] if local_target.is_file() else
                         sorted(f for f in local_target.rglob("*") if f.is_file())
                         if local_target.is_dir() else [])
                if files:
                    for f in files:
                        dest = core_target if f == local_target else core_target / f.relative_to(local_target)
                        carry[os.path.relpath(dest, root)] = f.read_bytes()
                    continue
            for tok in _relative_tokens(source):
                target = Path(os.path.abspath(local_dir / tok))
                inside = target == local_tree or local_tree in target.parents
                if inside or not str(target).startswith(str(root) + os.sep):
                    continue
                new = os.path.relpath(target, core_dir)
                if _resolves(root, model_tree, core_dir / plain.replace(tok, new, 1)) != "bad":
                    replace[tok] = new
            if not any(t in replace for t in _relative_tokens(source)):
                gaps.append(f"{local_rel}: mount {source!r} resolves to nothing from "
                            f"{core_rel} (nor from the local layer)")
    for old, new in sorted(replace.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"(?<![\w./])" + re.escape(old) + r"(?=[}:\"'\s]|$)", new, text, flags=re.M)
        rebased.append((old, new))
    return text, rebased, sorted(set(ships)), gaps, carry


# ── artifacts ───────────────────────────────────────────────────────────────

_MERGE_SNIPPET = (
    "import sys; from pathlib import Path; "
    "from scripts.lib.profiles.compose_registry import ("
    "load_registry_data, parse_registry_text, dump_registry_yaml, _entry, "
    "_DERIVED_ENTRY_KEYS); "
    "reg = Path('scripts/lib/profiles/registry.yaml'); "
    "d = load_registry_data(reg); "
    "new = parse_registry_text(Path(sys.argv[1]).read_text(encoding='utf-8'), "
    "source=sys.argv[1])['entries']; "
    "clash = sorted(set(new) & set(d['entries'])); "
    "assert not clash, f'slug collision: {clash}'; "
    "d['entries'].update({slug: {k: v for k, v in _entry(**kw).items() "
    "if k not in _DERIVED_ENTRY_KEYS} for slug, kw in new.items()}); "
    "tmp = reg.with_name(reg.name + '.tmp'); "
    "tmp.write_text(dump_registry_yaml(d), encoding='utf-8'); tmp.replace(reg)"
)


def render_registry_entry_yaml(reg_mod, translated: list[dict], what: str,
                               kinds: set[str]) -> str:
    """The registry ENTRY FILE: notes + the canonical merge command (comments are
    valid registry.yaml DATA) + one ``entries:`` row per translated entry, emitted
    with the LOADER'S OWN dump helpers so the file is byte-style identical to what
    dump_registry_yaml writes — the stdlib reader can never fail to re-parse it."""
    lines = [
        f"# ── Community PR import: {what} (exported from the LOCAL layer) ──",
        "#",
        "# Merge this ENTRY FILE into scripts/lib/profiles/registry.yaml on your",
        "# PR branch. The catalog is DATA — never hand-edit and never patch",
        "# compose_registry.py (it is the loader shim). Canonical merge, from",
        "# your PR-branch repo root (parse → validate through _entry →",
        "# canonical dump_registry_yaml rewrite — promote.py's own path):",
        "#",
        f"#   python3 -c \"{_MERGE_SNIPPET}\" <path to this registry-entry.yaml>",
        "#",
        "# Then prove the merged catalog still loads:",
        "#",
        "#   python3 scripts/lib/profiles/migrate_registry_to_yaml.py --check",
        "#",
    ]
    if NEW_MODEL in kinds:
        lines += [
            "# New model (models/<id>.yml `setup:`):",
            "#   * ships NO setup: block — the default dispatch policy applies",
            "#     (primary fetch = default_weight_variant, no aliases/drafters).",
            "#     Add one ONLY if the fetch policy differs "
            "(ADDING_MODELS.md Step 4c).",
            "#   * NEW MODELS START AT status=\"incubating\" (hidden from switch.sh",
            "#     --list, --force to launch) — promote up the enum as the FULL",
            "#     gate clears.",
            "#   * vLLM rows: author calibration/<id>.yml after 4+ measured boots.",
        ]
    if CORE_MODEL in kinds:
        lines += [
            "# Slugs on a curated model:",
            "#   * new weights variants are in weights-snippet-<id>.yaml: add them",
            "#     under `weights:` in scripts/lib/profiles/models/<id>.yml.",
            "#   * no `gateway` or DEFAULTS change unless that is the PR's point.",
        ]
    lines += [
        "#   * Gateway-reachable? Add services/litellm/config.yaml route → ",
        "#     <default_port> (test-litellm-ports-resolve.sh gates the port).",
        "",
        "entries:",
    ]
    for t in translated:
        lines.append(f"  {reg_mod._yaml_key(t['slug'])}:")
        for k, v in t["kwargs"].items():
            reg_mod._dump_node(lines, k, v, 4)
    return "\n".join(lines) + "\n"


def render_weights_snippet(state: dict) -> str:
    mid = state["model_id"]
    lines = [
        f"# New weights variants for scripts/lib/profiles/models/{mid}.yml, from",
        f"# {_LOCAL_EXTENDS_REL}/{mid}.yml. Add each block under `weights:`.",
    ]
    tp = new_tp(state)
    if tp:
        lines.append(f"# Also add {', '.join(map(str, tp))} to `valid_tp:`.")
    body = _yaml().safe_dump({"weights": new_variants(state)}, sort_keys=False,
                             allow_unicode=True, default_flow_style=False)
    return "\n".join(lines) + "\n" + body


_IMAGE_DEFAULT = re.compile(r"^\s*image:\s*[\"']?(?:\$\{[A-Z_0-9]+:-)?([^\s}\"']+)\}?", re.M)
BASELINES_SNIPPET = "baselines-snippet.yaml"
FILL_ME = "FILL-ME"


def render_baselines_snippet(translated: list[dict], files: dict[str, Any]) -> str:
    """A boot_verified: entry per new slug (scripts/lib/profiles/baselines.yml), so
    the PR passes test-new-slug-baseline once the FILL-ME fields are filled from the
    contributor's own verify-full run (test-baselines.sh refuses one left in)."""
    lines = [
        "# baselines.yml entries for the new slug(s) in this bundle. Every new curated slug",
        "# needs one (scripts/tests/test-new-slug-baseline.sh): a measured row, a",
        "# submissions: row, or this boot_verified: entry. Paste the entries under",
        "# `baselines:` in scripts/lib/profiles/baselines.yml and replace every FILL-ME",
        "# with what your verify-full run on your rig showed. engine_pin is the compose's",
        "# image default: change it if you booted another image.",
        "baselines:",
    ]
    today = datetime.date.today().isoformat()
    for t in translated:
        text = files.get(t["kwargs"]["compose_path"]) or ""
        m = _IMAGE_DEFAULT.search(text)
        pin = m.group(1) if m else f"{FILL_ME}: the image you booted"
        lines += [
            f"  {t['slug']}:",
            "    boot_verified:",
            f"      date: {today}",
            f'      engine_pin: "{pin}"',
            f'      rig: "{FILL_ME}: your rig class, e.g. 2x3090-pcie"',
            f'      verify_full: "{FILL_ME}: the verify-full result, e.g. 9/9 PASS"',
            f'      source: "{FILL_ME}: the PR or discussion link with the verify-full output"',
            "      tier: submitted",
        ]
    return "\n".join(lines) + "\n"


# ── the PR body, filled from the repo's own template ────────────────────────

def _template(root: Path, name: str) -> str:
    path = root / _TEMPLATES_REL / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TemplateDrift(f"cannot read the PR template {_TEMPLATES_REL}/{name}: {exc}")


def _fill(text: str, anchor: str, value: str, template: str) -> str:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(anchor):
            lines[i] = f"{anchor} {value}"
            return "\n".join(lines) + "\n"
    raise TemplateDrift(f"{template} has no line starting {anchor!r}; "
                        "export_pr.py needs updating to match the template")


def _drop_section(text: str, heading: str) -> str:
    out, skip = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            skip = line.startswith(heading)
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"


def _insert_before(text: str, heading: str, block: str, template: str) -> str:
    idx = text.find("\n" + heading)
    if idx < 0:
        raise TemplateDrift(f"{template} has no {heading!r} section")
    return text[:idx + 1] + block.rstrip() + "\n\n" + text[idx + 1:]


def _put_export_check(text: str, block: str, template: str) -> str:
    """The template's own `## Export check` section, replaced by the export's;
    a template without one gets it before Evidence."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "## Export check"), None)
    if start is None:
        return _insert_before(text, "## Evidence", block, template)
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
    return "\n".join(lines[:start] + block.rstrip().splitlines() + [""] + lines[end:]) + "\n"


def _compose_status(root: Path, entry: dict) -> str:
    """The registry status, and the compose header's Status line beside it, so a
    disagreement (test-compose-status-drift fails on one) shows in the PR."""
    reg = f"`{entry['kwargs'].get('status') or '?'}`"
    try:
        text = (root / entry["kwargs"]["compose_path"]).read_text(encoding="utf-8")
    except OSError:
        return reg
    m = re.search(r"(?m)^#\s+Status:\s*(.+?)\s*$", text)
    return f"{reg} (compose header: {m.group(1)})" if m else reg


def slug_cases(reg_mod, state: dict) -> dict[str, tuple[int, list[str]]]:
    """slug → (case, the model's existing curated slugs on other engines)."""
    if state["kind"] == NEW_MODEL:
        return {e["slug"]: (3, []) for e in state["entries"]}
    live = {s: e for s, e in reg_mod.COMPOSE_REGISTRY.items()
            if e.get("model") == state["model_id"] and e.get("status") != "deprecated"}
    out = {}
    for e in state["entries"]:
        eng = e["kwargs"].get("engine")
        same = [s for s, c in live.items() if c.get("engine") == eng]
        out[e["slug"]] = (1, []) if same else (2, sorted(live))
    return out


def _export_check_block(findings: dict, network: bool, extra: list[str]) -> str:
    rules = _catalog_rules()
    when = datetime.date.today().isoformat()
    flag = " --network" if network else ""
    lines = ["## Export check", "",
             f"`export_pr.py --check{flag}`, {when}. "
             + ("Network rules ran (Hugging Face download, anonymous image pull)."
                if network else
                "**Network rules not run:** export again with `--network` before opening the "
                "PR, so this section records them."),
             "", "```text"]
    for subject, fs in findings.items():
        lines.append(rules.render(subject, fs, network))
    lines.append("```")
    if extra:
        lines += [""] + extra
    return "\n".join(lines) + "\n"


def slug_pr_body(root: Path, reg_mod, states: list[dict], translated: list[dict],
                 findings: dict, network: bool, extra: list[str]) -> str:
    name = "slug.md"
    text = _template(root, name)
    entries = [(st, e) for st in states for e in st["entries"]]
    cases: dict[str, tuple[int, list[str]]] = {}
    for st in states:
        cases.update(slug_cases(reg_mod, st))
    core_engines = {i for i, v in _catalog_rules()._engine_index(root).items() if v[2]}
    topo = {t["slug"]: t["kwargs"]["compose_path"].split("/compose/", 1)[-1].split("/")[0]
            for t in translated}
    engines = sorted({str(e["kwargs"].get("engine")) for _, e in entries})
    text = _fill(text, "- **Slug(s):**", ", ".join(f"`{e['slug']}`" for _, e in entries), name)
    text = _fill(text, "- **Model:**", ", ".join(f"`{st['model_id']}`" for st in states), name)
    text = _fill(text, "- **Engine:**", "; ".join(
        f"`{eng}`, registered in `scripts/lib/profiles/engines/`" if eng in core_engines
        else f"`{eng}`, added by its engine PR (send that first)" for eng in engines), name)
    text = _fill(text, "- **Weights variant / topology / KV:**", "; ".join(
        f"`{e['kwargs'].get('weights_variant')}` / {topo.get(e['slug'], '?')} / "
        f"`{e['kwargs'].get('kv_format')}`" for _, e in entries), name)
    text = _fill(text, "- **Status:**", "; ".join(
        f"`{e['slug']}` {_compose_status(root, e)}" for _, e in entries), name)
    present = {c for c, _ in cases.values()}
    for n in (1, 2, 3):
        anchor = f"- [ ] **Case {n}:**"
        if anchor not in text:
            raise TemplateDrift(f"{name} has no {anchor!r} line")
        if n in present:
            text = text.replace(anchor, f"- [x] **Case {n}:**", 1)
    if 2 in present:
        existing = sorted({s for c, ex in cases.values() if c == 2 for s in ex})
        old = "Model's existing slug(s): `<slug>`"
        if old not in text:
            raise TemplateDrift(f"{name} has no {old!r}")
        text = text.replace(old, "Model's existing slug(s): "
                            + ", ".join(f"`{s}`" for s in existing), 1)
    else:
        text = _drop_section(text, "## Case 2:")
    if 3 not in present:
        text = _drop_section(text, "## Case 3:")
    return _put_export_check(text, _export_check_block(findings, network, extra), name)


def engine_pr_body(root: Path, eng: dict, translated: list[dict], findings: dict,
                   network: bool, extra: list[str]) -> str:
    name = "engine.md"
    text = _template(root, name)
    prof = eng["profile"]
    lin = prof.get("lineage") or {}
    spec = (prof.get("install") or {}).get("spec") or "?"
    text = _fill(text, "- **Engine id:**", f"`{eng['engine_id']}`. Profile: "
                 f"`scripts/lib/profiles/engines/{eng['engine_id']}.yml`", name)
    base = " ".join(str(x) for x in (lin.get("base", "?"), lin.get("base_version")) if x)
    text = _fill(text, "- **Lineage:**",
                 f"relation `{lin.get('relation', '?')}` · base `{base}` · "
                 f"source `{lin.get('source', '?')}@{lin.get('source_ref', '?')}`", name)
    text = _fill(text, "- **Image:**", f"`{spec}`", name)
    slugs = [t["slug"] for t in translated]
    first = ", ".join(f"`{s}`" for s in slugs) if slugs else "none in this bundle"
    if eng["left_out"]:
        first += (" (left out, on models the catalog doesn't have yet: "
                  + ", ".join(f"`{s}`" for s in eng["left_out"]) + "; they follow in a model PR)")
    text = _fill(text, "- **First slugs:**", first, name)
    return _put_export_check(text, _export_check_block(findings, network, extra), name)


# ── plan + write ────────────────────────────────────────────────────────────

def build(root: Path, *, model_states: list[dict], engine: Optional[dict], network: bool
          ) -> tuple[dict[str, Any], list[str], list[str]]:
    """Everything the bundle will contain, as {relative path: text}, plus the plan's
    notes and the refusal gaps. Writes nothing."""
    reg_mod = registry_module(root)
    files: dict[str, str] = {}
    notes: list[str] = []
    gaps: list[str] = []
    findings: dict[str, list] = {}
    translated: list[dict] = []
    todo: list[str] = []
    rebased_md: list[str] = []
    carried_md: list[str] = []

    if engine is not None:
        egaps, efindings, etodo = engine_gaps(root, engine, network=network)
        gaps += egaps
        findings[f"engine {engine['engine_id']}"] = efindings
        files[f"{_CORE_ENGINES_REL}/{engine['engine_id']}.yml"] = engine["text"]
        if engine["left_out"]:
            notes.append("left out (their models aren't curated yet; a model PR follows "
                         "this one): " + ", ".join(engine["left_out"]))
        todo += etodo

    port_notes, port_gaps = assign_core_ports(reg_mod, model_states, root)
    gaps += port_gaps
    for st in model_states:
        gaps += completeness_gaps(root, st)
    if gaps:
        return files, notes, gaps
    notes += port_notes
    ports_md = [f"- {n}" for n in port_notes]
    for st in model_states:
        gaps += catalog_rule_gaps(root, st, network=network, findings_out=findings)
        if network and st["kind"] == NEW_MODEL:
            gaps += model_facts_gaps(st)
        mid = st["model_id"]
        if st["kind"] == NEW_MODEL:
            files[f"models/{mid}.yml"] = st["profile_text"]
        elif new_variants(st):
            files[f"weights-snippet-{mid}.yaml"] = render_weights_snippet(st)
        for e in st["entries"]:
            t = translated_entry(st, e, reg_mod)
            translated.append(t)
            local_text = (root / t["local_compose"]).read_text(encoding="utf-8")
            text, rebased, ships, mgaps, carry = rebase_mounts(
                root, t["local_compose"], t["kwargs"]["compose_path"], local_text)
            gaps += mgaps
            if t["slug"] in st["core_ports"]:
                new_port = st["core_ports"][t["slug"]]
                moved, had = move_compose_port(text, new_port)
                if moved is None:
                    gaps.append(f"{t['slug']}: its port moves to {new_port}, but the compose has no "
                                "single ${PORT:-N} default to move (none, or several different ones)")
                else:
                    text = moved
                    if had != e["kwargs"].get("default_port"):
                        notes.append(f"{t['slug']}: the compose's ${{PORT:-{had}}} disagreed with the "
                                     f"registry's {e['kwargs'].get('default_port')}; both are {new_port} now")
            files[t["kwargs"]["compose_path"]] = text
            for rel in carry:
                notes.append(f"{t['slug']}: carries {rel}, which the compose mounts")
                carried_md.append(f"- `{rel}` (mounted by `{t['slug']}`)")
            files.update(carry)
            for old, new in rebased:
                notes.append(f"{t['slug']}: mount rebased for the core location: {old} → {new}")
                rebased_md.append(f"- `{t['slug']}`: `{old}` → `{new}`")
            for s in ships:
                item = (f"add `{s}`, the raw-compose cache fallback `{t['slug']}` mounts "
                        "(copy a sibling's `cache/.gitignore` and `README.md`)")
                notes.append(f"still to do: {item}")
                todo.append(item)
    if translated:
        kinds = {st["kind"] for st in model_states}
        what = (f"engine {engine['engine_id']}" if engine is not None
                else ", ".join(st["model_id"] for st in model_states))
        files["registry-entry.yaml"] = render_registry_entry_yaml(reg_mod, translated, what, kinds)
        files[BASELINES_SNIPPET] = render_baselines_snippet(translated, files)
        item = (f"paste `{BASELINES_SNIPPET}` into `scripts/lib/profiles/baselines.yml` and "
                f"replace every {FILL_ME} from your verify-full run (every new slug needs a "
                "baselines entry: test-new-slug-baseline)")
        notes.append(f"still to do: {item}")
        todo.append(item)
    if gaps:
        return files, notes, gaps
    extra: list[str] = []
    for title, items in (
        ("**Still to do in this PR:**", [f"- [ ] {t}" for t in todo]),
        ("**Mounts re-pointed for the core location** (the local layer sits three "
         "directories deeper than `models/`):", rebased_md),
        ("**Files carried from the local layer** (the composes mount them):", carried_md),
        (f"**Ports moved into the curated band** ({CURATED_PORTS.start}–{CURATED_PORTS.stop - 1}; "
         "202xx is the local layer's):", ports_md),
    ):
        if items:
            extra += ([""] if extra else []) + [title, ""] + items
    if engine is not None:
        files["PR_BODY.md"] = engine_pr_body(root, engine, translated, findings, network, extra)
    else:
        files["PR_BODY.md"] = slug_pr_body(root, reg_mod, model_states, translated,
                                           findings, network, extra)
    for t in translated:
        notes.append(f"entry: {t['slug']}  port {t['kwargs'].get('default_port')}"
                     f"  status {t['kwargs'].get('status')}")
    return files, notes, gaps


def plan_lines(out: Path, files: dict[str, Any], notes: list[str],
               into: Optional[Path] = None) -> list[str]:
    lines = [f"plan (CORE PR bundle → {out}):"]
    lines += [f"  write {out / rel}" for rel in files]
    lines += [f"  {n}" for n in notes]
    lines.append("  NOTHING in this repo is touched — " + (
        f"--apply puts the bundle into {into}." if into else
        "copy the bundle onto your PR branch and merge registry-entry.yaml (command inside "
        "the file)."))
    return lines


def write_bundle(out: Path, files: dict[str, Any]) -> list[Path]:
    written: list[Path] = []
    for rel, content in files.items():
        abs_ = out / rel
        try:
            abs_.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                abs_.write_bytes(content)
            else:
                abs_.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise Refusal(f"could not write {abs_}: {exc}")
        written.append(abs_)
        _info(f"wrote {abs_}")
    return written


def _apply_model_spec(spec: dict) -> dict:
    """M4 — a typed ModelSpec (``spec_version: 1`` under ``model_spec``) is the
    CANONICAL arch source: its Fact values override the loose ``arch`` dict.
    Legacy loose-only specs pass through untouched (from_plain_spec semantics
    stay available to callers).  Same-directory import: this script runs as
    ``python3 scripts/lib/profiles/promote.py``, so its dir is on sys.path."""
    ms_raw = spec.get("model_spec")
    if not isinstance(ms_raw, dict):
        return spec
    import model_spec as _ms
    ms = _ms.ModelSpec.from_dict(ms_raw)
    arch = spec.setdefault("arch", {})
    arch.update(ms.arch_dims())
    if spec.get("vision_capable") is None and ms.vision_capable is not None:
        spec["vision_capable"] = bool(ms.vision_capable.value)
    return spec


# ── --apply: put the bundle into a checkout ─────────────────────────────────
#
# What a maintainer does with a bundle, done by the tool: copy the new files,
# merge registry-entry.yaml with the command inside it (run IN the target, so the
# target's own loader writes its registry), add the weights snippet to the
# curated model profile as text.
# The target is a separate checkout on a PR branch: applying into the checkout
# whose local layer the bundle came from would leave each new variant defined
# twice (local extends.d and core), which the loader refuses.

APPLY_GUARDS = ("test-compose-registry-disk", "test-compose-status-drift",
                "test-compose-mounts-resolve", "test-model-weights-registry",
                "test-docs-slug-tables")
_SLUG_TABLES_REL = "tools/docs/slug_tables.py"

_APPLY_CHECK = r"""
import json, sys
from scripts.lib.profiles.compat import load_profiles
from scripts.lib.profiles.compose_registry import get_registry
slugs = json.loads(sys.argv[1])
p = load_profiles(); r = get_registry()
for s in slugs:
    e = r.get(s)
    if e is None or e.get("origin") != "core":
        sys.exit(f"{s}: not a core entry after the merge")
    if e["weights_variant"] not in p.models[e["model"]].weights:
        sys.exit(f"{s}: models/{e['model']}.yml has no weights variant {e['weights_variant']!r}")
print("ok")
"""


def _target_rel(rel: str) -> str:
    """Bundle path → checkout path. Only the model profile differs: the bundle
    keeps it beside its compose tree as models/<id>.yml."""
    if re.fullmatch(r"models/[^/]+\.yml", rel):
        return f"{_CORE_MODELS_REL}/{rel.split('/', 1)[1]}"
    return rel


def _indented_dumper():
    yaml = _yaml()

    class Indented(yaml.SafeDumper):   # lists indented under their key, like the curated files
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)
    return Indented


def _merge_valid_tp(text: str, add: list[int]) -> str:
    flow = re.search(r"(?m)^valid_tp:[ \t]*\[([^\]\n]*)\]", text)
    if flow:
        vals = sorted({int(x) for x in flow.group(1).split(",") if x.strip()} | set(add))
        return text[:flow.start()] + f"valid_tp: [{', '.join(map(str, vals))}]" + text[flow.end():]
    block = re.search(r"(?m)^valid_tp:[ \t]*(?:#.*)?\n((?:[ \t]+-[ \t]*\d+[ \t]*(?:#.*)?\n)+)", text)
    if not block:
        raise Refusal("valid_tp is in a form this tool can't edit; add "
                      f"{', '.join(map(str, add))} by hand")
    items = block.group(1).splitlines(keepends=True)
    indent = re.match(r"^([ \t]+)-", items[0]).group(1)
    have = {int(re.search(r"-\s*(\d+)", ln).group(1)) for ln in items}
    if any("#" in ln for ln in items):      # keep commented items as written; append
        new = block.group(1) + "".join(f"{indent}- {v}\n" for v in sorted(set(add) - have))
    else:
        new = "".join(f"{indent}- {v}\n" for v in sorted(have | set(add)))
    return text[:block.start(1)] + new + text[block.end(1):]


def insert_weights(text: str, variants: dict, tp_add: list[int]) -> str:
    """The curated model profile with ``variants`` appended to its ``weights:``
    block and ``tp_add`` merged into ``valid_tp`` — edited as TEXT, because a
    YAML round trip drops every comment in the file. The result is re-parsed and
    must differ from the original in exactly those two places."""
    yaml = _yaml()
    before = yaml.safe_load(text) or {}
    clash = sorted(set(variants) & set(before.get("weights") or {}))
    if clash:
        raise Refusal(f"the target's model profile already has weights variant(s) {clash}")
    lines = text.splitlines(keepends=True)
    head = next((i for i, ln in enumerate(lines) if re.match(r"^weights:[ \t]*(#.*)?$", ln)), None)
    if head is None:
        raise Refusal("the target's model profile has no block-style `weights:` mapping")
    last = head
    for i in range(head + 1, len(lines)):
        if not lines[i].strip():
            continue
        if lines[i][0] not in " \t":
            break                     # a top-level key or comment ends the block
        last = i
    dumped = yaml.dump(variants, Dumper=_indented_dumper(), sort_keys=False,
                       allow_unicode=True, default_flow_style=False, width=1000)
    block = "".join("  " + ln if ln.strip() else ln for ln in dumped.splitlines(keepends=True))
    if not lines[last].endswith("\n"):
        lines[last] += "\n"
    lines[last + 1:last + 1] = [block]
    out = "".join(lines)
    if tp_add:
        out = _merge_valid_tp(out, tp_add)
    after = yaml.safe_load(out) or {}
    want = dict(before)
    want["weights"] = {**(before.get("weights") or {}), **variants}
    if tp_add:
        want["valid_tp"] = sorted(set(before.get("valid_tp") or []) | set(tp_add))
        after = dict(after, valid_tp=sorted(after.get("valid_tp") or []))
    if after != want:
        raise Refusal("adding the weights snippet as text did not give the expected profile "
                      "(an unusual layout); add it by hand")
    return out


def _run_in(target: Path, cmd: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONUTF8=os.environ.get("PYTHONUTF8", "1"))
    return subprocess.run(cmd, cwd=str(target), capture_output=True, text=True,
                          encoding="utf-8", env=env)


def guard_results(target: Path) -> dict[str, tuple[int, set[str]]]:
    """{guard: (exit code, its FAIL lines)} for the fast catalog guards, run in
    ``target``. Taken before and after the apply, so a guard that was already red
    there (a gitignored mount source missing in a fresh worktree, say) isn't
    blamed on the apply."""
    out = {}
    for g in APPLY_GUARDS:
        script = target / "scripts" / "tests" / f"{g}.sh"
        if script.is_file():
            res = _run_in(target, ["bash", str(script)])
            out[g] = (res.returncode, {ln.strip() for ln in res.stdout.splitlines()
                                       if ln.lstrip().startswith("FAIL")})
    return out


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".apply.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    if path.exists():
        shutil.copymode(path, tmp)
    os.replace(tmp, path)


def _still_to_do(body: str) -> list[str]:
    """The PR body's "Still to do in this PR" checklist (engine image arms,
    cache fallbacks), so --apply can print it where the maintainer is looking."""
    lines = body.splitlines()
    try:
        i = next(n for n, ln in enumerate(lines) if ln.startswith("**Still to do in this PR:**"))
    except StopIteration:
        return []
    out = []
    for ln in lines[i + 1:]:
        if ln.startswith("- "):
            out.append(ln)
        elif out and not ln.strip():
            break
    return out


def apply_bundle(root: Path, target: Path, files: dict[str, Any], states: list[dict],
                 *, out: Path, dry_run: bool) -> int:
    """Write the bundle to ``out`` and into ``target``. Refusals (exit 3) come
    before anything is written, the bundle included; a failed check after the
    write puts the target back and exits 2."""
    yaml = _yaml()
    if target == root:
        raise Refusal(
            "--into is this checkout, whose local layer the bundle came from: once core "
            "has the new weights variants, the local extends.d copy defines them a second "
            "time and the loader refuses both. Apply into a separate checkout on a PR "
            "branch, e.g. `git worktree add -b <branch> <dir> origin/master`.")
    top = _git(target, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != target:
        raise Refusal(f"{target} is not the top of a git checkout")
    if not (target / _REGISTRY_YAML_REL).is_file():
        raise Refusal(f"{target} has no {_REGISTRY_YAML_REL} — not a club-3090 checkout")
    dirty = _git(target, "status", "--porcelain", "--untracked-files=no").stdout.splitlines()
    if dirty:
        raise Refusal(f"{target} has uncommitted changes, which would mix into this PR's "
                      f"diff: {'; '.join(dirty[:5])}")
    branch = _git(target, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    # every change, worked out before anything is written
    new_files: dict[Path, Any] = {}
    for rel, content in files.items():
        if rel in ("PR_BODY.md", "registry-entry.yaml", BASELINES_SNIPPET) \
                or rel.startswith("weights-snippet-"):
            continue
        dest = target / _target_rel(rel)
        if dest.exists():
            raise Refusal(f"{_target_rel(rel)} already exists in {target}")
        new_files[dest] = content
    modified: dict[Path, str] = {}
    for st in states:
        variants = new_variants(st)
        if not variants:
            continue
        rel = f"{_CORE_MODELS_REL}/{st['model_id']}.yml"
        path = target / rel
        if not path.is_file():
            raise Refusal(f"{target} has no {rel}: it doesn't ship {st['model_id']}")
        snippet = yaml.safe_load(files[f"weights-snippet-{st['model_id']}.yaml"]) or {}
        modified[path] = insert_weights(path.read_text(encoding="utf-8"),
                                        snippet.get("weights") or {}, new_tp(st))
    entry_text = files.get("registry-entry.yaml")
    slugs: list[str] = []
    if entry_text:
        reg_mod = registry_module(root)      # read-only parsing; the merge runs in the target
        slugs = list(reg_mod.parse_registry_text(entry_text, source="registry-entry.yaml")["entries"])
        have = reg_mod.load_registry_data(target / _REGISTRY_YAML_REL)["entries"]
        clash = sorted(set(slugs) & set(have))
        if clash:
            raise Refusal(f"{target}'s registry already has {', '.join(clash)}")

    # last of the refusals: the more specific ones above say what's actually wrong
    pages: list[Path] = []
    if (target / _SLUG_TABLES_REL).is_file():
        # `--pages --check`, never `--pages` alone: a copy older than --pages takes an
        # unknown flag as "rewrite the pages", but with --check it only checks.
        listed = _run_in(target, [sys.executable, _SLUG_TABLES_REL, "--pages", "--check"])
        found = [ln.strip() for ln in listed.stdout.splitlines() if ln.strip()]
        if listed.returncode == 0 and found and all(
                ln.endswith(".md") and (target / ln).is_file() for ln in found):
            pages = [target / ln for ln in found]
        else:
            _info(f"  note: {target}'s {_SLUG_TABLES_REL} predates --pages; its card-page "
                  f"slug tables are not regenerated here (run it there by hand)")
    if pages:
        if _run_in(target, [sys.executable, _SLUG_TABLES_REL, "--check"]).returncode != 0:
            raise Refusal(f"the card pages' slug tables in {target} are already out of date "
                          f"(`python3 {_SLUG_TABLES_REL} --check` is red), and regenerating them "
                          f"here would fold that unrelated change into this PR. Regenerate them "
                          f"in their own commit first: `python3 {_SLUG_TABLES_REL}`")
    _info(f"apply into {target} (branch {branch or '?'}):")
    for p in new_files:
        _info(f"  add    {p.relative_to(target)}")
    if slugs:
        _info(f"  merge  {_REGISTRY_YAML_REL}: {', '.join(slugs)}")
    for p in modified:
        _info(f"  edit   {p.relative_to(target)}")
    if slugs and pages:
        _info(f"  regen  the card pages' slug tables "
              f"({', '.join(p.relative_to(target).as_posix() for p in pages)})")
    if branch in ("master", "main"):
        _info(f"  note: {target} is on {branch} — this belongs on a PR branch "
              f"(`git -C {target} switch -c <branch>` first)")
    if dry_run:
        _info("dry-run — nothing written.")
        return 0

    write_bundle(out, files)              # PR_BODY.md for the PR, and a record of what went in
    baseline = guard_results(target)
    snapshot = {p: p.read_bytes() for p in [*modified, target / _REGISTRY_YAML_REL, *pages]
                if p.is_file()}
    created: list[Path] = []

    def restore(why: str) -> int:
        for p in reversed(created):
            if p.is_file():
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
        for p, b in snapshot.items():
            p.write_bytes(b)
        print(f"[export-pr] ERROR: {why}\n[export-pr] {target} was put back as it was.",
              file=sys.stderr)
        return EXIT_INTERNAL

    try:
        for dest, content in new_files.items():
            missing = []
            d = dest.parent
            while not d.exists():
                missing.append(d)
                d = d.parent
            for d in reversed(missing):
                d.mkdir()
                created.append(d)
            created.append(dest)
            if isinstance(content, bytes):
                dest.write_bytes(content)
            else:
                dest.write_text(content, encoding="utf-8")
        for path, text in modified.items():
            _write_text_atomic(path, text)
    except OSError as exc:
        return restore(f"writing failed: {exc}")
    if entry_text:
        entry_file = target / ".export-registry-entry.yaml"
        entry_file.write_text(entry_text, encoding="utf-8")
        try:
            merged = _run_in(target, [sys.executable, "-c", _MERGE_SNIPPET, str(entry_file)])
        finally:
            entry_file.unlink()
        if merged.returncode != 0:
            return restore("merging registry-entry.yaml failed:\n"
                           + (merged.stderr or merged.stdout).strip()[-800:])
    for cmd, what in (([sys.executable, "scripts/lib/profiles/migrate_registry_to_yaml.py",
                        "--check"], "registry.yaml is not canonical"),
                      ([sys.executable, "-c", _APPLY_CHECK, json.dumps(slugs)],
                       "the target's catalog did not load as intended")):
        chk = _run_in(target, cmd)
        if chk.returncode != 0:
            return restore(f"{what}:\n" + (chk.stderr or chk.stdout).strip()[-800:])
    tables_written: list[str] = []
    if slugs and pages:
        gen = _run_in(target, [sys.executable, _SLUG_TABLES_REL])
        again = _run_in(target, [sys.executable, _SLUG_TABLES_REL, "--check"])
        if gen.returncode != 0 or again.returncode != 0:
            return restore("the card pages' slug tables could not be regenerated:\n"
                           + (gen.stderr or again.stderr or again.stdout).strip()[-800:])
        tables_written = [p.relative_to(target).as_posix() for p in pages
                          if p.is_file() and p.read_bytes() != snapshot.get(p)]

    _info(f"applied: {len(new_files)} file(s) added, {len(slugs)} registry entr"
          f"{'y' if len(slugs) == 1 else 'ies'} merged, {len(modified)} file(s) edited"
          + (f", slug tables regenerated in {', '.join(tables_written)}" if tables_written else ""))
    _info("guards in the target:")
    red = []
    for g, (code, fails) in guard_results(target).items():
        base_code, base_fails = baseline.get(g, (0, set()))
        new = sorted(fails - base_fails)
        if code == 0:
            _info(f"  ok   {g}")
        elif base_code != 0 and not new:
            _info(f"  --   {g}: red before the apply too, with the same failures — not from it")
        else:
            red.append(g)
            _info(f"  FAIL {g}" + (" (it was red before; these failures are new)"
                                   if base_code != 0 else ""))
            for ln in new[:5]:
                _info(f"         {ln}")
    _info("still to do there: test-profiles-compat and test-launch-compat (the engine's "
          "supported_model_families and the hardware profiles' supported_kv_formats must "
          "name the new combinations), diagnose-profile.sh <slug>, a boot through "
          "switch.sh + verify-full, then the full suite — this is a catalog-shape change.")
    todo = _still_to_do(files.get("PR_BODY.md") or "")
    if todo:
        _info("and from the PR body's checklist:")
        for ln in todo:
            _info(f"  {ln}")
    if red:
        _info(f"red above: {', '.join(red)} — fix in the target before the PR.")
    print(f"APPLY_OK {target}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="export_pr.py",
        description=(
            "Export what the LOCAL layer validated — a new model, slugs on a curated "
            "model, or an engine — as a ready-to-commit CORE PR bundle with a "
            "pre-filled PR_BODY.md. Writes ONLY under --out."
        ),
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--spec-env", metavar="VAR",
                   help="read the export spec JSON ({model_id: …} or {engine_id: …}) from this env var")
    g.add_argument("--spec-file", metavar="PATH",
                   help="read the export spec JSON from this file")
    ap.add_argument("--root", default=str(_DEFAULT_ROOT),
                    help="repo root (default: this checkout)")
    ap.add_argument("--out", default="/tmp",
                    help="bundle output directory (default: /tmp)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan, write nothing")
    ap.add_argument("--network", action="store_true",
                    help="also run the network catalog rules (weights download from "
                         "Hugging Face, anonymous image pull); required before a PR")
    ap.add_argument("--check", action="store_true",
                    help="validate completeness only — never writes anything")
    ap.add_argument("--apply", action="store_true",
                    help="also put the bundle into the checkout --into names (maintainer-gated: "
                         + _CORE_GATE_ENV + "=1)")
    ap.add_argument("--into", metavar="DIR",
                    help="with --apply: a separate club-3090 checkout on a PR branch")
    args = ap.parse_args(argv)
    if args.apply != bool(args.into):
        ap.error("--apply and --into go together")
    if args.apply and args.check:
        ap.error("--check validates only; drop it to --apply")

    root = Path(args.root).resolve()
    # #1142 / #1466: same as promote.py — no shell wrapper loads settings for this
    # tool, so do it here through the one loader (real environment wins). Matters
    # for --spec-env.
    try:  # package context
        from scripts.lib.club_config import load as load_config
    except ImportError:  # direct-script context
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from club_config import load as load_config
    load_config(root)
    out = Path(args.out).resolve()
    try:
        if args.spec_env:
            raw_spec = os.environ.get(args.spec_env)
            if not raw_spec:
                raise Refusal(f"env var {args.spec_env} is empty/unset — no spec")
            spec = json.loads(raw_spec)
        else:
            spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
            spec = _apply_model_spec(spec)
        if not isinstance(spec, dict):
            raise Refusal("spec is not a JSON object")
        slugs = spec.get("slugs")
        if slugs is not None and (not isinstance(slugs, list)
                                  or not all(isinstance(s, str) for s in slugs)):
            raise Refusal("spec.slugs must be a list of slug strings")
        mid, eid = spec.get("model_id"), spec.get("engine_id")
        if (mid is None) == (eid is None):
            raise Refusal("the spec names exactly one of model_id or engine_id")
        engine = None
        if eid is not None:
            if not isinstance(eid, str) or not _ID_RE.match(eid):
                raise Refusal(f"bad spec.engine_id {eid!r} — expected [a-z0-9][a-z0-9._-]*")
            engine = load_local_engine(root, eid, slugs)
            states = engine["states"]
            label = f"engine {eid}"
        else:
            if not isinstance(mid, str) or not _MODEL_ID_RE.match(mid or ""):
                raise Refusal(
                    f"bad spec.model_id {mid!r} — expected [a-z0-9][a-z0-9._-]*"
                )
            states = [load_local_state(root, mid, slugs)]
            label = mid
        files, notes, gaps = build(root, model_states=states, engine=engine,
                                   network=args.network)
        if gaps:
            print(f"[export-pr] REFUSED: {label} is not PR-ready — {len(gaps)} gap(s) "
                  "(required core fields, catalog rules; docs/ADDING_MODELS.md, "
                  "docs/ADDING_ENGINES.md):", file=sys.stderr)
            for gp in gaps:
                print(f"  - {gp}", file=sys.stderr)
            return EXIT_COLLISION
        if not args.network:
            _info("network rules not run (weights download from Hugging Face, anonymous "
                  "image pull): export again with --network before opening the PR, so "
                  "PR_BODY.md records them.")
    except Refusal as exc:
        print(f"[export-pr] REFUSED: {exc}", file=sys.stderr)
        return EXIT_COLLISION
    except json.JSONDecodeError as exc:
        print(f"[export-pr] REFUSED: spec is not valid JSON: {exc}",
              file=sys.stderr)
        return EXIT_COLLISION
    except TemplateDrift as exc:
        print(f"[export-pr] ERROR: {exc}", file=sys.stderr)
        return EXIT_INTERNAL

    for ln in plan_lines(out, files, notes, Path(args.into).resolve() if args.apply else None):
        _info(ln)
    if args.check:
        _info(f"CHECK_OK {label} — all required core fields present.")
        return 0
    if args.apply:
        into = Path(args.into).resolve()
        try:
            if not args.dry_run:
                if os.environ.get(_CORE_GATE_ENV) != "1":
                    raise Refusal(
                        f"--apply writes a checkout's curated catalog, so it is maintainer-gated: "
                        f"set {_CORE_GATE_ENV}=1 (export it, or `bash scripts/settings.sh set "
                        f"{_CORE_GATE_ENV}=1`). --dry-run shows the plan without it.")
            code = apply_bundle(root, into, files, states, out=out, dry_run=args.dry_run)
        except Refusal as exc:
            print(f"[export-pr] REFUSED: {exc}", file=sys.stderr)
            return EXIT_COLLISION
        if code == 0 and not args.dry_run:
            _info(f"commit it there, then open the PR with: gh pr create --body-file "
                  f"{out / 'PR_BODY.md'}")
        return code
    if args.dry_run:
        _info("dry-run — nothing written.")
        return 0

    write_bundle(out, files)
    _info(f"bundle ready: copy it onto your PR branch, merge {out / 'registry-entry.yaml'} "
          "with the command inside it, run the full suite (docs/ADDING_MODELS.md "
          f"Steps 4b–7), then open the PR with: gh pr create --body-file {out / 'PR_BODY.md'}")
    print(f"EXPORT_OK {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - thin CLI shim
    try:
        raise SystemExit(main())
    except Refusal as exc:  # defensive: raised outside the validate window
        print(f"[export-pr] REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_COLLISION)
