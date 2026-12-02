"""Model-facts check: a model profile's architecture dims vs config.json.

A model profile (``scripts/lib/profiles/models/<id>.yml``) states the dims every
VRAM / KV / ctx computation in the catalog starts from. They are typed in by
hand, so a mis-copied layer count or head count is invisible until a boot
disagrees. This reads the ``config.json`` the profile's own weights repo ships
(or a fixture) through the deriver's reader (``deriver.spec_from_config`` — the
same ``config_facts`` / ``ModelSpec`` path ``derive()`` uses, no third parser)
and compares it, field by field, with what the profile says.

Fields (``compat.MODEL_FACT_FIELDS``): hidden_size, num_hidden_layers,
num_attn_heads, num_kv_heads, head_dim_attn, max_ctx_supported, num_experts,
num_experts_per_tok, sliding_window.

Per field:
  ok          the profile and config.json agree
  MISMATCH    they differ and no override explains it           → fails
  overridden  they differ and `architecture_overrides.<field>.reason` says why
  STALE       an override exists but the values now agree       → fails
              (delete the override: the exception is no longer needed)
  unverified  config.json has no value for it (or only the deriver's labeled
              131072 max-ctx fallback) — nothing to compare
  absent      config.json has it, the profile doesn't declare it — reported

Where config.json comes from, in order: ``--config-json`` (a fixture; offline),
``facts_source.hf_repo``, then the profile's non-GGUF weights repos, default
variant first. A GGUF-only model has no config.json: point ``facts_source`` at
its base repo. With ``--strict`` a check that could not run (no source, a
network error, a 404, zero fields compared) fails; without it, it is reported
UNCHECKED and passes.

Consumers: scripts/check-model-facts.py (CLI), scripts/preflight-add-model.sh,
export_pr.py --network.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import compat, deriver

FIELDS = compat.MODEL_FACT_FIELDS

_PROFILES = Path(__file__).resolve().parent
CORE_MODELS = _PROFILES / "models"
LOCAL_MODELS = _PROFILES.parent / "profiles-local" / "models.d"


@dataclass
class FieldResult:
    field: str
    verdict: str                  # ok | MISMATCH | overridden | STALE | unverified | absent
    profile: Any = None
    config: Any = None
    source: str = ""              # the Fact source (config.json:<key>)
    note: str = ""


@dataclass
class Report:
    model_id: str
    profile_path: Path
    source: str = ""              # the repo / fixture config.json was read from
    unchecked: str = ""           # why no config.json could be read ("" = it was)
    fields: list[FieldResult] = field(default_factory=list)
    tried: list[str] = field(default_factory=list)

    @property
    def compared(self) -> int:
        return sum(f.verdict in ("ok", "MISMATCH", "overridden", "STALE") for f in self.fields)

    @property
    def failures(self) -> list[FieldResult]:
        return [f for f in self.fields if f.verdict in ("MISMATCH", "STALE")]

    def ok(self, strict: bool) -> bool:
        if self.failures:
            return False
        if strict and (self.unchecked or self.compared == 0):
            return False
        return True

    def lines(self, strict: bool) -> list[str]:
        out = [f"model {self.model_id} ({self.profile_path})"]
        if self.unchecked:
            word = "FAIL" if strict else "UNCHECKED"
            out.append(f"  {word}: {self.unchecked}")
            for t in self.tried:
                out.append(f"    tried {t}")
            return out
        out.append(f"  config.json: {self.source}")
        for f in self.fields:
            if f.verdict == "ok":
                out.append(f"  ok          {f.field} = {f.profile}  ({f.source})")
            elif f.verdict == "MISMATCH":
                out.append(f"  MISMATCH    {f.field}: profile {f.profile} != config.json {f.config}"
                           f"  ({f.source}) — fix the profile, or declare "
                           f"architecture_overrides.{f.field}.reason")
            elif f.verdict == "overridden":
                out.append(f"  overridden  {f.field}: profile {f.profile}, config.json {f.config}"
                           f" — {f.note}")
            elif f.verdict == "STALE":
                out.append(f"  STALE       {f.field}: overridden, but profile and config.json both "
                           f"say {f.profile} now — delete architecture_overrides.{f.field}")
            elif f.verdict == "absent":
                out.append(f"  absent      {f.field}: config.json says {f.config} ({f.source}); "
                           f"the profile does not declare it")
            else:
                out.append(f"  unverified  {f.field} = {f.profile}: {f.note}")
        n_fail = len(self.failures)
        verdict = "FAIL" if not self.ok(strict) else "ok"
        tail = "" if self.compared or not strict else " — nothing was compared"
        out.append(f"  {verdict}: {self.compared} field(s) compared, {n_fail} failing{tail}")
        return out


# ── profile side ────────────────────────────────────────────────────────────
def profile_path_for(model_id: str) -> Path:
    """Core profile first, then the local layer's models.d (core wins an id
    collision, as in compat._merge_models)."""
    for d in (CORE_MODELS, LOCAL_MODELS):
        p = d / f"{model_id}.yml"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"no model profile {model_id!r} in {CORE_MODELS} or {LOCAL_MODELS}")


def load_profile(path: Path) -> dict[str, Any]:
    """The raw profile dict, after the loader's own validation (unknown keys,
    the override / facts_source shapes) — a temp copy gets the same checks."""
    data = compat._load_yaml(path)
    compat._model(data, path)
    return data


def candidate_repos(data: dict[str, Any]) -> list[str]:
    """Repos whose config.json may describe this model: facts_source first, then
    every non-GGUF main-weights repo, the default variant's first."""
    repos: list[str] = []
    src = data.get("facts_source")
    if isinstance(src, dict) and src.get("hf_repo"):
        repos.append(str(src["hf_repo"]))
    weights = data.get("weights") or {}
    order = [data.get("default_weight_variant")] + [v for v in weights if v != data.get("default_weight_variant")]
    for v in order:
        meta = weights.get(v) if v else None
        if not isinstance(meta, dict):
            continue
        if str(meta.get("format", "")).lower() == "gguf" or meta.get("kind") not in (None, "main"):
            continue
        for r in [meta.get("hf_repo"), *(meta.get("hf_repos") or [])]:
            if r and str(r) not in repos:
                repos.append(str(r))
    return repos


# ── config side ─────────────────────────────────────────────────────────────
def config_values(spec) -> dict[str, tuple[Any, str]]:
    """{field: (value, Fact source)} from a ModelSpec, for the checked fields.
    The deriver's max-ctx default (provenance ``fallback``) is not card truth and
    is left out."""
    out: dict[str, tuple[Any, str]] = {}
    for name in ("hidden_size", "num_hidden_layers", "num_attn_heads", "num_kv_heads",
                 "head_dim_attn", "max_ctx_supported"):
        f = getattr(spec, name)
        if f is not None and f.value is not None and f.provenance != "fallback":
            out[name] = (f.value, f.source)
    for name, blk, attr in (("num_experts", "moe", "num_experts"),
                            ("num_experts_per_tok", "moe", "experts_per_tok"),
                            ("sliding_window", "swa", "sliding_window")):
        b = getattr(spec, blk)
        f = getattr(b, attr) if b is not None else None
        if f is not None and f.value is not None:
            out[name] = (f.value, f.source)
    return out


def fetch_config(repos: list[str], *, fetcher=None, hf_token: Optional[str] = None
                 ) -> tuple[Optional[dict], str, list[str]]:
    """(config, repo it came from, what was tried) through the deriver's own
    config.json fetch. A 404 moves on to the next repo; a network error stops."""
    fetcher = fetcher or deriver.HttpFetcher()
    hf_token = hf_token or os.environ.get("HF_TOKEN") or None
    tried: list[str] = []
    for repo in repos:
        try:
            cfg, err = deriver._fetch_config_json(repo, fetcher, hf_token)
        except deriver.NetworkError as exc:
            tried.append(f"{repo}: network error ({exc})")
            return None, "", tried
        if err is None and isinstance(cfg, dict):
            return cfg, repo, tried
        tried.append(f"{repo}: {err}")
    return None, "", tried


# ── the comparison ──────────────────────────────────────────────────────────
def compare(data: dict[str, Any], config: dict[str, Any], slug: str) -> list[FieldResult]:
    spec = deriver.spec_from_config(slug, config)
    cfg = config_values(spec)
    overrides = data.get("architecture_overrides") or {}
    out: list[FieldResult] = []
    for name in FIELDS:
        pv = data.get(name)
        cv, src = cfg.get(name, (None, ""))
        ov = overrides.get(name)
        if pv is None:
            if cv is not None:
                out.append(FieldResult(name, "absent", None, cv, src))
            continue
        if cv is None:
            note = "config.json has no value for it"
            if name == "max_ctx_supported" and spec.max_ctx_supported is not None:
                note = "config.json has no max_position_embeddings (the 131072 default is not a fact)"
            out.append(FieldResult(name, "unverified", pv, None, src, note))
            continue
        if pv == cv:
            out.append(FieldResult(name, "STALE" if ov else "ok", pv, cv, src))
        elif ov:
            out.append(FieldResult(name, "overridden", pv, cv, src, str(ov.get("reason", "")).strip()))
        else:
            out.append(FieldResult(name, "MISMATCH", pv, cv, src))
    return out


def check(profile_path: Path, *, config_json: Optional[Path] = None, fetcher=None) -> Report:
    data = load_profile(profile_path)
    rep = Report(model_id=str(data.get("id") or profile_path.stem), profile_path=profile_path)
    if config_json is not None:
        config = json.loads(Path(config_json).read_text(encoding="utf-8"))
        rep.source = f"fixture {config_json}"
        slug = str(config_json)
    else:
        repos = candidate_repos(data)
        if not repos:
            rep.unchecked = ("no repo with a config.json: every weights variant is GGUF or has no "
                             "hf_repo — add facts_source: {hf_repo: <base repo>}")
            return rep
        config, slug, rep.tried = fetch_config(repos, fetcher=fetcher)
        if config is None:
            rep.unchecked = "could not read a config.json from " + ", ".join(repos)
            return rep
        rep.source = f"https://huggingface.co/{slug} (main)"
    rep.fields = compare(data, config, slug)
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="check-model-facts.py",
        description="Compare a model profile's architecture dims with the config.json its "
                    "weights repo ships (network) or a fixture (--config-json).")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", action="append", metavar="ID",
                       help="model id (core models/ first, then profiles-local/models.d); repeatable")
    which.add_argument("--profile", type=Path, metavar="PATH", help="a model profile YAML file")
    ap.add_argument("--config-json", type=Path, metavar="PATH",
                    help="read this config.json instead of fetching one (offline; one model)")
    ap.add_argument("--strict", action="store_true",
                    help="also fail when the check could not run or compared nothing")
    a = ap.parse_args(argv)
    try:
        paths = [a.profile] if a.profile else [profile_path_for(m) for m in a.model]
    except FileNotFoundError as exc:
        print(f"check-model-facts: {exc}", file=sys.stderr)
        return 2
    if a.config_json and len(paths) != 1:
        print("check-model-facts: --config-json takes exactly one model", file=sys.stderr)
        return 2
    rc = 0
    for p in paths:
        try:
            rep = check(p, config_json=a.config_json)
        except (compat.ProfileError, OSError, ValueError) as exc:
            print(f"check-model-facts: FAIL {p}: {exc}", file=sys.stderr)
            rc = 1
            continue
        print("\n".join(rep.lines(a.strict)))
        if not rep.ok(a.strict):
            rc = 1
    return rc
