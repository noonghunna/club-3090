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
variant first. Every repo tried is printed.

Outcomes (exit codes of the CLI): pass 0 · fail 1 · warn 3 — a warn is never a
pass and never a failure:
  fail  a MISMATCH or STALE field; a declared ``facts_source`` whose config.json
        can't be read (401, 404, malformed — a typo never falls through to
        another repo); with ``--strict``, a profile with no readable config.json
        that is not on the GGUF-only allowlist, or a check that compared nothing
  warn  HF unreachable (transport error, 429, 5xx, a 403 on a declared source):
        "facts unverified: HF unreachable (<reason>)"; a profile on the GGUF-only
        allowlist (``model-facts-unchecked.txt``); without ``--strict``, any
        profile with no readable config.json

The GGUF-only allowlist holds the profiles that had no config.json source when
this check landed. It only shrinks: ``allowlist_problems()`` (run by
scripts/tests/test-check-model-facts.sh) fails an entry that declares
``facts_source:`` or resolves to a candidate repo, a profile that is gone, and
any id that is not in the frozen copy, whose sha256 is pinned below.

Consumers: scripts/check-model-facts.py (CLI), scripts/preflight-add-model.sh,
export_pr.py --network (new models only).
"""

from __future__ import annotations

import hashlib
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

# The GGUF-only profiles that had no config.json source on 2026-12-02. The live
# list only shrinks; the frozen copy never changes (its hash is pinned here), so an
# id can't be added to the live list to get past --strict.
UNCHECKED_ALLOWLIST = _PROFILES / "model-facts-unchecked.txt"
UNCHECKED_FROZEN = _PROFILES / "model-facts-unchecked-frozen.txt"
UNCHECKED_FROZEN_SHA256 = "dad55fd9f4a4701b64924ee7213702e5bb4445c3405bc5a66c88bd779ec39140"

EXIT_PASS, EXIT_FAIL, EXIT_USAGE, EXIT_WARN = 0, 1, 2, 3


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
    unchecked: str = ""           # no config.json could be read: why
    unreachable: str = ""         # HF could not be reached: why (a warn, never a pass)
    source_error: str = ""        # the declared facts_source could not be read (a fail)
    allowlisted: bool = False     # on the GGUF-only allowlist
    fields: list[FieldResult] = field(default_factory=list)
    tried: list[str] = field(default_factory=list)

    @property
    def compared(self) -> int:
        return sum(f.verdict in ("ok", "MISMATCH", "overridden", "STALE") for f in self.fields)

    @property
    def failures(self) -> list[FieldResult]:
        return [f for f in self.fields if f.verdict in ("MISMATCH", "STALE")]

    def outcome(self, strict: bool) -> str:
        if self.failures or self.source_error:
            return "fail"
        if self.unreachable:
            return "warn"
        if self.unchecked:
            return "fail" if (strict and not self.allowlisted) else "warn"
        if self.compared == 0:
            return "fail" if strict else "warn"
        return "pass"

    def ok(self, strict: bool) -> bool:
        return self.outcome(strict) == "pass"

    def lines(self, strict: bool) -> list[str]:
        out = [f"model {self.model_id} ({self.profile_path})"]
        out += [f"  tried       {t}" for t in self.tried]
        verdict = self.outcome(strict)
        if self.source_error:
            return out + [f"  FAIL: {self.source_error}"]
        if self.unreachable:
            return out + [f"  WARN: facts unverified: HF unreachable ({self.unreachable})"]
        if self.unchecked:
            if verdict == "fail":
                return out + [f"  FAIL: {self.unchecked}"]
            why = (f" (on the GGUF-only allowlist, {UNCHECKED_ALLOWLIST.name})"
                   if self.allowlisted else "")
            return out + [f"  WARN: facts unverified: {self.unchecked}{why}"]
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
        word = {"pass": "ok", "fail": "FAIL", "warn": "WARN"}[verdict]
        tail = " — nothing was compared" if self.compared == 0 else ""
        out.append(f"  {word}: {self.compared} field(s) compared, {len(self.failures)} failing{tail}")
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


def declared_source(data: dict[str, Any]) -> Optional[str]:
    src = data.get("facts_source")
    return str(src["hf_repo"]) if isinstance(src, dict) and src.get("hf_repo") else None


def candidate_repos(data: dict[str, Any]) -> list[str]:
    """Repos whose config.json may describe this model: facts_source first, then
    every non-GGUF main-weights repo, the default variant's first."""
    repos: list[str] = []
    if declared_source(data):
        repos.append(declared_source(data))
    weights = data.get("weights") or {}
    order = [data.get("default_weight_variant")] + [v for v in weights if v != data.get("default_weight_variant")]
    for v in order:
        meta = weights.get(v) if v else None
        if not isinstance(meta, dict):
            continue
        fmt = str(meta.get("format", "")).lower()
        # GGUF files have no config.json: `gguf`, or an engine's own GGUF set (`qengine-gguf`)
        if fmt == "gguf" or fmt.endswith("-gguf") or meta.get("kind") not in (None, "main"):
            continue
        for r in [meta.get("hf_repo"), *(meta.get("hf_repos") or [])]:
            if r and str(r) not in repos:
                repos.append(str(r))
    return repos


# ── the GGUF-only allowlist ─────────────────────────────────────────────────
def _ids(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def _frozen_ids(frozen: Path = UNCHECKED_FROZEN, sha256: str = UNCHECKED_FROZEN_SHA256
                ) -> Optional[set[str]]:
    """The frozen ids, or None when the file is missing or no longer hashes to the pin."""
    try:
        raw = frozen.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != sha256:
        return None
    return set(_ids(frozen))


def unchecked_allowlist() -> set[str]:
    """Live allowlist ∩ the frozen copy (an id added to the live list only is ignored)."""
    frozen = _frozen_ids()
    if not frozen:
        return set()
    try:
        return set(_ids(UNCHECKED_ALLOWLIST)) & frozen
    except OSError:
        return set()


def allowlist_problems(models_dir: Path = CORE_MODELS, allowlist: Path = UNCHECKED_ALLOWLIST,
                       frozen: Path = UNCHECKED_FROZEN,
                       sha256: str = UNCHECKED_FROZEN_SHA256) -> list[str]:
    """Every reason the GGUF-only allowlist is wrong (offline)."""
    problems: list[str] = []
    fz = _frozen_ids(frozen, sha256)
    if fz is None:
        problems.append(f"{frozen.name} is missing or changed (sha256 pinned in model_facts.py): "
                        f"it never changes — shrink {allowlist.name} instead")
    seen: set[str] = set()
    for mid in _ids(allowlist):
        where = f"{allowlist.name}: {mid}"
        if mid in seen:
            problems.append(f"{where} is listed twice")
        seen.add(mid)
        if fz is not None and mid not in fz:
            problems.append(f"{where} was not GGUF-only without a config.json source when the "
                            f"list was frozen — declare facts_source: instead")
        path = models_dir / f"{mid}.yml"
        if not path.is_file():
            problems.append(f"{where}: no such profile any more — delete the line")
            continue
        data = compat._load_yaml(path)
        if declared_source(data):
            problems.append(f"{where} declares facts_source: now — delete the line")
        elif candidate_repos(data):
            problems.append(f"{where} has a repo to read config.json from now "
                            f"({candidate_repos(data)[0]}) — delete the line")
    return problems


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


class _StatusRecorder:
    """Wraps the deriver's fetcher so the HTTP status behind a DeriverError is known."""

    def __init__(self, inner):
        self.inner = inner
        self.status: Optional[int] = None

    def get(self, url, headers=None, range_=None):
        r = self.inner.get(url, headers=headers, range_=range_)
        self.status = r.status
        return r


@dataclass
class Fetched:
    config: Optional[dict] = None
    repo: str = ""
    tried: list[str] = field(default_factory=list)
    unreachable: str = ""
    source_error: str = ""


def fetch_config(repos: list[str], *, declared: Optional[str] = None, fetcher=None,
                 hf_token: Optional[str] = None) -> Fetched:
    """config.json through the deriver's own fetch, repo by repo. HF unreachable
    (transport error, 429, 5xx) stops with ``unreachable``; the declared
    facts_source failing any other way stops with ``source_error`` (never a fall
    through); a weights repo without a readable config.json moves on."""
    fetcher = fetcher or deriver.HttpFetcher()
    hf_token = hf_token or os.environ.get("HF_TOKEN") or None
    res = Fetched()
    for repo in repos:
        rec = _StatusRecorder(fetcher)
        label = f"{repo} (facts_source)" if repo == declared else repo
        try:
            cfg, err = deriver._fetch_config_json(repo, rec, hf_token)
        except deriver.NetworkError as exc:
            res.tried.append(f"{label}: network error ({exc})")
            res.unreachable = f"network error: {exc}"
            return res
        st = rec.status
        if err is None and isinstance(cfg, dict):
            res.tried.append(f"{label}: config.json read")
            res.config, res.repo = cfg, repo
            return res
        res.tried.append(f"{label}: HTTP {st} — {err}")
        if st == 429 or (st is not None and st >= 500) or (repo == declared and st == 403):
            res.unreachable = f"HTTP {st} from {repo}"
            return res
        if repo == declared:
            res.source_error = (f"facts_source {repo}: its config.json can't be read (HTTP {st}: "
                                f"{err}) — fix the repo name")
            return res
    return res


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


def check(profile_path: Path, *, config_json: Optional[Path] = None, fetcher=None,
          allowlist: Optional[set[str]] = None) -> Report:
    data = load_profile(profile_path)
    rep = Report(model_id=str(data.get("id") or profile_path.stem), profile_path=profile_path)
    rep.allowlisted = rep.model_id in (unchecked_allowlist() if allowlist is None else allowlist)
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
        got = fetch_config(repos, declared=declared_source(data), fetcher=fetcher)
        rep.tried = got.tried
        if got.unreachable or got.source_error:
            rep.unreachable, rep.source_error = got.unreachable, got.source_error
            return rep
        if got.config is None:
            rep.unchecked = "could not read a config.json from " + ", ".join(repos)
            return rep
        config, slug = got.config, got.repo
        rep.source = f"https://huggingface.co/{slug} (main)"
    rep.fields = compare(data, config, slug)
    return rep


_RANK = {"pass": 0, "warn": 1, "fail": 2}
_EXIT = {"pass": EXIT_PASS, "warn": EXIT_WARN, "fail": EXIT_FAIL}


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="check-model-facts.py",
        description="Compare a model profile's architecture dims with the config.json its "
                    "weights repo ships (network) or a fixture (--config-json). Exit 0 pass, "
                    "1 fail, 3 warn (unverified: never a pass).")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", action="append", metavar="ID",
                       help="model id (core models/ first, then profiles-local/models.d); repeatable")
    which.add_argument("--profile", type=Path, metavar="PATH", help="a model profile YAML file")
    which.add_argument("--check-allowlist", action="store_true",
                       help=f"check {UNCHECKED_ALLOWLIST.name} against the profiles (offline)")
    ap.add_argument("--config-json", type=Path, metavar="PATH",
                    help="read this config.json instead of fetching one (offline; one model)")
    ap.add_argument("--strict", action="store_true",
                    help="also fail a profile with no readable config.json (unless allowlisted) "
                         "or a check that compared nothing")
    a = ap.parse_args(argv)
    if a.check_allowlist:
        problems = allowlist_problems()
        for p in problems:
            print(f"  ✗ {p}")
        n = len(_ids(UNCHECKED_ALLOWLIST))
        print(f"check-model-facts: allowlist {'FAIL' if problems else 'ok'} ({n} GGUF-only "
              f"profile(s) listed, frozen copy {'unchanged' if _frozen_ids() else 'CHANGED'})")
        return EXIT_FAIL if problems else EXIT_PASS
    try:
        paths = [a.profile] if a.profile else [profile_path_for(m) for m in a.model]
    except FileNotFoundError as exc:
        print(f"check-model-facts: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if a.config_json and len(paths) != 1:
        print("check-model-facts: --config-json takes exactly one model", file=sys.stderr)
        return EXIT_USAGE
    worst = "pass"
    for p in paths:
        try:
            rep = check(p, config_json=a.config_json)
        except (compat.ProfileError, OSError, ValueError) as exc:
            print(f"check-model-facts: FAIL {p}: {exc}", file=sys.stderr)
            worst = "fail"
            continue
        print("\n".join(rep.lines(a.strict)))
        o = rep.outcome(a.strict)
        if _RANK[o] > _RANK[worst]:
            worst = o
    return _EXIT[worst]
