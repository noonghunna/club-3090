"""The one slug an engine's pin bump boots (docs/NIGHTLY_BUMP_RUNBOOK.md, step 3).

A bump boots one slug per engine, picked by rule, not by what the release notes touch:

  1. candidates: the engine's curated slugs (origin core) that are neither deprecated
     nor upstream-gated. A local slug's compose is gitignored, so git can't date it.
  2. bootable: a candidate whose weights are complete on disk, every folder it mounts
     reading `complete` as `weights.sh show` reads it (weights_folders.weights_complete).
     A bump downloads nothing.
  3. the pick: the latest bootable single-GPU slug; with none, the latest bootable
     dual or multi-GPU slug; with none at all, no pick, and the bump skips its boot
     and says why in the `booted` field of the engine profile's `# pin-current:` line.

"Latest" is the compose added most recently at its current path: the first line of
`git log --diff-filter=A --format=%cs -- <compose_path>` (a path added, deleted and
added again prints one line per add, newest first), run without --follow, which would
date a moved compose by its old path. A tie goes to the slug name that sorts first.
When the dates decide between two or more bootable slugs, the pick refuses
(PickError) rather than ranking blind: on a shallow clone (its graft commit dates
every compose alike), outside a git checkout, or for a slug whose compose has no add
date (not committed yet). One bootable slug needs no ranking, so it is picked there.

needs_force: switch.sh launches a slug without --force only when its status is in
compose_registry.FUNCTIONAL_STATUSES (status_gate).

Callers: weights.sh coverage and the remove note (weights_folders.py),
strata-pin-bump.sh (strata_pin_bump.py) and engine-pin-bump.sh.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

_LIB = Path(__file__).resolve().parent
for _p in (_LIB / "profiles", _LIB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compose_registry  # noqa: E402

NOT_CANDIDATES = frozenset({"deprecated", "upstream-gated"})


class PickError(Exception):
    """The pick can't be made honestly; the message says why and what to do."""


@dataclass(frozen=True)
class Pick:
    engine: str
    slug: str
    status: str
    topology: str           # compose_registry.slug_topology(): single, dual or multi
    added: str              # the compose's add date (YYYY-MM-DD); "" when git can't date a lone pick
    needs_force: bool
    model: str
    weights_variant: str
    compose_path: str

    def switch_cmd(self) -> str:
        return f"bash scripts/switch.sh {'--force ' if self.needs_force else ''}{self.slug}"

    def to_dict(self) -> dict:
        return {**asdict(self), "switch": self.switch_cmd()}


def needs_force(status: str) -> bool:
    return status not in compose_registry.FUNCTIONAL_STATUSES


def _candidate(entry: dict) -> bool:
    return entry.get("origin", "core") == "core" and entry.get("status") not in NOT_CANDIDATES


def candidates(registry: dict, engine: str) -> list[str]:
    return sorted(s for s, e in registry.items() if e.get("engine") == engine and _candidate(e))


def engines(registry: dict) -> list[str]:
    """Every engine with at least one candidate slug."""
    return sorted({str(e["engine"]) for e in registry.values() if e.get("engine") and _candidate(e)})


def bootable(registry: dict, engine: str, complete: Callable[[str], bool]) -> list[str]:
    """The engine's candidates whose weights are complete (``complete(slug)``)."""
    return [s for s in candidates(registry, engine) if complete(s)]


class Dater:
    """Compose add dates from git, one `git log` per path, cached. The user's git config
    can't bend the rule: log.follow=true would add --follow to a one-path `git log`, and
    log.showSignature would print ahead of the date, so both are pinned off."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._checked: Optional[str] = None    # None = not yet; "" = fine; else the refusal
        self._dates: dict[str, str] = {}

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(["git", "-C", str(self.root), "-c", "log.follow=false",
                                   "-c", "log.showSignature=false", *args], capture_output=True,
                                  encoding="utf-8", errors="replace", timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PickError(f"git could not run in {self.root}: {exc}") from None

    def check(self) -> None:
        if self._checked is None:
            p = self._git("rev-parse", "--is-shallow-repository")
            if p.returncode != 0:
                self._checked = (f"{self.root} is not a git checkout, so its composes can't be dated "
                                 f"({(p.stderr or p.stdout).strip()[:200]})")
            elif p.stdout.strip() == "true":
                self._checked = (f"{self.root} is a shallow clone: its graft commit dates every compose "
                                 "alike, so the latest can't be told. Run `git fetch --unshallow` first")
            else:
                self._checked = ""
        if self._checked:
            raise PickError(self._checked)

    def date(self, compose_path: str) -> str:
        """The most recent add of the path (the first line git prints), "" when none."""
        if compose_path not in self._dates:
            self.check()
            p = self._git("log", "--diff-filter=A", "--format=%cs", "--", compose_path)
            if p.returncode != 0:
                raise PickError(f"git log failed for {compose_path}: {(p.stderr or p.stdout).strip()[:200]}")
            lines = p.stdout.split()
            if lines and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", lines[0]):
                raise PickError(f"git log printed {lines[0][:40]!r} for {compose_path}, not a date")
            self._dates[compose_path] = lines[0] if lines else ""
        return self._dates[compose_path]


def pick(root: Path, registry: dict, engine: str, complete: Callable[[str], bool], *,
         dater: Optional[Dater] = None) -> Optional[Pick]:
    """The engine's boot pick, or None when no candidate's weights are complete."""
    ok = bootable(registry, engine, complete)
    singles = [s for s in ok if compose_registry.slug_topology(s) == "single"]
    tier = singles or ok
    if not tier:
        return None
    dater = dater or Dater(root)
    cp = {s: str(registry[s].get("compose_path") or "") for s in tier}
    if len(tier) == 1:
        try:
            added = {tier[0]: dater.date(cp[tier[0]])}   # shown, never decisive
        except PickError:
            added = {tier[0]: ""}
    else:
        added = {s: dater.date(cp[s]) for s in tier}
        undated = [s for s in tier if not added[s]]
        if undated:
            raise PickError(f"no git add date for the compose of {', '.join(undated)} (not committed?), so the "
                            "latest of the bootable slugs can't be told; commit it, or name the slug by hand")
    best = sorted(sorted(tier), key=lambda s: added[s], reverse=True)[0]   # stable: ties stay alphabetical
    e = registry[best]
    status = str(e.get("status") or "")
    return Pick(engine=engine, slug=best, status=status, topology=compose_registry.slug_topology(best) or "",
                added=added[best],
                needs_force=needs_force(status), model=str(e.get("model") or ""),
                weights_variant=str(e.get("weights_variant") or ""), compose_path=cp[best])


def skip_reason(engine: str) -> str:
    """What the `booted` field says when there is no pick (no ` · `: it separates the fields)."""
    return f"none: no {engine} slug had complete weights on the rig's disk (a pin bump downloads none)"


def pick_on_disk(root: Path, engine: str) -> tuple[Optional[Pick], Path]:
    """The pick on this rig: MODEL_DIR and the file knobs from the environment, then
    the saved settings, as weights.sh reads them. One index of the engine's candidates.

    "No pick" is a claim about the rig's disk, so it is made only from a MODEL_DIR that
    is a directory and that someone set: a models disk that isn't mounted, or settings
    that didn't load (the checkout's models-cache/ standing in), refuse instead."""
    import weights_folders as wf  # noqa: PLC0415 — lazy: weights_folders imports this module
    root = Path(root)
    model_dir, source = wf.locate_model_dir(root)
    if not model_dir.is_dir():
        where = ("the default: set neither in the environment nor in your settings" if source == "default"
                 else f"from the {source}")
        raise PickError(f"MODEL_DIR {model_dir} ({where}) is not a directory: is the models disk mounted? "
                        "A missing folder is not a disk with no weights")
    try:
        registry = compose_registry.get_registry()
        idx = wf.build_index(root, model_dir, global_knobs=wf.resolve_file_knobs(root),
                             slugs=set(candidates(registry, engine)))
    except SystemExit as exc:  # weights.py exits when its reader can't run (no PyYAML)
        raise PickError(f"the weights reader could not run (exit {exc.code}; is PyYAML installed?)") from None
    except Exception as exc:  # WeightsError, LocalRegistryError
        raise PickError(f"the weights on disk could not be read: {exc}") from None
    p = pick(root, idx.registry, engine, lambda s: wf.weights_complete(idx, s))
    if p is None and source == "default":
        raise PickError(f"no {engine} slug has complete weights under {model_dir}, the checkout's models-cache/, "
                        "which stands in because MODEL_DIR is set neither in the environment nor in your settings. "
                        "Set MODEL_DIR (bash scripts/settings.sh set MODEL_DIR=...) before saying the rig has none")
    return p, model_dir
