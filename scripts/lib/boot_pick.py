"""The one slug an engine's pin bump boots (docs/NIGHTLY_BUMP_RUNBOOK.md, step 3).

A bump boots one slug per engine, picked by rule, not by what the release notes touch:

  1. candidates: the engine's curated slugs (origin core) that are neither deprecated
     nor upstream-gated. A local slug's compose is gitignored, so git can't date it.
  2. bootable: a candidate whose weights are complete on disk, every folder it mounts
     reading `complete` as `weights.sh show` reads it (weights_folders.weights_complete).
     A bump downloads nothing.
  3. the pick: the latest bootable single-GPU slug; with none, the latest bootable
     dual or multi-GPU slug the rig has the GPUs for (dual needs 2, multi<N> needs N,
     the count its compose's topology directory names); with none at all, no pick, and
     the bump skips its boot and says why in the `booted` field of the engine
     profile's `# pin-current:` line. A rig whose GPU count can't be read gets no
     dual/multi pick, and the reason says so.

The rig's GPU count is the cards launch.sh enumerates: compose_hw_detect_gpus in
scripts/lib/compose-meta.sh (launch.sh picks a slug's cards from it), which tests
fake with CLUB3090_FAKE_GPUS, narrowed to the ones CUDA_VISIBLE_DEVICES selects,
parsed with preflight's selector functions. Preflight's own hardware check (vLLM-kind
slugs whose compose declares its hardware) reads CLUB3090_GPU, then
NVIDIA_VISIBLE_DEVICES, then CUDA_VISIBLE_DEVICES, so a selection in one of the first
two can still make it refuse a vLLM dual/multi pick. The count is read only when the
fallback is reached, so a single-GPU pick never asks nvidia-smi, and at most once per
run (gpu_counter).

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

import compose_facts  # noqa: E402 — topology_cards: the card count a topology directory names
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


# ── the rig's GPUs: the dual/multi fallback takes only slugs the rig can boot ──

def gpus_unread(how: str = "") -> str:
    return ("the dual/multi slugs with complete weights went unpicked "
            f"(couldn't read the rig's GPU count{': ' + how if how else ''})")


def too_few_gpus(n: int, how: str = "") -> str:
    return ("the dual/multi slugs with complete weights need more GPUs than this rig has "
            f"({n}{', ' + how if how else ''})")


# The rows compose_hw_detect_gpus prints, kept when CUDA_VISIBLE_DEVICES ($2) selects
# them, by preflight's selector functions (one parser for both). Prints `narrowed`
# first when that selector names cards, then one index per card. Exit 97, with the
# reason on stderr, when a helper can't be loaded or is gone (renamed): fail closed.
_COUNT_GPUS = r'''
source "$1/scripts/lib/compose-meta.sh" >/dev/null 2>&1 && source "$1/scripts/preflight.sh" >/dev/null 2>&1 \
  || { echo "couldn't load scripts/lib/compose-meta.sh and scripts/preflight.sh" >&2; exit 97; }
declare -F compose_hw_detect_gpus _preflight_selector_is_specific _preflight_selector_normalize \
  _preflight_selector_allows_index >/dev/null \
  || { echo "compose_hw_detect_gpus or preflight.sh's selector functions are gone (renamed?)" >&2; exit 97; }
lines="$(compose_hw_detect_gpus 2>/dev/null)" || exit 1
sel=""
_preflight_selector_is_specific "$2" && { sel="$(_preflight_selector_normalize "$2")"; echo narrowed; }
while IFS=$'\t' read -r idx _; do
  [[ "$idx" =~ ^[0-9]+$ ]] || continue
  _preflight_selector_allows_index "$sel" "$idx" && printf '%s\n' "$idx"
done <<< "$lines"
exit 0
'''


def _one_line(text: str) -> str:
    """Text a reason can quote: one line, whitespace collapsed, no ` · ` (the reason lands
    in the `booted` field of a ` · `-separated `# pin-current:` line)."""
    return " ".join(str(text).split()).replace(" · ", " ")


def shown_selection(value: str) -> str:
    """A CUDA_VISIBLE_DEVICES value as a reason quotes it: each token on one line and
    trimmed, and a GPU (or MIG) UUID cut to its first 8 characters, so a tracked profile
    or a PR summary never carries the rig's UUIDs."""
    toks = []
    for tok in str(value).split(","):
        tok = _one_line(tok)
        if tok[:4].upper() in ("GPU-", "MIG-") and len(tok) > 12:
            tok = tok[:12] + "…"
        toks.append(tok)
    return ",".join(toks)


def rig_gpus(root: Path) -> tuple[Optional[int], str]:
    """(how many GPUs this rig can boot a slug on, and how they were narrowed, for a reason).

    The cards are the ones launch.sh enumerates, compose_hw_detect_gpus
    (scripts/lib/compose-meta.sh), so CLUB3090_FAKE_GPUS, its test seam, answers here
    too. Of them, only those CUDA_VISIBLE_DEVICES selects count. It is read as switch.sh
    reads a setting (the shell, even empty, then your saved settings: club_config) and
    parsed with preflight's selector functions: GPU UUIDs map to indices; empty, `all`
    and `void` select every card. NVIDIA_VISIBLE_DEVICES doesn't narrow the cards a
    compose gets (#1721), so it isn't read.

    (None, "") when the cards can't be read: no nvidia-smi, a failed query, none listed.
    (None, why) when CUDA_VISIBLE_DEVICES selects none of them, or a helper is missing."""
    import club_config  # noqa: PLC0415
    cvd = club_config.get("CUDA_VISIBLE_DEVICES", str(root)) or ""
    try:
        res = subprocess.run(["bash", "-c", _COUNT_GPUS, "_", str(root), cvd], capture_output=True,
                             encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, _one_line(f"counting them failed: {exc}")[:200]
    if res.returncode == 97:
        return None, _one_line(res.stderr)[:200] or "couldn't load the helpers that count them"
    if res.returncode != 0:
        return None, ""
    out = res.stdout.splitlines()
    n = sum(1 for line in out if line.strip().isdigit())
    narrowed = "narrowed" in out
    shown = shown_selection(cvd)
    if not n:
        return None, (f"CUDA_VISIBLE_DEVICES={shown} selects none of its cards" if narrowed else "")
    return n, (f"the cards CUDA_VISIBLE_DEVICES={shown} selects" if narrowed else "")


def partial_count(gpus: Callable[[], tuple[Optional[int], str]]) -> bool:
    """Is ``gpus()`` less than the rig's whole count: unreadable, or narrowed by a selection?"""
    n, how = gpus()
    return n is None or bool(how)


def gpu_counter(root: Path) -> Callable[[], tuple[Optional[int], str]]:
    """rig_gpus(root), read on the first call and kept, so a run over every engine asks once."""
    memo: list[tuple[Optional[int], str]] = []

    def count() -> tuple[Optional[int], str]:
        if not memo:
            memo.append(rig_gpus(root))
        return memo[0]
    return count


def cards_needed(entry: dict) -> Optional[int]:
    """The GPUs a slug boots on: the count its compose's topology directory names
    (compose_facts.topology_cards: single 1, dual 2, multi<N> N); None outside the layout."""
    layout = compose_facts.compose_layout(str(entry.get("compose_path") or ""))
    return compose_facts.topology_cards(layout[0]) if layout else None


def tier(registry: dict, engine: str, complete: Callable[[str], bool],
         gpus: Callable[[], tuple[Optional[int], str]]) -> tuple[list[str], str]:
    """(the slugs the pick ranks, and why there are none).

    The bootable single-GPU slugs; with none, the bootable dual/multi slugs whose card
    count is at most the rig's, ``gpus()`` (rig_gpus(), asked only here). Empty, with ""
    when no candidate's weights are complete, or with the reason when only slugs the rig
    can't be shown to boot have them: too few GPUs, or a GPU count that couldn't be read.
    A slug whose compose sits outside the layout (no card count) is left out."""
    ok = bootable(registry, engine, complete)
    singles = [s for s in ok if compose_registry.slug_topology(s) == "single"]
    if singles or not ok:
        return singles, ""
    n, how = gpus()
    if n is None:
        return [], gpus_unread(how)
    fit = [s for s in ok if (c := cards_needed(registry[s])) is not None and c <= n]
    return (fit, "") if fit else ([], too_few_gpus(n, how))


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
         dater: Optional[Dater] = None,
         gpus: Optional[Callable[[], tuple[Optional[int], str]]] = None) -> tuple[Optional[Pick], str]:
    """(the engine's boot pick, or None, and why none: "" when no candidate's weights are
    complete, else the GPU reason tier() gives). ``gpus`` returns rig_gpus()'s answer,
    asked only for the dual/multi fallback; default gpu_counter(root)."""
    ranked, why = tier(registry, engine, complete, gpus or gpu_counter(root))
    if not ranked:
        return None, why
    dater = dater or Dater(root)
    cp = {s: str(registry[s].get("compose_path") or "") for s in ranked}
    if len(ranked) == 1:
        try:
            added = {ranked[0]: dater.date(cp[ranked[0]])}   # shown, never decisive
        except PickError:
            added = {ranked[0]: ""}
    else:
        added = {s: dater.date(cp[s]) for s in ranked}
        undated = [s for s in ranked if not added[s]]
        if undated:
            raise PickError(f"no git add date for the compose of {', '.join(undated)} (not committed?), so the "
                            "latest of the bootable slugs can't be told; commit it, or name the slug by hand")
    best = sorted(sorted(ranked), key=lambda s: added[s], reverse=True)[0]   # stable: ties stay alphabetical
    e = registry[best]
    status = str(e.get("status") or "")
    return Pick(engine=engine, slug=best, status=status, topology=compose_registry.slug_topology(best) or "",
                added=added[best],
                needs_force=needs_force(status), model=str(e.get("model") or ""),
                weights_variant=str(e.get("weights_variant") or ""), compose_path=cp[best]), ""


def none_found(engine: str, why: str, where: str) -> str:
    """No pick, said where it was looked for: `no <engine> slug has complete weights <where>`,
    or with a GPU reason (tier()), the single-GPU form and the reason."""
    if not why:
        return f"no {engine} slug has complete weights {where}"
    return f"no single-GPU {engine} slug has complete weights {where}, and {why}"


def skip_reason(engine: str, why: str = "") -> str:
    """What the `booted` field says when there is no pick (no ` · `: it separates the fields)."""
    if not why:
        return f"none: no {engine} slug had complete weights on the rig's disk (a pin bump downloads none)"
    return f"none: no single-GPU {engine} slug had complete weights, and {why}"


def pick_on_disk(root: Path, engine: str) -> tuple[Optional[Pick], Path, str]:
    """(the pick on this rig, MODEL_DIR, and why none as pick() says it): MODEL_DIR and
    the file knobs from the environment, then the saved settings, as weights.sh reads
    them. One index of the engine's candidates.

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
    p, why = pick(root, idx.registry, engine, lambda s: wf.weights_complete(idx, s))
    if p is None and source == "default":
        where = (f"under {model_dir} (the checkout's models-cache/, which stands in because MODEL_DIR is set "
                 "neither in the environment nor in your settings)")
        raise PickError(f"{none_found(engine, why, where)}. "
                        "Set MODEL_DIR (bash scripts/settings.sh set MODEL_DIR=...) before saying the rig has none")
    return p, model_dir, why
