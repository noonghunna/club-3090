"""c3's door to QEngine's steering vectors (docs/engines/QENGINE.md → Activation steering).

Everything here is the vector tool's (``scripts/lib/steering.py``, behind
``scripts/steering.sh``) or the launch-settings resolver's, called in-process:

    which vectors fit, and what is on disk    steering.for_model()
    download / remove                         steering.get() / steering.remove()
    what the next launch uses, and saving it  STEERING, through launch_settings_store
                                              (``switch.sh --explain / --set``)
    what the running server has loaded        steering.served_state()

So a vector turned on here is on for ``switch.sh`` too, and the other way round.
Nothing here decides whether a vector fits, and nothing downloads one unasked.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from . import launch_settings_store as _launch

KNOB = "STEERING"
OFF = "off"


def tool():
    """The ``scripts.lib.steering`` module, found the way the resolver is."""
    _launch.resolver()                  # puts the repo root on sys.path
    from scripts.lib import steering
    return steering


@dataclass
class Row:
    """One vector this slug can use (or a file of yours that it can't, with the reason)."""

    name: str
    state: str                          # steering.py's INCLUDED | READY | MISSING | STALE | OWN
    disk: str                           # the same, in words
    size: str = ""
    effect: str = ""
    warning: str = ""
    detail: str = ""                    # mode, layers, scale
    source: str = ""                    # the Hugging Face repo
    license: str = ""
    problem: str = ""                   # why it can't be used ("" = usable)
    default_pick: bool = False          # the catalogue's vector for this model

    @property
    def missing(self) -> bool:
        return self.state in ("missing", "stale")


@dataclass
class SteeringView:
    slug: str
    model: str = ""
    supported: bool = False             # its compose reads STEERING
    reason: str = ""                    # why there is nothing to show
    folder: str = ""
    rows: list[Row] = field(default_factory=list)
    value: str = OFF                    # the next launch's STEERING ("off" when unset)
    source: str = ""                    # the layer it comes from; "" when nothing sets it
    errors: list[str] = field(default_factory=list)      # why the next launch would be refused
    compose_path: str = ""
    # The running container of this slug: None = none found, or it doesn't answer.
    running: Optional[tuple[Optional[str], list[str]]] = None

    def row(self, name: Optional[str]) -> Optional[Row]:
        return next((r for r in self.rows if r.name == name), None)

    @property
    def usable(self) -> list[Row]:
        return [r for r in self.rows if not r.problem]

    @property
    def offer(self) -> Optional[Row]:
        """The catalogue's vector for this model while it isn't on disk."""
        return next((r for r in self.rows if r.default_pick and r.missing), None)


def split(value: str) -> tuple[Optional[str], bool]:
    """A STEERING value → (vector name or None for off, only on request?)."""
    return tool().parse_value(value)


def on_request(name: str) -> str:
    """The STEERING value that loads a vector for the requests that ask for it only."""
    return name + tool().ON_REQUEST


def view(slug: str, repo_root, environ: Optional[Mapping[str, str]] = None,
         loaded: Optional[Mapping[str, str]] = None) -> SteeringView:
    """The slug's vectors and what its next launch uses. Blocking (reads the
    registry, the vectors folder and the settings): call it off the UI thread."""
    st = tool()
    env = os.environ if environ is None else environ
    s = st.slug_info(slug, repo_root)
    if s is None:
        return SteeringView(slug, reason="not a catalogue slug")
    if not s.reads_steering:
        return SteeringView(slug, s.model, reason="only the QEngine slugs can be steered")
    out = SteeringView(slug, s.model, supported=True, folder=str(st.vectors_dir(env, repo_root)))
    try:
        found = st.for_model(s.model, st.vectors_dir(env, repo_root), st.catalogue(),
                             st.checkpoint_of(s, env, repo_root))
    except st.SteeringError as exc:
        return SteeringView(slug, s.model, reason=str(exc))
    out.rows = [Row(v.name, v.state, v.state_text, st.human_size(v.size) if v.size else "", v.effect,
                    v.warning, v.detail, v.source, v.license, v.problem, v.default_pick) for v in found]
    lv = _launch.view(slug, repo_root, environ, loaded)
    knob = lv.knob(KNOB) if lv.available else None
    if not lv.available:
        out.errors = [lv.reason]
    if knob is not None:
        out.compose_path, out.errors = lv.compose_path, list(knob.errors)
        if knob.raw not in (None, "") and not knob.secret:
            out.value, out.source = knob.raw, knob.source
    return out


def get(name: str, repo_root, environ: Optional[Mapping[str, str]] = None) -> str:
    """Download one vector; the tool's own sentence about it. Raises SteeringFailed."""
    st = tool()
    try:
        return st.get(name, environ, repo_root)[1]
    except st.SteeringError as exc:
        raise SteeringFailed(str(exc)) from None


def remove(name: str, repo_root, environ: Optional[Mapping[str, str]] = None) -> tuple[str, list[str]]:
    """Delete a downloaded vector → (the tool's sentence, the slugs still set to use it).
    The tool refuses a file of yours and one that is part of QEngine."""
    st = tool()
    try:
        return st.remove(name, environ, repo_root), st.set_for(name, environ)
    except st.SteeringError as exc:
        raise SteeringFailed(str(exc)) from None


def served(url: str) -> Optional[tuple[Optional[str], list[str]]]:
    return tool().served_state(url)


class SteeringFailed(Exception):
    """A download or removal that didn't happen; the message is the tool's."""


# ── words both screens use ──────────────────────────────────────────────────


def value_words(value: str) -> str:
    """'off' | 'ON' | 'only when asked'."""
    name, on_request = split(value)
    if name is None:
        return "off"
    return "only when asked" if on_request else "ON"


def source_words(source: str) -> str:
    """Where the next launch's value comes from, for a person ('' = nothing sets it)."""
    if source in ("", "compose default"):
        return ""
    return {"this slug": "saved for this slug", "shell": "set in your shell"}.get(source, f"from {source}")


def short_note(row: Optional[Row]) -> str:
    """What a vector does, in a few words for a card; the [V] screen has the full text."""
    if row is not None and row.effect == "Refusal removal":
        return "the model refuses far less"
    return (row.effect if row is not None else "") or "your own vector"


def launch_pairs(choice: Optional[str]) -> list[str]:
    """The serve command's environment for a this-launch-only choice (None = as saved)."""
    return [] if choice is None else [f"{KNOB}={choice}"]


def next_value(view_: SteeringView, current: str) -> str:
    """[v]: the value after ``current`` — off, then each usable vector for every
    request, then the same vector only when asked."""
    values: list[Any] = [OFF] + [v for r in view_.usable for v in (r.name, on_request(r.name))]
    if view_.value not in values:
        values.append(view_.value)
    i = values.index(current) if current in values else -1
    return values[(i + 1) % len(values)]
