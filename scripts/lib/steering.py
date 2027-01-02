#!/usr/bin/env python3
"""steering — QEngine's activation-steering vectors: what fits a slug, fetch, remove, launch check.

A steering vector removes or adds one direction in the model's activations while it
serves (docs/engines/QENGINE.md → Activation steering). The published ones in
``profiles/steering-vectors.json`` remove refusals, so they are OPT-IN everywhere:
nothing here downloads or turns one on by itself, except a launch whose own saved
setting already names the vector.

THE FOLDER   ``qengine-vectors`` in the models folder, next to the weights (``QE_VECTORS_DIR`` moves it),
mounted by every QEngine compose at /vectors. One vector is two files, ``<name>.gguf`` and the
``<name>.json`` description QEngine requires. A vector from the catalogue and one you
put there yourself sit side by side; ours carry a ``club3090`` key in the .json, and
nothing here ever overwrites or deletes a file without it.

WHAT IS FETCHED IS NOT WHAT QENGINE LOADS   The publishers ship a bare .gguf (one of them
named .bin), some without the ``controlvector.layer_count`` field QEngine insists on,
and none with a .json for QEngine. ``get`` checks the download against the catalogue's
sha256, adds the missing field (the vector's own bytes stay as published), writes the
.json, and checks the result against ``ready_sha256``. "Downloaded" always means that
finished pair, never the raw file.

THE SETTING  ``STEERING`` (launch-knobs.json), read by every QEngine compose:
    off                 no vector (the default; also clears QEngine's own QE_STEER*)
    <name>              that vector is loaded, and every request uses it by default
    <name>:on-request   that vector is loaded, and only requests that name it use it

CALLERS  scripts/steering.sh and scripts/setup.sh (list / get / remove), switch.sh
(``launch``, before the running model is stopped), launch_settings.py (``value_error``:
--set, --explain and c3's Launch settings form), the test scripts (``served``, through
steering-state.sh) and c3 (``list --json``).

Standard library only: this is on the launcher path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lib import club_config, model_dirs                  # noqa: E402

CATALOGUE = ROOT / "scripts" / "lib" / "profiles" / "steering-vectors.json"
KNOB = "STEERING"
ON_REQUEST = ":on-request"
# The gateway's second name for a model whose server has a vector loaded: requests to
# <model>-steered use it, requests to <model> get the server's default (litellm_sync.py).
STEERED_SUFFIX = "-steered"
NAME_RE = re.compile(r"(?!(?:off|on|0|1)$)[A-Za-z0-9][A-Za-z0-9._-]*")
# QEngine's own variables; they and STEERING would both pick the vector, so only one may.
ENGINE_VARS = ("QE_STEERING", "QE_STEER", "QE_STEER_DIR")
HF_BASE_ENV = "CLUB3090_STEERING_HF_BASE"                        # test seam
INCLUDED, READY, MISSING, STALE, OWN = "included", "ready", "missing", "stale", "own"
STATE_TEXT = {
    INCLUDED: "included in QEngine",
    READY: "downloaded",
    MISSING: "not downloaded",
    STALE: "on disk, but not the catalogue's version (get repairs it)",
    OWN: "yours",
}


class SteeringError(Exception):
    """A problem worth one plain sentence to the user."""


class OtherModel(str):
    """A fit_error reason: the vector is fine, but belongs to another model."""


# ── the catalogue ─────────────────────────────────────────────────────────────
def catalogue(path: Path | None = None) -> dict:
    path = path or CATALOGUE
    try:
        cat = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SteeringError(f"cannot read the vector catalogue {path}: {exc}") from None
    if cat.get("schema_version") != 1:
        raise SteeringError(f"{path}: schema_version {cat.get('schema_version')!r}, this version reads 1")
    return cat


def catalogue_problems(cat: dict) -> list[str]:
    """Shape problems of the catalogue (the guard test; [] = fine)."""
    out: list[str] = []
    models = cat.get("models") or {}
    for mid, m in models.items():
        for k in ("hidden_size", "layers"):
            if not isinstance(m.get(k), int) or m[k] <= 0:
                out.append(f"models.{mid}.{k} must be a positive integer")
    for name, v in (cat.get("vectors") or {}).items():
        w = f"vectors.{name}"
        if not NAME_RE.fullmatch(name):
            out.append(f"{w}: not a usable vector name")
        if not v.get("models") or any(m not in models for m in v["models"]):
            out.append(f"{w}.models must name models listed under `models`")
        for k in ("effect", "warning"):
            if not v.get(k):
                out.append(f"{w}.{k} is missing")
        if v.get("included"):
            continue
        src = v.get("source") or {}
        for k in ("repo", "file", "license"):
            if not src.get(k):
                out.append(f"{w}.source.{k} is missing")
        if not re.fullmatch(r"[0-9a-f]{40}", str(src.get("revision"))):
            out.append(f"{w}.source.revision must be a full commit id")
        for label, sha in (("source.sha256", src.get("sha256")), ("ready_sha256", v.get("ready_sha256"))):
            if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
                out.append(f"{w}.{label} must be a sha256")
        if not isinstance(src.get("size"), int):
            out.append(f"{w}.source.size must be the file's size in bytes")
        if "layer_count" not in v and src.get("sha256") != v.get("ready_sha256"):
            out.append(f"{w}: ready_sha256 differs from source.sha256, but no layer_count is added")
        side = v.get("sidecar") or {}
        if side.get("mode") not in ("project", "add"):
            out.append(f"{w}.sidecar.mode must be project or add")
        if side.get("dir") not in ("shared", "per-layer"):
            out.append(f"{w}.sidecar.dir must be shared or per-layer")
        if not side.get("direction") or not v.get("checkpoints"):
            out.append(f"{w} needs sidecar.direction and checkpoints (QEngine refuses the vector without them)")
    return out


# ── the folder ────────────────────────────────────────────────────────────────
def _with_saved(env, root) -> dict:
    """`env` plus the saved settings behind the folder. The shell wins, even when empty, as in a launch."""
    env = dict(os.environ if env is None else env)
    keys = {k: env[k] for k in ("CLUB3090_CONFIG_DIR", "XDG_CONFIG_HOME", "HOME") if k in env}
    try:
        files = club_config.resolve(root, keys)
    except Exception:                                            # noqa: BLE001 — an unreadable file: the defaults
        files = {}
    for key in ("QE_VECTORS_DIR", "MODEL_DIR", "CLUB3090_DATA_DIR"):
        if key not in env and files.get(key, ("", ""))[1]:
            env[key] = files[key][1]
    return env


def vectors_dir(env=None, root=ROOT) -> Path:
    """Where the vectors live, the way every QEngine compose mounts it: QE_VECTORS_DIR, else
    qengine-vectors in the models folder (MODEL_DIR, else the checkout's models-cache/)."""
    env = _with_saved(env, root)
    if env.get("QE_VECTORS_DIR"):
        return Path(env["QE_VECTORS_DIR"])
    return _in_models(env, root, "qengine-vectors")


def _in_models(env, root, rel: str) -> Path:
    """``rel`` in the models folder it is in: MODEL_DIR, or MODEL_DIR_2 on another disk."""
    main = Path(os.path.abspath(env.get("MODEL_DIR") or Path(root) / "models-cache"))
    try:
        return model_dirs.locate(model_dirs.resolve(root, {**env, "MODEL_DIR": str(main)}), rel)
    except model_dirs.ModelDirError:          # the launch says why it can't be used
        return main / rel


def left_behind(env=None, root=ROOT) -> str:
    """"" or one line: vectors in <data dir>/qengine-vectors, the default until 2026-12-30, that
    are missing from the folder in use. We never move them: they may be the user's own."""
    env = _with_saved(env, root)
    if env.get("QE_VECTORS_DIR"):
        return ""
    old, new = club_config.data_dir(env) / "qengine-vectors", vectors_dir(env, root)
    try:
        names = sorted(p.stem for p in old.glob("*.gguf") if not (new / p.name).exists())
    except OSError:
        return ""
    if not names or os.path.realpath(old) == os.path.realpath(new):
        return ""
    return (f"{_listing(names)}: still in {old}, which is no longer used (vectors now live in the models folder). "
            f"Move: mkdir -p '{new}' && mv -n '{old}'/*.gguf '{old}'/*.json '{new}'/")


def _sidecar(d: Path, name: str) -> tuple[Path, dict | None]:
    """The .json QEngine would use (<name>.json, else <name>.gguf.json) and its content."""
    side = d / f"{name}.json"
    if not side.is_file():
        side = d / f"{name}.gguf.json"
    try:
        got = json.loads(side.read_text(encoding="utf-8"))
        return side, got if isinstance(got, dict) else None
    except (OSError, ValueError):
        return side, None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── GGUF: just enough to read a control vector and add one header field ───────
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_INTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 7: "<B", 10: "<Q", 11: "<q"}


@dataclass
class ControlVector:
    arch: str = ""
    layer_count: int | None = None
    layers: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    hidden: int = 0
    kv_end: int = 0            # where the tensor list starts
    head_end: int = 0          # where it ends (the data follows, aligned)
    align: int = 32
    n_kv: int = 0


def read_vector(raw: bytes) -> ControlVector:
    """The header of a control-vector GGUF. Raises SteeringError on a file that isn't one."""
    out, p = ControlVector(), 0

    def take(n: int) -> bytes:
        nonlocal p
        if n < 0 or p + n > len(raw):
            raise SteeringError("the file is cut short (not a GGUF file?)")
        p += n
        return raw[p - n:p]

    def num(fmt: str) -> int:
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def text() -> str:
        return take(num("<Q")).decode("utf-8", "replace")

    def value(t: int):
        if t == 8:
            return text()
        if t == 9:
            et, n = num("<I"), num("<Q")
            if n > len(raw):
                raise SteeringError("the file's header is damaged")
            for _ in range(n):
                value(et)
            return None
        if t not in _SIZES:
            raise SteeringError(f"unknown GGUF value type {t}")
        b = take(_SIZES[t])
        return struct.unpack(_INTS[t], b)[0] if t in _INTS else None

    if take(4) != b"GGUF":
        raise SteeringError("not a GGUF file")
    if (ver := num("<I")) != 3:
        raise SteeringError(f"GGUF version {ver}; QEngine needs 3")
    nt, out.n_kv = num("<Q"), num("<Q")
    if max(nt, out.n_kv) > len(raw):
        raise SteeringError("the file's header is damaged")
    for _ in range(out.n_kv):
        key = text()
        val = value(num("<I"))
        if key == "general.architecture":
            out.arch = str(val)
        elif key == "controlvector.layer_count":
            out.layer_count = val
        elif key == "general.alignment" and isinstance(val, int) and val > 0:
            out.align = val
    out.kv_end = p
    if out.arch != "controlvector":
        out.problems.append(f"it is a '{out.arch or 'nameless'}' file, not a control vector")
    data_end = 0
    for _ in range(nt):
        name = text()
        nd = num("<I")
        dims = [num("<Q") for _ in range(min(nd, 8))]
        typ, off = num("<I"), num("<Q")
        m = re.fullmatch(r"direction\.(\d+)", name)
        if not m:
            out.problems.append(f"unexpected tensor '{name}' (QEngine takes only direction.<layer>)")
            continue
        if typ != 0 or nd != 1:
            out.problems.append(f"{name} is not one row of 32-bit floats")
            continue
        out.layers.append(int(m.group(1)))
        out.hidden = out.hidden or dims[0]
        if dims[0] != out.hidden:
            out.problems.append(f"{name} has another size than the first direction")
        data_end = max(data_end, off + dims[0] * 4)
    out.head_end = p
    if len(raw) < -(-p // out.align) * out.align + data_end:
        out.problems.append("the file is cut short")
    out.layers.sort()
    if not out.layers and not out.problems:
        out.problems.append("it holds no direction")
    return out


def add_layer_count(raw: bytes, count: int) -> bytes:
    """The same file with ``controlvector.layer_count`` in its header; the vector data is untouched."""
    v = read_vector(raw)
    if v.layer_count is not None:
        raise SteeringError("the file already has controlvector.layer_count")
    key = b"controlvector.layer_count"
    extra = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, count)
    head = raw[:16] + struct.pack("<Q", v.n_kv + 1) + raw[24:v.kv_end] + extra + raw[v.kv_end:v.head_end]
    data = raw[-(-v.head_end // v.align) * v.align:]
    return head + b"\0" * (-len(head) % v.align) + data


def fit_error(raw: bytes, side: dict | None, side_path: Path, dims: dict | None,
              checkpoint: tuple[str | None, str] | None) -> str | None:
    """Why QEngine would refuse this vector (None = it loads), by the rules of its loader
    (src/common/steer.h, 2.7.3). dims: the model's hidden_size and layers, when known.
    checkpoint: (the checkpoint's qengine_checkpoint id or None, its folder name)."""
    try:
        v = read_vector(raw)
    except SteeringError as exc:
        return str(exc)
    if v.problems:
        return v.problems[0]
    if side is None:
        return f"it has no readable description file ({side_path.name}); QEngine requires one next to the vector"

    def said(x) -> bool:
        return isinstance(x, str) and bool(x.strip()) and not x.lstrip().startswith("<")

    if not said(side.get("direction")) or not said((side.get("effects") or {}).get("intended")):
        return f"{side_path.name} lacks `direction` or `effects.intended`, which QEngine requires"
    if side.get("mode") not in ("project", "add"):
        return f"{side_path.name}: `mode` must be project or add"
    if side.get("dir", "per-layer") not in ("per-layer", "shared"):
        return f"{side_path.name}: `dir` must be per-layer or shared"
    if v.layer_count is None:
        return "its header lacks controlvector.layer_count, which QEngine requires"
    shared = side.get("dir") == "shared"
    if shared and (len(v.layers) != 1 or v.layer_count != 1):
        return f"a shared vector holds one direction; this file has {len(v.layers)} (layer_count {v.layer_count})"
    if not shared and v.layers != list(range(v.layers[0], v.layers[0] + v.layer_count)):
        return f"its layers {v.layers[0]}..{v.layers[-1]} are not {v.layer_count} in a row"
    if dims:
        if v.hidden != dims["hidden_size"]:
            return OtherModel(f"it was measured on another model: {v.hidden} values a layer, "
                              f"this model has {dims['hidden_size']}")
        rng = side.get("layer_range")
        last = max([0 if shared else v.layers[-1]] + ([rng[1]] if isinstance(rng, list) and len(rng) == 2 else []))
        if last >= dims["layers"]:
            return f"it steers layer {last}, but this model's layers end at {dims['layers'] - 1}"
    want = (side.get("compatibility") or {}).get("model") or []
    want = [w for w in ([want] if isinstance(want, str) else want) if said(w)]
    if want and checkpoint:
        cid, folder = checkpoint
        ok = cid in want if cid else any(w == folder or w in folder or (len(folder) >= 8 and folder in w) for w in want)
        if not ok:
            return OtherModel(f"{side_path.name} says it was measured on {', '.join(want)}; this model's checkpoint is "
                              f"{cid or folder}. If it is right for this model, add that name to compatibility.model")
    sha = side.get("vector_file_sha256")
    if said(sha) and sha != hashlib.sha256(raw).hexdigest():
        return f"the file doesn't match the sha256 in {side_path.name}"
    return None


# ── slugs ─────────────────────────────────────────────────────────────────────
@dataclass
class Slug:
    slug: str
    model: str
    text: str                  # its compose

    @property
    def reads_steering(self) -> bool:
        return bool(re.search(rf"^\s*- {KNOB}$", self.text, re.M))


def slug_info(slug: str, root=ROOT) -> Slug | None:
    """The registry entry's model and compose; None for a name that isn't a slug."""
    from scripts.lib.profiles import compose_registry as cr
    entry = cr.get_registry(Path(root)).get(slug)
    if entry is None:
        return None
    try:
        text = (Path(root) / entry["compose_path"]).read_text(encoding="utf-8")
    except OSError:
        text = ""
    return Slug(slug, entry["model"], text)


def checkpoint_of(s: Slug, env=None, root=ROOT) -> tuple[str | None, str] | None:
    """What QEngine compares compatibility.model with: the qengine_checkpoint id in the
    checkpoint's config.json (None when it has none, or isn't on disk), and the folder
    name inside the container. None when the checkpoint isn't on disk, or QE_STEER_MODEL_CHECK=0
    tells QEngine to skip this comparison."""
    env = os.environ if env is None else env
    if env.get("QE_STEER_MODEL_CHECK") == "0":
        return None
    m = re.search(r"^\s*- QE_MODEL=(\S+)", s.text, re.M)
    mounts = re.findall(r"^\s*- \$\{MODEL_DIR:-[^}]*\}/(\S+?):(/app/models/[^:\s]+)", s.text, re.M)
    if not mounts:
        return None
    inside = m.group(1) if m else mounts[0][1]
    host = next(((h, c) for h, c in mounts if inside == c or inside.startswith(c + "/")), None)
    model_dir = env.get("MODEL_DIR") or ""
    if not model_dir:
        keys = {k: env[k] for k in ("CLUB3090_CONFIG_DIR", "XDG_CONFIG_HOME", "HOME") if k in env}
        try:
            model_dir = club_config.resolve(root, keys).get("MODEL_DIR", ("", ""))[1]
        except Exception:                                        # noqa: BLE001
            model_dir = ""
    if host is None or not model_dir:
        return None
    folder = _in_models({**env, "MODEL_DIR": model_dir}, root, host[0] + inside[len(host[1]):])
    if not folder.is_dir():
        return None
    try:
        cid = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("qengine_checkpoint")
    except (OSError, ValueError, AttributeError):
        cid = None
    return (cid if isinstance(cid, str) and cid else None), inside.rstrip("/").rsplit("/", 1)[-1]


# ── the vectors of a model ────────────────────────────────────────────────────
@dataclass
class Vector:
    name: str
    state: str                 # INCLUDED | READY | MISSING | STALE | OWN
    effect: str
    size: int = 0              # bytes to download, or on disk
    default_pick: bool = False # the catalogue's own vector for this model
    problem: str = ""          # why it can't be used here ("" = usable)
    warning: str = ""
    source: str = ""           # the Hugging Face repo
    license: str = ""
    detail: str = ""           # mode, layers, scale

    @property
    def state_text(self) -> str:
        return STATE_TEXT[self.state]


def _detail(side: dict) -> str:
    rng = side.get("layer_range")
    bits = [str(side.get("mode", ""))]
    if isinstance(rng, list) and len(rng) == 2:
        bits.append(f"layers {rng[0]}-{rng[1]}")
    if side.get("scale") not in (None, 1, 1.0):
        bits.append(f"scale {side['scale']}")
    return ", ".join(b for b in bits if b)


def _finished_sidecar(name: str, v: dict, cat: dict) -> dict:
    src, dims = v["source"], cat["models"][v["models"][0]]
    return {
        "name": name,
        "kind": "activation-steering-vector",
        "description": f"{v['effect']}. {v['warning']}",
        **v["sidecar"],
        "hidden_size": dims["hidden_size"],
        "vector_file": f"{name}.gguf",
        "vector_file_sha256": v["ready_sha256"],
        "effects": {"intended": v["effect"], "side_effects": v["warning"]},
        "provenance": f"https://huggingface.co/{src['repo']}/blob/{src['revision']}/{src['file']}"
                      + (" (controlvector.layer_count added to the header; vector data unchanged)"
                         if "layer_count" in v else " (bytes unchanged)"),
        "license": src["license"],
        "compatibility": {"model": v["checkpoints"]},
        "club3090": {"catalogue": name, "source_sha256": src["sha256"]},
    }


def catalogue_state(name: str, v: dict, d: Path, cat: dict) -> str:
    """INCLUDED, READY, MISSING, STALE — or OWN when a file of that name isn't ours."""
    if v.get("included"):
        return INCLUDED
    gguf = d / f"{name}.gguf"
    side_path, side = _sidecar(d, name)
    if not gguf.exists() and not side_path.exists():
        return MISSING
    if (side or {}).get("club3090", {}).get("catalogue") != name:
        return OWN
    if not gguf.is_file():
        return STALE
    return READY if side == _finished_sidecar(name, v, cat) and _sha(gguf) == v["ready_sha256"] else STALE


def for_model(model: str, d: Path, cat: dict, checkpoint=None) -> list[Vector]:
    """Every vector that can be offered for a model: the catalogue's, then your own files
    that fit it. Your files measured on another model are left out."""
    out, taken = [], set()
    for name, v in cat["vectors"].items():
        if model not in v["models"]:
            if not v.get("included") and catalogue_state(name, v, d, cat) in (READY, STALE):
                taken.add(name)                                  # another model's download
            continue
        st = catalogue_state(name, v, d, cat)
        if st == OWN:
            continue                                             # your file has the name: listed as yours below
        taken.add(name)
        src = v.get("source") or {}
        out.append(Vector(name, st, v["effect"], src.get("size", 0), True, "", v["warning"],
                          src.get("repo", ""), src.get("license", ""), _detail(v.get("sidecar") or {})))
    dims = cat["models"].get(model)
    for gguf in sorted(d.glob("*.gguf")) if d.is_dir() else []:
        name = gguf.name[:-5]
        if name in taken:
            continue
        side_path, side = _sidecar(d, name)
        try:
            raw = gguf.read_bytes()
        except OSError as exc:
            out.append(Vector(name, OWN, "", problem=f"cannot read it: {exc.strerror}"))
            continue
        why = ("" if NAME_RE.fullmatch(name) else "its file name can't be used as a setting: letters, digits, "
               "'.', '_' and '-' only") or fit_error(raw, side, side_path, dims, checkpoint)
        if isinstance(why, OtherModel):
            continue                                             # another model's vector, not a broken one
        eff = str(((side or {}).get("effects") or {}).get("intended") or "")
        out.append(Vector(name, OWN, eff, len(raw), False, why or "", detail=_detail(side or {})))
    return out


# ── the STEERING value ────────────────────────────────────────────────────────
def parse_value(value: str | None) -> tuple[str | None, bool]:
    """STEERING → (vector name or None for off, only on request?)."""
    value = (value or "").strip()
    if value in ("", "off"):
        return None, False
    on_request = value.endswith(ON_REQUEST)
    return (value[:-len(ON_REQUEST)] if on_request else value), on_request


def _listing(names) -> str:
    return ", ".join(names) or "none"


def value_error(value: str, model: str, slug_text: str = "", slug: str = "", env=None, root=ROOT) -> str | None:
    """Why a launch of this model with STEERING=value can't work (None = it can). Never
    downloads: a catalogue vector that isn't on disk yet is fine, the launch fetches it."""
    name, _ = parse_value(value)
    if name is None:
        return None
    try:
        cat = catalogue()
    except SteeringError as exc:
        return str(exc)
    d = vectors_dir(env, root)
    v = cat["vectors"].get(name)
    state = catalogue_state(name, v, d, cat) if v else None
    if v and state != OWN:
        if model in v["models"]:
            return None
        fits = [x.name for x in for_model(model, d, cat)]
        return f"{name} was measured on {_listing(v['models'])}, not on {model} (for {model}: {_listing(fits)})"
    gguf = d / f"{name}.gguf"
    if not gguf.is_file():
        fits = [x.name for x in for_model(model, d, cat)]
        old = left_behind(env, root)
        return (f"there is no vector '{name}' in {d} or in the catalogue (for {model}: {_listing(fits)})"
                + (f". {old}" if old else ""))
    side_path, side = _sidecar(d, name)
    try:
        raw = gguf.read_bytes()
    except OSError as exc:
        return f"cannot read {gguf}: {exc.strerror}"
    ck = checkpoint_of(Slug(slug, model, slug_text), env, root) if slug_text else None
    why = fit_error(raw, side, side_path, cat["models"].get(model), ck)
    return f"QEngine would refuse {gguf.name}: {why}" if why else None


def served_default(url: str, extra_body: str | None = None, model: str | None = None) -> str | None:
    """The vector a test's requests get from the server at `url`: the engine's own default
    (GET /v1/steering), or what the run's own extra request fields choose. None = not steered,
    not QEngine, or no answer. `model`: the name the run asks for, which through the gateway can
    be the steered one."""
    if extra_body:
        try:
            body = json.loads(extra_body)
        except ValueError:
            body = None
        if isinstance(body, dict) and "steering" in body:
            pick = body["steering"]
            if isinstance(pick, dict):
                return str(pick.get("vector") or "a vector chosen by the request")
            return str(pick) if pick else None
    if model and model.endswith(STEERED_SUFFIX):
        return f"the gateway's {model}"
    state = served_state(url)
    return state[0] if state else None


def served_state(url: str) -> tuple[str | None, list[str]] | None:
    """What the server at `url` answers on GET /v1/steering: (its default vector or None, every
    loaded vector). None = no answer, or not QEngine."""
    from scripts.lib import engine_http
    try:
        with engine_http.urlopen(url.rstrip("/") + "/v1/steering", timeout=5) as r:
            got = json.load(r)
    except (OSError, ValueError):
        return None
    if not isinstance(got, dict):
        return None
    name = got.get("default")
    names = [str(v["name"]) for v in got.get("vectors") or [] if isinstance(v, dict) and v.get("name")]
    return (name if isinstance(name, str) and name else None), names


# ── fetch and remove ──────────────────────────────────────────────────────────
def _download(src: dict) -> bytes:
    base = os.environ.get(HF_BASE_ENV) or "https://huggingface.co"
    url = f"{base}/{src['repo']}/resolve/{src['revision']}/{urllib.request.quote(src['file'])}"
    last = ""
    for _ in range(3):
        try:
            # Public files, so no token: urllib would carry the header on to the storage host.
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "club-3090"}), timeout=60) as r:
                raw = r.read(src["size"] + 1)
        except (urllib.error.URLError, OSError) as exc:
            last = str(getattr(exc, "reason", exc))
            continue
        if len(raw) == src["size"] and hashlib.sha256(raw).hexdigest() == src["sha256"]:
            return raw
        last = "the downloaded file doesn't match its recorded sha256"
    raise SteeringError(f"could not download {src['repo']}/{src['file']}: {last}")


def _write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def get(name: str, env=None, root=ROOT, cat: dict | None = None) -> tuple[bool, str]:
    """Make a catalogue vector ready. (changed?, one line for the user)."""
    cat = cat or catalogue()
    v = cat["vectors"].get(name)
    if v is None:
        raise SteeringError(f"no vector '{name}' in the catalogue ({_listing(cat['vectors'])})")
    d = vectors_dir(env, root)
    st = catalogue_state(name, v, d, cat)
    if st == INCLUDED:
        return False, f"{name} is included in QEngine; nothing to download"
    if st == READY:
        return False, f"{name} is already downloaded ({d})"
    if st == OWN:
        raise SteeringError(f"{d} already has your own {name} files; move them away first (nothing was changed)")
    have = d / f"{name}.gguf"
    if have.is_file() and _sha(have) == v["ready_sha256"]:
        raw = have.read_bytes()                                  # only its .json is out of date
    else:
        raw = _download(v["source"])
        if "layer_count" in v:
            raw = add_layer_count(raw, v["layer_count"])
    side = _finished_sidecar(name, v, cat)
    why = fit_error(raw, side, Path(f"{name}.json"), cat["models"][v["models"][0]], None)
    if why or hashlib.sha256(raw).hexdigest() != v["ready_sha256"]:
        raise SteeringError(f"{name}: the prepared file isn't what the catalogue records"
                            + (f" ({why})" if why else "") + "; nothing was written")
    try:
        d.mkdir(parents=True, exist_ok=True)
        # The .json last: a vector counts as downloaded only once both are there.
        _write(d / f"{name}.gguf", raw)
        _write(d / f"{name}.json", (json.dumps(side, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError as exc:
        fix = (f" Fix: sudo chown \"$(id -u):$(id -g)\" {d}" if d.is_dir() and not os.access(d, os.W_OK)
               else " Keep vectors elsewhere: bash scripts/settings.sh set QE_VECTORS_DIR=<folder>")
        raise SteeringError(f"cannot write to {d}: {exc.strerror}.{fix}") from None
    return True, f"{name} downloaded to {d}"


def remove(name: str, env=None, root=ROOT) -> str:
    """Delete a downloaded catalogue vector (both files). Never a file of yours."""
    d = vectors_dir(env, root)
    cat = catalogue()
    v = cat["vectors"].get(name)
    if v and v.get("included"):
        raise SteeringError(f"{name} is part of QEngine's image; there is nothing to remove")
    side_path, side = _sidecar(d, name)
    gguf = d / f"{name}.gguf"
    if not gguf.exists() and not side_path.exists():
        raise SteeringError(f"{name} is not in {d}")
    if (side or {}).get("club3090", {}).get("catalogue") != name:
        raise SteeringError(f"{gguf} is your own file, so it is left alone; delete it yourself if you no longer want it")
    for p in (gguf, side_path):
        p.unlink(missing_ok=True)
    return f"{name} removed from {d}"


def set_for(name: str, env=None) -> list[str]:
    """The slugs whose saved STEERING names this vector."""
    from scripts.lib import slug_settings
    try:
        store = slug_settings.read(os.environ if env is None else env)
    except slug_settings.StoreError:
        return []
    return [s for s, vals in store.slugs.items() if parse_value(vals.get(KNOB))[0] == name]


# ── commands ──────────────────────────────────────────────────────────────────
def _targets(word: str, root) -> tuple[str, Slug | None]:
    """A slug or a model id → (model, slug or None)."""
    s = slug_info(word, root)
    if s:
        return s.model, s
    if word in catalogue()["models"]:
        return word, None
    raise SteeringError(f"'{word}' is neither a slug nor a model with steering "
                        f"(models: {_listing(catalogue()['models'])})")


def human_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3))} KB"


def cmd_list(a) -> int:
    cat = catalogue()
    if a.target:
        model, s = _targets(a.target, a.root)
        if s and not s.reads_steering:
            if a.json:
                print(json.dumps({"slug": s.slug, "model": model, "supported": False, "vectors": []}))
            else:
                print(f"{s.slug} can't be steered: only the QEngine slugs can.")
            return 0
        rows = {model: for_model(model, vectors_dir(root=a.root), cat, checkpoint_of(s, root=a.root) if s else None)}
    else:
        s, rows = None, {m: for_model(m, vectors_dir(root=a.root), cat) for m in cat["models"]}
    if a.json:
        doc = {"dir": str(vectors_dir(root=a.root)),
               "models": {m: [{**asdict(v), "state_text": v.state_text} for v in vs] for m, vs in rows.items()}}
        if a.target:
            doc.update(slug=s.slug if s else None, model=next(iter(rows)), supported=True, vectors=doc["models"][next(iter(rows))])
        print(json.dumps(doc, indent=1, ensure_ascii=False))
        return 0
    for model, vs in rows.items():
        print(model)
        for v in vs:
            size = f", {human_size(v.size)}" if v.size else ""
            print(f"  {v.name:<40} {v.state_text}{size}")
            print(f"      {v.effect}" + (f" ({v.detail})" if v.detail else ""))
            if v.problem:
                print(f"      can't be used: {v.problem}")
        if not vs:
            print("  no vector available")
    if any(v.warning for vs in rows.values() for v in vs):
        print("\nA refusal-removal vector takes out a safety behaviour: you are responsible for what the model writes with it on.")
    print(f"\nFolder: {vectors_dir(root=a.root)}")
    old = left_behind(root=a.root)
    if old:
        print(f"Not used: {old}")
    print("Turn one on:  bash scripts/switch.sh --set <slug> STEERING=<name>      off:  STEERING=off")
    return 0


def _names(word: str, root) -> list[str]:
    cat = catalogue()
    if word in cat["vectors"]:
        return [word]
    model, s = _targets(word, root)
    if s and not s.reads_steering:
        raise SteeringError(f"{s.slug} can't be steered: only the QEngine slugs can")
    names = [n for n, v in cat["vectors"].items() if model in v["models"]]
    if not names:
        raise SteeringError(f"the catalogue has no vector for {model}")
    return names


def cmd_get(a) -> int:
    for name in _names(a.target, a.root):
        print(f"[steering] {get(name, root=a.root)[1]}")
    return 0


def cmd_remove(a) -> int:
    print(f"[steering] {remove(a.name, root=a.root)}")
    for slug in set_for(a.name):
        print(f"[steering] {slug} is still set to it, so its next launch downloads it again. "
              f"To turn it off: bash scripts/switch.sh --unset {slug} {KNOB}")
    return 0


def cmd_served(a) -> int:
    """For the test scripts: the vector this server applies to a run's requests, or nothing."""
    name = served_default(a.url, a.extra_body, a.model)
    if name:
        print(name)
    return 0


def _downloaded_for_steering(a) -> bool:
    """Whether what setup.sh just fetched can be steered: the slug it was given, else any
    slug that serves those weights, reads STEERING."""
    from scripts.lib.profiles import compose_registry as cr
    if a.slug:
        slugs = [a.slug]
    else:
        slugs = [n for n, e in cr.get_registry(Path(a.root)).items()
                 if e["model"] == a.model and f"{e['model']}:{e.get('weights_variant')}" == a.weights]
    return any((s := slug_info(n, a.root)) and s.reads_steering for n in slugs)


def cmd_offer(a) -> int:
    """For setup.sh: the vectors it could still fetch for the download it just made, as
    `name<TAB>size<TAB>effect` lines. Nothing for weights no steerable slug serves."""
    cat = catalogue()
    if a.model in cat["models"] and _downloaded_for_steering(a):
        for v in for_model(a.model, vectors_dir(root=a.root), cat):
            if v.default_pick and v.state in (MISSING, STALE):
                print(f"{v.name}\t{human_size(v.size)}\t{v.effect}")
    return 0


def cmd_launch(a) -> int:
    """switch.sh, before the running model is stopped: the vector the launch's EFFECTIVE
    setting names (shell, saved, whatever wins) is on disk and fits, or it is refused here."""
    from scripts.lib import launch_settings as ls
    s = slug_info(a.slug, a.root)
    if s is None or not s.reads_steering:
        return 0
    try:
        res = ls.resolve(a.slug, a.root, os.environ, ls._parse_loaded(a.loaded))
    except ls.ResolveError:
        return 0                                                 # launch_settings' own check has said so
    knob = res.settings.get(KNOB)
    if knob is None or knob.is_unset:
        return 0
    name, on_request = parse_value(knob.value)
    if name is None:
        return 0
    both = [k for k in ENGINE_VARS if os.environ.get(k) not in (None, "", "0")]
    if both:
        raise SteeringError(f"{KNOB}={knob.value} and {' and '.join(both)} are both set, and each picks a vector. "
                            f"Unset one of them, or launch with {KNOB}=off")
    why = value_error(knob.value, s.model, s.text, s.slug, root=a.root)
    if why:
        raise SteeringError(f"{KNOB}={knob.value}: {why}")
    v = catalogue()["vectors"].get(name)
    if v and catalogue_state(name, v, vectors_dir(root=a.root), catalogue()) in (MISSING, STALE):
        print(f"{a.prefix} steering: fetching {name} ({human_size(v['source']['size'])}) ...", file=sys.stderr)
        get(name, root=a.root)
    print(f"{a.prefix} steering: {name} " + ("is loaded; only requests that name it use it"
          if on_request else "is ON for every request that doesn't choose otherwise")
          + (f" ({v['effect'].lower()})" if v else ""), file=sys.stderr)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="steering.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = {}
    for name, fn, hlp in (("list", cmd_list, "the vectors for a slug or model, and which are on disk"),
                          ("get", cmd_get, "download the vector of a slug or model, or one by name"),
                          ("remove", cmd_remove, "delete a downloaded vector"),
                          ("offer", cmd_offer, "what setup.sh can offer for a model (machine-readable)"),
                          ("served", cmd_served, "the vector a running server uses by default (machine-readable)"),
                          ("launch", cmd_launch, "check the vector the next launch of a slug uses; fetch it if missing")):
        p = ps[name] = sub.add_parser(name, help=hlp)
        p.set_defaults(fn=fn)
        p.add_argument("--root", default=str(ROOT))
    ps["list"].add_argument("target", nargs="?")
    ps["list"].add_argument("--json", action="store_true")
    ps["get"].add_argument("target")
    ps["remove"].add_argument("name")
    ps["offer"].add_argument("model")
    ps["offer"].add_argument("--slug", default="")
    ps["offer"].add_argument("--weights", default="", metavar="MODEL:VARIANT")
    ps["served"].add_argument("url")
    ps["served"].add_argument("--extra-body")
    ps["served"].add_argument("--model")
    ps["launch"].add_argument("--slug", required=True)
    ps["launch"].add_argument("--loaded", action="append", default=[], metavar="KEY=FILE")
    ps["launch"].add_argument("--prefix", default="[steering]")
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except SteeringError as exc:
        print(f"{getattr(a, 'prefix', '[steering]')} ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
