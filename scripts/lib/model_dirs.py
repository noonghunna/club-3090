#!/usr/bin/env python3
"""model_dirs — the models folders: MODEL_DIR, and MODEL_DIR_2 on another disk.

THE RULE
--------
A model file comes from MODEL_DIR when it is there, else from MODEL_DIR_2. Nothing records
which disk a model is on, so moving a folder from one to the other changes nothing else.

  * Both have a copy of a folder: MODEL_DIR's is used, unless it is incomplete (a file its
    index names, or a numbered part, is missing) and the other one isn't. What is inside
    the folder (a drafter) then comes from there too.
  * Hidden folders (.cache) aren't compared: MODEL_DIR's is used.
  * A link in MODEL_DIR that leads to the same model in MODEL_DIR_2 is that one model.
  * An empty folder is no copy. A model that is in neither place is looked for, and
    reported as missing, in MODEL_DIR.
  * Nothing is written into either folder here, and MODEL_DIR_2 is never created: with its
    disk not mounted, that would put the next download on the system disk.
  * A saved MODEL_DIR_2 belongs to the saved MODEL_DIR. A run with another MODEL_DIR in the
    shell (a test, an empty folder) doesn't get it.
  * With MODEL_DIR_2 unset, every path is MODEL_DIR/<name>, as it always was.

IN A CONTAINER
--------------
The launchers add a compose override (``write_override``) when a compose needs something
that is on the second disk, and none otherwise:

  * a mount of one model's folder or file gets its source on the right disk;
  * a mount of ALL of MODEL_DIR is replaced by a "view": a folder in the club data dir that
    holds an empty place for each model, with every model mounted into its place from the
    disk it is on. Docker can't mount a folder into a read-only MODEL_DIR that has no place
    for it, and in a writable one it would leave an empty folder behind.

Host and container go through the same ``copies()``, so they can't disagree.

Commands (the scripts go through scripts/lib/model-dirs.sh; people through
``bash scripts/weights.sh folders``):

    model_dirs.py use      [--prefix P]           print MODEL_DIR_2 as it applies to this run
    model_dirs.py at       REL...                 where each path is, one per line
    model_dirs.py override --compose F            print the override's path, or nothing
    model_dirs.py place    [--to auto|first|second] FOLDER=GB...
                                                  pick the disk for a download
    model_dirs.py folders  [--json]               both folders, and what is where

Exit 2: MODEL_DIR_2 can't be used as it is set (the reason is on stderr).
Standard library only: this is on the launcher path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import NamedTuple, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

KEY = "MODEL_DIR_2"
OVERRIDES = "compose-labels"       # the launchers' other generated overrides live there too
VIEWS = "model-views"
FSTAB = "/etc/fstab"
# Never a models folder, and downloads would go there.
RESERVED = frozenset(("/", "/app", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/opt",
                      "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr", "/var", "/workspace"))
_SKIP = frozenset(("lost+found",))
_PART = re.compile(r"^(?P<prefix>.+)-(?P<num>\d+)-of-(?P<total>\d+)\.gguf$")


class ModelDirError(Exception):
    """MODEL_DIR_2 can't be used as set. str() says what to change."""


class Dirs(NamedTuple):
    main: Path
    second: str = ""     # absolute, as configured ("" = not in use)
    note: str = ""       # why a configured MODEL_DIR_2 isn't used for this run


def _under(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip("/") + "/")


def resolve(root=None, environ=None) -> Dirs:
    """The two folders for this run. Raises ModelDirError for a MODEL_DIR_2 that can't work."""
    from scripts.lib import club_config

    env = os.environ if environ is None else environ
    root = Path(root) if root else REPO_ROOT
    files = club_config.resolve(str(root), {k: v for k, v in env.items() if k not in ("MODEL_DIR", KEY)})
    saved_main, saved_second = ((files.get(k, ("", ""))[1] or "").strip() for k in ("MODEL_DIR", KEY))
    main = (env["MODEL_DIR"] if "MODEL_DIR" in env else saved_main).strip()
    second = (env[KEY] if KEY in env else saved_second).strip()
    main_path = Path(os.path.abspath(main or root / "models-cache"))
    if not second:
        return Dirs(main_path, "")
    # The launchers export every saved setting, so a value in the environment may be the saved
    # one: compare the values, not where they sit.
    if saved_main and second == saved_second and os.path.abspath(saved_main) != str(main_path):
        return Dirs(main_path, "", f"{KEY}={second} is saved for MODEL_DIR={saved_main}; "
                                   f"this run uses MODEL_DIR={main_path}, so it is not used")
    if not second.startswith("/"):
        raise ModelDirError(f"{KEY}={second} must be a full path that starts with / (~ and $HOME are not expanded)")
    second = os.path.normpath("/" + second.lstrip("/"))
    if second in RESERVED or second.startswith(("/proc/", "/sys/", "/dev/")):
        raise ModelDirError(f"{KEY}={second} is a system folder; name the models folder itself, e.g. {second.rstrip('/')}/models")
    a, b = os.path.realpath(main_path), os.path.realpath(second)
    if _under(a, b) or _under(b, a):
        raise ModelDirError(f"{KEY}={second} and MODEL_DIR={main_path} are the same folder, or one is inside the "
                            "other; they must be separate")
    return Dirs(main_path, second)


def _names(folder: str) -> list[str]:
    try:
        return sorted(n for n in os.listdir(folder) if n not in _SKIP)
    except OSError:
        return []


def _there(path: str) -> bool:
    """A file, or a folder with something in it (docker makes an empty one for a missing
    mount source)."""
    return bool(_names(path)) if os.path.isdir(path) else os.path.exists(path)


def _hidden(rel: str) -> bool:
    return any(p.startswith(".") for p in rel.split("/"))


def _whole(folder: str) -> bool:
    """Nothing says the folder's own files are incomplete: every shard its safetensors index
    names and every numbered GGUF part is there, and no download is in flight beside them."""
    names = set(_names(folder))
    if any(n.endswith(".incomplete") for n in names):
        return False
    try:
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as fh:
            shards = set(json.load(fh)["weight_map"].values())
    except FileNotFoundError:
        shards = set()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    groups: dict[tuple[str, int], int] = {}
    for m in filter(None, map(_PART.match, names)):
        key = (m["prefix"], int(m["total"]))
        groups[key] = groups.get(key, 0) + 1
    return shards <= names and all(n == total for (_p, total), n in groups.items())


def copies(d: Dirs, rel: str) -> list[str]:
    """Every copy of ``rel`` (a file or folder, relative to a models folder), the one to use
    first. [] when it is in neither folder. This is THE RULE above."""
    rel = os.path.normpath(rel).strip("/")
    a = os.path.join(d.main, rel)
    if not d.second:
        return [a] if _there(a) else []
    b = os.path.join(d.second, rel)
    if not _there(b):
        return [a] if _there(a) else []
    if not _there(a) or os.path.realpath(a) == os.path.realpath(b):
        return [b]
    if _hidden(rel) or os.path.isdir(a) != os.path.isdir(b):
        return [a]
    parts = (rel if os.path.isdir(a) else os.path.dirname(rel)).split("/")
    for i in range(1, len(parts) + 1):      # the model's own folder first: a drafter in it goes with it
        folder = "/".join(parts[:i])
        if folder and not _whole(os.path.join(d.main, folder)) and _whole(os.path.join(d.second, folder)):
            return [b, a]
    return [a, b]


def locate(d: Dirs, rel: str) -> Path:
    """Where ``rel`` is. In neither folder: where it would be in MODEL_DIR."""
    return Path(next(iter(copies(d, rel)), os.path.join(d.main, rel)))


def in_second(d: Dirs, path) -> bool:
    return bool(d.second) and _under(str(path), d.second)


def relative(d: Dirs, path) -> str:
    """``path`` relative to the models folder it is in ("" = in neither)."""
    path = str(path)
    root = next((r for r in (str(d.main), d.second) if r and _under(path, r) and path != r), "")
    return path[len(root.rstrip("/")) + 1:] if root else ""


def pieces(d: Dirs, rel: str = "") -> list[tuple[str, str]]:
    """What a mount of ``rel`` ("" = all of MODEL_DIR) should hold, as the fewest
    [(path relative to a models folder, where it is)]."""
    got = [str(d.main), d.second] if not rel and d.second else copies(d, rel) if rel else [str(d.main)]
    if len(got) < 2 or not os.path.isdir(got[0]):
        return [(rel, got[0])] if got else []
    out = [p for n in sorted(set(_names(got[0])) | set(_names(got[1]))) for p in pieces(d, os.path.join(rel, n))]
    for src in got:        # one of the two already holds all of it
        if all(at == os.path.normpath(os.path.join(src, os.path.relpath(r, rel or "."))) for r, at in out):
            return [(rel, src)]
    return out


def _unmounted(path: str) -> str:
    """The mount point in /etc/fstab that ``path`` is on and that isn't mounted, or ""."""
    try:
        with open(FSTAB, encoding="utf-8", errors="replace") as fh:
            points = [f[1].replace("\\040", " ") for f in (ln.split() for ln in fh)
                      if len(f) > 1 and not f[0].startswith("#") and f[1].startswith("/")]
    except OSError:
        return ""
    on = max((p for p in points if p != "/" and _under(path, os.path.normpath(p))), key=len, default="")
    return on if on and not os.path.ismount(on) else ""


def unavailable(d: Dirs) -> str:
    """Why MODEL_DIR_2 can't be read now ("" = it can)."""
    if not d.second:
        return ""
    if not os.path.isdir(d.second):
        return f"{KEY}={d.second} isn't there. Is its disk mounted? (For a new folder: mkdir -p {shlex.quote(d.second)})"
    if not os.access(d.second, os.R_OK | os.X_OK):
        return f"{KEY}={d.second} can't be read by this user"
    off = "" if _names(d.second) else _unmounted(d.second)
    return f"{KEY}={d.second} is empty because its disk isn't mounted (mount {shlex.quote(off)})" if off else ""


# ── the container side ───────────────────────────────────────────────────────────


class Bind(NamedTuple):
    source: str
    target: str
    read_only: bool


def _mentions(text: str, rel: str) -> bool:
    """Does the service's command or environment name ``rel``, or a folder it is in?"""
    parts = rel.split("/")
    edge = r"(?<![A-Za-z0-9._-]){}(?![A-Za-z0-9_-]|\.[A-Za-z0-9]{})"
    if re.search(edge.format(re.escape(rel), ""), text):
        return True
    return any(re.search(edge.format(re.escape("/".join(parts[:i])), "|/[A-Za-z0-9]"), text)
               for i in range(1, len(parts)))


def binds(cfg: dict, d: Dirs, view_root: Path) -> dict[str, list[Bind]]:
    """{service: mounts to change} for a rendered compose. Empty when all it needs is in
    MODEL_DIR."""
    out: dict[str, list[Bind]] = {}
    main = str(d.main)
    for name, svc in (cfg.get("services") or {}).items():
        text = json.dumps({k: v for k, v in svc.items() if k != "volumes"}, ensure_ascii=False)
        for v in svc.get("volumes") or []:
            source = os.path.normpath(str(v.get("source") or "")) if isinstance(v, dict) else ""
            if not source or v.get("type", "bind") != "bind" or not _under(source, main):
                continue
            rel = "" if source == main else os.path.relpath(source, main)
            got = pieces(d, rel)
            second = [r for r, at in got if in_second(d, at)]
            if not second or (not rel and not any(_mentions(text, r) for r in second)):
                continue
            target, ro = str(v["target"]), bool(v.get("read_only"))
            if len(got) == 1 and got[0][0] == rel:
                out.setdefault(name, []).append(Bind(got[0][1], target, ro))
                continue
            inside = [(os.path.relpath(r, rel or "."), at) for r, at in got]
            out.setdefault(name, []).append(Bind(str(_view(view_root, inside)), target, ro))
            out[name] += [Bind(at, os.path.join(target, r), ro) for r, at in inside]
    return out


def _view(root: Path, items: list[tuple[str, str]]) -> Path:
    """The folder with an empty place for each item. Named after its contents and never
    changed afterwards: a running container may have it mounted."""
    shape = sorted((r, os.path.isdir(at)) for r, at in items)
    path = root / hashlib.sha256(json.dumps(shape).encode("utf-8")).hexdigest()[:16]
    for r, is_dir in shape:
        at = path / r
        (at if is_dir else at.parent).mkdir(parents=True, exist_ok=True)
        if not is_dir:
            at.touch()
    return path


def _quote(text: str) -> str:
    """A YAML double-quoted string (JSON's are a subset), with compose's ``$`` escaped."""
    return json.dumps(text.replace("$", "$$"))


def write_override(compose: Path, d: Dirs, *, environ=None, compose_cmd=("docker", "compose")) -> Optional[Path]:
    """The override that gives ``compose`` its models from the disks they are on, or None
    when it needs none."""
    from scripts.lib import club_config, engine_cache

    if not d.second or unavailable(d):
        return None
    env = dict(os.environ if environ is None else environ)
    env["MODEL_DIR"] = str(d.main)
    compose = Path(compose).resolve()
    try:
        cfg = engine_cache.render([compose], list(compose_cmd), env, cwd=str(compose.parent))
    except engine_cache.PrepareError as exc:
        raise ModelDirError(f"could not read what {compose.name} mounts, to look in {KEY}: {exc}") from None
    data = club_config.data_dir(env)
    wanted = binds(cfg, d, data / VIEWS)
    if not wanted:
        return None
    body = ["# Written by scripts/lib/model_dirs.py: models that are on the second disk (MODEL_DIR_2).",
            "services:"]
    for name, items in wanted.items():
        body += [f"  {_quote(name)}:", "    volumes:"]
        for b in items:
            body += ["      - type: bind", f"        source: {_quote(b.source)}", f"        target: {_quote(b.target)}",
                     f"        read_only: {'true' if b.read_only else 'false'}",
                     "        bind:", "          create_host_path: false"]
    text = "\n".join(body) + "\n"
    try:
        rel = str(compose.relative_to(REPO_ROOT))
    except ValueError:
        rel = str(compose)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", rel).strip("-")[-180:]
    path = data / OVERRIDES / f"model-dir-2-{safe}"
    try:
        if path.read_text(encoding="utf-8") == text:
            return path
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def override_for(compose: Path, *, root=None, environ=None, compose_cmd=("docker", "compose")) -> Optional[Path]:
    """What a Python launcher needs, in one call."""
    d = resolve(root, environ)
    for line in remarks(d, "[models]"):
        print(line, file=sys.stderr)
    return write_override(compose, d, environ=environ, compose_cmd=compose_cmd)


def remarks(d: Dirs, prefix: str) -> list[str]:
    why = unavailable(d)
    return [f"{prefix} {t}" for t in (d.note, f"WARNING: {why}" if why else "") if t]


# ── downloads ────────────────────────────────────────────────────────────────────


def free_gb(path) -> Optional[int]:
    """Free GiB on the disk of ``path`` (or of its nearest existing parent), as preflight counts."""
    p = Path(path)
    while not p.is_dir() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free // 2**30
    except OSError:
        return None


class Placed(NamedTuple):
    first_gb: int
    second_gb: int
    second: list[str]    # the folders to download to MODEL_DIR_2


HEADROOM_GB = 10         # what setup.sh adds for partial files


def place(d: Dirs, items: list[tuple[str, int]], to: str = "auto", *, check_room: bool = True) -> Placed:
    """Decide where a download goes. ``items``: (folder, GB still to fetch). Writes nothing.

    A folder that is in one of the two stays there, so a started download resumes. New ones
    go to MODEL_DIR, or to MODEL_DIR_2 when asked (``second``) or when only it has the room
    (``auto``)."""
    there: dict[str, str] = {rel: next(iter(copies(d, rel)), "") for rel, _gb in items}
    second = sum(gb for rel, gb in items if in_second(d, there[rel]))
    want = sum(gb for rel, gb in items if not there[rel])
    first = sum(gb for _rel, gb in items) - second - want
    stay = sorted({rel for rel in there if in_second(d, there[rel])})
    new = sorted({rel for rel in there if not there[rel]})
    if not new or to == "first" or not d.second:
        return Placed(first + want, second, stay)
    why = unavailable(d)
    if why:
        raise ModelDirError(f"{why}. Without it there is no telling whether {', '.join(new)} is already on it. "
                            "To download to MODEL_DIR anyway: DOWNLOAD_TO=first")
    a, b = free_gb(d.main), free_gb(d.second)
    fits_first = a is None or a >= first + want + HEADROOM_GB
    fits_second = b is not None and b >= second + want + HEADROOM_GB
    if to == "second" and check_room and not fits_second:
        raise ModelDirError(f"only {b} GB free at {KEY}={d.second}, need ~{second + want + HEADROOM_GB} GB")
    if to == "second" or (not fits_first and fits_second):
        return Placed(first, second + want, sorted({*stay, *new}))
    return Placed(first + want, second, stay)


# ── what is where ────────────────────────────────────────────────────────────────


def _models(folder: str) -> list[str]:
    return [n for n in _names(folder) if not n.startswith(".") and os.path.isdir(os.path.join(folder, n))
            and _there(os.path.join(folder, n))]


def folders(d: Dirs) -> dict:
    mine, theirs = _models(str(d.main)), _models(d.second) if d.second else []
    got = {n: copies(d, n) for n in theirs}
    return {
        "model_dir": str(d.main), "model_dir_exists": d.main.is_dir(), "model_dir_free_gb": free_gb(d.main),
        "model_dir_2": d.second, "model_dir_2_free_gb": free_gb(d.second) if d.second else None,
        "note": d.note, "problem": unavailable(d),
        "in_first": [n for n in mine if n not in got or len(got[n]) > 1],
        "in_second": theirs,
        "both": {n: "MODEL_DIR" if not in_second(d, c[0]) else KEY for n, c in got.items() if len(c) > 1},
    }


def print_folders(f: dict) -> None:
    def free(gb):
        return f"{gb} GiB free" if gb is not None else "free space unknown"

    def count(names):
        return f"{len(names)} model folder{'' if len(names) == 1 else 's'}"

    print(f"MODEL_DIR    {f['model_dir']}  ({free(f['model_dir_free_gb']) if f['model_dir_exists'] else 'not there'}, "
          f"{count(f['in_first'])})")
    if not f["model_dir_2"]:
        print(f"MODEL_DIR_2  not in use{': ' + f['note'] if f['note'] else ''}")
        if not f["note"]:
            print("             To add a folder on another disk: bash scripts/settings.sh set MODEL_DIR_2=/full/path")
        return
    if f["problem"]:
        print(f"MODEL_DIR_2  WARNING: {f['problem']}")
        return
    print(f"MODEL_DIR_2  {f['model_dir_2']}  ({free(f['model_dir_2_free_gb'])}, {count(f['in_second'])})")
    for name in f["in_second"]:
        used = f["both"].get(name)
        print(f"  {name}" + (f"  (in both; {used}'s copy is used{'' if used == 'MODEL_DIR' else ', the other is incomplete'})"
                             if used else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="model_dirs.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {n: sub.add_parser(n) for n in ("use", "at", "override", "place", "folders")}
    for p in cmds.values():
        p.add_argument("--root", default=str(REPO_ROOT))
    cmds["use"].add_argument("--prefix", default="[models]")
    cmds["at"].add_argument("rel", nargs="*")
    cmds["override"].add_argument("--compose", required=True)
    cmds["override"].add_argument("--compose-bin", default="docker compose")
    cmds["place"].add_argument("--to", choices=("auto", "first", "second"), default="auto")
    cmds["place"].add_argument("items", nargs="*", metavar="FOLDER=GB")
    cmds["folders"].add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        d = resolve(a.root)
        if a.cmd == "use":
            for line in remarks(d, a.prefix):
                print(line, file=sys.stderr)
            print(d.second)
        elif a.cmd == "at":
            for rel in a.rel:
                print(locate(d, rel))
        elif a.cmd == "override":
            path = write_override(Path(a.compose), d, compose_cmd=shlex.split(a.compose_bin))
            if path:
                print(path)
        elif a.cmd == "place":
            items = [(i.rpartition("=")[0], int(i.rpartition("=")[2])) for i in a.items]
            p = place(d, items, a.to, check_room=not os.environ.get("PREFLIGHT_DISK_GB"))    # the user's own figure wins
            print(f"{p.first_gb} {p.second_gb} {','.join(p.second)}")
        else:
            f = folders(d)
            print(json.dumps(f, indent=2, ensure_ascii=False)) if a.json else print_folders(f)
    except (ModelDirError, OSError) as exc:
        print(f"[models] ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
