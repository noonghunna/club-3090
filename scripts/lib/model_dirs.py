#!/usr/bin/env python3
"""model_dirs — a second models folder (MODEL_DIR_2), for weights spread over two disks.

WHY
---
Every script, compose and c3 screen reads ONE models folder, MODEL_DIR. MODEL_DIR_2 adds
a second one without teaching each of them about it: a model folder that exists only in
MODEL_DIR_2 gets a link in MODEL_DIR (``MODEL_DIR/<name> -> MODEL_DIR_2/<name>``), so
everything on the host finds it where it always looks.

A container is different. A compose that mounts all of MODEL_DIR sees the link but not
what it points at, because a bind mount doesn't bring along what a link leads to. For
those the launchers add a compose override that mounts MODEL_DIR_2 at its own path, with
the access the compose gives MODEL_DIR. A compose that mounts one model's folder needs
nothing: docker follows a link in the mount source itself.

RULES
-----
  * MODEL_DIR wins. A folder that holds files in both places is used from MODEL_DIR, and
    nothing with files in it is ever replaced. An EMPTY folder in MODEL_DIR (docker makes
    one for a missing mount source) gives way to the link.
  * A link is removed only when it is the one made here (``MODEL_DIR_2/<same name>``),
    its target is gone, and MODEL_DIR_2 still holds other models. An empty or missing
    MODEL_DIR_2 reads as "disk not mounted", and the links stay.
  * MODEL_DIR_2 itself is never created: with the disk not mounted that would put the
    next download on the system disk.
  * A saved MODEL_DIR_2 belongs to the saved MODEL_DIR. A run with another MODEL_DIR in
    the shell (a test, an empty folder) doesn't get it.
  * With MODEL_DIR_2 unset nothing here does anything.

Commands (the launchers go through scripts/lib/model-dirs.sh; people through
``bash scripts/weights.sh folders``):

    model_dirs.py link     [--root R]                  make/refresh the links
    model_dirs.py override --compose F [--root R]      print the override's path, or nothing
    model_dirs.py sees     --file P [--root R]         exit 0 when a container that mounts
                                                       MODEL_DIR can read P
    model_dirs.py place    [--to auto|first|second] NAME=GB...
                                                       pick the folder for a download
    model_dirs.py folders  [--json]                    both folders, and what is where

Exit 2: MODEL_DIR_2 can't be used as it is set (the reason is on stderr).
Standard library only: this is on the launcher path.
"""
from __future__ import annotations

import argparse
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
SUBDIR = "compose-labels"          # the launchers' other generated overrides live there too
# Mounted in a container at its own path, one of these would hide the image's own files.
RESERVED = frozenset(("/", "/app", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/opt",
                      "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr", "/var", "/workspace"))
_SKIP = frozenset(("lost+found",))


class ModelDirError(Exception):
    """MODEL_DIR_2 can't be used as set. str() says what to change."""


class Dirs(NamedTuple):
    main: Path
    second: str          # absolute, as configured ("" = not in use)
    note: str = ""       # why a configured MODEL_DIR_2 isn't used for this run


class Linked(NamedTuple):
    linked: list[str]
    removed: list[str]
    both: list[str]      # holds files in both folders: MODEL_DIR's copy is used
    problems: list[str]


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


def _has_entries(path: str) -> bool:
    try:
        with os.scandir(path) as it:
            return any(True for _ in it)
    except OSError:
        return False


def _model_folders(folder: str) -> list[str]:
    """Names of the folders directly in ``folder`` that hold something."""
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name)
    except OSError:
        return []
    return [e.name for e in entries
            if not e.name.startswith(".") and e.name not in _SKIP and os.path.isdir(e.path) and _has_entries(e.path)]


def own_links(d: Dirs) -> list[str]:
    """Names of the links in MODEL_DIR that lead to the same name in MODEL_DIR_2."""
    try:
        entries = sorted(os.scandir(d.main), key=lambda e: e.name)
    except OSError:
        return []
    return [e.name for e in entries if e.is_symlink() and os.readlink(e.path) == os.path.join(d.second, e.name)]


def unavailable(d: Dirs) -> str:
    """Why MODEL_DIR_2 can't be read now ("" = it can). A folder that is there but holds no
    models, while every link into it is dead, is a disk that isn't mounted."""
    if not d.second:
        return ""
    if not os.path.isdir(d.second):
        return f"{KEY}={d.second} isn't there. Is its disk mounted? (For a new folder: mkdir -p {shlex.quote(d.second)})"
    if not os.access(d.second, os.R_OK | os.X_OK):
        return f"{KEY}={d.second} can't be read by this user"
    links = own_links(d)
    if links and not _model_folders(d.second) and not any(os.path.exists(d.main / n) for n in links):
        return f"{KEY}={d.second} is empty, but MODEL_DIR links to models in it. Is its disk mounted?"
    return ""


def link(d: Dirs) -> Linked:
    """Make MODEL_DIR show every model folder of MODEL_DIR_2. See RULES."""
    out = Linked([], [], [], [])
    if not d.second:
        return out
    why = unavailable(d)
    if why:
        out.problems.append(why)
        return out
    if not d.main.is_dir():
        return out                     # setup.sh creates MODEL_DIR; nothing to show models in yet
    names = _model_folders(d.second)
    for name in own_links(d):
        at = d.main / name
        if names and not os.path.exists(at):
            try:
                os.unlink(at)
                out.removed.append(name)
            except OSError as exc:
                out.problems.append(f"could not remove the dead link {at}: {exc.strerror}")
    for name in names:
        at, target = d.main / name, os.path.join(d.second, name)
        if os.path.lexists(at):
            if at.is_symlink() or not at.is_dir():
                continue
            if _has_entries(str(at)):
                out.both.append(name)
                continue
            try:
                os.rmdir(at)           # empty: rmdir refuses anything else
            except OSError as exc:
                out.problems.append(f"{at} is empty but can't be replaced by a link: {exc.strerror}")
                continue
        try:
            os.symlink(target, at)
            out.linked.append(name)
        except FileExistsError:
            pass                       # another launcher made it first
        except OSError as exc:
            out.problems.append(f"could not link {at} -> {target}: {exc.strerror}")
    return out


def report_links(d: Dirs, r: Linked, prefix: str) -> list[str]:
    lines = [f"{prefix} {d.note}"] if d.note else []
    if r.linked:
        lines.append(f"{prefix} linked from {KEY} ({d.second}) into {d.main}: {', '.join(r.linked)}")
    if r.removed:
        lines.append(f"{prefix} removed dead links from {d.main} (no longer in {d.second}): {', '.join(r.removed)}")
    return lines + [f"{prefix} WARNING: {p}" for p in r.problems]


def _seconds(d: Dirs) -> list[str]:
    """Where MODEL_DIR_2 is mounted in a container: its path as set, which our links use, and
    its real path when that differs, for links a person made."""
    real = os.path.realpath(d.second)
    return [d.second] + ([real] if real != d.second else [])


def container_sees(d: Dirs, file: str) -> bool:
    """Can a container that mounts MODEL_DIR (and, through the override, MODEL_DIR_2) read
    ``file``, a path under MODEL_DIR? Follows each link the way the container would: one
    that leaves both folders leads nowhere there, though it works on the host."""
    main = str(d.main)
    file = os.path.abspath(file)
    if not _under(file, main):
        return False
    seconds = _seconds(d) if d.second and not unavailable(d) else []
    base, done, todo, hops = main, [], [p for p in file[len(main):].split("/") if p], 0
    while todo:
        part = todo.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if not done:
                return False
            done.pop()
            continue
        here = os.path.join(base, *done, part)
        if not os.path.islink(here):
            done.append(part)
            continue
        hops += 1
        target = os.readlink(here)
        if hops > 40:
            return False
        if not target.startswith("/"):
            todo = target.split("/") + todo
            continue
        target = os.path.normpath(target)
        root = next((s for s in seconds if _under(target, s)), None)
        if root is None:
            return False
        base, done, todo = root, [], [p for p in target[len(root):].split("/") if p] + todo
    return os.path.exists(os.path.join(base, *done))


def mounts(cfg: dict, d: Dirs) -> dict[str, list[tuple[str, bool]]]:
    """{service: [(MODEL_DIR_2 path, read only?)]} for the services of a rendered compose
    that mount all of MODEL_DIR."""
    out: dict[str, list[tuple[str, bool]]] = {}
    main = os.path.realpath(d.main)
    for name, svc in (cfg.get("services") or {}).items():
        vols = [v for v in (svc.get("volumes") or []) if isinstance(v, dict)]
        whole = [v for v in vols if v.get("type", "bind") == "bind" and v.get("source")
                 and os.path.realpath(str(v["source"])) == main]
        if not whole:
            continue
        taken = {os.path.normpath(str(v["target"])): str(v.get("source") or "") for v in vols if v.get("target")}
        for i, path in enumerate(_seconds(d)):
            clash = next((t for t in taken if _under(t, path) or _under(path, t)), None)
            if clash is None:
                out.setdefault(name, []).append((path, all(bool(v.get("read_only")) for v in whole)))
            elif i == 0:
                raise ModelDirError(
                    f"{KEY}={path} can't be used with this model: inside its container {clash} is already "
                    f"taken by {taken[clash] or 'another mount'}. Give the folder another path, for example "
                    f"with a bind mount, and set {KEY} to that")
    return out


def _quote(text: str) -> str:
    """A YAML double-quoted string (JSON's are a subset), with compose's ``$`` escaped."""
    return json.dumps(text.replace("$", "$$"))


def write_override(compose: Path, d: Dirs, *, environ=None, compose_cmd=("docker", "compose")) -> Optional[Path]:
    """The override that mounts MODEL_DIR_2 for ``compose``, or None when it needs none."""
    from scripts.lib import club_config, engine_cache

    if not d.second or unavailable(d):
        return None
    env = dict(os.environ if environ is None else environ)
    env["MODEL_DIR"] = str(d.main)
    compose = Path(compose).resolve()
    try:
        cfg = engine_cache.render([compose], list(compose_cmd), env, cwd=str(compose.parent))
    except engine_cache.PrepareError as exc:
        raise ModelDirError(f"could not read what {compose.name} mounts, to add {KEY}: {exc}") from None
    wanted = mounts(cfg, d)
    if not wanted:
        return None
    body = ["# Written by scripts/lib/model_dirs.py: the second models folder (MODEL_DIR_2), mounted at",
            "# its own path so the links in MODEL_DIR that lead to it work inside the container.",
            "services:"]
    for name, items in wanted.items():
        body += [f"  {name}:", "    volumes:"]
        for path, read_only in items:
            body += ["      - type: bind", f"        source: {_quote(path)}", f"        target: {_quote(path)}",
                     f"        read_only: {'true' if read_only else 'false'}",
                     "        bind:", "          create_host_path: false"]
    text = "\n".join(body) + "\n"
    try:
        rel = str(compose.relative_to(REPO_ROOT))
    except ValueError:
        rel = str(compose)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", rel).strip("-")[-180:]
    path = club_config.data_dir(env) / SUBDIR / f"model-dir-2-{safe}"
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
    """Link, then write the override: what a Python launcher needs, in one call."""
    d = resolve(root, environ)
    if not d.second:
        return None
    for line in report_links(d, link(d), "[models]"):
        print(line, file=sys.stderr)
    return write_override(compose, d, environ=environ, compose_cmd=compose_cmd)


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
    moved: list[str]     # folders this call gave a place in MODEL_DIR_2


HEADROOM_GB = 10         # what setup.sh adds for partial files


def place(d: Dirs, items: list[tuple[str, int]], to: str = "auto", *, check_room: bool = True) -> Placed:
    """Decide where a download goes. ``items``: (folder relative to MODEL_DIR, GB still to fetch).

    A folder with files in one of the two stays there. New ones go to MODEL_DIR, or to
    MODEL_DIR_2 when asked (``second``) or when only it has the room (``auto``). Theirs is
    created there with its link, so the download itself writes to MODEL_DIR/<folder> as
    always."""
    first = second = 0
    new: dict[str, int] = {}
    for rel, gb in items:
        top = rel.strip("/").split("/")[0]
        at = d.main / top
        if not top:
            first += gb
        elif at.is_symlink() and not at.exists():
            raise ModelDirError(f"{at} is a link to {os.readlink(at)}, which isn't there. If that disk isn't "
                                f"mounted, mount it; if the model is gone for good, remove the link: rm {shlex.quote(str(at))}")
        elif not _has_entries(str(at)):
            new[top] = new.get(top, 0) + gb          # not there, or an empty folder left by an earlier try
        elif at.is_symlink() and any(_under(os.path.realpath(at), os.path.realpath(s)) for s in _seconds(d)):
            second += gb
        else:
            first += gb
    want = sum(new.values())
    a, b = free_gb(d.main), free_gb(d.second)
    fits_first = a is None or a >= first + want + HEADROOM_GB
    fits_second = b is not None and b >= second + want + HEADROOM_GB
    use_second = bool(new) and (to == "second" or (to == "auto" and not fits_first and fits_second))
    if use_second:
        why = unavailable(d)
        if why:
            raise ModelDirError(why)
        if check_room and not fits_second:
            raise ModelDirError(f"only {b} GB free at {KEY}={d.second}, need ~{second + want + HEADROOM_GB} GB")
        d.main.mkdir(parents=True, exist_ok=True)
    for top in new:
        at, target = d.main / top, os.path.join(d.second, top)
        ours = at.is_symlink() and os.readlink(at) == target
        if use_second and not ours:
            os.makedirs(target, exist_ok=True)
            if at.is_symlink():
                at.unlink()
            elif at.is_dir():
                at.rmdir()
            os.symlink(target, at)
        elif ours and not use_second:
            at.unlink()
            os.rmdir(target)
    return Placed(first, second + want, sorted(new)) if use_second else Placed(first + want, second, [])


def folders(d: Dirs, r: Linked) -> dict:
    links = own_links(d) if d.second else []
    return {
        "model_dir": str(d.main), "model_dir_free_gb": free_gb(d.main), "model_dir_exists": d.main.is_dir(),
        "model_dir_2": d.second, "model_dir_2_free_gb": free_gb(d.second) if d.second else None,
        "note": d.note, "linked": r.linked, "removed": r.removed, "both": r.both, "problems": r.problems,
        "in_second": links,
        "in_first": [n for n in _model_folders(str(d.main)) if not (d.main / n).is_symlink()],
    }


def print_folders(f: dict) -> None:
    def free(gb):
        return f"{gb} GiB free" if gb is not None else "free space unknown"

    print(f"MODEL_DIR    {f['model_dir']}  ({free(f['model_dir_free_gb']) if f['model_dir_exists'] else 'not there'}, "
          f"{len(f['in_first'])} model folders)")
    if not f["model_dir_2"]:
        print(f"MODEL_DIR_2  not in use{': ' + f['note'] if f['note'] else ''}")
        if not f["note"]:
            print("             To add a folder on another disk: bash scripts/settings.sh set MODEL_DIR_2=/full/path")
        return
    print(f"MODEL_DIR_2  {f['model_dir_2']}  ({free(f['model_dir_2_free_gb'])}, {len(f['in_second'])} linked into MODEL_DIR)")
    for name in f["in_second"]:
        print(f"  {name}{'  (new link)' if name in f['linked'] else ''}")
    for name in f["removed"]:
        print(f"  removed the dead link {name}")
    for name in f["both"]:
        print(f"  {name}: in both folders; the copy in MODEL_DIR is used")
    for p in f["problems"]:
        print(f"  WARNING: {p}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="model_dirs.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {n: sub.add_parser(n) for n in ("link", "override", "sees", "place", "folders")}
    for p in cmds.values():
        p.add_argument("--root", default=str(REPO_ROOT))
    cmds["link"].add_argument("--prefix", default="[models]")
    cmds["override"].add_argument("--compose", required=True)
    cmds["override"].add_argument("--compose-bin", default="docker compose")
    cmds["sees"].add_argument("--file", required=True)
    cmds["place"].add_argument("--to", choices=("auto", "first", "second"), default="auto")
    cmds["place"].add_argument("items", nargs="*", metavar="FOLDER=GB")
    cmds["folders"].add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        d = resolve(a.root)
        if a.cmd == "link":
            for line in report_links(d, link(d), a.prefix):
                print(line, file=sys.stderr)
        elif a.cmd == "override":
            path = write_override(Path(a.compose), d, compose_cmd=shlex.split(a.compose_bin))
            if path:
                print(path)
        elif a.cmd == "sees":
            return 0 if container_sees(d, a.file) else 1
        elif a.cmd == "place":
            items = [(i.rpartition("=")[0], int(i.rpartition("=")[2])) for i in a.items]
            room = not os.environ.get("PREFLIGHT_DISK_GB")      # the user's own figure wins
            p = place(d, items, a.to, check_room=room) if d.second else Placed(sum(gb for _, gb in items), 0, [])
            print(f"{p.first_gb} {p.second_gb} {','.join(p.moved)}")
        else:
            f = folders(d, link(d))
            if a.json:
                print(json.dumps(f, indent=2, ensure_ascii=False))
            else:
                print_folders(f)
    except ModelDirError as exc:
        print(f"[models] ERROR: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[models] ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
